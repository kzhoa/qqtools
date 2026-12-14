"""Crash-safe L1 fenced journaled activation and automatic recovery for ranked-queue-v1."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ..locks import schema_lock
from ..paths import shared_paths, task_path
from ..project_format import (
    RANKED_QUEUE_ACTIVATING_FENCE,
    RANKED_QUEUE_CAPABILITY,
    read_project_schema,
    schema_version_path,
    validate_project_schema_for_activation,
)
from ..rank_authority import initialize_rank_authority
from ..ready_v3 import rebuild_ready_v3
from ..records import TERMINAL_TASK_PHASES, TaskRecord, utc_now, validate_identifier
from ..store import atomic_replace, read_json

ACTIVATION_JOURNAL_VERSION = 1
MIGRATED_CLAIM_PROVENANCE_VERSION = 1
_MAX_HEARTBEAT_INTERVAL_SECONDS = 300.0
_MAX_HEARTBEAT_FUTURE_SKEW_SECONDS = 5.0
_VALID_SUBMISSION_STATES = frozenset({"preparing", "committing", "committed", "aborted", "blocked"})
_ALLOWED_COMMIT_PLAN_KEYS = frozenset({"group_membership_sequences", "pending_group_revision", "allocated_ranks"})
_REQUIRED_COMMIT_PLAN_KEYS = frozenset({"group_membership_sequences", "pending_group_revision"})


def activation_journal_path(root: Path) -> Path:
    return shared_paths(root)["ranked_queue_activation"]


def migrated_claim_provenance_path(root: Path, task_id: str) -> Path:
    validate_identifier(task_id, "task_id")
    return shared_paths(root)["upgrade"] / "ranked-queue-migrated-claims" / f"{task_id}.json"


def _validate_migrated_claim_entry(item: Any, *, context: str) -> dict[str, Any]:
    if not isinstance(item, dict):
        raise RuntimeError(f"Invalid migrated claim entry in {context}: expected JSON object.")
    task_id = item.get("task_id")
    attempt_id = item.get("attempt_id")
    reservation_id = item.get("reservation_id")
    fencing_token = item.get("fencing_token")
    queue_origin = item.get("queue_origin")
    try:
        validate_identifier(task_id, "migrated_claim.task_id")
        validate_identifier(attempt_id, "migrated_claim.attempt_id")
        validate_identifier(reservation_id, "migrated_claim.reservation_id")
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"Invalid migrated claim identifier in {context}: {exc}") from exc
    if type(fencing_token) is not int or fencing_token < 1:
        raise RuntimeError(f"Invalid migrated claim fencing_token in {context}.")
    if queue_origin not in {"home", "shared"}:
        raise RuntimeError(f"Invalid migrated claim queue_origin {queue_origin!r} in {context}.")
    return {
        "task_id": task_id,
        "attempt_id": attempt_id,
        "reservation_id": reservation_id,
        "fencing_token": fencing_token,
        "queue_origin": queue_origin,
    }


def _persist_migrated_claims_provenance(root: Path, migrated_claims: list[dict[str, Any]]) -> None:
    """Durably publish bounded per-Task migrated-claim provenance records before final schema swap (P0-6)."""
    for raw_item in migrated_claims:
        entry = _validate_migrated_claim_entry(raw_item, context="ranked_queue_activation")
        atomic_replace(
            migrated_claim_provenance_path(root, entry["task_id"]),
            {
                "ranked_queue_migrated_claim": {
                    "schema_version": MIGRATED_CLAIM_PROVENANCE_VERSION,
                    **entry,
                }
            },
        )


def _verify_active_peers_ranked_capable(cfg: object) -> list[str]:
    """Return active/eligible registered peer names that lack verified ranked-queue-v1 capability.

    Reads Project identity authoritatively, validates every registration envelope via
    ``validate_registration`` keyed by machine directory name, requires matching
    ``registration_generation``, fresh heartbeat, and ``ranked-queue-v1`` capability.
    """
    from dataclasses import replace

    from ..lease import decode_lease_policy
    from ..project_activation import read_project_id
    from ..registration_protocol import validate_registration

    machines_dir = shared_paths(cfg.shared_root)["machines"]
    if not machines_dir.exists():
        return []
    project_id = read_project_id(cfg.shared_root)
    skew_allowance = _MAX_HEARTBEAT_FUTURE_SKEW_SECONDS
    lease_policy_file = shared_paths(cfg.shared_root)["lease_policy"]
    if lease_policy_file.exists():
        try:
            policy = decode_lease_policy(read_json(lease_policy_file))
            skew_allowance = max(skew_allowance, float(policy.max_clock_skew_seconds))
        except (OSError, TypeError, ValueError):
            pass
    missing: list[str] = []
    for machine_dir in sorted(machines_dir.iterdir()):
        if not machine_dir.is_dir():
            continue
        dir_machine = machine_dir.name
        reg_path = machine_dir / "registration.json"
        if not reg_path.exists():
            continue
        try:
            reg_doc = read_json(reg_path)
            reg = reg_doc.get("registration") if isinstance(reg_doc, dict) else None
        except (OSError, ValueError):
            missing.append(dir_machine)
            continue
        if not isinstance(reg, dict):
            missing.append(dir_machine)
            continue
        try:
            peer_cfg = replace(cfg, machine_name=dir_machine)
            validate_registration(reg, project_id, peer_cfg)
        except Exception:
            missing.append(dir_machine)
            continue
        if reg.get("state") == "retired":
            continue
        if reg.get("state") != "eligible":
            missing.append(dir_machine)
            continue
        agent_path = machine_dir / "state" / "agent.json"
        if not agent_path.exists():
            missing.append(dir_machine)
            continue
        try:
            agent_doc = read_json(agent_path)
            agent = agent_doc.get("agent") if isinstance(agent_doc, dict) else None
        except (OSError, ValueError):
            missing.append(dir_machine)
            continue
        if not isinstance(agent, dict):
            missing.append(dir_machine)
            continue
        if agent.get("machine_name") != dir_machine:
            missing.append(dir_machine)
            continue
        if agent.get("registration_generation") != reg["generation"]:
            missing.append(dir_machine)
            continue
        heartbeat_at = agent.get("heartbeat_at")
        interval = agent.get("heartbeat_interval_seconds", 10.0)
        valid_interval = (
            type(interval) in {int, float}
            and math.isfinite(float(interval))
            and 0.0 < float(interval) <= _MAX_HEARTBEAT_INTERVAL_SECONDS
        )
        is_fresh = False
        if isinstance(heartbeat_at, str) and valid_interval:
            try:
                parsed = datetime.fromisoformat(heartbeat_at.replace("Z", "+00:00"))
                if parsed.tzinfo is not None:
                    now = datetime.now(timezone.utc)
                    elapsed = (now - parsed.astimezone(timezone.utc)).total_seconds()
                    is_fresh = -skew_allowance <= elapsed <= 3.0 * float(interval)
            except (ValueError, TypeError):
                is_fresh = False
        caps = agent.get("writer_capabilities")
        has_cap = isinstance(caps, list) and RANKED_QUEUE_CAPABILITY in caps
        if not is_fresh or not has_cap:
            missing.append(dir_machine)
    return sorted(set(missing))


def _scan_live_non_terminal_tasks(root: Path) -> list[TaskRecord]:
    # QQTOOLS-COMPAT-0037: Decode live cursor_v1 Tasks exclusively during L1 ranked-queue-v1 activation.
    tasks_dir = shared_paths(root)["tasks"]
    live: list[TaskRecord] = []
    if not tasks_dir.exists():
        return live
    for entry in sorted(tasks_dir.iterdir()):
        if not entry.is_file() or not entry.name.endswith(".json"):
            continue
        task = TaskRecord.from_dict(read_json(entry), allow_legacy_non_terminal=True)
        if task.state.get("projection") not in TERMINAL_TASK_PHASES:
            live.append(task)
    return live


def _convert_legacy_task_to_ranked(task: TaskRecord, queue_rank: int) -> TaskRecord:
    if task.is_ranked_queue:
        return task
    assert task.placement_policy is not None
    home = task.placement_policy["home_machine"]
    if task.group_name is not None and task.placement_policy.get("sharing_mode") == "spillover":
        fallback = task.placement_policy.get("fallback_constraint", "group")
        if fallback == "group":
            placement = {"mode": "group", "machines": []}
        elif isinstance(fallback, list):
            placement = {"mode": "machines", "machines": sorted({home, *fallback})}
        else:
            placement = {"mode": "machines", "machines": [home]}
    else:
        placement = {"mode": "machines", "machines": [home]}

    now = utc_now()
    return TaskRecord(
        task_id=task.task_id,
        group_name=task.group_name,
        group_membership_sequence=task.group_membership_sequence,
        submission_operation_id=task.submission_operation_id,
        name=task.name,
        depends_on_task_ids=list(task.depends_on_task_ids),
        ready_generation=max(task.ready_generation, 0) + 1,
        spec=task.spec,
        placement_policy=None,
        placement_runtime=None,
        placement=placement,
        scheduling={
            "queue_rank": int(queue_rank),
            "paused": False,
            "paused_at": None,
            "gather": None,
        },
        state=dict(task.state),
        control=dict(task.control),
        attempt_control=dict(task.attempt_control),
        claim_control=dict(task.claim_control),
        meta={
            **task.meta,
            "revision": int(task.meta["revision"]) + 1,
            "updated_at": now,
        },
    )


def _collect_migrated_claims(tasks: list[TaskRecord]) -> list[dict[str, Any]]:
    claims_by_task: dict[str, dict[str, Any]] = {}
    for task in tasks:
        claim = task.claim_control.get("active_claim")
        if not isinstance(claim, dict):
            continue
        origin = claim.get("queue_origin")
        if origin not in {"home", "shared"}:
            continue
        entry = _validate_migrated_claim_entry(
            {
                "task_id": task.task_id,
                "attempt_id": claim.get("attempt_id"),
                "reservation_id": claim.get("reservation_id"),
                "fencing_token": claim.get("fencing_token"),
                "queue_origin": origin,
            },
            context=f"Task {task.task_id!r} active_claim",
        )
        claims_by_task[task.task_id] = entry
    return [claims_by_task[tid] for tid in sorted(claims_by_task)]


def _merge_migrated_claims(
    existing: list[dict[str, Any]],
    discovered: list[dict[str, Any]],
    *,
    context: str,
) -> list[dict[str, Any]]:
    by_task: dict[str, dict[str, Any]] = {}
    for raw in existing:
        entry = _validate_migrated_claim_entry(raw, context=context)
        prev = by_task.get(entry["task_id"])
        if prev is not None and prev != entry:
            raise RuntimeError(f"Conflicting migrated claim provenance for Task {entry['task_id']!r} in {context}.")
        by_task[entry["task_id"]] = entry
    for raw in discovered:
        entry = _validate_migrated_claim_entry(raw, context=context)
        by_task.setdefault(entry["task_id"], entry)
    return [by_task[tid] for tid in sorted(by_task)]


def _record_rank_assignment(
    rank_map: dict[str, int],
    rank_owners: dict[int, str],
    task_id: str,
    rank: int,
    *,
    context: str,
) -> None:
    try:
        validate_identifier(task_id, "task_id")
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"Invalid Task identifier {task_id!r} in {context}: {exc}") from exc
    if type(rank) is not int:
        raise RuntimeError(f"Invalid non-integer queue_rank {rank!r} for Task {task_id!r} in {context}.")
    existing_rank = rank_map.get(task_id)
    if existing_rank is not None and existing_rank != rank:
        raise RuntimeError(
            f"Conflicting rank assignments for Task {task_id!r} in {context}: {existing_rank} vs {rank}."
        )
    existing_owner = rank_owners.get(rank)
    if existing_owner is not None and existing_owner != task_id:
        raise RuntimeError(
            f"Duplicate queue_rank {rank} assigned to both {existing_owner!r} and {task_id!r} in {context}."
        )
    rank_map[task_id] = rank
    rank_owners[rank] = task_id


def _validate_submission_for_activation(
    sdoc: Any,
    sub_file: Path,
) -> tuple[dict[str, Any], str, list[str], dict[str, Any] | None, list[int] | None]:
    """Validate a Submission record during activation or recovery, rejecting partial/malformed rank blocks (P1-5)."""
    if not isinstance(sdoc, dict) or not isinstance(sdoc.get("submission"), dict):
        raise RuntimeError(f"Corrupt submission envelope at {sub_file}.")
    sub = sdoc["submission"]
    state = sub.get("state")
    if type(state) is not str or state not in _VALID_SUBMISSION_STATES:
        raise RuntimeError(f"Invalid submission state {state!r} in {sub_file}.")
    if sub.get("kind") == "offline_admission_baseline" and state == "committed":
        return sub, state, [], None, None

    ctx = sub.get("resolved_context")
    raw_tids: Any = None
    if isinstance(ctx, dict) and "task_ids" in ctx:
        raw_tids = ctx.get("task_ids")
    elif "task_ids" in sub:
        raw_tids = sub.get("task_ids")

    task_ids: list[str] = []
    if state in {"preparing", "committing"}:
        if not isinstance(ctx, dict) or not isinstance(raw_tids, list) or not raw_tids:
            raise RuntimeError(f"Submission {sub_file} in state {state!r} is missing valid resolved_context.task_ids.")
    if raw_tids is not None:
        if not isinstance(raw_tids, list) or not raw_tids:
            raise RuntimeError(f"Submission {sub_file} has invalid task_ids.")
        for idx, tid in enumerate(raw_tids):
            try:
                validate_identifier(tid, f"task_ids[{idx}]")
            except (TypeError, ValueError) as exc:
                raise RuntimeError(f"Submission {sub_file} has invalid task_ids[{idx}]: {exc}") from exc
            task_ids.append(tid)
        if len(set(task_ids)) != len(task_ids):
            raise RuntimeError(f"Submission {sub_file} has duplicate task_ids.")

    has_plan = "commit_plan" in sub
    plan = sub.get("commit_plan")
    if state in {"preparing", "committing"}:
        if (
            not isinstance(plan, dict)
            or not _REQUIRED_COMMIT_PLAN_KEYS.issubset(plan)
            or not set(plan).issubset(_ALLOWED_COMMIT_PLAN_KEYS)
        ):
            raise RuntimeError(f"Submission {sub_file} in state {state!r} has missing or invalid commit_plan.")
    elif has_plan and (not isinstance(plan, dict) or not set(plan).issubset(_ALLOWED_COMMIT_PLAN_KEYS)):
        raise RuntimeError(f"Submission {sub_file} has malformed commit_plan.")

    alloc: Any = plan.get("allocated_ranks") if isinstance(plan, dict) else None
    if alloc is None and "allocated_ranks" in sub:
        alloc = sub.get("allocated_ranks")
    validated_alloc: list[int] | None = None
    if alloc is not None:
        if not isinstance(alloc, list) or not alloc or any(type(item) is not int for item in alloc):
            raise RuntimeError(f"Submission {sub_file} has malformed allocated_ranks.")
        if len(set(alloc)) != len(alloc):
            raise RuntimeError(f"Submission {sub_file} has duplicate ranks in allocated_ranks.")
        if task_ids and len(alloc) != len(task_ids):
            raise RuntimeError(
                f"Submission {sub_file} allocated_ranks length ({len(alloc)}) does not match task_ids ({len(task_ids)})."
            )
        validated_alloc = list(alloc)

    return sub, state, task_ids, plan if isinstance(plan, dict) else None, validated_alloc


def _reconstruct_assigned_ranks(root: Path) -> tuple[dict[str, int], dict[int, str], int]:
    """Scan all already-converted ranked Tasks and reserved Submission rank blocks under schema_lock."""
    from ..rank_authority import rank_authority_path, read_rank_authority

    rank_map: dict[str, int] = {}
    rank_owners: dict[int, str] = {}
    max_existing = 0
    tasks_dir = shared_paths(root)["tasks"]
    if tasks_dir.exists():
        for entry in sorted(tasks_dir.iterdir()):
            if not entry.is_file() or not entry.name.endswith(".json"):
                continue
            try:
                task = TaskRecord.from_dict(read_json(entry), allow_legacy_non_terminal=True)
            except (OSError, ValueError) as exc:
                raise RuntimeError(f"Cannot reconstruct assigned ranks: unreadable Task {entry}: {exc}") from exc
            if task.is_ranked_queue:
                if type(task.queue_rank) is not int:
                    raise RuntimeError(f"Cannot reconstruct assigned ranks: invalid queue_rank in Task {entry}.")
                _record_rank_assignment(rank_map, rank_owners, task.task_id, task.queue_rank, context=f"Task {entry}")
                max_existing = max(max_existing, task.queue_rank)
    subs_dir = shared_paths(root)["submissions"]
    if subs_dir.exists():
        for sub_file in sorted(subs_dir.iterdir()):
            if not sub_file.is_file() or not sub_file.name.endswith(".json"):
                continue
            try:
                sdoc = read_json(sub_file)
            except (OSError, ValueError) as exc:
                raise RuntimeError(
                    f"Cannot reconstruct assigned ranks: unreadable submission {sub_file}: {exc}"
                ) from exc
            _sub, sub_state, t_ids, _plan, alloc = _validate_submission_for_activation(sdoc, sub_file)
            if sub_state not in {"preparing", "committing", "committed"} or alloc is None:
                continue
            for item in alloc:
                max_existing = max(max_existing, item)
            if t_ids:
                for tid, rval in zip(t_ids, alloc, strict=True):
                    _record_rank_assignment(rank_map, rank_owners, tid, rval, context=f"Submission {sub_file}")
    ra_path = rank_authority_path(root)
    if ra_path.exists():
        try:
            ra = read_rank_authority(type("_Cfg", (), {"shared_root": root})())
            max_existing = max(max_existing, int(ra["max_rank"]))
        except (OSError, ValueError):
            pass
    return rank_map, rank_owners, max_existing


def _write_schema_capabilities(cfg: object, schema: dict[str, Any], capabilities: list[str]) -> dict[str, Any]:
    updated = {**schema, "required_capabilities": sorted(set(capabilities))}
    atomic_replace(schema_version_path(cfg), {"schema": updated})
    return updated


def activate_ranked_queue(
    cfg: object,
    *,
    allow_offer_after: bool = False,
    resume_only: bool | None = None,
    expected_project_id: str | None = None,
    after_fence_hook: Callable[[], None] | None = None,
    before_journal_complete_hook: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Activate ranked-queue-v1 (or crash-recover an interrupted activation) under exclusive schema_lock."""
    from ..admission_contexts import AdminRecoveryContext, LockedMutationContext, ProjectReadContext, WriteHandle

    if isinstance(cfg, (ProjectReadContext, WriteHandle, LockedMutationContext)):
        raise TypeError(
            "activate_ranked_queue requires AdminRecoveryContext or RootConfig; "
            f"ordinary {type(cfg).__name__} cannot fall back to admin recovery."
        )
    if isinstance(cfg, AdminRecoveryContext):
        if expected_project_id is not None and expected_project_id != cfg.expected_project_id:
            raise ValueError(
                f"expected_project_id {expected_project_id!r} conflicts with "
                f"AdminRecoveryContext.expected_project_id {cfg.expected_project_id!r}."
            )
        if cfg.resume_only and resume_only is False:
            raise ValueError("Cannot override AdminRecoveryContext.resume_only=True with resume_only=False.")
        expected_project_id = cfg.expected_project_id
        effective_resume_only = cfg.resume_only if resume_only is None else resume_only
        cfg = cfg.config
    else:
        effective_resume_only = bool(resume_only) if resume_only is not None else False

    root = cfg.shared_root
    with schema_lock(root):
        if expected_project_id is not None:
            from ..project_activation import read_project_id

            actual_pid = read_project_id(root)
            if actual_pid != expected_project_id:
                raise RuntimeError(
                    f"Project identity mismatch for {root}: expected {expected_project_id!r}, got {actual_pid!r}."
                )
        schema = read_project_schema(cfg)
        state = validate_project_schema_for_activation(schema)
        journal_file = activation_journal_path(root)
        if state == "ranked":
            # Idempotent post-swap finalization (P0-6): if a previous activation crashed
            # after swapping schema.json to ranked-queue-v1 and before marking the
            # journal completed, finalize provenance and journal state cleanly.
            if journal_file.exists():
                try:
                    raw_j = read_json(journal_file)
                    jdoc = raw_j.get("ranked_queue_activation") if isinstance(raw_j, dict) else None
                except (OSError, ValueError):
                    jdoc = None
                if isinstance(jdoc, dict) and jdoc.get("state") == "activating":
                    raw_mc = jdoc.get("migrated_claims")
                    if isinstance(raw_mc, list):
                        _persist_migrated_claims_provenance(root, raw_mc)
                    atomic_replace(
                        journal_file,
                        {
                            "ranked_queue_activation": {
                                **jdoc,
                                "state": "completed",
                                "completed_at": utc_now(),
                            }
                        },
                    )
            return {
                "status": "already_active",
                "scheduling_model": "ranked_queue_v1",
                "converted_tasks": 0,
            }
        if state == "legacy" and effective_resume_only:
            return {
                "status": "not_activating",
                "scheduling_model": "cursor_v1",
                "converted_tasks": 0,
            }

        rank_map: dict[str, int] = {}
        rank_owners: dict[int, str] = {}
        migrated_claims: list[dict[str, Any]] = []

        if state == "legacy":
            missing_peers = _verify_active_peers_ranked_capable(cfg)
            if missing_peers:
                raise RuntimeError(
                    "Cannot activate ranked-queue-v1 while active/eligible registered peers lack "
                    f"fresh {RANKED_QUEUE_CAPABILITY!r}: {', '.join(missing_peers)}. "
                    "Upgrade and restart (or retire) those agents first."
                )

            live_tasks = _scan_live_non_terminal_tasks(root)
            migrated_claims = _collect_migrated_claims(live_tasks)
            offer_after_tasks = [
                t.task_id
                for t in live_tasks
                if not t.is_ranked_queue
                and t.placement_policy is not None
                and isinstance(t.placement_policy.get("offer_after_seconds"), int)
                and t.placement_policy["offer_after_seconds"] > 0
            ]
            from ..ready_v3 import MAX_SUBSETS_PER_OWNER, bucket_address_for_task

            subs_dir = shared_paths(root)["submissions"]
            sub_offer_after: list[str] = []
            inflight_sub_task_ids: list[str] = []
            if subs_dir.exists():
                for sub_file in sorted(subs_dir.iterdir()):
                    if not sub_file.is_file() or not sub_file.name.endswith(".json"):
                        continue
                    try:
                        sdoc = read_json(sub_file)
                    except (OSError, ValueError) as exc:
                        raise RuntimeError(
                            f"Cannot activate ranked-queue-v1: unreadable submission {sub_file}: {exc}"
                        ) from exc
                    sub, sub_state, t_ids, _plan, _alloc = _validate_submission_for_activation(sdoc, sub_file)
                    if sub_state not in {"preparing", "committing"}:
                        continue
                    inflight_sub_task_ids.extend(t_ids)
                    for spec_item in (sub.get("resolved_context") or {}).get("task_specs") or []:
                        if (
                            isinstance(spec_item, dict)
                            and isinstance(spec_item.get("offer_after_seconds"), int)
                            and spec_item["offer_after_seconds"] > 0
                        ):
                            sub_offer_after.append(str(spec_item.get("task_id") or sub_file.stem))
            all_offer_after = sorted(set(offer_after_tasks) | set(sub_offer_after))
            if all_offer_after and not allow_offer_after:
                raise RuntimeError(
                    "Cannot activate ranked-queue-v1 while live Tasks or in-flight submissions have offer_after > 0: "
                    f"{', '.join(all_offer_after)}. Drain them first or pass --allow-offer-after."
                )

            planned_subsets_by_owner: dict[str, set[str]] = {}
            for idx_t, t_item in enumerate(live_tasks):
                converted_preview = _convert_legacy_task_to_ranked(t_item, idx_t + 1)
                addr = bucket_address_for_task(converted_preview)
                if addr.eligibility_key.startswith("subset."):
                    planned_subsets_by_owner.setdefault(addr.owner_key, set()).add(addr.eligibility_key)
            for owner_key, sub_keys in planned_subsets_by_owner.items():
                if len(sub_keys) > MAX_SUBSETS_PER_OWNER:
                    raise RuntimeError(
                        f"Cannot activate ranked-queue-v1: owner {owner_key!r} has {len(sub_keys)} distinct "
                        f"machine subsets, exceeding MAX_SUBSETS_PER_OWNER ({MAX_SUBSETS_PER_OWNER})."
                    )

            ordered_live = sorted(live_tasks, key=lambda t: (str(t.meta.get("created_at") or ""), t.task_id))
            for idx, task in enumerate(ordered_live):
                _record_rank_assignment(rank_map, rank_owners, task.task_id, idx + 1, context="activation_plan")
            next_sub_rank = len(ordered_live) + 1
            for tid in inflight_sub_task_ids:
                if tid not in rank_map:
                    _record_rank_assignment(rank_map, rank_owners, tid, next_sub_rank, context="activation_plan")
                    next_sub_rank += 1
            max_rank = max(rank_map.values(), default=0)
            started_at = utc_now()

            journal_doc = {
                "ranked_queue_activation": {
                    "schema_version": ACTIVATION_JOURNAL_VERSION,
                    "state": "activating",
                    "started_at": started_at,
                    "completed_at": None,
                    "min_rank": 0,
                    "max_rank": max_rank,
                    "task_ranks": rank_map,
                    "migrated_claims": migrated_claims,
                }
            }
            atomic_replace(journal_file, journal_doc)

            # Fence-first: write ranked-queue-activating-v1 BEFORE mutating any live Task or Submission!
            existing_caps = [c for c in schema.get("required_capabilities", []) if c != RANKED_QUEUE_CAPABILITY]
            schema = _write_schema_capabilities(cfg, schema, [*existing_caps, RANKED_QUEUE_ACTIVATING_FENCE])

            if after_fence_hook is not None:
                after_fence_hook()
        else:
            started_at = utc_now()
            if journal_file.exists():
                try:
                    raw_journal = read_json(journal_file)
                except (OSError, ValueError) as exc:
                    raise RuntimeError(
                        f"Cannot recover ranked-queue-v1 activation: unreadable journal {journal_file}: {exc}"
                    ) from exc
                jdoc = raw_journal.get("ranked_queue_activation") if isinstance(raw_journal, dict) else None
                if (
                    not isinstance(jdoc, dict)
                    or jdoc.get("state") not in {"activating", "completed"}
                    or not isinstance(jdoc.get("task_ranks"), dict)
                ):
                    raise RuntimeError(f"Cannot recover ranked-queue-v1 activation: corrupt journal {journal_file}.")
                if isinstance(jdoc.get("started_at"), str):
                    started_at = jdoc["started_at"]
                for k, v in jdoc["task_ranks"].items():
                    _record_rank_assignment(rank_map, rank_owners, k, v, context=str(journal_file))
                raw_mc = jdoc.get("migrated_claims")
                if raw_mc is not None:
                    if not isinstance(raw_mc, list):
                        raise RuntimeError(
                            f"Cannot recover ranked-queue-v1 activation: invalid migrated_claims in {journal_file}."
                        )
                    migrated_claims = [_validate_migrated_claim_entry(c, context=str(journal_file)) for c in raw_mc]
            else:
                # Reconstruct rank assignments from already converted Tasks, Submissions, and rank authority (S8)
                rank_map, rank_owners, max_existing = _reconstruct_assigned_ranks(root)
                live_scan = _scan_live_non_terminal_tasks(root)
                migrated_claims = _collect_migrated_claims(live_scan)
                atomic_replace(
                    journal_file,
                    {
                        "ranked_queue_activation": {
                            "schema_version": ACTIVATION_JOURNAL_VERSION,
                            "state": "activating",
                            "started_at": started_at,
                            "completed_at": None,
                            "min_rank": 0,
                            "max_rank": max_existing,
                            "task_ranks": rank_map,
                            "migrated_claims": migrated_claims,
                        }
                    },
                )

        # Convert all live non-terminal Tasks; leave historical terminal Tasks untouched!
        live_tasks = _scan_live_non_terminal_tasks(root)
        migrated_claims = _merge_migrated_claims(
            migrated_claims,
            _collect_migrated_claims(live_tasks),
            context="ranked_queue_activation",
        )
        # Ensure next_rank strictly exceeds all assigned/existing ranks and verify zero assignment conflicts (P1-5)
        reconstructed_map, _reconstructed_owners, existing_max = _reconstruct_assigned_ranks(root)
        for k, v in reconstructed_map.items():
            _record_rank_assignment(rank_map, rank_owners, k, v, context="ranked_queue_activation_reconcile")
        next_rank = max([*rank_map.values(), existing_max, 0]) + 1
        converted_count = 0
        max_assigned = max([*rank_map.values(), existing_max, 0])

        # Idempotently attach planned allocated_ranks to unfinished preparing/committing submissions AFTER fence
        subs_dir = shared_paths(root)["submissions"]
        if subs_dir.exists():
            for sub_file in sorted(subs_dir.iterdir()):
                if not sub_file.is_file() or not sub_file.name.endswith(".json"):
                    continue
                try:
                    sdoc = read_json(sub_file)
                except (OSError, ValueError) as exc:
                    raise RuntimeError(
                        f"Cannot recover ranked-queue-v1 activation: unreadable submission {sub_file}: {exc}"
                    ) from exc
                _sub, sub_state, t_ids, plan, existing_alloc = _validate_submission_for_activation(sdoc, sub_file)
                if sub_state not in {"preparing", "committing"}:
                    continue
                assert plan is not None
                if existing_alloc is not None:
                    for tid, rval in zip(t_ids, existing_alloc, strict=True):
                        _record_rank_assignment(rank_map, rank_owners, tid, rval, context=str(sub_file))
                        max_assigned = max(max_assigned, rval)
                    next_rank = max(next_rank, max_assigned + 1)
                else:
                    sub_ranks: list[int] = []
                    for tid in t_ids:
                        if tid in rank_map:
                            assigned = rank_map[tid]
                        else:
                            assigned = next_rank
                            next_rank += 1
                            _record_rank_assignment(rank_map, rank_owners, tid, assigned, context=str(sub_file))
                        sub_ranks.append(assigned)
                        max_assigned = max(max_assigned, assigned)
                    plan["allocated_ranks"] = sub_ranks
                    atomic_replace(sub_file, sdoc)

        for task in sorted(live_tasks, key=lambda t: (str(t.meta.get("created_at") or ""), t.task_id)):
            if task.is_ranked_queue:
                if task.queue_rank is not None:
                    _record_rank_assignment(
                        rank_map, rank_owners, task.task_id, int(task.queue_rank), context=f"Task {task.task_id!r}"
                    )
                    max_assigned = max(max_assigned, int(task.queue_rank))
                    next_rank = max(next_rank, max_assigned + 1)
                continue
            assigned_rank = rank_map.get(task.task_id)
            if assigned_rank is None:
                assigned_rank = next_rank
                next_rank += 1
                _record_rank_assignment(
                    rank_map, rank_owners, task.task_id, assigned_rank, context=f"Task {task.task_id!r}"
                )
            max_assigned = max(max_assigned, assigned_rank)
            converted = _convert_legacy_task_to_ranked(task, assigned_rank)
            atomic_replace(task_path(root, converted.task_id), converted.to_dict(), verify_inode=False)
            converted_count += 1

        initialize_rank_authority(cfg, min_rank=0, max_rank=max_assigned, revision=1)
        rebuild_ready_v3(cfg, hold_schema_lock=False)

        from ..project_activation import project_activation_transaction, read_project_activation

        if (shared_paths(root)["project"] / "identity.json").exists() and read_project_activation(root) is None:
            with project_activation_transaction(cfg, "ranked_queue_activation"):
                pass

        # Durably publish compact per-Task migrated-claim provenance BEFORE final schema swap (P0-6)
        _persist_migrated_claims_provenance(root, migrated_claims)

        # Final atomic swap: ranked-queue-activating-v1 -> ranked-queue-v1
        final_caps = [
            c
            for c in schema.get("required_capabilities", [])
            if c not in {RANKED_QUEUE_ACTIVATING_FENCE, RANKED_QUEUE_CAPABILITY}
        ]
        _write_schema_capabilities(cfg, schema, [*final_caps, RANKED_QUEUE_CAPABILITY])

        if before_journal_complete_hook is not None:
            before_journal_complete_hook()

        atomic_replace(
            journal_file,
            {
                "ranked_queue_activation": {
                    "schema_version": ACTIVATION_JOURNAL_VERSION,
                    "state": "completed",
                    "started_at": started_at,
                    "completed_at": utc_now(),
                    "min_rank": 0,
                    "max_rank": max_assigned,
                    "task_ranks": rank_map,
                    "migrated_claims": migrated_claims,
                }
            },
        )
        return {
            "status": "activated",
            "scheduling_model": "ranked_queue_v1",
            "converted_tasks": converted_count,
            "max_rank": max_assigned,
        }


__all__ = [
    "ACTIVATION_JOURNAL_VERSION",
    "MIGRATED_CLAIM_PROVENANCE_VERSION",
    "activate_ranked_queue",
    "activation_journal_path",
    "migrated_claim_provenance_path",
]
