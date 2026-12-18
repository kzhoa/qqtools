"""Truth-derived qexp projections."""

from __future__ import annotations

import base64
import json
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .agent.bindings import ProjectBinding
from .agent.context import MachineRuntime
from .config_types import RootConfig
from .prelaunch_observation import observe_prelaunch, observe_task_prelaunch
from .progress_selection import select_progress_protocol, selected_progress_observation
from .runtime import group_working_set
from .runtime.dependencies import DependencyObservation, dependency_gate
from .runtime.group_namespace import GroupNotPublished, iter_published_groups, read_group
from .runtime.locks import schema_reader_lock, shared
from .runtime.machine_resource_observation import observe_machine_resources
from .runtime.observation.api import read_dashboard_summary as read_dashboard_summary
from .runtime.observation.projection import is_committed, observation_lock_path
from .runtime.ownership_observation import observe_claim_ownership
from .runtime.paths import attempt_path, shared_log_path, shared_paths, submission_path
from .runtime.placement import TaskPlacement
from .runtime.progress_types import ProgressObservation
from .runtime.records import AttemptRecord, TaskRecord, normalize_group_record, validate_group_name
from .runtime.resources.reservations import reservation_snapshot
from .runtime.store import bounded_json_files, iter_json, read_json
from .runtime.supersession import has_superseded_ownership
from .runtime.tasks import load_task
from .task_list_observation import enrich_task_rows
from .task_scheduling_readiness import TaskSchedulingObserver

_TERMINAL_PHASES = frozenset({"succeeded", "failed", "cancelled"})
_GROUP_CURSOR_FIELDS = frozenset({"v", "after", "all_groups", "dispatch", "worker_state", "attention"})
_GROUP_CURSOR_VERSION = 2


class CurrentObservationError(RuntimeError):
    """Raised when a selected current Attempt is malformed or unreadable."""


class GroupPageArgumentError(ValueError):
    """Raised for invalid Group page arguments or cursors."""


def _load_observation_task(cfg: RootConfig, task_id: str) -> TaskRecord:
    """Load Task truth while translating malformed records to observation errors."""
    try:
        task = load_task(cfg, task_id)
        if not is_committed(cfg, task):
            raise FileNotFoundError(f"Task {task_id!r} is not committed.")
        return task
    except FileNotFoundError:
        raise
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        raise CurrentObservationError(f"Task {task_id!r} is malformed or unreadable.") from exc


def _task_selection_signature(task: TaskRecord) -> tuple[Any, ...]:
    """Return the Task fields that fence one current observation selection."""
    claim = task.claim_control.get("active_claim") or {}
    return (
        task.meta.get("revision"),
        task.state.get("projection"),
        task.attempt_control.get("current_attempt_id"),
        task.attempt_control.get("current_attempt_number"),
        claim.get("attempt_id"),
        claim.get("attempt_number"),
        claim.get("fencing_token"),
        claim.get("machine_name"),
    )


def _unavailable_current_view(task: TaskRecord, reason: str) -> dict[str, Any]:
    """Build an explicit frame when a Task transition prevents selection."""
    revision = task.meta.get("revision")
    progress: ProgressObservation = {
        "status": "unavailable",
        "observation_state": "unavailable",
        "reason": "identity_mismatch",
    }
    progress_extended = {
        "status": "unavailable",
        "observation_state": "unavailable",
        "reason": "identity_mismatch",
    }
    progress_scoped = {
        "status": "unavailable",
        "observation_state": "unavailable",
        "reason": "identity_mismatch",
    }
    return {
        "task_id": task.task_id,
        "name": task.name,
        "phase": task.state["projection"],
        "reason": task.state.get("reason"),
        "revision": revision,
        "terminal": task.state["projection"] in _TERMINAL_PHASES,
        "observation_state": "unavailable",
        "observation_reason": reason,
        "selected_attempt": None,
        "progress": progress,
        "progress_extended": progress_extended,
        "progress_scoped": progress_scoped,
        "selected_progress_version": None,
        "selected_progress_protocol_version": None,
        "reporting_policy": {"state": "unknown", "reason": "policy_not_collected"},
        "exit_code": None,
    }


def _inspect_progress_candidates(
    cfg: RootConfig,
    task: TaskRecord,
    *,
    attempt: AttemptRecord | None = None,
) -> tuple[ProgressObservation, dict[str, Any], int | None, dict[str, Any], int | None, dict[str, Any]]:
    """Collect one bounded progress row and select the current v3 observation."""
    row = _task_view(task)
    enriched = enrich_task_rows(cfg, (task,), (row,), ("overall-progress", "activity"))[0]
    progress = enriched.get("progress")
    progress_extended = enriched.get("progress_extended")
    progress_scoped = enriched.get("progress_scoped")
    if not isinstance(progress, dict):
        progress = {"status": "unavailable", "observation_state": "unavailable", "reason": "unknown"}
    if not isinstance(progress_extended, dict):
        progress_extended = {
            "status": "unavailable",
            "observation_state": "unavailable",
            "reason": "unknown",
        }
    if not isinstance(progress_scoped, dict):
        progress_scoped = {
            "status": "unavailable",
            "observation_state": "unavailable",
            "reason": "unknown",
        }
    expected_attempt_id = attempt.attempt_id if attempt is not None else task.attempt_control.get("current_attempt_id")
    expected_attempt_number = (
        attempt.attempt_number if attempt is not None else task.attempt_control.get("current_attempt_number")
    )
    selected_version = select_progress_protocol(
        progress,
        progress_extended,
        progress_scoped,
        attempt_id=expected_attempt_id,
        attempt_number=expected_attempt_number,
    )
    policy = enriched.get("reporting_policy")
    if not isinstance(policy, dict):
        policy = {"state": "unknown", "reason": "policy_not_collected"}
    return progress, progress_extended, None, progress_scoped, selected_version, policy


def _read_current_attempt(cfg: RootConfig, task: TaskRecord) -> tuple[AttemptRecord | None, str | None]:
    """Read the one Attempt permitted by Task truth, without history enumeration."""
    projection = task.state.get("projection")
    current_id = task.attempt_control.get("current_attempt_id")
    current_number = task.attempt_control.get("current_attempt_number")
    reason = task.state.get("reason")

    if projection == "queued" and current_id is None:
        return None, None
    if (
        current_id is None
        and projection not in _TERMINAL_PHASES
        and not (projection == "blocked" and reason == "orphaned_attempt_requires_recovery")
    ):
        return None, "identity_mismatch"
    if type(current_number) is not int or current_number < 1:
        return None, "identity_mismatch"

    path = attempt_path(cfg.shared_root, task.task_id, current_number)
    try:
        attempt = AttemptRecord.from_dict(read_json(path))
    except FileNotFoundError as exc:
        raise CurrentObservationError(
            f"selected Attempt {task.task_id!r} number {current_number} was not found."
        ) from exc
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        raise CurrentObservationError(
            f"selected Attempt {task.task_id!r} number {current_number} is malformed or unreadable."
        ) from exc

    if attempt.task_id != task.task_id or attempt.attempt_number != current_number:
        raise CurrentObservationError(
            f"selected Attempt {task.task_id!r} number {current_number} has mismatched identity."
        )
    if current_id is not None and attempt.attempt_id != current_id:
        raise CurrentObservationError(f"selected Attempt {task.task_id!r} does not match current_attempt_id.")

    if projection == "running":
        claim = task.claim_control.get("active_claim") or {}
        if (
            current_id is None
            or attempt.attempt_id != current_id
            or attempt.phase not in {"claimed", "starting", "running"}
            or claim.get("attempt_id") != attempt.attempt_id
            or claim.get("attempt_number") != attempt.attempt_number
            or claim.get("fencing_token") != attempt.current_fencing_token
            or claim.get("machine_name") != attempt.machine_name
        ):
            raise CurrentObservationError(
                f"running Task {task.task_id!r} has inconsistent active claim or Attempt identity."
            )
    elif projection in _TERMINAL_PHASES:
        if attempt.phase != projection and not (
            projection == "cancelled" and has_superseded_ownership(cfg.shared_root, task, attempt)
        ):
            raise CurrentObservationError(f"terminal Task {task.task_id!r} does not match its preserved Attempt.")
    elif projection == "blocked":
        if current_id is None and attempt.phase != "orphaned":
            return None, "identity_mismatch"
        if attempt.phase not in {"claimed", "starting", "running", "orphaned"}:
            return None, "identity_mismatch"
    elif projection == "queued":
        if attempt.phase not in {"claimed", "starting", "running"}:
            return None, "identity_mismatch"
    else:
        return None, "identity_mismatch"
    return attempt, None


def _selected_attempt_view(cfg: RootConfig, task: TaskRecord, attempt: AttemptRecord) -> dict[str, Any]:
    """Return the compact Attempt descriptor used by both continuous viewers."""
    process = attempt.process
    if not isinstance(process, dict):
        raise CurrentObservationError(f"Attempt {attempt.attempt_id!r} process data is malformed.")
    references = process.get("log_references")
    if references is None:
        references = []
    if not isinstance(references, list):
        raise CurrentObservationError(f"Attempt {attempt.attempt_id!r} log references are malformed.")
    if references:
        reference = references[0]
        if not isinstance(reference, str) or not reference or "\x00" in reference:
            raise CurrentObservationError(f"Attempt {attempt.attempt_id!r} has an invalid log reference.")
        log_path = Path(reference)
    else:
        log_path = shared_log_path(cfg.shared_root, task.task_id, attempt.attempt_id)
    return {
        "attempt_id": attempt.attempt_id,
        "attempt_number": attempt.attempt_number,
        "phase": attempt.phase,
        "machine_name": attempt.machine_name,
        "log_path": str(log_path),
    }


def inspect_current_task(cfg: RootConfig, task_id: str) -> dict[str, Any]:
    """Collect one bounded, identity-checked current Task observation."""
    task = _load_observation_task(cfg, task_id)
    first_signature = _task_selection_signature(task)
    try:
        attempt, selection_reason = _read_current_attempt(cfg, task)
    except CurrentObservationError:
        latest_task = _load_observation_task(cfg, task_id)
        if _task_selection_signature(latest_task) != first_signature:
            return _unavailable_current_view(latest_task, "concurrent_transition")
        raise
    try:
        latest_task = _load_observation_task(cfg, task_id)
    except FileNotFoundError:
        raise
    if _task_selection_signature(latest_task) != first_signature:
        return _unavailable_current_view(latest_task, "concurrent_transition")
    if attempt is None:
        if selection_reason == "identity_mismatch":
            progress: ProgressObservation = {
                "status": "unavailable",
                "observation_state": "unavailable",
                "reason": "identity_mismatch",
            }
            progress_extended = {
                "status": "unavailable",
                "observation_state": "unavailable",
                "reason": "identity_mismatch",
            }
            progress_scoped = {
                "status": "unavailable",
                "observation_state": "unavailable",
                "reason": "identity_mismatch",
            }
            legacy_version = None
            selected_version = None
            policy = {"state": "unknown", "reason": "policy_not_collected"}
        else:
            (
                progress,
                progress_extended,
                legacy_version,
                progress_scoped,
                selected_version,
                policy,
            ) = _inspect_progress_candidates(cfg, latest_task)
        observation = selected_progress_observation(
            progress,
            progress_extended,
            progress_scoped,
            selected_version,
            attempt_id=latest_task.attempt_control.get("current_attempt_id"),
            attempt_number=latest_task.attempt_control.get("current_attempt_number"),
        )
        if observation is None:
            observation = {"observation_state": "unavailable", "reason": "unknown"}
        view = {
            "task_id": latest_task.task_id,
            "name": latest_task.name,
            "phase": latest_task.state["projection"],
            "reason": latest_task.state.get("reason"),
            "revision": latest_task.meta.get("revision"),
            "terminal": latest_task.state["projection"] in _TERMINAL_PHASES,
            "observation_state": observation["observation_state"],
            "observation_reason": observation.get("reason"),
            "selected_attempt": None,
            "progress": progress,
            "progress_extended": progress_extended,
            "progress_scoped": progress_scoped,
            "selected_progress_version": legacy_version,
            "selected_progress_protocol_version": selected_version,
            "reporting_policy": policy,
            "exit_code": None,
        }
        if selection_reason != "identity_mismatch":
            scheduling = TaskSchedulingObserver(cfg).inspect(latest_task)
            if scheduling is not None:
                view["scheduling_readiness"] = scheduling
        return view

    selected = _selected_attempt_view(cfg, latest_task, attempt)
    (
        progress,
        progress_extended,
        legacy_version,
        progress_scoped,
        selected_version,
        policy,
    ) = _inspect_progress_candidates(cfg, latest_task, attempt=attempt)
    observation = selected_progress_observation(
        progress,
        progress_extended,
        progress_scoped,
        selected_version,
        attempt_id=attempt.attempt_id,
        attempt_number=attempt.attempt_number,
    )
    if observation is None:
        observation = {"observation_state": "unavailable", "reason": "unknown"}
    return {
        "task_id": latest_task.task_id,
        "name": latest_task.name,
        "phase": latest_task.state["projection"],
        "reason": latest_task.state.get("reason"),
        "revision": latest_task.meta.get("revision"),
        "terminal": latest_task.state["projection"] in _TERMINAL_PHASES,
        "observation_state": observation["observation_state"],
        "observation_reason": observation.get("reason"),
        "selected_attempt": selected,
        "progress": progress,
        "progress_extended": progress_extended,
        "progress_scoped": progress_scoped,
        "selected_progress_version": legacy_version,
        "selected_progress_protocol_version": selected_version,
        "reporting_policy": policy,
        "exit_code": attempt.result.get("exit_code") if isinstance(attempt.result, Mapping) else None,
    }


def _task_view(task: TaskRecord) -> dict[str, Any]:
    from .runtime.observation.projection import build_task_view

    return build_task_view(task)


FALLBACK_SCAN_LIMIT = 200


def bounded_task_scan(cfg: RootConfig) -> tuple[list[TaskRecord], bool, bool]:
    """Return visible Tasks, completeness and corruption for a bounded fallback."""
    from contextlib import nullcontext

    from .runtime.project_format import validate_project_format

    fence = nullcontext(True)
    if (cfg.shared_root / "schema" / "version.json").exists():
        validate_project_format(cfg)
        # A Submission must not commit between inventory and member checks.
        fence = shared(observation_lock_path(cfg), blocking=False, create=False)
    with fence as acquired:
        if not acquired:
            return [], False, False
        directory = shared_paths(cfg.shared_root)["tasks"]
        if not directory.is_dir():
            return [], True, False
        paths, truncated = bounded_json_files(directory, FALLBACK_SCAN_LIMIT)
        records = []
        corrupt = False
        for path in paths:
            try:
                task = TaskRecord.from_dict(read_json(path))
                if task.task_id != path.stem:
                    corrupt = True
                elif is_committed(cfg, task):
                    records.append(task)
            except (OSError, AttributeError, TypeError, ValueError, KeyError, RuntimeError):
                corrupt = True
        return records, not truncated and not corrupt, corrupt


def fallback_task_ids(cfg: RootConfig, target: str, *, prefix: bool, limit: int) -> tuple[list[str], bool]:
    """Resolve prefix or exact-name candidates without certifying truncated matches."""
    records, complete, _ = bounded_task_scan(cfg)
    matches = [task.task_id for task in records if (task.task_id.startswith(target) if prefix else task.name == target)]
    return matches[:limit], complete and len(matches) < limit


def list_tasks(
    cfg: RootConfig,
    *,
    phase: str | None = None,
    group: str | None = None,
    limit: int = 50,
    fields: tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    """Return the first matching Task views without scanning past a positive limit."""
    selected_fields = set(fields or ())
    if fields is not None and selected_fields & {"location", "overall-progress", "activity", "report-age", "summary"}:
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError("enriched Task list selections require a limit from 1 through 1000.")
    if limit == 0:
        return []
    result: list[dict[str, Any]] = []
    tasks: list[TaskRecord] = []
    dependency_requested = fields is None or "dependency" in selected_fields
    from .runtime.project_format import validate_project_format

    if (cfg.shared_root / "schema" / "version.json").exists():
        validate_project_format(cfg)
    dependency_observation = DependencyObservation(cfg)
    for path in iter_json(shared_paths(cfg.shared_root)["tasks"]):
        task = TaskRecord.from_dict(read_json(path))
        if not is_committed(cfg, task):
            continue
        view = _task_view(task)
        if phase and view["phase"] != phase:
            continue
        if group and view["group"] != group:
            continue
        if dependency_requested:
            view["depends_on_task_ids"] = task.depends_on_task_ids
            gate = dependency_observation.gate(task)
            view["dependency_state"] = gate.state
            view["dependency_reasons"] = list(gate.reasons)
        result.append(view)
        tasks.append(task)
        if limit > 0 and len(result) >= limit:
            break
    result = result[:limit]
    tasks = tasks[:limit]
    if fields is not None and selected_fields & {"location", "overall-progress", "activity", "report-age", "summary"}:
        from .task_list_observation import enrich_task_rows

        return enrich_task_rows(cfg, tasks, result, fields)
    return result


def list_tasks_page(
    cfg: RootConfig,
    *,
    phase: str | None = None,
    group: str | None = None,
    name: str | None = None,
    page_size: int = 50,
    cursor: str | None = None,
    fields: tuple[str, ...] | None = None,
    candidate_limit: int | None = None,
) -> dict[str, Any]:
    """Return one live, indexed page of Task views."""
    from .runtime.observation.api import list_tasks_page as _list_tasks_page

    return _list_tasks_page(
        cfg,
        phase=phase,
        group=group,
        name=name,
        page_size=page_size,
        cursor=cursor,
        fields=fields,
        candidate_limit=candidate_limit,
    )


def annotate_prelaunch_rows(
    cfg: RootConfig,
    rows: list[dict[str, Any]],
    *,
    machine_runtime: MachineRuntime,
    binding: ProjectBinding | None,
) -> None:
    """Add bounded reservation evidence for the returned Task rows."""
    selected = {
        row["task_id"]: row
        for row in rows
        if row.get("claim_machine") or row.get("reason") == "lease_expired_before_launch"
    }
    for task_id, reservation in observe_task_prelaunch(cfg, machine_runtime, binding, selected):
        row = selected[task_id]
        if row.get("current_attempt_id") == reservation["attempt_id"] or (
            row.get("current_attempt_id") is None and reservation["project_outcome"] == "already_requeued"
        ):
            row["prelaunch"] = [reservation]


def inspect_task(
    cfg: RootConfig,
    task_id: str,
    *,
    machine_runtime: MachineRuntime | None = None,
    binding: ProjectBinding | None = None,
) -> dict[str, Any]:
    task = _load_observation_task(cfg, task_id)
    result = task.to_dict()
    (
        progress,
        progress_extended,
        legacy_version,
        progress_scoped,
        selected_version,
        policy,
    ) = _inspect_progress_candidates(cfg, task)
    result["progress"] = progress
    result["progress_extended"] = progress_extended
    result["progress_scoped"] = progress_scoped
    result["selected_progress_version"] = legacy_version
    result["selected_progress_protocol_version"] = selected_version
    result["reporting_policy"] = policy
    gate = dependency_gate(cfg, task)
    result["dependency_gate"] = {"state": gate.state, "reasons": list(gate.reasons)}
    scheduling = TaskSchedulingObserver(cfg).inspect(task, gate=gate)
    if scheduling is not None:
        result["scheduling_readiness"] = scheduling
    if machine_runtime is not None:
        prelaunch = observe_prelaunch(cfg, machine_runtime, binding, task_id=task_id)
        if prelaunch:
            result["prelaunch"] = prelaunch
    if task.is_ranked_queue:
        from .runtime.ready_v3 import compute_task_relative_position

        result["ranked_queue_position"] = compute_task_relative_position(cfg, task)
    attempts_dir = shared_paths(cfg.shared_root)["attempts"] / task_id
    result["attempts"] = [read_json(path) for path in iter_json(attempts_dir)]
    operation_id = task.submission_operation_id
    if operation_id:
        operation_path = submission_path(cfg.shared_root, operation_id)
        if operation_path.exists():
            op_doc = read_json(operation_path)
            submission = op_doc.get("submission", {}) if isinstance(op_doc, Mapping) else {}
            sub_info: dict[str, Any] = {
                "operation_id": operation_id,
                "original_submitting_machine": submission.get("original_submitting_machine"),
            }
            task_env_doc = op_doc.get("task_env") if isinstance(op_doc, Mapping) else None
            if isinstance(task_env_doc, Mapping) and isinstance(task_env_doc.get("tasks"), list):
                for entry in task_env_doc["tasks"]:
                    if isinstance(entry, Mapping) and entry.get("task_id") == task_id:
                        explicit_env = entry.get("explicit_env")
                        if isinstance(explicit_env, Mapping) and explicit_env:
                            sub_info["env_keys"] = sorted(str(key) for key in explicit_env)
                        break
            result["submission"] = sub_info
    if task.state.get("projection") == "running":
        cancel_req = bool(task.control.get("cancellation_requested_at") or task.control.get("terminate_running"))
        obs = observe_claim_ownership(cfg, task.claim_control.get("active_claim"), cancellation_requested=cancel_req)
        if obs is not None and obs.is_unsupervised:
            result["ownership_observation"] = obs.to_dict()
    return result


def list_groups(cfg: RootConfig) -> list[dict[str, Any]]:
    with schema_reader_lock(cfg.shared_root):
        return iter_published_groups(cfg.shared_root)


def _group_needs_attention(item: dict[str, Any]) -> bool:
    group = item.get("group", {})
    if not isinstance(group, dict):
        return True
    workers = group.get("worker_set", {})
    return bool(
        group.get("dispatch_state") != "active"
        or group.get("pending_submission_commit")
        or group.get("reason")
        or not isinstance(workers, dict)
        or any(not isinstance(worker, dict) or worker.get("state") != "active" for worker in workers.values())
    )


def _group_matches(
    item: dict[str, Any],
    *,
    dispatch: str | None,
    worker_state: str | None,
    attention: bool,
) -> bool:
    group = item.get("group", {})
    if not isinstance(group, dict):
        return attention
    if dispatch is not None and group.get("dispatch_state") != dispatch:
        return False
    workers = group.get("worker_set", {})
    if worker_state is not None and (
        not isinstance(workers, dict)
        or not any(isinstance(worker, dict) and worker.get("state") == worker_state for worker in workers.values())
    ):
        return False
    return not attention or _group_needs_attention(item)


def _encode_group_cursor(
    after: str,
    *,
    all_groups: bool,
    dispatch: str | None,
    worker_state: str | None,
    attention: bool,
) -> str:
    payload = {
        "after": after,
        "all_groups": all_groups,
        "attention": attention,
        "dispatch": dispatch,
        "v": _GROUP_CURSOR_VERSION,
        "worker_state": worker_state,
    }
    encoded = json.dumps(payload, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return base64.urlsafe_b64encode(encoded).decode("ascii").rstrip("=")


def _decode_group_cursor(
    cursor: str,
    *,
    all_groups: bool,
    dispatch: str | None,
    worker_state: str | None,
    attention: bool,
) -> str:
    if not isinstance(cursor, str) or not cursor or len(cursor) > 4096 or "=" in cursor:
        raise GroupPageArgumentError("group cursor is invalid; restart without --cursor.")
    try:
        raw = cursor.encode("ascii")
        decoded = base64.b64decode(raw + b"=" * (-len(raw) % 4), altchars=b"-_", validate=True)
        if base64.urlsafe_b64encode(decoded).decode("ascii").rstrip("=") != cursor:
            raise ValueError("non-canonical cursor")
        payload = json.loads(decoded.decode("utf-8"))
        if not isinstance(payload, dict) or frozenset(payload) != _GROUP_CURSOR_FIELDS:
            raise ValueError("unexpected cursor fields")
        after = validate_group_name(payload["after"])
        if after is None:
            raise ValueError("missing Group name")
    except (ValueError, RecursionError) as exc:
        raise GroupPageArgumentError("group cursor is invalid; restart without --cursor.") from exc
    if (
        type(payload.get("v")) is not int
        or payload["v"] != _GROUP_CURSOR_VERSION
        or payload["all_groups"] is not all_groups
        or payload.get("dispatch") != dispatch
        or payload.get("worker_state") != worker_state
        or payload.get("attention") is not attention
    ):
        raise GroupPageArgumentError(
            "group cursor does not match the selected view or filters; restart without --cursor."
        )
    return after


def list_groups_page(
    cfg: RootConfig,
    *,
    page_size: int = 50,
    cursor: str | None = None,
    all_groups: bool = False,
    dispatch: str | None = None,
    worker_state: str | None = None,
    attention: bool = False,
) -> dict[str, Any]:
    """Return a live Group page, raising GroupPageArgumentError for invalid queries."""
    if type(page_size) is not int or not 1 <= page_size <= 1000:
        raise GroupPageArgumentError("page_size must be an integer from 1 through 1000.")
    if type(all_groups) is not bool:
        raise GroupPageArgumentError("all_groups must be a boolean.")
    if dispatch not in {None, "active", "paused"}:
        raise GroupPageArgumentError("dispatch must be active or paused.")
    if worker_state not in {None, "active", "draining", "removing"}:
        raise GroupPageArgumentError("worker_state must be active, draining, or removing.")
    if type(attention) is not bool:
        raise GroupPageArgumentError("attention must be a boolean.")
    after = (
        _decode_group_cursor(
            cursor,
            all_groups=all_groups,
            dispatch=dispatch,
            worker_state=worker_state,
            attention=attention,
        )
        if cursor is not None
        else None
    )
    budget = max(50, page_size)
    root = cfg.shared_root
    items = []
    examined = 0
    with schema_reader_lock(root):
        group_working_set.require_active_index(root)
        batch = group_working_set.group_candidates(root, after, all_groups=all_groups, limit=budget + 1)
        for examined, name in enumerate(batch.keys[:budget], start=1):
            try:
                item = read_group(root, name)
            except GroupNotPublished:
                continue
            if _group_matches(item, dispatch=dispatch, worker_state=worker_state, attention=attention):
                items.append(item)
                if len(items) == page_size:
                    break

    next_cursor = None
    stop_reason = "exhausted"
    if not batch.exhausted or examined < len(batch.keys):
        stop_reason = "page_full" if len(items) == page_size else "budget_exhausted"
        next_cursor = _encode_group_cursor(
            batch.keys[examined - 1],
            all_groups=all_groups,
            dispatch=dispatch,
            worker_state=worker_state,
            attention=attention,
        )
    return {
        "items": items,
        "next_cursor": next_cursor,
        "consistency": "live",
        "stop_reason": stop_reason,
    }


def list_group_machines(cfg: RootConfig, name: str, *, reservation_runtime_root: Path | None = None) -> dict[str, Any]:
    """Return normalized Worker roles, usage, limits, and machine observations."""
    group = read_group(cfg.shared_root, name)
    normalize_group_record(group)
    now_dt = datetime.now(timezone.utc)
    machines = []
    for machine, worker in sorted(group["group"]["worker_set"].items()):
        obs = observe_machine_resources(cfg, machine, now_utc=now_dt, max_interval_seconds=None)
        usage: int | None = None
        if machine == cfg.machine_name and reservation_runtime_root is not None:
            try:
                local_res = [
                    item
                    for item in reservation_snapshot(reservation_runtime_root).reservations
                    if item.get("shared_root") in {None, str(cfg.shared_root)}
                ]
                usage = sum(len(item.get("gpu_ids", [])) for item in local_res if item.get("group_name") == name)
            except (OSError, KeyError, TypeError, ValueError):
                usage = None
        if usage is None and obs.capacity_known and obs.group_gpu_usage_known:
            usage = obs.group_gpu_usage.get(name, 0)

        limit = worker["gpu_limit_gpus"]
        state = worker["state"]
        if limit is not None and usage is not None:
            if usage > limit:
                state = "over_limit"
            elif usage >= limit:
                state = "full"

        agent_display = (
            ("registered" if obs.agent_state in {"active", "idle"} else obs.agent_state)
            if obs.agent_freshness == "fresh"
            else obs.agent_freshness
        )
        machines.append(
            {
                "machine_name": machine,
                "scheduling_role": worker["scheduling_role"],
                "gpu_usage": usage,
                "gpu_limit_gpus": limit,
                "state": state,
                "agent": agent_display,
            }
        )
    return {"group": name, "machines": machines}


def list_machines(cfg: RootConfig) -> list[dict[str, Any]]:
    machines = shared_paths(cfg.shared_root)["machines"]
    return [_machine_view(cfg, path) for path in sorted(machines.glob("*/machine.json"))]


def _machine_view(cfg: RootConfig, machine_path_value: Any) -> dict[str, Any]:
    record = read_json(machine_path_value)
    machine_name = record.get("machine", {}).get("machine_name")
    if not isinstance(machine_name, str):
        return record
    machine_dir = shared_paths(cfg.shared_root)["machines"] / machine_name
    state: dict[str, Any] = {}

    def _capture_reader(
        _path: Path, key: str, *, max_bytes: int | None = None
    ) -> tuple[Mapping[str, Any] | None, str | None, str | None]:
        target = machine_dir / ("registration.json" if key == "registration" else Path("state") / f"{key}.json")
        if not target.exists():
            return None, "missing", None
        try:
            doc = read_json(target)
        except FileNotFoundError:
            return None, "missing", None
        except (OSError, KeyError, TypeError, ValueError) as exc:
            return None, "unreadable", str(exc)
        if key in {"agent", "gpu", "summary"}:
            state[key] = doc
        section = doc.get(key) if isinstance(doc, Mapping) else None
        return (section, None, None) if isinstance(section, Mapping) else (None, "malformed", None)

    obs = observe_machine_resources(
        cfg, machine_name, now_utc=datetime.now(timezone.utc), max_interval_seconds=None, reader=_capture_reader
    )
    ev = obs.external_vram
    norm = (
        {
            "visible_gpu_count": len(obs.visible_gpu_ids),
            "unreserved_gpu_count": len(obs.unreserved_gpu_ids),
            "draining_gpu_ids": list(obs.draining_gpu_ids),
            "external_vram": ev.to_summary_dict() if ev.policy is not None else None,
        }
        if obs.capacity_known
        else None
    )
    state.update(
        freshness=obs.agent_freshness,
        resource_freshness=obs.resource_freshness,
        capacity_known=obs.capacity_known,
        resource_availability=obs.availability,
        normalized_resources=norm,
    )
    record["state"] = state
    return record


def _task_view_matches_machine(
    cfg: RootConfig,
    task_view: Mapping[str, Any],
    group_workers_cache: dict[str, frozenset[str] | None],
) -> bool:
    target = cfg.machine_name
    if task_view.get("claim_machine") == target:
        return True
    raw_placement = task_view.get("placement")
    if not isinstance(raw_placement, Mapping):
        return False
    try:
        placement = TaskPlacement.from_dict(raw_placement)
    except ValueError:
        return False
    if placement.mode == "machines":
        return placement.allows_machine(target)
    group_name = task_view.get("group")
    if isinstance(group_name, str) and group_name:
        if group_name not in group_workers_cache:
            try:
                group_doc = normalize_group_record(read_group(cfg.shared_root, group_name))
                worker_set = group_doc["group"].get("worker_set", {})
                group_workers_cache[group_name] = frozenset(
                    name
                    for name, worker in worker_set.items()
                    if isinstance(worker, Mapping) and worker.get("state") == "active"
                )
            except (FileNotFoundError, GroupNotPublished, OSError, KeyError, TypeError, ValueError):
                group_workers_cache[group_name] = None
        active_workers = group_workers_cache[group_name]
        if active_workers is not None:
            return target in active_workers
    return placement.allows_machine(target)


def top_view(cfg: RootConfig, *, all_machines: bool = False) -> dict[str, Any]:
    tasks = list_tasks(cfg, limit=10**9)
    counts: dict[str, int] = {}
    for task in tasks:
        counts[task["phase"]] = counts.get(task["phase"], 0) + 1
    group_workers_cache: dict[str, frozenset[str] | None] = {}
    filtered_tasks = (
        tasks if all_machines else [t for t in tasks if _task_view_matches_machine(cfg, t, group_workers_cache)]
    )
    return {
        "counts": counts,
        "tasks": filtered_tasks,
        "machines": list_machines(cfg),
    }
