"""Machine binding, registration renewal, and snapshot publication handlers."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ....layout import load_root_config, machine_state_path
from ....machine_config import load_machine_policy
from ....runtime.lease import load_lease_policy
from ....runtime.paths import machine_project_paths, machine_registration_path
from ....runtime.registration_authority import RegistrationIdentity, registration_write_guard
from ....runtime.store import read_json
from ..fence import MutationFence, claim_binding_is_current
from ..protocol import ProjectIORequest


@contextmanager
def request_registration_guard(
    request: ProjectIORequest,
    runtime_root: Path,
    cfg: Any,
    fence: MutationFence,
    *,
    renewal_horizon_seconds: float = 0.0,
    allow_reactivation: bool = False,
) -> Iterator[dict | None]:
    """Fence shared registration work without holding any MachineRuntime lock."""
    identity = RegistrationIdentity(
        request.project_id, request.registration_generation, request.runtime_id, str(runtime_root)
    )

    def is_current() -> bool:
        fence.check_epoch()
        return claim_binding_is_current(request, runtime_root, cfg, require_eligible=not allow_reactivation)

    fence.binding_checker = lambda: claim_binding_is_current(
        request, runtime_root, cfg, require_eligible=not allow_reactivation
    )

    with fence.scope(cfg.shared_root):
        with registration_write_guard(
            cfg,
            identity,
            is_current=is_current,
            renewal_horizon_seconds=renewal_horizon_seconds,
            before_shared_write=fence.before_write,
            allow_reactivation=allow_reactivation,
        ) as registration:
            yield registration


def _validate_binding_op(
    request: ProjectIORequest,
    _runtime_root: Path,
    _paths: dict[str, Path],
    _fence: MutationFence,
    binding_evidence: dict[str, Any],
) -> dict[str, Any]:
    return binding_evidence


def _machine_snapshot_publish(
    request: ProjectIORequest,
    runtime_root: Path,
    _paths: dict[str, Path],
    fence: MutationFence,
) -> dict[str, Any]:
    from ....machine_state import publish_shared_machine_snapshots, publish_shared_machine_stop_snapshot

    # Protocol records freeze nested objects. Snapshot writers require ordinary
    # JSON containers, including reservation admission and policy warnings.
    parameters = request.to_dict()["project_io_request"]["parameters"]
    machine_name = parameters["machine_name"]
    cfg = load_root_config(Path(request.canonical_shared_root), machine_name)
    cfg = replace(cfg, runtime_root=machine_project_paths(runtime_root, request.project_id)["root"])

    @contextmanager
    def shared_write_guard() -> Iterator[bool]:
        with request_registration_guard(
            request,
            runtime_root,
            cfg,
            fence,
            renewal_horizon_seconds=float(parameters["heartbeat_interval_seconds"]) * 2,
        ) as registration:
            yield registration is not None

    summaries = [dict(item) for item in parameters["reservation_summaries"]]
    reserved_gpu_ids = list(parameters["reserved_gpu_ids"])
    active_attempt_ids = sorted({item["attempt_id"] for item in summaries if isinstance(item.get("attempt_id"), str)})
    has_active_work = bool(reserved_gpu_ids or active_attempt_ids)
    idle_since_at = None
    if not has_active_work:
        idle_since_at = parameters["snapshot_at"]
        try:
            previous = read_json(machine_state_path(cfg, "agent.json")).get("agent", {})
        except (FileNotFoundError, OSError, ValueError, TypeError):
            previous = {}
        if previous.get("instance_id") == parameters["instance_id"] and previous.get("observed_state") == "idle":
            previous_idle_since = previous.get("idle_since_at")
            if isinstance(previous_idle_since, str):
                idle_since_at = previous_idle_since

    gpu_policy = dict(parameters["gpu_policy"])
    if "visible_status" in gpu_policy:
        if gpu_policy.get("visible_status") == "pending":
            gpu_policy["reserved_gpu_ids"] = reserved_gpu_ids
            gpu_policy["unreserved_gpu_ids"] = None
            gpu_policy["draining_gpu_ids"] = []
        else:
            policy_visible = gpu_policy.get("visible_gpu_ids")
            if policy_visible is None:
                visible = set()
            elif (
                isinstance(policy_visible, Sequence)
                and not isinstance(policy_visible, str | bytes)
                and all(type(gpu_id) is int and gpu_id >= 0 for gpu_id in policy_visible)
                and len(set(policy_visible)) == len(policy_visible)
            ):
                visible = set(policy_visible)
            else:
                raise ValueError("gpu_policy visible_gpu_ids is invalid.")
            reserved = set(reserved_gpu_ids)
            gpu_policy["reserved_gpu_ids"] = reserved_gpu_ids
            gpu_policy["unreserved_gpu_ids"] = sorted(visible - reserved)
            gpu_policy["draining_gpu_ids"] = sorted(reserved - visible)

    stop_reason = parameters["stop_reason"]
    if stop_reason is None:
        published = publish_shared_machine_snapshots(
            cfg,
            registration_generation=request.registration_generation,
            instance_id=parameters["instance_id"],
            pid=parameters["pid"],
            agent_mode=load_machine_policy(cfg).agent_mode,
            observed_state="active" if has_active_work else "idle",
            active_attempt_ids=active_attempt_ids,
            visible_gpu_ids=parameters["visible_gpu_ids"],
            reserved_gpu_ids=reserved_gpu_ids,
            heartbeat_interval_seconds=parameters["heartbeat_interval_seconds"],
            started_at=parameters["started_at"],
            idle_since_at=idle_since_at,
            reservation_summaries=summaries,
            gpu_policy=gpu_policy,
            observed_at=parameters["snapshot_at"],
            shared_write_guard=shared_write_guard,
        )
    else:
        published = publish_shared_machine_stop_snapshot(
            cfg,
            registration_generation=request.registration_generation,
            instance_id=parameters["instance_id"],
            pid=parameters["pid"],
            agent_mode=load_machine_policy(cfg).agent_mode,
            visible_gpu_ids=parameters["visible_gpu_ids"],
            reserved_gpu_ids=reserved_gpu_ids,
            heartbeat_interval_seconds=parameters["heartbeat_interval_seconds"],
            started_at=parameters["started_at"],
            idle_since_at=None if has_active_work else parameters["snapshot_at"],
            stop_reason=stop_reason,
            gpu_policy=gpu_policy,
            observed_at=parameters["snapshot_at"],
            shared_write_guard=shared_write_guard,
        )
    if not published:
        return {"outcome": "stale", "snapshot_at": parameters["snapshot_at"], "reason": "binding_fence"}
    return {"outcome": "published", "snapshot_at": parameters["snapshot_at"], "reason": None}


def _registration_renew(
    request: ProjectIORequest,
    runtime_root: Path,
    _paths: dict[str, Path],
    fence: MutationFence,
) -> dict[str, Any]:
    """Renew write eligibility for one exact current registration binding."""
    parameters = request.parameters
    machine_name = parameters["machine_name"]
    cfg = load_root_config(Path(request.canonical_shared_root), machine_name)

    def stale_evidence() -> dict[str, Any]:
        return {
            "outcome": "stale",
            "renewed": False,
            "eligibility_expires_at": None,
            "renew_after_seconds": None,
            "reason": "binding_fence",
        }

    with request_registration_guard(
        request,
        runtime_root,
        cfg,
        fence,
        renewal_horizon_seconds=parameters["renewal_horizon_seconds"],
        allow_reactivation=True,
    ) as registration:
        if registration is None:
            if fence.write_possible:
                raise RuntimeError("registration renewal lost eligibility after its shared write began.")
            return stale_evidence()
        was_renewed = fence.write_possible
        if not was_renewed:
            from ....runtime.responsibility_store import DurableIO

            fence.binding_checker = lambda: claim_binding_is_current(request, runtime_root, cfg, require_eligible=True)
            fence.require_current()
            # An earlier outcome-unknown replace can already expose the target
            # record. Complete its directory barrier before treating an exact
            # no-rewrite replay as durable success.
            fence.write_possible = True
            DurableIO().sync_directory(
                machine_registration_path(cfg.shared_root, cfg.machine_name).parent,
                "registration_renewal_replay",
            )
            fence.write_possible = False
        policy = load_lease_policy(cfg)
        remaining = max(
            0.0,
            (
                datetime.fromisoformat(registration["eligibility_expires_at"].replace("Z", "+00:00"))
                - datetime.now(timezone.utc)
            ).total_seconds(),
        )
        return {
            "outcome": "eligible",
            "renewed": was_renewed,
            "eligibility_expires_at": registration["eligibility_expires_at"],
            "renew_after_seconds": min(policy.renew_interval_seconds, policy.ttl_seconds / 2, remaining / 4),
            "reason": None,
        }


def run_registration_renew(
    request: ProjectIORequest,
    runtime_root: Path,
    paths: dict[str, Path],
    fence: MutationFence,
    binding_evidence: dict[str, Any],
) -> dict[str, Any]:
    evidence = _registration_renew(request, runtime_root, paths, fence)
    if evidence["outcome"] == "eligible":
        evidence["upgrade_idle"] = binding_evidence["upgrade_idle"]
    return evidence
