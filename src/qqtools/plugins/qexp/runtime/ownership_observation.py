"""Read-only active-claim ownership diagnosis built atop ``machine_observation``."""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

from ..config_types import RootConfig
from ..models import PHASE_RUNNING
from .machine_observation import (
    DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
    MachineLivenessObservation,
    observe_machine_liveness,
    parse_utc_timestamp,
)
from .observation import event_log, projection
from .records import TaskRecord
from .tasks import load_task

_REG_MAP = {
    "missing": "machine_unregistered",
    "retired": "machine_retired",
    "superseded": "machine_superseded",
    "expired": "machine_offline",
}
UNSUPERVISED_OWNERSHIP_STATES = frozenset(_REG_MAP.values()) | {
    "superseded_registration",
    "unsupervised_on_live_machine",
}
_INDEX_ERRORS = (OSError, ValueError, TypeError, KeyError, RuntimeError, RecursionError, sqlite3.Error)
_TASK_ERRORS = (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError)
_LEGACY_MIN_GRACE_SECONDS = 15.0


@dataclass(frozen=True)
class ClaimOwnershipObservation:
    status: str
    machine_name: str
    attempt_id: str | None = None
    cancellation_requested: bool = False
    owner_registration_generation: str | None = None
    current_registration_generation: str | None = None

    @property
    def is_unsupervised(self) -> bool:
        return self.status in UNSUPERVISED_OWNERSHIP_STATES

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def observe_claim_ownership(
    cfg: RootConfig,
    claim: Mapping[str, Any] | None,
    *,
    now_utc: datetime | None = None,
    cancellation_requested: bool = False,
    machine_cache: dict[str, MachineLivenessObservation] | None = None,
) -> ClaimOwnershipObservation | None:
    if not isinstance(claim, Mapping):
        return None
    machine = claim.get("machine_name")
    if not isinstance(machine, str) or not machine:
        return None
    attempt_id = claim.get("attempt_id") if isinstance(claim.get("attempt_id"), str) else None
    raw_gen = claim.get("owner_registration_generation")
    owner_gen = raw_gen if isinstance(raw_gen, str) and raw_gen else None
    if claim.get("authority_mode") == "bounded_lease":
        return ClaimOwnershipObservation("active", machine, attempt_id, cancellation_requested, owner_gen)

    now = now_utc.astimezone(timezone.utc) if now_utc is not None else datetime.now(timezone.utc)
    obs = machine_cache.get(machine) if machine_cache is not None else None
    if obs is None:
        obs = observe_machine_liveness(
            cfg, machine, now_utc=now, max_bytes=262144, default_interval=DEFAULT_HEARTBEAT_INTERVAL_SECONDS
        )
        if machine_cache is not None:
            machine_cache[machine] = obs

    cur_gen = obs.registration_generation
    out = lambda st: ClaimOwnershipObservation(st, machine, attempt_id, cancellation_requested, owner_gen, cur_gen)
    if obs.registration_status in _REG_MAP:
        return out(_REG_MAP[obs.registration_status])
    if obs.registration_status != "eligible" or cur_gen is None:
        return out("unverified")
    if owner_gen is not None:
        return out("superseded_registration" if cur_gen != owner_gen else "active")

    liv = obs.agent_liveness
    raw_ids = obs.agent.get("active_attempt_ids") if obs.agent is not None else None
    if (
        obs.fresh
        and claim.get("launch_state") == "running"
        and attempt_id is not None
        and obs.agent is not None
        and liv.heartbeat_at is not None
        and liv.heartbeat_interval_seconds is not None
    ):
        if not isinstance(raw_ids, list) or any(not isinstance(item, str) for item in raw_ids):
            return out("unverified")
        stamps = [
            ts
            for k in ("running_at", "launch_authorized_at", "started_at", "claimed_at")
            if (ts := parse_utc_timestamp(claim.get(k))) is not None
        ]
        grace = max(_LEGACY_MIN_GRACE_SECONDS, 3.0 * liv.heartbeat_interval_seconds)
        if stamps and (liv.heartbeat_at - max(stamps)).total_seconds() > grace and attempt_id not in set(raw_ids):
            return out("unsupervised_on_live_machine")
    return out("active")


def _load_indexed_running_tasks(cfg: RootConfig, limit: int) -> tuple[list[TaskRecord], bool]:
    try:
        projection.validate_project_format(cfg)
        state = projection.read_state(cfg)
        if (
            state is None
            or state["state"] != "active"
            or state["dirty"]
            or not event_log.epoch_dir(cfg, state["generation"]).is_dir()
        ):
            return [], False
        with projection.read_view(cfg, state) as (cache, _):
            rows, exhausted = cache.query_recency_candidates((PHASE_RUNNING,), limit=limit)
            task_ids = [str(tid) for tid, _, _ in rows]
    except _INDEX_ERRORS:
        return [], False

    complete = bool(exhausted)
    tasks: list[TaskRecord] = []
    for tid in task_ids:
        try:
            task = load_task(cfg, tid)
        except _TASK_ERRORS:
            complete = False
            continue
        if task.state.get("projection") == PHASE_RUNNING:
            tasks.append(task)
    return tasks, complete


def _claim_cancel_requested(task: TaskRecord) -> bool:
    return bool(task.control.get("cancellation_requested_at") or task.control.get("terminate_running"))


def inspect_unsupervised_running_tasks(
    cfg: RootConfig, *, limit: int = 256, now_utc: datetime | None = None
) -> tuple[list[dict[str, Any]], bool]:
    tasks, verified = _load_indexed_running_tasks(cfg, limit)
    cache: dict[str, MachineLivenessObservation] = {}
    results: list[dict[str, Any]] = []
    for task in tasks:
        obs = observe_claim_ownership(
            cfg,
            task.claim_control.get("active_claim"),
            now_utc=now_utc,
            cancellation_requested=_claim_cancel_requested(task),
            machine_cache=cache,
        )
        if obs is not None and obs.is_unsupervised:
            results.append({"task_id": task.task_id, **obs.to_dict()})
    results.sort(key=lambda item: (item["task_id"], item["attempt_id"] or ""))
    return results, verified


def inspect_machine_active_claims(
    cfg: RootConfig,
    machine_name: str,
    *,
    limit: int = 256,
    exclude_generation: str | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    tasks, verified = _load_indexed_running_tasks(cfg, limit)
    claims = [
        {
            "task_id": t.task_id,
            "attempt_id": c.get("attempt_id"),
            "machine_name": machine_name,
            "cancellation_requested": _claim_cancel_requested(t),
        }
        for t in tasks
        if isinstance((c := t.claim_control.get("active_claim")), Mapping)
        and c.get("machine_name") == machine_name
        and (exclude_generation is None or c.get("owner_registration_generation") != exclude_generation)
    ]
    claims.sort(key=lambda item: (item["task_id"], item["attempt_id"] or ""))
    return claims, verified
