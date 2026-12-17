"""Bounded Task dashboard snapshots with best-effort live enrichment."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from heapq import merge
from itertools import chain, islice
from typing import Any, NamedTuple

from ...config_types import RootConfig
from ...models import PHASE_BLOCKED, PHASE_FAILED, PHASE_QUEUED, PHASE_RUNNING, TERMINAL_PHASES
from ..machine_observation import parse_utc_timestamp as _parse_utc_timestamp
from ..records import TaskRecord
from ..tasks import load_task
from . import event_log, projection
from .local_cache import LocalObservationCache

_ACTIVE_PHASES = (PHASE_RUNNING, PHASE_QUEUED, PHASE_BLOCKED)
_INDEX_READ_ERRORS = (OSError, ValueError, TypeError, KeyError, RuntimeError, RecursionError, sqlite3.Error)
_TASK_READ_ERRORS = (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError)
_CLAIM_PROVENANCE_KEYS = (
    "machine_name",
    "attempt_id",
    "authority_mode",
    "launch_state",
    "owner_registration_generation",
    "claimed_at",
    "launch_authorized_at",
    "running_at",
)


def _normalize_recent_failed_since(value: str | datetime | None) -> tuple[datetime, str] | None:
    from .api import ObservationError

    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ObservationError("invalid_argument", "recent_failed_since must be timezone-aware.")
        utc_dt = value.astimezone(timezone.utc)
    elif isinstance(value, str):
        parsed = _parse_utc_timestamp(value)
        if parsed is None:
            raise ObservationError(
                "invalid_argument", "recent_failed_since must be a valid timezone-aware ISO-8601 timestamp."
            )
        utc_dt = parsed
    else:
        raise ObservationError(
            "invalid_argument", "recent_failed_since must be a timezone-aware datetime or ISO-8601 timestamp string."
        )
    return utc_dt, utc_dt.replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


class _SampleSizes(NamedTuple):
    active: int
    failed: int
    terminal: int


@dataclass(frozen=True, slots=True)
class _Candidate:
    key: str
    task_id: str
    phase: str
    phase_changed_at: str


@dataclass(frozen=True, slots=True)
class _Snapshot:
    observation_state: str
    generation: str | None = None
    revision: int | None = None
    counts: dict[str, int] = field(default_factory=dict)
    active: tuple[_Candidate, ...] = ()
    failed: tuple[_Candidate, ...] = ()
    terminal: tuple[_Candidate, ...] = ()
    recent_failed_eligible_count: int | None = None

    def candidates(self) -> dict[str, _Candidate]:
        selected: dict[str, _Candidate] = {}
        for candidate in chain(self.active, self.failed, self.terminal):
            if selected.setdefault(candidate.task_id, candidate) != candidate:
                raise ValueError("Task observation recency partitions disagree on Task identity.")
        return selected


def _read_phase(
    cache: LocalObservationCache,
    phase: str,
    size: int,
    *,
    group: str | None = None,
    since_phase_changed_at: str | None = None,
) -> tuple[_Candidate, ...]:
    if not size:
        return ()
    rows, _exhausted = cache.query_recency_candidates(
        (phase,),
        group=group,
        since_phase_changed_at=since_phase_changed_at,
        limit=size,
    )
    candidates = []
    for task_id, row_phase, phase_changed_at in rows:
        key = projection._recency_key(task_id, phase_changed_at)
        candidates.append(_Candidate(key, task_id, row_phase, phase_changed_at))
    return tuple(candidates)


def _allocate_active_phase_budgets(counts: dict[str, int], active_budget: int) -> dict[str, int]:
    """Reserve fair per-phase minimums within active_budget so running cannot starve queued/blocked."""
    alloc = dict.fromkeys(_ACTIVE_PHASES, 0)
    non_empty = [phase for phase in _ACTIVE_PHASES if counts.get(phase, 0) > 0]
    if not non_empty or active_budget <= 0:
        return alloc
    base, rem = divmod(active_budget, len(non_empty))
    for idx, phase in enumerate(non_empty):
        target = base + (1 if idx < rem else 0)
        alloc[phase] = min(counts[phase], target)
    leftover = active_budget - sum(alloc.values())
    if leftover > 0:
        for phase in non_empty:
            room = counts[phase] - alloc[phase]
            if room <= 0:
                continue
            add = min(room, leftover)
            alloc[phase] += add
            leftover -= add
            if not leftover:
                break
    return alloc


def _read_samples(
    cache: LocalObservationCache,
    counts: dict[str, int],
    reads_left: int,
    limits: _SampleSizes,
    *,
    group: str | None = None,
    recent_failed_since: str | None = None,
    recent_failed_eligible_count: int | None = None,
) -> tuple[tuple[_Candidate, ...], tuple[_Candidate, ...], tuple[_Candidate, ...]]:
    failed_total = counts[PHASE_FAILED] if recent_failed_eligible_count is None else recent_failed_eligible_count
    has_active = any(counts.get(phase, 0) > 0 for phase in _ACTIVE_PHASES)
    failed_reserve = 0
    if has_active and failed_total > 0 and limits.failed > 0 and reads_left >= 2:
        failed_reserve = min(failed_total, limits.failed, max(1, reads_left // 5))
    active_budget = min(limits.active, max(0, reads_left - failed_reserve))
    phase_budgets = _allocate_active_phase_budgets(counts, active_budget)

    active: list[_Candidate] = []
    for phase in _ACTIVE_PHASES:
        size = min(counts[phase], phase_budgets[phase], reads_left - len(active))
        if size <= 0:
            continue
        candidates = _read_phase(cache, phase, size, group=group)
        active.extend(candidates)

    reads_left -= len(active)
    failed_size = min(failed_total, reads_left, limits.failed)
    terminal_size = min(reads_left, limits.terminal)
    if recent_failed_since is None:
        failed_keys = _read_phase(
            cache, PHASE_FAILED, min(counts[PHASE_FAILED], max(failed_size, terminal_size)), group=group
        )
        recent_failed_keys = failed_keys
        terminal_failed_keys = failed_keys
    else:
        recent_failed_keys = _read_phase(
            cache, PHASE_FAILED, failed_size, group=group, since_phase_changed_at=recent_failed_since
        )
        terminal_failed_keys = _read_phase(cache, PHASE_FAILED, min(counts[PHASE_FAILED], terminal_size), group=group)
    # With no active work, the dashboard shows the newest terminal Tasks.
    # Reserve their reads before filling the independent failed sample.
    failed = recent_failed_keys[:failed_size] if active else ()
    failed_ids = {candidate.task_id for candidate in failed}
    reads_left -= len(failed)

    terminal_partitions = []
    for phase in TERMINAL_PHASES:
        size = min(counts[phase], terminal_size)
        candidates = (
            terminal_failed_keys[:size] if phase == PHASE_FAILED else _read_phase(cache, phase, size, group=group)
        )
        terminal_partitions.append(candidates)

    terminal = []
    for candidate in islice(merge(*terminal_partitions, key=lambda candidate: candidate.key), terminal_size):
        if candidate.task_id not in failed_ids:
            if not reads_left:
                break
            reads_left -= 1
        terminal.append(candidate)
    if not active:
        terminal_ids = {candidate.task_id for candidate in terminal}
        selected = []
        for candidate in recent_failed_keys[:failed_size]:
            if candidate.task_id not in terminal_ids:
                if not reads_left:
                    break
                reads_left -= 1
            selected.append(candidate)
        failed = tuple(selected)
    return tuple(active), failed, tuple(terminal)


def _read_snapshot(
    cfg: RootConfig,
    reads_left: int,
    limits: _SampleSizes,
    *,
    retry: projection.ReadRetry,
    group: str | None = None,
    recent_failed_since: str | None = None,
) -> tuple[_Snapshot, dict[str, _Candidate]]:
    state = None
    try:
        projection.validate_project_format(cfg)
        state = projection.read_state(cfg)
        if state is None:
            return _Snapshot("absent"), {}
        generation = state["generation"]
        if state["state"] != "active":
            return _Snapshot(state["state"], generation, state["revision"]), {}
        if state["dirty"]:
            return _Snapshot("degraded", generation, state["revision"]), {}
        if not event_log.epoch_dir(cfg, generation).is_dir():
            return _Snapshot("degraded", generation, state["revision"]), {}
        with projection.read_view(cfg, state, retry=retry) as (cache, watermark):
            counts = cache.phase_counts(group=group)
            eligible_failed = (
                cache.count_phase_since(PHASE_FAILED, recent_failed_since, group=group)
                if recent_failed_since is not None
                else None
            )
            active, failed, terminal = _read_samples(
                cache,
                counts,
                reads_left,
                limits,
                group=group,
                recent_failed_since=recent_failed_since,
                recent_failed_eligible_count=eligible_failed,
            )
        snapshot = _Snapshot(
            "active",
            generation,
            watermark,
            counts,
            active,
            failed,
            terminal,
            recent_failed_eligible_count=eligible_failed,
        )
        return snapshot, snapshot.candidates()
    except _INDEX_READ_ERRORS:
        return _Snapshot("degraded", state["generation"] if state else None, state["revision"] if state else None), {}


def _unavailable_enrichment(reason: str) -> dict[str, Any]:
    return {
        "name": None,
        "lane": None,
        "requested_gpus": None,
        "requested_cpus": None,
        "depends_on_task_ids": None,
        "created_at": None,
        "started_at": None,
        "finished_at": None,
        "exit_code": None,
        "progress": {"status": "unavailable", "observation_state": "unavailable", "reason": reason},
        "selected_progress": None,
    }


def _hydrate(cfg: RootConfig, candidates: dict[str, _Candidate]) -> dict[str, dict[str, Any]]:
    from ...task_list_observation import enrich_dashboard_rows

    hydrated = {}
    tasks: list[TaskRecord] = []
    views = []
    for task_id in candidates:
        try:
            task = load_task(cfg, task_id)
            if task.task_id != task_id:
                raise ValueError("Task truth ID does not match its indexed key.")
            view = projection.build_task_view(task)
        except _TASK_READ_ERRORS:
            hydrated[task_id] = _unavailable_enrichment("read_failed")
            continue
        view.update(
            lane=task.spec.lane,
            requested_gpus=task.spec.requested_gpus,
            requested_cpus=task.spec.requested_cpus,
            depends_on_task_ids=list(task.depends_on_task_ids),
        )
        claim = task.claim_control.get("active_claim")
        if task.state.get("projection") == PHASE_RUNNING and isinstance(claim, dict):
            cancel_req = bool(task.control.get("cancellation_requested_at") or task.control.get("terminate_running"))
            view["active_claim_provenance"] = {k: claim.get(k) for k in _CLAIM_PROVENANCE_KEYS} | {
                "cancellation_requested": cancel_req
            }
        tasks.append(task)
        views.append(view)

    if tasks:
        hydrated.update((row["task_id"], row) for row in enrich_dashboard_rows(cfg, tasks, views))
    for task_id, candidate in candidates.items():
        hydrated[task_id].update(task_id=task_id, phase=candidate.phase, phase_changed_at=candidate.phase_changed_at)
    return hydrated


def _same_revision(cfg: RootConfig, snapshot: _Snapshot) -> bool:
    try:
        state = projection.read_state(cfg)
        if state is None or state["state"] != "active" or state["dirty"] or state["generation"] != snapshot.generation:
            return False
        return event_log.current_stream_watermark(cfg, snapshot.generation) == snapshot.revision
    except _INDEX_READ_ERRORS:
        return False


def _dashboard_result(
    snapshot: _Snapshot,
    hydrated: dict[str, dict[str, Any]],
    limits: _SampleSizes,
    reads_consumed: int,
    *,
    changed: bool = False,
    recent_failed_since_dt: datetime | None = None,
) -> dict[str, Any]:
    counts = snapshot.counts
    counts_exact = snapshot.observation_state == "active"
    raw_failed_samples = [hydrated[candidate.task_id] for candidate in snapshot.failed]
    if recent_failed_since_dt is not None:
        recent_failed_samples = [
            row
            for row in raw_failed_samples
            if (
                (
                    stamp := _parse_utc_timestamp(row.get("finished_at"))
                    or _parse_utc_timestamp(row.get("phase_changed_at"))
                )
                is None
                or stamp >= recent_failed_since_dt
            )
        ]
        dropped_failed = len(raw_failed_samples) - len(recent_failed_samples)
        eligible_failed = (
            snapshot.recent_failed_eligible_count if snapshot.recent_failed_eligible_count is not None else 0
        )
        recent_failed_count = max(len(recent_failed_samples), eligible_failed - dropped_failed)
        failed_total_for_completeness = eligible_failed
    else:
        recent_failed_samples = raw_failed_samples
        recent_failed_count = counts.get(PHASE_FAILED, 0)
        failed_total_for_completeness = counts.get(PHASE_FAILED, 0)

    sizes = (len(snapshot.active), len(snapshot.failed), len(snapshot.terminal))
    totals = (
        sum(counts.get(phase, 0) for phase in _ACTIVE_PHASES),
        failed_total_for_completeness,
        sum(counts.get(phase, 0) for phase in TERMINAL_PHASES),
    )
    active_truncated, failed_truncated, terminal_truncated = (
        size < total for size, total in zip(sizes, totals, strict=True)
    )
    if not counts_exact:
        stop_reason = "index_unavailable"
    elif changed or any(size < min(limit, total) for size, limit, total in zip(sizes, limits, totals, strict=True)):
        stop_reason = "budget_exhausted"
    elif active_truncated or failed_truncated or terminal_truncated:
        stop_reason = "limit_reached"
    else:
        stop_reason = "complete"

    return {
        "generation": snapshot.generation,
        "revision": snapshot.revision,
        "observation_state": snapshot.observation_state,
        "counts_exact": counts_exact,
        "phase_counts": counts,
        "recent_failed_count": recent_failed_count,
        "active_samples": [hydrated[candidate.task_id] for candidate in snapshot.active],
        "recent_failed_samples": recent_failed_samples,
        "recent_terminal_samples": [hydrated[candidate.task_id] for candidate in snapshot.terminal],
        "reads_consumed": reads_consumed,
        "completeness": {
            "active_truncated": active_truncated,
            "recent_failed_truncated": failed_truncated,
            "recent_terminal_truncated": terminal_truncated,
            "reads_consumed": reads_consumed,
            "stop_reason": stop_reason,
        },
    }


def read_dashboard_summary(
    cfg: RootConfig,
    *,
    total_limit: int = 50,
    active_limit: int = 50,
    recent_failed_limit: int = 10,
    recent_terminal_limit: int = 5,
    group: str | None = None,
    recent_failed_since: str | datetime | None = None,
) -> dict[str, Any]:
    """Read counts and sample identities at one revision with a shared Task read budget."""
    from .api import ObservationError

    for name, limit in (
        ("total_limit", total_limit),
        ("active_limit", active_limit),
        ("recent_failed_limit", recent_failed_limit),
        ("recent_terminal_limit", recent_terminal_limit),
    ):
        if type(limit) is not int or limit < 0:
            raise ObservationError("invalid_argument", f"{name} must be a nonnegative integer.")

    normalized_since = _normalize_recent_failed_since(recent_failed_since)
    since_dt = normalized_since[0] if normalized_since is not None else None
    since_str = normalized_since[1] if normalized_since is not None else None

    limits = _SampleSizes(active_limit, recent_failed_limit, recent_terminal_limit)
    reads_left = total_limit
    retry = projection.ReadRetry()
    while True:
        snapshot, candidates = _read_snapshot(
            cfg,
            reads_left,
            limits,
            retry=retry,
            group=group,
            recent_failed_since=since_str,
        )
        hydrated = _hydrate(cfg, candidates) if candidates else {}
        reads_left -= len(candidates)
        changed = bool(candidates) and not _same_revision(cfg, snapshot)
        if not changed or not reads_left or not retry.take():
            break
    return _dashboard_result(
        snapshot,
        hydrated,
        limits,
        total_limit - reads_left,
        changed=changed,
        recent_failed_since_dt=since_dt,
    )
