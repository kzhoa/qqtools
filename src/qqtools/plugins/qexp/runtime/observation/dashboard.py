"""Bounded Task dashboard snapshots with best-effort live enrichment."""

from __future__ import annotations

from dataclasses import dataclass, field
from heapq import merge
from itertools import chain, islice
from pathlib import Path
from typing import Any, NamedTuple

from ...config_types import RootConfig
from ...models import PHASE_BLOCKED, PHASE_FAILED, PHASE_QUEUED, PHASE_RUNNING, TERMINAL_PHASES
from ..locks import exclusive
from ..protocol_compatibility import DASHBOARD_CAPABILITY
from ..records import TaskRecord
from ..tasks import load_task
from . import projection

_ACTIVE_PHASES = (PHASE_RUNNING, PHASE_QUEUED, PHASE_BLOCKED)
_INDEX_READ_ERRORS = (OSError, ValueError, TypeError, KeyError, RuntimeError, RecursionError)
_TASK_READ_ERRORS = (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError)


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

    def candidates(self) -> dict[str, _Candidate]:
        selected: dict[str, _Candidate] = {}
        for candidate in chain(self.active, self.failed, self.terminal):
            if selected.setdefault(candidate.task_id, candidate) != candidate:
                raise ValueError("Task observation recency partitions disagree on Task identity.")
        return selected


def _read_phase(base: Path, phase: str, size: int) -> tuple[_Candidate, ...]:
    if not size:
        return ()
    tree = projection.recency_tree(base, phase)
    if not tree.root_path.exists():
        raise ValueError("Task observation recency partition is missing.")
    page = tree.candidates(
        None,
        max_candidates=size,
        max_pages=projection.MAX_CANDIDATE_PAGES,
        max_bytes=projection.MAX_CANDIDATE_BYTES,
    )
    if not page.keys or (page.exhausted and len(page.keys) != size):
        raise ValueError("Task observation recency partition disagrees with its phase count.")
    candidates = []
    for key in page.keys:
        phase_changed_at, task_id = projection.decode_recency_key(key)
        candidates.append(_Candidate(key, task_id, phase, phase_changed_at))
    return tuple(candidates)


def _read_samples(
    base: Path,
    counts: dict[str, int],
    reads_left: int,
    limits: _SampleSizes,
) -> tuple[tuple[_Candidate, ...], tuple[_Candidate, ...], tuple[_Candidate, ...]]:
    active: list[_Candidate] = []
    for phase in _ACTIVE_PHASES:
        size = min(counts[phase], min(reads_left, limits.active) - len(active))
        candidates = _read_phase(base, phase, size)
        active.extend(candidates)
        if len(candidates) < size:
            break

    reads_left -= len(active)
    failed_size = min(counts[PHASE_FAILED], reads_left, limits.failed)
    terminal_size = min(reads_left, limits.terminal)
    failed_keys = _read_phase(base, PHASE_FAILED, min(counts[PHASE_FAILED], max(failed_size, terminal_size)))
    # With no active work, the dashboard shows the newest terminal Tasks.
    # Reserve their reads before filling the independent failed sample.
    failed = failed_keys[:failed_size] if active else ()
    failed_ids = {candidate.task_id for candidate in failed}
    reads_left -= len(failed)

    terminal_partitions = []
    cutoffs = []
    for phase in TERMINAL_PHASES:
        size = min(counts[phase], terminal_size)
        candidates = failed_keys[:size] if phase == PHASE_FAILED else _read_phase(base, phase, size)
        terminal_partitions.append(candidates)
        if len(candidates) < size:
            # The tree's I/O cap shortened this partition. The merge is
            # authoritative only through its last available key.
            cutoffs.append(candidates[-1].key)
    cutoff = min(cutoffs, default=None)

    terminal = []
    for candidate in islice(merge(*terminal_partitions, key=lambda candidate: candidate.key), terminal_size):
        if cutoff is not None and candidate.key > cutoff:
            break
        if candidate.task_id not in failed_ids:
            if not reads_left:
                break
            reads_left -= 1
        terminal.append(candidate)
    if not active:
        terminal_ids = {candidate.task_id for candidate in terminal}
        selected = []
        for candidate in failed_keys[:failed_size]:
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
) -> tuple[_Snapshot, dict[str, _Candidate]]:
    state = None
    try:
        try:
            capable = projection._schema_has_capability(cfg, DASHBOARD_CAPABILITY)
        except FileNotFoundError:
            capable = False
        if not capable:
            return _Snapshot("absent"), {}

        with exclusive(projection._observation_lock_path(cfg), blocking=False) as acquired:
            if not acquired:
                return _Snapshot("degraded"), {}
            state = projection.read_state(cfg)
            if state is None:
                return _Snapshot("absent"), {}
            generation, revision = state["generation"], state["revision"]
            if state["state"] != "active":
                return _Snapshot(state["state"], generation, revision), {}
            if state["dirty"]:
                return _Snapshot("degraded", generation, revision), {}
            base = projection.observation_path(cfg) / "generations" / generation
            if not base.is_dir():
                return _Snapshot("degraded", generation, revision), {}
            active, failed, terminal = _read_samples(base, state["counts"], reads_left, limits)
            snapshot = _Snapshot("active", generation, revision, state["counts"], active, failed, terminal)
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
    from ...observer import _task_view
    from ...task_list_observation import enrich_dashboard_rows

    hydrated = {}
    tasks: list[TaskRecord] = []
    views = []
    for task_id in candidates:
        try:
            task = load_task(cfg, task_id)
            if task.task_id != task_id:
                raise ValueError("Task truth ID does not match its indexed key.")
            view = _task_view(task)
        except _TASK_READ_ERRORS:
            hydrated[task_id] = _unavailable_enrichment("read_failed")
            continue
        view.update(
            lane=task.spec.lane,
            requested_gpus=task.spec.requested_gpus,
            requested_cpus=task.spec.requested_cpus,
            depends_on_task_ids=list(task.depends_on_task_ids),
        )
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
    except _INDEX_READ_ERRORS:
        return False
    return (
        state is not None
        and state["state"] == "active"
        and not state["dirty"]
        and (state["generation"], state["revision"]) == (snapshot.generation, snapshot.revision)
    )


def _dashboard_result(
    snapshot: _Snapshot,
    hydrated: dict[str, dict[str, Any]],
    limits: _SampleSizes,
    reads_consumed: int,
    *,
    changed: bool = False,
) -> dict[str, Any]:
    counts = snapshot.counts
    counts_exact = snapshot.observation_state == "active"
    sizes = (len(snapshot.active), len(snapshot.failed), len(snapshot.terminal))
    totals = (
        sum(counts.get(phase, 0) for phase in _ACTIVE_PHASES),
        counts.get(PHASE_FAILED, 0),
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
        "active_samples": [hydrated[candidate.task_id] for candidate in snapshot.active],
        "recent_failed_samples": [hydrated[candidate.task_id] for candidate in snapshot.failed],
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

    limits = _SampleSizes(active_limit, recent_failed_limit, recent_terminal_limit)
    reads_left = total_limit
    for _ in range(2):
        snapshot, candidates = _read_snapshot(cfg, reads_left, limits)
        hydrated = _hydrate(cfg, candidates) if candidates else {}
        reads_left -= len(candidates)
        changed = bool(candidates) and not _same_revision(cfg, snapshot)
        if not changed or not reads_left:
            break
    return _dashboard_result(snapshot, hydrated, limits, total_limit - reads_left, changed=changed)
