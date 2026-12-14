"""Machine-scoped discovery and fair scheduling for project upgrade coordinators."""

from __future__ import annotations

import time
from bisect import bisect_left, insort
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Event, Thread
from typing import Any

from ..runtime.project_format import UnsupportedFormatError
from ..runtime.store import atomic_replace, read_json
from ..runtime.upgrade.framework import (
    UpgradeCoordinator,
    pending_upgrade_requires_completion,
    upgrade_blocks_idle_census,
)
from .context import MachineRuntime, ProjectBinding


def _idle_blocked_project_ids(
    projects: list[dict[str, Any]],
    pending_ids: set[str],
    blocks: Callable[[dict[str, Any]], bool] = pending_upgrade_requires_completion,
) -> set[str]:
    """Unknown evidence retains the obligation for the selected decision."""

    blocked: set[str] = set()
    by_id = {item.get("project_id"): item for item in projects}
    for project_id in pending_ids:
        status = by_id.get(project_id)
        if not isinstance(status, dict) or blocks(status):
            blocked.add(project_id)
    return blocked


def _probe_deadline(status: dict[str, Any]) -> float | None:
    value = status.get("next_probe_at")
    if not isinstance(value, str):
        return None
    try:
        remaining = (datetime.fromisoformat(value.replace("Z", "+00:00")) - datetime.now(timezone.utc)).total_seconds()
    except ValueError:
        return None
    return time.monotonic() + max(0.0, remaining)


def _inaccessible_probe_deadline() -> float:
    """Bound retries for a registered root whose storage is temporarily unavailable."""
    return time.monotonic() + 5.0


class _ProbeDeadlineMap(dict[str, float]):
    """Keep the due-probe heap synchronized with process-local deadline writes."""

    def __init__(self, runtime: MachineRuntime) -> None:
        super().__init__()
        self._runtime = runtime

    def __setitem__(self, project_id: str, deadline: float) -> None:
        super().__setitem__(project_id, deadline)
        _schedule_probe_deadline(self._runtime, project_id, deadline)

    def pop(self, project_id: str, *default: float) -> float:
        present = project_id in self
        value = super().pop(project_id, *default)
        if present:
            _invalidate_probe_deadline(self._runtime, project_id)
        return value

    def clear(self) -> None:
        project_ids = tuple(self)
        super().clear()
        for project_id in project_ids:
            _invalidate_probe_deadline(self._runtime, project_id)

    def update(self, values: Any = (), **kwargs: float) -> None:
        for project_id, deadline in dict(values, **kwargs).items():
            self[project_id] = deadline


def _schedule_probe_deadline(runtime: MachineRuntime, project_id: str, deadline: float) -> None:
    schedule = getattr(runtime, "upgrade_probe_schedule", None)
    positions = getattr(runtime, "upgrade_probe_schedule_positions", None)
    if not isinstance(schedule, list) or not isinstance(positions, dict):
        return

    _remove_probe_schedule_entry(runtime, project_id)
    sequence = getattr(runtime, "upgrade_probe_schedule_sequence", 0) + 1
    runtime.upgrade_probe_schedule_sequence = sequence
    schedule.append((deadline, sequence, project_id))
    index = len(schedule) - 1
    positions[project_id] = index
    _sift_probe_schedule_up(runtime, index)


def _invalidate_probe_deadline(runtime: MachineRuntime, project_id: str) -> None:
    _remove_probe_schedule_entry(runtime, project_id)


def _sift_probe_schedule_up(runtime: MachineRuntime, index: int) -> None:
    schedule = runtime.upgrade_probe_schedule
    positions = runtime.upgrade_probe_schedule_positions
    while index:
        parent = (index - 1) // 2
        if schedule[parent] <= schedule[index]:
            return
        schedule[parent], schedule[index] = schedule[index], schedule[parent]
        positions[schedule[parent][2]] = parent
        positions[schedule[index][2]] = index
        index = parent


def _sift_probe_schedule_down(runtime: MachineRuntime, index: int) -> None:
    schedule = runtime.upgrade_probe_schedule
    positions = runtime.upgrade_probe_schedule_positions
    while True:
        left = index * 2 + 1
        right = left + 1
        smallest = index
        if left < len(schedule) and schedule[left] < schedule[smallest]:
            smallest = left
        if right < len(schedule) and schedule[right] < schedule[smallest]:
            smallest = right
        if smallest == index:
            return
        schedule[index], schedule[smallest] = schedule[smallest], schedule[index]
        positions[schedule[index][2]] = index
        positions[schedule[smallest][2]] = smallest
        index = smallest


def _remove_probe_schedule_entry(runtime: MachineRuntime, project_id: str) -> None:
    schedule = getattr(runtime, "upgrade_probe_schedule", None)
    positions = getattr(runtime, "upgrade_probe_schedule_positions", None)
    if not isinstance(schedule, list) or not isinstance(positions, dict):
        return
    index = positions.pop(project_id, None)
    if index is None:
        return
    last_entry = schedule.pop()
    if index == len(schedule):
        return
    schedule[index] = last_entry
    positions[last_entry[2]] = index
    parent = (index - 1) // 2
    if index and schedule[index] < schedule[parent]:
        _sift_probe_schedule_up(runtime, index)
    else:
        _sift_probe_schedule_down(runtime, index)


def _pop_due_probe(runtime: MachineRuntime) -> tuple[float, int, str]:
    schedule = runtime.upgrade_probe_schedule
    due_entry = schedule[0]
    _remove_probe_schedule_entry(runtime, due_entry[2])
    return due_entry


def _replace_sorted_project_id(project_ids: list[str], project_id: str, include: bool) -> None:
    index = bisect_left(project_ids, project_id)
    present = index < len(project_ids) and project_ids[index] == project_id
    if include and not present:
        insort(project_ids, project_id)
    elif not include and present:
        project_ids.pop(index)


def _update_discovery_summary_project(
    runtime: MachineRuntime,
    status: dict[str, Any],
    *,
    update_runtime_sets: bool = True,
) -> None:
    """Update one cached project and its sorted result summaries in place."""
    project_id = status.get("project_id")
    if not isinstance(project_id, str):
        return
    project_indexes = getattr(runtime, "upgrade_discovery_project_index", None)
    if not isinstance(project_indexes, dict):
        return
    project_index = project_indexes.get(project_id)
    if not isinstance(project_index, int):
        return

    projects = runtime.upgrade_discovery_project_list
    pending = bool(status.get("pending"))
    projects[project_index] = status
    runtime.upgrade_discovery_projects[project_id] = status

    pending_project_ids = runtime.upgrade_discovery_pending_project_ids
    _replace_sorted_project_id(pending_project_ids, project_id, pending)
    if update_runtime_sets:
        if pending:
            runtime.upgrade_pending_projects.add(project_id)
        else:
            runtime.upgrade_pending_projects.discard(project_id)

    runnable = pending and bool(status.get("can_run"))
    _replace_sorted_project_id(runtime.upgrade_discovery_runnable_project_ids, project_id, runnable)
    if update_runtime_sets:
        if runnable:
            runtime.upgrade_runnable_projects.add(project_id)
        else:
            runtime.upgrade_runnable_projects.discard(project_id)

    admission_blocked = pending and bool(status.get("admission_blocked"))
    if update_runtime_sets:
        if admission_blocked:
            runtime.upgrade_admission_blocked_projects.add(project_id)
        else:
            runtime.upgrade_admission_blocked_projects.discard(project_id)

    if update_runtime_sets:
        if pending and upgrade_blocks_idle_census(status):
            runtime.upgrade_census_blocked_projects.add(project_id)
        else:
            runtime.upgrade_census_blocked_projects.discard(project_id)
        if pending and pending_upgrade_requires_completion(status):
            runtime.upgrade_idle_blocked_projects.add(project_id)
        else:
            runtime.upgrade_idle_blocked_projects.discard(project_id)

    inaccessible_positions = runtime.upgrade_discovery_inaccessible_positions
    inaccessible_index = bisect_left(inaccessible_positions, project_index)
    was_inaccessible = (
        inaccessible_index < len(inaccessible_positions) and inaccessible_positions[inaccessible_index] == project_index
    )
    is_inaccessible = status.get("state") == "inaccessible"
    if is_inaccessible:
        if was_inaccessible:
            runtime.upgrade_discovery_inaccessible_projects[inaccessible_index] = status
        else:
            inaccessible_positions.insert(inaccessible_index, project_index)
            runtime.upgrade_discovery_inaccessible_projects.insert(inaccessible_index, status)
    elif was_inaccessible:
        inaccessible_positions.pop(inaccessible_index)
        runtime.upgrade_discovery_inaccessible_projects.pop(inaccessible_index)

    summary = runtime.upgrade_discovery_summary
    inaccessible = bool(runtime.upgrade_discovery_inaccessible_projects)
    has_pending = bool(pending_project_ids)
    summary["aggregate_state"] = "inaccessible" if inaccessible else "pending" if has_pending else "complete"
    summary["all_roots_complete"] = not inaccessible and not has_pending


def _cached_discovery_result(runtime: MachineRuntime) -> dict[str, Any]:
    return dict(runtime.upgrade_discovery_summary)


def _rebuild_discovery_cache(
    runtime: MachineRuntime,
    revision: int,
    bindings: tuple[ProjectBinding, ...],
    projects: list[dict[str, Any]],
) -> None:
    project_ids = tuple(binding.project_id for binding in bindings)
    project_index = {project_id: index for index, project_id in enumerate(project_ids)}
    project_by_id = {status["project_id"]: status for status in projects if isinstance(status.get("project_id"), str)}
    ordered_projects = [project_by_id[project_id] for project_id in project_ids if project_id in project_by_id]
    # Discovery returns one status per binding. Keeping the index aligned with
    # the registry makes later status replacements constant-time.
    if len(ordered_projects) != len(project_ids):
        project_ids = tuple(project_id for project_id in project_ids if project_id in project_by_id)
        project_index = {project_id: index for index, project_id in enumerate(project_ids)}

    pending_ids = {status["project_id"] for status in ordered_projects if status.get("pending")}
    runnable_ids = {status["project_id"] for status in ordered_projects if status.get("can_run")}
    admission_blocked_ids = {status["project_id"] for status in ordered_projects if status.get("admission_blocked")}
    inaccessible_entries = [
        (index, status) for index, status in enumerate(ordered_projects) if status.get("state") == "inaccessible"
    ]

    runtime.upgrade_pending_projects = pending_ids
    runtime.upgrade_idle_blocked_projects = _idle_blocked_project_ids(ordered_projects, pending_ids)
    runtime.upgrade_census_blocked_projects = _idle_blocked_project_ids(
        ordered_projects, pending_ids, upgrade_blocks_idle_census
    )
    runtime.upgrade_runnable_projects = runnable_ids
    runtime.upgrade_admission_blocked_projects = admission_blocked_ids
    runtime.upgrade_discovery_project_ids = project_ids
    runtime.upgrade_discovery_project_index = project_index
    runtime.upgrade_discovery_project_list = ordered_projects
    runtime.upgrade_discovery_projects = project_by_id
    runtime.upgrade_discovery_pending_project_ids = sorted(pending_ids)
    runtime.upgrade_discovery_runnable_project_ids = sorted(runnable_ids)
    runtime.upgrade_discovery_inaccessible_positions = [index for index, _ in inaccessible_entries]
    runtime.upgrade_discovery_inaccessible_projects = [status for _, status in inaccessible_entries]
    runtime.upgrade_binding_by_id = {binding.project_id: binding for binding in bindings}

    runtime.upgrade_probe_schedule = []
    runtime.upgrade_probe_schedule_positions = {}
    runtime.upgrade_probe_schedule_sequence = 0
    deadlines = _ProbeDeadlineMap(runtime)
    runtime.upgrade_probe_deadlines = deadlines
    for status in ordered_projects:
        if not status.get("pending"):
            continue
        deadline = _probe_deadline(status)
        deadlines[status["project_id"]] = deadline if deadline is not None else _inaccessible_probe_deadline()

    inaccessible = bool(runtime.upgrade_discovery_inaccessible_projects)
    has_pending = bool(runtime.upgrade_discovery_pending_project_ids)
    runtime.upgrade_discovery_summary = {
        "projects": ordered_projects,
        "inaccessible_projects": runtime.upgrade_discovery_inaccessible_projects,
        "pending_project_ids": runtime.upgrade_discovery_pending_project_ids,
        "runnable_project_ids": runtime.upgrade_discovery_runnable_project_ids,
        "aggregate_state": "inaccessible" if inaccessible else "pending" if has_pending else "complete",
        "all_roots_complete": not inaccessible and not has_pending,
        "discovery_source": "machine_registry",
    }
    runtime.upgrade_discovery_complete = True
    # Publish the registry revision last.  Readers that could not acquire the
    # discovery lock treat the cache as unknown for the whole rebuild, so they
    # can never accept a new revision with partially replaced cache contents.
    runtime.upgrade_registry_revision = revision


@dataclass(frozen=True, slots=True)
class MachineUpgradeBudget:
    """Hard upper bounds for one machine-agent upgrade pass."""

    max_projects: int = 4
    max_slices: int = 4
    max_records: int = 256
    max_metadata_ops: int = 128
    max_io_bytes: int = 1024 * 1024
    min_pass_interval_seconds: float = 1.0

    def __post_init__(self) -> None:
        if type(self.max_projects) is not int or self.max_projects <= 0:
            raise ValueError("max_projects must be a positive integer")
        if type(self.max_slices) is not int or self.max_slices <= 0:
            raise ValueError("max_slices must be a positive integer")
        for name in ("max_records", "max_metadata_ops", "max_io_bytes"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.min_pass_interval_seconds <= 0:
            raise ValueError("min_pass_interval_seconds must be positive")


class MachineUpgradeWorker:
    """Demand-started worker that never occupies the scheduling-critical call path."""

    def __init__(self, runtime: MachineRuntime, budget: MachineUpgradeBudget | None = None) -> None:
        self.runtime = runtime
        self.budget = budget or MachineUpgradeBudget()
        self._advance_budget = budget
        self._stop = Event()
        self._thread = Thread(target=self._run, name="qexp-machine-upgrade", daemon=True)

    @property
    def is_alive(self) -> bool:
        return self._thread.is_alive()

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        owner = getattr(self.runtime, "group_source_owner", None)
        if owner is not None:
            owner.shutdown()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _run(self) -> None:
        try:
            # One worker invocation is one machine budget.  The next agent cycle may demand-start
            # another invocation; a migration can never monopolize the machine process until its
            # full history is converted.
            if not self._stop.is_set():
                advance_registered_upgrades(self.runtime, budget=self._advance_budget)
        finally:
            # No worker or timer is retained.  The cache contains only bounded journal deadlines;
            # it is refreshed after each executed slice or at the declared next probe deadline.
            self.runtime.upgrade_next_pass_at = time.monotonic() + self.budget.min_pass_interval_seconds


# QQTOOLS-COMPAT-0037: Automatic L1 discovery and activation of legacy cursor_v1 and activating Projects.
def _load_activation_recovery_config(binding: ProjectBinding) -> tuple[Any, str]:
    """Return (recovery_cfg, activation_state) for 'legacy'/'activating' bindings, else (None, state)."""
    from dataclasses import replace
    from pathlib import Path

    from ..config_types import RootConfig
    from ..layout import load_machine_record
    from ..runtime.project_activation import read_project_id
    from ..runtime.project_contract import pending_initialization
    from ..runtime.project_format import (
        read_project_schema,
        schema_version_path,
        validate_project_schema_for_activation,
    )

    probe_cfg = RootConfig(
        shared_root=binding.shared_root,
        project_root=binding.shared_root.parent,
        machine_name=binding.machine_name,
        runtime_root=Path(binding.runtime_root) if binding.runtime_root else binding.shared_root,
    )
    if not schema_version_path(probe_cfg).exists():
        return None, "unverified"
    if pending_initialization(probe_cfg) is not None:
        return None, "initializing"
    schema = read_project_schema(probe_cfg)
    activation_state = validate_project_schema_for_activation(schema)
    if activation_state == "ranked":
        return None, "ranked"

    actual_pid = read_project_id(binding.shared_root)
    if actual_pid != binding.project_id:
        raise RuntimeError(
            f"Project identity mismatch for {binding.shared_root}: expected {binding.project_id!r}, got {actual_pid!r}."
        )
    record = load_machine_record(probe_cfg) or {}
    machine = record.get("machine")
    runtime_root = machine.get("runtime_root") if isinstance(machine, dict) else binding.runtime_root
    if not isinstance(runtime_root, str) or not runtime_root:
        raise RuntimeError(
            f"machine {binding.machine_name!r} has no valid standalone runtime_root in {binding.shared_root}."
        )
    return replace(probe_cfg, runtime_root=Path(runtime_root)), activation_state


# QQTOOLS-COMPAT-0037: Peer-capability-gated status classification for legacy cursor_v1 activation.
def _ranked_queue_activation_discovery_status(
    binding: ProjectBinding,
    rec_cfg: Any,
    activation_state: str,
) -> dict[str, Any]:
    from ..runtime.upgrade.ranked_queue_activation import _verify_active_peers_ranked_capable

    if activation_state == "activating":
        return {
            "project_id": binding.project_id,
            "shared_root": str(binding.shared_root),
            "root_state": "activating",
            "state": "runnable",
            "phase": "activation",
            "source_protocol": "cursor_v1",
            "target_protocol": "ranked_queue_v1",
            "blockers": [],
            "pending": True,
            "can_run": True,
            "admission_blocked": True,
            "migration_blocked": False,
            "last_progress_at": None,
            "next_probe_at": None,
            "pause": None,
            "repair": None,
            "migrations": [],
        }

    missing_peers = _verify_active_peers_ranked_capable(rec_cfg)
    can_activate = not missing_peers
    blockers = [] if can_activate else [f"peers_missing_ranked_queue_v1:{','.join(missing_peers)}"]
    return {
        "project_id": binding.project_id,
        "shared_root": str(binding.shared_root),
        "root_state": "legacy",
        "state": "runnable" if can_activate else "waiting",
        "phase": "activation",
        "source_protocol": "cursor_v1",
        "target_protocol": "ranked_queue_v1",
        "blockers": blockers,
        "pending": True,
        "can_run": can_activate,
        "admission_blocked": True,
        "migration_blocked": False,
        "last_progress_at": None,
        "next_probe_at": None,
        "pause": None,
        "repair": None,
        "migrations": [],
    }


def _inspect_binding_upgrade_status(binding: ProjectBinding, *, discover_when_idle: bool) -> dict[str, Any]:
    rec_cfg, activation_state = _load_activation_recovery_config(binding)
    if rec_cfg is not None:
        return _ranked_queue_activation_discovery_status(binding, rec_cfg, activation_state)
    b_cfg = binding.root_config(require_initialized=False)
    coordinator = UpgradeCoordinator(b_cfg)
    status = coordinator.status()
    if discover_when_idle and (
        status.get("state") in {"idle", "completed"}
        or (
            status.get("state") == "waiting"
            and all(item.get("state") == "completed" for item in status.get("migrations", ()))
        )
    ):
        # A remounted Project may have only completed historical migrations.
        # Discover newly applicable work under the coordinator lock.
        status = coordinator.discover()
    return status


def inspect_project_upgrade(binding: ProjectBinding) -> dict[str, Any]:
    """Report the admission blocker even when this Project cannot be opened for writes."""
    try:
        return _inspect_binding_upgrade_status(binding, discover_when_idle=False)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        unsupported = isinstance(exc, UnsupportedFormatError)
        return {
            "project_id": binding.project_id,
            "shared_root": str(binding.shared_root),
            "root_state": "unverified",
            "state": "repair_required" if unsupported else "inaccessible",
            "phase": None,
            "source_protocol": None,
            "target_protocol": None,
            "pending": True,
            "admission_blocked": unsupported,
            "migration_blocked": True,
            "last_progress_at": None,
            "blockers": [f"registered_root_inaccessible:{exc}"],
            "pause": None,
            "repair": None,
            "migrations": [],
        }


def inspect_registered_upgrades(
    runtime: MachineRuntime, *, bindings: Iterable[ProjectBinding] | None = None, runtime_id: str | None = None
) -> dict[str, Any]:
    """Inspect upgrades for an observed roster, or load the current registry when omitted."""
    if bindings is None:
        _revision, bindings = runtime.load_registry()
    projects: list[dict[str, Any]] = []
    inaccessible: list[dict[str, Any]] = []
    for binding in bindings:
        base = {
            **binding.to_dict(),
            "discovery_source": "machine_registry",
        }
        state = (
            runtime.binding_state(binding)
            if runtime_id is None
            else runtime.binding_state(binding, runtime_id=runtime_id)
        )
        status = inspect_project_upgrade(binding)
        project = {**base, "state": state, "upgrade": status}
        if status.get("state") == "inaccessible":
            inaccessible.append(project)
        projects.append(project)
    pending = [item for item in projects if item["upgrade"].get("pending")]
    return {
        "projects": projects,
        "inaccessible_projects": inaccessible,
        "aggregate_state": "inaccessible" if inaccessible else ("pending" if pending else "complete"),
        "pending_project_ids": [item["project_id"] for item in pending],
        "all_roots_complete": not inaccessible and not pending,
        "discovery_source": "machine_registry",
        "discovery_boundary": "locally_registered_bindings",
    }


def discover_registered_upgrades(runtime: MachineRuntime, *, force: bool = False) -> dict[str, Any]:
    """Serialize cache mutation while letting hot readers reuse a busy cache."""
    acquired = runtime.upgrade_discovery_lock.acquire(blocking=force)
    if not acquired:
        if getattr(runtime, "upgrade_discovery_complete", False):
            current_revision = runtime.load_registry_snapshot()[0]
            if (
                not runtime.upgrade_discovery_unknown
                and getattr(runtime, "upgrade_registry_revision", None) == current_revision
            ):
                return _cached_discovery_result(runtime)
            runtime.upgrade_discovery_unknown = True
            stale = _cached_discovery_result(runtime)
            stale["discovery_stale"] = True
            stale["aggregate_state"] = "unknown"
            stale["all_roots_complete"] = False
            return stale
        runtime.upgrade_discovery_lock.acquire()
        acquired = True
    try:
        runtime.upgrade_discovery_unknown = True
        while True:
            starting_revision = runtime.load_registry_snapshot()[0]
            result = _discover_registered_upgrades_locked(runtime, force=force)
            if runtime.load_registry_snapshot()[0] == starting_revision:
                runtime.upgrade_discovery_unknown = False
                return result
            force = True
    finally:
        if acquired:
            runtime.upgrade_discovery_lock.release()


def _discover_registered_upgrades_locked(runtime: MachineRuntime, *, force: bool = False) -> dict[str, Any]:
    """Perform startup or binding-change discovery and cache only bounded metadata."""
    revision, bindings = runtime.load_registry_snapshot()
    if (
        not force
        and getattr(runtime, "upgrade_discovery_complete", False)
        and getattr(runtime, "upgrade_registry_revision", None) == revision
    ):
        deadlines = runtime.upgrade_probe_deadlines
        schedule = runtime.upgrade_probe_schedule
        binding_by_id = runtime.upgrade_binding_by_id
        pending_ids = runtime.upgrade_pending_projects
        probe_budget = max(0, runtime.upgrade_probe_budget)
        probes = 0
        stale_entries = 0
        now = time.monotonic()
        while schedule and probes < probe_budget and stale_entries < probe_budget:
            deadline, _sequence, project_id = schedule[0]
            if deadline > now:
                break
            _pop_due_probe(runtime)
            if deadlines.get(project_id) != deadline or project_id not in pending_ids:
                stale_entries += 1
                if project_id not in pending_ids:
                    deadlines.pop(project_id, None)
                continue
            probes += 1
            binding = binding_by_id.get(project_id)
            if binding is None:
                continue
            try:
                status = _inspect_binding_upgrade_status(binding, discover_when_idle=True)
            except (OSError, RuntimeError, ValueError, KeyError, TypeError):
                deadlines[project_id] = _inaccessible_probe_deadline()
                continue
            status["project_id"] = project_id
            _update_discovery_summary_project(runtime, status)
            if not status.get("pending"):
                deadlines.pop(project_id, None)
            else:
                deadlines[project_id] = _probe_deadline(status) or _inaccessible_probe_deadline()
        return _cached_discovery_result(runtime)

    projects: list[dict[str, Any]] = []
    for binding in bindings:
        try:
            status = _inspect_binding_upgrade_status(binding, discover_when_idle=True)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
            unsupported = isinstance(exc, UnsupportedFormatError)
            status = {
                "project_id": binding.project_id,
                "shared_root": str(binding.shared_root),
                "root_state": "unverified",
                "state": "repair_required" if unsupported else "inaccessible",
                "phase": None,
                "source_protocol": None,
                "target_protocol": None,
                "blockers": [str(exc)],
                "pending": True,
                "can_run": False,
                "admission_blocked": unsupported,
                "migration_blocked": True,
                "last_progress_at": None,
                "next_probe_at": None,
                "pause": None,
                "repair": None,
                "migrations": [],
                "error": str(exc),
            }
        status["project_id"] = binding.project_id
        projects.append(status)
    _rebuild_discovery_cache(runtime, revision, bindings, projects)
    return _cached_discovery_result(runtime)


def advance_registered_upgrades(
    runtime: MachineRuntime,
    *,
    force_discovery: bool = False,
    budget: MachineUpgradeBudget | None = None,
) -> dict[str, Any]:
    """Advance upgrades without allowing an older discovery to replace a newer cache."""
    with runtime.upgrade_discovery_lock:
        runtime.upgrade_discovery_unknown = True
        starting_revision = runtime.load_registry_snapshot()[0]
        result = _advance_registered_upgrades_locked(runtime, force_discovery=force_discovery, budget=budget)
        while runtime.load_registry_snapshot()[0] != starting_revision:
            starting_revision = runtime.load_registry_snapshot()[0]
            _discover_registered_upgrades_locked(runtime, force=True)
        runtime.upgrade_discovery_unknown = False
        return result


def _advance_registered_upgrades_locked(
    runtime: MachineRuntime,
    *,
    force_discovery: bool = False,
    budget: MachineUpgradeBudget | None = None,
) -> dict[str, Any]:
    """Discover applicable work and advance pending projects in fair bounded slices."""
    budget = budget or MachineUpgradeBudget()
    discovery = _discover_registered_upgrades_locked(runtime, force=force_discovery)
    _revision, bindings = runtime.load_registry()

    # QQTOOLS-COMPAT-0037: Re-probe cached legacy projects awaiting peer capability during explicit advance passes.
    if not force_discovery:
        discovered_by_id = {
            item.get("project_id"): item
            for item in discovery.get("projects", ())
            if isinstance(item.get("project_id"), str)
        }
        reprobed = 0
        for binding in bindings:
            if reprobed >= budget.max_projects:
                break
            cached_item = discovered_by_id.get(binding.project_id)
            if not isinstance(cached_item, dict) or cached_item.get("root_state") != "legacy":
                continue
            if cached_item.get("state") != "waiting":
                continue
            reprobed += 1
            try:
                refreshed = _inspect_binding_upgrade_status(binding, discover_when_idle=True)
            except (OSError, RuntimeError, ValueError, KeyError, TypeError):
                continue
            refreshed["project_id"] = binding.project_id
            _update_discovery_summary_project(runtime, refreshed)
        if reprobed:
            discovery = _cached_discovery_result(runtime)

    pending_ids: set[str] = set(discovery.get("pending_project_ids", ()))
    discovered_projects = list(discovery.get("projects", ()))
    inaccessible_projects = list(discovery.get("inaccessible_projects", ()))
    if not inaccessible_projects:
        inaccessible_projects = [item for item in discovered_projects if item.get("state") == "inaccessible"]
    discovery_facts = {
        "inaccessible_projects": inaccessible_projects,
        "aggregate_state": "inaccessible" if inaccessible_projects else "pending" if pending_ids else "complete",
        "all_roots_complete": not inaccessible_projects and not pending_ids,
        "discovery_boundary": "locally_registered_bindings",
    }
    if not pending_ids:
        runtime.upgrade_pending_projects = set()
        runtime.upgrade_idle_blocked_projects = set()
        runtime.upgrade_census_blocked_projects = set()
        return {
            "projects": [],
            "slices": 0,
            "pending_project_ids": [],
            "worker_state": "idle",
            "discovery_source": "machine_registry",
            **discovery_facts,
        }

    runnable_ids = set(getattr(runtime, "upgrade_runnable_projects", pending_ids))
    ordered = [
        binding for binding in bindings if binding.project_id in pending_ids and binding.project_id in runnable_ids
    ]
    cursor = _load_upgrade_cursor(runtime)
    ordered = _rotate_bindings(ordered, cursor)
    results: list[dict[str, Any]] = []
    records_used = 0
    metadata_ops_used = 0
    io_bytes_used = 0
    for binding in ordered[: budget.max_projects]:
        if len(results) >= budget.max_slices:
            break
        # A project can only start a slice when its declared bounds fit the remaining machine
        # budget.  This preserves a hard per-pass cap independent of registered-root count.
        activation_outcome: dict[str, Any] | None = None
        rec_cfg: Any = None
        activation_state = "ranked"
        try:
            # QQTOOLS-COMPAT-0037: Peer-gated automatic activation of legacy cursor_v1 & recovery of activating Projects.
            rec_cfg, activation_state = _load_activation_recovery_config(binding)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
            rec_cfg = None
            activation_state = "error"
            activation_error = exc
        else:
            activation_error = None

        if rec_cfg is not None:
            from ..layout import load_machine_record
            from ..runtime.admission_factories import PeersMissingCapabilityError, authorize_admin_recovery_context
            from ..runtime.project_activation import read_project_id
            from ..runtime.upgrade.ranked_queue_activation import activate_ranked_queue
            from .project_io.fence import CallableMutationFence

            if (
                records_used + 1 > budget.max_records
                or metadata_ops_used + 1 > budget.max_metadata_ops
                or io_bytes_used + 1 > budget.max_io_bytes
            ):
                continue

            def _verify_discovery_binding() -> None:
                if read_project_id(binding.shared_root) != binding.project_id:
                    raise RuntimeError(
                        f"Project identity mismatch for {binding.shared_root}: expected {binding.project_id!r}."
                    )
                if load_machine_record(rec_cfg) is None:
                    raise RuntimeError(f"machine {binding.machine_name!r} has no machine record.")

            try:
                recovery_ctx = authorize_admin_recovery_context(
                    shared_root=rec_cfg.shared_root,
                    project_root=rec_cfg.project_root,
                    machine_name=rec_cfg.machine_name,
                    runtime_root=rec_cfg.runtime_root,
                    expected_project_id=binding.project_id,
                    fence=CallableMutationFence(check=_verify_discovery_binding),
                    canonical_paths=False,
                    resume_only=(activation_state == "activating"),
                    check_peer_capabilities=True,
                )
                activation_outcome = activate_ranked_queue(recovery_ctx)
                b_cfg = binding.root_config()
                result = UpgradeCoordinator(b_cfg).advance()
                result["ranked_queue"] = activation_outcome
                if not result.get("pending") and result.get("state") == "idle":
                    result["state"] = "completed"
            except PeersMissingCapabilityError:
                waiting_status = _ranked_queue_activation_discovery_status(binding, rec_cfg, "legacy")
                _update_discovery_summary_project(runtime, waiting_status, update_runtime_sets=False)
                next_runnable_waiting = set(getattr(runtime, "upgrade_runnable_projects", set()))
                next_runnable_waiting.discard(binding.project_id)
                runtime.upgrade_runnable_projects = next_runnable_waiting
                runnable_ids.discard(binding.project_id)
                pending_ids.add(binding.project_id)
                continue
            except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                if activation_state == "legacy" and "registered peers lack" in str(exc):
                    waiting_status = _ranked_queue_activation_discovery_status(binding, rec_cfg, "legacy")
                    _update_discovery_summary_project(runtime, waiting_status, update_runtime_sets=False)
                    runnable_ids.discard(binding.project_id)
                    pending_ids.add(binding.project_id)
                    continue
                result = {
                    "project_id": binding.project_id,
                    "shared_root": str(binding.shared_root),
                    "state": "repair_required",
                    "pending": True,
                    "can_run": False,
                    "admission_blocked": True,
                    "migration_blocked": True,
                    "phase": "activation",
                    "source_protocol": "cursor_v1",
                    "target_protocol": "ranked_queue_v1",
                    "last_progress_at": None,
                    "blockers": [str(exc)],
                    "migrations": [],
                    "pause": None,
                    "repair": None,
                }
            active = {}
        else:
            try:
                if activation_error is not None:
                    raise activation_error
                b_cfg = binding.root_config()
                status = UpgradeCoordinator(b_cfg).status()
            except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                status = {"migrations": [], "error": str(exc)}
                b_cfg = None
            active = next((item for item in status.get("migrations", ()) if item.get("state") != "completed"), {})
            if (
                records_used + int(active.get("max_records_per_slice", 1)) > budget.max_records
                or metadata_ops_used + int(active.get("max_metadata_ops_per_slice", 1)) > budget.max_metadata_ops
                or io_bytes_used + int(active.get("max_io_bytes_per_slice", 1)) > budget.max_io_bytes
            ):
                continue
            try:
                if b_cfg is None:
                    b_cfg = binding.root_config()
                result = UpgradeCoordinator(b_cfg).advance()
            except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                result = {
                    "project_id": binding.project_id,
                    "shared_root": str(binding.shared_root),
                    "state": "repair_required",
                    "pending": True,
                    "admission_blocked": True,
                    "migration_blocked": True,
                    "phase": None,
                    "source_protocol": None,
                    "target_protocol": None,
                    "last_progress_at": None,
                    "blockers": [str(exc)],
                    "migrations": [],
                    "pause": None,
                    "repair": None,
                }
        results.append(result)
        records_used += int(active.get("max_records_per_slice", 1))
        metadata_ops_used += int(active.get("max_metadata_ops_per_slice", 1))
        io_bytes_used += int(active.get("max_io_bytes_per_slice", 1))
        if result.get("pending"):
            pending_ids.add(binding.project_id)
        else:
            pending_ids.discard(binding.project_id)
        cursor = binding.project_id
    runtime.upgrade_pending_projects = pending_ids
    current_projects = {
        item.get("project_id"): item for item in discovered_projects if isinstance(item.get("project_id"), str)
    }
    current_projects.update({item["project_id"]: item for item in results if isinstance(item.get("project_id"), str)})
    runtime.upgrade_idle_blocked_projects = _idle_blocked_project_ids(list(current_projects.values()), pending_ids)
    runtime.upgrade_census_blocked_projects = _idle_blocked_project_ids(
        list(current_projects.values()), pending_ids, upgrade_blocks_idle_census
    )
    next_runnable = set(runnable_ids)
    for item in results:
        if item.get("pending") and item.get("can_run"):
            next_runnable.add(item["project_id"])
        else:
            next_runnable.discard(item["project_id"])
        deadline = _probe_deadline(item)
        if deadline is None:
            runtime.upgrade_probe_deadlines.pop(item["project_id"], None)
        else:
            runtime.upgrade_probe_deadlines[item["project_id"]] = deadline
    runtime.upgrade_runnable_projects = next_runnable & pending_ids
    for item in results:
        if item.get("admission_blocked"):
            runtime.upgrade_admission_blocked_projects.add(item["project_id"])
        else:
            runtime.upgrade_admission_blocked_projects.discard(item["project_id"])
    for item in results:
        _update_discovery_summary_project(runtime, item, update_runtime_sets=False)
    if cursor is not None:
        _save_upgrade_cursor(runtime, cursor)
    worker_state = "runnable" if any(item.get("state") in {"runnable", "completed"} for item in results) else "waiting"
    current_discovery_facts = {
        **discovery_facts,
        "aggregate_state": "inaccessible" if inaccessible_projects else "pending" if pending_ids else "complete",
        "all_roots_complete": not inaccessible_projects and not pending_ids,
    }
    return {
        "projects": results,
        "slices": len(results),
        "pending_project_ids": sorted(pending_ids),
        "worker_state": worker_state,
        "budget_used": {
            "records": records_used,
            "metadata_ops": metadata_ops_used,
            "io_bytes": io_bytes_used,
            "workers": 1,
            "queued_work": max(0, len(ordered) - len(results)),
        },
        "discovery_source": "machine_registry",
        **current_discovery_facts,
    }


def _rotate_bindings(bindings: list[ProjectBinding], cursor: str | None) -> list[ProjectBinding]:
    if not bindings or cursor is None:
        return bindings
    for index, binding in enumerate(bindings):
        if binding.project_id == cursor:
            return bindings[index + 1 :] + bindings[: index + 1]
    return bindings


def _load_upgrade_cursor(runtime: MachineRuntime) -> str | None:
    path = runtime.paths["upgrade_cursor"]
    if not path.exists():
        return None
    value = read_json(path).get("cursor", {}).get("next_project_id")
    return value if isinstance(value, str) else None


def _save_upgrade_cursor(runtime: MachineRuntime, project_id: str) -> None:
    atomic_replace(
        runtime.paths["upgrade_cursor"],
        {"cursor": {"next_project_id": project_id}},
    )


__all__ = [
    "MachineUpgradeBudget",
    "MachineUpgradeWorker",
    "advance_registered_upgrades",
    "discover_registered_upgrades",
    "inspect_registered_upgrades",
]
