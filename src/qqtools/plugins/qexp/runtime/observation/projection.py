"""Durable Task observation projection backed by framed event logs and local SQLite WAL cache."""

from __future__ import annotations

import os
import re
import shutil
import sqlite3
import stat
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterator

from ..locks import _canonical_shared_root, exclusive, is_schema_writer_lock_held, schema_lock
from ..paths import shared_paths, task_path
from ..project_format import TASK_EVENTS_CAPABILITY, project_id, schema_version_path, validate_project_format
from ..records import TASK_ID_PATTERN, TASK_PHASES
from ..store import (
    atomic_replace,
    check_mutation_fence,
    read_json,
    read_json_limited,
    require_json_size,
    sync_directory_fenced,
)
from . import event_log
from .local_cache import LocalObservationCache

if TYPE_CHECKING:
    from ..records import TaskRecord


OBSERVATION_VERSION = 2
MAX_STATE_BYTES = 64 * 1024
MAX_CANDIDATE_PAGES = 1024
MAX_CANDIDATE_BYTES = 8 * 1024 * 1024
_GENERATION_PATTERN = re.compile(r"^[0-9a-f]{32}$")
_STATE_FIELDS = frozenset({"version", "project_id", "generation", "state", "revision", "dirty", "build", "counts"})
_STATES = frozenset({"building", "active", "degraded"})
_MAX_RECENCY_SECOND = 253_402_300_799  # 9999-12-31T23:59:59Z
_RECENCY_KEY_PATTERN = re.compile(r"([0-9]{12})-(.+)")
_preloaded_previous_task: ContextVar[tuple[Path, str, TaskRecord | None] | None] = ContextVar(
    "qexp_preloaded_previous_task", default=None
)


@contextmanager
def _preloaded_previous_task_scope(
    cfg: object,
    task_id: str,
    previous: TaskRecord | None,
) -> Iterator[None]:
    token = _preloaded_previous_task.set((_canonical_shared_root(cfg), task_id, previous))
    try:
        yield
    finally:
        _preloaded_previous_task.reset(token)


@dataclass(frozen=True, slots=True)
class CandidateRead:
    """One bounded candidate page tied to a projection snapshot."""

    generation: str
    keys: tuple[str, ...]
    exhausted: bool
    revision: int


def build_task_view(task: TaskRecord) -> dict[str, Any]:
    """Build the canonical summary view dict for an authoritative TaskRecord."""
    claim = task.claim_control.get("active_claim") or {}
    if task.is_ranked_queue and task.placement is not None and task.scheduling is not None:
        machines = task.placement.get("machines") or []
        home_display = "group" if task.placement.get("mode") == "group" else ",".join(machines)
        return {
            "task_id": task.task_id,
            "name": task.name,
            "group": task.group_name,
            "phase": task.state["projection"],
            "reason": task.state.get("reason"),
            "gpus": task.spec.requested_gpus,
            "home_machine": home_display,
            "queue_scope": "ranked_v3",
            "placement": dict(task.placement),
            "queue_rank": task.scheduling["queue_rank"],
            "paused": task.scheduling["paused"],
            "current_attempt_id": task.attempt_control["current_attempt_id"],
            "claim_machine": claim.get("machine_name"),
        }
    return {
        "task_id": task.task_id,
        "name": task.name,
        "group": task.group_name,
        "phase": task.state["projection"],
        "reason": task.state.get("reason"),
        "gpus": task.spec.requested_gpus,
        "home_machine": task.placement_policy["home_machine"],
        "queue_scope": task.placement_runtime["queue_scope"],
        "current_attempt_id": task.attempt_control["current_attempt_id"],
        "claim_machine": claim.get("machine_name"),
    }


def observation_path(cfg: object) -> Path:
    """Return the filesystem root for the Task observation projection state."""
    return shared_paths(cfg.shared_root)["indexes"] / "task-observation"


def _observation_lock_path(cfg: object) -> Path:
    return shared_paths(cfg.shared_root)["locks"] / "task-observation.lock"


def _project_id(cfg: object) -> str:
    return project_id(cfg.shared_root)


def _validate_state(cfg: object, value: object) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != _STATE_FIELDS:
        raise ValueError("Task observation state has missing or unknown fields.")
    if type(value["version"]) is not int or value["version"] != OBSERVATION_VERSION:
        raise ValueError("Task observation state version is unsupported.")
    if value["project_id"] != _project_id(cfg):
        raise ValueError("Task observation state belongs to another project.")
    generation = value["generation"]
    if not isinstance(generation, str) or _GENERATION_PATTERN.fullmatch(generation) is None:
        raise ValueError("Task observation generation is invalid.")
    if value["state"] not in _STATES:
        raise ValueError("Task observation state value is invalid.")
    if type(value["revision"]) is not int or value["revision"] < 0:
        raise ValueError("Task observation revision is invalid.")
    if type(value["dirty"]) is not bool:
        raise ValueError("Task observation dirty marker is invalid.")
    if value["build"] is not None and not isinstance(value["build"], dict):
        raise ValueError("Task observation build state must be an object or null.")
    counts = value["counts"]
    if (
        not isinstance(counts, dict)
        or set(counts) != set(TASK_PHASES)
        or any(type(count) is not int or count < 0 for count in counts.values())
    ):
        raise ValueError("Task observation phase counts are invalid.")
    require_json_size(value, max_bytes=MAX_STATE_BYTES, record_type="task_observation_state")
    return value


def read_state(cfg: object) -> dict[str, Any] | None:
    """Read and validate the bounded observation state, or return ``None`` if absent."""
    path = observation_path(cfg) / "state.json"
    try:
        if not stat.S_ISREG(path.lstat().st_mode):
            raise ValueError("Task observation state must be a regular file.")
        value = read_json_limited(path, max_bytes=MAX_STATE_BYTES)
    except FileNotFoundError:
        return None
    return _validate_state(cfg, value)


def _fsync_directory_chain(path: Path, stop: Path) -> None:
    current = path
    while True:
        sync_directory_fenced(current)
        if current == stop or current.parent == current:
            return
        current = current.parent


def write_state(cfg: object, state: dict[str, Any]) -> None:
    """Atomically persist a validated, bounded observation state."""
    value = _validate_state(cfg, state)
    root = observation_path(cfg)
    check_mutation_fence(root)
    try:
        metadata = root.lstat()
    except FileNotFoundError:
        created = True
    else:
        if not stat.S_ISDIR(metadata.st_mode):
            raise ValueError(f"Task observation root must be a real directory: {root}")
        created = False
    state_path = root / "state.json"
    sync_ancestors = created or not state_path.exists()
    root.mkdir(parents=True, exist_ok=True)
    require_json_size(value, max_bytes=MAX_STATE_BYTES, record_type="task_observation_state")
    atomic_replace(state_path, value)
    if sync_ancestors:
        _fsync_directory_chain(root.parent, cfg.shared_root)


def new_state(cfg: object, *, state: str = "building") -> dict[str, Any]:
    """Create an in-memory state record for a fresh UUID generation/epoch."""
    if state not in _STATES:
        raise ValueError("Task observation state must be building, active, or degraded.")
    return {
        "version": OBSERVATION_VERSION,
        "project_id": _project_id(cfg),
        "generation": uuid.uuid4().hex,
        "state": state,
        "revision": 0,
        "dirty": False,
        "build": None,
        "counts": dict.fromkeys(TASK_PHASES, 0),
    }


def initialize_generation(cfg: object, state: dict[str, Any]) -> Path:
    """Create a fresh task-events epoch directory with an empty initial snapshot."""
    value = _validate_state(cfg, state)
    return event_log.initialize_epoch(cfg, value["generation"])


def initialize_empty(cfg: object) -> None:
    """Durably activate an empty event-log projection for a provably new root."""
    lock_path = _observation_lock_path(cfg)
    with exclusive(lock_path):
        root = observation_path(cfg)
        if root.exists() and any(root.iterdir()):
            raise RuntimeError("empty Task observation initialization requires a new projection root.")
        state = new_state(cfg, state="active")
        initialize_generation(cfg, state)
        write_state(cfg, state)


def _status(state: dict[str, Any] | None, *, degraded: bool = False) -> dict[str, Any]:
    if degraded:
        return {"state": "degraded", "generation": None, "dirty": True, "revision": None}
    if state is None:
        return {"state": "absent", "generation": None, "dirty": False, "revision": None}
    return {key: state[key] for key in ("state", "generation", "dirty", "revision")}


def inspect_observation(cfg: object) -> dict[str, Any]:
    """Return advisory state without allowing malformed state to escape as healthy."""
    try:
        return _status(read_state(cfg))
    except (OSError, TypeError, ValueError):
        return _status(None, degraded=True)


def _validate_task_id(task_id: str) -> str:
    if not isinstance(task_id, str) or not 1 <= len(task_id) <= 250 or TASK_ID_PATTERN.fullmatch(task_id) is None:
        raise ValueError("task_id is invalid or exceeds the 250-character observation bound.")
    return task_id


def _recency_key(task_id: str, timestamp: str) -> str:
    value = datetime.fromisoformat(timestamp)
    if value.tzinfo is None or value.utcoffset() != timezone.utc.utcoffset(None) or value.microsecond:
        raise ValueError("Task phase change timestamp must be in UTC at second resolution.")
    seconds = int(value.timestamp())
    return f"{_MAX_RECENCY_SECOND - seconds:012d}-{task_id}"


def decode_recency_key(key: str) -> tuple[str, str]:
    """Return the UTC ISO-8601 timestamp and original Task ID from a recency key."""
    match = _RECENCY_KEY_PATTERN.fullmatch(key)
    if match is None:
        raise ValueError("Task observation recency key is malformed.")
    inverted, task_id = match.groups()
    _validate_task_id(task_id)
    timestamp = datetime.fromtimestamp(_MAX_RECENCY_SECOND - int(inverted), timezone.utc)
    return timestamp.isoformat().replace("+00:00", "Z"), task_id


def _load_previous_task(cfg: object, task_id: str) -> TaskRecord | None:
    from ..records import TaskRecord

    path = task_path(cfg.shared_root, task_id)
    try:
        value = read_json(path)
    except FileNotFoundError:
        return None
    previous = TaskRecord.from_dict(value)
    if previous.task_id != task_id:
        raise ValueError("Task truth ID does not match its path.")
    return previous


def sync_task(cfg: object, state: dict[str, Any], previous: TaskRecord | None, current: TaskRecord | None) -> None:
    """Append one Task observation delta event to the active/building epoch."""
    state = _validate_state(cfg, state)
    if previous is None and current is None:
        return
    task_id = current.task_id if current is not None else previous.task_id
    _validate_task_id(task_id)
    if previous is not None and previous.task_id != task_id:
        raise ValueError("Previous Task ID does not match the publication path.")
    if current is not None and current.task_id != task_id:
        raise ValueError("Current Task ID does not match the publication path.")
    epoch = state["generation"]
    if not event_log.epoch_dir(cfg, epoch).is_dir():
        raise OSError(f"Task observation epoch directory is missing: {epoch}")
    if current is not None:
        event = event_log.task_to_upsert_event(current)
    else:
        event = event_log.task_to_delete_event(task_id, previous, permanent=False)
    event_log.append_events(cfg, epoch, [event])


def _degrade_and_activate_repair(cfg: object, state: dict[str, Any] | None, task_id: str) -> None:
    try:
        with exclusive(_observation_lock_path(cfg)):
            try:
                latest = read_state(cfg)
            except (OSError, TypeError, ValueError):
                latest = None
            base = latest if latest is not None else (state if state is not None else new_state(cfg, state="degraded"))
            degraded = dict(base)
            degraded["state"] = "degraded"
            degraded["dirty"] = True
            degraded["revision"] = int(degraded.get("revision", 0)) + 1
            write_state(cfg, degraded)
            from ..maintenance_outbox import activate_work, prepare_target_work

            descriptor = prepare_target_work(
                cfg,
                kind="task_observation",
                target_id="project",
                phase="task_publication",
                cursor={"projection_generation": degraded["generation"], "task_id": task_id},
            )
            activate_work(cfg, descriptor)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        check_mutation_fence(observation_path(cfg))


def _safe_read_state(cfg: object) -> tuple[dict[str, Any] | None, bool]:
    try:
        return read_state(cfg), True
    except (OSError, TypeError, ValueError):
        return None, False


def _append_or_degrade(
    cfg: object,
    events: list[dict[str, Any]],
    *,
    anchor_task_id: str,
) -> None:
    state, readable = _safe_read_state(cfg)
    if not readable or state is None or state["state"] == "degraded" or state["dirty"]:
        _degrade_and_activate_repair(cfg, state, anchor_task_id)
        return
    epoch = state["generation"]
    try:
        event_log.append_events(cfg, epoch, events)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        check_mutation_fence(observation_path(cfg))
        # Truth is committed. Event-log append failure must never turn a
        # successful scheduler mutation into a failed mutation.
        _degrade_and_activate_repair(cfg, state, anchor_task_id)


def publish_task(cfg: object, task: TaskRecord, write_truth: Callable[[TaskRecord | None], None]) -> None:
    """Publish Task truth and append its observation upsert event."""
    _validate_task_id(task.task_id)
    if not is_schema_writer_lock_held(cfg):
        validate_project_format(cfg)
    preloaded = _preloaded_previous_task.get()
    if preloaded is not None:
        _preloaded_previous_task.set(None)
        preloaded_root, preloaded_task_id, preloaded_previous = preloaded
        if preloaded_root == _canonical_shared_root(cfg) and preloaded_task_id == task.task_id:
            previous = preloaded_previous
        else:
            previous = _load_previous_task(cfg, task.task_id)
    else:
        previous = _load_previous_task(cfg, task.task_id)
    write_truth(previous)
    try:
        event = event_log.task_to_upsert_event(task)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        state, _ = _safe_read_state(cfg)
        _degrade_and_activate_repair(cfg, state, task.task_id)
        return
    _append_or_degrade(cfg, [event], anchor_task_id=task.task_id)


def publish_new_tasks_batch(cfg: object, tasks: list[TaskRecord]) -> None:
    """Append observation upsert events for a batch of already-persisted new Tasks in one write."""
    if not tasks:
        return
    for task in tasks:
        _validate_task_id(task.task_id)
    if not is_schema_writer_lock_held(cfg):
        validate_project_format(cfg)
    try:
        events = [event_log.task_to_upsert_event(task) for task in tasks]
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        state, _ = _safe_read_state(cfg)
        _degrade_and_activate_repair(cfg, state, tasks[0].task_id)
        return
    _append_or_degrade(cfg, events, anchor_task_id=tasks[0].task_id)


def delete_task_truth(
    cfg: object,
    task_id: str,
    write_truth: Callable[[], None],
    *,
    permanent: bool = False,
    submission_operation_id: str | None = None,
) -> None:
    """Publish durable Task deletion and append its observation delete tombstone."""
    _validate_task_id(task_id)
    if not is_schema_writer_lock_held(cfg):
        validate_project_format(cfg)
    # Read Task truth directly before unlink regardless of observation state.
    previous = _load_previous_task(cfg, task_id)
    write_truth()
    try:
        event = event_log.task_to_delete_event(
            task_id,
            previous,
            permanent=permanent,
            submission_operation_id=submission_operation_id,
        )
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        state, _ = _safe_read_state(cfg)
        _degrade_and_activate_repair(cfg, state, task_id)
        return
    _append_or_degrade(cfg, [event], anchor_task_id=task_id)


def read_candidates(
    cfg: object,
    phase: str | None,
    group: str | None,
    after: str | None,
    expected_generation: str | None,
    max_candidates: int,
    *,
    name: str | None = None,
) -> CandidateRead:
    """Read one bounded indexed candidate page from the local SQLite WAL cache."""
    try:
        validate_project_format(cfg)
    except (OSError, TypeError, ValueError) as exc:
        raise _observation_error("index_unavailable", "Task observation schema is unreadable.", exc) from exc
    if type(max_candidates) is not int or max_candidates <= 0:
        raise _observation_error("invalid_argument", "max_candidates must be a positive integer.")

    state = _read_query_state(cfg)
    _check_generation(state, expected_generation)
    epoch = state["generation"]
    if not event_log.epoch_dir(cfg, epoch).is_dir():
        raise _observation_error("index_unavailable", "Task observation epoch directory is missing.")
    try:
        with LocalObservationCache(cfg) as cache:
            watermark = cache.sync(epoch)
            keys, exhausted = cache.query_candidates(
                phase=phase,
                group=group,
                name=name,
                after=after,
                limit=max_candidates,
            )
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, sqlite3.Error) as exc:
        raise _observation_error("index_unavailable", "Task observation cache could not be read.", exc) from exc
    return CandidateRead(epoch, keys, exhausted, watermark)


def read_prefix_candidates(
    cfg: object,
    prefix: str,
    *,
    phase: str | None = None,
    group: str | None = None,
    max_candidates: int = 20,
) -> CandidateRead:
    """Read bounded Task ID prefix matches from the local SQLite WAL cache."""
    try:
        validate_project_format(cfg)
    except (OSError, TypeError, ValueError) as exc:
        raise _observation_error("index_unavailable", "Task observation schema is unreadable.", exc) from exc
    if not isinstance(prefix, str) or not prefix:
        raise _observation_error("invalid_argument", "prefix must be a non-empty string.")
    if type(max_candidates) is not int or max_candidates <= 0:
        raise _observation_error("invalid_argument", "max_candidates must be a positive integer.")

    state = _read_query_state(cfg)
    epoch = state["generation"]
    if not event_log.epoch_dir(cfg, epoch).is_dir():
        raise _observation_error("index_unavailable", "Task observation epoch directory is missing.")
    try:
        with LocalObservationCache(cfg) as cache:
            watermark = cache.sync(epoch)
            keys, exhausted = cache.query_prefix_candidates(
                prefix,
                phase=phase,
                group=group,
                limit=max_candidates,
            )
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, sqlite3.Error) as exc:
        raise _observation_error("index_unavailable", "Task observation cache could not be read.", exc) from exc
    return CandidateRead(epoch, keys, exhausted, watermark)


def _read_query_state(cfg: object) -> dict[str, Any]:
    try:
        state = read_state(cfg)
    except (OSError, TypeError, ValueError) as exc:
        raise _observation_error("index_unavailable", "Task observation state is unreadable.", exc) from exc
    if state is None:
        raise _observation_error("index_not_ready", "Task observation index is not initialized.")
    if state["state"] == "degraded" or state["dirty"]:
        raise _observation_error("index_unavailable", "Task observation index is unavailable.")
    if state["state"] == "building":
        raise _observation_error("index_not_ready", "Task observation index is building.")
    return state


def _check_generation(state: dict[str, Any], expected_generation: str | None) -> None:
    if expected_generation is not None and expected_generation != state["generation"]:
        raise _observation_error("cursor_expired", "Task observation cursor generation has expired.")


def check_read(cfg: object, generation: str, revision: int) -> None:
    """Verify that a page's projection epoch and event-log watermark remain valid."""
    try:
        validate_project_format(cfg)
    except (OSError, TypeError, ValueError) as exc:
        raise _observation_error("index_unavailable", "Task observation schema is unreadable.", exc) from exc
    state = _read_query_state(cfg)
    if state["generation"] != generation:
        raise _observation_error("cursor_expired", "Task observation cursor generation has expired.")
    try:
        current_watermark = event_log.current_stream_watermark(cfg, generation)
    except (OSError, ValueError, TypeError) as exc:
        raise _observation_error("index_unavailable", "Task observation watermark could not be checked.", exc) from exc
    if current_watermark != revision:
        raise _observation_error("index_unavailable", "Task observation index changed during the page read.")


def upgrade_to_task_events_v1(cfg: object) -> dict[str, Any]:
    """Perform the owner-approved L2 single-release cutover from IndexTree to task-events-v1.

    Snapshots all live `tasks/*.json` into `indexes/task-events/<epoch>/snapshots/00000001.json`,
    records `"task-events-v1"` in `schema/version.json` `required_capabilities` (failing closed
    any unupgraded 1.4.1 writer), activates `indexes/task-observation/state.json`, and deletes
    `indexes/task-observation/generations/`.
    """
    from ..tasks import load_task

    with schema_lock(cfg.shared_root):
        validate_project_format(cfg)
        with exclusive(_observation_lock_path(cfg)):
            tasks_dir = shared_paths(cfg.shared_root)["tasks"]
            initial_tasks: dict[str, dict[str, Any]] = {}
            counts = dict.fromkeys(TASK_PHASES, 0)
            if tasks_dir.is_dir():
                for entry in sorted(os.scandir(tasks_dir), key=lambda item: item.name):
                    if not entry.name.endswith(".json"):
                        continue
                    tid = entry.name[:-5]
                    if TASK_ID_PATTERN.fullmatch(tid) is None:
                        continue
                    if not entry.is_file(follow_symlinks=False):
                        continue
                    task = load_task(cfg, tid)
                    event = event_log.task_to_upsert_event(task)
                    event_log.merge_event_into_map(initial_tasks, event)
                    phase = event["phase"]
                    if phase in counts:
                        counts[phase] += 1

            state = new_state(cfg, state="active")
            state["counts"] = counts
            epoch = state["generation"]
            event_log.initialize_epoch(cfg, epoch, initial_tasks=initial_tasks)
            write_state(cfg, state)

            # Record task-events-v1 in schema/version.json required_capabilities.
            schema_file = schema_version_path(cfg)
            schema_doc = read_json(schema_file)
            schema_body = dict(schema_doc["schema"])
            caps = list(schema_body.get("required_capabilities", []))
            if TASK_EVENTS_CAPABILITY not in caps:
                caps.append(TASK_EVENTS_CAPABILITY)
            schema_body["required_capabilities"] = caps
            atomic_replace(schema_file, {**schema_doc, "schema": schema_body})

            # Remove retired IndexTree generations directory.
            legacy_generations = observation_path(cfg) / "generations"
            removed_legacy = False
            if legacy_generations.exists():
                check_mutation_fence(legacy_generations)
                shutil.rmtree(legacy_generations)
                sync_directory_fenced(observation_path(cfg))
                removed_legacy = True

            return {
                "generation": epoch,
                "task_count": len(initial_tasks),
                "removed_legacy_generations": removed_legacy,
            }


def _observation_error(code: str, message: str, cause: BaseException | None = None) -> Exception:
    from .api import ObservationError

    error = ObservationError(code, message)
    if cause is not None:
        error.__cause__ = cause
    return error


__all__ = [
    "CandidateRead",
    "build_task_view",
    "check_read",
    "decode_recency_key",
    "delete_task_truth",
    "initialize_empty",
    "initialize_generation",
    "inspect_observation",
    "new_state",
    "observation_path",
    "publish_new_tasks_batch",
    "publish_task",
    "read_candidates",
    "read_prefix_candidates",
    "read_state",
    "sync_task",
    "upgrade_to_task_events_v1",
    "write_state",
]
