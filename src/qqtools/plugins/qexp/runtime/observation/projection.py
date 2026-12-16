"""Durable Task observation projection backed by framed event logs and local SQLite WAL cache."""

from __future__ import annotations

import re
import sqlite3
import stat
import uuid
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterator

from ..locks import exclusive, is_schema_writer_lock_held
from ..paths import shared_paths, task_path
from ..placement import base_placement
from ..project_activation import project_activation_transaction
from ..project_format import project_id, validate_project_format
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
from .local_cache import CacheViewChanged, LocalObservationCache

if TYPE_CHECKING:
    from ..records import TaskRecord


OBSERVATION_VERSION = 2
MAX_STATE_BYTES = 64 * 1024
_GENERATION_PATTERN = re.compile(r"^[0-9a-f]{32}$")
_STATE_FIELDS = frozenset({"version", "project_id", "generation", "state", "revision", "dirty", "build", "counts"})
_STATES = frozenset({"building", "active", "degraded"})
_MAX_RECENCY_SECOND = 253_402_300_799  # 9999-12-31T23:59:59Z
_RECENCY_KEY_PATTERN = re.compile(r"([0-9]{12})-(.+)")


@dataclass(frozen=True, slots=True)
class CandidateRead:
    """One bounded candidate page tied to a projection snapshot."""

    generation: str
    keys: tuple[str, ...]
    exhausted: bool
    revision: int


def build_task_view(task: TaskRecord) -> dict[str, Any]:
    """Build the canonical Fork B+ summary view dict for an authoritative TaskRecord."""
    claim = task.claim_control.get("active_claim") or {}
    placement = base_placement(task).to_dict()
    return {
        "task_id": task.task_id,
        "name": task.name,
        "group": task.group_name,
        "phase": task.state["projection"],
        "reason": task.state.get("reason"),
        "gpus": task.spec.requested_gpus,
        "placement": placement,
        "queue_rank": task.queue_rank,
        "paused": task.is_paused,
        "current_attempt_id": task.attempt_control["current_attempt_id"],
        "claim_machine": claim.get("machine_name"),
    }


def observation_path(cfg: object) -> Path:
    """Return the filesystem root for the Task observation projection state."""
    return shared_paths(cfg.shared_root)["indexes"] / "task-observation"


def observation_lock_path(cfg: object) -> Path:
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
    lock_path = observation_lock_path(cfg)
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


def inspect_observation(cfg: object, *, verify_streams: bool = False) -> dict[str, Any]:
    """Return advisory state without allowing malformed state to escape as healthy."""
    try:
        state = read_state(cfg)
        if verify_streams and state and state["state"] == "active" and not state["dirty"]:
            try:
                event_log.verify_committed_tails(cfg, state["generation"])
            except event_log.CommittedTailError:
                return {**_status(state), "state": "degraded", "dirty": True, "reason": "committed_tail_lost"}
        return _status(state)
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


def is_committed(cfg: object, task: TaskRecord) -> bool:
    """Staged files have no visible membership until their Submission commits."""
    return _submission_state(cfg, task) == "committed"


def _submission_state(cfg: object, task: TaskRecord) -> str:
    from ..submission_control import read_submission_state

    operation = task.submission_operation_id
    try:
        return read_submission_state(cfg, operation, should_request_repair=False) if operation else "committed"
    except FileNotFoundError as exc:
        raise ValueError(f"Missing Submission evidence for Task {task.task_id!r}.") from exc


def _publish(
    cfg: object, write_truth: Callable[[], None], make_events: Callable[[], list[dict[str, Any]]] | None
) -> None:
    """Only the writer that invalidated a clean generation may restore it."""
    with exclusive(observation_lock_path(cfg)):
        state = read_state(cfg)
        if state is None or state["dirty"] or state["state"] == "degraded":
            # A fresh capture under this same lock will include the mutation.
            write_truth()
            return
        state["revision"] += 1
        # Wake even a settled observation lane if this process never appends.
        with project_activation_transaction(cfg, "observation_publication"):
            write_state(cfg, {**state, "state": "degraded", "dirty": True})
        write_truth()
        if make_events is None:
            return
        try:
            event_log.append_events(cfg, state["generation"], make_events(), publish=True)
            write_state(cfg, state)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError):
            # Truth committed. The durable invalidation drives background repair
            # even if the process dies before it can report the append failure.
            check_mutation_fence(observation_path(cfg))


def publish_task(
    cfg: object, task: TaskRecord, write_truth: Callable[[], None], *, stage_truth: Callable[[], None] | None = None
) -> None:
    """Stage an invisible member or publish a standalone membership change."""
    try:
        state = _submission_state(cfg, task)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        # Preserve recovery writes without certifying an unknown membership.
        _publish(cfg, write_truth, None)
        return
    if state == "committing" and stage_truth is not None:
        # The Submission already has durable maintenance work. Commit wakes the scheduler.
        stage_truth()
        return
    if state != "committed":
        write_truth()
        return
    _publish(cfg, write_truth, lambda: [event_log.task_to_upsert_event(task)])


def publish_submission_tasks(cfg: object, tasks: list[TaskRecord], write_truth: Callable[[], None]) -> None:
    """Publish all members, including files recovered from a previous staging pass."""
    _publish(cfg, write_truth, lambda: [event_log.task_to_upsert_event(task) for task in tasks])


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
    _publish(
        cfg,
        write_truth,
        lambda: [
            event_log.task_to_delete_event(
                task_id,
                previous,
                permanent=permanent,
                submission_operation_id=submission_operation_id,
            )
        ],
    )


@dataclass(slots=True)
class ReadRetry:
    """One retry shared by view acquisition and Dashboard enrichment."""

    used: bool = False

    def take(self) -> bool:
        if self.used:
            return False
        self.used = True
        return True


@contextmanager
def read_view(
    cfg: object, state: dict[str, Any], *, retry: ReadRetry | None = None
) -> Iterator[tuple[LocalObservationCache, int]]:
    """Reacquire a view only before any candidate query and only on proven progress."""
    retry = retry or ReadRetry()
    with LocalObservationCache(cfg) as cache:
        while True:
            with ExitStack() as view:
                try:
                    watermark = view.enter_context(cache.read_view(state["generation"]))
                except CacheViewChanged:
                    current = read_state(cfg)
                    if current == state:
                        raise
                else:
                    current = read_state(cfg)
                    if current == state:
                        yield cache, watermark
                        return
            if current is None or current["state"] != "active" or current["dirty"]:
                raise _observation_error("index_unavailable", "Task observation index is unavailable.")
            if current["generation"] != state["generation"] or current["revision"] <= state["revision"]:
                raise _observation_error("index_unavailable", "Task observation view is no longer valid.")
            if not retry.take():
                raise _observation_error("index_unavailable", "Task observation changed during synchronization.")
            state = current


def read_candidates(
    cfg: object,
    phase: str | None,
    group: str | None,
    after: str | None,
    expected_generation: str | None,
    max_candidates: int,
    *,
    name: str | None = None,
    prefix: str | None = None,
) -> CandidateRead:
    """Read one bounded indexed candidate page from the local SQLite WAL cache."""
    from .api import ObservationError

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
        with read_view(cfg, state) as (cache, watermark):
            if prefix is None:
                keys, exhausted = cache.query_candidates(
                    phase=phase, group=group, name=name, after=after, limit=max_candidates
                )
            else:
                keys, exhausted = cache.query_prefix_candidates(prefix, phase=phase, group=group, limit=max_candidates)
    except ObservationError:
        raise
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
    if not isinstance(prefix, str) or not prefix:
        raise _observation_error("invalid_argument", "prefix must be a non-empty string.")
    return read_candidates(cfg, phase, group, None, None, max_candidates, prefix=prefix)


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
    "publish_submission_tasks",
    "read_view",
    "publish_task",
    "read_candidates",
    "read_prefix_candidates",
    "read_state",
    "is_committed",
    "write_state",
]
