"""Format-7 shared project layout, sharding constants, and path validation for ``qexp.project``.

Owns ``OBSERVATION_SHARD_COUNT``, ``DEPENDENCY_SHARD_COUNT``, ``ready_owner_scope_key``,
and Format-7 shared path construction (including reserved L4 ``notifications/`` and ``progress-v3/``).
"""

from __future__ import annotations

import os
import posixpath
import re
import stat
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, ClassVar, Final, Literal

from ..kernel import (
    AttemptId,
    BucketAddress,
    Digest,
    GroupName,
    MachineName,
    OperationId,
    PlacementMode,
    ScopeKey,
    TaskId,
    TaskPlacement,
    TaskRecord,
    TxId,
    ValidationError,
    machine_subset_id,
    stable_shard_index,
)
from ..storage import (
    InvalidFileTypeError,
    IoBoundaryViolationError,
    ReadOnlyViolationError,
    SymlinkRejectedError,
    check_io_boundary,
)

# Sharding constants (single source of truth for L1 project/ and L2 projections/).
OBSERVATION_SHARD_COUNT: Final[int] = 16
DEPENDENCY_SHARD_COUNT: Final[int] = 16

# Format-7 per-file byte limits.
INITIALIZING_SENTINEL_MAX_BYTES: Final[int] = 2 * 1024
IDEMPOTENCY_MAX_BYTES: Final[int] = 2 * 1024
LEASE_MAX_BYTES: Final[int] = 2 * 1024

SCHEMA_MAX_BYTES: Final[int] = 4 * 1024
IDENTITY_MAX_BYTES: Final[int] = 4 * 1024
HINT_MAX_BYTES: Final[int] = 4 * 1024
RANK_AUTHORITY_MAX_BYTES: Final[int] = 4 * 1024
CLOCK_OBSERVATION_MAX_BYTES: Final[int] = 4 * 1024
DECISION_COLD_MAX_BYTES: Final[int] = 4 * 1024

TOMBSTONE_MAX_BYTES: Final[int] = 8 * 1024
GATHER_SLOT_MAX_BYTES: Final[int] = 8 * 1024
REGISTRATION_MAX_BYTES: Final[int] = 8 * 1024
MACHINE_DECLARATION_MAX_BYTES: Final[int] = 8 * 1024
RESERVATION_MAX_BYTES: Final[int] = 8 * 1024
LEASE_POLICY_MAX_BYTES: Final[int] = 8 * 1024
PROJECT_CONFIG_MAX_BYTES: Final[int] = 8 * 1024
MOUNT_QUALIFICATION_MAX_BYTES: Final[int] = 8 * 1024
CLAIM_ARCHIVE_MAX_BYTES: Final[int] = 8 * 1024
EVENT_MAX_BYTES: Final[int] = 8 * 1024
NOTIFICATION_MAX_BYTES: Final[int] = 8 * 1024

TASK_MAX_BYTES: Final[int] = 16 * 1024
GROUP_MAX_BYTES: Final[int] = 16 * 1024
SCOPE_FENCE_MAX_BYTES: Final[int] = 16 * 1024
SCOPE_PAGE_MAX_BYTES: Final[int] = 16 * 1024
SUBMISSION_MANIFEST_MAX_BYTES: Final[int] = 16 * 1024
SUBMISSION_PAGE_MAX_BYTES: Final[int] = 16 * 1024
DEPENDENCY_GRAPH_MAX_BYTES: Final[int] = 16 * 1024
DEPENDENCY_TX_MAX_BYTES: Final[int] = 16 * 1024
DEPENDENCY_PAGE_MAX_BYTES: Final[int] = 16 * 1024
OBLIGATION_OUTBOX_MAX_BYTES: Final[int] = 16 * 1024
OBLIGATION_ITEM_MAX_BYTES: Final[int] = 16 * 1024
ATTEMPT_ARCHIVE_MAX_BYTES: Final[int] = 16 * 1024
DETACHED_PAGE_MAX_BYTES: Final[int] = 16 * 1024
RELEASE_PAGE_MAX_BYTES: Final[int] = 16 * 1024
GROUP_INTERVAL_PAGE_MAX_BYTES: Final[int] = 16 * 1024
PROGRESS_SNAPSHOT_MAX_BYTES: Final[int] = 16 * 1024
MACHINE_STATE_AGENT_MAX_BYTES: Final[int] = 16 * 1024

MACHINE_STATE_GPU_MAX_BYTES: Final[int] = 32 * 1024
MACHINE_STATE_SUMMARY_MAX_BYTES: Final[int] = 32 * 1024
BLOB_MAX_BYTES: Final[int] = 1024 * 1024

MachineStateSection = Literal["agent", "gpu", "summary"]
_VALID_SECTIONS: Final[frozenset[str]] = frozenset({"agent", "gpu", "summary"})

_CORE_DIR_RELPATHS: list[str] = []


def lexical_absolute_path(raw: Path | str) -> Path:
    """Return a lexically normalized absolute ``Path`` without dereferencing symlinks."""
    text = os.fspath(raw) if isinstance(raw, Path) else raw
    if type(text) is not str or not text or "\x00" in text:
        raise ValidationError("invalid_shared_root", f"Shared root must be non-empty path without NUL: {raw!r}.")
    normalized = posixpath.normpath(text if posixpath.isabs(text) else posixpath.join(os.getcwd(), text))
    return Path(normalized[1:] if normalized.startswith("//") and not normalized.startswith("///") else normalized)


def validate_no_symlink_components(path: Path | str) -> None:
    """Reject any symlink, ``..`` traversal, or non-directory ancestor along raw ``path``."""
    raw = os.fspath(path) if isinstance(path, Path) else path
    if type(raw) is not str or not raw or "\x00" in raw:
        raise ValidationError("invalid_shared_root", f"Shared root must be non-empty path without NUL: {path!r}.")
    joined = raw if posixpath.isabs(raw) else posixpath.join(os.getcwd(), raw)
    current = Path("/")
    exists = True
    for part in joined.split("/"):
        if not part or part == ".":
            continue
        if part == "..":
            raise ValidationError(
                "path_traversal_rejected",
                f"Parent traversal '..' rejected in shared root: {path!r}.",
            )
        current = current / part
        if not exists:
            continue
        try:
            st = os.lstat(current)
        except FileNotFoundError:
            exists = False
            continue
        if stat.S_ISLNK(st.st_mode):
            raise SymlinkRejectedError(f"symlink component rejected in shared root: {current}")
        if not stat.S_ISDIR(st.st_mode):
            raise InvalidFileTypeError(f"expected directory component in shared root: {current}")


def _coerce(value: Any, cls: type[Any], code: str) -> Any:
    if type(value) is cls:
        return value
    if type(value) is str:
        return cls.parse(value) if cls is AttemptId else cls(value)
    raise ValidationError(code, f"Expected {cls.__name__} or str, got {type(value).__name__}.")


def _token_str(value: object) -> str:
    raw = value.value if hasattr(value, "value") else value
    if type(raw) is int and raw >= 1:
        return str(raw)
    raise ValidationError("invalid_fencing_token", f"Expected positive fencing token int, got {value!r}.")


def observation_shard_index(task_id: TaskId | str) -> int:
    """Return the PYTHONHASHSEED-independent observation shard index in ``[0, 16)``."""
    return stable_shard_index(_coerce(task_id, TaskId, "invalid_task_id").value, OBSERVATION_SHARD_COUNT)


def observation_shard_scope_key(task_id: TaskId | str) -> ScopeKey:
    """Return the canonical ``obs:<00..0f>`` ``ScopeKey`` for ``task_id``."""
    return ScopeKey(f"obs:{observation_shard_index(task_id):02x}")


def dependency_shard_index(task_id: TaskId | str) -> int:
    """Return the PYTHONHASHSEED-independent dependency shard index in ``[0, 16)``."""
    return stable_shard_index(_coerce(task_id, TaskId, "invalid_task_id").value, DEPENDENCY_SHARD_COUNT)


def dependency_shard_scope_key(task_id: TaskId | str) -> ScopeKey:
    """Return the canonical ``dep:<00..0f>`` ``ScopeKey`` for ``task_id``."""
    return ScopeKey(f"dep:{dependency_shard_index(task_id):02x}")


def ready_eligibility_key(placement: TaskPlacement) -> str:
    """Return the canonical ready eligibility key using ``kernel.machine_subset_id``."""
    if type(placement) is not TaskPlacement:
        raise ValidationError("invalid_task_placement", f"Expected TaskPlacement, got {type(placement).__name__}.")
    if placement.mode is PlacementMode.GROUP:
        return "pool"
    if len(placement.machines) == 1:
        return f"pin.{placement.machines[0].value}"
    return f"subset.{machine_subset_id(placement.machines)}"


def ready_owner_scope_key(
    task_or_placement: TaskRecord | TaskPlacement | BucketAddress,
    *,
    group_name: GroupName | str | None = None,
) -> ScopeKey:
    """Return the canonical ``ready:<owner_key>`` ``ScopeKey`` for a Task, Placement, or BucketAddress."""
    if type(task_or_placement) is BucketAddress:
        if group_name is not None:
            raise ValidationError("invalid_scope_arguments", "group_name must not be passed with BucketAddress.")
        return ScopeKey(f"ready:{task_or_placement.owner_key}")
    if type(task_or_placement) is TaskRecord:
        if group_name is not None:
            explicit = _coerce(group_name, GroupName, "invalid_group_name")
            if task_or_placement.group_name != explicit:
                actual = None if task_or_placement.group_name is None else task_or_placement.group_name.value
                raise ValidationError("group_name_mismatch", f"{explicit.value!r} disagrees with {actual!r}.")
        resolved_group, placement = task_or_placement.group_name, task_or_placement.placement
    elif type(task_or_placement) is TaskPlacement:
        resolved_group = None if group_name is None else _coerce(group_name, GroupName, "invalid_group_name")
        placement = task_or_placement
    else:
        raise ValidationError(
            "invalid_scope_arguments",
            f"Expected TaskRecord, TaskPlacement, or BucketAddress, got {type(task_or_placement).__name__}.",
        )
    if resolved_group is not None:
        return ScopeKey(f"ready:group.{resolved_group.value}")
    if placement.mode is PlacementMode.GROUP:
        raise ValidationError("groupless_group_placement", "PlacementMode.GROUP requires a group_name.")
    if len(placement.machines) == 1:
        return ScopeKey(f"ready:machine.{placement.machines[0].value}")
    machine_subset_id(placement.machines)
    return ScopeKey("ready:standalone")


def _prop(rel: str, *, core_dir: bool = False, doc: str | None = None) -> property:
    if core_dir:
        _CORE_DIR_RELPATHS.append(rel)
    parts = tuple(rel.split("/"))
    return property(lambda self: self.shared_root.joinpath(*parts), doc=doc)


def _id(prefix: str, cls: type[Any], code: str, suffix: str = "", tail: str = "") -> Callable[..., Path]:
    head, end = tuple(prefix.split("/")), (tail,) if tail else ()

    def _build(self: ProjectLayout, ident: Any) -> Path:
        return self.shared_root.joinpath(*head, f"{_coerce(ident, cls, code).value}{suffix}", *end)

    return _build


@dataclass(frozen=True, slots=True)
class ProjectLayout:
    """Canonical Format-7 directory and file path layout for a ``<shared_root>`` (``.qexp``)."""

    shared_root: Path
    TASK_MAX_BYTES: ClassVar[int] = TASK_MAX_BYTES
    GROUP_MAX_BYTES: ClassVar[int] = GROUP_MAX_BYTES
    SCOPE_FENCE_MAX_BYTES: ClassVar[int] = SCOPE_FENCE_MAX_BYTES
    SUBMISSION_MANIFEST_MAX_BYTES: ClassVar[int] = SUBMISSION_MANIFEST_MAX_BYTES
    OBLIGATION_OUTBOX_MAX_BYTES: ClassVar[int] = OBLIGATION_OUTBOX_MAX_BYTES
    OBLIGATION_ITEM_MAX_BYTES: ClassVar[int] = OBLIGATION_ITEM_MAX_BYTES
    TOMBSTONE_MAX_BYTES: ClassVar[int] = TOMBSTONE_MAX_BYTES
    GATHER_SLOT_MAX_BYTES: ClassVar[int] = GATHER_SLOT_MAX_BYTES
    REGISTRATION_MAX_BYTES: ClassVar[int] = REGISTRATION_MAX_BYTES
    LEASE_MAX_BYTES: ClassVar[int] = LEASE_MAX_BYTES
    BLOB_MAX_BYTES: ClassVar[int] = BLOB_MAX_BYTES

    def __post_init__(self) -> None:
        object.__setattr__(self, "shared_root", lexical_absolute_path(self.shared_root))

    initializing_sentinel_file = _prop(".initializing-project.json")
    tmp_dir = _prop(".tmp", core_dir=True)
    schema_dir = _prop("schema", core_dir=True)
    schema_version_file = _prop("schema/version.json")
    project_dir = _prop("project", core_dir=True)
    identity_file = _prop("project/identity.json")
    lease_policy_file = _prop("project/lease-policy.json")
    launch_handoff_policy_file = _prop("project/launch-handoff-policy.json")
    progress_policy_file = _prop("project/progress-policy.json")
    mount_qualification_file = _prop("project/mount-qualification.json")
    registration_reservations_dir = _prop("project/registration-reservations", core_dir=True)
    locks_dir = _prop("locks", core_dir=True)
    schema_lock_file = _prop("locks/schema.lock")
    idempotency_locks_dir = _prop("locks/idempotency", core_dir=True)
    dependency_graph_lock_file = _prop("locks/dependency-graph.lock")
    group_locks_dir = _prop("locks/groups", core_dir=True)
    task_locks_dir = _prop("locks/tasks", core_dir=True)
    gather_locks_dir = _prop("locks/gathers", core_dir=True)
    rank_authority_lock_file = _prop("locks/rank-authority.lock")
    registrations_lock_file = _prop("locks/registrations.lock")
    machine_locks_dir = _prop("locks/machines", core_dir=True)
    project_config_lock_file = _prop("locks/project-config.lock")
    obligations_lock_file = _prop("locks/obligations.lock")
    progress_locks_dir = _prop("locks/progress", core_dir=True)
    scope_locks_dir = _prop("locks/scopes", core_dir=True)
    scope_ready_locks_dir = _prop("locks/scopes/ready", core_dir=True)
    scope_observation_locks_dir = _prop("locks/scopes/observation", core_dir=True)
    scope_dependency_locks_dir = _prop("locks/scopes/dependency", core_dir=True)
    hints_dir = _prop("hints", core_dir=True)
    activity_hint_file = _prop("hints/activity.json")
    blobs_dir = _prop("blobs", core_dir=True)
    idempotency_dir = _prop("idempotency/submissions", core_dir=True)
    operations_dir = _prop("operations", core_dir=True)
    submissions_dir = _prop("operations/submissions", core_dir=True)
    scheduling_dir = _prop("scheduling", core_dir=True)
    dependency_graph_dir = _prop("scheduling/dependency-graph", core_dir=True)
    dependency_tx_dir = _prop("scheduling/dependency-graph/tx", core_dir=True)
    dependency_pages_dir = _prop("scheduling/dependency-graph/pages", core_dir=True)
    rank_authority_dir = _prop("scheduling/rank-authority", core_dir=True)
    gathers_dir = _prop("scheduling/gathers", core_dir=True)
    scheduling_scopes_dir = _prop("scheduling/scopes", core_dir=True)
    groups_dir = _prop("groups", core_dir=True)
    tasks_dir = _prop("tasks", core_dir=True)
    attempts_dir = _prop("attempts", core_dir=True)
    claims_archive_dir = _prop("claims/archive", core_dir=True)
    tombstones_dir = _prop("tombstones", core_dir=True)
    obligations_dir = _prop("obligations", core_dir=True)
    obligation_outbox_dir = _prop("obligations/outbox", core_dir=True)
    obligation_outbox_pages_dir = _prop("obligations/outbox/pages", core_dir=True)
    obligation_items_dir = _prop("obligations/items", core_dir=True)
    obligation_retired_dir = _prop("obligations/retired", core_dir=True)
    machines_dir = _prop("machines", core_dir=True)
    clock_observations_dir = _prop("clock-observations", core_dir=True)
    events_dir = _prop("events", core_dir=True)
    logs_dir = _prop("logs", core_dir=True)
    notifications_dir = _prop("notifications", core_dir=True, doc="Reserved L4 directory owned by app/notifications/.")
    progress_dir = _prop("progress-v3", core_dir=True, doc="Reserved L4 directory owned by app/progress/projector.py.")
    indexes_dir = _prop("indexes", core_dir=True)
    observation_indexes_dir = _prop("indexes/observation", core_dir=True)
    observation_scopes_dir = _prop("indexes/observation/scopes", core_dir=True)
    observation_shards_dir = _prop("indexes/observation/shards", core_dir=True)
    dependency_indexes_dir = _prop("indexes/dependency", core_dir=True)
    dependency_scopes_dir = _prop("indexes/dependency/scopes", core_dir=True)
    dependency_shards_dir = _prop("indexes/dependency/shards", core_dir=True)
    ready_indexes_dir = _prop("indexes/ready", core_dir=True)

    registration_reservation_file = _id(
        "project/registration-reservations",
        MachineName,
        "invalid_machine_name",
        ".json",
    )
    idempotency_lock_file = _id("locks/idempotency", Digest, "invalid_digest", ".lock")
    group_lock_file = _id("locks/groups", GroupName, "invalid_group_name", ".lock")
    task_lock_file = _id("locks/tasks", TaskId, "invalid_task_id", ".lock")
    gather_lock_file = _id("locks/gathers", MachineName, "invalid_machine_name", ".lock")
    machine_lock_file = _id("locks/machines", MachineName, "invalid_machine_name", ".lock")
    progress_lock_file = _id("locks/progress", TaskId, "invalid_task_id", ".lock")
    blob_file = _id("blobs", Digest, "invalid_digest", ".json")
    idempotency_file = _id("idempotency/submissions", Digest, "invalid_digest", ".json")
    submission_dir = _id("operations/submissions", OperationId, "invalid_operation_id")
    submission_manifest_dir = _id("operations/submissions", OperationId, "invalid_operation_id", tail="manifest")
    submission_pages_dir = _id("operations/submissions", OperationId, "invalid_operation_id", tail="pages")
    gather_dir = _id("scheduling/gathers", MachineName, "invalid_machine_name")
    group_dir = _id("groups", GroupName, "invalid_group_name")
    group_intervals_dir = _id("groups", GroupName, "invalid_group_name", tail="intervals")
    task_dir = _id("tasks", TaskId, "invalid_task_id")
    task_decisions_dir = _id("tasks", TaskId, "invalid_task_id", tail="decisions")
    task_detached_dir = _id("tasks", TaskId, "invalid_task_id", tail="detached")
    task_releases_dir = _id("tasks", TaskId, "invalid_task_id", tail="releases")
    attempt_archive_dir = _id("attempts", TaskId, "invalid_task_id")
    task_claim_archive_dir = _id("claims/archive", TaskId, "invalid_task_id")
    tombstone_file = _id("tombstones", TaskId, "invalid_task_id", ".json")
    obligation_item_dir = _id("obligations/items", OperationId, "invalid_operation_id")
    machine_dir = _id("machines", MachineName, "invalid_machine_name")
    machine_record_file = _id("machines", MachineName, "invalid_machine_name", tail="machine.json")
    machine_registration_dir = _id("machines", MachineName, "invalid_machine_name", tail="registration")
    machine_state_dir = _id("machines", MachineName, "invalid_machine_name", tail="state")
    machine_clock_observations_dir = _id("clock-observations", MachineName, "invalid_machine_name")
    task_logs_dir = _id("logs", TaskId, "invalid_task_id")
    task_progress_dir = _id("progress-v3", TaskId, "invalid_task_id")

    def task_lease_file(self, task_id: TaskId | str, fencing_token: object) -> Path:
        return self.task_dir(task_id) / f"lease.{_token_str(fencing_token)}.json"

    def task_decision_file(self, task_id: TaskId | str, tx_id: TxId | str) -> Path:
        return self.task_decisions_dir(task_id) / f"{_coerce(tx_id, TxId, 'invalid_tx_id').value}.json"

    def machine_state_file(self, machine_name: MachineName | str, section: MachineStateSection) -> Path:
        if section not in _VALID_SECTIONS:
            raise ValidationError("invalid_machine_state_section", f"Unknown section: {section!r}.")
        return self.machine_state_dir(machine_name) / f"{section}.json"

    def _scope_parts(self, scope_key: ScopeKey) -> tuple[str, str]:
        if type(scope_key) is not ScopeKey:
            raise ValidationError("invalid_scope_key", f"Expected ScopeKey, got {type(scope_key).__name__}.")
        value = scope_key.value
        if value.startswith("ready:"):
            return ("ready", "catalog" if value == "ready:catalog" else value.removeprefix("ready:"))
        if value.startswith("obs:"):
            return ("observation", value.removeprefix("obs:"))
        return ("dependency", "graph" if value == "dep:graph" else value.removeprefix("dep:"))

    def scope_lock_file(self, scope_key: ScopeKey) -> Path:
        domain, name = self._scope_parts(scope_key)
        return self.scope_locks_dir / domain / f"{name}.lock"

    def scope_dir(self, scope_key: ScopeKey) -> Path:
        domain, name = self._scope_parts(scope_key)
        return (self.scheduling_scopes_dir if domain == "ready" else self.indexes_dir / domain / "scopes") / name

    def scope_pages_dir(self, scope_key: ScopeKey) -> Path:
        return self.scope_dir(scope_key) / "pages"

    def precreated_lock_files(self) -> tuple[Path, ...]:
        """Return fixed shared-domain lock files pre-created during project initialization."""
        fixed: list[Path] = [
            self.schema_lock_file,
            self.dependency_graph_lock_file,
            self.rank_authority_lock_file,
            self.registrations_lock_file,
            self.project_config_lock_file,
            self.obligations_lock_file,
            self.scope_lock_file(ScopeKey("ready:catalog")),
            self.scope_lock_file(ScopeKey("ready:standalone")),
            self.scope_lock_file(ScopeKey("dep:graph")),
        ]
        for idx in range(OBSERVATION_SHARD_COUNT):
            fixed.append(self.scope_lock_file(ScopeKey(f"obs:{idx:02x}")))
        for idx in range(DEPENDENCY_SHARD_COUNT):
            fixed.append(self.scope_lock_file(ScopeKey(f"dep:{idx:02x}")))
        return tuple(fixed)

    def attempt_log_file(self, task_id: TaskId | str, attempt_id: AttemptId | str) -> Path:
        tid = _coerce(task_id, TaskId, "invalid_task_id")
        aid = _coerce(attempt_id, AttemptId, "invalid_attempt_id")
        if aid.task_id != tid:
            raise ValidationError("attempt_task_mismatch", f"{aid.value!r} does not belong to {tid.value!r}.")
        return self.task_logs_dir(tid) / f"{aid.value}.log"

    def core_directories(self) -> tuple[Path, ...]:
        """Return the core Format-7 directories pre-created during project initialization."""
        return tuple(self.shared_root / rel for rel in _CORE_RELPATHS)


_CORE_RELPATHS: Final[tuple[str, ...]] = tuple(_CORE_DIR_RELPATHS)


def validate_safe_attempt_log_path(
    shared_root: Path | str,
    task_id: TaskId | str,
    attempt_id: AttemptId | str,
) -> Path:
    """Validate and return ``logs/<task_id>/<attempt_id>.log`` rejecting traversal, symlinks, and bad types."""
    layout = ProjectLayout(lexical_absolute_path(shared_root))
    tid = _coerce(task_id, TaskId, "invalid_task_id")
    aid = _coerce(attempt_id, AttemptId, "invalid_attempt_id")
    log_path = layout.attempt_log_file(tid, aid)
    task_logs_dir = layout.task_logs_dir(tid)
    if task_logs_dir.parent != layout.logs_dir or log_path.parent != task_logs_dir:
        raise ValidationError("unsafe_attempt_log_path", f"Attempt log path escapes logs/: {log_path}")
    for candidate, expect_dir in ((layout.logs_dir, True), (task_logs_dir, True), (log_path, False)):
        try:
            st = os.lstat(candidate)
        except FileNotFoundError:
            break
        if stat.S_ISLNK(st.st_mode):
            raise SymlinkRejectedError(f"symlink rejected for shared attempt log path: {candidate}")
        if (expect_dir and not stat.S_ISDIR(st.st_mode)) or (not expect_dir and not stat.S_ISREG(st.st_mode)):
            raise InvalidFileTypeError(f"unexpected file type for shared attempt log path: {candidate}")
    return log_path


_LOG_DIR_FLAGS: Final[int] = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
_LOG_FILE_FLAGS: Final[int] = (
    os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
)
_LOG_GUARD_ERRORS: Final[tuple[type[BaseException], ...]] = (ReadOnlyViolationError, IoBoundaryViolationError)


def _is_safe_relative_log_path(relative: Path) -> bool:
    if relative.is_absolute() or not relative.parts:
        return False
    return all(part not in {"", ".", ".."} and "\x00" not in part and "/" not in part for part in relative.parts)


def read_confined_log_tail(
    logs_root: Path,
    relative: Path,
    *,
    max_bytes: int,
    deadline: float | None = None,
) -> tuple[str, datetime] | None:
    """Read at most ``max_bytes`` from a symlink-free regular log file confined under ``logs_root``."""
    if (
        max_bytes <= 0
        or (deadline is not None and time.monotonic() >= deadline)
        or not _is_safe_relative_log_path(relative)
    ):
        return None
    check_io_boundary(logs_root)
    check_io_boundary(logs_root / relative)
    try:
        dir_fd = os.open(logs_root, _LOG_DIR_FLAGS)
    except OSError:
        return None
    file_fd = -1
    try:
        for part in relative.parts[:-1]:
            if deadline is not None and time.monotonic() >= deadline:
                return None
            next_fd = os.open(part, _LOG_DIR_FLAGS, dir_fd=dir_fd)
            os.close(dir_fd)
            dir_fd = next_fd
        if deadline is not None and time.monotonic() >= deadline:
            return None
        file_fd = os.open(relative.name, _LOG_FILE_FLAGS, dir_fd=dir_fd)
        st = os.fstat(file_fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size <= 0:
            return None
        start_offset = max(0, st.st_size - max_bytes)
        if start_offset > 0:
            os.lseek(file_fd, start_offset, os.SEEK_SET)
        chunks: list[bytes] = []
        remaining = min(max_bytes, st.st_size - start_offset)
        while remaining > 0:
            if deadline is not None and time.monotonic() >= deadline:
                return None
            if not (chunk := os.read(file_fd, remaining)):
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        if not chunks:
            return None
        text = b"".join(chunks).decode("utf-8", errors="replace")
        if start_offset > 0 and len(parts := re.split(r"[\r\n]+", text, maxsplit=1)) == 2:
            text = parts[1]
        return text, datetime.fromtimestamp(st.st_mtime, tz=timezone.utc)
    except _LOG_GUARD_ERRORS:
        raise
    except (OSError, ValueError):
        return None
    finally:
        for fd in (file_fd, dir_fd):
            if fd >= 0:
                with suppress(OSError):
                    os.close(fd)


__all__ = (
    "ATTEMPT_ARCHIVE_MAX_BYTES",
    "BLOB_MAX_BYTES",
    "CLAIM_ARCHIVE_MAX_BYTES",
    "CLOCK_OBSERVATION_MAX_BYTES",
    "DECISION_COLD_MAX_BYTES",
    "DEPENDENCY_GRAPH_MAX_BYTES",
    "DEPENDENCY_PAGE_MAX_BYTES",
    "DEPENDENCY_SHARD_COUNT",
    "DEPENDENCY_TX_MAX_BYTES",
    "DETACHED_PAGE_MAX_BYTES",
    "EVENT_MAX_BYTES",
    "GATHER_SLOT_MAX_BYTES",
    "GROUP_INTERVAL_PAGE_MAX_BYTES",
    "GROUP_MAX_BYTES",
    "HINT_MAX_BYTES",
    "IDEMPOTENCY_MAX_BYTES",
    "IDENTITY_MAX_BYTES",
    "INITIALIZING_SENTINEL_MAX_BYTES",
    "LEASE_MAX_BYTES",
    "LEASE_POLICY_MAX_BYTES",
    "MACHINE_DECLARATION_MAX_BYTES",
    "MACHINE_STATE_AGENT_MAX_BYTES",
    "MACHINE_STATE_GPU_MAX_BYTES",
    "MACHINE_STATE_SUMMARY_MAX_BYTES",
    "MOUNT_QUALIFICATION_MAX_BYTES",
    "MachineStateSection",
    "NOTIFICATION_MAX_BYTES",
    "OBSERVATION_SHARD_COUNT",
    "OBLIGATION_ITEM_MAX_BYTES",
    "OBLIGATION_OUTBOX_MAX_BYTES",
    "PROGRESS_SNAPSHOT_MAX_BYTES",
    "PROJECT_CONFIG_MAX_BYTES",
    "ProjectLayout",
    "RANK_AUTHORITY_MAX_BYTES",
    "REGISTRATION_MAX_BYTES",
    "RELEASE_PAGE_MAX_BYTES",
    "RESERVATION_MAX_BYTES",
    "SCHEMA_MAX_BYTES",
    "SCOPE_FENCE_MAX_BYTES",
    "SCOPE_PAGE_MAX_BYTES",
    "SUBMISSION_MANIFEST_MAX_BYTES",
    "SUBMISSION_PAGE_MAX_BYTES",
    "TASK_MAX_BYTES",
    "TOMBSTONE_MAX_BYTES",
    "dependency_shard_index",
    "dependency_shard_scope_key",
    "lexical_absolute_path",
    "observation_shard_index",
    "observation_shard_scope_key",
    "ready_eligibility_key",
    "ready_owner_scope_key",
    "read_confined_log_tail",
    "validate_no_symlink_components",
    "validate_safe_attempt_log_path",
)
