"""Machine registration lifecycle, replacement reservations, and state snapshots.

Owns ``SharedRegistrationLockRank.REGISTRATIONS = 66`` and ``MACHINE = 67``.
All registration generations use ``kernel.Incarnation`` (string, never ``Generation``).
"""

from __future__ import annotations

import logging
import os
import secrets
import stat
import time
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, fields
from datetime import datetime, timedelta, timezone
from enum import IntEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal

from .. import kernel, storage
from ..kernel import (
    Digest,
    HostId,
    Incarnation,
    MachineName,
    OperationId,
    ProjectId,
    ReasonRef,
    Revision,
    RuntimeId,
    TaskId,
)
from ..storage import DurableStore, MutationFence, StagingArea, VersionedCasCell
from . import layout as lay
from .events import ProjectReasonCode as RC
from .events import project_reason
from .format import FORMAT_VERSION, canonicalize_shared_root, read_project_identity
from .locks import LockSpec, ProjectLockManager
from .task_cell import TaskCellStore

RegistrationStatus = Literal["eligible", "retired", "superseded"]
RegistrationOutcomeStatus = Literal[
    "valid", "renewed", "not_registered", "generation_mismatch", "runtime_mismatch", "retired", "superseded"
]
_Actor = kernel.VerifiedActor | None
_Fence = MutationFence | None
_MAX_REASON: Final = 512
_STATUSES: Final = frozenset({"eligible", "retired", "superseded"})
_ACTOR_KEYS: Final = frozenset({"principal", "machine_name", "runtime_id"})
_REG_DROP: Final = frozenset({"rev", "cell_incarnation"})
_OPT_REG: Final = frozenset({"host_id", "registration_generation", "reservation_id"})
_LIMITS: Final[dict[str, int]] = {
    "agent": lay.MACHINE_STATE_AGENT_MAX_BYTES,
    "gpu": lay.MACHINE_STATE_GPU_MAX_BYTES,
    "summary": lay.MACHINE_STATE_SUMMARY_MAX_BYTES,
}
_FIELD_TYPES: Final[dict[str, type[Any]]] = {
    "machine_name": MachineName,
    "runtime_id": RuntimeId,
    "reserved_for_runtime_id": RuntimeId,
    "successor_runtime_id": RuntimeId,
    "host_id": HostId,
    "reservation_id": OperationId,
    "registration_generation": Incarnation,
    "previous_generation": Incarnation,
    "successor_generation": Incarnation,
    "expected_generation": Incarnation,
    "superseded_by_generation": Incarnation,
    "rev": Revision,
    "cell_incarnation": Incarnation,
}
_ID_TYPES: Final = (MachineName, RuntimeId, HostId, OperationId, Incarnation)
_REG_DEFAULTS: Final[dict[str, Any]] = {
    "schema_format": FORMAT_VERSION,
    "lease_expires_at": None,
    "retired_at": None,
    "retirement_reason": None,
    "superseded_by_generation": None,
}


class SharedRegistrationLockRank(IntEnum):
    """Shared lock ranks owned exclusively by ``project/registration.py``."""

    REGISTRATIONS = 66
    MACHINE = 67


def _fail(code: str, msg: str, rc: RC = RC.INVARIANT_VIOLATION) -> kernel.FailClosedError:
    return kernel.FailClosedError(code, msg, reason=project_reason(rc))


def _conflict(code: str, msg: str, rc: RC = RC.CAS_CONFLICT) -> kernel.ConflictError:
    return kernel.ConflictError(code, msg, reason=project_reason(rc))


def _check_ids(obj: object, opt: frozenset[str] = frozenset()) -> None:
    for f in fields(obj):  # type: ignore[arg-type]
        exp = _FIELD_TYPES.get(f.name)
        val = getattr(obj, f.name) if exp is not None else None
        if exp is not None and not (f.name in opt and val is None) and type(val) is not exp:
            raise kernel.ValidationError(f"invalid_{f.name}", f"{f.name} must be {exp.__name__}.")


def _check_header(obj: object, root: object | None, *utc_names: str) -> None:
    if kernel.require_strict_int(getattr(obj, "schema_format"), "schema_format") != FORMAT_VERSION:
        raise _fail("unsupported_project_format", f"Need Format-{FORMAT_VERSION}.", RC.SCHEMA_VERSION_MISMATCH)
    bad_root = root is not None and (
        type(root) is not str or not root.startswith("/") or os.fspath(lay.lexical_absolute_path(root)) != root
    )
    if bad_root:
        raise kernel.ValidationError("invalid_canonical_shared_root", f"Unnormalized path: {root!r}.")
    for name in utc_names:
        val = getattr(obj, name)
        if val is not None and not kernel.is_valid_utc_timestamp(val):
            raise kernel.ValidationError(f"invalid_{name}", f"{name} must be strict UTC: {val!r}.")


def _check_cap(actor: _Actor, op: str) -> None:
    if actor is not None:
        if type(actor) is not kernel.VerifiedActor:
            raise kernel.ValidationError("invalid_actor", "actor must be VerifiedActor.")
        actor.require(kernel.PrincipalCapabilities.MUTATE_REGISTRATION, operation=op)


def _now_and_expiry(now_utc: datetime | None, ttl_sec: float | None = None) -> tuple[datetime, str, str | None]:
    if now_utc is None:
        dt = datetime.now(timezone.utc)
    elif type(now_utc) is datetime and now_utc.tzinfo is timezone.utc:
        dt = now_utc
    else:
        raise kernel.ValidationError("invalid_now_utc", "now_utc must be UTC-aware datetime.")
    exp = None
    if ttl_sec is not None:
        ttl = kernel.require_finite_float(ttl_sec, "lease_ttl_seconds")
        if ttl <= 0.0:
            raise kernel.ValidationError("invalid_lease_ttl", f"lease_ttl_seconds must be > 0, got {ttl}.")
        exp = kernel.format_utc_seconds(dt + timedelta(seconds=ttl))
    return dt, kernel.format_utc_seconds(dt), exp


def _exact_keys(data: object, expected: frozenset[str], rec_type: str) -> Mapping[str, Any]:
    try:
        return storage.require_mapping_exact_keys(data, expected, record_type=rec_type)
    except storage.StrictJsonError as exc:
        raise _fail("corrupt_registration_record", str(exc)) from exc


def _enc(val: object) -> object:
    return val.value if isinstance(val, _ID_TYPES) else val


def _parse_ids(mapping: Mapping[str, Any]) -> dict[str, Any]:
    return {k: _FIELD_TYPES[k](v) if k in _FIELD_TYPES and v is not None else v for k, v in mapping.items()}


def _match(
    rec: RegistrationRecord | None, rt: RuntimeId, gen: Incarnation
) -> tuple[RegistrationOutcomeStatus | None, ReasonRef | None]:
    if rec is None:
        return "not_registered", project_reason(RC.VALIDATION_FAILED)
    if rec.status in ("retired", "superseded"):
        return rec.status, project_reason(RC.INVARIANT_VIOLATION)
    if rec.runtime_id != rt:
        return "runtime_mismatch", project_reason(RC.VALIDATION_FAILED)
    if rec.registration_generation != gen:
        return "generation_mismatch", project_reason(RC.CAS_CONFLICT)
    return None, None


def _payload(base: RegistrationRecord | None, actor: _Actor, ts: str, **kw: Any) -> dict[str, Any]:
    items = (
        _REG_DEFAULTS
        if base is None
        else {f.name: _enc(getattr(base, f.name)) for f in fields(base) if f.name not in _REG_DROP}
    )
    data: dict[str, Any] = {**items, **{k: _enc(v) for k, v in kw.items()}, "kind": "registration", "updated_at": ts}
    rid = None if actor is None or actor.runtime_id is None else actor.runtime_id.value
    data["actor"] = (
        None
        if actor is None
        else {"principal": actor.principal.value, "machine_name": actor.machine_name.value, "runtime_id": rid}
    )
    return data


class _DictRecord:
    def to_dict(self) -> dict[str, object]:
        return {f.name: _enc(getattr(self, f.name)) for f in fields(self)}  # type: ignore[arg-type]

    @classmethod
    def from_dict(cls, data: object) -> Any:
        mapping = _exact_keys(data, frozenset(f.name for f in fields(cls)), cls.__name__)  # type: ignore[arg-type]
        try:
            return cls(**_parse_ids(mapping))
        except kernel.ValidationError as exc:
            raise _fail(f"corrupt_{cls.__name__}", str(exc)) from exc


@dataclass(frozen=True, slots=True)
class MachineDeclaration(_DictRecord):
    machine_name: MachineName
    runtime_id: RuntimeId
    host_id: HostId | None
    canonical_shared_root: str
    created_at: str
    updated_at: str
    schema_format: int = FORMAT_VERSION

    def __post_init__(self) -> None:
        _check_ids(self, frozenset({"host_id"}))
        _check_header(self, self.canonical_shared_root, "created_at", "updated_at")


@dataclass(frozen=True, slots=True)
class RegistrationReservation(_DictRecord):
    machine_name: MachineName
    reservation_id: OperationId
    reserved_for_runtime_id: RuntimeId
    previous_generation: Incarnation | None
    created_at: str
    expires_at: str
    schema_format: int = FORMAT_VERSION

    def __post_init__(self) -> None:
        _check_ids(self, frozenset({"previous_generation"}))
        _check_header(self, None, "created_at", "expires_at")
        if kernel.parse_utc_strict(self.expires_at) <= kernel.parse_utc_strict(self.created_at):
            raise kernel.ValidationError("invalid_reservation_window", "expires_at must be > created_at.")

    def is_active_at(self, now_dt: datetime) -> bool:
        return now_dt < kernel.parse_utc_strict(self.expires_at)


@dataclass(frozen=True, slots=True)
class RegistrationRecord:
    rev: Revision
    cell_incarnation: Incarnation
    schema_format: int
    machine_name: MachineName
    runtime_id: RuntimeId
    registration_generation: Incarnation
    canonical_shared_root: str
    status: RegistrationStatus
    registered_at: str
    last_renewed_at: str
    lease_expires_at: str | None
    retired_at: str | None
    retirement_reason: str | None
    superseded_by_generation: Incarnation | None
    updated_at: str

    def __post_init__(self) -> None:
        _check_ids(self, frozenset({"superseded_by_generation"}))
        _check_header(
            self,
            self.canonical_shared_root,
            "registered_at",
            "last_renewed_at",
            "updated_at",
            "lease_expires_at",
            "retired_at",
        )
        if type(self.status) is not str or self.status not in _STATUSES:
            raise kernel.ValidationError("invalid_registration_status", f"Invalid status: {self.status!r}.")
        if self.retirement_reason is not None:
            kernel.require_bounded_utf8(self.retirement_reason, "retirement_reason", max_bytes=_MAX_REASON)
        bad_ret = self.status == "retired" and self.retired_at is None
        bad_sup = self.status == "superseded" and self.superseded_by_generation is None
        if bad_ret or bad_sup:
            raise kernel.ValidationError("invalid_registration_state", f"Incomplete {self.status!r} fields.")

    @classmethod
    def from_snapshot(cls, snap: storage.CellSnapshot) -> RegistrationRecord:
        exp = (frozenset(f.name for f in fields(cls)) - _REG_DROP) | {"kind", "actor"}
        m = _exact_keys(snap.payload, exp, "registration")
        if m["kind"] != "registration":
            raise _fail("corrupt_registration_record", f"Unexpected kind: {m['kind']!r}.")
        if m["actor"] is not None:
            _exact_keys(m["actor"], _ACTOR_KEYS, "registration.actor")
        kw = _parse_ids({k: v for k, v in m.items() if k not in ("kind", "actor")})
        try:
            return cls(rev=Revision(snap.rev), cell_incarnation=Incarnation(snap.cell_incarnation), **kw)
        except kernel.ValidationError as exc:
            raise _fail("corrupt_registration_record", str(exc)) from exc


@dataclass(frozen=True, slots=True)
class RegisterMachineRequest:
    machine_name: MachineName
    runtime_id: RuntimeId
    shared_root: Path | str
    host_id: HostId | None = None
    registration_generation: Incarnation | None = None
    reservation_id: OperationId | None = None
    supersede_existing: bool = False
    lease_ttl_seconds: float | None = None
    now_utc: datetime | None = None
    expected_retired_generation: Incarnation | None = None

    def __post_init__(self) -> None:
        _check_ids(self, _OPT_REG)
        if self.expected_retired_generation is not None and type(self.expected_retired_generation) is not Incarnation:
            raise kernel.ValidationError(
                "invalid_expected_retired_generation",
                f"expected_retired_generation must be Incarnation, got {type(self.expected_retired_generation).__name__}.",
            )
        if not isinstance(self.shared_root, (Path, str)):
            raise kernel.ValidationError("invalid_shared_root", "shared_root must be Path or str.")
        kernel.require_strict_bool(self.supersede_existing, "supersede_existing")


@dataclass(frozen=True, slots=True)
class RegistrationRenewRequest:
    machine_name: MachineName
    runtime_id: RuntimeId
    registration_generation: Incarnation
    validate_only: bool = False
    lease_ttl_seconds: float | None = None
    now_utc: datetime | None = None
    expected_revision: kernel.ExpectedRevision | None = None

    def __post_init__(self) -> None:
        _check_ids(self)
        kernel.require_strict_bool(self.validate_only, "validate_only")
        if self.expected_revision is not None and type(self.expected_revision) is not kernel.ExpectedRevision:
            raise kernel.ValidationError(
                "invalid_expected_revision",
                "expected_revision must be ExpectedRevision or None.",
            )


@dataclass(frozen=True, slots=True)
class RegistrationOutcome:
    status: RegistrationOutcomeStatus
    record: RegistrationRecord | None
    reason: ReasonRef | None = None


@dataclass(frozen=True, slots=True)
class MachineSnapshotRequest:
    machine_name: MachineName
    runtime_id: RuntimeId
    registration_generation: Incarnation
    section: lay.MachineStateSection
    payload: Mapping[str, Any]
    updated_at: datetime | str | None = None

    def __post_init__(self) -> None:
        _check_ids(self)
        if type(self.section) is not str or self.section not in _LIMITS or not isinstance(self.payload, Mapping):
            raise kernel.ValidationError("invalid_snapshot_request", f"Invalid section/payload: {self.section!r}.")


@dataclass(frozen=True, slots=True)
class SnapshotPublishOutcome:
    published: bool
    machine_name: MachineName
    section: lay.MachineStateSection
    digest: Digest | None = None
    reason: ReasonRef | None = None


@dataclass(frozen=True, slots=True)
class TaskOwnershipEvidence:
    """Validated snapshot of active and detached task ownership for a target machine set."""

    owners_by_machine: Mapping[str, tuple[TaskId, ...]]
    digest: Digest

    def tasks_for(self, machine_name: MachineName) -> tuple[TaskId, ...]:
        return self.owners_by_machine.get(machine_name.value, ())


def _prepare_task_ownership_scan(
    layout: lay.ProjectLayout,
    storage_store: DurableStore,
    target_machines: Collection[MachineName],
    *,
    locks: ProjectLockManager | None = None,
    staging: StagingArea | None = None,
    tasks: Any | None = None,
) -> tuple[frozenset[MachineName], list[str], Any]:
    target_set = frozenset(m if type(m) is MachineName else MachineName(m) for m in target_machines)
    if not target_set:
        return target_set, [], None
    if not layout.tasks_dir.is_dir():
        raise _fail(
            "task_storage_unavailable",
            f"Task storage directory is missing or invalid: {layout.tasks_dir}.",
        )
    try:
        entries = sorted(os.listdir(layout.tasks_dir))
    except OSError as exc:
        raise _fail(
            "task_storage_unavailable",
            f"Failed to enumerate task storage directory {layout.tasks_dir}: {exc}",
        ) from exc
    task_store = (
        tasks if tasks is not None else TaskCellStore(layout, storage=storage_store, locks=locks, staging=staging)
    )
    return target_set, entries, task_store


def find_first_owned_task(
    layout: lay.ProjectLayout,
    storage_store: DurableStore,
    target_machines: Collection[MachineName],
    *,
    locks: ProjectLockManager | None = None,
    staging: StagingArea | None = None,
    tasks: Any | None = None,
    ensure_durable: bool = True,
) -> tuple[MachineName, TaskId] | None:
    """Return the first ``(machine_name, task_id)`` owned by any target machine, or ``None``.

    Stops immediately on the first active claim or detached live attempt matching
    ``target_machines`` without building a full ownership map or digest. When no
    match exists, scans all valid task cells so missing/unreadable storage or
    indeterminate/corrupt task cells still fail closed.
    """
    target_set, entries, task_store = _prepare_task_ownership_scan(
        layout, storage_store, target_machines, locks=locks, staging=staging, tasks=tasks
    )
    if not target_set:
        return None
    for entry_name in entries:
        try:
            tid = TaskId(entry_name)
        except kernel.ValidationError:
            continue
        # Raises FailClosedError("task_cell_indeterminate") on indeterminate cells.
        agg = task_store.read_task(tid, ensure_durable=ensure_durable)
        if agg is None:
            continue
        if agg.active_claim is not None and agg.active_claim.machine_name in target_set:
            return (agg.active_claim.machine_name, tid)
        for detached in task_store.iter_detached_live_attempts(tid, snapshot=agg, ensure_durable=ensure_durable):
            if detached.machine_name in target_set:
                return (detached.machine_name, tid)
    return None


def collect_task_ownership(
    layout: lay.ProjectLayout,
    storage_store: DurableStore,
    target_machines: Collection[MachineName],
    *,
    locks: ProjectLockManager | None = None,
    staging: StagingArea | None = None,
    tasks: Any | None = None,
    ensure_durable: bool = True,
) -> TaskOwnershipEvidence:
    """Scan tasks once via typed ``TaskCellStore`` readers and detached-attempt chains.

    Covers both ``active_claim`` and all hot + cold ``detached_live_attempts``.
    Fails closed if task storage is missing/unreadable or any task cell is indeterminate or corrupt.
    """
    target_set, entries, task_store = _prepare_task_ownership_scan(
        layout, storage_store, target_machines, locks=locks, staging=staging, tasks=tasks
    )
    sorted_target_names = sorted(m.value for m in target_set)
    if not target_set:
        empty_digest = Digest(storage.canonical_json_digest({"machines": sorted_target_names, "owners": {}}))
        return TaskOwnershipEvidence(
            owners_by_machine=MappingProxyType({}),
            digest=empty_digest,
        )
    owners: dict[str, list[TaskId]] = {}
    for entry_name in entries:
        try:
            tid = TaskId(entry_name)
        except kernel.ValidationError:
            continue
        # Raises FailClosedError("task_cell_indeterminate") on indeterminate cells.
        agg = task_store.read_task(tid, ensure_durable=ensure_durable)
        if agg is None:
            continue
        matched: set[str] = set()
        if agg.active_claim is not None and agg.active_claim.machine_name in target_set:
            matched.add(agg.active_claim.machine_name.value)
        for detached in task_store.iter_detached_live_attempts(tid, snapshot=agg, ensure_durable=ensure_durable):
            if detached.machine_name in target_set:
                matched.add(detached.machine_name.value)
        for m_str in matched:
            owners.setdefault(m_str, []).append(tid)
    frozen_owners = {m_str: tuple(tids) for m_str, tids in sorted(owners.items())}
    digest = Digest(
        storage.canonical_json_digest(
            {
                "machines": sorted_target_names,
                "owners": {m_str: [t.value for t in tids] for m_str, tids in frozen_owners.items()},
            }
        )
    )
    return TaskOwnershipEvidence(
        owners_by_machine=MappingProxyType(frozen_owners),
        digest=digest,
    )


@dataclass(frozen=True, slots=True)
class RetirementEvidenceReport:
    machine_name: MachineName
    record: RegistrationRecord | None
    can_retire: bool
    active_task_ids: tuple[TaskId, ...]
    blockers: tuple[ReasonRef, ...]
    inspected_at: str
    clock_observation_id: str | None = None
    inventory_digest: Digest | None = None


@dataclass(frozen=True, slots=True)
class SuccessorPrecheckRequest:
    machine_name: MachineName
    previous_generation: Incarnation
    successor_runtime_id: RuntimeId
    successor_generation: Incarnation
    shared_root: Path | str

    def __post_init__(self) -> None:
        _check_ids(self)
        if not isinstance(self.shared_root, (Path, str)):
            raise kernel.ValidationError("invalid_shared_root", "shared_root must be Path or str.")


@dataclass(frozen=True, slots=True)
class SuccessorPrecheckResult:
    passed: bool
    machine_name: MachineName
    previous_generation: Incarnation
    successor_generation: Incarnation
    canonical_shared_root: str | None
    precheck_digest: Digest
    checked_at: str
    failure_reasons: tuple[ReasonRef, ...] = ()


@dataclass(frozen=True, slots=True)
class RetireMachineRequest:
    machine_name: MachineName
    expected_generation: Incarnation
    reason: str
    active_task_ids_observed: tuple[TaskId, ...] = ()
    now_utc: datetime | None = None
    now_monotonic: float | None = None
    expected_revision: kernel.ExpectedRevision | None = None
    clock_skew_allowance_seconds: float = 0.0
    expected_inventory_digest: Digest | None = None

    def __post_init__(self) -> None:
        _check_ids(self)
        kernel.require_bounded_utf8(self.reason, "reason", max_bytes=_MAX_REASON)
        obs = self.active_task_ids_observed
        if type(obs) is not tuple or any(type(t) is not TaskId for t in obs):
            raise kernel.ValidationError("invalid_active_task_ids", "Expected tuple[TaskId].")
        if self.now_monotonic is not None:
            kernel.require_finite_float(self.now_monotonic, "now_monotonic", min_value=0.0)
        if self.expected_revision is not None and type(self.expected_revision) is not kernel.ExpectedRevision:
            raise kernel.ValidationError("invalid_expected_revision", "expected_revision must be ExpectedRevision.")
        kernel.require_finite_float(self.clock_skew_allowance_seconds, "clock_skew_allowance_seconds", min_value=0.0)
        if self.expected_inventory_digest is not None and type(self.expected_inventory_digest) is not Digest:
            raise kernel.ValidationError(
                "invalid_expected_inventory_digest", "expected_inventory_digest must be Digest."
            )


class RegistrationStore:
    """Shared authority store for machine declarations, registrations, reservations, and state."""

    def __init__(
        self,
        root: lay.ProjectLayout | Path,
        *,
        storage: DurableStore,
        locks: ProjectLockManager | None = None,
        staging: StagingArea | None = None,
    ) -> None:
        self._layout = root if type(root) is lay.ProjectLayout else lay.ProjectLayout(root)
        if not isinstance(storage, DurableStore):
            raise kernel.ValidationError("invalid_storage", "Expected DurableStore.")
        self._storage = storage
        self._locks = locks or ProjectLockManager(self._layout)
        self._staging = staging or StagingArea(self._layout.tmp_dir, "project", "registration")

    def _cell(self, name: MachineName) -> VersionedCasCell:
        return VersionedCasCell(
            self._layout.machine_registration_dir(name),
            self._staging,
            max_bytes=lay.REGISTRATION_MAX_BYTES,
            lock_key=self._locks.machine_key(name),
        )

    @contextmanager
    def _locked(self, name: MachineName, *, write: bool, global_reg: bool) -> Iterator[bool]:
        held = {k.canonical_path for k, _ in self._locks.held_locks() if k.domain == "shared"}
        sk, rk, mk = self._locks.schema_key(), self._locks.registrations_key(), self._locks.machine_key(name)
        if mk.canonical_path in held:
            self._locks.assert_held(sk, min_mode="shared")
            if global_reg:
                self._locks.assert_held(rk, min_mode="exclusive")
            self._locks.assert_held(mk, min_mode="exclusive" if write else "shared")
            yield True
            return
        if global_reg and rk.canonical_path in held:
            self._locks.assert_held(sk, min_mode="shared")
            self._locks.assert_held(rk, min_mode="exclusive")
            specs = [LockSpec(mk, mode="exclusive" if write else "shared", create=write)]
        else:
            if sk.canonical_path in held:
                self._locks.assert_held(sk, min_mode="shared")
                specs = []
            else:
                specs = [LockSpec(sk, mode="shared", create=False)]
            if global_reg:
                specs.append(LockSpec(rk, mode="exclusive", create=True))
            specs.append(LockSpec(mk, mode="exclusive" if write else "shared", create=write))
        with ExitStack() as stack:
            missed = [a for a in stack.enter_context(self._locks.acquire_specs(specs)) if not a.acquired]
            if missed and not write and all(a.is_missing for a in missed):
                yield False
                return
            if missed:
                raise _fail(
                    "registration_lock_unavailable",
                    f"Lock {missed[0].key.canonical_path}: {missed[0].reason}.",
                    RC.LOCK_CONTENDED,
                )
            yield True

    def _marker_path(self, name: MachineName, gen: Incarnation) -> Path:
        return self._layout.machine_registration_dir(name) / "retired-generations" / f"{gen.value}.json"

    def _has_gen_marker(self, name: MachineName, gen: Incarnation) -> bool:
        path = self._marker_path(name, gen)
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            return False
        if not stat.S_ISREG(st.st_mode):
            raise _fail("corrupt_generation_marker", f"Invalid generation marker file: {path}.")
        return True

    def _write_gen_marker(
        self,
        name: MachineName,
        gen: Incarnation,
        *,
        status: RegistrationStatus,
        ts: str,
        runtime_id: RuntimeId,
        successor: Incarnation | None = None,
        reason: str | None = None,
    ) -> None:
        path = self._marker_path(name, gen)
        self._storage.ensure_directory(path.parent, mode=0o755)
        marker: dict[str, Any] = {
            "schema_format": FORMAT_VERSION,
            "machine_name": name.value,
            "generation": gen.value,
            "runtime_id": runtime_id.value,
            "status": status,
            "recorded_at": ts,
            "superseded_by_generation": None if successor is None else successor.value,
            "reason": reason,
        }
        try:
            self._storage.create_if_absent_json(path, marker, max_bytes=lay.REGISTRATION_MAX_BYTES)
        except storage.AlreadyExistsError:
            self._storage.ensure_file_and_parent_durable(path, max_bytes=lay.REGISTRATION_MAX_BYTES)
        self._storage.fsync_directory(path.parent)

    def _read_cell(self, name: MachineName, *, durable: bool = False) -> RegistrationRecord | None:
        res = self._cell(name).read_latest(ensure_durable=durable)
        return self._decode_registration(name, res)

    @staticmethod
    def _decode_registration(name: MachineName, res: storage.CellReadResult) -> RegistrationRecord | None:
        if isinstance(res, storage.CellReadEmpty):
            return None
        if isinstance(res, storage.CellReadIndeterminate):
            raise _fail("registration_indeterminate", res.reason, RC.TX_INDETERMINATE)
        rec = RegistrationRecord.from_snapshot(res.snapshot)
        if rec.machine_name != name:
            raise _fail("corrupt_registration_record", f"machine_name mismatch for {name.value}.")
        return rec

    def _read_file(self, path: Path, limit: int, kind: str, cls: type[Any], name: MachineName) -> Any:
        try:
            rec = cls.from_dict(self._storage.read_json_limited(path, max_bytes=limit, record_type=kind))
        except FileNotFoundError:
            return None
        if rec.machine_name != name:
            raise _fail(f"corrupt_{kind}", f"machine_name mismatch for {name.value}.")
        return rec

    def _read_locked(self, name: MachineName, fn: Any) -> Any:
        with self._locked(name, write=False, global_reg=False) as ok:
            return fn() if ok else None

    def _decl(self, name: MachineName) -> MachineDeclaration | None:
        return self._read_file(
            self._layout.machine_record_file(name),
            lay.MACHINE_DECLARATION_MAX_BYTES,
            "machine_declaration",
            MachineDeclaration,
            name,
        )

    def _res(self, name: MachineName) -> RegistrationReservation | None:
        return self._read_file(
            self._layout.registration_reservation_file(name),
            lay.RESERVATION_MAX_BYTES,
            "registration_reservation",
            RegistrationReservation,
            name,
        )

    def _unlink_res(self, name: MachineName) -> bool:
        p = self._layout.registration_reservation_file(name)
        st = os.lstat(p)
        return self._storage.unlink_if_same_inode(p, st.st_dev, st.st_ino, sync_parent=True)

    def _publish(
        self,
        name: MachineName,
        exp_rev: int,
        payload: Mapping[str, Any],
        *,
        after_win: Callable[[RegistrationRecord], None] | None = None,
    ) -> RegistrationRecord:
        cell, target = self._cell(name), exp_rev + 1
        out = cell.cas_publish(
            exp_rev,
            payload,
            tx_id=f"reg-{secrets.token_hex(8)}",
            commit_nonce=secrets.token_hex(16),
            causal_chain_verifier=lambda hr, _t, n: cell.verify_hash_chain_membership(hr, target, n),
        )
        if isinstance(out, storage.Won):
            rb = cell.read_version(out.proof.rev, ensure_durable=True)
            if isinstance(rb, storage.CellReadPresent):
                record = RegistrationRecord.from_snapshot(rb.snapshot)
                if after_win and not out.proof.head_advanced and rb.snapshot.commit_nonce == out.proof.commit_nonce:
                    after_win(record)
                return record
            raise _fail("registration_post_write_missing", f"Missing rev {out.proof.rev}.", RC.DURABILITY_UNKNOWN)
        if isinstance(out, storage.Lost):
            raise _conflict("registration_cas_lost", f"Lost CAS at rev {exp_rev} to {out.winner_rev}.")
        raise _fail("registration_cas_unknown", f"{out.stage}: {out.reason}", RC.TX_INDETERMINATE)

    def read_machine_record(self, machine_name: MachineName) -> MachineDeclaration | None:
        return self._read_locked(machine_name, lambda: self._decl(machine_name))

    def read_machine_registration(
        self, machine_name: MachineName, *, ensure_durable: bool = False
    ) -> RegistrationRecord | None:
        kernel.require_strict_bool(ensure_durable, "ensure_durable")
        return self._read_locked(machine_name, lambda: self._read_cell(machine_name, durable=ensure_durable))

    def read_machine_state(
        self, machine_name: MachineName, section: lay.MachineStateSection
    ) -> Mapping[str, Any] | None:
        if type(section) is not str or section not in _LIMITS:
            raise kernel.ValidationError("invalid_machine_state_section", f"Unknown section: {section!r}.")

        def _load() -> Mapping[str, Any] | None:
            try:
                return self._storage.read_json_limited(
                    self._layout.machine_state_file(machine_name, section),
                    max_bytes=_LIMITS[section],
                    record_type=f"machine_state.{section}",
                )
            except FileNotFoundError:
                return None

        return self._read_locked(machine_name, _load)

    def read_reservation(self, machine_name: MachineName) -> RegistrationReservation | None:
        return self._read_locked(machine_name, lambda: self._res(machine_name))

    @contextmanager
    def verify_and_hold_eligible_registration_shared(
        self,
        machine_name: MachineName,
        *,
        runtime_id: RuntimeId,
        registration_generation: Incarnation,
        project_id: ProjectId,
    ) -> Iterator[RegistrationRecord]:
        """Acquire ``SCHEMA(10, SH) -> MACHINE(67, SH)``, verify full eligibility, and hold both."""
        if type(machine_name) is not MachineName:
            raise kernel.ValidationError(
                "invalid_machine_name", f"Expected MachineName, got {type(machine_name).__name__}."
            )
        if type(runtime_id) is not RuntimeId:
            raise kernel.ValidationError("invalid_runtime_id", f"Expected RuntimeId, got {type(runtime_id).__name__}.")
        if type(registration_generation) is not Incarnation:
            raise kernel.ValidationError(
                "invalid_registration_generation",
                f"Expected Incarnation, got {type(registration_generation).__name__}.",
            )
        if type(project_id) is not ProjectId:
            raise kernel.ValidationError("invalid_project_id", f"Expected ProjectId, got {type(project_id).__name__}.")
        with self._locked(machine_name, write=False, global_reg=False) as acquired:
            if not acquired:
                raise _conflict(
                    "registration_not_registered",
                    f"Machine {machine_name.value!r} registration is missing.",
                    RC.VALIDATION_FAILED,
                )
            identity = read_project_identity(
                self._layout.shared_root,
                storage=self._storage,
                locks=self._locks.hierarchy,
            )
            if identity.project_id != project_id:
                raise _conflict(
                    "registration_project_mismatch",
                    f"Project identity mismatch: expected {project_id.value!r}, got {identity.project_id.value!r}.",
                    RC.VALIDATION_FAILED,
                )
            rec = self._read_cell(machine_name, durable=False)
            st, reason = _match(rec, runtime_id, registration_generation)
            if st is not None or rec is None:
                raise kernel.ConflictError(
                    f"registration_{st or 'not_registered'}",
                    f"Machine {machine_name.value!r} registration is not eligible ({st or 'not_registered'}).",
                    reason=reason if reason is not None else project_reason(RC.INVARIANT_VIOLATION),
                )
            if rec.canonical_shared_root != os.fspath(self._layout.shared_root):
                raise _conflict(
                    "registration_root_mismatch",
                    f"Machine {machine_name.value!r} registration shared root mismatch.",
                    RC.UNCANONICAL_SHARED_ROOT,
                )
            yield rec

    def _read_lease_policy(self) -> kernel.LeasePolicy:
        from .lease import LeasePolicyStore

        return LeasePolicyStore(self._layout, storage=self._storage, locks=self._locks).read_lease_policy()

    @staticmethod
    def _validate_reclaimer_clock_against_policy(
        reclaimer_clock: kernel.ClockObservation,
        now_monotonic: float,
        lease_policy: kernel.LeasePolicy,
    ) -> float:
        if reclaimer_clock.provider not in lease_policy.clock_provider_priority:
            raise _conflict(
                "reclaimer_clock_provider_disallowed",
                f"Reclaimer clock provider {reclaimer_clock.provider.value!r} is not permitted by lease policy.",
                RC.INVARIANT_VIOLATION,
            )
        obs_age = now_monotonic - reclaimer_clock.monotonic_observed_at
        if obs_age < 0.0:
            raise _conflict(
                "clock_monotonic_regression",
                "now_monotonic precedes reclaimer clock observation.",
                RC.INVARIANT_VIOLATION,
            )
        if obs_age > lease_policy.clock_observation_max_age_seconds:
            raise _conflict(
                "reclaimer_clock_unhealthy",
                "Reclaimer clock observation exceeds maximum age allowed by lease policy.",
                RC.INVARIANT_VIOLATION,
            )
        effective_margin = max(
            reclaimer_clock.provider_margin_seconds,
            lease_policy.clock_provider_margin_seconds,
        )
        effective_bound = (
            reclaimer_clock.observed_bound_seconds + obs_age * reclaimer_clock.max_drift_rate + effective_margin
        )
        if effective_bound > lease_policy.max_clock_skew_seconds:
            raise _conflict(
                "reclaimer_clock_unhealthy",
                "Reclaimer clock error bound exceeds lease policy limit.",
                RC.INVARIANT_VIOLATION,
            )
        return effective_bound

    def _assess_retirement(
        self,
        rec: RegistrationRecord | None,
        res: RegistrationReservation | None,
        *,
        dt: datetime,
        reclaimer_clock: kernel.ClockObservation,
        now_monotonic: float,
        clock_skew_allowance_seconds: float,
        all_tasks: tuple[TaskId, ...],
        lease_policy: kernel.LeasePolicy | None = None,
    ) -> tuple[ReasonRef, ...]:
        """Pure retirement eligibility assessment shared between preview and apply."""
        blockers: list[ReasonRef] = []
        if rec is None:
            blockers.append(project_reason(RC.VALIDATION_FAILED))
        elif rec.status != "eligible":
            blockers.append(project_reason(RC.INVARIANT_VIOLATION))
        else:
            if res is not None and res.is_active_at(dt):
                blockers.append(project_reason(RC.CAS_CONFLICT))
            if rec.lease_expires_at is None:
                blockers.append(project_reason(RC.INVARIANT_VIOLATION))
            else:
                exp_dt = kernel.parse_utc_strict(rec.lease_expires_at)
                if lease_policy is not None:
                    try:
                        reclaimer_bound = self._validate_reclaimer_clock_against_policy(
                            reclaimer_clock, now_monotonic, lease_policy
                        )
                    except kernel.ConflictError:
                        blockers.append(project_reason(RC.INVARIANT_VIOLATION))
                        return tuple(blockers)
                else:
                    reclaimer_bound = reclaimer_clock.bound_at(now_monotonic)
                if not kernel.can_reclaim_prelaunch_lease(
                    exp_dt,
                    clock_skew_allowance_seconds,
                    reclaimer_bound,
                    now_utc=dt,
                ):
                    blockers.append(project_reason(RC.INVARIANT_VIOLATION))
        if all_tasks:
            blockers.append(project_reason(RC.INVARIANT_VIOLATION))
        return tuple(blockers)

    def _collect_ownership_for_machines(
        self,
        machines: Collection[MachineName],
        *,
        ensure_durable: bool = True,
    ) -> TaskOwnershipEvidence:
        return collect_task_ownership(
            self._layout,
            self._storage,
            machines,
            locks=self._locks,
            staging=self._staging,
            ensure_durable=ensure_durable,
        )

    def inspect_retirement_evidence(
        self,
        machine_name: MachineName,
        *,
        reclaimer_clock: kernel.ClockObservation,
        active_task_ids: Sequence[TaskId] = (),
        clock_skew_allowance_seconds: float = 0.0,
        now_utc: datetime | None = None,
        now_monotonic: float | None = None,
    ) -> RetirementEvidenceReport:
        if type(reclaimer_clock) is not kernel.ClockObservation:
            raise kernel.ValidationError("invalid_reclaimer_clock", "Expected ClockObservation.")
        tasks = tuple(active_task_ids)
        if any(type(t) is not TaskId for t in tasks):
            raise kernel.ValidationError("invalid_active_task_ids", "Expected TaskId sequence.")
        dt, ts, _ = _now_and_expiry(now_utc)
        mono = (
            (reclaimer_clock.monotonic_observed_at if now_utc is not None else time.monotonic())
            if now_monotonic is None
            else kernel.require_finite_float(now_monotonic, "now_monotonic", min_value=0.0)
        )
        # Collect full ownership evidence outside registration locks (read-only preview; retire_machine re-validates durably under lock).
        evidence = self._collect_ownership_for_machines((machine_name,), ensure_durable=False)
        all_tasks = tuple(dict.fromkeys((*tasks, *evidence.tasks_for(machine_name))))
        lease_policy = self._read_lease_policy()
        rec = self.read_machine_registration(machine_name)
        res = self.read_reservation(machine_name) if rec is not None and rec.status == "eligible" else None
        blockers = self._assess_retirement(
            rec,
            res,
            dt=dt,
            reclaimer_clock=reclaimer_clock,
            now_monotonic=mono,
            clock_skew_allowance_seconds=clock_skew_allowance_seconds,
            all_tasks=all_tasks,
            lease_policy=lease_policy,
        )
        return RetirementEvidenceReport(
            machine_name,
            rec,
            not blockers,
            all_tasks,
            blockers,
            ts,
            reclaimer_clock.observation_id,
            inventory_digest=evidence.digest,
        )

    def precheck_successor_registration(
        self, req: SuccessorPrecheckRequest, *, now_utc: datetime | None = None
    ) -> SuccessorPrecheckResult:
        _, ts, _ = _now_and_expiry(now_utc)
        canon_str: str | None = None
        try:
            canon = canonicalize_shared_root(req.shared_root)
            canon_str = os.fspath(canon) if canon == self._layout.shared_root else None
        except (storage.SymlinkRejectedError, storage.InvalidFileTypeError, kernel.ValidationError, OSError):
            pass
        fails = [project_reason(RC.UNCANONICAL_SHARED_ROOT)] if canon_str is None else []
        if req.successor_generation == req.previous_generation:
            fails.append(project_reason(RC.VALIDATION_FAILED))
        cur = self.read_machine_registration(req.machine_name)
        if self._has_gen_marker(req.machine_name, req.successor_generation):
            fails.append(project_reason(RC.CAS_CONFLICT))
        if cur is not None and cur.status == "eligible":
            fails.append(project_reason(RC.INVARIANT_VIOLATION))
        elif cur is not None and cur.registration_generation != req.previous_generation:
            fails.append(project_reason(RC.CAS_CONFLICT))
        src = {
            "machine_name": req.machine_name.value,
            "previous_generation": req.previous_generation.value,
            "successor_runtime_id": req.successor_runtime_id.value,
            "successor_generation": req.successor_generation.value,
            "canonical_shared_root": canon_str,
            "passed": not fails,
            "failure_reasons": [r.qualified for r in fails],
        }
        return SuccessorPrecheckResult(
            not fails,
            req.machine_name,
            req.previous_generation,
            req.successor_generation,
            canon_str,
            Digest(storage.canonical_json_digest(src)),
            ts,
            tuple(fails),
        )

    def reserve_registration(
        self,
        machine_name: MachineName,
        *,
        reservation_id: OperationId,
        reserved_for_runtime_id: RuntimeId,
        previous_generation: Incarnation | None = None,
        ttl_seconds: float = 300.0,
        now_utc: datetime | None = None,
        actor: _Actor = None,
        mutation_fence: _Fence = None,
    ) -> RegistrationReservation:
        _check_cap(actor, "reserve_registration")
        dt, ts, exp = _now_and_expiry(now_utc, ttl_seconds)
        assert exp is not None
        cand = RegistrationReservation(
            machine_name, reservation_id, reserved_for_runtime_id, previous_generation, ts, exp
        )
        with storage.fenced_mutations(mutation_fence), self._locked(machine_name, write=True, global_reg=True):
            cur = self._res(machine_name)
            if (
                cur is not None
                and cur.is_active_at(dt)
                and (cur.reservation_id != reservation_id or cur.reserved_for_runtime_id != reserved_for_runtime_id)
            ):
                raise _conflict("registration_reserved", f"Active reservation blocks {machine_name.value}.")
            self._storage.atomic_replace_json(
                self._layout.registration_reservation_file(machine_name),
                cand.to_dict(),
                max_bytes=lay.RESERVATION_MAX_BYTES,
            )
        return cand

    def release_reservation(
        self,
        machine_name: MachineName,
        *,
        reservation_id: OperationId,
        actor: _Actor = None,
        mutation_fence: _Fence = None,
    ) -> bool:
        _check_cap(actor, "release_reservation")
        with storage.fenced_mutations(mutation_fence), self._locked(machine_name, write=True, global_reg=True):
            cur = self._res(machine_name)
            if cur is None:
                return False
            if cur.reservation_id != reservation_id:
                raise _conflict("reservation_id_mismatch", f"Reservation {reservation_id.value} mismatch.")
            return self._unlink_res(machine_name)

    def register_machine(
        self, req: RegisterMachineRequest, *, actor: _Actor = None, mutation_fence: _Fence = None
    ) -> RegistrationRecord:
        _check_cap(actor, "register_machine")
        canon = canonicalize_shared_root(req.shared_root)
        if canon != self._layout.shared_root:
            raise _conflict("shared_root_mismatch", "shared_root mismatch.", RC.UNCANONICAL_SHARED_ROOT)
        canon_str = os.fspath(canon)
        dt, ts, lease_exp = _now_and_expiry(req.now_utc, req.lease_ttl_seconds)
        new_gen = req.registration_generation or Incarnation(secrets.token_hex(16))
        with storage.fenced_mutations(mutation_fence), self._locked(req.machine_name, write=True, global_reg=True):
            active = self._res(req.machine_name)
            matching = active if active is not None and active.is_active_at(dt) else None
            if matching is not None and (
                matching.reserved_for_runtime_id != req.runtime_id or req.reservation_id != matching.reservation_id
            ):
                raise _conflict("registration_reserved", f"Reservation blocks {req.machine_name.value}.")
            if matching is None and req.reservation_id is not None:
                raise _conflict("reservation_not_active", f"No active reservation {req.reservation_id.value}.")
            if self._has_gen_marker(req.machine_name, new_gen):
                raise _conflict(
                    "generation_already_used",
                    f"Generation {new_gen.value} is already retired or superseded.",
                    RC.INVARIANT_VIOLATION,
                )
            cur = self._read_cell(req.machine_name, durable=True)
            if req.expected_retired_generation is not None:
                is_idempotent_replay = (
                    cur is not None
                    and cur.status == "eligible"
                    and cur.runtime_id == req.runtime_id
                    and cur.registration_generation == new_gen
                )
                is_expected_retired = (
                    cur is not None
                    and cur.status == "retired"
                    and cur.registration_generation == req.expected_retired_generation
                )
                if not is_idempotent_replay and not is_expected_retired:
                    raise _conflict(
                        "shared_predecessor_mismatch",
                        (
                            f"Shared registration for {req.machine_name.value!r} does not match "
                            f"retired predecessor generation {req.expected_retired_generation.value!r}."
                        ),
                        RC.CAS_CONFLICT,
                    )
            exp_rev, reg_at = (0 if cur is None else cur.rev.value), ts
            if cur is not None and cur.status == "eligible":
                if cur.runtime_id == req.runtime_id and cur.registration_generation == new_gen:
                    reg_at = cur.registered_at
                elif cur.registration_generation == new_gen:
                    raise _conflict(
                        "generation_already_used",
                        f"Cannot reuse generation {new_gen.value} across runtime identities.",
                        RC.INVARIANT_VIOLATION,
                    )
                elif not req.supersede_existing and matching is None:
                    raise _conflict("machine_already_registered", f"{req.machine_name.value} already eligible.")
                elif matching is not None and matching.previous_generation not in (None, cur.registration_generation):
                    raise _conflict("reservation_generation_mismatch", "Existing generation != reserved previous.")
                elif matching is None and (
                    cur.lease_expires_at is None or dt < kernel.parse_utc_strict(cur.lease_expires_at)
                ):
                    raise _conflict(
                        "registration_still_eligible",
                        f"{req.machine_name.value} is still actively eligible and cannot be superseded.",
                        RC.INVARIANT_VIOLATION,
                    )
                else:
                    self._write_gen_marker(
                        req.machine_name,
                        cur.registration_generation,
                        status="superseded",
                        ts=ts,
                        runtime_id=cur.runtime_id,
                        successor=new_gen,
                    )
                    sup = _payload(
                        cur, actor, ts, status="superseded", lease_expires_at=None, superseded_by_generation=new_gen
                    )
                    exp_rev = self._publish(req.machine_name, exp_rev, sup).rev.value
            elif cur is not None and cur.registration_generation == new_gen:
                raise _conflict(
                    "generation_already_used", f"Cannot reuse {cur.status} generation.", RC.INVARIANT_VIOLATION
                )
            prev_decl = self._decl(req.machine_name)
            decl = MachineDeclaration(
                req.machine_name,
                req.runtime_id,
                req.host_id,
                canon_str,
                ts if prev_decl is None else prev_decl.created_at,
                ts,
            )
            self._storage.atomic_replace_json(
                self._layout.machine_record_file(req.machine_name),
                decl.to_dict(),
                max_bytes=lay.MACHINE_DECLARATION_MAX_BYTES,
            )
            payload = _payload(
                None,
                actor,
                ts,
                machine_name=req.machine_name,
                runtime_id=req.runtime_id,
                registration_generation=new_gen,
                canonical_shared_root=canon_str,
                status="eligible",
                registered_at=reg_at,
                last_renewed_at=ts,
                lease_expires_at=lease_exp,
            )
            rec = self._publish(req.machine_name, exp_rev, payload)
            if matching is not None:
                self._unlink_res(req.machine_name)
            return rec

    def _write_transition_locked(
        self,
        name: MachineName,
        cur: RegistrationRecord,
        target: RegistrationStatus,
        *,
        ts: str,
        actor: _Actor,
        **kw: Any,
    ) -> RegistrationRecord:
        self._write_gen_marker(
            name,
            cur.registration_generation,
            status=target,
            ts=ts,
            runtime_id=cur.runtime_id,
            successor=kw.get("superseded_by_generation"),
            reason=kw.get("retirement_reason"),
        )
        return self._publish(name, cur.rev.value, _payload(cur, actor, ts, status=target, lease_expires_at=None, **kw))

    def _transition(
        self,
        name: MachineName,
        exp_gen: Incarnation,
        target: RegistrationStatus,
        now_utc: datetime | None,
        actor: _Actor,
        fence: _Fence,
        **kw: Any,
    ) -> RegistrationRecord:
        _, ts, _ = _now_and_expiry(now_utc)
        with storage.fenced_mutations(fence), self._locked(name, write=True, global_reg=True):
            cur = self._read_cell(name, durable=True)
            if cur is None:
                raise _fail("machine_not_registered", f"{name.value} is not registered.")
            if cur.registration_generation != exp_gen:
                raise _conflict("registration_generation_mismatch", f"Generation mismatch for {name.value}.")
            same_sup = cur.status == "superseded" and cur.superseded_by_generation == kw.get("superseded_by_generation")
            if cur.status == target and (target == "retired" or same_sup):
                return cur
            if cur.status != "eligible":
                raise _conflict(
                    "registration_not_eligible", f"Cannot transition {cur.status!r}.", RC.INVARIANT_VIOLATION
                )
            return self._write_transition_locked(name, cur, target, ts=ts, actor=actor, **kw)

    def supersede_registration(
        self,
        machine_name: MachineName,
        *,
        expected_generation: Incarnation,
        superseded_by_generation: Incarnation,
        now_utc: datetime | None = None,
        actor: _Actor = None,
        mutation_fence: _Fence = None,
    ) -> RegistrationRecord:
        _check_cap(actor, "supersede_registration")
        if superseded_by_generation == expected_generation:
            raise kernel.ValidationError("invalid_successor_generation", "superseded_by_generation must differ.")
        return self._transition(
            machine_name,
            expected_generation,
            "superseded",
            now_utc,
            actor,
            mutation_fence,
            superseded_by_generation=superseded_by_generation,
        )

    def retire_machine(
        self,
        req: RetireMachineRequest,
        *,
        reclaimer_clock: kernel.ClockObservation,
        actor: _Actor = None,
        mutation_fence: _Fence = None,
    ) -> RegistrationRecord:
        _check_cap(actor, "retire_machine")
        if type(reclaimer_clock) is not kernel.ClockObservation:
            raise kernel.ValidationError("invalid_reclaimer_clock", "Expected ClockObservation.")
        if req.active_task_ids_observed:
            raise _conflict(
                "machine_has_active_tasks", f"{req.machine_name.value} has active tasks.", RC.INVARIANT_VIOLATION
            )
        dt, ts, _ = _now_and_expiry(req.now_utc)
        mono = (
            (reclaimer_clock.monotonic_observed_at if req.now_utc is not None else time.monotonic())
            if req.now_monotonic is None
            else req.now_monotonic
        )
        lease_policy = self._read_lease_policy()
        self._validate_reclaimer_clock_against_policy(reclaimer_clock, mono, lease_policy)
        with storage.fenced_mutations(mutation_fence), self._locked(req.machine_name, write=True, global_reg=True):
            cur = self._read_cell(req.machine_name, durable=True)
            if cur is None:
                raise _fail("machine_not_registered", f"{req.machine_name.value} is not registered.")
            if cur.registration_generation != req.expected_generation:
                raise _conflict(
                    "registration_generation_mismatch", f"Generation mismatch for {req.machine_name.value}."
                )
            if req.expected_revision is not None and not req.expected_revision.matches(cur.rev):
                raise _conflict(
                    "registration_revision_mismatch",
                    f"Registration revision changed: expected {req.expected_revision.value.value}, actual {cur.rev.value}.",
                )
            if cur.status == "retired":
                return cur
            # Revalidate ownership under the exclusive registration + machine lock guard.
            evidence = self._collect_ownership_for_machines((req.machine_name,), ensure_durable=True)
            owned = evidence.tasks_for(req.machine_name)
            if req.expected_inventory_digest is not None and evidence.digest != req.expected_inventory_digest:
                raise _conflict(
                    "ownership_inventory_changed",
                    f"Ownership inventory digest mismatch for {req.machine_name.value}.",
                )
            if req.now_monotonic is None and req.now_utc is None:
                dt, ts, _ = _now_and_expiry(None)
                mono = time.monotonic()
                self._validate_reclaimer_clock_against_policy(reclaimer_clock, mono, lease_policy)
            active_res = self._res(req.machine_name)
            blockers = self._assess_retirement(
                cur,
                active_res,
                dt=dt,
                reclaimer_clock=reclaimer_clock,
                now_monotonic=mono,
                clock_skew_allowance_seconds=req.clock_skew_allowance_seconds,
                all_tasks=owned,
                lease_policy=lease_policy,
            )
            if blockers:
                if owned:
                    raise _conflict(
                        "machine_has_active_tasks",
                        f"{req.machine_name.value} has active task ownership: {', '.join(t.value for t in owned)}.",
                        RC.INVARIANT_VIOLATION,
                    )
                if cur.status != "eligible":
                    raise _conflict(
                        "registration_not_eligible", f"Cannot transition {cur.status!r}.", RC.INVARIANT_VIOLATION
                    )
                if active_res is not None and active_res.is_active_at(dt):
                    raise _conflict(
                        "registration_reserved",
                        f"Active reservation {active_res.reservation_id.value} blocks retirement of {req.machine_name.value}.",
                    )
                if cur.lease_expires_at is None:
                    raise _conflict(
                        "registration_lease_not_expired",
                        f"{req.machine_name.value} has no expired lease timestamp.",
                        RC.INVARIANT_VIOLATION,
                    )
                raise _conflict(
                    "registration_lease_not_expired",
                    f"{req.machine_name.value} lease {cur.lease_expires_at} has not expired beyond clock allowance.",
                    RC.INVARIANT_VIOLATION,
                )
            return self._write_transition_locked(
                req.machine_name,
                cur,
                "retired",
                ts=ts,
                actor=actor,
                retired_at=ts,
                retirement_reason=req.reason,
            )

    def validate_and_renew_registration(
        self,
        req: RegistrationRenewRequest,
        *,
        actor: _Actor = None,
        mutation_fence: _Fence = None,
        budget: kernel.WorkBudget | None = None,
    ) -> RegistrationOutcome:
        if req.validate_only:
            rec = self._read_locked(req.machine_name, lambda: self._read_cell(req.machine_name))
            st, reason = _match(rec, req.runtime_id, req.registration_generation)
            return RegistrationOutcome(st or "valid", rec, reason)
        _check_cap(actor, "validate_and_renew_registration")
        with storage.fenced_mutations(mutation_fence), self._locked(req.machine_name, write=True, global_reg=False):
            _, ts, exp = _now_and_expiry(req.now_utc, req.lease_ttl_seconds)
            sweep = None
            if budget is None:
                rec = self._read_cell(req.machine_name, durable=True)
            else:
                result, sweep = self._cell(req.machine_name).read_for_renewal()
                rec = self._decode_registration(req.machine_name, result)
            st, reason = _match(rec, req.runtime_id, req.registration_generation)
            if st is not None:
                return RegistrationOutcome(st, rec, reason)
            assert rec is not None
            if req.expected_revision is not None and not req.expected_revision.matches(rec.rev):
                raise _conflict(
                    "registration_cas_lost",
                    f"Expected registration revision {req.expected_revision.value.value}, got {rec.rev.value}.",
                )
            ts_dt = kernel.parse_utc_strict(ts)
            exp_dt = None if exp is None else kernel.parse_utc_strict(exp)
            rec_renewed_dt = None if rec.last_renewed_at is None else kernel.parse_utc_strict(rec.last_renewed_at)
            rec_exp_dt = None if rec.lease_expires_at is None else kernel.parse_utc_strict(rec.lease_expires_at)
            rec_updated_dt = kernel.parse_utc_strict(rec.updated_at)
            effective_renewed = rec.last_renewed_at if (rec_renewed_dt is not None and ts_dt < rec_renewed_dt) else ts
            if exp_dt is None:
                effective_exp = rec.lease_expires_at
            elif rec_exp_dt is not None and exp_dt < rec_exp_dt:
                effective_exp = rec.lease_expires_at
            else:
                effective_exp = exp
            if rec_renewed_dt is not None and ts_dt < rec_renewed_dt and effective_exp == rec.lease_expires_at:
                return RegistrationOutcome("renewed", rec)
            effective_ts = rec.updated_at if ts_dt < rec_updated_dt else ts
            payload = _payload(
                rec,
                actor,
                effective_ts,
                status="eligible",
                last_renewed_at=effective_renewed,
                lease_expires_at=effective_exp,
            )

            def compact(winner: RegistrationRecord) -> None:
                if (
                    sweep is None
                    or budget is None
                    or winner.rev.value != rec.rev.value + 1
                    or winner.cell_incarnation != rec.cell_incarnation
                ):
                    return
                sync = budget.reserve()
                if sync is None:
                    return

                def admit() -> bool:
                    item = budget.reserve()
                    if item is None:
                        return False
                    item.commit(actual_operations=1)
                    budget.consume_item()
                    return True

                try:
                    sweep(admit)
                except OSError:
                    logging.getLogger(__name__).warning(
                        "Registration sweep failed for %s", req.machine_name.value, exc_info=True
                    )
                finally:
                    sync.commit(actual_operations=1)

            return RegistrationOutcome(
                "renewed", self._publish(req.machine_name, rec.rev.value, payload, after_win=compact)
            )

    def publish_machine_snapshot(
        self, req: MachineSnapshotRequest, *, actor: _Actor = None, mutation_fence: _Fence = None
    ) -> SnapshotPublishOutcome:
        _check_cap(actor, "publish_machine_snapshot")
        target = self._layout.machine_state_file(req.machine_name, req.section)
        with storage.fenced_mutations(mutation_fence), self._locked(req.machine_name, write=True, global_reg=False):
            rec = self._read_cell(req.machine_name, durable=True)
            st, reason = _match(rec, req.runtime_id, req.registration_generation)
            if st is not None:
                return SnapshotPublishOutcome(False, req.machine_name, req.section, reason=reason)
            encoded = storage.canonical_json_bytes(
                req.payload, max_bytes=_LIMITS[req.section], record_type=f"machine_state.{req.section}"
            )
            self._storage.atomic_replace_bytes(target, encoded, mode=0o644)
            return SnapshotPublishOutcome(True, req.machine_name, req.section, Digest(storage.sha256_bytes(encoded)))


__all__ = (
    "MachineDeclaration",
    "MachineSnapshotRequest",
    "RegisterMachineRequest",
    "RegistrationOutcome",
    "RegistrationOutcomeStatus",
    "RegistrationRecord",
    "RegistrationRenewRequest",
    "RegistrationReservation",
    "RegistrationStatus",
    "RegistrationStore",
    "RetireMachineRequest",
    "RetirementEvidenceReport",
    "SharedRegistrationLockRank",
    "SnapshotPublishOutcome",
    "SuccessorPrecheckRequest",
    "SuccessorPrecheckResult",
)
