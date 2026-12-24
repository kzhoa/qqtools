"""``CapacityLedger``, Rank 40 lock owner, and ``PreemptibleLease`` store."""

from __future__ import annotations

import os
import posixpath
import re
import secrets
import stat
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from datetime import datetime, timezone
from enum import IntEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal

from ..kernel import (
    AcquisitionId,
    BootId,
    Digest,
    Epoch,
    ExpectedRevision,
    GroupName,
    HostId,
    Incarnation,
    InstanceId,
    MachineName,
    PrincipalCapabilities,
    ProcessIdentity,
    ProjectId,
    ReasonRef,
    RequestId,
    Revision,
    RuntimeId,
    TaskId,
    TxId,
    ValidationError,
    canonical_gpu_ids,
    format_utc_seconds,
    is_valid_utc_timestamp,
    require_bounded_utf8,
    require_finite_float,
)
from ..storage import (
    AlreadyExistsError,
    CellDurabilityError,
    DirectoryStamp,
    InvalidFileTypeError,
    LockHierarchy,
    LockKey,
    OsProbeError,
    RecordSizeError,
    StorageError,
    StrictJsonError,
    SymlinkRejectedError,
    atomic_replace_json,
    canonical_json_digest,
    create_if_absent_json,
    ensure_directory,
    ensure_file_and_parent_durable,
    fsync_directory,
    inspect_mapping_keys,
    open_directory_nofollow,
    os_env,
    read_json_limited,
    read_json_limited_at,
    require_mapping_exact_keys,
    require_strict_bool,
    require_strict_int,
    require_strict_str,
    unlink_if_same_inode,
)
from .config import IDLE_CONFIG_MAX_BYTES, AgentConfig, LocalConfigLockRank, MachineConfigStore
from .errors import (
    BusyLockYield,
    LifecycleStateCorruptError,
    MachineConfigError,
    MachineIdentityError,
    MachineReasonCode,
    ResponsibilityTransitionError,
)
from .gpu_policy import (
    IMPLICIT_AUTO_GPU_POLICY_FINGERPRINT,
    IMPLICIT_AUTO_GPU_POLICY_REVISION,
    GpuPolicyError,
    GpuPolicyMode,
    GpuPolicyRecord,
    GpuPolicyStore,
    GpuReservationContext,
    build_gpu_policy_record,
    validate_gpu_reservation,
)
from .identity import MachineIdentity, detect_legacy_idle_markers, preemptible_lease_bootstrap_marker_path
from .idle_config import _resolve_gpu_selector_core
from .lifecycle import AgentLifecycleStore
from .paths import MACHINE_SCHEMA_VERSION, IdleInstanceId, MachinePaths
from .responsibilities import (
    CAPACITY_HELD_STATES,
    MAX_RESPONSIBILITY_RECORDS,
    RESPONSIBILITY_RECORD_MAX_BYTES,
    BorrowGrant,
    CensusSnapshot,
    CensusSummary,
    CpuLanePolicy,
    ExternalVramSnapshot,
    HandoffFenceSnapshot,
    Lane,
    LocalResponsibilityRecord,
    LocalResponsibilityState,
    OccupancySnapshot,
    ReservationMatch,
    ResponsibilityExecution,
    ResponsibilityIdentity,
    ResponsibilityResources,
    ResponsibilitySendGate,
    ResponsibilitySettlement,
    ResponsibilityTier,
    ResponsibilityTransition,
    validate_and_apply_transition,
)

CPU_POLICY_MAX_BYTES: Final[int] = 4_096
GPU_POLICY_MAX_BYTES: Final[int] = 65_536
PREEMPTIBLE_LEASE_MAX_BYTES: Final[int] = 16_384

PreemptibleLeasePhase = Literal["PREPARING", "ARMED", "RUNNING", "STOPPING"]
PreemptibleOriginPhase = Literal["PREPARING", "ARMED", "RUNNING"]
PreemptibleRetryOutcome = Literal["succeeded", "failed", "stopped", "unstarted_sealed", "unknown"]
PreemptibleSendStatus = Literal["sent", "definitely_unsent", "uncertain"]

_ADMISSION_ROLES = frozenset({"primary", "borrow"})
_LEASE_PHASES = frozenset({"PREPARING", "ARMED", "RUNNING", "STOPPING"})
_ORIGIN_PHASES = frozenset({"PREPARING", "ARMED", "RUNNING"})
_RETRY_OUTCOMES = frozenset({"succeeded", "failed", "stopped", "unstarted_sealed", "unknown"})
_SEND_STATUSES = frozenset({"sent", "definitely_unsent", "uncertain"})
_GO_CHECKS = frozenset({1, 2, 3, 4, 5, 6, 7})
_EXIT_COMMON = frozenset(
    {"schema_version", "idle_instance_id", "runtime_id", "kind", "pgid_absent_verified", "observed_at"}
)
_EXIT_IDENTITY_KEYS = frozenset({"process_group_id", "process_group_start_ticks"})
_EXIT_KEYS: dict[tuple[str, bool], frozenset[str]] = {
    ("exited", True): _EXIT_COMMON | _EXIT_IDENTITY_KEYS | {"exit_code"},
    ("unstarted_sealed", True): _EXIT_COMMON | _EXIT_IDENTITY_KEYS | {"sender_sealed", "reason"},
    ("unstarted_sealed", False): _EXIT_COMMON | {"sender_sealed", "reason"},
    ("unknown", True): _EXIT_COMMON | _EXIT_IDENTITY_KEYS | {"reason"},
    ("unknown", False): _EXIT_COMMON | {"sender_sealed", "reason"},
}
_TMP_MAX = 64
_TMP_RE = re.compile(r"\.([A-Za-z0-9._-]+)\.[0-9a-f]{32}\.tmp\Z", re.ASCII)
_READ_ERRS = (SymlinkRejectedError, InvalidFileTypeError, RecordSizeError, StrictJsonError, OSError)
_UNSET = object()
_Sig = tuple[int, int, int, int, int]
_RC = MachineReasonCode


def _check_fields(obj: Any, spec: dict[str, type[Any]], err: type[Exception] = TypeError) -> None:
    for nm, typ in spec.items():
        _req_type(getattr(obj, nm), typ, nm, err)


class LocalAdmissionLockRank(IntEnum):
    """Local lock rank owned exclusively by ``machine/capacity.py``."""

    LOCAL_ADMISSION = 40


def _dc_keys(cls: type[Any]) -> frozenset[str]:
    return frozenset(f.name for f in fields(cls))


def _utc_now() -> str:
    return format_utc_seconds(datetime.now(timezone.utc))


def _req_type(v: object, t: type[Any], n: str, err: type[Exception] = TypeError) -> None:
    if type(v) is not t:
        raise err(f"{n} must be {t.__name__}, got {type(v).__name__}.")


def _rv(v: object, t: type[Any], n: str, *, opt: bool = False) -> None:
    if v is not None or not opt:
        _req_type(v, t, n, lambda m: ValidationError(f"invalid_{n}", m))  # type: ignore[arg-type]


def _ri(v: object, n: str, lo: int | None = None, hi: int | None = None) -> int:
    try:
        return require_strict_int(v, field_name=n, min_value=lo, max_value=hi)
    except StrictJsonError as exc:
        raise ValidationError("invalid_int", str(exc)) from exc


def _rb(v: object, n: str) -> bool:
    try:
        return require_strict_bool(v, field_name=n)
    except StrictJsonError as exc:
        raise ValidationError("invalid_bool", str(exc)) from exc


def _rs(v: object, n: str, max_b: int = 256) -> str:
    try:
        return require_strict_str(v, field_name=n, non_empty=True, max_bytes=max_b)
    except (StrictJsonError, RecordSizeError) as exc:
        raise ValidationError("invalid_str", str(exc)) from exc


def _ru(v: object, n: str) -> str:
    s = _rs(v, n, 64)
    if not is_valid_utc_timestamp(s):
        raise ValidationError("invalid_timestamp", f"{n} must be strict ISO-8601 UTC: {s!r}.")
    return s


def _rf(v: object, n: str, *, gt_zero: bool = False) -> float:
    x = require_finite_float(v, n, min_value=0.0)
    if gt_zero and x <= 0.0:
        raise ValidationError("invalid_timeout", f"{n} must be > 0.")
    return x


def _check_revs(obj: Any, names: tuple[str, ...], err: type[Exception] = TypeError) -> None:
    for nm in names:
        _req_type(getattr(obj, nm), Revision, nm, err)


def _req_cap(granted: PrincipalCapabilities, required: PrincipalCapabilities, op: str) -> None:
    if type(granted) is not PrincipalCapabilities:
        raise ResponsibilityTransitionError(
            "invalid_capabilities",
            f"capabilities must be PrincipalCapabilities, got {type(granted).__name__}.",
        )
    if (granted.value & required.value) != required.value:
        raise ResponsibilityTransitionError(
            "capability_denied",
            f"{op} requires {required!r}.",
            details={"operation": op, "required": required.value, "granted": granted.value},
        )


def _to_json(v: object) -> object:
    if v is None or type(v) in (str, int, float, bool):
        return v
    if isinstance(v, tuple):
        return list(v)
    if type(v) is ProcessIdentity:
        return v.to_mapping()
    return v.to_dict() if hasattr(v, "to_dict") else v.value  # type: ignore[attr-defined]


def _enc(obj: Any) -> dict[str, object]:
    return {f.name: _to_json(getattr(obj, f.name)) for f in fields(obj)}


def _req_direct_pi(pi: object, n: str) -> ProcessIdentity:
    _rv(pi, ProcessIdentity, n)
    assert type(pi) is ProcessIdentity
    if pi.wrapper_pid is not None or pi.wrapper_start_ticks is not None:
        raise ValidationError("invalid_process_identity", f"{n}: direct guardian requires wrapper_*=None.")
    return pi


def _validate_guardian_scope(process_identity: ProcessIdentity, owner_identity: LeaseOwnerIdentity) -> None:
    _req_direct_pi(process_identity, "process_identity")
    if (
        process_identity.host_id.value != owner_identity.host_id
        or process_identity.boot_id != owner_identity.boot_id
        or process_identity.pid_ns != owner_identity.pid_ns
    ):
        raise ValidationError(
            "guardian_scope_mismatch",
            "Guardian process_identity scope (host_id, boot_id, pid_ns) must match owner_identity.",
        )


def resolve_preemptible_gpu_ids(
    configured_gpu_ids: Sequence[int],
    *,
    visible_gpu_ids: Sequence[int],
    draining_gpu_ids: Sequence[int] = (),
) -> tuple[int, ...] | None:
    """Purely resolve Idle GPU selector (explicit IDs or ``(-1,)``) against eligible visible GPUs."""
    if isinstance(configured_gpu_ids, (str, bytes, bytearray)) or not isinstance(configured_gpu_ids, Sequence):
        raise ValidationError("invalid_gpu_ids", "configured_gpu_ids must be a non-empty sequence of integers.")
    cfg_vals = tuple(configured_gpu_ids)
    if not cfg_vals:
        raise ValidationError("empty_gpu_ids", "configured_gpu_ids must not be empty.")
    selectors = (
        (-1,)
        if len(cfg_vals) == 1 and type(cfg_vals[0]) is int and cfg_vals[0] == -1
        else canonical_gpu_ids(cfg_vals, allow_empty=False)
    )
    visible = canonical_gpu_ids(visible_gpu_ids, allow_empty=True)
    draining = canonical_gpu_ids(draining_gpu_ids, allow_empty=True)
    _, resolved = _resolve_gpu_selector_core(selectors, visible_gpu_ids=visible, draining_gpu_ids=draining)
    return resolved


_DEC: dict[str, Callable[[object, str], object]] = {
    "str": lambda r, n: _rs(r, n),
    "str128": lambda r, n: _rs(r, n, 128),
    "str32": lambda r, n: _rs(r, n, 32),
    "utc": _ru,
    "int": lambda r, n: _ri(r, n),
    "int0": lambda r, n: _ri(r, n, 0),
    "int1": lambda r, n: _ri(r, n, 1),
    "float0": _rf,
    "float>0": lambda r, n: _rf(r, n, gt_zero=True),
    "rev0": lambda r, n: Revision(_ri(r, n, 0)),
    "rev1": lambda r, n: Revision(_ri(r, n, 1)),
    "boot": lambda r, n: BootId(_rs(r, n, 64)),
    "digest": lambda r, n: Digest(_rs(r, n, 64)),
    "iid": lambda r, n: IdleInstanceId(_rs(r, n, 64)),
    "inst": lambda r, n: InstanceId(_rs(r, n, 32)),
    "rid": lambda r, n: RuntimeId(_rs(r, n, 64)),
    "gpus": lambda r, n: (
        canonical_gpu_ids(r, allow_empty=False)
        if type(r) in (list, tuple)
        else (_ for _ in ()).throw(ValidationError("invalid_gpu_ids", f"{n} must be list."))
    ),  # type: ignore[arg-type]
    "owner": lambda r, _: LeaseOwnerIdentity.from_dict(r),
    "stop": lambda r, _: PreemptibleStopRecord.from_dict(r),
    "lease": lambda r, _: PreemptibleLease.from_dict(r),
    "retry": lambda r, _: PreemptibleRetryReceipt.from_dict(r),
    "pi": lambda r, n: _pi_dec(r, n),
}


def _decode_dc(cls: type[Any], data: object, rec_type: str, spec: dict[str, str], *, ver: int | None = None) -> Any:
    o = require_mapping_exact_keys(data, _dc_keys(cls), record_type=rec_type)
    if ver is not None and _ri(o["schema_version"], "schema_version", 1) != ver:
        raise ValidationError("invalid_schema_version", f"schema_version must be {ver}.")
    return cls(
        **{
            k: (
                ver
                if k == "schema_version"
                else (None if kd.startswith("opt:") and o[k] is None else _DEC[kd.removeprefix("opt:")](o[k], k))
            )
            for k, kd in spec.items()
        }
    )


def _pi_dec(data: object, rt: str) -> ProcessIdentity:
    o = require_mapping_exact_keys(data, _dc_keys(ProcessIdentity), record_type=rt)
    wp = None if o["wrapper_pid"] is None else _ri(o["wrapper_pid"], "wrapper_pid", 1)
    wt = None if o["wrapper_start_ticks"] is None else _ri(o["wrapper_start_ticks"], "wrapper_start_ticks", 0)
    return ProcessIdentity(
        HostId(_rs(o["host_id"], "host_id")),
        BootId(_rs(o["boot_id"], "boot_id", 64)),
        _ri(o["pid_ns"], "pid_ns", 1),
        wp,
        wt,
        _ri(o["process_group_id"], "pgid", 1),
        _ri(o["process_group_start_ticks"], "pg_ticks", 0),
    )


def _val_lane(lane: object, gpus: object, cpus: object, ctx: str) -> tuple[Lane, tuple[int, ...] | None, int | None]:
    if lane == "gpu":
        if cpus is not None or type(gpus) not in (list, tuple):
            raise ValidationError("lane_allocation_mismatch", f"{ctx}: lane='gpu' requires gpu_ids and cpu_slots=None.")
        return ("gpu", canonical_gpu_ids(gpus, allow_empty=False), None)
    if lane == "cpu":
        if gpus is not None:
            raise ValidationError("lane_allocation_mismatch", f"{ctx}: lane='cpu' requires gpu_ids=None.")
        return ("cpu", None, _ri(cpus, f"{ctx}.cpu_slots", 1))
    raise ValidationError("invalid_lane", f"{ctx}: lane must be 'gpu' or 'cpu', got {lane!r}.")


def _norm_root(root: Path) -> str:
    if not isinstance(root, Path):
        raise ValidationError("invalid_shared_root", "shared_root must be Path.")
    raw = os.fspath(root)
    if not raw or "\x00" in raw or not raw.startswith("/") or raw == "/":
        raise ValidationError("invalid_shared_root", f"Invalid shared_root: {raw!r}.")
    norm = posixpath.normpath(raw)
    if norm.startswith("//"):
        norm = "/" + norm.lstrip("/")
    if norm == "/":
        raise ValidationError("invalid_shared_root", f"Invalid shared_root: {raw!r}.")
    return norm


def _acq_from_name(name: str) -> AcquisitionId | None:
    if not name.endswith(".json"):
        return None
    try:
        return AcquisitionId(name[:-5])
    except ValidationError:
        return None


def _is_tmp_name(name: str) -> bool:
    m = _TMP_RE.fullmatch(name)
    if m is None or len(p := m.group(1)) > _TMP_MAX:
        return False
    if len(p) < _TMP_MAX:
        return _acq_from_name(p) is not None
    try:
        AcquisitionId(p)
        return True
    except ValidationError:
        return False


def _entry_sig(st: os.stat_result) -> _Sig:
    return (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size)


def _compute_occupancy(
    recs: Mapping[AcquisitionId, LocalResponsibilityRecord],
    *,
    census_complete: bool,
    backpressure_active: bool,
    capacity_uncertain: bool,
) -> OccupancySnapshot:
    hg: set[int] = set()
    hc = hcnt = dcnt = ccnt = 0
    pg: dict[ProjectId, set[int]] = {}
    pc: dict[ProjectId, int] = {}
    for r in recs.values():
        if r.tier == "HOT":
            hcnt += 1
            if r.resources.lane == "gpu" and r.resources.gpu_ids is not None:
                hg.update(r.resources.gpu_ids)
                pg.setdefault(r.identity.project_id, set()).update(r.resources.gpu_ids)
            elif r.resources.lane == "cpu" and r.resources.cpu_slots is not None:
                hc += r.resources.cpu_slots
                pc[r.identity.project_id] = pc.get(r.identity.project_id, 0) + r.resources.cpu_slots
        elif r.tier == "DRAIN_SHARED":
            dcnt += 1
        else:
            ccnt += 1
    p_gpus = MappingProxyType({k: frozenset(v) for k, v in pg.items()})
    return OccupancySnapshot(
        frozenset(hg),
        hc,
        hcnt,
        dcnt,
        ccnt,
        len(recs),
        backpressure_active,
        capacity_uncertain,
        census_complete,
        p_gpus,
        MappingProxyType(pc),
    )


def _cap_digest(
    recs: Mapping[AcquisitionId, LocalResponsibilityRecord],
    cpu_pol: CpuLanePolicy | None,
    ext: ExternalVramSnapshot | None,
) -> Digest:
    held = [r for r in recs.values() if r.capacity_held]
    hg = sorted({g for r in held if r.resources.lane == "gpu" and r.resources.gpu_ids for g in r.resources.gpu_ids})
    hc = sum(r.resources.cpu_slots for r in held if r.resources.lane == "cpu" and r.resources.cpu_slots)
    ext_d = (
        None
        if ext is None
        else {
            "accounting_mode": ext.accounting_mode,
            "excluded_idle_gpu_ids": list(ext.excluded_idle_gpu_ids),
            "per_gpu_external_mib": {str(k): v for k, v in sorted(ext.per_gpu_external_mib.items())},
            "status": ext.status,
        }
    )
    rows = [
        [r.acquisition_id.value, r.rev, r.state.value]
        for r in sorted(recs.values(), key=lambda x: x.acquisition_id.value)
    ]
    return Digest(
        canonical_json_digest(
            {
                "cpu_policy": cpu_pol and cpu_pol.to_dict(),
                "external_vram": ext_d,
                "held_cpu_slots": hc,
                "held_gpu_ids": hg,
                "records": rows,
            }
        )
    )


# ---------------------------------------------------------------------------
# PreemptibleLease schema types (schema_version = 2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LeaseOwnerIdentity:
    host_id: str
    boot_id: BootId
    pid_ns: int
    pid: int
    start_ticks: int

    def __post_init__(self) -> None:
        require_bounded_utf8(self.host_id, "owner.host_id", max_bytes=256, allow_empty=False, reject_control=True)
        _rv(self.boot_id, BootId, "boot_id")
        _ri(self.pid_ns, "pid_ns", 1)
        _ri(self.pid, "pid", 1)
        _ri(self.start_ticks, "start_ticks", 0)

    def to_dict(self) -> dict[str, object]:
        return _enc(self)

    @classmethod
    def from_dict(cls, data: object) -> LeaseOwnerIdentity:
        return _decode_dc(cls, data, "lease_owner_identity", _OWNER_SPEC)


@dataclass(frozen=True, slots=True)
class PreemptibleStopRecord:
    reason: str
    requester: str
    requested_at: str
    grace_deadline_mono: float | None
    grace_deadline_boot_id: BootId
    origin_phase: PreemptibleOriginPhase

    def __post_init__(self) -> None:
        require_bounded_utf8(self.reason, "stop.reason", max_bytes=256, allow_empty=False, reject_control=True)
        require_bounded_utf8(self.requester, "stop.requester", max_bytes=128, allow_empty=False, reject_control=True)
        _ru(self.requested_at, "stop.requested_at")
        if self.grace_deadline_mono is not None:
            object.__setattr__(self, "grace_deadline_mono", _rf(self.grace_deadline_mono, "stop.grace_deadline_mono"))
        _rv(self.grace_deadline_boot_id, BootId, "grace_deadline_boot_id")
        if self.origin_phase not in _ORIGIN_PHASES:
            raise ValidationError("invalid_origin_phase", f"Invalid origin_phase: {self.origin_phase!r}.")

    def to_dict(self) -> dict[str, object]:
        return _enc(self)

    @classmethod
    def from_dict(cls, data: object) -> PreemptibleStopRecord:
        return _decode_dc(cls, data, "preemptible_stop", _STOP_SPEC)


@dataclass(frozen=True, slots=True)
class PreemptibleRetryReceipt:
    idle_instance_id: IdleInstanceId
    outcome: PreemptibleRetryOutcome
    exit_code: int | None
    exited_at: str | None
    failure_count: int
    next_retry_at: str | None
    boot_id: BootId
    terminal_receipt_digest: Digest | None

    def __post_init__(self) -> None:
        _rv(self.idle_instance_id, IdleInstanceId, "idle_instance_id")
        if self.outcome not in _RETRY_OUTCOMES:
            raise ValidationError("invalid_retry_outcome", f"Invalid outcome: {self.outcome!r}.")
        if self.exit_code is not None:
            _ri(self.exit_code, "exit_code")
        if self.outcome == "succeeded":
            if self.exit_code != 0:
                raise ValidationError("invalid_retry_exit_code", "outcome='succeeded' requires exit_code == 0.")
        elif self.outcome == "failed":
            if self.exit_code is None or self.exit_code == 0:
                raise ValidationError(
                    "invalid_retry_exit_code", "outcome='failed' requires a non-zero integer exit_code."
                )
        elif self.outcome in ("unstarted_sealed", "unknown"):
            if self.exit_code is not None:
                raise ValidationError("invalid_retry_exit_code", f"outcome={self.outcome!r} requires exit_code=None.")
        if self.exited_at is not None:
            _ru(self.exited_at, "exited_at")
        _ri(self.failure_count, "failure_count", 0)
        if self.next_retry_at is not None:
            _ru(self.next_retry_at, "next_retry_at")
        _rv(self.boot_id, BootId, "boot_id")
        _rv(self.terminal_receipt_digest, Digest, "terminal_receipt_digest", opt=True)

    def to_dict(self) -> dict[str, object]:
        return _enc(self)

    @classmethod
    def from_dict(cls, data: object) -> PreemptibleRetryReceipt:
        return _decode_dc(cls, data, "preemptible_retry_receipt", _RETRY_SPEC)


@dataclass(frozen=True, slots=True)
class PreemptibleLease:
    lease_kind: Literal["idle_job"]
    idle_instance_id: IdleInstanceId
    owner_instance_id: InstanceId
    owner_identity: LeaseOwnerIdentity
    phase: PreemptibleLeasePhase
    created_at: str
    updated_at: str
    resolved_gpu_ids: tuple[int, ...]
    idle_config_revision: Revision
    agent_config_revision: Revision
    gpu_policy_revision: Revision
    gpu_policy_fingerprint: Digest
    demand_revision_at_prepare: Revision
    handoff_membership_rev: int
    config_digest: Digest
    stop_timeout_seconds: float
    process_identity: ProcessIdentity | None = None
    command_started_at: str | None = None
    command_witness_digest: Digest | None = None
    stop: PreemptibleStopRecord | None = None

    def __post_init__(self) -> None:
        if self.lease_kind != "idle_job":
            raise ValidationError("invalid_lease_kind", f"lease_kind must be 'idle_job', got {self.lease_kind!r}.")
        _rv(self.idle_instance_id, IdleInstanceId, "idle_instance_id")
        _rv(self.owner_instance_id, InstanceId, "owner_instance_id")
        _rv(self.owner_identity, LeaseOwnerIdentity, "owner_identity")
        if self.phase not in _LEASE_PHASES:
            raise ValidationError("invalid_lease_phase", f"Invalid phase: {self.phase!r}.")
        _ru(self.created_at, "created_at")
        _ru(self.updated_at, "updated_at")
        object.__setattr__(self, "resolved_gpu_ids", canonical_gpu_ids(self.resolved_gpu_ids, allow_empty=False))
        _check_revs(
            self,
            ("idle_config_revision", "agent_config_revision", "gpu_policy_revision", "demand_revision_at_prepare"),
            lambda m: ValidationError("invalid_revision", m),
        )  # type: ignore[arg-type]
        _rv(self.gpu_policy_fingerprint, Digest, "gpu_policy_fingerprint")
        _rv(self.config_digest, Digest, "config_digest")
        _ri(self.handoff_membership_rev, "handoff_membership_rev", 0)
        object.__setattr__(
            self, "stop_timeout_seconds", _rf(self.stop_timeout_seconds, "stop_timeout_seconds", gt_zero=True)
        )
        if self.process_identity is not None:
            _validate_guardian_scope(self.process_identity, self.owner_identity)
        if self.command_started_at is not None:
            _ru(self.command_started_at, "command_started_at")
        _rv(self.command_witness_digest, Digest, "command_witness_digest", opt=True)
        if (self.command_started_at is None) != (self.command_witness_digest is None):
            raise ValidationError("invalid_lease_witness", "command_started_at and command_witness_digest must pair.")
        _rv(self.stop, PreemptibleStopRecord, "stop", opt=True)
        pi, wit, stop = self.process_identity is not None, self.command_started_at is not None, self.stop
        if self.phase == "PREPARING":
            ok = not pi and not wit and stop is None
        elif self.phase == "ARMED":
            ok = pi and not wit and stop is None
        elif self.phase == "RUNNING":
            ok = pi and wit and stop is None
        elif stop is not None:
            op = stop.origin_phase
            ok = (not pi and not wit) if op == "PREPARING" else (pi and (wit or op != "RUNNING"))
        else:
            ok = False
        if not ok:
            raise ValidationError("invalid_phase_invariant", f"Lease invariants violated for phase={self.phase}.")

    def to_dict(self) -> dict[str, object]:
        return _enc(self)

    @classmethod
    def from_dict(cls, data: object) -> PreemptibleLease:
        return _decode_dc(cls, data, "preemptible_lease", _LEASE_SPEC)


@dataclass(frozen=True, slots=True)
class PreemptibleLeaseSlot:
    schema_version: Literal[2]
    runtime_id: RuntimeId
    runtime_generation: int
    record_rev: Revision
    demand_revision: Revision
    lease: PreemptibleLease | None
    retry_receipt: PreemptibleRetryReceipt | None

    def __post_init__(self) -> None:
        if _ri(self.schema_version, "schema_version", 1) != MACHINE_SCHEMA_VERSION:
            raise ValidationError("invalid_schema_version", f"schema_version must be {MACHINE_SCHEMA_VERSION}.")
        _rv(self.runtime_id, RuntimeId, "runtime_id")
        _ri(self.runtime_generation, "runtime_generation", 1)
        if type(self.record_rev) is not Revision or self.record_rev.value < 1:
            raise ValidationError("invalid_revision", "record_rev must be Revision >= 1.")
        if type(self.demand_revision) is not Revision or self.demand_revision.value < 0:
            raise ValidationError("invalid_revision", "demand_revision must be Revision >= 0.")
        _rv(self.lease, PreemptibleLease, "lease", opt=True)
        _rv(self.retry_receipt, PreemptibleRetryReceipt, "retry_receipt", opt=True)

    def to_dict(self) -> dict[str, object]:
        return _enc(self)

    @classmethod
    def from_dict(cls, data: object) -> PreemptibleLeaseSlot:
        return _decode_dc(cls, data, "preemptible_lease_slot", _SLOT_SPEC, ver=MACHINE_SCHEMA_VERSION)


_OWNER_SPEC = {"host_id": "str", "boot_id": "boot", "pid_ns": "int1", "pid": "int1", "start_ticks": "int0"}
_STOP_SPEC = {
    "reason": "str",
    "requester": "str128",
    "requested_at": "utc",
    "grace_deadline_mono": "opt:float0",
    "grace_deadline_boot_id": "boot",
    "origin_phase": "str32",
}
_RETRY_SPEC = {
    "idle_instance_id": "iid",
    "outcome": "str32",
    "exit_code": "opt:int",
    "exited_at": "opt:utc",
    "failure_count": "int0",
    "next_retry_at": "opt:utc",
    "boot_id": "boot",
    "terminal_receipt_digest": "opt:digest",
}
_LEASE_SPEC = {
    "lease_kind": "str32",
    "idle_instance_id": "iid",
    "owner_instance_id": "inst",
    "owner_identity": "owner",
    "phase": "str32",
    "created_at": "utc",
    "updated_at": "utc",
    "resolved_gpu_ids": "gpus",
    "idle_config_revision": "rev0",
    "agent_config_revision": "rev0",
    "gpu_policy_revision": "rev0",
    "gpu_policy_fingerprint": "digest",
    "demand_revision_at_prepare": "rev0",
    "handoff_membership_rev": "int0",
    "config_digest": "digest",
    "stop_timeout_seconds": "float>0",
    "process_identity": "opt:pi",
    "command_started_at": "opt:utc",
    "command_witness_digest": "opt:digest",
    "stop": "opt:stop",
}
_SLOT_SPEC = {
    "schema_version": "int1",
    "runtime_id": "rid",
    "runtime_generation": "int1",
    "record_rev": "rev1",
    "demand_revision": "rev0",
    "lease": "opt:lease",
    "retry_receipt": "opt:retry",
}


@dataclass(frozen=True, slots=True)
class PreemptibleLeaseObservation:
    present: bool
    valid: bool
    slot: PreemptibleLeaseSlot | None
    reason: ReasonRef | None
    matches_bound_generation: bool | None = None


@dataclass(frozen=True, slots=True)
class PreemptibleSendResult:
    status: PreemptibleSendStatus
    detail: str | None = None

    def __post_init__(self) -> None:
        if self.status not in _SEND_STATUSES:
            raise ValidationError("invalid_send_status", f"Invalid send status: {self.status!r}.")
        if self.detail is not None:
            require_bounded_utf8(self.detail, "PreemptibleSendResult.detail", max_bytes=256, allow_empty=False)


# ---------------------------------------------------------------------------
# Pure 7-family Preemptible GO evaluation
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PreemptibleGoCheckFailure:
    check_index: Literal[1, 2, 3, 4, 5, 6, 7]
    reason: ReasonRef
    detail: str

    def __post_init__(self) -> None:
        if type(self.check_index) is not int or self.check_index not in _GO_CHECKS:
            raise ValueError(f"check_index must be in 1..7, got {self.check_index!r}")
        _req_type(self.reason, ReasonRef, "reason")
        require_bounded_utf8(self.detail, "detail", max_bytes=512, allow_empty=False)


@dataclass(frozen=True, slots=True)
class PreemptibleGoEvaluation:
    allowed: bool
    failed_checks: tuple[PreemptibleGoCheckFailure, ...]
    blocking_reasons: tuple[ReasonRef, ...]

    def __post_init__(self) -> None:
        _rb(self.allowed, "allowed")
        if type(self.failed_checks) is not tuple or type(self.blocking_reasons) is not tuple:
            raise TypeError("failed_checks and blocking_reasons must be tuples")
        if self.allowed and (self.failed_checks or self.blocking_reasons):
            raise ValueError("allowed=True cannot carry failures")
        if not self.allowed and not self.failed_checks:
            raise ValueError("allowed=False must carry at least one failure")


@dataclass(frozen=True, slots=True)
class PreemptiblePrepareRequest:
    idle_instance_id: IdleInstanceId
    owner_instance_id: InstanceId
    owner_identity: LeaseOwnerIdentity
    runtime_generation: int
    resolved_gpu_ids: tuple[int, ...]
    idle_config_revision: Revision
    agent_config_revision: Revision
    gpu_policy_revision: Revision
    gpu_policy_fingerprint: Digest
    expected_demand_revision: Revision
    handoff_membership_rev: int
    config_digest: Digest
    stop_timeout_seconds: float

    def __post_init__(self) -> None:
        _check_fields(
            self,
            {
                "idle_instance_id": IdleInstanceId,
                "owner_instance_id": InstanceId,
                "owner_identity": LeaseOwnerIdentity,
                "gpu_policy_fingerprint": Digest,
                "config_digest": Digest,
            },
        )
        _ri(self.runtime_generation, "runtime_generation", 1)
        object.__setattr__(self, "resolved_gpu_ids", canonical_gpu_ids(self.resolved_gpu_ids, allow_empty=False))
        _check_revs(
            self, ("idle_config_revision", "agent_config_revision", "gpu_policy_revision", "expected_demand_revision")
        )
        _ri(self.handoff_membership_rev, "handoff_membership_rev", 0)
        object.__setattr__(
            self, "stop_timeout_seconds", _rf(self.stop_timeout_seconds, "stop_timeout_seconds", gt_zero=True)
        )


@dataclass(frozen=True, slots=True)
class PreemptibleActivateRequest:
    idle_instance_id: IdleInstanceId
    owner_instance_id: InstanceId
    runtime_id: RuntimeId
    runtime_generation: int
    expected_record_rev: ExpectedRevision
    owner_identity: LeaseOwnerIdentity
    process_identity: ProcessIdentity
    resolved_gpu_ids: tuple[int, ...]
    idle_config_revision: Revision
    agent_config_revision: Revision
    gpu_policy_revision: Revision
    gpu_policy_fingerprint: Digest
    config_digest: Digest
    handoff_membership_rev: int
    expires_mono: float
    expected_demand_revision: Revision

    def __post_init__(self) -> None:
        _check_fields(
            self,
            {
                "idle_instance_id": IdleInstanceId,
                "owner_instance_id": InstanceId,
                "runtime_id": RuntimeId,
                "expected_record_rev": ExpectedRevision,
                "owner_identity": LeaseOwnerIdentity,
                "gpu_policy_fingerprint": Digest,
                "config_digest": Digest,
            },
        )
        _ri(self.runtime_generation, "runtime_generation", 1)
        _req_direct_pi(self.process_identity, "process_identity")
        object.__setattr__(self, "resolved_gpu_ids", canonical_gpu_ids(self.resolved_gpu_ids, allow_empty=False))
        _check_revs(
            self, ("idle_config_revision", "agent_config_revision", "gpu_policy_revision", "expected_demand_revision")
        )
        _ri(self.handoff_membership_rev, "handoff_membership_rev", 0)
        object.__setattr__(self, "expires_mono", _rf(self.expires_mono, "expires_mono"))


@dataclass(frozen=True, slots=True)
class PreemptibleGoLocalSnapshot:
    slot_present: bool
    slot_valid: bool
    runtime_id: RuntimeId | None
    runtime_generation: int | None
    record_rev: Revision | None
    lease_phase: str | None
    idle_instance_id: IdleInstanceId | None
    owner_instance_id: InstanceId | None
    owner_identity: LeaseOwnerIdentity | None
    resolved_gpu_ids: tuple[int, ...] | None
    idle_config_enabled: bool
    agent_mode: str | None
    idle_config_revision: Revision | None
    agent_config_revision: Revision | None
    gpu_policy_revision: Revision | None
    gpu_policy_fingerprint: Digest | None
    re_resolved_gpu_ids: tuple[int, ...] | None
    cpu_policy_valid: bool
    handoff_snapshot: HandoffFenceSnapshot | None
    owner_alive: bool
    now_mono: float
    current_demand_revision: Revision | None
    stop_present: bool
    process_identity_valid: bool
    census_clean: bool
    backpressure_active: bool
    capacity_held_count: int
    visible_gpu_ids: tuple[int, ...]
    lease_handoff_membership_rev: int | None = None
    lease_idle_config_revision: Revision | None = None
    lease_agent_config_revision: Revision | None = None
    lease_gpu_policy_revision: Revision | None = None
    lease_gpu_policy_fingerprint: Digest | None = None
    lease_demand_revision_at_prepare: Revision | None = None
    lease_config_digest: Digest | None = None
    live_config_digest: Digest | None = None
    idle_config_valid: bool = False
    gpu_policy_valid: bool = False
    visible_gpu_ids_present: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "now_mono", _rf(self.now_mono, "now_mono"))
        _ri(self.capacity_held_count, "capacity_held_count", 0)
        object.__setattr__(self, "visible_gpu_ids", canonical_gpu_ids(self.visible_gpu_ids, allow_empty=True))
        if self.re_resolved_gpu_ids is not None:
            object.__setattr__(
                self, "re_resolved_gpu_ids", canonical_gpu_ids(self.re_resolved_gpu_ids, allow_empty=False)
            )


def evaluate_preemptible_go(
    req: PreemptibleActivateRequest, snap: PreemptibleGoLocalSnapshot
) -> PreemptibleGoEvaluation:
    """Evaluate all 7 ``T_go`` check families purely without I/O."""
    _req_type(req, PreemptibleActivateRequest, "req")
    _req_type(snap, PreemptibleGoLocalSnapshot, "snap")
    fails: list[PreemptibleGoCheckFailure] = []

    def add(idx: Literal[1, 2, 3, 4, 5, 6, 7], code: MachineReasonCode, detail: str) -> None:
        fails.append(PreemptibleGoCheckFailure(idx, code.to_reason_ref(), detail))

    owner_ok = (
        snap.runtime_id == req.runtime_id
        and snap.runtime_generation == req.runtime_generation
        and snap.record_rev == req.expected_record_rev.value
        and snap.lease_phase == "PREPARING"
        and snap.idle_instance_id == req.idle_instance_id
        and snap.owner_instance_id == req.owner_instance_id
        and snap.owner_identity == req.owner_identity
        and snap.resolved_gpu_ids == req.resolved_gpu_ids
    )
    if not snap.slot_present or not snap.slot_valid:
        add(1, _RC.IDLE_GO_OWNER_MISMATCH, "lease_slot_missing_or_invalid")
    elif not owner_ok:
        add(1, _RC.IDLE_GO_OWNER_MISMATCH, "lease_identity_revision_or_phase_mismatch")

    cfg_ok = (
        snap.idle_config_valid is True
        and snap.idle_config_enabled is True
        and snap.agent_mode == "daemon"
        and snap.idle_config_revision == req.idle_config_revision
        and snap.lease_idle_config_revision == req.idle_config_revision
        and snap.agent_config_revision == req.agent_config_revision
        and snap.lease_agent_config_revision == req.agent_config_revision
        and snap.gpu_policy_valid is True
        and snap.gpu_policy_revision == req.gpu_policy_revision
        and snap.lease_gpu_policy_revision == req.gpu_policy_revision
        and snap.gpu_policy_fingerprint == req.gpu_policy_fingerprint
        and snap.lease_gpu_policy_fingerprint == req.gpu_policy_fingerprint
        and snap.lease_config_digest == req.config_digest
        and snap.live_config_digest == req.config_digest
        and snap.re_resolved_gpu_ids == req.resolved_gpu_ids
        and snap.cpu_policy_valid is True
    )
    if not cfg_ok:
        add(2, _RC.IDLE_GO_CONFIG_CHANGED, "config_gpu_reresolution_or_cpu_policy_mismatch")

    handoff = snap.handoff_snapshot
    if (
        type(handoff) is not HandoffFenceSnapshot
        or handoff.pending_count != 0
        or handoff.membership_rev != req.handoff_membership_rev
        or snap.lease_handoff_membership_rev != req.handoff_membership_rev
    ):
        add(3, _RC.IDLE_GO_HANDOFF_CHANGED, "handoff_fence_changed_or_pending")
    elif snap.owner_alive is not True:
        add(3, _RC.IDLE_GO_HANDOFF_CHANGED, "owner_process_not_alive")

    if not (snap.now_mono < req.expires_mono):
        add(4, _RC.IDLE_GO_PERMIT_EXPIRED, "activation_expired")

    if (
        snap.current_demand_revision is None
        or snap.current_demand_revision != req.expected_demand_revision
        or snap.lease_demand_revision_at_prepare != req.expected_demand_revision
    ):
        add(5, _RC.IDLE_GO_DEMAND_CHANGED, "demand_revision_mismatch")

    if snap.stop_present is not False:
        add(6, _RC.IDLE_GO_STOP_PENDING, "stop_record_present")
    elif snap.process_identity_valid is not True:
        add(6, _RC.IDLE_GO_STOP_PENDING, "process_identity_invalid")

    if not snap.census_clean:
        add(7, _RC.IDLE_GO_LANE_OCCUPIED, "census_not_clean")
    elif snap.backpressure_active:
        add(7, _RC.IDLE_GO_LANE_OCCUPIED, "backpressure_active")
    elif snap.capacity_held_count != 0:
        add(7, _RC.IDLE_GO_LANE_OCCUPIED, "capacity_held")
    elif snap.visible_gpu_ids_present is not True:
        add(7, _RC.IDLE_GO_LANE_OCCUPIED, "visible_gpu_ids_missing")
    elif not (set(req.resolved_gpu_ids) <= set(snap.visible_gpu_ids)):
        add(7, _RC.IDLE_GO_LANE_OCCUPIED, "gpu_not_visible")

    ft = tuple(fails)
    return PreemptibleGoEvaluation(allowed=not ft, failed_checks=ft, blocking_reasons=tuple(f.reason for f in ft))


# ---------------------------------------------------------------------------
# Request & Outcome DTOs
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ProvisionalReserveRequest:
    project_id: ProjectId
    shared_root: Path
    machine_name: MachineName
    binding_generation: Incarnation
    task_id: TaskId
    group_name: GroupName | None
    lane: Lane
    gpu_ids: tuple[int, ...] | None
    cpu_slots: int | None
    admission_role: Literal["primary", "borrow"]
    admitted_as_borrow: bool
    gpu_limit_gpus: int | None
    group_worker_set_epoch: int | None
    worker_state_epoch: int | None
    expected_registry_revision: Revision
    acquisition_id: AcquisitionId | None = None
    external_vram: ExternalVramSnapshot | None = None
    gpu_context: GpuReservationContext | None = None

    def __post_init__(self) -> None:
        for v, t, n in (
            (self.project_id, ProjectId, "project_id"),
            (self.machine_name, MachineName, "machine_name"),
            (self.binding_generation, Incarnation, "binding_generation"),
            (self.task_id, TaskId, "task_id"),
            (self.expected_registry_revision, Revision, "expected_registry_revision"),
        ):
            _req_type(v, t, n)
        _norm_root(self.shared_root)
        for v, t, n in (
            (self.group_name, GroupName, "group_name"),
            (self.gpu_context, GpuReservationContext, "gpu_context"),
            (self.external_vram, ExternalVramSnapshot, "external_vram"),
            (self.acquisition_id, AcquisitionId, "acquisition_id"),
        ):
            if v is not None:
                _req_type(v, t, n)
        lane, gpus, cpus = _val_lane(self.lane, self.gpu_ids, self.cpu_slots, "ProvisionalReserveRequest")
        object.__setattr__(self, "lane", lane)
        object.__setattr__(self, "gpu_ids", gpus)
        object.__setattr__(self, "cpu_slots", cpus)
        if self.admission_role not in _ADMISSION_ROLES:
            raise ValueError(f"Invalid admission_role: {self.admission_role!r}")
        _rb(self.admitted_as_borrow, "admitted_as_borrow")
        if (self.admission_role == "borrow") != self.admitted_as_borrow:
            raise ValidationError("admission_role_borrow_mismatch", "admission_role disagrees with admitted_as_borrow.")
        for n in ("gpu_limit_gpus", "group_worker_set_epoch", "worker_state_epoch"):
            if (val := getattr(self, n)) is not None:
                _ri(val, n, 0)


@dataclass(frozen=True, slots=True)
class ReservedProvisional:
    record: LocalResponsibilityRecord


@dataclass(frozen=True, slots=True)
class WaitingForIdleExit:
    idle_instance_id: IdleInstanceId | None
    idle_state: str
    demand_revision: Revision
    stop_written: bool
    reason: ReasonRef


@dataclass(frozen=True, slots=True)
class ReserveRejected:
    reason: ReasonRef
    detail: str


@dataclass(frozen=True, slots=True)
class SendGateCommitted:
    record: LocalResponsibilityRecord


@dataclass(frozen=True, slots=True)
class GateCasConflict:
    acquisition_id: AcquisitionId
    expected_rev: int
    actual_rev: int
    actual_state: LocalResponsibilityState
    reason: ReasonRef


@dataclass(frozen=True, slots=True)
class GateNotFound:
    acquisition_id: AcquisitionId


@dataclass(frozen=True, slots=True)
class OfferReleased:
    acquisition_id: AcquisitionId
    released_rev: int


@dataclass(frozen=True, slots=True)
class OfferCasConflict:
    acquisition_id: AcquisitionId
    expected_rev: int
    actual_rev: int
    actual_state: LocalResponsibilityState
    reason: ReasonRef


@dataclass(frozen=True, slots=True)
class OfferNotFound:
    acquisition_id: AcquisitionId


@dataclass(frozen=True, slots=True)
class TransitionApplied:
    record: LocalResponsibilityRecord


@dataclass(frozen=True, slots=True)
class RecordUnlinked:
    acquisition_id: AcquisitionId
    unlinked_rev: int


@dataclass(frozen=True, slots=True)
class TransitionCasConflict:
    acquisition_id: AcquisitionId
    expected_rev: int
    actual_rev: int
    reason: ReasonRef


@dataclass(frozen=True, slots=True)
class TransitionNotFound:
    acquisition_id: AcquisitionId


@dataclass(frozen=True, slots=True)
class PreemptiblePrepareCommitted:
    slot: PreemptibleLeaseSlot


@dataclass(frozen=True, slots=True)
class PreemptiblePrepareRejected:
    reason: ReasonRef
    detail: str


@dataclass(frozen=True, slots=True)
class PreemptibleActivated:
    slot: PreemptibleLeaseSlot
    evaluation: PreemptibleGoEvaluation


@dataclass(frozen=True, slots=True)
class PreemptibleActivateRejected:
    idle_instance_id: IdleInstanceId
    evaluation: PreemptibleGoEvaluation | None
    blocking_reasons: tuple[ReasonRef, ...]
    detail: str
    send_status: Literal["definitely_unsent", "uncertain"]
    armed_written: bool
    slot: PreemptibleLeaseSlot | None = None


PreemptibleTransitionOperation = Literal["confirm", "stop", "release"]


@dataclass(frozen=True, slots=True)
class PreemptibleTransitionCommitted:
    operation: PreemptibleTransitionOperation
    slot: PreemptibleLeaseSlot


@dataclass(frozen=True, slots=True)
class PreemptibleTransitionRejected:
    operation: PreemptibleTransitionOperation
    idle_instance_id: IdleInstanceId
    reason: ReasonRef
    detail: str


ReserveOutcome = ReservedProvisional | WaitingForIdleExit | BusyLockYield | ReserveRejected
GateOutcome = SendGateCommitted | GateCasConflict | GateNotFound | BusyLockYield
ReleaseOfferOutcome = OfferReleased | OfferCasConflict | OfferNotFound | BusyLockYield
TransitionOutcome = TransitionApplied | RecordUnlinked | TransitionCasConflict | TransitionNotFound | BusyLockYield
PreemptiblePrepareOutcome = PreemptiblePrepareCommitted | PreemptiblePrepareRejected | BusyLockYield
PreemptibleActivateOutcome = PreemptibleActivated | PreemptibleActivateRejected | BusyLockYield
PreemptibleTransitionOutcome = PreemptibleTransitionCommitted | PreemptibleTransitionRejected | BusyLockYield


@dataclass(frozen=True, slots=True)
class _ScanResult:
    records: dict[AcquisitionId, LocalResponsibilityRecord]
    corrupt_files: tuple[str, ...]
    overflow: bool
    dir_stamp: DirectoryStamp | None = None
    entry_sigs: dict[str, _Sig] | None = None


@dataclass(frozen=True, slots=True)
class _PreemptibleGoEnv:
    idle_config_valid: bool
    idle_config_enabled: bool
    idle_config_revision: Revision | None
    live_config_digest: Digest | None
    agent_config: AgentConfig | None
    gpu_policy_valid: bool
    gpu_policy_revision: Revision | None
    gpu_policy_fingerprint: Digest | None
    visible_gpu_ids: tuple[int, ...] | None
    re_resolved_gpu_ids: tuple[int, ...] | None
    cpu_policy_valid: bool


def _validate_idle_job_config(
    raw: object,
) -> tuple[bool, bool, Revision | None, tuple[int, ...] | None, Digest | None]:
    if not isinstance(raw, Mapping):
        return (False, False, None, None, None)
    try:
        version = require_strict_int(raw.get("schema_version"), field_name="schema_version", min_value=1)
        if version != MACHINE_SCHEMA_VERSION:
            return (False, False, None, None, None)
        enabled = require_strict_bool(raw.get("enabled"), field_name="enabled")
        revision = Revision(require_strict_int(raw.get("revision"), field_name="revision", min_value=1))
        raw_gpu_ids = raw.get("gpu_ids")
        if type(raw_gpu_ids) is not list or not raw_gpu_ids:
            return (False, False, None, None, None)
        if len(raw_gpu_ids) == 1 and type(raw_gpu_ids[0]) is int and raw_gpu_ids[0] == -1:
            configured_gpu_ids: tuple[int, ...] = (-1,)
        else:
            configured_gpu_ids = canonical_gpu_ids(raw_gpu_ids, allow_empty=False)
        has_command = "command" in raw
        has_argv = "command_argv" in raw
        if not has_command and not has_argv:
            return (False, False, None, None, None)
        if has_command:
            require_strict_str(raw.get("command"), field_name="command", non_empty=True, max_bytes=4_096)
        if has_argv:
            raw_argv = raw.get("command_argv")
            if type(raw_argv) is not list or not raw_argv:
                return (False, False, None, None, None)
            for idx, arg in enumerate(raw_argv):
                require_strict_str(arg, field_name=f"command_argv[{idx}]", non_empty=(idx == 0), max_bytes=4_096)
        config_digest = Digest(canonical_json_digest(raw))
        return (True, enabled, revision, configured_gpu_ids, config_digest)
    except (StrictJsonError, RecordSizeError, ValidationError, TypeError, ValueError):
        return (False, False, None, None, None)


def _validate_exit_receipt(
    receipt: Mapping[str, object],
    *,
    lease: PreemptibleLease,
    runtime_id: RuntimeId,
    retry_receipt: PreemptibleRetryReceipt,
) -> tuple[bool, str]:
    if not isinstance(receipt, Mapping):
        return (False, "exit_receipt_not_mapping")
    kind = receipt.get("kind")
    if type(kind) is not str or kind not in ("exited", "unstarted_sealed", "unknown"):
        return (False, "exit_receipt_invalid_kind")
    has_identity = lease.process_identity is not None
    origin = lease.stop.origin_phase if lease.stop is not None else lease.phase
    witnessed_running = lease.phase == "RUNNING" or origin == "RUNNING" or lease.command_started_at is not None

    if kind == "exited" and not has_identity:
        return (False, "exit_receipt_exited_requires_process_identity")
    if kind == "unstarted_sealed" and witnessed_running:
        return (False, "exit_receipt_unstarted_forbidden_after_running")

    expected_keys = _EXIT_KEYS.get((kind, has_identity))
    if expected_keys is None or not inspect_mapping_keys(receipt, expected_keys).is_exact:
        return (False, "exit_receipt_invalid_keys")

    try:
        if (
            require_strict_int(receipt["schema_version"], field_name="schema_version", min_value=1)
            != MACHINE_SCHEMA_VERSION
        ):
            return (False, "exit_receipt_invalid_schema_version")
        if (
            require_strict_str(receipt["idle_instance_id"], field_name="idle_instance_id", non_empty=True)
            != lease.idle_instance_id.value
        ):
            return (False, "exit_receipt_idle_instance_mismatch")
        if require_strict_str(receipt["runtime_id"], field_name="runtime_id", non_empty=True) != runtime_id.value:
            return (False, "exit_receipt_runtime_mismatch")
        if not is_valid_utc_timestamp(
            require_strict_str(receipt["observed_at"], field_name="observed_at", non_empty=True, max_bytes=64)
        ):
            return (False, "exit_receipt_invalid_observed_at")

        pgid_absent = require_strict_bool(receipt["pgid_absent_verified"], field_name="pgid_absent_verified")
        if has_identity:
            assert lease.process_identity is not None
            if pgid_absent is not True:
                return (False, "exit_receipt_pgid_not_verified_absent")
            rec_pgid = require_strict_int(receipt["process_group_id"], field_name="process_group_id", min_value=1)
            rec_ticks = require_strict_int(
                receipt["process_group_start_ticks"], field_name="process_group_start_ticks", min_value=0
            )
            if (
                rec_pgid != lease.process_identity.process_group_id
                or rec_ticks != lease.process_identity.process_group_start_ticks
            ):
                return (False, "exit_receipt_process_identity_mismatch")

        exit_code: int | None = None
        if kind == "exited":
            exit_code = require_strict_int(receipt["exit_code"], field_name="exit_code")
            expected_outcome = "succeeded" if exit_code == 0 else "failed"
        elif kind == "unstarted_sealed":
            reason = require_strict_str(receipt["reason"], field_name="reason", non_empty=True, max_bytes=256)
            require_bounded_utf8(reason, "exit_receipt.reason", max_bytes=256, allow_empty=False, reject_control=True)
            if require_strict_bool(receipt["sender_sealed"], field_name="sender_sealed") is not True:
                return (False, "exit_receipt_sender_not_sealed")
            expected_outcome = "unstarted_sealed"
        else:
            reason = require_strict_str(receipt["reason"], field_name="reason", non_empty=True, max_bytes=256)
            require_bounded_utf8(reason, "exit_receipt.reason", max_bytes=256, allow_empty=False, reject_control=True)
            if not has_identity:
                if require_strict_bool(receipt["sender_sealed"], field_name="sender_sealed") is not True:
                    return (False, "exit_receipt_sender_not_sealed")
            expected_outcome = "unknown"

        receipt_digest = Digest(canonical_json_digest(receipt))
        if retry_receipt.terminal_receipt_digest != receipt_digest:
            return (False, "retry_receipt_digest_mismatch")
        if retry_receipt.outcome != expected_outcome:
            return (False, "retry_receipt_outcome_mismatch")
        if retry_receipt.exit_code != exit_code:
            return (False, "retry_receipt_exit_code_mismatch")
        return (True, "ok")
    except (StrictJsonError, RecordSizeError, ValidationError):
        return (False, "exit_receipt_invalid_field")


# ---------------------------------------------------------------------------
# CapacityLedger
# ---------------------------------------------------------------------------


class CapacityLedger:
    """Single writer of responsibilities, ``preemptible-lease.json``, and CPU policy under Rank 40."""

    MAX_RESPONSIBILITY_RECORDS: int = MAX_RESPONSIBILITY_RECORDS

    def __init__(
        self,
        paths: MachinePaths,
        *,
        runtime_id: RuntimeId | None = None,
        runtime_generation: int | None = None,
        max_records: int | None = None,
    ) -> None:
        if runtime_id is not None:
            _req_type(runtime_id, RuntimeId, "runtime_id")
        if runtime_generation is not None:
            _ri(runtime_generation, "runtime_generation", 1)
        self._max_records = _ri(
            self.MAX_RESPONSIBILITY_RECORDS if max_records is None else max_records,
            "max_records",
            1,
            MAX_RESPONSIBILITY_RECORDS,
        )
        self._paths = paths
        self._explicit_runtime_id = runtime_id
        self._runtime_id = runtime_id
        self._runtime_generation = runtime_generation
        self._bound_to_authoritative_identity = os.path.lexists(paths.identity_file) or os.path.lexists(
            paths.current_generation_file
        )
        self._lock_hierarchy = LockHierarchy()
        self._census_complete = self._capacity_uncertain = self._backpressure_active = False
        self._corrupt_files: tuple[str, ...] = ()
        self._records: dict[AcquisitionId, LocalResponsibilityRecord] = {}
        self._cached_dir_stamp: DirectoryStamp | None = None
        self._cached_entry_sigs: dict[str, _Sig] | None = None
        self._consumed_borrow_grants: set[str] = set()

    @property
    def paths(self) -> MachinePaths:
        return self._paths

    def _adm_key(self) -> LockKey:
        return LockKey("local", int(LocalAdmissionLockRank.LOCAL_ADMISSION), self._paths.local_admission_lock)

    def _cfg_key(self) -> LockKey:
        return LockKey("local", int(LocalConfigLockRank.CONFIG), self._paths.config_lock)

    def _read_and_validate_binding(self) -> tuple[RuntimeId, int] | None:
        if os.path.lexists(self._paths.identity_file) or os.path.lexists(self._paths.current_generation_file):
            self._bound_to_authoritative_identity = True
        ident_store = MachineIdentity(self._paths)
        ident = ident_store.load_readonly()
        if ident is not None:
            self._bound_to_authoritative_identity = True
        current_gen = ident_store.load_current_generation_readonly()
        bound_gen = 1 if self._runtime_generation is None else self._runtime_generation
        if ident is not None:
            if current_gen is None:
                raise ResponsibilityTransitionError(
                    "current_generation_missing",
                    "current-generation.json is missing for established identity.",
                    reason=_RC.CAPACITY_UNCERTAIN.to_reason_ref(),
                )
            if current_gen.runtime_id != ident.runtime_id:
                raise ResponsibilityTransitionError(
                    "runtime_id_mismatch",
                    "current-generation.json runtime_id does not match identity.json.",
                    reason=_RC.CAPACITY_UNCERTAIN.to_reason_ref(),
                )
            if self._runtime_id is not None and self._runtime_id != ident.runtime_id:
                raise ResponsibilityTransitionError(
                    "runtime_id_mismatch",
                    "identity.json runtime_id does not match bound runtime_id.",
                    reason=_RC.CAPACITY_UNCERTAIN.to_reason_ref(),
                )
            return (ident.runtime_id, bound_gen)
        if current_gen is not None:
            raise ResponsibilityTransitionError(
                "runtime_identity_missing",
                "identity.json is missing while current-generation.json exists.",
                reason=_RC.CAPACITY_UNCERTAIN.to_reason_ref(),
            )
        if self._bound_to_authoritative_identity:
            raise ResponsibilityTransitionError(
                "runtime_identity_missing",
                "Authoritative MachineIdentity disappeared.",
                reason=_RC.CAPACITY_UNCERTAIN.to_reason_ref(),
            )
        if self._explicit_runtime_id is None:
            return None
        return (self._explicit_runtime_id, bound_gen)

    def _resolve_runtime_binding(self) -> tuple[RuntimeId, int]:
        try:
            binding = self._read_and_validate_binding()
        except MachineIdentityError as exc:
            raise ResponsibilityTransitionError(
                exc.code,
                exc.message,
                reason=_RC.CAPACITY_UNCERTAIN.to_reason_ref(),
            ) from exc
        if binding is None:
            raise ResponsibilityTransitionError(
                "runtime_identity_missing",
                "MachineIdentity is missing.",
                reason=_RC.CAPACITY_UNCERTAIN.to_reason_ref(),
            )
        self._runtime_id, self._runtime_generation = binding
        return binding

    def _invalidate(self) -> None:
        self._census_complete = False
        self._capacity_uncertain = self._backpressure_active = True
        self._cached_dir_stamp = self._cached_entry_sigs = None

    def _refresh_sig(self, acq_id: AcquisitionId) -> None:
        if self._cached_entry_sigs is None:
            return
        leaf = f"{acq_id.value}.json"
        try:
            with open_directory_nofollow(self._paths.responsibilities_dir) as fd:
                ds, st = os.fstat(fd), os.lstat(leaf, dir_fd=fd)
            if not stat.S_ISREG(st.st_mode):
                self._cached_entry_sigs = self._cached_dir_stamp = None
                return
            self._cached_entry_sigs[leaf] = _entry_sig(st)
            self._cached_dir_stamp = DirectoryStamp(ds.st_dev, ds.st_ino, ds.st_ctime_ns)
        except OSError:
            self._cached_entry_sigs = self._cached_dir_stamp = None

    def _is_absent(self, path: Path) -> bool:
        try:
            with open_directory_nofollow(path.parent) as fd:
                os.lstat(path.name, dir_fd=fd)
                return False
        except (FileNotFoundError, NotADirectoryError):
            return True
        except (SymlinkRejectedError, InvalidFileTypeError, OSError):
            return False

    def _scan_dir(
        self, *, max_records: int | None = None, use_cache: bool = False, short_circuit_held: bool = False
    ) -> _ScanResult:
        cap = (
            self._max_records if max_records is None else _ri(max_records, "max_records", 1, MAX_RESPONSIBILITY_RECORDS)
        )
        recs: dict[AcquisitionId, LocalResponsibilityRecord] = {}
        sigs: dict[str, _Sig] = {}
        corrupt: list[str] = []
        overflow = False
        csigs = self._cached_entry_sigs if use_cache else None
        crecs = self._records if use_cache else None
        try:
            ctx = open_directory_nofollow(self._paths.responsibilities_dir)
            dir_fd = ctx.__enter__()
        except (FileNotFoundError, NotADirectoryError):
            return _ScanResult({}, (), False, None, {})
        except (SymlinkRejectedError, InvalidFileTypeError, OSError):
            return _ScanResult({}, ("responsibilities",), False, None, None)

        stamp: DirectoryStamp | None = None
        try:
            ds = os.fstat(dir_fd)
            stamp = DirectoryStamp(ds.st_dev, ds.st_ino, ds.st_ctime_ns)
            seen = 0
            with os.scandir(dir_fd) as entries:
                for ent in entries:
                    nm = ent.name
                    try:
                        is_reg = (not ent.is_symlink()) and ent.is_file(follow_symlinks=False)
                    except OSError:
                        is_reg = False
                    if not is_reg:
                        corrupt.append(nm)
                        if short_circuit_held or len(corrupt) > cap:
                            overflow = len(corrupt) > cap
                            break
                        continue
                    if _is_tmp_name(nm):
                        continue
                    acq = _acq_from_name(nm)
                    if acq is None or (seen := seen + 1) > cap:
                        corrupt.append(nm) if acq is None else None
                        if acq is not None or short_circuit_held or len(corrupt) > cap:
                            overflow = seen > cap or len(corrupt) > cap
                            break
                        continue
                    try:
                        sig = _entry_sig(ent.stat(follow_symlinks=False))
                    except OSError:
                        corrupt.append(nm)
                        if short_circuit_held:
                            break
                        continue
                    if csigs is not None and crecs is not None and csigs.get(nm) == sig and acq in crecs:
                        recs[acq], sigs[nm] = crecs[acq], sig
                        continue
                    try:
                        raw = read_json_limited_at(
                            dir_fd, nm, max_bytes=RESPONSIBILITY_RECORD_MAX_BYTES, record_type="responsibility"
                        )
                        rec = LocalResponsibilityRecord.from_dict(raw, expected_acquisition_id=acq)
                        recs[acq], sigs[nm] = rec, sig
                        if short_circuit_held and rec.state in CAPACITY_HELD_STATES:
                            break
                    except (*_READ_ERRS, ResponsibilityTransitionError):
                        corrupt.append(nm)
                        if short_circuit_held or len(corrupt) > cap:
                            overflow = len(corrupt) > cap
                            break
        except OSError:
            corrupt.append("responsibilities")
        finally:
            ctx.__exit__(None, None, None)
        return _ScanResult(recs, tuple(sorted(corrupt)), overflow, stamp, None if overflow else sigs)

    def _scan_check7_locked(self) -> tuple[bool, bool, int]:
        if self._capacity_uncertain:
            return (False, True, 0)
        sc = self._scan_dir(max_records=self._max_records, short_circuit_held=True)
        if sc.overflow or sc.corrupt_files:
            return (False, True, 0)
        held = int(any(r.state in CAPACITY_HELD_STATES for r in sc.records.values()))
        return (True, len(sc.records) >= self._max_records, held)

    def _revalidate(self) -> None:
        sc = self._scan_dir(max_records=self._max_records, use_cache=True)
        self._records, self._corrupt_files, self._cached_dir_stamp, self._cached_entry_sigs = (
            dict(sc.records),
            sc.corrupt_files,
            sc.dir_stamp,
            sc.entry_sigs,
        )
        self._capacity_uncertain = self._capacity_uncertain or sc.overflow or bool(sc.corrupt_files)
        self._backpressure_active = self._capacity_uncertain or len(self._records) >= self._max_records

    def _summary(
        self,
        recs: Mapping[AcquisitionId, LocalResponsibilityRecord],
        cc: bool,
        cf: tuple[str, ...],
        bp: bool,
        unc: bool,
    ) -> CensusSummary:
        hot = sum(1 for r in recs.values() if r.tier == "HOT")
        drain = sum(1 for r in recs.values() if r.tier == "DRAIN_SHARED")
        return CensusSummary(cc, len(recs), hot, drain, len(recs) - hot - drain, cf, bp, unc)

    def _sync_bp(self) -> None:
        self._backpressure_active = self._capacity_uncertain or len(self._records) >= self._max_records

    def _apply_scan(self, sc: _ScanResult) -> CensusSummary:
        self._records, self._corrupt_files, self._cached_dir_stamp, self._cached_entry_sigs = (
            dict(sc.records),
            sc.corrupt_files,
            sc.dir_stamp,
            sc.entry_sigs,
        )
        self._capacity_uncertain = sc.overflow or bool(sc.corrupt_files)
        self._backpressure_active = self._capacity_uncertain or len(self._records) >= self._max_records
        self._census_complete = True
        return self._summary(
            self._records, True, self._corrupt_files, self._backpressure_active, self._capacity_uncertain
        )

    def run_cold_start_census(self, *, blocking: bool = True) -> CensusSummary | BusyLockYield:
        with self._lock_hierarchy.exclusive(self._adm_key(), blocking=blocking, create=True) as acq:
            return (
                BusyLockYield("local_admission")
                if not acq.acquired
                else self._apply_scan(self._scan_dir(max_records=self._max_records))
            )

    def read_census(
        self,
        *,
        max_records: int = MAX_RESPONSIBILITY_RECORDS,
        blocking: bool = False,
        require_lock: bool = False,
    ) -> CensusSnapshot | BusyLockYield:
        cap = min(_ri(max_records, "max_records", 1), self._max_records)
        _rb(require_lock, "require_lock")
        with self._lock_hierarchy.shared(self._adm_key(), blocking=blocking, create=False) as acq:
            if not acq.acquired:
                if acq.reason == "contended":
                    return BusyLockYield("local_admission")
                if require_lock and acq.is_missing:
                    return BusyLockYield("local_admission_missing")
            sc = self._scan_dir(max_records=cap, use_cache=self._census_complete)
            unc = sc.overflow or bool(sc.corrupt_files)
            bp = unc or len(sc.records) >= cap
            return CensusSnapshot(
                self._summary(sc.records, self._census_complete, sc.corrupt_files, bp, unc),
                tuple(sorted(sc.records.values(), key=lambda r: r.acquisition_id.value)),
                _compute_occupancy(
                    sc.records, census_complete=self._census_complete, backpressure_active=bp, capacity_uncertain=unc
                ),
            )

    def census_summary(self) -> CensusSummary:
        return self._summary(
            self._records,
            self._census_complete,
            self._corrupt_files,
            self._backpressure_active,
            self._capacity_uncertain,
        )

    def observe_readonly(self) -> OccupancySnapshot:
        sc = self._scan_dir(max_records=self._max_records)
        unc = sc.overflow or bool(sc.corrupt_files)
        return _compute_occupancy(
            sc.records,
            census_complete=True,
            backpressure_active=unc or len(sc.records) >= self._max_records,
            capacity_uncertain=unc,
        )

    def snapshot_occupancy(self, *, blocking: bool = False) -> OccupancySnapshot | BusyLockYield:
        with self._lock_hierarchy.exclusive(self._adm_key(), blocking=blocking, create=True) as acq:
            if not acq.acquired:
                return BusyLockYield("local_admission")
            if self._census_complete:
                self._revalidate()
            return _compute_occupancy(
                self._records,
                census_complete=self._census_complete,
                backpressure_active=self._backpressure_active,
                capacity_uncertain=self._capacity_uncertain,
            )

    def list_responsibilities(
        self, *, tier: ResponsibilityTier | None = None, project_id: ProjectId | None = None, blocking: bool = False
    ) -> tuple[LocalResponsibilityRecord, ...] | BusyLockYield:
        if tier is not None and tier not in {"HOT", "DRAIN_SHARED", "CLEANUP"}:
            raise ValueError(f"Invalid tier: {tier!r}")
        if project_id is not None:
            _req_type(project_id, ProjectId, "project_id")
        with self._lock_hierarchy.exclusive(self._adm_key(), blocking=blocking, create=True) as acq:
            if not acq.acquired:
                return BusyLockYield("local_admission")
            if self._census_complete:
                self._revalidate()
                src = self._records.values()
            else:
                src = self._scan_dir(max_records=self._max_records).records.values()
            return tuple(
                sorted(
                    (
                        r
                        for r in src
                        if (tier is None or r.tier == tier)
                        and (project_id is None or r.identity.project_id == project_id)
                    ),
                    key=lambda x: x.acquisition_id.value,
                )
            )

    def get_responsibility(self, acquisition_id: AcquisitionId) -> LocalResponsibilityRecord | None:
        _req_type(acquisition_id, AcquisitionId, "acquisition_id")
        try:
            raw = read_json_limited(
                self._paths.responsibility_file(acquisition_id),
                max_bytes=RESPONSIBILITY_RECORD_MAX_BYTES,
                record_type="responsibility",
            )
        except (FileNotFoundError, NotADirectoryError):
            return None
        except _READ_ERRS as exc:
            raise ResponsibilityTransitionError(
                "responsibility_corrupt", f"Failed to read {acquisition_id.value}: {exc}"
            ) from exc
        return LocalResponsibilityRecord.from_dict(raw, expected_acquisition_id=acquisition_id)

    @staticmethod
    def _extract_binding_blockers(
        recs: Mapping[AcquisitionId, LocalResponsibilityRecord],
        project_id: ProjectId,
        uncertain: bool,
    ) -> tuple[ReasonRef, ...]:
        out = [_RC.CAPACITY_UNCERTAIN.to_reason_ref()] if uncertain else []
        for r in recs.values():
            if r.identity.project_id == project_id:
                out.append(
                    ReasonRef(
                        "machine", "responsibility_active" if r.capacity_held else "responsibility_pending_cleanup"
                    )
                )
                break
        return tuple(out)

    def binding_blockers(self, project_id: ProjectId, *, read_only: bool = True) -> tuple[ReasonRef, ...]:
        _req_type(project_id, ProjectId, "project_id")
        if read_only:
            sc = self._scan_dir(max_records=self._max_records)
            return self._extract_binding_blockers(sc.records, project_id, sc.overflow or bool(sc.corrupt_files))
        with self._lock_hierarchy.exclusive(self._adm_key(), blocking=False, create=True) as acq:
            if not acq.acquired:
                return (_RC.BUSY_LOCK_YIELD.to_reason_ref(),)
            return self.binding_blockers_locked(project_id)

    def binding_blockers_locked(self, project_id: ProjectId) -> tuple[ReasonRef, ...]:
        """Compute binding blockers under caller-held Rank 40 (``LOCAL_ADMISSION``)."""
        self._lock_hierarchy.assert_held(self._adm_key(), min_mode="exclusive")
        _req_type(project_id, ProjectId, "project_id")
        sc = self._scan_dir(max_records=self._max_records)
        unc = sc.overflow or bool(sc.corrupt_files) or self._capacity_uncertain
        return self._extract_binding_blockers(sc.records, project_id, unc)

    def capacity_digest_readonly(self, external_vram: ExternalVramSnapshot | None = None) -> Digest:
        if external_vram is not None:
            _req_type(external_vram, ExternalVramSnapshot, "external_vram")
        return _cap_digest(self._scan_dir(max_records=self._max_records).records, self._read_cpu_pol(), external_vram)

    def _read_rec_stat(self, acq_id: AcquisitionId) -> tuple[LocalResponsibilityRecord, int, int] | None:
        leaf = f"{acq_id.value}.json"
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)
        try:
            with open_directory_nofollow(self._paths.responsibilities_dir) as dfd:
                try:
                    fd = os.open(leaf, flags, dir_fd=dfd)
                except FileNotFoundError:
                    return None
                except OSError as exc:
                    raise ResponsibilityTransitionError(
                        "responsibility_corrupt", f"Failed to open {leaf}: {exc}"
                    ) from exc
                try:
                    st = os.fstat(fd)
                    if not stat.S_ISREG(st.st_mode):
                        raise ResponsibilityTransitionError("responsibility_corrupt", f"Not regular: {leaf}")
                finally:
                    os.close(fd)
                raw = read_json_limited_at(
                    dfd, leaf, max_bytes=RESPONSIBILITY_RECORD_MAX_BYTES, record_type="responsibility"
                )
        except (FileNotFoundError, NotADirectoryError):
            return None
        except ResponsibilityTransitionError:
            self._capacity_uncertain = self._backpressure_active = True
            raise
        except _READ_ERRS as exc:
            self._capacity_uncertain = self._backpressure_active = True
            raise ResponsibilityTransitionError("responsibility_corrupt", f"Failed to read {leaf}: {exc}") from exc
        try:
            return (LocalResponsibilityRecord.from_dict(raw, expected_acquisition_id=acq_id), st.st_dev, st.st_ino)
        except ResponsibilityTransitionError:
            self._capacity_uncertain = self._backpressure_active = True
            raise

    def _write_rec(self, acq_id: AcquisitionId, rec: LocalResponsibilityRecord) -> None:
        try:
            atomic_replace_json(
                self._paths.responsibility_file(acq_id),
                rec.to_dict(),
                max_bytes=RESPONSIBILITY_RECORD_MAX_BYTES,
                mode=0o644,
            )
            fsync_directory(self._paths.responsibilities_dir)
        except BaseException:
            self._invalidate()
            raise
        if self._census_complete:
            self._records[acq_id] = rec
            self._refresh_sig(acq_id)
            self._sync_bp()

    def _unlink_rec(self, acq_id: AcquisitionId, dev: int, ino: int) -> Literal["unlinked", "missing", "conflict"]:
        target = self._paths.responsibility_file(acq_id)
        try:
            ok = unlink_if_same_inode(target, dev, ino, sync_parent=True)
        except BaseException:
            self._invalidate()
            raise
        if not ok:
            self._invalidate()
            return "missing" if self._is_absent(target) else "conflict"
        if self._census_complete:
            self._records.pop(acq_id, None)
            if self._cached_entry_sigs is not None:
                self._cached_entry_sigs.pop(f"{acq_id.value}.json", None)
                self._cached_dir_stamp = None
            self._sync_bp()
        return "unlinked"

    def _read_opt(self, path: Path, max_bytes: int, rtype: str) -> object:
        try:
            return read_json_limited(path, max_bytes=max_bytes, record_type=rtype)
        except (FileNotFoundError, NotADirectoryError):
            return _UNSET
        except _READ_ERRS:
            return None

    def _read_cpu_pol(self) -> CpuLanePolicy | None:
        raw = self._read_opt(self._paths.cpu_policy_file, CPU_POLICY_MAX_BYTES, "cpu_lane_policy")
        if raw is _UNSET:
            return CpuLanePolicy(2, 1, Revision(1))
        try:
            return None if raw is None else CpuLanePolicy.from_dict(raw)
        except ResponsibilityTransitionError:
            return None

    def _read_slot(self) -> PreemptibleLeaseObservation:
        raw, unc = (
            self._read_opt(self._paths.preemptible_lease_file, PREEMPTIBLE_LEASE_MAX_BYTES, "preemptible_lease_slot"),
            _RC.CAPACITY_UNCERTAIN.to_reason_ref(),
        )
        if raw is _UNSET:
            return PreemptibleLeaseObservation(False, False, None, unc)
        if raw is None:
            return PreemptibleLeaseObservation(True, False, None, unc)
        try:
            return PreemptibleLeaseObservation(True, True, PreemptibleLeaseSlot.from_dict(raw), None)
        except (StrictJsonError, RecordSizeError, ValidationError, TypeError, ValueError):
            return PreemptibleLeaseObservation(True, False, None, unc)

    def _persist_slot(self, slot: PreemptibleLeaseSlot) -> None:
        ensure_directory(self._paths.root, mode=0o755)
        atomic_replace_json(
            self._paths.preemptible_lease_file, slot.to_dict(), max_bytes=PREEMPTIBLE_LEASE_MAX_BYTES, mode=0o644
        )

    def _read_and_resolve_go_env(
        self,
        cfg_store: MachineConfigStore,
        visible_gpu_ids: Sequence[int] | None,
    ) -> _PreemptibleGoEnv:
        idle_raw = self._read_opt(self._paths.idle_job_config_file, IDLE_CONFIG_MAX_BYTES, "idle_job_config")
        idle_valid, idle_enabled, idle_revision, configured_gpu_ids, live_config_digest = _validate_idle_job_config(
            idle_raw
        )

        try:
            agent_config: AgentConfig | None = cfg_store.load_readonly()
        except MachineConfigError:
            agent_config = None

        fresh_visible: tuple[int, ...] | None
        if visible_gpu_ids is None:
            fresh_visible = None
        else:
            try:
                fresh_visible = canonical_gpu_ids(visible_gpu_ids, allow_empty=True)
            except ValidationError:
                fresh_visible = None

        gpu_policy_raw = self._read_opt(self._paths.gpu_policy_file, GPU_POLICY_MAX_BYTES, "gpu_policy")
        gpu_policy_valid = False
        gpu_policy_revision: Revision | None = None
        gpu_policy_fingerprint: Digest | None = None
        draining_gpu_ids: tuple[int, ...] = ()
        usable_gpu_ids: tuple[int, ...] | None = None
        if gpu_policy_raw is _UNSET:
            gpu_policy_valid = True
            gpu_policy_revision = IMPLICIT_AUTO_GPU_POLICY_REVISION
            gpu_policy_fingerprint = IMPLICIT_AUTO_GPU_POLICY_FINGERPRINT
        elif isinstance(gpu_policy_raw, Mapping):
            try:
                policy_version = require_strict_int(
                    gpu_policy_raw.get("schema_version"),
                    field_name="schema_version",
                    min_value=1,
                )
                if policy_version == MACHINE_SCHEMA_VERSION:
                    gpu_policy_revision = Revision(
                        require_strict_int(gpu_policy_raw.get("revision"), field_name="revision", min_value=1)
                    )
                    if "draining_gpu_ids" in gpu_policy_raw:
                        draining_gpu_ids = canonical_gpu_ids(gpu_policy_raw["draining_gpu_ids"], allow_empty=True)  # type: ignore[arg-type]
                    if "usable_gpu_ids" in gpu_policy_raw:
                        usable_gpu_ids = canonical_gpu_ids(gpu_policy_raw["usable_gpu_ids"], allow_empty=True)  # type: ignore[arg-type]
                    gpu_policy_fingerprint = Digest(canonical_json_digest(gpu_policy_raw))
                    gpu_policy_valid = True
            except (StrictJsonError, ValidationError, TypeError, ValueError):
                gpu_policy_valid = False
                gpu_policy_revision = None
                gpu_policy_fingerprint = None

        re_resolved_gpu_ids: tuple[int, ...] | None = None
        if idle_valid and configured_gpu_ids is not None and gpu_policy_valid and fresh_visible is not None:
            effective_visible = (
                fresh_visible
                if usable_gpu_ids is None
                else tuple(gpu_id for gpu_id in fresh_visible if gpu_id in set(usable_gpu_ids))
            )
            try:
                re_resolved_gpu_ids = resolve_preemptible_gpu_ids(
                    configured_gpu_ids,
                    visible_gpu_ids=effective_visible,
                    draining_gpu_ids=draining_gpu_ids,
                )
            except ValidationError:
                re_resolved_gpu_ids = None

        return _PreemptibleGoEnv(
            idle_config_valid=idle_valid,
            idle_config_enabled=idle_enabled,
            idle_config_revision=idle_revision,
            live_config_digest=live_config_digest,
            agent_config=agent_config,
            gpu_policy_valid=gpu_policy_valid,
            gpu_policy_revision=gpu_policy_revision,
            gpu_policy_fingerprint=gpu_policy_fingerprint,
            visible_gpu_ids=fresh_visible,
            re_resolved_gpu_ids=re_resolved_gpu_ids,
            cpu_policy_valid=self._read_cpu_pol() is not None,
        )

    def _owner_alive(self, o: LeaseOwnerIdentity) -> bool:
        try:
            if os_env.read_host_machine_id() != o.host_id or os_env.read_pid_namespace_inode() != o.pid_ns:
                return False
            return (
                os_env.observe_exact_process(
                    o.pid,
                    o.start_ticks,
                    expected_boot_id=o.boot_id.value,
                    expected_pid_ns_inode=o.pid_ns,
                    expected_host_id=o.host_id,
                ).state
                == "alive"
            )
        except (OsProbeError, OSError, ValueError):
            return False

    def _check_borrow(
        self, req: ProvisionalReserveRequest, grant: BorrowGrant | None, cpu_pol: CpuLanePolicy | None
    ) -> ReserveRejected | None:
        if req.admitted_as_borrow and grant is None:
            return ReserveRejected(
                _RC.BORROW_GRANT_INVALID.to_reason_ref(), "Borrow reservation requires a BorrowGrant."
            )
        if grant is None:
            return None
        if grant.grant_id in self._consumed_borrow_grants:
            return ReserveRejected(
                _RC.BORROW_GRANT_CONSUMED.to_reason_ref(), f"BorrowGrant {grant.grant_id!r} consumed."
            )
        match = (
            grant.project_id,
            grant.task_id,
            grant.lane,
            grant.gpu_ids,
            grant.cpu_slots,
            grant.registry_revision,
        ) == (req.project_id, req.task_id, req.lane, req.gpu_ids, req.cpu_slots, req.expected_registry_revision)
        if (
            not match
            or not (time.monotonic() < grant.expires_mono)
            or grant.capacity_digest != _cap_digest(self._records, cpu_pol, req.external_vram)
        ):
            return ReserveRejected(_RC.BORROW_GRANT_INVALID.to_reason_ref(), "BorrowGrant invalid, expired, or stale.")
        return None

    def _check_lane(self, req: ProvisionalReserveRequest, cpu_pol: CpuLanePolicy | None) -> ReserveRejected | None:
        hg: set[int] = set()
        hc = pg = 0
        for ex in self._records.values():
            if ex.capacity_held and ex.resources.lane == "gpu" and ex.resources.gpu_ids is not None:
                hg.update(ex.resources.gpu_ids)
                if (ex.identity.project_id, ex.identity.group_name) == (req.project_id, req.group_name):
                    pg += len(ex.resources.gpu_ids)
            elif ex.capacity_held and ex.resources.lane == "cpu" and ex.resources.cpu_slots is not None:
                hc += ex.resources.cpu_slots
        if req.lane == "gpu":
            assert req.gpu_ids is not None
            if req.gpu_context is not None:
                try:
                    policy_record = GpuPolicyStore(self._paths).load_readonly()
                    validate_gpu_reservation(policy_record, req.gpu_ids, req.gpu_context)
                except GpuPolicyError as exc:
                    return ReserveRejected(ReasonRef("machine", exc.code), exc.message)
            if ov := sorted(set(req.gpu_ids) & hg):
                return ReserveRejected(ReasonRef("machine", "gpu_occupied"), f"GPUs held: {ov}.")
            if req.gpu_limit_gpus is not None and pg + len(req.gpu_ids) > req.gpu_limit_gpus:
                return ReserveRejected(ReasonRef("machine", "gpu_limit_exceeded"), "Group GPU limit exceeded.")
        else:
            assert req.cpu_slots is not None and cpu_pol is not None
            if hc + req.cpu_slots > cpu_pol.capacity:
                return ReserveRejected(ReasonRef("machine", "cpu_capacity_exceeded"), "CPU capacity exceeded.")
        return None

    def reserve_provisional(
        self,
        req: ProvisionalReserveRequest,
        *,
        capabilities: PrincipalCapabilities,
        borrow_grant: BorrowGrant | None = None,
        blocking: bool = False,
    ) -> ReserveOutcome:
        """Reserve provisional GPU/CPU capacity in ``RESERVED_UNSENT`` under Rank 40."""
        _req_cap(capabilities, PrincipalCapabilities.MUTATE_CAPACITY, "reserve_provisional")
        _req_type(req, ProvisionalReserveRequest, "req")
        if borrow_grant is not None:
            _req_type(borrow_grant, BorrowGrant, "borrow_grant")
        gid = None if borrow_grant is None else borrow_grant.grant_id
        inv = lambda: self._consumed_borrow_grants.add(gid) if gid is not None else None  # noqa: E731
        with self._lock_hierarchy.exclusive(self._adm_key(), blocking=blocking, create=True) as acq:
            if not acq.acquired:
                return BusyLockYield("local_admission")
            if not self._census_complete:
                return ReserveRejected(_RC.CENSUS_INCOMPLETE.to_reason_ref(), "Cold-start census incomplete.")
            self._revalidate()
            if self._capacity_uncertain:
                return ReserveRejected(_RC.CAPACITY_UNCERTAIN.to_reason_ref(), "Capacity ledger uncertain.")
            if len(self._records) >= self._max_records:
                self._backpressure_active = True
                return ReserveRejected(_RC.BACKPRESSURE_CAP_EXCEEDED.to_reason_ref(), "Backpressure cap reached.")
            cpu_pol = self._read_cpu_pol()
            if req.lane == "cpu" and cpu_pol is None:
                return ReserveRejected(_RC.CAPACITY_UNCERTAIN.to_reason_ref(), "cpu-policy.json corrupt.")
            if err := self._check_borrow(req, borrow_grant, cpu_pol) or self._check_lane(req, cpu_pol):
                return err

            slot, slot_err, slot_detail = self._load_bound_slot_locked()
            if slot is None or slot_err is not None:
                inv()
                return ReserveRejected(_RC.CAPACITY_UNCERTAIN.to_reason_ref(), slot_detail)
            rid = slot.runtime_id
            now_iso = _utc_now()
            next_d, next_r = slot.demand_revision.next(), slot.record_rev.next()
            if slot.lease is not None:
                ls = slot.lease
                sr = (
                    ls.stop
                    if ls.phase == "STOPPING"
                    else PreemptibleStopRecord(
                        "machine:training_demand", "capacity_ledger", now_iso, None, ls.owner_identity.boot_id, ls.phase
                    )
                )
                inv()
                try:
                    self._persist_slot(
                        replace(
                            slot,
                            record_rev=next_r,
                            demand_revision=next_d,
                            lease=replace(ls, phase="STOPPING", stop=sr, updated_at=now_iso),
                        )
                    )
                except (StorageError, OSError):
                    return WaitingForIdleExit(
                        ls.idle_instance_id,
                        ls.phase,
                        slot.demand_revision,
                        False,
                        _RC.WAITING_FOR_IDLE_EXIT.to_reason_ref(),
                    )
                return WaitingForIdleExit(
                    ls.idle_instance_id, "STOPPING", next_d, True, _RC.WAITING_FOR_IDLE_EXIT.to_reason_ref()
                )
            try:
                self._persist_slot(replace(slot, record_rev=next_r, demand_revision=next_d))
            except (StorageError, OSError) as exc:
                inv()
                return ReserveRejected(_RC.CAPACITY_UNCERTAIN.to_reason_ref(), f"demand_bump_failed:{exc}")

            acq_id = AcquisitionId(secrets.token_hex(16)) if req.acquisition_id is None else req.acquisition_id
            ident = ResponsibilityIdentity(
                rid,
                req.project_id,
                _norm_root(req.shared_root),
                req.machine_name,
                req.binding_generation,
                req.task_id,
                req.group_name,
                None,
                None,
                None,
            )
            res = ResponsibilityResources(
                req.lane,
                req.gpu_ids,
                req.cpu_slots,
                req.admission_role,
                req.admitted_as_borrow,
                gid,
                req.gpu_limit_gpus,
                req.group_worker_set_epoch,
                req.worker_state_epoch,
            )
            rec = LocalResponsibilityRecord(
                2,
                acq_id,
                1,
                LocalResponsibilityState.RESERVED_UNSENT,
                True,
                ident,
                res,
                ResponsibilitySendGate(),
                ResponsibilityExecution(),
                ResponsibilitySettlement(),
                None,
                now_iso,
                now_iso,
            )
            try:
                ensure_directory(self._paths.responsibilities_dir, mode=0o755)
                try:
                    create_if_absent_json(
                        self._paths.responsibility_file(acq_id),
                        rec.to_dict(),
                        max_bytes=RESPONSIBILITY_RECORD_MAX_BYTES,
                        mode=0o644,
                    )
                except AlreadyExistsError:
                    return ReserveRejected(_RC.CAS_CONFLICT.to_reason_ref(), f"Record {acq_id.value!r} exists.")
                fsync_directory(self._paths.responsibilities_dir)
            except BaseException:
                self._invalidate()
                raise
            inv()
            self._records[acq_id] = rec
            self._refresh_sig(acq_id)
            self._sync_bp()
            return ReservedProvisional(rec)

    def commit_send_gate(
        self,
        acquisition_id: AcquisitionId,
        expected_rev: ExpectedRevision,
        *,
        capabilities: PrincipalCapabilities,
        tx_id: TxId,
        epoch: Epoch,
        request_id: RequestId,
        blocking: bool = False,
    ) -> GateOutcome:
        _req_cap(capabilities, PrincipalCapabilities.MUTATE_CAPACITY, "commit_send_gate")
        for v, t, n in (
            (acquisition_id, AcquisitionId, "acquisition_id"),
            (expected_rev, ExpectedRevision, "expected_rev"),
            (tx_id, TxId, "tx_id"),
            (epoch, Epoch, "epoch"),
            (request_id, RequestId, "request_id"),
        ):
            _req_type(v, t, n)
        with self._lock_hierarchy.exclusive(self._adm_key(), blocking=blocking, create=True) as acq:
            if not acq.acquired:
                return BusyLockYield("local_admission")
            loaded = self._read_rec_stat(acquisition_id)
            if loaded is None:
                return GateNotFound(acquisition_id)
            cur, _, _ = loaded
            exp = expected_rev.value.value
            if cur.rev != exp or cur.state is not LocalResponsibilityState.RESERVED_UNSENT:
                return GateCasConflict(acquisition_id, exp, cur.rev, cur.state, _RC.CAS_CONFLICT.to_reason_ref())
            now_iso = _utc_now()
            upd = replace(
                cur,
                rev=cur.rev + 1,
                state=LocalResponsibilityState.MAY_HAVE_SENT,
                capacity_held=True,
                send_gate=ResponsibilitySendGate(tx_id, epoch, request_id, now_iso),
                updated_at=now_iso,
            )
            self._write_rec(acquisition_id, upd)
            return SendGateCommitted(upd)

    def release_unprepared_offer(
        self,
        acquisition_id: AcquisitionId,
        expected_rev: ExpectedRevision,
        *,
        capabilities: PrincipalCapabilities,
        expected: ReservationMatch,
        blocking: bool = False,
    ) -> ReleaseOfferOutcome:
        _req_cap(capabilities, PrincipalCapabilities.MUTATE_CAPACITY, "release_unprepared_offer")
        for v, t, n in (
            (acquisition_id, AcquisitionId, "acquisition_id"),
            (expected_rev, ExpectedRevision, "expected_rev"),
            (expected, ReservationMatch, "expected"),
        ):
            _req_type(v, t, n)
        with self._lock_hierarchy.exclusive(self._adm_key(), blocking=blocking, create=True) as acq:
            if not acq.acquired:
                return BusyLockYield("local_admission")
            loaded = self._read_rec_stat(acquisition_id)
            if loaded is None:
                return OfferNotFound(acquisition_id)
            cur, dev, ino = loaded
            exp = expected_rev.value.value
            if cur.rev != exp or cur.state is not LocalResponsibilityState.RESERVED_UNSENT or not expected.matches(cur):
                return OfferCasConflict(acquisition_id, exp, cur.rev, cur.state, _RC.CAS_CONFLICT.to_reason_ref())
            st = self._unlink_rec(acquisition_id, dev, ino)
            return (
                OfferNotFound(acquisition_id)
                if st == "missing"
                else (
                    OfferCasConflict(acquisition_id, exp, cur.rev, cur.state, _RC.CAPACITY_UNCERTAIN.to_reason_ref())
                    if st == "conflict"
                    else OfferReleased(acquisition_id, cur.rev)
                )
            )

    def apply_transition(
        self,
        acquisition_id: AcquisitionId,
        expected_rev: ExpectedRevision,
        transition: ResponsibilityTransition,
        *,
        capabilities: PrincipalCapabilities,
        blocking: bool = False,
    ) -> TransitionOutcome:
        _req_type(acquisition_id, AcquisitionId, "acquisition_id")
        _req_type(expected_rev, ExpectedRevision, "expected_rev")
        if type(capabilities) is not PrincipalCapabilities:
            raise ResponsibilityTransitionError(
                "invalid_capabilities",
                f"capabilities must be PrincipalCapabilities, got {type(capabilities).__name__}.",
            )
        with self._lock_hierarchy.exclusive(self._adm_key(), blocking=blocking, create=True) as acq:
            if not acq.acquired:
                return BusyLockYield("local_admission")
            loaded = self._read_rec_stat(acquisition_id)
            if loaded is None:
                return TransitionNotFound(acquisition_id)
            cur, dev, ino = loaded
            exp = expected_rev.value.value
            if cur.rev != exp:
                return TransitionCasConflict(acquisition_id, exp, cur.rev, _RC.CAS_CONFLICT.to_reason_ref())
            nxt = validate_and_apply_transition(cur, transition, capabilities=capabilities, updated_at=_utc_now())
            if nxt is None:
                st = self._unlink_rec(acquisition_id, dev, ino)
                return (
                    TransitionNotFound(acquisition_id)
                    if st == "missing"
                    else (
                        TransitionCasConflict(acquisition_id, exp, cur.rev, _RC.CAPACITY_UNCERTAIN.to_reason_ref())
                        if st == "conflict"
                        else RecordUnlinked(acquisition_id, cur.rev)
                    )
                )
            self._write_rec(acquisition_id, nxt)
            return TransitionApplied(nxt)

    def load_cpu_lane_policy(self) -> CpuLanePolicy:
        try:
            raw = read_json_limited(
                self._paths.cpu_policy_file, max_bytes=CPU_POLICY_MAX_BYTES, record_type="cpu_lane_policy"
            )
        except (FileNotFoundError, NotADirectoryError):
            return CpuLanePolicy(2, 1, Revision(1))
        except _READ_ERRS as exc:
            raise ResponsibilityTransitionError("cpu_policy_corrupt", f"Failed to read cpu-policy: {exc}") from exc
        return CpuLanePolicy.from_dict(raw)

    def set_cpu_lane_capacity(self, capacity: int, *, blocking: bool = True) -> CpuLanePolicy | BusyLockYield:
        checked = _ri(capacity, "capacity", 0)
        with self._lock_hierarchy.exclusive(self._adm_key(), blocking=blocking, create=True) as acq:
            if not acq.acquired:
                return BusyLockYield("local_admission")
            sc = self._scan_dir(max_records=self._max_records)
            if sc.overflow or sc.corrupt_files:
                raise ResponsibilityTransitionError(
                    "capacity_uncertain",
                    "Cannot update CPU lane capacity while responsibility records are corrupt or overflowed.",
                )
            held_cpus = sum(
                r.resources.cpu_slots
                for r in sc.records.values()
                if r.capacity_held and r.resources.lane == "cpu" and r.resources.cpu_slots is not None
            )
            if checked < held_cpus:
                raise ResponsibilityTransitionError(
                    "cpu_capacity_below_held",
                    f"Cannot reduce CPU lane capacity to {checked}: {held_cpus} CPU slots are currently held.",
                )
            cur = self._read_cpu_pol()
            pol = CpuLanePolicy(2, checked, Revision(1) if cur is None else cur.revision.next())
            ensure_directory(self._paths.root, mode=0o755)
            atomic_replace_json(self._paths.cpu_policy_file, pol.to_dict(), max_bytes=CPU_POLICY_MAX_BYTES, mode=0o644)
            fsync_directory(self._paths.root)
            return pol

    def set_gpu_policy(
        self,
        gpu_ids: Sequence[int] | None,
        *,
        mode: GpuPolicyMode | None = None,
        expected_revision: ExpectedRevision | None = None,
        now_iso: str | None = None,
        blocking: bool = True,
    ) -> tuple[GpuPolicyRecord, GpuPolicyRecord] | BusyLockYield:
        """Persist ``gpu-policy.json`` under Rank 40 ``local_admission.lock`` with optional CAS."""
        resolved_mode: GpuPolicyMode = mode if mode is not None else ("auto" if gpu_ids is None else "explicit")
        with self._lock_hierarchy.exclusive(self._adm_key(), blocking=blocking, create=True) as acq:
            if not acq.acquired:
                return BusyLockYield("local_admission")
            previous = GpuPolicyStore(self._paths).load_readonly()
            updated = build_gpu_policy_record(
                previous=previous,
                mode=resolved_mode,
                configured_gpu_ids=None if gpu_ids is None else tuple(gpu_ids),
                expected_revision=expected_revision,
                now_iso=now_iso,
            )
            ensure_directory(self._paths.root, mode=0o755)
            atomic_replace_json(
                self._paths.gpu_policy_file, updated.to_dict(), max_bytes=GPU_POLICY_MAX_BYTES, mode=0o644
            )
            fsync_directory(self._paths.root)
            return previous, updated

    # ------------------------------------------------------------------
    # PreemptibleLease protocol (7 methods)
    # ------------------------------------------------------------------

    def _load_bound_slot_locked(
        self,
        *,
        require_idle_instance_id: IdleInstanceId | None = None,
        expected_record_rev: ExpectedRevision | None = None,
    ) -> tuple[PreemptibleLeaseSlot | None, ReasonRef | None, str]:
        legacy_markers = detect_legacy_idle_markers(self._paths)
        if legacy_markers:
            return (None, _RC.CAPACITY_UNCERTAIN.to_reason_ref(), "legacy_idle_layout_detected")
        try:
            bound_rid, bound_gen = self._resolve_runtime_binding()
        except ResponsibilityTransitionError as exc:
            return (None, _RC.CAPACITY_UNCERTAIN.to_reason_ref(), exc.code)
        obs = self._read_slot()
        if not obs.present:
            return (None, _RC.CAPACITY_UNCERTAIN.to_reason_ref(), "preemptible_lease_uninitialized")
        if not obs.valid or obs.slot is None:
            return (None, _RC.CAPACITY_UNCERTAIN.to_reason_ref(), "preemptible_lease_corrupt")
        if obs.slot.runtime_id != bound_rid:
            return (None, _RC.IDLE_GO_OWNER_MISMATCH.to_reason_ref(), "runtime_id_mismatch")
        if obs.slot.runtime_generation != bound_gen:
            return (None, _RC.IDLE_GO_OWNER_MISMATCH.to_reason_ref(), "runtime_generation_mismatch")
        if require_idle_instance_id is not None and (
            obs.slot.lease is None or obs.slot.lease.idle_instance_id != require_idle_instance_id
        ):
            return (None, _RC.IDLE_GO_OWNER_MISMATCH.to_reason_ref(), "lease_missing_or_instance_mismatch")
        if expected_record_rev is not None and obs.slot.record_rev != expected_record_rev.value:
            return (None, _RC.CAS_CONFLICT.to_reason_ref(), "record_rev_mismatch")
        return (obs.slot, None, "ok")

    def _prepare_preemptible_lease_slot_init(
        self,
        *,
        runtime_generation: int | None,
        capabilities: PrincipalCapabilities,
    ) -> tuple[RuntimeId, int]:
        _req_cap(capabilities, PrincipalCapabilities.MUTATE_CAPACITY, "initialize_preemptible_lease_slot")
        if runtime_generation is not None:
            _ri(runtime_generation, "runtime_generation", 1)
        legacy_markers = detect_legacy_idle_markers(self._paths)
        if legacy_markers:
            raise ResponsibilityTransitionError(
                "legacy_idle_layout_detected",
                f"Legacy idle-job layout detected: {', '.join(legacy_markers)}",
                reason=_RC.CAPACITY_UNCERTAIN.to_reason_ref(),
                details={"markers": legacy_markers},
            )
        bound_rid, bound_gen = self._resolve_runtime_binding()
        if runtime_generation is not None and runtime_generation != bound_gen:
            raise ResponsibilityTransitionError(
                "runtime_generation_mismatch",
                f"Requested runtime_generation={runtime_generation} does not match bound generation={bound_gen}.",
                reason=_RC.CAPACITY_UNCERTAIN.to_reason_ref(),
            )
        try:
            lifecycle = AgentLifecycleStore(self._paths).read_lifecycle_readonly()
        except LifecycleStateCorruptError as exc:
            raise ResponsibilityTransitionError(
                exc.code,
                exc.message,
                reason=_RC.CAPACITY_UNCERTAIN.to_reason_ref(),
            ) from exc
        if lifecycle is None:
            raise ResponsibilityTransitionError(
                "preemptible_lease_before_lifecycle",
                "Cannot initialize preemptible-lease.json before agent/lifecycle.json exists.",
                reason=_RC.CAPACITY_UNCERTAIN.to_reason_ref(),
            )
        if lifecycle.runtime_id != bound_rid:
            raise ResponsibilityTransitionError(
                "runtime_id_mismatch",
                "agent/lifecycle.json runtime_id does not match bound runtime_id.",
                reason=_RC.CAPACITY_UNCERTAIN.to_reason_ref(),
            )
        return bound_rid, bound_gen

    def _initialize_preemptible_lease_slot_body(
        self,
        *,
        bound_rid: RuntimeId,
        bound_gen: int,
    ) -> PreemptibleLeaseSlot:
        legacy_locked = detect_legacy_idle_markers(self._paths)
        if legacy_locked:
            raise ResponsibilityTransitionError(
                "legacy_idle_layout_detected",
                f"Legacy idle-job layout detected: {', '.join(legacy_locked)}",
                reason=_RC.CAPACITY_UNCERTAIN.to_reason_ref(),
                details={"markers": legacy_locked},
            )
        ident_store = MachineIdentity(self._paths)
        obs = self._read_slot()
        if obs.present:
            if not obs.valid or obs.slot is None:
                raise ResponsibilityTransitionError(
                    "preemptible_lease_corrupt",
                    "preemptible-lease.json is corrupt.",
                    reason=_RC.CAPACITY_UNCERTAIN.to_reason_ref(),
                )
            if obs.slot.runtime_id != bound_rid or obs.slot.runtime_generation != bound_gen:
                raise ResponsibilityTransitionError(
                    "preemptible_lease_runtime_mismatch",
                    "preemptible-lease.json runtime_id or runtime_generation mismatch.",
                    reason=_RC.CAPACITY_UNCERTAIN.to_reason_ref(),
                )
            try:
                marker = ident_store.read_preemptible_lease_bootstrap_readonly()
            except MachineIdentityError as exc:
                raise ResponsibilityTransitionError(
                    "preemptible_lease_bootstrap_corrupt",
                    exc.message,
                    reason=_RC.CAPACITY_UNCERTAIN.to_reason_ref(),
                ) from exc
            if marker is not None:
                marker_rid, marker_gen, marker_dev, marker_ino = marker
                if marker_rid != bound_rid or marker_gen != bound_gen:
                    raise ResponsibilityTransitionError(
                        "preemptible_lease_bootstrap_mismatch",
                        "Preemptible-lease bootstrap marker does not match bound runtime/generation.",
                        reason=_RC.CAPACITY_UNCERTAIN.to_reason_ref(),
                    )
                try:
                    ensure_file_and_parent_durable(
                        self._paths.preemptible_lease_file,
                        max_bytes=PREEMPTIBLE_LEASE_MAX_BYTES,
                    )
                except CellDurabilityError as exc:
                    raise ResponsibilityTransitionError(
                        "preemptible_lease_durability_unverified",
                        f"Failed to verify preemptible-lease.json durability before consuming bootstrap marker: {exc}",
                        reason=_RC.CAPACITY_UNCERTAIN.to_reason_ref(),
                    ) from exc
                unlinked = unlink_if_same_inode(
                    preemptible_lease_bootstrap_marker_path(self._paths),
                    marker_dev,
                    marker_ino,
                    sync_parent=True,
                )
                if not unlinked:
                    raise ResponsibilityTransitionError(
                        "preemptible_lease_bootstrap_unlink_conflict",
                        "Failed to consume preemptible-lease bootstrap marker after slot creation.",
                        reason=_RC.CAPACITY_UNCERTAIN.to_reason_ref(),
                    )
            return obs.slot

        try:
            marker = ident_store.read_preemptible_lease_bootstrap_readonly()
        except MachineIdentityError as exc:
            raise ResponsibilityTransitionError(
                "preemptible_lease_slot_lost",
                f"preemptible-lease.json is absent and bootstrap marker is invalid: {exc.message}",
                reason=_RC.CAPACITY_UNCERTAIN.to_reason_ref(),
            ) from exc
        if marker is None or marker[0] != bound_rid or marker[1] != bound_gen:
            raise ResponsibilityTransitionError(
                "preemptible_lease_slot_lost",
                "preemptible-lease.json is absent without matching first-install bootstrap marker.",
                reason=_RC.CAPACITY_UNCERTAIN.to_reason_ref(),
            )
        _marker_rid, _marker_gen, marker_dev, marker_ino = marker
        slot = PreemptibleLeaseSlot(2, bound_rid, bound_gen, Revision(1), Revision(0), None, None)
        ensure_directory(self._paths.root, mode=0o755)
        create_if_absent_json(
            self._paths.preemptible_lease_file, slot.to_dict(), max_bytes=PREEMPTIBLE_LEASE_MAX_BYTES, mode=0o644
        )
        unlinked = unlink_if_same_inode(
            preemptible_lease_bootstrap_marker_path(self._paths),
            marker_dev,
            marker_ino,
            sync_parent=True,
        )
        if not unlinked:
            raise ResponsibilityTransitionError(
                "preemptible_lease_bootstrap_unlink_conflict",
                "Failed to consume preemptible-lease bootstrap marker after slot creation.",
                reason=_RC.CAPACITY_UNCERTAIN.to_reason_ref(),
            )
        return slot

    def initialize_preemptible_lease_slot(
        self,
        *,
        runtime_generation: int | None = None,
        capabilities: PrincipalCapabilities,
        blocking: bool = True,
    ) -> PreemptibleLeaseSlot | BusyLockYield:
        bound_rid, bound_gen = self._prepare_preemptible_lease_slot_init(
            runtime_generation=runtime_generation,
            capabilities=capabilities,
        )
        with self._lock_hierarchy.exclusive(self._adm_key(), blocking=blocking, create=True) as acq:
            if not acq.acquired:
                return BusyLockYield("local_admission")
            return self._initialize_preemptible_lease_slot_body(bound_rid=bound_rid, bound_gen=bound_gen)

    def initialize_preemptible_lease_slot_locked(
        self,
        *,
        runtime_generation: int | None = None,
        capabilities: PrincipalCapabilities,
    ) -> PreemptibleLeaseSlot:
        """Initialize ``preemptible-lease.json`` under caller-held Rank 40 (``LOCAL_ADMISSION``)."""
        self._lock_hierarchy.assert_held(self._adm_key(), min_mode="exclusive")
        bound_rid, bound_gen = self._prepare_preemptible_lease_slot_init(
            runtime_generation=runtime_generation,
            capabilities=capabilities,
        )
        return self._initialize_preemptible_lease_slot_body(bound_rid=bound_rid, bound_gen=bound_gen)

    def observe_preemptible_lease_readonly(self) -> PreemptibleLeaseObservation:
        obs = self._read_slot()
        if not obs.present or not obs.valid or obs.slot is None:
            return obs
        if detect_legacy_idle_markers(self._paths):
            return replace(obs, matches_bound_generation=False)
        try:
            binding = self._read_and_validate_binding()
        except (MachineIdentityError, ResponsibilityTransitionError):
            return replace(obs, matches_bound_generation=False)
        if binding is None:
            return obs
        expected_rid, expected_gen = binding
        return replace(
            obs,
            matches_bound_generation=(
                obs.slot.runtime_id == expected_rid and obs.slot.runtime_generation == expected_gen
            ),
        )

    def begin_preemptible_lease(
        self,
        req: PreemptiblePrepareRequest,
        *,
        capabilities: PrincipalCapabilities,
        handoff_check: Callable[[], HandoffFenceSnapshot | None],
        visible_gpu_ids: Sequence[int] | None = None,
        blocking: bool = False,
    ) -> PreemptiblePrepareOutcome:
        _req_cap(capabilities, PrincipalCapabilities.MUTATE_CAPACITY, "begin_preemptible_lease")
        _req_type(req, PreemptiblePrepareRequest, "req")
        cfg_store = MachineConfigStore(self._paths)

        def reject(code: MachineReasonCode, detail: str) -> PreemptiblePrepareRejected:
            return PreemptiblePrepareRejected(code.to_reason_ref(), detail)

        with self._lock_hierarchy.exclusive(self._cfg_key(), blocking=blocking, create=True) as c_acq:
            if not c_acq.acquired:
                return BusyLockYield("config")
            with self._lock_hierarchy.exclusive(self._adm_key(), blocking=blocking, create=True) as a_acq:
                if not a_acq.acquired:
                    return BusyLockYield("local_admission")
                if not self._census_complete:
                    return reject(_RC.CENSUS_INCOMPLETE, "Cold-start census incomplete.")
                slot, slot_err, slot_detail = self._load_bound_slot_locked()
                if slot is None or slot_err is not None:
                    return PreemptiblePrepareRejected(slot_err or _RC.CAPACITY_UNCERTAIN.to_reason_ref(), slot_detail)
                if slot.runtime_generation != req.runtime_generation or slot.lease is not None:
                    return reject(_RC.IDLE_GO_OWNER_MISMATCH, "runtime_mismatch_or_lease_active")
                if slot.demand_revision != req.expected_demand_revision:
                    return reject(_RC.IDLE_GO_DEMAND_CHANGED, "demand_revision_changed")
                census_clean, backpressure_active, capacity_held = self._scan_check7_locked()
                if not census_clean:
                    return reject(_RC.CAPACITY_UNCERTAIN, "census_not_clean")
                if backpressure_active:
                    return reject(_RC.BACKPRESSURE_CAP_EXCEEDED, "backpressure_active")
                if capacity_held != 0:
                    return reject(_RC.IDLE_GO_LANE_OCCUPIED, "capacity_held")
                handoff = handoff_check()
                if (
                    type(handoff) is not HandoffFenceSnapshot
                    or handoff.pending_count != 0
                    or handoff.membership_rev != req.handoff_membership_rev
                ):
                    return reject(_RC.IDLE_GO_HANDOFF_CHANGED, "handoff_fence_changed_or_pending")
                env = self._read_and_resolve_go_env(cfg_store, visible_gpu_ids)
                if env.visible_gpu_ids is None:
                    return reject(_RC.IDLE_GO_LANE_OCCUPIED, "visible_gpu_ids_missing")
                config_ok = (
                    env.idle_config_valid
                    and env.idle_config_enabled
                    and env.agent_config is not None
                    and env.agent_config.agent_mode == "daemon"
                    and env.idle_config_revision == req.idle_config_revision
                    and env.live_config_digest == req.config_digest
                    and env.agent_config.revision == req.agent_config_revision
                    and env.gpu_policy_valid
                    and env.gpu_policy_revision == req.gpu_policy_revision
                    and env.gpu_policy_fingerprint == req.gpu_policy_fingerprint
                    and env.re_resolved_gpu_ids == req.resolved_gpu_ids
                    and env.cpu_policy_valid
                )
                if not config_ok:
                    return reject(_RC.IDLE_GO_CONFIG_CHANGED, "config_gpu_reresolution_or_cpu_policy_mismatch")
                if not (set(req.resolved_gpu_ids) <= set(env.visible_gpu_ids)):
                    return reject(_RC.IDLE_GO_LANE_OCCUPIED, "gpu_not_visible")
                now = _utc_now()
                lease = PreemptibleLease(
                    lease_kind="idle_job",
                    idle_instance_id=req.idle_instance_id,
                    owner_instance_id=req.owner_instance_id,
                    owner_identity=req.owner_identity,
                    phase="PREPARING",
                    created_at=now,
                    updated_at=now,
                    resolved_gpu_ids=req.resolved_gpu_ids,
                    idle_config_revision=req.idle_config_revision,
                    agent_config_revision=req.agent_config_revision,
                    gpu_policy_revision=req.gpu_policy_revision,
                    gpu_policy_fingerprint=req.gpu_policy_fingerprint,
                    demand_revision_at_prepare=slot.demand_revision,
                    handoff_membership_rev=req.handoff_membership_rev,
                    config_digest=req.config_digest,
                    stop_timeout_seconds=req.stop_timeout_seconds,
                )
                next_slot = replace(slot, record_rev=slot.record_rev.next(), lease=lease)
                self._persist_slot(next_slot)
                return PreemptiblePrepareCommitted(next_slot)

    def activate_preemptible_lease_and_send(
        self,
        req: PreemptibleActivateRequest,
        *,
        capabilities: PrincipalCapabilities,
        handoff_check: Callable[[], HandoffFenceSnapshot | None],
        send_go: Callable[[], PreemptibleSendResult],
        visible_gpu_ids: Sequence[int] | None = None,
        blocking: bool = False,
    ) -> PreemptibleActivateOutcome:
        """Verify all 7 checks, persist ``ARMED``, recheck expiry, and call ``send_go()`` under 20+40."""
        _req_cap(capabilities, PrincipalCapabilities.MUTATE_CAPACITY, "activate_preemptible_lease_and_send")
        _req_type(req, PreemptibleActivateRequest, "req")
        cfg_store = MachineConfigStore(self._paths)
        idle_instance_id = req.idle_instance_id
        uncertain_reason = (_RC.CAPACITY_UNCERTAIN.to_reason_ref(),)
        with self._lock_hierarchy.exclusive(self._cfg_key(), blocking=blocking, create=True) as c_acq:
            if not c_acq.acquired:
                return BusyLockYield("config")
            with self._lock_hierarchy.exclusive(self._adm_key(), blocking=blocking, create=True) as a_acq:
                if not a_acq.acquired:
                    return BusyLockYield("local_admission")
                if not self._census_complete:
                    return PreemptibleActivateRejected(
                        idle_instance_id,
                        None,
                        (_RC.CENSUS_INCOMPLETE.to_reason_ref(),),
                        "Cold-start census incomplete.",
                        "definitely_unsent",
                        False,
                    )
                slot, slot_err, slot_detail = self._load_bound_slot_locked()
                obs_slot_present = slot is not None
                obs_slot_valid = slot is not None
                if slot is None:
                    obs = self._read_slot()
                    obs_slot_present = obs.present
                    obs_slot_valid = obs.valid and slot_err is None
                if slot is None and slot_detail in {"runtime_id_mismatch", "runtime_generation_mismatch"}:
                    return PreemptibleActivateRejected(
                        idle_instance_id,
                        PreemptibleGoEvaluation(
                            False,
                            (PreemptibleGoCheckFailure(1, _RC.IDLE_GO_OWNER_MISMATCH.to_reason_ref(), slot_detail),),
                            (_RC.IDLE_GO_OWNER_MISMATCH.to_reason_ref(),),
                        ),
                        (_RC.IDLE_GO_OWNER_MISMATCH.to_reason_ref(),),
                        slot_detail,
                        "definitely_unsent",
                        False,
                        None,
                    )
                lease = None if slot is None else slot.lease
                env = self._read_and_resolve_go_env(cfg_store, visible_gpu_ids)
                census_clean, backpressure_active, capacity_held = self._scan_check7_locked()
                guardian_pi = req.process_identity
                guardian_identity_valid = (
                    type(guardian_pi) is ProcessIdentity
                    and guardian_pi.wrapper_pid is None
                    and guardian_pi.wrapper_start_ticks is None
                    and guardian_pi.host_id.value == req.owner_identity.host_id
                    and guardian_pi.boot_id == req.owner_identity.boot_id
                    and guardian_pi.pid_ns == req.owner_identity.pid_ns
                )
                snapshot = PreemptibleGoLocalSnapshot(
                    slot_present=obs_slot_present,
                    slot_valid=obs_slot_valid,
                    runtime_id=None if slot is None else slot.runtime_id,
                    runtime_generation=None if slot is None else slot.runtime_generation,
                    record_rev=None if slot is None else slot.record_rev,
                    lease_phase=None if lease is None else lease.phase,
                    idle_instance_id=None if lease is None else lease.idle_instance_id,
                    owner_instance_id=None if lease is None else lease.owner_instance_id,
                    owner_identity=None if lease is None else lease.owner_identity,
                    resolved_gpu_ids=None if lease is None else lease.resolved_gpu_ids,
                    idle_config_enabled=env.idle_config_enabled,
                    agent_mode=None if env.agent_config is None else env.agent_config.agent_mode,
                    idle_config_revision=env.idle_config_revision,
                    agent_config_revision=None if env.agent_config is None else env.agent_config.revision,
                    gpu_policy_revision=env.gpu_policy_revision,
                    gpu_policy_fingerprint=env.gpu_policy_fingerprint,
                    re_resolved_gpu_ids=env.re_resolved_gpu_ids,
                    cpu_policy_valid=env.cpu_policy_valid,
                    handoff_snapshot=handoff_check(),
                    owner_alive=self._owner_alive(req.owner_identity),
                    now_mono=time.monotonic(),
                    current_demand_revision=None if slot is None else slot.demand_revision,
                    stop_present=lease is not None and lease.stop is not None,
                    process_identity_valid=guardian_identity_valid,
                    census_clean=census_clean,
                    backpressure_active=backpressure_active,
                    capacity_held_count=capacity_held,
                    visible_gpu_ids=() if env.visible_gpu_ids is None else env.visible_gpu_ids,
                    lease_handoff_membership_rev=None if lease is None else lease.handoff_membership_rev,
                    lease_idle_config_revision=None if lease is None else lease.idle_config_revision,
                    lease_agent_config_revision=None if lease is None else lease.agent_config_revision,
                    lease_gpu_policy_revision=None if lease is None else lease.gpu_policy_revision,
                    lease_gpu_policy_fingerprint=None if lease is None else lease.gpu_policy_fingerprint,
                    lease_demand_revision_at_prepare=None if lease is None else lease.demand_revision_at_prepare,
                    lease_config_digest=None if lease is None else lease.config_digest,
                    live_config_digest=env.live_config_digest,
                    idle_config_valid=env.idle_config_valid,
                    gpu_policy_valid=env.gpu_policy_valid,
                    visible_gpu_ids_present=env.visible_gpu_ids is not None,
                )
                evaluation = evaluate_preemptible_go(req, snapshot)
                if not evaluation.allowed:
                    return PreemptibleActivateRejected(
                        idle_instance_id,
                        evaluation,
                        evaluation.blocking_reasons,
                        ";".join(failure.detail for failure in evaluation.failed_checks),
                        "definitely_unsent",
                        False,
                        slot,
                    )
                assert slot is not None and lease is not None
                armed = replace(
                    slot,
                    record_rev=slot.record_rev.next(),
                    lease=replace(lease, phase="ARMED", process_identity=guardian_pi, updated_at=_utc_now()),
                )
                self._persist_slot(armed)
                if not (time.monotonic() < req.expires_mono):
                    failure = PreemptibleGoCheckFailure(
                        4,
                        _RC.IDLE_GO_PERMIT_EXPIRED.to_reason_ref(),
                        "activation_expired_after_armed_write",
                    )
                    post_eval = PreemptibleGoEvaluation(False, (failure,), (failure.reason,))
                    return PreemptibleActivateRejected(
                        idle_instance_id,
                        post_eval,
                        post_eval.blocking_reasons,
                        failure.detail,
                        "definitely_unsent",
                        True,
                        armed,
                    )
                try:
                    send_result = send_go()
                except Exception as exc:
                    return PreemptibleActivateRejected(
                        idle_instance_id,
                        evaluation,
                        uncertain_reason,
                        f"send_go_raised:{type(exc).__name__}",
                        "uncertain",
                        True,
                        armed,
                    )
                if not isinstance(send_result, PreemptibleSendResult):
                    return PreemptibleActivateRejected(
                        idle_instance_id,
                        evaluation,
                        uncertain_reason,
                        "send_go_invalid_result",
                        "uncertain",
                        True,
                        armed,
                    )
                if send_result.status == "sent":
                    return PreemptibleActivated(armed, evaluation)
                return PreemptibleActivateRejected(
                    idle_instance_id,
                    evaluation,
                    uncertain_reason,
                    send_result.detail or f"send_go_{send_result.status}",
                    send_result.status,
                    True,
                    armed,
                )

    def confirm_preemptible_lease_running(
        self,
        idle_instance_id: IdleInstanceId,
        *,
        expected_record_rev: ExpectedRevision,
        command_started_at: str,
        command_witness_digest: Digest,
        capabilities: PrincipalCapabilities,
        blocking: bool = False,
    ) -> PreemptibleTransitionOutcome:
        _req_cap(capabilities, PrincipalCapabilities.MUTATE_CAPACITY, "confirm_preemptible_lease_running")
        _req_type(idle_instance_id, IdleInstanceId, "idle_instance_id")
        _req_type(expected_record_rev, ExpectedRevision, "expected_record_rev")
        _ru(command_started_at, "command_started_at")
        _req_type(command_witness_digest, Digest, "command_witness_digest")
        with self._lock_hierarchy.exclusive(self._adm_key(), blocking=blocking, create=True) as acq:
            if not acq.acquired:
                return BusyLockYield("local_admission")
            slot, err, det = self._load_bound_slot_locked(
                require_idle_instance_id=idle_instance_id,
                expected_record_rev=expected_record_rev,
            )
            if slot is None or slot.lease is None or err is not None:
                return PreemptibleTransitionRejected(
                    "confirm", idle_instance_id, err or _RC.CAPACITY_UNCERTAIN.to_reason_ref(), det
                )
            if slot.lease.phase != "ARMED":
                return PreemptibleTransitionRejected(
                    "confirm",
                    idle_instance_id,
                    (_RC.IDLE_GO_STOP_PENDING if slot.lease.phase == "STOPPING" else _RC.CAS_CONFLICT).to_reason_ref(),
                    f"cannot_confirm_running_from_{slot.lease.phase}",
                )
            upd = replace(
                slot,
                record_rev=slot.record_rev.next(),
                lease=replace(
                    slot.lease,
                    phase="RUNNING",
                    command_started_at=command_started_at,
                    command_witness_digest=command_witness_digest,
                    updated_at=_utc_now(),
                ),
            )
            self._persist_slot(upd)
            return PreemptibleTransitionCommitted("confirm", upd)

    def request_preemptible_stop(
        self,
        idle_instance_id: IdleInstanceId,
        *,
        reason: ReasonRef,
        requester: str,
        grace_deadline_mono: float | None,
        grace_deadline_boot_id: BootId,
        capabilities: PrincipalCapabilities,
        blocking: bool = False,
    ) -> PreemptibleTransitionOutcome:
        _req_cap(capabilities, PrincipalCapabilities.MUTATE_CAPACITY, "request_preemptible_stop")
        _req_type(idle_instance_id, IdleInstanceId, "idle_instance_id")
        _req_type(reason, ReasonRef, "reason")
        require_bounded_utf8(requester, "requester", max_bytes=128, allow_empty=False, reject_control=True)
        if grace_deadline_mono is not None:
            grace_deadline_mono = _rf(grace_deadline_mono, "grace_deadline_mono")
        _req_type(grace_deadline_boot_id, BootId, "grace_deadline_boot_id")
        with self._lock_hierarchy.exclusive(self._adm_key(), blocking=blocking, create=True) as acq:
            if not acq.acquired:
                return BusyLockYield("local_admission")
            slot, err, det = self._load_bound_slot_locked(require_idle_instance_id=idle_instance_id)
            if slot is None or slot.lease is None or err is not None:
                return PreemptibleTransitionRejected(
                    "stop", idle_instance_id, err or _RC.CAPACITY_UNCERTAIN.to_reason_ref(), det
                )
            now, ls = _utc_now(), slot.lease
            sr = (
                ls.stop
                if ls.phase == "STOPPING"
                else PreemptibleStopRecord(
                    reason.qualified, requester, now, grace_deadline_mono, grace_deadline_boot_id, ls.phase
                )
            )
            upd = replace(
                slot,
                record_rev=slot.record_rev.next(),
                demand_revision=slot.demand_revision.next(),
                lease=replace(ls, phase="STOPPING", stop=sr, updated_at=now),
            )
            self._persist_slot(upd)
            return PreemptibleTransitionCommitted("stop", upd)

    def release_preemptible_lease(
        self,
        idle_instance_id: IdleInstanceId,
        *,
        expected_record_rev: ExpectedRevision,
        exit_receipt: Mapping[str, object],
        retry_receipt: PreemptibleRetryReceipt,
        capabilities: PrincipalCapabilities,
        blocking: bool = False,
    ) -> PreemptibleTransitionOutcome:
        _req_cap(capabilities, PrincipalCapabilities.MUTATE_CAPACITY, "release_preemptible_lease")
        _req_type(idle_instance_id, IdleInstanceId, "idle_instance_id")
        _req_type(expected_record_rev, ExpectedRevision, "expected_record_rev")
        _req_type(retry_receipt, PreemptibleRetryReceipt, "retry_receipt")
        with self._lock_hierarchy.exclusive(self._adm_key(), blocking=blocking, create=True) as acq:
            if not acq.acquired:
                return BusyLockYield("local_admission")
            slot, err, det = self._load_bound_slot_locked(
                require_idle_instance_id=idle_instance_id,
                expected_record_rev=expected_record_rev,
            )
            if slot is None or slot.lease is None or err is not None:
                return PreemptibleTransitionRejected(
                    "release", idle_instance_id, err or _RC.CAPACITY_UNCERTAIN.to_reason_ref(), det
                )
            if retry_receipt.idle_instance_id != idle_instance_id:
                return PreemptibleTransitionRejected(
                    "release",
                    idle_instance_id,
                    _RC.IDLE_GO_OWNER_MISMATCH.to_reason_ref(),
                    "retry_receipt_instance_mismatch",
                )
            ok, ed = _validate_exit_receipt(
                exit_receipt,
                lease=slot.lease,
                runtime_id=slot.runtime_id,
                retry_receipt=retry_receipt,
            )
            if not ok:
                return PreemptibleTransitionRejected(
                    "release", idle_instance_id, _RC.IDLE_GO_OWNER_MISMATCH.to_reason_ref(), ed
                )
            upd = replace(slot, record_rev=slot.record_rev.next(), lease=None, retry_receipt=retry_receipt)
            self._persist_slot(upd)
            return PreemptibleTransitionCommitted("release", upd)


__all__ = (
    "CPU_POLICY_MAX_BYTES",
    "GPU_POLICY_MAX_BYTES",
    "MAX_RESPONSIBILITY_RECORDS",
    "PREEMPTIBLE_LEASE_MAX_BYTES",
    "CapacityLedger",
    "GateCasConflict",
    "GateNotFound",
    "GateOutcome",
    "LeaseOwnerIdentity",
    "LocalAdmissionLockRank",
    "OfferCasConflict",
    "OfferNotFound",
    "OfferReleased",
    "PreemptibleActivateOutcome",
    "PreemptibleActivateRequest",
    "PreemptibleActivateRejected",
    "PreemptibleActivated",
    "PreemptibleGoCheckFailure",
    "PreemptibleGoEvaluation",
    "PreemptibleGoLocalSnapshot",
    "PreemptibleLease",
    "PreemptibleLeaseObservation",
    "PreemptibleLeasePhase",
    "PreemptibleLeaseSlot",
    "PreemptibleOriginPhase",
    "PreemptiblePrepareCommitted",
    "PreemptiblePrepareOutcome",
    "PreemptiblePrepareRejected",
    "PreemptiblePrepareRequest",
    "PreemptibleRetryOutcome",
    "PreemptibleRetryReceipt",
    "PreemptibleSendResult",
    "PreemptibleSendStatus",
    "PreemptibleStopRecord",
    "PreemptibleTransitionCommitted",
    "PreemptibleTransitionOperation",
    "PreemptibleTransitionOutcome",
    "PreemptibleTransitionRejected",
    "ProvisionalReserveRequest",
    "RecordUnlinked",
    "ReleaseOfferOutcome",
    "ReserveOutcome",
    "ReserveRejected",
    "ReservedProvisional",
    "SendGateCommitted",
    "TransitionApplied",
    "TransitionCasConflict",
    "TransitionNotFound",
    "TransitionOutcome",
    "WaitingForIdleExit",
    "evaluate_preemptible_go",
    "resolve_preemptible_gpu_ids",
)
