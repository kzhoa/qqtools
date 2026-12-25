"""Pure 10-state LocalResponsibility state machine, CleanupReceipt, and resolution routing.

Zero disk I/O, zero raw ``json``, zero ``fcntl``, and zero ``Path.resolve()``.
All canonical JSON encoding/sizing/digests delegate to ``storage.codec``.
"""

from __future__ import annotations

import math
import posixpath
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Final, Literal

from ..kernel import (
    AcquisitionId,
    AttemptId,
    AuthorityStatus,
    BootId,
    Digest,
    EffectStatus,
    Epoch,
    FencingToken,
    GroupName,
    HostId,
    Incarnation,
    LaunchClaimant,
    LaunchId,
    MachineName,
    Nonce,
    OperationId,
    PrincipalCapabilities,
    ProcessIdentity,
    ProjectId,
    ProtocolBounds,
    ReasonRef,
    RequestId,
    Revision,
    RuntimeId,
    TaskId,
    TxDecisionStatus,
    TxId,
    TxSubjectKind,
    ValidationError,
    canonical_gpu_ids,
    is_valid_utc_timestamp,
    require_bounded_utf8,
    require_finite_float,
    require_identifier,
    require_strict_int,
)
from ..storage.codec import canonical_json_digest, encoded_json_size
from .errors import MACHINE_REASON_NAMESPACE, ResponsibilityTransitionError

RESPONSIBILITY_SCHEMA_VERSION: Final[int] = 2
RESPONSIBILITY_RECORD_MAX_BYTES: Final[int] = 32_768
CLEANUP_RECEIPT_MAX_BYTES: Final[int] = 4_096
MAX_RESPONSIBILITY_RECORDS: Final[int] = ProtocolBounds.LOCAL_RESPONSIBILITY_BACKPRESSURE_LIMIT

_MAX_PROOF_DEPTH: Final[int] = 16
_MAX_FREE_TEXT_BYTES: Final[int] = 256
_MAX_OUTCOME_BYTES: Final[int] = 128

Lane = Literal["gpu", "cpu"]
AdmissionRoleLiteral = Literal["primary", "borrow"]
ResponsibilityTier = Literal["HOT", "DRAIN_SHARED", "CLEANUP"]
CleanupPrincipalLiteral = Literal["live_agent", "cli_drain"]
SharedProofKind = Literal[
    "terminal_attempt",
    "historical_terminal",
    "unconsumed_closed",
    "task_cleaned_tombstone",
    "proven_no_effect",
]

_VALID_LANES: Final[frozenset[str]] = frozenset({"gpu", "cpu"})
_VALID_ADMISSION_ROLES: Final[frozenset[str]] = frozenset({"primary", "borrow"})
_VALID_CLEANUP_PRINCIPALS: Final[frozenset[str]] = frozenset({"live_agent", "cli_drain"})
_VALID_SHARED_PROOF_KINDS: Final[frozenset[str]] = frozenset(
    {
        "terminal_attempt",
        "historical_terminal",
        "unconsumed_closed",
        "task_cleaned_tombstone",
        "proven_no_effect",
    }
)


class LocalResponsibilityState(StrEnum):
    """Exact 10-state partition: 7 capacity-held states and 3 capacity-released states."""

    RESERVED_UNSENT = "RESERVED_UNSENT"
    MAY_HAVE_SENT = "MAY_HAVE_SENT"
    AUTH_PENDING = "AUTH_PENDING"
    LAUNCH_INTENT = "LAUNCH_INTENT"
    LIVE = "LIVE"
    LAUNCH_UNVERIFIABLE = "LAUNCH_UNVERIFIABLE"
    TERMINATING = "TERMINATING"
    EXIT_AWAITING_SHARED = "EXIT_AWAITING_SHARED"
    SHARED_SETTLED = "SHARED_SETTLED"
    CLEANUP_RECEIPT_ISSUED = "CLEANUP_RECEIPT_ISSUED"


CAPACITY_HELD_STATES: Final[frozenset[LocalResponsibilityState]] = frozenset(
    {
        LocalResponsibilityState.RESERVED_UNSENT,
        LocalResponsibilityState.MAY_HAVE_SENT,
        LocalResponsibilityState.AUTH_PENDING,
        LocalResponsibilityState.LAUNCH_INTENT,
        LocalResponsibilityState.LIVE,
        LocalResponsibilityState.LAUNCH_UNVERIFIABLE,
        LocalResponsibilityState.TERMINATING,
    }
)

CAPACITY_RELEASED_STATES: Final[frozenset[LocalResponsibilityState]] = frozenset(
    {
        LocalResponsibilityState.EXIT_AWAITING_SHARED,
        LocalResponsibilityState.SHARED_SETTLED,
        LocalResponsibilityState.CLEANUP_RECEIPT_ISSUED,
    }
)

_CLEANUP_STATES: Final[frozenset[LocalResponsibilityState]] = frozenset(
    {
        LocalResponsibilityState.SHARED_SETTLED,
        LocalResponsibilityState.CLEANUP_RECEIPT_ISSUED,
    }
)

_WRITERS_QUIESCENT_PROOF_KEYS: Final[frozenset[str]] = frozenset(
    {
        "host_id",
        "boot_id",
        "pgid_absent_verified",
        "wrapper_absent_verified",
        "launch_gate_sealed_or_consumed",
        "verified_at",
    }
)
_CLEANUP_RECEIPT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "receipt_id",
        "issued_at",
        "issued_by_principal",
        "runtime_id",
        "project_id",
        "binding_generation",
        "acquisition_id",
        "task_id",
        "attempt_id",
        "attempt_number",
        "fencing_token",
        "operation_id",
        "shared_proof_kind",
        "shared_proof_ref",
        "shared_proof_digest",
        "capacity_released_at",
        "writers_quiescent_proof",
    }
)
_IDENTITY_KEYS: Final[frozenset[str]] = frozenset(
    {
        "runtime_id",
        "project_id",
        "shared_root",
        "machine_name",
        "binding_generation",
        "task_id",
        "group_name",
        "attempt_id",
        "attempt_number",
        "fencing_token",
    }
)
_RESOURCES_KEYS: Final[frozenset[str]] = frozenset(
    {
        "lane",
        "gpu_ids",
        "cpu_slots",
        "admission_role",
        "admitted_as_borrow",
        "borrow_grant_id",
        "gpu_limit_gpus",
        "group_worker_set_epoch",
        "worker_state_epoch",
    }
)
_SEND_GATE_KEYS: Final[frozenset[str]] = frozenset(
    {
        "tx_id",
        "executor_epoch",
        "request_id",
        "committed_at",
    }
)
_EXECUTION_KEYS: Final[frozenset[str]] = frozenset(
    {
        "launch_id",
        "launch_claimant",
        "process_identity",
        "process_created_at",
        "launch_unverifiable_intent_digest",
        "launch_unverifiable_reason",
        "detached_historical",
        "evidence_dir_created",
        "termination_decision_id",
        "termination_reason",
        "termination_requested_at",
        "local_exited_at",
        "local_exit_proof",
    }
)
_SETTLEMENT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "shared_outcome",
        "shared_proof_kind",
        "shared_proof_ref",
        "shared_proof_digest",
        "shared_settled_at",
        "release_due_effect_id",
        "task_cleaned_tombstone",
    }
)
_RECORD_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "acquisition_id",
        "rev",
        "state",
        "capacity_held",
        "identity",
        "resources",
        "send_gate",
        "execution",
        "settlement",
        "cleanup_receipt",
        "created_at",
        "updated_at",
    }
)
_LAUNCH_CLAIMANT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "runtime_id",
        "project_id",
        "binding_gen",
        "acquisition_id",
        "attempt_id",
        "fencing_token",
        "launch_id",
        "runner_nonce",
        "host_id",
        "boot_id",
        "pid_ns",
        "wrapper_pid",
        "wrapper_start_ticks",
    }
)
_PROCESS_IDENTITY_KEYS: Final[frozenset[str]] = frozenset(
    {
        "host_id",
        "boot_id",
        "pid_ns",
        "wrapper_pid",
        "wrapper_start_ticks",
        "process_group_id",
        "process_group_start_ticks",
    }
)
_REASON_REF_KEYS: Final[frozenset[str]] = frozenset({"namespace", "code"})
_CPU_LANE_POLICY_KEYS: Final[frozenset[str]] = frozenset({"schema_version", "capacity", "revision"})
_UNSTARTED_EXIT_PROOF_KEYS: Final[frozenset[str]] = frozenset({"unstarted_closed", "aborted_digest"})


# ---------------------------------------------------------------------------
# Internal strict validation and JSON freezing helpers
# ---------------------------------------------------------------------------


def _machine_reason(code: str) -> ReasonRef:
    return ReasonRef(namespace=MACHINE_REASON_NAMESPACE, code=code)


def _fail(code: str, message: str, *, details: Mapping[str, object] | None = None) -> ResponsibilityTransitionError:
    return ResponsibilityTransitionError(code, message, details=details)


def _require_exact_keys(data: object, expected: frozenset[str], record_name: str) -> Mapping[str, Any]:
    if not isinstance(data, Mapping):
        raise _fail(
            "invalid_record_type",
            f"{record_name} must be a mapping, got {type(data).__name__}.",
        )
    for key in data:
        if type(key) is not str:
            raise _fail(
                "invalid_record_key",
                f"{record_name} keys must be str, got {type(key).__name__}.",
            )
    actual = frozenset(data.keys())
    unknown = sorted(actual - expected)
    missing = sorted(expected - actual)
    if unknown:
        raise _fail(
            "unknown_keys",
            f"{record_name} contains unknown keys: {', '.join(unknown)}.",
            details={"unknown_keys": tuple(unknown)},
        )
    if missing:
        raise _fail(
            "missing_keys",
            f"{record_name} is missing required keys: {', '.join(missing)}.",
            details={"missing_keys": tuple(missing)},
        )
    return data


def _require_int(
    value: object,
    field_name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    try:
        return require_strict_int(value, field_name, min_value=min_value, max_value=max_value)
    except ValidationError as exc:
        raise _fail("invalid_int", exc.message) from exc


def _require_bool(value: object, field_name: str) -> bool:
    if type(value) is not bool:
        raise _fail("invalid_bool", f"{field_name} must be a strict bool, got {type(value).__name__}.")
    return value


def _require_schema_version(value: object, record_name: str) -> int:
    version = _require_int(value, f"{record_name}.schema_version")
    if version != RESPONSIBILITY_SCHEMA_VERSION:
        raise _fail(
            "invalid_schema_version",
            f"{record_name}.schema_version must be {RESPONSIBILITY_SCHEMA_VERSION}, got {version}.",
        )
    return version


def _require_timestamp(value: object, field_name: str) -> str:
    if type(value) is not str or not is_valid_utc_timestamp(value):
        raise _fail(
            "invalid_timestamp",
            f"{field_name} must be a strict ISO-8601 UTC timestamp, got {value!r}.",
        )
    return value


def _require_optional_timestamp(value: object, field_name: str) -> str | None:
    if value is None:
        return None
    return _require_timestamp(value, field_name)


def _require_text(value: object, field_name: str, *, max_bytes: int = _MAX_FREE_TEXT_BYTES) -> str:
    try:
        return require_bounded_utf8(value, field_name, max_bytes=max_bytes, allow_empty=False, reject_control=True)
    except ValidationError as exc:
        raise _fail("invalid_string", exc.message) from exc


def _require_optional_text(value: object, field_name: str, *, max_bytes: int = _MAX_FREE_TEXT_BYTES) -> str | None:
    if value is None:
        return None
    return _require_text(value, field_name, max_bytes=max_bytes)


def _require_id_str(value: object, field_name: str) -> str:
    try:
        return require_identifier(value, field_name)
    except ValidationError as exc:
        raise _fail("invalid_identifier", exc.message) from exc


def _require_optional_id_str(value: object, field_name: str) -> str | None:
    if value is None:
        return None
    return _require_id_str(value, field_name)


def _require_typed(value: object, expected_type: type[Any], field_name: str) -> Any:
    if type(value) is not expected_type:
        raise _fail(
            "invalid_field_type",
            f"{field_name} must be {expected_type.__name__}, got {type(value).__name__}.",
        )
    return value


def _require_optional_typed(value: object, expected_type: type[Any], field_name: str) -> Any:
    if value is None:
        return None
    return _require_typed(value, expected_type, field_name)


def _construct_typed(expected_type: type[Any], raw: object, field_name: str) -> Any:
    if type(raw) is expected_type:
        return raw
    try:
        return expected_type(raw)
    except ValidationError as exc:
        raise _fail("invalid_field_value", f"{field_name}: {exc.message}") from exc


def _construct_optional_typed(expected_type: type[Any], raw: object, field_name: str) -> Any:
    if raw is None:
        return None
    return _construct_typed(expected_type, raw, field_name)


def _require_literal(value: object, allowed: frozenset[str], field_name: str) -> str:
    if type(value) is not str or value not in allowed:
        options = ", ".join(sorted(allowed))
        raise _fail("invalid_literal", f"{field_name} must be one of {{{options}}}, got {value!r}.")
    return value


def _validate_shared_root_str(value: object, field_name: str) -> str:
    text = _require_text(value, field_name, max_bytes=ProtocolBounds.MAX_PATH_BYTES)
    if not text.startswith("/") or text == "/":
        raise _fail("invalid_shared_root", f"{field_name} must be a non-root absolute POSIX path, got {text!r}.")
    if posixpath.normpath(text) != text:
        raise _fail(
            "uncanonical_shared_root",
            f"{field_name} must be lexically normalized without '.', '..', or redundant slashes: {text!r}.",
        )
    return text


def _validate_lane_allocation(
    lane: object,
    gpu_ids: object,
    cpu_slots: object,
    record_name: str,
) -> tuple[Lane, tuple[int, ...] | None, int | None]:
    checked_lane = _require_literal(lane, _VALID_LANES, f"{record_name}.lane")
    if checked_lane == "gpu":
        if cpu_slots is not None:
            raise _fail(
                "lane_allocation_mismatch",
                f"{record_name}: lane='gpu' requires cpu_slots=None, got {cpu_slots!r}.",
            )
        if gpu_ids is None or type(gpu_ids) not in (list, tuple):
            raise _fail(
                "lane_allocation_mismatch",
                f"{record_name}: lane='gpu' requires a non-empty list/tuple of gpu_ids, got {gpu_ids!r}.",
            )
        try:
            checked_gpus = canonical_gpu_ids(gpu_ids, allow_empty=False)
        except ValidationError as exc:
            raise _fail("invalid_gpu_ids", f"{record_name}.gpu_ids: {exc.message}") from exc
        return ("gpu", checked_gpus, None)

    if gpu_ids is not None:
        raise _fail(
            "lane_allocation_mismatch",
            f"{record_name}: lane='cpu' requires gpu_ids=None, got {gpu_ids!r}.",
        )
    checked_cpus = _require_int(cpu_slots, f"{record_name}.cpu_slots", min_value=1)
    return ("cpu", None, checked_cpus)


def _validate_json_str(value: str, field_name: str) -> str:
    try:
        value.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise _fail("invalid_utf8", f"{field_name}: string is not valid UTF-8: {exc}") from exc
    return value


def _freeze_json_value(value: Any, field_name: str, *, _depth: int = 1, _active: set[int] | None = None) -> Any:
    if _depth > _MAX_PROOF_DEPTH:
        raise _fail("proof_depth_exceeded", f"{field_name}: JSON nesting depth exceeded {_MAX_PROOF_DEPTH}.")
    if value is None or type(value) is bool or type(value) is int:
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise _fail("non_finite_proof_float", f"{field_name}: non-finite float {value!r} is forbidden.")
        return value
    if type(value) is str:
        return _validate_json_str(value, field_name)
    if isinstance(value, Mapping):
        active = set() if _active is None else _active
        obj_id = id(value)
        if obj_id in active:
            raise _fail("proof_cycle", f"{field_name}: cyclic structure is forbidden.")
        active.add(obj_id)
        try:
            frozen: dict[str, Any] = {}
            for key, item in value.items():
                if type(key) is not str:
                    raise _fail(
                        "invalid_proof_key", f"{field_name}: mapping keys must be str, got {type(key).__name__}."
                    )
                _validate_json_str(key, f"{field_name}.{key}")
                frozen[key] = _freeze_json_value(item, f"{field_name}.{key}", _depth=_depth + 1, _active=active)
            return MappingProxyType(frozen)
        finally:
            active.discard(obj_id)
    if type(value) in (list, tuple):
        active = set() if _active is None else _active
        obj_id = id(value)
        if obj_id in active:
            raise _fail("proof_cycle", f"{field_name}: cyclic structure is forbidden.")
        active.add(obj_id)
        try:
            return tuple(
                _freeze_json_value(item, f"{field_name}[{idx}]", _depth=_depth + 1, _active=active)
                for idx, item in enumerate(value)
            )
        finally:
            active.discard(obj_id)
    raise _fail("invalid_proof_value", f"{field_name}: unsupported JSON value type {type(value).__name__}.")


def _freeze_json_mapping(value: object, field_name: str, *, require_non_empty: bool = False) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise _fail("invalid_proof_mapping", f"{field_name} must be a mapping, got {type(value).__name__}.")
    frozen = _freeze_json_value(value, field_name)
    if require_non_empty and not frozen:
        raise _fail("empty_proof_mapping", f"{field_name} must not be empty.")
    return frozen


def _is_unstarted_exit_proof(proof: Mapping[str, Any] | None) -> bool:
    """Return True iff ``proof`` is an unstarted-closure marker mapping."""
    return isinstance(proof, Mapping) and proof.get("unstarted_closed") is True


def _reject_unstarted_exit_proof(proof: Mapping[str, Any], field_name: str) -> None:
    if _is_unstarted_exit_proof(proof) or "unstarted_closed" in proof:
        raise _fail(
            "invalid_local_exit_proof",
            f"{field_name} must not contain 'unstarted_closed'; use MarkUnstartedClosed for pre-launch closures.",
        )


def _validate_unstarted_exit_proof(proof: Mapping[str, Any], field_name: str) -> None:
    if proof.get("unstarted_closed") is not True:
        raise _fail(
            "state_invariant_violated",
            f"{field_name}: 'unstarted_closed' must be strict bool True, got {proof.get('unstarted_closed')!r}.",
        )
    unknown = sorted(set(proof.keys()) - _UNSTARTED_EXIT_PROOF_KEYS)
    if unknown:
        raise _fail(
            "state_invariant_violated",
            f"{field_name}: unstarted closure proof contains unexpected keys: {', '.join(unknown)}.",
            details={"unknown_keys": tuple(unknown)},
        )
    if "aborted_digest" in proof:
        raw_digest = proof["aborted_digest"]
        if type(raw_digest) is not str:
            raise _fail(
                "state_invariant_violated",
                f"{field_name}.aborted_digest must be a valid hex Digest string, got {type(raw_digest).__name__}.",
            )
        try:
            Digest(raw_digest)
        except ValidationError as exc:
            raise _fail(
                "state_invariant_violated",
                f"{field_name}.aborted_digest: {exc.message}",
            ) from exc


def _thaw_json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _thaw_json_value(v) for k, v in value.items()}
    if type(value) is tuple:
        return [_thaw_json_value(v) for v in value]
    return value


def _check_encoded_size(payload: Mapping[str, Any], limit_bytes: int, record_name: str) -> None:
    size = encoded_json_size(payload)
    if size > limit_bytes:
        raise _fail(
            "record_too_large",
            f"{record_name} exceeds size limit: {size} > {limit_bytes} bytes.",
            details={"actual_bytes": size, "limit_bytes": limit_bytes},
        )


def _reason_to_dict(reason: ReasonRef) -> dict[str, str]:
    return {"namespace": reason.namespace, "code": reason.code}


def _reason_from_dict(data: object, field_name: str) -> ReasonRef:
    obj = _require_exact_keys(data, _REASON_REF_KEYS, field_name)
    try:
        return ReasonRef(namespace=obj["namespace"], code=obj["code"])
    except ValidationError as exc:
        raise _fail("invalid_reason_ref", f"{field_name}: {exc.message}") from exc


def _process_identity_from_dict(data: object, field_name: str) -> ProcessIdentity:
    obj = _require_exact_keys(data, _PROCESS_IDENTITY_KEYS, field_name)
    pid_ns = _require_int(obj["pid_ns"], f"{field_name}.pid_ns", min_value=1)
    wrapper_pid = (
        None
        if obj["wrapper_pid"] is None
        else _require_int(obj["wrapper_pid"], f"{field_name}.wrapper_pid", min_value=1)
    )
    wrapper_start_ticks = (
        None
        if obj["wrapper_start_ticks"] is None
        else _require_int(obj["wrapper_start_ticks"], f"{field_name}.wrapper_start_ticks", min_value=0)
    )
    pgid = _require_int(obj["process_group_id"], f"{field_name}.process_group_id", min_value=1)
    pg_ticks = _require_int(obj["process_group_start_ticks"], f"{field_name}.process_group_start_ticks", min_value=0)
    try:
        return ProcessIdentity(
            host_id=_construct_typed(HostId, obj["host_id"], f"{field_name}.host_id"),
            boot_id=_construct_typed(BootId, obj["boot_id"], f"{field_name}.boot_id"),
            pid_ns=pid_ns,
            wrapper_pid=wrapper_pid,
            wrapper_start_ticks=wrapper_start_ticks,
            process_group_id=pgid,
            process_group_start_ticks=pg_ticks,
        )
    except ValidationError as exc:
        raise _fail("invalid_process_identity", f"{field_name}: {exc.message}") from exc


def _launch_claimant_from_dict(data: object, field_name: str) -> LaunchClaimant:
    obj = _require_exact_keys(data, _LAUNCH_CLAIMANT_KEYS, field_name)
    raw_attempt_id = obj["attempt_id"]
    if type(raw_attempt_id) is not str:
        raise _fail("invalid_attempt_id", f"{field_name}.attempt_id must be str, got {type(raw_attempt_id).__name__}.")
    try:
        attempt_id = AttemptId.parse(raw_attempt_id)
    except ValidationError as exc:
        raise _fail("invalid_attempt_id", f"{field_name}.attempt_id: {exc.message}") from exc

    fencing_raw = _require_int(obj["fencing_token"], f"{field_name}.fencing_token", min_value=1)
    pid_ns = _require_int(obj["pid_ns"], f"{field_name}.pid_ns", min_value=1)
    wrapper_pid = _require_int(obj["wrapper_pid"], f"{field_name}.wrapper_pid", min_value=1)
    wrapper_start_ticks = _require_int(obj["wrapper_start_ticks"], f"{field_name}.wrapper_start_ticks", min_value=0)
    try:
        return LaunchClaimant(
            runtime_id=_construct_typed(RuntimeId, obj["runtime_id"], f"{field_name}.runtime_id"),
            project_id=_construct_typed(ProjectId, obj["project_id"], f"{field_name}.project_id"),
            binding_gen=_construct_typed(Incarnation, obj["binding_gen"], f"{field_name}.binding_gen"),
            acquisition_id=_construct_typed(AcquisitionId, obj["acquisition_id"], f"{field_name}.acquisition_id"),
            attempt_id=attempt_id,
            fencing_token=FencingToken(fencing_raw),
            launch_id=_construct_typed(LaunchId, obj["launch_id"], f"{field_name}.launch_id"),
            runner_nonce=_construct_typed(Nonce, obj["runner_nonce"], f"{field_name}.runner_nonce"),
            host_id=_construct_typed(HostId, obj["host_id"], f"{field_name}.host_id"),
            boot_id=_construct_typed(BootId, obj["boot_id"], f"{field_name}.boot_id"),
            pid_ns=pid_ns,
            wrapper_pid=wrapper_pid,
            wrapper_start_ticks=wrapper_start_ticks,
        )
    except ValidationError as exc:
        raise _fail("invalid_launch_claimant", f"{field_name}: {exc.message}") from exc


def _parse_attempt_id(raw: object, field_name: str) -> AttemptId | None:
    if raw is None:
        return None
    if type(raw) is not str:
        raise _fail("invalid_attempt_id", f"{field_name} must be str or None, got {type(raw).__name__}.")
    try:
        return AttemptId.parse(raw)
    except ValidationError as exc:
        raise _fail("invalid_attempt_id", f"{field_name}: {exc.message}") from exc


def _check_attempt_consistency(
    task_id: TaskId,
    attempt_id: AttemptId | None,
    attempt_number: int | None,
    record_name: str,
) -> None:
    if attempt_id is not None and attempt_id.task_id != task_id:
        raise _fail(
            "attempt_task_mismatch",
            f"{record_name}: attempt_id.task_id ({attempt_id.task_id.value}) != task_id ({task_id.value}).",
        )
    if attempt_id is not None and attempt_number is not None and attempt_id.attempt_number != attempt_number:
        raise _fail(
            "attempt_number_mismatch",
            f"{record_name}: attempt_id.attempt_number ({attempt_id.attempt_number}) != attempt_number ({attempt_number}).",
        )


# ---------------------------------------------------------------------------
# CleanupReceipt and WritersQuiescentProof (schema_version=2, <= 4 KiB)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class WritersQuiescentProof:
    """Proof that all local writers for an attempt are quiescent before evidence deletion."""

    host_id: HostId
    boot_id: BootId
    pgid_absent_verified: bool
    wrapper_absent_verified: bool
    launch_gate_sealed_or_consumed: bool
    verified_at: str

    def __post_init__(self) -> None:
        _require_typed(self.host_id, HostId, "writers_quiescent_proof.host_id")
        _require_typed(self.boot_id, BootId, "writers_quiescent_proof.boot_id")
        _require_bool(self.pgid_absent_verified, "writers_quiescent_proof.pgid_absent_verified")
        _require_bool(self.wrapper_absent_verified, "writers_quiescent_proof.wrapper_absent_verified")
        _require_bool(self.launch_gate_sealed_or_consumed, "writers_quiescent_proof.launch_gate_sealed_or_consumed")
        _require_timestamp(self.verified_at, "writers_quiescent_proof.verified_at")

    @property
    def is_quiescent(self) -> bool:
        """Return True iff all three writer-quiescence flags are verified True."""
        return self.pgid_absent_verified and self.wrapper_absent_verified and self.launch_gate_sealed_or_consumed

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain JSON-compatible dictionary."""
        return {
            "host_id": self.host_id.value,
            "boot_id": self.boot_id.value,
            "pgid_absent_verified": self.pgid_absent_verified,
            "wrapper_absent_verified": self.wrapper_absent_verified,
            "launch_gate_sealed_or_consumed": self.launch_gate_sealed_or_consumed,
            "verified_at": self.verified_at,
        }

    @classmethod
    def from_dict(cls, data: object) -> WritersQuiescentProof:
        """Strictly deserialize and validate ``WritersQuiescentProof``."""
        obj = _require_exact_keys(data, _WRITERS_QUIESCENT_PROOF_KEYS, "writers_quiescent_proof")
        return cls(
            host_id=_construct_typed(HostId, obj["host_id"], "writers_quiescent_proof.host_id"),
            boot_id=_construct_typed(BootId, obj["boot_id"], "writers_quiescent_proof.boot_id"),
            pgid_absent_verified=_require_bool(
                obj["pgid_absent_verified"], "writers_quiescent_proof.pgid_absent_verified"
            ),
            wrapper_absent_verified=_require_bool(
                obj["wrapper_absent_verified"], "writers_quiescent_proof.wrapper_absent_verified"
            ),
            launch_gate_sealed_or_consumed=_require_bool(
                obj["launch_gate_sealed_or_consumed"], "writers_quiescent_proof.launch_gate_sealed_or_consumed"
            ),
            verified_at=_require_timestamp(obj["verified_at"], "writers_quiescent_proof.verified_at"),
        )


@dataclass(frozen=True, slots=True)
class CleanupReceipt:
    """Self-contained 17-field union cleanup receipt (``schema_version=2``, ``<= 4 KiB``)."""

    schema_version: Literal[2]
    receipt_id: str
    issued_at: str
    issued_by_principal: CleanupPrincipalLiteral
    runtime_id: RuntimeId
    project_id: ProjectId
    binding_generation: Incarnation
    acquisition_id: AcquisitionId
    task_id: TaskId
    attempt_id: AttemptId | None
    attempt_number: int | None
    fencing_token: FencingToken | None
    operation_id: OperationId | None
    shared_proof_kind: SharedProofKind
    shared_proof_ref: str
    shared_proof_digest: Digest
    capacity_released_at: str
    writers_quiescent_proof: WritersQuiescentProof

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version, "cleanup_receipt")
        _require_id_str(self.receipt_id, "cleanup_receipt.receipt_id")
        _require_timestamp(self.issued_at, "cleanup_receipt.issued_at")
        _require_literal(
            self.issued_by_principal,
            _VALID_CLEANUP_PRINCIPALS,
            "cleanup_receipt.issued_by_principal",
        )
        _require_typed(self.runtime_id, RuntimeId, "cleanup_receipt.runtime_id")
        _require_typed(self.project_id, ProjectId, "cleanup_receipt.project_id")
        _require_typed(self.binding_generation, Incarnation, "cleanup_receipt.binding_generation")
        _require_typed(self.acquisition_id, AcquisitionId, "cleanup_receipt.acquisition_id")
        _require_typed(self.task_id, TaskId, "cleanup_receipt.task_id")
        _require_optional_typed(self.attempt_id, AttemptId, "cleanup_receipt.attempt_id")
        if self.attempt_number is not None:
            _require_int(self.attempt_number, "cleanup_receipt.attempt_number", min_value=1)
        _check_attempt_consistency(self.task_id, self.attempt_id, self.attempt_number, "cleanup_receipt")
        _require_optional_typed(self.fencing_token, FencingToken, "cleanup_receipt.fencing_token")
        _require_optional_typed(self.operation_id, OperationId, "cleanup_receipt.operation_id")
        _require_literal(self.shared_proof_kind, _VALID_SHARED_PROOF_KINDS, "cleanup_receipt.shared_proof_kind")
        _require_text(self.shared_proof_ref, "cleanup_receipt.shared_proof_ref")
        _require_typed(self.shared_proof_digest, Digest, "cleanup_receipt.shared_proof_digest")
        _require_timestamp(self.capacity_released_at, "cleanup_receipt.capacity_released_at")
        _require_typed(
            self.writers_quiescent_proof,
            WritersQuiescentProof,
            "cleanup_receipt.writers_quiescent_proof",
        )
        _check_encoded_size(self.to_dict(), CLEANUP_RECEIPT_MAX_BYTES, "cleanup_receipt")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain JSON-compatible dictionary."""
        return {
            "schema_version": self.schema_version,
            "receipt_id": self.receipt_id,
            "issued_at": self.issued_at,
            "issued_by_principal": self.issued_by_principal,
            "runtime_id": self.runtime_id.value,
            "project_id": self.project_id.value,
            "binding_generation": self.binding_generation.value,
            "acquisition_id": self.acquisition_id.value,
            "task_id": self.task_id.value,
            "attempt_id": None if self.attempt_id is None else self.attempt_id.value,
            "attempt_number": self.attempt_number,
            "fencing_token": None if self.fencing_token is None else self.fencing_token.value,
            "operation_id": None if self.operation_id is None else self.operation_id.value,
            "shared_proof_kind": self.shared_proof_kind,
            "shared_proof_ref": self.shared_proof_ref,
            "shared_proof_digest": self.shared_proof_digest.value,
            "capacity_released_at": self.capacity_released_at,
            "writers_quiescent_proof": self.writers_quiescent_proof.to_dict(),
        }

    def digest(self) -> Digest:
        """Return canonical SHA-256 ``Digest`` over ``self.to_dict()``."""
        return Digest(canonical_json_digest(self.to_dict()))

    @classmethod
    def from_dict(cls, data: object) -> CleanupReceipt:
        """Strictly deserialize and validate ``CleanupReceipt``."""
        obj = _require_exact_keys(data, _CLEANUP_RECEIPT_KEYS, "cleanup_receipt")
        attempt_number = (
            None
            if obj["attempt_number"] is None
            else _require_int(obj["attempt_number"], "cleanup_receipt.attempt_number", min_value=1)
        )
        fencing_token = (
            None
            if obj["fencing_token"] is None
            else FencingToken(_require_int(obj["fencing_token"], "cleanup_receipt.fencing_token", min_value=1))
        )
        schema_version = _require_schema_version(obj["schema_version"], "cleanup_receipt")
        return cls(
            schema_version=schema_version,  # type: ignore[arg-type]
            receipt_id=_require_id_str(obj["receipt_id"], "cleanup_receipt.receipt_id"),
            issued_at=_require_timestamp(obj["issued_at"], "cleanup_receipt.issued_at"),
            issued_by_principal=_require_literal(
                obj["issued_by_principal"],
                _VALID_CLEANUP_PRINCIPALS,
                "cleanup_receipt.issued_by_principal",
            ),  # type: ignore[arg-type]
            runtime_id=_construct_typed(RuntimeId, obj["runtime_id"], "cleanup_receipt.runtime_id"),
            project_id=_construct_typed(ProjectId, obj["project_id"], "cleanup_receipt.project_id"),
            binding_generation=_construct_typed(
                Incarnation, obj["binding_generation"], "cleanup_receipt.binding_generation"
            ),
            acquisition_id=_construct_typed(AcquisitionId, obj["acquisition_id"], "cleanup_receipt.acquisition_id"),
            task_id=_construct_typed(TaskId, obj["task_id"], "cleanup_receipt.task_id"),
            attempt_id=_parse_attempt_id(obj["attempt_id"], "cleanup_receipt.attempt_id"),
            attempt_number=attempt_number,
            fencing_token=fencing_token,
            operation_id=_construct_optional_typed(OperationId, obj["operation_id"], "cleanup_receipt.operation_id"),
            shared_proof_kind=_require_literal(
                obj["shared_proof_kind"],
                _VALID_SHARED_PROOF_KINDS,
                "cleanup_receipt.shared_proof_kind",
            ),  # type: ignore[arg-type]
            shared_proof_ref=_require_text(obj["shared_proof_ref"], "cleanup_receipt.shared_proof_ref"),
            shared_proof_digest=_construct_typed(
                Digest, obj["shared_proof_digest"], "cleanup_receipt.shared_proof_digest"
            ),
            capacity_released_at=_require_timestamp(
                obj["capacity_released_at"], "cleanup_receipt.capacity_released_at"
            ),
            writers_quiescent_proof=WritersQuiescentProof.from_dict(obj["writers_quiescent_proof"]),
        )


# ---------------------------------------------------------------------------
# LocalResponsibilityRecord and nested frozen value objects (<= 32 KiB)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ResponsibilityIdentity:
    """Immutable identity section of ``responsibilities/<acquisition_id>.json``."""

    runtime_id: RuntimeId
    project_id: ProjectId
    shared_root: str
    machine_name: MachineName
    binding_generation: Incarnation
    task_id: TaskId
    group_name: GroupName | None
    attempt_id: AttemptId | None
    attempt_number: int | None
    fencing_token: FencingToken | None

    def __post_init__(self) -> None:
        _require_typed(self.runtime_id, RuntimeId, "identity.runtime_id")
        _require_typed(self.project_id, ProjectId, "identity.project_id")
        _validate_shared_root_str(self.shared_root, "identity.shared_root")
        _require_typed(self.machine_name, MachineName, "identity.machine_name")
        _require_typed(self.binding_generation, Incarnation, "identity.binding_generation")
        _require_typed(self.task_id, TaskId, "identity.task_id")
        _require_optional_typed(self.group_name, GroupName, "identity.group_name")
        _require_optional_typed(self.attempt_id, AttemptId, "identity.attempt_id")
        if self.attempt_number is not None:
            _require_int(self.attempt_number, "identity.attempt_number", min_value=1)
        _check_attempt_consistency(self.task_id, self.attempt_id, self.attempt_number, "identity")
        _require_optional_typed(self.fencing_token, FencingToken, "identity.fencing_token")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain JSON-compatible dictionary."""
        return {
            "runtime_id": self.runtime_id.value,
            "project_id": self.project_id.value,
            "shared_root": self.shared_root,
            "machine_name": self.machine_name.value,
            "binding_generation": self.binding_generation.value,
            "task_id": self.task_id.value,
            "group_name": None if self.group_name is None else self.group_name.value,
            "attempt_id": None if self.attempt_id is None else self.attempt_id.value,
            "attempt_number": self.attempt_number,
            "fencing_token": None if self.fencing_token is None else self.fencing_token.value,
        }

    @classmethod
    def from_dict(cls, data: object) -> ResponsibilityIdentity:
        """Strictly deserialize and validate ``ResponsibilityIdentity``."""
        obj = _require_exact_keys(data, _IDENTITY_KEYS, "identity")
        attempt_number = (
            None
            if obj["attempt_number"] is None
            else _require_int(obj["attempt_number"], "identity.attempt_number", min_value=1)
        )
        fencing_token = (
            None
            if obj["fencing_token"] is None
            else FencingToken(_require_int(obj["fencing_token"], "identity.fencing_token", min_value=1))
        )
        return cls(
            runtime_id=_construct_typed(RuntimeId, obj["runtime_id"], "identity.runtime_id"),
            project_id=_construct_typed(ProjectId, obj["project_id"], "identity.project_id"),
            shared_root=_validate_shared_root_str(obj["shared_root"], "identity.shared_root"),
            machine_name=_construct_typed(MachineName, obj["machine_name"], "identity.machine_name"),
            binding_generation=_construct_typed(Incarnation, obj["binding_generation"], "identity.binding_generation"),
            task_id=_construct_typed(TaskId, obj["task_id"], "identity.task_id"),
            group_name=_construct_optional_typed(GroupName, obj["group_name"], "identity.group_name"),
            attempt_id=_parse_attempt_id(obj["attempt_id"], "identity.attempt_id"),
            attempt_number=attempt_number,
            fencing_token=fencing_token,
        )


@dataclass(frozen=True, slots=True)
class ResponsibilityResources:
    """Lane resource allocation section of ``LocalResponsibilityRecord``."""

    lane: Lane
    gpu_ids: tuple[int, ...] | None
    cpu_slots: int | None
    admission_role: AdmissionRoleLiteral
    admitted_as_borrow: bool
    borrow_grant_id: str | None
    gpu_limit_gpus: int | None
    group_worker_set_epoch: int | None
    worker_state_epoch: int | None

    def __post_init__(self) -> None:
        checked_lane, checked_gpus, checked_cpus = _validate_lane_allocation(
            self.lane,
            self.gpu_ids,
            self.cpu_slots,
            "resources",
        )
        object.__setattr__(self, "lane", checked_lane)
        object.__setattr__(self, "gpu_ids", checked_gpus)
        object.__setattr__(self, "cpu_slots", checked_cpus)
        _require_literal(self.admission_role, _VALID_ADMISSION_ROLES, "resources.admission_role")
        _require_bool(self.admitted_as_borrow, "resources.admitted_as_borrow")
        if (self.admission_role == "borrow") != self.admitted_as_borrow:
            raise _fail(
                "admission_role_borrow_mismatch",
                f"resources: admission_role={self.admission_role!r} disagrees with "
                f"admitted_as_borrow={self.admitted_as_borrow}.",
            )
        _require_optional_id_str(self.borrow_grant_id, "resources.borrow_grant_id")
        if self.gpu_limit_gpus is not None:
            _require_int(self.gpu_limit_gpus, "resources.gpu_limit_gpus", min_value=0)
        if self.group_worker_set_epoch is not None:
            _require_int(self.group_worker_set_epoch, "resources.group_worker_set_epoch", min_value=0)
        if self.worker_state_epoch is not None:
            _require_int(self.worker_state_epoch, "resources.worker_state_epoch", min_value=0)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain JSON-compatible dictionary."""
        return {
            "lane": self.lane,
            "gpu_ids": None if self.gpu_ids is None else list(self.gpu_ids),
            "cpu_slots": self.cpu_slots,
            "admission_role": self.admission_role,
            "admitted_as_borrow": self.admitted_as_borrow,
            "borrow_grant_id": self.borrow_grant_id,
            "gpu_limit_gpus": self.gpu_limit_gpus,
            "group_worker_set_epoch": self.group_worker_set_epoch,
            "worker_state_epoch": self.worker_state_epoch,
        }

    @classmethod
    def from_dict(cls, data: object) -> ResponsibilityResources:
        """Strictly deserialize and validate ``ResponsibilityResources``."""
        obj = _require_exact_keys(data, _RESOURCES_KEYS, "resources")
        checked_lane, checked_gpus, checked_cpus = _validate_lane_allocation(
            obj["lane"],
            obj["gpu_ids"],
            obj["cpu_slots"],
            "resources",
        )
        gpu_limit = (
            None
            if obj["gpu_limit_gpus"] is None
            else _require_int(obj["gpu_limit_gpus"], "resources.gpu_limit_gpus", min_value=0)
        )
        group_epoch = (
            None
            if obj["group_worker_set_epoch"] is None
            else _require_int(obj["group_worker_set_epoch"], "resources.group_worker_set_epoch", min_value=0)
        )
        worker_epoch = (
            None
            if obj["worker_state_epoch"] is None
            else _require_int(obj["worker_state_epoch"], "resources.worker_state_epoch", min_value=0)
        )
        return cls(
            lane=checked_lane,
            gpu_ids=checked_gpus,
            cpu_slots=checked_cpus,
            admission_role=_require_literal(obj["admission_role"], _VALID_ADMISSION_ROLES, "resources.admission_role"),  # type: ignore[arg-type]
            admitted_as_borrow=_require_bool(obj["admitted_as_borrow"], "resources.admitted_as_borrow"),
            borrow_grant_id=_require_optional_id_str(obj["borrow_grant_id"], "resources.borrow_grant_id"),
            gpu_limit_gpus=gpu_limit,
            group_worker_set_epoch=group_epoch,
            worker_state_epoch=worker_epoch,
        )


@dataclass(frozen=True, slots=True)
class ResponsibilitySendGate:
    """Send-gate persistence fields for ``CommitClaim`` fencing."""

    tx_id: TxId | None = None
    executor_epoch: Epoch | None = None
    request_id: RequestId | None = None
    committed_at: str | None = None

    def __post_init__(self) -> None:
        _require_optional_typed(self.tx_id, TxId, "send_gate.tx_id")
        _require_optional_typed(self.executor_epoch, Epoch, "send_gate.executor_epoch")
        _require_optional_typed(self.request_id, RequestId, "send_gate.request_id")
        _require_optional_timestamp(self.committed_at, "send_gate.committed_at")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain JSON-compatible dictionary."""
        return {
            "tx_id": None if self.tx_id is None else self.tx_id.value,
            "executor_epoch": None if self.executor_epoch is None else self.executor_epoch.value,
            "request_id": None if self.request_id is None else self.request_id.value,
            "committed_at": self.committed_at,
        }

    @classmethod
    def from_dict(cls, data: object) -> ResponsibilitySendGate:
        """Strictly deserialize and validate ``ResponsibilitySendGate``."""
        obj = _require_exact_keys(data, _SEND_GATE_KEYS, "send_gate")
        executor_epoch = (
            None
            if obj["executor_epoch"] is None
            else Epoch(_require_int(obj["executor_epoch"], "send_gate.executor_epoch", min_value=0))
        )
        return cls(
            tx_id=_construct_optional_typed(TxId, obj["tx_id"], "send_gate.tx_id"),
            executor_epoch=executor_epoch,
            request_id=_construct_optional_typed(RequestId, obj["request_id"], "send_gate.request_id"),
            committed_at=_require_optional_timestamp(obj["committed_at"], "send_gate.committed_at"),
        )


@dataclass(frozen=True, slots=True)
class ResponsibilityExecution:
    """Execution, claimant, launch-gate, termination, and local-exit evidence fields."""

    launch_id: LaunchId | None = None
    launch_claimant: LaunchClaimant | None = None
    process_identity: ProcessIdentity | None = None
    process_created_at: str | None = None
    launch_unverifiable_intent_digest: Digest | None = None
    launch_unverifiable_reason: ReasonRef | None = None
    detached_historical: bool = False
    evidence_dir_created: bool = False
    termination_decision_id: str | None = None
    termination_reason: str | None = None
    termination_requested_at: str | None = None
    local_exited_at: str | None = None
    local_exit_proof: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        _require_optional_typed(self.launch_id, LaunchId, "execution.launch_id")
        _require_optional_typed(self.launch_claimant, LaunchClaimant, "execution.launch_claimant")
        _require_optional_typed(self.process_identity, ProcessIdentity, "execution.process_identity")
        _require_optional_timestamp(self.process_created_at, "execution.process_created_at")
        _require_optional_typed(
            self.launch_unverifiable_intent_digest, Digest, "execution.launch_unverifiable_intent_digest"
        )
        _require_optional_typed(self.launch_unverifiable_reason, ReasonRef, "execution.launch_unverifiable_reason")
        _require_bool(self.detached_historical, "execution.detached_historical")
        _require_bool(self.evidence_dir_created, "execution.evidence_dir_created")
        _require_optional_id_str(self.termination_decision_id, "execution.termination_decision_id")
        _require_optional_text(self.termination_reason, "execution.termination_reason")
        _require_optional_timestamp(self.termination_requested_at, "execution.termination_requested_at")
        _require_optional_timestamp(self.local_exited_at, "execution.local_exited_at")
        if self.local_exit_proof is not None:
            frozen = _freeze_json_mapping(self.local_exit_proof, "execution.local_exit_proof")
            object.__setattr__(self, "local_exit_proof", frozen)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain JSON-compatible dictionary."""
        return {
            "launch_id": None if self.launch_id is None else self.launch_id.value,
            "launch_claimant": None if self.launch_claimant is None else self.launch_claimant.to_mapping(),
            "process_identity": None if self.process_identity is None else self.process_identity.to_mapping(),
            "process_created_at": self.process_created_at,
            "launch_unverifiable_intent_digest": (
                None if self.launch_unverifiable_intent_digest is None else self.launch_unverifiable_intent_digest.value
            ),
            "launch_unverifiable_reason": (
                None if self.launch_unverifiable_reason is None else _reason_to_dict(self.launch_unverifiable_reason)
            ),
            "detached_historical": self.detached_historical,
            "evidence_dir_created": self.evidence_dir_created,
            "termination_decision_id": self.termination_decision_id,
            "termination_reason": self.termination_reason,
            "termination_requested_at": self.termination_requested_at,
            "local_exited_at": self.local_exited_at,
            "local_exit_proof": None if self.local_exit_proof is None else _thaw_json_value(self.local_exit_proof),
        }

    @classmethod
    def from_dict(cls, data: object) -> ResponsibilityExecution:
        """Strictly deserialize and validate ``ResponsibilityExecution``."""
        obj = _require_exact_keys(data, _EXECUTION_KEYS, "execution")
        claimant = (
            None
            if obj["launch_claimant"] is None
            else _launch_claimant_from_dict(obj["launch_claimant"], "execution.launch_claimant")
        )
        process_identity = (
            None
            if obj["process_identity"] is None
            else _process_identity_from_dict(obj["process_identity"], "execution.process_identity")
        )
        unverifiable_reason = (
            None
            if obj["launch_unverifiable_reason"] is None
            else _reason_from_dict(obj["launch_unverifiable_reason"], "execution.launch_unverifiable_reason")
        )
        local_exit_proof = (
            None
            if obj["local_exit_proof"] is None
            else _freeze_json_mapping(obj["local_exit_proof"], "execution.local_exit_proof")
        )
        return cls(
            launch_id=_construct_optional_typed(LaunchId, obj["launch_id"], "execution.launch_id"),
            launch_claimant=claimant,
            process_identity=process_identity,
            process_created_at=_require_optional_timestamp(obj["process_created_at"], "execution.process_created_at"),
            launch_unverifiable_intent_digest=_construct_optional_typed(
                Digest, obj["launch_unverifiable_intent_digest"], "execution.launch_unverifiable_intent_digest"
            ),
            launch_unverifiable_reason=unverifiable_reason,
            detached_historical=_require_bool(obj["detached_historical"], "execution.detached_historical"),
            evidence_dir_created=_require_bool(obj["evidence_dir_created"], "execution.evidence_dir_created"),
            termination_decision_id=_require_optional_id_str(
                obj["termination_decision_id"], "execution.termination_decision_id"
            ),
            termination_reason=_require_optional_text(obj["termination_reason"], "execution.termination_reason"),
            termination_requested_at=_require_optional_timestamp(
                obj["termination_requested_at"], "execution.termination_requested_at"
            ),
            local_exited_at=_require_optional_timestamp(obj["local_exited_at"], "execution.local_exited_at"),
            local_exit_proof=local_exit_proof,
        )


@dataclass(frozen=True, slots=True)
class ResponsibilitySettlement:
    """Shared-authority settlement proof fields."""

    shared_outcome: str | None = None
    shared_proof_kind: SharedProofKind | None = None
    shared_proof_ref: str | None = None
    shared_proof_digest: Digest | None = None
    shared_settled_at: str | None = None
    release_due_effect_id: str | None = None
    task_cleaned_tombstone: bool = False

    def __post_init__(self) -> None:
        _require_optional_text(self.shared_outcome, "settlement.shared_outcome", max_bytes=_MAX_OUTCOME_BYTES)
        if self.shared_proof_kind is not None:
            _require_literal(self.shared_proof_kind, _VALID_SHARED_PROOF_KINDS, "settlement.shared_proof_kind")
        _require_optional_text(self.shared_proof_ref, "settlement.shared_proof_ref")
        _require_optional_typed(self.shared_proof_digest, Digest, "settlement.shared_proof_digest")
        _require_optional_timestamp(self.shared_settled_at, "settlement.shared_settled_at")
        _require_optional_id_str(self.release_due_effect_id, "settlement.release_due_effect_id")
        _require_bool(self.task_cleaned_tombstone, "settlement.task_cleaned_tombstone")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain JSON-compatible dictionary."""
        return {
            "shared_outcome": self.shared_outcome,
            "shared_proof_kind": self.shared_proof_kind,
            "shared_proof_ref": self.shared_proof_ref,
            "shared_proof_digest": None if self.shared_proof_digest is None else self.shared_proof_digest.value,
            "shared_settled_at": self.shared_settled_at,
            "release_due_effect_id": self.release_due_effect_id,
            "task_cleaned_tombstone": self.task_cleaned_tombstone,
        }

    @classmethod
    def from_dict(cls, data: object) -> ResponsibilitySettlement:
        """Strictly deserialize and validate ``ResponsibilitySettlement``."""
        obj = _require_exact_keys(data, _SETTLEMENT_KEYS, "settlement")
        raw_kind = obj["shared_proof_kind"]
        proof_kind = (
            None
            if raw_kind is None
            else _require_literal(raw_kind, _VALID_SHARED_PROOF_KINDS, "settlement.shared_proof_kind")
        )
        return cls(
            shared_outcome=_require_optional_text(
                obj["shared_outcome"], "settlement.shared_outcome", max_bytes=_MAX_OUTCOME_BYTES
            ),
            shared_proof_kind=proof_kind,  # type: ignore[arg-type]
            shared_proof_ref=_require_optional_text(obj["shared_proof_ref"], "settlement.shared_proof_ref"),
            shared_proof_digest=_construct_optional_typed(
                Digest, obj["shared_proof_digest"], "settlement.shared_proof_digest"
            ),
            shared_settled_at=_require_optional_timestamp(obj["shared_settled_at"], "settlement.shared_settled_at"),
            release_due_effect_id=_require_optional_id_str(
                obj["release_due_effect_id"], "settlement.release_due_effect_id"
            ),
            task_cleaned_tombstone=_require_bool(obj["task_cleaned_tombstone"], "settlement.task_cleaned_tombstone"),
        )


@dataclass(frozen=True, slots=True)
class LocalResponsibilityRecord:
    """Single-file durable responsibility record (``schema_version=2``, ``<= 32 KiB``)."""

    schema_version: Literal[2]
    acquisition_id: AcquisitionId
    rev: int
    state: LocalResponsibilityState
    capacity_held: bool
    identity: ResponsibilityIdentity
    resources: ResponsibilityResources
    send_gate: ResponsibilitySendGate
    execution: ResponsibilityExecution
    settlement: ResponsibilitySettlement
    cleanup_receipt: CleanupReceipt | None
    created_at: str
    updated_at: str

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version, "responsibility")
        _require_typed(self.acquisition_id, AcquisitionId, "responsibility.acquisition_id")
        _require_int(self.rev, "responsibility.rev", min_value=1)
        if type(self.state) is not LocalResponsibilityState:
            raise _fail(
                "invalid_state",
                f"responsibility.state must be LocalResponsibilityState, got {type(self.state).__name__}.",
            )
        _require_bool(self.capacity_held, "responsibility.capacity_held")
        expected_held = self.state in CAPACITY_HELD_STATES
        if self.capacity_held != expected_held:
            raise _fail(
                "capacity_held_invariant_violated",
                f"state {self.state.value} requires capacity_held={expected_held}, got {self.capacity_held}.",
            )
        _require_typed(self.identity, ResponsibilityIdentity, "responsibility.identity")
        _require_typed(self.resources, ResponsibilityResources, "responsibility.resources")
        _require_typed(self.send_gate, ResponsibilitySendGate, "responsibility.send_gate")
        _require_typed(self.execution, ResponsibilityExecution, "responsibility.execution")
        _require_typed(self.settlement, ResponsibilitySettlement, "responsibility.settlement")
        _require_optional_typed(self.cleanup_receipt, CleanupReceipt, "responsibility.cleanup_receipt")
        if self.state is LocalResponsibilityState.CLEANUP_RECEIPT_ISSUED:
            if self.cleanup_receipt is None:
                raise _fail(
                    "missing_cleanup_receipt",
                    "state CLEANUP_RECEIPT_ISSUED requires a non-None cleanup_receipt.",
                )
            if self.capacity_held:
                raise _fail(
                    "capacity_held_invariant_violated",
                    "state CLEANUP_RECEIPT_ISSUED requires capacity_held=False.",
                )
        elif self.cleanup_receipt is not None:
            raise _fail(
                "unexpected_cleanup_receipt",
                f"cleanup_receipt is only permitted in CLEANUP_RECEIPT_ISSUED, got {self.state.value}.",
            )
        _require_timestamp(self.created_at, "responsibility.created_at")
        _require_timestamp(self.updated_at, "responsibility.updated_at")
        self._validate_state_invariants()
        _check_encoded_size(self.to_dict(), RESPONSIBILITY_RECORD_MAX_BYTES, "responsibility")

    def _validate_state_invariants(self) -> None:
        state = self.state
        identity = self.identity
        send_gate = self.send_gate
        execution = self.execution
        settlement = self.settlement

        has_no_send_gate = (
            send_gate.tx_id is None
            and send_gate.executor_epoch is None
            and send_gate.request_id is None
            and send_gate.committed_at is None
        )
        has_no_claim_identity = (
            identity.attempt_id is None and identity.attempt_number is None and identity.fencing_token is None
        )
        has_no_process_fields = execution.process_identity is None and execution.process_created_at is None
        has_no_unverifiable_fields = (
            execution.launch_unverifiable_intent_digest is None and execution.launch_unverifiable_reason is None
        )
        has_no_termination_fields = (
            execution.termination_decision_id is None
            and execution.termination_reason is None
            and execution.termination_requested_at is None
        )
        has_no_exit_fields = execution.local_exited_at is None and execution.local_exit_proof is None
        has_no_settled_proof_fields = (
            settlement.shared_outcome is None
            and settlement.shared_proof_kind is None
            and settlement.shared_proof_ref is None
            and settlement.shared_proof_digest is None
            and settlement.shared_settled_at is None
            and not settlement.task_cleaned_tombstone
        )
        has_no_settlement_fields = has_no_settled_proof_fields and settlement.release_due_effect_id is None
        has_no_execution_fields = (
            execution.launch_id is None
            and execution.launch_claimant is None
            and has_no_process_fields
            and has_no_unverifiable_fields
            and not execution.detached_historical
            and not execution.evidence_dir_created
            and has_no_termination_fields
            and has_no_exit_fields
        )

        if state is LocalResponsibilityState.RESERVED_UNSENT:
            if (
                not has_no_send_gate
                or not has_no_claim_identity
                or not has_no_execution_fields
                or not has_no_settlement_fields
            ):
                raise _fail(
                    "state_invariant_violated",
                    "state RESERVED_UNSENT forbids send_gate, claim identity, execution, and settlement fields.",
                )
            return

        if state is LocalResponsibilityState.MAY_HAVE_SENT:
            if (
                send_gate.tx_id is None
                or send_gate.executor_epoch is None
                or send_gate.request_id is None
                or send_gate.committed_at is None
            ):
                raise _fail(
                    "state_invariant_violated",
                    "state MAY_HAVE_SENT requires complete send_gate (tx_id, executor_epoch, request_id, committed_at).",
                )
            if not has_no_claim_identity or not has_no_execution_fields or not has_no_settlement_fields:
                raise _fail(
                    "state_invariant_violated",
                    "state MAY_HAVE_SENT forbids claim identity, execution, and settlement fields.",
                )
            return

        if identity.attempt_id is None or identity.attempt_number is None or identity.fencing_token is None:
            raise _fail(
                "state_invariant_violated",
                f"state {state.value} requires bound attempt_id, attempt_number, and fencing_token.",
            )

        if state is LocalResponsibilityState.AUTH_PENDING:
            if (
                not has_no_process_fields
                or not has_no_unverifiable_fields
                or execution.detached_historical
                or not has_no_termination_fields
                or not has_no_exit_fields
                or not has_no_settlement_fields
            ):
                raise _fail(
                    "state_invariant_violated",
                    "state AUTH_PENDING forbids process, launch_unverifiable, detached_historical, "
                    "termination, exit, and settlement fields.",
                )
            return

        if state is LocalResponsibilityState.LAUNCH_INTENT:
            if execution.launch_id is None and execution.launch_claimant is None:
                raise _fail(
                    "state_invariant_violated",
                    "state LAUNCH_INTENT requires execution.launch_id or execution.launch_claimant.",
                )
            if (
                not has_no_process_fields
                or not has_no_unverifiable_fields
                or execution.detached_historical
                or not has_no_termination_fields
                or not has_no_exit_fields
                or not has_no_settlement_fields
            ):
                raise _fail(
                    "state_invariant_violated",
                    "state LAUNCH_INTENT forbids process, launch_unverifiable, detached_historical, "
                    "termination, exit, and settlement fields.",
                )
            return

        if state is LocalResponsibilityState.LIVE:
            if execution.process_identity is None or execution.process_created_at is None:
                raise _fail(
                    "state_invariant_violated",
                    "state LIVE requires execution.process_identity and execution.process_created_at.",
                )
            if (
                not has_no_unverifiable_fields
                or not has_no_termination_fields
                or not has_no_exit_fields
                or not has_no_settlement_fields
            ):
                raise _fail(
                    "state_invariant_violated",
                    "state LIVE forbids launch_unverifiable, termination, exit, and settlement fields.",
                )
            return

        if state is LocalResponsibilityState.LAUNCH_UNVERIFIABLE:
            if execution.launch_unverifiable_intent_digest is None or execution.launch_unverifiable_reason is None:
                raise _fail(
                    "state_invariant_violated",
                    "state LAUNCH_UNVERIFIABLE requires execution.launch_unverifiable_intent_digest "
                    "and execution.launch_unverifiable_reason.",
                )
            if (
                not has_no_process_fields
                or execution.detached_historical
                or not has_no_termination_fields
                or not has_no_exit_fields
                or not has_no_settlement_fields
            ):
                raise _fail(
                    "state_invariant_violated",
                    "state LAUNCH_UNVERIFIABLE forbids process, detached_historical, "
                    "termination, exit, and settlement fields.",
                )
            return

        if state is LocalResponsibilityState.TERMINATING:
            if execution.termination_decision_id is None:
                raise _fail(
                    "state_invariant_violated",
                    "state TERMINATING requires execution.termination_decision_id.",
                )
            if (execution.process_identity is None) != (execution.process_created_at is None):
                raise _fail(
                    "state_invariant_violated",
                    "state TERMINATING requires process_identity and process_created_at to be set together.",
                )
            if not has_no_unverifiable_fields or not has_no_exit_fields or not has_no_settled_proof_fields:
                raise _fail(
                    "state_invariant_violated",
                    "state TERMINATING forbids launch_unverifiable, exit, and settled proof fields.",
                )
            return

        if state in CAPACITY_RELEASED_STATES:
            if execution.local_exit_proof is not None and "unstarted_closed" in execution.local_exit_proof:
                _validate_unstarted_exit_proof(execution.local_exit_proof, "execution.local_exit_proof")
                if not has_no_process_fields or not has_no_termination_fields or execution.detached_historical:
                    raise _fail(
                        "state_invariant_violated",
                        f"state {state.value} forbids pairing unstarted_closed proof with process history, "
                        "termination history, or detached_historical=True.",
                    )
            if execution.process_identity is not None and (
                not execution.local_exit_proof or "unstarted_closed" in execution.local_exit_proof
            ):
                raise _fail(
                    "state_invariant_violated",
                    f"state {state.value} with process_identity requires a non-empty local_exit_proof "
                    "without 'unstarted_closed'.",
                )

        if state is LocalResponsibilityState.EXIT_AWAITING_SHARED:
            if execution.local_exited_at is None or not execution.local_exit_proof:
                raise _fail(
                    "state_invariant_violated",
                    "state EXIT_AWAITING_SHARED requires execution.local_exited_at and non-empty "
                    "execution.local_exit_proof.",
                )
            if execution.process_identity is not None and execution.process_created_at is None:
                raise _fail(
                    "state_invariant_violated",
                    "state EXIT_AWAITING_SHARED with process_identity requires execution.process_created_at.",
                )
            if not has_no_unverifiable_fields or not has_no_settled_proof_fields:
                raise _fail(
                    "state_invariant_violated",
                    "state EXIT_AWAITING_SHARED forbids launch_unverifiable and settled proof fields.",
                )
            return

        if execution.local_exited_at is None:
            raise _fail(
                "state_invariant_violated",
                f"state {state.value} requires execution.local_exited_at.",
            )
        if execution.process_identity is not None and (
            execution.process_created_at is None or not execution.local_exit_proof
        ):
            raise _fail(
                "state_invariant_violated",
                f"state {state.value} with process_identity requires execution.process_created_at "
                "and non-empty execution.local_exit_proof.",
            )
        if not has_no_unverifiable_fields:
            raise _fail(
                "state_invariant_violated",
                f"state {state.value} forbids launch_unverifiable fields.",
            )
        if (
            settlement.shared_proof_kind is None
            or settlement.shared_proof_ref is None
            or settlement.shared_proof_digest is None
            or settlement.shared_settled_at is None
        ):
            raise _fail(
                "state_invariant_violated",
                f"state {state.value} requires shared_proof_kind, shared_proof_ref, "
                "shared_proof_digest, and shared_settled_at.",
            )
        if state is LocalResponsibilityState.CLEANUP_RECEIPT_ISSUED:
            assert self.cleanup_receipt is not None
            _validate_receipt_against_record(self, self.cleanup_receipt)

    @property
    def tier(self) -> ResponsibilityTier:
        """Classify this record into ``HOT``, ``DRAIN_SHARED``, or ``CLEANUP``."""
        if self.state in CAPACITY_HELD_STATES:
            return "HOT"
        if self.state is LocalResponsibilityState.EXIT_AWAITING_SHARED:
            return "DRAIN_SHARED"
        return "CLEANUP"

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain JSON-compatible dictionary."""
        return {
            "schema_version": self.schema_version,
            "acquisition_id": self.acquisition_id.value,
            "rev": self.rev,
            "state": self.state.value,
            "capacity_held": self.capacity_held,
            "identity": self.identity.to_dict(),
            "resources": self.resources.to_dict(),
            "send_gate": self.send_gate.to_dict(),
            "execution": self.execution.to_dict(),
            "settlement": self.settlement.to_dict(),
            "cleanup_receipt": None if self.cleanup_receipt is None else self.cleanup_receipt.to_dict(),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(
        cls,
        data: object,
        *,
        expected_acquisition_id: AcquisitionId | None = None,
    ) -> LocalResponsibilityRecord:
        """Strictly deserialize and validate ``LocalResponsibilityRecord``."""
        obj = _require_exact_keys(data, _RECORD_KEYS, "responsibility")
        if expected_acquisition_id is not None:
            _require_typed(expected_acquisition_id, AcquisitionId, "expected_acquisition_id")
        schema_version = _require_schema_version(obj["schema_version"], "responsibility")
        acquisition_id = _construct_typed(AcquisitionId, obj["acquisition_id"], "responsibility.acquisition_id")
        if expected_acquisition_id is not None and acquisition_id != expected_acquisition_id:
            raise _fail(
                "acquisition_id_mismatch",
                f"Expected acquisition_id {expected_acquisition_id.value}, got {acquisition_id.value}.",
            )
        raw_state = obj["state"]
        if type(raw_state) is not str:
            raise _fail("invalid_state", f"responsibility.state must be str, got {type(raw_state).__name__}.")
        try:
            state = LocalResponsibilityState(raw_state)
        except ValueError as exc:
            raise _fail("invalid_state", f"Unknown LocalResponsibilityState: {raw_state!r}.") from exc

        cleanup_receipt = None if obj["cleanup_receipt"] is None else CleanupReceipt.from_dict(obj["cleanup_receipt"])
        return cls(
            schema_version=schema_version,  # type: ignore[arg-type]
            acquisition_id=acquisition_id,
            rev=_require_int(obj["rev"], "responsibility.rev", min_value=1),
            state=state,
            capacity_held=_require_bool(obj["capacity_held"], "responsibility.capacity_held"),
            identity=ResponsibilityIdentity.from_dict(obj["identity"]),
            resources=ResponsibilityResources.from_dict(obj["resources"]),
            send_gate=ResponsibilitySendGate.from_dict(obj["send_gate"]),
            execution=ResponsibilityExecution.from_dict(obj["execution"]),
            settlement=ResponsibilitySettlement.from_dict(obj["settlement"]),
            cleanup_receipt=cleanup_receipt,
            created_at=_require_timestamp(obj["created_at"], "responsibility.created_at"),
            updated_at=_require_timestamp(obj["updated_at"], "responsibility.updated_at"),
        )


# ---------------------------------------------------------------------------
# Supporting pure value types
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ReservationMatch:
    """Identity and allocation match predicate for ``release_unprepared_offer``."""

    project_id: ProjectId
    binding_generation: Incarnation
    task_id: TaskId
    lane: Lane
    gpu_ids: tuple[int, ...] | None = None
    cpu_slots: int | None = None

    def __post_init__(self) -> None:
        _require_typed(self.project_id, ProjectId, "reservation_match.project_id")
        _require_typed(self.binding_generation, Incarnation, "reservation_match.binding_generation")
        _require_typed(self.task_id, TaskId, "reservation_match.task_id")
        checked_lane, checked_gpus, checked_cpus = _validate_lane_allocation(
            self.lane,
            self.gpu_ids,
            self.cpu_slots,
            "reservation_match",
        )
        object.__setattr__(self, "lane", checked_lane)
        object.__setattr__(self, "gpu_ids", checked_gpus)
        object.__setattr__(self, "cpu_slots", checked_cpus)

    def matches(self, record: LocalResponsibilityRecord) -> bool:
        """Return True iff ``record`` matches this reservation identity and lane allocation."""
        _require_typed(record, LocalResponsibilityRecord, "record")
        return (
            record.identity.project_id == self.project_id
            and record.identity.binding_generation == self.binding_generation
            and record.identity.task_id == self.task_id
            and record.resources.lane == self.lane
            and record.resources.gpu_ids == self.gpu_ids
            and record.resources.cpu_slots == self.cpu_slots
        )


@dataclass(frozen=True, slots=True)
class CpuLanePolicy:
    """Versioned machine CPU lane capacity policy (``cpu-policy.json``, ``schema_version=2``)."""

    schema_version: Literal[2] = RESPONSIBILITY_SCHEMA_VERSION
    capacity: int = 1
    revision: Revision = Revision(1)

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version, "cpu_lane_policy")
        _require_int(self.capacity, "cpu_lane_policy.capacity", min_value=0)
        _require_typed(self.revision, Revision, "cpu_lane_policy.revision")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain JSON-compatible dictionary."""
        return {
            "schema_version": self.schema_version,
            "capacity": self.capacity,
            "revision": self.revision.value,
        }

    @classmethod
    def from_dict(cls, data: object) -> CpuLanePolicy:
        """Strictly deserialize and validate ``CpuLanePolicy``."""
        obj = _require_exact_keys(data, _CPU_LANE_POLICY_KEYS, "cpu_lane_policy")
        schema_version = _require_schema_version(obj["schema_version"], "cpu_lane_policy")
        capacity = _require_int(obj["capacity"], "cpu_lane_policy.capacity", min_value=0)
        revision = Revision(_require_int(obj["revision"], "cpu_lane_policy.revision", min_value=0))
        return cls(
            schema_version=schema_version,  # type: ignore[arg-type]
            capacity=capacity,
            revision=revision,
        )


@dataclass(frozen=True, slots=True)
class BorrowGrant:
    """Single-round, single-use authorization token for borrow-lane admission."""

    grant_id: str
    project_id: ProjectId
    task_id: TaskId
    capacity_digest: Digest
    registry_revision: Revision
    expires_mono: float
    lane: Lane
    gpu_ids: tuple[int, ...] | None = None
    cpu_slots: int | None = None

    def __post_init__(self) -> None:
        _require_id_str(self.grant_id, "borrow_grant.grant_id")
        _require_typed(self.project_id, ProjectId, "borrow_grant.project_id")
        _require_typed(self.task_id, TaskId, "borrow_grant.task_id")
        _require_typed(self.capacity_digest, Digest, "borrow_grant.capacity_digest")
        _require_typed(self.registry_revision, Revision, "borrow_grant.registry_revision")
        try:
            expires = require_finite_float(self.expires_mono, "borrow_grant.expires_mono", min_value=0.0)
        except ValidationError as exc:
            raise _fail("invalid_expires_mono", exc.message) from exc
        object.__setattr__(self, "expires_mono", expires)
        checked_lane, checked_gpus, checked_cpus = _validate_lane_allocation(
            self.lane,
            self.gpu_ids,
            self.cpu_slots,
            "borrow_grant",
        )
        object.__setattr__(self, "lane", checked_lane)
        object.__setattr__(self, "gpu_ids", checked_gpus)
        object.__setattr__(self, "cpu_slots", checked_cpus)


@dataclass(frozen=True, slots=True)
class ExternalVramSnapshot:
    """Immutable snapshot of out-of-lock NVML external VRAM accounting."""

    per_gpu_external_mib: Mapping[int, int]
    accounting_mode: Literal["process_level", "device_fallback", "unavailable"]
    excluded_idle_gpu_ids: tuple[int, ...] = ()
    excluded_reasons: Mapping[int, str] = MappingProxyType({})
    observed_at: str | None = None
    status: Literal["ok", "partial", "unavailable"] = "ok"

    def __post_init__(self) -> None:
        if not isinstance(self.per_gpu_external_mib, Mapping):
            raise _fail(
                "invalid_external_vram",
                f"per_gpu_external_mib must be a mapping, got {type(self.per_gpu_external_mib).__name__}.",
            )
        copied_vram: dict[int, int] = {}
        for gpu_id, mib in self.per_gpu_external_mib.items():
            gid = _require_int(gpu_id, "external_vram.gpu_id", min_value=0)
            used = _require_int(mib, "external_vram.mib", min_value=0)
            copied_vram[gid] = used
        object.__setattr__(self, "per_gpu_external_mib", MappingProxyType(copied_vram))
        _require_literal(
            self.accounting_mode,
            frozenset({"process_level", "device_fallback", "unavailable"}),
            "external_vram.accounting_mode",
        )
        if type(self.excluded_idle_gpu_ids) not in (list, tuple):
            raise _fail("invalid_external_vram", "excluded_idle_gpu_ids must be a tuple/list of ints.")
        try:
            excluded_gpus = canonical_gpu_ids(self.excluded_idle_gpu_ids, allow_empty=True)
        except ValidationError as exc:
            raise _fail("invalid_gpu_ids", f"external_vram.excluded_idle_gpu_ids: {exc.message}") from exc
        object.__setattr__(self, "excluded_idle_gpu_ids", excluded_gpus)
        if not isinstance(self.excluded_reasons, Mapping):
            raise _fail("invalid_external_vram", "excluded_reasons must be a mapping.")
        copied_reasons: dict[int, str] = {}
        for gpu_id, reason in self.excluded_reasons.items():
            gid = _require_int(gpu_id, "external_vram.excluded_reasons.gpu_id", min_value=0)
            copied_reasons[gid] = _require_text(reason, "external_vram.excluded_reasons.reason")
        object.__setattr__(self, "excluded_reasons", MappingProxyType(copied_reasons))
        _require_optional_timestamp(self.observed_at, "external_vram.observed_at")
        _require_literal(self.status, frozenset({"ok", "partial", "unavailable"}), "external_vram.status")


@dataclass(frozen=True, slots=True)
class HandoffFenceSnapshot:
    """Thread-safe O(1) snapshot supplied to ``T_go`` Check 3."""

    membership_rev: int
    pending_count: int

    def __post_init__(self) -> None:
        _require_int(self.membership_rev, "handoff_fence.membership_rev", min_value=0)
        _require_int(self.pending_count, "handoff_fence.pending_count", min_value=0)


@dataclass(frozen=True, slots=True)
class OccupancySnapshot:
    """Immutable view of current machine GPU/CPU occupancy and ledger counts."""

    held_gpu_ids: frozenset[int]
    held_cpu_slots: int
    held_record_count: int
    drain_shared_count: int
    cleanup_count: int
    total_record_count: int
    backpressure_active: bool
    capacity_uncertain: bool
    census_complete: bool
    per_project_held_gpu_ids: Mapping[ProjectId, frozenset[int]] = MappingProxyType({})
    per_project_held_cpu_slots: Mapping[ProjectId, int] = MappingProxyType({})

    def __post_init__(self) -> None:
        if not isinstance(self.held_gpu_ids, (set, frozenset)):
            raise _fail("invalid_occupancy", "held_gpu_ids must be a set or frozenset of ints.")
        held_gpus = frozenset(_require_int(g, "occupancy.held_gpu_id", min_value=0) for g in self.held_gpu_ids)
        object.__setattr__(self, "held_gpu_ids", held_gpus)
        _require_int(self.held_cpu_slots, "occupancy.held_cpu_slots", min_value=0)
        _require_int(self.held_record_count, "occupancy.held_record_count", min_value=0)
        _require_int(self.drain_shared_count, "occupancy.drain_shared_count", min_value=0)
        _require_int(self.cleanup_count, "occupancy.cleanup_count", min_value=0)
        _require_int(self.total_record_count, "occupancy.total_record_count", min_value=0)
        _require_bool(self.backpressure_active, "occupancy.backpressure_active")
        _require_bool(self.capacity_uncertain, "occupancy.capacity_uncertain")
        _require_bool(self.census_complete, "occupancy.census_complete")
        if not isinstance(self.per_project_held_gpu_ids, Mapping):
            raise _fail("invalid_occupancy", "per_project_held_gpu_ids must be a mapping.")
        proj_gpus: dict[ProjectId, frozenset[int]] = {}
        for proj_id, gids in self.per_project_held_gpu_ids.items():
            _require_typed(proj_id, ProjectId, "occupancy.per_project_held_gpu_ids.key")
            if not isinstance(gids, (set, frozenset)):
                raise _fail("invalid_occupancy", "per_project_held_gpu_ids values must be sets/frozensets.")
            proj_gpus[proj_id] = frozenset(
                _require_int(g, "occupancy.per_project_held_gpu_id", min_value=0) for g in gids
            )
        object.__setattr__(self, "per_project_held_gpu_ids", MappingProxyType(proj_gpus))
        if not isinstance(self.per_project_held_cpu_slots, Mapping):
            raise _fail("invalid_occupancy", "per_project_held_cpu_slots must be a mapping.")
        proj_cpus: dict[ProjectId, int] = {}
        for proj_id, slots in self.per_project_held_cpu_slots.items():
            _require_typed(proj_id, ProjectId, "occupancy.per_project_held_cpu_slots.key")
            proj_cpus[proj_id] = _require_int(slots, "occupancy.per_project_held_cpu_slots.value", min_value=0)
        object.__setattr__(self, "per_project_held_cpu_slots", MappingProxyType(proj_cpus))


@dataclass(frozen=True, slots=True)
class CensusSummary:
    """Summary metrics from a cold-start or read-only responsibility census."""

    census_complete: bool
    total_records: int
    hot_count: int
    drain_shared_count: int
    cleanup_count: int
    corrupt_files: tuple[str, ...]
    backpressure_active: bool
    capacity_uncertain: bool

    def __post_init__(self) -> None:
        _require_bool(self.census_complete, "census_summary.census_complete")
        _require_int(self.total_records, "census_summary.total_records", min_value=0)
        _require_int(self.hot_count, "census_summary.hot_count", min_value=0)
        _require_int(self.drain_shared_count, "census_summary.drain_shared_count", min_value=0)
        _require_int(self.cleanup_count, "census_summary.cleanup_count", min_value=0)
        if type(self.corrupt_files) is not tuple:
            raise _fail("invalid_census_summary", "corrupt_files must be a tuple of str.")
        for name in self.corrupt_files:
            _require_text(name, "census_summary.corrupt_files[]")
        _require_bool(self.backpressure_active, "census_summary.backpressure_active")
        _require_bool(self.capacity_uncertain, "census_summary.capacity_uncertain")


@dataclass(frozen=True, slots=True)
class CensusSnapshot:
    """Side-effect-free single-scan census shared across ledger and supervisor."""

    summary: CensusSummary
    records: tuple[LocalResponsibilityRecord, ...]
    occupancy: OccupancySnapshot

    def __post_init__(self) -> None:
        _require_typed(self.summary, CensusSummary, "census_snapshot.summary")
        if type(self.records) is not tuple:
            raise _fail("invalid_census_snapshot", "records must be a tuple of LocalResponsibilityRecord.")
        for rec in self.records:
            _require_typed(rec, LocalResponsibilityRecord, "census_snapshot.records[]")
        _require_typed(self.occupancy, OccupancySnapshot, "census_snapshot.occupancy")


# ---------------------------------------------------------------------------
# All 13 ResponsibilityTransition variants and pure state-machine validator
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MarkClaimCommitted:
    """(1) ``MAY_HAVE_SENT -> AUTH_PENDING`` after ``CommitClaim`` commits."""

    attempt_id: AttemptId
    attempt_number: int
    fencing_token: FencingToken
    claim_tx_id: TxId

    def __post_init__(self) -> None:
        _require_typed(self.attempt_id, AttemptId, "MarkClaimCommitted.attempt_id")
        _require_int(self.attempt_number, "MarkClaimCommitted.attempt_number", min_value=1)
        if self.attempt_id.attempt_number != self.attempt_number:
            raise _fail(
                "attempt_number_mismatch",
                "MarkClaimCommitted.attempt_number must match attempt_id.attempt_number.",
            )
        _require_typed(self.fencing_token, FencingToken, "MarkClaimCommitted.fencing_token")
        _require_typed(self.claim_tx_id, TxId, "MarkClaimCommitted.claim_tx_id")


@dataclass(frozen=True, slots=True)
class MarkClaimProvenNoEffect:
    """(2) ``MAY_HAVE_SENT -> UNLINK`` after proven no-effect rejection."""

    tx_id: TxId
    reconcile_proof: Mapping[str, Any]

    def __post_init__(self) -> None:
        _require_typed(self.tx_id, TxId, "MarkClaimProvenNoEffect.tx_id")
        frozen = _freeze_json_mapping(
            self.reconcile_proof,
            "MarkClaimProvenNoEffect.reconcile_proof",
            require_non_empty=True,
        )
        object.__setattr__(self, "reconcile_proof", frozen)


@dataclass(frozen=True, slots=True)
class SettleTombstonedMayHaveSent:
    """(2b) ``MAY_HAVE_SENT -> UNLINK`` after verified ``TASK_CLEANED`` tombstone proof.

    Distinct from ``MarkClaimProvenNoEffect``: requires durable tombstone proof,
    unchanged acquisition/send-gate identity, matching responsibility rev, and
    zero execution evidence remaining on disk.
    """

    acquisition_id: AcquisitionId
    task_id: TaskId
    tx_id: TxId
    expected_rev: int
    tombstone_proof_ref: str
    tombstone_proof_digest: Digest
    reconcile_input_digest: Digest
    zero_evidence_verified: bool

    def __post_init__(self) -> None:
        _require_typed(self.acquisition_id, AcquisitionId, "SettleTombstonedMayHaveSent.acquisition_id")
        _require_typed(self.task_id, TaskId, "SettleTombstonedMayHaveSent.task_id")
        _require_typed(self.tx_id, TxId, "SettleTombstonedMayHaveSent.tx_id")
        _require_int(self.expected_rev, "SettleTombstonedMayHaveSent.expected_rev", min_value=1)
        _require_text(self.tombstone_proof_ref, "SettleTombstonedMayHaveSent.tombstone_proof_ref")
        _require_typed(self.tombstone_proof_digest, Digest, "SettleTombstonedMayHaveSent.tombstone_proof_digest")
        _require_typed(self.reconcile_input_digest, Digest, "SettleTombstonedMayHaveSent.reconcile_input_digest")
        _require_bool(self.zero_evidence_verified, "SettleTombstonedMayHaveSent.zero_evidence_verified")


@dataclass(frozen=True, slots=True)
class MarkLaunchAuthorized:
    """(3) ``AUTH_PENDING -> LAUNCH_INTENT`` after ``AuthorizeLaunch`` commits."""

    launch_id: LaunchId
    evidence_dir_created: bool

    def __post_init__(self) -> None:
        _require_typed(self.launch_id, LaunchId, "MarkLaunchAuthorized.launch_id")
        _require_bool(self.evidence_dir_created, "MarkLaunchAuthorized.evidence_dir_created")


@dataclass(frozen=True, slots=True)
class MarkLaunchPending:
    """(4) ``AUTH_PENDING | LAUNCH_INTENT -> LAUNCH_INTENT`` binding unique claimant."""

    claimant: LaunchClaimant

    def __post_init__(self) -> None:
        _require_typed(self.claimant, LaunchClaimant, "MarkLaunchPending.claimant")


@dataclass(frozen=True, slots=True)
class MarkLive:
    """(5) ``LAUNCH_INTENT -> LIVE`` once process registration is verified."""

    process_identity: ProcessIdentity
    process_created_at: str

    def __post_init__(self) -> None:
        _require_typed(self.process_identity, ProcessIdentity, "MarkLive.process_identity")
        _require_timestamp(self.process_created_at, "MarkLive.process_created_at")


@dataclass(frozen=True, slots=True)
class MarkLaunchUnverifiable:
    """(6) ``LAUNCH_INTENT -> LAUNCH_UNVERIFIABLE`` (holds capacity; no auto-exit)."""

    intent_digest: Digest
    reason: ReasonRef

    def __post_init__(self) -> None:
        _require_typed(self.intent_digest, Digest, "MarkLaunchUnverifiable.intent_digest")
        _require_typed(self.reason, ReasonRef, "MarkLaunchUnverifiable.reason")


@dataclass(frozen=True, slots=True)
class MarkDetachedHistorical:
    """(7) ``LIVE -> LIVE`` marking an attempt superseded on the shared side."""

    supersede_tx_id: TxId

    def __post_init__(self) -> None:
        _require_typed(self.supersede_tx_id, TxId, "MarkDetachedHistorical.supersede_tx_id")


@dataclass(frozen=True, slots=True)
class MarkTerminating:
    """(8) ``AUTH_PENDING | LAUNCH_INTENT | LIVE -> TERMINATING``."""

    decision_id: str
    cause: str
    release_due_effect_id: str | None = None

    def __post_init__(self) -> None:
        _require_id_str(self.decision_id, "MarkTerminating.decision_id")
        _require_text(self.cause, "MarkTerminating.cause")
        _require_optional_id_str(self.release_due_effect_id, "MarkTerminating.release_due_effect_id")


@dataclass(frozen=True, slots=True)
class MarkLocalExited:
    """(9) ``LAUNCH_INTENT | LIVE | TERMINATING -> EXIT_AWAITING_SHARED`` (releases capacity)."""

    exit_proof: Mapping[str, Any]
    reason: ReasonRef

    def __post_init__(self) -> None:
        frozen = _freeze_json_mapping(self.exit_proof, "MarkLocalExited.exit_proof", require_non_empty=True)
        _reject_unstarted_exit_proof(frozen, "MarkLocalExited.exit_proof")
        object.__setattr__(self, "exit_proof", frozen)
        _require_typed(self.reason, ReasonRef, "MarkLocalExited.reason")


@dataclass(frozen=True, slots=True)
class MarkUnstartedClosed:
    """(10) ``AUTH_PENDING | LAUNCH_INTENT -> EXIT_AWAITING_SHARED | SHARED_SETTLED`` (releases capacity)."""

    aborted_digest: Digest | None
    shared_settled: bool
    shared_proof_ref: str | None = None
    shared_proof_kind: SharedProofKind | None = None
    shared_proof_digest: Digest | None = None
    shared_outcome: str | None = None

    def __post_init__(self) -> None:
        _require_optional_typed(self.aborted_digest, Digest, "MarkUnstartedClosed.aborted_digest")
        _require_bool(self.shared_settled, "MarkUnstartedClosed.shared_settled")
        _require_optional_text(self.shared_proof_ref, "MarkUnstartedClosed.shared_proof_ref")
        if self.shared_proof_kind is not None:
            _require_literal(self.shared_proof_kind, _VALID_SHARED_PROOF_KINDS, "MarkUnstartedClosed.shared_proof_kind")
        _require_optional_typed(self.shared_proof_digest, Digest, "MarkUnstartedClosed.shared_proof_digest")
        _require_optional_text(self.shared_outcome, "MarkUnstartedClosed.shared_outcome", max_bytes=_MAX_OUTCOME_BYTES)
        if self.shared_settled and self.shared_proof_ref is None:
            raise _fail(
                "missing_shared_proof_ref",
                "MarkUnstartedClosed(shared_settled=True) requires shared_proof_ref.",
            )
        if self.shared_settled and self.shared_proof_digest is None:
            raise _fail(
                "missing_shared_proof_digest",
                "MarkUnstartedClosed(shared_settled=True) requires shared_proof_digest.",
            )


@dataclass(frozen=True, slots=True)
class MarkSharedSettled:
    """(11) Strictly ``EXIT_AWAITING_SHARED -> SHARED_SETTLED``."""

    shared_outcome: str
    shared_proof_kind: SharedProofKind
    shared_proof_ref: str
    shared_proof_digest: Digest
    release_due_effect_id: str | None = None
    task_cleaned_tombstone: bool = False

    def __post_init__(self) -> None:
        _require_text(self.shared_outcome, "MarkSharedSettled.shared_outcome", max_bytes=_MAX_OUTCOME_BYTES)
        _require_literal(self.shared_proof_kind, _VALID_SHARED_PROOF_KINDS, "MarkSharedSettled.shared_proof_kind")
        _require_text(self.shared_proof_ref, "MarkSharedSettled.shared_proof_ref")
        _require_typed(self.shared_proof_digest, Digest, "MarkSharedSettled.shared_proof_digest")
        _require_optional_id_str(self.release_due_effect_id, "MarkSharedSettled.release_due_effect_id")
        _require_bool(self.task_cleaned_tombstone, "MarkSharedSettled.task_cleaned_tombstone")


@dataclass(frozen=True, slots=True)
class IssueCleanupReceipt:
    """(12) Strictly ``SHARED_SETTLED -> CLEANUP_RECEIPT_ISSUED``."""

    receipt: CleanupReceipt

    def __post_init__(self) -> None:
        _require_typed(self.receipt, CleanupReceipt, "IssueCleanupReceipt.receipt")


@dataclass(frozen=True, slots=True)
class RetireResponsibility:
    """(13) ``CLEANUP_RECEIPT_ISSUED -> UNLINK`` after receipt ID/digest verification."""

    receipt_id: str
    receipt_digest: Digest

    def __post_init__(self) -> None:
        _require_id_str(self.receipt_id, "RetireResponsibility.receipt_id")
        _require_typed(self.receipt_digest, Digest, "RetireResponsibility.receipt_digest")


ResponsibilityTransition = (
    MarkClaimCommitted
    | MarkClaimProvenNoEffect
    | SettleTombstonedMayHaveSent
    | MarkLaunchAuthorized
    | MarkLaunchPending
    | MarkLive
    | MarkLaunchUnverifiable
    | MarkDetachedHistorical
    | MarkTerminating
    | MarkLocalExited
    | MarkUnstartedClosed
    | MarkSharedSettled
    | IssueCleanupReceipt
    | RetireResponsibility
)

_CAP_MUTATE: Final[PrincipalCapabilities] = PrincipalCapabilities.MUTATE_CAPACITY
_CAP_TERMINATING: Final[PrincipalCapabilities] = (
    PrincipalCapabilities.MUTATE_CAPACITY | PrincipalCapabilities.SEND_SIGNAL
)
_CAP_SETTLE: Final[PrincipalCapabilities] = (
    PrincipalCapabilities.MUTATE_CAPACITY | PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP
)
_CAP_RECEIPT: Final[PrincipalCapabilities] = PrincipalCapabilities.CLEANUP_RECEIPT
_CAP_RETIRE: Final[PrincipalCapabilities] = (
    PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP | PrincipalCapabilities.CLEANUP_RECEIPT
)


def _require_capabilities(
    granted: PrincipalCapabilities,
    required: PrincipalCapabilities,
    transition_name: str,
) -> None:
    if (granted.value & required.value) != required.value:
        raise _fail(
            "capability_denied",
            f"Transition {transition_name} requires capabilities {required!r}, got {granted!r}.",
            details={"transition": transition_name, "required": required.value, "granted": granted.value},
        )


def _require_source_state(
    actual: LocalResponsibilityState,
    allowed: frozenset[LocalResponsibilityState],
    transition_name: str,
) -> None:
    if actual not in allowed:
        expected = ", ".join(sorted(s.value for s in allowed))
        raise _fail(
            "illegal_state_transition",
            f"Transition {transition_name} not allowed from {actual.value} (allowed: {expected}).",
            details={"transition": transition_name, "from_state": actual.value},
        )


def _validate_claimant_against_record(record: LocalResponsibilityRecord, claimant: LaunchClaimant) -> None:
    identity = record.identity
    if claimant.runtime_id != identity.runtime_id:
        raise _fail("claimant_identity_mismatch", "LaunchClaimant.runtime_id does not match record.")
    if claimant.project_id != identity.project_id:
        raise _fail("claimant_identity_mismatch", "LaunchClaimant.project_id does not match record.")
    if claimant.binding_gen != identity.binding_generation:
        raise _fail("claimant_identity_mismatch", "LaunchClaimant.binding_gen does not match record.")
    if claimant.acquisition_id != record.acquisition_id:
        raise _fail("claimant_identity_mismatch", "LaunchClaimant.acquisition_id does not match record.")
    if claimant.attempt_id.task_id != identity.task_id:
        raise _fail("claimant_identity_mismatch", "LaunchClaimant.attempt_id.task_id does not match record.")
    if identity.attempt_id is not None and claimant.attempt_id != identity.attempt_id:
        raise _fail("claimant_identity_mismatch", "LaunchClaimant.attempt_id does not match record.")
    if identity.fencing_token is not None and claimant.fencing_token != identity.fencing_token:
        raise _fail("claimant_identity_mismatch", "LaunchClaimant.fencing_token does not match record.")
    if record.execution.launch_id is not None and claimant.launch_id != record.execution.launch_id:
        raise _fail("claimant_identity_mismatch", "LaunchClaimant.launch_id does not match record.")
    if record.execution.launch_claimant is not None and record.execution.launch_claimant != claimant:
        raise _fail(
            "launch_claimant_conflict",
            "MarkLaunchPending rejected: a different LaunchClaimant is already bound to this responsibility.",
        )


def _validate_receipt_against_record(record: LocalResponsibilityRecord, receipt: CleanupReceipt) -> None:
    identity = record.identity
    if receipt.acquisition_id != record.acquisition_id:
        raise _fail("receipt_identity_mismatch", "CleanupReceipt.acquisition_id does not match record.")
    if receipt.runtime_id != identity.runtime_id:
        raise _fail("receipt_identity_mismatch", "CleanupReceipt.runtime_id does not match record.")
    if receipt.project_id != identity.project_id:
        raise _fail("receipt_identity_mismatch", "CleanupReceipt.project_id does not match record.")
    if receipt.binding_generation != identity.binding_generation:
        raise _fail("receipt_identity_mismatch", "CleanupReceipt.binding_generation does not match record.")
    if receipt.task_id != identity.task_id:
        raise _fail("receipt_identity_mismatch", "CleanupReceipt.task_id does not match record.")
    if receipt.attempt_id != identity.attempt_id:
        raise _fail("receipt_identity_mismatch", "CleanupReceipt.attempt_id does not match record.")
    if receipt.attempt_number != identity.attempt_number:
        raise _fail("receipt_identity_mismatch", "CleanupReceipt.attempt_number does not match record.")
    if receipt.fencing_token != identity.fencing_token:
        raise _fail("receipt_identity_mismatch", "CleanupReceipt.fencing_token does not match record.")
    if not receipt.writers_quiescent_proof.is_quiescent:
        raise _fail(
            "writers_not_quiescent",
            "CleanupReceipt requires all writers_quiescent_proof verification flags to be True.",
        )


def validate_and_apply_transition(
    record: LocalResponsibilityRecord,
    transition: ResponsibilityTransition,
    *,
    capabilities: PrincipalCapabilities,
    updated_at: str,
) -> LocalResponsibilityRecord | None:
    """Validate capability, state edge, and invariants; return next record or ``None`` for unlink.

    Raises ``ResponsibilityTransitionError`` with zero side effects on any violation.
    """
    _require_typed(record, LocalResponsibilityRecord, "record")
    _require_typed(capabilities, PrincipalCapabilities, "capabilities")
    checked_updated_at = _require_timestamp(updated_at, "updated_at")
    current = record.state
    next_rev = record.rev + 1

    if type(transition) is MarkClaimCommitted:
        _require_capabilities(capabilities, _CAP_MUTATE, "MarkClaimCommitted")
        if current is LocalResponsibilityState.LAUNCH_UNVERIFIABLE:
            raise _fail("launch_unverifiable_locked", "No automatic transition may leave LAUNCH_UNVERIFIABLE.")
        _require_source_state(current, frozenset({LocalResponsibilityState.MAY_HAVE_SENT}), "MarkClaimCommitted")
        if transition.attempt_id.task_id != record.identity.task_id:
            raise _fail("attempt_task_mismatch", "MarkClaimCommitted.attempt_id.task_id does not match record.")
        if record.send_gate.tx_id is not None and record.send_gate.tx_id != transition.claim_tx_id:
            raise _fail("claim_tx_id_mismatch", "MarkClaimCommitted.claim_tx_id does not match send_gate.tx_id.")
        next_identity = replace(
            record.identity,
            attempt_id=transition.attempt_id,
            attempt_number=transition.attempt_number,
            fencing_token=transition.fencing_token,
        )
        next_send_gate = (
            replace(record.send_gate, tx_id=transition.claim_tx_id)
            if record.send_gate.tx_id is None
            else record.send_gate
        )
        return replace(
            record,
            rev=next_rev,
            state=LocalResponsibilityState.AUTH_PENDING,
            capacity_held=True,
            identity=next_identity,
            send_gate=next_send_gate,
            updated_at=checked_updated_at,
        )

    if type(transition) is MarkClaimProvenNoEffect:
        _require_capabilities(capabilities, _CAP_MUTATE, "MarkClaimProvenNoEffect")
        if current is LocalResponsibilityState.LAUNCH_UNVERIFIABLE:
            raise _fail("launch_unverifiable_locked", "No automatic transition may leave LAUNCH_UNVERIFIABLE.")
        _require_source_state(current, frozenset({LocalResponsibilityState.MAY_HAVE_SENT}), "MarkClaimProvenNoEffect")
        if record.send_gate.tx_id is None or record.send_gate.tx_id != transition.tx_id:
            raise _fail("tx_id_mismatch", "MarkClaimProvenNoEffect.tx_id does not match send_gate.tx_id.")
        if record.execution.evidence_dir_created:
            raise _fail(
                "evidence_dir_exists",
                "MarkClaimProvenNoEffect cannot unlink a record after evidence_dir_created is True.",
            )
        return None

    if type(transition) is SettleTombstonedMayHaveSent:
        _require_capabilities(capabilities, _CAP_SETTLE, "SettleTombstonedMayHaveSent")
        if current is LocalResponsibilityState.LAUNCH_UNVERIFIABLE:
            raise _fail("launch_unverifiable_locked", "No automatic transition may leave LAUNCH_UNVERIFIABLE.")
        _require_source_state(
            current, frozenset({LocalResponsibilityState.MAY_HAVE_SENT}), "SettleTombstonedMayHaveSent"
        )
        if record.acquisition_id != transition.acquisition_id:
            raise _fail(
                "acquisition_id_mismatch",
                "SettleTombstonedMayHaveSent.acquisition_id does not match record.acquisition_id.",
            )
        if record.identity.task_id != transition.task_id:
            raise _fail(
                "task_id_mismatch",
                "SettleTombstonedMayHaveSent.task_id does not match record.identity.task_id.",
            )
        if record.rev != transition.expected_rev:
            raise _fail(
                "rev_mismatch",
                f"SettleTombstonedMayHaveSent.expected_rev ({transition.expected_rev}) != record.rev ({record.rev}).",
            )
        if record.send_gate.tx_id is None or record.send_gate.tx_id != transition.tx_id:
            raise _fail("tx_id_mismatch", "SettleTombstonedMayHaveSent.tx_id does not match send_gate.tx_id.")
        if not transition.zero_evidence_verified:
            raise _fail(
                "evidence_not_verified_absent",
                "SettleTombstonedMayHaveSent requires zero_evidence_verified=True.",
            )
        if record.execution.evidence_dir_created:
            raise _fail(
                "evidence_dir_exists",
                "SettleTombstonedMayHaveSent cannot unlink a record after evidence_dir_created is True.",
            )
        if (
            record.execution.launch_id is not None
            or record.execution.launch_claimant is not None
            or record.execution.process_identity is not None
        ):
            raise _fail(
                "execution_identity_present",
                "SettleTombstonedMayHaveSent cannot unlink a record with launch or process identity.",
            )
        return None

    if type(transition) is MarkLaunchAuthorized:
        _require_capabilities(capabilities, _CAP_MUTATE, "MarkLaunchAuthorized")
        if current is LocalResponsibilityState.LAUNCH_UNVERIFIABLE:
            raise _fail("launch_unverifiable_locked", "No automatic transition may leave LAUNCH_UNVERIFIABLE.")
        _require_source_state(current, frozenset({LocalResponsibilityState.AUTH_PENDING}), "MarkLaunchAuthorized")
        next_execution = replace(
            record.execution,
            launch_id=transition.launch_id,
            evidence_dir_created=record.execution.evidence_dir_created or transition.evidence_dir_created,
        )
        return replace(
            record,
            rev=next_rev,
            state=LocalResponsibilityState.LAUNCH_INTENT,
            capacity_held=True,
            execution=next_execution,
            updated_at=checked_updated_at,
        )

    if type(transition) is MarkLaunchPending:
        _require_capabilities(capabilities, _CAP_MUTATE, "MarkLaunchPending")
        if current is LocalResponsibilityState.LAUNCH_UNVERIFIABLE:
            raise _fail("launch_unverifiable_locked", "No automatic transition may leave LAUNCH_UNVERIFIABLE.")
        _require_source_state(
            current,
            frozenset({LocalResponsibilityState.AUTH_PENDING, LocalResponsibilityState.LAUNCH_INTENT}),
            "MarkLaunchPending",
        )
        _validate_claimant_against_record(record, transition.claimant)
        next_identity = replace(
            record.identity,
            attempt_id=transition.claimant.attempt_id,
            attempt_number=transition.claimant.attempt_id.attempt_number,
            fencing_token=transition.claimant.fencing_token,
        )
        next_execution = replace(
            record.execution,
            launch_id=transition.claimant.launch_id,
            launch_claimant=transition.claimant,
            evidence_dir_created=True,
        )
        return replace(
            record,
            rev=next_rev,
            state=LocalResponsibilityState.LAUNCH_INTENT,
            capacity_held=True,
            identity=next_identity,
            execution=next_execution,
            updated_at=checked_updated_at,
        )

    if type(transition) is MarkLive:
        _require_capabilities(capabilities, _CAP_MUTATE, "MarkLive")
        if current is LocalResponsibilityState.LAUNCH_UNVERIFIABLE:
            raise _fail("launch_unverifiable_locked", "No automatic transition may leave LAUNCH_UNVERIFIABLE.")
        _require_source_state(current, frozenset({LocalResponsibilityState.LAUNCH_INTENT}), "MarkLive")
        next_execution = replace(
            record.execution,
            process_identity=transition.process_identity,
            process_created_at=transition.process_created_at,
        )
        return replace(
            record,
            rev=next_rev,
            state=LocalResponsibilityState.LIVE,
            capacity_held=True,
            execution=next_execution,
            updated_at=checked_updated_at,
        )

    if type(transition) is MarkLaunchUnverifiable:
        _require_capabilities(capabilities, _CAP_MUTATE, "MarkLaunchUnverifiable")
        if current is LocalResponsibilityState.LAUNCH_UNVERIFIABLE:
            raise _fail("launch_unverifiable_locked", "No automatic transition may leave LAUNCH_UNVERIFIABLE.")
        _require_source_state(current, frozenset({LocalResponsibilityState.LAUNCH_INTENT}), "MarkLaunchUnverifiable")
        next_execution = replace(
            record.execution,
            launch_unverifiable_intent_digest=transition.intent_digest,
            launch_unverifiable_reason=transition.reason,
        )
        return replace(
            record,
            rev=next_rev,
            state=LocalResponsibilityState.LAUNCH_UNVERIFIABLE,
            capacity_held=True,
            execution=next_execution,
            updated_at=checked_updated_at,
        )

    if type(transition) is MarkDetachedHistorical:
        _require_capabilities(capabilities, _CAP_MUTATE, "MarkDetachedHistorical")
        if current is LocalResponsibilityState.LAUNCH_UNVERIFIABLE:
            raise _fail("launch_unverifiable_locked", "No automatic transition may leave LAUNCH_UNVERIFIABLE.")
        _require_source_state(
            current,
            frozenset({LocalResponsibilityState.LIVE, LocalResponsibilityState.TERMINATING}),
            "MarkDetachedHistorical",
        )
        if current is LocalResponsibilityState.TERMINATING and (
            record.execution.process_identity is None or record.execution.process_created_at is None
        ):
            raise _fail(
                "state_invariant_violated",
                "MarkDetachedHistorical from TERMINATING requires process_identity and process_created_at.",
            )
        next_execution = (
            replace(
                record.execution,
                detached_historical=True,
                termination_decision_id=None,
                termination_reason=None,
                termination_requested_at=None,
            )
            if current is LocalResponsibilityState.TERMINATING
            else replace(record.execution, detached_historical=True)
        )
        next_settlement = (
            replace(record.settlement, release_due_effect_id=None)
            if current is LocalResponsibilityState.TERMINATING
            else record.settlement
        )
        return replace(
            record,
            rev=next_rev,
            state=LocalResponsibilityState.LIVE,
            capacity_held=True,
            execution=next_execution,
            settlement=next_settlement,
            updated_at=checked_updated_at,
        )

    if type(transition) is MarkTerminating:
        _require_capabilities(capabilities, _CAP_TERMINATING, "MarkTerminating")
        if current is LocalResponsibilityState.LAUNCH_UNVERIFIABLE:
            raise _fail("launch_unverifiable_locked", "No automatic transition may leave LAUNCH_UNVERIFIABLE.")
        _require_source_state(
            current,
            frozenset(
                {
                    LocalResponsibilityState.AUTH_PENDING,
                    LocalResponsibilityState.LAUNCH_INTENT,
                    LocalResponsibilityState.LIVE,
                }
            ),
            "MarkTerminating",
        )
        next_execution = replace(
            record.execution,
            termination_decision_id=transition.decision_id,
            termination_reason=transition.cause,
            termination_requested_at=checked_updated_at,
        )
        next_settlement = (
            replace(record.settlement, release_due_effect_id=transition.release_due_effect_id)
            if transition.release_due_effect_id is not None
            else record.settlement
        )
        return replace(
            record,
            rev=next_rev,
            state=LocalResponsibilityState.TERMINATING,
            capacity_held=True,
            execution=next_execution,
            settlement=next_settlement,
            updated_at=checked_updated_at,
        )

    if type(transition) is MarkLocalExited:
        _require_capabilities(capabilities, _CAP_MUTATE, "MarkLocalExited")
        if current is LocalResponsibilityState.LAUNCH_UNVERIFIABLE:
            raise _fail("launch_unverifiable_locked", "No automatic transition may leave LAUNCH_UNVERIFIABLE.")
        _require_source_state(
            current,
            frozenset(
                {
                    LocalResponsibilityState.LAUNCH_INTENT,
                    LocalResponsibilityState.LIVE,
                    LocalResponsibilityState.TERMINATING,
                }
            ),
            "MarkLocalExited",
        )
        checked_exit_proof = _freeze_json_mapping(
            transition.exit_proof,
            "MarkLocalExited.exit_proof",
            require_non_empty=True,
        )
        _reject_unstarted_exit_proof(checked_exit_proof, "MarkLocalExited.exit_proof")
        next_execution = replace(
            record.execution,
            local_exited_at=checked_updated_at,
            local_exit_proof=checked_exit_proof,
        )
        return replace(
            record,
            rev=next_rev,
            state=LocalResponsibilityState.EXIT_AWAITING_SHARED,
            capacity_held=False,
            execution=next_execution,
            updated_at=checked_updated_at,
        )

    if type(transition) is MarkUnstartedClosed:
        _require_capabilities(capabilities, _CAP_MUTATE, "MarkUnstartedClosed")
        if current is LocalResponsibilityState.LAUNCH_UNVERIFIABLE:
            raise _fail("launch_unverifiable_locked", "No automatic transition may leave LAUNCH_UNVERIFIABLE.")
        _require_source_state(
            current,
            frozenset({LocalResponsibilityState.AUTH_PENDING, LocalResponsibilityState.LAUNCH_INTENT}),
            "MarkUnstartedClosed",
        )
        unstarted_proof: dict[str, Any] = {"unstarted_closed": True}
        if transition.aborted_digest is not None:
            unstarted_proof["aborted_digest"] = transition.aborted_digest.value
        next_execution = replace(
            record.execution,
            local_exited_at=checked_updated_at,
            local_exit_proof=unstarted_proof,
        )
        if transition.shared_settled:
            next_state = LocalResponsibilityState.SHARED_SETTLED
            next_settlement = replace(
                record.settlement,
                shared_outcome=transition.shared_outcome or "unstarted_closed",
                shared_proof_kind=transition.shared_proof_kind or "unconsumed_closed",
                shared_proof_ref=transition.shared_proof_ref,
                shared_proof_digest=transition.shared_proof_digest,
                shared_settled_at=checked_updated_at,
                task_cleaned_tombstone=(
                    record.settlement.task_cleaned_tombstone or transition.shared_proof_kind == "task_cleaned_tombstone"
                ),
            )
        else:
            next_state = LocalResponsibilityState.EXIT_AWAITING_SHARED
            next_settlement = record.settlement
        return replace(
            record,
            rev=next_rev,
            state=next_state,
            capacity_held=False,
            execution=next_execution,
            settlement=next_settlement,
            updated_at=checked_updated_at,
        )

    if type(transition) is MarkSharedSettled:
        _require_capabilities(capabilities, _CAP_SETTLE, "MarkSharedSettled")
        if current is LocalResponsibilityState.LAUNCH_UNVERIFIABLE:
            raise _fail("launch_unverifiable_locked", "No automatic transition may leave LAUNCH_UNVERIFIABLE.")
        _require_source_state(
            current,
            frozenset({LocalResponsibilityState.EXIT_AWAITING_SHARED}),
            "MarkSharedSettled",
        )
        next_settlement = replace(
            record.settlement,
            shared_outcome=transition.shared_outcome,
            shared_proof_kind=transition.shared_proof_kind,
            shared_proof_ref=transition.shared_proof_ref,
            shared_proof_digest=transition.shared_proof_digest,
            shared_settled_at=checked_updated_at,
            release_due_effect_id=(
                record.settlement.release_due_effect_id
                if transition.release_due_effect_id is None
                else transition.release_due_effect_id
            ),
            task_cleaned_tombstone=(
                transition.task_cleaned_tombstone or transition.shared_proof_kind == "task_cleaned_tombstone"
            ),
        )
        return replace(
            record,
            rev=next_rev,
            state=LocalResponsibilityState.SHARED_SETTLED,
            capacity_held=False,
            settlement=next_settlement,
            updated_at=checked_updated_at,
        )

    if type(transition) is IssueCleanupReceipt:
        _require_capabilities(capabilities, _CAP_RECEIPT, "IssueCleanupReceipt")
        if current is LocalResponsibilityState.LAUNCH_UNVERIFIABLE:
            raise _fail("launch_unverifiable_locked", "No automatic transition may leave LAUNCH_UNVERIFIABLE.")
        _require_source_state(
            current,
            frozenset({LocalResponsibilityState.SHARED_SETTLED}),
            "IssueCleanupReceipt",
        )
        _validate_receipt_against_record(record, transition.receipt)
        return replace(
            record,
            rev=next_rev,
            state=LocalResponsibilityState.CLEANUP_RECEIPT_ISSUED,
            capacity_held=False,
            cleanup_receipt=transition.receipt,
            updated_at=checked_updated_at,
        )

    if type(transition) is RetireResponsibility:
        _require_capabilities(capabilities, _CAP_RETIRE, "RetireResponsibility")
        if current is LocalResponsibilityState.LAUNCH_UNVERIFIABLE:
            raise _fail("launch_unverifiable_locked", "No automatic transition may leave LAUNCH_UNVERIFIABLE.")
        _require_source_state(
            current,
            frozenset({LocalResponsibilityState.CLEANUP_RECEIPT_ISSUED}),
            "RetireResponsibility",
        )
        receipt = record.cleanup_receipt
        if receipt is None:
            raise _fail("missing_cleanup_receipt", "RetireResponsibility requires an issued cleanup_receipt.")
        if receipt.receipt_id != transition.receipt_id:
            raise _fail(
                "receipt_id_mismatch",
                f"RetireResponsibility.receipt_id {transition.receipt_id!r} != {receipt.receipt_id!r}.",
            )
        actual_digest = receipt.digest()
        if actual_digest != transition.receipt_digest:
            raise _fail(
                "receipt_digest_mismatch",
                "RetireResponsibility.receipt_digest does not match stored cleanup_receipt digest.",
            )
        return None

    raise _fail(
        "unknown_transition",
        f"Unsupported ResponsibilityTransition type: {type(transition).__name__}.",
    )


# ---------------------------------------------------------------------------
# ScopedResolution and pure route_resolution()
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ScopedResolution:
    """Scoped reconciliation result routed purely by ``route_resolution()``."""

    authority_status: AuthorityStatus
    effect_status: EffectStatus
    subject_kind: TxSubjectKind
    decision: TxDecisionStatus
    task_id: TaskId
    attempt_id: AttemptId | None
    acquisition_id: AcquisitionId | None
    tx_id: TxId
    input_digest: Digest
    current_disposition: str

    def __post_init__(self) -> None:
        if type(self.authority_status) is not AuthorityStatus:
            raise _fail(
                "invalid_authority_status", f"Expected AuthorityStatus, got {type(self.authority_status).__name__}."
            )
        if type(self.effect_status) is not EffectStatus:
            raise _fail("invalid_effect_status", f"Expected EffectStatus, got {type(self.effect_status).__name__}.")
        if type(self.subject_kind) is not TxSubjectKind:
            raise _fail("invalid_subject_kind", f"Expected TxSubjectKind, got {type(self.subject_kind).__name__}.")
        if type(self.decision) is not TxDecisionStatus:
            raise _fail("invalid_decision", f"Expected TxDecisionStatus, got {type(self.decision).__name__}.")
        _require_typed(self.task_id, TaskId, "scoped_resolution.task_id")
        _require_optional_typed(self.attempt_id, AttemptId, "scoped_resolution.attempt_id")
        if self.attempt_id is not None and self.attempt_id.task_id != self.task_id:
            raise _fail(
                "attempt_task_mismatch",
                "ScopedResolution.attempt_id.task_id must match ScopedResolution.task_id.",
            )
        _require_optional_typed(self.acquisition_id, AcquisitionId, "scoped_resolution.acquisition_id")
        _require_typed(self.tx_id, TxId, "scoped_resolution.tx_id")
        _require_typed(self.input_digest, Digest, "scoped_resolution.input_digest")
        _require_text(self.current_disposition, "scoped_resolution.current_disposition")


@dataclass(frozen=True, slots=True)
class ReleaseClaimOfferAction:
    """Release an unstarted ``MAY_HAVE_SENT`` offer after proven no-effect claim rejection."""

    acquisition_id: AcquisitionId
    tx_id: TxId
    reason: ReasonRef


@dataclass(frozen=True, slots=True)
class CloseExistingClaimAction:
    """Close an existing shared claim after denied ``AUTHORIZE_LAUNCH`` (never releases capacity directly)."""

    acquisition_id: AcquisitionId
    task_id: TaskId
    attempt_id: AttemptId | None
    tx_id: TxId
    reason: ReasonRef


@dataclass(frozen=True, slots=True)
class RetainProcessAndEvidenceAction:
    """Retain process, capacity, and evidence after denied termination or terminal publication."""

    acquisition_id: AcquisitionId
    task_id: TaskId
    attempt_id: AttemptId | None
    tx_id: TxId
    subject_kind: TxSubjectKind
    reason: ReasonRef


@dataclass(frozen=True, slots=True)
class VerifyTombstoneAndSettleAction:
    """Verify the shared ``TASK_CLEANED`` tombstone and settle without fabricating no-effect."""

    acquisition_id: AcquisitionId | None
    task_id: TaskId
    tx_id: TxId
    input_digest: Digest
    reason: ReasonRef


@dataclass(frozen=True, slots=True)
class HoldAndReconcileAction:
    """Hold capacity and continue reconciliation on stale, unknown, mismatched, or other outcomes."""

    acquisition_id: AcquisitionId | None
    tx_id: TxId
    reason: ReasonRef
    detail: str


ResolutionAction = (
    ReleaseClaimOfferAction
    | CloseExistingClaimAction
    | RetainProcessAndEvidenceAction
    | VerifyTombstoneAndSettleAction
    | HoldAndReconcileAction
)

_RETAIN_SUBJECT_KINDS: Final[frozenset[TxSubjectKind]] = frozenset(
    {
        TxSubjectKind.TERMINATION_SIGNAL,
        TxSubjectKind.TERMINAL_ATTEMPT,
        TxSubjectKind.HISTORICAL_TERMINAL,
    }
)


def route_resolution(
    record: LocalResponsibilityRecord | None,
    resolution: ScopedResolution,
) -> ResolutionAction:
    """Pure local routing for a ``ScopedResolution`` against a ``LocalResponsibilityRecord``."""
    if record is not None:
        _require_typed(record, LocalResponsibilityRecord, "record")
    _require_typed(resolution, ScopedResolution, "resolution")

    hold_reason = _machine_reason("hold_and_reconcile")
    if record is None:
        return HoldAndReconcileAction(
            acquisition_id=resolution.acquisition_id,
            tx_id=resolution.tx_id,
            reason=hold_reason,
            detail="record_missing",
        )
    if resolution.authority_status is not AuthorityStatus.CURRENT:
        return HoldAndReconcileAction(
            acquisition_id=record.acquisition_id,
            tx_id=resolution.tx_id,
            reason=hold_reason,
            detail="authority_stale_fenced",
        )
    if resolution.effect_status is EffectStatus.UNKNOWN:
        return HoldAndReconcileAction(
            acquisition_id=record.acquisition_id,
            tx_id=resolution.tx_id,
            reason=hold_reason,
            detail="effect_unknown",
        )
    if resolution.acquisition_id is not None and resolution.acquisition_id != record.acquisition_id:
        return HoldAndReconcileAction(
            acquisition_id=record.acquisition_id,
            tx_id=resolution.tx_id,
            reason=hold_reason,
            detail="acquisition_id_mismatch",
        )
    if resolution.task_id != record.identity.task_id:
        return HoldAndReconcileAction(
            acquisition_id=record.acquisition_id,
            tx_id=resolution.tx_id,
            reason=hold_reason,
            detail="task_id_mismatch",
        )
    if (
        resolution.attempt_id is not None
        and record.identity.attempt_id is not None
        and resolution.attempt_id != record.identity.attempt_id
    ):
        return HoldAndReconcileAction(
            acquisition_id=record.acquisition_id,
            tx_id=resolution.tx_id,
            reason=hold_reason,
            detail="attempt_id_mismatch",
        )

    if resolution.decision is TxDecisionStatus.TASK_CLEANED:
        return VerifyTombstoneAndSettleAction(
            acquisition_id=record.acquisition_id,
            task_id=record.identity.task_id,
            tx_id=resolution.tx_id,
            input_digest=resolution.input_digest,
            reason=_machine_reason("task_cleaned_verify_tombstone"),
        )

    is_proven_denied = (
        resolution.effect_status is EffectStatus.PROVEN_NO_EFFECT
        and resolution.decision is TxDecisionStatus.SEALED_REJECTED
    )
    if not is_proven_denied:
        return HoldAndReconcileAction(
            acquisition_id=record.acquisition_id,
            tx_id=resolution.tx_id,
            reason=hold_reason,
            detail="resolution_not_proven_denied",
        )

    if resolution.subject_kind is TxSubjectKind.COMMIT_CLAIM:
        if (
            record.state is LocalResponsibilityState.MAY_HAVE_SENT
            and record.send_gate.tx_id == resolution.tx_id
            and resolution.attempt_id is None
        ):
            return ReleaseClaimOfferAction(
                acquisition_id=record.acquisition_id,
                tx_id=resolution.tx_id,
                reason=_machine_reason("proven_no_effect_release_offer"),
            )
        return HoldAndReconcileAction(
            acquisition_id=record.acquisition_id,
            tx_id=resolution.tx_id,
            reason=hold_reason,
            detail="claim_offer_state_or_tx_mismatch",
        )

    if resolution.subject_kind is TxSubjectKind.AUTHORIZE_LAUNCH:
        return CloseExistingClaimAction(
            acquisition_id=record.acquisition_id,
            task_id=record.identity.task_id,
            attempt_id=record.identity.attempt_id,
            tx_id=resolution.tx_id,
            reason=_machine_reason("authorize_launch_denied_close_claim"),
        )

    if resolution.subject_kind in _RETAIN_SUBJECT_KINDS:
        return RetainProcessAndEvidenceAction(
            acquisition_id=record.acquisition_id,
            task_id=record.identity.task_id,
            attempt_id=record.identity.attempt_id,
            tx_id=resolution.tx_id,
            subject_kind=resolution.subject_kind,
            reason=_machine_reason("post_claim_denied_retain_evidence"),
        )

    return HoldAndReconcileAction(
        acquisition_id=record.acquisition_id,
        tx_id=resolution.tx_id,
        reason=hold_reason,
        detail="unhandled_subject_kind",
    )


__all__ = (
    "CAPACITY_HELD_STATES",
    "CAPACITY_RELEASED_STATES",
    "CLEANUP_RECEIPT_MAX_BYTES",
    "MAX_RESPONSIBILITY_RECORDS",
    "RESPONSIBILITY_RECORD_MAX_BYTES",
    "RESPONSIBILITY_SCHEMA_VERSION",
    "AdmissionRoleLiteral",
    "BorrowGrant",
    "CensusSnapshot",
    "CensusSummary",
    "CleanupPrincipalLiteral",
    "CleanupReceipt",
    "CloseExistingClaimAction",
    "CpuLanePolicy",
    "ExternalVramSnapshot",
    "HandoffFenceSnapshot",
    "HoldAndReconcileAction",
    "IssueCleanupReceipt",
    "Lane",
    "LocalResponsibilityRecord",
    "LocalResponsibilityState",
    "MarkClaimCommitted",
    "MarkClaimProvenNoEffect",
    "MarkDetachedHistorical",
    "MarkLaunchAuthorized",
    "MarkLaunchPending",
    "MarkLaunchUnverifiable",
    "MarkLive",
    "MarkLocalExited",
    "MarkSharedSettled",
    "MarkTerminating",
    "MarkUnstartedClosed",
    "OccupancySnapshot",
    "ReleaseClaimOfferAction",
    "ReservationMatch",
    "ResolutionAction",
    "ResponsibilityExecution",
    "ResponsibilityIdentity",
    "ResponsibilityResources",
    "ResponsibilitySendGate",
    "ResponsibilitySettlement",
    "ResponsibilityTier",
    "ResponsibilityTransition",
    "RetainProcessAndEvidenceAction",
    "RetireResponsibility",
    "ScopedResolution",
    "SettleTombstonedMayHaveSent",
    "SharedProofKind",
    "VerifyTombstoneAndSettleAction",
    "WritersQuiescentProof",
    "route_resolution",
    "validate_and_apply_transition",
)
