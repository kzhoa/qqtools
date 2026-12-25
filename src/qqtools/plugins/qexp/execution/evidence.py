"""Immutable ``schema_version=2`` execution evidence records and durable I/O.

Pure runner leaf: imports only stdlib, L0 ``kernel/``, L0 ``storage/``, and
``.errors`` (zero ``machine/`` imports).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal, TypeAlias

from ..kernel import (
    EVIDENCE_MAX_BYTES,
    WINNER_PROOF_NONCE_MAX_BYTES,
    AcquisitionId,
    AttemptId,
    Digest,
    FencingToken,
    Incarnation,
    InstanceId,
    LaunchClaimant,
    LaunchId,
    MachineName,
    Nonce,
    ProcessIdentity,
    ProjectId,
    TaskId,
    TxId,
    ValidationError,
    canonical_gpu_ids,
    parse_utc_strict,
    require_bounded_utf8,
    require_identifier,
    require_strict_bool,
    require_strict_int,
)
from ..storage.codec import DEFAULT_MAX_JSON_DEPTH, canonical_json_digest, thaw_json_value
from ..storage.errors import InvalidFileTypeError, RecordSizeError, StrictJsonError, SymlinkRejectedError
from ..storage.store import (
    DirectorySyncBatch,
    create_if_absent_json,
    ensure_directory,
    fsync_directory,
    read_json_limited,
)
from .errors import EvidenceCorruptError, ExecutionReasonCode

EVIDENCE_SCHEMA_VERSION: Final[int] = 2
PROGRESS_MAILBOX_FILENAME: Final[str] = "progress.json"
LAUNCH_SPAWN_FAILED_FILENAME: Final[str] = "launch_spawn_failed.json"
LAUNCH_SPAWN_FAILED_MAX_BYTES: Final[int] = 8_192

_MAX_CAUSE_BYTES: Final[int] = 4_096
_MAX_INT64: Final[int] = (1 << 63) - 1
_VALID_ABORT_STATUSES: Final[frozenset[str]] = frozenset({"COMPENSATED_CLOSED", "REVOKED"})

_WINNER_PROOF_KEYS: Final[frozenset[str]] = frozenset(
    {
        "cell_incarnation",
        "rev",
        "tx_id",
        "commit_nonce",
    }
)

_INTENT_PENDING_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "kind",
        "task_id",
        "attempt_number",
        "claimant",
        "created_at",
    }
)
_LAUNCH_ABORTED_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "kind",
        "status",
        "project_id",
        "task_id",
        "attempt_id",
        "acquisition_id",
        "fencing_token",
        "launch_id",
        "runner_nonce",
        "cause",
        "revocation_proof",
        "sealed_by_instance_id",
        "created_at",
    }
)
_LAUNCH_INTENT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "kind",
        "claimant",
        "task_id",
        "attempt_number",
        "assigned_gpus",
        "is_cpu_only",
        "command",
        "working_directory",
        "consume_winner_proof",
        "created_at",
    }
)
_REGISTRATION_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "kind",
        "project_id",
        "task_id",
        "attempt_id",
        "attempt_number",
        "acquisition_id",
        "fencing_token",
        "launch_id",
        "runner_nonce",
        "machine_name",
        "process_identity",
        "assigned_gpus",
        "is_cpu_only",
        "command",
        "working_directory",
        "process_created_at",
        "created_at",
    }
)
_EXIT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "kind",
        "project_id",
        "task_id",
        "attempt_id",
        "attempt_number",
        "acquisition_id",
        "fencing_token",
        "launch_id",
        "runner_nonce",
        "process_identity",
        "observed_exit_code",
        "signal",
        "observed_at",
    }
)


# ---------------------------------------------------------------------------
# Internal validation and canonical conversion helpers
# ---------------------------------------------------------------------------


def _require_exact_type(value: object, expected_type: type[Any], field_name: str) -> Any:
    if type(value) is not expected_type:
        raise ValidationError(
            "type_mismatch",
            f"{field_name} must be a {expected_type.__name__}, got {type(value).__name__}.",
        )
    return value


def _require_machine_root(machine_root: Path) -> Path:
    if not isinstance(machine_root, Path):
        raise ValidationError(
            "invalid_machine_root",
            f"machine_root must be a Path, got {type(machine_root).__name__}.",
        )
    return machine_root


def _require_header(schema_version: object, kind: object, expected_kind: str) -> None:
    version = require_strict_int(schema_version, "schema_version")
    if version != EVIDENCE_SCHEMA_VERSION:
        raise ValidationError(
            "unsupported_schema_version",
            f"schema_version must be {EVIDENCE_SCHEMA_VERSION}, got {version}.",
        )
    if type(kind) is not str or kind != expected_kind:
        raise ValidationError(
            "invalid_evidence_kind",
            f"kind must be {expected_kind!r}, got {kind!r}.",
        )


def _require_exact_keys(data: object, expected_keys: frozenset[str], label: str) -> Mapping[str, Any]:
    if not isinstance(data, Mapping):
        raise ValidationError("not_mapping", f"{label} must be a mapping, got {type(data).__name__}.")
    raw_keys = set()
    for key in data:
        if type(key) is not str:
            raise ValidationError("invalid_key_type", f"{label} keys must be str, got {type(key).__name__}.")
        raw_keys.add(key)
    missing = sorted(expected_keys - raw_keys)
    extra = sorted(raw_keys - expected_keys)
    if missing or extra:
        raise ValidationError(
            "invalid_keys",
            f"{label} keys mismatch (missing={missing}, unknown={extra}).",
        )
    return data


def _require_str(value: object, field_name: str, *, allow_empty: bool = False) -> str:
    if type(value) is not str:
        raise ValidationError("expected_str", f"{field_name} must be a str, got {type(value).__name__}.")
    if not allow_empty and not value:
        raise ValidationError("empty_string", f"{field_name} must not be empty.")
    if "\x00" in value:
        raise ValidationError("nul_byte_forbidden", f"{field_name} must not contain NUL bytes.")
    try:
        value.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise ValidationError("invalid_utf8", f"{field_name} must be valid UTF-8.") from exc
    return value


def _validate_command_and_workdir(command: object, working_directory: object) -> tuple[tuple[str, ...], str]:
    if type(command) is not tuple or not command:
        raise ValidationError("invalid_command", "command must be a non-empty tuple of strings.")
    validated_cmd: list[str] = []
    for idx, part in enumerate(command):
        validated_cmd.append(_require_str(part, f"command[{idx}]", allow_empty=idx > 0))
    workdir = _require_str(working_directory, "working_directory", allow_empty=False)
    return tuple(validated_cmd), workdir


def _validate_gpus_and_cpu_flag(assigned_gpus: object, is_cpu_only: object) -> tuple[tuple[int, ...], bool]:
    cpu_only = require_strict_bool(is_cpu_only, "is_cpu_only")
    if type(assigned_gpus) is not tuple:
        raise ValidationError("invalid_assigned_gpus", "assigned_gpus must be a tuple of strict ints.")
    gpus = canonical_gpu_ids(assigned_gpus, allow_empty=True)
    if assigned_gpus != gpus:
        raise ValidationError(
            "invalid_assigned_gpus",
            "assigned_gpus must be strictly ascending unique nonnegative ints.",
        )
    if cpu_only and gpus:
        raise ValidationError("invalid_assigned_gpus", "CPU-only evidence record must have empty assigned_gpus.")
    if not cpu_only and not gpus:
        raise ValidationError("invalid_assigned_gpus", "GPU evidence record must include at least one GPU.")
    return gpus, cpu_only


def _freeze_json_value(value: object, label: str, depth: int, seen: set[int]) -> Any:
    if depth > DEFAULT_MAX_JSON_DEPTH:
        raise ValidationError("max_depth_exceeded", f"{label} exceeded max nesting depth {DEFAULT_MAX_JSON_DEPTH}.")
    if value is None or type(value) in (bool, int):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValidationError("non_finite_number", f"{label} must be finite, got {value!r}.")
        return value
    if type(value) is str:
        try:
            value.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise ValidationError("invalid_utf8", f"{label} must be valid UTF-8.") from exc
        return value
    if isinstance(value, Mapping):
        obj_id = id(value)
        if obj_id in seen:
            raise ValidationError("cyclic_payload", f"{label} contains a cycle.")
        seen.add(obj_id)
        try:
            frozen: dict[str, Any] = {}
            for key, item in value.items():
                if type(key) is not str:
                    raise ValidationError("invalid_key_type", f"{label} keys must be str, got {type(key).__name__}.")
                try:
                    key.encode("utf-8", errors="strict")
                except UnicodeEncodeError as exc:
                    raise ValidationError("invalid_utf8", f"{label} key must be valid UTF-8.") from exc
                frozen[key] = _freeze_json_value(item, f"{label}.{key}", depth + 1, seen)
            return MappingProxyType(frozen)
        finally:
            seen.remove(obj_id)
    if type(value) in (list, tuple):
        obj_id = id(value)
        if obj_id in seen:
            raise ValidationError("cyclic_payload", f"{label} contains a cycle.")
        seen.add(obj_id)
        try:
            return tuple(_freeze_json_value(item, f"{label}[]", depth + 1, seen) for item in value)
        finally:
            seen.remove(obj_id)
    raise ValidationError("unsupported_json_type", f"{label} contains unsupported JSON type {type(value).__name__}.")


def _freeze_json_mapping(value: Mapping[str, Any], label: str) -> Mapping[str, Any]:
    return _freeze_json_value(value, label, 1, set())


def _freeze_winner_proof(value: object) -> Mapping[str, Any]:
    mapping = _require_exact_keys(value, _WINNER_PROOF_KEYS, "consume_winner_proof")
    return MappingProxyType(
        {
            "cell_incarnation": Incarnation(mapping["cell_incarnation"]).value,
            "rev": require_strict_int(mapping["rev"], "consume_winner_proof.rev", min_value=0, max_value=_MAX_INT64),
            "tx_id": TxId(mapping["tx_id"]).value,
            "commit_nonce": require_identifier(
                mapping["commit_nonce"],
                "consume_winner_proof.commit_nonce",
                max_length=WINNER_PROOF_NONCE_MAX_BYTES,
            ),
        }
    )


def _decode_str_list(value: object, field_name: str) -> tuple[str, ...]:
    if type(value) is not list:
        raise ValidationError("expected_list", f"{field_name} must be a list of str, got {type(value).__name__}.")
    return tuple(value)


def _decode_int_list(value: object, field_name: str) -> tuple[int, ...]:
    if type(value) is not list:
        raise ValidationError("expected_list", f"{field_name} must be a list of int, got {type(value).__name__}.")
    return tuple(value)


def _raise_corrupt(record_type: str, exc: BaseException) -> EvidenceCorruptError:
    return EvidenceCorruptError(
        ExecutionReasonCode.EVIDENCE_CORRUPT.value,
        f"invalid {record_type} evidence record: {exc}",
        reason=ExecutionReasonCode.EVIDENCE_CORRUPT.to_ref(),
    )


# ---------------------------------------------------------------------------
# Path helpers (accept machine_root: Path only; zero machine/ import)
# ---------------------------------------------------------------------------


def attempt_evidence_dir(machine_root: Path, project_id: ProjectId, attempt_id: AttemptId) -> Path:
    """Return ``<machine_root>/evidence/<project_id>/<attempt_id>``."""
    root = _require_machine_root(machine_root)
    _require_exact_type(project_id, ProjectId, "project_id")
    _require_exact_type(attempt_id, AttemptId, "attempt_id")
    return root / "evidence" / project_id.value / attempt_id.value


def intent_pending_path(machine_root: Path, project_id: ProjectId, attempt_id: AttemptId) -> Path:
    """Return path to immutable ``intent_pending.json``."""
    return attempt_evidence_dir(machine_root, project_id, attempt_id) / "intent_pending.json"


def launch_aborted_path(machine_root: Path, project_id: ProjectId, attempt_id: AttemptId) -> Path:
    """Return path to immutable ``launch_aborted.json``."""
    return attempt_evidence_dir(machine_root, project_id, attempt_id) / "launch_aborted.json"


def intent_path(machine_root: Path, project_id: ProjectId, attempt_id: AttemptId) -> Path:
    """Return path to immutable ``intent.json``."""
    return attempt_evidence_dir(machine_root, project_id, attempt_id) / "intent.json"


def registration_path(machine_root: Path, project_id: ProjectId, attempt_id: AttemptId) -> Path:
    """Return path to immutable ``registration.json``."""
    return attempt_evidence_dir(machine_root, project_id, attempt_id) / "registration.json"


def exit_path(machine_root: Path, project_id: ProjectId, attempt_id: AttemptId) -> Path:
    """Return path to immutable ``exit.json``."""
    return attempt_evidence_dir(machine_root, project_id, attempt_id) / "exit.json"


def launch_spawn_failed_path(machine_root: Path, project_id: ProjectId, attempt_id: AttemptId) -> Path:
    """Return path to immutable ``launch_spawn_failed.json``."""
    return attempt_evidence_dir(machine_root, project_id, attempt_id) / LAUNCH_SPAWN_FAILED_FILENAME


def termination_dir(machine_root: Path, project_id: ProjectId, attempt_id: AttemptId) -> Path:
    """Return path to mutable ``termination/`` control directory."""
    return attempt_evidence_dir(machine_root, project_id, attempt_id) / "termination"


def progress_mailbox_path(machine_root: Path, project_id: ProjectId, attempt_id: AttemptId) -> Path:
    """Return path to advisory ``progress.json`` mailbox."""
    return attempt_evidence_dir(machine_root, project_id, attempt_id) / PROGRESS_MAILBOX_FILENAME


# ---------------------------------------------------------------------------
# Five immutable schema_version=2 evidence records
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class IntentPendingRecord:
    """Immutable creator-claim record written before ``ConsumeLaunch``."""

    task_id: TaskId
    attempt_number: int
    claimant: LaunchClaimant
    created_at: str
    schema_version: int = EVIDENCE_SCHEMA_VERSION
    kind: Literal["intent_pending"] = "intent_pending"

    def __post_init__(self) -> None:
        _require_header(self.schema_version, self.kind, "intent_pending")
        _require_exact_type(self.task_id, TaskId, "task_id")
        require_strict_int(self.attempt_number, "attempt_number", min_value=1)
        _require_exact_type(self.claimant, LaunchClaimant, "claimant")
        parse_utc_strict(self.created_at)
        if (
            self.claimant.attempt_id.task_id != self.task_id
            or self.claimant.attempt_id.attempt_number != self.attempt_number
        ):
            raise ValidationError(
                "attempt_identity_mismatch",
                "claimant.attempt_id must match task_id and attempt_number.",
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize record into canonical JSON-compatible mapping."""
        return {
            "schema_version": self.schema_version,
            "kind": self.kind,
            "task_id": self.task_id.value,
            "attempt_number": self.attempt_number,
            "claimant": self.claimant.to_mapping(),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> IntentPendingRecord:
        """Strictly parse and validate an ``intent_pending`` mapping."""
        try:
            mapping = _require_exact_keys(data, _INTENT_PENDING_KEYS, "intent_pending")
            return cls(
                schema_version=mapping["schema_version"],
                kind=mapping["kind"],
                task_id=TaskId(mapping["task_id"]),
                attempt_number=mapping["attempt_number"],
                claimant=LaunchClaimant.from_mapping(mapping["claimant"], field_name="claimant"),
                created_at=mapping["created_at"],
            )
        except ValidationError as exc:
            raise _raise_corrupt("intent_pending", exc) from exc


@dataclass(frozen=True, slots=True)
class LaunchAbortedRecord:
    """Immutable launch-abortion tombstone mutually exclusive with ``intent.json``."""

    status: Literal["COMPENSATED_CLOSED", "REVOKED"]
    project_id: ProjectId
    task_id: TaskId
    attempt_id: AttemptId
    acquisition_id: AcquisitionId
    fencing_token: FencingToken
    launch_id: LaunchId
    runner_nonce: Nonce | None
    cause: str
    revocation_proof: Mapping[str, Any] | None
    sealed_by_instance_id: InstanceId | None
    created_at: str
    schema_version: int = EVIDENCE_SCHEMA_VERSION
    kind: Literal["launch_aborted"] = "launch_aborted"

    def __post_init__(self) -> None:
        _require_header(self.schema_version, self.kind, "launch_aborted")
        if type(self.status) is not str or self.status not in _VALID_ABORT_STATUSES:
            raise ValidationError(
                "invalid_abort_status",
                f"status must be COMPENSATED_CLOSED or REVOKED, got {self.status!r}.",
            )
        _require_exact_type(self.project_id, ProjectId, "project_id")
        _require_exact_type(self.task_id, TaskId, "task_id")
        _require_exact_type(self.attempt_id, AttemptId, "attempt_id")
        if self.attempt_id.task_id != self.task_id:
            raise ValidationError("attempt_identity_mismatch", "attempt_id must belong to task_id.")
        _require_exact_type(self.acquisition_id, AcquisitionId, "acquisition_id")
        _require_exact_type(self.fencing_token, FencingToken, "fencing_token")
        _require_exact_type(self.launch_id, LaunchId, "launch_id")
        if self.runner_nonce is not None:
            _require_exact_type(self.runner_nonce, Nonce, "runner_nonce")
        require_bounded_utf8(self.cause, "cause", max_bytes=_MAX_CAUSE_BYTES, allow_empty=False, reject_control=False)
        if self.revocation_proof is not None:
            if not isinstance(self.revocation_proof, Mapping):
                raise ValidationError(
                    "invalid_revocation_proof",
                    f"revocation_proof must be a Mapping or None, got {type(self.revocation_proof).__name__}.",
                )
            frozen_proof = _freeze_json_mapping(self.revocation_proof, "revocation_proof")
            object.__setattr__(self, "revocation_proof", frozen_proof)
        if self.sealed_by_instance_id is not None:
            _require_exact_type(self.sealed_by_instance_id, InstanceId, "sealed_by_instance_id")
        parse_utc_strict(self.created_at)

    def to_dict(self) -> dict[str, Any]:
        """Serialize record into canonical JSON-compatible mapping."""
        return {
            "schema_version": self.schema_version,
            "kind": self.kind,
            "status": self.status,
            "project_id": self.project_id.value,
            "task_id": self.task_id.value,
            "attempt_id": self.attempt_id.value,
            "acquisition_id": self.acquisition_id.value,
            "fencing_token": self.fencing_token.value,
            "launch_id": self.launch_id.value,
            "runner_nonce": None if self.runner_nonce is None else self.runner_nonce.value,
            "cause": self.cause,
            "revocation_proof": None
            if self.revocation_proof is None
            else thaw_json_value(
                self.revocation_proof,
                field_name="revocation_proof",
                max_depth=DEFAULT_MAX_JSON_DEPTH,
            ),
            "sealed_by_instance_id": None if self.sealed_by_instance_id is None else self.sealed_by_instance_id.value,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LaunchAbortedRecord:
        """Strictly parse and validate a ``launch_aborted`` mapping."""
        try:
            mapping = _require_exact_keys(data, _LAUNCH_ABORTED_KEYS, "launch_aborted")
            raw_nonce = mapping["runner_nonce"]
            raw_instance_id = mapping["sealed_by_instance_id"]
            return cls(
                schema_version=mapping["schema_version"],
                kind=mapping["kind"],
                status=mapping["status"],
                project_id=ProjectId(mapping["project_id"]),
                task_id=TaskId(mapping["task_id"]),
                attempt_id=AttemptId.parse(mapping["attempt_id"]),
                acquisition_id=AcquisitionId(mapping["acquisition_id"]),
                fencing_token=FencingToken(mapping["fencing_token"]),
                launch_id=LaunchId(mapping["launch_id"]),
                runner_nonce=None if raw_nonce is None else Nonce(raw_nonce),
                cause=mapping["cause"],
                revocation_proof=mapping["revocation_proof"],
                sealed_by_instance_id=None if raw_instance_id is None else InstanceId(raw_instance_id),
                created_at=mapping["created_at"],
            )
        except ValidationError as exc:
            raise _raise_corrupt("launch_aborted", exc) from exc


@dataclass(frozen=True, slots=True)
class LaunchIntentRecord:
    """Immutable pre-fork gate record written after ``FIRST_GRANTED``."""

    claimant: LaunchClaimant
    task_id: TaskId
    attempt_number: int
    assigned_gpus: tuple[int, ...]
    is_cpu_only: bool
    command: tuple[str, ...]
    working_directory: str
    consume_winner_proof: Mapping[str, Any]
    created_at: str
    schema_version: int = EVIDENCE_SCHEMA_VERSION
    kind: Literal["intent"] = "intent"

    def __post_init__(self) -> None:
        _require_header(self.schema_version, self.kind, "intent")
        _require_exact_type(self.claimant, LaunchClaimant, "claimant")
        _require_exact_type(self.task_id, TaskId, "task_id")
        require_strict_int(self.attempt_number, "attempt_number", min_value=1, max_value=_MAX_INT64)
        require_strict_int(
            self.claimant.fencing_token.value, "claimant.fencing_token", min_value=1, max_value=_MAX_INT64
        )
        require_strict_int(self.claimant.pid_ns, "claimant.pid_ns", min_value=1, max_value=_MAX_INT64)
        require_strict_int(self.claimant.wrapper_pid, "claimant.wrapper_pid", min_value=1, max_value=_MAX_INT64)
        require_strict_int(
            self.claimant.wrapper_start_ticks, "claimant.wrapper_start_ticks", min_value=0, max_value=_MAX_INT64
        )
        if (
            self.claimant.attempt_id.task_id != self.task_id
            or self.claimant.attempt_id.attempt_number != self.attempt_number
        ):
            raise ValidationError(
                "attempt_identity_mismatch",
                "claimant.attempt_id must match task_id and attempt_number.",
            )
        gpus, cpu_only = _validate_gpus_and_cpu_flag(self.assigned_gpus, self.is_cpu_only)
        cmd, workdir = _validate_command_and_workdir(self.command, self.working_directory)
        frozen_proof = _freeze_winner_proof(self.consume_winner_proof)
        parse_utc_strict(self.created_at)
        object.__setattr__(self, "assigned_gpus", gpus)
        object.__setattr__(self, "is_cpu_only", cpu_only)
        object.__setattr__(self, "command", cmd)
        object.__setattr__(self, "working_directory", workdir)
        object.__setattr__(self, "consume_winner_proof", frozen_proof)

    def to_dict(self) -> dict[str, Any]:
        """Serialize record into canonical JSON-compatible mapping."""
        return {
            "schema_version": self.schema_version,
            "kind": self.kind,
            "claimant": self.claimant.to_mapping(),
            "task_id": self.task_id.value,
            "attempt_number": self.attempt_number,
            "assigned_gpus": list(self.assigned_gpus),
            "is_cpu_only": self.is_cpu_only,
            "command": list(self.command),
            "working_directory": self.working_directory,
            "consume_winner_proof": dict(self.consume_winner_proof),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LaunchIntentRecord:
        """Strictly parse and validate an ``intent`` mapping."""
        try:
            mapping = _require_exact_keys(data, _LAUNCH_INTENT_KEYS, "intent")
            return cls(
                schema_version=mapping["schema_version"],
                kind=mapping["kind"],
                claimant=LaunchClaimant.from_mapping(mapping["claimant"], field_name="claimant"),
                task_id=TaskId(mapping["task_id"]),
                attempt_number=mapping["attempt_number"],
                assigned_gpus=_decode_int_list(mapping["assigned_gpus"], "assigned_gpus"),
                is_cpu_only=mapping["is_cpu_only"],
                command=_decode_str_list(mapping["command"], "command"),
                working_directory=mapping["working_directory"],
                consume_winner_proof=mapping["consume_winner_proof"],
                created_at=mapping["created_at"],
            )
        except ValidationError as exc:
            raise _raise_corrupt("intent", exc) from exc


@dataclass(frozen=True, slots=True)
class RegistrationRecord:
    """Immutable post-fork record binding an Attempt to its 7-field ``ProcessIdentity``."""

    project_id: ProjectId
    task_id: TaskId
    attempt_id: AttemptId
    attempt_number: int
    acquisition_id: AcquisitionId
    fencing_token: FencingToken
    launch_id: LaunchId
    runner_nonce: Nonce
    machine_name: MachineName
    process_identity: ProcessIdentity
    assigned_gpus: tuple[int, ...]
    is_cpu_only: bool
    command: tuple[str, ...]
    working_directory: str
    process_created_at: str
    created_at: str
    schema_version: int = EVIDENCE_SCHEMA_VERSION
    kind: Literal["registration"] = "registration"

    def __post_init__(self) -> None:
        _require_header(self.schema_version, self.kind, "registration")
        _require_exact_type(self.project_id, ProjectId, "project_id")
        _require_exact_type(self.task_id, TaskId, "task_id")
        _require_exact_type(self.attempt_id, AttemptId, "attempt_id")
        require_strict_int(self.attempt_number, "attempt_number", min_value=1)
        if self.attempt_id.task_id != self.task_id or self.attempt_id.attempt_number != self.attempt_number:
            raise ValidationError(
                "attempt_identity_mismatch",
                "attempt_id must match task_id and attempt_number.",
            )
        _require_exact_type(self.acquisition_id, AcquisitionId, "acquisition_id")
        _require_exact_type(self.fencing_token, FencingToken, "fencing_token")
        _require_exact_type(self.launch_id, LaunchId, "launch_id")
        _require_exact_type(self.runner_nonce, Nonce, "runner_nonce")
        _require_exact_type(self.machine_name, MachineName, "machine_name")
        _require_exact_type(self.process_identity, ProcessIdentity, "process_identity")
        gpus, cpu_only = _validate_gpus_and_cpu_flag(self.assigned_gpus, self.is_cpu_only)
        cmd, workdir = _validate_command_and_workdir(self.command, self.working_directory)
        parse_utc_strict(self.process_created_at)
        parse_utc_strict(self.created_at)
        object.__setattr__(self, "assigned_gpus", gpus)
        object.__setattr__(self, "is_cpu_only", cpu_only)
        object.__setattr__(self, "command", cmd)
        object.__setattr__(self, "working_directory", workdir)

    def to_dict(self) -> dict[str, Any]:
        """Serialize record into canonical JSON-compatible mapping."""
        return {
            "schema_version": self.schema_version,
            "kind": self.kind,
            "project_id": self.project_id.value,
            "task_id": self.task_id.value,
            "attempt_id": self.attempt_id.value,
            "attempt_number": self.attempt_number,
            "acquisition_id": self.acquisition_id.value,
            "fencing_token": self.fencing_token.value,
            "launch_id": self.launch_id.value,
            "runner_nonce": self.runner_nonce.value,
            "machine_name": self.machine_name.value,
            "process_identity": self.process_identity.to_mapping(),
            "assigned_gpus": list(self.assigned_gpus),
            "is_cpu_only": self.is_cpu_only,
            "command": list(self.command),
            "working_directory": self.working_directory,
            "process_created_at": self.process_created_at,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RegistrationRecord:
        """Strictly parse and validate a ``registration`` mapping."""
        try:
            mapping = _require_exact_keys(data, _REGISTRATION_KEYS, "registration")
            return cls(
                schema_version=mapping["schema_version"],
                kind=mapping["kind"],
                project_id=ProjectId(mapping["project_id"]),
                task_id=TaskId(mapping["task_id"]),
                attempt_id=AttemptId.parse(mapping["attempt_id"]),
                attempt_number=mapping["attempt_number"],
                acquisition_id=AcquisitionId(mapping["acquisition_id"]),
                fencing_token=FencingToken(mapping["fencing_token"]),
                launch_id=LaunchId(mapping["launch_id"]),
                runner_nonce=Nonce(mapping["runner_nonce"]),
                machine_name=MachineName(mapping["machine_name"]),
                process_identity=ProcessIdentity.from_mapping(
                    mapping["process_identity"],
                    field_name="process_identity",
                ),
                assigned_gpus=_decode_int_list(mapping["assigned_gpus"], "assigned_gpus"),
                is_cpu_only=mapping["is_cpu_only"],
                command=_decode_str_list(mapping["command"], "command"),
                working_directory=mapping["working_directory"],
                process_created_at=mapping["process_created_at"],
                created_at=mapping["created_at"],
            )
        except ValidationError as exc:
            raise _raise_corrupt("registration", exc) from exc


@dataclass(frozen=True, slots=True)
class ExitRecord:
    """Immutable exit observation written after ``guardian.wait()`` returns."""

    project_id: ProjectId
    task_id: TaskId
    attempt_id: AttemptId
    attempt_number: int
    acquisition_id: AcquisitionId
    fencing_token: FencingToken
    launch_id: LaunchId
    runner_nonce: Nonce
    process_identity: ProcessIdentity
    observed_exit_code: int
    signal: int | None
    observed_at: str
    schema_version: int = EVIDENCE_SCHEMA_VERSION
    kind: Literal["exit"] = "exit"

    def __post_init__(self) -> None:
        _require_header(self.schema_version, self.kind, "exit")
        _require_exact_type(self.project_id, ProjectId, "project_id")
        _require_exact_type(self.task_id, TaskId, "task_id")
        _require_exact_type(self.attempt_id, AttemptId, "attempt_id")
        require_strict_int(self.attempt_number, "attempt_number", min_value=1)
        if self.attempt_id.task_id != self.task_id or self.attempt_id.attempt_number != self.attempt_number:
            raise ValidationError(
                "attempt_identity_mismatch",
                "attempt_id must match task_id and attempt_number.",
            )
        _require_exact_type(self.acquisition_id, AcquisitionId, "acquisition_id")
        _require_exact_type(self.fencing_token, FencingToken, "fencing_token")
        _require_exact_type(self.launch_id, LaunchId, "launch_id")
        _require_exact_type(self.runner_nonce, Nonce, "runner_nonce")
        _require_exact_type(self.process_identity, ProcessIdentity, "process_identity")
        require_strict_int(self.observed_exit_code, "observed_exit_code")
        if self.signal is not None:
            require_strict_int(self.signal, "signal", min_value=0)
        parse_utc_strict(self.observed_at)

    def to_dict(self) -> dict[str, Any]:
        """Serialize record into canonical JSON-compatible mapping."""
        return {
            "schema_version": self.schema_version,
            "kind": self.kind,
            "project_id": self.project_id.value,
            "task_id": self.task_id.value,
            "attempt_id": self.attempt_id.value,
            "attempt_number": self.attempt_number,
            "acquisition_id": self.acquisition_id.value,
            "fencing_token": self.fencing_token.value,
            "launch_id": self.launch_id.value,
            "runner_nonce": self.runner_nonce.value,
            "process_identity": self.process_identity.to_mapping(),
            "observed_exit_code": self.observed_exit_code,
            "signal": self.signal,
            "observed_at": self.observed_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExitRecord:
        """Strictly parse and validate an ``exit`` mapping."""
        try:
            mapping = _require_exact_keys(data, _EXIT_KEYS, "exit")
            return cls(
                schema_version=mapping["schema_version"],
                kind=mapping["kind"],
                project_id=ProjectId(mapping["project_id"]),
                task_id=TaskId(mapping["task_id"]),
                attempt_id=AttemptId.parse(mapping["attempt_id"]),
                attempt_number=mapping["attempt_number"],
                acquisition_id=AcquisitionId(mapping["acquisition_id"]),
                fencing_token=FencingToken(mapping["fencing_token"]),
                launch_id=LaunchId(mapping["launch_id"]),
                runner_nonce=Nonce(mapping["runner_nonce"]),
                process_identity=ProcessIdentity.from_mapping(
                    mapping["process_identity"],
                    field_name="process_identity",
                ),
                observed_exit_code=mapping["observed_exit_code"],
                signal=mapping["signal"],
                observed_at=mapping["observed_at"],
            )
        except ValidationError as exc:
            raise _raise_corrupt("exit", exc) from exc


EvidenceRecord: TypeAlias = (
    IntentPendingRecord | LaunchAbortedRecord | LaunchIntentRecord | RegistrationRecord | ExitRecord
)
_EVIDENCE_RECORD_TYPES: Final[tuple[type[Any], ...]] = (
    IntentPendingRecord,
    LaunchAbortedRecord,
    LaunchIntentRecord,
    RegistrationRecord,
    ExitRecord,
)


def evidence_record_digest(record: EvidenceRecord) -> Digest:
    """Return the canonical SHA-256 ``Digest`` for any immutable evidence record."""
    if type(record) not in _EVIDENCE_RECORD_TYPES:
        raise ValidationError(
            "invalid_evidence_record",
            f"record must be one of the 5 evidence record types, got {type(record).__name__}.",
        )
    return Digest(canonical_json_digest(record.to_dict()))


# ---------------------------------------------------------------------------
# Durable exclusive writers and strict readers
# ---------------------------------------------------------------------------


def _write_evidence_file(
    machine_root: Path,
    target: Path,
    record: EvidenceRecord,
    *,
    dir_sync_batch: DirectorySyncBatch | None = None,
) -> Path:
    attempt_dir = target.parent
    project_dir = attempt_dir.parent
    evidence_root = project_dir.parent
    ensure_directory(attempt_dir, sync_parent=True)
    if dir_sync_batch is None:
        fsync_directory(evidence_root)
        fsync_directory(project_dir)
    create_if_absent_json(
        target,
        record.to_dict(),
        max_bytes=EVIDENCE_MAX_BYTES,
        dir_sync_batch=dir_sync_batch,
    )
    return target


def _read_evidence_file(target: Path, record_type: str) -> dict[str, Any] | None:
    try:
        return read_json_limited(target, max_bytes=EVIDENCE_MAX_BYTES, record_type=record_type)
    except FileNotFoundError:
        return None
    except (SymlinkRejectedError, InvalidFileTypeError, RecordSizeError, StrictJsonError, UnicodeDecodeError) as exc:
        raise _raise_corrupt(record_type, exc) from exc


def write_intent_pending(
    machine_root: Path,
    record: IntentPendingRecord,
    *,
    dir_sync_batch: DirectorySyncBatch | None = None,
) -> Path:
    """Exclusively persist ``intent_pending.json`` with file and directory ``fsync``."""
    _require_exact_type(record, IntentPendingRecord, "record")
    target = intent_pending_path(machine_root, record.claimant.project_id, record.claimant.attempt_id)
    return _write_evidence_file(machine_root, target, record, dir_sync_batch=dir_sync_batch)


def write_launch_aborted(
    machine_root: Path,
    record: LaunchAbortedRecord,
    *,
    dir_sync_batch: DirectorySyncBatch | None = None,
) -> Path:
    """Exclusively persist ``launch_aborted.json`` with file and directory ``fsync``."""
    _require_exact_type(record, LaunchAbortedRecord, "record")
    target = launch_aborted_path(machine_root, record.project_id, record.attempt_id)
    return _write_evidence_file(machine_root, target, record, dir_sync_batch=dir_sync_batch)


def write_launch_intent(
    machine_root: Path,
    record: LaunchIntentRecord,
    *,
    dir_sync_batch: DirectorySyncBatch | None = None,
) -> Path:
    """Exclusively persist ``intent.json`` with file and directory ``fsync``."""
    _require_exact_type(record, LaunchIntentRecord, "record")
    target = intent_path(machine_root, record.claimant.project_id, record.claimant.attempt_id)
    return _write_evidence_file(machine_root, target, record, dir_sync_batch=dir_sync_batch)


def write_registration(
    machine_root: Path,
    record: RegistrationRecord,
    *,
    dir_sync_batch: DirectorySyncBatch | None = None,
) -> Path:
    """Exclusively persist ``registration.json`` with file and directory ``fsync``."""
    _require_exact_type(record, RegistrationRecord, "record")
    target = registration_path(machine_root, record.project_id, record.attempt_id)
    return _write_evidence_file(machine_root, target, record, dir_sync_batch=dir_sync_batch)


def write_exit(
    machine_root: Path,
    record: ExitRecord,
    *,
    dir_sync_batch: DirectorySyncBatch | None = None,
) -> Path:
    """Exclusively persist ``exit.json`` with file and directory ``fsync``."""
    _require_exact_type(record, ExitRecord, "record")
    target = exit_path(machine_root, record.project_id, record.attempt_id)
    return _write_evidence_file(machine_root, target, record, dir_sync_batch=dir_sync_batch)


def _verify_record_location(
    record_type: str,
    *,
    actual_project_id: ProjectId,
    actual_attempt_id: AttemptId,
    expected_project_id: ProjectId,
    expected_attempt_id: AttemptId,
) -> None:
    if actual_project_id != expected_project_id or actual_attempt_id != expected_attempt_id:
        raise _raise_corrupt(
            record_type,
            ValidationError(
                "evidence_location_mismatch",
                (
                    f"record identity ({actual_project_id.value}, {actual_attempt_id.value}) "
                    f"does not match requested path ({expected_project_id.value}, {expected_attempt_id.value})."
                ),
            ),
        )


def read_intent_pending(
    machine_root: Path,
    project_id: ProjectId,
    attempt_id: AttemptId,
) -> IntentPendingRecord | None:
    """Read and strictly validate ``intent_pending.json``, returning ``None`` only when absent."""
    raw = _read_evidence_file(intent_pending_path(machine_root, project_id, attempt_id), "intent_pending")
    if raw is None:
        return None
    record = IntentPendingRecord.from_dict(raw)
    _verify_record_location(
        "intent_pending",
        actual_project_id=record.claimant.project_id,
        actual_attempt_id=record.claimant.attempt_id,
        expected_project_id=project_id,
        expected_attempt_id=attempt_id,
    )
    return record


def read_launch_aborted(
    machine_root: Path,
    project_id: ProjectId,
    attempt_id: AttemptId,
) -> LaunchAbortedRecord | None:
    """Read and strictly validate ``launch_aborted.json``, returning ``None`` only when absent."""
    raw = _read_evidence_file(launch_aborted_path(machine_root, project_id, attempt_id), "launch_aborted")
    if raw is None:
        return None
    record = LaunchAbortedRecord.from_dict(raw)
    _verify_record_location(
        "launch_aborted",
        actual_project_id=record.project_id,
        actual_attempt_id=record.attempt_id,
        expected_project_id=project_id,
        expected_attempt_id=attempt_id,
    )
    return record


def read_launch_intent(
    machine_root: Path,
    project_id: ProjectId,
    attempt_id: AttemptId,
) -> LaunchIntentRecord | None:
    """Read and strictly validate ``intent.json``, returning ``None`` only when absent."""
    raw = _read_evidence_file(intent_path(machine_root, project_id, attempt_id), "intent")
    if raw is None:
        return None
    record = LaunchIntentRecord.from_dict(raw)
    _verify_record_location(
        "intent",
        actual_project_id=record.claimant.project_id,
        actual_attempt_id=record.claimant.attempt_id,
        expected_project_id=project_id,
        expected_attempt_id=attempt_id,
    )
    return record


def read_registration(
    machine_root: Path,
    project_id: ProjectId,
    attempt_id: AttemptId,
) -> RegistrationRecord | None:
    """Read and strictly validate ``registration.json``, returning ``None`` only when absent."""
    raw = _read_evidence_file(registration_path(machine_root, project_id, attempt_id), "registration")
    if raw is None:
        return None
    record = RegistrationRecord.from_dict(raw)
    _verify_record_location(
        "registration",
        actual_project_id=record.project_id,
        actual_attempt_id=record.attempt_id,
        expected_project_id=project_id,
        expected_attempt_id=attempt_id,
    )
    return record


def read_exit(
    machine_root: Path,
    project_id: ProjectId,
    attempt_id: AttemptId,
) -> ExitRecord | None:
    """Read and strictly validate ``exit.json``, returning ``None`` only when absent."""
    raw = _read_evidence_file(exit_path(machine_root, project_id, attempt_id), "exit")
    if raw is None:
        return None
    record = ExitRecord.from_dict(raw)
    _verify_record_location(
        "exit",
        actual_project_id=record.project_id,
        actual_attempt_id=record.attempt_id,
        expected_project_id=project_id,
        expected_attempt_id=attempt_id,
    )
    return record


def read_launch_spawn_failed(
    machine_root: Path,
    project_id: ProjectId,
    attempt_id: AttemptId,
    *,
    reader: Any = None,
) -> Mapping[str, Any] | None:
    """Read and strictly validate ``launch_spawn_failed.json``, returning ``None`` only when absent."""
    target = launch_spawn_failed_path(machine_root, project_id, attempt_id)
    read_fn = read_json_limited if reader is None else reader
    try:
        raw = read_fn(target, max_bytes=LAUNCH_SPAWN_FAILED_MAX_BYTES, record_type="launch_spawn_failed")
    except FileNotFoundError:
        return None
    except (SymlinkRejectedError, InvalidFileTypeError, RecordSizeError, StrictJsonError, UnicodeDecodeError) as exc:
        raise _raise_corrupt("launch_spawn_failed", exc) from exc
    except OSError as exc:
        raise _raise_corrupt("launch_spawn_failed", exc) from exc
    if not isinstance(raw, Mapping):
        raise _raise_corrupt(
            "launch_spawn_failed",
            ValidationError("not_mapping", "launch_spawn_failed must be a JSON object."),
        )
    try:
        _require_header(raw.get("schema_version"), raw.get("kind"), "launch_spawn_failed")
        raw_code = raw.get("observed_exit_code")
        if type(raw_code) is not int or raw_code == 0:
            raise ValidationError(
                "invalid_observed_exit_code",
                "launch_spawn_failed.observed_exit_code must be a nonzero strict int.",
            )
        actual_project_id = ProjectId(raw.get("project_id"))  # type: ignore[arg-type]
        actual_task_id = TaskId(raw.get("task_id"))  # type: ignore[arg-type]
        actual_attempt_id = AttemptId.parse(raw.get("attempt_id"))  # type: ignore[arg-type]
        actual_attempt_number = require_strict_int(raw.get("attempt_number"), "attempt_number", min_value=1)
    except ValidationError as exc:
        raise _raise_corrupt("launch_spawn_failed", exc) from exc
    if actual_attempt_id.task_id != actual_task_id or actual_attempt_id.attempt_number != actual_attempt_number:
        raise _raise_corrupt(
            "launch_spawn_failed",
            ValidationError("attempt_identity_mismatch", "launch_spawn_failed attempt identity mismatch."),
        )
    _verify_record_location(
        "launch_spawn_failed",
        actual_project_id=actual_project_id,
        actual_attempt_id=actual_attempt_id,
        expected_project_id=project_id,
        expected_attempt_id=attempt_id,
    )
    return raw


__all__ = (
    "EVIDENCE_MAX_BYTES",
    "EVIDENCE_SCHEMA_VERSION",
    "LAUNCH_SPAWN_FAILED_FILENAME",
    "LAUNCH_SPAWN_FAILED_MAX_BYTES",
    "PROGRESS_MAILBOX_FILENAME",
    "EvidenceRecord",
    "ExitRecord",
    "IntentPendingRecord",
    "LaunchAbortedRecord",
    "LaunchIntentRecord",
    "RegistrationRecord",
    "attempt_evidence_dir",
    "evidence_record_digest",
    "exit_path",
    "intent_path",
    "intent_pending_path",
    "launch_aborted_path",
    "launch_spawn_failed_path",
    "progress_mailbox_path",
    "read_exit",
    "read_intent_pending",
    "read_launch_aborted",
    "read_launch_intent",
    "read_launch_spawn_failed",
    "read_registration",
    "registration_path",
    "termination_dir",
    "write_exit",
    "write_intent_pending",
    "write_launch_aborted",
    "write_launch_intent",
    "write_registration",
)
