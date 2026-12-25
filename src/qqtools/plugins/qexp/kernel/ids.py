"""Strongly typed identifiers, anti-ABA primitives, handoff carriers, and pure sharding."""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final
from uuid import UUID

from .errors import InvariantViolationError, ValidationError

_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9._-]+\Z", re.ASCII)
_MACHINE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}\Z", re.ASCII)
_GROUP_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}\Z", re.ASCII)
_COMPACT_TASK_ID_RE = re.compile(r"^[0-9a-hjkmnp-tv-z]{12}\Z", re.ASCII)
_ATTEMPT_ID_RE = re.compile(r"^([0-9a-hjkmnp-tv-z]{12})-attempt-([1-9][0-9]*)\Z", re.ASCII)
_HEX_LOWER_RE = re.compile(r"^[0-9a-f]+\Z", re.ASCII)
_HEX_SHARD_RE = re.compile(r"^0[0-9a-f]\Z", re.ASCII)
_GPU_LIST_RE = re.compile(r"^[0-9]+(?:,[0-9]+)*\Z", re.ASCII)

_RESERVED_GROUP_NAMES: frozenset[str] = frozenset({"experiments", "qqtools_internal"})
_FIXED_SCOPE_KEYS: frozenset[str] = frozenset({"ready:catalog", "ready:standalone", "dep:graph"})
MAX_GPU_INDEX: Final[int] = 9_999


class ProtocolBounds:
    """Cross-subsystem frozen numeric protocol limits (no storage layout shard counts)."""

    TASK_ID_LENGTH: Final[int] = 12
    TASK_ID_ALPHABET: Final[str] = "0123456789abcdefghjkmnpqrstvwxyz"
    MAX_IDENTIFIER_LENGTH: Final[int] = 128
    MAX_GROUP_NAME_LENGTH: Final[int] = 64
    MAX_MACHINE_NAME_LENGTH: Final[int] = 64
    MAX_AGENT_VERSION_LENGTH: Final[int] = 64
    MAX_PATH_BYTES: Final[int] = 4096
    # Protocol I: Task aggregate and CAS
    TASK_MAX_BYTES: Final[int] = 16_384
    TASK_HOT_DECISIONS_MAX_ITEMS: Final[int] = 32
    TASK_HOT_DECISIONS_MAX_BYTES: Final[int] = 4_096
    TASK_HOT_DETACHED_MAX_ITEMS: Final[int] = 4
    TASK_HOT_DETACHED_MAX_BYTES: Final[int] = 1_024
    CAS_NO_REUSE_DEPTH_THRESHOLD: Final[int] = 128
    # Protocol II & V: Isolation and telemetry
    WORKER_SANDBOX_MAX_SLOTS: Final[int] = 4
    LOCAL_RESPONSIBILITY_BACKPRESSURE_LIMIT: Final[int] = 4_096
    DIAGNOSTIC_FAULTS_MAX_BYTES: Final[int] = 128 * 1024
    # Protocol III: Dual-bounded Submission paging
    SUBMISSION_MAX_PAGE_ITEMS: Final[int] = 64
    SUBMISSION_MAX_PAGE_BYTES: Final[int] = 16_384
    # TaskEnv bounds
    MAX_ENV_KEYS: Final[int] = 128
    MAX_ENV_VALUE_BYTES: Final[int] = 16 * 1024
    MAX_ENV_TOTAL_BYTES: Final[int] = 64 * 1024


# ---------------------------------------------------------------------------
# Strict scalar and string validators
# ---------------------------------------------------------------------------


def require_strict_int(
    value: object,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    """Require an exact ``int`` (rejects ``bool``, subclasses, floats, and strings)."""
    if type(value) is not int:
        raise ValidationError("expected_strict_int", f"{name} must be a strict int, got {type(value).__name__}.")
    if min_value is not None and value < min_value:
        raise ValidationError("int_out_of_range", f"{name} must be >= {min_value}, got {value}.")
    if max_value is not None and value > max_value:
        raise ValidationError("int_out_of_range", f"{name} must be <= {max_value}, got {value}.")
    return value


def require_finite_float(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    """Require a finite float/int value (rejects ``bool``, ``NaN``, and ``±inf``)."""
    if type(value) is bool or type(value) not in (int, float):
        raise ValidationError("expected_finite_float", f"{name} must be a finite number, got {type(value).__name__}.")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValidationError("non_finite_float", f"{name} overflows float range.") from exc
    if not math.isfinite(result):
        raise ValidationError("non_finite_float", f"{name} must be finite, got {result!r}.")
    if min_value is not None and result < min_value:
        raise ValidationError("float_out_of_range", f"{name} must be >= {min_value}, got {result}.")
    if max_value is not None and result > max_value:
        raise ValidationError("float_out_of_range", f"{name} must be <= {max_value}, got {result}.")
    return result


def require_strict_bool(value: object, name: str) -> bool:
    """Require an exact ``bool``."""
    if type(value) is not bool:
        raise ValidationError("expected_strict_bool", f"{name} must be a strict bool, got {type(value).__name__}.")
    return value


def require_bounded_utf8(
    value: object,
    name: str,
    *,
    max_bytes: int,
    allow_empty: bool = False,
    reject_control: bool = True,
) -> str:
    """Validate UTF-8 text bounds, rejecting NUL, lone surrogates, and optional control chars."""
    require_strict_int(max_bytes, "max_bytes", min_value=0)
    require_strict_bool(allow_empty, "allow_empty")
    require_strict_bool(reject_control, "reject_control")
    if type(value) is not str:
        raise ValidationError("expected_str", f"{name} must be a str, got {type(value).__name__}.")
    if not allow_empty and not value:
        raise ValidationError("empty_string", f"{name} must not be empty.")
    for ch in value:
        code_point = ord(ch)
        if code_point == 0:
            raise ValidationError("nul_byte_forbidden", f"{name} must not contain NUL bytes.")
        if 0xD800 <= code_point <= 0xDFFF:
            raise ValidationError("invalid_utf8", f"{name} must not contain lone UTF-16 surrogates.")
        if reject_control and (code_point < 0x20 or 0x7F <= code_point <= 0x9F):
            raise ValidationError("control_char_forbidden", f"{name} must not contain control characters.")
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValidationError("invalid_utf8", f"{name} is not valid UTF-8.") from exc
    if len(encoded) > max_bytes:
        raise ValidationError("string_too_long", f"{name} exceeds {max_bytes} UTF-8 bytes ({len(encoded)}).")
    return value


def require_identifier(
    value: object,
    name: str,
    *,
    max_length: int = ProtocolBounds.MAX_IDENTIFIER_LENGTH,
) -> str:
    """Require a bounded ASCII identifier matching ``^[A-Za-z0-9._-]+$`` and not ``.`` or ``..``."""
    require_strict_int(max_length, "max_length", min_value=1)
    if (
        type(value) is not str
        or not 1 <= len(value) <= max_length
        or _IDENTIFIER_RE.fullmatch(value) is None
        or value in {".", ".."}
    ):
        raise ValidationError("invalid_identifier", f"{name} must be a valid bounded identifier: {value!r}.")
    return value


def require_canonical_uuid(value: object, name: str) -> str:
    """Require a canonical lowercase hyphenated RFC4122 UUID string."""
    if type(value) is not str:
        raise ValidationError("invalid_uuid", f"{name} must be a canonical UUID string.")
    try:
        parsed = UUID(value)
    except ValueError as exc:
        raise ValidationError("invalid_uuid", f"{name} is not a valid UUID: {value!r}.") from exc
    if str(parsed) != value:
        raise ValidationError("invalid_uuid", f"{name} must be in canonical lowercase UUID form: {value!r}.")
    return value


def require_hex_token(
    value: object,
    name: str,
    *,
    min_length: int,
    max_length: int | None = None,
) -> str:
    """Require a lowercase hexadecimal token of bounded length."""
    require_strict_int(min_length, "min_length", min_value=1)
    upper = min_length if max_length is None else require_strict_int(max_length, "max_length", min_value=min_length)
    if type(value) is not str or not min_length <= len(value) <= upper or _HEX_LOWER_RE.fullmatch(value) is None:
        raise ValidationError(
            "invalid_hex_token",
            f"{name} must be {min_length}..{upper} lowercase hex characters: {value!r}.",
        )
    return value


def validate_agent_version(value: object) -> str:
    """Require a bounded, printable single-line agent version label."""
    if type(value) is not str or not 0 < len(value) <= ProtocolBounds.MAX_AGENT_VERSION_LENGTH:
        raise ValidationError("invalid_agent_version", f"Invalid agent version: {value!r}.")
    if any(
        ch.isspace() or ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F or unicodedata.category(ch).startswith("C")
        for ch in value
    ):
        raise ValidationError("invalid_agent_version", f"Invalid agent version: {value!r}.")
    return value


def canonical_gpu_ids(ids: Iterable[int], *, allow_empty: bool = True) -> tuple[int, ...]:
    """Validate and return sorted unique nonnegative strict-int GPU indices."""
    require_strict_bool(allow_empty, "allow_empty")
    if isinstance(ids, (str, bytes, bytearray, Mapping)) or not isinstance(ids, Iterable):
        raise ValidationError("invalid_gpu_ids", "GPU IDs must be an iterable of nonnegative integers.")
    values = tuple(ids)
    for item in values:
        require_strict_int(item, "gpu_id", min_value=0, max_value=MAX_GPU_INDEX)
    if not allow_empty and not values:
        raise ValidationError("empty_gpu_ids", "GPU ID list must not be empty.")
    if len(set(values)) != len(values):
        raise ValidationError("duplicate_gpu_ids", "GPU IDs must not contain duplicates.")
    return tuple(sorted(values))


def parse_gpu_id_list(raw: object) -> tuple[int, ...]:
    """Parse a strict, nonempty comma-separated ASCII GPU index list."""
    if type(raw) is not str or not raw or _GPU_LIST_RE.fullmatch(raw) is None:
        raise ValidationError(
            "invalid_gpu_id_list",
            "GPU IDs must be a nonempty comma-separated list of ASCII nonnegative integers "
            "without whitespace, signs, ranges, duplicates, or trailing separators.",
        )
    try:
        values = tuple(int(part, 10) for part in raw.split(","))
    except ValueError as exc:
        raise ValidationError(
            "invalid_gpu_id_list",
            "GPU ID integer exceeds supported decimal conversion limit.",
        ) from exc
    return canonical_gpu_ids(values, allow_empty=False)


# ---------------------------------------------------------------------------
# Strongly typed entity identifiers
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ProjectId:
    """Bounded project identifier."""

    value: str

    def __post_init__(self) -> None:
        require_identifier(self.value, "project_id")


@dataclass(frozen=True, slots=True, order=True)
class MachineName:
    """Canonical machine identifier (``<= 64``, leading char not ``.``/``-``, no ``..``)."""

    value: str

    def __post_init__(self) -> None:
        if (
            type(self.value) is not str
            or _MACHINE_NAME_RE.fullmatch(self.value) is None
            or self.value[0] in ".-"
            or ".." in self.value
        ):
            raise ValidationError("invalid_machine_name", f"Invalid MachineName: {self.value!r}.")


@dataclass(frozen=True, slots=True)
class RuntimeId:
    """64-char lowercase hex machine-runtime identifier."""

    value: str

    def __post_init__(self) -> None:
        require_hex_token(self.value, "runtime_id", min_length=64)


@dataclass(frozen=True, slots=True)
class InstanceId:
    """32-char lowercase hex Agent daemon instance identifier."""

    value: str

    def __post_init__(self) -> None:
        require_hex_token(self.value, "instance_id", min_length=32)


@dataclass(frozen=True, slots=True)
class HostId:
    """Bounded host identifier (e.g. ``/etc/machine-id``) guarding against cross-host collisions."""

    value: str

    def __post_init__(self) -> None:
        require_identifier(self.value, "host_id", max_length=ProtocolBounds.MAX_IDENTIFIER_LENGTH)


@dataclass(frozen=True, slots=True, order=True)
class TaskId:
    """12-character Crockford Base32 task identifier (60-bit entropy, path-safe across OSes)."""

    value: str

    def __post_init__(self) -> None:
        if type(self.value) is not str or _COMPACT_TASK_ID_RE.fullmatch(self.value) is None:
            raise ValidationError("invalid_task_id", f"TaskId must match 12-char compact alphabet: {self.value!r}.")

    @classmethod
    def from_entropy(cls, raw_bytes: bytes) -> TaskId:
        """Deterministically construct a TaskId from caller-supplied ``>= 8`` bytes of entropy."""
        if type(raw_bytes) is not bytes or len(raw_bytes) < 8:
            raise ValidationError("invalid_entropy", "TaskId.from_entropy requires at least 8 bytes.")
        bits = int.from_bytes(raw_bytes[:8], "big") & ((1 << 60) - 1)
        chars = [ProtocolBounds.TASK_ID_ALPHABET[(bits >> (5 * (11 - i))) & 0x1F] for i in range(12)]
        return cls("".join(chars))


@dataclass(frozen=True, slots=True, order=True)
class AttemptId:
    """Structurally binds ``(task_id, attempt_number)`` to prevent mismatch bugs."""

    task_id: TaskId
    attempt_number: int

    def __post_init__(self) -> None:
        if type(self.task_id) is not TaskId:
            raise ValidationError("invalid_attempt_id", "AttemptId.task_id must be a TaskId.")
        require_strict_int(self.attempt_number, "attempt_number", min_value=1)

    @property
    def value(self) -> str:
        """Return canonical ``<task_id>-attempt-<n>`` string representation."""
        return f"{self.task_id.value}-attempt-{self.attempt_number}"

    @classmethod
    def parse(cls, raw: str) -> AttemptId:
        """Parse canonical ``<task_id>-attempt-<n>`` string into an ``AttemptId``."""
        if type(raw) is not str:
            raise ValidationError("invalid_attempt_id", "AttemptId must be a string.")
        match = _ATTEMPT_ID_RE.fullmatch(raw)
        if match is None:
            raise ValidationError("invalid_attempt_id", f"Malformed AttemptId: {raw!r}.")
        try:
            attempt_number = int(match.group(2), 10)
        except ValueError as exc:
            raise ValidationError(
                "invalid_attempt_id",
                "AttemptId attempt number exceeds supported decimal conversion limit.",
            ) from exc
        return cls(TaskId(match.group(1)), attempt_number)


@dataclass(frozen=True, slots=True, order=True)
class GroupName:
    """Canonical group identifier forbidding reserved names, leading ``.``/``-``, and ``..``."""

    value: str

    def __post_init__(self) -> None:
        if (
            type(self.value) is not str
            or _GROUP_NAME_RE.fullmatch(self.value) is None
            or self.value[0] in ".-"
            or ".." in self.value
            or self.value in _RESERVED_GROUP_NAMES
        ):
            raise ValidationError("invalid_group_name", f"Invalid or reserved GroupName: {self.value!r}.")


@dataclass(frozen=True, slots=True)
class AcquisitionId:
    """Bounded local capacity acquisition identifier."""

    value: str

    def __post_init__(self) -> None:
        require_identifier(self.value, "acquisition_id")


@dataclass(frozen=True, slots=True)
class OperationId:
    """Bounded shared operation / obligation identifier."""

    value: str

    def __post_init__(self) -> None:
        require_identifier(self.value, "operation_id")


@dataclass(frozen=True, slots=True)
class TxId:
    """Bounded shared transaction identifier."""

    value: str

    def __post_init__(self) -> None:
        require_identifier(self.value, "tx_id")


@dataclass(frozen=True, slots=True)
class LaunchId:
    """Bounded launch authorization identifier."""

    value: str

    def __post_init__(self) -> None:
        require_identifier(self.value, "launch_id")


@dataclass(frozen=True, slots=True)
class GatherId:
    """Bounded gather slot identifier."""

    value: str

    def __post_init__(self) -> None:
        require_identifier(self.value, "gather_id")


@dataclass(frozen=True, slots=True)
class BootId:
    """Canonical lowercase RFC4122 Linux boot UUID."""

    value: str

    def __post_init__(self) -> None:
        require_canonical_uuid(self.value, "boot_id")


@dataclass(frozen=True, slots=True)
class RequestId:
    """Bounded IPC/RPC request identifier."""

    value: str

    def __post_init__(self) -> None:
        require_identifier(self.value, "request_id")


@dataclass(frozen=True, slots=True, order=True)
class ScopeKey:
    """Canonical scope-fence key validated strictly against the 8 frozen families."""

    value: str

    def __post_init__(self) -> None:
        if type(self.value) is not str:
            raise ValidationError("invalid_scope_key", f"ScopeKey must be a str, got {type(self.value).__name__}.")
        if self.value in _FIXED_SCOPE_KEYS:
            return
        try:
            if self.value.startswith("ready:gather."):
                MachineName(self.value.removeprefix("ready:gather."))
                return
            if self.value.startswith("ready:group."):
                GroupName(self.value.removeprefix("ready:group."))
                return
            if self.value.startswith("ready:machine."):
                MachineName(self.value.removeprefix("ready:machine."))
                return
        except ValidationError as exc:
            raise ValidationError("invalid_scope_key", f"Invalid ScopeKey: {self.value!r}.") from exc
        if self.value.startswith("obs:") and _HEX_SHARD_RE.fullmatch(self.value.removeprefix("obs:")) is not None:
            return
        if self.value.startswith("dep:") and _HEX_SHARD_RE.fullmatch(self.value.removeprefix("dep:")) is not None:
            return
        raise ValidationError("invalid_scope_key", f"Invalid ScopeKey: {self.value!r}.")


# ---------------------------------------------------------------------------
# Anti-ABA cryptographic and version primitives (zero cross-type comparisons)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Digest:
    """Immutable 64-char lowercase hex SHA-256 content digest."""

    value: str

    def __post_init__(self) -> None:
        require_hex_token(self.value, "digest", min_length=64)


@dataclass(frozen=True, slots=True)
class Nonce:
    """One-shot replay-protection hex nonce (16..64 lowercase hex chars)."""

    value: str

    def __post_init__(self) -> None:
        require_hex_token(self.value, "nonce", min_length=16, max_length=64)


@dataclass(frozen=True, slots=True, order=True)
class FencingToken:
    """Monotonic ownership fencing token (strict int >= 1)."""

    value: int

    def __post_init__(self) -> None:
        require_strict_int(self.value, "fencing_token", min_value=1)

    def next(self) -> FencingToken:
        """Return the strictly incremented fencing token."""
        return FencingToken(self.value + 1)


@dataclass(frozen=True, slots=True, order=True)
class Revision:
    """Monotonic single-object revision (strict int >= 0)."""

    value: int

    def __post_init__(self) -> None:
        require_strict_int(self.value, "revision", min_value=0)

    def next(self) -> Revision:
        """Return the strictly incremented revision."""
        return Revision(self.value + 1)


@dataclass(frozen=True, slots=True)
class ExpectedRevision:
    """CAS expected revision wrapper (deliberately unordered; compare via ``matches``)."""

    value: Revision

    def __post_init__(self) -> None:
        if type(self.value) is not Revision:
            raise ValidationError("invalid_expected_revision", "ExpectedRevision requires a Revision instance.")

    def matches(self, actual: Revision) -> bool:
        """Return True iff ``actual`` is an exact ``Revision`` matching this expectation."""
        if type(actual) is not Revision:
            raise ValidationError("type_mismatch", "ExpectedRevision.matches requires a Revision instance.")
        return self.value == actual


@dataclass(frozen=True, slots=True, order=True)
class Generation:
    """Monotonic integer generation counter (strict int >= 1)."""

    value: int

    def __post_init__(self) -> None:
        require_strict_int(self.value, "generation", min_value=1)

    def next(self) -> Generation:
        """Return the strictly incremented generation."""
        return Generation(self.value + 1)


@dataclass(frozen=True, slots=True, order=True)
class Epoch:
    """Monotonic epoch counter (strict int >= 0)."""

    value: int

    def __post_init__(self) -> None:
        require_strict_int(self.value, "epoch", min_value=0)

    def next(self) -> Epoch:
        """Return the strictly incremented epoch."""
        return Epoch(self.value + 1)


@dataclass(frozen=True, slots=True)
class Incarnation:
    """Unique incarnation identifier guarding recreated cells/bindings against ABA."""

    value: str

    def __post_init__(self) -> None:
        require_identifier(self.value, "incarnation", max_length=ProtocolBounds.MAX_IDENTIFIER_LENGTH)


@dataclass(frozen=True, slots=True)
class CasPrecondition:
    """Compound anti-ABA CAS precondition binding revision with optional incarnation/token."""

    expected_revision: ExpectedRevision
    incarnation: Incarnation | None = None
    fencing_token: FencingToken | None = None

    def __post_init__(self) -> None:
        if type(self.expected_revision) is not ExpectedRevision:
            raise ValidationError(
                "invalid_expected_revision",
                "CasPrecondition.expected_revision must be an ExpectedRevision.",
            )
        if self.incarnation is not None and type(self.incarnation) is not Incarnation:
            raise ValidationError("invalid_incarnation", "CasPrecondition.incarnation must be an Incarnation or None.")
        if self.fencing_token is not None and type(self.fencing_token) is not FencingToken:
            raise ValidationError(
                "invalid_fencing_token",
                "CasPrecondition.fencing_token must be a FencingToken or None.",
            )

    def satisfied_by(
        self,
        *,
        actual_revision: Revision,
        actual_incarnation: Incarnation | None = None,
        actual_token: FencingToken | None = None,
    ) -> bool:
        """Return True iff actual revision (and any constrained incarnation/token) match."""
        if not self.expected_revision.matches(actual_revision):
            return False
        if self.incarnation is not None and self.incarnation != actual_incarnation:
            return False
        if self.fencing_token is not None and self.fencing_token != actual_token:
            return False
        return True


# ---------------------------------------------------------------------------
# Composite identities
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BindingOwner:
    """Identifies one machine's binding generation within a project."""

    project_id: ProjectId
    machine_name: MachineName
    binding_gen: Incarnation

    def __post_init__(self) -> None:
        if type(self.project_id) is not ProjectId:
            raise ValidationError("invalid_project_id", "BindingOwner.project_id must be a ProjectId.")
        if type(self.machine_name) is not MachineName:
            raise ValidationError("invalid_machine_name", "BindingOwner.machine_name must be a MachineName.")
        if type(self.binding_gen) is not Incarnation:
            raise ValidationError("invalid_incarnation", "BindingOwner.binding_gen must be an Incarnation.")


@dataclass(frozen=True, slots=True)
class ProcessIdentity:
    """Cross-host, cross-reboot exact identity of a process group and optional wrapper."""

    host_id: HostId
    boot_id: BootId
    pid_ns: int
    wrapper_pid: int | None
    wrapper_start_ticks: int | None
    process_group_id: int
    process_group_start_ticks: int

    def __post_init__(self) -> None:
        if type(self.host_id) is not HostId:
            raise ValidationError("invalid_host_id", "ProcessIdentity.host_id must be a HostId.")
        if type(self.boot_id) is not BootId:
            raise ValidationError("invalid_boot_id", "ProcessIdentity.boot_id must be a BootId.")
        require_strict_int(self.pid_ns, "pid_ns", min_value=1)
        if (self.wrapper_pid is None) != (self.wrapper_start_ticks is None):
            raise ValidationError(
                "invalid_process_identity",
                "wrapper_pid and wrapper_start_ticks must both be None or both be provided.",
            )
        if self.wrapper_pid is not None:
            require_strict_int(self.wrapper_pid, "wrapper_pid", min_value=1)
        if self.wrapper_start_ticks is not None:
            require_strict_int(self.wrapper_start_ticks, "wrapper_start_ticks", min_value=0)
        require_strict_int(self.process_group_id, "process_group_id", min_value=1)
        require_strict_int(self.process_group_start_ticks, "process_group_start_ticks", min_value=0)

    def matches(self, other: ProcessIdentity) -> bool:
        """Return True iff ``other`` represents the exact same process identity."""
        return self == other

    def to_mapping(self) -> dict[str, Any]:
        """Project fields to a pure primitive-value mapping (no I/O or schema versioning)."""
        return {
            "host_id": self.host_id.value,
            "boot_id": self.boot_id.value,
            "pid_ns": self.pid_ns,
            "wrapper_pid": self.wrapper_pid,
            "wrapper_start_ticks": self.wrapper_start_ticks,
            "process_group_id": self.process_group_id,
            "process_group_start_ticks": self.process_group_start_ticks,
        }

    @classmethod
    def from_mapping(cls, data: object, *, field_name: str = "process_identity") -> ProcessIdentity:
        """Strictly reconstruct a ``ProcessIdentity`` from a primitive-value mapping."""
        mapping = _require_exact_mapping_keys(data, _PROCESS_IDENTITY_KEYS, field_name)
        return cls(
            host_id=HostId(mapping["host_id"]),
            boot_id=BootId(mapping["boot_id"]),
            pid_ns=mapping["pid_ns"],
            wrapper_pid=mapping["wrapper_pid"],
            wrapper_start_ticks=mapping["wrapper_start_ticks"],
            process_group_id=mapping["process_group_id"],
            process_group_start_ticks=mapping["process_group_start_ticks"],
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


def _require_exact_mapping_keys(
    data: object,
    expected_keys: frozenset[str],
    field_name: str,
) -> Mapping[str, Any]:
    if not isinstance(data, Mapping):
        raise ValidationError("expected_mapping", f"{field_name} must be a mapping, got {type(data).__name__}.")
    raw_keys = data.keys()
    if any(type(key) is not str for key in raw_keys):
        raise ValidationError("invalid_mapping_keys", f"{field_name} keys must all be str.")
    actual_keys = frozenset(raw_keys)
    missing = sorted(expected_keys - actual_keys)
    extra = sorted(actual_keys - expected_keys)
    if missing or extra:
        raise ValidationError(
            "invalid_mapping_keys",
            f"{field_name} key mismatch (missing={missing}, extra={extra}).",
        )
    return data


# ---------------------------------------------------------------------------
# Thin zero-logic cross-domain handoff carriers
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LaunchClaimant:
    """Unique creator identity for the bilateral launch gate (13 immutable fields)."""

    runtime_id: RuntimeId
    project_id: ProjectId
    binding_gen: Incarnation
    acquisition_id: AcquisitionId
    attempt_id: AttemptId
    fencing_token: FencingToken
    launch_id: LaunchId
    runner_nonce: Nonce
    host_id: HostId
    boot_id: BootId
    pid_ns: int
    wrapper_pid: int
    wrapper_start_ticks: int

    def __post_init__(self) -> None:
        if type(self.runtime_id) is not RuntimeId:
            raise ValidationError("invalid_runtime_id", "LaunchClaimant.runtime_id must be a RuntimeId.")
        if type(self.project_id) is not ProjectId:
            raise ValidationError("invalid_project_id", "LaunchClaimant.project_id must be a ProjectId.")
        if type(self.binding_gen) is not Incarnation:
            raise ValidationError("invalid_incarnation", "LaunchClaimant.binding_gen must be an Incarnation.")
        if type(self.acquisition_id) is not AcquisitionId:
            raise ValidationError("invalid_acquisition_id", "LaunchClaimant.acquisition_id must be an AcquisitionId.")
        if type(self.attempt_id) is not AttemptId:
            raise ValidationError("invalid_attempt_id", "LaunchClaimant.attempt_id must be an AttemptId.")
        if type(self.fencing_token) is not FencingToken:
            raise ValidationError("invalid_fencing_token", "LaunchClaimant.fencing_token must be a FencingToken.")
        if type(self.launch_id) is not LaunchId:
            raise ValidationError("invalid_launch_id", "LaunchClaimant.launch_id must be a LaunchId.")
        if type(self.runner_nonce) is not Nonce:
            raise ValidationError("invalid_nonce", "LaunchClaimant.runner_nonce must be a Nonce.")
        if type(self.host_id) is not HostId:
            raise ValidationError("invalid_host_id", "LaunchClaimant.host_id must be a HostId.")
        if type(self.boot_id) is not BootId:
            raise ValidationError("invalid_boot_id", "LaunchClaimant.boot_id must be a BootId.")
        require_strict_int(self.pid_ns, "pid_ns", min_value=1)
        require_strict_int(self.wrapper_pid, "wrapper_pid", min_value=1)
        require_strict_int(self.wrapper_start_ticks, "wrapper_start_ticks", min_value=0)

    def to_mapping(self) -> dict[str, Any]:
        """Project fields to a pure primitive-value mapping (no I/O or schema versioning)."""
        return {
            "runtime_id": self.runtime_id.value,
            "project_id": self.project_id.value,
            "binding_gen": self.binding_gen.value,
            "acquisition_id": self.acquisition_id.value,
            "attempt_id": self.attempt_id.value,
            "fencing_token": self.fencing_token.value,
            "launch_id": self.launch_id.value,
            "runner_nonce": self.runner_nonce.value,
            "host_id": self.host_id.value,
            "boot_id": self.boot_id.value,
            "pid_ns": self.pid_ns,
            "wrapper_pid": self.wrapper_pid,
            "wrapper_start_ticks": self.wrapper_start_ticks,
        }

    @classmethod
    def from_mapping(cls, data: object, *, field_name: str = "launch_claimant") -> LaunchClaimant:
        """Strictly reconstruct a ``LaunchClaimant`` from a primitive-value mapping."""
        mapping = _require_exact_mapping_keys(data, _LAUNCH_CLAIMANT_KEYS, field_name)
        return cls(
            runtime_id=RuntimeId(mapping["runtime_id"]),
            project_id=ProjectId(mapping["project_id"]),
            binding_gen=Incarnation(mapping["binding_gen"]),
            acquisition_id=AcquisitionId(mapping["acquisition_id"]),
            attempt_id=AttemptId.parse(mapping["attempt_id"]),
            fencing_token=FencingToken(mapping["fencing_token"]),
            launch_id=LaunchId(mapping["launch_id"]),
            runner_nonce=Nonce(mapping["runner_nonce"]),
            host_id=HostId(mapping["host_id"]),
            boot_id=BootId(mapping["boot_id"]),
            pid_ns=mapping["pid_ns"],
            wrapper_pid=mapping["wrapper_pid"],
            wrapper_start_ticks=mapping["wrapper_start_ticks"],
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


class ConsumeLaunchStatus(StrEnum):
    """Four-state result enum for the shared launch-gate consume protocol."""

    FIRST_GRANTED = "first_granted"
    ALREADY_CONSUMED = "already_consumed"
    REVOKED = "revoked"
    UNKNOWN = "unknown"


class TxSubjectKind(StrEnum):
    """Six-state subject classification for isolated transactions and ScopeFence checks."""

    COMMIT_CLAIM = "commit_claim"
    AUTHORIZE_LAUNCH = "authorize_launch"
    TERMINATION_SIGNAL = "termination_signal"
    TERMINAL_ATTEMPT = "terminal_attempt"
    HISTORICAL_TERMINAL = "historical_terminal"
    TASK_WORKLOAD_MUTATION = "task_workload_mutation"


class TxDecisionStatus(StrEnum):
    """Three-state durable outcome classification for shared transactions."""

    COMMITTED = "committed"
    SEALED_REJECTED = "sealed_rejected"
    TASK_CLEANED = "task_cleaned"


# ---------------------------------------------------------------------------
# Non-overcommitable resource vector (K1 so both budget and models share one type)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ResourceVector:
    """Non-overcommitable GPU/CPU resource vector shared across scheduling and capacity."""

    gpus: int = 0
    cpus: int = 0

    def __post_init__(self) -> None:
        require_strict_int(self.gpus, "gpus", min_value=0)
        require_strict_int(self.cpus, "cpus", min_value=0)

    def fits_within(self, available: ResourceVector) -> bool:
        """Return True iff both dimensions are <= ``available``."""
        if type(available) is not ResourceVector:
            raise ValidationError("type_mismatch", "available must be a ResourceVector.")
        return self.gpus <= available.gpus and self.cpus <= available.cpus

    def __add__(self, other: ResourceVector) -> ResourceVector:
        if type(other) is not ResourceVector:
            return NotImplemented
        return ResourceVector(gpus=self.gpus + other.gpus, cpus=self.cpus + other.cpus)

    def subtract_checked(self, usage: ResourceVector) -> ResourceVector:
        """Subtract ``usage`` from ``self``, raising ``InvariantViolationError`` on underflow."""
        if type(usage) is not ResourceVector:
            raise ValidationError("type_mismatch", "usage must be a ResourceVector.")
        if not usage.fits_within(self):
            raise InvariantViolationError(
                "resource_underflow",
                f"Cannot subtract {usage!r} from {self!r}.",
            )
        return ResourceVector(gpus=self.gpus - usage.gpus, cpus=self.cpus - usage.cpus)


# ---------------------------------------------------------------------------
# Layout-free deterministic math operators
# ---------------------------------------------------------------------------


def stable_shard_index(key: str, shard_count: int) -> int:
    """Return a PYTHONHASHSEED-independent shard index in ``[0, shard_count)`` using BLAKE2b."""
    require_bounded_utf8(key, "key", max_bytes=1024, allow_empty=False, reject_control=False)
    require_strict_int(shard_count, "shard_count", min_value=1, max_value=1 << 31)
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % shard_count


def machine_subset_id(machines: Iterable[MachineName]) -> str:
    """Return the canonical 12-hex identifier for a subset of at least 2 distinct machines."""
    names: set[str] = set()
    for machine in machines:
        if type(machine) is not MachineName:
            raise ValidationError("invalid_machine_name", "machine_subset_id requires MachineName instances.")
        names.add(machine.value)
    ordered = sorted(names)
    if len(ordered) < 2:
        raise ValidationError("invalid_machine_subset", "machine_subset_id requires >= 2 distinct machines.")
    return hashlib.sha256(",".join(ordered).encode("utf-8")).hexdigest()[:12]


__all__ = (
    "MAX_GPU_INDEX",
    "AcquisitionId",
    "AttemptId",
    "BindingOwner",
    "BootId",
    "CasPrecondition",
    "ConsumeLaunchStatus",
    "Digest",
    "Epoch",
    "ExpectedRevision",
    "FencingToken",
    "GatherId",
    "Generation",
    "GroupName",
    "HostId",
    "Incarnation",
    "InstanceId",
    "LaunchClaimant",
    "LaunchId",
    "MachineName",
    "Nonce",
    "OperationId",
    "ProcessIdentity",
    "ProjectId",
    "ProtocolBounds",
    "RequestId",
    "ResourceVector",
    "Revision",
    "RuntimeId",
    "ScopeKey",
    "TaskId",
    "TxDecisionStatus",
    "TxId",
    "TxSubjectKind",
    "canonical_gpu_ids",
    "machine_subset_id",
    "parse_gpu_id_list",
    "require_bounded_utf8",
    "require_canonical_uuid",
    "require_finite_float",
    "require_hex_token",
    "require_identifier",
    "require_strict_bool",
    "require_strict_int",
    "stable_shard_index",
    "validate_agent_version",
)
