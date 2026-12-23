"""Pure M1 Idle Job config, validation, and read-only status/capability projection.

Strict leaf inside ``qexp.machine``: never imports ``.config`` or ``.capacity``,
and never treats ``idle-job/status.json`` as execution authority.
"""

from __future__ import annotations

import math
import os
import posixpath
import re
import shlex
import stat
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Any, Final, Literal, Protocol

from ..kernel import (
    Digest,
    IdleJobState,
    InstanceId,
    ReasonRef,
    Revision,
    RuntimeId,
    ValidationError,
    canonical_gpu_ids,
    is_valid_utc_timestamp,
    require_finite_float,
    require_strict_bool,
    require_strict_int,
)
from ..storage import (
    InvalidFileTypeError,
    RecordSizeError,
    StrictJsonError,
    SymlinkRejectedError,
    canonical_json_digest,
    inspect_mapping_keys,
    open_directory_nofollow,
    read_json_limited_at,
    require_mapping_exact_keys,
    require_strict_str,
)
from .errors import MachineConfigError
from .paths import MACHINE_SCHEMA_VERSION, MachinePaths

IDLE_CONFIG_MAX_BYTES: Final[int] = 16_384
MAX_IDLE_STATUS_BYTES: Final[int] = 65_536
IDLE_JOB_STATUS_VERSION: Final[int] = 1
DEFAULT_IDLE_DELAY_SECONDS: Final[int] = 60
DEFAULT_STOP_TIMEOUT_SECONDS: Final[int] = 10
MAX_IDLE_JOB_COMMAND_LENGTH: Final[int] = 4_096
MAX_IDLE_JOB_GPU_SELECTORS: Final[int] = 256
MAX_IDLE_JOB_STOP_TIMEOUT_SECONDS: Final[float] = 300.0
DEMAND_DETAIL_MEMBER: Final[str] = "idle_job_demand_detail"
INTERVAL_DETAIL_MEMBER: Final[str] = "idle_job_interval_detail"
DEMAND_DETAIL_MAX_LIVE_AGE_SECONDS: Final[float] = 60.0

CapabilityStatus = Literal["disabled", "healthy", "degraded", "blocked", "unknown"]
TrainingAdmissionImpact = Literal["none", "may_block"]

_CONFIG_KEYS = frozenset(
    "schema_version revision enabled command gpu_ids idle_delay_seconds stop_timeout_seconds working_directory".split()
)
_OUTER_REQUIRED_KEYS = frozenset(("schema_version", "startup_sequence", "sample_seq", "idle_job_status"))
_OUTER_ALLOWED_KEYS = _OUTER_REQUIRED_KEYS | frozenset(
    ("instance_id", "runtime_id", "published_at", DEMAND_DETAIL_MEMBER, INTERVAL_DETAIL_MEMBER)
)
_V1_STATUS_KEYS = frozenset(
    "version state reason configured_gpu_ids resolved_gpu_ids process started_at last_exit_reason "
    "next_retry_at log_path config_revision supervision_active runtime_id failure_count".split()
)
_V1_STATUS_STATES = frozenset("disabled waiting running stopping backoff blocked".split())
_V1_DEMAND_CODES = frozenset(
    "dispatch_cycle_incomplete enablement_unready bindings_unknown launch_handoff_pending upgrade_evidence_unknown "
    "upgrade_blocks_idle recovery_enrollment_pending maintenance_retry_pending partition_unknown recovery_unknown "
    "authority_unready demand_census_unknown executor_unready gpu_policy_unknown cpu_policy_unknown "
    "observation_failed".split()
)
_V1_GUARD_REASONS = frozenset(
    "missing_idle_job_activation_writers registration_ineligible registration_expiring_soon "
    "activation_pending lock_busy".split()
)
_V1_UPGRADE_PHASES = frozenset("expansion readiness backfill audit activation contraction".split())
_V1_UPGRADE_STATES = frozenset(
    "idle runnable waiting paused pause_pending repair_required ready_to_resume completed".split()
)
_DEMAND_DETAIL_KEYS = frozenset("code agent_instance_id observed_at since project_count projects".split())
_PROJECT_KEYS = frozenset("project_id migration phase state last_progress_at detail_command".split())
_PROJECT_OPTIONAL_KEYS = frozenset(("blocker", "machines", "evidence_path"))
_INTERVAL_KEYS = frozenset(("idle_elapsed_seconds", "last_reset", "last_stop"))
_INTERVAL_RESET_KEYS = frozenset(("check", "elapsed_seconds", "reset_at"))
_INTERVAL_STOP_KEYS = frozenset(("check", "instance_id", "stopped_at"))
_HEALTHY_WAITING_REASONS = frozenset(
    "idle_delay busy gpu_reserved preparing partition_scan_pending ownership_released "
    "config_changed gpu_changed demand_changed".split()
)
_AGENT_MODES = frozenset(("daemon", "on_demand"))
_SHELL_PUNCT_CHARS = frozenset(";&|<>()")
_ENV_SHORT_OPTIONS_WITH_ARG = frozenset(("-u", "-C"))
_ENV_LONG_OPTIONS_WITH_ARG = (
    "--chdir",
    "--unset",
    "--argv0",
)
_ENV_ALL_LONG_OPTIONS = (
    *_ENV_LONG_OPTIONS_WITH_ARG,
    "--block-signal",
    "--default-signal",
    "--ignore-signal",
    "--ignore-environment",
    "--null",
    "--debug",
    "--list-signal-handling",
    "--split-string",
    "--help",
    "--version",
)
_ENV_ASSIGNMENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")
_SAFE_TOKEN_RE = re.compile(r"[A-Za-z0-9._-]{1,128}\Z", re.ASCII)
_V1_UTC_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?(?:Z|\+00:00)\Z")
_CUDA_PREFIX: Final[str] = "CUDA_VISIBLE_DEVICES="
_MAX_DEMAND_PROJECTS: Final[int] = 3
_MAX_GPU_IDS: Final[int] = 256
_EMPTY_MAP: Mapping[str, object] = MappingProxyType({})
_ACTIVE_LEASE_PHASES: dict[str, tuple[str, IdleJobState]] = {
    "STOPPING": ("stopping", IdleJobState.STOPPING),
    "RUNNING": ("running", IdleJobState.RUNNING),
    "ARMED": ("armed", IdleJobState.RUNNING),
    "PREPARING": ("preparing", IdleJobState.WAITING),
}
_READ_STATUS_ERRORS: tuple[tuple[type[BaseException], str], ...] = (
    (SymlinkRejectedError, "symlink_rejected"),
    (InvalidFileTypeError, "invalid_file_type"),
    (RecordSizeError, "record_too_large"),
    (StrictJsonError, "malformed_status"),
    (OSError, "status_unavailable"),
)
_CAPABILITY_MESSAGES: dict[str, str] = {
    "legacy_idle_layout_detected": "Legacy idle-job layout markers are present.",
    "idle_job_config_corrupt": "Idle job configuration is invalid or unreadable.",
    "preemptible_lease_corrupt": "Preemptible lease record is invalid or unreadable.",
    "foreign_ownership": "Preemptible lease belongs to another runtime identity or generation.",
    "disabled_with_active_lease": "Idle job is disabled while an active lease remains.",
    "agent_unavailable": "Idle job has an active lease, but the agent is not running.",
    "stopping": "Idle job is stopping.",
    "running": "Idle job is running.",
    "armed": "Idle job launch gate is armed.",
    "preparing": "Idle job is preparing to launch.",
    "unknown_lease_phase": "Preemptible lease has an unsupported phase.",
    "idle_job_conflict": "Enabled Idle job conflicts with agent_mode='on_demand'.",
    "malformed_status": "Idle job status record is invalid or unreadable.",
    "foreign_status": "Idle job status record belongs to another machine setup.",
    "disabled": "Idle job is disabled.",
    "preemptible_lease_uninitialized": "Idle job is enabled, but preemptible-lease.json is not initialized.",
    "agent_stopped": "Idle job is enabled, but the agent is stopped.",
    "exit_outcome_unknown": "Previous Idle job exit outcome is unknown.",
    "unknown_demand": "Idle job cannot confirm whether training is idle.",
    "backoff": "Idle job is waiting to retry.",
    "blocked": "Idle job is blocked and needs inspection.",
    "awaiting_supervision": "Idle job is waiting for the agent to report idle status.",
    "healthy_wait": "Idle job is waiting for the next eligible launch window.",
}


class PreemptibleLeaseObservationLike(Protocol):
    """Structural contract matching ``capacity.PreemptibleLeaseObservation``."""

    @property
    def present(self) -> bool: ...
    @property
    def valid(self) -> bool: ...
    @property
    def slot(self) -> Any: ...
    @property
    def reason(self) -> ReasonRef | None: ...
    @property
    def matches_bound_generation(self) -> bool | None: ...


# ---------------------------------------------------------------------------
# Command argv, GPU selector, and config validation helpers
# ---------------------------------------------------------------------------


def _validate_delay(value: object, name: str, *, positive: bool, maximum: float | None = None) -> int | float:
    try:
        numeric = require_finite_float(value, name)
    except ValidationError as exc:
        raise MachineConfigError(f"invalid_{name}", exc.message) from exc
    if (positive and numeric <= 0.0) or (not positive and numeric < 0.0) or (maximum is not None and numeric > maximum):
        raise MachineConfigError(f"invalid_{name}", f"{name} out of range: {numeric!r}.")
    # Preserve exact int vs float type so canonical_json_digest matches raw JSON bit-for-bit.
    return value  # type: ignore[return-value]


def _validate_working_directory(value: object) -> str | None:
    if value is None:
        return None
    if type(value) is not str or not value or "\x00" in value or not posixpath.isabs(value):
        raise MachineConfigError("invalid_working_directory", f"working_directory must be absolute: {value!r}.")
    # Keep raw path spelling so canonical_json_digest matches persisted JSON bit-for-bit.
    return value


def _validate_gpu_selectors(value: object) -> tuple[int, ...]:
    if type(value) is not tuple:
        raise MachineConfigError("invalid_gpu_ids", f"gpu_ids must be a tuple of ints, got {type(value).__name__}.")
    if not value:
        raise MachineConfigError("empty_gpu_ids", "gpu_ids must not be empty.")
    if len(value) > MAX_IDLE_JOB_GPU_SELECTORS:
        raise MachineConfigError("too_many_gpu_ids", f"gpu_ids exceeds {MAX_IDLE_JOB_GPU_SELECTORS} selectors.")
    if len(value) == 1 and type(value[0]) is int and value[0] == -1:
        return (-1,)
    if any(type(selector) is not int or selector < 0 for selector in value):
        raise MachineConfigError(
            "invalid_gpu_ids",
            "gpu_ids must be either (-1,) or unique nonnegative strict ints.",
        )
    if len(set(value)) != len(value):
        raise MachineConfigError("duplicate_gpu_ids", "gpu_ids must not contain duplicates.")
    return value


def _has_forbidden_shell_syntax(command: str) -> bool:
    quote: str | None = None
    index = 0
    while index < len(command):
        ch = command[index]
        if quote == "'":
            if ch == "'":
                quote = None
            index += 1
            continue
        if ch == "\\" and index + 1 < len(command):
            index += 2
            continue
        if ch in ("'", '"') and quote is None:
            quote = ch
        elif ch == '"' and quote == '"':
            quote = None
        elif quote is None and ch in _SHELL_PUNCT_CHARS:
            return True
        elif ch == "`":
            return True
        elif ch == "$" and index + 1 < len(command) and command[index + 1] == "(":
            return True
        index += 1
    return False


def _env_consumes_next_arg(token: str) -> bool:
    if token in _ENV_SHORT_OPTIONS_WITH_ARG:
        return True
    if not token.startswith("--") or "=" in token or token == "--":
        return False
    matches = [opt for opt in _ENV_ALL_LONG_OPTIONS if opt.startswith(token)]
    return len(matches) == 1 and matches[0] in _ENV_LONG_OPTIONS_WITH_ARG


def _validate_env_invocation(argv: tuple[str, ...]) -> None:
    index = 1
    while index < len(argv):
        token = argv[index]
        if token == "--":
            return
        if _ENV_ASSIGNMENT_RE.match(token):
            index += 1
            continue
        next_tokens = (argv[index + 1],) if index + 1 < len(argv) else ()
        split_args: tuple[str, ...] | None = None
        opt_name = token.partition("=")[0]
        if token == "-S" or (token.startswith("-S") and token != "-"):
            split_args = ((token[2:],) if token != "-S" else ()) + next_tokens
        elif len(opt_name) >= 4 and "--split-string".startswith(opt_name):
            split_args = (token.partition("=")[2],) if "=" in token else next_tokens
        elif token.startswith("-") and not token.startswith("--") and len(token) > 2 and "S" in token[1:]:
            suffix = token[token.find("S") + 1 :]
            split_args = ((suffix,) if suffix else ()) + next_tokens
        if split_args is not None:
            for candidate in split_args:
                try:
                    nested = shlex.split(candidate, comments=False, posix=True)
                except ValueError:
                    continue
                if any(part.startswith(_CUDA_PREFIX) for part in nested):
                    raise MachineConfigError("cuda_visible_devices_override", "CUDA_VISIBLE_DEVICES is unsupported.")
            raise MachineConfigError("env_split_string_forbidden", "env -S/--split-string is unsupported.")
        index += 2 if _env_consumes_next_arg(token) else 1
        if not token.startswith("-"):
            return


def parse_idle_command_argv(command: str) -> tuple[str, ...]:
    """Parse an Idle Job command for direct shell-free execution (``shell=False``)."""
    if type(command) is not str or "\x00" in command:
        raise MachineConfigError("invalid_idle_command", "Idle Job command must be a NUL-free str.")
    try:
        encoded_size = len(command.encode("utf-8"))
    except UnicodeEncodeError as exc:
        raise MachineConfigError("invalid_idle_command", "Idle Job command must be valid UTF-8.") from exc
    if encoded_size > MAX_IDLE_JOB_COMMAND_LENGTH:
        raise MachineConfigError("idle_command_too_long", f"Command exceeds {MAX_IDLE_JOB_COMMAND_LENGTH} UTF-8 bytes.")
    if "\n" in command or "\r" in command:
        raise MachineConfigError("multiline_idle_command", "Idle Job command must be a single line.")
    if _has_forbidden_shell_syntax(command):
        raise MachineConfigError("shell_operator_forbidden", "Idle Job command must not contain shell operators.")
    try:
        argv = tuple(shlex.split(command, comments=False, posix=True))
    except ValueError as exc:
        raise MachineConfigError("invalid_idle_command_quoting", f"Invalid quoting: {exc}.") from exc
    if not argv or not argv[0]:
        raise MachineConfigError("empty_idle_command", "Idle Job command must not be empty.")
    if any(token.startswith(_CUDA_PREFIX) for token in argv):
        raise MachineConfigError("cuda_visible_devices_override", "CUDA_VISIBLE_DEVICES overrides are unsupported.")
    if _ENV_ASSIGNMENT_RE.match(argv[0]):
        raise MachineConfigError("shell_env_prefix_forbidden", "Shell env prefixes are unsupported.")
    if posixpath.basename(argv[0]) == "env":
        _validate_env_invocation(argv)
    return argv


def _resolve_gpu_selector_core(
    selectors: tuple[int, ...],
    *,
    visible_gpu_ids: tuple[int, ...],
    draining_gpu_ids: tuple[int, ...],
) -> tuple[tuple[int, ...], tuple[int, ...] | None]:
    """Resolve pre-validated GPU selectors against pre-canonicalized (sorted unique) GPU inventories.

    Callers own all input validation, selector-count limits, and error mapping.
    Returns ``(eligible_gpu_ids, resolved_gpu_ids_or_none)``.
    """
    draining = set(draining_gpu_ids)
    eligible = tuple(gpu_id for gpu_id in visible_gpu_ids if gpu_id not in draining)
    if not eligible:
        return (eligible, None)
    if selectors == (-1,):
        return (eligible, (eligible[-1],))
    allowed = set(eligible)
    if not all(gpu_id in allowed for gpu_id in selectors):
        return (eligible, None)
    return (eligible, tuple(sorted(selectors)))


def resolve_idle_gpu_ids(
    configured_gpu_ids: Sequence[int],
    *,
    visible_gpu_ids: Sequence[int],
    draining_gpu_ids: Sequence[int] = (),
) -> tuple[int, ...]:
    """Resolve ``(-1,)`` or unique explicit GPU selectors against eligible visible GPUs."""
    if isinstance(configured_gpu_ids, (str, bytes, bytearray, Mapping)) or not isinstance(configured_gpu_ids, Sequence):
        raise MachineConfigError("invalid_gpu_ids", "configured_gpu_ids must be a sequence of ints.")
    selectors = _validate_gpu_selectors(tuple(configured_gpu_ids))
    try:
        visible = canonical_gpu_ids(visible_gpu_ids, allow_empty=True)
        draining = canonical_gpu_ids(draining_gpu_ids, allow_empty=True)
    except ValidationError as exc:
        raise MachineConfigError("invalid_gpu_inventory", exc.message) from exc
    eligible, resolved = _resolve_gpu_selector_core(selectors, visible_gpu_ids=visible, draining_gpu_ids=draining)
    if resolved is not None:
        return resolved
    if not eligible:
        raise MachineConfigError("gpu_inventory_unavailable", "Eligible GPU inventory is empty.")
    allowed = set(eligible)
    missing = next(gpu_id for gpu_id in selectors if gpu_id not in allowed)
    raise MachineConfigError(
        "gpu_selector_unavailable",
        f"Idle Job GPU selector {missing} is not in eligible visible GPUs.",
        details={"selector": missing, "eligible_gpu_ids": eligible},
    )


# ---------------------------------------------------------------------------
# IdleJobConfig model and read-only loader
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class IdleJobConfig:
    """Revisioned ``schema_version=2`` config persisted in ``idle-job/config.json``."""

    schema_version: Literal[2] = 2
    revision: Revision = Revision(1)
    enabled: bool = False
    command: str = ""
    gpu_ids: tuple[int, ...] = (-1,)
    idle_delay_seconds: int | float = DEFAULT_IDLE_DELAY_SECONDS
    stop_timeout_seconds: int | float = DEFAULT_STOP_TIMEOUT_SECONDS
    working_directory: str | None = None

    def __post_init__(self) -> None:
        try:
            version = require_strict_int(self.schema_version, "schema_version", min_value=1)
            require_strict_bool(self.enabled, "enabled")
        except ValidationError as exc:
            raise MachineConfigError("invalid_idle_job_config_schema", exc.message) from exc
        if version != MACHINE_SCHEMA_VERSION:
            raise MachineConfigError(
                "invalid_idle_job_config_schema", f"schema_version must be {MACHINE_SCHEMA_VERSION}."
            )
        if type(self.revision) is not Revision or self.revision.value < 1:
            raise MachineConfigError("invalid_idle_job_config_revision", "revision must be Revision >= 1.")
        if type(self.command) is not str:
            raise MachineConfigError("invalid_idle_command", "command must be a str.")
        if self.command or self.enabled:
            parse_idle_command_argv(self.command)
        object.__setattr__(self, "gpu_ids", _validate_gpu_selectors(self.gpu_ids))
        object.__setattr__(
            self, "idle_delay_seconds", _validate_delay(self.idle_delay_seconds, "idle_delay_seconds", positive=False)
        )
        object.__setattr__(
            self,
            "stop_timeout_seconds",
            _validate_delay(
                self.stop_timeout_seconds,
                "stop_timeout_seconds",
                positive=True,
                maximum=MAX_IDLE_JOB_STOP_TIMEOUT_SECONDS,
            ),
        )
        object.__setattr__(self, "working_directory", _validate_working_directory(self.working_directory))

    @property
    def command_argv(self) -> tuple[str, ...]:
        """Return validated shell-free argv tokens, or ``()`` when disabled with no command."""
        return parse_idle_command_argv(self.command) if self.command else ()

    @property
    def config_digest(self) -> Digest:
        """Canonical SHA-256 digest matching ``capacity._validate_idle_job_config`` bit-for-bit."""
        return Digest(canonical_json_digest(self.to_dict()))

    def to_dict(self) -> dict[str, object]:
        """Serialize to the canonical ``schema_version=2`` dictionary."""
        return {
            "schema_version": self.schema_version,
            "revision": self.revision.value,
            "enabled": self.enabled,
            "command": self.command,
            "gpu_ids": list(self.gpu_ids),
            "idle_delay_seconds": self.idle_delay_seconds,
            "stop_timeout_seconds": self.stop_timeout_seconds,
            "working_directory": self.working_directory,
        }

    @classmethod
    def from_dict(cls, data: object) -> IdleJobConfig:
        """Strictly validate and decode a ``schema_version=2`` ``idle-job/config.json`` object."""
        try:
            mapping = require_mapping_exact_keys(data, _CONFIG_KEYS, record_type="idle-job/config.json")
            version = require_strict_int(mapping["schema_version"], "schema_version", min_value=1)
            revision = require_strict_int(mapping["revision"], "revision", min_value=1)
            enabled = require_strict_bool(mapping["enabled"], "enabled")
        except (StrictJsonError, ValidationError) as exc:
            raise MachineConfigError("invalid_idle_job_config_field", str(exc)) from exc
        if version != MACHINE_SCHEMA_VERSION:
            raise MachineConfigError(
                "invalid_idle_job_config_schema", f"schema_version must be {MACHINE_SCHEMA_VERSION}."
            )
        raw_gpu_ids = mapping["gpu_ids"]
        if type(raw_gpu_ids) is not list:
            raise MachineConfigError("invalid_gpu_ids", "gpu_ids must be a JSON array.")
        return cls(
            schema_version=2,
            revision=Revision(revision),
            enabled=enabled,
            command=mapping["command"],  # type: ignore[arg-type]
            gpu_ids=tuple(raw_gpu_ids),  # type: ignore[arg-type]
            idle_delay_seconds=mapping["idle_delay_seconds"],  # type: ignore[arg-type]
            stop_timeout_seconds=mapping["stop_timeout_seconds"],  # type: ignore[arg-type]
            working_directory=mapping["working_directory"],  # type: ignore[arg-type]
        )


def validate_idle_job_config(
    config_or_raw: IdleJobConfig | Mapping[str, object], *, agent_mode: str | None = None
) -> IdleJobConfig:
    """Validate an ``IdleJobConfig`` (or raw mapping) and optional ``agent_mode`` mutual exclusion."""
    if type(config_or_raw) is IdleJobConfig:
        config = config_or_raw
    elif isinstance(config_or_raw, Mapping):
        config = IdleJobConfig.from_dict(config_or_raw)
    else:
        raise MachineConfigError("invalid_idle_job_config", "Expected IdleJobConfig or Mapping.")
    if agent_mode is not None:
        if type(agent_mode) is not str or agent_mode not in _AGENT_MODES:
            raise MachineConfigError("invalid_agent_mode", f"Invalid agent_mode: {agent_mode!r}.")
        if config.enabled and agent_mode == "on_demand":
            raise MachineConfigError("idle_job_conflict", "Cannot enable idle job while agent_mode='on_demand'.")
    return config


def load_idle_job_config_readonly(paths: MachinePaths) -> IdleJobConfig | None:
    """Read and validate ``idle-job/config.json`` without writes, locks, or symlink following."""
    try:
        with open_directory_nofollow(paths.idle_job_dir) as dir_fd:
            raw = read_json_limited_at(
                dir_fd, "config.json", max_bytes=IDLE_CONFIG_MAX_BYTES, record_type="idle_job_config"
            )
    except (FileNotFoundError, NotADirectoryError):
        return None
    except (SymlinkRejectedError, InvalidFileTypeError, RecordSizeError, StrictJsonError, OSError) as exc:
        raise MachineConfigError(
            "idle_job_config_corrupt", f"Failed to read {paths.idle_job_config_file}: {exc}"
        ) from exc
    return IdleJobConfig.from_dict(raw)


# ---------------------------------------------------------------------------
# Strict permanent v1 idle_job_status validation and read-only loader
# ---------------------------------------------------------------------------


def _is_safe_token(value: object) -> bool:
    return type(value) is str and value not in {".", ".."} and _SAFE_TOKEN_RE.fullmatch(value) is not None


def _is_bounded_printable(value: object, limit: int) -> bool:
    return type(value) is str and 0 < len(value) <= limit and value.isprintable()


def _is_opt_nonempty_str(value: object) -> bool:
    return value is None or (type(value) is str and bool(value))


def _is_nonneg_int(value: object) -> bool:
    return type(value) is int and value >= 0


def _is_finite_number(value: object, *, nonnegative: bool = False) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        number = float(value)
    except OverflowError:
        return False
    return math.isfinite(number) and (not nonnegative or number >= 0.0)


def _is_gpu_id_list(value: object, *, min_id: int, unique: bool) -> bool:
    if value is None:
        return True
    return (
        type(value) is list
        and len(value) <= _MAX_GPU_IDS
        and all(type(gpu_id) is int and gpu_id >= min_id for gpu_id in value)
        and (not unique or len(set(value)) == len(value))
    )


def _parse_v1_utc_epoch(value: object) -> float | None:
    if type(value) is not str or len(value) > 32 or _V1_UTC_RE.fullmatch(value) is None:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return (
        parsed.timestamp()
        if parsed.tzinfo is not None and parsed.utcoffset() == timezone.utc.utcoffset(parsed)
        else None
    )


def _clip_str(value: object, limit: int = 128) -> str | None:
    return value[:limit] if type(value) is str and value else None


def _runtime_id_str(value: object) -> str | None:
    return value.value if type(value) is RuntimeId else _clip_str(value)


_V1_STATUS_VALIDATORS: tuple[tuple[str, Callable[[object], bool]], ...] = (
    ("version", lambda v: type(v) is int and v == IDLE_JOB_STATUS_VERSION),
    ("state", lambda v: type(v) is str and v in _V1_STATUS_STATES),
    ("reason", lambda v: type(v) is str and bool(v)),
    ("configured_gpu_ids", lambda v: _is_gpu_id_list(v, min_id=-1, unique=False)),
    ("resolved_gpu_ids", lambda v: _is_gpu_id_list(v, min_id=0, unique=True)),
    ("process", lambda v: v is None or isinstance(v, Mapping)),
    ("started_at", lambda v: v is None or _parse_v1_utc_epoch(v) is not None),
    ("last_exit_reason", _is_opt_nonempty_str),
    ("next_retry_at", lambda v: v is None or _is_finite_number(v)),
    ("log_path", _is_opt_nonempty_str),
    ("config_revision", lambda v: v is None or _is_nonneg_int(v)),
    ("supervision_active", lambda v: type(v) is bool),
    ("runtime_id", _is_opt_nonempty_str),
    ("failure_count", _is_nonneg_int),
)


def _validate_v1_status(value: object) -> dict[str, object]:
    if not isinstance(value, Mapping) or not inspect_mapping_keys(value, _V1_STATUS_KEYS).is_exact:
        raise ValueError("idle_job_status has invalid structure or fields.")
    for field_name, predicate in _V1_STATUS_VALIDATORS:
        if not predicate(value[field_name]):
            raise ValueError(f"idle_job_status.{field_name} failed strict v1 validation.")
    return dict(value)


def _validate_v1_project(value: object) -> Mapping[str, object] | None:
    if not isinstance(value, Mapping) or (set(value) - _PROJECT_OPTIONAL_KEYS) != _PROJECT_KEYS:
        return None
    if not _is_bounded_printable(value["project_id"], 256):
        return None
    if any(value[key] is not None and not _is_safe_token(value[key]) for key in ("migration", "phase", "state")):
        return None
    phase, state = value["phase"], value["state"]
    if (phase is not None and phase not in _V1_UPGRADE_PHASES) or (
        state is not None and state not in _V1_UPGRADE_STATES
    ):
        return None
    if value["last_progress_at"] is not None and _parse_v1_utc_epoch(value["last_progress_at"]) is None:
        return None
    if value["detail_command"] is not None and not _is_bounded_printable(value["detail_command"], 8192):
        return None
    if "blocker" in value and not _is_safe_token(value["blocker"]):
        return None
    if "machines" in value:
        machines = value["machines"]
        if (
            type(machines) is not list
            or len(machines) > _MAX_DEMAND_PROJECTS
            or not all(_is_safe_token(m) for m in machines)
        ):
            return None
    if "evidence_path" in value:
        ev_path = value["evidence_path"]
        if (
            not _is_bounded_printable(ev_path, 512)
            or posixpath.isabs(ev_path)
            or ".." in ev_path.split("/")
            or "\\" in ev_path
        ):
            return None
    return MappingProxyType(dict(value))


def _validate_v1_demand_detail(
    value: object, *, verified_instance_id: str | None, now: float
) -> dict[str, object] | None:
    if not isinstance(value, Mapping) or (set(value) - {"reason"}) != _DEMAND_DETAIL_KEYS:
        return None
    code = value["code"]
    if type(code) is not str or code not in _V1_DEMAND_CODES:
        return None
    if "reason" in value:
        guard_reason = value["reason"]
        if code != "demand_census_unknown" or type(guard_reason) is not str or guard_reason not in _V1_GUARD_REASONS:
            return None
    observed_ts = _parse_v1_utc_epoch(value["observed_at"])
    since_ts = None if value["since"] is None else _parse_v1_utc_epoch(value["since"])
    count, projects = value["project_count"], value["projects"]
    if (
        not _is_safe_token(value["agent_instance_id"])
        or observed_ts is None
        or (value["since"] is not None and since_ts is None)
        or (count is not None and not _is_nonneg_int(count))
        or type(projects) is not list
        or len(projects) != min(count or 0, _MAX_DEMAND_PROJECTS)
    ):
        return None
    validated: list[Mapping[str, object]] = []
    seen_ids: set[str] = set()
    for entry in projects:
        project = _validate_v1_project(entry)
        if project is None or str(project["project_id"]) in seen_ids:
            return None
        seen_ids.add(str(project["project_id"]))
        validated.append(project)
    live = (
        verified_instance_id is not None
        and verified_instance_id == value["agent_instance_id"]
        and 0.0 <= (now - observed_ts) <= DEMAND_DETAIL_MAX_LIVE_AGE_SECONDS
    )
    elapsed_seconds = (now - since_ts) if (live and since_ts is not None and since_ts <= observed_ts) else None
    return {**value, "projects": tuple(validated), "live": live, "elapsed_seconds": elapsed_seconds}


def _validate_interval_entry(
    entry: object, keys: frozenset[str], time_key: str, *, require_elapsed: bool
) -> Mapping[str, object] | None:
    if entry is None:
        return None
    if not isinstance(entry, Mapping) or not inspect_mapping_keys(entry, keys).is_exact:
        return None
    if not _is_safe_token(entry["check"]) or _parse_v1_utc_epoch(entry[time_key]) is None:
        return None
    if require_elapsed and not _is_finite_number(entry["elapsed_seconds"], nonnegative=True):
        return None
    if not require_elapsed and not _is_safe_token(entry["instance_id"]):
        return None
    return MappingProxyType(dict(entry))


def _validate_v1_interval_detail(value: object) -> dict[str, object] | None:
    if not isinstance(value, Mapping) or not inspect_mapping_keys(value, _INTERVAL_KEYS).is_exact:
        return None
    if not _is_finite_number(value["idle_elapsed_seconds"], nonnegative=True):
        return None
    last_reset = _validate_interval_entry(value["last_reset"], _INTERVAL_RESET_KEYS, "reset_at", require_elapsed=True)
    last_stop = _validate_interval_entry(value["last_stop"], _INTERVAL_STOP_KEYS, "stopped_at", require_elapsed=False)
    if (value["last_reset"] is not None and last_reset is None) or (
        value["last_stop"] is not None and last_stop is None
    ):
        return None
    return {"idle_elapsed_seconds": value["idle_elapsed_seconds"], "last_reset": last_reset, "last_stop": last_stop}


def _parse_outer_metadata(
    envelope: Mapping[str, object],
) -> tuple[int, int, int, str | None, str | None, str | None]:
    diff = inspect_mapping_keys(envelope, _OUTER_ALLOWED_KEYS)
    if diff.non_string_key_types or diff.unknown:
        raise ValueError("status envelope contains invalid or unknown keys.")
    missing = _OUTER_REQUIRED_KEYS - set(envelope.keys())
    if missing:
        raise ValueError(f"status envelope is missing required keys: {', '.join(sorted(missing))}.")
    schema_version = require_strict_int(envelope["schema_version"], "status.schema_version", min_value=1)
    if schema_version != MACHINE_SCHEMA_VERSION:
        raise ValueError(f"status envelope schema_version must be {MACHINE_SCHEMA_VERSION}.")
    startup_sequence = require_strict_int(envelope["startup_sequence"], "status.startup_sequence", min_value=1)
    sample_seq = require_strict_int(envelope["sample_seq"], "status.sample_seq", min_value=1)
    strings: dict[str, str | None] = {}
    for key, max_bytes in (("instance_id", 128), ("runtime_id", 128), ("published_at", 64)):
        raw = envelope.get(key)
        strings[key] = (
            require_strict_str(raw, field_name=f"status.{key}", non_empty=True, max_bytes=max_bytes)
            if raw is not None
            else None
        )
    if strings["published_at"] is not None and not is_valid_utc_timestamp(strings["published_at"]):
        raise ValueError("status.published_at must be a strict UTC timestamp.")
    return (
        schema_version,
        startup_sequence,
        sample_seq,
        strings["instance_id"],
        strings["runtime_id"],
        strings["published_at"],
    )


@dataclass(frozen=True, slots=True)
class IdleJobStatusObservation:
    """Strictly validated advisory observation of ``idle-job/status.json`` (never authoritative)."""

    present: bool
    valid: bool
    state: IdleJobState | None = None
    reason: str | None = None
    status: Mapping[str, object] | None = None
    schema_version: int | None = None
    startup_sequence: int | None = None
    sample_seq: int | None = None
    instance_id: str | None = None
    runtime_id: str | None = None
    published_at: str | None = None
    demand_detail: Mapping[str, object] | None = None
    interval_detail: Mapping[str, object] | None = None
    error_code: str | None = None
    error_detail: str | None = None
    warnings: tuple[str, ...] = ()
    mtime_ns: int | None = None


def read_idle_job_status_readonly(
    paths: MachinePaths,
    *,
    agent_instance_id: InstanceId | str | None = None,
    now: float | None = None,
) -> IdleJobStatusObservation:
    """Read and validate ``idle-job/status.json`` (``O_NOFOLLOW``, 64 KiB cap, zero writes)."""
    if agent_instance_id is None:
        verified_instance: str | None = None
    elif type(agent_instance_id) is InstanceId or (type(agent_instance_id) is str and agent_instance_id):
        verified_instance = agent_instance_id.value if type(agent_instance_id) is InstanceId else agent_instance_id
    else:
        raise MachineConfigError("invalid_agent_instance_id", "Invalid agent_instance_id.")
    wall_now = time.time() if now is None else float(_validate_delay(now, "now", positive=False))
    mtime_ns: int | None = None

    def fail(code: str, detail: str) -> IdleJobStatusObservation:
        return IdleJobStatusObservation(
            present=True,
            valid=False,
            state=IdleJobState.UNKNOWN,
            reason=code,
            error_code=code,
            error_detail=detail,
            mtime_ns=mtime_ns,
        )

    try:
        with open_directory_nofollow(paths.idle_job_dir) as dir_fd:
            meta = os.lstat("status.json", dir_fd=dir_fd)
            if stat.S_ISLNK(meta.st_mode):
                return fail("symlink_rejected", "idle-job/status.json must not be a symlink.")
            if not stat.S_ISREG(meta.st_mode):
                return fail("invalid_file_type", "idle-job/status.json must be a regular file.")
            mtime_ns = meta.st_mtime_ns
            envelope = read_json_limited_at(
                dir_fd, "status.json", max_bytes=MAX_IDLE_STATUS_BYTES, record_type="idle_job_status"
            )
    except (FileNotFoundError, NotADirectoryError):
        return IdleJobStatusObservation(present=False, valid=False)
    except Exception as exc:
        code = next((err_code for err_cls, err_code in _READ_STATUS_ERRORS if isinstance(exc, err_cls)), None)
        if code is None:
            raise
        return fail(code, str(exc))

    try:
        schema_version, startup_sequence, sample_seq, instance_id, outer_rid, published_at = _parse_outer_metadata(
            envelope
        )
        inner = _validate_v1_status(envelope["idle_job_status"])
        if outer_rid is not None and inner["runtime_id"] is not None and outer_rid != inner["runtime_id"]:
            raise ValueError("outer runtime_id disagrees with inner idle_job_status.runtime_id.")
        effective_rid = outer_rid if outer_rid is not None else inner["runtime_id"]
    except (ValidationError, StrictJsonError, RecordSizeError, ValueError, TypeError) as exc:
        return fail("malformed_status", str(exc))

    warnings: list[str] = []
    demand_detail: Mapping[str, object] | None = None
    if envelope.get(DEMAND_DETAIL_MEMBER) is not None:
        parsed_demand = _validate_v1_demand_detail(
            envelope[DEMAND_DETAIL_MEMBER], verified_instance_id=verified_instance, now=wall_now
        )
        if parsed_demand is None:
            warnings.append("invalid_demand_detail")
        elif inner["reason"] == "unknown_demand" and inner["state"] in {"waiting", "stopping"}:
            demand_detail = MappingProxyType(parsed_demand)

    interval_detail: Mapping[str, object] | None = None
    if envelope.get(INTERVAL_DETAIL_MEMBER) is not None:
        parsed_interval = _validate_v1_interval_detail(envelope[INTERVAL_DETAIL_MEMBER])
        if parsed_interval is None:
            warnings.append("invalid_interval_detail")
        else:
            interval_detail = MappingProxyType(parsed_interval)

    frozen_inner: dict[str, object] = {
        key: (
            tuple(value)
            if key in ("configured_gpu_ids", "resolved_gpu_ids") and type(value) is list
            else MappingProxyType(dict(value))
            if key == "process" and isinstance(value, Mapping)
            else value
        )
        for key, value in inner.items()
    }
    return IdleJobStatusObservation(
        present=True,
        valid=True,
        state=IdleJobState(str(inner["state"])),
        reason=str(inner["reason"]),
        status=MappingProxyType(frozen_inner),
        schema_version=schema_version,
        startup_sequence=startup_sequence,
        sample_seq=sample_seq,
        instance_id=instance_id,
        runtime_id=None if effective_rid is None else str(effective_rid),
        published_at=published_at,
        demand_detail=demand_detail,
        interval_detail=interval_detail,
        warnings=tuple(warnings),
        mtime_ns=mtime_ns,
    )


# ---------------------------------------------------------------------------
# Read-only capability assessment (capabilities.idle_job)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class IdleJobCapabilityView:
    """Bounded read-only projection for ``capabilities.idle_job``."""

    status: CapabilityStatus
    code: str
    reason: str
    state: IdleJobState
    requires_action: bool
    training_admission_impact: TrainingAdmissionImpact
    failure_count: int = 0
    configured_gpu_ids: tuple[int, ...] | None = None
    resolved_gpu_ids: tuple[int, ...] | None = None
    last_exit_reason: str | None = None
    next_retry_at: str | None = None
    supervision_active: bool = False
    detail: Mapping[str, object] = field(default_factory=lambda: _EMPTY_MAP)

    def to_dict(self) -> dict[str, object]:
        """Serialize to the canonical ``capabilities.idle_job`` dictionary."""
        return {
            "status": self.status,
            "code": self.code,
            "reason": self.reason,
            "requires_action": self.requires_action,
            "next_action": None,
            "detail": dict(self.detail),
        }


@dataclass(frozen=True, slots=True)
class _LeaseFacts:
    has_lease: bool
    slot_rid: str | None
    phase: str | None
    resolved_gpu_ids: tuple[int, ...] | None
    failure_count: int
    retry_outcome: str | None
    next_retry_at: str | None
    last_exit_reason: str | None


def _extract_lease_facts(lease_obs: PreemptibleLeaseObservationLike) -> _LeaseFacts:
    slot = lease_obs.slot if lease_obs.present and lease_obs.valid else None
    lease = getattr(slot, "lease", None) if slot is not None else None
    retry = getattr(slot, "retry_receipt", None) if slot is not None else None
    raw_gpus = getattr(lease, "resolved_gpu_ids", None) if lease is not None else None
    resolved_gpus = (
        tuple(raw_gpus)
        if type(raw_gpus) in (tuple, list) and len(raw_gpus) <= _MAX_GPU_IDS and all(type(g) is int for g in raw_gpus)
        else None
    )
    raw_failures = getattr(retry, "failure_count", 0) if retry is not None else 0
    outcome = _clip_str(getattr(retry, "outcome", None)) if retry is not None else None
    exit_code = getattr(retry, "exit_code", None) if retry is not None else None
    return _LeaseFacts(
        has_lease=lease is not None,
        slot_rid=_runtime_id_str(getattr(slot, "runtime_id", None)) if slot is not None else None,
        phase=_clip_str(getattr(lease, "phase", None)) if lease is not None else None,
        resolved_gpu_ids=resolved_gpus,
        failure_count=raw_failures if _is_nonneg_int(raw_failures) else 0,
        retry_outcome=outcome,
        next_retry_at=_clip_str(getattr(retry, "next_retry_at", None), 64) if retry is not None else None,
        last_exit_reason=f"exit_code_{exit_code}" if outcome == "failed" and type(exit_code) is int else outcome,
    )


def _attach_advisory_detail(detail: dict[str, object], status_obs: IdleJobStatusObservation) -> None:
    if not status_obs.valid:
        return
    demand = status_obs.demand_detail
    if demand is not None:
        for src_key, dst_key in (("code", "demand_code"), ("reason", "demand_reason")):
            if (text := _clip_str(demand.get(src_key))) is not None:
                detail[dst_key] = text
        if type(demand.get("live")) is bool:
            detail["demand_live"] = demand["live"]
        if _is_finite_number(demand.get("elapsed_seconds")):
            detail["demand_elapsed_seconds"] = float(demand["elapsed_seconds"])  # type: ignore[arg-type]
        raw_projects = demand.get("projects")
        if type(raw_projects) in (tuple, list):
            project_ids = list(
                dict.fromkeys(
                    pid
                    for entry in raw_projects[:_MAX_DEMAND_PROJECTS]
                    if isinstance(entry, Mapping) and (pid := _clip_str(entry.get("project_id"), 256)) is not None
                )
            )
            if project_ids:
                detail["demand_project_ids"] = project_ids
                count = demand.get("project_count")
                if type(count) is int and count >= len(project_ids):
                    detail["demand_project_count"] = count
    interval = status_obs.interval_detail
    if interval is not None and isinstance(last_reset := interval.get("last_reset"), Mapping):
        if (check := _clip_str(last_reset.get("check"))) is not None:
            detail["last_reset_check"] = check
            if (reset_at := _clip_str(last_reset.get("reset_at"), 64)) is not None:
                detail["last_reset_at"] = reset_at


def assess_idle_job_capability(
    *,
    config: IdleJobConfig | None,
    lease_observation: PreemptibleLeaseObservationLike,
    status_observation: IdleJobStatusObservation,
    agent_live: bool,
    config_error: str | None = None,
    legacy_markers: Sequence[str] = (),
    agent_mode: str | None = None,
    runtime_id: RuntimeId | str | None = None,
    now: float | None = None,
) -> IdleJobCapabilityView:
    """Assess ``capabilities.idle_job``; bad states override ``disabled`` and status is never authority."""
    facts = _extract_lease_facts(lease_observation)
    configured_gpu_ids = config.gpu_ids if config is not None else None
    expected_rid = _runtime_id_str(runtime_id)
    wall_now = time.time() if now is None else now
    stop_or_block = IdleJobState.STOPPING if facts.phase == "STOPPING" else IdleJobState.BLOCKED

    def emit(
        status: CapabilityStatus,
        code: str,
        state: IdleJobState,
        *,
        action: bool = False,
        may_block: bool = False,
        sup: bool = False,
        msg: str | None = None,
    ) -> IdleJobCapabilityView:
        detail: dict[str, object] = {
            "state": state.value,
            "supervision_active": sup,
            "failure_count": facts.failure_count,
        }
        if facts.last_exit_reason is not None:
            detail["last_exit_reason"] = facts.last_exit_reason
        if configured_gpu_ids is not None:
            detail["configured_gpu_ids"] = list(configured_gpu_ids)
        if facts.resolved_gpu_ids is not None:
            detail["resolved_gpu_ids"] = list(facts.resolved_gpu_ids)
        if facts.next_retry_at is not None:
            detail["next_retry_at"] = facts.next_retry_at
        if facts.phase is not None:
            detail["lease_phase"] = facts.phase
        _attach_advisory_detail(detail, status_observation)
        if may_block:
            detail["training_admission_impact"] = "may_block"
        impact: TrainingAdmissionImpact = "may_block" if may_block else "none"
        reason = msg if msg is not None else _CAPABILITY_MESSAGES.get(code, _CAPABILITY_MESSAGES["blocked"])
        return IdleJobCapabilityView(
            status=status,
            code=code,
            reason=reason,
            state=state,
            requires_action=action,
            training_admission_impact=impact,
            failure_count=facts.failure_count,
            configured_gpu_ids=configured_gpu_ids,
            resolved_gpu_ids=facts.resolved_gpu_ids,
            last_exit_reason=facts.last_exit_reason,
            next_retry_at=facts.next_retry_at,
            supervision_active=sup,
            detail=MappingProxyType(detail),
        )

    # 1. Authoritative faults and conflicts strictly override disabled and healthy active leases.
    if legacy_markers:
        return emit(
            "blocked",
            "legacy_idle_layout_detected",
            IdleJobState.BLOCKED,
            action=True,
            may_block=True,
            sup=facts.has_lease,
        )
    if config_error:
        code = _clip_str(config_error) or "idle_job_config_corrupt"
        return emit(
            "blocked",
            code,
            IdleJobState.BLOCKED,
            action=True,
            may_block=True,
            sup=facts.has_lease,
            msg=_CAPABILITY_MESSAGES["idle_job_config_corrupt"],
        )
    if lease_observation.present and not lease_observation.valid:
        code = lease_observation.reason.code if lease_observation.reason is not None else "preemptible_lease_corrupt"
        return emit(
            "blocked",
            code,
            IdleJobState.UNKNOWN,
            action=True,
            may_block=True,
            sup=True,
            msg=_CAPABILITY_MESSAGES["preemptible_lease_corrupt"],
        )
    if (
        lease_observation.present
        and lease_observation.valid
        and (
            lease_observation.matches_bound_generation is False
            or (expected_rid is not None and facts.slot_rid is not None and facts.slot_rid != expected_rid)
        )
    ):
        return emit("blocked", "foreign_ownership", IdleJobState.BLOCKED, action=True, may_block=True, sup=True)
    if config is not None and config.enabled and agent_mode == "on_demand":
        return emit(
            "blocked", "idle_job_conflict", IdleJobState.BLOCKED, action=True, may_block=True, sup=facts.has_lease
        )

    # 2. Active lease states always block training admission until released.
    if facts.has_lease:
        if config is not None and not config.enabled:
            return emit("blocked", "disabled_with_active_lease", stop_or_block, action=True, may_block=True, sup=True)
        if not agent_live:
            return emit("blocked", "agent_unavailable", stop_or_block, action=True, may_block=True, sup=False)
        if facts.phase in _ACTIVE_LEASE_PHASES:
            phase_code, phase_state = _ACTIVE_LEASE_PHASES[facts.phase]
            return emit("healthy", phase_code, phase_state, may_block=True, sup=True)
        return emit("blocked", "unknown_lease_phase", IdleJobState.UNKNOWN, action=True, may_block=True, sup=True)

    # 3. Unknown prior exit outcome and corrupt/foreign advisory status override disabled.
    if facts.retry_outcome == "unknown":
        return emit("blocked", "exit_outcome_unknown", IdleJobState.BLOCKED, action=True)
    if status_observation.present and not status_observation.valid:
        code = status_observation.error_code or "malformed_status"
        return emit("blocked", code, IdleJobState.UNKNOWN, action=True, msg=_CAPABILITY_MESSAGES["malformed_status"])
    if (
        status_observation.valid
        and expected_rid
        and status_observation.runtime_id
        and status_observation.runtime_id != expected_rid
    ):
        return emit("blocked", "foreign_status", IdleJobState.BLOCKED, action=True)

    # 4. Clean disabled, uninitialized lease, stopped agent, or authoritative backoff.
    if config is None or not config.enabled:
        return emit("disabled", "disabled", IdleJobState.DISABLED)
    if not lease_observation.present:
        return emit("unknown", "preemptible_lease_uninitialized", IdleJobState.UNKNOWN, may_block=True)
    if not agent_live:
        return emit("unknown", "agent_stopped", IdleJobState.UNKNOWN)
    if facts.retry_outcome in {"failed", "unstarted_sealed"} and facts.next_retry_at is not None:
        retry_ts = _parse_v1_utc_epoch(facts.next_retry_at)
        if retry_ts is not None and retry_ts > wall_now:
            return emit(
                "degraded",
                "backoff",
                IdleJobState.BACKOFF,
                msg=f"Idle job is waiting to retry after {facts.failure_count} failure(s).",
            )

    # 5. Advisory status.json observation (never promotes to running or sets may_block=True).
    if status_observation.valid and status_observation.status is not None:
        adv_state, adv_reason = status_observation.state, status_observation.reason or "unknown"
        if adv_state is IdleJobState.BLOCKED:
            return emit("blocked", adv_reason, IdleJobState.BLOCKED, action=True, msg=_CAPABILITY_MESSAGES["blocked"])
        if adv_state in {IdleJobState.WAITING, IdleJobState.STOPPING} and adv_reason == "unknown_demand":
            return emit("degraded", "unknown_demand", adv_state)
        if adv_state is IdleJobState.BACKOFF:
            return emit("degraded", "backoff", IdleJobState.BACKOFF)
        if adv_state is IdleJobState.WAITING and adv_reason in _HEALTHY_WAITING_REASONS:
            return emit("healthy", adv_reason, IdleJobState.WAITING, msg=_CAPABILITY_MESSAGES["healthy_wait"])
    return emit("unknown", "awaiting_supervision", IdleJobState.WAITING)


__all__ = (
    "DEFAULT_IDLE_DELAY_SECONDS",
    "DEFAULT_STOP_TIMEOUT_SECONDS",
    "DEMAND_DETAIL_MAX_LIVE_AGE_SECONDS",
    "DEMAND_DETAIL_MEMBER",
    "IDLE_CONFIG_MAX_BYTES",
    "IDLE_JOB_STATUS_VERSION",
    "INTERVAL_DETAIL_MEMBER",
    "MAX_IDLE_JOB_COMMAND_LENGTH",
    "MAX_IDLE_JOB_GPU_SELECTORS",
    "MAX_IDLE_JOB_STOP_TIMEOUT_SECONDS",
    "MAX_IDLE_STATUS_BYTES",
    "CapabilityStatus",
    "IdleJobCapabilityView",
    "IdleJobConfig",
    "IdleJobStatusObservation",
    "PreemptibleLeaseObservationLike",
    "TrainingAdmissionImpact",
    "assess_idle_job_capability",
    "load_idle_job_config_readonly",
    "parse_idle_command_argv",
    "read_idle_job_status_readonly",
    "resolve_idle_gpu_ids",
    "validate_idle_job_config",
)
