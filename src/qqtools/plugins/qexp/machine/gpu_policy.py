"""Machine-local GPU discovery, policy validation, and read-only resolution for ``qexp.machine``.

Persisted ``gpu-policy.json`` writes belong exclusively to ``CapacityLedger`` under
``local_admission.lock`` (Rank 40). This module owns the strict ``schema_version: 2``
record model, canonical fingerprint helper matching ``machine/capacity.py``, pure
build/validation helpers, warning deduplication, and lock-free read-only resolution.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Final, Literal

from ..kernel import (
    Digest,
    ExpectedRevision,
    Revision,
    ValidationError,
    canonical_gpu_ids,
    format_utc_seconds,
    is_valid_utc_timestamp,
    parse_gpu_id_list,
    require_strict_bool,
)
from ..storage import (
    InvalidFileTypeError,
    RecordSizeError,
    StrictJsonError,
    SymlinkRejectedError,
    canonical_json_digest,
    encoded_json_size,
    read_json_limited,
    require_mapping_exact_keys,
    require_strict_int,
    require_strict_str,
)
from .errors import MachineConfigError, MachineReasonCode
from .paths import MACHINE_SCHEMA_VERSION, MachinePaths

GPU_POLICY_MAX_BYTES: Final[int] = 65_536
VISIBLE_GPUS_ENV: Final[str] = "QEXP_VISIBLE_GPUS"
_MAX_WARNING_IDS: Final[int] = 256
_MAX_WARNING_TEXT: Final[int] = 1_024
_DIGITS_RE = re.compile(r"[0-9]+\Z", re.ASCII)
_RECORD_KEYS: Final = frozenset({"schema_version", "revision", "mode", "configured_gpu_ids", "updated_at"})
_VALID_MODES: Final = frozenset({"auto", "explicit"})
_VALID_SOURCES: Final = frozenset({"persisted", "environment", "discovery", "pending", "unavailable"})
_VALID_DISCOVERY_STATUSES: Final = frozenset({"available", "empty", "unavailable"})
_VALID_ENV_STATUSES: Final = frozenset({"unset", "valid", "invalid"})
_VALID_VISIBLE_STATUSES: Final = frozenset({"available", "empty", "unavailable", "pending"})
_WARNING_ID_FIELDS: Final = (
    "configured_gpu_ids",
    "discovered_gpu_ids",
    "effective_visible_gpu_ids",
    "missing_gpu_ids",
)
_VIEW_ID_FIELDS: Final = (
    "configured_gpu_ids",
    "discovered_gpu_ids",
    "visible_gpu_ids",
    "undiscovered_configured_gpu_ids",
    "reserved_gpu_ids",
    "unreserved_gpu_ids",
    "draining_gpu_ids",
)

GpuPolicyMode = Literal["auto", "explicit"]
GpuPolicySource = Literal["persisted", "environment", "discovery", "pending", "unavailable"]
GpuDiscoveryStatus = Literal["available", "empty", "unavailable"]
GpuEnvironmentStatus = Literal["unset", "valid", "invalid"]
GpuVisibleStatus = Literal["available", "empty", "unavailable", "pending"]


class GpuPolicyError(MachineConfigError):
    """Raised when ``gpu-policy.json``, policy inputs, or reservation checks fail closed."""


def _require_type(value: object, expected: type[Any], name: str, code: str = "invalid_gpu_policy_field") -> Any:
    if type(value) is not expected:
        raise GpuPolicyError(code, f"{name} must be {expected.__name__}, got {type(value).__name__}.")
    return value


def _require_literal(value: object, allowed: frozenset[str], name: str, code: str) -> str:
    if type(value) is not str or value not in allowed:
        raise GpuPolicyError(code, f"{name} must be one of {sorted(allowed)}, got {value!r}.")
    return value


def _require_nonempty_str(value: object, name: str, code: str = "invalid_gpu_policy_field") -> str:
    try:
        return require_strict_str(value, field_name=name, non_empty=True)
    except StrictJsonError as exc:
        raise GpuPolicyError(code, str(exc)) from exc


def _require_int(value: object, name: str, min_value: int = 0, code: str = "invalid_gpu_policy_field") -> int:
    try:
        return require_strict_int(value, field_name=name, min_value=min_value)
    except StrictJsonError as exc:
        raise GpuPolicyError(code, str(exc)) from exc


def _require_utc(value: object, name: str) -> str:
    if type(value) is not str or not value or not is_valid_utc_timestamp(value):
        raise GpuPolicyError("invalid_gpu_policy_timestamp", f"{name} must be a strict ISO-8601 UTC timestamp.")
    return value


def _require_gpu_ids(ids: Iterable[int], *, allow_empty: bool, name: str) -> tuple[int, ...]:
    try:
        return canonical_gpu_ids(ids, allow_empty=allow_empty)
    except ValidationError as exc:
        raise GpuPolicyError("invalid_gpu_ids", f"{name}: {exc.message}") from exc


def _list_or_none(value: tuple[int, ...] | None) -> list[int] | None:
    return None if value is None else list(value)


def _normalize_id_fields(obj: object, field_names: tuple[str, ...], limit: int | None = None) -> None:
    for name in field_names:
        raw = getattr(obj, name)
        if raw is not None:
            ids = _require_gpu_ids(raw, allow_empty=True, name=name)
            object.__setattr__(obj, name, ids if limit is None else ids[:limit])


@dataclass(frozen=True, slots=True)
class GpuDiscovery:
    """One bounded raw GPU inventory observation taken outside locks."""

    gpu_ids: tuple[int, ...] | None
    status: GpuDiscoveryStatus
    reason: str | None = None

    def __post_init__(self) -> None:
        _require_literal(self.status, _VALID_DISCOVERY_STATUSES, "discovery.status", "invalid_gpu_discovery_status")
        if self.reason is not None:
            _require_nonempty_str(self.reason, "discovery.reason")
        if self.gpu_ids is not None:
            object.__setattr__(self, "gpu_ids", _require_gpu_ids(self.gpu_ids, allow_empty=True, name="gpu_ids"))
        if (self.status == "unavailable") != (self.gpu_ids is None) or (self.status == "empty") != (self.gpu_ids == ()):
            raise GpuPolicyError("invalid_gpu_discovery", f"Incompatible status={self.status!r} and gpu_ids.")


@dataclass(frozen=True, slots=True)
class GpuPolicyWarning:
    """Immutable structured warning emitted by GPU policy resolution."""

    reason: str
    message: str
    revision: int | None = None
    configured_gpu_ids: tuple[int, ...] | None = None
    discovered_gpu_ids: tuple[int, ...] | None = None
    effective_visible_gpu_ids: tuple[int, ...] | None = None
    missing_gpu_ids: tuple[int, ...] | None = None
    repair_commands: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_nonempty_str(self.reason, "warning.reason", "invalid_gpu_warning")
        bounded_message = _require_nonempty_str(self.message, "warning.message", "invalid_gpu_warning")
        object.__setattr__(self, "message", bounded_message[:_MAX_WARNING_TEXT])
        if self.revision is not None:
            _require_int(self.revision, "warning.revision", 0, "invalid_gpu_warning")
        _normalize_id_fields(self, _WARNING_ID_FIELDS, _MAX_WARNING_IDS)
        if isinstance(self.repair_commands, (str, bytes)) or not isinstance(self.repair_commands, Iterable):
            raise GpuPolicyError("invalid_gpu_warning", "repair_commands must be an iterable of strings.")
        commands = tuple(
            _require_nonempty_str(cmd, "repair_commands", "invalid_gpu_warning") for cmd in self.repair_commands
        )
        object.__setattr__(self, "repair_commands", commands)

    def dedup_key(self) -> tuple[object, ...]:
        return (self.reason, self.revision, *(getattr(self, name) for name in _WARNING_ID_FIELDS))

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {"reason": self.reason, "message": self.message}
        if self.revision is not None:
            out["revision"] = self.revision
        for name in _WARNING_ID_FIELDS:
            value = getattr(self, name)
            if value is not None:
                out[name] = list(value)
        if self.repair_commands:
            out["repair_commands"] = list(self.repair_commands)
        return out


def deduplicate_warnings(warnings: Sequence[GpuPolicyWarning]) -> tuple[GpuPolicyWarning, ...]:
    """Return warnings deduplicated by semantic key in first-seen order."""
    seen: dict[tuple[object, ...], GpuPolicyWarning] = {}
    for warning in warnings:
        checked = _require_type(warning, GpuPolicyWarning, "warning", "invalid_gpu_warning")
        seen.setdefault(checked.dedup_key(), checked)
    return tuple(seen.values())


@dataclass(frozen=True, slots=True)
class GpuPolicyRecord:
    """Authoritative ``gpu-policy.json`` record (flat ``schema_version: 2``)."""

    schema_version: Literal[2]
    revision: Revision
    mode: GpuPolicyMode
    configured_gpu_ids: tuple[int, ...] | None
    updated_at: str | None
    exists: bool = True

    def __post_init__(self) -> None:
        if _require_int(self.schema_version, "schema_version", 1) != MACHINE_SCHEMA_VERSION:
            raise GpuPolicyError(
                "invalid_gpu_policy_schema_version", f"schema_version must be {MACHINE_SCHEMA_VERSION}."
            )
        _require_type(self.revision, Revision, "revision", "invalid_gpu_policy_revision")
        _require_literal(self.mode, _VALID_MODES, "mode", "invalid_gpu_policy_mode")
        try:
            exists = require_strict_bool(self.exists, "exists")
        except ValidationError as exc:
            raise GpuPolicyError("invalid_gpu_policy_field", exc.message) from exc
        if self.configured_gpu_ids is not None:
            normalized = _require_gpu_ids(self.configured_gpu_ids, allow_empty=True, name="configured_gpu_ids")
            object.__setattr__(self, "configured_gpu_ids", normalized)
        if (self.mode == "auto") != (self.configured_gpu_ids is None):
            raise GpuPolicyError("invalid_gpu_policy_mode_ids", "mode='auto' iff configured_gpu_ids is None.")
        if exists:
            if self.revision.value < 1:
                raise GpuPolicyError("invalid_gpu_policy_revision", "Persisted revision must be >= 1.")
            _require_utc(self.updated_at, "updated_at")
            size = encoded_json_size(self.to_dict())
            if size > GPU_POLICY_MAX_BYTES:
                raise GpuPolicyError("gpu_policy_too_large", f"gpu-policy.json size {size} > {GPU_POLICY_MAX_BYTES}.")
        elif self.revision.value != 0 or self.mode != "auto" or self.updated_at is not None:
            raise GpuPolicyError("invalid_gpu_policy_absent", "Invalid absent GpuPolicyRecord fields.")

    @classmethod
    def absent(cls) -> GpuPolicyRecord:
        return cls(2, Revision(0), "auto", None, None, exists=False)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "revision": self.revision.value,
            "mode": self.mode,
            "configured_gpu_ids": _list_or_none(self.configured_gpu_ids),
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: object) -> GpuPolicyRecord:
        try:
            mapping = require_mapping_exact_keys(data, _RECORD_KEYS, record_type="gpu_policy")
        except StrictJsonError as exc:
            raise GpuPolicyError("invalid_gpu_policy_record", str(exc)) from exc
        raw_ids = mapping["configured_gpu_ids"]
        if raw_ids is not None and type(raw_ids) is not list:
            raise GpuPolicyError("invalid_gpu_ids", "configured_gpu_ids must be a list or null.")
        ids = None if raw_ids is None else _require_gpu_ids(raw_ids, allow_empty=True, name="configured_gpu_ids")
        if raw_ids is not None and raw_ids != list(ids):
            raise GpuPolicyError("unsorted_gpu_ids", "configured_gpu_ids must be sorted and unique.")
        schema_version = _require_int(mapping["schema_version"], "schema_version", 1)
        revision = Revision(_require_int(mapping["revision"], "revision", 1, "invalid_gpu_policy_revision"))
        mode = _require_literal(mapping["mode"], _VALID_MODES, "mode", "invalid_gpu_policy_mode")
        updated_at = _require_utc(mapping["updated_at"], "updated_at")
        return cls(schema_version, revision, mode, ids, updated_at)  # type: ignore[arg-type]


def compute_gpu_policy_fingerprint(target: GpuPolicyRecord | Mapping[str, object]) -> Digest:
    """Compute the exact canonical SHA-256 fingerprint used by ``machine/capacity.py``.

    Only persisted ``GpuPolicyRecord`` instances (``exists=True``) or raw mappings have a
    policy fingerprint; absent records fail closed to avoid fabricating revision-0 digests.
    """
    if type(target) is GpuPolicyRecord:
        if not target.exists:
            raise GpuPolicyError("gpu_policy_absent", "Cannot compute fingerprint for an absent GpuPolicyRecord.")
        payload: object = target.to_dict()
    elif isinstance(target, Mapping):
        payload = target
    else:
        raise GpuPolicyError("invalid_gpu_policy_target", f"Expected record or Mapping, got {type(target).__name__}.")
    try:
        return Digest(canonical_json_digest(payload))
    except (StrictJsonError, TypeError, ValueError) as exc:
        raise GpuPolicyError("invalid_gpu_policy_payload", f"Failed to hash GPU policy payload: {exc}") from exc


IMPLICIT_AUTO_GPU_POLICY_REVISION: Final[Revision] = Revision(0)
IMPLICIT_AUTO_GPU_POLICY_FINGERPRINT: Final[Digest] = Digest(
    canonical_json_digest(
        {
            "schema_version": 2,
            "revision": 0,
            "mode": "auto",
            "configured_gpu_ids": None,
            "implicit": True,
        }
    )
)


@dataclass(frozen=True, slots=True)
class GpuReservationContext:
    """Pre-lock hardware discovery and ``QEXP_VISIBLE_GPUS`` environment observation."""

    discovery: GpuDiscovery
    environment_gpu_ids: tuple[int, ...] | None
    environment_status: GpuEnvironmentStatus

    def __post_init__(self) -> None:
        _require_type(self.discovery, GpuDiscovery, "discovery", "invalid_gpu_discovery")
        _require_literal(
            self.environment_status,
            _VALID_ENV_STATUSES,
            "environment_status",
            "invalid_gpu_environment_status",
        )
        if self.environment_gpu_ids is not None:
            normalized = _require_gpu_ids(self.environment_gpu_ids, allow_empty=False, name="environment_gpu_ids")
            object.__setattr__(self, "environment_gpu_ids", normalized)
        if (self.environment_status == "valid") != (self.environment_gpu_ids is not None):
            raise GpuPolicyError(
                "invalid_gpu_environment", "environment_status='valid' iff environment_gpu_ids is set."
            )


@dataclass(frozen=True, slots=True)
class GpuPolicyView:
    """Effective GPU policy and reservation-derived draining/capacity view."""

    mode: GpuPolicyMode
    source: GpuPolicySource
    revision: Revision | None
    policy_fingerprint: Digest | None
    configured_gpu_ids: tuple[int, ...] | None
    discovered_gpu_ids: tuple[int, ...] | None
    visible_gpu_ids: tuple[int, ...] | None
    undiscovered_configured_gpu_ids: tuple[int, ...] | None
    reserved_gpu_ids: tuple[int, ...] = ()
    unreserved_gpu_ids: tuple[int, ...] | None = None
    draining_gpu_ids: tuple[int, ...] = ()
    discovery_status: GpuDiscoveryStatus = "unavailable"
    visible_status: GpuVisibleStatus = "unavailable"
    discovery_reason: str | None = None
    visible_reason: str | None = None
    warnings: tuple[GpuPolicyWarning, ...] = ()

    def __post_init__(self) -> None:
        for value, allowed, name in (
            (self.mode, _VALID_MODES, "mode"),
            (self.source, _VALID_SOURCES, "source"),
            (self.discovery_status, _VALID_DISCOVERY_STATUSES, "discovery_status"),
            (self.visible_status, _VALID_VISIBLE_STATUSES, "visible_status"),
        ):
            _require_literal(value, allowed, f"view.{name}", f"invalid_gpu_{name}")
        if self.revision is not None:
            _require_type(self.revision, Revision, "view.revision", "invalid_gpu_policy_revision")
        if self.policy_fingerprint is not None:
            _require_type(self.policy_fingerprint, Digest, "view.policy_fingerprint", "invalid_gpu_policy_fingerprint")
        for optional_reason in (self.discovery_reason, self.visible_reason):
            if optional_reason is not None:
                _require_nonempty_str(optional_reason, "view.reason")
        _normalize_id_fields(self, _VIEW_ID_FIELDS)
        object.__setattr__(self, "warnings", deduplicate_warnings(self.warnings))

    @classmethod
    def unavailable(
        cls,
        discovery: GpuDiscovery,
        *,
        mode: GpuPolicyMode,
        source: GpuPolicySource,
        revision: Revision | None,
        policy_fingerprint: Digest | None,
        reason: str,
        warning_reason: str,
        warning_message: str,
        discovery_reason: str | None = None,
    ) -> GpuPolicyView:
        warning = GpuPolicyWarning(
            warning_reason,
            warning_message,
            revision=None if revision is None else revision.value,
        )
        return cls(
            mode=mode,
            source=source,
            revision=revision,
            policy_fingerprint=policy_fingerprint,
            configured_gpu_ids=None,
            discovered_gpu_ids=discovery.gpu_ids,
            visible_gpu_ids=None,
            undiscovered_configured_gpu_ids=None,
            discovery_status=discovery.status,
            visible_status="unavailable",
            discovery_reason=discovery.reason if discovery_reason is None else discovery_reason,
            visible_reason=reason,
            warnings=(warning,),
        )

    @property
    def warning_fingerprint(self) -> Digest:
        return compute_warning_fingerprint(self)

    def with_reservations(self, reserved_gpu_ids: Iterable[int]) -> GpuPolicyView:
        reserved = _require_gpu_ids(reserved_gpu_ids, allow_empty=True, name="reserved_gpu_ids")
        if self.visible_status == "pending" or self.visible_gpu_ids is None:
            return replace(self, reserved_gpu_ids=reserved, unreserved_gpu_ids=None, draining_gpu_ids=())
        visible_set = set(self.visible_gpu_ids)
        reserved_set = set(reserved)
        return replace(
            self,
            reserved_gpu_ids=reserved,
            unreserved_gpu_ids=tuple(sorted(visible_set - reserved_set)),
            draining_gpu_ids=tuple(sorted(reserved_set - visible_set)),
        )

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "mode": self.mode,
            "source": self.source,
            "revision": None if self.revision is None else self.revision.value,
            "policy_fingerprint": None if self.policy_fingerprint is None else self.policy_fingerprint.value,
            "discovery_status": self.discovery_status,
            "visible_status": self.visible_status,
            "discovery_reason": self.discovery_reason,
            "visible_reason": self.visible_reason,
            "warnings": [warning.to_dict() for warning in self.warnings],
            "warning_fingerprint": self.warning_fingerprint.value,
        }
        for name in _VIEW_ID_FIELDS:
            result[name] = _list_or_none(getattr(self, name))
        return result


def compute_warning_fingerprint(view: GpuPolicyView) -> Digest:
    """Compute the canonical warning-deduplication fingerprint for ``view``."""
    _require_type(view, GpuPolicyView, "view", "invalid_gpu_policy_view")
    return Digest(
        canonical_json_digest(
            {
                "revision": None if view.revision is None else view.revision.value,
                "source": view.source,
                "discovery_status": view.discovery_status,
                "discovered_gpu_ids": _list_or_none(view.discovered_gpu_ids),
                "warnings": [warning.reason for warning in view.warnings],
            }
        )
    )


def should_emit_warning(previous_fingerprint: Digest | None, view: GpuPolicyView) -> tuple[bool, Digest]:
    """Return ``(should_emit, current_fingerprint)`` for deduplicated warning logging."""
    if previous_fingerprint is not None:
        _require_type(previous_fingerprint, Digest, "previous_fingerprint", "invalid_warning_fingerprint")
    current = compute_warning_fingerprint(view)
    return bool(view.warnings and previous_fingerprint != current), current


def parse_environment_gpu_ids(
    value: str | None = None, *, env: Mapping[str, str] | None = None
) -> tuple[tuple[int, ...] | None, GpuEnvironmentStatus]:
    """Parse ``QEXP_VISIBLE_GPUS``, treating unset or empty string as no override."""
    raw = (os.environ if env is None else env).get(VISIBLE_GPUS_ENV) if value is None else value
    if not raw:
        return None, "unset"
    try:
        return parse_gpu_id_list(raw), "valid"
    except ValidationError:
        return None, "invalid"


def discover_gpu_inventory() -> GpuDiscovery:
    """Probe raw host GPU indices via ``nvidia-smi`` without consulting the qexp allowlist."""
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            result = subprocess.run(
                [nvidia_smi, "--query-gpu=index", "--format=csv,noheader"],
                check=False,
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode == 0:
                items = [line.strip() for line in result.stdout.splitlines() if line.strip()]
                if any(_DIGITS_RE.fullmatch(item) is None for item in items):
                    raise ValueError("nvidia_smi_invalid_output")
                ids = canonical_gpu_ids((int(item, 10) for item in items), allow_empty=True)
                return GpuDiscovery(ids, "empty" if not ids else "available")
        except (OSError, subprocess.SubprocessError, ValidationError, ValueError):
            pass
    return GpuDiscovery(None, "unavailable", "gpu_discovery_unavailable")


def _build_warnings(
    revision: Revision | None,
    configured: tuple[int, ...] | None,
    discovered: tuple[int, ...] | None,
    visible: tuple[int, ...] | None,
    discovery_status: GpuDiscoveryStatus,
) -> tuple[GpuPolicyWarning, ...]:
    if configured == ():
        return ()
    rev_int = None if revision is None else revision.value
    if discovery_status == "unavailable" or discovered is None:
        return (
            GpuPolicyWarning(
                "gpu_discovery_unavailable",
                "GPU validation is unavailable; new GPU admission is blocked.",
                revision=rev_int,
                configured_gpu_ids=configured,
                repair_commands=("qexp gpus",),
            ),
        )
    if configured is None:
        return ()
    missing = tuple(item for item in configured if item not in discovered)
    if not missing:
        return ()
    effective = () if visible is None else visible
    suggested = (effective or discovered)[:_MAX_WARNING_IDS]
    lead = (f"qexp gpus {','.join(map(str, suggested))}",) if suggested else ()
    message = (
        f"Configured GPU IDs {','.join(map(str, missing))} were not discovered. "
        f"Configured: {','.join(map(str, configured))}. "
        f"Discovered: {','.join(map(str, discovered)) or 'none'}. "
        f"Effective visible: {','.join(map(str, effective)) or 'none'}."
    )
    return (
        GpuPolicyWarning(
            "configured_gpu_ids_not_discovered",
            message,
            revision=rev_int,
            configured_gpu_ids=configured,
            discovered_gpu_ids=discovered,
            effective_visible_gpu_ids=effective,
            missing_gpu_ids=missing,
            repair_commands=(*lead, "qexp gpus none", "qexp gpus all", "qexp gpus"),
        ),
    )


def resolve_gpu_policy(
    record: GpuPolicyRecord, context: GpuReservationContext, *, reserved_gpu_ids: Iterable[int] = ()
) -> GpuPolicyView:
    """Resolve persisted policy (wins over env), ``QEXP_VISIBLE_GPUS`` override, and discovery.

    Absent ``gpu-policy.json`` yields ``revision=None`` and ``policy_fingerprint=None`` to
    match ``CapacityLedger._read_and_resolve_go_env`` without fabricating a digest.
    """
    _require_type(record, GpuPolicyRecord, "record", "invalid_gpu_policy_record")
    _require_type(context, GpuReservationContext, "context", "invalid_gpu_context")
    revision: Revision | None = record.revision if record.exists else None
    fingerprint: Digest | None = compute_gpu_policy_fingerprint(record) if record.exists else None
    discovery = context.discovery
    if record.mode == "explicit":
        mode: GpuPolicyMode = "explicit"
        source: GpuPolicySource = "persisted"
        configured = record.configured_gpu_ids
    elif context.environment_status == "valid":
        mode = "explicit"
        source = "environment"
        configured = context.environment_gpu_ids
    elif context.environment_status == "invalid":
        return GpuPolicyView.unavailable(
            discovery,
            mode="explicit",
            source="environment",
            revision=revision,
            policy_fingerprint=fingerprint,
            reason="invalid_environment",
            warning_reason="gpu_environment_invalid",
            warning_message=f"{VISIBLE_GPUS_ENV} is invalid; GPU admission is blocked.",
        ).with_reservations(reserved_gpu_ids)
    else:
        mode = "auto"
        source = "discovery"
        configured = None

    discovered = discovery.gpu_ids
    if configured == ():
        visible: tuple[int, ...] | None = ()
        visible_status: GpuVisibleStatus = "empty"
    elif discovered is None:
        visible = None
        visible_status = "unavailable"
    elif configured is None:
        visible = discovered
        visible_status = discovery.status
    else:
        visible = tuple(item for item in configured if item in discovered)
        visible_status = "empty" if not visible else "available"
    undiscovered = (
        None if configured is None or discovered is None else tuple(i for i in configured if i not in discovered)
    )
    return GpuPolicyView(
        mode=mode,
        source=source,
        revision=revision,
        policy_fingerprint=fingerprint,
        configured_gpu_ids=configured,
        discovered_gpu_ids=discovered,
        visible_gpu_ids=visible,
        undiscovered_configured_gpu_ids=undiscovered,
        discovery_status=discovery.status,
        visible_status=visible_status,
        discovery_reason=discovery.reason,
        visible_reason=None if visible is not None else "discovery_unavailable",
        warnings=_build_warnings(revision, configured, discovered, visible, discovery.status),
    ).with_reservations(reserved_gpu_ids)


def build_gpu_policy_record(
    *,
    previous: GpuPolicyRecord,
    mode: GpuPolicyMode,
    configured_gpu_ids: Sequence[int] | None,
    expected_revision: ExpectedRevision | None = None,
    now_iso: str | None = None,
) -> GpuPolicyRecord:
    """Pure validated builder for ``CapacityLedger.{set_gpu_policy, reset_gpu_policy}``."""
    _require_type(previous, GpuPolicyRecord, "previous", "invalid_gpu_policy_record")
    if expected_revision is not None:
        _require_type(expected_revision, ExpectedRevision, "expected_revision", "invalid_expected_revision")
        if not expected_revision.matches(previous.revision):
            raise GpuPolicyError(
                MachineReasonCode.CAS_CONFLICT.value,
                f"Revision conflict: expected {expected_revision.value.value}, actual {previous.revision.value}.",
                reason=MachineReasonCode.CAS_CONFLICT.to_reason_ref(),
            )
    timestamp = format_utc_seconds(datetime.now(timezone.utc)) if now_iso is None else now_iso
    return GpuPolicyRecord(
        schema_version=2,
        revision=previous.revision.next(),
        mode=mode,
        configured_gpu_ids=configured_gpu_ids,  # type: ignore[arg-type]
        updated_at=timestamp,
    )


def compute_gpu_policy_transition(
    previous_record: GpuPolicyRecord,
    next_record: GpuPolicyRecord,
    context: GpuReservationContext,
    *,
    reserved_gpu_ids: Iterable[int] = (),
) -> tuple[GpuPolicyView, tuple[int, ...]]:
    """Return ``(next_view, entered_draining_gpu_ids)`` for a policy update."""
    reserved = _require_gpu_ids(reserved_gpu_ids, allow_empty=True, name="reserved_gpu_ids")
    previous_view = resolve_gpu_policy(previous_record, context, reserved_gpu_ids=reserved)
    next_view = resolve_gpu_policy(next_record, context, reserved_gpu_ids=reserved)
    entered_draining = tuple(sorted(set(next_view.draining_gpu_ids) - set(previous_view.draining_gpu_ids)))
    return next_view, entered_draining


def validate_gpu_reservation(record: GpuPolicyRecord, gpu_ids: Sequence[int], context: GpuReservationContext) -> None:
    """Validate requested GPU IDs against ``record`` and ``context`` without I/O."""
    view = resolve_gpu_policy(record, context)
    requested = _require_gpu_ids(gpu_ids, allow_empty=True, name="requested_gpu_ids")
    if view.visible_gpu_ids is None:
        message = (
            f"{VISIBLE_GPUS_ENV} is invalid."
            if view.visible_reason == "invalid_environment"
            else "GPU admission is unavailable."
        )
        raise GpuPolicyError(view.visible_reason or "discovery_unavailable", message)
    missing = tuple(item for item in requested if item not in view.visible_gpu_ids)
    if missing:
        raise GpuPolicyError(
            "gpu_not_visible",
            "Requested GPU is not visible: " + ",".join(map(str, missing)),
            details={"missing_gpu_ids": missing, "visible_gpu_ids": view.visible_gpu_ids},
        )


class GpuPolicyStore:
    """Lock-free discovery and read-only access layer for ``<MachineRuntime>/gpu-policy.json``."""

    def __init__(
        self,
        paths: MachinePaths,
        *,
        discover_fn: Callable[[], GpuDiscovery] | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self._paths: MachinePaths = _require_type(paths, MachinePaths, "paths", "invalid_machine_paths")
        self._discover_fn = discover_gpu_inventory if discover_fn is None else discover_fn
        self._env = env

    @property
    def paths(self) -> MachinePaths:
        return self._paths

    def load_readonly(self) -> GpuPolicyRecord:
        """Read and strictly validate ``gpu-policy.json`` without writes or lock creation."""
        try:
            raw = read_json_limited(
                self._paths.gpu_policy_file, max_bytes=GPU_POLICY_MAX_BYTES, record_type="gpu_policy"
            )
        except (FileNotFoundError, NotADirectoryError):
            return GpuPolicyRecord.absent()
        except (SymlinkRejectedError, InvalidFileTypeError, RecordSizeError, StrictJsonError, OSError) as exc:
            raise GpuPolicyError("gpu_policy_corrupt", f"Failed to read {self._paths.gpu_policy_file}: {exc}") from exc
        return GpuPolicyRecord.from_dict(raw)

    def discover_context(self, *, env_override: str | None = None) -> GpuReservationContext:
        ids, status = parse_environment_gpu_ids(env_override, env=self._env)
        return GpuReservationContext(self._discover_fn(), ids, status)

    def show_readonly(
        self, *, discovery_context: GpuReservationContext, reserved_gpu_ids: Iterable[int] = ()
    ) -> GpuPolicyView:
        _require_type(discovery_context, GpuReservationContext, "discovery_context", "invalid_gpu_context")
        try:
            return resolve_gpu_policy(self.load_readonly(), discovery_context, reserved_gpu_ids=reserved_gpu_ids)
        except GpuPolicyError:
            return GpuPolicyView.unavailable(
                discovery_context.discovery,
                mode="auto",
                source="unavailable",
                revision=None,
                policy_fingerprint=None,
                reason="gpu_policy_invalid",
                warning_reason="gpu_policy_invalid",
                warning_message="Persisted GPU policy is malformed or unreadable; GPU admission is blocked.",
                discovery_reason="gpu_policy_invalid",
            ).with_reservations(reserved_gpu_ids)

    def discover_and_resolve(
        self, *, env_override: str | None = None, reserved_gpu_ids: Iterable[int] = ()
    ) -> tuple[GpuReservationContext, GpuPolicyView]:
        context = self.discover_context(env_override=env_override)
        return context, self.show_readonly(discovery_context=context, reserved_gpu_ids=reserved_gpu_ids)


__all__ = (
    "GPU_POLICY_MAX_BYTES",
    "VISIBLE_GPUS_ENV",
    "GpuDiscovery",
    "GpuDiscoveryStatus",
    "GpuEnvironmentStatus",
    "GpuPolicyError",
    "GpuPolicyMode",
    "GpuPolicyRecord",
    "GpuPolicySource",
    "GpuPolicyStore",
    "GpuPolicyView",
    "GpuPolicyWarning",
    "GpuReservationContext",
    "GpuVisibleStatus",
    "build_gpu_policy_record",
    "compute_gpu_policy_fingerprint",
    "compute_gpu_policy_transition",
    "compute_warning_fingerprint",
    "deduplicate_warnings",
    "discover_gpu_inventory",
    "parse_environment_gpu_ids",
    "resolve_gpu_policy",
    "should_emit_warning",
    "validate_gpu_reservation",
)
