"""Project progress-policy views and submission ``--live-progress`` validation helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final, Literal

from ...kernel import FailClosedError, ValidationError, format_utc_seconds, require_strict_bool, require_strict_int
from ...project.config import (
    DEFAULT_PROGRESS_INTERVAL_SECONDS,
    FIXED_PROGRESS_PAYLOAD_BYTES,
    LiveProgressMode,
    ProgressPolicy,
    ProjectConfigStore,
)
from ...project.layout import ProjectLayout
from ...project.locks import LockSpec, ProjectLockManager
from ...storage import DurableStore, IoBoundaryViolationError, MutationFence, ReadOnlyViolationError, fenced_mutations

MIN_PROGRESS_INTERVAL_SECONDS: Final[float] = 1.0
MAX_DIAGNOSTIC_CHARS: Final[int] = 160
LIVE_PROGRESS_CLI_MODES: Final[frozenset[str]] = frozenset({"auto", "disabled", "off", "on"})
PolicySource = Literal["default", "configured", "fallback"]
_GUARD_ERRORS = (ReadOnlyViolationError, IoBoundaryViolationError)


def _layout_of(value: ProjectLayout | Path) -> ProjectLayout:
    return value if isinstance(value, ProjectLayout) else ProjectLayout(value)


def validate_interval_seconds(value: object, *, min_seconds: float = MIN_PROGRESS_INTERVAL_SECONDS) -> int | float:
    """Validate a progress sampling interval, rejecting booleans, non-finite floats, and tiny values."""
    if type(value) not in (int, float) or (isinstance(value, float) and not math.isfinite(value)):
        raise ValidationError("invalid_progress_interval", "sample_interval_seconds must be a finite int or float.")
    if value < min_seconds:
        raise ValidationError("invalid_progress_interval", f"sample_interval_seconds must be >= {min_seconds:g}s.")
    return value


def canonical_interval_seconds(value: object, *, min_seconds: float = MIN_PROGRESS_INTERVAL_SECONDS) -> str:
    """Serialize a validated interval for child-process environment variables."""
    validated = validate_interval_seconds(value, min_seconds=min_seconds)
    return str(int(validated)) if isinstance(validated, int) or float(validated).is_integer() else f"{validated:.15g}"


def validate_live_progress_request(value: object, label: str = "live_progress") -> bool | None:
    """Validate the nullable exact-boolean submission request value."""
    return None if value is None else require_strict_bool(value, label)


def normalize_live_progress_option(value: object) -> tuple[bool | None, LiveProgressMode]:
    """Normalize CLI ``--live-progress`` (``auto``/``disabled``/``off``/``on``) or bool/None."""
    if value is None:
        return None, "auto"
    if type(value) is bool:
        return (True, "auto") if value else (False, "disabled")
    if type(value) is str:
        normalized = value.strip().lower()
        if normalized == "auto":
            return None, "auto"
        if normalized == "on":
            return True, "auto"
        if normalized in {"off", "disabled"}:
            return False, "disabled"
    raise ValidationError("invalid_live_progress_option", f"Invalid --live-progress value: {value!r}.")


@dataclass(frozen=True, slots=True)
class ProgressPolicyView:
    """Presentation view wrapping :class:`project.ProgressPolicy` and resolution provenance."""

    enabled: bool
    sample_interval_seconds: float
    max_payload_bytes: int
    live_progress_mode: LiveProgressMode
    source: PolicySource
    updated_at: str
    applies_to: str = "new_launches"
    diagnostic_reason: str | None = None
    effective_max_payload_bytes: int = FIXED_PROGRESS_PAYLOAD_BYTES

    @classmethod
    def from_policy(
        cls, policy: ProgressPolicy, *, source: PolicySource, diagnostic_reason: str | None = None
    ) -> ProgressPolicyView:
        bounded = None if diagnostic_reason is None else diagnostic_reason[:MAX_DIAGNOSTIC_CHARS]
        return cls(
            policy.enabled,
            policy.sample_interval_seconds,
            policy.max_payload_bytes,
            policy.live_progress_mode,
            source,
            policy.updated_at,
            diagnostic_reason=bounded,
            effective_max_payload_bytes=FIXED_PROGRESS_PAYLOAD_BYTES,
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "enabled": self.enabled,
            "sample_interval_seconds": self.sample_interval_seconds,
            "max_payload_bytes": self.max_payload_bytes,
            "effective_max_payload_bytes": self.effective_max_payload_bytes,
            "live_progress_mode": self.live_progress_mode,
            "source": self.source,
            "applies_to": self.applies_to,
            "updated_at": self.updated_at,
        }
        if self.diagnostic_reason is not None:
            payload["diagnostic_reason"] = self.diagnostic_reason
        return payload


def _validate_fixed_payload_bytes(value: object) -> int:
    limit = require_strict_int(value, "max_payload_bytes")
    if limit != FIXED_PROGRESS_PAYLOAD_BYTES:
        raise ValidationError(
            "unsupported_progress_payload_limit",
            f"Format-7 fixes progress payload limit at {FIXED_PROGRESS_PAYLOAD_BYTES} bytes, got {limit}.",
        )
    return limit


def build_progress_policy(
    *,
    enabled: bool = True,
    sample_interval_seconds: int | float = DEFAULT_PROGRESS_INTERVAL_SECONDS,
    max_payload_bytes: int = FIXED_PROGRESS_PAYLOAD_BYTES,
    live_progress_mode: LiveProgressMode = "auto",
    updated_at: str | None = None,
) -> ProgressPolicy:
    """Construct and validate a Format-7 :class:`ProgressPolicy` record."""
    stamp = format_utc_seconds(datetime.now(timezone.utc)) if updated_at is None else updated_at
    return ProgressPolicy(
        enabled=require_strict_bool(enabled, "enabled"),
        sample_interval_seconds=float(validate_interval_seconds(sample_interval_seconds)),
        max_payload_bytes=_validate_fixed_payload_bytes(max_payload_bytes),
        live_progress_mode=live_progress_mode,
        updated_at=stamp,
    )


def _is_default_policy(policy: ProgressPolicy) -> bool:
    defaults = ProgressPolicy()
    return (
        policy.enabled == defaults.enabled
        and policy.sample_interval_seconds == defaults.sample_interval_seconds
        and policy.max_payload_bytes == defaults.max_payload_bytes
        and policy.live_progress_mode == defaults.live_progress_mode
    )


def show_progress_policy(layout: ProjectLayout | Path, *, store: DurableStore) -> ProgressPolicyView:
    """Read project progress policy strictly, reporting default for missing or default-valued files."""
    resolved = _layout_of(layout)
    exists = resolved.progress_policy_file.exists()
    policy = ProjectConfigStore(resolved, storage=store).read_progress_policy()
    source: PolicySource = "default" if (not exists or _is_default_policy(policy)) else "configured"
    return ProgressPolicyView.from_policy(policy, source=source)


def resolve_progress_policy(layout: ProjectLayout | Path, *, store: DurableStore) -> ProgressPolicyView:
    """Resolve launch-time policy, falling back to default with a bounded diagnostic reason."""
    try:
        return show_progress_policy(layout, store=store)
    except _GUARD_ERRORS:
        raise
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
        return ProgressPolicyView.from_policy(ProgressPolicy(), source="fallback", diagnostic_reason=reason)


def set_progress_policy(
    layout: ProjectLayout | Path,
    *,
    store: DurableStore,
    enabled: bool | None = None,
    sample_interval_seconds: int | float | None = None,
    max_payload_bytes: int | None = None,
    live_progress_mode: LiveProgressMode | None = None,
    updated_at: str | None = None,
    mutation_fence: MutationFence | None = None,
) -> ProgressPolicyView:
    """Validate and persist an updated :class:`ProgressPolicy` under Rank 69 ``PROJECT_CONFIG``."""
    resolved = _layout_of(layout)
    locks = ProjectLockManager(resolved)
    config_store = ProjectConfigStore(resolved, storage=store, locks=locks)
    specs = (
        LockSpec(locks.schema_key(), mode="shared", create=False),
        LockSpec(locks.project_config_key(), mode="exclusive", create=True),
    )
    with fenced_mutations(mutation_fence), locks.acquire_specs(specs) as acqs:
        if any(not acq.acquired for acq in acqs):
            raise FailClosedError("project_config_lock_unavailable", "Failed to acquire lock for progress_policy.")
        cur = config_store.read_progress_policy()
        interval = cur.sample_interval_seconds if sample_interval_seconds is None else sample_interval_seconds
        updated = build_progress_policy(
            enabled=cur.enabled if enabled is None else enabled,
            sample_interval_seconds=interval,
            max_payload_bytes=FIXED_PROGRESS_PAYLOAD_BYTES if max_payload_bytes is None else max_payload_bytes,
            live_progress_mode=cur.live_progress_mode if live_progress_mode is None else live_progress_mode,
            updated_at=updated_at,
        )
        saved = config_store.save_progress_policy(updated, mutation_fence=None)
    return ProgressPolicyView.from_policy(saved, source="configured")


def reset_progress_policy(
    layout: ProjectLayout | Path,
    *,
    store: DurableStore,
    updated_at: str | None = None,
    mutation_fence: MutationFence | None = None,
) -> ProgressPolicyView:
    """Reset the project progress policy back to defaults atomically under Rank 69 ``PROJECT_CONFIG``."""
    resolved = _layout_of(layout)
    locks = ProjectLockManager(resolved)
    config_store = ProjectConfigStore(resolved, storage=store, locks=locks)
    specs = (
        LockSpec(locks.schema_key(), mode="shared", create=False),
        LockSpec(locks.project_config_key(), mode="exclusive", create=True),
    )
    with fenced_mutations(mutation_fence), locks.acquire_specs(specs) as acqs:
        if any(not acq.acquired for acq in acqs):
            raise FailClosedError("project_config_lock_unavailable", "Failed to acquire lock for progress_policy.")
        saved = config_store.save_progress_policy(
            build_progress_policy(updated_at=updated_at),
            mutation_fence=None,
        )
    return ProgressPolicyView.from_policy(saved, source="default")


load_progress_policy = show_progress_policy

__all__ = (
    "DEFAULT_PROGRESS_INTERVAL_SECONDS",
    "FIXED_PROGRESS_PAYLOAD_BYTES",
    "LIVE_PROGRESS_CLI_MODES",
    "MIN_PROGRESS_INTERVAL_SECONDS",
    "PolicySource",
    "ProgressPolicyView",
    "build_progress_policy",
    "canonical_interval_seconds",
    "load_progress_policy",
    "normalize_live_progress_option",
    "reset_progress_policy",
    "resolve_progress_policy",
    "set_progress_policy",
    "show_progress_policy",
    "validate_interval_seconds",
    "validate_live_progress_request",
)
