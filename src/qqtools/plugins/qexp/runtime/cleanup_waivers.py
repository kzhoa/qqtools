"""Lock-free L1-compatible cleanup acknowledgement waivers for retired, superseded, and unregistered peers."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from ..config_types import RootConfig
from .authority_scan import scan_shared_machine_ownership
from .records import utc_now, validate_identifier
from .registration_authority import registration_state
from .registration_protocol import assert_name_unreserved, read_registration_document

WAIVED_REASON_MACHINE_RETIRED = "machine_retired"
WAIVED_REASON_MACHINE_SUPERSEDED = "machine_superseded"
WAIVED_REASON_UNREGISTERED_MACHINE = "operator_waived_unregistered_machine"

VALID_WAIVED_REASONS = frozenset(
    {
        WAIVED_REASON_MACHINE_RETIRED,
        WAIVED_REASON_MACHINE_SUPERSEDED,
        WAIVED_REASON_UNREGISTERED_MACHINE,
    }
)

_RETIRED_PROVENANCE_FIELDS = ("retired_at", "retired_generation")
_SUPERSEDED_PROVENANCE_FIELDS = (
    "superseded_at",
    "superseded_by_machine",
    "superseded_generation",
    "superseded_by_generation",
)


def _validate_machine_name(machine_name: str) -> str:
    """Validate and normalize a logical machine identifier without upward agent imports."""
    if not isinstance(machine_name, str) or not machine_name.strip():
        raise ValueError("machine_name must be a non-empty string.")
    value = machine_name.strip()
    if "/" in value or "\\" in value or ".." in value or "\x00" in value or value == ".":
        raise ValueError(f"Invalid target machine name: {machine_name!r}.")
    validate_identifier(value, "machine_name")
    return value


def _validate_utc_timestamp_string(now: str | None) -> str:
    if now is None:
        return utc_now()
    if not isinstance(now, str) or not now.strip():
        raise ValueError("Acknowledgement timestamp must be a non-empty UTC string.")
    return now


def build_waived_acknowledgement(
    actor_machine: str,
    *,
    reason: str,
    now: str | None = None,
    registration: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an L1-compatible ``acknowledgements[machine]`` entry for a waived peer."""
    actor = _validate_machine_name(actor_machine)
    if reason not in VALID_WAIVED_REASONS:
        raise ValueError(f"Unsupported cleanup waiver reason: {reason!r}.")
    timestamp = _validate_utc_timestamp_string(now)
    entry: dict[str, Any] = {
        "acknowledged_at": timestamp,
        "removed": [],
        "waived": True,
        "waived_reason": reason,
        "waived_by_machine": actor,
    }
    if isinstance(registration, Mapping):
        if reason == WAIVED_REASON_MACHINE_RETIRED:
            for field in _RETIRED_PROVENANCE_FIELDS:
                value = registration.get(field)
                if isinstance(value, str) and value:
                    entry[field] = value
        elif reason == WAIVED_REASON_MACHINE_SUPERSEDED:
            for field in _SUPERSEDED_PROVENANCE_FIELDS:
                value = registration.get(field)
                if isinstance(value, str) and value:
                    entry[field] = value
    return entry


def _observe_auto_waiver_registration(cfg: RootConfig, machine_name: str) -> tuple[str, dict[str, Any]] | None:
    """Inspect a peer's ``registration.json`` lock-free; fail closed unless retired or superseded."""
    if not isinstance(machine_name, str) or not machine_name or machine_name == cfg.machine_name:
        return None
    try:
        name = _validate_machine_name(machine_name)
        if name != machine_name or name == cfg.machine_name:
            return None
        target = RootConfig.from_canonical_paths(cfg.shared_root, cfg.project_root, name, cfg.runtime_root)
        document = read_registration_document(target)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError):
        return None
    if document is None:
        return None
    record = document.get("registration")
    if not isinstance(record, dict):
        return None
    state = registration_state(record)
    if state == "retired":
        return WAIVED_REASON_MACHINE_RETIRED, record
    if state == "superseded":
        return WAIVED_REASON_MACHINE_SUPERSEDED, record
    return None


def preview_automatic_cleanup_waivers(
    cfg: RootConfig,
    required_machines: Iterable[str],
    acknowledgements: Mapping[str, Any],
) -> dict[str, str]:
    """Return ``{machine_name: waived_reason}`` for unacknowledged peers eligible for automatic waiver."""
    preview: dict[str, str] = {}
    candidates = sorted({machine for machine in required_machines if isinstance(machine, str) and machine})
    for machine in candidates:
        if machine == cfg.machine_name or machine in acknowledgements:
            continue
        observed = _observe_auto_waiver_registration(cfg, machine)
        if observed is not None:
            reason, _ = observed
            preview[machine] = reason
    return preview


def resolve_automatic_cleanup_waivers(
    cfg: RootConfig,
    required_machines: Iterable[str],
    acknowledgements: dict[str, Any],
    *,
    now: str | None = None,
) -> list[str]:
    """Populate ``acknowledgements`` in place for newly auto-waived retired/superseded peers."""
    timestamp: str | None = _validate_utc_timestamp_string(now) if now is not None else None
    waived: list[str] = []
    candidates = sorted({machine for machine in required_machines if isinstance(machine, str) and machine})
    for machine in candidates:
        if machine == cfg.machine_name or machine in acknowledgements:
            continue
        observed = _observe_auto_waiver_registration(cfg, machine)
        if observed is None:
            continue
        reason, record = observed
        if timestamp is None:
            timestamp = utc_now()
        acknowledgements[machine] = build_waived_acknowledgement(
            cfg.machine_name,
            reason=reason,
            now=timestamp,
            registration=record,
        )
        waived.append(machine)
    return waived


def validate_unregistered_machine_waiver(cfg: RootConfig, machine_name: str) -> str:
    """Validate preconditions for ``--waive-unregistered-machine`` and return canonical machine name."""
    name = _validate_machine_name(machine_name)
    if name == cfg.machine_name:
        raise ValueError(
            f"Cannot waive local machine {name!r}; the invoking machine must clean its own local resources."
        )
    target = RootConfig.from_canonical_paths(cfg.shared_root, cfg.project_root, name, cfg.runtime_root)
    try:
        document = read_registration_document(target)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
        raise ValueError(
            f"Project registration for machine {name!r} cannot be read or validated and cannot be waived: {exc}"
        ) from exc
    if document is not None:
        record = document.get("registration")
        state = registration_state(record) if isinstance(record, dict) else "invalid"
        if state in {"eligible", "expired"}:
            raise ValueError(
                f"Machine {name!r} has a Project registration in {state!r} state; "
                "use 'qexp admin retire' instead of '--waive-unregistered-machine'."
            )
        if state in {"retired", "superseded"}:
            raise ValueError(
                f"Machine {name!r} has a {state!r} Project registration and is already automatically waived."
            )
        raise ValueError(f"Machine {name!r} has an invalid Project registration record and cannot be waived.")
    try:
        assert_name_unreserved(target)
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        raise ValueError(f"Machine {name!r} cannot be waived: {exc}") from exc
    try:
        _, blockers = scan_shared_machine_ownership(target.shared_root, target.machine_name, verify_stamps=True)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
        raise ValueError(f"Ownership check failed for unregistered machine {name!r}: {exc}") from exc
    if blockers:
        raise ValueError(
            f"Unregistered machine {name!r} has unresolved shared Attempts and cannot be waived: {', '.join(blockers)}."
        )
    return name


def can_apply_unregistered_waiver(cfg: RootConfig, machine_name: str) -> bool:
    """Lock-free re-verification under ``task_lock`` before writing an unregistered-machine waiver."""
    try:
        name = _validate_machine_name(machine_name)
    except ValueError:
        return False
    if name == cfg.machine_name or name != machine_name:
        return False
    try:
        target = RootConfig.from_canonical_paths(cfg.shared_root, cfg.project_root, name, cfg.runtime_root)
        if read_registration_document(target) is not None:
            return False
        assert_name_unreserved(target)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError):
        return False
    return True


def apply_unregistered_machine_waivers(
    cfg: RootConfig,
    required_machines: Iterable[str],
    acknowledgements: dict[str, Any],
    waived_unregistered: Iterable[str],
    *,
    now: str | None = None,
) -> list[str]:
    """Lock-free apply operator-confirmed unregistered-machine waivers under ``task_lock``."""
    if isinstance(waived_unregistered, (str, bytes)):
        raise ValueError("waived_unregistered must be a sequence of machine names.")
    if isinstance(required_machines, (str, bytes)):
        raise ValueError("required_machines must be a sequence of machine names.")
    timestamp: str | None = _validate_utc_timestamp_string(now) if now is not None else None
    required_set = {machine for machine in required_machines if isinstance(machine, str) and machine}
    requested: set[str] = set()
    for item in waived_unregistered:
        try:
            requested.add(_validate_machine_name(item))
        except ValueError:
            continue
    waived: list[str] = []
    for machine in sorted(required_set & requested):
        if machine in acknowledgements:
            continue
        if not can_apply_unregistered_waiver(cfg, machine):
            continue
        if timestamp is None:
            timestamp = utc_now()
        acknowledgements[machine] = build_waived_acknowledgement(
            cfg.machine_name,
            reason=WAIVED_REASON_UNREGISTERED_MACHINE,
            now=timestamp,
        )
        waived.append(machine)
    return waived


__all__ = [
    "VALID_WAIVED_REASONS",
    "WAIVED_REASON_MACHINE_RETIRED",
    "WAIVED_REASON_MACHINE_SUPERSEDED",
    "WAIVED_REASON_UNREGISTERED_MACHINE",
    "apply_unregistered_machine_waivers",
    "build_waived_acknowledgement",
    "can_apply_unregistered_waiver",
    "preview_automatic_cleanup_waivers",
    "resolve_automatic_cleanup_waivers",
    "validate_unregistered_machine_waiver",
]
