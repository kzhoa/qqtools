"""Generation-scoped Project scheduling readiness and incident records."""

from __future__ import annotations

import hashlib
import json
import re
import stat
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..config_types import RootConfig
from ..layout import load_machine_registration, validate_root_contract
from ..lease import parse_utc
from .locks import exclusive, machine_lock
from .paths import machine_registration_path, shared_paths
from .project_activation import read_project_activation
from .project_activation_consumers import read_consumer_progress
from .registration_authority import RegistrationIdentity, registration_state, validate_registration_record
from .store import atomic_replace, fenced_mutations, read_json_limited

if TYPE_CHECKING:
    from ..notifications.base import ProjectReadinessEvent

READINESS_INTERVAL_SECONDS = 15
READINESS_STALE_SECONDS = 60
RETIRED_REASON = "activation_consumer_generation_retired"
VERIFIED_REASON = "scheduling_path_verified"

_STATUSES = frozenset({"ready", "blocked", "recovering", "unknown"})
_RECOVERY_ORDER = {
    "recovery_waiting_precheck": -1,
    "recovery_precheck_failed": 0,
    "recovery_waiting_enable": 1,
    "recovery_waiting_agent": 2,
    "recovery_verifying": 3,
}
_SUMMARY_FIELDS = (
    "status",
    "reason",
    "registration_generation",
    "first_detected_at",
    "last_confirmed_at",
    "published_at",
    "fault_event_id",
)
_READ_ERRORS = (OSError, RuntimeError, TypeError, ValueError, OverflowError)
_RECORD_ERRORS = (KeyError, *_READ_ERRORS)


def _digest(*fields: str) -> str:
    return hashlib.sha256(json.dumps(fields, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()


def _directory(cfg: RootConfig) -> Path:
    return machine_registration_path(cfg.shared_root, cfg.machine_name).parent / "scheduling-readiness"


def _record_path(cfg: RootConfig, identity: RegistrationIdentity) -> Path:
    return _directory(cfg) / f"{_digest(identity.project_id, identity.generation, identity.runtime_id)}.json"


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        metadata = path.lstat()
        if not stat.S_ISREG(metadata.st_mode):
            raise ValueError(f"Project scheduling readiness requires a regular record: {path}")
        return read_json_limited(path, max_bytes=8192, record_type="project_scheduling_readiness")
    except FileNotFoundError:
        return None


def _timestamp(value: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError("Project scheduling readiness timestamp must be a string.")
    parsed = parse_utc(value)
    if parsed.utcoffset() != timedelta(0):
        raise ValueError("Project scheduling readiness timestamp must be in UTC.")
    return parsed


def _project_id(cfg: RootConfig, read=_read_json) -> str:
    raw = read(shared_paths(cfg.shared_root)["project"] / "identity.json")
    project = raw.get("project") if raw is not None else None
    if (
        not isinstance(project, dict)
        or project.get("shared_root") != str(cfg.shared_root)
        or not isinstance(project.get("project_id"), str)
        or not project["project_id"]
    ):
        raise ValueError("Project scheduling readiness requires a valid Project identity.")
    return project["project_id"]


def _current_registration(cfg: RootConfig, project_id: str, read=None) -> dict[str, Any] | None:
    raw = (
        load_machine_registration(cfg)
        if read is None
        else read(machine_registration_path(cfg.shared_root, cfg.machine_name))
    )
    if raw is None:
        return None
    registration = raw.get("registration")
    validate_registration_record(registration, project_id, cfg)
    return registration


def _identity_of(record: dict[str, Any], *, generation_key: str) -> RegistrationIdentity:
    fields = tuple(record.get(key) for key in ("project_id", generation_key, "runtime_instance_id", "runtime_root"))
    if not all(isinstance(field, str) and field for field in fields):
        raise ValueError("Project scheduling readiness record has invalid registration ownership.")
    return RegistrationIdentity(*fields)


def _read_snapshot(cfg: RootConfig, identity: RegistrationIdentity, read=_read_json) -> dict[str, Any] | None:
    record = read(_record_path(cfg, identity))
    if record is None:
        return None
    if (
        record.get("version") != 1
        or record.get("machine_name") != cfg.machine_name
        or _identity_of(record, generation_key="registration_generation") != identity
        or record.get("status") not in _STATUSES
        or not isinstance(record.get("reason"), str)
        or (
            record.get("status") == "ready"
            and (
                record.get("reason") != VERIFIED_REASON
                or record.get("has_shared_registration") is not True
                or not isinstance(record.get("process_fence"), str)
                or not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", record["process_fence"])
            )
        )
        or (record.get("status") == "blocked" and record.get("reason") != RETIRED_REASON)
        or (record.get("status") == "recovering" and record.get("reason") not in _RECOVERY_ORDER)
        or type(record.get("has_shared_registration")) is not bool
    ):
        raise ValueError("Project scheduling readiness record is malformed.")
    publication = _timestamp(record["published_at"])
    confirmation = _timestamp(record["last_confirmed_at"])
    if publication < confirmation or (
        record.get("first_detected_at") is not None and _timestamp(record["first_detected_at"]) > confirmation
    ):
        raise ValueError("Project scheduling readiness timestamps are out of order.")
    return record


def _latest_snapshot(cfg: RootConfig, project_id: str, read=_read_json) -> dict[str, Any] | None:
    try:
        pointer = read(_directory(cfg) / "latest.json")
        if pointer is None:
            return None
        identity = _identity_of(pointer, generation_key="registration_generation")
        if identity.project_id != project_id:
            return None
        return _read_snapshot(cfg, identity, read)
    except _RECORD_ERRORS:
        return None


def _known_snapshot(record: dict[str, Any] | None) -> dict[str, Any] | None:
    if record is None:
        return None
    if record["status"] == "unknown":
        previous = record.get("last_known")
        return previous if isinstance(previous, dict) else None
    return {key: record.get(key) for key in _SUMMARY_FIELDS}


def _unknown(reason: str, *, generation: str | None = None, record: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "status": "unknown",
        "reason": reason,
        "registration_generation": generation,
        "first_detected_at": None if record is None else record.get("first_detected_at"),
        "last_confirmed_at": None if record is None else record.get("last_confirmed_at"),
        "published_at": None if record is None else record.get("published_at"),
        "fault_event_id": None if record is None else record.get("fault_event_id"),
        "last_known": _known_snapshot(record),
    }


def _age_is_current(value: str, now: datetime) -> bool:
    age = (now - _timestamp(value)).total_seconds()
    return -READINESS_STALE_SECONDS < age < READINESS_STALE_SECONDS


def read_project_readiness(cfg: RootConfig, machine_name: str, *, read=None) -> dict[str, Any]:
    """Read advisory readiness for the current registration, retaining expired evidence."""
    target = RootConfig.from_canonical_paths(cfg.shared_root, cfg.project_root, machine_name, cfg.runtime_root)
    project_id = None
    record = None
    generation = None
    try:
        project_id = _project_id(target, read or _read_json)
        registration = _current_registration(target, project_id, read)
        identity = None
        if registration is None:
            # A live agent can still verify a retired local binding after removal
            # of its shared registration. A formerly registered snapshot cannot.
            record = _latest_snapshot(target, project_id, read or _read_json)
            if record is None or record["status"] != "blocked" or record["has_shared_registration"]:
                return _unknown("readiness_registration_unavailable", record=record)
            generation = record["registration_generation"]
        else:
            identity = _identity_of(registration, generation_key="generation")
            generation = identity.generation
            record = _read_snapshot(target, identity, read or _read_json)
            if record is None:
                return _unknown(
                    "readiness_unpublished",
                    generation=generation,
                    record=_latest_snapshot(target, project_id, read or _read_json),
                )
        current = _current_registration(target, project_id, read)
        current_identity = None if current is None else _identity_of(current, generation_key="generation")
        if current_identity != identity:
            return _unknown("readiness_registration_changed", record=record)
        if current is not None:
            state = registration_state(current)
            if state in {"superseded", "retired"} or (record["status"] == "ready" and state != "eligible"):
                return _unknown("readiness_registration_unavailable", generation=generation, record=record)
        now = datetime.now(timezone.utc)
        if not _age_is_current(record["published_at"], now):
            return _unknown("readiness_publication_expired", generation=generation, record=record)
        if not _age_is_current(record["last_confirmed_at"], now):
            return _unknown("readiness_confirmation_expired", generation=generation, record=record)
        return record
    except _RECORD_ERRORS:
        if record is None and project_id is not None:
            record = _latest_snapshot(target, project_id, read or _read_json)
        return _unknown("readiness_unavailable", generation=generation, record=record)


def _event_id(cfg: RootConfig, identity: RegistrationIdentity, generation: str, status: str) -> str:
    return _digest("project-scheduling-readiness", identity.project_id, cfg.machine_name, generation, status)


def _previous_snapshot(
    cfg: RootConfig, identity: RegistrationIdentity, previous_generation: str | None
) -> dict[str, Any] | None:
    if previous_generation is None or previous_generation == identity.generation:
        return None
    previous = RegistrationIdentity(
        identity.project_id, previous_generation, identity.runtime_id, identity.runtime_root
    )
    try:
        return _read_snapshot(cfg, previous)
    except _RECORD_ERRORS:
        return None


def _build_snapshot(
    cfg: RootConfig,
    identity: RegistrationIdentity,
    *,
    status: str,
    reason: str,
    record: dict[str, Any] | None,
    registration: dict[str, Any] | None,
    confirmed_at: str,
    first_detected_at: str | None,
    previous_generation: str | None,
    process_fence: str | None,
) -> dict[str, Any]:
    updated = {
        "version": 1,
        "status": status,
        "reason": reason,
        "machine_name": cfg.machine_name,
        "project_id": identity.project_id,
        "registration_generation": identity.generation,
        "runtime_instance_id": identity.runtime_id,
        "runtime_root": identity.runtime_root,
        "has_shared_registration": registration is not None,
        "process_fence": process_fence,
        "last_confirmed_at": confirmed_at,
        "published_at": datetime.now(timezone.utc).isoformat(),
        "first_detected_at": None,
        "fault_event_id": None,
        "recovery_verified_at": None,
        "previous_generation": previous_generation,
        "last_known": None,
    }
    if record is not None:
        for key in ("first_detected_at", "fault_event_id", "recovery_verified_at"):
            updated[key] = record.get(key)
    if status == "blocked":
        event_id = _event_id(cfg, identity, identity.generation, "blocked")
        if updated["fault_event_id"] != event_id:
            updated.update(
                first_detected_at=first_detected_at or confirmed_at, fault_event_id=event_id, recovery_verified_at=None
            )
    elif previous_generation is not None:
        if updated["fault_event_id"] is None:
            updated["fault_event_id"] = _event_id(cfg, identity, previous_generation, "blocked")
        if updated["first_detected_at"] is None:
            previous = _previous_snapshot(cfg, identity, previous_generation)
            if previous is not None:
                updated["first_detected_at"] = previous["first_detected_at"]
        if status == "ready" and updated["recovery_verified_at"] is None:
            updated["recovery_verified_at"] = confirmed_at
    if status == "unknown":
        updated["last_known"] = _known_snapshot(record)
    return updated


def _readiness_event(
    cfg: RootConfig, identity: RegistrationIdentity, snapshot: dict[str, Any], previous_generation: str | None
) -> ProjectReadinessEvent | None:
    if snapshot["status"] == "blocked":
        fault_generation = identity.generation
        event_id = snapshot["fault_event_id"]
        event_type = "project_scheduling_blocked"
        timestamp = snapshot["first_detected_at"]
    elif snapshot["status"] == "ready" and previous_generation is not None:
        fault_generation = previous_generation
        event_id = _event_id(cfg, identity, previous_generation, "ready")
        event_type = "project_scheduling_recovered"
        timestamp = snapshot["recovery_verified_at"]
    else:
        return None
    from ..notifications.base import ProjectReadinessEvent

    return ProjectReadinessEvent(
        event_id=event_id,
        event_type=event_type,
        project_id=identity.project_id,
        machine_name=cfg.machine_name,
        registration_generation=identity.generation,
        fault_generation=fault_generation,
        fault_event_id=snapshot["fault_event_id"],
        reason=snapshot["reason"],
        timestamp=timestamp,
    )


def _persist_event(cfg: RootConfig, event: ProjectReadinessEvent) -> ProjectReadinessEvent:
    # A retry after a failed snapshot write can cross the UTC partition boundary.
    receipt = _directory(cfg) / "event-times" / f"{event.event_id}.json"
    recorded = _read_json(receipt)
    if recorded is None:
        atomic_replace(receipt, {"timestamp": event.timestamp})
    else:
        event = replace(event, timestamp=recorded["timestamp"])
    day = _timestamp(event.timestamp).date().isoformat()
    path = shared_paths(cfg.shared_root)["events"] / day / f"{event.event_id}.json"
    if _read_json(path) is None:
        atomic_replace(
            path,
            {
                "event_id": event.event_id,
                "event_type": event.event_type,
                "task_id": None,
                "machine_name": event.machine_name,
                "timestamp": event.timestamp,
                "details": asdict(event),
            },
        )
    return event


def _persist_snapshot(
    cfg: RootConfig, identity: RegistrationIdentity, snapshot: dict[str, Any], *, update_pointer: bool
) -> None:
    atomic_replace(_record_path(cfg, identity), snapshot)
    if update_pointer:
        pointer = {
            "project_id": identity.project_id,
            "registration_generation": identity.generation,
            "runtime_instance_id": identity.runtime_id,
            "runtime_root": identity.runtime_root,
        }
        path = _directory(cfg) / "latest.json"
        if _read_json(path) != pointer:
            atomic_replace(path, pointer)


def _consumer_supports(cfg: RootConfig, identity: RegistrationIdentity, status: str, process_fence: str | None) -> bool:
    if status not in {"ready", "blocked"}:
        return True
    raw = read_consumer_progress(
        cfg.shared_root,
        runtime_id=identity.runtime_id,
        project_id=identity.project_id,
        registration_generation=identity.generation,
    )
    if raw is None:
        return False
    consumer = raw["project_activation_consumer"]
    if status == "blocked":
        return consumer["state"] == "retired"
    return consumer["state"] == "active" and consumer["process_fence"] == process_fence


def _deliver_event(
    cfg: RootConfig,
    identity: RegistrationIdentity,
    event: ProjectReadinessEvent,
    process_fence: str | None,
    before_write: Callable[[], None],
) -> None:
    from ..notifications import NotificationHook, notification_delivery_fence, notification_runtime

    def delivery_fence() -> None:
        registration = _current_registration(cfg, identity.project_id)
        is_recovery = event.event_type == "project_scheduling_recovered"
        if registration is not None:
            if _identity_of(registration, generation_key="generation") != identity or registration_state(
                registration
            ) in {"superseded", "retired"}:
                raise RuntimeError("Project scheduling notification registration changed.")
        if is_recovery and (
            registration is None
            or registration_state(registration) != "eligible"
            or not _consumer_supports(cfg, identity, "ready", process_fence)
        ):
            raise RuntimeError("Verified recovery requires a current registration and consumer.")
        before_write()

    try:
        delivery_fence()
        notification_cfg = RootConfig.from_canonical_paths(
            cfg.shared_root, cfg.project_root, cfg.machine_name, Path(identity.runtime_root)
        )
        with (
            notification_runtime(notification_cfg.runtime_root, project_id=identity.project_id),
            notification_delivery_fence(delivery_fence),
        ):
            NotificationHook().handle(notification_cfg, event)
    except _READ_ERRORS:
        # The incident remains recorded even if the provider path is unavailable.
        pass


def publish_project_readiness(
    cfg: RootConfig,
    identity: RegistrationIdentity,
    *,
    status: str,
    reason: str,
    before_write: Callable[[], None],
    confirmed_at: str | None = None,
    first_detected_at: str | None = None,
    previous_generation: str | None = None,
    process_fence: str | None = None,
    expected_activation: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Publish evidence for the exact binding with the caller's local mutation fence.

    Pass an explicit UTC confirmation time for fresh evidence. With no confirmation,
    republish the same generation's cached snapshot without updating its evidence or
    changing the latest-generation pointer. Ready requires caller-verified scheduling.
    The initial retired observation may predate the current binding confirmation.
    """
    if (
        status not in _STATUSES
        or not isinstance(reason, str)
        or not reason
        or len(reason) > 128
        or (status == "blocked" and reason != RETIRED_REASON)
        or (status == "ready" and (reason != VERIFIED_REASON or not process_fence))
        or (status == "recovering" and reason not in _RECOVERY_ORDER)
        or (
            first_detected_at is not None
            and (
                status != "blocked" or confirmed_at is None or _timestamp(first_detected_at) > _timestamp(confirmed_at)
            )
        )
    ):
        raise ValueError("Invalid Project scheduling readiness state or reason.")
    validate_root_contract(cfg)
    before_write()
    event = None
    paths = shared_paths(cfg.shared_root)
    with (
        fenced_mutations(cfg.shared_root, before_write),
        exclusive(paths["locks"] / "registrations.lock"),
        machine_lock(cfg.shared_root, cfg.machine_name),
    ):
        if _project_id(cfg) != identity.project_id:
            return None
        record = _read_snapshot(cfg, identity)
        try:
            registration = _current_registration(cfg, identity.project_id)
        except _READ_ERRORS:
            if confirmed_at is not None:
                raise
            registration = None
        if registration is not None and (
            _identity_of(registration, generation_key="generation") != identity
            or registration_state(registration) in {"superseded", "retired"}
        ):
            return None
        if confirmed_at is None:
            if record is None:
                return None
            updated = {**record, "published_at": datetime.now(timezone.utc).isoformat()}
            _persist_snapshot(cfg, identity, updated, update_pointer=False)
            return updated
        if (registration is None and status not in {"blocked", "unknown"}) or (
            status == "ready" and registration_state(registration) != "eligible"
        ):
            return None
        if registration is None:
            latest = _read_json(_directory(cfg) / "latest.json")
            if latest is not None and _identity_of(latest, generation_key="registration_generation") != identity:
                return None
        if record is not None and (
            _timestamp(confirmed_at) < _timestamp(record["last_confirmed_at"])
            or (
                status == "recovering"
                and (
                    (process_fence is None and record["status"] in {"ready", "blocked"})
                    or (
                        record["status"] == "recovering" and _RECOVERY_ORDER[record["reason"]] > _RECOVERY_ORDER[reason]
                    )
                )
            )
        ):
            return None
        evidence_age = (datetime.now(timezone.utc) - _timestamp(confirmed_at)).total_seconds()
        if not 0 <= evidence_age < READINESS_STALE_SECONDS:
            return None
        marker = None if registration is None else registration.get("recovery_previous_generation")
        if isinstance(marker, str) and marker:
            previous_generation = marker
        if previous_generation == identity.generation:
            previous_generation = None
        activation_lock = (
            exclusive(paths["locks"] / "project-activation-v1.lock")
            if status in {"ready", "blocked"}
            else nullcontext()
        )
        with activation_lock:
            if expected_activation is not None:
                checkpoint = read_project_activation(cfg.shared_root)
                point = (
                    None
                    if checkpoint is None
                    else {key: checkpoint["project_activation"][key] for key in ("epoch", "sequence")}
                )
                if point != expected_activation["checkpoint"]:
                    return None
            if not _consumer_supports(cfg, identity, status, process_fence):
                return None
            updated = _build_snapshot(
                cfg,
                identity,
                status=status,
                reason=reason,
                record=record,
                registration=registration,
                confirmed_at=confirmed_at,
                first_detected_at=first_detected_at,
                previous_generation=previous_generation,
                process_fence=process_fence,
            )
            event = _readiness_event(cfg, identity, updated, previous_generation)
            if event is not None:
                event = _persist_event(cfg, event)
                updated["first_detected_at" if status == "blocked" else "recovery_verified_at"] = event.timestamp
            _persist_snapshot(cfg, identity, updated, update_pointer=True)
    if event is not None:
        _deliver_event(cfg, identity, event, process_fence, before_write)
    return updated
