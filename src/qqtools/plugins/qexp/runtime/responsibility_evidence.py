"""Attempt evidence envelopes and recovery identity derived from local records."""

from datetime import datetime
from pathlib import Path

from .authority_scan import validate_evidence_path
from .paths import local_paths
from .records import validate_identifier
from .responsibility_store import Conflict
from .store import read_json_limited

RECORD_KEYS = {
    "processes": "process",
    "registrations": "process_registration",
    "observations": "exit_observation",
    "launch_intents": "launch_intent",
    "termination_decisions": "termination_decision",
    "wrappers": "wrapper",
    "authority_diagnostics": "authority_diagnostic",
}


CONTROL_PLANE_ID = "control-plane"
CONTROL_PLANE_FILE = f"{CONTROL_PLANE_ID}.json"
CLEANUP_REPLAY_UNAVAILABLE = "cleanup_replay_unavailable"
CLAIM_ARCHIVE_REPLAY_UNAVAILABLE = "claim_archive_replay_unavailable"
CONTROL_PLANE_LANE_REASONS = {
    lane: f"{lane}_unavailable"
    for lane in (
        "active",
        "cleanup",
        "responsibilities",
        "termination",
        "registrations",
        "supervision",
        "observations",
        "intents",
    )
}
_CONTROL_PLANE_REASONS = frozenset(
    (CLEANUP_REPLAY_UNAVAILABLE, CLAIM_ARCHIVE_REPLAY_UNAVAILABLE, *CONTROL_PLANE_LANE_REASONS.values())
)
_DIAGNOSTIC_FIELDS = {"attempt_id", "reason", "at"}


def is_advisory_control_plane_record(value: dict) -> bool:
    """Recognize only the current producer envelope."""
    record = value.get("authority_diagnostic")
    if set(value) != {"authority_diagnostic"} or not isinstance(record, dict):
        return False
    if set(record) not in (_DIAGNOSTIC_FIELDS, _DIAGNOSTIC_FIELDS | {"error_type", "error"}):
        return False
    if "error" in record and not all(isinstance(record[key], str) for key in ("error_type", "error")):
        return False
    if (
        record["attempt_id"] != CONTROL_PLANE_ID
        or not isinstance(record["reason"], str)
        or record["reason"] not in _CONTROL_PLANE_REASONS
    ):
        return False
    at = record["at"]
    if not isinstance(at, str) or len(at) != 20 or not at.endswith("Z"):
        return False
    try:
        timestamp = datetime.fromisoformat(at)
    except ValueError:
        return False
    return timestamp.isoformat(timespec="seconds").replace("+00:00", "Z") == at


def is_advisory_control_plane_file(root: Path, path: Path) -> bool:
    """Read just the exact diagnostic candidate and fail closed on invalid evidence."""
    if path.name != CONTROL_PLANE_FILE or path != local_paths(root)["authority_diagnostics"] / CONTROL_PLANE_FILE:
        return False
    try:
        if root.resolve() != root or not validate_evidence_path(path, root):
            return False
        value = read_json_limited(path, max_bytes=64 * 1024, record_type="control-plane diagnostic")
        return is_advisory_control_plane_record(value)
    except (OSError, RuntimeError, ValueError):
        return False


def recovery_locator(attempt_id: str, record: dict) -> dict:
    """Capture known fields without inventing a locator for unclassified evidence."""
    task_id = record.get("task_id")
    if task_id is not None:
        validate_identifier(task_id, "task_id")
    candidate, separator, suffix = attempt_id.rpartition("-attempt-")
    number = record.get("attempt_number")
    if number is not None and (type(number) is not int or number < 1):
        raise ValueError("recovery evidence Attempt number must be a positive integer")
    if separator and candidate and suffix.isascii() and suffix.isdecimal():
        parsed = int(suffix)
        if parsed > 0 and str(parsed) == suffix:
            if task_id is not None and task_id != candidate:
                raise Conflict("recovery evidence Task identity does not match its Attempt")
            if number is not None and number != parsed:
                raise Conflict("recovery evidence Attempt number does not match its identity")
            task_id, number = validate_identifier(candidate, "task_id"), parsed
    return {"task_id": task_id, "attempt_number": number}
