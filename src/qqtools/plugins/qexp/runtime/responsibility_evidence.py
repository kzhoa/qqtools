"""Attempt evidence envelopes and recovery identity derived from local records."""

from .records import validate_identifier
from .responsibility_store import Conflict

RECORD_KEYS = {
    "processes": "process",
    "registrations": "process_registration",
    "observations": "exit_observation",
    "launch_intents": "launch_intent",
    "termination_decisions": "termination_decision",
    "wrappers": "wrapper",
    "authority_diagnostics": "authority_diagnostic",
}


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
