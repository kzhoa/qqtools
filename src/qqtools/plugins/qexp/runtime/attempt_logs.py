"""Classify historical Attempt references without opening their log contents."""

from __future__ import annotations

import stat
import uuid
from contextlib import contextmanager, nullcontext
from pathlib import Path

from .records import validate_identifier


def attempt_may_have_output(phase: str, timestamps: dict, process: dict) -> bool:
    return phase in {"running", "succeeded"} or bool(
        timestamps.get("process_created_at")
        or timestamps.get("running_at")
        or (timestamps.get("launch_authorized_at") and process.get("standard_log_layout") != "shared-task-attempt-v1")
    )


def shared_log_blocker(
    root: Path, task_id: str, attempt_id: str, references: object, *, was_executed: bool = False
) -> str | None:
    """Return a reason if the persisted references cannot use the standard shared log."""
    for label, value in (("task_id", task_id), ("attempt_id", attempt_id)):
        validate_identifier(value, label)
        if value in {".", ".."}:
            raise ValueError(f"invalid {label} for Attempt log")
    relative = Path(task_id) / f"{attempt_id}.log"
    logs = root / "logs"
    if references is not None and references != [] and references not in ([str(relative)], [str(logs / relative)]):
        return "nonstandard_or_machine_local_log_reference"
    # An Attempt may have no output yet. Follow no links, including the shared
    # log directory itself, and do not touch any machine-private reference.
    for path in (logs, logs / task_id, logs / relative):
        try:
            mode = path.lstat().st_mode
        except FileNotFoundError:
            if references or was_executed:
                return "standard_shared_log_missing"
            break
        if path == logs / relative:
            if not stat.S_ISREG(mode):
                return "nonregular_shared_log"
        elif not stat.S_ISDIR(mode):
            return "invalid_shared_log_directory"
    return None


def inventory_generation(root, read):
    epoch = read(root / "schema/attempt-log-generation.json")["attempt_log_generation"]["generation"]
    if not isinstance(epoch, str) or uuid.UUID(epoch).hex != epoch:
        raise ValueError("invalid Attempt inventory generation")
    return epoch


def new_generation():
    return {"attempt_log_generation": {"generation": uuid.uuid4().hex}}


def initialize_empty_log_inventory(root: Path, project_id: str) -> bool:
    """Establish an empty inventory before publishing a new Project schema."""
    from .store import atomic_replace

    if any((root / "attempts").iterdir()) or any((root / "machines").iterdir()):
        return False
    generation = new_generation()
    atomic_replace(root / "schema/attempt-log-enrollment.json", {"project_id": project_id})
    atomic_replace(root / "schema/attempt-log-generation.json", generation)
    atomic_replace(
        root / "schema/attempt-log-readiness.json",
        {
            "attempt_logs": {
                "project_id": project_id,
                "generation": generation["attempt_log_generation"]["generation"],
                "state": "ready",
            }
        },
    )
    return True


def log_readiness(root: Path, *, read=None) -> dict:
    """Verify the immutable writer fence, Project identity and completed inventory generation."""
    from functools import partial

    from .protocol_compatibility import STANDARD_ATTEMPT_LOGS_CAPABILITY
    from .store import read_json_limited

    read = read or partial(read_json_limited, max_bytes=65536, record_type="Attempt log readiness")
    schema = read(root / "schema/version.json")["schema"]
    if STANDARD_ATTEMPT_LOGS_CAPABILITY not in schema.get("required_capabilities", []):
        return {"state": "pending", "reason": "writer_fence_pending"}
    project = read(root / "project/identity.json")["project"]
    if project.get("shared_root") != str(root) or not project.get("project_id"):
        raise ValueError("Attempt log Project identity is unavailable")
    try:
        epoch = inventory_generation(root, read)
        proof = read(root / "schema/attempt-log-readiness.json")["attempt_logs"]
    except FileNotFoundError:
        return {"state": "pending", "reason": "inventory_pending"}
    if proof != {
        "generation": epoch,
        "project_id": project["project_id"],
        "state": "ready",
    }:
        return {"state": "pending", "reason": "inventory_generation_mismatch"}
    return proof


def attempt_write_guard(path: Path, value: dict):
    """Fence publication of a record that might introduce a nonstandard reference."""
    attempt = value.get("attempt")
    if isinstance(attempt, dict):
        task_id = attempt.get("task_id")
        attempt_id = attempt.get("attempt_id")
        process = attempt.get("process")
        if isinstance(process, dict) and task_id == path.parent.name and isinstance(attempt_id, str):
            try:
                if (
                    type(attempt.get("attempt_number")) is int
                    and path.name == f"{attempt['attempt_number']}.json"
                    and shared_log_blocker(
                        path.parents[2],
                        task_id,
                        attempt_id,
                        process.get("log_references"),
                        was_executed=attempt_may_have_output(
                            attempt["phase"], attempt["timestamps"], attempt["process"]
                        ),
                    )
                    is None
                ):
                    return nullcontext()
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                pass
    return _nonstandard_write_guard(path.parents[2])


@contextmanager
def _nonstandard_write_guard(root: Path):
    from .locks import exclusive
    from .protocol_compatibility import STANDARD_ATTEMPT_LOGS_CAPABILITY
    from .store import atomic_replace, read_json

    with exclusive(root / "locks/attempt-log-generation.lock"):
        try:
            schema = read_json(root / "schema/version.json")["schema"]
        except FileNotFoundError:
            schema = {}
        if STANDARD_ATTEMPT_LOGS_CAPABILITY in schema.get("required_capabilities", []):
            # Invalidating before publication also covers a failed or interrupted writer.
            atomic_replace(root / "schema/attempt-log-generation.json", new_generation())
        yield
