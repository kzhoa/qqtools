"""Classify historical Attempt references without opening their log contents."""

from __future__ import annotations

import stat
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from .records import validate_identifier


class AttemptLogAdmissionError(RuntimeError):
    """Reject new work while the Project log inventory is unverified."""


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
    record = read(root / "schema/attempt-log-generation.json")["attempt_log_generation"]
    for key in ("generation", "previously_verified_generation"):
        if key == "generation" or key in record:
            epoch = record[key]
            if not isinstance(epoch, str) or uuid.UUID(epoch).hex != epoch:
                raise ValueError(f"invalid Attempt inventory {key}")
    return record


def new_generation():
    return {"attempt_log_generation": {"generation": uuid.uuid4().hex}}


def initialize_empty_log_inventory(root: Path, project_id: str) -> bool:
    """Establish an empty inventory before publishing a new Project schema."""
    from .store import atomic_replace

    if any((root / "attempts").iterdir()) or any((root / "machines").iterdir()):
        return False
    generation = new_generation()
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

    from .store import read_json_limited

    read = read or partial(read_json_limited, max_bytes=65536, record_type="Attempt log readiness")
    project = read(root / "project/identity.json")["project"]
    if project.get("shared_root") != str(root) or not project.get("project_id"):
        raise ValueError("Attempt log Project identity is unavailable")
    try:
        generation = inventory_generation(root, read)
        epoch = generation["generation"]
        proof = read(root / "schema/attempt-log-readiness.json")["attempt_logs"]
    except FileNotFoundError:
        return {"state": "pending", "reason": "inventory_pending"}
    if proof != {
        "generation": epoch,
        "project_id": project["project_id"],
        "state": "ready",
    }:
        prior = generation.get("previously_verified_generation")
        if isinstance(prior, str) and proof == {
            "generation": prior,
            "project_id": project["project_id"],
            "state": "ready",
        }:
            return {"state": "pending", "reason": "current_attempt_log_unavailable"}
        return {"state": "pending", "reason": "inventory_generation_mismatch"}
    return proof


def log_admission_status(root: Path) -> dict:
    try:
        return log_readiness(root)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        return {"state": "unverified", "reason": str(exc)}


@contextmanager
def claim_log_admission(root: Path) -> Iterator[bool]:
    """Pin the verified inventory while a new Task/Attempt claim is published."""
    from .locks import shared

    with shared(root / "locks/attempt-log-generation.lock"):
        yield log_admission_status(root)["state"] == "ready"


def require_log_admission(root: Path) -> None:
    readiness = log_admission_status(root)
    if readiness["state"] != "ready":
        raise AttemptLogAdmissionError(
            f"Project Attempt log readiness is unverified ({readiness['reason']}). "
            "Restore the verified Attempt log inventory."
        )


@contextmanager
def submission_log_admission(root: Path) -> Iterator[None]:
    """Pin log readiness until a new Submission has a durable recovery record."""
    from .locks import shared

    with shared(root / "locks/attempt-log-generation.lock"):
        require_log_admission(root)
        yield


@contextmanager
def attempt_log_write_guard(path: Path, value: dict) -> Iterator[None]:
    """Protect the inventory proof across publication of an unverified Attempt."""
    root = path.parents[2]
    attempt = value.get("attempt")
    if not (
        isinstance(attempt, dict)
        and type(attempt.get("attempt_number")) is int
        and path.name == f"{attempt['attempt_number']}.json"
    ):
        # A user-selected directory may be named attempts. Only a Project's
        # Attempt directory requires numbered Attempt records.
        try:
            (root / "schema/version.json").stat()
        except FileNotFoundError:
            yield
            return
        raise ValueError("Expected a numbered Attempt record in the Project Attempt directory")
    task_id = validate_identifier(attempt["task_id"], "task_id")
    attempt_id = validate_identifier(attempt["attempt_id"], "attempt_id")
    if task_id != path.parent.name or attempt_id in {".", ".."}:
        raise ValueError("Attempt log identity does not match its record")
    relative = Path(task_id) / f"{attempt_id}.log"
    process = attempt["process"]
    references = process.get("log_references")
    if references not in (None, [], [str(relative)], [str(root / "logs" / relative)]):
        raise ValueError("Attempt log must use its standard shared Project path")
    try:
        blocker = shared_log_blocker(
            root,
            task_id,
            attempt_id,
            references,
            was_executed=attempt_may_have_output(attempt["phase"], attempt["timestamps"], process),
        )
    except OSError:
        blocker = "standard_shared_log_unavailable"
    if blocker is None:
        yield
        return

    if (
        attempt["phase"] == "claimed"
        and not references
        and process.get("standard_log_layout") == "shared-task-attempt-v1"
    ):
        # A new claim has no execution output to preserve. Reject its invalid
        # destination before publication while the caller holds shared admission.
        raise ValueError(f"Cannot materialize Attempt with invalid standard log destination: {blocker}")

    from .locks import exclusive
    from .store import atomic_replace, check_mutation_fence, read_json

    check_mutation_fence(path)
    with exclusive(root / "locks/attempt-log-generation.lock"):
        try:
            schema = read_json(root / "schema/version.json")["schema"]
        except FileNotFoundError:
            schema = {}
        if schema:
            # Serialize with inventory completion, including a bridge recovery
            # already in progress when the writer discovered the missing log.
            generation = new_generation()
            readiness = log_admission_status(root)
            if readiness["state"] == "ready":
                generation["attempt_log_generation"]["previously_verified_generation"] = readiness["generation"]
            elif readiness.get("reason") == "current_attempt_log_unavailable":
                previous = inventory_generation(root, read_json)
                generation["attempt_log_generation"]["previously_verified_generation"] = previous[
                    "previously_verified_generation"
                ]
            atomic_replace(root / "schema/attempt-log-generation.json", generation)
        yield


def extract_traceback_or_tail(lines: Sequence[str], limit: int) -> tuple[list[str], bool]:
    """Return the last bounded Python traceback block from ``lines``, or the last ``limit`` lines."""
    if limit <= 0 or not lines:
        return [], False
    tb_index: int | None = None
    for idx in range(len(lines) - 1, -1, -1):
        if lines[idx].lstrip().startswith("Traceback (most recent call last):"):
            tb_index = idx
            break
    if tb_index is None:
        return list(lines[-limit:]), False

    block = [lines[tb_index]]
    saw_frame = False
    for line in lines[tb_index + 1 :]:
        stripped = line.lstrip()
        if line.startswith((" ", "\t")) or stripped.startswith(("File ", "^", "~")):
            block.append(line)
            saw_frame = True
        elif not line.strip() and not saw_frame:
            block.append(line)
        elif line.strip():
            block.append(line)
            break
        else:
            break

    if len(block) <= limit:
        return block, True
    if limit >= 4:
        return [block[0], "... (traceback truncated)", *block[-(limit - 2) :]], True
    return block[-limit:], True
