"""Read-only schema 6 record inspection shared by the maintenance bridge and converter."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

from .migration_inspection import CURRENT
from .runtime.attempt_logs import attempt_may_have_output, shared_log_blocker
from .runtime.paths import shared_paths
from .runtime.progress import _validate_projection
from .runtime.progress_v2 import _validate_projection_v2
from .runtime.progress_v3 import _validate_projection_v3
from .runtime.records import AttemptRecord, TaskRecord
from .runtime.store import atomic_replace, read_json
from .runtime.supersession import (
    has_superseded_ownership,
    has_supersession_annotation,
    inspect_supersession_event,
    validate_supersession_receipt,
)

_MAX_ADVISORY_BYTES = 16 * 1024
_PROGRESS_VALIDATORS = {
    "progress": _validate_projection,
    "progress-v2": _validate_projection_v2,
    "progress-v3": _validate_projection_v3,
}
PROGRESS_DIRECTORIES = tuple(_PROGRESS_VALIDATORS)


def _check_regular_file(path: Path, metadata: os.stat_result) -> None:
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
        raise RuntimeError(f"Expected an unlinked regular file at {path}")


def _read_advisory_record(path: Path, *, missing_ok: bool = False) -> dict | None:
    try:
        metadata = path.lstat()
    except FileNotFoundError:
        if missing_ok:
            return None
        raise
    _check_regular_file(path, metadata)
    descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as stream:
        _check_regular_file(path, os.fstat(stream.fileno()))
        data = stream.read(_MAX_ADVISORY_BYTES + 1)
        if len(data) > _MAX_ADVISORY_BYTES:
            raise ValueError("advisory record exceeds 16 KiB")
        document = json.loads(data.decode("utf-8"))
    if not isinstance(document, dict):
        raise ValueError("expected a JSON object")
    return document


def progress_directories(root: Path, *, report=None):
    for kind in PROGRESS_DIRECTORIES:
        parent = root / kind
        try:
            if not stat.S_ISDIR(parent.lstat().st_mode):
                raise ValueError(f"Expected a progress directory at {parent}")
            directories = sorted(parent.iterdir())
        except FileNotFoundError:
            continue
        except (OSError, ValueError) as exc:
            if report is None:
                raise
            report.blocked("progress", exc, parent)
            continue
        for directory in directories:
            try:
                if not stat.S_ISDIR(directory.lstat().st_mode):
                    raise ValueError(f"Expected a Task progress directory at {directory}")
            except (OSError, ValueError) as exc:
                if report is None:
                    raise
                report.blocked("progress", exc, directory)
                continue
            yield directory


def progress_snapshots(directory: Path, accepted_ids: tuple[str, ...], *, report=None):
    try:
        if directory.resolve() != directory:
            raise ValueError(f"Unsafe Task progress directory {directory}")
        entries = sorted(directory.iterdir())
    except FileNotFoundError:
        return
    except (OSError, ValueError) as exc:
        if report is None:
            raise
        report.blocked("progress", exc, directory)
        return
    for path in entries:
        if path.suffix != ".json":
            continue
        if report is not None:
            details = report.check("progress")["details"]
            details["inspected"] = details.get("inspected", 0) + 1
        observer = CURRENT.get()
        if observer is not None:
            observer.processed += 1
        try:
            snapshot = _read_advisory_record(path)
            if snapshot["task_id"] not in accepted_ids or snapshot["attempt_id"] != path.stem:
                raise ValueError("Progress snapshot identity does not match its path")
            _PROGRESS_VALIDATORS[directory.parent.name](snapshot, snapshot)
        except (KeyError, TypeError, ValueError, RecursionError) as exc:
            reason = f"Malformed progress snapshot ({exc})"
        except (OSError, RuntimeError) as exc:
            if report is None:
                raise
            report.blocked("progress", exc, path)
            continue
        else:
            yield path, snapshot
            continue
        if report is not None:
            report.warn(
                "progress",
                "Invalid advisory progress snapshots will be discarded during migration",
                path,
                detail=reason,
            )
        yield path, None


def _require_completed_bridge_journal(path: Path, record_key: str, *, status_command: str) -> None:
    error = (
        f"Cannot verify completed activation in {path.name}. With clients drained, use the released "
        f"qqtools 1.3.35 bridge to run '{status_command}'. Complete the activation before upgrading to 1.4.0."
    )
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return
    except OSError as exc:
        raise RuntimeError(error) from exc
    if not stat.S_ISREG(mode):
        raise RuntimeError(error)
    try:
        record = read_json(path)
        journal = record.get(record_key) if isinstance(record, dict) else None
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"{error} Unreadable or malformed journal: {exc}") from exc
    if not isinstance(journal, dict) or journal.get("phase") != "completed":
        detail = (
            f"phase={journal.get('phase')} activation_id={journal.get('activation_id')}"
            if isinstance(journal, dict)
            else "malformed journal"
        )
        if (
            not isinstance(journal, dict)
            or journal.get("phase") not in {"building", "awaiting_attestations", "normalizing"}
            or not isinstance(journal.get("activation_id"), str)
            or not journal["activation_id"]
        ):
            raise RuntimeError(f"{error} Malformed activation journal: {detail}")
        raise RuntimeError(f"{error} {detail}. Use the same activation ID for attestation and resume.")


def _check_storage_tree(root: Path) -> None:
    # Internal file aliases occur in the online operation indexes. Directory
    # links and external aliases cannot be safely rewritten by an offline pass.
    def fail(error: OSError):
        raise error

    for parent, subdirs, files in os.walk(root, onerror=fail):
        directory = Path(parent)
        observer = CURRENT.get()
        if observer is not None:
            observer.processed += len(files)
        for name in subdirs:
            if (directory / name).is_symlink():
                raise ValueError(f"Unsafe Project directory link {directory / name}")
        for name in files:
            path = directory / name
            if path.is_symlink() and not path.resolve().is_relative_to(root):
                raise ValueError(f"External Project file link {path}")


def _documents(directory: Path, *, report=None, category=None, active_aliases=()):
    try:
        if directory.resolve() != directory:
            raise ValueError(f"Unsafe Project record directory {directory}")
        entries = sorted(directory.iterdir())
    except FileNotFoundError:
        return
    except (OSError, ValueError) as exc:
        if report is None:
            raise
        report.blocked(category, exc, directory)
        return
    for path in entries:
        if path.suffix != ".json":
            continue
        if report is not None:
            details = report.check(category)["details"]
            details["inspected"] = details.get("inspected", 0) + 1
        observer = CURRENT.get()
        if observer is not None:
            observer.processed += 1
        try:
            if path.name in active_aliases and path.is_symlink() and path.readlink() == Path("active") / path.name:
                continue
            if not stat.S_ISREG(path.lstat().st_mode):
                raise ValueError(f"Expected a regular record at {path}")
            document = read_json(path)
            if not isinstance(document, dict):
                raise ValueError("expected a JSON object")
        except (OSError, ValueError) as exc:
            error = ValueError(f"Invalid JSON record at {path}: {exc}")
            if report is None:
                raise error from exc
            report.blocked(category, error, path)
            continue
        yield path, document


def _is_retired_orphan(task_path: Path, attempt: dict) -> bool:
    try:
        task = read_json(task_path)["task"]
    except FileNotFoundError:
        return False
    control = task["attempt_control"]
    claim = task["claim_control"]
    number = attempt["attempt_number"]
    current = control["current_attempt_number"]
    token = attempt["current_fencing_token"]
    epoch = claim["fencing_epoch"]
    if (
        task["task_id"] != attempt["task_id"]
        or claim["active_claim"] is not None
        or control["current_attempt_id"] == attempt["attempt_id"]
        or type(token) is not int
        or type(epoch) is not int
        or not 0 < token < epoch
        or type(number) is not int
        or type(current) is not int
        or not 0 < number <= current
    ):
        return False
    # A later Attempt owns the slot, or retry detached the last occupant.
    return number < current or (
        control["current_attempt_id"] is None and task["state"]["projection"] in {"queued", "cancelled"}
    )


def _require_superseded_start(root, path, document, original_id):
    """Verify detached starting ownership against both numbered Attempts before cutover."""
    task_id = path.parent.name
    task_file = shared_paths(root)["tasks"] / f"{task_id}.json"
    try:
        task_doc = read_json(task_file)
        task = task_doc["task"]
        attempt = AttemptRecord.from_dict(document)
        control = task["attempt_control"]
        number = control["current_attempt_number"]
        epoch = task["claim_control"]["fencing_epoch"]
        is_cancel_superseded = (
            attempt.attempt_number == number
            and control.get("current_attempt_id") is None
            and task["state"]["projection"] == "cancelled"
        )
        if (
            task["task_id"] != task_id
            or path.name != f"{attempt.attempt_number}.json"
            or attempt.authority_mode != "holder_bound"
            or type(number) is not int
            or type(attempt.attempt_number) is not int
            or not (0 < attempt.attempt_number < number or is_cancel_superseded)
            or type(epoch) is not int
            or type(attempt.current_fencing_token) is not int
            or epoch <= attempt.current_fencing_token
            or task["claim_control"]["active_claim"] is not None
        ):
            raise ValueError(f"conflicting Task ownership at {task_file}")
        latest = control.get("last_supersession")
        if not isinstance(latest, dict):
            raise ValueError(f"missing Task supersession receipt at {task_file}")
        if latest.get("attempt_id") == attempt.attempt_id:
            saved = latest
        else:
            # After another supersession the older receipt lives on the Attempt.
            validate_supersession_receipt(original_id, latest["attempt_id"], latest)
            if not attempt.attempt_number < latest["attempt_number"] <= number:
                raise ValueError(f"conflicting Task supersession receipt at {task_file}")
            saved = attempt.authorization.get("supersession_receipt")
        receipt = validate_supersession_receipt(original_id, attempt.attempt_id, saved)
        if receipt is None or not has_supersession_annotation(attempt, task_id, receipt):
            raise ValueError("missing supersession receipt or ownership annotation")
        inspect_supersession_event(root, receipt)
        if not is_cancel_superseded:
            _require_supersession_successor(root, path.parent, task_doc, task, attempt, original_id)
    except (KeyError, TypeError, ValueError, FileNotFoundError, AttributeError) as exc:
        raise ValueError(f"Unresolved Attempt at {path}: {exc}") from exc


def _require_supersession_successor(root, directory, task_doc, task, historical, original_id):
    control = task["attempt_control"]
    number = control["current_attempt_number"]
    path = directory / f"{number}.json"
    try:
        record = read_json(path)
        _normalize_terminal_authority(record["attempt"])
        successor = AttemptRecord.from_dict(record)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"malformed successor at {path}: {exc}") from exc
    pointer = control["current_attempt_id"]
    projection = task["state"]["projection"]
    terminal = {"succeeded", "failed", "cancelled"}
    # A committed terminal transition clears the ID and retains its number.
    expected_id = f"{original_id}-attempt-{number}" if pointer is None else pointer
    successor_is_cancel_superseded = (
        projection == "cancelled"
        and pointer is None
        and has_superseded_ownership(root, TaskRecord.from_dict(task_doc), successor)
    )
    if (
        successor.task_id != directory.name
        or type(successor.attempt_number) is not int
        or successor.attempt_number != number
        or successor.attempt_id != expected_id
        or successor.attempt_id == historical.attempt_id
        or (pointer is None and successor.phase not in terminal and not successor_is_cancel_superseded)
        or (projection in terminal and successor.phase != projection and not successor_is_cancel_superseded)
    ):
        raise ValueError(f"conflicting successor at {path}")


def _check_attempt_log(root, directory, attempt):
    process = attempt["process"]
    blocker = shared_log_blocker(
        root,
        directory.name,
        attempt["attempt_id"],
        process.get("log_references"),
        was_executed=attempt_may_have_output(attempt["phase"], attempt["timestamps"], process),
    )
    if blocker:
        raise ValueError(f"Attempt {attempt['attempt_id']}: {blocker}")


def _normalize_terminal_authority(attempt: dict) -> bool:
    if attempt.get("authority_mode") != "legacy_migrated":
        return False
    if attempt["phase"] not in {"succeeded", "failed", "cancelled"}:
        raise ValueError("Bridge Attempt with historical authority is not terminal")
    attempt["authority_mode"] = None
    return True


def inspect_attempt(root, path, document, *, original_ids=None, convert_attempts=False):
    paths = shared_paths(root)
    directory = path.parent
    attempt = document["attempt"]
    if (
        attempt["task_id"] != directory.name
        or attempt["phase"] in {"running", "claimed"}
        or (
            attempt["phase"] == "orphaned"
            and (
                path.name != f"{attempt['attempt_number']}.json"
                or not _is_retired_orphan(paths["tasks"] / f"{directory.name}.json", attempt)
            )
        )
    ):
        raise ValueError(f"Unresolved Attempt at {path}")
    if attempt["phase"] == "starting":
        original = (original_ids or {}).get(directory.name, directory.name)
        _require_superseded_start(root, path, document, original)
    _check_attempt_log(root, directory, attempt)
    if _normalize_terminal_authority(attempt) and convert_attempts:
        atomic_replace(path, document)


def backfill_phase_changed_at(document: dict) -> bool:
    """Add offline migration evidence before strict TaskRecord decoding."""
    state = document["task"]["state"]
    if "phase_changed_at" in state:
        return False
    meta = document["meta"]
    state["phase_changed_at"] = meta.get("updated_at") or meta["created_at"]
    return True
