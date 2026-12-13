"""Crash-consistent isolation of Group truth from released cached writers."""

from __future__ import annotations

import os
import stat
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from pathlib import Path
from typing import Any

from .records import normalize_group_record, utc_now, validate_identifier
from .responsibility_store import DurableIO
from .store import atomic_replace, check_mutation_fence, read_json, read_json_limited

_GROUP_DIRECTORY = "groups-v2"
_IDENTITY_FILE = ".authority-identity"
_internal_provisional_read = ContextVar("qexp_internal_provisional_group_read", default=False)


class GroupRecordNotFound(FileNotFoundError):
    """The selected Group directory exists but has no record for this name."""


class GroupNotPublished(RuntimeError):
    """A provisional Group is present but its Submission is not committed."""


class GroupPublicationUnavailable(RuntimeError):
    """The Submission proof required to publish a Group cannot be established."""


@contextmanager
def provisional_group_reader():
    """Temporarily permit a fenced transaction to inspect its own Group stage."""
    token = _internal_provisional_read.set(True)
    try:
        yield
    finally:
        _internal_provisional_read.reset(token)


def authority_path(root: Path) -> Path:
    return root / "project/group-directory.json"


_authority_override = ContextVar("offline_group_authority", default=None)


@contextmanager
def pinned_group_authority(root: Path, identity: dict):
    """Use a verified directory pin during an exclusive offline conversion."""
    token = _authority_override.set((root, identity))
    try:
        yield
    finally:
        _authority_override.reset(token)


def _identity(path: Path) -> dict[str, int] | None:
    try:
        value = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISDIR(value.st_mode):
        raise RuntimeError(f"Group authority path is not a real directory: {path}")
    return {"device": value.st_dev, "inode": value.st_ino}


def _directory_identity(path: Path, *, storage: Any | None = None) -> dict[str, Any] | None:
    if _identity(path) is None:
        return None
    try:
        value = _read_limited(path / _IDENTITY_FILE, max_bytes=4096, storage=storage)["group_directory"]
    except FileNotFoundError as exc:
        raise RuntimeError("Group authority directory identity is missing") from exc
    if (
        not isinstance(value, dict)
        or type(value.get("version")) is not int
        or value["version"] != 1
        or not isinstance(value.get("directory_id"), str)
        or len(value["directory_id"]) != 32
        or not isinstance(value.get("project_id"), str)
        or not isinstance(value.get("shared_root"), str)
    ):
        raise RuntimeError("Group authority directory identity is invalid")
    return value


def _read_limited(path: Path, *, max_bytes: int, storage: Any | None = None) -> dict[str, Any]:
    if storage is not None:
        return storage.read_json_limited(path, max_bytes=max_bytes)
    return read_json_limited(path, max_bytes=max_bytes)


def group_directory(root: Path, *, storage: Any | None = None) -> Path:
    group_authority_identity(root, storage=storage)
    return root / _GROUP_DIRECTORY


def _read_group_record(
    directory: Path,
    name: str,
    *,
    read_json_fn: Callable[[Path], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    reader = read_json if read_json_fn is None else read_json_fn
    try:
        return reader(directory / f"{name}.json")
    except ValueError as exc:
        raise GroupPublicationUnavailable(f"Group {name!r} has an unreadable record: {exc}") from exc
    except FileNotFoundError as exc:
        if directory.is_dir():
            raise GroupRecordNotFound(exc.errno, exc.strerror, exc.filename) from exc
        raise


def read_group_raw(
    root: Path,
    name: str,
    *,
    storage: Any | None = None,
    read_json_fn: Callable[[Path], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Read one Group without applying Submission publication filtering."""
    return _read_group_record(group_directory(root, storage=storage), name, read_json_fn=read_json_fn)


def _submission_state(
    root: Path,
    operation_id: str,
    *,
    should_request_repair: bool = True,
    read_submission_state_fn: Callable[[Any, str], str] | None = None,
) -> str:
    """Read one bounded Submission proof without requiring a RootConfig object."""
    from .submission_control import SubmissionControlUnavailable, read_submission_state

    try:
        if read_submission_state_fn is not None:
            return read_submission_state_fn(root, operation_id)
        return read_submission_state(root, operation_id, should_request_repair=should_request_repair)
    except (FileNotFoundError, OSError, ValueError, SubmissionControlUnavailable) as exc:
        raise GroupPublicationUnavailable(
            f"Group publication proof for operation {operation_id!r} is unavailable."
        ) from exc


def group_visibility(
    root: Path,
    name: str,
    value: dict[str, Any] | None = None,
    *,
    should_request_repair: bool = True,
    storage: Any | None = None,
    read_json_fn: Callable[[Path], dict[str, Any]] | None = None,
    read_submission_state_fn: Callable[[Any, str], str] | None = None,
) -> dict[str, Any]:
    """Return the one published Group projection shared by all ordinary readers.

    A Group created by a Submission is published only after its exact operation
    reaches ``committed``.  Existing Groups remain visible while filtering
    Worker additions owned by an uncommitted Submission.
    """
    value = deepcopy(
        value if value is not None else read_group_raw(root, name, storage=storage, read_json_fn=read_json_fn)
    )
    try:
        normalize_group_record(value)
    except (TypeError, ValueError, KeyError) as exc:
        raise GroupPublicationUnavailable(f"Group {name!r} is malformed.") from exc
    group = value["group"]
    creation_operation_id = group.get("creation_operation_id")
    if creation_operation_id is not None:
        try:
            validate_identifier(creation_operation_id, "creation_operation_id")
        except (TypeError, ValueError) as exc:
            raise GroupPublicationUnavailable(f"Group {name!r} has invalid creation provenance.") from exc
        state = _submission_state(
            root,
            creation_operation_id,
            should_request_repair=should_request_repair,
            read_submission_state_fn=read_submission_state_fn,
        )
        if state != "committed":
            raise GroupNotPublished(
                f"Group {name!r} is not published; Submission operation {creation_operation_id!r} is {state}."
            )

    states: dict[str, str] = {}
    workers = group.get("worker_set", {})
    for machine, worker in list(workers.items()):
        operation_id = worker.get("added_by_operation")
        if operation_id is None:
            continue
        try:
            validate_identifier(operation_id, "added_by_operation")
        except (TypeError, ValueError) as exc:
            raise GroupPublicationUnavailable(
                f"Group {name!r} has invalid Worker publication provenance for {machine!r}."
            ) from exc
        state = states.setdefault(
            operation_id,
            _submission_state(
                root,
                operation_id,
                should_request_repair=should_request_repair,
                read_submission_state_fn=read_submission_state_fn,
            ),
        )
        if state != "committed":
            del workers[machine]
    return value


def read_group(
    root: Path,
    name: str,
    *,
    should_request_repair: bool = True,
    storage: Any | None = None,
    read_json_fn: Callable[[Path], dict[str, Any]] | None = None,
    read_submission_state_fn: Callable[[Any, str], str] | None = None,
) -> dict[str, Any]:
    """Read one Group from the pinned directory and apply publication visibility."""
    value = read_group_raw(root, name, storage=storage, read_json_fn=read_json_fn)
    if _internal_provisional_read.get():
        return value
    return group_visibility(
        root,
        name,
        value,
        should_request_repair=should_request_repair,
        storage=storage,
        read_json_fn=read_json_fn,
        read_submission_state_fn=read_submission_state_fn,
    )


def iter_published_groups(root: Path) -> list[dict[str, Any]]:
    """Enumerate ordinary Group projections, excluding unpublished records."""
    result: list[dict[str, Any]] = []
    for path in sorted(group_directory(root).glob("*.json")):
        try:
            result.append(read_group(root, path.stem))
        except GroupNotPublished:
            continue
    return result


def is_group_authority_isolated(root: Path, *, storage: Any | None = None) -> bool:
    group_authority_identity(root, storage=storage)
    return True


def group_authority_identity(root: Path, *, storage: Any | None = None) -> dict[str, Any]:
    override = _authority_override.get()
    if override is not None and override[0] == root:
        pinned = override[1]
    else:
        try:
            pinned = _read_limited(authority_path(root), max_bytes=4096, storage=storage)["group_directory"]
        except (FileNotFoundError, KeyError) as exc:
            raise RuntimeError("Group authority directory pin is missing") from exc
    identity = _directory_identity(root / _GROUP_DIRECTORY, storage=storage)
    project = _read_limited(root / "project/identity.json", max_bytes=4096, storage=storage)["project"]
    if (
        identity is None
        or identity != pinned
        or identity["shared_root"] != str(root)
        or project != {"project_id": identity["project_id"], "shared_root": str(root)}
    ):
        raise RuntimeError("Group authority destination identity changed")
    return {"project_id": identity["project_id"], "directory_identity": identity}


def initialize_group_authority(root: Path, project_id: str) -> None:
    """Pin the canonical directory before publishing a fresh Project."""
    if authority_path(root).exists():
        group_authority_identity(root)
        return
    destination = root / _GROUP_DIRECTORY
    check_mutation_fence(destination)
    if _identity(destination) is None:
        destination.mkdir()
    with os.scandir(destination) as entries:
        if any(entry.name != _IDENTITY_FILE for entry in entries):
            raise RuntimeError("Fresh Group authority destination contains existing Group records")
    identity_path = destination / _IDENTITY_FILE
    identity = {
        "version": 1,
        "directory_id": uuid.uuid4().hex,
        "project_id": project_id,
        "shared_root": str(root),
    }
    if identity_path.exists():
        stored = _directory_identity(destination)
        if stored["project_id"] != project_id or stored["shared_root"] != str(root):
            raise RuntimeError("Fresh Group authority destination belongs to another Project")
        identity = stored
    else:
        atomic_replace(identity_path, {"group_directory": identity})
    io = DurableIO()
    io.sync_directory(destination, "group_authority_identity")
    io.sync_directory(root, "group_authority_move")
    atomic_replace(authority_path(root), {"group_directory": identity})


def inspect_group_authority(cfg: object) -> dict[str, Any]:
    from .ready.state import assert_ready_writer_compatible

    try:
        directory = group_directory(cfg.shared_root)
        assert_ready_writer_compatible(cfg)
        return {"state": "active", "directory": directory.name, "diagnostic_only": True}
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        return {"state": "unavailable", "detail": str(exc), "diagnostic_only": True}


def activate_group_authority_locked(cfg: object) -> bool:
    """Verify the built-in Group authority and its ready writer under the schema fence."""
    from .project_format import validate_project_format
    from .ready.state import assert_ready_writer_compatible

    validate_project_format(cfg)
    assert_ready_writer_compatible(cfg)
    if not is_group_authority_isolated(cfg.shared_root):
        raise RuntimeError("Project Group authority is unavailable")
    return True
