"""Resumable, advisory discovery of machine-local authority evidence."""

from __future__ import annotations

import os
import stat
from collections.abc import Generator, Iterable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from .paths import attempt_path, shared_paths
from .records import AttemptRecord, TaskRecord
from .store import read_json
from .supersession import is_attempt_detached_from_task


def is_path_present(path: Path) -> bool:
    """Only a missing path proves absence; propagate inaccessible metadata."""
    try:
        path.stat(follow_symlinks=False)
    except FileNotFoundError:
        return False
    return True


def validate_evidence_path(path: Path, root: Path) -> bool:
    """Require real directories and a regular leaf within the owned runtime root.

    Missing paths return False; inaccessible or redirected paths cannot prove a
    durable copy. Call under the owning evidence/reservation fence when mutating.
    """
    relative = path.relative_to(root)
    if not relative.parts or ".." in relative.parts:
        raise ValueError("evidence path must be a file inside its runtime root")
    directory = root
    for part in relative.parts:
        try:
            metadata = directory.stat(follow_symlinks=False)
        except FileNotFoundError:
            return False
        if not stat.S_ISDIR(metadata.st_mode):
            raise OSError(f"recovery evidence parent is not a real directory: {directory}")
        directory = directory / part
    try:
        metadata = path.stat(follow_symlinks=False)
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(metadata.st_mode):
        raise OSError(f"recovery evidence is not a regular file: {path}")
    return True


def iter_evidence_files(directory: Path, *, recursive: bool = False) -> Generator[Path, None, None]:
    """Stream regular JSON evidence; only an absent lane is an empty lane.

    Unlike glob, enumeration and metadata errors propagate. Symlinks and special
    JSON files cannot certify absence and are rejected. Close a partially consumed
    generator to release its open directory handles.
    """
    with closing(iter_evidence_entries(directory, recursive=recursive)) as entries:
        for path in entries:
            if path is not None:
                yield path


def iter_evidence_entries(directory: Path, *, recursive: bool = False) -> Generator[Path | None, None, None]:
    """Count each visited name, including non-JSON files and nested directories."""
    try:
        metadata = directory.stat(follow_symlinks=False)
    except FileNotFoundError:
        return
    if not stat.S_ISDIR(metadata.st_mode):
        raise NotADirectoryError(str(directory))
    with os.scandir(directory) as entries:
        for entry in entries:
            path = directory / entry.name
            if entry.is_symlink():
                raise OSError(f"cannot certify recovery evidence through a symlink: {path}")
            if recursive and entry.is_dir(follow_symlinks=False):
                yield None
                with closing(iter_evidence_entries(path, recursive=True)) as descendants:
                    yield from descendants
            elif entry.name.endswith(".json"):
                try:
                    metadata = entry.stat(follow_symlinks=False)
                except FileNotFoundError:
                    yield None
                    continue
                if not stat.S_ISREG(metadata.st_mode):
                    raise OSError(f"recovery evidence is not a regular file: {path}")
                yield path
            else:
                yield None


@dataclass(frozen=True, slots=True)
class EvidencePage:
    paths: tuple[Path, ...]
    entries_visited: int
    is_complete: bool


class EvidenceScan:
    """Visit a bounded number of directory entries without constructing an inventory.

    Each scan belongs to one supervisor thread. EOF closes the directory; the next
    call starts a new sweep, discovering missed notifications and concurrent writes.
    Restart discards the cursor. Directory replacement restarts discovery, but
    additions never restart an in-progress sweep and therefore cannot starve its tail.
    Paths are hints: consumers must reload evidence and validate write authority.
    """

    def __init__(self, directory: Path, *, directories: bool = False) -> None:
        self.directory = directory
        self._is_directory_scan = directories
        self._entries = None
        self._identity: tuple[int, int] | None = None
        self._slice_token: object | None = None

    def close(self) -> None:
        """Discard advisory discovery state and release the directory handle."""
        if self._entries is not None:
            self._entries.close()
        self._entries = None
        self._identity = None
        self._slice_token = None

    def take(self, limit: int, *, slice_token: object | None = None) -> EvidencePage:
        """Count every entry; an optional slice token shares one identity check.

        Use a fresh token for every bounded caller slice. Missing directories and
        EOF remain empty until the next token; records are always advisory hints.
        Without a token, every call checks identity and can start another sweep.
        """
        if type(limit) is not int or limit <= 0:
            raise ValueError("evidence discovery limit must be a positive integer")
        paths: list[Path] = []
        visited = 0
        try:
            if slice_token is None or slice_token is not self._slice_token:
                try:
                    metadata = self.directory.stat(follow_symlinks=False)
                except FileNotFoundError:
                    self.close()
                    self._slice_token = slice_token
                    return EvidencePage((), 0, True)
                if not stat.S_ISDIR(metadata.st_mode):
                    self.close()
                    raise NotADirectoryError(str(self.directory))
                identity = (metadata.st_dev, metadata.st_ino)
                if identity != self._identity:
                    self.close()
                    self._entries = os.scandir(self.directory)
                    self._identity = identity
                self._slice_token = slice_token
            if self._entries is None:
                return EvidencePage((), 0, True)
            for _ in range(limit):
                try:
                    entry = next(self._entries)
                except StopIteration:
                    self.close()
                    self._slice_token = slice_token
                    return EvidencePage(tuple(paths), visited, True)
                visited += 1
                if self._is_directory_scan:
                    is_selected = entry.is_dir(follow_symlinks=False)
                else:
                    is_selected = entry.name.endswith(".json") and entry.is_file(follow_symlinks=False)
                if is_selected:
                    paths.append(self.directory / entry.name)
            return EvidencePage(tuple(paths), visited, False)
        except OSError:
            self.close()
            raise


def directory_stamp(path: Path) -> tuple[int, int, int]:
    """Capture a directory's device, inode, and ctime_ns for atomic-record stability checks."""
    metadata = path.lstat()
    if not stat.S_ISDIR(metadata.st_mode):
        raise ValueError(f"Invalid ownership evidence directory: {path}")
    return metadata.st_dev, metadata.st_ino, metadata.st_ctime_ns


def validate_task_attempt_ownership(task: TaskRecord, attempts: dict[int, AttemptRecord]) -> None:
    """Validate that a Task's attempt sequence and active claim match its Attempt records."""
    number = task.attempt_control["current_attempt_number"]
    if number is not None and type(number) is not int:
        raise ValueError(f"Invalid Attempt number for Task {task.task_id}")
    current = attempts.get(number)
    attempt_id = task.attempt_control["current_attempt_id"]
    claim = task.claim_control["active_claim"]
    phase = task.state["projection"]
    next_number = task.attempt_control["next_attempt_number"]
    if (
        type(next_number) is not int
        or next_number < 1
        or (number is None and (next_number != 1 or attempts))
        or len(attempts) != next_number - 1
        or max(attempts, default=0) >= next_number
        or (number is not None and next_number != number + 1)
    ):
        raise ValueError(f"Inconsistent Attempt sequence for Task {task.task_id}")
    if number is not None and (number < 1 or current is None):
        raise ValueError(f"Missing or inconsistent Attempt for Task {task.task_id}")
    if attempt_id is not None and (current is None or current.attempt_id != attempt_id):
        raise ValueError(f"Missing or inconsistent Attempt for Task {task.task_id}")
    if claim is not None:
        if (
            current is None
            or attempt_id != current.attempt_id
            or phase != "running"
            or current.phase not in {"claimed", "starting", "running"}
            or (
                current.machine_name,
                current.attempt_id,
                current.attempt_number,
                current.current_fencing_token,
                current.reservation_id,
            )
            != (
                claim["machine_name"],
                claim["attempt_id"],
                claim["attempt_number"],
                claim["fencing_token"],
                claim["reservation_id"],
            )
        ):
            raise ValueError(f"Inconsistent claim for Task {task.task_id}")
    elif phase == "running":
        raise ValueError(f"Running Task {task.task_id} has no active claim")


def scan_shared_machine_ownership(
    shared_root: Path,
    machine_name: str,
    *,
    verify_stamps: bool = False,
) -> tuple[dict[Path, tuple[int, int, int]], list[str]]:
    """Scan shared Tasks and Attempts for unresolved ownership by ``machine_name``."""
    paths = shared_paths(shared_root)
    stamps: dict[Path, tuple[int, int, int]] = {}

    def entries(directory: Path) -> Iterable[Path]:
        stamps[directory] = directory_stamp(directory)
        return directory.iterdir()

    directories = {directory.name: directory for directory in entries(paths["attempts"])}
    blockers: list[str] = []
    for path in entries(paths["tasks"]):
        if not stat.S_ISREG(path.lstat().st_mode):
            raise ValueError(f"Invalid Task evidence: {path}")
        task = TaskRecord.from_dict(read_json(path))
        if path.name != f"{task.task_id}.json":
            raise ValueError(f"Task identity differs from {path}")
        attempts: dict[int, AttemptRecord] = {}
        directory = directories.pop(task.task_id, None)
        for file in entries(directory) if directory is not None else ():
            if not stat.S_ISREG(file.lstat().st_mode):
                raise ValueError(f"Invalid Attempt evidence: {file}")
            attempt = AttemptRecord.from_dict_for_task(read_json(file), task=task)
            if (
                type(attempt.attempt_number) is not int
                or attempt.attempt_number < 1
                or file != attempt_path(shared_root, attempt.task_id, attempt.attempt_number)
            ):
                raise ValueError(f"Attempt identity differs from {file}")
            attempts[attempt.attempt_number] = attempt
            if attempt.machine_name != machine_name or attempt.phase in {"succeeded", "failed", "cancelled"}:
                continue
            if not is_attempt_detached_from_task(shared_root, task, attempt):
                blockers.append(attempt.attempt_id)
        validate_task_attempt_ownership(task, attempts)
    for directory in directories.values():
        if any(entries(directory)):
            raise ValueError(f"Attempt without a corresponding Task: {directory}")
    if verify_stamps and any(directory_stamp(directory) != stamp for directory, stamp in stamps.items()):
        raise ValueError("Task or Attempt evidence changed during ownership inspection; retry cleanup.")
    return stamps, sorted(set(blockers))
