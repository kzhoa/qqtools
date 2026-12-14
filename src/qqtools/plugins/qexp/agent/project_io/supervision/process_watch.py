"""Local process identity, immutable exit observations, and inotify directory watches."""

from __future__ import annotations

import ctypes
import os
import stat
import struct
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ....config_types import RootConfig
from ....runtime.authority_scan import is_path_present, validate_evidence_path
from ....runtime.paths import machine_project_paths
from ....runtime.process_evidence import inspect_local_group_identity, inspect_wrapper_identity
from ....runtime.records import validate_identifier
from ....runtime.store import read_json_limited
from ...context import MachineRuntime, ProjectBinding

if TYPE_CHECKING:
    from ...working_set import BindingTurn

PROCESS_IDENTITY_FIELDS = (
    "wrapper_pid",
    "wrapper_start_time_ticks",
    "process_group_id",
    "process_group_start_time_ticks",
)

_IN_CLOSE_WRITE = 0x00000008
_IN_MOVED_FROM = 0x00000040
_IN_MOVED_TO = 0x00000080
_IN_CREATE = 0x00000100
_IN_DELETE = 0x00000200
_IN_DELETE_SELF = 0x00000400
_IN_MOVE_SELF = 0x00000800
_IN_ONLYDIR = 0x01000000
_INOTIFY_CENSUS_MASK = (
    _IN_CLOSE_WRITE | _IN_MOVED_FROM | _IN_MOVED_TO | _IN_CREATE | _IN_DELETE | _IN_DELETE_SELF | _IN_MOVE_SELF
)
_INOTIFY_EVENT = struct.Struct("iIII")


def binding_signature(binding: ProjectBinding, registry_revision: int) -> tuple[str, ...]:
    return (
        binding.project_id,
        str(binding.shared_root),
        binding.machine_name,
        binding.registration_generation or "",
        binding.runtime_instance_id or "",
        binding.runtime_root or "",
        str(registry_revision),
    )


def binding_prefix(binding: ProjectBinding) -> tuple[str, ...]:
    """Return the binding ownership fields that should survive registry revisions."""
    return (
        binding.project_id,
        str(binding.shared_root),
        binding.machine_name,
        binding.registration_generation or "",
        binding.runtime_instance_id or "",
        binding.runtime_root or "",
    )


def local_binding_config(
    runtime: MachineRuntime,
    binding: ProjectBinding,
) -> RootConfig:
    """Build local-only paths without consulting the binding's shared config."""
    paths = machine_project_paths(runtime.root, binding.project_id)
    return RootConfig.from_canonical_paths(
        binding.shared_root,
        binding.shared_root.parent,
        binding.machine_name,
        paths["root"],
    )


def read_process_manifest(
    runtime: MachineRuntime,
    binding: ProjectBinding,
    path: Path,
    signature: tuple[str, ...],
) -> dict[str, Any] | None:
    """Read and validate one machine-local process manifest."""
    paths = machine_project_paths(runtime.root, binding.project_id)
    try:
        if not validate_evidence_path(path, paths["root"]):
            return None
        envelope = read_json_limited(path, max_bytes=65_536, record_type="process_manifest")
    except FileNotFoundError:
        return None
    process = envelope.get("process")
    if not isinstance(process, dict) or path.stem != process.get("attempt_id"):
        return None
    task_id = process.get("task_id")
    attempt_id = process.get("attempt_id")
    if not isinstance(task_id, str) or not isinstance(attempt_id, str):
        return None
    try:
        validate_identifier(task_id, "process task_id")
        validate_identifier(attempt_id, "process attempt_id")
    except ValueError:
        return None
    prefix = f"{task_id}-attempt-"
    if not attempt_id.startswith(prefix):
        return None
    suffix = attempt_id[len(prefix) :]
    if not suffix.isascii() or not suffix.isdigit() or suffix.startswith("0"):
        return None
    attempt_number = int(suffix)
    if attempt_id != f"{task_id}-attempt-{attempt_number}":
        return None
    fencing_token = process.get("fencing_token")
    if (
        type(fencing_token) is not int
        or fencing_token < 1
        or process.get("machine_name") != binding.machine_name
        or process.get("observed_state") != "running"
    ):
        return None
    reservation_id = process.get("reservation_id")
    if reservation_id is not None:
        try:
            validate_identifier(reservation_id, "process reservation_id")
        except ValueError:
            return None
    process_identity: dict[str, int | None] = {}
    for field_name in PROCESS_IDENTITY_FIELDS:
        value = process.get(field_name)
        positive = field_name in {"wrapper_pid", "process_group_id"}
        if value is not None and (type(value) is not int or value < (1 if positive else 0)):
            return None
        process_identity[field_name] = value
    identity = (
        task_id,
        attempt_id,
        str(attempt_number),
        str(fencing_token),
        reservation_id or "",
        *(
            "" if process_identity[field_name] is None else str(process_identity[field_name])
            for field_name in PROCESS_IDENTITY_FIELDS
        ),
    )
    return {
        "binding": binding,
        "binding_signature": signature,
        "intent_signature": identity,
        "due_key": (*binding_prefix(binding), *identity),
        "path": path,
        "parameters": {
            "task_id": task_id,
            "attempt_id": attempt_id,
            "attempt_number": attempt_number,
            "fencing_token": fencing_token,
            "reservation_id": reservation_id,
            "process_identity": process_identity,
        },
        "process": process,
    }


def read_isolated_authority_manifest(
    runtime: MachineRuntime,
    binding: ProjectBinding,
    path: Path,
    signature: tuple[str, ...],
) -> dict[str, Any] | None:
    """Read one exact local process manifest; never follow it into Project truth."""
    entry = read_process_manifest(runtime, binding, path, signature)
    if entry is None:
        return None
    paths = machine_project_paths(runtime.root, binding.project_id)
    try:
        observation_path = paths["observations"] / f"{entry['parameters']['attempt_id']}.json"
        if is_path_present(observation_path):
            if not validate_evidence_path(observation_path, paths["root"]):
                return None
            return None
        wrapper = inspect_wrapper_identity(entry["process"])
        group = inspect_local_group_identity(entry["process"])
    except (OSError, RuntimeError, ValueError, TypeError, KeyError):
        return None
    if wrapper.state != "alive" and group.state != "alive":
        return None
    return entry


def authority_evidence_matches_intent(evidence: Mapping[str, Any], intent: Mapping[str, Any]) -> bool:
    parameters = intent["parameters"]
    return all(
        evidence.get(field_name) == parameters[field_name]
        for field_name in (
            "task_id",
            "attempt_id",
            "attempt_number",
            "fencing_token",
            "reservation_id",
            "process_identity",
        )
    )


def parse_exit_observation(
    envelope: Any,
    attempt_id: str,
    task_id: str,
) -> int | None:
    """Validate and extract an integer exit code from a decoded exit observation envelope."""
    if not isinstance(envelope, Mapping):
        return None
    observation = envelope.get("exit_observation")
    if not isinstance(observation, Mapping):
        return None
    protocol_version = observation.get("protocol_version", 1)
    if type(protocol_version) is not int or protocol_version != 1:
        return None
    if observation.get("attempt_id") != attempt_id:
        return None
    observed_task_id = observation.get("task_id")
    if observed_task_id is not None and observed_task_id != task_id:
        return None
    code = observation.get("observed_exit_code")
    if type(code) is not int:
        return None
    return code


def read_exit_code(runtime: MachineRuntime, binding: ProjectBinding, entry: dict[str, Any]) -> int | None:
    """Read a bounded exit observation for one validated local process entry."""
    try:
        parameters = entry["parameters"]
        attempt_id = parameters["attempt_id"]
        task_id = parameters["task_id"]
        paths = machine_project_paths(runtime.root, binding.project_id)
        path = paths["observations"] / f"{attempt_id}.json"
        if not validate_evidence_path(path, paths["root"]):
            return None
        envelope = read_json_limited(path, max_bytes=65_536, record_type="exit_observation")
        return parse_exit_observation(envelope, attempt_id=attempt_id, task_id=task_id)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        return None


class _InotifyMux:
    """Share a Linux inotify instance across a coordinator's local censuses."""

    def __init__(self) -> None:
        self._fd: int | None = None
        self._failed = False
        self._subscribers: dict[int, dict[_DirectoryMutationWatch, set[str | None]]] = {}
        self._active_watches: set[_DirectoryMutationWatch] = set()
        try:
            libc = ctypes.CDLL(None, use_errno=True)
            init = libc.inotify_init1
            init.argtypes = [ctypes.c_int]
            init.restype = ctypes.c_int
            self._add_watch = libc.inotify_add_watch
            self._add_watch.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
            self._add_watch.restype = ctypes.c_int
            self._rm_watch = libc.inotify_rm_watch
            self._rm_watch.argtypes = [ctypes.c_int, ctypes.c_int]
            self._rm_watch.restype = ctypes.c_int
            fd = init(os.O_NONBLOCK | os.O_CLOEXEC)
            if fd < 0:
                raise OSError(ctypes.get_errno(), "inotify_init1 failed")
        except (AttributeError, OSError):
            self._failed = True
            return
        self._fd = fd

    @property
    def failed(self) -> bool:
        return self._failed or self._fd is None

    def add_watch(self, watch_obj: _DirectoryMutationWatch, path: Path) -> None:
        if self._failed or self._fd is None:
            watch_obj._failed = True
            return
        target = path
        selected_name: str | None = None
        try:
            metadata = target.stat(follow_symlinks=False)
        except FileNotFoundError:
            selected_name = target.name
            target = target.parent
        else:
            if not stat.S_ISDIR(metadata.st_mode):
                watch_obj._failed = True
                return
        self.drain()
        if self._failed or self._fd is None:
            watch_obj._failed = True
            return
        wd = self._add_watch(self._fd, os.fsencode(target), _INOTIFY_CENSUS_MASK | _IN_ONLYDIR)
        if wd < 0:
            watch_obj._failed = True
            return
        self._subscribers.setdefault(wd, {}).setdefault(watch_obj, set()).add(selected_name)
        watch_obj._wds.add(wd)

    def _fail(self) -> None:
        self._failed = True
        for watch_obj in self._active_watches:
            watch_obj._failed = True

    def drain(self) -> None:
        if self._failed or self._fd is None:
            return
        while True:
            try:
                events = os.read(self._fd, 4096)
            except BlockingIOError:
                return
            except OSError:
                self._fail()
                return
            if not events:
                self._fail()
                return
            offset = 0
            while offset < len(events):
                if len(events) - offset < _INOTIFY_EVENT.size:
                    self._fail()
                    return
                wd, _mask, _cookie, name_length = _INOTIFY_EVENT.unpack_from(events, offset)
                offset += _INOTIFY_EVENT.size
                end = offset + name_length
                if end > len(events):
                    self._fail()
                    return
                name_bytes, separator, _padding = events[offset:end].partition(b"\0")
                if name_length and not separator:
                    self._fail()
                    return
                name = os.fsdecode(name_bytes)
                offset = end
                if wd == -1:
                    for watch_obj in self._active_watches:
                        watch_obj._dirty = True
                else:
                    for watch_obj, filters in self._subscribers.get(wd, {}).items():
                        if None in filters or name in filters:
                            watch_obj._dirty = True

    def unsubscribe(self, watch_obj: _DirectoryMutationWatch) -> None:
        self._active_watches.discard(watch_obj)
        for wd in watch_obj._wds:
            subscribers = self._subscribers.get(wd)
            if subscribers is None:
                continue
            subscribers.pop(watch_obj, None)
            if not subscribers:
                self._subscribers.pop(wd)
                if self._fd is not None:
                    self._rm_watch(self._fd, wd)
        watch_obj._wds.clear()

    def close(self) -> None:
        if self._fd is not None:
            fd, self._fd = self._fd, None
            os.close(fd)
        for watch_obj in self._active_watches:
            watch_obj._wds.clear()
        self._active_watches.clear()
        self._subscribers.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except OSError:
            pass


class _DirectoryMutationWatch:
    """Fail-closed Linux mutation witness for one bounded local census."""

    def __init__(self, mux: _InotifyMux | None = None) -> None:
        self._owns_mux = mux is None
        self._mux = _InotifyMux() if mux is None else mux
        self._failed = False
        self._dirty = False
        self._wds: set[int] = set()
        self._mux._active_watches.add(self)

    def watch(self, path: Path) -> None:
        if not self._failed:
            self._mux.add_watch(self, path)

    def unchanged(self) -> bool:
        self._mux.drain()
        return not (self._failed or self._mux.failed or self._dirty)

    def close(self) -> None:
        self._failed = True
        self._mux.unsubscribe(self)
        if self._owns_mux:
            self._mux.close()


@dataclass(slots=True)
class _AuthorityQuiescenceCensus:
    turn: BindingTurn
    executor_epoch: str
    directory_versions: dict[Path, tuple[int, int, int, int] | None] = field(default_factory=dict)
    is_quiescent: bool = False
    mutation_watch: _DirectoryMutationWatch = field(default_factory=_DirectoryMutationWatch)

    @staticmethod
    def directory_version(path: Path) -> tuple[int, int, int, int] | None:
        try:
            metadata = path.stat(follow_symlinks=False)
        except FileNotFoundError:
            return None
        if not stat.S_ISDIR(metadata.st_mode):
            raise NotADirectoryError(str(path))
        return metadata.st_dev, metadata.st_ino, metadata.st_mtime_ns, metadata.st_ctime_ns

    def has_unchanged_directories(self) -> bool:
        return self.mutation_watch.unchanged() and all(
            self.directory_version(path) == version for path, version in self.directory_versions.items()
        )

    def track_directory(self, path: Path) -> None:
        self.mutation_watch.watch(path)
        self.directory_versions[path] = self.directory_version(path)

    def close(self) -> None:
        self.mutation_watch.close()
