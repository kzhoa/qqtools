"""Linux OS adapters for process/group identity, signaling, raw clock probes, and mount locality.

Strictly zero lease/clock policy logic and zero imports from ``kernel/``.
"""

from __future__ import annotations

import ctypes
import errno
import math
import os
import posixpath
import re
import signal
import stat
import subprocess
import sys
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .errors import LockOrderViolationError, OsProbeError, StorageConfigurationError
from .locks import LockHierarchy
from .store import check_io_boundary

_PROC_ROOT = Path("/proc")
_MOUNTINFO_PATH = Path("/proc/self/mountinfo")
_MACHINE_ID_PATHS: tuple[Path, ...] = (
    Path("/etc/machine-id"),
    Path("/var/lib/dbus/machine-id"),
)

_MAX_IDENTITY_FILE_BYTES = 256
_MAX_MACHINE_ID_LEN = 128
_MAX_PROC_STAT_BYTES = 65_536

_PR_SET_PDEATHSIG = 1
_PR_SET_CHILD_SUBREAPER = 36

_DEAD_STATE_CHARS: frozenset[str] = frozenset({"Z", "X", "x"})
_PROCESS_READ_REASONS: frozenset[str] = frozenset(
    {"invalid_identity", "read_failed", "invalid_process_stat", "unsupported_probe"}
)
_UNSUPPORTED_ERRNOS: frozenset[int] = frozenset(
    {
        errno.ENOSYS,
        getattr(errno, "ENOTSUP", errno.ENOSYS),
        getattr(errno, "EOPNOTSUPP", errno.ENOSYS),
    }
)

_TIME_ERROR = 5
_STA_UNSYNC = 0x0040
_STA_CLOCKERR = 0x1000

_OFFSET_PATTERN = re.compile(
    r"^System time\s*:\s*([+-]?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)\s+seconds",
    re.MULTILINE,
)
_ROOT_DELAY_PATTERN = re.compile(
    r"^Root delay\s*:\s*([+-]?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)\s+seconds",
    re.MULTILINE,
)
_DISPERSION_PATTERN = re.compile(
    r"^Root dispersion\s*:\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)\s+seconds",
    re.MULTILINE,
)
_SKEW_PATTERN = re.compile(
    r"^Skew\s*:\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)\s+ppm",
    re.MULTILINE,
)
_LEAP_PATTERN = re.compile(r"^Leap status\s*:\s*(.+)$", re.MULTILINE)

_OCTAL_ESCAPE_BYTES_RE = re.compile(rb"\\([0-7]{3})")

_LOCAL_PERSISTENT_FS_TYPES: frozenset[str] = frozenset(
    {
        "ext2",
        "ext3",
        "ext4",
        "xfs",
        "btrfs",
        "zfs",
        "f2fs",
        "jfs",
        "reiserfs",
        "bcachefs",
        "overlay",
    }
)
_LOCAL_VOLATILE_FS_TYPES: frozenset[str] = frozenset(
    {
        "tmpfs",
        "ramfs",
        "devtmpfs",
    }
)
_REMOTE_FS_TYPES: frozenset[str] = frozenset(
    {
        "nfs",
        "nfs4",
        "cifs",
        "smb3",
        "lustre",
        "ceph",
        "gpfs",
        "glusterfs",
        "sshfs",
        "9p",
        "virtiofs",
        "fuse",
    }
)

_REG_READ_NOFOLLOW_FLAGS = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
_REG_READ_FOLLOW_FLAGS = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)

ExactProcessState = Literal[
    "alive",
    "exited_absent",
    "exited_zombie",
    "exited_reused",
    "rebooted",
    "foreign_host",
    "foreign_namespace",
    "unknown",
]

SignalOutcome = Literal["delivered", "absent_or_mismatch", "unsupported", "failed"]

FilesystemLocality = Literal["local_persistent", "local_volatile", "remote_or_unknown"]

ClockProviderName = Literal["chrony", "linux_adjtimex"]


@dataclass(frozen=True, slots=True)
class ProcessScope:
    """Host, boot, and PID-namespace identity scope for process comparisons."""

    host_id: str
    boot_id: str
    pid_ns_inode: int

    def __post_init__(self) -> None:
        if not isinstance(self.host_id, str) or not self.host_id:
            raise ValueError("host_id must be a non-empty string")
        if not isinstance(self.boot_id, str) or not self.boot_id:
            raise ValueError("boot_id must be a non-empty string")
        if type(self.pid_ns_inode) is not int or self.pid_ns_inode <= 0:
            raise ValueError("pid_ns_inode must be a positive int")


@dataclass(frozen=True, slots=True)
class ProcessStatSnapshot:
    """Parsed identity snapshot extracted from ``/proc/<pid>/stat``."""

    pid: int
    state_char: str
    ppid: int
    pgrp: int
    start_time_ticks: int


@dataclass(frozen=True, slots=True)
class ProcessIdentityResult:
    """Lossless result of reading ``/proc/<pid>/stat``."""

    state: Literal["present", "absent", "unknown"]
    stat: ProcessStatSnapshot | None = None
    reason: Literal["invalid_identity", "read_failed", "invalid_process_stat", "unsupported_probe"] | None = None

    def __post_init__(self) -> None:
        if self.state == "present":
            if self.stat is None or self.reason is not None:
                raise ValueError("present ProcessIdentityResult requires stat only")
        elif self.state == "absent":
            if self.stat is not None or self.reason is not None:
                raise ValueError("absent ProcessIdentityResult cannot include stat or reason")
        elif self.state == "unknown":
            if self.stat is not None or self.reason not in _PROCESS_READ_REASONS:
                raise ValueError("unknown ProcessIdentityResult requires a bounded reason only")
        else:
            raise ValueError(f"invalid ProcessIdentityResult state: {self.state!r}")


@dataclass(frozen=True, slots=True)
class ExactProcessStatus:
    """Result of an exact process or process-group double-sandwich probe."""

    state: ExactProcessState
    stat: ProcessStatSnapshot | None = None
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class ProcessPresence:
    """Lossless result of a zero-signal process-group presence check."""

    state: Literal["present", "absent", "unknown"]
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class RawClockSample:
    """Raw clock error-interval sample reported by an OS clock provider."""

    sample_id: str
    provider: ClockProviderName
    observed_utc_ns: int
    observed_monotonic_ns: int
    boot_id: str
    lower_error_seconds: float
    upper_error_seconds: float
    max_drift_rate: float


@dataclass(frozen=True, slots=True)
class ClockProbeResult:
    """Outcome of probing one OS clock provider."""

    provider: ClockProviderName
    sample: RawClockSample | None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class MountClassification:
    """Three-state locality classification derived from ``/proc/self/mountinfo``."""

    fstype: str
    mount_point: str
    locality: FilesystemLocality
    is_overlay: bool


class _Timex(ctypes.Structure):
    """Linux ``struct timex`` layout matching ``<sys/timex.h>`` (including trailing padding)."""

    _fields_ = [
        ("modes", ctypes.c_uint),
        ("offset", ctypes.c_long),
        ("freq", ctypes.c_long),
        ("maxerror", ctypes.c_long),
        ("esterror", ctypes.c_long),
        ("status", ctypes.c_int),
        ("constant", ctypes.c_long),
        ("precision", ctypes.c_long),
        ("tolerance", ctypes.c_long),
        ("time_sec", ctypes.c_long),
        ("time_usec", ctypes.c_long),
        ("tick", ctypes.c_long),
        ("ppsfreq", ctypes.c_long),
        ("jitter", ctypes.c_long),
        ("shift", ctypes.c_int),
        ("stabil", ctypes.c_long),
        ("jitcnt", ctypes.c_long),
        ("calcnt", ctypes.c_long),
        ("errcnt", ctypes.c_long),
        ("stbcnt", ctypes.c_long),
        ("tai", ctypes.c_int),
        ("_reserved", ctypes.c_int * 11),
    ]


def _is_linux_platform() -> bool:
    return isinstance(sys.platform, str) and sys.platform == "linux"


def _proc_interface_supported(proc_root: Path | None = None) -> bool:
    if not _is_linux_platform():
        return False
    root = _PROC_ROOT if proc_root is None else proc_root
    check_io_boundary(root)
    try:
        return root.is_dir()
    except (OSError, TypeError):
        return False


def _read_bounded_regular_bytes(
    path: Path,
    *,
    max_bytes: int,
    follow_symlinks: bool,
) -> bytes:
    flags = _REG_READ_FOLLOW_FLAGS if follow_symlinks else _REG_READ_NOFOLLOW_FLAGS
    fd = os.open(path, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, f"expected regular file: {path}")
        buf = bytearray()
        while len(buf) <= max_bytes:
            chunk = os.read(fd, max_bytes + 1 - len(buf))
            if not chunk:
                break
            buf.extend(chunk)
        if len(buf) > max_bytes:
            raise ValueError(f"file exceeds maximum allowed size ({max_bytes} bytes): {path}")
        return bytes(buf)
    finally:
        os.close(fd)


def _is_safe_machine_id(value: str) -> bool:
    if not value or len(value) > _MAX_MACHINE_ID_LEN:
        return False
    if not value.isascii():
        return False
    if value.lower() == "uninitialized" or all(ch == "0" for ch in value):
        return False
    if ".." in value or "/" in value or "\\" in value or "\x00" in value:
        return False
    return all(33 <= ord(ch) <= 126 for ch in value)


def _load_prctl() -> ctypes._CFuncPtr:
    if not _is_linux_platform():
        raise OsProbeError("Linux prctl requires Linux platform")
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        prctl = libc.prctl
    except (AttributeError, OSError) as exc:
        raise OsProbeError(f"Linux prctl is unavailable: {exc}") from exc
    prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    prctl.restype = ctypes.c_int
    return prctl


def require_linux_proc() -> None:
    """Verify the current runtime is Linux with an accessible ``/proc`` directory."""
    if not _proc_interface_supported(_PROC_ROOT):
        raise StorageConfigurationError("Linux and /proc are required")


def read_boot_id(*, proc_root: Path = Path("/proc")) -> str:
    """Read and strictly validate the canonical lowercase RFC 4122 Linux boot UUID."""
    root = Path(proc_root)
    if not _proc_interface_supported(root):
        raise OsProbeError(f"Linux /proc interface unavailable at {root}")
    boot_id_path = root / "sys" / "kernel" / "random" / "boot_id"
    check_io_boundary(boot_id_path)
    try:
        raw = _read_bounded_regular_bytes(
            boot_id_path,
            max_bytes=_MAX_IDENTITY_FILE_BYTES,
            follow_symlinks=False,
        )
    except (OSError, ValueError) as exc:
        raise OsProbeError(f"failed to read Linux boot_id from {boot_id_path}: {exc}") from exc
    try:
        value = raw.decode("ascii").strip()
    except UnicodeDecodeError as exc:
        raise OsProbeError("Linux boot_id is not valid ASCII") from exc
    try:
        parsed = uuid.UUID(value)
    except ValueError as exc:
        raise OsProbeError(f"Linux boot_id is not a valid UUID: {value!r}") from exc
    canonical = str(parsed)
    if value != canonical:
        raise OsProbeError(f"Linux boot_id is not canonical lowercase RFC 4122 UUID: {value!r}")
    if parsed.variant != uuid.RFC_4122 or parsed.version not in (1, 2, 3, 4, 5, 6, 7, 8):
        raise OsProbeError(f"Linux boot_id is not a valid RFC 4122 UUID (variant/version): {value!r}")
    return canonical


def read_pid_namespace_inode(*, proc_root: Path = Path("/proc")) -> int:
    """Return the positive inode number for ``<proc_root>/self/ns/pid``."""
    root = Path(proc_root)
    if not _proc_interface_supported(root):
        raise OsProbeError(f"Linux /proc interface unavailable at {root}")
    ns_path = root / "self" / "ns" / "pid"
    check_io_boundary(ns_path)
    try:
        # Procfs namespace entries are magic symlinks; os.stat follows to the nsfs inode.
        st = os.stat(ns_path)
    except OSError as exc:
        raise OsProbeError(f"failed to stat PID namespace at {ns_path}: {exc}") from exc
    ino = st.st_ino
    if type(ino) is not int or ino <= 0:
        raise OsProbeError(f"invalid PID namespace inode at {ns_path}: {ino!r}")
    return ino


def read_host_machine_id() -> str:
    """Read and validate the host machine identifier from ``/etc/machine-id`` or D-Bus fallback."""
    if not _is_linux_platform():
        raise OsProbeError("host machine-id probe requires Linux")
    for candidate in _MACHINE_ID_PATHS:
        check_io_boundary(candidate)
        try:
            raw = _read_bounded_regular_bytes(
                candidate,
                max_bytes=_MAX_IDENTITY_FILE_BYTES,
                follow_symlinks=True,
            )
        except FileNotFoundError:
            continue
        except (OSError, ValueError) as exc:
            raise OsProbeError(f"failed to read host machine-id from {candidate}: {exc}") from exc
        try:
            value = raw.decode("ascii").strip()
        except UnicodeDecodeError as exc:
            raise OsProbeError(f"host machine-id is not valid ASCII in {candidate}") from exc
        if not value:
            continue
        if not _is_safe_machine_id(value):
            raise OsProbeError(f"invalid host machine-id in {candidate}: {value!r}")
        return value
    raise OsProbeError("no valid host machine-id found in /etc/machine-id or /var/lib/dbus/machine-id")


def current_process_scope() -> ProcessScope:
    """Collect the current host, boot, and PID-namespace identity scope."""
    require_linux_proc()
    return ProcessScope(
        host_id=read_host_machine_id(),
        boot_id=read_boot_id(proc_root=_PROC_ROOT),
        pid_ns_inode=read_pid_namespace_inode(proc_root=_PROC_ROOT),
    )


def _parse_proc_stat_bytes(expected_pid: int, raw: bytes) -> ProcessStatSnapshot | None:
    close_paren = raw.rfind(b")")
    open_paren = raw.find(b"(")
    if open_paren < 0 or close_paren < 0 or open_paren >= close_paren:
        return None
    try:
        stat_pid = int(raw[:open_paren].strip())
    except ValueError:
        return None
    if stat_pid != expected_pid:
        return None
    try:
        fields = raw[close_paren + 1 :].decode("ascii").split()
    except UnicodeDecodeError:
        return None
    if len(fields) <= 19:
        return None
    state_char = fields[0]
    if len(state_char) != 1:
        return None
    try:
        ppid = int(fields[1])
        pgrp = int(fields[2])
        start_time_ticks = int(fields[19])
    except ValueError:
        return None
    if ppid < 0 or pgrp < 0 or start_time_ticks < 0:
        return None
    return ProcessStatSnapshot(
        pid=stat_pid,
        state_char=state_char,
        ppid=ppid,
        pgrp=pgrp,
        start_time_ticks=start_time_ticks,
    )


def observe_process_identity(pid: int) -> ProcessIdentityResult:
    """Observe ``/proc/<pid>/stat`` robustly, handling spaces and ``)`` in ``comm``."""
    if type(pid) is not int or pid < 1:
        return ProcessIdentityResult(state="unknown", reason="invalid_identity")
    if not _proc_interface_supported(_PROC_ROOT):
        return ProcessIdentityResult(state="unknown", reason="unsupported_probe")
    stat_path = _PROC_ROOT / str(pid) / "stat"
    check_io_boundary(stat_path)
    try:
        raw = _read_bounded_regular_bytes(
            stat_path,
            max_bytes=_MAX_PROC_STAT_BYTES,
            follow_symlinks=False,
        )
    except (FileNotFoundError, ProcessLookupError):
        return ProcessIdentityResult(state="absent")
    except ValueError:
        return ProcessIdentityResult(state="unknown", reason="invalid_process_stat")
    except OSError:
        return ProcessIdentityResult(state="unknown", reason="read_failed")
    snapshot = _parse_proc_stat_bytes(pid, raw)
    if snapshot is None:
        return ProcessIdentityResult(state="unknown", reason="invalid_process_stat")
    return ProcessIdentityResult(state="present", stat=snapshot)


def _check_process_scope(
    *,
    expected_boot_id: str,
    expected_pid_ns_inode: int | None,
    expected_host_id: str | None,
) -> ExactProcessStatus | None:
    if expected_host_id is not None:
        if not isinstance(expected_host_id, str) or not expected_host_id:
            return ExactProcessStatus(state="unknown", reason="invalid_expected_host_id")
        try:
            current_host_id = read_host_machine_id()
        except OsProbeError as exc:
            return ExactProcessStatus(state="unknown", reason=f"host_id_probe_failed:{exc}")
        if current_host_id != expected_host_id:
            return ExactProcessStatus(state="foreign_host", reason="host_id_mismatch")

    if expected_pid_ns_inode is not None:
        if type(expected_pid_ns_inode) is not int or expected_pid_ns_inode <= 0:
            return ExactProcessStatus(state="unknown", reason="invalid_expected_pid_ns_inode")
        try:
            current_pid_ns = read_pid_namespace_inode(proc_root=_PROC_ROOT)
        except OsProbeError as exc:
            return ExactProcessStatus(state="unknown", reason=f"pid_ns_probe_failed:{exc}")
        if current_pid_ns != expected_pid_ns_inode:
            return ExactProcessStatus(state="foreign_namespace", reason="pid_ns_mismatch")

    if not isinstance(expected_boot_id, str) or not expected_boot_id:
        return ExactProcessStatus(state="unknown", reason="invalid_expected_boot_id")
    try:
        current_boot_id = read_boot_id(proc_root=_PROC_ROOT)
    except OsProbeError as exc:
        return ExactProcessStatus(state="unknown", reason=f"boot_id_probe_failed:{exc}")
    if current_boot_id != expected_boot_id:
        return ExactProcessStatus(state="rebooted", reason="boot_id_mismatch")
    return None


def _probe_zero_signal(target_id: int, *, is_group: bool) -> Literal["present", "absent", "unknown"]:
    probe = getattr(os, "killpg" if is_group else "kill", None)
    if probe is None:
        return "unknown"
    try:
        probe(target_id, 0)
    except ProcessLookupError:
        return "absent"
    except PermissionError:
        return "present"
    except OSError as exc:
        if exc.errno == errno.ESRCH:
            return "absent"
        if exc.errno == errno.EPERM:
            return "present"
        return "unknown"
    return "present"


def observe_exact_process(
    pid: int,
    start_time_ticks: int,
    *,
    expected_boot_id: str,
    expected_pid_ns_inode: int | None = None,
    expected_host_id: str | None = None,
) -> ExactProcessStatus:
    """Double-sandwich exact process probe (``stat_1 -> kill(pid, 0) -> stat_2``)."""
    if type(pid) is not int or pid < 1 or type(start_time_ticks) is not int or start_time_ticks < 0:
        return ExactProcessStatus(state="unknown", reason="invalid_identity")
    scope_status = _check_process_scope(
        expected_boot_id=expected_boot_id,
        expected_pid_ns_inode=expected_pid_ns_inode,
        expected_host_id=expected_host_id,
    )
    if scope_status is not None:
        return scope_status

    id1 = observe_process_identity(pid)
    if id1.state == "absent":
        return ExactProcessStatus(state="exited_absent")
    if id1.state == "unknown" or id1.stat is None:
        return ExactProcessStatus(state="unknown", reason=id1.reason)
    if id1.stat.start_time_ticks != start_time_ticks:
        return ExactProcessStatus(state="exited_reused", stat=id1.stat, reason="start_time_ticks_mismatch")
    if id1.stat.state_char in _DEAD_STATE_CHARS:
        return ExactProcessStatus(state="exited_zombie", stat=id1.stat, reason=f"state_{id1.stat.state_char}")

    sig_state = _probe_zero_signal(pid, is_group=False)
    if sig_state == "absent":
        return ExactProcessStatus(state="exited_absent")
    if sig_state == "unknown":
        return ExactProcessStatus(state="unknown", reason="kill_probe_failed")

    id2 = observe_process_identity(pid)
    if id2.state == "absent":
        return ExactProcessStatus(state="exited_absent")
    if id2.state == "unknown" or id2.stat is None:
        return ExactProcessStatus(state="unknown", reason=id2.reason)
    if id2.stat.start_time_ticks != start_time_ticks:
        return ExactProcessStatus(state="exited_reused", stat=id2.stat, reason="start_time_ticks_mismatch")
    if id2.stat.state_char in _DEAD_STATE_CHARS:
        return ExactProcessStatus(state="exited_zombie", stat=id2.stat, reason=f"state_{id2.stat.state_char}")
    return ExactProcessStatus(state="alive", stat=id2.stat)


def _scan_live_group_member(
    pgid: int,
    *,
    min_start_time_ticks: int | None,
) -> Literal["found", "none", "unknown"]:
    if not _proc_interface_supported(_PROC_ROOT):
        return "unknown"
    saw_unknown = False
    try:
        with os.scandir(_PROC_ROOT) as entries:
            for entry in entries:
                if not entry.name.isascii() or not entry.name.isdigit():
                    continue
                member_pid = int(entry.name)
                if member_pid < 1:
                    continue
                observed = observe_process_identity(member_pid)
                if observed.state == "absent":
                    continue
                if observed.state == "unknown" or observed.stat is None:
                    saw_unknown = True
                    continue
                member = observed.stat
                if member.pgrp != pgid or member.state_char in _DEAD_STATE_CHARS:
                    continue
                if min_start_time_ticks is None or member.start_time_ticks >= min_start_time_ticks:
                    return "found"
    except OSError:
        return "unknown"
    return "unknown" if saw_unknown else "none"


def _resolve_reused_or_orphan_group(
    pgid: int,
    start_time_ticks: int,
    *,
    leader_reused: bool,
    leader_stat: ProcessStatSnapshot | None,
) -> ExactProcessStatus:
    scan_result = _scan_live_group_member(pgid, min_start_time_ticks=start_time_ticks)
    if scan_result == "found":
        return ExactProcessStatus(
            state="alive",
            stat=None,
            reason="group_member_alive_without_leader",
        )
    if scan_result == "unknown":
        return ExactProcessStatus(state="unknown", reason="group_member_scan_incomplete")
    if leader_reused:
        return ExactProcessStatus(state="exited_reused", stat=leader_stat, reason="start_time_ticks_mismatch")
    reprobe = _probe_zero_signal(pgid, is_group=True)
    if reprobe == "absent":
        return ExactProcessStatus(state="exited_absent")
    if reprobe == "present":
        return ExactProcessStatus(state="exited_zombie", reason="only_zombie_group_members")
    return ExactProcessStatus(state="unknown", reason="killpg_probe_failed")


def _resolve_zombie_leader_group(
    pgid: int,
    leader_stat: ProcessStatSnapshot,
) -> ExactProcessStatus:
    # While the matching leader PID remains unreaped, no new group can reuse pgid.
    scan_result = _scan_live_group_member(pgid, min_start_time_ticks=None)
    if scan_result == "found":
        return ExactProcessStatus(
            state="alive",
            stat=leader_stat,
            reason="group_member_alive_under_zombie_leader",
        )
    if scan_result == "unknown":
        return ExactProcessStatus(state="unknown", stat=leader_stat, reason="group_member_scan_incomplete")
    return ExactProcessStatus(
        state="exited_zombie",
        stat=leader_stat,
        reason=f"state_{leader_stat.state_char}",
    )


def observe_exact_process_group(
    pgid: int,
    start_time_ticks: int,
    *,
    expected_boot_id: str,
    expected_pid_ns_inode: int | None = None,
    expected_host_id: str | None = None,
) -> ExactProcessStatus:
    """Double-sandwich exact process-group probe (``stat_1(pgid) -> killpg(pgid, 0) -> stat_2(pgid)``)."""
    if type(pgid) is not int or pgid < 1 or type(start_time_ticks) is not int or start_time_ticks < 0:
        return ExactProcessStatus(state="unknown", reason="invalid_identity")
    scope_status = _check_process_scope(
        expected_boot_id=expected_boot_id,
        expected_pid_ns_inode=expected_pid_ns_inode,
        expected_host_id=expected_host_id,
    )
    if scope_status is not None:
        return scope_status

    id1 = observe_process_identity(pgid)
    if id1.state == "unknown":
        return ExactProcessStatus(state="unknown", reason=id1.reason)

    sig_state = _probe_zero_signal(pgid, is_group=True)
    if sig_state == "unknown":
        return ExactProcessStatus(state="unknown", reason="killpg_probe_failed")

    id2 = observe_process_identity(pgid)
    if id2.state == "unknown":
        return ExactProcessStatus(state="unknown", reason=id2.reason)

    if sig_state == "absent":
        if id2.state == "present" and id2.stat is not None:
            if id2.stat.start_time_ticks != start_time_ticks:
                return ExactProcessStatus(state="exited_reused", stat=id2.stat, reason="start_time_ticks_mismatch")
            if id2.stat.state_char in _DEAD_STATE_CHARS:
                return ExactProcessStatus(state="exited_zombie", stat=id2.stat, reason=f"state_{id2.stat.state_char}")
            return ExactProcessStatus(state="unknown", stat=id2.stat, reason="inconsistent_killpg_esrch")
        if id1.state == "present" and id1.stat is not None and id1.stat.start_time_ticks != start_time_ticks:
            return ExactProcessStatus(state="exited_reused", stat=id1.stat, reason="start_time_ticks_mismatch")
        return ExactProcessStatus(state="exited_absent")

    # sig_state == "present": evaluate id2 with leader reuse, zombie leader, and orphan member checks.
    if id2.state == "absent":
        return _resolve_reused_or_orphan_group(pgid, start_time_ticks, leader_reused=False, leader_stat=None)

    assert id2.stat is not None
    if id2.stat.start_time_ticks != start_time_ticks:
        if id2.stat.pgrp == pgid:
            return ExactProcessStatus(state="exited_reused", stat=id2.stat, reason="start_time_ticks_mismatch")
        return _resolve_reused_or_orphan_group(pgid, start_time_ticks, leader_reused=True, leader_stat=id2.stat)

    if id2.stat.pgrp != pgid:
        return _resolve_reused_or_orphan_group(pgid, start_time_ticks, leader_reused=False, leader_stat=id2.stat)

    if id2.stat.state_char in _DEAD_STATE_CHARS:
        return _resolve_zombie_leader_group(pgid, id2.stat)

    return ExactProcessStatus(state="alive", stat=id2.stat)


def observe_process_group_presence(pgid: int) -> ProcessPresence:
    """Observe process-group presence via ``os.killpg(pgid, 0)``."""
    if type(pgid) is not int or pgid < 1:
        return ProcessPresence(state="unknown", reason="invalid_identity")
    killpg = getattr(os, "killpg", None)
    if killpg is None:
        return ProcessPresence(state="unknown", reason="unsupported_probe")
    try:
        killpg(pgid, 0)
    except ProcessLookupError:
        return ProcessPresence(state="absent")
    except PermissionError:
        return ProcessPresence(state="present")
    except OSError as exc:
        if exc.errno == errno.ESRCH:
            return ProcessPresence(state="absent")
        if exc.errno == errno.EPERM:
            return ProcessPresence(state="present")
        if exc.errno in _UNSUPPORTED_ERRNOS:
            return ProcessPresence(state="unknown", reason="unsupported_probe")
        return ProcessPresence(state="unknown", reason="read_failed")
    return ProcessPresence(state="present")


def pidfd_supported() -> bool:
    """Return whether Linux ``pidfd_open`` and ``pidfd_send_signal`` are available."""
    return (
        _is_linux_platform()
        and callable(getattr(os, "pidfd_open", None))
        and callable(getattr(signal, "pidfd_send_signal", None))
    )


def _open_verified_pidfd_with_status(
    pid: int,
    start_time_ticks: int,
    *,
    expected_boot_id: str,
    expected_pid_ns_inode: int | None = None,
    expected_host_id: str | None = None,
) -> tuple[int | None, Literal["ok", "absent_or_mismatch", "unsupported", "failed"]]:
    if not pidfd_supported():
        return None, "unsupported"
    pre = observe_exact_process(
        pid,
        start_time_ticks,
        expected_boot_id=expected_boot_id,
        expected_pid_ns_inode=expected_pid_ns_inode,
        expected_host_id=expected_host_id,
    )
    if pre.state == "unknown":
        return None, "failed"
    if pre.state != "alive":
        return None, "absent_or_mismatch"
    try:
        fd = os.pidfd_open(pid, 0)
    except ProcessLookupError:
        return None, "absent_or_mismatch"
    except OSError as exc:
        if exc.errno == errno.ESRCH:
            return None, "absent_or_mismatch"
        if exc.errno in _UNSUPPORTED_ERRNOS:
            return None, "unsupported"
        return None, "failed"
    except ValueError:
        return None, "failed"
    try:
        post = observe_process_identity(pid)
    except BaseException:
        os.close(fd)
        raise
    if post.state == "unknown":
        os.close(fd)
        return None, "failed"
    if (
        post.state != "present"
        or post.stat is None
        or post.stat.start_time_ticks != start_time_ticks
        or post.stat.state_char in _DEAD_STATE_CHARS
    ):
        os.close(fd)
        return None, "absent_or_mismatch"
    return fd, "ok"


def open_verified_pidfd(
    pid: int,
    start_time_ticks: int,
    *,
    expected_boot_id: str,
    expected_pid_ns_inode: int | None = None,
    expected_host_id: str | None = None,
) -> int | None:
    """Open a ``pidfd`` only after pre-open scope/double-sandwich and post-open identity checks."""
    fd, _ = _open_verified_pidfd_with_status(
        pid,
        start_time_ticks,
        expected_boot_id=expected_boot_id,
        expected_pid_ns_inode=expected_pid_ns_inode,
        expected_host_id=expected_host_id,
    )
    return fd


def _is_valid_signum(value: object, *, allow_zero: bool) -> bool:
    if isinstance(value, bool) or not isinstance(value, int):
        return False
    return value >= 0 if allow_zero else value >= 1


def signal_exact_process(
    pid: int,
    start_time_ticks: int,
    signum: int,
    *,
    expected_boot_id: str,
    expected_pid_ns_inode: int | None = None,
    expected_host_id: str | None = None,
) -> SignalOutcome:
    """Deliver ``signum`` through a TOCTOU-verified ``pidfd``, never a bare PID."""
    if not _is_valid_signum(signum, allow_zero=True):
        return "failed"
    fd, open_status = _open_verified_pidfd_with_status(
        pid,
        start_time_ticks,
        expected_boot_id=expected_boot_id,
        expected_pid_ns_inode=expected_pid_ns_inode,
        expected_host_id=expected_host_id,
    )
    if fd is None:
        return "failed" if open_status == "ok" else open_status
    try:
        signal.pidfd_send_signal(fd, int(signum))
    except ProcessLookupError:
        return "absent_or_mismatch"
    except OSError as exc:
        if exc.errno == errno.ESRCH:
            return "absent_or_mismatch"
        if exc.errno in _UNSUPPORTED_ERRNOS:
            return "unsupported"
        return "failed"
    finally:
        os.close(fd)
    return "delivered"


def signal_process_group(pgid: int, signum: int) -> SignalOutcome:
    """Deliver ``signum`` to process group ``pgid`` via ``os.killpg``."""
    if type(pgid) is not int or pgid < 1 or not _is_valid_signum(signum, allow_zero=True):
        return "failed"
    killpg = getattr(os, "killpg", None)
    if killpg is None:
        return "unsupported"
    try:
        killpg(pgid, int(signum))
    except ProcessLookupError:
        return "absent_or_mismatch"
    except OSError as exc:
        if exc.errno == errno.ESRCH:
            return "absent_or_mismatch"
        if exc.errno in _UNSUPPORTED_ERRNOS:
            return "unsupported"
        return "failed"
    return "delivered"


def arm_parent_death_signal(expected_parent_pid: int, signum: int) -> bool:
    """Arm ``PR_SET_PDEATHSIG`` with pre/post ``os.getppid()`` checks against parent-exit races."""
    if type(expected_parent_pid) is not int or expected_parent_pid < 1:
        raise ValueError(f"expected_parent_pid must be a positive int, got {expected_parent_pid!r}")
    if not _is_valid_signum(signum, allow_zero=False):
        raise ValueError(f"signum must be a positive int, got {signum!r}")
    if os.getppid() != expected_parent_pid:
        return False
    prctl = _load_prctl()
    ctypes.set_errno(0)
    if prctl(_PR_SET_PDEATHSIG, int(signum), 0, 0, 0) != 0:
        error_number = ctypes.get_errno()
        raise OsProbeError(f"prctl(PR_SET_PDEATHSIG) failed with errno {error_number}")
    return os.getppid() == expected_parent_pid


def set_child_subreaper() -> None:
    """Mark the current process as a Linux child subreaper via ``PR_SET_CHILD_SUBREAPER``."""
    prctl = _load_prctl()
    ctypes.set_errno(0)
    if prctl(_PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
        error_number = ctypes.get_errno()
        raise OsProbeError(f"prctl(PR_SET_CHILD_SUBREAPER) failed with errno {error_number}")


def probe_chrony(*, timeout_seconds: float = 5.0) -> ClockProbeResult:
    """Collect one raw clock error-interval sample from ``chronyc tracking -n``."""
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)):
        return ClockProbeResult(provider="chrony", sample=None, error="invalid_timeout")
    timeout = float(timeout_seconds)
    if not math.isfinite(timeout) or timeout <= 0.0:
        return ClockProbeResult(provider="chrony", sample=None, error="invalid_timeout")
    try:
        completed = subprocess.run(
            ["chronyc", "tracking", "-n"],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return ClockProbeResult(provider="chrony", sample=None, error=f"chrony_unavailable:{type(exc).__name__}")
    if completed.returncode != 0:
        return ClockProbeResult(provider="chrony", sample=None, error=f"chrony_exit:{completed.returncode}")
    stdout = completed.stdout
    offset_match = _OFFSET_PATTERN.search(stdout)
    root_delay_match = _ROOT_DELAY_PATTERN.search(stdout)
    dispersion_match = _DISPERSION_PATTERN.search(stdout)
    skew_match = _SKEW_PATTERN.search(stdout)
    leap_match = _LEAP_PATTERN.search(stdout)
    if not all((offset_match, root_delay_match, dispersion_match, skew_match, leap_match)):
        return ClockProbeResult(provider="chrony", sample=None, error="chrony_tracking_incomplete")
    assert offset_match and root_delay_match and dispersion_match and skew_match and leap_match
    leap_status = leap_match.group(1).strip()
    if leap_status != "Normal":
        return ClockProbeResult(provider="chrony", sample=None, error=f"chrony_leap_not_normal:{leap_status}")
    try:
        offset_s = float(offset_match.group(1))
        root_delay_s = float(root_delay_match.group(1))
        dispersion_s = float(dispersion_match.group(1))
        skew_ppm = float(skew_match.group(1))
    except ValueError:
        return ClockProbeResult(provider="chrony", sample=None, error="chrony_tracking_parse_failed")
    if not all(math.isfinite(v) for v in (offset_s, root_delay_s, dispersion_s, skew_ppm)):
        return ClockProbeResult(provider="chrony", sample=None, error="chrony_non_finite_metric")
    if dispersion_s < 0.0 or skew_ppm < 0.0:
        return ClockProbeResult(provider="chrony", sample=None, error="chrony_invalid_metric")
    try:
        boot_id = read_boot_id(proc_root=_PROC_ROOT)
    except OsProbeError as exc:
        return ClockProbeResult(provider="chrony", sample=None, error=f"boot_id_failed:{exc}")
    observed = abs(offset_s) + abs(root_delay_s) / 2.0 + dispersion_s
    return ClockProbeResult(
        provider="chrony",
        sample=RawClockSample(
            sample_id=uuid.uuid4().hex,
            provider="chrony",
            observed_utc_ns=time.time_ns(),
            observed_monotonic_ns=time.monotonic_ns(),
            boot_id=boot_id,
            lower_error_seconds=-observed,
            upper_error_seconds=observed,
            max_drift_rate=skew_ppm / 1_000_000.0,
        ),
    )


def probe_adjtimex() -> ClockProbeResult:
    """Collect one raw clock error-interval sample via Linux ``adjtimex(2)``."""
    if not _is_linux_platform():
        return ClockProbeResult(provider="linux_adjtimex", sample=None, error="linux_adjtimex_unsupported_platform")
    value = _Timex()
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        adjtimex = libc.adjtimex
        adjtimex.argtypes = [ctypes.POINTER(_Timex)]
        adjtimex.restype = ctypes.c_int
        ctypes.set_errno(0)
        state = adjtimex(ctypes.byref(value))
    except (AttributeError, OSError) as exc:
        return ClockProbeResult(
            provider="linux_adjtimex",
            sample=None,
            error=f"linux_adjtimex_unavailable:{type(exc).__name__}",
        )
    if state < 0:
        return ClockProbeResult(
            provider="linux_adjtimex",
            sample=None,
            error=f"linux_adjtimex_errno:{ctypes.get_errno()}",
        )
    if state == _TIME_ERROR or (value.status & (_STA_UNSYNC | _STA_CLOCKERR)):
        return ClockProbeResult(provider="linux_adjtimex", sample=None, error="linux_adjtimex_unsynchronized")
    if min(value.maxerror, value.esterror, value.precision, value.tolerance) < 0:
        return ClockProbeResult(provider="linux_adjtimex", sample=None, error="linux_adjtimex_invalid_metrics")
    try:
        boot_id = read_boot_id(proc_root=_PROC_ROOT)
    except OsProbeError as exc:
        return ClockProbeResult(provider="linux_adjtimex", sample=None, error=f"boot_id_failed:{exc}")
    observed = max(value.maxerror / 1_000_000.0, (value.esterror + value.precision) / 1_000_000.0)
    drift_rate = value.tolerance / (65_536 * 1_000_000.0)
    return ClockProbeResult(
        provider="linux_adjtimex",
        sample=RawClockSample(
            sample_id=uuid.uuid4().hex,
            provider="linux_adjtimex",
            observed_utc_ns=time.time_ns(),
            observed_monotonic_ns=time.monotonic_ns(),
            boot_id=boot_id,
            lower_error_seconds=-observed,
            upper_error_seconds=observed,
            max_drift_rate=drift_rate,
        ),
    )


def probe_clock_providers(
    providers: Sequence[ClockProviderName] = ("chrony", "linux_adjtimex"),
    *,
    chrony_timeout_seconds: float = 5.0,
) -> tuple[ClockProbeResult, ...]:
    """Probe the requested clock providers in order and return raw outcomes."""
    if isinstance(providers, (str, bytes)):
        raise TypeError("providers must be a sequence of provider names, not a string/bytes")
    results: list[ClockProbeResult] = []
    for provider in providers:
        if provider == "chrony":
            results.append(probe_chrony(timeout_seconds=chrony_timeout_seconds))
        elif provider == "linux_adjtimex":
            results.append(probe_adjtimex())
        else:
            raise ValueError(f"unsupported clock provider: {provider!r}")
    return tuple(results)


def _unescape_mountinfo_bytes(raw: bytes) -> bytes:
    def _replace(match: re.Match[bytes]) -> bytes:
        code = int(match.group(1), 8)
        return bytes((code,)) if code <= 255 else match.group(0)

    return _OCTAL_ESCAPE_BYTES_RE.sub(_replace, raw)


def _mount_path_parts_bytes(mount_point: bytes) -> tuple[bytes, tuple[bytes, ...]] | None:
    if not mount_point.startswith(b"/") or b"\x00" in mount_point:
        return None
    collapsed = b"/" + mount_point.lstrip(b"/") if mount_point.startswith(b"//") else mount_point
    normalized = posixpath.normpath(collapsed)
    if normalized.startswith(b"//"):
        normalized = b"/" + normalized.lstrip(b"/")
    if normalized == b"/":
        return b"/", ()
    return normalized, tuple(part for part in normalized.split(b"/") if part)


def _parse_mountinfo_bytes(mountinfo_bytes: bytes) -> list[tuple[bytes, tuple[bytes, ...], bytes]]:
    entries: list[tuple[bytes, tuple[bytes, ...], bytes]] = []
    for raw_line in mountinfo_bytes.split(b"\n"):
        if not raw_line or b" - " not in raw_line:
            continue
        left, right = raw_line.split(b" - ", 1)
        left_fields = [field for field in left.split(b" ") if field]
        if len(left_fields) < 5:
            continue
        right_fields = [field for field in right.split(b" ") if field]
        if not right_fields:
            continue
        mount_point = _unescape_mountinfo_bytes(left_fields[4])
        parsed = _mount_path_parts_bytes(mount_point)
        if parsed is None:
            continue
        norm_mount, mount_parts = parsed
        entries.append((norm_mount, mount_parts, right_fields[0]))
    return entries


def _fstype_locality(fstype: str) -> tuple[FilesystemLocality, bool]:
    is_overlay = fstype == "overlay"
    if fstype in _LOCAL_PERSISTENT_FS_TYPES:
        return "local_persistent", is_overlay
    if fstype in _LOCAL_VOLATILE_FS_TYPES:
        return "local_volatile", False
    if fstype in _REMOTE_FS_TYPES or fstype.startswith("fuse."):
        return "remote_or_unknown", False
    return "remote_or_unknown", False


def classify_filesystem_mount(
    path: str | os.PathLike[str],
    *,
    mountinfo_text: str | None = None,
) -> MountClassification:
    """Classify ``path`` into ``local_persistent``, ``local_volatile``, or ``remote_or_unknown``."""
    if LockHierarchy().is_domain_held("local"):
        raise LockOrderViolationError("mount_resolution_under_local_lock")
    target_path = Path(path)
    check_io_boundary(target_path)
    if mountinfo_text is None:
        check_io_boundary(_MOUNTINFO_PATH)
        try:
            mountinfo_bytes = _MOUNTINFO_PATH.read_bytes()
        except OSError:
            return MountClassification(
                fstype="unknown",
                mount_point="",
                locality="remote_or_unknown",
                is_overlay=False,
            )
    else:
        mountinfo_bytes = os.fsencode(mountinfo_text)
    try:
        resolved = os.path.realpath(os.fsencode(os.fspath(target_path)))
    except (OSError, ValueError):
        return MountClassification(
            fstype="unknown",
            mount_point="",
            locality="remote_or_unknown",
            is_overlay=False,
        )
    parsed_target = _mount_path_parts_bytes(resolved)
    if parsed_target is None:
        return MountClassification(
            fstype="unknown",
            mount_point="",
            locality="remote_or_unknown",
            is_overlay=False,
        )
    _, target_parts = parsed_target

    best_len = -1
    best_mount_point = b""
    best_fstype = b""
    for norm_mount, mount_parts, fstype_bytes in _parse_mountinfo_bytes(mountinfo_bytes):
        mount_len = len(mount_parts)
        if mount_len <= len(target_parts) and target_parts[:mount_len] == mount_parts:
            if mount_len >= best_len:
                best_len = mount_len
                best_mount_point = norm_mount
                best_fstype = fstype_bytes
    if best_len < 0:
        return MountClassification(
            fstype="unknown",
            mount_point="",
            locality="remote_or_unknown",
            is_overlay=False,
        )
    fstype = os.fsdecode(best_fstype)
    locality, is_overlay = _fstype_locality(fstype)
    return MountClassification(
        fstype=fstype,
        mount_point=os.fsdecode(best_mount_point),
        locality=locality,
        is_overlay=is_overlay,
    )


def require_persistent_local_fs(
    path: str | os.PathLike[str],
    *,
    mountinfo_text: str | None = None,
) -> MountClassification:
    """Require ``path`` to reside on a ``local_persistent`` filesystem."""
    classification = classify_filesystem_mount(path, mountinfo_text=mountinfo_text)
    if classification.locality != "local_persistent":
        raise StorageConfigurationError(
            f"path {os.fspath(path)!r} requires a local_persistent filesystem, "
            f"got {classification.locality} (fstype={classification.fstype!r}, "
            f"mount_point={classification.mount_point!r})"
        )
    return classification


__all__ = (
    "ClockProbeResult",
    "ExactProcessState",
    "ExactProcessStatus",
    "FilesystemLocality",
    "MountClassification",
    "ProcessIdentityResult",
    "ProcessPresence",
    "ProcessScope",
    "ProcessStatSnapshot",
    "RawClockSample",
    "SignalOutcome",
    "arm_parent_death_signal",
    "classify_filesystem_mount",
    "current_process_scope",
    "observe_exact_process",
    "observe_exact_process_group",
    "observe_process_group_presence",
    "observe_process_identity",
    "open_verified_pidfd",
    "pidfd_supported",
    "probe_adjtimex",
    "probe_chrony",
    "probe_clock_providers",
    "read_boot_id",
    "read_host_machine_id",
    "read_pid_namespace_inode",
    "require_linux_proc",
    "require_persistent_local_fs",
    "set_child_subreaper",
    "signal_exact_process",
    "signal_process_group",
)
