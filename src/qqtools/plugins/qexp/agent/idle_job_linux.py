"""Linux identity and pidfd operations shared by Idle Job process roles."""

from __future__ import annotations

import ctypes
import os
import signal
import sys
import uuid
from collections.abc import Callable
from pathlib import Path

from ..infrastructure.process import read_process_identity

IDLE_JOB_HELPER_MODULE = "qqtools.plugins.qexp.agent.idle_job_process"
IDLE_JOB_POLL_SECONDS = 0.05
MAX_IDLE_JOB_LOG_BYTES = 1_048_576
MAX_IDLE_JOB_LOG_CHUNK_BYTES = 65_536
PROC_ROOT = Path("/proc")

_PR_SET_PDEATHSIG = 1
_PR_SET_CHILD_SUBREAPER = 36
_BOOT_ID_PATH = PROC_ROOT / "sys/kernel/random/boot_id"


def require_linux() -> None:
    if not sys.platform.startswith("linux") or not PROC_ROOT.is_dir():
        raise RuntimeError("idle job supervision requires Linux and /proc")


def current_boot_id(*, read_bytes_fn: Callable[[Path, int], bytes] | None = None) -> str:
    """Return the current Linux boot identity as a canonical UUID string."""
    require_linux()
    try:
        if read_bytes_fn is not None:
            raw = read_bytes_fn(_BOOT_ID_PATH, 256)
        else:
            with _BOOT_ID_PATH.open("rb") as handle:
                raw = handle.read(257)
        if len(raw) > 256:
            raise RuntimeError("Linux boot identity exceeds size limit")
        value = raw.decode("ascii").strip()
    except ValueError as exc:
        raise RuntimeError("Linux boot identity exceeds size limit") from exc
    except (OSError, UnicodeError) as exc:
        raise RuntimeError("could not read the Linux boot identity") from exc
    try:
        parsed = uuid.UUID(value)
    except (AttributeError, ValueError) as exc:
        raise RuntimeError("Linux boot identity is not a UUID") from exc
    canonical = str(parsed)
    if value != canonical:
        raise RuntimeError("Linux boot identity is not canonical")
    return canonical


def identity_matches(pid: int, start_ticks: int, boot_id: str) -> bool:
    try:
        if current_boot_id() != boot_id:
            return False
    except RuntimeError:
        return False
    observed = read_process_identity(pid)
    return observed.state == "present" and observed.start_time_ticks == start_ticks


def pidfd_available() -> bool:
    return callable(getattr(os, "pidfd_open", None)) and callable(getattr(signal, "pidfd_send_signal", None))


def signal_exact_process(pid: int, start_ticks: int, boot_id: str, signum: int) -> bool:
    """Signal one exact process identity through a pidfd, never a bare PID."""
    if not pidfd_available() or not identity_matches(pid, start_ticks, boot_id):
        return False
    descriptor: int | None = None
    try:
        descriptor = os.pidfd_open(pid, 0)
        if not identity_matches(pid, start_ticks, boot_id):
            return False
        signal.pidfd_send_signal(descriptor, signum)
        return True
    except (OSError, ProcessLookupError, PermissionError, ValueError):
        return False
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _supports_prctl() -> bool:
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        return callable(getattr(libc, "prctl"))
    except (AttributeError, OSError):
        return False


def set_parent_death_signal(signum: int) -> None:
    if not _supports_prctl():
        raise RuntimeError("Linux prctl is unavailable")
    libc = ctypes.CDLL(None, use_errno=True)
    prctl = libc.prctl
    if prctl(_PR_SET_PDEATHSIG, signum, 0, 0, 0) != 0:
        error_number = ctypes.get_errno()
        raise OSError(error_number, "prctl(PR_SET_PDEATHSIG) failed")


def set_child_subreaper() -> None:
    if not _supports_prctl():
        raise RuntimeError("Linux prctl is unavailable")
    libc = ctypes.CDLL(None, use_errno=True)
    prctl = libc.prctl
    if prctl(_PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
        error_number = ctypes.get_errno()
        raise OSError(error_number, "prctl(PR_SET_CHILD_SUBREAPER) failed")
