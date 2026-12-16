"""Spawn Idle Job helpers and read evidence about the exact owned instance."""

from __future__ import annotations

import errno
import fcntl
import os
import socket
import stat
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..infrastructure.process import (
    ProcessObservationState,
    ProcessPresence,
    read_process_identity,
    read_process_presence,
)
from ..runtime.store import atomic_replace
from .idle_job_linux import (
    IDLE_JOB_HELPER_MODULE,
    MAX_IDLE_JOB_LOG_BYTES,
    current_boot_id,
    identity_matches,
    pidfd_available,
    require_linux,
)
from .idle_job_records import (
    IDLE_JOB_PREPARED_INTENT_VERSION,
    IDLE_JOB_PROTOCOL_VERSION,
    INSTANCE_IDENTITY_FIELDS,
    MAX_IDLE_JOB_RECORD_BYTES,
    MAX_IDLE_JOB_STOP_REASON_BYTES,
    bounded_text,
    intent_matches_owner,
    nonnegative_int,
    positive_int,
    read_exit_record,
    read_intent,
    read_process_record,
    read_stop_reason,
    read_supervisor_record,
    timeout,
    validate_command,
    validate_gpu_ids,
    validate_intent_permit,
    validate_working_directory,
)

__all__ = [
    "IDLE_JOB_PROTOCOL_VERSION",
    "IDLE_JOB_PREPARED_INTENT_VERSION",
    "MAX_IDLE_JOB_LOG_BYTES",
    "MAX_IDLE_JOB_RECORD_BYTES",
    "MAX_IDLE_JOB_STOP_REASON_BYTES",
    "current_boot_id",
    "idle_job_processes_exited",
    "observe_idle_job_process",
    "read_idle_job_process",
    "request_idle_job_stop",
    "spawn_idle_job",
]


class _InstanceAlreadyUsed(RuntimeError):
    """A prior helper may own the directory independently of this attempt."""


class IdleJobSpawnFailed(OSError):
    """The caller can prove this attempt left no helper behind."""


class IdleJobSpawnRevoked(IdleJobSpawnFailed):
    """Training requested a stop before process creation."""


def _observe_exact_process(pid: int, start_ticks: int, *, previous_boot: bool) -> ProcessPresence:
    if previous_boot:
        return ProcessPresence("absent")
    observed = read_process_identity(pid)
    if observed.state == "present" and observed.start_time_ticks != start_ticks:
        return ProcessPresence("absent")
    return ProcessPresence(observed.state, observed.reason)


def spawn_idle_job(
    instance_dir: Path,
    *,
    runtime_id: str,
    instance_id: str,
    command: tuple[str, ...],
    working_directory: Path,
    gpu_ids: tuple[int, ...],
    stop_timeout_seconds: float,
    parent_pid: int,
    parent_start_ticks: int,
    permit_socket: socket.socket | None = None,
) -> subprocess.Popen[bytes]:
    """Start a supervisor after validating the caller's persisted intent.

    The caller must have atomically written ``intent.json`` before calling this
    function. This function never creates or updates that intent. Version 2
    requires the supervisor's permit endpoint, which the caller still owns.
    """
    # Only this preflight is known to run entirely before process creation.
    try:
        require_linux()
        if not isinstance(instance_dir, Path) or not instance_dir.is_dir():
            raise ValueError("instance_dir must be an existing directory")
        expected_boot_id = current_boot_id()
        intent = read_intent(instance_dir)
        validate_intent_permit(intent, permit_socket)
        expected = {
            "runtime_id": bounded_text(runtime_id, "runtime_id", max_bytes=1_024),
            "instance_id": bounded_text(instance_id, "instance_id", max_bytes=1_024),
            "command": validate_command(command),
            "working_directory": validate_working_directory(working_directory),
            "gpu_ids": validate_gpu_ids(gpu_ids),
            "stop_timeout_seconds": timeout(stop_timeout_seconds),
            "parent_pid": positive_int(parent_pid, "parent_pid"),
            "parent_start_ticks": nonnegative_int(parent_start_ticks, "parent_start_ticks"),
            "boot_id": expected_boot_id,
        }
        for field, value in expected.items():
            if intent[field] != value:
                raise ValueError(f"intent {field} does not match spawn arguments")
        for path_name in (
            "instance.lock",
            "supervisor.json",
            "process.json",
            "exit.json",
            "command.log",
            "command.log.1",
        ):
            if (instance_dir / path_name).exists():
                raise _InstanceAlreadyUsed("idle job instance directory has already been used")
        if (instance_dir / "stop.json").exists():
            if read_stop_reason(instance_dir) == "training_demand":
                raise IdleJobSpawnRevoked("training revoked Idle Job preparation")
            raise RuntimeError("idle job instance directory has already been used")
        if not pidfd_available():
            raise RuntimeError("idle job supervision requires pidfd_open and pidfd_send_signal")
        if not identity_matches(parent_pid, parent_start_ticks, expected_boot_id):
            raise RuntimeError("idle job launch parent identity is not live")
        command_line = [
            sys.executable,
            "-m",
            IDLE_JOB_HELPER_MODULE,
            "--supervisor",
            "--instance-dir",
            str(instance_dir),
        ]
        descriptors: tuple[int, ...] = ()
        if permit_socket is not None:
            descriptor = permit_socket.fileno()
            descriptors = (descriptor,)
            command_line.extend(["--permit-fd", str(descriptor)])
    except (IdleJobSpawnRevoked, _InstanceAlreadyUsed):
        raise
    except (OSError, RuntimeError, TypeError, ValueError, KeyError) as exc:
        raise IdleJobSpawnFailed(str(exc)) from exc

    try:
        return subprocess.Popen(
            command_line,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            pass_fds=descriptors,
        )
    except OSError as exc:
        # Popen has cleaned up any child before raising a launch error.
        failure = IdleJobSpawnFailed(*exc.args)
        failure.filename = exc.filename
        failure.filename2 = exc.filename2
        raise failure from exc


def request_idle_job_stop(instance_dir: Path, reason: str) -> None:
    """Publish a bounded stop request without trusting or signalling a PID."""
    require_linux()
    if not isinstance(instance_dir, Path) or not instance_dir.is_dir():
        raise ValueError("instance_dir must be an existing directory")
    bounded_text(reason, "reason", max_bytes=MAX_IDLE_JOB_STOP_REASON_BYTES)
    atomic_replace(instance_dir / "stop.json", {"reason": reason})


def read_idle_job_process(instance_dir: Path) -> dict[str, Any] | None:
    """Read the bounded guardian registration, returning its inner record."""
    require_linux()
    if not isinstance(instance_dir, Path):
        raise ValueError("instance_dir must be a Path")
    return read_process_record(instance_dir)


@dataclass(frozen=True, slots=True)
class IdleJobProcessObservation:
    """Read-only evidence for one exact Idle Job instance."""

    presence: ProcessObservationState
    registration: dict[str, Any] | None = None
    command_started: bool = False
    reason: str | None = None
    exit_record: dict[str, Any] | None = None

    @property
    def sealed_unstarted(self) -> bool:
        return _is_unstarted_seal(self.exit_record)


def _is_unstarted_seal(terminal: dict[str, Any] | None) -> bool:
    return terminal is not None and terminal["reason"] == "launch_failed" and terminal["returncode"] is None


def _instance_lock_presence(instance_dir: Path) -> ProcessObservationState:
    try:
        descriptor = os.open(instance_dir / "instance.lock", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return "absent"
    except OSError:
        return "unknown"
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            return "unknown"
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return "absent"
    except OSError as exc:
        return "present" if exc.errno in {errno.EACCES, errno.EAGAIN} else "unknown"
    finally:
        os.close(descriptor)


def _read_matching_exit_record(instance_dir: Path, intent: dict[str, Any]) -> dict[str, Any] | None:
    terminal = read_exit_record(instance_dir)
    if terminal is not None and any(terminal[key] != intent[key] for key in INSTANCE_IDENTITY_FIELDS):
        raise ValueError("Idle Job exit record belongs to another instance")
    return terminal


def _observe_registered_group(
    instance_dir: Path, intent: dict[str, Any], registration: dict[str, Any], *, previous_boot: bool
) -> IdleJobProcessObservation:
    if any(registration[key] != intent[key] for key in INSTANCE_IDENTITY_FIELDS):
        return IdleJobProcessObservation("unknown", reason="foreign_process")
    started = intent["version"] == IDLE_JOB_PROTOCOL_VERSION or registration.get("command_started") is True
    group = (
        ProcessPresence("absent")
        if previous_boot
        else read_process_presence(registration["process_group_id"], is_group=True)
    )
    if group.state != "absent":
        return IdleJobProcessObservation(group.state, registration, started, group.reason)
    try:
        terminal = _read_matching_exit_record(instance_dir, intent)
    except OSError:
        return IdleJobProcessObservation("unknown", registration, started, "unreadable_exit")
    except (RuntimeError, ValueError, RecursionError):
        return IdleJobProcessObservation("unknown", registration, started, "invalid_exit")
    return IdleJobProcessObservation("absent", registration, started, exit_record=terminal)


def _read_optional_supervisor(instance_dir: Path) -> dict[str, Any] | None:
    try:
        return read_supervisor_record(instance_dir)
    except FileNotFoundError:
        return None


def observe_idle_job_process(instance_dir: Path, *, owner: dict[str, Any] | None = None) -> IdleJobProcessObservation:
    """Prove presence or absence without changing durable evidence.

    The owner, when supplied, must match the validated intent. A reused guardian
    PID cannot prove group exit while descendants may still occupy its group.
    """
    record = "instance"
    try:
        if not isinstance(instance_dir, Path) or not stat.S_ISDIR(instance_dir.lstat().st_mode):
            return IdleJobProcessObservation("unknown", reason="foreign_instance")
        record = "intent"
        intent = read_intent(instance_dir)
        if owner is not None and not intent_matches_owner(intent, owner):
            return IdleJobProcessObservation("unknown", reason="foreign_intent")
        record = "boot"
        boot_id = current_boot_id()
        previous_boot = boot_id != intent["boot_id"]
        record = "process"
        registration = read_process_record(instance_dir)
        if registration is not None:
            return _observe_registered_group(instance_dir, intent, registration, previous_boot=previous_boot)

        record = "supervisor"
        supervisor = _read_optional_supervisor(instance_dir)
        terminal = None
        if supervisor is None:
            record = "exit"
            terminal = _read_matching_exit_record(instance_dir, intent)
            if not _is_unstarted_seal(terminal):
                record = "parent"
                parent = _observe_exact_process(
                    intent["parent_pid"], intent["parent_start_ticks"], previous_boot=previous_boot
                )
                if parent.state != "absent":
                    return IdleJobProcessObservation("unknown", reason=parent.reason or "parent_present")
            lock = _instance_lock_presence(instance_dir)
            if lock != "absent":
                return IdleJobProcessObservation(
                    "unknown", reason="lock_held" if lock == "present" else "unreadable_lock"
                )
            # A helper could have registered while we checked the parent or
            # the lock. Start with its registration before checking the group.
            record = "supervisor"
            supervisor = _read_optional_supervisor(instance_dir)

        if supervisor is not None:
            if any(supervisor[key] != intent[key] for key in INSTANCE_IDENTITY_FIELDS):
                return IdleJobProcessObservation("unknown", reason="foreign_supervisor")
            supervisor_presence = _observe_exact_process(
                supervisor["pid"], supervisor["start_time_ticks"], previous_boot=previous_boot
            )
            if supervisor_presence.state != "absent":
                return IdleJobProcessObservation(supervisor_presence.state, reason=supervisor_presence.reason)

        # The guardian must register before it can accept GO. Reread after
        # proving the spawning process has exited to catch late registration.
        record = "process"
        registration = read_process_record(instance_dir)
        if registration is not None:
            return _observe_registered_group(instance_dir, intent, registration, previous_boot=previous_boot)
        if supervisor is not None:
            lock = _instance_lock_presence(instance_dir)
            if lock != "absent":
                return IdleJobProcessObservation(
                    "unknown", reason="lock_held" if lock == "present" else "unreadable_lock"
                )

        record = "exit"
        if terminal is None:
            terminal = _read_matching_exit_record(instance_dir, intent)
        return IdleJobProcessObservation("absent", exit_record=terminal)
    except FileNotFoundError:
        return IdleJobProcessObservation("unknown", reason=f"missing_{record}")
    except OSError:
        return IdleJobProcessObservation("unknown", reason=f"unreadable_{record}")
    except (RuntimeError, TypeError, ValueError, KeyError, OverflowError, RecursionError):
        return IdleJobProcessObservation("unknown", reason=f"invalid_{record}")


def idle_job_processes_exited(instance_dir: Path) -> bool:
    """Return true only after the exact instance is positively absent."""
    return observe_idle_job_process(instance_dir).presence == "absent"


def main(argv: list[str] | None = None) -> int:
    """Run the private supervisor or guardian entry point."""
    import argparse

    parser = argparse.ArgumentParser(prog="qexp-idle-job")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--supervisor", action="store_true")
    mode.add_argument("--guardian", action="store_true")
    parser.add_argument("--instance-dir", type=Path, required=True)
    parser.add_argument("--permit-fd", type=int)
    arguments = parser.parse_args(argv)
    try:
        if arguments.guardian:
            if arguments.permit_fd is not None:
                return 2
            from .idle_job_guardian import run_guardian

            return run_guardian(arguments.instance_dir)
        from .idle_job_supervisor import run_supervisor

        if arguments.permit_fd is None:
            return run_supervisor(arguments.instance_dir)
        if arguments.permit_fd < 3:
            return 2
        with socket.socket(fileno=arguments.permit_fd) as permit_socket:
            permit_socket.set_inheritable(False)
            return run_supervisor(arguments.instance_dir, permit_socket)
    except (OSError, RuntimeError, TypeError, ValueError, KeyError):
        return 2


if __name__ == "__main__":  # pragma: no cover - exercised through subprocess entry points.
    raise SystemExit(main())
