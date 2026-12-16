"""Supervise one prepared Idle Job through registration, GO and exit."""

from __future__ import annotations

import errno
import fcntl
import os
import selectors
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from ..infrastructure.process import ProcessIdentityRead, read_process_identity, read_process_presence
from ..runtime.resources.idle_job import (
    idle_job_guard,
    idle_job_instance_path,
    read_idle_job_demand,
    read_idle_job_ownership,
    write_idle_job_ownership,
)
from ..runtime.store import atomic_replace
from .idle_job_linux import (
    IDLE_JOB_HELPER_MODULE,
    IDLE_JOB_POLL_SECONDS,
    MAX_IDLE_JOB_LOG_BYTES,
    MAX_IDLE_JOB_LOG_CHUNK_BYTES,
    current_boot_id,
    identity_matches,
    pidfd_available,
    require_linux,
    set_parent_death_signal,
    signal_exact_process,
)
from .idle_job_records import (
    IDLE_JOB_PROTOCOL_VERSION,
    INSTANCE_IDENTITY_FIELDS,
    PREPARED_OWNER_IDENTITY_FIELDS,
    helper_utc_now,
    read_intent,
    read_process_record,
    read_stop_reason,
    validate_intent_permit,
    validate_supervisor_record,
)
from .idle_launch_permit import poll_idle_launch_permit, send_idle_launch_ready

IDLE_JOB_REGISTRATION_TIMEOUT_SECONDS = 10.0
_IDLE_JOB_PERMIT_GUARD_RETRY_SECONDS = 0.001


class _InstanceLock:
    """A nonblocking lock acquisition that can observe parent death while waiting."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.handle = None

    def acquire(self, should_continue: Any) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a+")
        while should_continue():
            try:
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                if exc.errno not in {errno.EACCES, errno.EAGAIN}:
                    raise
                time.sleep(IDLE_JOB_POLL_SECONDS)
                continue
            return True
        self.close()
        return False

    def close(self) -> None:
        if self.handle is None:
            return
        try:
            fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
        finally:
            self.handle.close()
            self.handle = None


class _BoundedCommandLog:
    def __init__(self, instance_dir: Path) -> None:
        self.path = instance_dir / "command.log"
        self.previous_path = instance_dir / "command.log.1"
        self.handle = self.path.open("ab")
        self.size = self.path.stat().st_size
        if self.size > MAX_IDLE_JOB_LOG_BYTES:
            self._rotate()

    def _rotate(self) -> None:
        self.handle.close()
        if self.previous_path.exists():
            self.previous_path.unlink()
        if self.path.exists():
            os.replace(self.path, self.previous_path)
        self.handle = self.path.open("ab")
        self.size = 0

    def write(self, value: bytes) -> None:
        offset = 0
        while offset < len(value):
            if self.size >= MAX_IDLE_JOB_LOG_BYTES:
                self._rotate()
            available = MAX_IDLE_JOB_LOG_BYTES - self.size
            chunk_size = min(available, MAX_IDLE_JOB_LOG_CHUNK_BYTES, len(value) - offset)
            chunk = value[offset : offset + chunk_size]
            self.handle.write(chunk)
            self.handle.flush()
            self.size += len(chunk)
            offset += len(chunk)

    def close(self) -> None:
        self.handle.close()


class _SupervisorOutput:
    def __init__(self, stream: Any, log: _BoundedCommandLog) -> None:
        self.stream = stream
        self.log = log
        self.selector = selectors.DefaultSelector()
        self.closed = False
        descriptor = stream.fileno()
        os.set_blocking(descriptor, False)
        self.selector.register(descriptor, selectors.EVENT_READ)

    def drain(self, timeout: float = 0.0) -> None:
        if self.closed:
            if timeout:
                time.sleep(timeout)
            return
        for key, _mask in self.selector.select(timeout):
            try:
                value = os.read(key.fd, MAX_IDLE_JOB_LOG_CHUNK_BYTES)
            except BlockingIOError:
                continue
            except OSError:
                value = b""
            if value:
                self.log.write(value)
            else:
                self.selector.unregister(key.fd)
                self.closed = True
                try:
                    self.stream.close()
                except OSError:
                    pass

    def close(self) -> None:
        # Teardown must not wait for a live writer or retry a failing log sink.
        self.selector.close()
        self.closed = True
        try:
            self.stream.close()
        except OSError:
            pass


_supervisor_stop_requested: bool | None = None


def _supervisor_stop_handler(_signum: int, _frame: Any) -> None:
    global _supervisor_stop_requested
    if _supervisor_stop_requested is not None:
        _supervisor_stop_requested = True


def _supervisor_stop_reason(instance_dir: Path, intent: dict[str, Any], boot_id: str) -> str | None:
    reason = read_stop_reason(instance_dir)
    if reason is not None:
        return reason
    if _supervisor_stop_requested:
        return "supervisor_signal"
    if not identity_matches(intent["parent_pid"], intent["parent_start_ticks"], boot_id):
        return "parent_exit"
    return None


def _validate_registration(process: dict[str, Any], intent: dict[str, Any], supervisor: dict[str, Any]) -> bool:
    return bool(
        all(process[key] == intent[key] == supervisor[key] for key in INSTANCE_IDENTITY_FIELDS)
        and process["supervisor_pid"] == supervisor["pid"]
        and process["supervisor_start_ticks"] == supervisor["start_time_ticks"]
        and process["process_group_id"] == process["pid"]
    )


def _acquire_instance_lock(lock: _InstanceLock, intent: dict[str, Any], boot_id: str) -> bool:
    return lock.acquire(lambda: identity_matches(intent["parent_pid"], intent["parent_start_ticks"], boot_id))


def _send_guardian_go(guardian: subprocess.Popen[bytes], *, deadline: float | None = None) -> str | None:
    if guardian.stdin is None:
        return "guardian_start_failed"
    try:
        descriptor = guardian.stdin.fileno()
        os.set_blocking(descriptor, False)
        if deadline is not None and time.monotonic() >= deadline:
            return "launch_permit_expired"
        if os.write(descriptor, b"G") == 1:
            return None
    except (OSError, ValueError):
        pass
    return "guardian_start_failed"


def _commit_guardian_go(
    root: Path,
    instance_dir: Path,
    intent: dict[str, Any],
    boot_id: str,
    guardian: subprocess.Popen[bytes],
    deadline: float,
    demand_revision: int,
) -> str | None:
    owner = read_idle_job_ownership(root)
    if (
        owner is None
        or owner["version"] != 2
        or owner["phase"] != "prepared"
        or any(owner[key] != intent[key] for key in PREPARED_OWNER_IDENTITY_FIELDS)
        or tuple(owner["gpu_ids"]) != intent["gpu_ids"]
    ):
        return "launch_permit_owner_changed"
    stop_reason = _supervisor_stop_reason(instance_dir, intent, boot_id)
    if stop_reason is not None:
        return stop_reason
    if read_idle_job_demand(root) != demand_revision:
        return "launch_permit_demand_changed"
    if time.monotonic() >= deadline:
        return "launch_permit_expired"
    write_idle_job_ownership(root, {**owner, "phase": "launching"})
    # The durable write can outlast the permit or overlap a parent exit.
    stop_reason = _supervisor_stop_reason(instance_dir, intent, boot_id)
    if stop_reason is not None:
        return stop_reason
    return _send_guardian_go(guardian, deadline=deadline)


def _await_launch_permit(
    instance_dir: Path,
    intent: dict[str, Any],
    boot_id: str,
    guardian: subprocess.Popen[bytes],
    endpoint: socket.socket,
) -> str | None:
    try:
        root = instance_dir.parent.parent.parent.resolve()
        if instance_dir.resolve() != idle_job_instance_path(root, intent["instance_id"]):
            return "launch_permit_owner_changed"
        if os.getppid() != intent["parent_pid"]:
            return "parent_exit"
        send_idle_launch_ready(endpoint)
        with selectors.DefaultSelector() as selector:
            selector.register(endpoint, selectors.EVENT_READ)
            while guardian.poll() is None:
                stop_reason = _supervisor_stop_reason(instance_dir, intent, boot_id)
                if stop_reason is not None:
                    return stop_reason
                if not selector.select(IDLE_JOB_POLL_SECONDS):
                    continue
                permit = poll_idle_launch_permit(endpoint, intent["instance_id"])
                if permit is not None:
                    break
            else:
                return "guardian_start_failed"
        deadline, demand_revision = permit
        # The controller may still be releasing the local fence after queueing the permit.
        while (remaining := deadline - time.monotonic()) > 0:
            stop_reason = _supervisor_stop_reason(instance_dir, intent, boot_id)
            if stop_reason is not None:
                return stop_reason
            with idle_job_guard(root, blocking=False) as has_lock:
                if has_lock:
                    return _commit_guardian_go(root, instance_dir, intent, boot_id, guardian, deadline, demand_revision)
            time.sleep(min(remaining, _IDLE_JOB_PERMIT_GUARD_RETRY_SECONDS))
        return "launch_permit_expired"
    except (OSError, RuntimeError, TypeError, ValueError, KeyError):
        return "launch_permit_rejected"
    finally:
        endpoint.close()


def run_supervisor(instance_dir: Path, permit_socket: socket.socket | None = None) -> int:
    global _supervisor_stop_requested
    require_linux()
    intent = read_intent(instance_dir)
    validate_intent_permit(intent, permit_socket)
    boot_id = current_boot_id()
    if intent["boot_id"] != boot_id:
        raise RuntimeError("idle job intent belongs to another boot")
    if not pidfd_available():
        raise RuntimeError("idle job supervision requires pidfd_open and pidfd_send_signal")
    try:
        _supervisor_stop_requested = False
        signal.signal(signal.SIGTERM, _supervisor_stop_handler)
        signal.signal(signal.SIGINT, _supervisor_stop_handler)
        lock = _InstanceLock(instance_dir / "instance.lock")
        guardian: subprocess.Popen[bytes] | None = None
        output: _SupervisorOutput | None = None
        process_record: dict[str, Any] | None = None
        try:
            if not _acquire_instance_lock(lock, intent, boot_id):
                return 2
            exit_path = instance_dir / "exit.json"
            if exit_path.exists():
                return 2
            if not identity_matches(intent["parent_pid"], intent["parent_start_ticks"], boot_id):
                return 2
            set_parent_death_signal(signal.SIGTERM)
            if not identity_matches(intent["parent_pid"], intent["parent_start_ticks"], boot_id):
                return 2
            supervisor_identity = read_process_identity(os.getpid())
            if supervisor_identity.state != "present" or supervisor_identity.start_time_ticks is None:
                raise RuntimeError("could not determine idle job supervisor identity")
            registration = {
                "version": IDLE_JOB_PROTOCOL_VERSION,
                "runtime_id": intent["runtime_id"],
                "instance_id": intent["instance_id"],
                "boot_id": boot_id,
                "pid": os.getpid(),
                "start_time_ticks": supervisor_identity.start_time_ticks,
            }
            validate_supervisor_record(registration)
            atomic_replace(instance_dir / "supervisor.json", {"idle_job_supervisor": registration})
            if exit_path.exists() or _supervisor_stop_reason(instance_dir, intent, boot_id) is not None:
                return 2
            guardian = subprocess.Popen(
                [sys.executable, "-m", IDLE_JOB_HELPER_MODULE, "--guardian", "--instance-dir", str(instance_dir)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            if guardian.stdout is None:
                raise RuntimeError("idle job guardian did not expose stdout")
            log = _BoundedCommandLog(instance_dir)
            output = _SupervisorOutput(guardian.stdout, log)
            registration_deadline = time.monotonic() + IDLE_JOB_REGISTRATION_TIMEOUT_SECONDS
            while time.monotonic() < registration_deadline and guardian.poll() is None:
                output.drain(IDLE_JOB_POLL_SECONDS)
                try:
                    record = read_process_record(instance_dir)
                except (OSError, ValueError, TypeError, KeyError):
                    record = None
                    if (instance_dir / "process.json").exists():
                        break
                if record is not None:
                    if record["pid"] == guardian.pid and _validate_registration(record, intent, registration):
                        process_record = record
                    break
                if _supervisor_stop_reason(instance_dir, intent, boot_id) is not None:
                    break
            guardian_id = read_process_identity(guardian.pid)
            if process_record is not None and (
                guardian_id.state != "present" or guardian_id.start_time_ticks != process_record["start_time_ticks"]
            ):
                process_record = None
            if process_record is not None:
                stop_reason = _supervisor_stop_reason(instance_dir, intent, boot_id)
                if stop_reason is None:
                    if permit_socket is None:
                        stop_reason = _send_guardian_go(guardian)
                    else:
                        stop_reason = _await_launch_permit(instance_dir, intent, boot_id, guardian, permit_socket)
                if guardian.stdin is not None:
                    try:
                        guardian.stdin.close()
                    except OSError:
                        pass
                if stop_reason is not None:
                    signal_exact_process(
                        process_record["pid"],
                        process_record["start_time_ticks"],
                        process_record["boot_id"],
                        signal.SIGTERM,
                    )
            else:
                stop_reason = _supervisor_stop_reason(instance_dir, intent, boot_id) or "guardian_registration_failed"
                if (
                    guardian.poll() is None
                    and guardian_id.state == "present"
                    and guardian_id.start_time_ticks is not None
                ):
                    signal_exact_process(guardian.pid, guardian_id.start_time_ticks, boot_id, signal.SIGTERM)
            stop_started = time.monotonic() if stop_reason is not None else None
            escalation_sent = False
            while guardian.poll() is None:
                output.drain(IDLE_JOB_POLL_SECONDS)
                if stop_reason is None:
                    stop_reason = _supervisor_stop_reason(instance_dir, intent, boot_id)
                    if stop_reason is not None:
                        stop_started = time.monotonic()
                        if process_record is not None:
                            signal_exact_process(
                                process_record["pid"],
                                process_record["start_time_ticks"],
                                process_record["boot_id"],
                                signal.SIGTERM,
                            )
                elif stop_started is not None and not escalation_sent:
                    if time.monotonic() - stop_started >= intent["stop_timeout_seconds"]:
                        if process_record is not None:
                            signal_exact_process(
                                process_record["pid"],
                                process_record["start_time_ticks"],
                                process_record["boot_id"],
                                signal.SIGUSR1,
                            )
                        elif guardian_id.state == "present" and guardian_id.start_time_ticks is not None:
                            signal_exact_process(guardian.pid, guardian_id.start_time_ticks, boot_id, signal.SIGUSR1)
                        escalation_sent = True
                if guardian.poll() is None:
                    continue
            output.drain(0.0)
            guardian_returncode = guardian.returncode
            if process_record is None or guardian_returncode is None:
                return 2
            if process_record["boot_id"] != current_boot_id():
                return 2
            presence = read_process_presence(process_record["process_group_id"], is_group=True)
            if presence.state != "absent":
                return 2
            exit_reason = stop_reason or "command_exit"
            atomic_replace(
                exit_path,
                {
                    "idle_job_exit": {
                        "version": IDLE_JOB_PROTOCOL_VERSION,
                        "runtime_id": intent["runtime_id"],
                        "instance_id": intent["instance_id"],
                        "boot_id": process_record["boot_id"],
                        "returncode": guardian_returncode,
                        "reason": exit_reason,
                        "exited_at": helper_utc_now(),
                    }
                },
            )
            return 0
        finally:
            if guardian is not None and guardian.poll() is None:
                # Log failures and unexpected exceptions must also stop the group.
                # Popen still owns this unreaped child; verify its start identity
                # and signal through a pidfd before bounded output teardown.
                observed = read_process_identity(guardian.pid)
                if observed.state == "present" and observed.start_time_ticks is not None:
                    signal_exact_process(guardian.pid, observed.start_time_ticks, boot_id, signal.SIGUSR1)
                try:
                    guardian.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass
            if output is not None:
                try:
                    output.close()
                finally:
                    output.log.close()
            elif guardian is not None and guardian.stdout is not None:
                guardian.stdout.close()
            if guardian is not None and guardian.stdin is not None:
                try:
                    guardian.stdin.close()
                except OSError:
                    pass
            lock.close()
    finally:
        _supervisor_stop_requested = None
