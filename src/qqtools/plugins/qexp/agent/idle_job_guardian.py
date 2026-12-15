"""Run one Idle Job command and reap its Linux process group."""

from __future__ import annotations

import os
import select
import selectors
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from ..infrastructure.process import read_process_identity
from ..runner import _configure_process_group_guardian
from ..runtime.store import atomic_replace
from .idle_job_linux import (
    IDLE_JOB_POLL_SECONDS,
    MAX_IDLE_JOB_LOG_CHUNK_BYTES,
    PROC_ROOT,
    current_boot_id,
    identity_matches,
    set_child_subreaper,
)
from .idle_job_records import (
    IDLE_JOB_PREPARED_INTENT_VERSION,
    IDLE_JOB_PROTOCOL_VERSION,
    INSTANCE_IDENTITY_FIELDS,
    helper_utc_now,
    read_intent,
    read_supervisor_record,
    validate_process_record,
)


def _proc_group_members(process_group_id: int, own_pid: int) -> set[int] | None:
    try:
        entries = list(PROC_ROOT.iterdir())
    except OSError:
        return None
    members: set[int] = set()
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            pid = int(entry.name)
            # Linux comm may contain arbitrary bytes and closing parentheses.
            raw = (entry / "stat").read_bytes()
            closing = raw.rfind(b")")
            if closing < 0:
                return None
            fields = raw[closing + 1 :].split()
            if len(fields) <= 4:
                return None
            group_id = int(fields[2])
        except (OSError, ValueError):
            continue
        if group_id == process_group_id and pid != own_pid:
            members.add(pid)
    return members


def _reap_orphan_children(leader_pid: int) -> int | None:
    leader_returncode = None
    while True:
        try:
            pid, status = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return leader_returncode
        except InterruptedError:
            continue
        if pid == 0:
            return leader_returncode
        if pid == leader_pid:
            leader_returncode = os.waitstatus_to_exitcode(status)


_guardian_stop_requested = False
_guardian_group_term_sent = False


def _guardian_term_handler(_signum: int, _frame: Any) -> None:
    global _guardian_group_term_sent, _guardian_stop_requested
    _guardian_stop_requested = True
    if _guardian_group_term_sent:
        return
    _guardian_group_term_sent = True
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        os.killpg(os.getpgrp(), signal.SIGTERM)
    except OSError:
        pass


def _guardian_send_group_term() -> None:
    global _guardian_group_term_sent
    if _guardian_group_term_sent:
        return
    _guardian_group_term_sent = True
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        os.killpg(os.getpgrp(), signal.SIGTERM)
    except OSError:
        pass


def _guardian_relay_output(selector: selectors.BaseSelector, child_stream: Any, output_broken: list[bool]) -> bool:
    for key, _mask in selector.select(0.0):
        try:
            value = os.read(key.fd, MAX_IDLE_JOB_LOG_CHUNK_BYTES)
        except BlockingIOError:
            continue
        except OSError:
            value = b""
        if not value:
            selector.unregister(key.fd)
            child_stream.close()
            continue
        if output_broken[0]:
            continue
        offset = 0
        while offset < len(value):
            try:
                written = os.write(sys.stdout.fileno(), value[offset : offset + MAX_IDLE_JOB_LOG_CHUNK_BYTES])
            except BrokenPipeError:
                output_broken[0] = True
                break
            except OSError:
                output_broken[0] = True
                break
            if written <= 0:
                output_broken[0] = True
                break
            offset += written
    return bool(selector.get_map())


def _wait_for_go() -> bool:
    descriptor = sys.stdin.fileno()
    os.set_blocking(descriptor, False)
    while not _guardian_stop_requested:
        try:
            ready, _write, _error = select.select([descriptor], [], [], IDLE_JOB_POLL_SECONDS)
        except InterruptedError:
            continue
        if not ready:
            continue
        try:
            value = os.read(descriptor, 1)
        except BlockingIOError:
            continue
        return value == b"G"
    return False


def run_guardian(instance_dir: Path) -> int:
    global _guardian_group_term_sent, _guardian_stop_requested
    _guardian_group_term_sent = False
    _guardian_stop_requested = False
    intent = read_intent(instance_dir)
    boot_id = current_boot_id()
    if intent["boot_id"] != boot_id:
        raise RuntimeError("idle job intent belongs to another boot")
    supervisor = read_supervisor_record(instance_dir)
    expected_supervisor_pid = os.getppid()
    if supervisor["pid"] != expected_supervisor_pid or any(
        supervisor[key] != intent[key] for key in INSTANCE_IDENTITY_FIELDS
    ):
        raise RuntimeError("idle job supervisor identity does not match guardian parent")
    if not identity_matches(supervisor["pid"], supervisor["start_time_ticks"], boot_id):
        raise RuntimeError("idle job supervisor identity is not live")
    _configure_process_group_guardian(expected_supervisor_pid)
    set_child_subreaper()
    if os.getpgrp() != os.getpid():
        raise RuntimeError("idle job guardian is not the process-group leader")
    guardian_identity = read_process_identity(os.getpid())
    if guardian_identity.state != "present" or guardian_identity.start_time_ticks is None:
        raise RuntimeError("could not determine idle job guardian identity")
    process_record = {
        "version": IDLE_JOB_PROTOCOL_VERSION,
        "runtime_id": intent["runtime_id"],
        "instance_id": intent["instance_id"],
        "boot_id": boot_id,
        "supervisor_pid": supervisor["pid"],
        "supervisor_start_ticks": supervisor["start_time_ticks"],
        "pid": os.getpid(),
        "start_time_ticks": guardian_identity.start_time_ticks,
        "process_group_id": os.getpid(),
        "started_at": helper_utc_now(),
    }
    validate_process_record(process_record)
    atomic_replace(instance_dir / "process.json", {"idle_job_process": process_record})
    signal.signal(signal.SIGTERM, _guardian_term_handler)
    signal.signal(signal.SIGINT, _guardian_term_handler)
    if not _wait_for_go():
        return 128 + signal.SIGTERM if _guardian_stop_requested else 2
    if _guardian_stop_requested:
        return 128 + signal.SIGTERM
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = ",".join(str(gpu_id) for gpu_id in intent["gpu_ids"])
    try:
        child = subprocess.Popen(
            list(intent["command"]),
            cwd=intent["working_directory"],
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            shell=False,
        )
    except (OSError, ValueError):
        return 127
    if child.stdout is None:
        child.kill()
        child.wait()
        return 127
    child_descriptor = child.stdout.fileno()
    os.set_blocking(child_descriptor, False)
    child_selector = selectors.DefaultSelector()
    child_selector.register(child_descriptor, selectors.EVENT_READ)
    output_broken = [False]
    termination_deadline: float | None = None
    child_returncode: int | None = None
    try:
        if intent["version"] == IDLE_JOB_PREPARED_INTENT_VERSION:
            try:
                evidence = {**process_record, "command_started": True}
                atomic_replace(instance_dir / "process.json", {"idle_job_process": evidence})
            except (OSError, RuntimeError, ValueError):
                # Keep the guardian in charge of the group until cleanup completes.
                _guardian_stop_requested = True
                _guardian_send_group_term()
        while True:
            _guardian_relay_output(child_selector, child.stdout, output_broken)
            if child_returncode is None:
                child_returncode = child.poll()
            reaped_returncode = _reap_orphan_children(child.pid)
            if reaped_returncode is not None:
                child.returncode = child_returncode = reaped_returncode
            members = _proc_group_members(os.getpgrp(), os.getpid())
            if members is None:
                _guardian_send_group_term()
                os.killpg(os.getpgrp(), signal.SIGKILL)
            elif _guardian_stop_requested:
                if termination_deadline is None:
                    termination_deadline = time.monotonic() + intent["stop_timeout_seconds"]
                if time.monotonic() >= termination_deadline:
                    os.killpg(os.getpgrp(), signal.SIGKILL)
            elif child_returncode is not None and members:
                if termination_deadline is None:
                    _guardian_send_group_term()
                    termination_deadline = time.monotonic() + intent["stop_timeout_seconds"]
                elif time.monotonic() >= termination_deadline:
                    os.killpg(os.getpgrp(), signal.SIGKILL)
            if child_returncode is not None and not members:
                while child_selector.get_map():
                    _guardian_relay_output(child_selector, child.stdout, output_broken)
                    if child_selector.get_map():
                        time.sleep(IDLE_JOB_POLL_SECONDS)
                return child_returncode
            if not child_selector.get_map() and child_returncode is not None and not members:
                return child_returncode
            time.sleep(IDLE_JOB_POLL_SECONDS)
    finally:
        child_selector.close()
        if child.poll() is None:
            try:
                os.killpg(os.getpgrp(), signal.SIGKILL)
            except OSError:
                pass
        try:
            child.wait(timeout=1)
        except (OSError, subprocess.TimeoutExpired):
            pass
