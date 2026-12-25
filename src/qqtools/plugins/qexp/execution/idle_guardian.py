"""Single-layer idle guardian with one-shot ``b"G"`` gate and PGID draining."""

from __future__ import annotations

import argparse
import os
import select
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal

from .. import kernel, storage
from .errors import ExecutionError, ExecutionReasonCode

IDLE_GUARDIAN_GO_BYTE: Final[bytes] = b"G"
IDLE_COMMAND_LOG_MAX_BYTES: Final[int] = 1_048_576
IDLE_EXIT_RECEIPT_MAX_BYTES: Final[int] = 8_192
IDLE_EXIT_RECEIPT_SCHEMA_VERSION: Final[int] = 1
_POLL_MS: Final[int] = 50
_POLL_MASK: Final[int] = select.POLLIN | select.POLLHUP | select.POLLERR | select.POLLNVAL
_DEAD: Final[frozenset[str]] = frozenset({"Z", "X", "x"})
_LOG_FLAGS: Final[int] = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | os.O_CLOEXEC


def _req_utc(val: object, name: str) -> str:
    text = storage.require_strict_str(val, field_name=name, non_empty=True, max_bytes=64)
    if not kernel.is_valid_utc_timestamp(text):
        raise kernel.ValidationError("invalid_utc_timestamp", f"{name}: {text!r}")
    return text


def _opt_int(val: object, name: str, lo: int | None = None) -> int | None:
    return None if val is None else kernel.require_strict_int(val, name, min_value=lo)


def _exec_err(code: ExecutionReasonCode, msg: str) -> ExecutionError:
    return ExecutionError(code.value, msg, reason=code.to_ref())


def _parent_alive(expected_pid: int, pidfd: int | None) -> bool:
    if os.getppid() != expected_pid:
        return False
    if pidfd is not None:
        p = select.poll()
        p.register(pidfd, _POLL_MASK)
        return not p.poll(0)
    return True


@dataclass(frozen=True, slots=True)
class IdleGuardianConfig:
    command: tuple[str, ...]
    working_directory: Path
    instance_dir: Path
    expected_parent_pid: int
    go_deadline_mono_seconds: float | None = None
    timeout_seconds: float | None = None
    stop_timeout_seconds: float = 10.0
    env: Mapping[str, str] | None = None
    parent_pidfd: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.command, (str, bytes)) or not isinstance(self.command, Sequence) or not self.command:
            raise ValueError("command must be a non-empty sequence of strings")
        if any(type(p) is not str or "\x00" in p for p in self.command) or not self.command[0]:
            raise ValueError("invalid command entries")
        object.__setattr__(self, "command", tuple(self.command))
        wd, inst = self.working_directory, self.instance_dir
        if not isinstance(wd, (Path, str)) or not os.fspath(wd) or "\x00" in os.fspath(wd):
            raise ValueError("invalid working_directory")
        if not isinstance(inst, Path) or not os.fspath(inst) or "\x00" in os.fspath(inst):
            raise ValueError("invalid instance_dir")
        object.__setattr__(self, "working_directory", Path(wd))
        kernel.require_strict_int(self.expected_parent_pid, "expected_parent_pid", min_value=1)
        if self.go_deadline_mono_seconds is None and self.timeout_seconds is None:
            raise ValueError("go_deadline_mono_seconds or timeout_seconds required")
        for attr in ("go_deadline_mono_seconds", "timeout_seconds"):
            if (raw := getattr(self, attr)) is not None:
                object.__setattr__(self, attr, kernel.require_finite_float(raw, attr, min_value=0.0))
        stop_t = kernel.require_finite_float(self.stop_timeout_seconds, "stop_timeout_seconds", min_value=0.0)
        if stop_t <= 0.0:
            raise ValueError("stop_timeout_seconds must be > 0")
        object.__setattr__(self, "stop_timeout_seconds", stop_t)
        if self.env is not None:
            if not isinstance(self.env, Mapping) or any(
                type(k) is not str or not k or "=" in k or "\x00" in k or type(v) is not str or "\x00" in v
                for k, v in self.env.items()
            ):
                raise ValueError("invalid env mapping")
            object.__setattr__(self, "env", MappingProxyType(dict(self.env)))
        _opt_int(self.parent_pidfd, "parent_pidfd", 0)

    def resolve_go_deadline(self, now_mono: float) -> float:
        d, t = self.go_deadline_mono_seconds, self.timeout_seconds
        return d if t is None else (now_mono + t if d is None else min(d, now_mono + t))


@dataclass(frozen=True, slots=True)
class IdleGuardianReadyMessage:
    process_identity: kernel.ProcessIdentity
    kind: Literal["ready"] = "ready"

    def __post_init__(self) -> None:
        if type(self.process_identity) is not kernel.ProcessIdentity or self.kind != "ready":
            raise kernel.ValidationError("invalid_ready_message", "invalid ready message")

    def to_dict(self) -> dict[str, object]:
        return {"kind": self.kind, "process_identity": self.process_identity.to_mapping()}


@dataclass(frozen=True, slots=True)
class IdleCommandStartedMessage:
    child_pid: int
    child_start_ticks: int
    started_at: str
    kind: Literal["command_started"] = "command_started"

    def __post_init__(self) -> None:
        kernel.require_strict_int(self.child_pid, "child_pid", min_value=1)
        kernel.require_strict_int(self.child_start_ticks, "child_start_ticks", min_value=1)
        _req_utc(self.started_at, "started_at")
        if self.kind != "command_started":
            raise kernel.ValidationError("invalid_kind", f"invalid kind: {self.kind!r}")

    def to_dict(self) -> dict[str, object]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


@dataclass(frozen=True, slots=True)
class IdleExitReceipt:
    command_started: bool
    exit_code: int | None
    signal: int | None
    termination_reason: str
    started_at: str | None
    exited_at: str
    schema_version: int = IDLE_EXIT_RECEIPT_SCHEMA_VERSION
    kind: Literal["idle_exit_receipt"] = "idle_exit_receipt"

    def __post_init__(self) -> None:
        bad_ver = type(self.schema_version) is not int or self.schema_version != IDLE_EXIT_RECEIPT_SCHEMA_VERSION
        if bad_ver or self.kind != "idle_exit_receipt":
            raise kernel.ValidationError("invalid_exit_receipt", "invalid schema_version or kind")
        kernel.require_strict_bool(self.command_started, "command_started")
        _opt_int(self.exit_code, "exit_code")
        _opt_int(self.signal, "signal", 1)
        kernel.require_bounded_utf8(self.termination_reason, "termination_reason", max_bytes=256)
        if self.started_at is not None:
            _req_utc(self.started_at, "started_at")
        _req_utc(self.exited_at, "exited_at")
        if not self.command_started and (self.exit_code, self.signal, self.started_at) != (None, None, None):
            raise kernel.ValidationError("invalid_exit_receipt", "unstarted forbids exit/signal/started_at")
        if self.command_started and self.started_at is None:
            raise kernel.ValidationError("invalid_exit_receipt", "started requires started_at")

    def to_dict(self) -> dict[str, object]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: object) -> IdleExitReceipt:
        keys = tuple(f.name for f in fields(cls))
        obj = storage.require_mapping_exact_keys(data, keys, record_type="idle_exit_receipt")
        if obj["kind"] != "idle_exit_receipt":
            raise kernel.ValidationError("invalid_kind", f"invalid kind: {obj['kind']!r}")
        return cls(**{k: obj[k] for k in keys})


def read_exit_receipt(path: Path, *, storage: storage.DurableStore) -> IdleExitReceipt:
    raw = storage.read_json_limited(path, max_bytes=IDLE_EXIT_RECEIPT_MAX_BYTES, record_type="idle_exit_receipt")
    return IdleExitReceipt.from_dict(raw)


def _write_line(fd: int, payload: Mapping[str, object]) -> None:
    view = memoryview(storage.canonical_json_bytes(payload, max_bytes=4_096, record_type="idle_message") + b"\n")
    while view:
        try:
            if (n := os.write(fd, view)) <= 0:
                raise OSError("short write to ready_fd")
            view = view[n:]
        except BlockingIOError:
            p = select.poll()
            p.register(fd, select.POLLOUT)
            p.poll(_POLL_MS)


def _wait_go(cfg: IdleGuardianConfig, go_fd: int, dl: float, get_sig: Callable[[], int | None]) -> str | None:
    def _abort() -> str | None:
        if (s := get_sig()) is not None:
            return "signal_term" if s == signal.SIGTERM else "signal_int"
        if not _parent_alive(cfg.expected_parent_pid, cfg.parent_pidfd):
            return "parent_died"
        return "go_timeout" if time.monotonic() >= dl else None

    p = select.poll()
    p.register(go_fd, _POLL_MASK)
    if cfg.parent_pidfd is not None:
        p.register(cfg.parent_pidfd, _POLL_MASK)
    while (why := _abort()) is None:
        events = dict(p.poll(max(1, min(int((dl - time.monotonic()) * 1000.0) or 1, _POLL_MS))))
        if cfg.parent_pidfd is not None and cfg.parent_pidfd in events:
            return "parent_died"
        ev = events.get(go_fd, 0)
        if ev & select.POLLNVAL:
            return "go_pipe_invalid"
        if ev & select.POLLIN:
            data = os.read(go_fd, 1)
            return "go_eof" if not data else ("invalid_go_byte" if data != IDLE_GUARDIAN_GO_BYTE else _abort())
        if ev & (select.POLLHUP | select.POLLERR):
            return "go_eof"
    return why


def _signal_pgid(pgid: int, self_pid: int, child_pid: int | None, sig: int | None) -> bool:
    pids: set[int] = set()
    try:
        entries = list(os.scandir("/proc"))
    except OSError:
        entries = []
    for e in entries:
        if e.name.isascii() and e.name.isdigit() and (pid := int(e.name)) not in (self_pid, 0):
            with suppress(OSError):
                st = storage.observe_process_identity(pid).stat
                if st is not None and st.pgrp == pgid and st.state_char not in _DEAD:
                    pids.add(pid)
    for pid in (pids | ({child_pid} if child_pid is not None else set())) if sig is not None else ():
        with suppress(OSError):
            os.kill(pid, sig)
    return bool(pids)


def _supervise(
    cfg: IdleGuardianConfig, proc: Any, pgid: int, self_pid: int, get_sig: Callable[[], int | None]
) -> tuple[int | None, str]:
    log_path, bak_path = cfg.instance_dir / "command.log", cfg.instance_dir / "command.log.1"
    out_fd = proc.stdout.fileno() if proc.stdout is not None else None
    p = select.poll()
    if out_fd is not None:
        os.set_blocking(out_fd, False)
        p.register(out_fd, select.POLLIN | select.POLLHUP | select.POLLERR)
    log_fd: int | None = None
    with suppress(OSError):
        log_fd = os.open(log_path, _LOG_FLAGS, 0o644)
    log_size, rc, reason, term_dl, kill_dl = 0, None, None, None, None
    try:
        while True:
            if out_fd is not None:
                p.poll(_POLL_MS)
            else:
                time.sleep(0.02)
            while out_fd is not None:
                try:
                    chunk = os.read(out_fd, 65_536)
                except BlockingIOError:
                    break
                except OSError:
                    chunk = b""
                if not chunk:
                    p.unregister(out_fd)
                    out_fd = None
                    break
                with suppress(OSError):
                    while log_fd is not None and chunk:
                        if log_size >= IDLE_COMMAND_LOG_MAX_BYTES:
                            old_fd, log_fd = log_fd, None
                            os.close(old_fd)
                            os.replace(log_path, bak_path)
                            log_fd, log_size = os.open(log_path, _LOG_FLAGS, 0o644), 0
                        n = os.write(log_fd, chunk[: IDLE_COMMAND_LOG_MAX_BYTES - log_size])
                        log_size, chunk = log_size + max(n, 0), chunk[n:] if n > 0 else b""
            with suppress(ChildProcessError):
                while (reaped := os.waitpid(-1, os.WNOHANG))[0]:
                    if reaped[0] == proc.pid:
                        rc = proc.returncode = os.waitstatus_to_exitcode(reaped[1])
            rc = proc.poll() if rc is None else rc
            if reason is None:
                if (sig := get_sig()) is not None:
                    reason = "signal_term" if sig == signal.SIGTERM else "signal_int"
                elif not _parent_alive(cfg.expected_parent_pid, cfg.parent_pidfd):
                    reason = "parent_died"
                elif rc is not None:
                    reason = "command_exited" if rc >= 0 else "command_signaled"
            if reason is not None:
                now, active = time.monotonic(), (proc.pid if rc is None else None)
                if term_dl is None:
                    live = _signal_pgid(pgid, self_pid, active, signal.SIGTERM)
                    term_dl = now + cfg.stop_timeout_seconds
                    if rc is not None and not live:
                        break
                elif rc is not None and not _signal_pgid(pgid, self_pid, None, None):
                    break
                if now >= term_dl:
                    kill_dl = (now + 1.0) if kill_dl is None else kill_dl
                    _signal_pgid(pgid, self_pid, active, signal.SIGKILL)
                    if now >= kill_dl:
                        break
    finally:
        if log_fd is not None:
            with suppress(OSError):
                os.close(log_fd)
        if proc.stdout is not None:
            with suppress(OSError):
                proc.stdout.close()
    return rc, reason or "command_exited"


def run_idle_guardian(
    config: IdleGuardianConfig, *, ready_fd: int, go_fd: int, popen_factory: Callable[..., Any] = subprocess.Popen
) -> int:
    kernel.require_strict_int(ready_fd, "ready_fd", min_value=0)
    kernel.require_strict_int(go_fd, "go_fd", min_value=0)
    pid = os.getpid()
    try:
        os.setsid()
    except PermissionError as exc:
        if os.getsid(0) != pid or os.getpgrp() != pid:
            raise _exec_err(ExecutionReasonCode.FAIL_CLOSED_GUARDIAN, "independent session required") from exc
    pgid = os.getpgrp()
    if os.getsid(0) != pid or pgid != pid:
        raise _exec_err(ExecutionReasonCode.FAIL_CLOSED_GUARDIAN, f"sid/pgid {os.getsid(0)}/{pgid}!={pid}")
    storage.set_child_subreaper()
    sig_box: list[int] = []

    def _get_sig() -> int | None:
        return sig_box[0] if sig_box else None

    def _now_utc() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    def _handle_signal(signum: int, _frame: object) -> None:
        if not sig_box:
            sig_box.append(signum)

    prev_sigs = {s: signal.signal(s, _handle_signal) for s in (signal.SIGTERM, signal.SIGINT)}
    prev_mask: set[int] | None = None
    started, started_at, exit_code, exit_sig, reason = False, None, None, None, "aborted"
    raised = False
    try:
        prev_mask = signal.pthread_sigmask(signal.SIG_UNBLOCK, set(prev_sigs))
        ppid, pfd = config.expected_parent_pid, config.parent_pidfd
        if not storage.arm_parent_death_signal(ppid, signal.SIGTERM) or not _parent_alive(ppid, pfd):
            reason = "parent_died"
            return 0
        sc, obs = storage.current_process_scope(), storage.observe_process_identity(pid)
        if obs.state != "present" or obs.stat is None:
            raise _exec_err(ExecutionReasonCode.PROBE_UNKNOWN, obs.state)
        ident = kernel.ProcessIdentity(
            kernel.HostId(sc.host_id),
            kernel.BootId(sc.boot_id),
            sc.pid_ns_inode,
            None,
            None,
            pgid,
            obs.stat.start_time_ticks,
        )
        try:
            _write_line(ready_fd, IdleGuardianReadyMessage(ident).to_dict())
        except OSError:
            reason = "ready_pipe_closed"
            return 0
        if (abort := _wait_go(config, go_fd, config.resolve_go_deadline(time.monotonic()), _get_sig)) is not None:
            reason = abort
            return 0
        try:
            proc = popen_factory(
                list(config.command),
                shell=False,
                cwd=os.fspath(config.working_directory),
                env=None if config.env is None else dict(config.env),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                start_new_session=False,
                close_fds=True,
            )
        except OSError:
            reason = "spawn_failed"
            return 127
        c_st = None
        for _ in range(5):
            c_st = storage.observe_process_identity(proc.pid).stat
            if c_st is not None and c_st.start_time_ticks > 0:
                break
            time.sleep(0.005)
        if c_st is None or c_st.start_time_ticks <= 0:
            _signal_pgid(pgid, pid, proc.pid, signal.SIGKILL)
            with suppress(OSError):
                proc.wait(timeout=1.0)
            reason = "command_identity_unobserved"
            raise _exec_err(ExecutionReasonCode.PROBE_UNKNOWN, f"unable to observe child {proc.pid} start_ticks")
        started, started_at = True, _now_utc()
        msg = IdleCommandStartedMessage(proc.pid, c_st.start_time_ticks, started_at).to_dict()
        with suppress(OSError):
            _write_line(ready_fd, msg)
        rc, reason = _supervise(config, proc, pgid, pid, _get_sig)
        if rc is None:
            return 1
        exit_code, exit_sig = (rc, None) if rc >= 0 else (None, abs(rc))
        return rc if rc >= 0 else 128 + abs(rc)
    except (storage.OsProbeError, storage.StorageConfigurationError) as exc:
        raised = True
        raise _exec_err(ExecutionReasonCode.PROBE_UNKNOWN, str(exc)) from exc
    except BaseException:
        raised = True
        raise
    finally:
        r = IdleExitReceipt(started, exit_code, exit_sig, reason, started_at, _now_utc())
        rpath = config.instance_dir / "exit-receipt.json"
        receipt_err: Exception | None = None
        signal.pthread_sigmask(signal.SIG_BLOCK, set(prev_sigs))
        try:
            storage.create_if_absent_json(rpath, r.to_dict(), max_bytes=IDLE_EXIT_RECEIPT_MAX_BYTES)
        except storage.AlreadyExistsError:
            pass
        except (storage.StorageError, kernel.ValidationError, OSError) as exc:
            receipt_err = exc
        finally:
            for s, h in prev_sigs.items():
                signal.signal(s, h)
            if prev_mask is not None:
                signal.pthread_sigmask(signal.SIG_SETMASK, prev_mask)
        if receipt_err is not None and not raised:
            raise _exec_err(
                ExecutionReasonCode.FAIL_CLOSED_GUARDIAN, f"exit receipt durability failed: {receipt_err}"
            ) from receipt_err


def main(argv: Sequence[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--" not in raw:
        sys.stderr.write("qexp-idle-guardian: command after '--' is required\n")
        return 2
    sep, p = raw.index("--"), argparse.ArgumentParser(prog="qexp-idle-guardian")
    for flag in ("--instance-dir", "--working-directory"):
        p.add_argument(flag, required=True)
    for flag in ("--expected-parent-pid", "--ready-fd", "--go-fd"):
        p.add_argument(flag, type=int, required=True)
    for flag in ("--go-deadline-mono", "--timeout-seconds"):
        p.add_argument(flag, type=float)
    p.add_argument("--stop-timeout-seconds", type=float, default=10.0)
    p.add_argument("--parent-pidfd", type=int)
    p.add_argument("--cuda-visible-devices")
    a = p.parse_args(raw[:sep])
    try:
        child_env: dict[str, str] | None = None
        if a.cuda_visible_devices is not None:
            child_env = dict(os.environ)
            child_env["CUDA_VISIBLE_DEVICES"] = a.cuda_visible_devices
        cfg = IdleGuardianConfig(
            command=tuple(raw[sep + 1 :]),
            working_directory=Path(a.working_directory),
            instance_dir=Path(a.instance_dir),
            expected_parent_pid=a.expected_parent_pid,
            go_deadline_mono_seconds=a.go_deadline_mono,
            timeout_seconds=a.timeout_seconds,
            stop_timeout_seconds=a.stop_timeout_seconds,
            env=child_env,
            parent_pidfd=a.parent_pidfd,
        )
        return run_idle_guardian(cfg, ready_fd=a.ready_fd, go_fd=a.go_fd)
    except (ExecutionError, kernel.ValidationError, ValueError) as exc:
        sys.stderr.write(f"qexp-idle-guardian: {exc}\n")
        return 2
    finally:
        for f in (a.ready_fd, a.go_fd, a.parent_pidfd):
            if f is not None:
                with suppress(OSError):
                    os.close(f)


__all__ = (
    "IDLE_COMMAND_LOG_MAX_BYTES",
    "IDLE_EXIT_RECEIPT_MAX_BYTES",
    "IDLE_EXIT_RECEIPT_SCHEMA_VERSION",
    "IDLE_GUARDIAN_GO_BYTE",
    "IdleCommandStartedMessage",
    "IdleExitReceipt",
    "IdleGuardianConfig",
    "IdleGuardianReadyMessage",
    "main",
    "read_exit_receipt",
    "run_idle_guardian",
)

if __name__ == "__main__":
    raise SystemExit(main())
