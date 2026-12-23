"""Private-session guardian supervising a single child process group.

Pure runner leaf: imports only stdlib, ``..storage.codec``, ``..storage.errors``,
``..storage.os_env``, ``.errors``, and ``.env`` (zero ``evidence``, ``launch_gate``,
``runner_port``, or ``machine/`` imports).
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

from ..storage.codec import decode_strict_json_object
from ..storage.errors import RecordSizeError, StrictJsonError
from ..storage.os_env import arm_parent_death_signal, signal_process_group
from .env import decode_guardian_target_env
from .errors import ExecutionError, ExecutionReasonCode, TaskEnvResolutionError

EX_CONFIG: Final[int] = 78

_MAX_REASON_CHARS: Final[int] = 512
_MAX_CHILD_ENV_BYTES: Final[int] = 1_048_576
_KEY_VALUE_REDACT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)=([^\s;,]+)")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]+")
_LOG_OPEN_FLAGS: Final[int] = (
    os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
)


def _validate_positive_pid(value: object, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive strict int, got {value!r}")
    return value


def _validate_command(argv: Sequence[str]) -> tuple[str, ...]:
    if isinstance(argv, (str, bytes)) or not isinstance(argv, Sequence) or not argv:
        raise ValueError("argv must be a non-empty sequence of strings")
    parts: list[str] = []
    for idx, part in enumerate(argv):
        if type(part) is not str or "\x00" in part:
            raise ValueError(f"argv[{idx}] must be a str without NUL bytes")
        parts.append(part)
    if not parts[0]:
        raise ValueError("argv[0] must not be empty")
    return tuple(parts)


def _validate_working_directory(working_directory: str | Path | None) -> str | None:
    if working_directory is None:
        return None
    if not isinstance(working_directory, (str, Path)):
        raise ValueError(f"working_directory must be str, Path, or None, got {type(working_directory).__name__}")
    raw = os.fspath(working_directory)
    if not raw or "\x00" in raw:
        raise ValueError("working_directory must be non-empty without NUL bytes")
    return raw


def _validate_target_env(target_env: Mapping[str, str]) -> dict[str, str]:
    if not isinstance(target_env, Mapping):
        raise TaskEnvResolutionError(
            ExecutionReasonCode.TASK_ENV_INVALID.value,
            f"target_env must be a mapping, got {type(target_env).__name__}",
            reason=ExecutionReasonCode.TASK_ENV_INVALID.to_ref(),
        )
    validated: dict[str, str] = {}
    for key, value in target_env.items():
        if type(key) is not str or not key or "=" in key or "\x00" in key:
            raise TaskEnvResolutionError(
                ExecutionReasonCode.TASK_ENV_INVALID.value,
                f"target_env contains invalid key {key!r}",
                reason=ExecutionReasonCode.TASK_ENV_INVALID.to_ref(),
            )
        if type(value) is not str or "\x00" in value:
            raise TaskEnvResolutionError(
                ExecutionReasonCode.TASK_ENV_INVALID.value,
                f"target_env.{key} must be a str without NUL bytes",
                reason=ExecutionReasonCode.TASK_ENV_INVALID.to_ref(),
            )
        validated[key] = value
    return validated


def _redact_diagnostic(reason: str) -> str:
    single_line = _CONTROL_CHAR_RE.sub(" ", reason).strip()
    redacted = _KEY_VALUE_REDACT_RE.sub(r"\1=<redacted>", single_line)
    if not redacted:
        return "unspecified"
    if len(redacted) > _MAX_REASON_CHARS:
        return f"{redacted[: _MAX_REASON_CHARS - 3]}..."
    return redacted


def _emit_stderr(message: str) -> None:
    try:
        sys.stderr.write(f"qexp-guardian: {message}\n")
        sys.stderr.flush()
    except OSError:
        pass


def _ensure_session_leader() -> int:
    try:
        os.setsid()
    except PermissionError:
        # Expected when spawned with start_new_session=True.
        pass
    pid = os.getpid()
    pgid = os.getpgrp()
    if pgid != pid:
        raise ExecutionError(
            ExecutionReasonCode.FAIL_CLOSED_GUARDIAN.value,
            f"guardian must lead its own process group (pid={pid}, pgid={pgid})",
            reason=ExecutionReasonCode.FAIL_CLOSED_GUARDIAN.to_ref(),
        )
    return pgid


def _normalize_returncode(raw_rc: int) -> int:
    if raw_rc < 0:
        return 128 + abs(raw_rc)
    return raw_rc


def _open_log_fd(log_path: Path | None) -> int | None:
    if log_path is None:
        return None
    if not isinstance(log_path, Path):
        raise ValueError(f"log_path must be a Path or None, got {type(log_path).__name__}")
    return os.open(log_path, _LOG_OPEN_FLAGS, 0o644)


def run_guardian_fail_closed(reason: str, *, expected_runner_pid: int) -> int:
    """Arm parent-death signal against ``expected_runner_pid``, emit redacted error, and exit ``EX_CONFIG``."""
    runner_pid = _validate_positive_pid(expected_runner_pid, "expected_runner_pid")
    if type(reason) is not str:
        raise ValueError(f"reason must be a str, got {type(reason).__name__}")

    prev_usr1 = signal.getsignal(signal.SIGUSR1)
    prev_term = signal.getsignal(signal.SIGTERM)
    prev_int = signal.getsignal(signal.SIGINT)
    prev_sigmask: set[int] | None = None
    try:
        # Install handlers and unblock before arming PR_SET_PDEATHSIG so an inherited
        # blocked mask cannot suppress runner-death termination.
        signal.signal(signal.SIGUSR1, signal.SIG_DFL)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        prev_sigmask = signal.pthread_sigmask(
            signal.SIG_UNBLOCK,
            {signal.SIGUSR1, signal.SIGTERM, signal.SIGINT},
        )
        armed = arm_parent_death_signal(runner_pid, signal.SIGUSR1)
        if not armed or os.getppid() != runner_pid:
            return 128 + int(signal.SIGUSR1)
        _emit_stderr(f"fail-closed: {_redact_diagnostic(reason)}")
        return EX_CONFIG
    finally:
        if prev_sigmask is not None:
            signal.pthread_sigmask(signal.SIG_SETMASK, prev_sigmask)
        signal.signal(signal.SIGUSR1, prev_usr1)
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)


def _read_child_env_fd(fd: int) -> dict[str, str]:
    chunks: list[bytes] = []
    total = 0
    try:
        while True:
            chunk = os.read(fd, 65_536)
            if not chunk:
                break
            total += len(chunk)
            if total > _MAX_CHILD_ENV_BYTES:
                raise RecordSizeError("guardian_child_env", total, _MAX_CHILD_ENV_BYTES)
            chunks.append(chunk)
    finally:
        try:
            os.close(fd)
        except OSError:
            pass
    decoded = decode_strict_json_object(
        b"".join(chunks),
        max_bytes=_MAX_CHILD_ENV_BYTES,
        record_type="guardian_child_env",
    )
    return _validate_target_env(decoded)


def run_guardian(
    argv: Sequence[str],
    *,
    expected_runner_pid: int,
    target_env: Mapping[str, str] | None = None,
    child_env_fd: int | None = None,
    working_directory: str | Path | None = None,
    log_path: Path | None = None,
) -> int:
    """Lead a private session bound to ``expected_runner_pid`` and supervise ``argv`` to exit."""
    runner_pid = _validate_positive_pid(expected_runner_pid, "expected_runner_pid")
    if target_env is not None and child_env_fd is not None:
        raise ValueError("cannot combine target_env with child_env_fd")
    if child_env_fd is not None and (type(child_env_fd) is not int or child_env_fd < 0):
        raise ValueError(f"child_env_fd must be a non-negative strict int, got {child_env_fd!r}")
    command = _validate_command(argv)
    cwd = _validate_working_directory(working_directory)
    pgid = _ensure_session_leader()

    parent_dead = False
    in_child_scope = False
    termination_signal: int | None = None
    child_pid: int | None = None

    def _on_parent_death(_signum: int, _frame: object) -> None:
        nonlocal parent_dead
        parent_dead = True
        if in_child_scope:
            signal_process_group(pgid, signal.SIGKILL)

    def _on_terminate_signal(signum: int, _frame: object) -> None:
        nonlocal termination_signal
        termination_signal = signum
        target_pid = child_pid
        if target_pid is not None:
            try:
                os.kill(target_pid, signum)
            except ProcessLookupError:
                pass

    prev_usr1 = signal.getsignal(signal.SIGUSR1)
    prev_term = signal.getsignal(signal.SIGTERM)
    prev_int = signal.getsignal(signal.SIGINT)
    prev_sigmask: set[int] | None = None
    log_fd: int | None = None
    pending_env_fd: int | None = child_env_fd

    try:
        # Install handlers and unblock BEFORE arming PR_SET_PDEATHSIG so a concurrent parent exit
        # cannot race and an inherited blocked signal mask cannot defeat runner-death cleanup.
        signal.signal(signal.SIGUSR1, _on_parent_death)
        signal.signal(signal.SIGTERM, _on_terminate_signal)
        signal.signal(signal.SIGINT, _on_terminate_signal)
        prev_sigmask = signal.pthread_sigmask(
            signal.SIG_UNBLOCK,
            {signal.SIGUSR1, signal.SIGTERM, signal.SIGINT},
        )

        armed = arm_parent_death_signal(runner_pid, signal.SIGUSR1)
        if not armed or os.getppid() != runner_pid or parent_dead:
            return 128 + int(signal.SIGUSR1)

        try:
            if target_env is not None:
                env = _validate_target_env(target_env)
            elif pending_env_fd is not None:
                fd_to_read = pending_env_fd
                pending_env_fd = None
                env = _read_child_env_fd(fd_to_read)
            else:
                env = decode_guardian_target_env(os.environ)
            log_fd = _open_log_fd(log_path)
        except (TaskEnvResolutionError, StrictJsonError, RecordSizeError, OSError) as exc:
            _emit_stderr(f"fail-closed: {_redact_diagnostic(str(exc))}")
            return EX_CONFIG

        if parent_dead or os.getppid() != runner_pid:
            return 128 + int(signal.SIGUSR1)
        if termination_signal is not None:
            return 128 + abs(termination_signal)

        stdio_target: int | None = log_fd if log_fd is not None else None
        in_child_scope = True
        try:
            child_proc = subprocess.Popen(
                command,
                env=env,
                cwd=cwd,
                stdin=subprocess.DEVNULL if log_fd is not None else None,
                stdout=stdio_target,
                stderr=stdio_target,
                start_new_session=False,
                close_fds=True,
            )
        except OSError as exc:
            in_child_scope = False
            _emit_stderr(f"fail-closed: {_redact_diagnostic(str(exc))}")
            return EX_CONFIG

        child_pid = child_proc.pid
        if pending_env_fd is not None:
            try:
                os.close(pending_env_fd)
            except OSError:
                pass
            pending_env_fd = None
        if log_fd is not None:
            os.close(log_fd)
            log_fd = None

        if parent_dead or os.getppid() != runner_pid:
            signal_process_group(pgid, signal.SIGKILL)
            return 128 + int(signal.SIGUSR1)
        if termination_signal is not None:
            try:
                os.kill(child_pid, termination_signal)
            except ProcessLookupError:
                pass

        raw_rc = child_proc.wait()
        child_pid = None
        in_child_scope = False
        return _normalize_returncode(raw_rc)
    finally:
        in_child_scope = False
        child_pid = None
        if pending_env_fd is not None:
            try:
                os.close(pending_env_fd)
            except OSError:
                pass
            pending_env_fd = None
        if log_fd is not None:
            try:
                os.close(log_fd)
            except OSError:
                pass
        if prev_sigmask is not None:
            signal.pthread_sigmask(signal.SIG_SETMASK, prev_sigmask)
        signal.signal(signal.SIGUSR1, prev_usr1)
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python -m qqtools.plugins.qexp.execution.guardian``."""
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw_argv:
        sep = raw_argv.index("--")
        option_args = raw_argv[:sep]
        command_args = raw_argv[sep + 1 :]
    else:
        option_args = raw_argv
        command_args = []

    parser = argparse.ArgumentParser(prog="qexp-guardian")
    parser.add_argument("--expected-runner-pid", type=int, required=True)
    parser.add_argument("--working-directory", default=None)
    parser.add_argument("--log-path", default=None)
    parser.add_argument("--child-env-fd", type=int, default=None)
    parser.add_argument("--fail-closed", dest="fail_closed_reason", default=None)
    args = parser.parse_args(option_args)

    if args.expected_runner_pid < 1:
        parser.error("--expected-runner-pid must be a positive integer")
    if args.child_env_fd is not None and args.child_env_fd < 0:
        parser.error("--child-env-fd must be a non-negative integer")

    if args.fail_closed_reason is not None:
        if command_args:
            parser.error("cannot combine --fail-closed with a child command")
        if args.child_env_fd is not None:
            parser.error("cannot combine --fail-closed with --child-env-fd")
        return run_guardian_fail_closed(
            args.fail_closed_reason,
            expected_runner_pid=args.expected_runner_pid,
        )

    if not command_args:
        parser.error("child command after '--' is required unless --fail-closed is set")

    log_path = None if args.log_path is None else Path(args.log_path)
    try:
        return run_guardian(
            command_args,
            expected_runner_pid=args.expected_runner_pid,
            child_env_fd=args.child_env_fd,
            working_directory=args.working_directory,
            log_path=log_path,
        )
    except ExecutionError as exc:
        _emit_stderr(f"fail-closed: {_redact_diagnostic(str(exc))}")
        return EX_CONFIG


__all__ = (
    "EX_CONFIG",
    "main",
    "run_guardian",
    "run_guardian_fail_closed",
)


if __name__ == "__main__":
    raise SystemExit(main())
