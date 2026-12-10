"""Passive local process wrapper for one already-authorized Attempt."""

from __future__ import annotations

import argparse
import ctypes
import os
import shutil
import signal
import subprocess
import sys
import threading
from collections.abc import Mapping
from pathlib import Path

from .config_types import RootConfig
from .domain.attempt_invariants import claim_matches_launch_envelope
from .infrastructure.process import process_start_time_ticks as _process_start_time_ticks
from .infrastructure.process import restore_agent_original_env
from .layout import load_root_config, shared_attempt_log_path
from .progress_policy import canonical_interval_seconds, resolve_progress_policy
from .runtime.authority_lock import authority_locks
from .runtime.paths import attempt_path, local_paths, submission_path
from .runtime.progress import record_progress_diagnostic
from .runtime.progress_v3 import prepare_progress_v3_channel
from .runtime.records import AttemptRecord, utc_now, validate_identifier
from .runtime.registration_protocol import read_registration_document
from .runtime.responsibility import require_launch_responsibility
from .runtime.store import atomic_replace, create_if_absent, read_json
from .runtime.task_env import (
    QEXP_GUARDIAN_TARGET_PYTHONFAULTHANDLER,
    QEXP_GUARDIAN_TARGET_PYTHONPATH,
    QEXP_GUARDIAN_TARGET_UNSET,
    TaskEnvError,
    resolve_task_env,
)
from .runtime.tasks import load_task
from .task_live_progress import read_task_live_progress

LOCAL_PROCESS_PROTOCOL_VERSION = 1


def _read_live_progress_bounded(cfg: RootConfig, task_id: str) -> bool:
    """Keep an optional frozen-selection read off the training launch path."""
    finished = threading.Event()
    result = [False]

    def read_selection() -> None:
        try:
            result[0] = read_task_live_progress(cfg, task_id, warn=False)
        except Exception:
            pass
        finally:
            finished.set()

    threading.Thread(target=read_selection, name="qexp-launch-progress-selection", daemon=True).start()
    return finished.wait(0.1) and result[0]


def registration_path(cfg: RootConfig, attempt_id: str) -> Path:
    return local_paths(cfg.runtime_root)["registrations"] / f"{attempt_id}.json"


def observation_path(cfg: RootConfig, attempt_id: str) -> Path:
    return local_paths(cfg.runtime_root)["observations"] / f"{attempt_id}.json"


def launch_intent_path(cfg: RootConfig, attempt_id: str) -> Path:
    return local_paths(cfg.runtime_root)["launch_intents"] / f"{attempt_id}.json"


def _publish_launch_intent(cfg: RootConfig, attempt: AttemptRecord, task: object) -> Path:
    """Persist wrapper identity before creating the training process."""
    path = launch_intent_path(cfg, attempt.attempt_id)
    if path.exists():
        raise RuntimeError(f"launch intent already exists for {attempt.attempt_id!r}.")
    create_if_absent(
        path,
        {
            "launch_intent": {
                "protocol_version": LOCAL_PROCESS_PROTOCOL_VERSION,
                "attempt_id": attempt.attempt_id,
                "task_id": attempt.task_id,
                "fencing_token": attempt.current_fencing_token,
                "launch_id": attempt.authorization.get("launch_id"),
                "wrapper_pid": os.getpid(),
                "wrapper_start_time_ticks": _process_start_time_ticks(os.getpid()),
                "gpu_ids": attempt.assigned_gpus,
                "command": task.spec.command,
                "working_directory": task.spec.working_directory,
                "lease_expires_at": (task.claim_control.get("active_claim") or {}).get("lease_expires_at"),
                "created_at": utc_now(),
            }
        },
    )
    return path


def _kill_owned_process_group(_signal_number: int, _frame: object) -> None:
    """Immediately kill the runner's private process group after its parent dies."""
    try:
        os.killpg(os.getpgrp(), signal.SIGKILL)
    finally:
        os._exit(128 + signal.SIGUSR1)


def _configure_process_group_guardian(expected_parent_pid: int) -> None:
    """Configure the private guardian to kill its group if the runner dies."""
    if os.name != "posix":
        raise RuntimeError("qexp process-group guardian requires POSIX")
    if os.getppid() != expected_parent_pid:
        _kill_owned_process_group(signal.SIGUSR1, None)
    signal.signal(signal.SIGUSR1, _kill_owned_process_group)
    libc = ctypes.CDLL(None, use_errno=True)
    try:
        prctl = libc.prctl
    except AttributeError as exc:
        raise RuntimeError("qexp process-group guardian requires Linux prctl") from exc
    if prctl(1, signal.SIGUSR1, 0, 0, 0) != 0:
        errno = ctypes.get_errno()
        raise OSError(errno, "prctl(PR_SET_PDEATHSIG) failed")
    if os.getppid() != expected_parent_pid:
        _kill_owned_process_group(signal.SIGUSR1, None)


def _apply_guardian_target_env(environment: dict[str, str]) -> dict[str, str]:
    """Restore target child PYTHONPATH and PYTHONFAULTHANDLER passed via guardian markers."""
    for target_var, marker in (
        ("PYTHONPATH", QEXP_GUARDIAN_TARGET_PYTHONPATH),
        ("PYTHONFAULTHANDLER", QEXP_GUARDIAN_TARGET_PYTHONFAULTHANDLER),
    ):
        value = environment.pop(marker, None)
        if value is None:
            continue
        if value == QEXP_GUARDIAN_TARGET_UNSET:
            environment.pop(target_var, None)
        else:
            environment[target_var] = value
    return environment


def _run_guardian(command: list[str], expected_parent_pid: int) -> int:
    """Run training inside a group that dies when the passive runner dies."""
    _configure_process_group_guardian(expected_parent_pid)
    child_env = _apply_guardian_target_env(restore_agent_original_env(os.environ))
    executable = command[0]
    effective_path = child_env.get("PATH")
    resolved_argv0 = shutil.which(executable, path="" if effective_path is None else effective_path)
    if resolved_argv0 is None:
        if effective_path is None:
            path_summary = "unset, 0 dirs"
        elif effective_path == "":
            path_summary = "empty, 0 dirs"
        else:
            dir_count = len([entry for entry in effective_path.split(os.pathsep) if entry])
            path_summary = f"set, {dir_count} dirs"
        sys.stderr.write(
            f"qexp: executable {executable!r} not found in resolved Task PATH "
            f"({path_summary}); pass --inherit-local-env or -e PATH=... if needed.\n"
        )
        sys.stderr.flush()
        return 127
    return subprocess.Popen([resolved_argv0, *command[1:]], env=child_env).wait()


def _run_guardian_fail_closed(reason: str, expected_parent_pid: int) -> int:
    """Enter the guardian process group and exit EX_CONFIG (78) without running user code."""
    _configure_process_group_guardian(expected_parent_pid)
    sys.stderr.write(f"qexp: launch aborted (exit 78): {reason}\n")
    sys.stderr.flush()
    return getattr(os, "EX_CONFIG", 78)


def _resolve_executing_runtime_id(cfg: RootConfig) -> str | None:
    try:
        registration = read_registration_document(cfg)
    except (OSError, TypeError, ValueError, RuntimeError):
        registration = None
    if isinstance(registration, Mapping):
        reg_section = registration.get("registration")
        if isinstance(reg_section, Mapping):
            value = reg_section.get("runtime_instance_id")
            if isinstance(value, str) and len(value) == 64:
                return value
    identity_path = Path(cfg.runtime_root) / "identity.json"
    if identity_path.exists():
        try:
            doc = read_json(identity_path)
        except (OSError, TypeError, ValueError):
            doc = None
        if isinstance(doc, Mapping):
            runtime_section = doc.get("machine_runtime")
            if isinstance(runtime_section, Mapping):
                value = runtime_section.get("runtime_id")
                if isinstance(value, str) and len(value) == 64:
                    return value
    return None


def _redacted_task_env_reason(exc: BaseException) -> str:
    raw = f"{type(exc).__name__}: {exc}"
    cleaned = " ".join("".join(ch if ch.isprintable() else " " for ch in raw).split())
    return (cleaned or "task_env unavailable")[:160]


def _resolve_attempt_child_env(
    cfg: RootConfig,
    task: object,
    *,
    base_env: Mapping[str, str],
    qexp_env: Mapping[str, str],
) -> dict[str, str]:
    operation_id = getattr(task, "submission_operation_id", None)
    if not isinstance(operation_id, str) or not operation_id:
        raise TaskEnvError("Task has no Submission Operation identity.")
    validate_identifier(operation_id, "submission_operation_id")
    operation = read_json(submission_path(cfg.shared_root, operation_id))
    submission = operation.get("submission") if isinstance(operation, Mapping) else None
    if not isinstance(submission, Mapping) or submission.get("operation_id") != operation_id:
        raise TaskEnvError("Submission Operation identity does not match the Task.")
    if "task_env" not in operation:
        return {**base_env, **qexp_env}
    executing_runtime_id = _resolve_executing_runtime_id(cfg)
    return resolve_task_env(
        base_env=base_env,
        task_env_doc=operation["task_env"],
        task_id=task.task_id,
        executing_runtime_id=executing_runtime_id,
        qexp_env=qexp_env,
    )


def _publish_registration(cfg: RootConfig, attempt: AttemptRecord, task: object, child: object) -> Path:
    """Publish immutable child identity; the agent owns the mutable process manifest."""
    path = registration_path(cfg, attempt.attempt_id)
    if path.exists():
        raise RuntimeError(f"process registration already exists for {attempt.attempt_id!r}.")
    claim = task.claim_control.get("active_claim") or {}
    created_at = utc_now()
    create_if_absent(
        path,
        {
            "process_registration": {
                "protocol_version": LOCAL_PROCESS_PROTOCOL_VERSION,
                "attempt_id": attempt.attempt_id,
                "task_id": attempt.task_id,
                "fencing_token": attempt.current_fencing_token,
                "reservation_id": attempt.reservation_id,
                "machine_name": cfg.machine_name,
                "authority_mode": attempt.authority_mode,
                "clock_error_bound_seconds": claim.get("clock_error_bound_seconds"),
                "wrapper_pid": os.getpid(),
                "wrapper_start_time_ticks": _process_start_time_ticks(os.getpid()),
                "process_group_id": child.pid,
                "process_group_start_time_ticks": _process_start_time_ticks(child.pid),
                "gpu_ids": attempt.assigned_gpus,
                "command": task.spec.command,
                "working_directory": task.spec.working_directory,
                "lease_expires_at": claim.get("lease_expires_at"),
                "process_created_at": created_at,
                "created_at": created_at,
            }
        },
    )
    return path


def _publish_exit_observation(
    cfg: RootConfig, attempt_id: str, return_code: int, *, task_id: str | None = None
) -> None:
    """Persist the runner's immutable exit result with bounded lookup identity."""
    observation = {
        "protocol_version": LOCAL_PROCESS_PROTOCOL_VERSION,
        "attempt_id": attempt_id,
        "observed_exit_code": return_code,
        "observed_at": utc_now(),
    }
    if task_id is not None:
        observation["task_id"] = task_id
    atomic_replace(
        observation_path(cfg, attempt_id),
        {"exit_observation": observation},
    )


def run_attempt(
    cfg: RootConfig,
    task_id: str,
    attempt_id: str,
    fencing_token: int,
    launch_id: str,
    popen_factory=subprocess.Popen,
    poll_interval: float = 0.5,
) -> int:
    """Start and observe a process without participating in execution authority."""
    del poll_interval
    task = load_task(cfg, task_id)
    claim = task.claim_control.get("active_claim") or {}
    if not _matches_launch_claim(claim, attempt_id, fencing_token, launch_id, cfg.machine_name):
        raise RuntimeError("Attempt is not authorized to launch.")
    number = claim.get("attempt_number")
    require_launch_responsibility(cfg, task_id, attempt_id, number)
    with authority_locks(cfg, task):
        task = load_task(cfg, task_id)
        attempt = AttemptRecord.from_dict(read_json(attempt_path(cfg.shared_root, task_id, number)))
        claim = task.claim_control.get("active_claim") or {}
        if (
            attempt.task_id != task_id
            or attempt.attempt_id != attempt_id
            or attempt.current_fencing_token != fencing_token
            or attempt.phase != "starting"
            or attempt.authorization.get("launch_id") != launch_id
            or attempt.attempt_number != number
            or not _matches_launch_claim(claim, attempt_id, fencing_token, launch_id, cfg.machine_name)
        ):
            raise RuntimeError("Attempt is not authorized to launch.")
        _publish_launch_intent(cfg, attempt, task)

    environment = os.environ.copy()
    # Never let a nested submission inherit another Attempt's channel.
    for name in (
        "QEXP_PROGRESS_PATH",
        "QEXP_PROGRESS_V2_PATH",
        "QEXP_PROGRESS_V3_PATH",
        "QEXP_PROGRESS_FD",
        "QEXP_PROGRESS_INTERVAL_SECONDS",
        "QEXP_PROGRESS_DETAIL",
    ):
        environment.pop(name, None)

    # Resolve policy and provision progress after releasing launch authority locks.
    progress_path = None
    try:
        progress_policy = resolve_progress_policy(cfg)
        interval_seconds = progress_policy["interval_seconds"]
        progress_interval = canonical_interval_seconds(interval_seconds)
        progress_path = prepare_progress_v3_channel(
            cfg,
            task,
            attempt,
            wrapper_start_time_ticks=_process_start_time_ticks(os.getpid()),
            interval_seconds=interval_seconds,
        )
    except Exception:
        pass
    qexp_env: dict[str, str] = {
        "QEXP_TASK_ID": task.task_id,
        "QEXP_GROUP_NAME": task.group_name or "",
        "QEXP_ATTEMPT_NUMBER": str(attempt.attempt_number),
    }
    if progress_path is not None:
        if diagnostic_reason := progress_policy.get("diagnostic_reason"):
            record_progress_diagnostic(cfg, attempt.attempt_id, diagnostic_reason)
        has_live_progress_detail = False
        try:
            # The executor records malformed or historical selection diagnostics;
            # a stalled optional Operation read must not delay the child launch.
            has_live_progress_detail = _read_live_progress_bounded(cfg, task_id)
        except Exception:
            pass
        qexp_env["QEXP_PROGRESS_V3_PATH"] = progress_path
        qexp_env["QEXP_PROGRESS_INTERVAL_SECONDS"] = progress_interval
        qexp_env["QEXP_PROGRESS_DETAIL"] = "1" if has_live_progress_detail else "0"
    if task.spec.is_cpu_only:
        qexp_env["CUDA_VISIBLE_DEVICES"] = ""
    elif attempt.assigned_gpus:
        qexp_env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, attempt.assigned_gpus))

    base_env = restore_agent_original_env(environment)
    fail_closed_reason: str | None = None
    try:
        resolved_child_env = _resolve_attempt_child_env(cfg, task, base_env=base_env, qexp_env=qexp_env)
    except (TaskEnvError, OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        fail_closed_reason = _redacted_task_env_reason(exc)
        guardian_env = dict(environment)
    else:
        guardian_env = dict(resolved_child_env)
        for target_var, marker in (
            ("PYTHONPATH", QEXP_GUARDIAN_TARGET_PYTHONPATH),
            ("PYTHONFAULTHANDLER", QEXP_GUARDIAN_TARGET_PYTHONFAULTHANDLER),
        ):
            guardian_env[marker] = (
                resolved_child_env[target_var] if target_var in resolved_child_env else QEXP_GUARDIAN_TARGET_UNSET
            )
            if target_var in environment:
                guardian_env[target_var] = environment[target_var]
            else:
                guardian_env.pop(target_var, None)

    log_path = shared_attempt_log_path(cfg, task_id, attempt_id)
    with log_path.open("ab") as log:
        if fail_closed_reason is not None:
            guardian_command = [
                sys.executable,
                "-m",
                "qqtools.plugins.qexp.runner",
                "--guardian",
                "--parent-pid",
                str(os.getpid()),
                "--fail-closed",
                fail_closed_reason,
            ]
        else:
            guardian_command = [
                sys.executable,
                "-m",
                "qqtools.plugins.qexp.runner",
                "--guardian",
                "--parent-pid",
                str(os.getpid()),
                "--",
                *task.spec.command,
            ]
        child = popen_factory(
            guardian_command,
            cwd=task.spec.working_directory,
            env=guardian_env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        _publish_registration(cfg, attempt, task, child)
        return_code = child.wait()
    _publish_exit_observation(cfg, attempt_id, return_code, task_id=task_id)
    return return_code


def _matches_launch_claim(
    claim: object, attempt_id: str, fencing_token: int, launch_id: str, machine_name: str
) -> bool:
    return claim_matches_launch_envelope(
        claim,
        attempt_id=attempt_id,
        fencing_token=fencing_token,
        launch_id=launch_id,
        machine_name=machine_name,
    )


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--guardian":
        if len(argv) < 4 or argv[1] != "--parent-pid":
            raise RuntimeError("qexp guardian requires its runner parent PID")
        try:
            expected_parent_pid = int(argv[2])
        except ValueError as exc:
            raise RuntimeError("qexp guardian parent PID must be an integer") from exc
        command = argv[3:]
        if len(command) >= 2 and command[0] == "--fail-closed":
            return _run_guardian_fail_closed(command[1], expected_parent_pid)
        if command[:1] == ["--"]:
            command = command[1:]
        if not command:
            raise RuntimeError("qexp guardian requires a training command")
        return _run_guardian(command, expected_parent_pid)
    parser = argparse.ArgumentParser(description="qexp Attempt runner")
    parser.add_argument("--shared-root", required=True)
    parser.add_argument("--machine", required=True)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--attempt-id", required=True)
    parser.add_argument("--fencing-token", required=True, type=int)
    parser.add_argument("--launch-id", required=True)
    parser.add_argument("--runtime-root")
    args = parser.parse_args(argv)
    cfg = load_root_config(args.shared_root, args.machine, args.runtime_root, require_initialized=True)
    return run_attempt(cfg, args.task_id, args.attempt_id, args.fencing_token, args.launch_id)


if __name__ == "__main__":
    raise SystemExit(main())
