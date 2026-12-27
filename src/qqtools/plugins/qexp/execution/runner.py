"""Detached runner executing the zero-nested-lock bilateral launch sequence.

Pure runner leaf: imports only stdlib, ``.._pkg``, L0 ``kernel/``, L0 ``storage/``,
and sibling runner-leaf modules (zero ``machine/``, ``project/``, ``isolation/``,
``projections/``, ``agent/``, or ``app/`` imports).
"""

from __future__ import annotations

import errno
import os
import re
import secrets
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Final, Literal, TypeAlias

from .._pkg import module_path
from ..kernel import ConsumeLaunchStatus, LaunchClaimant, Nonce, ProcessIdentity, ReasonRef, ValidationError
from ..storage.codec import canonical_json_bytes
from ..storage.errors import InvalidFileTypeError, RecordSizeError, StrictJsonError, SymlinkRejectedError
from ..storage.locks import assert_lock_stack_empty
from ..storage.os_env import observe_process_identity
from .env import GUARDIAN_TARGET_ENV_PREFIX, encode_guardian_target_env, resolve_task_env
from .errors import (
    AlreadyClaimedByOtherError,
    EvidenceCorruptError,
    ExecutionError,
    ExecutionReasonCode,
    LaunchGateError,
    TaskEnvResolutionError,
)
from .evidence import (
    LAUNCH_SPAWN_FAILED_FILENAME,
    ExitRecord,
    IntentPendingRecord,
    LaunchAbortedRecord,
    LaunchIntentRecord,
    RegistrationRecord,
    attempt_evidence_dir,
    launch_spawn_failed_path,
    write_exit,
    write_registration,
)
from .guardian import EX_CONFIG
from .launch_gate import claim_intent_pending, commit_launch_intent, seal_launch_aborted
from .process_probe import current_process_identity_parts
from .runner_port import LaunchExecutionPayload, RunnerClaimantSeed, RunnerLaunchGatePort

RunnerOutcomeStatus: TypeAlias = Literal[
    "completed",
    "fail_closed",
    "already_claimed",
    "revoked",
    "already_consumed",
    "unknown_consume",
    "launch_aborted",
]

GuardianCommandBuilder: TypeAlias = Callable[[Sequence[str], int, str | None], Sequence[str]]

_MAX_REASON_CHARS: Final[int] = 512
_ORPHAN_REAP_TIMEOUT_SECONDS: Final[float] = 5.0
_ORPHAN_REAP_POLL_SECONDS: Final[float] = 0.01
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]+")
_LOG_OPEN_FLAGS: Final[int] = (
    os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
)


@dataclass(frozen=True, slots=True)
class RunnerRunOutcome:
    """Structured terminal outcome of one ``run_attempt`` invocation."""

    status: RunnerOutcomeStatus
    exit_code: int
    runner_nonce: Nonce
    registration_written: bool = False
    exit_written: bool = False
    reason: ReasonRef | None = None


def _reap_process_group_orphans(pgid: int, *, timeout_s: float = _ORPHAN_REAP_TIMEOUT_SECONDS) -> None:
    """Reap adopted descendants left in ``pgid`` after ``guardian`` exits (e.g. ``SIGKILL``)."""
    if pgid <= 0:
        return
    deadline = time.monotonic() + max(0.0, timeout_s)
    while True:
        try:
            pid, _status = os.waitpid(-pgid, os.WNOHANG)
        except InterruptedError:
            if time.monotonic() >= deadline:
                return
            continue
        except ChildProcessError:
            return
        except OSError:
            return
        now = time.monotonic()
        if now >= deadline:
            return
        if pid > 0:
            continue
        remaining = deadline - now
        try:
            time.sleep(min(_ORPHAN_REAP_POLL_SECONDS, remaining))
        except InterruptedError:
            if time.monotonic() >= deadline:
                return


def _write_spawn_failed_evidence(
    *,
    machine_root: Path,
    payload: LaunchExecutionPayload,
    runner_nonce: Nonce,
    wrapper_pid: int,
    wrapper_start_ticks: int,
    exc: OSError,
    observed_at: str,
) -> Path:
    """Persist immutable spawn-failure evidence when guardian ``Popen()`` fails with ``OSError``."""
    target = launch_spawn_failed_path(machine_root, payload.project_id, payload.attempt_id)
    ev_dir = target.parent
    ev_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "schema_version": 2,
        "kind": "launch_spawn_failed",
        "project_id": payload.project_id.value,
        "task_id": payload.task_id.value,
        "attempt_id": payload.attempt_id.value,
        "attempt_number": payload.attempt_number,
        "acquisition_id": payload.acquisition_id.value,
        "fencing_token": payload.fencing_token.value,
        "launch_id": payload.launch_id.value,
        "runner_nonce": runner_nonce.value,
        "wrapper_pid": wrapper_pid,
        "wrapper_start_ticks": wrapper_start_ticks,
        "observed_exit_code": _spawn_failure_exit_code(exc),
        "errno": exc.errno,
        "error_message": _sanitize_reason(str(exc)),
        "created_at": observed_at,
    }
    raw = canonical_json_bytes(record, record_type="launch_spawn_failed")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(target, flags, 0o644)
    try:
        view = memoryview(raw)
        written = 0
        while written < len(view):
            written += os.write(fd, view[written:])
        os.fsync(fd)
    finally:
        os.close(fd)
    dir_fd = os.open(ev_dir, os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_CLOEXEC", 0))
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)
    return target


def _default_now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _spawn_failure_exit_code(exc: OSError) -> int:
    if exc.errno == errno.ENOENT:
        return 127
    if exc.errno in (errno.EACCES, errno.EPERM):
        return 126
    return getattr(os, "EX_OSERR", 71)


def _default_guardian_command(
    command: Sequence[str],
    expected_runner_pid: int,
    fail_closed_reason: str | None,
    *,
    child_env_fd: int | None = None,
    working_directory: str | None = None,
) -> Sequence[str]:
    src_root = str(Path(__file__).parents[4])
    bootstrap = (
        f"import sys; sys.path.insert(0, {src_root!r}); "
        f"from {module_path('execution.guardian')} import main; "
        "raise SystemExit(main())"
    )
    # Run the default guardian in isolated mode (-I) so inherited training
    # PYTHON* variables never break guardian bootstrap. Target env is delivered
    # verbatim to the training child via --child-env-fd.
    argv: list[str] = [
        sys.executable,
        "-I",
        "-c",
        bootstrap,
        "--expected-runner-pid",
        str(expected_runner_pid),
    ]
    if fail_closed_reason is not None:
        argv.append(f"--fail-closed={fail_closed_reason}")
    else:
        if child_env_fd is not None:
            argv.extend(("--child-env-fd", str(child_env_fd)))
        if working_directory is not None:
            argv.extend(("--working-directory", working_directory))
        argv.append("--")
        argv.extend(command)
    return argv


def _sanitize_reason(reason: str) -> str:
    cleaned = _CONTROL_CHAR_RE.sub(" ", reason).strip()
    if not cleaned:
        return "task_env_invalid"
    if len(cleaned) > _MAX_REASON_CHARS:
        return f"{cleaned[: _MAX_REASON_CHARS - 3]}..."
    return cleaned


def _validate_guardian_argv(raw_argv: Sequence[str]) -> tuple[str, ...]:
    if isinstance(raw_argv, (str, bytes)) or not isinstance(raw_argv, Sequence) or not raw_argv:
        raise ExecutionError(
            ExecutionReasonCode.FAIL_CLOSED_GUARDIAN.value,
            "guardian_command_builder must return a non-empty sequence of strings",
            reason=ExecutionReasonCode.FAIL_CLOSED_GUARDIAN.to_ref(),
        )
    parts: list[str] = []
    for idx, part in enumerate(raw_argv):
        if type(part) is not str or "\x00" in part:
            raise ExecutionError(
                ExecutionReasonCode.FAIL_CLOSED_GUARDIAN.value,
                f"guardian_argv[{idx}] must be a str without NUL bytes",
                reason=ExecutionReasonCode.FAIL_CLOSED_GUARDIAN.to_ref(),
            )
        parts.append(part)
    if not parts[0]:
        raise ExecutionError(
            ExecutionReasonCode.FAIL_CLOSED_GUARDIAN.value,
            "guardian_argv[0] must not be empty",
            reason=ExecutionReasonCode.FAIL_CLOSED_GUARDIAN.to_ref(),
        )
    return tuple(parts)


def _open_shared_log(log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    return os.open(log_path, _LOG_OPEN_FLAGS, 0o644)


def _ensure_fd_above_stdio(fd: int) -> int:
    """Return a descriptor > 2 referring to the same open file description, closing ``fd`` if moved."""
    if fd > 2:
        return fd
    stashed: list[int] = [fd]
    try:
        while True:
            candidate = os.dup(fd)
            if candidate > 2:
                return candidate
            stashed.append(candidate)
    finally:
        for old_fd in stashed:
            try:
                os.close(old_fd)
            except OSError:
                pass


def _build_guardian_proc_env(
    base_env: Mapping[str, str],
    encoded_target_env: Mapping[str, str] | None,
    *,
    strip_python_env: bool = False,
) -> dict[str, str]:
    guardian_env = {
        key: value
        for key, value in base_env.items()
        if not key.startswith(GUARDIAN_TARGET_ENV_PREFIX) and (not strip_python_env or not key.startswith("PYTHON"))
    }
    if encoded_target_env is not None:
        guardian_env.update(encoded_target_env)
    return guardian_env


def _resolve_target_env_or_fail_closed(
    *,
    seed: RunnerClaimantSeed,
    payload: LaunchExecutionPayload,
    gate_port: RunnerLaunchGatePort,
    wrapper_start_ticks: int,
    effective_base_env: Mapping[str, str],
) -> tuple[dict[str, str] | None, dict[str, str] | None, str | None]:
    try:
        task_env_doc = (
            gate_port.load_task_env(payload.task_id, payload.submission_op_id)
            if payload.submission_op_id is not None
            else None
        )
        progress_env = gate_port.prepare_progress_env(payload, wrapper_start_ticks=wrapper_start_ticks)
        target_env = resolve_task_env(
            task_env_doc,
            base_env=effective_base_env,
            assigned_gpus=payload.assigned_gpus,
            is_cpu_only=payload.is_cpu_only,
            progress_env=progress_env,
            task_id=payload.task_id.value,
            group_name=None if payload.group_name is None else payload.group_name.value,
            attempt_number=payload.attempt_number,
            executing_runtime_id=seed.runtime_id.value,
        )
        encoded_target_env = encode_guardian_target_env(target_env)
        return target_env, encoded_target_env, None
    except (
        TaskEnvResolutionError,
        StrictJsonError,
        RecordSizeError,
        SymlinkRejectedError,
        InvalidFileTypeError,
        EvidenceCorruptError,
        ValueError,
        TypeError,
        OSError,
    ) as exc:
        return None, None, _sanitize_reason(f"task_env_error:{type(exc).__name__}")


def _verify_first_granted(
    *,
    seed: RunnerClaimantSeed,
    claimant: LaunchClaimant,
    granted_claimant: LaunchClaimant | None,
    payload: LaunchExecutionPayload | None,
    winner_proof: Mapping[str, object] | None,
) -> tuple[LaunchExecutionPayload, Mapping[str, object]]:
    if granted_claimant is None or payload is None or winner_proof is None:
        raise LaunchGateError(
            "incomplete_first_granted",
            "first_granted consume result missing claimant, payload, or winner_proof",
        )
    if granted_claimant != claimant:
        raise AlreadyClaimedByOtherError(
            message="consume_launch first_granted claimant does not match local runner claimant",
        )
    if (
        payload.project_id != seed.project_id
        or payload.task_id != seed.task_id
        or payload.attempt_id != seed.attempt_id
        or payload.attempt_number != seed.attempt_number
        or payload.acquisition_id != seed.acquisition_id
        or payload.fencing_token != seed.fencing_token
        or payload.launch_id != seed.launch_id
    ):
        raise LaunchGateError(
            "first_granted_payload_mismatch",
            "first_granted payload does not match runner claimant seed",
        )
    return payload, winner_proof


def _observe_spawned_guardian_identity(
    *,
    guardian_pid: int,
    host_id: object,
    boot_id: object,
    pid_ns: int,
    wrapper_pid: int,
    wrapper_start_ticks: int,
) -> ProcessIdentity:
    observed = observe_process_identity(guardian_pid)
    if observed.state != "present" or observed.stat is None:
        raise ExecutionError(
            ExecutionReasonCode.PROBE_UNKNOWN.value,
            f"failed to observe spawned guardian identity for pid={guardian_pid}: {observed.state} ({observed.reason})",
            reason=ExecutionReasonCode.PROBE_UNKNOWN.to_ref(),
        )
    if observed.stat.pgrp != guardian_pid:
        raise ExecutionError(
            ExecutionReasonCode.IDENTITY_MISMATCH.value,
            f"spawned guardian pid={guardian_pid} is not process group leader (pgrp={observed.stat.pgrp})",
            reason=ExecutionReasonCode.IDENTITY_MISMATCH.to_ref(),
        )
    return ProcessIdentity(
        host_id=host_id,  # type: ignore[arg-type]
        boot_id=boot_id,  # type: ignore[arg-type]
        pid_ns=pid_ns,
        wrapper_pid=wrapper_pid,
        wrapper_start_ticks=wrapper_start_ticks,
        process_group_id=guardian_pid,
        process_group_start_ticks=observed.stat.start_time_ticks,
    )


def run_attempt(
    *,
    machine_root: Path,
    seed: RunnerClaimantSeed,
    gate_port: RunnerLaunchGatePort,
    runner_nonce: Nonce | None = None,
    guardian_command_builder: GuardianCommandBuilder | None = None,
    now_utc_fn: Callable[[], str] | None = None,
    base_env: Mapping[str, str] | None = None,
) -> RunnerRunOutcome:
    """Execute one detached runner launch sequence with zero cross-authority lock nesting."""
    if not isinstance(machine_root, Path):
        raise ValidationError(
            "invalid_machine_root",
            f"machine_root must be a Path, got {type(machine_root).__name__}.",
        )
    if type(seed) is not RunnerClaimantSeed:
        raise ValidationError(
            "type_mismatch",
            f"seed must be a RunnerClaimantSeed, got {type(seed).__name__}.",
        )
    if runner_nonce is not None and type(runner_nonce) is not Nonce:
        raise ValidationError(
            "type_mismatch",
            f"runner_nonce must be a Nonce or None, got {type(runner_nonce).__name__}.",
        )

    effective_nonce = Nonce(secrets.token_hex(16)) if runner_nonce is None else runner_nonce
    now_fn = _default_now_utc if now_utc_fn is None else now_utc_fn
    effective_base_env = os.environ if base_env is None else base_env

    # 1. Capture wrapper OS identity and build 13-field LaunchClaimant.
    host_id, boot_id, pid_ns, wrapper_pid, wrapper_start_ticks = current_process_identity_parts()
    claimant = LaunchClaimant(
        runtime_id=seed.runtime_id,
        project_id=seed.project_id,
        binding_gen=seed.binding_gen,
        acquisition_id=seed.acquisition_id,
        attempt_id=seed.attempt_id,
        fencing_token=seed.fencing_token,
        launch_id=seed.launch_id,
        runner_nonce=effective_nonce,
        host_id=host_id,
        boot_id=boot_id,
        pid_ns=pid_ns,
        wrapper_pid=wrapper_pid,
        wrapper_start_ticks=wrapper_start_ticks,
    )

    # 2. Exclusively claim intent_pending.json under LAUNCH_GATE(50) and release immediately.
    pending_record = IntentPendingRecord(
        task_id=seed.task_id,
        attempt_number=seed.attempt_number,
        claimant=claimant,
        created_at=now_fn(),
    )
    try:
        claim_intent_pending(machine_root=machine_root, record=pending_record)
    except AlreadyClaimedByOtherError:
        return RunnerRunOutcome(
            status="already_claimed",
            exit_code=0,
            runner_nonce=effective_nonce,
            registration_written=False,
            exit_written=False,
            reason=ExecutionReasonCode.ALREADY_CLAIMED_BY_OTHER.to_ref(),
        )
    except LaunchGateError as exc:
        if exc.code == ExecutionReasonCode.LAUNCH_ABORTED.value:
            return RunnerRunOutcome(
                status="launch_aborted",
                exit_code=0,
                runner_nonce=effective_nonce,
                registration_written=False,
                exit_written=False,
                reason=ExecutionReasonCode.LAUNCH_ABORTED.to_ref() if exc.reason is None else exc.reason,
            )
        raise

    # 3. Hard assertion: ZERO local locks held before calling the shared launch gate.
    assert_lock_stack_empty()

    # 4. Consume shared launch gate once.
    consume_res = gate_port.consume_launch(claimant)
    if consume_res.status is ConsumeLaunchStatus.REVOKED:
        cause = (
            f"revoked:{consume_res.reason.namespace}:{consume_res.reason.code}"
            if consume_res.reason is not None
            else "launch_revoked"
        )
        aborted_record = LaunchAbortedRecord(
            status="REVOKED",
            project_id=seed.project_id,
            task_id=seed.task_id,
            attempt_id=seed.attempt_id,
            acquisition_id=seed.acquisition_id,
            fencing_token=seed.fencing_token,
            launch_id=seed.launch_id,
            runner_nonce=effective_nonce,
            cause=cause,
            revocation_proof=consume_res.revocation_proof,
            sealed_by_instance_id=None,
            created_at=now_fn(),
        )
        seal_launch_aborted(machine_root=machine_root, record=aborted_record)
        return RunnerRunOutcome(
            status="revoked",
            exit_code=0,
            runner_nonce=effective_nonce,
            registration_written=False,
            exit_written=False,
            reason=ExecutionReasonCode.LAUNCH_ABORTED.to_ref() if consume_res.reason is None else consume_res.reason,
        )

    if consume_res.status is ConsumeLaunchStatus.ALREADY_CONSUMED:
        return RunnerRunOutcome(
            status="already_consumed",
            exit_code=0,
            runner_nonce=effective_nonce,
            registration_written=False,
            exit_written=False,
            reason=consume_res.reason,
        )

    if consume_res.status is ConsumeLaunchStatus.UNKNOWN:
        return RunnerRunOutcome(
            status="unknown_consume",
            exit_code=1,
            runner_nonce=effective_nonce,
            registration_written=False,
            exit_written=False,
            reason=consume_res.reason,
        )

    payload, winner_proof = _verify_first_granted(
        seed=seed,
        claimant=claimant,
        granted_claimant=consume_res.claimant,
        payload=consume_res.payload,
        winner_proof=consume_res.winner_proof,
    )

    # 5. Commit intent.json under LAUNCH_GATE(50) (mutually exclusive with launch_aborted.json).
    intent_record = LaunchIntentRecord(
        claimant=claimant,
        task_id=payload.task_id,
        attempt_number=payload.attempt_number,
        assigned_gpus=payload.assigned_gpus,
        is_cpu_only=payload.is_cpu_only,
        command=payload.command,
        working_directory=payload.working_directory,
        consume_winner_proof=winner_proof,
        created_at=now_fn(),
    )
    try:
        commit_launch_intent(machine_root=machine_root, record=intent_record)
    except LaunchGateError as exc:
        if exc.code == ExecutionReasonCode.LAUNCH_ABORTED.value:
            return RunnerRunOutcome(
                status="launch_aborted",
                exit_code=0,
                runner_nonce=effective_nonce,
                registration_written=False,
                exit_written=False,
                reason=ExecutionReasonCode.LAUNCH_ABORTED.to_ref() if exc.reason is None else exc.reason,
            )
        raise

    # 6. Outside all locks: load and resolve task_env (errors route to guardian --fail-closed).
    assert_lock_stack_empty()
    target_env, encoded_target_env, fail_closed_reason = _resolve_target_env_or_fail_closed(
        seed=seed,
        payload=payload,
        gate_port=gate_port,
        wrapper_start_ticks=wrapper_start_ticks,
        effective_base_env=effective_base_env,
    )

    # 7. Open shared log safely (symlink/IO failure on normal launch also routes to --fail-closed).
    use_default_guardian = guardian_command_builder is None
    log_fd: int | None = None
    child_env_fd: int | None = None
    try:
        try:
            log_fd = _ensure_fd_above_stdio(_open_shared_log(payload.shared_log_path))
        except OSError as exc:
            if fail_closed_reason is None:
                target_env = None
                encoded_target_env = None
                fail_closed_reason = _sanitize_reason(f"shared_log_open_failed: {exc}")

        if use_default_guardian and fail_closed_reason is None and target_env is not None:
            try:
                raw_target_env = canonical_json_bytes(target_env, record_type="guardian_child_env")
                with tempfile.TemporaryFile() as env_tmp:
                    env_tmp.write(raw_target_env)
                    env_tmp.flush()
                    raw_env_fd = env_tmp.fileno()
                    os.lseek(raw_env_fd, 0, os.SEEK_SET)
                    child_env_fd = _ensure_fd_above_stdio(os.dup(raw_env_fd))
            except (StrictJsonError, OSError) as exc:
                if child_env_fd is not None:
                    os.close(child_env_fd)
                    child_env_fd = None
                target_env = None
                encoded_target_env = None
                fail_closed_reason = _sanitize_reason(f"task_env_error:{type(exc).__name__}")

        runtime_dir = attempt_evidence_dir(machine_root, payload.project_id, payload.attempt_id)
        guardian_cwd: str | Path | None = runtime_dir
        if use_default_guardian:
            guardian_argv = _validate_guardian_argv(
                _default_guardian_command(
                    payload.command,
                    wrapper_pid,
                    fail_closed_reason,
                    child_env_fd=child_env_fd,
                    working_directory=None if fail_closed_reason is not None else payload.working_directory,
                )
            )
            guardian_proc_env = _build_guardian_proc_env(
                effective_base_env,
                None,
                strip_python_env=True,
            )
            pass_fds: tuple[int, ...] = () if child_env_fd is None else (child_env_fd,)
        else:
            assert guardian_command_builder is not None
            guardian_argv = _validate_guardian_argv(
                guardian_command_builder(payload.command, wrapper_pid, fail_closed_reason)
            )
            sep_idx = guardian_argv.index("--") if "--" in guardian_argv else None
            guardian_prefix = guardian_argv[:sep_idx] if sep_idx is not None else guardian_argv
            has_guardian_flag = "--guardian" in guardian_prefix
            has_wd_flag = any(
                arg == "--working-directory" or arg.startswith("--working-directory=") for arg in guardian_prefix
            )
            if fail_closed_reason is None and has_guardian_flag and sep_idx is not None and not has_wd_flag:
                guardian_argv = (
                    *guardian_prefix,
                    "--working-directory",
                    payload.working_directory,
                    *guardian_argv[sep_idx:],
                )
            elif fail_closed_reason is not None:
                guardian_cwd = None
            else:
                guardian_cwd = payload.working_directory if not has_guardian_flag else runtime_dir
            guardian_proc_env = _build_guardian_proc_env(
                effective_base_env,
                encoded_target_env,
                strip_python_env=False,
            )
            pass_fds = ()

        stdio_target: int = subprocess.DEVNULL if log_fd is None else log_fd

        process_created_at = now_fn()
        try:
            guardian_proc = subprocess.Popen(
                guardian_argv,
                env=guardian_proc_env,
                cwd=guardian_cwd,
                stdin=subprocess.DEVNULL,
                stdout=stdio_target,
                stderr=stdio_target,
                start_new_session=True,
                close_fds=True,
                pass_fds=pass_fds,
            )
        except OSError as exc:
            # Persist explicit immutable spawn-failure evidence so reconciliation
            # closes the consumed attempt directly from LAUNCH_INTENT as failed
            # without fabricating a guardian registration or passing through MarkLive.
            try:
                _write_spawn_failed_evidence(
                    machine_root=machine_root,
                    payload=payload,
                    runner_nonce=effective_nonce,
                    wrapper_pid=wrapper_pid,
                    wrapper_start_ticks=wrapper_start_ticks,
                    exc=exc,
                    observed_at=now_fn(),
                )
            except (OSError, StrictJsonError) as write_exc:
                sys.stderr.write(
                    f"qexp-runner: failed to persist {LAUNCH_SPAWN_FAILED_FILENAME}: {_sanitize_reason(str(write_exc))}\n"
                )
                sys.stderr.flush()
                raise RuntimeError(
                    f"guardian spawn failed ({exc}) and failed to persist spawn-failure evidence ({write_exc})"
                ) from write_exc
            raise
    finally:
        if child_env_fd is not None:
            os.close(child_env_fd)
        if log_fd is not None:
            os.close(log_fd)

    try:
        process_identity = _observe_spawned_guardian_identity(
            guardian_pid=guardian_proc.pid,
            host_id=host_id,
            boot_id=boot_id,
            pid_ns=pid_ns,
            wrapper_pid=wrapper_pid,
            wrapper_start_ticks=wrapper_start_ticks,
        )
        registration_record = RegistrationRecord(
            project_id=payload.project_id,
            task_id=payload.task_id,
            attempt_id=payload.attempt_id,
            attempt_number=payload.attempt_number,
            acquisition_id=payload.acquisition_id,
            fencing_token=payload.fencing_token,
            launch_id=payload.launch_id,
            runner_nonce=effective_nonce,
            machine_name=payload.machine_name,
            process_identity=process_identity,
            assigned_gpus=payload.assigned_gpus,
            is_cpu_only=payload.is_cpu_only,
            command=payload.command,
            working_directory=payload.working_directory,
            process_created_at=process_created_at,
            created_at=now_fn(),
        )
        write_registration(machine_root, registration_record)
    except BaseException:
        # If guardian already exited before registration finished, reap it and any pgid orphans;
        # if guardian is still alive, exit promptly so PR_SET_PDEATHSIG(SIGUSR1) terminates pgid.
        if guardian_proc.poll() is not None:
            _reap_process_group_orphans(guardian_proc.pid)
        raise

    # 8. Wait for guardian exit, reap any adopted pgid orphans, and persist immutable exit.json.
    raw_rc = guardian_proc.wait()
    _reap_process_group_orphans(guardian_proc.pid)
    if raw_rc < 0:
        sig: int | None = abs(raw_rc)
        observed_exit_code = 128 + sig
    else:
        sig = None
        observed_exit_code = raw_rc

    exit_record = ExitRecord(
        project_id=payload.project_id,
        task_id=payload.task_id,
        attempt_id=payload.attempt_id,
        attempt_number=payload.attempt_number,
        acquisition_id=payload.acquisition_id,
        fencing_token=payload.fencing_token,
        launch_id=payload.launch_id,
        runner_nonce=effective_nonce,
        process_identity=process_identity,
        observed_exit_code=observed_exit_code,
        signal=sig,
        observed_at=now_fn(),
    )
    write_exit(machine_root, exit_record)

    if fail_closed_reason is not None and observed_exit_code != EX_CONFIG:
        raise ExecutionError(
            "guardian_bootstrap_failed",
            f"guardian failed to confirm EX_CONFIG ({EX_CONFIG}) for fail-closed launch "
            f"(observed_exit_code={observed_exit_code}, signal={sig})",
            reason=ExecutionReasonCode.FAIL_CLOSED_GUARDIAN.to_ref(),
            details={
                "observed_exit_code": observed_exit_code,
                "signal": sig,
                "fail_closed_confirmed": False,
            },
        )

    return RunnerRunOutcome(
        status="fail_closed" if fail_closed_reason is not None else "completed",
        exit_code=observed_exit_code,
        runner_nonce=effective_nonce,
        registration_written=True,
        exit_written=True,
        reason=ExecutionReasonCode.FAIL_CLOSED_GUARDIAN.to_ref() if fail_closed_reason is not None else None,
    )


__all__ = (
    "GuardianCommandBuilder",
    "RunnerOutcomeStatus",
    "RunnerRunOutcome",
    "run_attempt",
)
