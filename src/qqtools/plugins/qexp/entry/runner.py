"""Lightweight detached runner and ``--guardian`` process entrypoint.

``--guardian`` short-path loads only ``storage``, ``kernel``, and
``execution.{errors,env,guardian}`` (zero ``project.*`` modules in ``sys.modules``).
Normal mode imports only narrow symbols from ``project.{store,layout,config}``.
"""

from __future__ import annotations

import argparse
import contextvars
import os
import posixpath
import stat
import sys
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from ..execution.errors import ExecutionError, ExecutionReasonCode, TaskEnvResolutionError
from ..execution.guardian import main as guardian_main

_PROGRESS_POLICY_BUDGET_SECONDS: Final[float] = 0.1
_REQUIRED_RUNNER_FLAGS: Final[tuple[str, ...]] = (
    "--shared-root",
    "--runtime-root",
    "--runtime-id",
    "--project-id",
    "--binding-gen",
    "--acquisition-id",
    "--task-id",
    "--attempt-id",
    "--launch-id",
)

__all__ = ("ProjectRunnerLaunchGatePort", "build_guardian_argv", "build_runner_argv", "main")


def _corrupt(message: str) -> ExecutionError:
    return ExecutionError(
        ExecutionReasonCode.EVIDENCE_CORRUPT.value, message, reason=ExecutionReasonCode.EVIDENCE_CORRUPT.to_ref()
    )


def _lexical_abs(raw: Path | str) -> Path:
    text = os.fspath(raw)
    joined = text if os.path.isabs(text) else os.path.join(os.getcwd(), text)
    norm = posixpath.normpath(joined)
    return Path(norm[1:] if norm.startswith("//") and not norm.startswith("///") else norm)


def _non_swallowed_errors() -> tuple[type[BaseException], ...]:
    from ..storage import errors as se

    return (
        se.LockOrderViolationError,
        se.LockFileReplacedError,
        se.IoBoundaryViolationError,
        se.ReadOnlyViolationError,
        se.MutationFenceError,
    )


def _prepare_progress_env_bounded(
    reader: Any,
    runtime_root: Path,
    payload: Any,
    timeout_seconds: float = _PROGRESS_POLICY_BUDGET_SECONDS,
    *,
    live_progress: bool | None = None,
) -> Mapping[str, str] | None:
    from .. import kernel
    from ..execution.evidence import attempt_evidence_dir, progress_mailbox_path
    from ..storage import errors as se

    result: list[Mapping[str, str] | None] = []
    failure: list[BaseException] = []
    advisory_errors = (
        se.StrictJsonError,
        se.RecordSizeError,
        se.SymlinkRejectedError,
        se.InvalidFileTypeError,
        kernel.ValidationError,
        kernel.FailClosedError,
        OSError,
    )
    ctx = contextvars.copy_context()

    def _fetch() -> None:
        try:
            policy = reader.read_progress_policy()
            if not policy.enabled or policy.live_progress_mode == "disabled":
                result.append(None)
                return
            evidence_dir = attempt_evidence_dir(runtime_root, payload.project_id, payload.attempt_id)
            for candidate in (runtime_root, runtime_root / "evidence", evidence_dir.parent, evidence_dir):
                st = os.lstat(candidate)
                if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
                    result.append(None)
                    return
            task_live_progress = live_progress
            if task_live_progress is None:
                task_id = getattr(payload, "task_id", None)
                if task_id is None:
                    task_id = getattr(getattr(payload, "attempt_id", None), "task_id", None)
                read_task_fn = getattr(reader, "read_task", None)
                if task_id is not None and callable(read_task_fn):
                    task = read_task_fn(task_id, ensure_durable=False)
                    task_live_progress = bool(getattr(task, "live_progress", False)) if task is not None else False
                else:
                    task_live_progress = False
            mailbox = progress_mailbox_path(runtime_root, payload.project_id, payload.attempt_id)
            result.append(
                {
                    "QEXP_PROGRESS_PATH": str(mailbox),
                    "QEXP_PROGRESS_INTERVAL_SECONDS": str(policy.sample_interval_seconds),
                    "QEXP_PROGRESS_DETAIL": "1" if task_live_progress else "0",
                }
            )
        except _non_swallowed_errors() as exc:
            failure.append(exc)
        except advisory_errors:
            result.append(None)
        except BaseException as exc:
            failure.append(exc)

    thread = threading.Thread(target=ctx.run, args=(_fetch,), name="qexp-progress-env", daemon=True)
    thread.start()
    thread.join(timeout=timeout_seconds)
    if thread.is_alive():
        return None
    if failure:
        raise failure[0]
    return result[0] if result else None


def _bootstrap_argv(
    forwarded_args: Sequence[str], *, python_executable: str | None = None, src_root: Path | str | None = None
) -> tuple[str, ...]:
    from .._pkg import module_path

    exe = sys.executable if python_executable is None else python_executable
    root = Path(__file__).parents[4] if src_root is None else Path(src_root)
    bootstrap = (
        f"import sys; sys.path.insert(0, {os.fspath(root)!r}); "
        f"from {module_path('entry.runner')} import main; raise SystemExit(main())"
    )
    return (exe, "-I", "-c", bootstrap, *forwarded_args)


def build_guardian_argv(
    command: Sequence[str],
    expected_runner_pid: int,
    fail_closed_reason: str | None = None,
    *,
    child_env_fd: int | None = None,
    python_executable: str | None = None,
    src_root: Path | str | None = None,
) -> tuple[str, ...]:
    """Build an isolated ``python -I`` argv invoking ``entry.runner --guardian``."""
    forwarded = ["--guardian", "--expected-runner-pid", str(expected_runner_pid)]
    if fail_closed_reason is not None:
        forwarded.append(f"--fail-closed={fail_closed_reason}")
    else:
        if child_env_fd is not None:
            forwarded.extend(("--child-env-fd", str(child_env_fd)))
        forwarded.extend(("--", *command))
    return _bootstrap_argv(forwarded, python_executable=python_executable, src_root=src_root)


def build_runner_argv(
    *,
    shared_root: Path | str,
    runtime_root: Path | str,
    runtime_id: str,
    project_id: str,
    binding_gen: str,
    acquisition_id: str,
    task_id: str,
    attempt_id: str,
    attempt_number: int,
    fencing_token: int,
    launch_id: str,
    machine_name: str | None = None,
    working_directory: Path | str | None = None,
    python_executable: str | None = None,
    src_root: Path | str | None = None,
) -> tuple[str, ...]:
    """Build an isolated ``python -I`` argv invoking ``entry.runner`` in normal mode."""
    pairs: list[tuple[str, str]] = [
        ("--shared-root", os.fspath(shared_root)),
        ("--runtime-root", os.fspath(runtime_root)),
        ("--runtime-id", runtime_id),
        ("--project-id", project_id),
        ("--binding-gen", binding_gen),
        ("--acquisition-id", acquisition_id),
        ("--task-id", task_id),
        ("--attempt-id", attempt_id),
        ("--attempt-number", str(attempt_number)),
        ("--fencing-token", str(fencing_token)),
        ("--launch-id", launch_id),
    ]
    if machine_name is not None:
        pairs.append(("--machine-name", machine_name))
    if working_directory is not None:
        pairs.append(("--working-directory", os.fspath(working_directory)))
    forwarded = [t for k, v in pairs for t in (k, v)]
    return _bootstrap_argv(forwarded, python_executable=python_executable, src_root=src_root)


class ProjectRunnerLaunchGatePort:
    """``RunnerLaunchGatePort`` adapter backed by ``ProjectStore`` and ``ProjectTruthReader``."""

    def __init__(
        self,
        *,
        shared_root: Path,
        runtime_root: Path,
        machine_name: Any | None = None,
        working_directory_override: str | None = None,
        store: Any | None = None,
        reader: Any | None = None,
        require_class_a_for_multiwriter: bool | None = None,
    ) -> None:
        from ..project.layout import ProjectLayout
        from ..project.store import ProjectStore, ProjectTruthReader
        from ..storage.store import DurableStore

        self._shared_root = ProjectLayout(shared_root).shared_root
        self._runtime_root = _lexical_abs(runtime_root)
        self._machine_name = machine_name
        self._working_directory_override = working_directory_override
        if store is None:
            durable = DurableStore()
            effective_class_a = (
                ProjectTruthReader(self._shared_root, storage=durable).requires_class_a_multiwriter()
                if require_class_a_for_multiwriter is None
                else require_class_a_for_multiwriter
            )
            self._store = ProjectStore(
                self._shared_root,
                storage=durable,
                require_class_a_for_multiwriter=effective_class_a,
            )
        else:
            self._store = store
        self._reader = self._store.reader if reader is None else reader
        self._task_live_progress: dict[Any, bool] = {}

    def _resolve_actor_machine_name(self, claimant: Any) -> Any:
        if self._machine_name is not None:
            return self._machine_name
        from ..kernel import MachineName

        task = self._reader.read_task(claimant.attempt_id.task_id, ensure_durable=False)
        if task is not None and task.active_claim is not None:
            return task.active_claim.machine_name
        if task is not None:
            for entry in task.detached_live_attempts.hot:
                if (entry.attempt_id, entry.fencing_token, entry.launch_id, entry.acquisition_id) == (
                    claimant.attempt_id,
                    claimant.fencing_token,
                    claimant.launch_id,
                    claimant.acquisition_id,
                ):
                    return entry.machine_name
        return MachineName("unknown")

    def consume_launch(self, claimant: Any) -> Any:
        """Consume the shared launch gate once with zero local locks held."""
        from ..execution.runner_port import ConsumeLaunchResult, LaunchExecutionPayload
        from ..kernel import ConsumeLaunchStatus, Lane, PrincipalCapabilities, PrincipalKind, VerifiedActor
        from ..project.layout import validate_safe_attempt_log_path

        actor = VerifiedActor.for_principal(
            PrincipalKind.RUNNER,
            machine_name=self._resolve_actor_machine_name(claimant),
            capabilities=PrincipalCapabilities.CONSUME_LAUNCH_GATE | PrincipalCapabilities.WRITE_RUNNER_EVIDENCE,
            runtime_id=claimant.runtime_id,
            registration_generation=claimant.binding_gen,
        )
        outcome = self._store.consume_launch(claimant, actor=actor)
        if outcome.status is ConsumeLaunchStatus.REVOKED:
            return ConsumeLaunchResult(
                status=ConsumeLaunchStatus.REVOKED, revocation_proof=outcome.revocation_proof, reason=outcome.reason
            )
        if outcome.status is ConsumeLaunchStatus.ALREADY_CONSUMED:
            return ConsumeLaunchResult(status=ConsumeLaunchStatus.ALREADY_CONSUMED, claimant=outcome.winner_claimant)
        if outcome.status is ConsumeLaunchStatus.UNKNOWN:
            return ConsumeLaunchResult(status=ConsumeLaunchStatus.UNKNOWN, reason=outcome.reason)

        task = outcome.task
        if task is None or task.active_claim is None or outcome.winner_claimant is None or outcome.winner_proof is None:
            raise _corrupt("first_granted consume outcome missing task, active_claim, claimant, or winner_proof")
        self._task_live_progress[task.task_id] = bool(getattr(task, "live_progress", False))
        spec_payload = (
            self._reader.read_blob(task.spec_ref.blob_ref)
            if task.spec_ref.blob_ref is not None
            else task.spec_ref.inline_spec
        )
        raw_cmd = spec_payload.get("command") if isinstance(spec_payload, Mapping) else None
        if not isinstance(raw_cmd, Sequence) or isinstance(raw_cmd, (str, bytes)) or not raw_cmd:
            raise _corrupt(f"task {task.task_id.value} spec payload missing valid command")
        override = self._working_directory_override
        payload = LaunchExecutionPayload(
            project_id=claimant.project_id,
            task_id=task.task_id,
            attempt_id=claimant.attempt_id,
            attempt_number=claimant.attempt_id.attempt_number,
            acquisition_id=claimant.acquisition_id,
            fencing_token=claimant.fencing_token,
            launch_id=claimant.launch_id,
            machine_name=task.active_claim.machine_name,
            group_name=task.group_name,
            command=tuple(raw_cmd),
            working_directory=task.spec_ref.working_directory if override is None else override,
            assigned_gpus=task.active_claim.assigned_gpus,
            is_cpu_only=task.spec_ref.lane is Lane.CPU,
            submission_op_id=task.submission_op_id,
            shared_log_path=validate_safe_attempt_log_path(self._shared_root, task.task_id, claimant.attempt_id),
        )
        return ConsumeLaunchResult(
            status=ConsumeLaunchStatus.FIRST_GRANTED,
            claimant=outcome.winner_claimant,
            payload=payload,
            winner_proof=outcome.winner_proof,
        )

    def load_task_env(self, task_id: Any, submission_op_id: Any) -> Mapping[str, Any] | None:
        """Bridge ``ProjectTruthReader.read_task_env_record`` to the v2 canonical ``task_env_doc``."""
        del submission_op_id
        from .. import kernel, storage
        from ..storage import errors as se

        try:
            read_record = getattr(self._reader, "read_task_env_record", None)
            if callable(read_record):
                record = read_record(task_id, ensure_durable=False)
                if record is None:
                    return None
                spec = record.spec
                capture = record.capture
                submitting_runtime_id = (
                    None if capture.submitting_runtime_id is None else capture.submitting_runtime_id.value
                )
                captured_present = dict(capture.captured_present)
                captured_unset = list(capture.captured_unset)
                if record.env_digest is not None:
                    persisted_canonical: dict[str, Any] = {
                        "inherit_mode": spec.inherit_mode,
                        "explicit_env": dict(spec.explicit_env),
                    }
                    if not capture.is_empty:
                        persisted_canonical["submitting_runtime_id"] = submitting_runtime_id
                        persisted_canonical["captured_present"] = captured_present
                        persisted_canonical["captured_unset"] = captured_unset
                    expected_persisted_digest = storage.canonical_json_digest(persisted_canonical)
                    if record.env_digest.value != expected_persisted_digest:
                        raise kernel.ValidationError(
                            "task_env_digest_mismatch",
                            f"Persisted task_env env_digest mismatch: expected {expected_persisted_digest}, got {record.env_digest.value}.",
                        )
            else:
                spec = self._reader.read_task_env(task_id, ensure_durable=False)
                if spec is None:
                    return None
                submitting_runtime_id = None
                captured_present = {}
                captured_unset = []
            entry = {
                "task_id": task_id.value,
                "inherit_mode": spec.inherit_mode,
                "explicit_env": dict(spec.explicit_env),
            }
            body: dict[str, Any] = {
                "schema_version": 2,
                "submitting_runtime_id": submitting_runtime_id,
                "captured_present": captured_present,
                "captured_unset": captured_unset,
                "tasks": [entry],
            }
            return {**body, "env_digest": storage.canonical_json_digest(body)}
        except _non_swallowed_errors():
            raise
        except (
            se.StrictJsonError,
            se.RecordSizeError,
            se.SymlinkRejectedError,
            se.InvalidFileTypeError,
            se.BlobCorruptionError,
            kernel.ValidationError,
            kernel.FailClosedError,
            OSError,
            ValueError,
            TypeError,
        ) as exc:
            raise TaskEnvResolutionError(
                ExecutionReasonCode.TASK_ENV_INVALID.value,
                f"failed to load task_env for {task_id.value}: {exc}",
                reason=ExecutionReasonCode.TASK_ENV_INVALID.to_ref(),
            ) from exc

    def prepare_progress_env(self, payload: Any, *, wrapper_start_ticks: int) -> Mapping[str, str] | None:
        """Return ``QEXP_PROGRESS_*`` env entries without calling ``mkdir`` or importing ``app.progress``."""
        del wrapper_start_ticks
        cached_live = self._task_live_progress.get(getattr(payload, "task_id", None))
        return _prepare_progress_env_bounded(
            self._reader,
            self._runtime_root,
            payload,
            live_progress=cached_live,
        )


def _run_normal_mode(raw_args: Sequence[str]) -> int:
    from .. import kernel
    from ..execution.runner import run_attempt
    from ..execution.runner_port import RunnerClaimantSeed

    parser = argparse.ArgumentParser(prog="qexp-runner")
    for flag in _REQUIRED_RUNNER_FLAGS:
        parser.add_argument(flag, required=True)
    parser.add_argument("--attempt-number", type=int, required=True)
    parser.add_argument("--fencing-token", type=int, required=True)
    parser.add_argument("--machine-name", default=None)
    parser.add_argument("--working-directory", default=None)
    args = parser.parse_args(list(raw_args))

    runtime_root = _lexical_abs(args.runtime_root)
    seed = RunnerClaimantSeed(
        runtime_id=kernel.RuntimeId(args.runtime_id),
        project_id=kernel.ProjectId(args.project_id),
        binding_gen=kernel.Incarnation(args.binding_gen),
        acquisition_id=kernel.AcquisitionId(args.acquisition_id),
        task_id=kernel.TaskId(args.task_id),
        attempt_id=kernel.AttemptId.parse(args.attempt_id),
        attempt_number=args.attempt_number,
        fencing_token=kernel.FencingToken(args.fencing_token),
        launch_id=kernel.LaunchId(args.launch_id),
    )
    gate_port = ProjectRunnerLaunchGatePort(
        shared_root=Path(args.shared_root),
        runtime_root=runtime_root,
        machine_name=None if args.machine_name is None else kernel.MachineName(args.machine_name),
        working_directory_override=args.working_directory,
    )
    return run_attempt(
        machine_root=runtime_root,
        seed=seed,
        gate_port=gate_port,
        guardian_command_builder=build_guardian_argv,
    ).exit_code


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint supporting ``--guardian`` short-path and normal detached runner mode."""
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    sep = raw_argv.index("--") if "--" in raw_argv else len(raw_argv)
    if "--guardian" in raw_argv[:sep]:
        return guardian_main([arg for idx, arg in enumerate(raw_argv) if not (idx < sep and arg == "--guardian")])
    return _run_normal_mode(raw_argv)


if __name__ == "__main__":
    raise SystemExit(main())
