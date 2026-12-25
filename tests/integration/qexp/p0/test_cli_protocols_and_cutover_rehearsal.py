"""P0 adversarial protocol proofs and isolated package-rename cutover rehearsal.

Covers:
1. P0-G3-1: Two-phase ``PREPARED`` submission adversarial faults, durable-``PREPARED``
   reopen, idempotency conflicts, stale commit/abort handles, keyless reconciliation,
   and post-commit activation failure preservation (multi-task batch).
2. P0-G3-2: ``OneShotIsolatedPort`` hung subprocess ``--timeout`` for both ``wait_for_task``
   and ``drain_project(..., wait=True)`` under process-wide ``forbid_root_io_guard``,
   proving actual child start, SIGKILL, and production reap before fallback cleanup.
3. P0-G3-3: ``AgentLifecycleStore`` Rank 15 ``EXITING`` handover race with deterministic
   contention sync, thread join checks, dead-activator takeover, and real detached
   ``entry.agent`` subprocess lifecycle on persistent ``/tmp``.
4. P0-G3-4: ``AD-03`` P1-P6 end-to-end progress pipeline connecting
   ``entry/runner.py:_prepare_progress_env_bounded``, the staged 3-file stdlib SDK
   candidate, ``agent/progress_mailbox.py``, ``agent/dispatch.py:DispatchCoordinator``,
   ``entry/worker.py`` ``#12 PublishProgress``, and ``app/progress/reader.py``.
5. P0-G3-5: ``CompositeProjectionSink`` + ``LOCAL:70`` lock observation, notification
   dedup, lock-free ``send()``, isolated ``notify_test``, and post-test replay suppression.
6. ``entry.runner --guardian --help`` isolated ``python -I`` ``runpy`` smoke check.
"""

from __future__ import annotations

import gc
import io
import os
import selectors
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from qqtools.plugins.qexp import _pkg, kernel, machine, project, storage
from qqtools.plugins.qexp.agent import AgentDaemonConfig, progress_mailbox
from qqtools.plugins.qexp.agent.dispatch import DispatchCoordinator
from qqtools.plugins.qexp.agent.local_lanes import LocalCommitLane
from qqtools.plugins.qexp.agent.state import BindingRuntimeState, ReactorState
from qqtools.plugins.qexp.agent.telemetry import FaultStore
from qqtools.plugins.qexp.app.commands import activation, machine_ctl, setup_lifecycle, submission
from qqtools.plugins.qexp.app.commands.models import OperationalError
from qqtools.plugins.qexp.app.commands.task_ops import CommandStoreOptions, cancel_tasks, collect_frozen_targets
from qqtools.plugins.qexp.app.commands.wait_logs import wait_for_task
from qqtools.plugins.qexp.app.notifications import delivery as notif_delivery
from qqtools.plugins.qexp.app.notifications import store as notif_store
from qqtools.plugins.qexp.app.progress.reader import observe_task_progress, progress_snapshot_path
from qqtools.plugins.qexp.entry import agent as entry_agent
from qqtools.plugins.qexp.entry import runner as entry_runner
from qqtools.plugins.qexp.entry.worker import REGISTRY_FILENAME, REGISTRY_SCHEMA_VERSION
from qqtools.plugins.qexp.isolation import (
    BindingKey,
    EpochFenceStore,
    OperationKind,
    PooledWorkerPort,
    PortRequest,
    PublishProgressRequestPayload,
    PublishProgressResponsePayload,
)
from qqtools.plugins.qexp.isolation import oneshot as oneshot_mod
from qqtools.plugins.qexp.isolation.oneshot import OneShotIsolatedPort
from qqtools.plugins.qexp.projections.observation import ObservationIndex, ObservationQueryStore
from qqtools.plugins.qexp.projections.sink import ProjectionSinkImpl
from qqtools.plugins.qexp.storage.codec import (
    StrictJsonCodec,
    canonical_json_bytes,
    canonical_json_digest,
    decode_strict_json,
    thaw_json_value,
)
from qqtools.plugins.qexp.storage.locks import LockKey, LockMode, observe_lock_contention

pytestmark = pytest.mark.integration

_REPO_ROOT = Path(os.path.abspath(__file__)).parents[4]
_SRC_ROOT = _REPO_ROOT / "src"
_SDK_ROOT = _SRC_ROOT
_SDK_PKG = _SDK_ROOT / "qqtools" / "qexp"

_MACHINE = kernel.MachineName("gpu-g3-01")
_PROJECT_ID = kernel.ProjectId("proj-p0-g3-test")
_RUNTIME_ID = kernel.RuntimeId("c" * 64)
_REG_GEN = kernel.Incarnation("inc-g3-0001")
_INSTANCE_ID = kernel.InstanceId("0123456789abcdef0123456789abcdef")
_NOW_UTC = "2026-12-22T12:00:00Z"
_WEBHOOK = "https://open.feishu.cn/open-apis/bot/v2/hook/p0-g3-bot-token"
_CODEC = StrictJsonCodec(max_depth=16)

_AGENT_CAPS = kernel.effective_capabilities(kernel.PrincipalKind.WORKER, delegator=kernel.PrincipalKind.LIVE_AGENT)
_AGENT_ACTOR = kernel.VerifiedActor.for_principal(
    kernel.PrincipalKind.LIVE_AGENT,
    machine_name=_MACHINE,
    runtime_id=_RUNTIME_ID,
    executor_epoch=kernel.Epoch(1),
    registration_generation=_REG_GEN,
)


def _utc_now() -> str:
    return kernel.format_utc_seconds(datetime.now(timezone.utc))


def _cli_actor() -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=_MACHINE)


def _read_strict_json(path: Path, *, max_bytes: int = project.NOTIFICATION_MAX_BYTES) -> Any:
    return decode_strict_json(path.read_bytes(), max_bytes=max_bytes, record_type=path.name)


def _terminate_quietly(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=3.0)


def _spawn_sleeper() -> tuple[subprocess.Popen[bytes], int, int, kernel.BootId]:
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        scope = storage.os_env.current_process_scope()
        obs = storage.os_env.observe_process_identity(proc.pid)
        assert obs.state == "present" and obs.stat is not None
        return proc, proc.pid, obs.stat.start_time_ticks, kernel.BootId(scope.boot_id)
    except BaseException:
        _terminate_quietly(proc)
        raise


def _emergency_kill_and_reap(records: list[list[Any]]) -> None:
    failures: list[str] = []
    for rec in records:
        proc: subprocess.Popen[bytes] = rec[0]
        start_ticks: int | None = rec[1]
        boot_id: str = rec[2]
        if proc.returncode is not None:
            continue
        if start_ticks is None:
            failures.append(f"PID {proc.pid} missing start_ticks for identity-safe emergency cleanup")
            _terminate_quietly(proc)
            if proc.returncode is None:
                failures.append(f"PID {proc.pid} still unreaped after fallback termination")
            continue
        sig = storage.os_env.signal_exact_process(
            proc.pid,
            start_ticks,
            signal.SIGKILL,
            expected_boot_id=boot_id,
        )
        try:
            proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            failures.append(f"PID {proc.pid} (signal={sig}) timed out during emergency reap")
    if failures:
        raise AssertionError("Emergency subprocess cleanup failures: " + "; ".join(failures))


def _read_line_bounded(stream: Any, *, deadline: float, max_bytes: int = 1024) -> str:
    fd = stream.fileno()
    buf = bytearray()
    with selectors.DefaultSelector() as selector:
        selector.register(fd, selectors.EVENT_READ)
        while len(buf) < max_bytes:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise TimeoutError(f"Timed out waiting for line; buffered={bytes(buf)!r}")
            ready = selector.select(timeout=remaining)
            if not ready:
                continue
            chunk = os.read(fd, 1)
            if not chunk:
                break
            if chunk == b"\n":
                break
            buf.extend(chunk)
    return buf.decode("utf-8", errors="replace").strip()


def _read_bytes_bounded(stream: Any, *, deadline: float, max_bytes: int = 4096) -> bytes:
    fd = stream.fileno()
    buf = bytearray()
    with selectors.DefaultSelector() as selector:
        selector.register(fd, selectors.EVENT_READ)
        while len(buf) < max_bytes:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                break
            ready = selector.select(timeout=remaining)
            if not ready:
                continue
            chunk = os.read(fd, max_bytes - len(buf))
            if not chunk:
                break
            buf.extend(chunk)
    return bytes(buf)


def _close_pipes(proc: subprocess.Popen[Any]) -> None:
    for stream in (proc.stdin, proc.stdout, proc.stderr):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass


class _FailingStream:
    def __init__(self, exc: BaseException) -> None:
        self._exc = exc

    def write(self, _text: str) -> int:
        raise self._exc

    def flush(self) -> None:
        raise self._exc


class _LateSink:
    def __init__(self) -> None:
        self._delegate: project.ProjectionSink | None = None

    def bind(self, delegate: project.ProjectionSink) -> None:
        self._delegate = delegate

    def on_committed_events(self, events: tuple[project.DomainEvent, ...]) -> None:
        if self._delegate is not None:
            self._delegate.on_committed_events(events)


class _RecordingLockObserver:
    def __init__(self) -> None:
        self.events: list[tuple[str, int, str, LockMode, bool]] = []
        self._lock = threading.Lock()

    def on_wait_start(self, _key: LockKey, _mode: LockMode) -> None:
        return None

    def on_wait_end(self, key: LockKey, mode: LockMode, acquired: bool, _waited_ns: int) -> None:
        with self._lock:
            self.events.append((key.domain, key.rank, key.path.name, mode, acquired))


def _make_submission_request(
    *,
    names: tuple[str, ...] = ("job-1",),
    command_prefix: str = "print",
    idempotency_key: str | None = None,
) -> project.SubmissionRequest:
    items = tuple(
        project.SubmissionItemInput(
            command=(sys.executable, "-c", f"{command_prefix}({idx})"),
            working_directory="/tmp",
            lane=kernel.Lane.GPU,
            requested_gpus=1,
            name=name,
            placement=kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(_MACHINE,)),
        )
        for idx, name in enumerate(names)
    )
    return project.SubmissionRequest(items=items, idempotency_key=idempotency_key)


def _init_basic_project_and_runtime(
    base: Path,
    *,
    allow_volatile_for_test: bool = True,
) -> tuple[Path, Path, project.ProjectStore, machine.MachinePaths, kernel.RuntimeId]:
    shared_root = base / "proj" / ".qexp"
    runtime_root = base / "rt"
    dur = storage.DurableStore(codec=_CODEC)
    store = project.ProjectStore(shared_root, storage=dur, require_class_a_for_multiwriter=False)
    store.initialize_project(actor=_cli_actor(), project_id=_PROJECT_ID)
    paths = machine.MachinePaths.resolve(runtime_root, allow_volatile_for_test=allow_volatile_for_test)
    paths.ensure_layout()
    ident = machine.MachineIdentity(paths).load_or_initialize(seed="p0-g3-seed", now_iso=_NOW_UTC)
    lc = machine.AgentLifecycleStore(paths)
    init_lc = lc.initialize_fresh(runtime_id=ident.runtime_id, registry_revision=kernel.Revision(0), now_iso=_NOW_UTC)
    assert isinstance(init_lc, machine.LifecycleHandoffRecord)
    machine.MachineConfigStore(paths).save_config(
        machine.AgentConfig(
            schema_version=2,
            revision=kernel.Revision(1),
            machine_name=_MACHINE,
            agent_mode="daemon",
            loop_interval_s=0.2,
            updated_at=_NOW_UTC,
        )
    )
    return shared_root, runtime_root, store, paths, ident.runtime_id


def _write_exiting_record(
    lc: machine.AgentLifecycleStore,
    runtime_id: kernel.RuntimeId,
    owner: machine.LifecycleOwner,
    *,
    owner_exited: bool,
    handover: machine.LifecycleHandover | None,
) -> machine.LifecycleHandoffRecord:
    def _mut(cur: machine.LifecycleHandoffRecord | None) -> machine.LifecycleHandoffRecord:
        seq = 1 if cur is None else cur.startup_sequence
        wake = 0 if cur is None else cur.local_wake_turn
        return machine.LifecycleHandoffRecord(
            schema_version=2,
            state="EXITING",
            runtime_id=runtime_id,
            startup_sequence=seq,
            registry_revision=kernel.Revision(0),
            exiting_from_wake_turn=wake,
            owner=owner,
            owner_exited=owner_exited,
            handover=handover,
            updated_at=_utc_now(),
            local_wake_turn=wake,
        )

    res = lc.locked_update(_mut, blocking=True)
    assert isinstance(res, machine.LifecycleHandoffRecord)
    return res


def _write_active_record(
    lc: machine.AgentLifecycleStore,
    runtime_id: kernel.RuntimeId,
    owner: machine.LifecycleOwner,
) -> machine.LifecycleHandoffRecord:
    started = lc.enter_starting(
        runtime_id=runtime_id,
        owner=owner,
        registry_revision=kernel.Revision(0),
        now_iso=_utc_now(),
    )
    assert isinstance(started, machine.LifecycleHandoffRecord)

    def _mut(cur: machine.LifecycleHandoffRecord | None) -> machine.LifecycleHandoffRecord:
        assert cur is not None
        return machine.LifecycleHandoffRecord(
            schema_version=2,
            state="ACTIVE",
            runtime_id=runtime_id,
            startup_sequence=cur.startup_sequence,
            registry_revision=kernel.Revision(0),
            exiting_from_wake_turn=None,
            owner=owner,
            owner_exited=False,
            handover=None,
            updated_at=_utc_now(),
            local_wake_turn=cur.local_wake_turn,
        )

    res = lc.locked_update(_mut, blocking=True)
    assert isinstance(res, machine.LifecycleHandoffRecord)
    return res


def _task_dir_names(shared_root: Path) -> set[str]:
    tasks_dir = shared_root / "tasks"
    if not tasks_dir.is_dir():
        return set()
    return {entry.name for entry in tasks_dir.iterdir() if entry.is_dir()}


def _ignore_pycache(_dir: str, names: list[str]) -> set[str]:
    return {name for name in names if name == "__pycache__" or name.endswith(".pyc")}


def _clean_isolated_env(*, pythonpath: Path | None = None) -> dict[str, str]:
    env = {"PATH": os.environ.get("PATH", os.defpath)}
    if pythonpath is not None:
        env["PYTHONPATH"] = os.fspath(pythonpath)
    return env


# ---------------------------------------------------------------------------
# P0-G3-1: Two-phase PREPARED submission adversarial suite
# ---------------------------------------------------------------------------


def test_p0_g3_1_prepared_submission_adversarial_suite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shared_root, runtime_root, store, _paths, _rt_id = _init_basic_project_and_runtime(tmp_path)
    all_committed_ids: set[str] = set()

    # 1. Lock-free disclosure + BrokenPipeError -> abort_submission wins CAS -> confirmed aborted.
    saw_empty_lock_stack = False
    prepared_seen: list[project.PreparedSubmission] = []

    def _on_prepared(prepared: project.PreparedSubmission) -> None:
        nonlocal saw_empty_lock_stack
        storage.locks.assert_lock_stack_empty()
        saw_empty_lock_stack = True
        prepared_seen.append(prepared)

    aborted = submission.submit_tasks(
        _make_submission_request(names=("pipe-abort",), idempotency_key="idem-pipe-abort"),
        shared_root=shared_root,
        runtime_root=runtime_root,
        actor=_cli_actor(),
        activate=False,
        disclosure_stream=_FailingStream(BrokenPipeError("stderr closed")),  # type: ignore[arg-type]
        on_prepared=_on_prepared,
        require_class_a_for_multiwriter=False,
    )
    assert saw_empty_lock_stack is True
    assert len(prepared_seen) == 1
    aborted_prep = prepared_seen[0]
    assert aborted.outcome == "rejected"
    assert aborted.task_ids == ()
    assert aborted.operation_id == aborted_prep.operation_id.value
    assert aborted.error is not None
    assert aborted.error["code"] == "submission_aborted"
    assert aborted.error["status"] == "aborted"
    assert _task_dir_names(shared_root) == set()
    manifest_after_abort = store.reader.read_submission_manifest(aborted_prep.operation_id)
    assert manifest_after_abort is not None and manifest_after_abort.state == "ABORTED"

    # Stale continue handle against ABORTED manifest must raise submission_aborted.
    with pytest.raises(kernel.ConflictError) as stale_cont_err:
        store.continue_submission(
            aborted_prep.operation_id,
            kernel.ExpectedRevision(aborted_prep.prepared_rev),
            actor=_cli_actor(),
        )
    assert stale_cont_err.value.code == "submission_aborted"

    # 2. Failed abort_submission -> OperationalError(code="commit_unknown") preserving op_id and
    #    idempotency_key; keyless retry with disclosed key reconciles cleanly with zero duplicates.
    class _AbortFailingProxy:
        def __getattr__(self, name: str) -> Any:
            return getattr(store, name)

        def abort_submission(self, *_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("abort cas unreachable")

    keyless_saw_empty = False

    def _on_prepared_keyless(_prepared: project.PreparedSubmission) -> None:
        nonlocal keyless_saw_empty
        storage.locks.assert_lock_stack_empty()
        keyless_saw_empty = True

    with pytest.raises(OperationalError) as exc_info:
        submission.submit_tasks(
            _make_submission_request(names=("keyless-reconcile",), idempotency_key=None),
            shared_root=shared_root,
            runtime_root=runtime_root,
            actor=_cli_actor(),
            activate=False,
            disclosure_stream=_FailingStream(BrokenPipeError("pipe dropped")),  # type: ignore[arg-type]
            on_prepared=_on_prepared_keyless,
            project_store=_AbortFailingProxy(),  # type: ignore[arg-type]
            require_class_a_for_multiwriter=False,
        )
    assert keyless_saw_empty is True
    assert exc_info.value.code == "commit_unknown"
    disclosed_op_id = str(exc_info.value.details["operation_id"])
    disclosed_key = str(exc_info.value.details["idempotency_key"])
    disclosed_rev = int(exc_info.value.details["prepared_rev"])
    assert disclosed_op_id
    assert disclosed_key.startswith("submit:")

    # Stale rev handle against PREPARED manifest must raise submission_manifest_stale_rev.
    with pytest.raises(kernel.ConflictError) as stale_rev_err:
        store.continue_submission(
            kernel.OperationId(disclosed_op_id),
            kernel.ExpectedRevision(kernel.Revision(disclosed_rev + 99)),
            actor=_cli_actor(),
        )
    assert stale_rev_err.value.code == "submission_manifest_stale_rev"

    reconciled = submission.submit_tasks(
        _make_submission_request(names=("keyless-reconcile",), idempotency_key=disclosed_key),
        shared_root=shared_root,
        runtime_root=runtime_root,
        actor=_cli_actor(),
        activate=False,
        disclosure_stream=io.StringIO(),
        require_class_a_for_multiwriter=False,
    )
    assert reconciled.outcome == "committed"
    assert reconciled.operation_id == disclosed_op_id
    assert len(reconciled.task_ids) == 1
    all_committed_ids.update(reconciled.task_ids)
    assert _task_dir_names(shared_root) == all_committed_ids

    replayed = submission.submit_tasks(
        _make_submission_request(names=("keyless-reconcile",), idempotency_key=disclosed_key),
        shared_root=shared_root,
        runtime_root=runtime_root,
        actor=_cli_actor(),
        activate=False,
        disclosure_stream=io.StringIO(),
        require_class_a_for_multiwriter=False,
    )
    assert replayed.outcome == "committed"
    assert replayed.operation_id == disclosed_op_id
    assert replayed.task_ids == reconciled.task_ids
    assert _task_dir_names(shared_root) == all_committed_ids

    # Stale abort handle against COMMITTED manifest returns already_committed without rollback.
    late_abort = store.abort_submission(
        kernel.OperationId(disclosed_op_id),
        kernel.ExpectedRevision(kernel.Revision(disclosed_rev)),
        reason=kernel.ReasonRef("submission", "late_abort"),
        actor=_cli_actor(),
    )
    assert late_abort.status == "already_committed"
    committed_manifest = store.reader.read_submission_manifest(kernel.OperationId(disclosed_op_id))
    assert committed_manifest is not None and committed_manifest.state == "COMMITTED"

    # Reusing the same idempotency_key with different semantics raises idempotency_key_conflict.
    with pytest.raises(OperationalError) as conflict_err:
        submission.submit_tasks(
            _make_submission_request(
                names=("keyless-reconcile",),
                command_prefix="repr",
                idempotency_key=disclosed_key,
            ),
            shared_root=shared_root,
            runtime_root=runtime_root,
            actor=_cli_actor(),
            activate=False,
            disclosure_stream=io.StringIO(),
            require_class_a_for_multiwriter=False,
        )
    assert conflict_err.value.code == "idempotency_key_conflict"
    assert isinstance(conflict_err.value.__cause__, kernel.ConflictError)
    assert conflict_err.value.details["submission_context"]["idempotency_key"] == disclosed_key

    # 3. Interrupt after durable PREPARED and reopen a fresh ProjectStore: manifest stays PREPARED,
    #    task is not visible as committed, and retry reconciles cleanly to COMMITTED.
    prepared_only = store.prepare_submission(
        _make_submission_request(names=("reopen-prepared",), idempotency_key="idem-reopen-prepared"),
        actor=_cli_actor(),
    )
    assert prepared_only.manifest.state == "PREPARED"
    fresh_store = project.ProjectStore(
        shared_root,
        storage=storage.DurableStore(codec=_CODEC),
        require_class_a_for_multiwriter=False,
    )
    reopened_manifest = fresh_store.reader.read_submission_manifest(prepared_only.operation_id)
    assert reopened_manifest is not None and reopened_manifest.state == "PREPARED"
    assert _task_dir_names(shared_root) == all_committed_ids

    recovered = submission.submit_tasks(
        _make_submission_request(names=("reopen-prepared",), idempotency_key="idem-reopen-prepared"),
        shared_root=shared_root,
        runtime_root=runtime_root,
        actor=_cli_actor(),
        activate=False,
        disclosure_stream=io.StringIO(),
        project_store=fresh_store,
        require_class_a_for_multiwriter=False,
    )
    assert recovered.outcome == "committed"
    assert recovered.operation_id == prepared_only.operation_id.value
    assert len(recovered.task_ids) == 1
    all_committed_ids.update(recovered.task_ids)
    final_reopen_manifest = fresh_store.reader.read_submission_manifest(prepared_only.operation_id)
    assert final_reopen_manifest is not None and final_reopen_manifest.state == "COMMITTED"
    assert _task_dir_names(shared_root) == all_committed_ids

    # 4. Post-commit local activation failure (ActivationResult(failed) AND KeyboardInterrupt)
    #    preserves outcome="committed" and ALL multi-task IDs with qexp agent start remediation.
    for idx, mode in enumerate(("failed_result", "keyboard_interrupt")):
        if mode == "failed_result":
            monkeypatch.setattr(
                submission,
                "ensure_local_agent_active",
                lambda *_a, **_kw: activation.ActivationResult(
                    outcome="failed",
                    reason=kernel.ReasonRef("activation", "spawn_failed"),
                    detail="simulated spawn failure",
                ),
            )
        else:

            def _raise_interrupt(*_a: Any, **_kw: Any) -> activation.ActivationResult:
                raise KeyboardInterrupt("user interrupt post-commit")

            monkeypatch.setattr(submission, "ensure_local_agent_active", _raise_interrupt)

        batch_res = submission.submit_tasks(
            _make_submission_request(
                names=(f"batch-{idx}-a", f"batch-{idx}-b", f"batch-{idx}-c"),
                idempotency_key=f"idem-post-commit-{mode}",
            ),
            shared_root=shared_root,
            runtime_root=runtime_root,
            actor=_cli_actor(),
            activate=True,
            disclosure_stream=io.StringIO(),
            require_class_a_for_multiwriter=False,
        )
        assert batch_res.outcome == "committed"
        assert len(batch_res.task_ids) == 3
        for tid_str in batch_res.task_ids:
            assert store.reader.read_task(kernel.TaskId(tid_str), ensure_durable=True) is not None
        all_committed_ids.update(batch_res.task_ids)
        assert batch_res.activation is not None
        assert batch_res.activation["activation_failed"] is True
        assert batch_res.activation["remediation"].startswith("qexp --runtime-root ")
        assert batch_res.activation["remediation"].endswith(" agent start")
        joined_warnings = "\n".join(batch_res.warnings)
        assert batch_res.activation["remediation"] in joined_warnings
        assert "Do not resubmit" in joined_warnings
        assert "resubmit" not in joined_warnings.lower().replace("do not resubmit", "")

    assert _task_dir_names(shared_root) == all_committed_ids


# ---------------------------------------------------------------------------
# P0-G3-2: OneShotIsolatedPort hung subprocess timeout + zero main-process I/O
# ---------------------------------------------------------------------------


def test_p0_g3_2_oneshot_hung_subprocess_timeout_zero_main_io(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shared_root, runtime_root, store, paths, runtime_id = _init_basic_project_and_runtime(tmp_path)
    EpochFenceStore(runtime_root).publish(kernel.Epoch(1), active=True, mode="normal")
    machine.ProjectRegistry(paths).upsert_binding(
        machine.ProjectBinding(
            project_id=_PROJECT_ID,
            shared_root=os.fspath(shared_root),
            machine_name=_MACHINE,
            enabled=True,
            binding_generation=_REG_GEN,
            runtime_id=runtime_id,
            runtime_root=os.fspath(paths.root),
        )
    )
    sub = submission.submit_tasks(
        _make_submission_request(names=("hung-wait-task",), idempotency_key="idem-hung-wait"),
        shared_root=shared_root,
        runtime_root=runtime_root,
        actor=_cli_actor(),
        activate=False,
        disclosure_stream=io.StringIO(),
        project_store=store,
        require_class_a_for_multiwriter=False,
    )
    assert sub.outcome == "committed" and len(sub.task_ids) == 1
    task_id = kernel.TaskId(sub.task_ids[0])

    real_popen = oneshot_mod.subprocess.Popen
    active_records: list[list[Any]] = []
    boot_id = storage.os_env.current_process_scope().boot_id
    marker_files = [
        tmp_path / "hung-wait.started",
        tmp_path / "hung-drain.started",
        tmp_path / "hung-reap.started",
    ]

    def _recording_popen(*args: Any, **kwargs: Any) -> subprocess.Popen[bytes]:
        proc = real_popen(*args, **kwargs)
        rec: list[Any] = [proc, None, boot_id]
        # Register handle immediately before identity inspection so finally never misses it.
        active_records.append(rec)
        try:
            obs = storage.os_env.observe_process_identity(proc.pid)
            rec[1] = obs.stat.start_time_ticks if obs.state == "present" and obs.stat is not None else None
        except BaseException:
            _terminate_quietly(proc)
            raise
        return proc

    monkeypatch.setattr(oneshot_mod.subprocess, "Popen", _recording_popen)

    def _hung_builder(marker: Path) -> Any:
        script = f"import os, time; open({os.fspath(marker)!r}, 'w').write(str(os.getpid())); time.sleep(10)"
        return lambda _rt, _fd: (sys.executable, "-c", script)

    def _assert_killed_and_reaped(
        rec: list[Any],
        marker: Path,
        *,
        label: str,
    ) -> None:
        proc: subprocess.Popen[bytes] = rec[0]
        start_ticks: int | None = rec[1]
        exp_boot: str = rec[2]
        assert marker.is_file(), f"{label}: hung subprocess never reached start marker"
        assert marker.read_text(encoding="utf-8").strip() == str(proc.pid)
        # Assert production itself SIGKILLed and reaped the child (do not call proc.poll()/wait() beforehand).
        assert proc.returncode == -signal.SIGKILL, (
            f"{label}: expected child PID {proc.pid} returncode {-signal.SIGKILL}, got {proc.returncode!r}"
        )
        assert start_ticks is not None
        status = storage.os_env.observe_exact_process(proc.pid, start_ticks, expected_boot_id=exp_boot)
        assert status.state not in {"alive", "exited_zombie"}, f"{label}: unexpected post-timeout state {status}"

    try:
        hung_wait_port = OneShotIsolatedPort(
            runtime_root,
            runtime_id=runtime_id,
            worker_command_builder=_hung_builder(marker_files[0]),
        )
        with storage.forbid_root_io_guard((shared_root,), reason="p0_g3_2_wait_no_main_io", process_wide=True):
            t0 = time.monotonic()
            wait_res = wait_for_task(
                task_id,
                shared_root=shared_root,
                runtime_root=runtime_root,
                timeout_seconds=0.25,
                isolated_port=hung_wait_port,
                runtime_id=runtime_id,
                allow_volatile_for_test=True,
            )
            wait_elapsed = time.monotonic() - t0
        assert wait_res.timed_out is True
        assert wait_res.coverage.reason == kernel.ReasonRef("isolation", "timeout")
        assert wait_elapsed < 0.6, f"wait_for_task exceeded tight timeout budget: {wait_elapsed:.3f}s"
        assert len(active_records) == 1
        _assert_killed_and_reaped(active_records[0], marker_files[0], label="wait_for_task")

        def _hung_drain_factory(rt: Path, rid: kernel.RuntimeId) -> OneShotIsolatedPort:
            return OneShotIsolatedPort(
                rt,
                runtime_id=rid,
                worker_command_builder=_hung_builder(marker_files[1]),
            )

        with storage.forbid_root_io_guard((shared_root,), reason="p0_g3_2_drain_no_main_io", process_wide=True):
            t1 = time.monotonic()
            drain_res = setup_lifecycle.drain_project(
                runtime_root,
                shared_root,
                wait=True,
                timeout_seconds=0.25,
                allow_volatile_for_test=True,
                oneshot_port_factory=_hung_drain_factory,
            )
            drain_elapsed = time.monotonic() - t1
        assert drain_res.outcome == "timed_out"
        assert drain_res.details["reason"] == {"namespace": "isolation", "code": "timeout"}
        assert drain_elapsed < 0.6, f"drain_project exceeded tight timeout budget: {drain_elapsed:.3f}s"
        assert len(active_records) == 2
        _assert_killed_and_reaped(active_records[1], marker_files[1], label="drain_project")

        # Process-wide deferred cleanup: production-created temporary port inside drain_project is discarded,
        # yet OneShotIsolatedPort retains (pid, start_ticks) globally until reap_all_pending() SIGKILLs and reaps it.
        def _hung_reap_factory(rt: Path, rid: kernel.RuntimeId) -> OneShotIsolatedPort:
            return OneShotIsolatedPort(
                rt,
                runtime_id=rid,
                worker_command_builder=_hung_builder(marker_files[2]),
            )

        with monkeypatch.context() as mp:
            mp.setattr(oneshot_mod, "_ONESHOT_TIMEOUT_REAP_BUDGET_SECONDS", 0.0)
            mp.setattr(oneshot_mod, "signal_exact_process", lambda *_a, **_kw: "deferred")
            reap_res = setup_lifecycle.drain_project(
                runtime_root,
                shared_root,
                wait=True,
                timeout_seconds=0.2,
                allow_volatile_for_test=True,
                oneshot_port_factory=_hung_reap_factory,
            )
        gc.collect()
        assert reap_res.outcome == "timed_out"
        assert len(active_records) == 3
        reap_rec = active_records[2]
        assert reap_rec[0].returncode is None
        assert OneShotIsolatedPort.deferred_unreaped_children() == ((reap_rec[0].pid, reap_rec[1]),)
        reaped_count = OneShotIsolatedPort.reap_all_pending(budget_seconds=1.0)
        assert reaped_count == 1
        assert OneShotIsolatedPort.deferred_unreaped_children() == ()
        _assert_killed_and_reaped(reap_rec, marker_files[2], label="reap_all_pending")
    finally:
        _emergency_kill_and_reap(active_records)


# ---------------------------------------------------------------------------
# P0-G3-3: AgentLifecycleStore Rank 15 EXITING handover race
# ---------------------------------------------------------------------------


def test_p0_g3_3_exiting_handover_race_and_real_detached_agent() -> None:
    with tempfile.TemporaryDirectory(prefix="qexp-v2-p0-g3-3-", dir="/tmp") as raw_dir:
        base = Path(raw_dir)
        paths = machine.MachinePaths.resolve(base / "rt-race", allow_volatile_for_test=False)
        paths.ensure_layout()
        ident = machine.MachineIdentity(paths).load_or_initialize(seed="p0-g3-3-race", now_iso=_NOW_UTC)
        lc = machine.AgentLifecycleStore(paths)
        init_lc = lc.initialize_fresh(
            runtime_id=ident.runtime_id, registry_revision=kernel.Revision(0), now_iso=_NOW_UTC
        )
        assert isinstance(init_lc, machine.LifecycleHandoffRecord)
        boot_id = kernel.BootId(storage.os_env.current_process_scope().boot_id)
        dead_old_owner = machine.LifecycleOwner(kernel.InstanceId("f" * 32), boot_id, 999_991, 1)

        # 1. Concurrent activators A & B against EXITING(handover=None): deterministic Rank 15 contention sync.
        _write_exiting_record(lc, ident.runtime_id, dead_old_owner, owner_exited=True, handover=None)
        proc_a, pid_a, ticks_a, _ = _spawn_sleeper()
        publish_threads: list[threading.Thread] = []
        try:
            entered_spawn = threading.Event()
            b_waiting_on_rank15 = threading.Event()
            release_spawn = threading.Event()
            spawn_calls: list[str] = []
            spawned_ids: list[kernel.InstanceId] = []
            call_lock = threading.Lock()
            results: dict[str, activation.ActivationResult] = {}

            class _Rank15ContentionObserver:
                def on_wait_start(self, key: LockKey, _mode: LockMode) -> None:
                    if key.domain == "local" and key.rank == 15 and key.path.name == "agent_lifecycle.lock":
                        b_waiting_on_rank15.set()

                def on_wait_end(self, _key: LockKey, _mode: LockMode, _acquired: bool, _waited_ns: int) -> None:
                    return None

            def _spawn_a(_mp: machine.MachinePaths, instance_id: kernel.InstanceId) -> int:
                with call_lock:
                    spawn_calls.append("A")
                    spawned_ids.append(instance_id)
                entered_spawn.set()
                assert release_spawn.wait(timeout=3.0)

                def _publish() -> None:
                    _write_active_record(
                        lc, ident.runtime_id, machine.LifecycleOwner(instance_id, boot_id, pid_a, ticks_a)
                    )

                pub = threading.Thread(target=_publish, daemon=True)
                publish_threads.append(pub)
                pub.start()
                return pid_a

            def _spawn_b(_mp: machine.MachinePaths, _instance_id: kernel.InstanceId) -> int:
                with call_lock:
                    spawn_calls.append("B")
                return pid_a

            def _run_a() -> None:
                results["A"] = activation.ensure_local_agent_active(
                    paths.root,
                    timeout_seconds=5.0,
                    allow_volatile_for_test=False,
                    spawn_agent=_spawn_a,
                    poll_interval_seconds=0.02,
                )

            def _run_b() -> None:
                assert entered_spawn.wait(timeout=3.0)
                with observe_lock_contention(_Rank15ContentionObserver()):
                    results["B"] = activation.ensure_local_agent_active(
                        paths.root,
                        timeout_seconds=5.0,
                        allow_volatile_for_test=False,
                        spawn_agent=_spawn_b,
                        poll_interval_seconds=0.02,
                    )

            ta = threading.Thread(target=_run_a, daemon=True)
            tb = threading.Thread(target=_run_b, daemon=True)
            ta.start()
            tb.start()
            assert entered_spawn.wait(timeout=3.0)
            assert b_waiting_on_rank15.wait(timeout=3.0), "Activator B never contended on Rank 15 agent_lifecycle.lock"
            release_spawn.set()
            ta.join(timeout=5.0)
            tb.join(timeout=5.0)
            assert not ta.is_alive() and not tb.is_alive()
            for pub in publish_threads:
                pub.join(timeout=5.0)
                assert not pub.is_alive()

            assert spawn_calls == ["A"]
            assert len(spawned_ids) == 1
            assert results["A"].outcome == "handed_over"
            assert results["B"].outcome == "already_running"
            assert results["A"].instance_id == spawned_ids[0].value
            assert results["B"].instance_id == spawned_ids[0].value
        finally:
            _terminate_quietly(proc_a)

        # 2. Dead activator A takeover: EXITING(handover=dead_pid) -> activator B takes over cleanly and spawns.
        dead_proc, dead_pid, dead_ticks, dead_boot = _spawn_sleeper()
        _terminate_quietly(dead_proc)
        assert dead_proc.poll() is not None
        stale_handover = machine.LifecycleHandover(
            activator_principal="cli:dead-a",
            activation_request_id=kernel.RequestId("act-dead-activator-a"),
            activator_boot_id=dead_boot,
            activator_pid=dead_pid,
            activator_start_ticks=dead_ticks,
            claimed_at=_utc_now(),
        )
        _write_exiting_record(lc, ident.runtime_id, dead_old_owner, owner_exited=True, handover=stale_handover)
        proc_b, pid_b, ticks_b, _ = _spawn_sleeper()
        takeover_publishers: list[threading.Thread] = []
        try:
            takeover_ids: list[kernel.InstanceId] = []

            def _spawn_takeover(_mp: machine.MachinePaths, instance_id: kernel.InstanceId) -> int:
                takeover_ids.append(instance_id)

                def _publish_takeover() -> None:
                    time.sleep(0.05)
                    _write_active_record(
                        lc, ident.runtime_id, machine.LifecycleOwner(instance_id, boot_id, pid_b, ticks_b)
                    )

                pub = threading.Thread(target=_publish_takeover, daemon=True)
                takeover_publishers.append(pub)
                pub.start()
                return pid_b

            taken = activation.ensure_local_agent_active(
                paths.root,
                timeout_seconds=5.0,
                allow_volatile_for_test=False,
                spawn_agent=_spawn_takeover,
                poll_interval_seconds=0.02,
            )
            for pub in takeover_publishers:
                pub.join(timeout=5.0)
                assert not pub.is_alive()
            assert taken.outcome == "handed_over"
            assert len(takeover_ids) == 1
            assert taken.instance_id == takeover_ids[0].value
            after_takeover = lc.read_lifecycle_readonly()
            assert after_takeover is not None
            assert after_takeover.state == "ACTIVE"
            assert after_takeover.handover is None
        finally:
            _terminate_quietly(proc_b)

        # 3. Real detached entry.agent subprocess on persistent /tmp completing EXITING handover.
        real_paths = machine.MachinePaths.resolve(base / "rt-real", allow_volatile_for_test=False)
        real_paths.ensure_layout()
        real_ident = machine.MachineIdentity(real_paths).load_or_initialize(seed="p0-g3-3-real", now_iso=_NOW_UTC)
        real_lc = machine.AgentLifecycleStore(real_paths)
        real_init = real_lc.initialize_fresh(
            runtime_id=real_ident.runtime_id, registry_revision=kernel.Revision(0), now_iso=_NOW_UTC
        )
        assert isinstance(real_init, machine.LifecycleHandoffRecord)
        machine.MachineConfigStore(real_paths).save_config(
            machine.AgentConfig(
                schema_version=2,
                revision=kernel.Revision(1),
                machine_name=_MACHINE,
                agent_mode="daemon",
                loop_interval_s=0.2,
                updated_at=_NOW_UTC,
            )
        )
        _write_exiting_record(real_lc, real_ident.runtime_id, dead_old_owner, owner_exited=True, handover=None)
        stderr_log = base / "real-agent-handover.stderr"
        spawned_children: list[subprocess.Popen[bytes]] = []

        def _spawn_real_agent(mp: machine.MachinePaths, instance_id: kernel.InstanceId) -> subprocess.Popen[bytes]:
            with stderr_log.open("wb") as err_fp:
                child = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        _pkg.module_path("entry.agent"),
                        "--runtime-root",
                        os.fspath(mp.root),
                        "--instance-id",
                        instance_id.value,
                    ],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=err_fp,
                    close_fds=True,
                    start_new_session=True,
                    env={**os.environ, "PYTHONPATH": os.fspath(_SRC_ROOT)},
                )
            spawned_children.append(child)
            return child

        try:
            try:
                handed = activation.ensure_local_agent_active(
                    real_paths.root,
                    timeout_seconds=10.0,
                    allow_volatile_for_test=False,
                    spawn_agent=_spawn_real_agent,
                    poll_interval_seconds=0.05,
                )
                assert handed.outcome == "handed_over", f"real agent handover failed: {handed}"
                assert len(spawned_children) == 1
                real_child = spawned_children[0]
                assert handed.pid == real_child.pid
                active_rec = real_lc.read_lifecycle_readonly()
                assert active_rec is not None
                assert active_rec.state == "ACTIVE"
                assert active_rec.handover is None
                assert active_rec.owner is not None
                assert active_rec.owner.pid == real_child.pid
                assert active_rec.owner.instance_id.value == handed.instance_id
                stderr_text = stderr_log.read_text(encoding="utf-8") if stderr_log.exists() else ""
                assert "lifecycle_handover_active" not in stderr_text
                # Wait until diagnostics/instance.json reports phase=active so SIGTERM
                # arrives after AgentDaemon installs its signal pipe handler (see daemon.py:1005-1034).
                ready_deadline = time.monotonic() + 5.0
                active_diag: dict[str, Any] | None = None
                while time.monotonic() < ready_deadline:
                    if real_paths.diagnostics_instance_file.is_file():
                        cand = _read_strict_json(real_paths.diagnostics_instance_file, max_bytes=65_536)
                        if (
                            isinstance(cand, dict)
                            and cand.get("instance_id") == handed.instance_id
                            and cand.get("phase") == "active"
                        ):
                            active_diag = cand
                            break
                    time.sleep(0.02)
                assert active_diag is not None, "real agent did not publish diagnostics phase=active before stop"
            finally:
                stopped = activation.stop_local_agent(
                    real_paths.root, timeout_seconds=8.0, allow_volatile_for_test=False, poll_interval_seconds=0.05
                )
        finally:
            for child in spawned_children:
                _terminate_quietly(child)

        assert stopped.outcome in ("stopped", "already_stopped")
        stopped_rec = real_lc.read_lifecycle_readonly()
        assert stopped_rec is not None
        assert stopped_rec.state == "STOPPED"
        assert stopped_rec.owner_exited is True
        assert spawned_children[0].poll() is not None

        # 4. Deterministic post-ACTIVE / pre-diagnostics SIGTERM regression against AgentDaemon.run().
        early_paths = machine.MachinePaths.resolve(base / "rt-early-sigterm", allow_volatile_for_test=False)
        early_paths.ensure_layout()
        early_ident = machine.MachineIdentity(early_paths).load_or_initialize(
            seed="p0-g3-3-early-sig", now_iso=_NOW_UTC
        )
        early_lc = machine.AgentLifecycleStore(early_paths)
        early_init = early_lc.initialize_fresh(
            runtime_id=early_ident.runtime_id, registry_revision=kernel.Revision(0), now_iso=_NOW_UTC
        )
        assert isinstance(early_init, machine.LifecycleHandoffRecord)
        machine.MachineConfigStore(early_paths).save_config(
            machine.AgentConfig(
                schema_version=2,
                revision=kernel.Revision(1),
                machine_name=_MACHINE,
                agent_mode="daemon",
                loop_interval_s=0.1,
                updated_at=_NOW_UTC,
            )
        )
        early_cfg = AgentDaemonConfig(runtime_root=early_paths.root, loop_interval_s=0.1)
        sig_window_hit = False
        prev_sigterm = signal.getsignal(signal.SIGTERM)

        def _sentinel_handler(_signum: int, _frame: Any) -> None:
            raise AssertionError("SIGTERM hit sentinel before AgentDaemon installed its signal handler")

        try:
            signal.signal(signal.SIGTERM, _sentinel_handler)
            with entry_agent.managed_agent_daemon(early_cfg, paths=early_paths) as daemon:
                real_init_lease = daemon._capacity.initialize_preemptible_lease_slot

                def _sigterm_after_active(*args: Any, **kwargs: Any) -> Any:
                    nonlocal sig_window_hit
                    mid_rec = early_lc.read_lifecycle_readonly()
                    assert mid_rec is not None and mid_rec.state == "ACTIVE"
                    assert not early_paths.diagnostics_instance_file.exists()
                    assert signal.getsignal(signal.SIGTERM) is not _sentinel_handler, (
                        "AgentDaemon must install SIGTERM handler before advancing lifecycle to ACTIVE"
                    )
                    sig_window_hit = True
                    os.kill(os.getpid(), signal.SIGTERM)
                    return real_init_lease(*args, **kwargs)

                daemon._capacity.initialize_preemptible_lease_slot = _sigterm_after_active  # type: ignore[method-assign]
                run_res = daemon.run(max_ticks=50)
        finally:
            signal.signal(signal.SIGTERM, prev_sigterm)
        assert sig_window_hit is True
        assert run_res.admitted is True
        assert run_res.stop_reason == "signal_term"
        early_stopped = early_lc.read_lifecycle_readonly()
        assert early_stopped is not None
        assert early_stopped.state == "STOPPED"
        assert early_stopped.owner_exited is True


# ---------------------------------------------------------------------------
# P0-G3-4: AD-03 P1-P6 end-to-end progress pipeline
# ---------------------------------------------------------------------------


def _seed_running_task_for_worker(
    runtime_root: Path,
    shared_root: Path,
) -> tuple[project.ProjectStore, project.TaskAggregate]:
    durable = storage.DurableStore(codec=_CODEC)
    store = project.ProjectStore(shared_root, storage=durable, require_class_a_for_multiwriter=True)
    store.initialize_project(actor=_cli_actor(), project_id=_PROJECT_ID)
    store.write_mount_qualification(
        project.MountQualificationRecord(
            qualified=True,
            qualification_mode="two_endpoint",
            class_a_qualified=True,
            canonical_shared_root=os.fspath(shared_root),
            qualified_at=_NOW_UTC,
            endpoints=("node-a", "node-b"),
            report_digest=kernel.Digest("b" * 64),
            checks=tuple((name, True) for name in sorted(project.REQUIRED_CLASS_A_CHECKS)),
        ),
        actor=_cli_actor(),
    )
    store.register_machine(
        project.RegisterMachineRequest(
            machine_name=_MACHINE,
            runtime_id=_RUNTIME_ID,
            shared_root=shared_root,
            registration_generation=_REG_GEN,
        ),
        actor=_cli_actor(),
    )
    runtime_root.mkdir(parents=True, exist_ok=True)
    reg_doc = {
        "schema_version": REGISTRY_SCHEMA_VERSION,
        "revision": 1,
        "bindings": [
            {
                "project_id": _PROJECT_ID.value,
                "shared_root": os.fspath(shared_root),
                "machine_name": _MACHINE.value,
                "enabled": True,
                "binding_generation": _REG_GEN.value,
                "runtime_id": _RUNTIME_ID.value,
                "runtime_root": os.fspath(runtime_root),
                "recovery_operation_id": None,
                "recovery_previous_generation": None,
                "recovery_confirmed_at": None,
            }
        ],
        "active_recoveries": {},
    }
    (runtime_root / REGISTRY_FILENAME).write_bytes(canonical_json_bytes(reg_doc, record_type="projects_registry"))
    EpochFenceStore(runtime_root).publish(kernel.Epoch(1), active=True, mode="normal")

    tid = kernel.TaskId.from_entropy((404).to_bytes(8, "big"))
    aid = kernel.AttemptId(task_id=tid, attempt_number=1)
    launch_id = kernel.LaunchId("lnch-g3-progress-001")
    claimant = kernel.LaunchClaimant(
        runtime_id=_RUNTIME_ID,
        project_id=_PROJECT_ID,
        binding_gen=_REG_GEN,
        acquisition_id=kernel.AcquisitionId("acq-g3-progress-001"),
        attempt_id=aid,
        fencing_token=kernel.FencingToken(1),
        launch_id=launch_id,
        runner_nonce=kernel.Nonce("a" * 32),
        host_id=kernel.HostId("host-g3-01"),
        boot_id=kernel.BootId("b91644b8-1f86-451c-8192-a70d52b17407"),
        pid_ns=4026531836,
        wrapper_pid=12345,
        wrapper_start_ticks=67890,
    )
    agg = project.TaskAggregate(
        task_id=tid,
        name="g3-progress-train",
        created_at=_NOW_UTC,
        updated_at=_NOW_UTC,
        phase="running",
        phase_changed_at=_NOW_UTC,
        spec_ref=project.TaskSpecRef(
            lane=kernel.Lane.GPU,
            requested_gpus=1,
            requested_cpus=None,
            working_directory="/work",
            spec_digest=kernel.Digest(canonical_json_digest({"cmd": ["train"]})),
        ),
        placement=kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(_MACHINE,)),
        scheduling=project.TaskSchedulingState(queue_rank=1),
        active_claim=project.TaskActiveClaim(
            attempt_id=aid,
            attempt_number=1,
            fencing_token=kernel.FencingToken(1),
            machine_name=_MACHINE,
            runtime_id=_RUNTIME_ID,
            registration_generation=_REG_GEN,
            acquisition_id=kernel.AcquisitionId("acq-g3-progress-001"),
            assigned_gpus=(0,),
            assigned_cpus=4,
            authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
        ),
        current_attempt=project.TaskCurrentAttempt(
            attempt_id=aid,
            attempt_number=1,
            phase="running",
            launch_id=launch_id,
            launch_consumed=True,
            launch_claimant=claimant,
        ),
    )
    cell_store = project.TaskCellStore(store.layout, storage=durable, locks=store.locks)
    fences = project.ScopeFenceStore(store.layout, project_id=_PROJECT_ID, storage=durable, locks=store.locks)
    tx = project.ProjectTx(
        store.layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=store.locks,
        scope_fences=fences,
        require_class_a_for_multiwriter=True,
    )

    def _build(_cur: project.TaskAggregate | None) -> tuple[project.TaskAggregate, Any, tuple[Any, ...]]:
        return agg, (lambda: None), ()

    res = cell_store.publish_task_via_tx(
        tx,
        tid,
        expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
        tx_id=kernel.TxId(f"seed-g3-{tid.value}"),
        build_update=_build,
        actor=_AGENT_ACTOR,
        updated_at=_NOW_UTC,
    )
    assert res.outcome == "won" and res.task is not None
    return store, res.task


def _poll_worker_event(port: PooledWorkerPort, request_id: kernel.RequestId, *, timeout_s: float = 10.0) -> Any:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        for ev in port.poll(max_events=8):
            if ev.request_id == request_id:
                return ev
        time.sleep(0.01)
    raise AssertionError(f"Timed out waiting for worker response to {request_id.value}")


def test_p0_g3_4_ad03_end_to_end_progress_pipeline() -> None:
    with tempfile.TemporaryDirectory(prefix="qexp-v2-p0-g3-4-", dir="/tmp") as raw_dir:
        base = Path(raw_dir)
        rt = base / "rt"
        shared = base / "shared" / ".qexp"
        store, task = _seed_running_task_for_worker(rt, shared)
        assert task.current_attempt is not None
        aid = task.current_attempt.attempt_id

        # Stage candidate 3-file stdlib SDK with an empty qqtools/__init__.py so python -I
        # never falls back to a non-editable site-packages qqtools installation.
        sdk_stage = base / "sdk_stage"
        (sdk_stage / "qqtools").mkdir(parents=True, exist_ok=True)
        (sdk_stage / "qqtools" / "__init__.py").write_text("", encoding="utf-8")
        shutil.copytree(_SDK_PKG, sdk_stage / "qqtools" / "qexp", ignore=_ignore_pycache)

        # P2: Candidate 3-file stdlib SDK creates zero directories and imports zero plugins.
        missing_dir = rt / "evidence" / "missing-proj" / "missing-att"
        missing_mailbox = missing_dir / "progress.json"
        no_mkdir_script = (
            f"import pathlib, sys; sys.path.insert(0, {os.fspath(sdk_stage)!r}); "
            "from qqtools.qexp import progress; "
            f"assert pathlib.Path(progress.__file__).parent == pathlib.Path({os.fspath(sdk_stage / 'qqtools' / 'qexp')!r}), progress.__file__; "
            "offered = progress.update(stage='train', current=1, total=5, unit='batch'); "
            "flushed = progress.flush(timeout=2.0); "
            "plugins = [m for m in sys.modules if m.startswith('qqtools.plugins')]; "
            "assert not plugins, plugins; "
            "assert offered is True and flushed is False, (offered, flushed)"
        )
        no_mkdir_proc = subprocess.run(
            [sys.executable, "-I", "-c", no_mkdir_script],
            env={**_clean_isolated_env(), "QEXP_PROGRESS_PATH": os.fspath(missing_mailbox)},
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        assert no_mkdir_proc.returncode == 0, f"SDK zero-mkdir check failed: {no_mkdir_proc.stderr}"
        assert not missing_dir.exists()

        # P1: Pre-create frozen parent directory and derive env through real entry/runner.py helper.
        evidence_dir = rt / "evidence" / _PROJECT_ID.value / aid.value
        evidence_dir.mkdir(parents=True, exist_ok=True)
        env_payload = SimpleNamespace(project_id=_PROJECT_ID, attempt_id=aid)
        runner_env = entry_runner._prepare_progress_env_bounded(store.reader, rt, env_payload, timeout_seconds=1.0)
        assert runner_env is not None
        mailbox_path = Path(runner_env["QEXP_PROGRESS_PATH"])
        assert mailbox_path.name == "progress.json"
        assert mailbox_path == evidence_dir / "progress.json"

        # P3: Overflow guard on compute_progress_seq & ProgressMailboxReader latching.
        max_startup = progress_mailbox.MAX_SIGNED_INT64 // progress_mailbox.PROGRESS_SEQ_STRIDE
        assert progress_mailbox.compute_progress_seq(max_startup + 1, 0) is None
        paths = machine.MachinePaths.resolve(rt, allow_volatile_for_test=False)
        fault_store = FaultStore()
        mb_ref = progress_mailbox.LiveAttemptRef(_PROJECT_ID, task.task_id, aid, kernel.FencingToken(1), mailbox_path)
        sample_reader = progress_mailbox.ProgressMailboxReader(paths, startup_sequence=7, fault_store=fault_store)

        # Drive real candidate SDK subprocess producing two distinct local_seq updates with nested activity/overall.
        sdk_driver = (
            f"import pathlib, sys; sys.path.insert(0, {os.fspath(sdk_stage)!r}); "
            "from qqtools.qexp import progress; "
            f"assert pathlib.Path(progress.__file__).parent == pathlib.Path({os.fspath(sdk_stage / 'qqtools' / 'qexp')!r}), progress.__file__; "
            "assert progress.update("
            "stage='train', current=2, total=10, unit='batch', message='epoch 1', "
            "metrics={'loss': 0.9}, overall=progress.Counter(current=1, total=5, unit='epochs', label='overall')); "
            "assert progress.flush(timeout=3.0); "
            "print('READY1', flush=True); "
            "sys.stdin.readline(); "
            "assert progress.update("
            "stage='val', current=5, total=10, unit='batch', message='validating', "
            "metrics={'loss': 0.4}, overall=progress.Counter(current=2, total=5, unit='epochs', label='overall')); "
            "assert progress.flush(timeout=3.0); "
            "print('READY2', flush=True)"
        )
        sdk_proc = subprocess.Popen(
            [sys.executable, "-I", "-c", sdk_driver],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={
                **_clean_isolated_env(),
                "QEXP_PROGRESS_PATH": runner_env["QEXP_PROGRESS_PATH"],
                "QEXP_PROGRESS_INTERVAL_SECONDS": "0.01",
            },
        )
        try:
            assert sdk_proc.stdin is not None and sdk_proc.stdout is not None and sdk_proc.stderr is not None
            line1 = _read_line_bounded(sdk_proc.stdout, deadline=time.monotonic() + 5.0)
            if line1 != "READY1":
                sdk_proc.kill()
                sdk_proc.wait(timeout=3.0)
                diag = _read_bytes_bounded(sdk_proc.stderr, deadline=time.monotonic() + 1.0).decode(
                    "utf-8", errors="replace"
                )
                raise AssertionError(f"SDK stage 1 failed ({line1!r}): {diag}")
            assert mailbox_path.is_file()
            samples1 = sample_reader.poll_batch((mb_ref,))
            assert len(samples1) == 1
            sample1 = samples1[0]
            assert sample1.local_seq == 1
            assert sample1.progress_seq == 7 * progress_mailbox.PROGRESS_SEQ_STRIDE + 1

            sdk_proc.stdin.write(b"NEXT\n")
            sdk_proc.stdin.flush()
            line2 = _read_line_bounded(sdk_proc.stdout, deadline=time.monotonic() + 5.0)
            if line2 != "READY2":
                sdk_proc.kill()
                sdk_proc.wait(timeout=3.0)
                diag = _read_bytes_bounded(sdk_proc.stderr, deadline=time.monotonic() + 1.0).decode(
                    "utf-8", errors="replace"
                )
                raise AssertionError(f"SDK stage 2 failed ({line2!r}): {diag}")
            samples2 = sample_reader.poll_batch((mb_ref,))
            assert len(samples2) == 1
            sample2 = samples2[0]
            assert sample2.local_seq == 2
            assert sample2.progress_seq == 7 * progress_mailbox.PROGRESS_SEQ_STRIDE + 2
            assert sdk_proc.wait(timeout=5.0) == 0
            assert _read_bytes_bounded(sdk_proc.stderr, deadline=time.monotonic() + 1.0) == b""
        finally:
            if sdk_proc.poll() is None:
                sdk_proc.kill()
                sdk_proc.wait(timeout=3.0)
            _close_pipes(sdk_proc)

        # Confirm overflowing startup_sequence latches overflow cleanly.
        overflow_reader = progress_mailbox.ProgressMailboxReader(
            paths, startup_sequence=max_startup + 1, fault_store=fault_store
        )
        assert overflow_reader.poll_batch((mb_ref,)) == ()
        assert overflow_reader.is_halted_overflow(_PROJECT_ID, aid) is True

        # P4/P5: Real production DispatchCoordinator -> PooledWorkerPort -> entry/worker.py #12 for sample2,
        # then adversarial stale/equal-seq rejection requests with the exact matching producer_context_id.
        binding = machine.ProjectBinding(
            project_id=_PROJECT_ID,
            shared_root=os.fspath(shared),
            machine_name=_MACHINE,
            enabled=True,
            binding_generation=_REG_GEN,
            runtime_id=_RUNTIME_ID,
            runtime_root=os.fspath(rt),
        )
        scope = storage.os_env.current_process_scope()
        reactor_state = ReactorState(
            runtime_id=_RUNTIME_ID,
            instance_id=_INSTANCE_ID,
            startup_sequence=7,
            host_id=kernel.HostId(scope.host_id),
            boot_id=kernel.BootId(scope.boot_id),
            pid=os.getpid(),
            start_ticks=1,
            executor_epoch=kernel.Epoch(1),
            registry_revision=kernel.Revision(1),
            local_wake_turn=1,
            cold_census_complete=True,
        )
        entry = BindingRuntimeState(binding, validated_registry_rev=kernel.Revision(1), local_wake_turn=1)
        reactor_state.bindings[entry.binding_key] = entry
        dispatch_reader = progress_mailbox.ProgressMailboxReader(paths, startup_sequence=7, fault_store=fault_store)
        ledger = machine.CapacityLedger(paths, runtime_id=_RUNTIME_ID, runtime_generation=1)
        lane = LocalCommitLane(ledger)
        port = PooledWorkerPort(
            rt,
            runtime_id=_RUNTIME_ID,
            owner_instance_id=_INSTANCE_ID,
            worker_env={**os.environ, "PYTHONPATH": os.fspath(_SRC_ROOT)},
        )
        try:
            port.begin_epoch()
            coord = DispatchCoordinator(
                reactor_state,
                port,  # type: ignore[arg-type]
                lane,
                progress_reader=dispatch_reader,
                machine_name=_MACHINE,
                clock_utc_fn=lambda: _NOW_UTC,
                port_io_timeout_seconds=0.5,
            )
            tick = None
            for attempt in range(4):
                tick = coord.run_tick(
                    now_mono=time.monotonic(),
                    live_attempts=(mb_ref,),
                    enable_renewals=False,
                    enable_snapshots=False,
                )
                if tick.progress_batches_sent == 1:
                    break
                # Under heavy parallel I/O contention, the first cold spawn of worker +
                # assign-helper can exceed a single 0.5s tick budget; reap and retry just
                # like the production daemon loop.
                if tick.errors != ("port_submit:PublishProgress:ContractViolationError",) or attempt == 3:
                    break
                port.poll()
                time.sleep(0.55 * (2**attempt))
                port.poll()
            assert tick is not None
            assert tick.progress_batches_sent == 1
            pending_prog = [
                (req_id, meta)
                for req_id, meta in coord._inflight.items()
                if meta.req.operation_kind is OperationKind.PUBLISH_PROGRESS
            ]
            assert len(pending_prog) == 1
            prog_req_id = pending_prog[0][0]
            ev_hi = _poll_worker_event(port, prog_req_id)
            assert ev_hi.authority_status is kernel.AuthorityStatus.CURRENT
            assert ev_hi.effect_status is kernel.EffectStatus.COMMITTED
            assert isinstance(ev_hi.payload, PublishProgressResponsePayload)
            assert ev_hi.payload.accepted_progress_seq == sample2.progress_seq
            assert ev_hi.payload.superseded is False
            assert coord.ingest_port_event(ev_hi, now_mono=time.monotonic())

            producer_ctx = f"{_INSTANCE_ID.value}:7"

            def _build_adversarial_req(num: int, sample: progress_mailbox.ProgressSample) -> PortRequest[Any]:
                thawed = thaw_json_value(sample.payload)
                raw_json = _CODEC.encode_canonical_bytes(thawed).decode("utf-8")
                digest = kernel.Digest(_CODEC.digest(thawed))
                return PortRequest(
                    request_id=kernel.RequestId(f"req-g3-prog-{num}"),
                    tx_id=kernel.TxId(f"tx-g3-prog-{num}"),
                    operation_kind=OperationKind.PUBLISH_PROGRESS,
                    binding_key=BindingKey(_RUNTIME_ID, _PROJECT_ID, _REG_GEN),
                    canonical_shared_root=os.fspath(shared),
                    registry_revision=kernel.Revision(1),
                    delegator_principal=kernel.PrincipalKind.LIVE_AGENT,
                    actor_capabilities=_AGENT_CAPS,
                    binding_enabled=True,
                    source_revisions={},
                    payload=PublishProgressRequestPayload(
                        task_id=task.task_id,
                        attempt_id=aid,
                        fencing_token=kernel.FencingToken(1),
                        producer_context_id=producer_ctx,
                        progress_seq=sample.progress_seq,
                        payload_json=raw_json,
                        payload_digest=digest,
                    ),
                )

            # Lower/stale progress_seq rejected!
            req_lo = _build_adversarial_req(2, sample1)
            port.submit(req_lo)
            ev_lo = _poll_worker_event(port, req_lo.request_id)
            assert ev_lo.authority_status is kernel.AuthorityStatus.CURRENT
            assert ev_lo.effect_status is kernel.EffectStatus.PROVEN_NO_EFFECT
            assert isinstance(ev_lo.payload, PublishProgressResponsePayload)
            assert ev_lo.payload.superseded is True
            assert ev_lo.payload.accepted_progress_seq == sample2.progress_seq

            # Equal progress_seq also rejected!
            req_eq = _build_adversarial_req(3, sample2)
            port.submit(req_eq)
            ev_eq = _poll_worker_event(port, req_eq.request_id)
            assert ev_eq.effect_status is kernel.EffectStatus.PROVEN_NO_EFFECT
            assert ev_eq.payload.superseded is True
        finally:
            lane.stop()
            port.close()
            storage.locks.assert_lock_stack_empty()

        # P6: Strict Accepted Push v3 > On-Demand Pull > No report yet (never mask Push unavailable).
        log_path = store.layout.logs_dir / task.task_id.value / f"{aid.value}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("[2026-12-22T12:00:01Z] [Train] Epoch 1/5 Batch 1/10 loss: 9.99\n", encoding="utf-8")

        push_wins = observe_task_progress(store.layout, task, enable_pull=True)
        assert push_wins["status"] == "available"
        assert push_wins["source"] == "push"
        assert push_wins["progress_seq"] == sample2.progress_seq
        assert push_wins["progress"]["activity"]["stage"] == "val"
        assert push_wins["progress"]["overall"]["current"] == 2

        snap_path = progress_snapshot_path(store.layout, task.task_id, aid)
        snap_path.unlink()
        pull_fallback = observe_task_progress(store.layout, task, enable_pull=True)
        assert pull_fallback["status"] == "available"
        assert pull_fallback["source"] == "log"
        assert pull_fallback["progress"]["activity"]["current"] == 1

        snap_path.write_text("{corrupt json", encoding="utf-8")
        push_err = observe_task_progress(store.layout, task, enable_pull=True)
        assert push_err["status"] == "unavailable"
        assert push_err["observation_state"] == "unavailable"
        assert push_err["source"] == "push"

        snap_path.unlink()
        log_path.unlink()
        no_report = observe_task_progress(store.layout, task, enable_pull=True)
        assert no_report["observation_state"] == "no_report"


# ---------------------------------------------------------------------------
# P0-G3-5: CompositeProjectionSink + LOCAL:70 notification dedup & notify test
# ---------------------------------------------------------------------------


def test_p0_g3_5_composite_sink_notification_dedup_and_notify_test_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shared_root = tmp_path / "proj" / ".qexp"
    runtime_root = tmp_path / "rt"
    durable = storage.DurableStore(codec=_CODEC)
    runtime_root.mkdir(parents=True, exist_ok=True)
    paths = machine.MachinePaths.resolve(runtime_root, allow_volatile_for_test=True)
    paths.ensure_layout()
    machine.MachineIdentity(paths).load_or_initialize(seed="p0-g3-5-seed", now_iso=_NOW_UTC)

    cred_id = notif_store.stage_webhook(runtime_root, _WEBHOOK, store=durable)
    notif_store.replace_policy(
        runtime_root,
        "global",
        0,
        {
            "enabled": True,
            "events": "all",
            "timeout_seconds": 2.0,
            "destination": {
                "provider": "feishu",
                "source": "private_file",
                "credential_id": cred_id,
                "signing": "unsigned",
            },
        },
        store=durable,
    )
    assert stat.S_IMODE(os.lstat(runtime_root / "notifications").st_mode) == 0o700
    assert stat.S_IMODE(os.lstat(notif_store.credential_path(runtime_root, cred_id)).st_mode) == 0o600

    delivered: list[tuple[str, str, str]] = []

    class _MockNotifier:
        name = "feishu"

        def send(self, event: Any, *, webhook: str, secret: str | None, timeout_seconds: float) -> dict[str, Any]:
            storage.locks.assert_lock_stack_empty()
            assert secret is None and timeout_seconds == 2.0
            delivered.append((event.task_id, event.phase, webhook))
            return {"http_status": 200, "business_code": "0"}

    monkeypatch.setitem(notif_delivery.REGISTRY, "feishu", _MockNotifier())

    captured_terminal_events: list[project.DomainEvent] = []
    primary_calls: list[int] = []
    late_sink = _LateSink()
    store = project.ProjectStore(
        shared_root,
        storage=durable,
        projection_sink=late_sink,
        require_class_a_for_multiwriter=False,
    )
    store.initialize_project(actor=_cli_actor(), project_id=_PROJECT_ID)
    proj_sink = ProjectionSinkImpl(store, default_actor=_cli_actor(), storage=durable, locks=store.locks)
    obs_store = ObservationQueryStore(
        proj_sink.observation_index, reader=store.reader, storage=durable, locks=store.locks
    )

    class _SpyPrimary:
        def on_committed_events(self, events: tuple[project.DomainEvent, ...]) -> None:
            primary_calls.append(len(events))
            for ev in events:
                if isinstance(ev, project.TaskUpsertedEvent) and ev.entered_terminal:
                    captured_terminal_events.append(ev)
            proj_sink.on_committed_events(events)

    notif_sink = notif_delivery.NotificationEventSink(
        store.layout,
        runtime_root,
        project_id=_PROJECT_ID.value,
        delivery_fence=lambda: None,
        storage=durable,
        truth_reader=store.reader,
        query_store=obs_store,
        machine_name=_MACHINE.value,
    )
    late_sink.bind(notif_delivery.CompositeProjectionSink(_SpyPrimary(), notif_sink))

    sub = submission.submit_tasks(
        _make_submission_request(names=("cancel-notify",), idempotency_key="idem-g3-notif"),
        shared_root=shared_root,
        runtime_root=runtime_root,
        actor=_cli_actor(),
        activate=False,
        disclosure_stream=io.StringIO(),
        project_store=store,
        require_class_a_for_multiwriter=False,
    )
    assert sub.outcome == "committed" and len(sub.task_ids) == 1
    tid = kernel.TaskId(sub.task_ids[0])

    obs_idx = ObservationIndex(store.layout, storage=durable, locks=store.locks, project_store=store)
    for idx in range(16):
        obs_idx.rebuild_shard(f"{idx:02x}", actor=_cli_actor(), updated_at=datetime.now(timezone.utc))

    frozen = collect_frozen_targets(shared_root, (tid.value,), runtime_root=runtime_root, project_id=_PROJECT_ID)
    cancel_obs = _RecordingLockObserver()
    with observe_lock_contention(cancel_obs):
        cancel_res = cancel_tasks(
            shared_root,
            frozen,
            options=CommandStoreOptions(actor=_cli_actor(), store=store, require_class_a_for_multiwriter=False),
        )
    storage.locks.assert_lock_stack_empty()
    assert any(
        dom == "local" and rank == 70 and name == "policy.lock" and acq
        for dom, rank, name, _mode, acq in cancel_obs.events
    ), f"Expected LOCAL:70 policy.lock acquisition during cancel delivery, saw {cancel_obs.events}"
    assert cancel_res.applied_count == 1
    assert primary_calls
    assert len(captured_terminal_events) == 1
    assert delivered == [(tid.value, "cancelled", _WEBHOOK)]

    # Deterministic SHA-256 claim file created via create_if_absent_json.
    expected_attempt_id = f"{tid.value}-attempt-1"
    expected_key = canonical_json_digest(["feishu", tid.value, expected_attempt_id, "cancelled"])
    claim_path = store.layout.notifications_dir / f"{expected_key}.json"
    assert claim_path.is_file()
    claim_doc = _read_strict_json(claim_path)
    assert claim_doc["state"] == "sent"
    assert claim_doc["notification_key"] == expected_key

    # Explicit notify_test acquires LOCAL:70, succeeds, and leaves claims and authoritative task state untouched.
    notif_dir_before = {p.name: p.read_bytes() for p in sorted(store.layout.notifications_dir.iterdir())}
    task_before = store.reader.read_task(tid, ensure_durable=True)
    assert task_before is not None
    test_obs = _RecordingLockObserver()
    with monkeypatch.context() as mp, observe_lock_contention(test_obs):

        def _forbid_claim(*_args: Any, **_kwargs: Any) -> bool:
            raise AssertionError("notify_test must not invoke claim_notification")

        mp.setattr(notif_delivery, "claim_notification", _forbid_claim)
        test_res = machine_ctl.notify_test(
            runtime_root,
            project_id=_PROJECT_ID.value,
            shared_root=shared_root,
            machine_name=_MACHINE.value,
            allow_volatile_for_test=True,
            storage=durable,
        )
    storage.locks.assert_lock_stack_empty()
    assert any(
        dom == "local" and rank == 70 and name == "policy.lock" and acq
        for dom, rank, name, _mode, acq in test_obs.events
    ), f"Expected LOCAL:70 policy.lock acquisition during notify_test, saw {test_obs.events}"
    assert test_res["http_status"] == 200
    assert len(delivered) == 2
    assert delivered[1][0] == "test-notification"
    notif_dir_after = {p.name: p.read_bytes() for p in sorted(store.layout.notifications_dir.iterdir())}
    assert notif_dir_after == notif_dir_before
    task_after = store.reader.read_task(tid, ensure_durable=True)
    assert task_after is not None
    assert (task_after.rev, task_after.phase, task_after.updated_at) == (
        task_before.rev,
        task_before.phase,
        task_before.updated_at,
    )

    # Replay the real terminal event AFTER notify_test and verify continued dedup suppression.
    notif_sink.on_committed_events(tuple(captured_terminal_events))
    assert len(delivered) == 2


# ---------------------------------------------------------------------------
# Isolated python -I runpy smoke for entry.cli --help and entry.runner --guardian --help
# ---------------------------------------------------------------------------


def test_entry_cli_and_runner_guardian_help_runpy_isolated() -> None:
    env = _clean_isolated_env(pythonpath=_SRC_ROOT)
    cli_probe = (
        f"import runpy, sys; sys.path.insert(0, {os.fspath(_SRC_ROOT)!r}); "
        "from qqtools.plugins.qexp._pkg import PACKAGE_ROOT; "
        "assert PACKAGE_ROOT == 'qqtools.plugins.qexp', PACKAGE_ROOT; "
        "sys.argv = ['qexp', '--help']; "
        "rc = 0\n"
        "try:\n"
        "    runpy.run_module('qqtools.plugins.qexp.entry.cli', run_name='__main__')\n"
        "except SystemExit as exc:\n"
        "    rc = exc.code if type(exc.code) is int else 1\n"
        "raise SystemExit(rc)"
    )
    cli_res = subprocess.run(
        [sys.executable, "-I", "-c", cli_probe],
        env=env,
        capture_output=True,
        text=True,
        timeout=10.0,
        check=False,
    )
    assert cli_res.returncode == 0, f"entry.cli --help failed: {cli_res.stderr}"
    assert "Everyday Commands:" in cli_res.stdout
    assert "Management Commands:" in cli_res.stdout
    assert "Admin & Recovery Commands:" in cli_res.stdout

    runner_probe = (
        f"import runpy, sys; sys.path.insert(0, {os.fspath(_SRC_ROOT)!r}); "
        "from qqtools.plugins.qexp._pkg import PACKAGE_ROOT; "
        "assert PACKAGE_ROOT == 'qqtools.plugins.qexp', PACKAGE_ROOT; "
        "sys.argv = ['qexp-runner', '--guardian', '--help']; "
        "rc = 0\n"
        "try:\n"
        "    runpy.run_module('qqtools.plugins.qexp.entry.runner', run_name='__main__')\n"
        "except SystemExit as exc:\n"
        "    rc = exc.code if type(exc.code) is int else 1\n"
        "assert not any(m.startswith('qqtools.plugins.qexp.project') for m in sys.modules); "
        "raise SystemExit(rc)"
    )
    runner_res = subprocess.run(
        [sys.executable, "-I", "-c", runner_probe],
        env=env,
        capture_output=True,
        text=True,
        timeout=10.0,
        check=False,
    )
    assert runner_res.returncode == 0, f"entry.runner --guardian --help failed: {runner_res.stderr}"
    assert "--expected-runner-pid" in runner_res.stdout


def test_wave4a_l3_clean_break_ops_rehearsal(tmp_path: Path) -> None:
    """Rehearse Owner-approved L3 cutover: fail-closed legacy roots -> snapshot -> fresh Format-7 init."""
    # 1. Legacy nested Format 5 / Format 6 / nested-Format-7 roots fail closed without mutating files.
    for idx, legacy_doc in enumerate(
        (
            {"schema": {"version": 5}},
            {"schema": {"version": 6, "required_capabilities": ["task-events-v2"]}},
            {"schema": {"version": 7, "required_capabilities": ["task-events-v2", "ranked-queue-v1"]}},
        )
    ):
        legacy_root = tmp_path / f"legacy-{idx}" / ".qexp"
        schema_file = legacy_root / "schema" / "version.json"
        schema_file.parent.mkdir(parents=True, exist_ok=True)
        raw_legacy = canonical_json_bytes(legacy_doc, record_type="legacy_schema")
        schema_file.write_bytes(raw_legacy)
        with pytest.raises(kernel.FailClosedError):
            project.validate_project_schema(legacy_root, storage=storage.DurableStore())
        # Fail-closed check never mutates legacy root bytes (rollback point intact).
        assert schema_file.read_bytes() == raw_legacy

    # 2. Snapshot legacy root, initialize fresh Format-7 project + runtime, and verify flat schema.
    snapshot_dir = tmp_path / "snapshot-legacy-1"
    shutil.copytree(tmp_path / "legacy-1" / ".qexp", snapshot_dir)
    assert (snapshot_dir / "schema" / "version.json").is_file()

    fresh_shared = tmp_path / "fresh-proj" / ".qexp"
    fresh_rt = tmp_path / "fresh-rt"
    setup_lifecycle.init_agent_runtime(fresh_rt, machine_name=_MACHINE.value, allow_volatile_for_test=True)
    setup_lifecycle.init_project(fresh_shared, project_id=_PROJECT_ID.value, machine_name=_MACHINE.value)
    flat_schema = decode_strict_json(
        (fresh_shared / "schema" / "version.json").read_bytes(), max_bytes=4096, record_type="schema"
    )
    assert flat_schema["name"] == "qexp-runtime"
    assert flat_schema["format"] == 7
    assert flat_schema["minimum_reader_format"] == 7
    assert "schema" not in flat_schema and "required_capabilities" not in flat_schema
    # Static Format-7 admin upgrade shell reports no active upgrade without mutating anything.
    from qqtools.plugins.qexp.app.commands.admin_ops import admin_upgrade_action

    upg = admin_upgrade_action("validate", shared_root=fresh_shared)
    assert upg.active_upgrade is False
    assert upg.status == "no_active_upgrade"
    assert upg.schema_format == 7

    # P2-1: CLI admin qualify-mount exposes two-endpoint flags documented in the L3 runbook.
    from qqtools.plugins.qexp.app.cli.parser import build_parser

    parsed_qm = build_parser().parse_args(
        [
            "admin",
            "qualify-mount",
            "--project",
            str(fresh_shared),
            "--mode",
            "two_endpoint",
            "--role",
            "alpha",
            "--probe-run-id",
            "cutover-run-1",
            "--rounds",
            "16",
            "--barrier-timeout",
            "15.0",
            "--json",
        ]
    )
    assert parsed_qm.mode == "two_endpoint"
    assert parsed_qm.role == "alpha"
    assert parsed_qm.probe_run_id == "cutover-run-1"
    assert parsed_qm.rounds == 16
    assert parsed_qm.barrier_timeout == 15.0
