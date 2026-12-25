"""Integration tests for ``app.commands.submission`` and ``app.commands.activation``."""

from __future__ import annotations

import io
import os
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import _pkg, kernel, machine, project, storage
from qqtools.plugins.qexp.app.commands import activation, context, submission
from qqtools.plugins.qexp.app.commands.models import OperationalError
from qqtools.plugins.qexp.project.submission import SubmissionAbortResult

pytestmark = pytest.mark.integration

_MACHINE = kernel.MachineName("gpu-01")
_PROJECT_ID = kernel.ProjectId("proj-sub-act-test")
_RUNTIME_ID = kernel.RuntimeId("d" * 64)


def _utc_now() -> str:
    return kernel.format_utc_seconds(datetime.now(timezone.utc))


def _cli_actor() -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=_MACHINE)


def _init_project(tmp_path: Path) -> tuple[Path, Path, project.ProjectStore]:
    shared_root = tmp_path / "proj" / ".qexp"
    runtime_root = tmp_path / "runtime"
    dur = storage.DurableStore()
    store = project.ProjectStore(shared_root, storage=dur, require_class_a_for_multiwriter=False)
    store.initialize_project(actor=_cli_actor(), project_id=_PROJECT_ID)
    paths = machine.MachinePaths.resolve(runtime_root, allow_volatile_for_test=True)
    paths.ensure_layout()
    ident = machine.MachineIdentity(paths)
    ident.load_or_initialize(seed="test-seed-cmd1")
    return shared_root, runtime_root, store


def _spawn_sleeper() -> tuple[subprocess.Popen[bytes], int, int, kernel.BootId]:
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    scope = storage.os_env.current_process_scope()
    obs = storage.os_env.observe_process_identity(proc.pid)
    assert obs.state == "present" and obs.stat is not None
    return proc, proc.pid, obs.stat.start_time_ticks, kernel.BootId(scope.boot_id)


def _terminate_quietly(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=3.0)


def _init_lifecycle_store(tmp_path: Path) -> tuple[machine.MachinePaths, machine.AgentLifecycleStore, kernel.RuntimeId]:
    runtime_root = tmp_path / "mach"
    paths = machine.MachinePaths.resolve(runtime_root, allow_volatile_for_test=True)
    paths.ensure_layout()
    ident_rec = machine.MachineIdentity(paths).load_or_initialize(seed="lifecycle-seed-cmd1")
    lc = machine.AgentLifecycleStore(paths)
    res = lc.initialize_fresh(runtime_id=ident_rec.runtime_id, registry_revision=kernel.Revision(0))
    assert isinstance(res, machine.LifecycleHandoffRecord)
    return paths, lc, ident_rec.runtime_id


def _make_request(
    *,
    name: str = "job-a",
    command: tuple[str, ...] = ("python3", "-c", "print('hi')"),
    requested_gpus: int = 1,
    requested_cpus: int | None = None,
    idempotency_key: str | None = None,
    depends_on: tuple[kernel.TaskId, ...] = (),
    group: kernel.GroupName | None = None,
    create_group: bool = False,
    env: dict[str, str] | None = None,
    placement: kernel.TaskPlacement | None = None,
) -> project.SubmissionRequest:
    lane = kernel.Lane.GPU if requested_gpus > 0 else kernel.Lane.CPU
    eff_placement = (
        placement
        if placement is not None
        else (
            kernel.TaskPlacement(mode=kernel.PlacementMode.GROUP, machines=())
            if group is not None
            else kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(_MACHINE,))
        )
    )
    item = project.SubmissionItemInput(
        command=command,
        working_directory="/tmp",
        lane=lane,
        requested_gpus=requested_gpus,
        requested_cpus=requested_cpus,
        name=name,
        env=env,
        placement=eff_placement,
        depends_on_task_ids=depends_on,
    )
    return project.SubmissionRequest(
        items=(item,),
        target_group=group,
        create_group=create_group,
        idempotency_key=idempotency_key,
    )


def _write_active_record(
    lc: machine.AgentLifecycleStore,
    runtime_id: kernel.RuntimeId,
    owner: machine.LifecycleOwner,
    *,
    startup_sequence: int | None = None,
    local_wake_turn: int = 0,
) -> machine.LifecycleHandoffRecord:
    del startup_sequence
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
            local_wake_turn=max(cur.local_wake_turn, local_wake_turn),
        )

    res = lc.locked_update(_mut, blocking=True)
    assert isinstance(res, machine.LifecycleHandoffRecord)
    return res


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


# ---------------------------------------------------------------------------
# 1. Two-phase PREPARED normal commit, @last update, idempotent replay, dry_run
# ---------------------------------------------------------------------------


def test_submit_two_phase_commit_disclosure_last_pointer_and_replay(tmp_path: Path) -> None:
    shared_root, runtime_root, _ = _init_project(tmp_path)
    actor = _cli_actor()

    # dry_run preview leaves no @last pointer and no committed tasks.
    preview_buf = io.StringIO()
    preview_res = submission.submit_tasks(
        _make_request(name="preview-job", idempotency_key="idem-preview"),
        shared_root=shared_root,
        runtime_root=runtime_root,
        actor=actor,
        dry_run=True,
        activate=False,
        disclosure_stream=preview_buf,
        require_class_a_for_multiwriter=False,
    )
    assert preview_res.outcome == "preview"
    assert preview_res.preview is not None and preview_res.preview["item_count"] == 1
    assert preview_buf.getvalue() == ""
    assert context.load_last_pointer(runtime_root, _PROJECT_ID) is None

    # Normal commit: callback runs lock-free, disclosure line flushed, @last updated.
    prepared_events: list[project.PreparedSubmission] = []

    def _on_prepared(prep: project.PreparedSubmission) -> None:
        storage.assert_lock_stack_empty()
        prepared_events.append(prep)

    buf1 = io.StringIO()
    res1 = submission.submit_tasks(
        _make_request(name="first-job", idempotency_key="idem-1"),
        shared_root=shared_root,
        runtime_root=runtime_root,
        actor=actor,
        activate=False,
        disclosure_stream=buf1,
        on_prepared=_on_prepared,
        require_class_a_for_multiwriter=False,
    )
    assert res1.outcome == "committed"
    assert len(res1.task_ids) == 1
    assert len(prepared_events) == 1
    assert res1.operation_id == prepared_events[0].operation_id.value
    assert f"qexp: prepared operation={res1.operation_id} idempotency_key=idem-1" in buf1.getvalue()
    last1 = context.load_last_pointer(runtime_root, _PROJECT_ID)
    assert last1 is not None and last1.task_id == res1.task_ids[0]

    # Submit a second task so @last advances to task 2.
    buf2 = io.StringIO()
    res2 = submission.submit_tasks(
        _make_request(name="second-job", idempotency_key="idem-2"),
        shared_root=shared_root,
        runtime_root=runtime_root,
        actor=actor,
        activate=False,
        disclosure_stream=buf2,
        require_class_a_for_multiwriter=False,
    )
    assert res2.outcome == "committed"
    last2 = context.load_last_pointer(runtime_root, _PROJECT_ID)
    assert last2 is not None and last2.task_id == res2.task_ids[0]

    # Replay idem-1: returns same task_ids, does NOT overwrite @last.
    replay_res = submission.submit_tasks(
        _make_request(name="first-job", idempotency_key="idem-1"),
        shared_root=shared_root,
        runtime_root=runtime_root,
        actor=actor,
        activate=False,
        disclosure_stream=io.StringIO(),
        require_class_a_for_multiwriter=False,
    )
    assert replay_res.outcome == "committed"
    assert replay_res.task_ids == res1.task_ids
    last_after = context.load_last_pointer(runtime_root, _PROJECT_ID)
    assert last_after is not None and last_after.task_id == res2.task_ids[0]


def test_submit_last_pointer_failure_is_warning_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shared_root, runtime_root, _ = _init_project(tmp_path)

    def _boom(*_args: Any, **_kwargs: Any) -> Path:
        raise OSError("disk full")

    monkeypatch.setattr(submission, "save_last_pointer", _boom)
    res = submission.submit_tasks(
        _make_request(name="warn-job", idempotency_key="idem-warn"),
        shared_root=shared_root,
        runtime_root=runtime_root,
        actor=_cli_actor(),
        activate=False,
        disclosure_stream=io.StringIO(),
        require_class_a_for_multiwriter=False,
    )
    assert res.outcome == "committed"
    assert len(res.task_ids) == 1
    assert any("@last" in w for w in res.warnings)


# ---------------------------------------------------------------------------
# 2. Disclosure faults: BrokenPipeError, KeyboardInterrupt, failed abort
# ---------------------------------------------------------------------------


class _FailingStream:
    def __init__(self, exc: BaseException) -> None:
        self._exc = exc

    def write(self, _text: str) -> int:
        raise self._exc

    def flush(self) -> None:
        return None


@pytest.mark.parametrize(
    ("exc", "use_callback"),
    [
        (BrokenPipeError("broken pipe"), False),
        (KeyboardInterrupt("ctrl-c"), True),
    ],
)
def test_submit_disclosure_fault_aborts_when_cas_wins(tmp_path: Path, exc: BaseException, use_callback: bool) -> None:
    shared_root, runtime_root, store = _init_project(tmp_path)

    def _cb(_prep: project.PreparedSubmission) -> None:
        raise exc

    res = submission.submit_tasks(
        _make_request(name="abort-job", idempotency_key=f"idem-abort-{int(use_callback)}"),
        shared_root=shared_root,
        runtime_root=runtime_root,
        actor=_cli_actor(),
        activate=False,
        disclosure_stream=io.StringIO() if use_callback else _FailingStream(exc),  # type: ignore[arg-type]
        on_prepared=_cb if use_callback else None,
        require_class_a_for_multiwriter=False,
    )
    assert res.outcome == "rejected"
    assert res.task_ids == ()
    assert res.error is not None
    assert res.error["status"] == "aborted"
    assert res.error["code"] == "submission_aborted"
    assert res.operation_id is not None
    manifest = store.reader.read_submission_manifest(kernel.OperationId(res.operation_id), ensure_durable=True)
    assert manifest is not None and manifest.state == "ABORTED"


def test_submit_disclosure_fault_with_failed_abort_raises_commit_unknown(tmp_path: Path) -> None:
    shared_root, runtime_root, store = _init_project(tmp_path)

    class _AbortFailingStore:
        def __getattr__(self, name: str) -> Any:
            return getattr(store, name)

        def abort_submission(self, *_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("abort CAS lost or IO failed")

    with pytest.raises(OperationalError) as exc_info:
        submission.submit_tasks(
            _make_request(name="unknown-job", idempotency_key="idem-unknown-1"),
            shared_root=shared_root,
            runtime_root=runtime_root,
            actor=_cli_actor(),
            activate=False,
            disclosure_stream=_FailingStream(BrokenPipeError("pipe closed")),  # type: ignore[arg-type]
            project_store=_AbortFailingStore(),  # type: ignore[arg-type]
            require_class_a_for_multiwriter=False,
        )
    err = exc_info.value
    assert err.code == "commit_unknown"
    assert err.details["idempotency_key"] == "idem-unknown-1"
    op_id = str(err.details["operation_id"])
    manifest = store.reader.read_submission_manifest(kernel.OperationId(op_id), ensure_durable=True)
    assert manifest is not None and manifest.state == "PREPARED"


def test_submit_disclosure_fault_with_already_committed_abort_raises_commit_unknown(tmp_path: Path) -> None:
    shared_root, runtime_root, store = _init_project(tmp_path)

    class _AlreadyCommittedAbortStore:
        def __getattr__(self, name: str) -> Any:
            return getattr(store, name)

        def abort_submission(self, op_id: kernel.OperationId, *_args: Any, **_kwargs: Any) -> SubmissionAbortResult:
            man = store.reader.read_submission_manifest(op_id, ensure_durable=True)
            assert man is not None
            return SubmissionAbortResult(status="already_committed", operation_id=op_id, manifest=man)

    with pytest.raises(OperationalError) as exc_info:
        submission.submit_tasks(
            _make_request(name="unknown-committed", idempotency_key="idem-unknown-2"),
            shared_root=shared_root,
            runtime_root=runtime_root,
            actor=_cli_actor(),
            activate=False,
            disclosure_stream=_FailingStream(OSError("stderr closed")),  # type: ignore[arg-type]
            project_store=_AlreadyCommittedAbortStore(),  # type: ignore[arg-type]
            require_class_a_for_multiwriter=False,
        )
    assert exc_info.value.code == "commit_unknown"
    assert exc_info.value.details["idempotency_key"] == "idem-unknown-2"
    assert exc_info.value.details["operation_id"]


# ---------------------------------------------------------------------------
# 3. Committed submission with failed local activation preserves committed
# ---------------------------------------------------------------------------


def test_submit_activation_failure_preserves_committed_and_task_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shared_root, runtime_root, _ = _init_project(tmp_path)

    def _fail_activation(*_args: Any, **_kwargs: Any) -> activation.ActivationResult:
        return activation.ActivationResult(
            outcome="failed",
            reason=kernel.ReasonRef("activation", "spawn_failed"),
            detail="no agent binary",
        )

    monkeypatch.setattr(submission, "ensure_local_agent_active", _fail_activation)
    res = submission.submit_tasks(
        _make_request(name="committed-act-fail", idempotency_key="idem-act-fail"),
        shared_root=shared_root,
        runtime_root=runtime_root,
        actor=_cli_actor(),
        activate=True,
        disclosure_stream=io.StringIO(),
        require_class_a_for_multiwriter=False,
    )
    assert res.outcome == "committed"
    assert len(res.task_ids) == 1
    assert res.activation is not None
    assert res.activation["activation_failed"] is True
    assert res.activation["remediation"].startswith("qexp --runtime-root ")
    assert res.activation["remediation"].endswith(" agent start")
    assert any("agent start" in w and "Do not resubmit" in w for w in res.warnings)


def test_submit_activation_exception_preserves_committed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shared_root, runtime_root, _ = _init_project(tmp_path)

    def _boom_activation(*_args: Any, **_kwargs: Any) -> activation.ActivationResult:
        raise RuntimeError("unexpected activation crash")

    monkeypatch.setattr(submission, "ensure_local_agent_active", _boom_activation)
    res = submission.submit_tasks(
        _make_request(name="committed-act-exc", idempotency_key="idem-act-exc"),
        shared_root=shared_root,
        runtime_root=runtime_root,
        actor=_cli_actor(),
        activate=True,
        disclosure_stream=io.StringIO(),
        require_class_a_for_multiwriter=False,
    )
    assert res.outcome == "committed"
    assert len(res.task_ids) == 1
    assert res.activation is not None and res.activation["activation_failed"] is True
    assert any("agent start" in w for w in res.warnings)


# ---------------------------------------------------------------------------
# 4. clone_task read-only lookup + overrides + commit
# ---------------------------------------------------------------------------


def test_clone_task_reads_source_readonly_and_applies_overrides(tmp_path: Path) -> None:
    shared_root, runtime_root, store = _init_project(tmp_path)
    actor = _cli_actor()

    dep_res = submission.submit_tasks(
        _make_request(name="dep-task", idempotency_key="idem-dep"),
        shared_root=shared_root,
        runtime_root=runtime_root,
        actor=actor,
        activate=False,
        disclosure_stream=io.StringIO(),
        require_class_a_for_multiwriter=False,
    )
    dep_tid = kernel.TaskId(dep_res.task_ids[0])

    src_res = submission.submit_tasks(
        _make_request(
            name="orig-job",
            command=("python3", "-c", "print('orig')"),
            requested_gpus=2,
            env={"FOO": "bar"},
            idempotency_key="idem-src",
        ),
        shared_root=shared_root,
        runtime_root=runtime_root,
        actor=actor,
        activate=False,
        disclosure_stream=io.StringIO(),
        require_class_a_for_multiwriter=False,
    )
    src_tid = src_res.task_ids[0]

    cloned = submission.clone_task(
        src_tid,
        shared_root=shared_root,
        runtime_root=runtime_root,
        actor=actor,
        command=("python3", "-c", "print('cloned')"),
        requested_gpus=0,
        requested_cpus=4,
        name="cloned-job",
        group="exp-grp",
        create_group=True,
        env={"BAZ": "qux"},
        depends_on_task_ids=(dep_tid,),
        priority="high",
        placement={"mode": "group"},
        activate=False,
        disclosure_stream=io.StringIO(),
        require_class_a_for_multiwriter=False,
    )
    assert cloned.outcome == "committed"
    assert len(cloned.task_ids) == 1
    assert cloned.task_ids[0] != src_tid
    assert cloned.group_name == "exp-grp"
    assert cloned.idempotency_key is not None and cloned.idempotency_key.startswith("clone:")

    cloned_agg = store.reader.read_task(kernel.TaskId(cloned.task_ids[0]), ensure_durable=True)
    assert cloned_agg is not None
    assert cloned_agg.name == "cloned-job"
    assert cloned_agg.spec_ref.lane is kernel.Lane.CPU
    assert cloned_agg.spec_ref.requested_gpus == 0
    assert cloned_agg.spec_ref.requested_cpus == 4
    assert cloned_agg.depends_on_task_ids == (dep_tid,)
    spec = cloned_agg.spec_ref.inline_spec
    assert spec is not None and list(spec["command"]) == ["python3", "-c", "print('cloned')"]
    env_spec = store.reader.read_task_env(cloned_agg.task_id, ensure_durable=True)
    assert env_spec is not None and dict(env_spec.explicit_env) == {"BAZ": "qux"}

    # Missing source fails cleanly with clone_source_unavailable.
    missing_tid = kernel.TaskId.from_entropy(b"\x99" * 8)
    with pytest.raises(OperationalError) as exc_info:
        submission.clone_task(
            missing_tid,
            shared_root=shared_root,
            runtime_root=runtime_root,
            actor=actor,
            activate=False,
            disclosure_stream=io.StringIO(),
            require_class_a_for_multiwriter=False,
        )
    assert exc_info.value.code == "clone_source_unavailable"


# ---------------------------------------------------------------------------
# 5. AgentLifecycleStore Rank 15 EXITING handover, wake turn, and safe stop
# ---------------------------------------------------------------------------


def test_activation_exiting_live_activator_attaches_without_double_spawn(tmp_path: Path) -> None:
    paths, lc, runtime_id = _init_lifecycle_store(tmp_path)
    owner_proc, owner_pid, owner_ticks, boot_id = _spawn_sleeper()
    act_a_proc, act_a_pid, act_a_ticks, _ = _spawn_sleeper()
    new_proc, new_pid, new_ticks, _ = _spawn_sleeper()
    try:
        old_owner = machine.LifecycleOwner(kernel.InstanceId("1" * 32), boot_id, owner_pid, owner_ticks)
        live_handover = machine.LifecycleHandover(
            activator_principal="cli:1000",
            activation_request_id=kernel.RequestId("req-live-a"),
            activator_boot_id=boot_id,
            activator_pid=act_a_pid,
            activator_start_ticks=act_a_ticks,
            claimed_at=_utc_now(),
        )
        _write_exiting_record(lc, runtime_id, old_owner, owner_exited=False, handover=live_handover)

        spawn_calls: list[Path] = []

        def _spawn_b(mp: machine.MachinePaths) -> int:
            spawn_calls.append(mp.root)
            return new_pid

        def _complete_handover_a() -> None:
            time.sleep(0.15)
            new_owner = machine.LifecycleOwner(kernel.InstanceId("2" * 32), boot_id, new_pid, new_ticks)
            _write_active_record(lc, runtime_id, new_owner)

        thread = threading.Thread(target=_complete_handover_a, daemon=True)
        thread.start()
        res = activation.ensure_local_agent_active(
            paths.root,
            timeout_seconds=3.0,
            allow_volatile_for_test=True,
            spawn_agent=_spawn_b,
            poll_interval_seconds=0.02,
        )
        thread.join(timeout=2.0)

        assert res.outcome == "already_running"
        assert res.instance_id == "2" * 32
        assert res.pid == new_pid
        assert res.detail == "attached_to_existing_handover"
        assert spawn_calls == []
    finally:
        _terminate_quietly(owner_proc)
        _terminate_quietly(act_a_proc)
        _terminate_quietly(new_proc)


@pytest.mark.parametrize("mismatch_boot", [False, True])
def test_activation_exiting_dead_or_rebooted_activator_taken_over(tmp_path: Path, mismatch_boot: bool) -> None:
    paths, lc, runtime_id = _init_lifecycle_store(tmp_path)
    new_proc, new_pid, new_ticks, boot_id = _spawn_sleeper()
    try:
        old_owner = machine.LifecycleOwner(kernel.InstanceId("3" * 32), boot_id, 999_991, 1)
        if mismatch_boot:
            handover_boot = kernel.BootId("00000000-0000-0000-0000-000000000000")
            dead_pid = os.getpid()
            dead_ticks = 1
        else:
            dead_proc, dead_pid, dead_ticks, _ = _spawn_sleeper()
            dead_proc.kill()
            dead_proc.wait(timeout=3.0)
            handover_boot = boot_id

        stale_handover = machine.LifecycleHandover(
            activator_principal="cli:1000",
            activation_request_id=kernel.RequestId("req-dead-a"),
            activator_boot_id=handover_boot,
            activator_pid=dead_pid,
            activator_start_ticks=dead_ticks,
            claimed_at=_utc_now(),
        )
        _write_exiting_record(lc, runtime_id, old_owner, owner_exited=True, handover=stale_handover)

        spawn_calls: list[Path] = []

        def _spawn_b(mp: machine.MachinePaths, instance_id: kernel.InstanceId) -> int:
            spawn_calls.append(mp.root)
            owner = machine.LifecycleOwner(instance_id, boot_id, new_pid, new_ticks)
            threading.Thread(target=lambda: _write_active_record(lc, runtime_id, owner), daemon=True).start()
            return new_pid

        res = activation.ensure_local_agent_active(
            paths.root,
            timeout_seconds=3.0,
            allow_volatile_for_test=True,
            spawn_agent=_spawn_b,
            poll_interval_seconds=0.02,
        )
        assert res.outcome == "handed_over"
        assert res.instance_id is not None
        assert res.pid == new_pid
        assert spawn_calls == [paths.root]
    finally:
        _terminate_quietly(new_proc)


def test_activation_active_owner_bumps_wake_turn_and_returns_already_running(tmp_path: Path) -> None:
    paths, lc, runtime_id = _init_lifecycle_store(tmp_path)
    proc, pid, ticks, boot_id = _spawn_sleeper()
    try:
        owner = machine.LifecycleOwner(kernel.InstanceId("5" * 32), boot_id, pid, ticks)
        _write_active_record(lc, runtime_id, owner, local_wake_turn=7)
        spawn_calls: list[Path] = []

        res = activation.ensure_local_agent_active(
            paths.root,
            timeout_seconds=2.0,
            allow_volatile_for_test=True,
            spawn_agent=lambda mp: spawn_calls.append(mp.root) or 1,
        )
        assert res.outcome == "already_running"
        assert res.instance_id == "5" * 32
        assert res.pid == pid
        assert spawn_calls == []
        updated = lc.read_lifecycle_readonly()
        assert updated is not None and updated.local_wake_turn == 8
    finally:
        _terminate_quietly(proc)


def test_stop_local_agent_rejects_stale_pid_without_sigterm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths, lc, runtime_id = _init_lifecycle_store(tmp_path)
    proc, pid, ticks, boot_id = _spawn_sleeper()
    try:
        # Wrong start_ticks simulates PID reuse: must NOT signal the live sleeper.
        stale_owner = machine.LifecycleOwner(kernel.InstanceId("6" * 32), boot_id, pid, ticks + 9999)
        _write_active_record(lc, runtime_id, stale_owner)

        sig_calls: list[tuple[int, int]] = []
        kill_calls: list[tuple[int, int]] = []
        real_sig = storage.os_env.signal_exact_process
        real_kill = os.kill

        def _spy_sig(target_pid: int, target_ticks: int, signum: int, **kw: Any) -> Any:
            sig_calls.append((target_pid, signum))
            return real_sig(target_pid, target_ticks, signum, **kw)

        def _spy_kill(target_pid: int, signum: int) -> None:
            if signum != 0:
                kill_calls.append((target_pid, signum))
            real_kill(target_pid, signum)

        monkeypatch.setattr(storage.os_env, "signal_exact_process", _spy_sig)
        monkeypatch.setattr(os, "kill", _spy_kill)

        stop_res = activation.stop_local_agent(paths.root, timeout_seconds=2.0, allow_volatile_for_test=True)
        assert stop_res.outcome == "already_stopped"
        assert stop_res.pid == pid
        assert stop_res.reason is not None and stop_res.reason.code == "exited_reused"
        assert sig_calls == []
        assert kill_calls == []
        assert proc.poll() is None
    finally:
        _terminate_quietly(proc)


def test_stop_and_restart_live_agent_and_default_spawn_uses_pkg_module_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths, lc, runtime_id = _init_lifecycle_store(tmp_path)
    proc1, pid1, ticks1, boot_id = _spawn_sleeper()
    proc2, pid2, ticks2, _ = _spawn_sleeper()
    try:
        owner1 = machine.LifecycleOwner(kernel.InstanceId("7" * 32), boot_id, pid1, ticks1)
        _write_active_record(lc, runtime_id, owner1)

        def _spawn_restart(_mp: machine.MachinePaths, instance_id: kernel.InstanceId) -> int:
            owner2 = machine.LifecycleOwner(instance_id, boot_id, pid2, ticks2)
            threading.Thread(target=lambda: _write_active_record(lc, runtime_id, owner2), daemon=True).start()
            return pid2

        restarted = activation.restart_local_agent(
            paths.root,
            timeout_seconds=3.0,
            allow_volatile_for_test=True,
            spawn_agent=_spawn_restart,
            poll_interval_seconds=0.02,
        )
        assert restarted.outcome == "started"
        assert restarted.instance_id is not None
        assert restarted.pid == pid2
        assert proc1.poll() is not None

        # Verify default spawn argv uses _pkg.module_path("entry.agent") and start_new_session=True.
        captured: dict[str, Any] = {}

        class _FakePopen:
            pid = pid2

        def _fake_popen(argv: list[str], **kwargs: Any) -> _FakePopen:
            captured["argv"] = argv
            captured["kwargs"] = kwargs
            return _FakePopen()

        monkeypatch.setattr(subprocess, "Popen", _fake_popen)
        spawned = activation._default_spawn_agent(paths, instance_id=kernel.InstanceId("9" * 32))
        assert spawned.pid == pid2
        assert captured["argv"][:4] == [sys.executable, "-m", _pkg.module_path("entry.agent"), "--runtime-root"]
        assert captured["kwargs"]["start_new_session"] is True
    finally:
        _terminate_quietly(proc1)
        _terminate_quietly(proc2)


# ---------------------------------------------------------------------------
# 6. R1 review regressions (P1 #1-#4, P2 #5-#8)
# ---------------------------------------------------------------------------


def test_submit_keyless_commit_unknown_reconciles_with_disclosed_key(tmp_path: Path) -> None:
    shared_root, runtime_root, store = _init_project(tmp_path)

    class _AbortFailingStore:
        def __getattr__(self, name: str) -> Any:
            return getattr(store, name)

        def abort_submission(self, *_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("abort lost")

    req = _make_request(name="keyless-job", idempotency_key=None)
    with pytest.raises(OperationalError) as exc_info:
        submission.submit_tasks(
            req,
            shared_root=shared_root,
            runtime_root=runtime_root,
            actor=_cli_actor(),
            activate=False,
            disclosure_stream=_FailingStream(BrokenPipeError("pipe gone")),  # type: ignore[arg-type]
            project_store=_AbortFailingStore(),  # type: ignore[arg-type]
            require_class_a_for_multiwriter=False,
        )
    disclosed_key = str(exc_info.value.details["idempotency_key"])
    op_id = str(exc_info.value.details["operation_id"])
    assert disclosed_key.startswith("submit:")

    # Retrying with the disclosed key reconciles the exact same prepared operation with zero duplicates.
    reconciled = submission.submit_tasks(
        _make_request(name="keyless-job", idempotency_key=disclosed_key),
        shared_root=shared_root,
        runtime_root=runtime_root,
        actor=_cli_actor(),
        activate=False,
        disclosure_stream=io.StringIO(),
        require_class_a_for_multiwriter=False,
    )
    assert reconciled.outcome == "committed"
    assert reconciled.operation_id == op_id
    assert len(reconciled.task_ids) == 1

    replayed = submission.submit_tasks(
        _make_request(name="keyless-job", idempotency_key=disclosed_key),
        shared_root=shared_root,
        runtime_root=runtime_root,
        actor=_cli_actor(),
        activate=False,
        disclosure_stream=io.StringIO(),
        require_class_a_for_multiwriter=False,
    )
    assert replayed.outcome == "committed"
    assert replayed.operation_id == op_id
    assert replayed.task_ids == reconciled.task_ids


def test_submit_multi_task_activation_failure_keyboard_interrupt_and_closed_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shared_root, runtime_root, _ = _init_project(tmp_path)
    items = tuple(
        project.SubmissionItemInput(
            command=("python3", "-c", f"print({i})"),
            working_directory="/tmp",
            lane=kernel.Lane.GPU,
            requested_gpus=1,
            name=f"multi-{i}",
            placement=kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(_MACHINE,)),
        )
        for i in range(3)
    )
    req = project.SubmissionRequest(items=items, idempotency_key="idem-multi-3")

    def _boom_last(*_args: Any, **_kwargs: Any) -> Path:
        raise OSError("readonly runtime")

    def _interrupt_activation(*_args: Any, **_kwargs: Any) -> activation.ActivationResult:
        raise KeyboardInterrupt("user ctrl-c post-commit")

    closed_stream = io.StringIO()
    closed_stream.write("ready")
    closed_stream.close()
    monkeypatch.setattr(submission, "save_last_pointer", _boom_last)
    monkeypatch.setattr(submission, "ensure_local_agent_active", _interrupt_activation)

    class _CloseAfterDisclosure:
        def __init__(self) -> None:
            self._buf = io.StringIO()

        def write(self, text: str) -> int:
            return self._buf.write(text)

        def flush(self) -> None:
            self._buf.close()

    res = submission.submit_tasks(
        req,
        shared_root=shared_root,
        runtime_root=runtime_root,
        actor=_cli_actor(),
        activate=True,
        disclosure_stream=_CloseAfterDisclosure(),  # type: ignore[arg-type]
        require_class_a_for_multiwriter=False,
    )
    assert res.outcome == "committed"
    assert len(res.task_ids) == 3
    assert res.activation is not None and res.activation["activation_failed"] is True
    assert res.activation["remediation"].startswith("qexp --runtime-root ")
    assert res.activation["remediation"].endswith(" agent start")
    assert any("@last" in w for w in res.warnings)
    assert any("agent start" in w and "Do not resubmit" in w for w in res.warnings)


def test_submit_wires_composite_projection_sink_and_isolates_notification_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shared_root, runtime_root, _ = _init_project(tmp_path)
    seen_events: list[tuple[project.DomainEvent, ...]] = []

    class _FailingNotifSink:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def on_committed_events(self, events: tuple[project.DomainEvent, ...]) -> None:
            seen_events.append(events)
            raise RuntimeError("notification boom")

    monkeypatch.setattr(submission, "NotificationEventSink", _FailingNotifSink)
    res = submission.submit_tasks(
        _make_request(name="wired-sink-job", idempotency_key="idem-wired-sink"),
        shared_root=shared_root,
        runtime_root=runtime_root,
        actor=_cli_actor(),
        activate=False,
        disclosure_stream=io.StringIO(),
        require_class_a_for_multiwriter=False,
    )
    assert res.outcome == "committed"
    assert len(seen_events) == 1
    assert any(isinstance(ev, project.SubmissionCommittedEvent) for ev in seen_events[0])

    # Observation index (primary sink) still received the committed task despite secondary error.
    from qqtools.plugins.qexp.app.queries import QueryFacade, inspect_task
    from qqtools.plugins.qexp.projections.observation import ObservationIndex, observation_shard_hex

    dur = storage.DurableStore()
    tid = kernel.TaskId(res.task_ids[0])
    facade = QueryFacade(runtime_root, shared_root=shared_root, process_wide_guard=False, store=dur)
    obs_index = ObservationIndex(
        project.ProjectLayout(shared_root),
        storage=dur,
        locks=project.ProjectLockManager(project.ProjectLayout(shared_root)),
    )
    shard_rows = obs_index.read_shard_rows(observation_shard_hex(tid))
    assert any(row.task_id == res.task_ids[0] for row in shard_rows)
    shown = inspect_task(facade, res.task_ids[0], shared_root=shared_root, enable_pull=False)
    assert shown.observation_state == "available"


def test_clone_task_spilled_spec_and_deps_under_read_only_guard_and_corrupt_dep_blob(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shared_root, runtime_root, store = _init_project(tmp_path)
    actor = _cli_actor()
    deps = tuple(sorted(kernel.TaskId.from_entropy((1000 + i).to_bytes(8, "big")) for i in range(65)))
    dep_items = tuple(
        project.SubmissionItemInput(
            task_id=dep_id,
            command=("python3", "-c", "print('dep')"),
            working_directory="/tmp",
            lane=kernel.Lane.GPU,
            requested_gpus=1,
            name=f"dep-{i}",
            placement=kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(_MACHINE,)),
        )
        for i, dep_id in enumerate(deps)
    )
    submission.submit_tasks(
        project.SubmissionRequest(items=dep_items, idempotency_key="idem-spilled-deps"),
        shared_root=shared_root,
        runtime_root=runtime_root,
        actor=actor,
        activate=False,
        disclosure_stream=io.StringIO(),
        require_class_a_for_multiwriter=False,
    )
    big_item = project.SubmissionItemInput(
        command=("python3", "-c", "print('spilled')"),
        working_directory="/tmp",
        lane=kernel.Lane.GPU,
        requested_gpus=1,
        name="spilled-src",
        placement=kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(_MACHINE,)),
        depends_on_task_ids=deps,
        extra_spec={"filler": "x" * 2400},
    )
    src_res = submission.submit_tasks(
        project.SubmissionRequest(items=(big_item,), idempotency_key="idem-spilled-src"),
        shared_root=shared_root,
        runtime_root=runtime_root,
        actor=actor,
        activate=False,
        disclosure_stream=io.StringIO(),
        require_class_a_for_multiwriter=False,
    )
    src_tid = kernel.TaskId(src_res.task_ids[0])
    src_agg = store.reader.read_task(src_tid, ensure_durable=True)
    assert src_agg is not None
    assert src_agg.spec_ref.blob_ref is not None
    assert src_agg.depends_on_blob_ref is not None

    real_inspect = submission.inspect_task
    guard_checked: list[bool] = []

    def _guard_asserting_inspect(*args: Any, **kwargs: Any) -> Any:
        with pytest.raises(storage.ReadOnlyViolationError):
            storage.assert_writable(shared_root / "probe-write")
        guard_checked.append(True)
        return real_inspect(*args, **kwargs)

    monkeypatch.setattr(submission, "inspect_task", _guard_asserting_inspect)
    cloned = submission.clone_task(
        src_tid,
        shared_root=shared_root,
        runtime_root=runtime_root,
        actor=actor,
        name="spilled-clone",
        activate=False,
        disclosure_stream=io.StringIO(),
        require_class_a_for_multiwriter=False,
    )
    assert guard_checked == [True]
    assert cloned.outcome == "committed"
    cloned_agg = store.reader.read_task(kernel.TaskId(cloned.task_ids[0]), ensure_durable=True)
    assert cloned_agg is not None
    assert cloned_agg.depends_on_task_ids == ()
    assert cloned_agg.depends_on_blob_ref is None
    cloned_spec = store.reader.read_blob(cloned_agg.spec_ref.blob_ref) if cloned_agg.spec_ref.blob_ref else None
    assert cloned_spec is not None and cloned_spec["filler"] == "x" * 2400

    # Explicit --depends-on still spills and preserves the requested dependency set.
    cloned_with_deps = submission.clone_task(
        src_tid,
        shared_root=shared_root,
        runtime_root=runtime_root,
        actor=actor,
        name="spilled-clone-explicit-deps",
        depends_on_task_ids=deps,
        activate=False,
        disclosure_stream=io.StringIO(),
        require_class_a_for_multiwriter=False,
    )
    assert cloned_with_deps.outcome == "committed"
    cloned_deps_agg = store.reader.read_task(kernel.TaskId(cloned_with_deps.task_ids[0]), ensure_durable=True)
    assert cloned_deps_agg is not None and cloned_deps_agg.depends_on_blob_ref is not None
    from qqtools.plugins.qexp.projections.dependencies.index import read_task_depends_on_blob

    assert read_task_depends_on_blob(cloned_deps_agg, store.reader) == deps

    # Corrupt the spilled depends_on blob and ensure clone_task fails closed (never drops deps).
    dep_blob_path = store.layout.blobs_dir / src_agg.depends_on_blob_ref.removeprefix("blob:")
    if not dep_blob_path.exists():
        # Locate blob file matching the ref hash suffix under project blobs/.
        matches = list(store.layout.blobs_dir.rglob("*.json"))
        target_blob = next(
            p
            for p in matches
            if src_agg.depends_on_blob_ref.split(":", 1)[-1] in p.name or src_tid.value in p.read_text()
        )
    else:
        target_blob = dep_blob_path
    target_blob.write_text('{"corrupt": true}', encoding="utf-8")

    with pytest.raises(OperationalError) as exc_info:
        submission.clone_task(
            src_tid,
            shared_root=shared_root,
            runtime_root=runtime_root,
            actor=actor,
            activate=False,
            disclosure_stream=io.StringIO(),
            require_class_a_for_multiwriter=False,
        )
    assert exc_info.value.code == "clone_source_unavailable"


def test_activation_concurrent_activators_across_injected_spawn_window_no_double_spawn(tmp_path: Path) -> None:
    paths, lc, runtime_id = _init_lifecycle_store(tmp_path)
    new_proc, new_pid, new_ticks, boot_id = _spawn_sleeper()
    try:
        entered_spawn = threading.Event()
        release_spawn = threading.Event()
        spawn_calls: list[str] = []
        received_ids: list[kernel.InstanceId] = []
        lock = threading.Lock()
        results: dict[str, activation.ActivationResult] = {}

        def _spawn_a(_mp: machine.MachinePaths, instance_id: kernel.InstanceId) -> int:
            with lock:
                spawn_calls.append("A")
                received_ids.append(instance_id)
            entered_spawn.set()
            assert release_spawn.wait(timeout=3.0)

            # Do NOT write ACTIVE synchronously inside callback; simulate async child startup
            # reusing the exact pre-generated instance_id passed into spawn_agent.
            def _async_publish() -> None:
                time.sleep(0.08)
                _write_active_record(lc, runtime_id, machine.LifecycleOwner(instance_id, boot_id, new_pid, new_ticks))

            threading.Thread(target=_async_publish, daemon=True).start()
            return new_pid

        def _spawn_b(_mp: machine.MachinePaths) -> int:
            with lock:
                spawn_calls.append("B")
            return new_pid

        def _run_a() -> None:
            results["A"] = activation.ensure_local_agent_active(
                paths.root,
                timeout_seconds=4.0,
                allow_volatile_for_test=True,
                spawn_agent=_spawn_a,
                poll_interval_seconds=0.02,
            )

        def _run_b() -> None:
            assert entered_spawn.wait(timeout=3.0)
            results["B"] = activation.ensure_local_agent_active(
                paths.root,
                timeout_seconds=4.0,
                allow_volatile_for_test=True,
                spawn_agent=_spawn_b,
                poll_interval_seconds=0.02,
            )

        ta = threading.Thread(target=_run_a, daemon=True)
        tb = threading.Thread(target=_run_b, daemon=True)
        ta.start()
        tb.start()
        assert entered_spawn.wait(timeout=3.0)
        time.sleep(0.12)
        release_spawn.set()
        ta.join(timeout=5.0)
        tb.join(timeout=5.0)

        assert spawn_calls == ["A"]
        assert len(received_ids) == 1
        assert results["A"].outcome == "started"
        assert results["A"].instance_id == received_ids[0].value
        assert results["B"].outcome == "already_running"
        assert results["B"].instance_id == received_ids[0].value
        assert results["B"].pid == new_pid
    finally:
        _terminate_quietly(new_proc)


def test_activation_exiting_waits_for_scheduler_lock_release_before_spawn(tmp_path: Path) -> None:
    paths, lc, runtime_id = _init_lifecycle_store(tmp_path)
    new_proc, new_pid, new_ticks, boot_id = _spawn_sleeper()
    try:
        old_owner = machine.LifecycleOwner(kernel.InstanceId("b" * 32), boot_id, 999_992, 1)
        _write_exiting_record(lc, runtime_id, old_owner, owner_exited=True, handover=None)

        sched_key = storage.LockKey("local", 10, paths.scheduler_lock)
        lock_acquired = threading.Event()
        release_time: list[float] = []
        spawn_time: list[float] = []

        def _hold_sched_lock() -> None:
            with storage.LockHierarchy().exclusive(sched_key, blocking=True, create=True):
                lock_acquired.set()
                time.sleep(0.25)
                release_time.append(time.monotonic())

        holder = threading.Thread(target=_hold_sched_lock, daemon=True)
        holder.start()
        assert lock_acquired.wait(timeout=2.0)

        def _spawn(_mp: machine.MachinePaths, instance_id: kernel.InstanceId) -> int:
            spawn_time.append(time.monotonic())
            owner = machine.LifecycleOwner(instance_id, boot_id, new_pid, new_ticks)
            threading.Thread(target=lambda: _write_active_record(lc, runtime_id, owner), daemon=True).start()
            return new_pid

        res = activation.ensure_local_agent_active(
            paths.root,
            timeout_seconds=3.0,
            allow_volatile_for_test=True,
            spawn_agent=_spawn,
            poll_interval_seconds=0.02,
        )
        holder.join(timeout=2.0)

        assert res.outcome == "handed_over"
        assert len(spawn_time) == 1 and len(release_time) == 1
        assert spawn_time[0] >= release_time[0]
    finally:
        _terminate_quietly(new_proc)


def test_activation_real_default_daemon_spawn_wake_and_stop() -> None:
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="qexp-v2-real-agent-") as raw_dir:
        runtime_root = Path(raw_dir) / "runtime"
        paths = machine.MachinePaths.resolve(runtime_root, allow_volatile_for_test=False)
        paths.ensure_layout()
        ident = machine.MachineIdentity(paths).load_or_initialize(seed="real-daemon-cmd1")
        lc = machine.AgentLifecycleStore(paths)
        init_res = lc.initialize_fresh(runtime_id=ident.runtime_id, registry_revision=kernel.Revision(0))
        assert isinstance(init_res, machine.LifecycleHandoffRecord)
        cfg_store = machine.MachineConfigStore(paths)
        cfg_store.save_config(
            machine.AgentConfig(
                schema_version=2,
                revision=kernel.Revision(1),
                machine_name=_MACHINE,
                agent_mode="daemon",
                loop_interval_s=0.2,
                updated_at=_utc_now(),
            )
        )

        started: activation.ActivationResult | None = None
        try:
            started = activation.start_local_agent(
                paths.root,
                timeout_seconds=10.0,
                allow_volatile_for_test=False,
                poll_interval_seconds=0.05,
            )
            assert started.outcome == "started", f"real daemon failed to start: {started}"
            assert started.pid is not None and started.instance_id is not None

            before_wake = lc.read_lifecycle_readonly()
            assert before_wake is not None and before_wake.state == "ACTIVE"
            again = activation.ensure_local_agent_active(paths.root, timeout_seconds=3.0, allow_volatile_for_test=False)
            assert again.outcome == "already_running"
            assert again.instance_id == started.instance_id
            after_wake = lc.read_lifecycle_readonly()
            assert after_wake is not None and after_wake.local_wake_turn == before_wake.local_wake_turn + 1
        finally:
            stopped = activation.stop_local_agent(paths.root, timeout_seconds=8.0, allow_volatile_for_test=False)
            assert stopped.outcome in ("stopped", "already_stopped")

        # Also prove injected spawn_agent launching a real entry.agent child under Rank 15
        # hits zero lifecycle_handover_active rejections.
        old_owner = machine.LifecycleOwner(
            kernel.InstanceId("f" * 32),
            kernel.BootId(storage.os_env.current_process_scope().boot_id),
            999_994,
            1,
        )
        _write_exiting_record(lc, ident.runtime_id, old_owner, owner_exited=True, handover=None)
        stderr_log = Path(raw_dir) / "injected-agent.stderr"
        try:

            def _spawn_real(mp: machine.MachinePaths, instance_id: kernel.InstanceId) -> subprocess.Popen[bytes]:
                with stderr_log.open("wb") as err_fp:
                    return subprocess.Popen(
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
                    )

            handed = activation.ensure_local_agent_active(
                paths.root,
                timeout_seconds=10.0,
                allow_volatile_for_test=False,
                spawn_agent=_spawn_real,
                poll_interval_seconds=0.05,
            )
            assert handed.outcome == "handed_over", f"injected real daemon failed: {handed}"
            stderr_text = stderr_log.read_text(encoding="utf-8") if stderr_log.exists() else ""
            assert "lifecycle_handover_active" not in stderr_text
        finally:
            stopped2 = activation.stop_local_agent(paths.root, timeout_seconds=8.0, allow_volatile_for_test=False)
            assert stopped2.outcome in ("stopped", "already_stopped")


def test_activation_wait_rejects_stale_active_record_and_handles_corrupt_lifecycle(tmp_path: Path) -> None:
    paths, lc, runtime_id = _init_lifecycle_store(tmp_path)
    boot_id = kernel.BootId(storage.os_env.current_process_scope().boot_id)
    dead_owner = machine.LifecycleOwner(kernel.InstanceId("e" * 32), boot_id, 999_993, 1)
    _write_active_record(lc, runtime_id, dead_owner)

    # _wait_for_active must NOT trust a stale ACTIVE record as already_running.
    waited = activation._wait_for_active(
        lc,
        paths,
        time.monotonic() + 0.1,
        0.02,
        expected_instance_id=kernel.InstanceId("f" * 32),
        success_outcome="started",
    )
    assert waited == "recheck"

    # Corrupt lifecycle.json raises LifecycleStateCorruptError (FailClosedError, not MachineError);
    # public activation APIs must convert it to structured outcome='failed'.
    paths.agent_lifecycle_file.write_text("{not valid json", encoding="utf-8")
    act_res = activation.ensure_local_agent_active(paths.root, timeout_seconds=1.0, allow_volatile_for_test=True)
    assert act_res.outcome == "failed"
    assert act_res.reason is not None
    stop_res = activation.stop_local_agent(paths.root, timeout_seconds=1.0, allow_volatile_for_test=True)
    assert stop_res.outcome == "failed"
    assert stop_res.reason is not None
