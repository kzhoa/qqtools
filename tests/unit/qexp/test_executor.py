import errno
import time
from pathlib import Path
from threading import Timer
from types import SimpleNamespace

import pytest

from qqtools.plugins.qexp import executor as executor_module
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.executor import Executor, LaunchHandle, LaunchHandoff
from qqtools.plugins.qexp.launch_policy import set_launch_handoff_policy
from qqtools.plugins.qexp.runtime.records import SCHEMA_VERSION, AttemptRecord


class _FakeProcess:
    def __init__(self, pid: int):
        self.pid = pid

    def wait(self):
        return 0


def _attempt() -> AttemptRecord:
    return AttemptRecord.from_dict(
        {
            "meta": {
                "schema_version": SCHEMA_VERSION,
                "revision": 1,
                "created_at": "2026-07-24T00:00:00Z",
                "updated_at": "2026-07-24T00:00:00Z",
                "updated_by": {"actor_type": "test", "machine_name": "gpu-1", "process_id": "0"},
            },
            "attempt": {
                "attempt_id": "task-1-attempt-1",
                "task_id": "task-1",
                "attempt_number": 1,
                "phase": "claimed",
                "machine_name": "gpu-1",
                "assigned_gpus": [0],
                "reservation_id": "res-1",
                "current_fencing_token": 7,
                "token_history": [7],
                "lease": {
                    "claimed_at": "2026-07-24T00:00:00Z",
                    "renewed_at": "2026-07-24T00:00:00Z",
                    "expires_at": "2026-07-24T00:01:00Z",
                    "clock_evidence": {
                        "clock_error_bound_seconds": 0.1,
                        "clock_provider": "chrony",
                        "clock_observation_id": "test-observation",
                    },
                },
                "authority_mode": "bounded_lease",
                "authorization": {
                    "group_name": None,
                    "group_dispatch_epoch": None,
                    "group_worker_set_epoch": None,
                    "launch_id": "launch-1",
                },
                "process": {
                    "wrapper_pid": None,
                    "process_group_id": None,
                    "local_process_manifest": "",
                    "log_references": [],
                },
                "termination": {
                    "requested_by_operation_id": None,
                    "requested_at": None,
                    "acknowledged_at": None,
                    "result": None,
                },
                "timestamps": {
                    "launch_authorized_at": None,
                    "process_created_at": None,
                    "running_at": None,
                    "orphaned_at": None,
                    "recovered_at": None,
                    "finished_at": None,
                },
                "result": {"exit_code": None, "signal": None, "category": None, "reason": None},
            },
        }
    )


def _cfg(tmp_path: Path) -> RootConfig:
    return RootConfig(tmp_path / ".qexp", tmp_path, "gpu-1", tmp_path / "rt")


def test_executor_uses_detached_runner(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("QEXP_CURRENT_AGENT_ENV", "detached-current")
    spawned: list[dict[str, object]] = []

    def fake_spawn(argv, **kwargs):
        spawned.append({"argv": argv, **kwargs})
        intent = tmp_path / "rt" / "launch-intents" / "task-1-attempt-1.json"
        intent.parent.mkdir(parents=True)
        intent.touch()
        return _FakeProcess(4321)

    executor = Executor(spawn_runner=fake_spawn)
    cfg = _cfg(tmp_path)

    result = executor.launch_attempt(cfg, "task-1", _attempt())

    assert result == "pid:4321"
    assert len(spawned) == 1
    assert spawned[0]["argv"] == executor.build_runner_argv(cfg, "task-1", "task-1-attempt-1", 7, "launch-1")
    assert spawned[0]["cwd"] == str(cfg.project_root)
    assert spawned[0]["env"]["QEXP_CURRENT_AGENT_ENV"] == "detached-current"
    assert spawned[0]["start_new_session"] is True


def test_executor_accepts_handoff_delayed_beyond_previous_two_second_limit(tmp_path: Path):
    cfg = _cfg(tmp_path)
    set_launch_handoff_policy(cfg, 3)
    intent = tmp_path / "rt" / "launch-intents" / "task-1-attempt-1.json"
    timer: Timer | None = None

    def fake_spawn(_argv, **_kwargs):
        nonlocal timer

        def publish_intent():
            intent.parent.mkdir(parents=True, exist_ok=True)
            intent.touch()

        timer = Timer(2.1, publish_intent)
        timer.start()
        return _FakeProcess(4321)

    executor = Executor(spawn_runner=fake_spawn)

    try:
        assert executor.launch_attempt(cfg, "task-1", _attempt()) == "pid:4321"
    finally:
        if timer is not None:
            timer.join()


def test_executor_rejects_runner_without_launch_handoff(tmp_path: Path):
    executor = Executor(spawn_runner=lambda *_args, **_kwargs: _FakeProcess(4321))

    with pytest.raises(RuntimeError, match="did not publish launch intent"):
        executor._wait_for_launch_intent(_cfg(tmp_path), "task-1-attempt-1", timeout_seconds=0.01)


def test_authorized_launch_uses_only_ticket_and_machine_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = RootConfig(
        tmp_path / "unavailable-shared" / ".qexp",
        tmp_path / "unavailable-shared",
        "gpu-1",
        tmp_path / "machine" / "projects" / "project-a",
    )
    spawned: list[tuple[list[str], dict[str, object]]] = []

    def spawn(argv, **kwargs):
        spawned.append((argv, kwargs))
        return _FakeProcess(4321)

    def reject_project_io(*_args, **_kwargs):
        raise AssertionError("authorized launch must not inspect Project state")

    monkeypatch.setattr(executor_module, "shared_attempt_log_path", reject_project_io)
    monkeypatch.setattr(executor_module, "resolve_launch_handoff_policy", reject_project_io)
    executor = Executor(spawn_runner=spawn)

    handle, handoff = executor.initiate_authorized_attempt(
        cfg,
        claim_identity={
            "task_id": "task-1",
            "attempt_id": "task-1-attempt-1",
            "attempt_number": 1,
            "fencing_token": 7,
            "reservation_id": "reservation-1",
        },
        launch_id="a" * 32,
        launch_handoff_timeout_seconds=17,
    )

    assert handle.display_reference == "pid:4321"
    assert handoff.attempt_id == "task-1-attempt-1"
    assert handoff.intent_path == cfg.runtime_root / "launch-intents" / "task-1-attempt-1.json"
    argv, kwargs = spawned.pop()
    assert argv == executor.build_runner_argv(cfg, "task-1", "task-1-attempt-1", 7, "a" * 32)
    assert kwargs["cwd"] == str(cfg.runtime_root)
    assert kwargs["stdin"] == executor_module.subprocess.DEVNULL
    assert kwargs["stdout"] == executor_module.subprocess.DEVNULL
    assert kwargs["stderr"] == executor_module.subprocess.DEVNULL
    assert kwargs["start_new_session"] is True


def test_authorized_launch_rejects_path_like_ticket_identity(tmp_path: Path) -> None:
    cfg = RootConfig(tmp_path / ".qexp", tmp_path, "gpu-1", tmp_path / "runtime")
    executor = Executor(spawn_runner=lambda *_args, **_kwargs: pytest.fail("invalid ticket must not launch"))

    with pytest.raises(ValueError):
        executor.initiate_authorized_attempt(
            cfg,
            claim_identity={
                "task_id": "../task",
                "attempt_id": "../task-attempt-1",
                "attempt_number": 1,
                "fencing_token": 7,
                "reservation_id": "reservation-1",
            },
            launch_id="a" * 32,
            launch_handoff_timeout_seconds=17,
        )


def test_executor_reports_only_failed_handoffs_with_duplicate_attempt_ids(tmp_path: Path):
    published = tmp_path / "project-a" / "published.json"
    published.parent.mkdir()
    published.touch()
    published_handoff = LaunchHandoff("shared-attempt", published, 0.0)
    missing_handoff = LaunchHandoff("shared-attempt", tmp_path / "project-b" / "missing.json", 0.0)

    failures = Executor.wait_for_launch_handoffs([published_handoff, missing_handoff])

    assert list(failures) == [missing_handoff]
    assert str(failures[missing_handoff]) == "runner did not publish launch intent for 'shared-attempt'"


def test_launch_batch_isolates_duplicate_attempt_ids_across_projects(tmp_path: Path, monkeypatch):
    from qqtools.plugins.qexp.agent import launch_handoff

    successful_path = tmp_path / "project-a" / "intent.json"
    successful_path.parent.mkdir()
    successful_path.touch()
    successful = LaunchHandoff("shared-attempt", successful_path, 0.0)
    failed = LaunchHandoff("shared-attempt", tmp_path / "project-b" / "intent.json", 0.0)

    class _BatchExecutor:
        def wait_for_launch_handoffs(self, _handoffs):
            raise AssertionError("machine launch handoffs must never block")

    cfg_a = RootConfig(tmp_path / "a" / ".qexp", tmp_path / "a", "gpu-1", tmp_path / "a" / "rt")
    cfg_b = RootConfig(tmp_path / "b" / ".qexp", tmp_path / "b", "gpu-1", tmp_path / "b" / "rt")
    batch = launch_handoff._LaunchHandoffBatch(_BatchExecutor(), tmp_path / "machine")
    batch._pending = [
        launch_handoff._PendingLaunchHandoff(cfg_a, "task", "shared-attempt", 7, "project-a", successful),
        launch_handoff._PendingLaunchHandoff(cfg_b, "task", "shared-attempt", 8, "project-b", failed),
    ]
    failed_attempts = []

    def record_failure(cfg, task_id, attempt_id, fencing_token, reason, **_kwargs):
        failed_attempts.append((cfg.shared_root, task_id, attempt_id, fencing_token, reason))
        return True

    monkeypatch.setattr(launch_handoff, "fail_attempt", record_failure)
    results = {
        "project-a": {"launched": ["task"], "status": "dispatched"},
        "project-b": {"launched": ["task"], "status": "dispatched"},
    }

    batch.finish(results)

    assert failed_attempts == [(cfg_b.shared_root, "task", "shared-attempt", 8, "executor_launch_handoff_timeout")]
    assert results["project-a"] == {"launched": ["task"], "status": "dispatched"}
    assert results["project-b"]["launched"] == []
    assert results["project-b"]["status"] == "error"
    assert results["project-b"]["error"] == "runner did not publish launch intent for 'shared-attempt'"


def test_launch_batch_cleans_exact_handle_only_after_compensation_commits(tmp_path: Path, monkeypatch):
    from qqtools.plugins.qexp.agent import launch_handoff

    handoff = LaunchHandoff("attempt", tmp_path / "missing.json", 0.0)
    process = _FakeProcess(4321)
    handle = LaunchHandle("detached", process)
    cleaned = []

    class _BatchExecutor:
        def cleanup_launch(self, candidate):
            cleaned.append(candidate)

    cfg = RootConfig(tmp_path / ".qexp", tmp_path, "gpu-1", tmp_path / "rt")
    batch = launch_handoff._LaunchHandoffBatch(_BatchExecutor(), tmp_path / "machine")
    pending = launch_handoff._PendingLaunchHandoff(cfg, "task", "attempt", 7, "project", handoff, handle)
    result = {"project": {"launched": ["task"], "status": "dispatched"}}

    monkeypatch.setattr(launch_handoff, "fail_attempt", lambda *_args, **_kwargs: False)
    batch._pending = [pending]
    batch.finish(result)
    assert cleaned == []

    result = {"project": {"launched": ["task"], "status": "dispatched"}}
    monkeypatch.setattr(launch_handoff, "fail_attempt", lambda *_args, **_kwargs: True)
    batch._pending = [pending]
    batch.finish(result)
    assert cleaned == [handle]


def test_machine_launch_batch_retains_future_handoff_across_cycles(tmp_path: Path):
    from qqtools.plugins.qexp.agent import launch_handoff

    runtime = MachineRuntime(tmp_path / "machine")
    cfg = RootConfig(tmp_path / ".qexp", tmp_path, "gpu-1", tmp_path / "rt")
    intent = tmp_path / "intent.json"
    handoff = LaunchHandoff("attempt", intent, time.monotonic() + 60)

    class _BatchExecutor:
        def wait_for_launch_handoffs(self, _handoffs):
            raise AssertionError("machine launch handoffs must never block")

    pending = launch_handoff._PendingLaunchHandoff(cfg, "task", "attempt", 7, "project", handoff)
    runtime.pending_launch_handoffs[("project", "attempt")] = pending

    launch_handoff._LaunchHandoffBatch(_BatchExecutor(), runtime).finish()
    assert runtime.pending_launch_handoffs == {("project", "attempt"): pending}

    intent.touch()
    launch_handoff._LaunchHandoffBatch(_BatchExecutor(), runtime).finish()
    assert runtime.pending_launch_handoffs == {}


def test_machine_launch_batch_retries_compensation_errors(tmp_path: Path, monkeypatch):
    from qqtools.plugins.qexp.agent import launch_handoff

    clock = [10.0]
    monkeypatch.setattr(launch_handoff.time, "monotonic", lambda: clock[0])
    runtime = MachineRuntime(tmp_path / "machine")
    cfg = RootConfig(tmp_path / ".qexp", tmp_path, "gpu-1", tmp_path / "rt")
    handoff = LaunchHandoff("attempt", tmp_path / "missing.json", 0.0)
    pending = launch_handoff._PendingLaunchHandoff(cfg, "task", "attempt", 7, "project", handoff)
    runtime.pending_launch_handoffs[("project", "attempt")] = pending
    calls = []

    def fail_once(*_args, **_kwargs):
        calls.append(None)
        if len(calls) == 1:
            raise OSError("authority temporarily unavailable")
        return False

    monkeypatch.setattr(launch_handoff, "fail_attempt", fail_once)
    batch = launch_handoff._LaunchHandoffBatch(Executor(), runtime)
    batch.finish()
    assert set(runtime.pending_launch_handoffs) == {("project", "attempt")}
    assert runtime.pending_launch_handoffs[("project", "attempt")].retry_failures == 1
    assert 0 < runtime.pending_launch_wait_seconds(5.0) <= 0.1

    clock[0] += 0.11
    batch.finish()
    assert runtime.pending_launch_handoffs == {}
    assert len(calls) == 2


@pytest.mark.parametrize("uncertain_read", [None, 1, 2])
def test_isolated_launch_handoff_retries_only_after_exact_runner_exit(
    tmp_path: Path,
    uncertain_read: int | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qqtools.plugins.qexp.agent import launch_handoff

    runtime = MachineRuntime(tmp_path / "machine")
    cfg = RootConfig(tmp_path / ".qexp", tmp_path, "gpu-1", tmp_path / "runtime")
    process = SimpleNamespace(pid=4321, returncode=-15)
    process.poll = lambda: process.returncode
    handle = LaunchHandle("detached", process, runner_process=process)
    handoff = LaunchHandoff("task-attempt-1", tmp_path / "missing.json", 0.0, handle)
    pending = launch_handoff._PendingLaunchHandoff(
        cfg,
        "task",
        "task-attempt-1",
        7,
        "project-a",
        handoff,
        handle,
        reservation_id="reservation-1",
    )
    runtime.pending_launch_handoffs[("project-a", "task-attempt-1")] = pending
    retried = []
    runtime.project_io_controller = SimpleNamespace(
        retry_scheduler_launch_authorization=lambda identity: retried.append(identity)
    )
    record = {
        "reservation_id": "reservation-1",
        "acquisition_id": "acquisition-1",
        "project_id": "project-a",
        "shared_root": str(cfg.shared_root),
        "task_id": "task",
        "attempt_id": "task-attempt-1",
        "fencing_token": 7,
        "gpu_ids": [0],
        "executor_owner": {
            "executor_epoch": "a" * 32,
            "request_id": "b" * 32,
            "registration_generation": "generation-1",
        },
    }
    monkeypatch.setattr(
        launch_handoff,
        "reservation_snapshot",
        lambda _root: SimpleNamespace(active=(record,)),
    )

    class LocalExecutor:
        @staticmethod
        def cleanup_launch(_candidate):
            raise AssertionError("isolated timeout must not terminate an ambiguous live runner")

    if uncertain_read:
        reads = 0

        original_stat = Path.stat

        def observe(path, *args, **kwargs):
            nonlocal reads
            if path != handoff.intent_path:
                return original_stat(path, *args, **kwargs)
            reads += 1
            if reads == uncertain_read:
                raise NotADirectoryError(errno.ENOTDIR, "intent parent is inaccessible")
            return original_stat(path, *args, **kwargs)

        with monkeypatch.context() as fault:
            fault.setattr(Path, "stat", observe)
            launch_handoff._LaunchHandoffBatch(LocalExecutor(), runtime).poll(isolated=True)
        retained = runtime.pending_launch_handoffs[("project-a", "task-attempt-1")]
        assert reads == uncertain_read and not retried
        assert retained.handoff.deadline == pending.handoff.deadline
        assert retained.retry_not_before > 0
        monkeypatch.setattr(launch_handoff.time, "monotonic", lambda: retained.retry_not_before)
    launch_handoff._LaunchHandoffBatch(LocalExecutor(), runtime).poll(isolated=True)

    assert len(retried) == 1
    assert retried[0].reservation_id == "reservation-1"
    assert runtime.pending_launch_handoffs == {}
    assert runtime.pending_launch_wait_seconds(5.0) == 5.0


def test_isolated_launch_handoff_retains_live_runner_across_timeout_race(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qqtools.plugins.qexp.agent import launch_handoff

    now = [10.0]
    monkeypatch.setattr(launch_handoff.time, "monotonic", lambda: now[0])
    runtime = MachineRuntime(tmp_path / "machine")
    cfg = RootConfig(tmp_path / ".qexp", tmp_path, "gpu-1", tmp_path / "runtime")
    intent = tmp_path / "intent.json"
    process = SimpleNamespace(pid=4321, poll=lambda: None)
    handle = LaunchHandle("detached", process, runner_process=process)
    pending = launch_handoff._PendingLaunchHandoff(
        cfg,
        "task",
        "task-attempt-1",
        7,
        "project-a",
        LaunchHandoff("task-attempt-1", intent, 9.0, handle),
        handle,
        reservation_id="reservation-1",
    )
    runtime.pending_launch_handoffs[("project-a", "task-attempt-1")] = pending

    class LocalExecutor:
        @staticmethod
        def cleanup_launch(_candidate):
            raise AssertionError("deadline is not authority to terminate a live runner")

    batch = launch_handoff._LaunchHandoffBatch(LocalExecutor(), runtime)
    batch.poll(isolated=True)
    assert runtime.pending_launch_handoffs
    retry_at = runtime.pending_launch_handoffs[("project-a", "task-attempt-1")].retry_not_before
    assert retry_at > now[0]

    intent.touch()
    now[0] = retry_at + 0.01
    batch.poll(isolated=True)
    assert runtime.pending_launch_handoffs == {}


def test_authorized_launch_reaper_failure_retains_live_handle_without_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qqtools.plugins.qexp.agent import launch_handoff

    runtime = MachineRuntime(tmp_path / "machine")
    cfg = RootConfig(tmp_path / ".qexp", tmp_path, "gpu-1", tmp_path / "runtime")
    process = SimpleNamespace(pid=4321, poll=lambda: None)
    spawn_count = 0

    def spawn(*_args, **_kwargs):
        nonlocal spawn_count
        spawn_count += 1
        return process

    monkeypatch.setattr(
        executor_module,
        "_start_runner_reaper",
        lambda _process: (_ for _ in ()).throw(RuntimeError("reaper unavailable")),
    )
    executor = Executor(spawn_runner=spawn)
    batch = launch_handoff._LaunchHandoffBatch(executor, runtime)
    evidence = {
        "outcome": "authorized",
        "claim_identity": {
            "task_id": "task",
            "attempt_id": "task-attempt-1",
            "attempt_number": 1,
            "fencing_token": 7,
            "reservation_id": "reservation-1",
        },
        "launch_id": "a" * 32,
        "launch_handoff_timeout_seconds": 1,
    }

    with pytest.raises(RuntimeError, match="reaper failed"):
        batch.launch_authorized(cfg, evidence, "project-a")

    assert spawn_count == 1
    assert batch.has_pending("project-a", "task-attempt-1")
    batch.poll(isolated=True)
    assert spawn_count == 1


def test_starting_recovery_skips_attempt_with_pending_handoff(tmp_path: Path, monkeypatch):
    from qqtools.plugins.qexp.agent import helpers

    runtime = MachineRuntime(tmp_path / "machine")
    cfg = RootConfig(tmp_path / ".qexp", tmp_path, "gpu-1", tmp_path / "rt")
    identity = SimpleNamespace(
        project_id="project",
        task_id="task",
        attempt_id="attempt",
        fencing_token=7,
    )
    monkeypatch.setattr(helpers.ReservationIdentity, "from_record", lambda _record: identity)
    monkeypatch.setattr(
        helpers,
        "resume_starting_attempt",
        lambda *_args, **_kwargs: pytest.fail("pending attempt must not be recovered"),
    )

    recovered = helpers._recover_starting_reservations(
        runtime,
        {"project": cfg},
        ({"reservation": "opaque"},),
        Executor(),
        excluded_pending={("project", "attempt")},
    )

    assert recovered == {}


def test_starting_recovery_registers_nonblocking_handoff(tmp_path: Path, monkeypatch):
    from qqtools.plugins.qexp.agent import helpers

    runtime = MachineRuntime(tmp_path / "machine")
    cfg = RootConfig(tmp_path / ".qexp", tmp_path, "gpu-1", tmp_path / "rt")
    identity = SimpleNamespace(
        project_id="project",
        task_id="task",
        attempt_id="attempt",
        fencing_token=7,
    )
    attempt = SimpleNamespace(attempt_id="attempt", current_fencing_token=7)
    launched = []
    monkeypatch.setattr(helpers.ReservationIdentity, "from_record", lambda _record: identity)
    monkeypatch.setattr(helpers, "resume_starting_attempt", lambda *_args, **_kwargs: attempt)

    class _BlockingExecutor:
        def launch_attempt(self, *_args, **_kwargs):
            pytest.fail("machine recovery must not use the synchronous launch API")

    recovered = helpers._recover_starting_reservations(
        runtime,
        {"project": cfg},
        ({"reservation": "opaque"},),
        _BlockingExecutor(),
        launch_recovered=lambda *args: launched.append(args),
    )

    assert recovered == {"project": ["task"]}
    assert launched == [(cfg, "task", attempt, "project")]


def test_machine_runtime_wait_is_bounded_by_earliest_pending_deadline(tmp_path: Path, monkeypatch):
    from qqtools.plugins.qexp.agent import context

    runtime = MachineRuntime(tmp_path / "machine")
    runtime.pending_launch_handoffs[("project-a", "attempt-a")] = SimpleNamespace(
        handoff=LaunchHandoff("attempt-a", tmp_path / "a.json", 103.0)
    )
    runtime.pending_launch_handoffs[("project-b", "attempt-b")] = SimpleNamespace(
        handoff=LaunchHandoff("attempt-b", tmp_path / "b.json", 107.0)
    )
    monkeypatch.setattr(context.time, "monotonic", lambda: 100.0)

    assert runtime.pending_launch_wait_seconds(5.0) == 3.0


@pytest.mark.parametrize("deadline", [None, float("nan"), float("-inf"), "soon", 10**400])
def test_invalid_adapter_deadline_keeps_ownership_until_intent(tmp_path, monkeypatch, deadline):
    from qqtools.plugins.qexp.agent import launch_handoff

    cfg = RootConfig(tmp_path / ".qexp", tmp_path, "gpu-1", tmp_path / "rt")
    runtime = MachineRuntime(tmp_path / "machine")
    intent = tmp_path / "intent"
    reported = []
    monkeypatch.setattr(launch_handoff, "diagnostic_increment", reported.append)
    monkeypatch.setattr(launch_handoff, "fail_attempt", lambda *args, **kwargs: pytest.fail("unexpected compensation"))
    batch = launch_handoff._LaunchHandoffBatch(Executor(), runtime)
    pending = launch_handoff._PendingLaunchHandoff(
        cfg, "task", "attempt", 1, "project", LaunchHandoff("attempt", intent, deadline)
    )
    batch._remember(pending)
    for _ in range(3):
        batch.poll()
    assert batch.has_pending("project", "attempt")
    assert runtime.pending_launch_wait_seconds(5.0) == 5.0
    assert reported == ["scheduler.launch_handoff.invalid_deadline"]
    intent.touch()
    batch.poll()
    assert not batch.has_pending("project", "attempt")
