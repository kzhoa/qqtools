"""Repository-level lifecycle tests for the optional live-progress sidecar."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root, read_logs, submit
from qqtools.plugins.qexp.authority import AuthoritySupervisor
from qqtools.plugins.qexp.cli.output import CliOutput, OutputKind, render
from qqtools.plugins.qexp.commands.cleanup import clean
from qqtools.plugins.qexp.commands.task import retry
from qqtools.plugins.qexp.observer import inspect_task
from qqtools.plugins.qexp.progress_policy import set_progress_policy
from qqtools.plugins.qexp.runner import run_attempt
from qqtools.plugins.qexp.runtime.paths import attempt_path
from qqtools.plugins.qexp.runtime.progress import local_progress_path, shared_progress_path
from qqtools.plugins.qexp.runtime.progress_v3 import ProgressV3Projector, _local_mailbox_path, _shared_path
from qqtools.plugins.qexp.runtime.store import read_json
from qqtools.plugins.qexp.runtime.submission import submit_specs
from qqtools.qexp._progress_protocol import replace_advisory_snapshot
from tests.helpers.qexp.scheduling import authorize_launch, claim_task

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]

_TEST_GENERATION = "test-generation"


@pytest.fixture
def cfg(tmp_path):
    return init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")


def projector(cfg):
    return ProgressV3Projector(cfg, registration_generation=_TEST_GENERATION)


def launch(cfg, task, monkeypatch, *, code=0, payload_v3=None, expected_interval="30"):
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    launch_id = read_json(attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number))["attempt"][
        "authorization"
    ]["launch_id"]
    monkeypatch.setattr("qqtools.plugins.qexp.runner._process_start_time_ticks", lambda pid: pid + 100)
    envs = []

    class Child:
        pid = 4321

        def wait(self):
            return code

    def popen(*args, **kwargs):
        envs.append(kwargs["env"])
        assert "QEXP_PROGRESS_PATH" not in kwargs["env"]
        assert "QEXP_PROGRESS_FD" not in kwargs["env"]
        assert "QEXP_PROGRESS_V2_PATH" not in kwargs["env"]
        assert kwargs["env"]["QEXP_PROGRESS_INTERVAL_SECONDS"] == expected_interval
        assert kwargs["env"]["QEXP_PROGRESS_V3_PATH"] == str(_local_mailbox_path(cfg.runtime_root, attempt.attempt_id))
        if payload_v3 is not None:
            replace_advisory_snapshot(Path(kwargs["env"]["QEXP_PROGRESS_V3_PATH"]), payload_v3)
        kwargs["stdout"].write(b"application event\n")
        return Child()

    result = run_attempt(
        cfg,
        task.task_id,
        attempt.attempt_id,
        attempt.current_fencing_token,
        launch_id,
        popen_factory=popen,
    )
    assert result == code
    AuthoritySupervisor(cfg).tick()
    return attempt, envs[0]


def report(current=3, update_id="update-1"):
    return {
        "protocol_version": 3,
        "update_id": update_id,
        "activity": {
            "stage": "train",
            "current": current,
            "total": 10,
            "unit": "step",
            "message": "epoch 0",
        },
        "overall": None,
        "metrics": {},
        "completeness": {"complete": True, "omitted_metrics": 0, "reasons": []},
    }


def test_short_command_final_report_survives_normal_evidence_cleanup(cfg, monkeypatch):
    monkeypatch.setenv("QEXP_PROGRESS_PATH", "/must-not-be-inherited")
    monkeypatch.setenv("QEXP_PROGRESS_V2_PATH", "/must-not-be-inherited")
    monkeypatch.setenv("QEXP_PROGRESS_FD", "99")
    monkeypatch.setenv("QEXP_PROGRESS_INTERVAL_SECONDS", "1")
    task = submit(cfg, ["echo", "ok"])
    attempt, _ = launch(cfg, task, monkeypatch, payload_v3=report())
    assert not (cfg.runtime_root / "process-registrations" / f"{attempt.attempt_id}.json").exists()
    p = projector(cfg)
    p.tick()
    p.close()
    view = inspect_task(cfg, task.task_id)
    assert view["task"]["state"]["projection"] == "succeeded"
    assert view["selected_progress_protocol_version"] == 3
    assert view["progress_scoped"]["progress"]["activity"]["current"] == 3
    assert read_logs(cfg, task.task_id) == "application event\n"
    assert not _local_mailbox_path(cfg.runtime_root, attempt.attempt_id).exists()


def test_retry_never_displays_previous_attempt_as_current(cfg, monkeypatch):
    task = submit(cfg, ["echo", "ok"])
    old, _ = launch(cfg, task, monkeypatch, code=1, payload_v3=report(7))
    retry(cfg, task.task_id)
    pending_view = inspect_task(cfg, task.task_id)
    pending = pending_view["progress_scoped"]
    assert pending == {
        "status": "unavailable",
        "observation_state": "pending",
        "reason": "not_started",
    }
    assert json.loads(render(CliOutput(OutputKind.TASK_SHOW, pending_view), "json")) == pending_view
    assert set(pending) == {"status", "observation_state", "reason"}
    new, _ = launch(cfg, task, monkeypatch, payload_v3=report(2, "new-update"))
    assert old.attempt_id != new.attempt_id
    p = projector(cfg)
    p.tick()
    p.close()
    view = inspect_task(cfg, task.task_id)["progress_scoped"]
    assert view["attempt_id"] == new.attempt_id
    assert view["progress"]["activity"]["current"] == 2
    assert not _shared_path(cfg, task.task_id, old.attempt_id).exists()


def test_retry_resolves_fresh_project_progress_policy(cfg, monkeypatch):
    set_progress_policy(cfg, 60)
    task = submit(cfg, ["echo", "ok"])
    first, _ = launch(cfg, task, monkeypatch, code=1, expected_interval="60")
    first_context = read_json(cfg.runtime_root / "progress-v3-contexts" / f"{first.attempt_id}.json")
    assert first_context["interval_seconds"] == 60

    retry(cfg, task.task_id)
    set_progress_policy(cfg, 90)
    second, _ = launch(cfg, task, monkeypatch, expected_interval="90")
    second_context = read_json(cfg.runtime_root / "progress-v3-contexts" / f"{second.attempt_id}.json")
    assert second_context["interval_seconds"] == 90


def test_inspector_rejects_stale_token(cfg, monkeypatch):
    task = submit(cfg, ["echo", "ok"])
    attempt, _ = launch(cfg, task, monkeypatch, payload_v3=report())
    p = projector(cfg)
    p.tick()
    p.close()
    path = _shared_path(cfg, task.task_id, attempt.attempt_id)
    value = read_json(path)
    value["fencing_token"] += 1
    replace_advisory_snapshot(path, value)
    rejected = inspect_task(cfg, task.task_id)["progress_scoped"]
    assert rejected["status"] == "unavailable"
    assert rejected["observation_state"] == "unavailable"
    assert rejected["reason"] == "identity_mismatch"


@pytest.mark.parametrize(
    "payload",
    [
        None,
        {"protocol_version": 1000},
        {"metrics": {"loss": 1.0}},
    ],
)
def test_missing_or_malformed_progress_does_not_fail_task(cfg, monkeypatch, payload):
    task = submit(cfg, ["echo", "ok"])
    launch(cfg, task, monkeypatch, payload_v3=payload)
    p = projector(cfg)
    p.tick()
    p.close()
    view = inspect_task(cfg, task.task_id)
    assert view["task"]["state"]["projection"] == "succeeded"
    assert view["progress_scoped"]["status"] == "unavailable"
    assert view["progress_scoped"]["observation_state"] == "no_report"
    assert view["progress_scoped"]["reason"] == "no_snapshot"


def test_reader_classifies_malformed_shared_snapshot(cfg, monkeypatch):
    task = submit(cfg, ["echo", "ok"])
    attempt, _ = launch(cfg, task, monkeypatch, payload_v3=report())
    p = projector(cfg)
    p.tick()
    p.close()
    path = _shared_path(cfg, task.task_id, attempt.attempt_id)
    replace_advisory_snapshot(path, {"protocol_version": 1000})

    observation = inspect_task(cfg, task.task_id)["progress_scoped"]

    assert observation["status"] == "unavailable"
    assert observation["observation_state"] == "unavailable"
    assert observation["reason"] == "invalid_snapshot"


def test_terminal_inspection_is_read_only_and_preserves_observed_timestamp(cfg, monkeypatch):
    task = submit(cfg, ["echo", "ok"])
    attempt, _ = launch(cfg, task, monkeypatch, payload_v3=report())
    p = projector(cfg)
    p.tick()
    p.close()

    shared = _shared_path(cfg, task.task_id, attempt.attempt_id)
    before = (shared.stat().st_ino, shared.stat().st_size, shared.stat().st_mtime_ns)
    first = inspect_task(cfg, task.task_id)["progress_scoped"]
    second = inspect_task(cfg, task.task_id)["progress_scoped"]
    after = (shared.stat().st_ino, shared.stat().st_size, shared.stat().st_mtime_ns)

    assert first == second
    assert first["observation_state"] == "available"
    assert first["progress"]["activity"]["current"] == 3
    assert first["reported_at"] == second["reported_at"]
    assert before == after


def test_query_normalizes_optional_payload_fields_and_formatter_keeps_json_canonical(cfg, monkeypatch):
    task = submit(cfg, ["echo", "ok"])
    launch(
        cfg,
        task,
        monkeypatch,
        payload_v3={
            "protocol_version": 3,
            "update_id": "minimal",
            "activity": {"stage": "train", "current": None, "total": None, "unit": None, "message": None},
            "overall": None,
            "metrics": {},
            "completeness": {"complete": True, "omitted_metrics": 0, "reasons": []},
        },
    )
    p = projector(cfg)
    p.tick()
    p.close()
    view = inspect_task(cfg, task.task_id)
    observation = view["progress_scoped"]

    assert set(observation) == {
        "status",
        "observation_state",
        "reason",
        "protocol_version",
        "task_id",
        "attempt_id",
        "attempt_number",
        "machine_name",
        "launch_id",
        "wrapper_pid",
        "wrapper_start_time_ticks",
        "registration_generation",
        "fencing_token",
        "source_update_id",
        "sequence",
        "reported_at",
        "advanced_at",
        "progress",
    }
    assert observation["progress"]["activity"] == {
        "stage": "train",
        "current": None,
        "total": None,
        "unit": None,
        "message": None,
    }
    detailed = render(CliOutput(OutputKind.TASK_SHOW, view, {"details": True}), "human")
    assert "Progress status: available" in detailed
    assert "Metrics: none" in detailed

    def fail_if_formatted(*_args, **_kwargs):
        raise AssertionError("JSON rendering invoked human progress formatting")

    monkeypatch.setattr("qqtools.plugins.qexp.cli.output.task.format_progress_details", fail_if_formatted)
    assert json.loads(render(CliOutput(OutputKind.TASK_SHOW, view), "json")) == view


def test_disabled_policy_strips_custom_v3_details_but_preserves_activity(cfg, monkeypatch):
    task = submit_specs(
        cfg, [{"command": ["true"], "working_directory": str(cfg.project_root), "live_progress": False}]
    )[0]
    activity = {"stage": "custom-stage", "current": 3, "total": 10, "unit": "batch", "message": "ready"}
    attempt, _ = launch(
        cfg,
        task,
        monkeypatch,
        payload_v3={
            "protocol_version": 3,
            "update_id": "custom-update",
            "activity": activity,
            "overall": {"current": 8, "total": 10, "unit": "step", "label": "Training"},
            "metrics": {"loss": 0.25},
            "completeness": {"complete": False, "omitted_metrics": 1, "reasons": ["metric_limit"]},
        },
    )
    projector_v3 = ProgressV3Projector(cfg, registration_generation=_TEST_GENERATION)
    projector_v3.tick()
    projector_v3.close()
    snapshot = read_json(cfg.shared_root / "progress-v3" / task.task_id / f"{attempt.attempt_id}.json")
    assert snapshot["progress"]["metrics"] == {"loss": 0.25}

    view = inspect_task(cfg, task.task_id)
    assert view["reporting_policy"]["state"] == "disabled"
    assert view["selected_progress_protocol_version"] == 3
    output = CliOutput(OutputKind.TASK_SHOW, view, {"details": True})
    scoped = json.loads(render(output, "json"))["progress_scoped"]
    assert {key: scoped[key] for key in snapshot if key != "progress"} == {
        key: value for key, value in snapshot.items() if key != "progress"
    }
    assert scoped["progress"] == {
        "activity": activity,
        "overall": None,
        "metrics": {},
        "completeness": {"complete": True, "omitted_metrics": 0, "reasons": []},
    }
    human = render(output, "human")
    assert "custom-stage" in human
    assert "Training" not in human
    assert "loss" not in human


def test_running_query_rejects_registration_replacement_and_keeps_nullable_identity(cfg, monkeypatch):
    task = submit(cfg, ["echo", "ok"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    attempt_record = read_json(attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number))["attempt"]
    snapshot = {
        "protocol_version": 3,
        "task_id": task.task_id,
        "attempt_id": attempt.attempt_id,
        "attempt_number": attempt.attempt_number,
        "machine_name": attempt.machine_name,
        "launch_id": attempt_record["authorization"]["launch_id"],
        "wrapper_pid": None,
        "wrapper_start_time_ticks": None,
        "registration_generation": "generation-1",
        "fencing_token": attempt.current_fencing_token,
        "source_update_id": "update-1",
        "sequence": 1,
        "reported_at": "2026-09-20T00:00:00Z",
        "advanced_at": "2026-09-20T00:00:00Z",
        "progress": {
            "activity": {"stage": "train", "current": 1, "total": None, "unit": None, "message": None},
            "overall": None,
            "metrics": {},
            "completeness": {"complete": True, "omitted_metrics": 0, "reasons": []},
        },
    }
    path = _shared_path(cfg, task.task_id, attempt.attempt_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    replace_advisory_snapshot(path, snapshot)
    generations = iter(("generation-1", "generation-2"))
    monkeypatch.setattr(
        "qqtools.plugins.qexp.runtime.progress._running_registration_generation",
        lambda *_args: next(generations),
    )

    observation = inspect_task(cfg, task.task_id)["progress_scoped"]

    assert observation == {
        "status": "unavailable",
        "observation_state": "unavailable",
        "reason": "identity_mismatch",
    }


def test_terminal_query_does_not_require_current_registration_generation(cfg, monkeypatch):
    task = submit(cfg, ["echo", "ok"])
    launch(cfg, task, monkeypatch, payload_v3=report())
    p = projector(cfg)
    p.tick()
    p.close()
    monkeypatch.setattr(
        "qqtools.plugins.qexp.runtime.progress._running_registration_generation",
        lambda *_args: pytest.fail("terminal progress queried the current registration"),
    )

    observation = inspect_task(cfg, task.task_id)["progress_scoped"]

    assert observation["observation_state"] == "available"


def test_cleanup_removes_progress_sidecars(cfg, monkeypatch):
    task = submit(cfg, ["echo", "ok"])
    attempt, _ = launch(cfg, task, monkeypatch, payload_v3=report())
    p = projector(cfg)
    p.tick()
    p.close()
    path = cfg.runtime_root / "progress-coordinator" / "v3" / f"{attempt.attempt_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    replace_advisory_snapshot(path, {"cadence": {}})
    clean(cfg, task_id=task.task_id, reservation_runtime_root=cfg.runtime_root)
    assert not (cfg.shared_root / "progress-v3" / task.task_id).exists()
    assert not local_progress_path(cfg.runtime_root, attempt.attempt_id).parent.exists()
    for directory in ("progress-v3-contexts", "progress-v3-observed", "progress-diagnostics"):
        assert not (cfg.runtime_root / directory / f"{attempt.attempt_id}.json").exists()
    assert not path.exists()


def test_real_guardian_inherits_channel_and_runs_public_api(cfg, monkeypatch):
    if not sys.platform.startswith("linux"):
        pytest.skip("qexp process guardian requires Linux")
    source_root = str(Path(__file__).resolve().parents[3] / "src")
    monkeypatch.setenv("PYTHONPATH", source_root + os.pathsep + os.environ.get("PYTHONPATH", ""))
    for key in ("RANK", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK"):
        monkeypatch.delenv(key, raising=False)
    code = "from qqtools.qexp import progress; progress.update(stage='download',current=3,total=10,unit='file'); progress.flush(timeout=1); print('done')"
    task = submit(cfg, [sys.executable, "-c", code])
    attempt = claim_task(cfg, task.task_id, [0])
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    launch_id = read_json(attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number))["attempt"][
        "authorization"
    ]["launch_id"]

    class BoundedChild:
        def __init__(self, *args, **kwargs):
            self.child = subprocess.Popen(*args, **kwargs)
            self.pid = self.child.pid

        def wait(self):
            try:
                return self.child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(self.pid, 9)
                self.child.wait(timeout=5)
                raise

    assert (
        run_attempt(
            cfg,
            task.task_id,
            attempt.attempt_id,
            attempt.current_fencing_token,
            launch_id,
            popen_factory=BoundedChild,
        )
        == 0
    )
    AuthoritySupervisor(cfg).tick()
    p = ProgressV3Projector(cfg, registration_generation=_TEST_GENERATION)
    p.tick()
    p.close()
    assert inspect_task(cfg, task.task_id)["progress_scoped"]["progress"]["activity"]["current"] == 3
    assert read_logs(cfg, task.task_id).strip() == "done"


@pytest.mark.parametrize("scoped", [False, True])
def test_selected_third_party_producer_projects_v3_and_details(tmp_path, monkeypatch, scoped):
    source_root = str(Path(__file__).resolve().parents[3] / "src")
    monkeypatch.setenv("PYTHONPATH", source_root + os.pathsep + os.environ.get("PYTHONPATH", ""))
    monkeypatch.setenv("QEXP_PROGRESS_V2_PATH", "/must-not-be-inherited")
    for key in ("RANK", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK"):
        monkeypatch.delenv(key, raising=False)
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    code = (
        "from qqtools.qexp import progress\n"
        "assert progress.update(stage='custom-stage',current=3,total=None,unit='batch',"
        "message='ready',metrics={'loss':0.25,'lr':0.001})\n"
        "progress.flush(timeout=1)\n"
    )
    if scoped:
        code = code.replace(
            "metrics={'loss':0.25,'lr':0.001})",
            "metrics={'loss':0.25,'lr':0.001},overall=progress.Counter(current=8,total=10,unit='step',label='Training'))",
        )
    task = submit_specs(
        cfg,
        [{"command": [sys.executable, "-c", code], "working_directory": str(tmp_path), "live_progress": True}],
    )[0]
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    launch_id = read_json(attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number))["attempt"][
        "authorization"
    ]["launch_id"]
    runner = subprocess.run(
        [
            sys.executable,
            "-m",
            "qqtools.plugins.qexp.runner",
            "--shared-root",
            str(cfg.shared_root),
            "--machine",
            cfg.machine_name,
            "--task-id",
            task.task_id,
            "--attempt-id",
            attempt.attempt_id,
            "--fencing-token",
            str(attempt.current_fencing_token),
            "--launch-id",
            launch_id,
            "--runtime-root",
            str(cfg.runtime_root),
        ],
        check=False,
        timeout=30,
        env=os.environ.copy(),
        capture_output=True,
        text=True,
    )
    assert runner.returncode == 0, runner.stderr
    AuthoritySupervisor(cfg).tick()

    p = ProgressV3Projector(cfg, registration_generation="test-generation")
    p.tick()
    p.close()
    view = inspect_task(cfg, task.task_id)
    assert view["task"]["state"]["projection"] == "succeeded"
    assert view["selected_progress_protocol_version"] == 3
    assert view["progress_scoped"]["progress"]["activity"]["stage"] == "custom-stage"
    assert view["progress_scoped"]["progress"]["metrics"] == {"loss": 0.25, "lr": 0.001}
    if scoped:
        assert view["selected_progress_protocol_version"] == 3
        assert view["progress_scoped"]["progress"]["overall"]["current"] == 8
        assert "Overall: Training: 80%" in render(CliOutput(OutputKind.TASK_SHOW, view, {"porcelain": True}), "human")
        assert "Training: 80%" in render(CliOutput(OutputKind.TASK_SHOW, view, {"details": True}), "human")
    assert "Task ID" in render(CliOutput(OutputKind.TASK_SHOW, view, {"details": True}), "human")
    assert "Metric loss" in render(CliOutput(OutputKind.TASK_SHOW, view, {"details": True}), "human")

    path = cfg.shared_root / "progress-v3" / task.task_id / f"{attempt.attempt_id}.json"
    malformed = read_json(path)
    malformed["progress"]["metrics"]["loss"] = True
    replace_advisory_snapshot(path, malformed)
    fallback = inspect_task(cfg, task.task_id)
    assert fallback["task"]["state"]["projection"] == "succeeded"
    assert fallback["progress_scoped"]["reason"] == "invalid_snapshot"
    assert "Metric loss" not in render(CliOutput(OutputKind.TASK_SHOW, fallback, {"details": True}), "human")

    cleanup_result = clean(cfg, task_id=task.task_id, reservation_runtime_root=cfg.runtime_root)
    assert cleanup_result["operations"][task.task_id]["state"] == "completed", (
        cleanup_result["operations"][task.task_id]["blockers"],
        cleanup_result["operations"][task.task_id]["pending_machines"],
    )
    assert not shared_progress_path(cfg.shared_root, task.task_id, attempt.attempt_id).exists()
    assert not (cfg.shared_root / "progress-v2" / task.task_id).exists()
    assert not (cfg.shared_root / "progress-v3" / task.task_id).exists()
    assert not (cfg.runtime_root / "progress-v3-contexts" / f"{attempt.attempt_id}.json").exists()
    assert not (cfg.runtime_root / "progress-v3-observed" / f"{attempt.attempt_id}.json").exists()


def test_idle_progress_coordinator_does_not_poll_shared_registration(tmp_path):
    from types import SimpleNamespace

    from qqtools.plugins.qexp.agent.bindings import ProjectBinding
    from qqtools.plugins.qexp.agent.progress_coordinator import ProgressObservationCoordinator

    binding = ProjectBinding.from_canonical_paths("p", tmp_path / "project/.qexp", "gpu-1", registration_generation="g")
    runtime_root = tmp_path / "project-runtime"
    runtime_root.mkdir()

    class Runtime:
        def project_paths(self, project_id):
            return {"root": runtime_root}

        def binding_write_eligible(self, *args, **kwargs):
            pytest.fail("idle progress coordinator touched shared registration")

    calls = []
    controller = SimpleNamespace(
        executor=SimpleNamespace(unresolved_requests=lambda: ()),
        advance_progress_projection=lambda _bindings, _revision, parameters: calls.append(parameters) or {},
    )
    coordinator = ProgressObservationCoordinator(Runtime())
    coordinator.advance(controller, [binding], 1)
    assert calls == [{}]
    assert all(not entry.projectors for entry in coordinator._entries.values())


def _spawn_runner(cfg, task, attempt, launch_id, env):
    return subprocess.Popen(
        [
            sys.executable,
            "-m",
            "qqtools.plugins.qexp.runner",
            "--shared-root",
            str(cfg.shared_root),
            "--machine",
            cfg.machine_name,
            "--task-id",
            task.task_id,
            "--attempt-id",
            attempt.attempt_id,
            "--fencing-token",
            str(attempt.current_fencing_token),
            "--launch-id",
            launch_id,
            "--runtime-root",
            str(cfg.runtime_root),
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _wait_until(predicate, *, timeout: float = 15.0) -> None:
    import time

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    raise AssertionError("Timed out waiting for condition")


def test_default_running_task_zero_push_writes_pulls_log_progress_and_terminal_does_not_pull(tmp_path, monkeypatch):
    from qqtools.plugins.qexp.agent.context import MachineRuntime
    from qqtools.plugins.qexp.runtime.observation.dashboard import read_dashboard_summary
    from qqtools.plugins.qexp.runtime.paths import shared_paths

    source_root = str(Path(__file__).resolve().parents[3] / "src")
    monkeypatch.setenv("PYTHONPATH", source_root + os.pathsep + os.environ.get("PYTHONPATH", ""))
    for key in ("RANK", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK"):
        monkeypatch.delenv(key, raising=False)

    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    MachineRuntime(tmp_path / "machine").add_binding(cfg.shared_root, cfg.machine_name)
    gate = tmp_path / "stop.gate"
    code = (
        "import os, time\n"
        "from pathlib import Path\n"
        "assert os.environ.get('QEXP_PROGRESS_DETAIL') == '0'\n"
        "print('[2026-12-10 12:00:00,000][progress.py:481][INFO] [Train] Batch 10/100 loss: 0.5000 LR: 0.001000', flush=True)\n"
        "print('[2026-12-10 12:00:10,000][progress.py:481][INFO] [Train] Batch 30/100 loss: 0.2500 LR: 0.001000', flush=True)\n"
        f"while not Path({str(gate)!r}).exists():\n"
        "    time.sleep(0.05)\n"
    )
    task = submit_specs(
        cfg,
        [{"command": [sys.executable, "-c", code], "working_directory": str(tmp_path), "live_progress": False}],
    )[0]
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    launch_id = read_json(attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number))["attempt"][
        "authorization"
    ]["launch_id"]

    proc = _spawn_runner(cfg, task, attempt, launch_id, os.environ.copy())
    try:
        log_file = shared_paths(cfg.shared_root)["logs"] / task.task_id / f"{attempt.attempt_id}.log"
        _wait_until(
            lambda: log_file.exists() and "Batch 30/100" in log_file.read_text(encoding="utf-8", errors="ignore")
        )
        AuthoritySupervisor(cfg).tick()

        assert not (cfg.shared_root / "progress-v3" / task.task_id).exists()
        assert not (cfg.shared_root / "progress-v3-contexts" / task.task_id).exists()

        dashboard = read_dashboard_summary(cfg)
        running_rows = [row for row in dashboard["active_samples"] if row["task_id"] == task.task_id]
        assert len(running_rows) == 1
        assert running_rows[0]["selected_progress"]["source"] == "log"
        assert running_rows[0]["selected_progress"]["progress"]["activity"]["current"] == 30

        view = inspect_task(cfg, task.task_id)
        assert view["progress_scoped"]["source"] == "log"
        assert view["progress_scoped"]["eta_seconds"] == pytest.approx(35.0)
        assert view["progress_scoped"]["progress"]["metrics"] == {"loss": 0.25, "lr": 0.001}

        rendered = render(
            CliOutput(
                kind=OutputKind.TASK_SHOW,
                payload=view,
                presentation={"details": True, "color": False},
            ),
            "human",
        )
        assert "Progress source: log" in rendered
        assert "ETA: 35s" in rendered
        assert "Overall: not provided" in rendered

        gate.write_text("go", encoding="utf-8")
        assert proc.wait(timeout=15) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    AuthoritySupervisor(cfg).tick()
    terminal_view = inspect_task(cfg, task.task_id)
    assert terminal_view["task"]["state"]["projection"] == "succeeded"
    assert terminal_view["progress_scoped"]["observation_state"] == "no_report"


def test_accepted_push_wins_over_log_without_merging(tmp_path, monkeypatch):
    from qqtools.plugins.qexp.agent.context import MachineRuntime
    from qqtools.plugins.qexp.runtime.paths import shared_paths

    source_root = str(Path(__file__).resolve().parents[3] / "src")
    monkeypatch.setenv("PYTHONPATH", source_root + os.pathsep + os.environ.get("PYTHONPATH", ""))
    for key in ("RANK", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK"):
        monkeypatch.delenv(key, raising=False)

    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    binding = MachineRuntime(tmp_path / "machine").add_binding(cfg.shared_root, cfg.machine_name)
    gate = tmp_path / "stop.gate"
    code = (
        "import time\n"
        "from pathlib import Path\n"
        "from qqtools.qexp import progress\n"
        "assert progress.update(stage='sdk-stage', current=7, total=10, unit='step', "
        "metrics={'sdk_metric': 1.5}, overall=progress.Counter(current=7, total=10, unit='step', label='Run'))\n"
        "print('[2026-12-10 12:00:00][INFO] [Train] Batch 1/100 loss: 9.99 LR: 0.5', flush=True)\n"
        f"while not Path({str(gate)!r}).exists():\n"
        "    time.sleep(0.05)\n"
        "progress.flush(timeout=1)\n"
    )
    task = submit_specs(
        cfg,
        [{"command": [sys.executable, "-c", code], "working_directory": str(tmp_path), "live_progress": True}],
    )[0]
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    launch_id = read_json(attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number))["attempt"][
        "authorization"
    ]["launch_id"]

    proc = _spawn_runner(cfg, task, attempt, launch_id, os.environ.copy())
    projector = ProgressV3Projector(cfg, registration_generation=binding.registration_generation)
    try:
        log_file = shared_paths(cfg.shared_root)["logs"] / task.task_id / f"{attempt.attempt_id}.log"
        snapshot = cfg.shared_root / "progress-v3" / task.task_id / f"{attempt.attempt_id}.json"

        def push_projected() -> bool:
            AuthoritySupervisor(cfg).tick()
            projector.tick()
            return (
                snapshot.exists()
                and log_file.exists()
                and "Batch 1/100" in log_file.read_text(encoding="utf-8", errors="ignore")
            )

        _wait_until(push_projected)

        view = inspect_task(cfg, task.task_id)
        assert view["selected_progress_protocol_version"] == 3
        assert view["progress_scoped"]["progress"]["activity"]["stage"] == "sdk-stage"
        assert view["progress_scoped"]["progress"]["metrics"] == {"sdk_metric": 1.5}
        assert "loss" not in view["progress_scoped"]["progress"]["metrics"]

        rendered = render(
            CliOutput(
                kind=OutputKind.TASK_SHOW,
                payload=view,
                presentation={"details": True, "color": False},
            ),
            "human",
        )
        assert "Progress source: sdk" in rendered

        gate.write_text("go", encoding="utf-8")
        assert proc.wait(timeout=15) == 0
    finally:
        projector.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
