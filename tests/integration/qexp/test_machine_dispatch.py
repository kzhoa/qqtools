from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.lifecycle import dispatch_machine_cycle_locked
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.doctor import repair_metadata
from qqtools.plugins.qexp.executor import LaunchHandle, LaunchHandoff
from qqtools.plugins.qexp.runtime.resources.reservations import (
    ReservationIdentity,
    active_reservations,
    attach,
    release_if_matches,
    reserve,
    reserved_gpu_ids,
)
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.tasks import load_task
from qqtools.plugins.qexp.scheduling.offline_authority import resume_starting_attempt
from tests.helpers.qexp.scheduling import (
    attached_project_io_executor,
    authorize_launch,
    claim_task,
    run_isolated_dispatch_until,
)

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


class _RecordingExecutor:
    def __init__(self) -> None:
        self.launched: list[tuple[str, str]] = []

    def initiate_authorized_attempt(self, cfg, *, claim_identity, launch_id, launch_handoff_timeout_seconds=None):
        task_id = claim_identity["task_id"]
        attempt_id = claim_identity["attempt_id"]
        self.launched.append((task_id, attempt_id))
        intent = cfg.runtime_root / "launch-intents" / f"{attempt_id}.json"
        intent.parent.mkdir(parents=True, exist_ok=True)
        intent.touch()
        process = SimpleNamespace(pid=4321, poll=lambda: 0)
        handle = LaunchHandle("detached", process, runner_process=process)
        return handle, LaunchHandoff(attempt_id, intent, 0.0, handle)


def test_dispatch_requires_project_io_executor(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "gpu-1", agent_mode="on_demand")
    with pytest.raises(RuntimeError, match="ProjectIOExecutor"):
        dispatch_machine_cycle_locked(
            runtime,
            available_gpus=[],
            supervise=False,
            publish_snapshots=False,
        )


def test_full_capacity_skips_scheduler_work_but_runs_maintenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1")
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "gpu-1", agent_mode="on_demand")
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
    reservation = reserve(
        runtime.root,
        "unknown-task",
        [0],
        attempt_id="unknown-attempt",
        fencing_token=1,
        project_id="unknown-project",
    )
    attach(runtime.root, reservation["reservation"]["reservation_id"], "unknown-attempt", 1)
    maintenance_calls: list[str] = []

    with attached_project_io_executor(runtime) as io_executor:
        original_maintenance = io_executor.prepare_maintenance_descriptor_advance

        def track_maintenance(target_binding, *args, **kwargs):
            maintenance_calls.append(target_binding.project_id)
            return original_maintenance(target_binding, *args, **kwargs)

        def fail_observe(*_args, **_kwargs):
            raise AssertionError("scheduler observation must not run at full capacity")

        monkeypatch.setattr(io_executor, "prepare_maintenance_descriptor_advance", track_maintenance)
        monkeypatch.setattr(io_executor, "prepare_scheduler_observe", fail_observe)

        results = run_isolated_dispatch_until(
            runtime,
            lambda _results: (
                runtime.authority_ready_generations.get(binding.project_id) == binding.registration_generation
                and bool(maintenance_calls)
                and not io_executor.has_unfinished_work()
            ),
            available_gpus=[0],
        )

    assert set(maintenance_calls) == {binding.project_id}
    assert not results or results[0]["project_id"] == binding.project_id
    assert not results or results[0]["launched"] == []
    assert reserved_gpu_ids(runtime.root) == {0}
    assert (runtime.paths["diagnostics"] / "scheduler-cycle.json").exists()


def test_full_capacity_advances_resident_resumable_maintenance(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1")
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "gpu-1", agent_mode="on_demand")
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
    repair_metadata(cfg, reservation_runtime_root=runtime.root, max_work_items=1)
    maintenance_root = cfg.shared_root / "operations" / "maintenance-v1"
    pointer = read_json(maintenance_root / "full-audit.current.json")
    descriptor_path = maintenance_root / pointer["descriptor_file"]
    revision_before = read_json(descriptor_path)["progress_revision"]
    reservation = reserve(
        runtime.root,
        "unknown-task",
        [0],
        attempt_id="unknown-attempt",
        fencing_token=1,
        project_id="unknown-project",
    )
    attach(runtime.root, reservation["reservation"]["reservation_id"], "unknown-attempt", 1)

    with attached_project_io_executor(runtime):
        results = run_isolated_dispatch_until(
            runtime,
            lambda items: (
                read_json(descriptor_path)["progress_revision"] > revision_before
                and any(item.get("project_id") == binding.project_id and "maintenance" in item for item in items)
            ),
            available_gpus=[0],
        )

    assert read_json(descriptor_path)["progress_revision"] > revision_before
    result = next(result for result in results if result["project_id"] == binding.project_id)
    assert result["maintenance"]["maintenance_state"] in {"pending", "running", "completed"}


def test_stale_reservation_is_released_before_capacity_gate(tmp_path: Path) -> None:
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1")
    stale = submit(cfg, ["echo", "stale"], working_dir=work_dir)
    ready = submit(cfg, ["echo", "ready"], working_dir=work_dir)
    stale_path = cfg.shared_root / "tasks" / f"{stale.task_id}.json"
    stale_value = read_json(stale_path)
    stale_value["task"]["state"].update({"projection": "failed", "reason": "test_failure"})
    atomic_replace(stale_path, stale_value)
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "gpu-1", agent_mode="on_demand")
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
    reservation = reserve(
        runtime.root,
        stale.task_id,
        [0],
        attempt_id=f"{stale.task_id}-attempt-1",
        fencing_token=1,
        project_id=binding.project_id,
        shared_root=str(cfg.shared_root),
        machine_name=binding.machine_name,
    )
    attach(runtime.root, reservation["reservation"]["reservation_id"], f"{stale.task_id}-attempt-1", 1)
    executor = _RecordingExecutor()

    with attached_project_io_executor(runtime):
        results = run_isolated_dispatch_until(
            runtime,
            lambda items: any(item["launched"] == [ready.task_id] for item in items),
            available_gpus=[0],
            executor=executor,
        )

    assert results == [
        {
            "project_id": binding.project_id,
            "launched": [ready.task_id],
            "status": "dispatched",
        }
    ]
    assert executor.launched[0][0] == ready.task_id
    assert load_task(cfg, stale.task_id).state["projection"] == "failed"
    assert active_reservations(runtime.root)[0]["task_id"] == ready.task_id


def test_identity_fenced_release_rejects_replaced_reservation(tmp_path: Path) -> None:
    runtime_root = tmp_path / "runtime"
    value = reserve(runtime_root, "task-1", [0], attempt_id="attempt-1", fencing_token=1)
    reservation_id = value["reservation"]["reservation_id"]
    attach(runtime_root, reservation_id, "attempt-1", 1)
    identity = ReservationIdentity.from_record(active_reservations(runtime_root)[0])
    path = runtime_root / "reservations" / "active" / f"{reservation_id}.json"
    replacement = read_json(path)
    replacement["reservation"]["acquisition_id"] = "replacement-acquisition"
    atomic_replace(path, replacement)

    assert release_if_matches(runtime_root, identity, "stale") is False
    assert reserved_gpu_ids(runtime_root) == {0}


def test_starting_recovery_uses_exact_active_reservation(tmp_path: Path) -> None:
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1")
    task = submit(cfg, ["echo", "recover"], working_dir=work_dir)
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "gpu-1", agent_mode="on_demand")
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
    attempt = claim_task(
        cfg,
        task.task_id,
        [0],
        reservation_runtime_root=runtime.root,
        project_id=binding.project_id,
    )
    assert attempt is not None
    assert authorize_launch(
        cfg,
        task.task_id,
        attempt.attempt_id,
        attempt.current_fencing_token,
        reservation_runtime_root=runtime.root,
    )
    executor = _RecordingExecutor()

    with attached_project_io_executor(runtime):
        results = run_isolated_dispatch_until(
            runtime,
            lambda items: any(item["launched"] == [task.task_id] for item in items),
            available_gpus=[0],
            executor=executor,
        )

    assert results == [
        {
            "project_id": binding.project_id,
            "launched": [task.task_id],
            "status": "dispatched",
        }
    ]
    assert executor.launched == [(task.task_id, attempt.attempt_id)]


def test_starting_recovery_rejects_mismatched_active_reservation(tmp_path: Path) -> None:
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1")
    task = submit(cfg, ["echo", "recover"], working_dir=work_dir)
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "gpu-1", agent_mode="on_demand")
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
    attempt = claim_task(
        cfg,
        task.task_id,
        [0],
        reservation_runtime_root=runtime.root,
        project_id=binding.project_id,
    )
    assert attempt is not None
    reservation = ReservationIdentity.from_record(active_reservations(runtime.root)[0])
    task_before = load_task(cfg, task.task_id).to_dict()

    assert (
        resume_starting_attempt(
            cfg,
            task.task_id,
            reservation_runtime_root=runtime.root,
            expected_reservation=replace(reservation, reservation_id="different-reservation"),
        )
        is None
    )
    assert load_task(cfg, task.task_id).to_dict() == task_before


def test_reservation_verification_error_is_fail_closed_and_project_isolated(
    tmp_path: Path,
) -> None:
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1")
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "gpu-1", agent_mode="on_demand")
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
    reservation = reserve(
        runtime.root,
        "task-1",
        [0],
        attempt_id="attempt-1",
        fencing_token=1,
        project_id=binding.project_id,
    )
    attach(runtime.root, reservation["reservation"]["reservation_id"], "attempt-1", 1)
    (cfg.shared_root / "tasks" / "task-1.json").write_text("{corrupt", encoding="utf-8")

    with attached_project_io_executor(runtime) as io_executor:
        results = run_isolated_dispatch_until(
            runtime,
            lambda _items: (
                runtime.authority_ready_generations.get(binding.project_id) == binding.registration_generation
                and not io_executor.has_unfinished_work()
            ),
            available_gpus=[0],
        )

    assert results[0]["project_id"] == binding.project_id
    assert results[0]["launched"] == []
    assert reserved_gpu_ids(runtime.root) == {0}
