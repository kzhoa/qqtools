from pathlib import Path
from types import SimpleNamespace

import pytest

from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.commands.task import submit
from qqtools.plugins.qexp.executor import Executor, LaunchHandle, LaunchHandoff
from qqtools.plugins.qexp.layout import validate_root_contract
from qqtools.plugins.qexp.machine_config import init_shared_root
from qqtools.plugins.qexp.project_maintenance import reconcile_project_reservations
from qqtools.plugins.qexp.runtime.paths import task_path
from qqtools.plugins.qexp.runtime.resources.cpu_lane import cpu_reservation_snapshot, release_cpu, set_cpu_lane_capacity
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from tests.helpers.qexp.scheduling import (
    attached_project_io_executor,
    authorize_launch,
    claim_task,
    run_isolated_dispatch_until,
)

pytestmark = pytest.mark.integration


class _RecordingExecutor(Executor):
    def __init__(self) -> None:
        super().__init__(tmux_available=lambda: False)
        self.launched: list[tuple[str, list[int]]] = []

    def initiate_authorized_attempt(self, cfg, *, claim_identity, launch_id, launch_handoff_timeout_seconds=None):
        task_id = claim_identity["task_id"]
        attempt_id = claim_identity["attempt_id"]
        self.launched.append((task_id, []))
        intent = cfg.runtime_root / "launch-intents" / f"{attempt_id}.json"
        intent.parent.mkdir(parents=True, exist_ok=True)
        intent.touch()
        process = SimpleNamespace(pid=4321, poll=lambda: 0)
        handle = LaunchHandle("detached", process, runner_process=process)
        return handle, LaunchHandoff(attempt_id, intent, 0.0, handle)


def test_canonical_root_dispatches_cpu_only_task(tmp_path: Path) -> None:
    working_directory = tmp_path / "work"
    working_directory.mkdir()
    runtime = MachineRuntime(tmp_path / "runtime")
    initialize_machine(runtime, "cpu-host")
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "cpu-host", runtime_root=runtime.root)
    runtime.add_binding(cfg.shared_root, cfg.machine_name)
    set_cpu_lane_capacity(runtime.root, capacity=2)
    task = submit(
        cfg,
        ["echo", "ok"],
        requested_gpus=0,
        requested_cpus=1,
        working_dir=working_directory,
    )
    executor = _RecordingExecutor()

    with attached_project_io_executor(runtime):
        run_isolated_dispatch_until(
            runtime,
            lambda results: any(item.get("launched") == [task.task_id] for item in results),
            available_gpus=[],
            executor=executor,
        )

    assert executor.launched == [(task.task_id, [])]
    _policy, reservations = cpu_reservation_snapshot(runtime.root)
    assert [item["cpu_slots"] for item in reservations] == [1]


def test_legacy_root_rejects_cpu_only_submission_without_task_write(tmp_path: Path) -> None:
    working_directory = tmp_path / "work"
    working_directory.mkdir()
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "cpu-host")
    schema_path = cfg.shared_root / "schema" / "version.json"
    schema = read_json(schema_path)
    schema["schema"]["version"] = 6
    atomic_replace(schema_path, schema)

    with pytest.raises(RuntimeError, match="expected schema 7"):
        submit(
            cfg,
            ["echo", "no"],
            requested_gpus=0,
            requested_cpus=1,
            working_dir=working_directory,
        )
    assert not list((cfg.shared_root / "tasks").glob("*.json"))


def test_cpu_claim_race_does_not_consume_the_next_task_slot(tmp_path: Path, monkeypatch) -> None:
    working_directory = tmp_path / "work"
    working_directory.mkdir()
    runtime = MachineRuntime(tmp_path / "runtime")
    initialize_machine(runtime, "cpu-host")
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "cpu-host", runtime_root=runtime.root)
    other_cfg = init_shared_root(cfg.shared_root, "cpu-host", runtime_root=tmp_path / "other-rt")
    set_cpu_lane_capacity(other_cfg.runtime_root, capacity=1)
    runtime.add_binding(cfg.shared_root, cfg.machine_name)
    set_cpu_lane_capacity(runtime.root, capacity=1)
    first = submit(
        cfg,
        ["echo", "first"],
        requested_gpus=0,
        requested_cpus=1,
        task_id="frsta7930000",
        working_dir=working_directory,
    )
    expected = submit(
        cfg,
        ["echo", "second"],
        requested_gpus=0,
        requested_cpus=1,
        task_id="secnd1636000",
        working_dir=working_directory,
    )
    executor = _RecordingExecutor()

    with attached_project_io_executor(runtime) as io_executor:
        original_prepare = io_executor.prepare_scheduler_claim
        raced = False

        def race_first_claim(*args, **kwargs):
            nonlocal raced
            if not raced:
                raced = True
                assert claim_task(other_cfg, first.task_id, []) is not None
            return original_prepare(*args, **kwargs)

        monkeypatch.setattr(io_executor, "prepare_scheduler_claim", race_first_claim)
        run_isolated_dispatch_until(
            runtime,
            lambda results: any(item.get("launched") == [expected.task_id] for item in results),
            available_gpus=[],
            executor=executor,
        )

    assert executor.launched == [(expected.task_id, [])]


def test_project_reconciliation_releases_a_stale_cpu_reservation(tmp_path: Path) -> None:
    working_directory = tmp_path / "work"
    working_directory.mkdir()
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "cpu-host")
    set_cpu_lane_capacity(cfg.runtime_root, capacity=1)
    task = submit(
        cfg,
        ["echo", "stale"],
        requested_gpus=0,
        requested_cpus=1,
        working_dir=working_directory,
    )
    attempt = claim_task(cfg, task.task_id, [])
    assert attempt is not None
    task_path(cfg.shared_root, task.task_id).unlink()

    reconcile_project_reservations(cfg)

    _policy, reservations = cpu_reservation_snapshot(cfg.runtime_root)
    assert reservations == ()


def test_cpu_launch_authorization_rejects_a_released_reservation(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "cpu-host")
    set_cpu_lane_capacity(cfg.runtime_root, capacity=1)
    task = submit(cfg, ["echo", "cpu"], requested_gpus=0, requested_cpus=1, working_dir=work)
    attempt = claim_task(cfg, task.task_id, [])
    assert attempt is not None
    assert release_cpu(cfg.runtime_root, attempt.reservation_id, "provisional_expired")

    assert not authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    assert cpu_reservation_snapshot(cfg.runtime_root)[1] == ()


def test_normal_access_rejects_a_legacy_cpu_lane_root(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    MachineRuntime(cfg.runtime_root).add_binding(cfg.shared_root, cfg.machine_name)
    path = cfg.shared_root / "schema" / "version.json"
    schema = read_json(path)
    schema["schema"]["version"] = 6
    atomic_replace(path, schema)

    before = path.read_bytes()
    with pytest.raises(RuntimeError, match="1[.]3[.]35"):
        validate_root_contract(cfg)
    assert path.read_bytes() == before
