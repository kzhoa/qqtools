from __future__ import annotations

import json
import time


def test_gpu_policy_cli_is_machine_scoped_and_revisioned(tmp_path, capsys) -> None:
    from qqtools.plugins.qexp.agent.context import MachineRuntime
    from qqtools.plugins.qexp.agent.setup import initialize_machine
    from qqtools.plugins.qexp.cli.entrypoint import main

    runtime_root = tmp_path / "machine"
    initialize_machine(MachineRuntime(runtime_root), "gpu-1")
    common = ["--machine-runtime-root", str(runtime_root), "gpus"]

    assert main([*common, "2,0", "--expected-revision", "0", "--format", "json"]) == 0
    current = json.loads(capsys.readouterr().out)
    assert current["previous_revision"] == 0
    assert current["current_revision"] == 1
    assert current["mode"] == "explicit"
    assert current["configured_gpu_ids"] == [0, 2]

    assert main([*common, "none", "--expected-revision", "1", "--format", "json"]) == 0
    none = json.loads(capsys.readouterr().out)
    assert none["current_revision"] == 2
    assert none["configured_gpu_ids"] == []

    assert main([*common, "all", "--expected-revision", "2", "--format", "json"]) == 0
    reset = json.loads(capsys.readouterr().out)
    assert reset["current_revision"] == 3
    assert reset["mode"] == "auto"
    assert reset["source"] == "pending"

    assert main([*common, "--format", "json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["revision"] == 3
    assert shown["source"] == "pending"
    assert shown["agent_running"] is False
    assert shown["visible_gpu_ids"] is None


def test_gpu_policy_cli_rejects_invalid_lists_without_replacing_policy(tmp_path, capsys) -> None:
    from qqtools.plugins.qexp.agent.context import MachineRuntime
    from qqtools.plugins.qexp.agent.setup import initialize_machine
    from qqtools.plugins.qexp.cli.entrypoint import main

    runtime_root = tmp_path / "machine"
    initialize_machine(MachineRuntime(runtime_root), "gpu-1")
    common = ["--machine-runtime-root", str(runtime_root), "gpus"]
    assert main([*common, "0,1"]) == 0
    capsys.readouterr()

    for invalid in ("", "0,", "0,0", "+1", "1-2"):
        assert main([*common, invalid]) == 2
        capsys.readouterr()

    assert main([*common, "0,0", "--format", "json"]) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["code"] == "invalid_argument"

    assert main([*common, "--format", "json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["revision"] == 1
    assert shown["configured_gpu_ids"] == [0, 1]


def test_explicit_none_does_not_change_cpu_lane(tmp_path, capsys) -> None:
    from qqtools.plugins.qexp.agent.context import MachineRuntime
    from qqtools.plugins.qexp.agent.setup import initialize_machine
    from qqtools.plugins.qexp.cli.entrypoint import main

    runtime_root = tmp_path / "machine"
    initialize_machine(MachineRuntime(runtime_root), "gpu-1")
    root = ["--machine-runtime-root", str(runtime_root)]
    assert main([*root, "cpus", "2", "--format", "json"]) == 0
    capsys.readouterr()
    assert main([*root, "gpus", "none", "--format", "json"]) == 0
    capsys.readouterr()
    assert main([*root, "cpus", "--format", "json"]) == 0
    lane = json.loads(capsys.readouterr().out)
    assert lane["cpu_lane"] == {"capacity": 2, "revision": 1}


def test_removed_reserved_gpu_drains_without_releasing_reservation(tmp_path, monkeypatch) -> None:
    from qqtools.plugins.qexp import gpu_policy
    from qqtools.plugins.qexp.agent.context import MachineRuntime
    from qqtools.plugins.qexp.gpu_policy import GpuDiscovery, GpuReservationPolicy
    from qqtools.plugins.qexp.runtime.resources.reservations import attach, reserve
    from qqtools.plugins.qexp.runtime.store import read_json

    runtime = MachineRuntime(tmp_path / "machine")
    discovery = GpuDiscovery((0, 1), "available", None)
    monkeypatch.setattr(gpu_policy, "discover_gpu_inventory", lambda: discovery)
    gpu_policy.set_gpu_policy(runtime, (0, 1))
    context = GpuReservationPolicy(discovery, None, "absent")
    reservation = reserve(runtime.root, "task-running", [1], gpu_policy=context)
    reservation_id = reservation["reservation"]["reservation_id"]
    attach(runtime.root, reservation_id, "attempt-running", 7)

    changed = gpu_policy.set_gpu_policy(runtime, (0,))
    assert changed["entered_draining_gpu_ids"] == [1]
    shown = gpu_policy.show_gpu_policy(runtime)
    assert shown["visible_gpu_ids"] == [0]
    assert shown["reserved_gpu_ids"] == [1]
    assert shown["unreserved_gpu_ids"] == [0]
    assert shown["draining_gpu_ids"] == [1]
    active = read_json(runtime.paths["active"] / f"{reservation_id}.json")["reservation"]
    assert active["attempt_id"] == "attempt-running"
    assert active["fencing_token"] == 7


def test_running_agent_applies_policy_without_pid_change(tmp_path, monkeypatch) -> None:
    from qqtools.plugins.qexp.agent.context import MachineRuntime
    from qqtools.plugins.qexp.agent.lifecycle import get_machine_agent_status, start_machine_agent, stop_machine_agent
    from qqtools.plugins.qexp.agent.setup import initialize_machine
    from qqtools.plugins.qexp.gpu_policy import set_gpu_policy, show_gpu_policy

    monkeypatch.delenv("QEXP_VISIBLE_GPUS", raising=False)
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    process = start_machine_agent(runtime, available_gpus=[0, 1], loop_interval=0.05)
    try:
        original_pid = process.pid
        set_gpu_policy(runtime, (0,))
        deadline = time.monotonic() + 5
        shown = show_gpu_policy(runtime)
        while shown["visible_gpu_ids"] != [0] and time.monotonic() < deadline:
            time.sleep(0.05)
            shown = show_gpu_policy(runtime)

        assert shown["visible_gpu_ids"] == [0]
        assert shown["source"] == "persisted"
        assert get_machine_agent_status(runtime)["pid"] == original_pid
        assert process.poll() is None
    finally:
        stop_machine_agent(runtime)


def test_startup_retains_actionable_missing_gpu_warning(tmp_path, monkeypatch) -> None:
    from qqtools.plugins.qexp import gpu_policy
    from qqtools.plugins.qexp.agent.context import MachineRuntime
    from qqtools.plugins.qexp.agent.lifecycle import get_machine_agent_status, start_machine_agent, stop_machine_agent
    from qqtools.plugins.qexp.agent.setup import initialize_machine
    from qqtools.plugins.qexp.gpu_policy import set_gpu_policy, show_gpu_policy

    # The parent's pre-start discovery can already produce the same warning reason.
    monkeypatch.setattr(
        gpu_policy, "discover_gpu_inventory", lambda: gpu_policy.GpuDiscovery((0, 1, 2, 3), "available", None)
    )
    monkeypatch.delenv("QEXP_VISIBLE_GPUS", raising=False)
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    set_gpu_policy(runtime, (12, 1))
    process = start_machine_agent(runtime, available_gpus=[0, 1], loop_interval=0.05)
    try:
        deadline = time.monotonic() + 5
        status = get_machine_agent_status(runtime)
        while (
            not (status["gpu_policy"]["agent_running"] and status["gpu_policy"]["discovered_gpu_ids"] == [0, 1])
            and time.monotonic() < deadline
        ):
            time.sleep(0.05)
            status = get_machine_agent_status(runtime)

        warning = next(item for item in status["warnings"] if item["reason"] == "configured_gpu_ids_not_discovered")
        assert warning["discovered_gpu_ids"] == [0, 1]
        assert warning["undiscovered_configured_gpu_ids"] == [12]
        assert "qexp gpus 1" in "\n".join(warning["repair_commands"])
        shown = show_gpu_policy(runtime)
        shown_warning = next(
            item for item in shown["warnings"] if item["reason"] == "configured_gpu_ids_not_discovered"
        )
        assert shown_warning == warning
        assert shown["agent_running"] is True
        assert process.poll() is None
    finally:
        stop_machine_agent(runtime)


def test_crashed_agent_observation_is_not_treated_as_running(tmp_path, monkeypatch) -> None:
    from qqtools.plugins.qexp import gpu_policy
    from qqtools.plugins.qexp.agent.context import MachineRuntime
    from qqtools.plugins.qexp.gpu_policy import GpuDiscovery, GpuReservationPolicy, resolve_gpu_policy
    from qqtools.plugins.qexp.runtime.store import atomic_replace

    runtime = MachineRuntime(tmp_path / "machine")
    runtime.ensure_layout()
    dead_pid = 99_999_999
    runtime.paths["pid"].write_text(str(dead_pid), encoding="utf-8")
    atomic_replace(
        runtime.paths["agent"] / "status.json",
        {
            "machine_agent": {
                "instance_id": "dead-instance",
                "pid": dead_pid,
                "pid_start_time_ticks": 1,
                "state": "active",
            }
        },
    )
    discovery = GpuDiscovery((9,), "available", None)
    view = resolve_gpu_policy(
        runtime.root,
        discovery=discovery,
        environment_gpu_ids=(9,),
        environment_status="valid",
    )
    gpu_policy.persist_gpu_policy_observation(
        runtime,
        instance_id="dead-instance",
        pid=dead_pid,
        view=view,
        policy=GpuReservationPolicy(discovery, (9,), "valid"),
    )
    monkeypatch.setattr(gpu_policy, "discover_gpu_inventory", lambda: GpuDiscovery((0,), "available", None))
    monkeypatch.setenv("QEXP_VISIBLE_GPUS", "7")

    shown = gpu_policy.show_gpu_policy(runtime)
    assert shown["agent_running"] is False
    assert shown["source"] == "pending"
    assert shown["visible_gpu_ids"] is None


def test_gpus_readonly_rejects_expected_revision(tmp_path, capsys) -> None:
    import json

    from qqtools.plugins.qexp.agent.context import MachineRuntime
    from qqtools.plugins.qexp.agent.setup import initialize_machine
    from qqtools.plugins.qexp.cli.entrypoint import main

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    capsys.readouterr()

    code = main(["--machine-runtime-root", str(runtime.root), "gpus", "--expected-revision", "1", "--format=json"])
    assert code == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["error"]["code"] == "invalid_argument"


def test_nvml_dispatch_prefer_clean_and_skip_busy_with_why_reason(tmp_path, monkeypatch) -> None:
    from qqtools.plugins.qexp import gpu_policy, init_shared_root, submit
    from qqtools.plugins.qexp.agent import external_vram
    from qqtools.plugins.qexp.agent.config import set_agent_config
    from qqtools.plugins.qexp.agent.context import MachineRuntime
    from qqtools.plugins.qexp.agent.dispatch_loop import dispatch_machine_cycle_locked
    from qqtools.plugins.qexp.agent.project_io.controller import ProjectIOController
    from qqtools.plugins.qexp.agent.project_io.executor import ProjectIOExecutor
    from qqtools.plugins.qexp.agent.setup import initialize_machine, register_projects
    from qqtools.plugins.qexp.cli.output import CliOutput, OutputKind, render
    from qqtools.plugins.qexp.commands.summary import build_task_why
    from qqtools.plugins.qexp.gpu_policy import GpuDiscovery, set_gpu_policy
    from qqtools.plugins.qexp.runtime.resources.reservations import reservation_snapshot
    from qqtools.plugins.qexp.runtime.tasks import load_task

    monkeypatch.setattr(gpu_policy, "discover_gpu_inventory", lambda: GpuDiscovery((0, 1), "available", None))
    rt_root = tmp_path / "rt"
    runtime = MachineRuntime(rt_root)
    initialize_machine(runtime, "g1")
    cfg = init_shared_root(tmp_path / "proj" / ".qexp", "g1", runtime_root=rt_root)
    register_projects(runtime, [cfg.project_root])
    set_agent_config(runtime, external_vram_threshold_mib=1024, external_vram_policy="prefer-clean")

    # GPU 0 has 4096 MiB external VRAM, GPU 1 has 100 MiB (clean under 1024 MiB threshold).
    monkeypatch.setattr(
        external_vram,
        "probe_nvml_external_vram",
        lambda gpu_ids: ("available", {gid: (4096 if gid == 0 else 100) for gid in gpu_ids}, None),
    )

    set_gpu_policy(runtime, [0, 1])
    t1 = submit(cfg, ["sleep", "5"], name="job-prefer-clean", requested_gpus=1)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    runtime.project_io_executor = executor
    runtime.project_io_controller = ProjectIOController(runtime, executor)
    _, bindings = runtime.load_registry()
    runtime.authority_ready_generations = {b.project_id: b.registration_generation for b in bindings}
    try:
        deadline = time.monotonic() + 10.0
        active_gpus: list[int] = []
        while time.monotonic() < deadline:
            dispatch_machine_cycle_locked(
                runtime, available_gpus=[0, 1], executor=executor, supervise=False, publish_snapshots=False
            )
            snap = reservation_snapshot(runtime.root)
            active_gpus = [gpu_id for rec in (*snap.active, *snap.provisional) for gpu_id in rec.get("gpu_ids", [])]
            if active_gpus:
                break
            time.sleep(0.02)
        # Prefer-clean must pick clean GPU 1 before busy GPU 0.
        assert active_gpus == [1]
        assert [rec.get("task_id") for rec in (*snap.active, *snap.provisional)] == [t1.task_id]

        # Now flip policy to skip-busy when only GPU 0 is free and externally busy (4096 MiB >= 1024 MiB).
        set_agent_config(runtime, external_vram_threshold_mib=1024, external_vram_policy="skip-busy")
        t2 = submit(cfg, ["sleep", "5"], name="job-skip-busy", requested_gpus=1)
        deadline = time.monotonic() + 10.0
        why = build_task_why(cfg, runtime, t2.task_id)
        holds = why.get("external_vram_holds") or []
        while not holds and time.monotonic() < deadline:
            dispatch_machine_cycle_locked(
                runtime, available_gpus=[0, 1], executor=executor, supervise=False, publish_snapshots=False
            )
            time.sleep(0.02)
            why = build_task_why(cfg, runtime, t2.task_id)
            holds = why.get("external_vram_holds") or []
        assert load_task(cfg, t2.task_id).state["projection"] == "queued"

        assert holds and holds[0]["machine_name"] == "g1"
        assert holds[0]["policy"] == "skip-busy"
        assert 0 in holds[0]["blocked_gpu_ids"]
        rendered_why = render(CliOutput(OutputKind.TASK_WHY, why), "human")
        assert "VRAM Hold: machine g1 policy skip-busy" in rendered_why
        assert "4096 MiB" in rendered_why
    finally:
        executor.shutdown()
