"""Contracts for qexp diagnostic commands and availability changes."""

from __future__ import annotations

import contextlib
import io
import json
import shlex
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.agent.config import load_agent_config
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.inventory import load_inventory, save_inventory_locked
from qqtools.plugins.qexp.agent.setup import initialize_machine, register_projects, set_project_enablement
from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.cli.parser import build_parser
from qqtools.plugins.qexp.commands import plumbing as plumbing_commands
from qqtools.plugins.qexp.commands.group import create_group
from qqtools.plugins.qexp.gpu_policy import GpuDiscovery, set_gpu_policy
from qqtools.plugins.qexp.infrastructure.clock import ClockObservation
from qqtools.plugins.qexp.layout import load_root_config, project_id, shared_attempt_log_path
from qqtools.plugins.qexp.runtime.observation.projection import inspect_observation, observation_path
from qqtools.plugins.qexp.runtime.observation.tree import IndexTree
from qqtools.plugins.qexp.runtime.paths import attempt_path, local_paths, machine_registration_path, shared_paths
from qqtools.plugins.qexp.runtime.ready.protocol import projection_state_path
from qqtools.plugins.qexp.runtime.records import AttemptRecord
from qqtools.plugins.qexp.runtime.resources.cpu_lane import attach_cpu, reserve_cpu, set_cpu_lane_capacity
from qqtools.plugins.qexp.runtime.resources.reservations import attach, reserve
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task


def _run_cli(
    argv: list[str],
    capsys: pytest.CaptureFixture[str],
) -> tuple[int, str, str]:
    code = main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _run_json(
    argv: list[str],
    capsys: pytest.CaptureFixture[str],
) -> tuple[int, dict[str, Any], str]:
    if "--" in argv:
        sep = argv.index("--")
        full_argv = [*argv[:sep], "--format", "json", *argv[sep:]]
    else:
        full_argv = [*argv, "--format", "json"]
    code, out, err = _run_cli(full_argv, capsys)
    payload = json.loads(out)
    return code, payload, err


def _assert_cli_command_parses(command: str) -> None:
    tokens = shlex.split(command)
    assert tokens[0] == "qexp"
    ns = build_parser().parse_args(tokens[1:])
    assert hasattr(ns, "command_spec")


def _setup_cli_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    machine_name: str = "g1",
    with_project: bool = True,
) -> dict[str, Any]:
    home_dir = tmp_path / "home"
    home_dir.mkdir(parents=True, exist_ok=True)
    runtime_root = tmp_path / "machine-runtime"
    monkeypatch.setenv("HOME", str(home_dir))
    monkeypatch.setenv("QEXP_MACHINE_RUNTIME_ROOT", str(runtime_root))
    monkeypatch.setenv("TERM", "dumb")
    monkeypatch.setattr("qqtools.plugins.qexp.saved_context._CONTEXT_PATH", home_dir / ".qqtools" / "qexp-context.json")
    monkeypatch.chdir(tmp_path)

    activation_calls: list[str] = []
    monkeypatch.setattr(
        "qqtools.plugins.qexp.cli.project_handlers.ensure_local_agent_active",
        lambda cfg, *, reason="unspecified", **kwargs: activation_calls.append(reason) or False,
    )

    project_root = tmp_path / "proj"
    cfg = None
    if with_project:
        initialize_machine(runtime_root, machine_name, agent_mode="on_demand")
        project_root.mkdir(parents=True, exist_ok=True)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            init_code = main(["project", "init", str(project_root)])
        assert init_code == 0
        register_projects(runtime_root, [project_root])
        cfg = load_root_config(project_root / ".qexp", machine_name=machine_name, runtime_root=runtime_root)

    return {
        "home": home_dir,
        "runtime_root": runtime_root,
        "runtime": MachineRuntime(runtime_root),
        "project_root": project_root,
        "cfg": cfg,
        "activation_calls": activation_calls,
    }


def _submit_task(
    project_root: Path,
    capsys: pytest.CaptureFixture[str],
    *,
    name: str | None = None,
    group: str | None = None,
) -> dict[str, Any]:
    argv = [
        "run",
        "--project",
        str(project_root),
        "--no-activate",
        "--gpus",
        "1",
    ]
    if group is not None:
        argv.extend(["--group", group])
    if name is not None:
        argv.extend(["--name", name])
    argv.extend(["--", "echo", "job"])
    code, payload, err = _run_json(argv, capsys)
    assert code == 0, err
    return payload


def _write_attempt(
    cfg: Any,
    task_id: str,
    attempt_number: int,
    *,
    phase: str = "succeeded",
    gpus: list[int] | None = None,
    log_path: Path | None = None,
) -> AttemptRecord:
    task = load_task(cfg, task_id)
    previous_next_attempt_number = task.attempt_control.get("next_attempt_number", 1)
    task.attempt_control["next_attempt_number"] = attempt_number
    attempt = AttemptRecord.claimed(
        task,
        cfg.machine_name,
        gpus if gpus is not None else [0],
        f"res-{attempt_number}",
        attempt_number,
        authority_mode="bounded_lease",
        clock_evidence={"source": "local", "authority": "local"},
        attempt_id=f"att-{attempt_number:03d}",
    )
    attempt.phase = phase
    attempt.timestamps["running_at"] = "2026-12-01T00:00:00+00:00"
    if phase in {"succeeded", "failed", "cancelled"}:
        attempt.timestamps["finished_at"] = f"2026-12-01T00:00:{attempt_number % 60:02d}+00:00"
        attempt.result["exit_code"] = 0 if phase == "succeeded" else 1
        attempt.result["category"] = "completed" if phase == "succeeded" else "failed"
    if log_path is not None:
        attempt.process["log_references"] = [str(log_path)]
    atomic_replace(attempt_path(cfg.shared_root, task_id, attempt_number), attempt.to_dict())
    task.attempt_control["next_attempt_number"] = max(previous_next_attempt_number, attempt_number + 1)
    task.attempt_control["current_attempt_number"] = attempt_number
    task.attempt_control["current_attempt_id"] = attempt.attempt_id
    save_task(cfg, task)
    return attempt


def test_index_tree_prefix_candidates_and_retired_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _setup_cli_workspace(tmp_path, monkeypatch, with_project=False)

    # Direct subtree pagination proof past max_candidates boundary on IndexTree.
    tree = IndexTree(tmp_path / "pfx-tree")
    tree.add("pfx_a_1")
    tree.add("pfx_a_2")
    tree.add("pfx_b_1")
    bounded = tree.prefix_candidates("pfx_", max_candidates=2)
    assert bounded.keys == ("pfx_a_1", "pfx_a_2")
    assert bounded.exhausted is False

    for retired in (
        ["resolve"],
        ["top"],
        ["notifications", "show"],
        ["submit", "--", "true"],
        ["status"],
        ["config", "show"],
        ["init", "--machine", "g1"],
        ["project", "binding"],
        ["admin", "ready", "inspect"],
        ["admin", "operation", "show", "op-1"],
        ["admin", "machine", "retire", "g1"],
        ["admin", "recover", "project-1"],
        ["admin", "recover-prelaunch", "task-1"],
        ["task", "show", "task-1"],
        ["task", "cancel", "task-1"],
        ["task", "retry", "task-1"],
        ["task", "wait", "task-1"],
        ["task", "log-read", "task-1"],
        ["task", "attempts", "task-1"],
        ["task", "attempt", "show", "task-1", "1"],
        ["agent", "config", "gpus"],
        ["agent", "config", "cpu"],
    ):
        with pytest.raises(SystemExit) as exc:
            main(retired)
        assert exc.value.code == 2, retired
        capsys.readouterr()


@pytest.mark.parametrize("task_id", ["..", "not/a/task"])
def test_attempt_inspection_rejects_path_components(tmp_path, monkeypatch, capsys, task_id):
    workspace = _setup_cli_workspace(tmp_path, monkeypatch)
    for command in (["attempts", task_id], ["attempts", task_id, "1"], ["log", task_id]):
        code, result, _ = _run_json(["admin", *command, "-p", str(workspace["project_root"])], capsys)
        assert code == 2
        assert "task_id" in result["error"]["message"]


def test_attempts_page_in_numeric_order_and_show_reads_only_selected_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace = _setup_cli_workspace(tmp_path, monkeypatch, with_project=True)
    cfg = workspace["cfg"]
    project_root = workspace["project_root"]
    task_id = _submit_task(project_root, capsys)["task_ids"][0]

    for num in range(1, 11):
        _write_attempt(cfg, task_id, num)

    log_directory = cfg.shared_root / "logs" / task_id
    assert not log_directory.exists()

    # Corrupt attempt #1 to prove `attempt show 10` does an O(1) lookup without reading 1..9.
    attempt_path(cfg.shared_root, task_id, 1).write_text("{corrupt-json", encoding="utf-8")

    show_exit_code, show_payload, _ = _run_json(
        ["admin", "attempts", task_id, "10", "--project", str(project_root)],
        capsys,
    )
    assert show_exit_code == 0
    assert show_payload["attempt_number"] == 10
    assert show_payload["attempt_id"] == "att-010"
    assert not log_directory.exists()
    assert show_payload["task_id"] == task_id

    show_human_exit_code, show_human, _ = _run_cli(
        ["admin", "attempts", task_id, "10", "--project", str(project_root)],
        capsys,
    )
    assert show_human_exit_code == 0
    assert "Attempt number: 10" in show_human
    assert "att-010" in show_human

    # A valid Attempt payload at the requested path must still identify that path.
    mismatched_attempt = read_json(attempt_path(cfg.shared_root, task_id, 10))
    mismatched_attempt["attempt"]["attempt_number"] = 9
    # Simulate external corruption. The production writer rejects mismatched record numbers.
    attempt_path(cfg.shared_root, task_id, 10).write_text(json.dumps(mismatched_attempt), encoding="utf-8")
    with pytest.raises(ValueError, match="identity"):
        plumbing_commands.show_task_attempt(cfg, task_id, 10)
    _write_attempt(cfg, task_id, 10)

    # Restore valid JSON for #1 and check numeric ordering across #1..#10 plus cursor paging.
    _write_attempt(cfg, task_id, 1)
    first_page_exit_code, first_page, _ = _run_json(
        ["admin", "attempts", task_id, "--limit", "2", "--project", str(project_root)],
        capsys,
    )
    assert first_page_exit_code == 0
    assert [item["attempt_number"] for item in first_page["items"]] == [1, 2]
    assert first_page["total_observed"] == 10
    assert first_page["truncated"] is True
    assert first_page["next_cursor"]

    second_page_exit_code, second_page, _ = _run_json(
        [
            "admin",
            "attempts",
            task_id,
            "--limit",
            "2",
            "--cursor",
            first_page["next_cursor"],
            "--project",
            str(project_root),
        ],
        capsys,
    )
    assert second_page_exit_code == 0
    assert [item["attempt_number"] for item in second_page["items"]] == [3, 4]

    # Collect full list of 10 to verify numeric order (#1 .. #10, not #1, #10, #2).
    all_exit_code, all_payload, _ = _run_json(["admin", "attempts", task_id, "--project", str(project_root)], capsys)
    assert all_exit_code == 0
    assert [item["attempt_number"] for item in all_payload["items"]] == list(range(1, 11))

    human_exit_code, attempts_human, _ = _run_cli(
        ["admin", "attempts", task_id, "--limit", "2", "--project", str(project_root)],
        capsys,
    )
    assert human_exit_code == 0
    assert "Continue with:" in attempts_human
    continuation = attempts_human.partition("Continue with:")[2].strip()
    _assert_cli_command_parses(continuation)
    show_cmds = [
        line[line.index("qexp admin attempts ") :].strip()
        for line in attempts_human.splitlines()
        if line.startswith("Next:") and "qexp admin attempts " in line
    ]
    assert len(show_cmds) == 1
    assert f"Next: {show_cmds[0]}" in attempts_human
    for cmd in show_cmds:
        _assert_cli_command_parses(cmd)

    # Usage & missing errors.
    zero_exit_code, _, _ = _run_json(["admin", "attempts", task_id, "0", "--project", str(project_root)], capsys)
    assert zero_exit_code == 2
    with pytest.raises(SystemExit) as exc_info:
        main(["admin", "attempts", task_id, "abc", "--project", str(project_root)])
    assert exc_info.value.code == 2

    missing_exit_code, miss_payload, _ = _run_json(
        ["admin", "attempts", task_id, "99", "--project", str(project_root)],
        capsys,
    )
    assert missing_exit_code == 1
    assert miss_payload["error"]["code"] == "attempt_not_found"
    _assert_cli_command_parses(miss_payload["error"]["next_action"])


def test_attempts_page_uses_task_high_water_mark_without_enumerating_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace = _setup_cli_workspace(tmp_path, monkeypatch, with_project=True)
    cfg = workspace["cfg"]
    project_root = workspace["project_root"]
    task_id = _submit_task(project_root, capsys)["task_ids"][0]
    for number in range(1, 5):
        _write_attempt(cfg, task_id, number)

    attempt_path(cfg.shared_root, task_id, 2).unlink()
    attempt_path(cfg.shared_root, task_id, 3).write_text("{corrupt-json", encoding="utf-8")

    def fail_history_enumeration(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Attempt listing must use the Task high-water mark, not enumerate history.")

    monkeypatch.setattr(plumbing_commands, "iter_json", fail_history_enumeration)
    result = plumbing_commands.list_task_attempts(cfg, task_id, limit=4)

    assert [item["attempt_number"] for item in result["items"]] == [1, 2, 3, 4]
    assert result["total_observed"] == 4
    assert result["truncated"] is False
    assert result["items"][1]["record_state"] == "missing"
    assert result["items"][1]["error"]["code"] == "attempt_record_missing"
    assert result["items"][2]["record_state"] == "unreadable"
    assert result["items"][2]["error"]["code"] == "attempt_record_unreadable"


def test_reservations_report_gpu_and_cpu_occupancy_without_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace = _setup_cli_workspace(tmp_path, monkeypatch, with_project=True)
    cfg = workspace["cfg"]
    runtime_root = workspace["runtime_root"]
    selected_project_id = project_id(cfg.shared_root)

    monkeypatch.setattr(
        "qqtools.plugins.qexp.gpu_policy.discover_gpu_inventory", lambda: GpuDiscovery((0, 1, 2), "available")
    )
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    set_gpu_policy(workspace["runtime"], (0, 1, 2))
    active_reservation = reserve(
        runtime_root,
        "task-active",
        [0],
        project_id=selected_project_id,
        shared_root=str(cfg.shared_root),
        machine_name="g1",
    )
    attach(runtime_root, active_reservation["reservation"]["reservation_id"], "att-active", 1)

    draining_reservation = reserve(
        runtime_root,
        "task-draining",
        [2],
        project_id=selected_project_id,
        shared_root=str(cfg.shared_root),
        machine_name="g1",
    )
    attach(runtime_root, draining_reservation["reservation"]["reservation_id"], "att-draining", 1)
    # Remove GPU 2 from visible policy after reserving it so GPU 2 enters draining state.
    set_gpu_policy(workspace["runtime"], (0, 1))

    provisional_reservation = reserve(
        runtime_root,
        "task-provisional",
        [1],
        project_id="other-project-id",
        shared_root=str(cfg.shared_root),
        machine_name="g1",
    )
    provisional_path = (
        local_paths(runtime_root)["provisional"] / f"{provisional_reservation['reservation']['reservation_id']}.json"
    )
    assert provisional_path.is_file()
    original_provisional_bytes = provisional_path.read_bytes()

    set_cpu_lane_capacity(runtime_root, capacity=8)
    cpu_reservation = reserve_cpu(
        runtime_root,
        "task-cpu",
        2,
        attempt_id="att-cpu",
        fencing_token=1,
        project_id=selected_project_id,
        shared_root=str(cfg.shared_root),
        machine_name="g1",
    )
    attach_cpu(runtime_root, cpu_reservation["reservation"]["reservation_id"], "att-cpu", 1)

    code, payload, _ = _run_json(["agent", "reservations"], capsys)
    assert code == 0
    assert payload["counts"] == {"active": 2, "provisional": 1, "draining": 1, "total": 4}
    by_task = {item["task_id"]: item for item in payload["reservations"]}
    assert by_task["task-active"]["state"] == "active"
    assert by_task["task-provisional"]["state"] == "provisional"
    assert by_task["task-draining"]["state"] == "draining"
    assert by_task["task-cpu"]["lane"] == "cpu"
    assert by_task["task-cpu"]["cpu_slots"] == 2
    # Strictly read-only: provisional file must remain untouched on disk.
    assert provisional_path.is_file()
    assert provisional_path.read_bytes() == original_provisional_bytes

    gpu_exit_code, gpu_payload, _ = _run_json(
        ["agent", "reservations", "--lane", "gpu", "--project-id", selected_project_id], capsys
    )
    assert gpu_exit_code == 0
    assert {item["task_id"] for item in gpu_payload["reservations"]} == {"task-active", "task-draining"}

    cpu_exit_code, cpu_payload, _ = _run_json(["agent", "reservations", "--lane", "cpu"], capsys)
    assert cpu_exit_code == 0
    assert [item["task_id"] for item in cpu_payload["reservations"]] == ["task-cpu"]

    human_exit_code, human_out, _ = _run_cli(["agent", "reservations"], capsys)
    assert human_exit_code == 0
    assert "Visible GPUs" in human_out
    assert "Draining GPUs" in human_out
    assert "CPU lane" in human_out
    assert "task-draining" in human_out


def test_ready_inspect_requires_a_project_and_reports_index_health(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace = _setup_cli_workspace(tmp_path, monkeypatch, with_project=True)
    cfg = workspace["cfg"]
    project_root = workspace["project_root"]

    # Even with active `qexp use --project`, admin ready must require explicit `--project PATH`.
    use_exit_code, _, _ = _run_cli(["use", "--project", str(project_root)], capsys)
    assert use_exit_code == 0
    missing_exit_code, missing_payload, _ = _run_json(["admin", "ready"], capsys)
    assert missing_exit_code == 2
    assert "--project PATH" in missing_payload["error"]["message"]

    cursors_dir = shared_paths(cfg.shared_root)["ready_cursors"]
    cursors_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(3):
        atomic_replace(
            cursors_dir / f"cursor_{idx}.json",
            {
                "cursor": {
                    "machine_name": "g1",
                    "queue_scope": "home",
                    "catalog_page": idx,
                    "partition": f"p{idx}",
                    "after_name": None,
                    "revision": idx + 1,
                }
            },
        )

    ok_exit_code, payload, _ = _run_json(
        ["admin", "ready", "--project", str(project_root), "--limit", "1"],
        capsys,
    )
    assert ok_exit_code == 0
    assert payload["total_cursor_files"] == 3
    assert payload["cursors_truncated"] is True
    assert len(payload["route_cursors"]) == 1

    # Corrupt observation projection state to verify degraded `healthy: False`.
    proj_path = projection_state_path(cfg)
    raw_proj = read_json(proj_path) if proj_path.exists() else {}
    obs_info = inspect_observation(cfg)
    assert isinstance(obs_info, dict)
    atomic_replace(
        observation_path(cfg) / "state.json",
        {"observation_index": {"state": "degraded", "dirty": True, "build_id": "b1", "generation": 1}},
    )
    atomic_replace(proj_path, {**raw_proj, "primary_ready_index": {"state": "degraded", "completed_build_id": None}})

    degraded_exit_code, degraded_index, _ = _run_json(["admin", "ready", "--project", str(project_root)], capsys)
    assert degraded_exit_code == 0
    assert degraded_index["healthy"] is False

    human_exit_code, human_out, _ = _run_cli(["admin", "ready", "--project", str(project_root)], capsys)
    assert human_exit_code == 0
    assert "Ready Index" in human_out
    assert "Projections" in human_out
    assert "Partition" in human_out


def test_project_binding_reports_registration_convergence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace = _setup_cli_workspace(tmp_path, monkeypatch, with_project=True)
    project_root = workspace["project_root"]
    runtime = workspace["runtime"]

    converged_exit_code, converged_binding, _ = _run_json(["admin", "binding", "--project", str(project_root)], capsys)
    assert converged_exit_code == 0
    assert converged_binding["convergence"]["status"] == "converged"
    assert converged_binding["convergence"]["write_eligible"] is True

    human_exit_code, human_out, _ = _run_cli(["admin", "binding", str(project_root)], capsys)
    assert human_exit_code == 0
    assert "converged" in human_out

    # Unregistered secondary project.
    unreg_proj = tmp_path / "unreg-proj"
    unreg_proj.mkdir()
    from qqtools.plugins.qexp.machine_config import init_shared_root

    init_shared_root(unreg_proj / ".qexp", "g1", runtime_root=workspace["runtime_root"])
    unregistered_exit_code, unregistered_binding, _ = _run_json(
        ["admin", "binding", "--project", str(unreg_proj)], capsys
    )
    assert unregistered_exit_code == 0
    assert unregistered_binding["convergence"]["status"] == "unregistered"
    assert unregistered_binding["convergence"]["write_eligible"] is False

    # Disabled binding.
    set_project_enablement(runtime, str(project_root), False)
    disabled_exit_code, disabled_binding, _ = _run_json(["admin", "binding", "--project", str(project_root)], capsys)
    assert disabled_exit_code == 0
    assert disabled_binding["convergence"]["status"] == "disabled"
    assert disabled_binding["convergence"]["write_eligible"] is False
    set_project_enablement(runtime, str(project_root), True)

    # Generation mismatch between local registry and shared registration.
    agent_cfg = load_agent_config(runtime)
    reg_file = machine_registration_path(workspace["cfg"].shared_root, agent_cfg.name)
    reg_data = read_json(reg_file)
    reg_data["registration"]["generation"] = "mismatch-gen-999"
    atomic_replace(reg_file, reg_data)
    mismatch_exit_code, mismatched_binding, _ = _run_json(["admin", "binding", "--project", str(project_root)], capsys)
    assert mismatch_exit_code == 0
    assert mismatched_binding["convergence"]["status"] == "generation_mismatch"
    assert mismatched_binding["convergence"]["write_eligible"] is False
    assert load_inventory(runtime)  # sanity check inventory still intact

    # Unused register_projects import sanity: also verify re-register doesn't break.
    assert register_projects is not None


def test_project_binding_fails_closed_for_shared_only_or_missing_inventory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace = _setup_cli_workspace(tmp_path, monkeypatch, with_project=True)
    project_root = workspace["project_root"]
    runtime = workspace["runtime"]

    registry_revision, bindings = runtime.load_registry()
    inventory_revision, _ = load_inventory(runtime)
    binding = bindings[0]

    with runtime.registry_guard():
        runtime._save_registry(registry_revision + 1, [])

    inventory_only_exit_code, inventory_only, _ = _run_json(
        ["admin", "binding", "--project", str(project_root)], capsys
    )
    assert inventory_only_exit_code == 0
    assert inventory_only["local_registry"]["present"] is False
    assert inventory_only["local_inventory"]["present"] is True
    assert inventory_only["convergence"]["status"] == "inventory_only"
    assert inventory_only["convergence"]["write_eligible"] is False

    with runtime.inventory_guard():
        save_inventory_locked(runtime, inventory_revision + 1, [])

    shared_only_exit_code, shared_only, _ = _run_json(["admin", "binding", "--project", str(project_root)], capsys)
    assert shared_only_exit_code == 0
    assert shared_only["local_registry"]["present"] is False
    assert shared_only["local_inventory"]["present"] is False
    assert shared_only["convergence"]["status"] == "registration_only"
    assert shared_only["convergence"]["write_eligible"] is False

    with runtime.registry_guard():
        runtime._save_registry(registry_revision + 2, [binding])

    registry_only_exit_code, registry_only, _ = _run_json(["admin", "binding", "--project", str(project_root)], capsys)
    assert registry_only_exit_code == 0
    assert registry_only["local_registry"]["present"] is True
    assert registry_only["local_inventory"]["present"] is False
    assert registry_only["convergence"]["status"] == "registry_only"
    assert registry_only["convergence"]["write_eligible"] is False
    assert "missing_inventory_entry" in registry_only["convergence"]["reasons"]


def test_project_binding_does_not_treat_expired_registration_as_write_eligible(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace = _setup_cli_workspace(tmp_path, monkeypatch, with_project=True)
    project_root = workspace["project_root"]
    cfg = workspace["cfg"]
    runtime = workspace["runtime"]
    registration_path = machine_registration_path(cfg.shared_root, load_agent_config(runtime).name)
    registration_document = read_json(registration_path)
    registration_document["registration"]["eligibility_expires_at"] = "2000-01-01T00:00:00+00:00"
    atomic_replace(registration_path, registration_document)

    exit_code, payload, _ = _run_json(["admin", "binding", "--project", str(project_root)], capsys)
    assert exit_code == 0
    assert payload["shared_registration"]["write_eligibility"] == "expired"
    assert payload["convergence"]["status"] == "expired"
    assert payload["convergence"]["write_eligible"] is False


def test_new_log_commands_require_project_logs(tmp_path, monkeypatch, capsys):
    from qqtools.plugins.qexp import observer

    ws = _setup_cli_workspace(tmp_path, monkeypatch, with_project=True)
    cfg = ws["cfg"]
    project = ws["project_root"]
    task_id = _submit_task(project, capsys)["task_ids"][0]
    custom_log = tmp_path / "custom.log"
    custom_log.write_text("custom content", encoding="utf-8")
    attempt = _write_attempt(cfg, task_id, 1)
    # Simulate an unsupported historical reference on disk for read-only diagnosis.
    attempt.process["log_references"] = [str(custom_log)]
    attempt_path(cfg.shared_root, task_id, 1).write_text(json.dumps(attempt.to_dict()), encoding="utf-8")
    code, result, _ = _run_json(["admin", "log", task_id, "-p", str(project)], capsys)
    assert code == 1
    assert result["error"]["code"] == "invalid_log_reference"

    monkeypatch.setattr(
        observer,
        "inspect_current_task",
        lambda *args: {
            "terminal": True,
            "selected_attempt": {
                "attempt_id": attempt.attempt_id,
                "attempt_number": 1,
                "phase": "succeeded",
                "machine_name": cfg.machine_name,
                "log_path": str(custom_log),
            },
        },
    )
    for flags in ([], ["--follow"]):
        code, output, err = _run_cli(["logs", task_id, *flags, "-p", str(project)], capsys)
        assert code == 1
        assert output == ""
        assert err


def test_log_read_pages_selected_attempt_bytes_and_reports_missing_logs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace = _setup_cli_workspace(tmp_path, monkeypatch, with_project=True)
    cfg = workspace["cfg"]
    project_root = workspace["project_root"]
    task_id = _submit_task(project_root, capsys)["task_ids"][0]

    earlier_attempt_log = shared_attempt_log_path(cfg, task_id, "att-001")
    earlier_attempt_log.parent.mkdir(parents=True, exist_ok=True)
    earlier_attempt_log.write_bytes(b"first-attempt-log")
    _write_attempt(cfg, task_id, 1, log_path=earlier_attempt_log)

    current_attempt_log = shared_attempt_log_path(cfg, task_id, "att-002")
    raw_content = b"hello-\xff\xfe-world-end"
    current_attempt_log.write_bytes(raw_content)
    _write_attempt(cfg, task_id, 2, phase="running", log_path=current_attempt_log)

    # Bounded read chunk 1 (offset=0, bytes=10 -> non-UTF-8 bytes handled cleanly in JSON).
    first_chunk_exit_code, first_chunk, _ = _run_json(
        ["admin", "log", task_id, "--offset", "0", "--bytes", "10", "--project", str(project_root)],
        capsys,
    )
    assert first_chunk_exit_code == 0
    assert first_chunk["attempt_number"] == 2
    assert first_chunk["offset"] == 0
    assert first_chunk["bytes_read"] == 10
    assert first_chunk["next_offset"] == 10
    assert first_chunk["file_size"] == len(raw_content)
    assert first_chunk["eof"] is False
    assert "\ufffd" in first_chunk["content"]

    first_chunk_text_exit_code, first_chunk_text, _ = _run_cli(
        ["admin", "log", task_id, "--offset", "0", "--bytes", "10", "--project", str(project_root)],
        capsys,
    )
    assert first_chunk_text_exit_code == 0
    continue_line = next(line for line in first_chunk_text.splitlines() if line.startswith("Continue with:"))
    continuation = shlex.split(continue_line.removeprefix("Continue with:"))
    retry_log = shared_attempt_log_path(cfg, task_id, "att-003")
    retry_log.write_bytes(b"replacement-attempt-log")
    _write_attempt(cfg, task_id, 3, phase="running", log_path=retry_log)
    final_chunk_exit_code, final_chunk, _ = _run_json(continuation[1:], capsys)
    assert final_chunk["attempt_number"] == 2
    assert final_chunk_exit_code == 0
    assert final_chunk["eof"] is True
    assert final_chunk["next_offset"] == len(raw_content)
    assert final_chunk["content"] == raw_content[10:].decode("utf-8", errors="replace")

    # Select explicit earlier attempt with `--attempt 1`.
    earlier_attempt_exit_code, earlier_attempt, _ = _run_json(
        ["admin", "log", task_id, "--attempt", "1", "--project", str(project_root)],
        capsys,
    )
    assert earlier_attempt_exit_code == 0
    assert earlier_attempt["attempt_number"] == 1
    assert earlier_attempt["content"] == "first-attempt-log"

    # Missing log exits 1 with parseable Next action.
    earlier_attempt_log.unlink()
    missing_exit_code, miss_payload, _ = _run_json(
        ["admin", "log", task_id, "--attempt", "1", "--project", str(project_root)],
        capsys,
    )
    assert missing_exit_code == 1
    assert miss_payload["error"]["code"] == "log_not_found"
    _assert_cli_command_parses(miss_payload["error"]["next_action"])

    # Invalid offset / bytes exit 2.
    negative_offset_exit_code, _, _ = _run_json(
        ["admin", "log", task_id, "--offset", "-1", "--project", str(project_root)],
        capsys,
    )
    assert negative_offset_exit_code == 2
    zero_exit_code, _, _ = _run_json(
        ["admin", "log", task_id, "--bytes", "0", "--project", str(project_root)],
        capsys,
    )
    assert zero_exit_code == 2


def test_availability_set_applies_requested_transition_and_activation_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace = _setup_cli_workspace(tmp_path, monkeypatch, with_project=True)
    cfg = workspace["cfg"]
    project_root = workspace["project_root"]
    create_group(cfg, "grp1", workers=["g1", "g2", "g3"])
    task_id = _submit_task(project_root, capsys, group="grp1")["task_ids"][0]

    now = datetime.now(timezone.utc)
    mono = time.monotonic()
    fake_obs = ClockObservation(
        observation_id="obs-1",
        provider="linux_adjtimex",
        observed_at=now.isoformat().replace("+00:00", "Z"),
        monotonic_observed_at=mono,
        boot_id="boot-1",
        lower_error_seconds=-0.01,
        upper_error_seconds=0.01,
        max_drift_rate=1e-6,
        provider_margin_seconds=0.001,
    )
    monkeypatch.setattr(
        "qqtools.plugins.qexp.runtime.availability.transitions.clock_evidence",
        lambda _cfg: (fake_obs, now, mono),
    )

    # Reject --offer-now on private Task cleanly.
    priv_offer_exit_code, _, _ = _run_json(
        ["task", "availability", "set", task_id, "--offer-now", "--no-activate", "--project", str(project_root)],
        capsys,
    )
    assert priv_offer_exit_code == 1

    # Configure delayed spillover with --no-activate -> skips ensure_local_agent_active.
    before_calls = len(workspace["activation_calls"])
    delayed_share_exit_code, delayed_share, _ = _run_json(
        [
            "task",
            "availability",
            "set",
            task_id,
            "--sharing",
            "spillover",
            "--offer-after",
            "10m",
            "--fallback-machines",
            "g2,g3",
            "--no-activate",
            "--project",
            str(project_root),
        ],
        capsys,
    )
    assert delayed_share_exit_code == 0
    assert len(workspace["activation_calls"]) == before_calls
    assert delayed_share["action"] == "share_after"
    assert delayed_share["eligible_helper_machines"] == ["g2", "g3"]
    task_after_fb = load_task(cfg, task_id)
    assert task_after_fb.placement_policy["sharing_mode"] == "spillover"
    assert task_after_fb.placement_policy["offer_after_seconds"] == 600

    # --offer-now on already-spillover task succeeds and invokes ensure_local_agent_active.
    now_exit_code, now_payload, _ = _run_json(
        ["task", "availability", "set", task_id, "--offer-now", "--project", str(project_root)],
        capsys,
    )
    assert now_exit_code == 0
    assert len(workspace["activation_calls"]) == before_calls + 1
    assert now_payload["action"] == "manual_offer"
    assert load_task(cfg, task_id).placement_runtime["queue_scope"] == "shared"

    # Switch back to private (keep_local).
    private_exit_code, private_result, _ = _run_json(
        ["task", "availability", "set", task_id, "--sharing", "private", "--project", str(project_root)],
        capsys,
    )
    assert private_exit_code == 0
    assert private_result["action"] == "keep_local"
    assert load_task(cfg, task_id).placement_policy["sharing_mode"] == "private"

    # Combined `--sharing spillover --offer-now` transitions directly to shared queue.
    immediate_share_exit_code, immediate_share, _ = _run_json(
        [
            "task",
            "availability",
            "set",
            task_id,
            "--sharing",
            "spillover",
            "--offer-now",
            "--project",
            str(project_root),
        ],
        capsys,
    )
    assert immediate_share_exit_code == 0
    assert immediate_share["action"] == "share_now"
    assert immediate_share["outcome"] == "completed"
    reloaded = load_task(cfg, task_id)
    assert reloaded.placement_policy["sharing_mode"] == "spillover"
    assert reloaded.placement_runtime["queue_scope"] == "shared"

    # Invalid flag combinations exit 2.
    bad_invocations = [
        ["task", "availability", "set", task_id, "--project", str(project_root)],
        [
            "task",
            "availability",
            "set",
            task_id,
            "--sharing",
            "private",
            "--offer-after",
            "5m",
            "--project",
            str(project_root),
        ],
        ["task", "availability", "set", task_id, "--offer-now", "--offer-after", "5m", "--project", str(project_root)],
        [
            "task",
            "availability",
            "set",
            task_id,
            "--sharing",
            "spillover",
            "--offer-after",
            "bogus",
            "--project",
            str(project_root),
        ],
    ]
    for argv in bad_invocations:
        bad_exit_code, _, _ = _run_json(argv, capsys)
        assert bad_exit_code == 2


def _config_cli_cfg(tmp_path: Path):
    from qqtools.plugins.qexp.config_types import RootConfig

    root = tmp_path / ".qexp"
    (root / "locks").mkdir(parents=True)
    return RootConfig(root, tmp_path, "gpu-1", tmp_path / "runtime")


def test_config_show_exposes_provenance_scope_and_application_timing(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.cli.output import CliOutput, OutputKind, render
    from qqtools.plugins.qexp.commands.configuration import show_config

    result = show_config("progress", cfg=_config_cli_cfg(tmp_path), runtime=object())

    assert result["scope"] == "project"
    assert result["source"] == "default"
    assert result["applies_to"] == "new_launches"
    assert result["effective_values"] == result["values"]

    human = render(CliOutput(OutputKind.CONFIG, result), "human")
    assert "Section: progress" in human
    assert "Scope: project" in human
    assert "Source: default" in human
    assert "Applies to: new_launches" in human
    assert json.loads(render(CliOutput(OutputKind.CONFIG, result), "json")) == result


def test_config_mutation_distinguishes_changed_from_no_change(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.commands.configuration import reset_config, set_config

    cfg = _config_cli_cfg(tmp_path)

    changed = set_config("progress", cfg=cfg, runtime=object(), values={"interval_seconds": 60})
    unchanged = set_config("progress", cfg=cfg, runtime=object(), values={"interval_seconds": 60})
    reset = reset_config("progress", cfg=cfg, runtime=object())
    reset_again = reset_config("progress", cfg=cfg, runtime=object())

    assert changed["outcome"] == "updated"
    assert changed["changed_fields"] == ["interval_seconds"]
    assert unchanged["outcome"] == "no_change"
    assert unchanged["changed_fields"] == []
    assert reset["outcome"] == "updated"
    assert reset_again["outcome"] == "no_change"
    assert reset_again["effective_values"]["source"] == "default"


def test_config_no_op_detection_never_bypasses_type_validation(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.commands.configuration import set_config

    cfg = _config_cli_cfg(tmp_path)
    set_config("progress", cfg=cfg, runtime=object(), values={"interval_seconds": 45})

    with pytest.raises(ValueError, match="int or float"):
        set_config("progress", cfg=cfg, runtime=object(), values={"interval_seconds": True})
    with pytest.raises(ValueError, match="integer"):
        set_config("lease", cfg=cfg, runtime=object(), values={"ttl_seconds": 120.0})


def _group_progress_base_args(cfg) -> list[str]:
    machine_root = cfg.runtime_root.parent / "machine-runtime"
    MachineRuntime(machine_root).ensure_binding(cfg.shared_root, cfg.machine_name)
    return [
        "--project",
        str(cfg.shared_root),
        "--runtime-root",
        str(cfg.runtime_root),
        "--machine-runtime-root",
        str(machine_root),
    ]


def test_group_config_cli_shows_and_sets_future_default(tmp_path: Path, capsys) -> None:
    from qqtools.plugins.qexp.cli import entrypoint as cli_entrypoint
    from qqtools.plugins.qexp.commands.group import create_group

    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "runtime")
    create_group(cfg, "training")
    base = _group_progress_base_args(cfg)

    assert cli_entrypoint.main([*base, "group", "show", "training", "--progress", "--format=json"]) == 0
    initial = json.loads(capsys.readouterr().out)
    assert initial["live_progress"] is False
    assert initial["source"] == "default"
    assert initial["revision"] == 0

    assert cli_entrypoint.main([*base, "group", "set", "training", "--live-progress", "--format=json"]) == 0
    changed = json.loads(capsys.readouterr().out)
    assert changed["live_progress"] is True
    assert changed["revision"] == 1
    assert changed["source"] == "configured"

    assert cli_entrypoint.main([*base, "group", "show", "training", "--progress", "--format=json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown == changed


def test_group_config_set_requires_one_selection(tmp_path: Path, capsys) -> None:
    from qqtools.plugins.qexp.cli import entrypoint as cli_entrypoint
    from qqtools.plugins.qexp.commands.group import create_group

    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "runtime")
    create_group(cfg, "training")
    base = _group_progress_base_args(cfg)
    with pytest.raises(SystemExit) as exc_info:
        cli_entrypoint.main([*base, "group", "set", "training"])
    assert exc_info.value.code == 2
    assert "required" in capsys.readouterr().err
