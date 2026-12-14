"""Unit contract tests for `qexp task gather` and `qexp task ungather` CLI."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.agent.project_admin import register_project
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.cli.completion import _TASK_HANDLE_SETS, _TASK_TARGET_HANDLERS
from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.cli.parser import build_parser
from qqtools.plugins.qexp.commands.group import create_group
from qqtools.plugins.qexp.commands.last_pointer import record_last_task
from qqtools.plugins.qexp.commands.task import submit
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.runtime.gather import GATHER_WRITER_CAPABILITY
from qqtools.plugins.qexp.runtime.paths import machine_path, machine_registration_path, shared_paths
from qqtools.plugins.qexp.runtime.project_activation import read_project_id
from qqtools.plugins.qexp.runtime.project_format import RANKED_QUEUE_CAPABILITY
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.upgrade.ranked_queue_activation import activate_ranked_queue


def _setup_project_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, machine_name: str = "g1"
) -> tuple[RootConfig, Path]:
    runtime_root = (tmp_path / "runtime" / machine_name).resolve()
    shared_root = (tmp_path / "proj" / ".qexp").resolve()
    project_root = shared_root.parent
    initialize_machine(runtime_root, machine_name)
    cfg = init_shared_root(shared_root, machine_name, runtime_root=runtime_root)
    activate_ranked_queue(cfg)
    register_project(runtime_root, shared_root, machine_name)
    _register_online_machine(cfg, machine_name=machine_name, runtime_root=runtime_root)
    monkeypatch.setenv("QEXP_MACHINE_RUNTIME_ROOT", str(runtime_root))
    return cfg, project_root


def _register_online_machine(
    cfg: RootConfig,
    *,
    machine_name: str = "g1",
    runtime_root: Path,
    writer_capabilities: list[str] | None = None,
) -> None:
    now = datetime.now(timezone.utc)
    project_id = read_project_id(cfg.shared_root)
    if not machine_path(cfg.shared_root, machine_name).exists():
        init_shared_root(cfg.shared_root, machine_name, runtime_root=runtime_root)
    reg_path = machine_registration_path(cfg.shared_root, machine_name)
    if reg_path.exists():
        reg_generation = str(read_json(reg_path)["registration"]["generation"])
    else:
        reg_generation = f"gen-{machine_name}"
        atomic_replace(
            reg_path,
            {
                "registration": {
                    "version": 1,
                    "project_id": project_id,
                    "shared_root": str(cfg.shared_root),
                    "machine_name": machine_name,
                    "generation": reg_generation,
                    "runtime_instance_id": f"rt-{machine_name}",
                    "runtime_root": str(runtime_root),
                    "state": "eligible",
                    "eligibility_expires_at": (now + timedelta(hours=1)).isoformat().replace("+00:00", "Z"),
                    "recovery_prepared": True,
                }
            },
        )
    caps = [RANKED_QUEUE_CAPABILITY, GATHER_WRITER_CAPABILITY] if writer_capabilities is None else writer_capabilities
    atomic_replace(
        shared_paths(cfg.shared_root)["machines"] / machine_name / "state" / "agent.json",
        {
            "agent": {
                "machine_name": machine_name,
                "instance_id": f"inst-{machine_name}",
                "pid": 11111,
                "configured_mode": "active",
                "observed_state": "idle",
                "started_at": (now - timedelta(minutes=5)).isoformat().replace("+00:00", "Z"),
                "heartbeat_at": now.isoformat().replace("+00:00", "Z"),
                "heartbeat_interval_seconds": 10.0,
                "registration_generation": reg_generation,
                "writer_capabilities": caps,
                "gpu_policy": {"visible_status": "available", "visible_gpu_ids": [0, 1, 2, 3]},
            }
        },
    )


def _submit_gpu_task(
    cfg: RootConfig,
    *,
    group_name: str = "grp",
    name: str | None = "train-job",
    requested_gpus: int = 2,
    placement_mode: str = "group",
    placement_machines: list[str] | None = None,
) -> str:
    if not (shared_paths(cfg.shared_root)["groups"] / f"{group_name}.json").exists():
        create_group(cfg, group_name, ["g1"])
    placement: dict[str, Any] = (
        {"mode": "machines", "machines": placement_machines}
        if placement_mode == "machines" and placement_machines
        else {"mode": "group"}
    )
    rec = submit(
        cfg,
        ["python", "train.py"],
        group=group_name,
        requested_gpus=requested_gpus,
        name=name,
        placement=placement,
    )
    return rec.task_id


def test_parser_rejects_run_gather_and_invalid_gather_grammar(capsys: pytest.CaptureFixture[str]) -> None:
    parser = build_parser()
    for bad_argv in (
        ["run", "--gather", "--gpus", "1", "--", "true"],
        ["task", "gather", "task-1"],
        ["task", "gather", "task-1", "--worker", "g1", "--worker", "g2"],
        ["task", "gather", "task-1", "--worker", "g1", "--worker", "g1"],
        ["task", "gather", "task-1", "task-2", "--worker", "g1"],
        ["task", "ungather", "task-1", "task-2"],
        ["task", "ungather", "task-1", "--worker", "g1"],
    ):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(bad_argv)
        assert exc.value.code == 2
        capsys.readouterr()


def test_completion_registers_gather_and_ungather_with_last_only() -> None:
    assert _TASK_HANDLE_SETS["task_gather"] == ("@last",)
    assert _TASK_HANDLE_SETS["task_ungather"] == ("@last",)
    assert "task_gather" in _TASK_TARGET_HANDLERS
    assert "task_ungather" in _TASK_TARGET_HANDLERS


def test_gather_and_ungather_human_and_json_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg, project_root = _setup_project_env(tmp_path, monkeypatch)
    task_id = _submit_gpu_task(cfg, name="named-run", requested_gpus=4, placement_mode="group")

    # 1. Human gather with explicit -p
    code = main(["task", "gather", task_id, "--worker", "g1", "-p", str(project_root)])
    assert code == 0
    out = capsys.readouterr().out
    assert f"Gathering 4 GPUs on g1 for {task_id} (named-run)." in out
    assert (
        "Scope: protects GPU capacity in this Project and may block new borrow work on g1; "
        "other Projects' primary work may still use GPUs."
    ) in out
    assert "Placement preserved: group-pool — restored automatically on ungather." in out
    assert f"Next: qexp queue --worker g1 -p {project_root}" in out

    # 2. Idempotent re-arm (unchanged -> exit 1)
    code = main(["task", "gather", task_id, "--worker", "g1", "-p", str(project_root)])
    assert code == 1
    out = capsys.readouterr().out
    assert f"Unchanged: {task_id} (named-run) is already gathered on g1 (already_gathered)." in out

    # 3. Ungather via --json
    code = main(["task", "ungather", task_id, "-p", str(project_root), "--json"])
    assert code == 0
    payload: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert payload["action"] == "task_ungather"
    assert payload["dry_run"] is False
    assert payload["counts"] == {"accepted": 1, "skipped": 0, "failed": 0}
    assert payload["accepted"][0]["task_id"] == task_id
    assert payload["accepted"][0]["machine_name"] == "g1"

    # 4. Ungather when not gathered -> unchanged (exit 1)
    code = main(["task", "ungather", task_id, "-p", str(project_root)])
    assert code == 1
    out = capsys.readouterr().out
    assert f"Unchanged: {task_id} (named-run) has no active Gather (not_gathered)." in out


def test_gather_unnamed_task_prefix_last_and_format_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg, project_root = _setup_project_env(tmp_path, monkeypatch)
    task_id = _submit_gpu_task(
        cfg,
        name=None,
        requested_gpus=2,
        placement_mode="machines",
        placement_machines=["g1"],
    )
    record_last_task(cfg.runtime_root, read_project_id(cfg.shared_root), task_id)

    # Unique prefix + --dry-run
    prefix = task_id[:10]
    code = main(["task", "gather", prefix, "--worker", "g1", "-p", str(project_root), "--dry-run"])
    assert code == 0
    out = capsys.readouterr().out
    assert f"[dry-run] Gathering 2 GPUs on g1 for {task_id}." in out
    assert f"({task_id})" not in out
    assert "Placement preserved: g1 — restored automatically on ungather." in out

    # @last + --format json
    code = main(["task", "gather", "@last", "--worker", "g1", "-p", str(project_root), "--format", "json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["action"] == "task_gather"
    assert payload["accepted"][0]["task_id"] == task_id
    assert payload["accepted"][0]["machine_name"] == "g1"


def test_gather_rejects_invalid_selectors_and_machine_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg, project_root = _setup_project_env(tmp_path, monkeypatch)
    _submit_gpu_task(cfg, name="unique-task-name", requested_gpus=1, placement_mode="group")

    # Task name, glob, and @queued must be rejected
    for bad_selector in ("unique-task-name", "task-*", "@queued", "@running"):
        code = main(["task", "gather", bad_selector, "--worker", "g1", "-p", str(project_root)])
        assert code != 0
        capsys.readouterr()

        code = main(["task", "ungather", bad_selector, "-p", str(project_root)])
        assert code != 0
        capsys.readouterr()

    # Empty or invalid machine names must be rejected
    for bad_machine in ("", "   ", "g1/bad", "g1 g2", "../escape"):
        code = main(["task", "gather", "@last", "--worker", bad_machine, "-p", str(project_root)])
        assert code != 0
        capsys.readouterr()
