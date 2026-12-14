"""Integration tests for `qexp task gather` and `qexp task ungather` CLI."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.agent.project_admin import register_project
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.commands.group import create_group
from qqtools.plugins.qexp.commands.task import submit
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.runtime.gather import GATHER_WRITER_CAPABILITY, read_gather_slot
from qqtools.plugins.qexp.runtime.paths import machine_path, machine_registration_path, shared_paths
from qqtools.plugins.qexp.runtime.project_activation import read_project_id
from qqtools.plugins.qexp.runtime.project_format import RANKED_QUEUE_CAPABILITY
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.tasks import load_task
from qqtools.plugins.qexp.runtime.upgrade.ranked_queue_activation import activate_ranked_queue

pytestmark = pytest.mark.integration


def _fs_inventory(root: Path) -> dict[str, tuple[int, int]]:
    if not root.exists():
        return {}
    return {
        str(path.relative_to(root)): (path.stat().st_mtime_ns, path.stat().st_size)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _register_machine(
    cfg: RootConfig,
    *,
    machine_name: str,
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
                "pid": 22222,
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


def _setup_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[RootConfig, Path, Path]:
    rt_g1 = (tmp_path / "runtime" / "g1").resolve()
    rt_old = (tmp_path / "runtime" / "g_old").resolve()
    shared_root = (tmp_path / "proj" / ".qexp").resolve()
    project_root = shared_root.parent
    initialize_machine(rt_g1, "g1")
    cfg = init_shared_root(shared_root, "g1", runtime_root=rt_g1)
    activate_ranked_queue(cfg)
    register_project(rt_g1, shared_root, "g1")
    _register_machine(cfg, machine_name="g1", runtime_root=rt_g1)
    _register_machine(
        cfg,
        machine_name="g_old",
        runtime_root=rt_old,
        writer_capabilities=[RANKED_QUEUE_CAPABILITY],
    )
    create_group(cfg, "grp", ["g1", "g_old"])
    monkeypatch.setenv("QEXP_MACHINE_RUNTIME_ROOT", str(rt_g1))
    return cfg, project_root, rt_g1


def test_gather_cli_end_to_end_lifecycle_dry_run_and_capability_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg, project_root, rt_g1 = _setup_env(tmp_path, monkeypatch)
    t1 = submit(cfg, ["python", "t1.py"], group="grp", requested_gpus=3, name="t1").task_id
    t2 = submit(cfg, ["python", "t2.py"], group="grp", requested_gpus=2, name="t2").task_id

    # 1. Fail closed when target lacks gather-v1 capability (and --dry-run is strictly side-effect free)
    inv_shared_before = _fs_inventory(cfg.shared_root)
    inv_rt_before = _fs_inventory(rt_g1)
    code = main(["task", "gather", t1, "--worker", "g_old", "-p", str(project_root), "--dry-run", "--json"])
    assert code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["failed"][0]["reason"] == "missing_gather_capability"
    assert _fs_inventory(cfg.shared_root) == inv_shared_before
    assert _fs_inventory(rt_g1) == inv_rt_before

    code = main(["task", "gather", t1, "--worker", "g_old", "-p", str(project_root), "--json"])
    assert code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["failed"][0]["reason"] == "missing_gather_capability"
    assert read_gather_slot(cfg.shared_root, "g_old") is None
    assert load_task(cfg, t1).gather_state is None

    # 2. --dry-run gather on eligible g1 is strictly side-effect free
    inv_shared_before_g1 = _fs_inventory(cfg.shared_root)
    code = main(["task", "gather", t1, "--worker", "g1", "-p", str(project_root), "--dry-run", "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["counts"] == {"accepted": 1, "skipped": 0, "failed": 0}
    assert _fs_inventory(cfg.shared_root) == inv_shared_before_g1
    assert _fs_inventory(rt_g1) == inv_rt_before

    # 3. Real task gather persists Task overlay + active slot
    code = main(["task", "gather", t1, "--worker", "g1", "-p", str(project_root), "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["action"] == "task_gather"
    assert payload["accepted"][0]["task_id"] == t1
    gather_id = payload["accepted"][0]["gather_id"]
    generation = payload["accepted"][0]["generation"]

    reloaded_t1 = load_task(cfg, t1)
    assert reloaded_t1.gather_target == "g1"
    assert reloaded_t1.gather_state is not None
    assert reloaded_t1.gather_state["gather_id"] == gather_id
    slot = read_gather_slot(cfg.shared_root, "g1")
    assert slot is not None
    assert slot.state == "active"
    assert slot.task_id == t1
    assert slot.generation == generation

    # 4. Idempotent re-arm returns skipped without bumping generation
    code = main(["task", "gather", t1, "--worker", "g1", "-p", str(project_root), "--json"])
    assert code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["skipped"][0]["reason"] == "already_gathered"
    assert read_gather_slot(cfg.shared_root, "g1").generation == generation

    # 5. Conflicting 2nd Task on g1 is rejected and names active task_id
    code = main(["task", "gather", t2, "--worker", "g1", "-p", str(project_root)])
    assert code == 1
    out = capsys.readouterr().out
    assert t1 in out
    assert "machine_already_gathered" in out

    # 6. --dry-run ungather leaves state intact
    inv_shared_armed = _fs_inventory(cfg.shared_root)
    code = main(["task", "ungather", t1, "-p", str(project_root), "--dry-run"])
    assert code == 0
    out = capsys.readouterr().out
    assert f"[dry-run] Ungathered {t1} (t1) from g1." in out
    assert _fs_inventory(cfg.shared_root) == inv_shared_armed

    # 7. Real ungather clears overlay and unlinks slot
    code = main(["task", "ungather", t1, "-p", str(project_root)])
    assert code == 0
    out = capsys.readouterr().out
    assert f"Ungathered {t1} (t1) from g1." in out
    assert "Placement restored: group-pool." in out
    assert load_task(cfg, t1).gather_state is None
    assert read_gather_slot(cfg.shared_root, "g1") is None
