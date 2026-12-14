"""Integration tests for Gather observation and rendering in `qexp queue`."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.agent.config import initialize_agent_config
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.project_admin import register_project
from qqtools.plugins.qexp.cli import entrypoint
from qqtools.plugins.qexp.commands.group import create_group
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.layout import initialize_shared_root
from qqtools.plugins.qexp.machine_state import _write_machine_snapshots_locked
from qqtools.plugins.qexp.runtime.gather import (
    GATHER_SLOT_SCHEMA_VERSION,
    GatherSlotRecord,
    new_gather_id,
    write_gather_slot,
)
from qqtools.plugins.qexp.runtime.paths import gather_slot_path, machine_registration_path
from qqtools.plugins.qexp.runtime.project_format import project_id as read_project_id
from qqtools.plugins.qexp.runtime.records import utc_now
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.submission import submit_specs
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task
from qqtools.plugins.qexp.runtime.upgrade.ranked_queue_activation import activate_ranked_queue


def _tree_digest(root: Path) -> dict[str, tuple[int, str]]:
    snapshot: dict[str, tuple[int, str]] = {}
    if not root.exists():
        return snapshot
    for path in sorted(root.rglob("*")):
        rel = str(path.relative_to(root))
        if path.is_dir():
            snapshot[rel + "/"] = (0, "DIR")
        elif path.is_file():
            data = path.read_bytes()
            snapshot[rel] = (len(data), hashlib.sha256(data).hexdigest())
    return snapshot


def _publish_snapshots(
    cfg: RootConfig,
    *,
    visible: list[int],
    reserved: list[int],
    reservations: list[dict[str, Any]] | None = None,
    observed_at: str,
) -> None:
    reg_gen = read_json(machine_registration_path(cfg.shared_root, cfg.machine_name))["registration"]["generation"]
    _write_machine_snapshots_locked(
        cfg,
        instance_id=f"inst-{cfg.machine_name}",
        pid=1234,
        agent_mode="daemon",
        observed_state="active",
        active_attempt_ids=[],
        visible_gpu_ids=visible,
        reserved_gpu_ids=reserved,
        heartbeat_interval_seconds=60.0,
        started_at=observed_at,
        idle_since_at=None,
        reservation_summaries=reservations or [],
        gpu_policy={"visible_status": "available", "discovery_status": "available", "draining_gpu_ids": []},
        observed_at=observed_at,
        registration_generation=reg_gen,
    )


def _setup_gather_cluster(tmp_path: Path) -> tuple[RootConfig, MachineRuntime, RootConfig]:
    project_root = tmp_path / "proj"
    project_root.mkdir()
    shared_root = project_root / ".qexp"

    rt1_root = tmp_path / "rt-m1"
    rt1_root.mkdir()
    rt1 = MachineRuntime(rt1_root)
    initialize_agent_config(rt1, "m1")
    cfg1 = RootConfig.from_canonical_paths(shared_root, project_root, "m1", rt1_root)
    initialize_shared_root(cfg1)
    activate_ranked_queue(cfg1)
    register_project(rt1, shared_root, "m1")

    rt2_root = tmp_path / "rt-m2"
    rt2_root.mkdir()
    rt2 = MachineRuntime(rt2_root)
    initialize_agent_config(rt2, "m2")
    cfg2 = RootConfig.from_canonical_paths(shared_root, project_root, "m2", rt2_root)
    register_project(rt2, shared_root, "m2")

    return cfg1, rt1, cfg2


def test_gather_queue_cli_json_human_filters_and_zero_side_effects(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg1, rt1, cfg2 = _setup_gather_cluster(tmp_path)
    now_iso = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")

    create_group(cfg1, "alpha", workers=["m1", "m2"])
    create_group(cfg1, "beta", workers=["m1"])

    # Fitting 1G competitor in beta + 1G competitor in alpha, followed by 4G Gather target in alpha.
    t_comp_beta = submit_specs(
        cfg1,
        [{"name": "comp-beta", "command": ["echo", "cb"], "working_directory": str(tmp_path), "requested_gpus": 1}],
        group_name="beta",
    )[0].task_id
    t_comp_alpha = submit_specs(
        cfg1,
        [{"name": "comp-alpha", "command": ["echo", "ca"], "working_directory": str(tmp_path), "requested_gpus": 1}],
        group_name="alpha",
    )[0].task_id
    t_gather = submit_specs(
        cfg1,
        [{"name": "gather-4g", "command": ["echo", "g4"], "working_directory": str(tmp_path), "requested_gpus": 4}],
        group_name="alpha",
    )[0].task_id

    # Arm Gather on m1 for t_gather (4G), while m1 has GPU 0 reserved by another Project and GPUs 1,2,3 unreserved (3 usable < 4).
    gather_id = new_gather_id()
    g_record = GatherSlotRecord(
        schema_version=GATHER_SLOT_SCHEMA_VERSION,
        state="active",
        project_id=read_project_id(cfg1.shared_root),
        machine_name="m1",
        registration_generation="gen_m1_01",
        task_id=t_gather,
        group_name="alpha",
        requested_gpus=4,
        gather_id=gather_id,
        generation=1,
        created_at=utc_now(),
        created_by_machine="m1",
    )
    write_gather_slot(cfg1.shared_root, g_record)
    task_rec = load_task(cfg1, t_gather)
    task_rec.scheduling["gather"] = g_record.to_overlay().to_dict()
    save_task(cfg1, task_rec)

    _publish_snapshots(cfg1, visible=[0, 1, 2, 3], reserved=[0], reservations=[], observed_at=now_iso)
    _publish_snapshots(cfg2, visible=[0, 1, 2, 3], reserved=[], reservations=[], observed_at=now_iso)

    shared_before = _tree_digest(cfg1.shared_root)
    rt_before = _tree_digest(rt1.root)

    # 1. `qexp queue --json`
    capsys.readouterr()
    rc_json = entrypoint.main(
        ["--machine-runtime-root", str(rt1.root), "queue", "-p", str(cfg1.project_root), "--json"]
    )
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    by_m = {m["machine_name"]: m for m in payload["machines"]}
    m1 = by_m["m1"]
    assert m1["gather"]["task_id"] == t_gather
    assert m1["gather"]["state"] == "accumulating", f"warnings={m1['warnings']} gather={m1['gather']}"
    assert m1["gather"]["requested_gpus"] == 4
    assert m1["gather"]["usable_unreserved_gpus"] == 3
    m1_cands = {c["task_id"]: c for c in m1["waiting_candidates"]}
    assert m1_cands[t_comp_beta]["fit"] == "fits"
    assert m1_cands[t_comp_beta]["reason"] == "held_by_gather"
    assert m1_cands[t_comp_beta]["held_by_task_id"] == t_gather
    assert m1_cands[t_comp_alpha]["reason"] == "held_by_gather"
    assert m1_cands[t_gather]["is_gather_target"] is True

    # 2. `qexp queue --worker m1` human output
    capsys.readouterr()
    rc_human = entrypoint.main(
        ["--machine-runtime-root", str(rt1.root), "queue", "-p", str(cfg1.project_root), "--worker", "m1"]
    )
    assert rc_human == 0
    out_human = capsys.readouterr().out
    assert t_gather in out_human
    assert "Gathering (this Project)" in out_human
    assert "needs 4 GPUs" in out_human
    assert "3 usable" in out_human
    assert f"held_by_gather ({t_gather})" in out_human
    assert "Other Projects' primary work may still use unreserved capacity." in out_human

    # 3. `qexp queue --group beta` honestly discloses Gather belonging to alpha
    capsys.readouterr()
    rc_grp = entrypoint.main(
        ["--machine-runtime-root", str(rt1.root), "queue", "-p", str(cfg1.project_root), "--group", "beta"]
    )
    assert rc_grp == 0
    out_grp = capsys.readouterr().out
    assert "group alpha" in out_grp
    assert f"held_by_gather ({t_gather})" in out_grp

    # Zero side effects on valid Gather observation
    assert _tree_digest(cfg1.shared_root) == shared_before
    assert _tree_digest(rt1.root) == rt_before

    # 4. Corrupt Gather slot: strictly zero side effects (no repair, no unlink) + partial completeness
    slot_file = gather_slot_path(cfg1.shared_root, "m1")
    atomic_replace(slot_file, {"gather": {"corrupt": True}})
    corrupt_before = _tree_digest(cfg1.shared_root)
    capsys.readouterr()
    rc_corrupt = entrypoint.main(
        ["--machine-runtime-root", str(rt1.root), "queue", "-p", str(cfg1.project_root), "--json"]
    )
    assert rc_corrupt == 0
    corrupt_payload = json.loads(capsys.readouterr().out)
    assert corrupt_payload["completeness"] == "partial"
    assert "gather_slot_corrupt" in {m["machine_name"]: m for m in corrupt_payload["machines"]}["m1"]["warnings"]
    assert _tree_digest(cfg1.shared_root) == corrupt_before
