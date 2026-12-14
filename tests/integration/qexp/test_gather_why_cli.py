"""Integration tests for Wave 4 O2: real `qexp why` CLI against Gather and terminal tasks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.machine_state import publish_machine_snapshots
from qqtools.plugins.qexp.runtime.paths import shared_paths
from qqtools.plugins.qexp.runtime.records import utc_now
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.task_queue_controls import arm_task_gather
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task


def _run_cli(
    argv: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    *,
    runtime_root: Path,
    project_root: Path,
) -> tuple[int, str, str]:
    monkeypatch.setenv("QEXP_RUNTIME_ROOT", str(runtime_root))
    monkeypatch.chdir(project_root)
    capsys.readouterr()
    code = main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _setup_two_machine_cluster(
    tmp_path: Path,
) -> tuple[dict[str, RootConfig], dict[str, MachineRuntime], dict[str, str]]:
    proj = tmp_path.resolve() / "proj"
    shared = proj / ".qexp"
    cfgs: dict[str, RootConfig] = {}
    runtimes: dict[str, MachineRuntime] = {}
    reg_gens: dict[str, str] = {}

    rt1 = MachineRuntime(tmp_path.resolve() / "rt_g1")
    initialize_machine(rt1, "g1")
    init_shared_root(shared, "g1", runtime_root=rt1.root)
    b1 = rt1.add_binding(shared, "g1")

    rt2 = MachineRuntime(tmp_path.resolve() / "rt_g2")
    initialize_machine(rt2, "g2")
    b2 = rt2.add_binding(shared, "g2")

    for m, rt, gen in (("g1", rt1, b1.generation), ("g2", rt2, b2.generation)):
        proj_paths = rt.project_paths(b1.project_id)
        cfgs[m] = RootConfig.from_canonical_paths(shared, proj, m, proj_paths["root"])
        runtimes[m] = rt
        reg_gens[m] = gen
        obs_id = f"obs_{m}"
        atomic_replace(
            shared_paths(shared)["clock_observations"] / m / f"{obs_id}.json",
            {
                "clock_observation": {
                    "observation_id": obs_id,
                    "provider": "test",
                    "observed_at": utc_now(),
                    "status": "ok",
                }
            },
        )
    return cfgs, runtimes, reg_gens


def _publish(
    cfg: RootConfig,
    rt: MachineRuntime,
    machine: str,
    reg_gen: str,
    *,
    visible: tuple[int, ...] = (0, 1, 2, 3),
    reserved: tuple[int, ...] = (),
) -> None:
    now_iso = utc_now()
    free = [g for g in visible if g not in set(reserved)]
    publish_machine_snapshots(
        cfg,
        instance_id=rt.observe_instance_id(),
        pid=12345,
        agent_mode="primary",
        observed_state="active",
        active_attempt_ids=(),
        visible_gpu_ids=visible,
        reserved_gpu_ids=reserved,
        heartbeat_interval_seconds=5.0,
        started_at=now_iso,
        idle_since_at=now_iso,
        reservation_summaries=(),
        gpu_policy={
            "mode": "explicit",
            "source": "test",
            "visible_status": "available",
            "discovery_status": "available",
            "visible_gpu_ids": list(visible),
            "reserved_gpu_ids": list(reserved),
            "unreserved_gpu_ids": free,
            "draining_gpu_ids": [],
        },
        observed_at=now_iso,
    )
    if reg_gen:
        state_dir = shared_paths(cfg.shared_root)["machines"] / machine / "state"
        for fname, key in (("agent.json", "agent"), ("gpu.json", "gpu")):
            p = state_dir / fname
            doc = read_json(p)
            doc[key]["registration_generation"] = reg_gen
            atomic_replace(p, doc)


def test_cli_why_gather_target_competitor_stale_slot_and_terminal_task(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfgs, runtimes, reg_gens = _setup_two_machine_cluster(tmp_path)
    cfg1, rt1 = cfgs["g1"], runtimes["g1"]
    cfg2, rt2 = cfgs["g2"], runtimes["g2"]

    _publish(cfg1, rt1, "g1", reg_gens["g1"], visible=(0, 1, 2, 3), reserved=(0, 1))
    _publish(cfg2, rt2, "g2", reg_gens["g2"], visible=(0, 1, 2, 3), reserved=())

    t_target = submit(cfg1, ["sleep", "10"], name="target-4gpu", requested_gpus=4)
    arm_task_gather(cfg1, t_target.task_id, "g1")
    t_comp = submit(
        cfg1, ["sleep", "1"], name="comp-1gpu", requested_gpus=1, placement={"mode": "machines", "machines": ["g1"]}
    )

    # 1. Armed Gather target (accumulating): human & --json
    code, out_h, err_h = _run_cli(
        ["why", t_target.task_id, "--project", str(cfg1.project_root)],
        monkeypatch,
        capsys,
        runtime_root=rt2.root,
        project_root=cfg2.project_root,
    )
    assert code == 0, err_h
    assert "gather_accumulating" in out_h
    assert "Non-target exclusion: eligible only on g1" in out_h

    code, out_j, err_j = _run_cli(
        ["why", t_target.task_id, "--project", str(cfg1.project_root), "--json"],
        monkeypatch,
        capsys,
        runtime_root=rt2.root,
        project_root=cfg2.project_root,
    )
    assert code == 0, err_j
    payload_j: dict[str, Any] = json.loads(out_j)
    assert payload_j["schema_version"] == 1
    assert payload_j["gather_diagnostics"]["status"] == "gather_accumulating"
    assert payload_j["gather_diagnostics"]["usable_gpus"] == 2
    assert payload_j["gather_diagnostics"]["requested_gpus"] == 4

    # 2. Held competitor: human & --json
    code, out_ch, err_ch = _run_cli(
        ["why", t_comp.task_id, "--project", str(cfg1.project_root)],
        monkeypatch,
        capsys,
        runtime_root=rt2.root,
        project_root=cfg2.project_root,
    )
    assert code == 0, err_ch
    assert f"Gather Hold: machine g1 held by gather target {t_target.task_id}" in out_ch

    code, out_cj, err_cj = _run_cli(
        ["why", t_comp.task_id, "--project", str(cfg1.project_root), "--json"],
        monkeypatch,
        capsys,
        runtime_root=rt2.root,
        project_root=cfg2.project_root,
    )
    assert code == 0, err_cj
    payload_cj = json.loads(out_cj)
    assert payload_cj["gather_diagnostics"]["status"] == "held_by_gather"
    assert payload_cj["gather_diagnostics"]["held_by_gather"][0]["held_by_task_id"] == t_target.task_id

    # 3. Interrupted/stale Gather slot: strictly read-only (does not recreate or clear overlay)
    slot_path = shared_paths(cfg1.shared_root)["gathers"] / "g1.json"
    slot_path.unlink()
    code, out_sj, err_sj = _run_cli(
        ["why", t_target.task_id, "--project", str(cfg1.project_root), "--json"],
        monkeypatch,
        capsys,
        runtime_root=rt2.root,
        project_root=cfg2.project_root,
    )
    assert code == 0, err_sj
    payload_sj = json.loads(out_sj)
    assert payload_sj["gather_diagnostics"]["status"] == "gather_stale_lookup"
    assert not slot_path.exists()
    assert load_task(cfg1, t_target.task_id).gather_target == "g1"

    # 4. Terminal task preserves ordinary & terminal `qexp why` diagnostics without gather_diagnostics
    t_done = submit(cfg1, ["echo", "ok"], name="done-job", requested_gpus=1)
    rec = load_task(cfg1, t_done.task_id)
    rec.state["projection"] = "succeeded"
    save_task(cfg1, rec)
    code, out_dj, err_dj = _run_cli(
        ["why", t_done.task_id, "--project", str(cfg1.project_root), "--json"],
        monkeypatch,
        capsys,
        runtime_root=rt2.root,
        project_root=cfg2.project_root,
    )
    assert code == 0, err_dj
    payload_dj = json.loads(out_dj)
    assert payload_dj["task"]["task"]["state"]["projection"] == "succeeded"
    assert "gather_diagnostics" not in payload_dj
