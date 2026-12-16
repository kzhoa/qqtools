"""Unit tests for Wave 4 O2: Gather-aware `qexp why` diagnostics and DEV-29 external VRAM correctness."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.cli.output import CliOutput, OutputKind, render
from qqtools.plugins.qexp.commands.group import change_worker, create_group
from qqtools.plugins.qexp.commands.summary import _bounded_machine_names, build_task_why
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.machine_state import publish_machine_snapshots
from qqtools.plugins.qexp.runtime.paths import machine_registration_path, shared_paths
from qqtools.plugins.qexp.runtime.records import utc_now
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.task_queue_controls import arm_task_gather


def _setup_project(
    tmp_path: Path,
    *,
    machines: tuple[str, ...] = ("g1", "g2"),
) -> tuple[dict[str, RootConfig], dict[str, MachineRuntime], str, dict[str, str]]:
    proj = tmp_path.resolve() / "proj"
    shared = proj / ".qexp"
    cfgs: dict[str, RootConfig] = {}
    runtimes: dict[str, MachineRuntime] = {}
    reg_gens: dict[str, str] = {}

    rt0 = MachineRuntime(tmp_path.resolve() / f"rt_{machines[0]}")
    initialize_machine(rt0, machines[0])
    init_shared_root(shared, machines[0], runtime_root=rt0.root)
    binding0 = rt0.add_binding(shared, machines[0])
    proj_id = binding0.project_id

    for idx, machine in enumerate(machines):
        if idx == 0:
            rt = rt0
            reg_gen = binding0.generation
        else:
            rt = MachineRuntime(tmp_path.resolve() / f"rt_{machine}")
            initialize_machine(rt, machine)
            binding = rt.add_binding(shared, machine)
            reg_gen = binding.generation
        proj_paths = rt.project_paths(proj_id)
        cfg = RootConfig.from_canonical_paths(shared, proj, machine, proj_paths["root"])
        obs_id = f"obs_{machine}"
        atomic_replace(
            shared_paths(shared)["clock_observations"] / machine / f"{obs_id}.json",
            {
                "clock_observation": {
                    "observation_id": obs_id,
                    "provider": "test",
                    "observed_at": utc_now(),
                    "status": "ok",
                }
            },
        )
        cfgs[machine] = cfg
        runtimes[machine] = rt
        reg_gens[machine] = reg_gen

    return cfgs, runtimes, proj_id, reg_gens


def _publish_snapshot(
    cfg: RootConfig,
    runtime: MachineRuntime,
    machine: str,
    reg_gen: str,
    *,
    visible_gpus: tuple[int, ...] = (0, 1, 2, 3),
    reserved_gpus: tuple[int, ...] = (),
    draining_gpus: tuple[int, ...] = (),
    external_vram: dict[str, Any] | None = None,
    machine_reservations: list[dict[str, Any]] | None = None,
    observed_at: str | None = None,
) -> None:
    now_iso = observed_at or utc_now()
    reserved_set = set(reserved_gpus)
    free_gpus = [g for g in visible_gpus if g not in reserved_set and g not in set(draining_gpus)]
    gpu_policy: dict[str, Any] = {
        "mode": "explicit",
        "source": "test",
        "visible_status": "available",
        "discovery_status": "available",
        "visible_gpu_ids": list(visible_gpus),
        "reserved_gpu_ids": list(reserved_gpus),
        "unreserved_gpu_ids": free_gpus,
        "draining_gpu_ids": list(draining_gpus),
        **({"external_vram": external_vram} if external_vram is not None else {}),
    }
    publish_machine_snapshots(
        cfg,
        instance_id=runtime.observe_instance_id(),
        pid=12345,
        agent_mode="primary",
        observed_state="active",
        active_attempt_ids=(),
        visible_gpu_ids=visible_gpus,
        reserved_gpu_ids=reserved_gpus,
        heartbeat_interval_seconds=5.0,
        started_at=now_iso,
        idle_since_at=now_iso,
        reservation_summaries=machine_reservations or (),
        gpu_policy=gpu_policy,
        observed_at=now_iso,
    )
    if reg_gen:
        state_dir = shared_paths(cfg.shared_root)["machines"] / machine / "state"
        for fname, key in (("agent.json", "agent"), ("gpu.json", "gpu")):
            p = state_dir / fname
            doc = read_json(p)
            doc[key]["registration_generation"] = reg_gen
            atomic_replace(p, doc)


def test_gather_why_target_states_accumulating_runnable_quota_vram_and_infeasible(tmp_path: Path) -> None:
    cfgs, runtimes, _proj_id, reg_gens = _setup_project(tmp_path, machines=("g1", "g2"))
    cfg1, rt1 = cfgs["g1"], runtimes["g1"]
    cfg2, rt2 = cfgs["g2"], runtimes["g2"]

    create_group(cfg1, "grp", workers=["g1", "g2"])
    change_worker(cfg1, "grp", "g1", "set", gpu_limit_gpus=4, has_gpu_limit=True)
    _publish_snapshot(cfg1, rt1, "g1", reg_gens["g1"], visible_gpus=(0, 1, 2, 3), reserved_gpus=(0, 1))
    _publish_snapshot(cfg2, rt2, "g2", reg_gens["g2"], visible_gpus=(0, 1, 2, 3))

    t_big = submit(cfg1, ["sleep", "10"], name="big-4gpu", requested_gpus=4, group="grp")
    arm_task_gather(cfg1, t_big.task_id, "g1")

    # 1. Accumulating (4 needed, 2 usable) — queried from peer g2 (not local runtime)
    why_acc = build_task_why(cfg2, rt2, t_big.task_id)
    gd_acc = why_acc["gather_diagnostics"]
    assert gd_acc["role"] == "target"
    assert gd_acc["status"] == "gather_accumulating"
    assert gd_acc["target_machine"] == "g1"
    assert gd_acc["requested_gpus"] == 4
    assert gd_acc["usable_gpus"] == 2
    assert gd_acc["non_target_excluded"] is True
    rendered = render(CliOutput(OutputKind.TASK_WHY, why_acc), "human")
    assert "gather_accumulating" in rendered
    assert "Non-target exclusion: eligible only on g1" in rendered

    # 2. Target-first runnable (4 needed, 4 usable)
    _publish_snapshot(cfg1, rt1, "g1", reg_gens["g1"], visible_gpus=(0, 1, 2, 3), reserved_gpus=())
    why_run = build_task_why(cfg2, rt2, t_big.task_id)
    assert why_run["gather_diagnostics"]["status"] == "gather_target_runnable"
    assert why_run["gather_diagnostics"]["usable_gpus"] == 4

    # 3. Local Worker quota draining (group_gpu_usage=2 + 4 > limit 4)
    _publish_snapshot(
        cfg1,
        rt1,
        "g1",
        reg_gens["g1"],
        visible_gpus=(0, 1, 2, 3, 4, 5),
        reserved_gpus=(0, 1),
        machine_reservations=[
            {"reservation_id": "r1", "state": "active", "gpu_ids": [0, 1], "group_name": "grp"},
        ],
    )
    why_quota = build_task_why(cfg2, rt2, t_big.task_id)
    assert why_quota["gather_diagnostics"]["status"] == "group_gpu_limit_draining"
    assert why_quota["gather_diagnostics"]["group_gpu_usage"] == 2
    assert why_quota["gather_diagnostics"]["group_gpu_limit"] == 4

    # 4. External VRAM suspended (c_structural=4 >= 4, c_ext=2 < 4)
    _publish_snapshot(
        cfg1,
        rt1,
        "g1",
        reg_gens["g1"],
        visible_gpus=(0, 1, 2, 3),
        reserved_gpus=(),
        external_vram={
            "policy": "skip-busy",
            "status": "available",
            "threshold_mib": 1024,
            "blocked_gpu_ids": [0, 1],
            "busy_gpu_ids": [0, 1],
            "gpus": {"0": {"external_vram_mib": 2048}, "1": {"external_vram_mib": 3072}},
        },
    )
    why_vram = build_task_why(cfg2, rt2, t_big.task_id)
    assert why_vram["gather_diagnostics"]["status"] == "external_vram_hold"
    assert why_vram["external_vram_holds"][0]["machine_name"] == "g1"

    # 5. Infeasible width (c_structural=2 < 4)
    _publish_snapshot(
        cfg1,
        rt1,
        "g1",
        reg_gens["g1"],
        visible_gpus=(0, 1, 2, 3),
        draining_gpus=(2, 3),
    )
    why_inf = build_task_why(cfg2, rt2, t_big.task_id)
    assert why_inf["gather_diagnostics"]["status"] == "infeasible_width"


def test_gather_why_competitor_held_by_gather_and_offline_stale_lookup(tmp_path: Path) -> None:
    cfgs, runtimes, _proj_id, reg_gens = _setup_project(tmp_path, machines=("g1", "g2"))
    cfg1, rt1 = cfgs["g1"], runtimes["g1"]
    cfg2, rt2 = cfgs["g2"], runtimes["g2"]

    _publish_snapshot(cfg1, rt1, "g1", reg_gens["g1"], visible_gpus=(0, 1, 2, 3), reserved_gpus=(0,))
    _publish_snapshot(cfg2, rt2, "g2", reg_gens["g2"], visible_gpus=(0, 1, 2, 3))

    t_big = submit(cfg1, ["sleep", "10"], name="big-4gpu", requested_gpus=4)
    arm_task_gather(cfg1, t_big.task_id, "g1")

    # Competitor pinned to g1 is held back by t_big's Gather
    t_comp = submit(
        cfg1, ["sleep", "1"], name="comp-1gpu", requested_gpus=1, placement={"mode": "machines", "machines": ["g1"]}
    )
    why_comp = build_task_why(cfg2, rt2, t_comp.task_id)
    gd_comp = why_comp["gather_diagnostics"]
    assert gd_comp["role"] == "competitor"
    assert gd_comp["status"] == "held_by_gather"
    assert gd_comp["held_by_gather"][0]["held_by_task_id"] == t_big.task_id
    assert gd_comp["held_by_gather"][0]["machine_name"] == "g1"
    rendered_comp = render(CliOutput(OutputKind.TASK_WHY, why_comp), "human")
    assert f"Gather Hold: machine g1 held by gather target {t_big.task_id}" in rendered_comp

    # Offline/expired target
    reg_path = machine_registration_path(cfg1.shared_root, "g1")
    reg_doc = read_json(reg_path)
    reg_doc["registration"]["eligibility_expires_at"] = "2020-01-01T00:00:00Z"
    atomic_replace(reg_path, reg_doc)
    why_offline = build_task_why(cfg2, rt2, t_big.task_id)
    assert why_offline["gather_diagnostics"]["status"] == "gather_target_offline"
    assert why_offline["gather_diagnostics"]["capability_reason"] == "registration_lease_expired"

    # Stale lookup: unlink slot and verify build_task_why diagnoses gather_stale_lookup without mutating
    slot_path = shared_paths(cfg1.shared_root)["gathers"] / "g1.json"
    slot_path.unlink()
    why_stale = build_task_why(cfg2, rt2, t_big.task_id)
    assert why_stale["gather_diagnostics"]["status"] == "gather_stale_lookup"
    assert why_stale["gather_diagnostics"]["slot_state"] == "missing"
    assert not slot_path.exists()


def test_dev29_external_vram_filters_eligibility_gather_freshness_skew_and_physical_shortage(
    tmp_path: Path,
) -> None:
    cfgs, runtimes, _proj_id, reg_gens = _setup_project(tmp_path, machines=("g1", "g2"))
    cfg1, rt1 = cfgs["g1"], runtimes["g1"]
    cfg2, rt2 = cfgs["g2"], runtimes["g2"]

    busy_ext = {
        "policy": "skip-busy",
        "status": "available",
        "threshold_mib": 1024,
        "blocked_gpu_ids": [0, 1],
        "busy_gpu_ids": [0, 1],
        "gpus": {"0": {"external_vram_mib": 4096}, "1": {"external_vram_mib": 4096}},
    }

    # Case A: Group worker g1 is draining -> ineligible -> must NOT blame external VRAM
    create_group(cfg1, "grp", workers=["g1", "g2"])
    change_worker(cfg1, "grp", "g1", "drain")
    _publish_snapshot(cfg1, rt1, "g1", reg_gens["g1"], visible_gpus=(0, 1), external_vram=busy_ext)
    t_grp = submit(cfg1, ["sleep", "1"], name="grp-job", requested_gpus=1, group="grp")
    why_draining = build_task_why(cfg2, rt2, t_grp.task_id)
    assert not why_draining.get("external_vram_holds")

    # Case B: Gather non-target exclusion: t_gath gathered on g1, g2 has busy external VRAM -> must NOT blame g2
    _publish_snapshot(cfg1, rt1, "g1", reg_gens["g1"], visible_gpus=(0, 1))
    _publish_snapshot(cfg2, rt2, "g2", reg_gens["g2"], visible_gpus=(0, 1), external_vram=busy_ext)
    t_gath = submit(cfg1, ["sleep", "1"], name="gath-job", requested_gpus=2)
    arm_task_gather(cfg1, t_gath.task_id, "g1")
    why_nontarget = build_task_why(cfg2, rt2, t_gath.task_id)
    assert not why_nontarget.get("external_vram_holds")

    # Case C: Future-skewed / stale / mismatched generation snapshot must NOT be blamed on external VRAM
    future_ts = (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat().replace("+00:00", "Z")
    _publish_snapshot(
        cfg2, rt2, "g2", reg_gens["g2"], visible_gpus=(0, 1), external_vram=busy_ext, observed_at=future_ts
    )
    t_plain = submit(
        cfg1, ["sleep", "1"], name="plain-job", requested_gpus=2, placement={"mode": "machines", "machines": ["g2"]}
    )
    why_skew = build_task_why(cfg1, rt1, t_plain.task_id)
    assert not why_skew.get("external_vram_holds")

    # Generation mismatch between gpu.json and registration.json
    _publish_snapshot(cfg2, rt2, "g2", "wrong-gen", visible_gpus=(0, 1), external_vram=busy_ext)
    why_gen = build_task_why(cfg1, rt1, t_plain.task_id)
    assert not why_gen.get("external_vram_holds")

    # Case D: Physical reservation shortage already explains wait (1 unreserved < 2 requested) -> NOT external VRAM
    _publish_snapshot(
        cfg2,
        rt2,
        "g2",
        reg_gens["g2"],
        visible_gpus=(0, 1),
        reserved_gpus=(1,),
        external_vram=busy_ext,
    )
    why_phys = build_task_why(cfg1, rt1, t_plain.task_id)
    assert not why_phys.get("external_vram_holds")
    assert why_phys["gather_diagnostics"]["status"] == "waiting_gpus"


def test_bounded_machine_directory_inspection(tmp_path: Path) -> None:
    cfgs, _runtimes, _proj_id, _reg_gens = _setup_project(tmp_path, machines=("g1",))
    cfg1 = cfgs["g1"]
    machines_dir = shared_paths(cfg1.shared_root)["machines"]
    for idx in range(25):
        (machines_dir / f"m{idx:02d}" / "state").mkdir(parents=True, exist_ok=True)
    names = _bounded_machine_names(cfg1, priority_machines=("g1",), limit=16)
    assert len(names) == 16
    assert "g1" in names


def test_f14_why_checks_physical_shortage_before_gather_and_treats_none_visible_gpus_as_unknown(
    tmp_path: Path,
) -> None:
    from qqtools.plugins.qexp.commands.summary import _machine_view_from_local_reservations

    cfgs, runtimes, proj_id, reg_gens = _setup_project(tmp_path, machines=("g1", "g2"))
    cfg1, rt1 = cfgs["g1"], runtimes["g1"]
    cfg2, rt2 = cfgs["g2"], runtimes["g2"]

    # 1. visible_gpu_ids=None in local reservations must keep capacity_known=False.
    local_view, _ = _machine_view_from_local_reservations(
        cfg1,
        {"machine_name": "g1", "gpu_policy": {"visible_gpu_ids": None}, "records": []},
        proj_id,
    )
    assert local_view.capacity_known is False

    # 2. 4-GPU competitor with only 1 GPU unreserved under an active Gather reports waiting_gpus, NOT held_by_gather.
    _publish_snapshot(cfg1, rt1, "g1", reg_gens["g1"], visible_gpus=(0, 1, 2, 3), reserved_gpus=(0, 1, 2))
    _publish_snapshot(cfg2, rt2, "g2", reg_gens["g2"], visible_gpus=(0, 1, 2, 3))

    t_big = submit(
        cfg1, ["sleep", "10"], name="big-3gpu", requested_gpus=3, placement={"mode": "machines", "machines": ["g1"]}
    )
    arm_task_gather(cfg1, t_big.task_id, "g1")

    t_comp4 = submit(
        cfg1,
        ["sleep", "1"],
        name="comp-4gpu",
        requested_gpus=4,
        placement={"mode": "machines", "machines": ["g1"]},
    )
    why_comp4 = build_task_why(cfg2, rt2, t_comp4.task_id)
    assert why_comp4["gather_diagnostics"]["status"] == "waiting_gpus"
    assert not why_comp4["gather_diagnostics"]["held_by_gather"]

    # 3. Transient heartbeat staleness reports gather_target_unverified, not gather_target_offline.
    agent_path = shared_paths(cfg1.shared_root)["machines"] / "g1" / "state" / "agent.json"
    agent_doc = read_json(agent_path)
    agent_doc["agent"]["heartbeat_at"] = "2020-01-01T00:00:00Z"
    atomic_replace(agent_path, agent_doc)
    why_unverified = build_task_why(cfg2, rt2, t_big.task_id)
    assert why_unverified["gather_diagnostics"]["status"] == "gather_target_unverified"


def test_why_only_uses_published_workers_for_width_target_and_competitor(tmp_path: Path, monkeypatch) -> None:
    from qqtools.plugins.qexp.commands import summary
    from qqtools.plugins.qexp.runtime.paths import group_path, submission_path

    cfgs, runtimes, _, gens = _setup_project(tmp_path)
    cfg = cfgs["g1"]
    create_group(cfg, "grp", workers=["g1", "g2"])
    _publish_snapshot(cfg, runtimes["g1"], "g1", gens["g1"])
    _publish_snapshot(cfgs["g2"], runtimes["g2"], "g2", gens["g2"], visible_gpus=(0, 1))
    ordinary = submit(cfg, ["echo", "wide"], group="grp", requested_gpus=3, placement={"mode": "group"})
    target = submit(cfg, ["echo", "target"], group="grp", requested_gpus=2)
    competitor = submit(
        cfg, ["echo", "competitor"], requested_gpus=3, placement={"mode": "machines", "machines": ["g1"]}
    )
    assert arm_task_gather(cfg, target.task_id, "g1")["counts"]["accepted"] == 1
    target = summary.load_task(cfg, target.task_id)
    path = group_path(cfg.shared_root, "grp")
    record = read_json(path)
    record["group"]["worker_set"]["g1"].update(added_by_operation="addition", gpu_limit_gpus=2)
    atomic_replace(path, record)
    source = submission_path(cfg.shared_root, "addition")
    reads = []
    read = summary.read_json_limited
    visibility = summary.group_visibility

    def observe_read(path, *, max_bytes):
        reads.append((path, max_bytes))
        return read(path, max_bytes=max_bytes)

    def observe_visibility(*args, **kwargs):
        assert kwargs["should_request_repair"] is False
        return visibility(*args, **kwargs)

    monkeypatch.setattr(summary, "read_json_limited", observe_read)
    monkeypatch.setattr(summary, "group_visibility", observe_visibility)
    baseline = {}

    def diagnose(task):
        reads.clear()
        diag, _ = summary._diagnose_gather_and_external_vram(cfg, task, {}, None)
        assert reads.count((path, summary._MAX_GROUP_BYTES)) == 1
        assert reads == baseline.setdefault(task.task_id, reads.copy())
        return diag

    for state in ("preparing", "committed", "aborted"):
        proof = {"submission": {"operation_id": "addition", "state": state}}
        atomic_replace(source, proof)
        published = state == "committed"
        waits = diagnose(ordinary)["machine_waits"]
        assert [w["machine_name"] for w in waits] == (["g1", "g2"] if published else ["g2"])
        assert waits[-1]["c_structural"] == 2 and waits[-1]["group_gpu_limit"] is None
        target_diag = diagnose(target)
        assert target_diag["status"] == ("gather_target_runnable" if published else "gather_infeasible")
        assert target_diag["group_gpu_limit"] == (2 if published else None)
        held = diagnose(competitor)
        if published:
            assert waits[0]["group_gpu_limit"] == 2
            assert held["status"] == "held_by_gather"
        else:
            assert held is None
        assert read_json(source) == proof and read_json(path) == record


def test_worker_width_and_gather_hold_preserve_machine_order(tmp_path: Path) -> None:
    cfgs, runtimes, _, gens = _setup_project(tmp_path)
    cfg = cfgs["g1"]
    for machine in cfgs:
        _publish_snapshot(cfgs[machine], runtimes[machine], machine, gens[machine])
    create_group(cfg, "grp", workers=["g1", "g2"])
    task = submit(cfg, ["echo", "wide"], group="grp", requested_gpus=3, placement={"mode": "group"})
    target = submit(cfgs["g2"], ["echo", "target"], requested_gpus=4)
    assert arm_task_gather(cfgs["g2"], target.task_id, "g2")["counts"]["accepted"] == 1
    change_worker(cfg, "grp", "g1", "set", gpu_limit_gpus=2, has_gpu_limit=True)
    why = build_task_why(cfg, MachineRuntime(tmp_path / "observer"), task.task_id)
    diag = why["gather_diagnostics"]
    assert diag["status"] == "held_by_gather"
    assert [(w["machine_name"], w["reason"]) for w in diag["machine_waits"]] == [
        ("g1", "infeasible_width"),
        ("g2", "held_by_gather"),
    ]
    output = render(CliOutput(OutputKind.TASK_WHY, why), "human")
    assert "Wait (g1): infeasible_width" in output
    assert f"Gather Hold: machine g2 held by gather target {target.task_id}" in output
