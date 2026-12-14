"""Real-boundary Stage 2A tests for native ranked-queue-v1 `qexp queue`, plumbing, and Fork B+ CLI/observation."""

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
from qqtools.plugins.qexp.cli.output import CliOutput, OutputKind, render
from qqtools.plugins.qexp.cli.output.queue import render_queue, validate_queue
from qqtools.plugins.qexp.commands import plumbing as plumbing_commands
from qqtools.plugins.qexp.commands.group import create_group
from qqtools.plugins.qexp.commands.queue_view import SCHEDULING_MODEL, build_queue_view
from qqtools.plugins.qexp.commands.summary import build_ps_summary, build_task_why
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.layout import initialize_shared_root
from qqtools.plugins.qexp.machine_state import _write_machine_snapshots_locked
from qqtools.plugins.qexp.observer import inspect_task, list_tasks, list_tasks_page, top_view
from qqtools.plugins.qexp.runtime.observation.api import list_history_page
from qqtools.plugins.qexp.runtime.observation.projection import build_task_view
from qqtools.plugins.qexp.runtime.paths import task_path
from qqtools.plugins.qexp.runtime.project_format import UnsupportedFormatError
from qqtools.plugins.qexp.runtime.ready_v3 import write_dirty_marker
from qqtools.plugins.qexp.runtime.records import TaskRecord, TaskSpec, utc_now
from qqtools.plugins.qexp.runtime.store import atomic_replace
from qqtools.plugins.qexp.runtime.submission import submit_specs
from qqtools.plugins.qexp.runtime.task_queue_controls import move_tasks, pause_tasks, set_task_placement
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task
from qqtools.plugins.qexp.runtime.upgrade.ranked_queue_activation import activate_ranked_queue
from qqtools.plugins.qexp.task_list_fields import FIELD_HEADINGS, VIEWS, resolve_task_fields


def _tree_digest(root: Path) -> dict[str, tuple[int, str]]:
    """Capture every file/directory path, size, and SHA-256 digest under ``root``."""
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


def _setup_ranked_cluster(
    tmp_path: Path,
    machines: tuple[str, ...] = ("m1", "m2", "m3"),
) -> tuple[RootConfig, MachineRuntime, dict[str, RootConfig], dict[str, MachineRuntime]]:
    project_root = tmp_path / "proj"
    project_root.mkdir()
    shared_root = project_root / ".qexp"

    runtimes: dict[str, MachineRuntime] = {}
    cfgs: dict[str, RootConfig] = {}
    for idx, machine in enumerate(machines):
        rt_root = tmp_path / f"runtime-{machine}"
        rt_root.mkdir()
        rt = MachineRuntime(rt_root)
        initialize_agent_config(rt, machine)
        runtimes[machine] = rt
        cfg = RootConfig.from_canonical_paths(shared_root, project_root, machine, rt_root)
        if idx == 0:
            initialize_shared_root(cfg)
            activate_ranked_queue(cfg)
        register_project(rt, shared_root, machine)
        cfgs[machine] = cfg

    return cfgs[machines[0]], runtimes[machines[0]], cfgs, runtimes


def _publish_machine(
    cfg: RootConfig,
    *,
    visible: list[int],
    reserved: list[int],
    reservations: list[dict[str, Any]] | None = None,
    observed_at: str | None = None,
    observed_state: str = "running",
) -> None:
    stamp = observed_at or utc_now()
    _write_machine_snapshots_locked(
        cfg,
        instance_id=f"inst-{cfg.machine_name}",
        pid=12345,
        agent_mode="daemon",
        observed_state=observed_state,
        active_attempt_ids=[],
        visible_gpu_ids=visible,
        reserved_gpu_ids=reserved,
        heartbeat_interval_seconds=10.0,
        started_at=stamp,
        idle_since_at=None,
        reservation_summaries=reservations or [],
        gpu_policy={},
        observed_at=stamp,
    )


def test_native_ranked_queue_view_cli_first_fit_and_zero_side_effects(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real `commands/queue_view.py` + `cli/output/queue.py` + `cli/porcelain_handlers.py` on ranked-queue-v1."""
    cfg, runtime, cfgs, _runtimes = _setup_ranked_cluster(tmp_path, ("m1", "m2", "m3"))
    now_dt = datetime.now(timezone.utc).replace(microsecond=0)
    now_iso = now_dt.isoformat().replace("+00:00", "Z")

    # m1 has 2 free GPUs (0, 1 reserved; 2, 3 unreserved); m2 has 4 free GPUs; m3 has 4 free GPUs
    _publish_machine(cfgs["m1"], visible=[0, 1, 2, 3], reserved=[0, 1], observed_at=now_iso)
    _publish_machine(cfgs["m2"], visible=[0, 1, 2, 3], reserved=[], observed_at=now_iso)
    _publish_machine(cfgs["m3"], visible=[0, 1, 2, 3], reserved=[], observed_at=now_iso)

    create_group(cfg, "grp", workers=["m1", "m2", "m3"])

    submitted = submit_specs(
        cfg,
        [
            {
                "name": "wide-group",
                "command": ["echo", "wide"],
                "working_directory": str(tmp_path),
                "requested_gpus": 4,
            },
            {
                "name": "paused-mid",
                "command": ["echo", "paused"],
                "working_directory": str(tmp_path),
                "requested_gpus": 1,
            },
            {
                "name": "subset-fit",
                "command": ["echo", "subset"],
                "working_directory": str(tmp_path),
                "requested_gpus": 2,
            },
            {"name": "pinned-m1", "command": ["echo", "pin"], "working_directory": str(tmp_path), "requested_gpus": 1},
        ],
        group_name="grp",
    )
    t_wide, t_paused, t_subset, t_pin = [t.task_id for t in submitted]

    # Exercise real Fork B+ queue controls: group-pool, subset placement, pinned placement, pause, and move --front
    set_task_placement(cfg, [t_wide, t_paused], mode="group")
    assert set_task_placement(cfg, [t_subset], mode="machines", machines=["m1", "m2"])["counts"]["accepted"] == 1
    set_task_placement(cfg, [t_pin], mode="machines", machines=["m1"])
    assert load_task(cfg, t_pin).placement == {"mode": "machines", "machines": ["m1"]}
    assert pause_tasks(cfg, [t_paused])["counts"]["accepted"] == 1
    # Move t_wide to the very front (negative rank) so multi-rank negative + positive ordering is exercised
    assert move_tasks(cfg, [t_wide], position="front")["counts"]["accepted"] == 1

    rank_wide = load_task(cfg, t_wide).queue_rank
    rank_paused = load_task(cfg, t_paused).queue_rank
    rank_subset = load_task(cfg, t_subset).queue_rank
    rank_pin = load_task(cfg, t_pin).queue_rank
    assert rank_wide is not None and rank_paused is not None and rank_subset is not None and rank_pin is not None
    assert rank_wide < 0 < rank_paused < rank_subset < rank_pin

    project_before = _tree_digest(cfg.shared_root)
    runtime_before = _tree_digest(runtime.root)

    payload = build_queue_view(
        cfg,
        local_machine_name="m1",
        local_runtime_root=runtime.root,
        now=now_dt,
    )
    validate_queue(payload)
    assert payload["scheduling_model"] == SCHEDULING_MODEL == "ranked_queue_v1"
    assert "ranked-queue-v1" in payload["active_features"]
    assert payload["completeness"] == "complete"
    assert payload["summary"]["queued_tasks"] == 4
    assert payload["summary"]["paused_tasks"] == 1

    by_machine = {m["machine_name"]: m for m in payload["machines"]}
    # On m1 (only 2 unreserved GPUs):
    # - t_wide (4G, rank < 0) needs 4 GPUs (waiting_gpus), does NOT HoL-block narrower tasks!
    # - t_paused (1G) is task_paused
    # - t_subset (2G, subset [m1, m2]) FITS 2 GPUs -> selected as First-Fit observed_candidates["gpu"]!
    # - t_pin (1G, pinned [m1]) also fits, queued behind t_subset
    m1_waiting = by_machine["m1"]["waiting_candidates"]
    assert [c["task_id"] for c in m1_waiting] == [t_wide, t_paused, t_subset, t_pin]
    assert [c["queue_rank"] for c in m1_waiting] == [rank_wide, rank_paused, rank_subset, rank_pin]
    assert m1_waiting[0]["placement"] == {"mode": "group", "machines": []}
    assert m1_waiting[0]["reason"] == "waiting_gpus"
    assert m1_waiting[1]["paused"] is True
    assert m1_waiting[1]["reason"] == "task_paused"
    assert m1_waiting[2]["placement"] == {"mode": "machines", "machines": ["m1", "m2"]}
    assert m1_waiting[2]["reason"] == "first_observed_candidate"
    assert m1_waiting[3]["placement"] == {"mode": "machines", "machines": ["m1"]}
    assert m1_waiting[3]["reason"] == "queued"
    assert by_machine["m1"]["observed_candidates"]["gpu"]["task_id"] == t_subset

    # On m2 (4 unreserved GPUs): t_wide fits immediately; t_pin is excluded because it is pinned to m1
    m2_waiting = by_machine["m2"]["waiting_candidates"]
    assert [c["task_id"] for c in m2_waiting] == [t_wide, t_paused, t_subset]
    assert by_machine["m2"]["observed_candidates"]["gpu"]["task_id"] == t_wide

    # On m3 (4 unreserved GPUs): only group tasks (t_wide, t_paused) match; subset [m1, m2] and pin [m1] excluded
    m3_waiting = by_machine["m3"]["waiting_candidates"]
    assert [c["task_id"] for c in m3_waiting] == [t_wide, t_paused]

    # Responsive rendering across 120, 80, <70 columns, --details, and ASCII mode
    for width in (120, 80, 60):
        human = render_queue(payload, {"terminal_width": width, "color": False, "details": False})
        assert t_wide in human
        assert t_paused in human
        assert t_subset in human
        assert "paused" in human
    detailed_human = render_queue(payload, {"terminal_width": 120, "color": False, "details": True, "ascii": True})
    assert "ready_v3:" in detailed_human
    assert f"#{rank_wide}" in detailed_human

    # Real CLI invocation (`qexp queue --json`, `qexp queue`, and `qexp queue --watch` non-TTY single frame)
    capsys.readouterr()
    rc_json = entrypoint.main(
        ["--machine-runtime-root", str(runtime.root), "queue", "-p", str(cfg.project_root), "--json"]
    )
    assert rc_json == 0
    cli_json = json.loads(capsys.readouterr().out)
    assert cli_json["scheduling_model"] == "ranked_queue_v1"
    assert [c["task_id"] for c in cli_json["machines"][0]["waiting_candidates"]] == [
        t_wide,
        t_paused,
        t_subset,
        t_pin,
    ]

    monkeypatch.setenv("COLUMNS", "120")
    rc_human = entrypoint.main(["--machine-runtime-root", str(runtime.root), "queue", "-p", str(cfg.project_root)])
    assert rc_human == 0
    cli_human = capsys.readouterr().out
    assert "rank order (first-fit)" in cli_human
    assert t_subset in cli_human

    # Strict zero-side-effect proof across Project .qexp and MachineRuntime
    assert _tree_digest(cfg.shared_root) == project_before
    assert _tree_digest(runtime.root) == runtime_before


def test_unactivated_legacy_project_queue_view_fails_closed_with_unsupported_format(tmp_path: Path) -> None:
    """`build_queue_view` fails closed with UnsupportedFormatError if ranked-queue-v1 is not active."""
    project_root = tmp_path / "legacy-proj"
    project_root.mkdir()
    rt_root = tmp_path / "legacy-rt"
    rt_root.mkdir()
    rt = MachineRuntime(rt_root)
    initialize_agent_config(rt, "g1")
    cfg = RootConfig.from_canonical_paths(project_root / ".qexp", project_root, "g1", rt_root)
    initialize_shared_root(cfg)
    # Remove ranked-queue-v1 capability if present to simulate an un-activated cursor_v1 schema
    version_file = cfg.shared_root / "schema" / "version.json"
    doc = json.loads(version_file.read_text(encoding="utf-8"))
    doc["schema"]["required_capabilities"] = ["task-events-v1"]
    atomic_replace(version_file, doc)

    with pytest.raises(UnsupportedFormatError, match="ranked-queue-v1"):
        build_queue_view(cfg, local_machine_name="g1", local_runtime_root=rt.root)


def test_inspect_ready_index_and_summary_ps_why_against_real_ready_v3(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Real `commands/plumbing.py::inspect_ready_index` + `commands/summary.py` (`ps` / `why`) on ready_v3."""
    cfg, runtime, cfgs, _runtimes = _setup_ranked_cluster(tmp_path, ("m1", "m2"))
    create_group(cfg, "exp", workers=["m1", "m2"])

    submitted = submit_specs(
        cfg,
        [
            {"name": "job-a", "command": ["echo", "a"], "working_directory": str(tmp_path), "requested_gpus": 1},
            {"name": "job-b", "command": ["echo", "b"], "working_directory": str(tmp_path), "requested_gpus": 2},
        ],
        group_name="exp",
    )
    t_a, t_b = [t.task_id for t in submitted]
    set_task_placement(cfg, [t_a], mode="group")
    set_task_placement(cfg, [t_b], mode="machines", machines=["m1", "m2"])
    pause_tasks(cfg, [t_a])

    ready_report = plumbing_commands.inspect_ready_index(cfg, cursor_limit=20)
    assert ready_report["scheduling_model"] == "ranked_queue_v1"
    assert ready_report["healthy"] is True
    assert ready_report["ready_index"]["format"] == "ready_v3"
    assert ready_report["ready_index"]["state"] == "active"
    assert ready_report["ready_index"]["writer_capability"] == "ranked-queue-v1"
    assert ready_report["ready_index"]["dirty_marker_count"] == 0
    assert ready_report["rank_authority"]["state"] == "active"
    assert ready_report["total_buckets"] == 1  # t_a was retired when paused; t_b is in subset bucket
    assert ready_report["buckets"][0]["owner_key"] == "group.exp"
    assert str(ready_report["buckets"][0]["eligibility_key"]).startswith("subset.")
    assert ready_report["route_cursors"] == []

    # Verify CLI `qexp admin ready` renders cleanly through cli/output/plumbing.py
    capsys.readouterr()
    assert (
        entrypoint.main(["--machine-runtime-root", str(runtime.root), "admin", "ready", "-p", str(cfg.project_root)])
        == 0
    )
    admin_ready_out = capsys.readouterr().out
    assert "ranked-queue-v1" in admin_ready_out
    assert "Healthy: yes" in admin_ready_out

    # Verify `build_ps_summary` + `OutputKind.SUMMARY` surfaces Fork B+ placement, queue_rank, and paused
    ps_payload = build_ps_summary(runtime, cfg=cfg)
    ps_tasks = {row["task_id"]: row for row in ps_payload["projects"][0]["tasks"]}
    assert set(ps_tasks) == {t_a, t_b}
    assert "home_machine" not in ps_tasks[t_a]
    assert ps_tasks[t_a]["placement"] == {"mode": "group", "machines": []}
    assert ps_tasks[t_a]["paused"] is True
    assert type(ps_tasks[t_a]["queue_rank"]) is int
    assert ps_tasks[t_b]["placement"] == {"mode": "machines", "machines": ["m1", "m2"]}
    assert ps_tasks[t_b]["paused"] is False

    ps_human = render(CliOutput(OutputKind.SUMMARY, ps_payload, {"color": False, "terminal_width": 120}), "human")
    assert t_a in ps_human and "paused" in ps_human
    assert t_b in ps_human and "m1,m2" in ps_human

    # Verify `build_task_why` + `OutputKind.TASK_WHY` (compact and --details)
    why_payload = build_task_why(cfg, runtime, t_a)
    assert why_payload["ready_index"]["ready_index"]["format"] == "ready_v3"
    why_compact = render(CliOutput(OutputKind.TASK_WHY, why_payload, {"details": False, "color": False}), "human")
    assert "Placement: group" in why_compact
    assert "Paused:   yes" in why_compact
    why_details = render(CliOutput(OutputKind.TASK_WHY, why_payload, {"details": True, "color": False}), "human")
    assert "Queue rank:" in why_details
    assert "Ready index: active" in why_details

    # Dirty marker in ready_v3 makes inspect_ready_index report unhealthy + ready_v3_dirty_markers
    write_dirty_marker(cfg, task_ids=[t_b], old_bucket_keys=[], new_bucket_keys=[], expected_ready_gen={t_b: 1})
    dirty_report = plumbing_commands.inspect_ready_index(cfg, cursor_limit=20)
    assert dirty_report["healthy"] is False
    assert dirty_report["ready_index"]["dirty_marker_count"] == 1
    assert "ready_v3_dirty_markers" in dirty_report["ready_index"]["degraded_reasons"]


def test_fork_b_plus_observation_and_cli_outputs_on_active_and_historical_terminal_tasks(tmp_path: Path) -> None:
    """Real `build_task_view`, `task_list_fields`, `cli/output/task.py`, `task_list.py`, and `porcelain.py`."""
    cfg, runtime, _cfgs, _runtimes = _setup_ranked_cluster(tmp_path, ("m1", "m2"))
    create_group(cfg, "train", workers=["m1", "m2"])

    submitted = submit_specs(
        cfg,
        [
            {"name": "active-grp", "command": ["echo", "1"], "working_directory": str(tmp_path), "requested_gpus": 2},
            {"name": "paused-sub", "command": ["echo", "2"], "working_directory": str(tmp_path), "requested_gpus": 1},
        ],
        group_name="train",
    )
    t_active_id, t_paused_id = [t.task_id for t in submitted]
    set_task_placement(cfg, [t_active_id], mode="group")
    set_task_placement(cfg, [t_paused_id], mode="machines", machines=["m1", "m2"])
    pause_tasks(cfg, [t_paused_id])

    # Persist a historical legacy terminal TaskRecord on disk and decode it through load_task/TaskRecord.from_dict
    legacy_raw = TaskRecord.new_ranked(
        task_id="histterm0001",
        machine="m1",
        spec=TaskSpec(command=["python", "eval.py"], working_directory=str(tmp_path), requested_gpus=1),
        queue_rank=1,
        group_name="train",
        name="hist-eval",
    ).to_dict()
    legacy_raw["task"].pop("placement")
    legacy_raw["task"].pop("scheduling")
    legacy_raw["task"]["placement_policy"] = {
        "home_machine": "m1",
        "sharing_mode": "spillover",
        "fallback_constraint": ["m2"],
        "offer_after_seconds": None,
    }
    legacy_raw["task"]["placement_runtime"] = {
        "queue_scope": "home",
        "offer_eligible_at": None,
        "offer_clock_evidence": None,
    }
    legacy_raw["task"]["state"]["projection"] = "succeeded"
    legacy_raw["task"]["state"]["reason"] = "completed"
    # Publish to observation index while previous is None, then persist raw legacy JSON on disk
    # so every subsequent load_task / list_history_page / inspect_task decodes genuine legacy terminal JSON.
    save_task(cfg, TaskRecord.from_dict(legacy_raw))
    atomic_replace(task_path(cfg.shared_root, "histterm0001"), legacy_raw)
    decoded_hist = load_task(cfg, "histterm0001")

    assert decoded_hist.placement == {"mode": "machines", "machines": ["m1", "m2"]}
    assert decoded_hist.scheduling is None
    assert decoded_hist.queue_rank is None
    assert decoded_hist.is_paused is False

    # 1. Verify build_task_view on active, paused, and normalized historical terminal tasks
    active_view = build_task_view(load_task(cfg, t_active_id))
    paused_view = build_task_view(load_task(cfg, t_paused_id))
    hist_view = build_task_view(decoded_hist)

    for v in (active_view, paused_view, hist_view):
        assert "home_machine" not in v
        assert "queue_scope" not in v
        assert set(v["placement"]) == {"mode", "machines"}

    assert active_view["placement"] == {"mode": "group", "machines": []}
    assert type(active_view["queue_rank"]) is int
    assert active_view["paused"] is False

    assert paused_view["placement"] == {"mode": "machines", "machines": ["m1", "m2"]}
    assert type(paused_view["queue_rank"]) is int
    assert paused_view["paused"] is True

    assert hist_view["placement"] == {"mode": "machines", "machines": ["m1", "m2"]}
    assert hist_view["queue_rank"] is None
    assert hist_view["paused"] is False

    # 2. Verify task_list_fields registry & preset views
    assert "home" not in FIELD_HEADINGS
    assert "queue" not in FIELD_HEADINGS
    assert {"placement", "queue-rank", "paused"}.issubset(FIELD_HEADINGS)
    assert VIEWS["placement"] == ("task", "state", "requested-gpus", "placement", "queue-rank", "paused", "location")
    assert resolve_task_fields("placement", None) == (
        "task",
        "state",
        "requested-gpus",
        "placement",
        "queue-rank",
        "paused",
        "location",
    )

    # 3. Verify OutputKind.TASK_LIST and OutputKind.TASK_PAGE (default table + placement view)
    rows = list_tasks(cfg, limit=20)
    default_list_text = render(CliOutput(OutputKind.TASK_LIST, rows, {"color": False}), "human")
    assert "Placement" in default_list_text
    assert "Rank" in default_list_text
    assert "Paused" in default_list_text
    assert "group" in default_list_text
    assert "m1,m2" in default_list_text

    page = list_tasks_page(cfg, page_size=20, fields=resolve_task_fields("placement", None))
    placement_page_text = render(
        CliOutput(
            OutputKind.TASK_PAGE,
            page,
            {"fields": resolve_task_fields("placement", None), "view": "placement", "color": False},
        ),
        "human",
    )
    assert "Placement" in placement_page_text
    assert "Rank" in placement_page_text
    assert "Paused" in placement_page_text
    assert "yes" in placement_page_text

    # 4. Verify OutputKind.TASK_SHOW (compact & --details) on BOTH active/paused AND historical terminal tasks
    for tid in (t_active_id, t_paused_id, "histterm0001"):
        inspected = inspect_task(cfg, tid, machine_runtime=runtime)
        compact_show = render(CliOutput(OutputKind.TASK_SHOW, inspected, {"details": False, "color": False}), "human")
        details_show = render(CliOutput(OutputKind.TASK_SHOW, inspected, {"details": True, "color": False}), "human")
        assert tid in compact_show
        assert "Queue rank:" not in compact_show
        assert "Placement:" in details_show
        assert "Paused:" in details_show

    # 5. Verify OutputKind.HISTORY and OutputKind.TASK_WHY on normalized historical terminal task
    history_page = list_history_page(cfg, page_size=10)
    history_text = render(CliOutput(OutputKind.HISTORY, history_page, {"color": False, "terminal_width": 120}), "human")
    assert "histterm0001" in history_text
    assert "m1,m2" in history_text

    hist_why = build_task_why(cfg, runtime, "histterm0001")
    hist_why_text = render(CliOutput(OutputKind.TASK_WHY, hist_why, {"details": True, "color": False}), "human")
    assert "histterm0001" in hist_why_text
    assert "Placement: m1,m2" in hist_why_text


def test_top_view_filters_accurately_across_pinned_subset_and_group_ranked_tasks(tmp_path: Path) -> None:
    """Real `observer.py::top_view` filtering across pinned, subset (`["m1", "m2"]`), and group tasks."""
    cfg_m1, _rt, cfgs, _runtimes = _setup_ranked_cluster(tmp_path, ("m1", "m2", "m3"))
    # Group `grp12` includes m1 and m2, NOT m3
    create_group(cfg_m1, "grp12", workers=["m1", "m2"])
    # Standalone ungrouped task pinned to m1, plus grouped tasks for group-pool, subset [m1, m2], and pinned [m2]
    t_standalone_m1 = submit_specs(
        cfgs["m1"],
        [{"name": "standalone-m1", "command": ["echo", "s1"], "working_directory": str(tmp_path), "requested_gpus": 1}],
    )[0].task_id
    t_standalone_m3 = submit_specs(
        cfgs["m3"],
        [{"name": "standalone-m3", "command": ["echo", "s3"], "working_directory": str(tmp_path), "requested_gpus": 1}],
    )[0].task_id

    grp_tasks = submit_specs(
        cfg_m1,
        [
            {"name": "grp-pool", "command": ["echo", "gp"], "working_directory": str(tmp_path), "requested_gpus": 1},
            {"name": "grp-sub12", "command": ["echo", "sub"], "working_directory": str(tmp_path), "requested_gpus": 1},
            {"name": "grp-pin2", "command": ["echo", "p2"], "working_directory": str(tmp_path), "requested_gpus": 1},
        ],
        group_name="grp12",
    )
    t_group_pool, t_subset_12, t_pin_m2 = [t.task_id for t in grp_tasks]
    set_task_placement(cfg_m1, [t_group_pool], mode="group")
    set_task_placement(cfg_m1, [t_subset_12], mode="machines", machines=["m1", "m2"])
    set_task_placement(cfg_m1, [t_pin_m2], mode="machines", machines=["m2"])

    top_m1 = {t["task_id"] for t in top_view(cfgs["m1"])["tasks"]}
    top_m2 = {t["task_id"] for t in top_view(cfgs["m2"])["tasks"]}
    top_m3 = {t["task_id"] for t in top_view(cfgs["m3"])["tasks"]}
    top_all = {t["task_id"] for t in top_view(cfgs["m3"], all_machines=True)["tasks"]}

    assert top_m1 == {t_standalone_m1, t_group_pool, t_subset_12}
    assert top_m2 == {t_group_pool, t_subset_12, t_pin_m2}
    assert top_m3 == {t_standalone_m3}
    assert top_all == {t_standalone_m1, t_standalone_m3, t_group_pool, t_subset_12, t_pin_m2}


def test_ranked_queue_view_dependencies_cpu_lane_group_filter_and_approach_a_rank_guard(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Real `qexp queue` coverage for dependency_waiting, CPU lane, --group external blockers, --worker, and --watch."""
    cfg, runtime, cfgs, _runtimes = _setup_ranked_cluster(tmp_path, ("m1", "m2"))
    now_dt = datetime.now(timezone.utc).replace(microsecond=0)
    now_iso = now_dt.isoformat().replace("+00:00", "Z")
    _publish_machine(cfgs["m1"], visible=[0, 1], reserved=[0, 1], observed_at=now_iso)
    _publish_machine(cfgs["m2"], visible=[0, 1], reserved=[0, 1], observed_at=now_iso)

    create_group(cfg, "alpha", workers=["m1", "m2"])
    create_group(cfg, "beta", workers=["m1", "m2"])

    t_alpha = submit_specs(
        cfg,
        [{"name": "alpha-lead", "command": ["echo", "a"], "working_directory": str(tmp_path), "requested_gpus": 1}],
        group_name="alpha",
    )[0].task_id
    set_task_placement(cfg, [t_alpha], mode="group")

    beta_tasks = submit_specs(
        cfg,
        [
            {"name": "beta-shared", "command": ["echo", "b1"], "working_directory": str(tmp_path), "requested_gpus": 1},
            {
                "name": "beta-dep",
                "command": ["echo", "b2"],
                "working_directory": str(tmp_path),
                "requested_gpus": 1,
                "depends_on_task_ids": [t_alpha],
            },
            {
                "name": "beta-cpu",
                "command": ["echo", "cpu"],
                "working_directory": str(tmp_path),
                "requested_gpus": 0,
                "requested_cpus": 2,
                "lane": "cpu",
            },
        ],
        group_name="beta",
    )
    t_beta_shared, t_beta_dep, t_beta_cpu = [t.task_id for t in beta_tasks]
    set_task_placement(cfg, [t_beta_shared, t_beta_dep, t_beta_cpu], mode="group")

    # Filtered by --group beta: alpha-lead has earlier queue_rank and surfaces as external_blockers!
    beta_view = build_queue_view(
        cfg,
        group="beta",
        local_machine_name="m1",
        local_runtime_root=runtime.root,
        now=now_dt,
    )
    validate_queue(beta_view)
    assert [b["task_id"] for b in beta_view["machines"][0]["external_blockers"]] == [t_alpha]
    assert [d["task_id"] for d in beta_view["dependency_waiting"]] == [t_beta_dep]
    assert beta_view["dependency_waiting"][0]["placement"] == {"mode": "group", "machines": []}
    assert [c["task_id"] for c in beta_view["cpu_waiting"]] == [t_beta_cpu]

    # Approach A shared-track collapse renders Shared section when both machines share identical suffix order
    collapsed_human = render_queue(
        beta_view,
        {"terminal_width": 120, "color": False, "details": False, "ascii": False},
    )
    assert "Shared · m1, m2 (one machine may claim each; ordered by queue rank)" in collapsed_human
    assert "Waiting on dependencies" in collapsed_human
    assert "CPU" in collapsed_human

    # If a machine-pinned GPU task sits AFTER a shared task in queue_rank on m1, Approach A disables collapse
    # so rank order is never misrepresented!
    t_beta_pin_after = submit_specs(
        cfg,
        [{"name": "beta-pin-late", "command": ["echo", "p"], "working_directory": str(tmp_path), "requested_gpus": 1}],
        group_name="beta",
    )[0].task_id
    set_task_placement(cfg, [t_beta_pin_after], mode="machines", machines=["m1"])
    uncollapsed_view = build_queue_view(
        cfg,
        group="beta",
        local_machine_name="m1",
        local_runtime_root=runtime.root,
        now=now_dt,
    )
    uncollapsed_human = render_queue(
        uncollapsed_view,
        {"terminal_width": 120, "color": False, "details": False, "ascii": False},
    )
    assert "Shared · m1, m2" not in uncollapsed_human

    # `qexp queue --watch --worker m1` renders frame and exits 130 cleanly on Ctrl-C
    from qqtools.plugins.qexp.cli import porcelain_handlers

    orig_sleep = porcelain_handlers.time.sleep
    porcelain_handlers.time.sleep = lambda _sec: (_ for _ in ()).throw(KeyboardInterrupt())
    try:
        capsys.readouterr()
        rc_watch = entrypoint.main(
            [
                "--machine-runtime-root",
                str(runtime.root),
                "queue",
                "-p",
                str(cfg.project_root),
                "--watch",
                "--worker",
                "m1",
            ]
        )
    finally:
        porcelain_handlers.time.sleep = orig_sleep
    assert rc_watch == 130
    watch_out = capsys.readouterr().out
    assert t_alpha in watch_out
