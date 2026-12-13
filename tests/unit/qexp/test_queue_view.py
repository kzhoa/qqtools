"""Unit tests for the strictly zero-side-effect `qexp queue` observation engine."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.agent.config import initialize_agent_config
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.project_admin import register_project
from qqtools.plugins.qexp.agent.project_io.handlers.scheduler_ops import _scheduler_observe
from qqtools.plugins.qexp.agent.project_io.protocol.records import ProjectIORequest
from qqtools.plugins.qexp.commands.group import change_worker, create_group, group_control
from qqtools.plugins.qexp.commands.queue_view import QueueFilterError, QueueObservationBudget, build_queue_view
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.layout import initialize_shared_root
from qqtools.plugins.qexp.machine_state import _write_machine_snapshots_locked
from qqtools.plugins.qexp.runtime.paths import local_paths, shared_paths, submission_path
from qqtools.plugins.qexp.runtime.project_format import project_id as compute_project_id
from qqtools.plugins.qexp.runtime.ready.traversal import ReadyCursor, _cursor_path, _write_ready_cursor_locked
from qqtools.plugins.qexp.runtime.records import utc_now
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.submission import submit_specs
from qqtools.plugins.qexp.runtime.submission_control import SUBMISSION_SOURCE_LIMIT, control_paths, record_path


def _tree_digest(root: Path) -> dict[str, tuple[int, str]]:
    """Capture every file path, size, and SHA-256 digest under ``root``."""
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


def _setup_project(
    tmp_path: Path,
    machines: tuple[str, ...] = ("g1", "g2"),
) -> tuple[RootConfig, MachineRuntime, dict[str, RootConfig]]:
    project_root = tmp_path / "proj"
    project_root.mkdir()
    runtime_root = tmp_path / "runtime"
    runtime_root.mkdir()
    runtime = MachineRuntime(runtime_root)
    initialize_agent_config(runtime, machines[0])
    shared_root = project_root / ".qexp"
    initialize_shared_root(RootConfig.from_canonical_paths(shared_root, project_root, machines[0], runtime_root))
    cfgs: dict[str, RootConfig] = {}
    for idx, m in enumerate(machines):
        if idx == 0:
            m_rt = runtime
        else:
            m_rt_root = tmp_path / f"runtime-{m}"
            m_rt_root.mkdir()
            m_rt = MachineRuntime(m_rt_root)
            initialize_agent_config(m_rt, m)
        register_project(m_rt, shared_root, m)
        cfgs[m] = RootConfig.from_canonical_paths(shared_root, project_root, m, m_rt.root)
    return cfgs[machines[0]], runtime, cfgs


def _publish_machine(
    cfg: RootConfig,
    *,
    visible: list[int],
    reserved: list[int],
    reservations: list[dict[str, Any]] | None = None,
    observed_at: str | None = None,
    observed_state: str = "running",
    gpu_policy: dict[str, Any] | None = None,
    heartbeat_interval: float = 10.0,
) -> None:
    _write_machine_snapshots_locked(
        cfg,
        instance_id=f"inst-{cfg.machine_name}",
        pid=12345,
        agent_mode="daemon",
        observed_state=observed_state,
        active_attempt_ids=[],
        visible_gpu_ids=visible,
        reserved_gpu_ids=reserved,
        heartbeat_interval_seconds=heartbeat_interval,
        started_at=observed_at or utc_now(),
        idle_since_at=None,
        reservation_summaries=reservations or [],
        gpu_policy=gpu_policy or {},
        observed_at=observed_at or utc_now(),
    )


def _submit_one(
    cfg: RootConfig,
    *,
    name: str,
    gpus: int = 1,
    cpus: int | None = None,
    group: str | None = None,
    home_machine: str | None = None,
    sharing_mode: str = "private",
    offer_after_seconds: int | None = None,
    depends_on: list[str] | None = None,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "name": name,
        "command": ["python", "train.py"],
        "requested_gpus": gpus,
        "home_machine": home_machine or cfg.machine_name,
        "sharing_mode": sharing_mode,
    }
    if cpus is not None:
        item["requested_cpus"] = cpus
    if group is not None:
        item["group"] = group
    if offer_after_seconds is not None:
        item["offer_after_seconds"] = offer_after_seconds
    if depends_on:
        item["depends_on_task_ids"] = depends_on
    result = submit_specs(cfg, [item], group_name=group)
    task = result[0]
    return {"task_id": task.task_id, "submission_operation_id": task.submission_operation_id}


def test_p0_zero_mutation_proof_with_damaged_receipt_missing_locks_and_expired_cpu_provisional(tmp_path: Path) -> None:
    """P0: qexp queue creates, modifies, or deletes ZERO files in Project .qexp and MachineRuntime."""
    cfg, runtime, cfgs = _setup_project(tmp_path, ("g1",))
    now_dt = datetime.now(timezone.utc)
    now_iso = now_dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")
    _publish_machine(cfg, visible=[0, 1, 2, 3], reserved=[], observed_at=now_iso)

    task = _submit_one(cfg, name="big-sub", gpus=2, home_machine="g1")
    op_id = task["submission_operation_id"]

    # (a) Make the Submission source exceed SUBMISSION_SOURCE_LIMIT with a VALID top-level
    # active control state and NO receipt, so read_submission_state(..., should_request_repair=True)
    # reaches the missing-receipt branch and invokes request_repair().
    sub_file = submission_path(cfg.shared_root, op_id)
    sub_doc = read_json(sub_file)
    sub_doc["padding"] = "x" * (SUBMISSION_SOURCE_LIMIT + 1024)
    atomic_replace(sub_file, sub_doc)
    ctrl_state = control_paths(cfg)["state"]
    ctrl_state.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(
        ctrl_state,
        {"version": 1, "root": str(cfg.shared_root), "state": "active", "cursor": None},
    )
    receipt_file = record_path(cfg, op_id)
    if receipt_file.exists():
        receipt_file.unlink()

    # Prove the fixture actually reaches request_repair() when repair is enabled.
    from unittest import mock

    from qqtools.plugins.qexp.cli.entrypoint import main as cli_main
    from qqtools.plugins.qexp.runtime.submission_control import SubmissionControlUnavailable, read_submission_state

    with mock.patch("qqtools.plugins.qexp.runtime.submission_control.request_repair") as repair_spy:
        with pytest.raises(SubmissionControlUnavailable):
            read_submission_state(cfg, op_id, should_request_repair=True)
        assert repair_spy.call_count == 1

    # (b) Remove lock files in Project and MachineRuntime.
    lpaths = local_paths(runtime.root)
    for lock_dir in (shared_paths(cfg.shared_root)["ready_locks"], lpaths["locks"]):
        if lock_dir.is_dir():
            for f in lock_dir.glob("*.lock"):
                f.unlink()

    # (c) Add an expired local CPU provisional reservation AND ensure cpu_policy.json is absent.
    lpaths["cpu_provisional"].mkdir(parents=True, exist_ok=True)
    if lpaths["cpu_policy"].exists():
        lpaths["cpu_policy"].unlink()
    expired_iso = (now_dt - timedelta(seconds=120)).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    atomic_replace(
        lpaths["cpu_provisional"] / "res-expired.json",
        {
            "reservation": {
                "reservation_id": "res-expired",
                "state": "provisional",
                "cpu_slots": 4,
                "expires_at": expired_iso,
            }
        },
    )

    project_before = _tree_digest(cfg.shared_root)
    runtime_before = _tree_digest(runtime.root)

    with mock.patch(
        "qqtools.plugins.qexp.runtime.submission_control.request_repair",
        side_effect=AssertionError("request_repair must never be called by qexp queue"),
    ):
        payload = build_queue_view(
            cfg,
            local_machine_name="g1",
            local_runtime_root=runtime.root,
            now=now_dt,
        )
        assert (
            cli_main(["--machine-runtime-root", str(runtime.root), "queue", "-p", str(cfg.project_root), "--json"]) == 0
        )

    project_after = _tree_digest(cfg.shared_root)
    runtime_after = _tree_digest(runtime.root)

    assert project_after == project_before, "Project .qexp was mutated by qexp queue!"
    assert runtime_after == runtime_before, "MachineRuntime was mutated by qexp queue!"
    # Expired provisional reservation was filtered out in-memory, and absent cpu_policy defaulted to 0.
    assert payload["machines"][0]["cpu_lane"] == {"observable": True, "capacity_slots": 0, "reserved_slots": 0}


def test_cursor_differential_against_real_scheduler_observe(tmp_path: Path) -> None:
    """Differential test comparing observed_candidates['gpu'] against real _scheduler_observe."""
    cfg, runtime, cfgs = _setup_project(tmp_path, ("g1", "g2"))
    now_dt = datetime.now(timezone.utc)
    now_iso = now_dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")
    _publish_machine(cfg, visible=[0, 1, 2, 3], reserved=[0, 1], observed_at=now_iso)
    _publish_machine(cfgs["g2"], visible=[0, 1, 2, 3], reserved=[], observed_at=now_iso)

    create_group(cfg, "grp", workers=["g1", "g2"])
    t1 = _submit_one(cfg, name="t1", gpus=4, group="grp", home_machine="g1")  # 4G HoL on home
    t2 = _submit_one(cfg, name="t2", gpus=2, group="grp", home_machine="g1")
    t_shared = _submit_one(
        cfg, name="t_shared", gpus=2, group="grp", home_machine="g2", sharing_mode="spillover", offer_after_seconds=0
    )
    from qqtools.plugins.qexp.runtime.availability.transitions import (
        AvailabilityTransitionRequest,
        apply_availability_transition,
    )

    apply_availability_transition(
        cfgs["g2"],
        AvailabilityTransitionRequest(task_id=t_shared["task_id"], action="share_now"),
    )

    proj_id = compute_project_id(cfg.shared_root)
    ns = f"scheduler-{proj_id}-primary-gpu"

    def _run_real_observe() -> str | None:
        req = ProjectIORequest(
            protocol_version=1,
            request_id="c" * 32,
            operation_kind="scheduler_observe",
            project_id=proj_id,
            canonical_shared_root=str(cfg.shared_root),
            registration_generation="gen-1",
            executor_epoch="b" * 32,
            runtime_id="a" * 64,
            registry_revision=1,
            source_revisions={},
            provisional_offer_id=None,
            prepared_at=now_iso,
            parameters={
                "machine_name": "g1",
                "lane": "gpu",
                "admission_role": "primary",
                "cursor_namespace": ns,
            },
        )
        res = _scheduler_observe(req, runtime.root)
        return res["candidate"]["task_id"] if res.get("candidate") else None

    # Case 1: home HoL t1 (4G) blocks shared t_shared (2G)
    real_id = _run_real_observe()
    view = build_queue_view(cfg, local_machine_name="g1", local_runtime_root=runtime.root, now=now_dt)
    assert real_id == t1["task_id"]
    assert view["machines"][0]["observed_candidates"]["gpu"]["task_id"] == real_id
    assert view["machines"][0]["observed_candidates"]["gpu"]["reason"] == "hol_waiting_gpus"

    # Case 2: cursor mid-partition (after t1) -> observes t2
    from qqtools.plugins.qexp.runtime.ready import routes as ready_routes

    cat_path = ready_routes.catalog_path(cfg.shared_root, ready_routes.route_key("home", "g1"), 0)
    part_name = read_json(cat_path)["ready_catalog"]["partitions"][0]
    part_file = ready_routes.partition_record_path(cfg.shared_root, "home", "g1", part_name)
    part_doc = read_json(part_file)["ready_partition"]
    t1_slot = next(s for s in part_doc["slots"] if s.startswith(t1["task_id"]))
    _write_ready_cursor_locked(
        cfg,
        ReadyCursor(ns, "g1", "home", 0, part_doc["partition"], t1_slot, 1),
    )
    real_id_2 = _run_real_observe()
    view_2 = build_queue_view(cfg, local_machine_name="g1", local_runtime_root=runtime.root, now=now_dt)
    assert real_id_2 == t2["task_id"]
    assert view_2["machines"][0]["observed_candidates"]["gpu"]["task_id"] == real_id_2

    # Case 3: cursor at route tail (after t2) -> home wraps, observes shared t_shared!
    t2_slot = next(s for s in part_doc["slots"] if s.startswith(t2["task_id"]))
    _write_ready_cursor_locked(
        cfg,
        ReadyCursor(ns, "g1", "home", 0, part_doc["partition"], t2_slot, 2),
    )
    real_id_3 = _run_real_observe()
    view_3 = build_queue_view(cfg, local_machine_name="g1", local_runtime_root=runtime.root, now=now_dt)
    assert real_id_3 == t_shared["task_id"]
    assert view_3["machines"][0]["observed_candidates"]["gpu"]["task_id"] == real_id_3
    # Ring wrap still discovers t1 & t2 in waiting_candidates with wrapped=True,
    # AND wrapped home HoL t1 must NOT falsely block observed shared candidate t_shared!
    waiting_by_id = {c["task_id"]: c for c in view_3["machines"][0]["waiting_candidates"]}
    assert waiting_by_id[t1["task_id"]]["wrapped"] is True
    assert waiting_by_id[t2["task_id"]]["wrapped"] is True
    assert waiting_by_id[t_shared["task_id"]]["reason"] == "first_observed_candidate"
    assert waiting_by_id[t_shared["task_id"]]["blocked_by_task_id"] is None

    # Case 4: group paused -> candidate_unresolved -> observed_candidate is None
    group_control(cfg, "grp", "pause")
    _cursor_path(cfg.shared_root, ns, "g1", "home").unlink(missing_ok=True)
    real_id_4 = _run_real_observe()
    view_4 = build_queue_view(cfg, local_machine_name="g1", local_runtime_root=runtime.root, now=now_dt)
    assert real_id_4 is None
    assert view_4["machines"][0]["observed_candidates"]["gpu"] is None
    assert any(c["reason"] == "group_paused" for c in view_4["machines"][0]["waiting_candidates"])


def test_gpu_slot_states_fidelity_and_external_vram_skip_busy(tmp_path: Path) -> None:
    """Verify non-contiguous slots, other-proj vs unattributed, claiming, draining, and external_vram skip-busy."""
    cfg, runtime, cfgs = _setup_project(tmp_path, ("g1", "g2"))
    now_dt = datetime.now(timezone.utc)
    now_iso = now_dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")
    proj_id = compute_project_id(cfg.shared_root)

    t_wait = _submit_one(cfg, name="WaitExt", gpus=2, home_machine="g1")
    t_a = _submit_one(cfg, name="TaskA", gpus=2, home_machine="g1")
    t_b = _submit_one(cfg, name="TaskB", gpus=1, home_machine="g1")
    t_claim = _submit_one(cfg, name="TaskClaim", gpus=1, home_machine="g1")

    # g1: GPUs 0,2 active TaskA (non-contiguous); GPU 1 active TaskB; GPU 3 provisional TaskClaim;
    # GPU 4 reserved_other_project (consistent snapshot); GPU 5 draining (reserved & not visible);
    # GPU 6 unreserved_external_vram (skip-busy); GPU 7 unreserved.
    _publish_machine(
        cfg,
        visible=[0, 1, 2, 3, 4, 6, 7],
        reserved=[0, 1, 2, 3, 4, 5],
        reservations=[
            {
                "reservation_id": "res-a",
                "project_id": proj_id,
                "task_id": t_a["task_id"],
                "attempt_id": f"{t_a['task_id']}-attempt-1",
                "gpu_ids": [0, 2],
                "state": "active",
            },
            {
                "reservation_id": "res-b",
                "project_id": proj_id,
                "task_id": t_b["task_id"],
                "attempt_id": f"{t_b['task_id']}-attempt-1",
                "gpu_ids": [1],
                "state": "active",
            },
            {
                "reservation_id": "res-c",
                "project_id": proj_id,
                "task_id": t_claim["task_id"],
                "attempt_id": f"{t_claim['task_id']}-attempt-1",
                "gpu_ids": [3],
                "state": "provisional",
            },
        ],
        gpu_policy={
            "draining_gpu_ids": [5],
            "external_vram": {
                "status": "available",
                "policy": "skip-busy",
                "threshold_mib": 1024,
                "gpus": {"6": {"gpu_id": 6, "external_vram_mib": 4096, "busy": True}},
            },
        },
        observed_at=now_iso,
    )

    # g2: mismatched gpu.json vs summary.json timestamps -> reserved_unattributed
    _publish_machine(cfgs["g2"], visible=[0, 1], reserved=[0], observed_at=now_iso)
    g2_summary_path = shared_paths(cfg.shared_root)["machines"] / "g2" / "state" / "summary.json"
    g2_sum = read_json(g2_summary_path)
    g2_sum["summary"]["observed_at"] = "2020-01-01T00:00:00Z"
    atomic_replace(g2_summary_path, g2_sum)

    payload = build_queue_view(cfg, local_machine_name="g1", local_runtime_root=runtime.root, now=now_dt)
    g1_slots = {s["gpu_id"]: s["state"] for s in payload["machines"][0]["gpu_slots"]}
    assert g1_slots == {
        0: "reserved_this_project",
        1: "reserved_this_project",
        2: "reserved_this_project",
        3: "claiming_this_project",
        4: "reserved_other_project",
        5: "draining",
        6: "unreserved_external_vram",
        7: "unreserved",
    }
    # draining GPU 5 is counted separately from reserved_visible_gpus (5 visible reserved on g1 + 1 on g2 = 6).
    assert payload["summary"]["draining_gpus"] == 1
    assert payload["summary"]["reserved_visible_gpus"] == 6
    # WaitExt needs 2 GPUs; 2 unreserved (6, 7) but GPU 6 excluded by skip-busy -> external_vram_hold!
    wait_cand = next(c for c in payload["machines"][0]["waiting_candidates"] if c["task_id"] == t_wait["task_id"])
    assert wait_cand["fit"] == "external_vram_hold"
    assert wait_cand["reason"] == "external_vram_hold"

    g2_slots = {s["gpu_id"]: s["state"] for s in payload["machines"][1]["gpu_slots"]}
    assert g2_slots[0] == "reserved_unattributed"
    assert g2_slots[1] == "unreserved"


def test_stale_machine_budget_exhaustion_unsupported_model_and_group_blockers(tmp_path: Path) -> None:
    """Verify stale machines, shared budget exhaustion, unsupported model, and --group external blockers."""
    cfg, runtime, cfgs = _setup_project(tmp_path, ("g1", "g2"))
    now_dt = datetime.now(timezone.utc)
    now_iso = now_dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")
    stale_iso = (now_dt - timedelta(seconds=600)).replace(microsecond=0).isoformat().replace("+00:00", "Z")

    _publish_machine(cfg, visible=[0, 1, 2, 3], reserved=[0, 1], observed_at=now_iso)
    _publish_machine(cfgs["g2"], visible=[0, 1, 2, 3], reserved=[], observed_at=stale_iso)

    create_group(cfg, "grp-a", workers=["g1"])
    change_worker(cfg, "grp-a", "g1", "set", gpu_limit_gpus=2, has_gpu_limit=True)
    create_group(cfg, "grp-b", workers=["g1"])

    t_ext = _submit_one(cfg, name="ext-hol", gpus=4, group="grp-b", home_machine="g1")
    t_infeas = _submit_one(cfg, name="too-wide", gpus=3, group="grp-a", home_machine="g1")
    t_ok = _submit_one(cfg, name="target", gpus=2, group="grp-a", home_machine="g1")

    # 1. Stale machine never inflates unreserved_gpus
    view = build_queue_view(cfg, group="grp-a", local_machine_name="g1", local_runtime_root=runtime.root, now=now_dt)
    assert view["summary"]["stale_machine_count"] == 1
    assert view["summary"]["unknown_gpus"] == 4
    assert view["summary"]["unreserved_gpus"] == 2  # only g1's 2 unreserved, NOT g2's 4 stale!
    # --group grp-a surfaces higher-priority external candidate ext-hol
    assert any(b["task_id"] == t_ext["task_id"] for b in view["machines"][0]["external_blockers"])
    # infeasible_width (3 > gpu_limit_gpus=2) checked before group_gpu_limit
    infeas = next(c for c in view["machines"][0]["waiting_candidates"] if c["task_id"] == t_infeas["task_id"])
    assert infeas["reason"] == "infeasible_width"
    assert any(c["task_id"] == t_ok["task_id"] for c in view["machines"][0]["waiting_candidates"])

    # When grp-a holds 1 active GPU (limit 2), t_ok (needs 2) reports group_gpu_limit with used/limit counts.
    _publish_machine(
        cfg,
        visible=[0, 1, 2, 3],
        reserved=[0],
        reservations=[
            {
                "reservation_id": "res-grp-a",
                "project_id": compute_project_id(cfg.shared_root),
                "task_id": "running-grp-a",
                "group_name": "grp-a",
                "gpu_ids": [0],
                "state": "active",
            }
        ],
        observed_at=now_iso,
    )
    view_gl = build_queue_view(cfg, group="grp-a", local_machine_name="g1", local_runtime_root=runtime.root, now=now_dt)
    tok_gl = next(c for c in view_gl["machines"][0]["waiting_candidates"] if c["task_id"] == t_ok["task_id"])
    assert tok_gl["reason"] == "group_gpu_limit"
    assert tok_gl["group_used_gpus"] == 1
    assert tok_gl["gpu_limit_gpus"] == 2
    _publish_machine(cfg, visible=[0, 1, 2, 3], reserved=[0, 1], observed_at=now_iso)

    # 2. Unknown --worker and --group raise QueueFilterError
    with pytest.raises(QueueFilterError) as w_err:
        build_queue_view(cfg, worker="g99", now=now_dt)
    assert w_err.value.code == "unknown_worker"
    assert "g1" in str(w_err.value)

    with pytest.raises(QueueFilterError) as g_err:
        build_queue_view(cfg, group="no-such-group", now=now_dt)
    assert g_err.value.code == "unknown_group"

    # 3. Budget exhaustion returns completeness == "partial"
    for budget_kwargs, expected_reason in (
        ({"max_file_reads": 2}, "file_reads"),
        ({"max_total_bytes": 64}, "bytes"),
        ({"wall_budget_ms": 0}, "wall_time"),
    ):
        b = QueueObservationBudget(**budget_kwargs)
        partial_view = build_queue_view(cfg, budget=b, now=now_dt)
        assert partial_view["completeness"] == "partial"
        assert partial_view["observation_budget"]["exhausted_reason"] == expected_reason

    # 4. Unknown scheduling_model (including ranked-queue-v1 capability in schema/version.json)
    # returns completeness == "unsupported" and summary == None rather than fabricating cursor_v1 counts.
    schema_file = cfg.shared_root / "schema" / "version.json"
    orig_schema = json.loads(schema_file.read_text(encoding="utf-8"))
    ranked_schema = json.loads(json.dumps(orig_schema))
    ranked_schema["schema"]["required_capabilities"] = ["task-events-v1", "ranked-queue-v1"]
    atomic_replace(schema_file, ranked_schema)
    ranked_unsup = build_queue_view(cfg, now=now_dt)
    assert ranked_unsup["completeness"] == "unsupported"
    assert ranked_unsup["summary"] is None
    assert ranked_unsup["scheduling_model"] == "ranked_queue_v1"
    assert ranked_unsup["active_features"] == ["ranked-queue-v1"]
    atomic_replace(schema_file, orig_schema)

    sched_path = cfg.shared_root / "project" / "scheduling.json"
    atomic_replace(sched_path, {"scheduling": {"model": "future_model_v99"}})
    unsup = build_queue_view(cfg, now=now_dt)
    assert unsup["completeness"] == "unsupported"
    assert unsup["summary"] is None
    assert unsup["scheduling_model"] == "future_model_v99"


def test_steady_state_gpu_freshness_and_released_gpu_not_overridden_by_stale_summary(tmp_path: Path) -> None:
    """Regression (#9/#10 Finding 1): unchanged gpu.json stays fresh under fresh heartbeat; stale summary cannot override released GPU."""
    cfg, runtime, _ = _setup_project(tmp_path, ("g1",))
    now_dt = datetime.now(timezone.utc)
    now_iso = now_dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")
    old_iso = (now_dt - timedelta(seconds=600)).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    proj_id = compute_project_id(cfg.shared_root)

    t1 = _submit_one(cfg, name="steady-task", gpus=1, home_machine="g1")
    _publish_machine(
        cfg,
        visible=[0, 1],
        reserved=[0],
        reservations=[
            {
                "reservation_id": "res-old",
                "project_id": proj_id,
                "task_id": t1["task_id"],
                "attempt_id": f"{t1['task_id']}-attempt-1",
                "gpu_ids": [0],
                "state": "active",
            }
        ],
        observed_at=now_iso,
    )
    # Age gpu.json & summary.json observed_at past 3 * heartbeat_interval while agent.json heartbeat stays fresh.
    state_dir = shared_paths(cfg.shared_root)["machines"] / "g1" / "state"
    for fname, section in (("gpu.json", "gpu"), ("summary.json", "summary")):
        doc = read_json(state_dir / fname)
        doc[section]["observed_at"] = old_iso
        atomic_replace(state_dir / fname, doc)

    view = build_queue_view(cfg, local_machine_name="g1", local_runtime_root=runtime.root, now=now_dt)
    m = view["machines"][0]
    assert m["freshness"] == "fresh"
    assert m["resource_freshness"] == "fresh"
    assert view["summary"]["stale_machine_count"] == 0
    assert view["summary"]["unreserved_gpus"] == 1
    assert {s["gpu_id"]: s["state"] for s in m["gpu_slots"]} == {0: "reserved_this_project", 1: "unreserved"}

    # Now simulate gpu.json releasing GPU 0 while summary.json still holds the stale active reservation.
    gpu_doc = read_json(state_dir / "gpu.json")
    gpu_doc["gpu"]["observed_at"] = now_iso
    gpu_doc["gpu"]["reserved_gpu_ids"] = []
    gpu_doc["gpu"]["free_gpu_ids"] = [0, 1]
    atomic_replace(state_dir / "gpu.json", gpu_doc)

    view2 = build_queue_view(cfg, local_machine_name="g1", local_runtime_root=runtime.root, now=now_dt)
    m2 = view2["machines"][0]
    assert {s["gpu_id"]: s["state"] for s in m2["gpu_slots"]} == {0: "unreserved", 1: "unreserved"}
    assert view2["summary"]["reserved_visible_gpus"] == 0
    assert view2["summary"]["unreserved_gpus"] == 2


def test_fitting_reasons_borrow_skip_parity_cpu_codes_hydration_cap_exact_cap_and_cursor_fallback(
    tmp_path: Path,
) -> None:
    """Regression (#9/#10 Findings 2, 3, 5, 6): queued vs first_observed, borrow parity, CPU codes, hydration cap, exact cap, cursor fallback."""
    cfg, runtime, _ = _setup_project(tmp_path, ("g1",))
    now_dt = datetime.now(timezone.utc)
    now_iso = now_dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")
    _publish_machine(cfg, visible=[0, 1], reserved=[], observed_at=now_iso)

    # Set local CPU capacity = 2 with 1 reserved slot so 2-CPU task hits hol_waiting_cpus.
    lpaths = local_paths(runtime.root)
    lpaths["cpu_policy"].parent.mkdir(parents=True, exist_ok=True)
    lpaths["cpu_active"].mkdir(parents=True, exist_ok=True)
    atomic_replace(lpaths["cpu_policy"], {"cpu_lane": {"capacity": 2, "revision": 1}})
    atomic_replace(
        lpaths["cpu_active"] / "r1.json",
        {"reservation": {"reservation_id": "r1", "state": "active", "cpu_slots": 1}},
    )

    create_group(cfg, "grp-prim", workers=["g1"])
    create_group(cfg, "grp-borr", workers=["g1"])
    change_worker(cfg, "grp-borr", "g1", "set", role="borrow")

    # Infeasible primary task (4 GPUs > 2 visible) must NOT block runnable borrow task.
    t_infeas = _submit_one(cfg, name="too-big-prim", gpus=4, group="grp-prim", home_machine="g1")
    t_borr1 = _submit_one(cfg, name="borr-1", gpus=1, group="grp-borr", home_machine="g1")
    t_borr2 = _submit_one(cfg, name="borr-2", gpus=1, group="grp-borr", home_machine="g1")
    t_cpu1 = _submit_one(cfg, name="cpu-hol", gpus=0, cpus=2, home_machine="g1")
    t_cpu2 = _submit_one(cfg, name="cpu-behind", gpus=0, cpus=1, home_machine="g1")

    view = build_queue_view(cfg, local_machine_name="g1", local_runtime_root=runtime.root, now=now_dt)
    m = view["machines"][0]
    assert m["observed_candidates"]["gpu"]["task_id"] == t_borr1["task_id"]
    reasons = {c["task_id"]: (c["fit"], c["reason"]) for c in m["waiting_candidates"]}
    assert reasons[t_infeas["task_id"]] == ("infeasible_width", "infeasible_width")
    assert reasons[t_borr1["task_id"]] == ("fits", "first_observed_candidate")
    assert reasons[t_borr2["task_id"]] == ("fits", "queued")
    assert reasons[t_cpu1["task_id"]] == ("needs_more_cpus", "hol_waiting_cpus")
    assert reasons[t_cpu2["task_id"]] == ("fits", "blocked_behind_hol")

    # max_task_hydrations is enforced during ready-queue scanning.
    assert view["observation_budget"]["task_hydrations_consumed"] >= 5
    b_hyd = QueueObservationBudget(max_task_hydrations=1)
    partial_hyd = build_queue_view(
        cfg, local_machine_name="g1", local_runtime_root=runtime.root, budget=b_hyd, now=now_dt
    )
    assert partial_hyd["completeness"] == "partial"
    assert partial_hyd["observation_budget"]["exhausted_reason"] == "task_hydrations"

    # Exact-cap route (2 borrow tasks with max_candidates_per_route=2) is NOT falsely partial.
    b_exact = QueueObservationBudget(max_candidates_per_route=2)
    exact_view = build_queue_view(
        cfg, group="grp-borr", local_machine_name="g1", local_runtime_root=runtime.root, budget=b_exact, now=now_dt
    )
    assert exact_view["completeness"] == "complete"
    assert exact_view["machines"][0]["route_truncated"] is False
    assert len(exact_view["machines"][0]["waiting_candidates"]) == 2

    # Truncated route (2 borrow tasks with max_candidates_per_route=1) surfaces route_truncated + exhausted_reason.
    b_trunc = QueueObservationBudget(max_candidates_per_route=1)
    trunc_view = build_queue_view(
        cfg, group="grp-borr", local_machine_name="g1", local_runtime_root=runtime.root, budget=b_trunc, now=now_dt
    )
    assert trunc_view["completeness"] == "partial"
    assert trunc_view["machines"][0]["route_truncated"] is True
    assert "route_truncated" in trunc_view["machines"][0]["warnings"]
    assert trunc_view["observation_budget"]["exhausted_reason"] == "route_candidates"
    assert len(trunc_view["machines"][0]["waiting_candidates"]) == 1

    # Corrupt cursor file reports fallback=True and marks completeness partial.
    proj_id = compute_project_id(cfg.shared_root)
    ns = f"scheduler-{proj_id}-primary-gpu"
    cur_path = _cursor_path(cfg.shared_root, ns, "g1", "home")
    cur_path.parent.mkdir(parents=True, exist_ok=True)
    cur_path.write_text("{corrupt json", encoding="utf-8")
    corrupt_view = build_queue_view(cfg, local_machine_name="g1", local_runtime_root=runtime.root, now=now_dt)
    assert corrupt_view["completeness"] == "partial"
    assert corrupt_view["machines"][0]["cursors"]["primary_gpu_home"]["fallback"] is True
    assert "cursor_fallback" in corrupt_view["machines"][0]["warnings"]


def test_astra_review_regressions_attribution_group_proof_discovery_and_local_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression (#16 Findings 2, 3, 4, 5): unattributed Group usage, GroupPublicationUnavailable, discovery OSError, local budget."""
    cfg, runtime, _ = _setup_project(tmp_path, ("g1",))
    now_dt = datetime.now(timezone.utc)
    now_iso = now_dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")
    _publish_machine(cfg, visible=[0, 1, 2, 3], reserved=[0, 1], observed_at=now_iso)

    create_group(cfg, "grp-lim", workers=["g1"])
    change_worker(cfg, "grp-lim", "g1", "set", gpu_limit_gpus=2, has_gpu_limit=True)
    t_lim = _submit_one(cfg, name="lim-task", gpus=1, group="grp-lim", home_machine="g1")

    # (Finding 4) Mismatched summary.json leaves Group usage unknown -> cannot claim definitive fits/first_observed_candidate.
    g1_sum_path = shared_paths(cfg.shared_root)["machines"] / "g1" / "state" / "summary.json"
    g1_sum = read_json(g1_sum_path)
    g1_sum["summary"]["observed_at"] = "2020-01-01T00:00:00Z"
    atomic_replace(g1_sum_path, g1_sum)

    view_unattr = build_queue_view(cfg, local_runtime_root=runtime.root, now=now_dt)
    cand = next(c for c in view_unattr["machines"][0]["waiting_candidates"] if c["task_id"] == t_lim["task_id"])
    assert cand["fit"] == "unknown"
    assert cand["reason"] == "unresolved"

    # (Finding 2) Local registry.json and production {"idle_job_status": ...} envelope are validated and charged to budget.
    idle_dir = runtime.root / "idle-job"
    idle_dir.mkdir(parents=True, exist_ok=True)
    if not (runtime.root / "identity.json").is_file():
        atomic_replace(runtime.root / "identity.json", {"machine_runtime": {"runtime_id": "a" * 64}})
    # Write a real production {"idle_job_status": ...} envelope (matching agent/idle_job.py:395).
    atomic_replace(
        idle_dir / "status.json",
        {
            "idle_job_status": {
                "version": 1,
                "state": "blocked",
                "reason": "foreign_ownership",
                "configured_gpu_ids": [],
                "resolved_gpu_ids": [],
                "process": None,
                "started_at": None,
                "last_exit_reason": None,
                "next_retry_at": None,
                "log_path": None,
                "config_revision": 1,
                "supervision_active": True,
                "runtime_id": "a" * 64,
                "failure_count": 0,
            }
        },
    )
    # With no ownership file and default disabled config, observe_idle_job_status returns "disabled".
    b_local = QueueObservationBudget()
    view_local = build_queue_view(cfg, local_runtime_root=runtime.root, budget=b_local, now=now_dt)
    assert view_local["machines"][0]["is_local"] is True
    assert view_local["machines"][0]["idle_job"] == {
        "observable": True,
        "state": "disabled",
        "training_admission_impact": "none",
    }
    assert (runtime.root / "registry.json") in b_local._json_cache
    assert b_local.file_reads_consumed >= 2
    assert b_local.bytes_consumed > 0

    # With malformed ownership.json present, observe_idle_job_status returns "blocked" + "may_block".
    (idle_dir / "ownership.json").write_text("{corrupt", encoding="utf-8")
    b_blocked = QueueObservationBudget()
    view_blocked = build_queue_view(cfg, local_runtime_root=runtime.root, budget=b_blocked, now=now_dt)
    assert view_blocked["machines"][0]["idle_job"] == {
        "observable": True,
        "state": "blocked",
        "training_admission_impact": "may_block",
    }

    # (Finding 5) GroupPublicationUnavailable during classify_ready_marker yields unresolved instead of aborting.
    from qqtools.plugins.qexp.runtime.group_namespace import GroupPublicationUnavailable

    monkeypatch.setattr(
        "qqtools.plugins.qexp.commands.queue_view.read_group",
        lambda *_a, **_kw: (_ for _ in ()).throw(GroupPublicationUnavailable("missing creation proof")),
    )
    view_unpub = build_queue_view(cfg, local_runtime_root=runtime.root, now=now_dt)
    assert view_unpub["machines"][0]["observed_candidates"]["gpu"] is None
    assert any(c["reason"] == "unresolved" for c in view_unpub["machines"][0]["waiting_candidates"])

    # (Finding 3) os.scandir OSError during machine discovery propagates instead of returning an empty complete project.
    monkeypatch.setattr("os.scandir", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("NFS stale file handle")))
    with pytest.raises(OSError, match="NFS stale file handle"):
        build_queue_view(cfg, now=now_dt)


def test_astra_round2_duplicate_control_keys_wrapped_external_blockers_symlink_worker_and_malformed_reservations(
    tmp_path: Path,
) -> None:
    """Regression (#20 Findings 2, 3, 4, 5): duplicate JSON keys, wrapped --group blockers, symlink --worker, malformed reservations."""
    cfg, runtime, cfgs = _setup_project(tmp_path, ("g1", "g2"))
    now_dt = datetime.now(timezone.utc)
    now_iso = now_dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")
    _publish_machine(cfg, visible=[0, 1, 2, 3], reserved=[0, 1], observed_at=now_iso)
    _publish_machine(cfgs["g2"], visible=[0, 1, 2, 3], reserved=[], observed_at=now_iso)

    create_group(cfg, "grp-a", workers=["g1"])
    create_group(cfg, "grp-b", workers=["g1", "g2"])
    change_worker(cfg, "grp-b", "g1", "set", gpu_limit_gpus=2, has_gpu_limit=True)

    t_a_home = _submit_one(cfg, name="a-home", gpus=4, group="grp-a", home_machine="g1")
    t_b_shared = _submit_one(
        cfg, name="b-shared", gpus=1, group="grp-b", home_machine="g2", sharing_mode="spillover", offer_after_seconds=0
    )
    from qqtools.plugins.qexp.runtime.availability.transitions import (
        AvailabilityTransitionRequest,
        apply_availability_transition,
    )

    apply_availability_transition(
        cfgs["g2"],
        AvailabilityTransitionRequest(task_id=t_b_shared["task_id"], action="share_now"),
    )

    # (Finding 3) Home cursor at tail after t_a_home -> shared grp-b is observed; wrapped grp-a must NOT be in external_blockers!
    from qqtools.plugins.qexp.runtime.ready import routes as ready_routes

    proj_id = compute_project_id(cfg.shared_root)
    ns = f"scheduler-{proj_id}-primary-gpu"
    cat_path = ready_routes.catalog_path(cfg.shared_root, ready_routes.route_key("home", "g1"), 0)
    part_name = read_json(cat_path)["ready_catalog"]["partitions"][0]
    part_file = ready_routes.partition_record_path(cfg.shared_root, "home", "g1", part_name)
    part_doc = read_json(part_file)["ready_partition"]
    a_slot = next(s for s in part_doc["slots"] if s.startswith(t_a_home["task_id"]))
    _write_ready_cursor_locked(cfg, ReadyCursor(ns, "g1", "home", 0, part_doc["partition"], a_slot, 1))

    view_b = build_queue_view(cfg, group="grp-b", local_runtime_root=runtime.root, now=now_dt)
    assert view_b["machines"][0]["observed_candidates"]["gpu"]["task_id"] == t_b_shared["task_id"]
    assert view_b["machines"][0]["external_blockers"] == []

    # (Finding 4) Symlinked machine directory g99 -> g1 must be rejected by --worker g99.
    machines_dir = shared_paths(cfg.shared_root)["machines"]
    (machines_dir / "g99").symlink_to(machines_dir / "g1")
    with pytest.raises(QueueFilterError) as sym_err:
        build_queue_view(cfg, worker="g99", now=now_dt)
    assert sym_err.value.code == "unknown_worker"

    # (Finding 5) Matching timestamps & reserved_gpu_ids with malformed machine_reservations -> unknown Group usage.
    g1_sum_path = machines_dir / "g1" / "state" / "summary.json"
    g1_sum = read_json(g1_sum_path)
    g1_sum["summary"]["machine_reservations"] = "not-a-list"
    atomic_replace(g1_sum_path, g1_sum)
    view_malformed = build_queue_view(cfg, group="grp-b", local_runtime_root=runtime.root, now=now_dt)
    cand_b = next(
        c for c in view_malformed["machines"][0]["waiting_candidates"] if c["task_id"] == t_b_shared["task_id"]
    )
    assert cand_b["fit"] == "unknown"
    assert cand_b["reason"] == "unresolved"
    assert "malformed_machine_reservations" in view_malformed["machines"][0]["warnings"]

    # (Finding 2) Duplicate JSON key in Submission control state ("state": "active", "state": "building")
    # must be rejected identically to the scheduler (NOT entering legacy fallback to show claimable).
    op_id = t_a_home["submission_operation_id"]
    sub_file = submission_path(cfg.shared_root, op_id)
    sub_doc = read_json(sub_file)
    sub_doc["padding"] = "x" * (SUBMISSION_SOURCE_LIMIT + 1024)
    atomic_replace(sub_file, sub_doc)
    ctrl_state = control_paths(cfg)["state"]
    ctrl_state.parent.mkdir(parents=True, exist_ok=True)
    # Write raw JSON with duplicate "state" key ending in "building".
    ctrl_state.write_text(
        f'{{"version": 1, "root": {json.dumps(str(cfg.shared_root))}, "state": "active", "state": "building", "cursor": null}}',
        encoding="utf-8",
    )
    receipt_file = record_path(cfg, op_id)
    if receipt_file.exists():
        receipt_file.unlink()
    _cursor_path(cfg.shared_root, ns, "g1", "home").unlink(missing_ok=True)

    view_dup = build_queue_view(cfg, worker="g1", now=now_dt)
    assert view_dup["machines"][0]["observed_candidates"]["gpu"] is None
    cand_a = next(c for c in view_dup["machines"][0]["waiting_candidates"] if c["task_id"] == t_a_home["task_id"])
    assert cand_a["reason"] == "unresolved"


def test_astra_round3_idle_job_budget_inverse_wrapped_group_malformed_slots_and_worker_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression (#24 Findings 1-4): Idle Job read-boundary budget, inverse wrapped --group, reserved_unattributed + bogus state, worker OSError."""
    cfg, runtime, cfgs = _setup_project(tmp_path, ("g1", "g2"))
    now_dt = datetime.now(timezone.utc)
    now_iso = now_dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")
    _publish_machine(cfg, visible=[0, 1, 2, 3], reserved=[0, 1], observed_at=now_iso)
    _publish_machine(cfgs["g2"], visible=[0, 1, 2, 3], reserved=[], observed_at=now_iso)

    create_group(cfg, "grp-a", workers=["g1", "g2"])
    create_group(cfg, "grp-b", workers=["g1"])
    change_worker(cfg, "grp-b", "g1", "set", gpu_limit_gpus=2, has_gpu_limit=True)

    # (Finding 2) Inverse scenario: grp-b has wrapped home task, grp-a has active shared task -> --group grp-b MUST surface grp-a in external_blockers!
    t_b_home = _submit_one(cfg, name="b-home", gpus=1, group="grp-b", home_machine="g1")
    t_a_shared = _submit_one(
        cfg, name="a-shared", gpus=1, group="grp-a", home_machine="g2", sharing_mode="spillover", offer_after_seconds=0
    )
    from qqtools.plugins.qexp.runtime.availability.transitions import (
        AvailabilityTransitionRequest,
        apply_availability_transition,
    )
    from qqtools.plugins.qexp.runtime.ready import routes as ready_routes

    apply_availability_transition(
        cfgs["g2"],
        AvailabilityTransitionRequest(task_id=t_a_shared["task_id"], action="share_now"),
    )
    proj_id = compute_project_id(cfg.shared_root)
    ns = f"scheduler-{proj_id}-primary-gpu"
    cat_path = ready_routes.catalog_path(cfg.shared_root, ready_routes.route_key("home", "g1"), 0)
    part_name = read_json(cat_path)["ready_catalog"]["partitions"][0]
    part_file = ready_routes.partition_record_path(cfg.shared_root, "home", "g1", part_name)
    part_doc = read_json(part_file)["ready_partition"]
    b_slot = next(s for s in part_doc["slots"] if s.startswith(t_b_home["task_id"]))
    _write_ready_cursor_locked(cfg, ReadyCursor(ns, "g1", "home", 0, part_doc["partition"], b_slot, 1))

    view_inv = build_queue_view(cfg, worker="g1", group="grp-b", local_runtime_root=runtime.root, now=now_dt)
    assert any(b["task_id"] == t_a_shared["task_id"] for b in view_inv["machines"][0]["external_blockers"])

    # (Finding 3) Malformed machine_reservations AND unrecognized reservation state must render reserved_unattributed (never reserved_other_project).
    g1_sum_path = shared_paths(cfg.shared_root)["machines"] / "g1" / "state" / "summary.json"
    for bad_reservations in ("not-a-list", [{"gpu_ids": [0], "state": "unrecognized_state"}]):
        g1_sum = read_json(g1_sum_path)
        g1_sum["summary"]["machine_reservations"] = bad_reservations
        atomic_replace(g1_sum_path, g1_sum)
        v_bad = build_queue_view(cfg, worker="g1", group="grp-b", now=now_dt)
        slots_by_id = {s["gpu_id"]: s["state"] for s in v_bad["machines"][0]["gpu_slots"]}
        assert slots_by_id[0] == "reserved_unattributed"
        assert slots_by_id[1] == "reserved_unattributed"
        assert "malformed_machine_reservations" in v_bad["machines"][0]["warnings"]

    # Restore valid summary for Idle Job budget test.
    _publish_machine(cfg, visible=[0, 1, 2, 3], reserved=[], observed_at=now_iso)

    # (Finding 1) Idle Job reads are enforced at the read boundary by QueueObservationBudget.
    idle_dir = runtime.root / "idle-job"
    idle_dir.mkdir(parents=True, exist_ok=True)
    if not (runtime.root / "identity.json").is_file():
        atomic_replace(runtime.root / "identity.json", {"machine_runtime": {"runtime_id": "a" * 64}})
    atomic_replace(
        idle_dir / "status.json",
        {
            "idle_job_status": {
                "version": 1,
                "state": "waiting",
                "reason": "waiting",
                "configured_gpu_ids": [],
                "resolved_gpu_ids": [],
                "process": None,
                "started_at": None,
                "last_exit_reason": None,
                "next_retry_at": None,
                "log_path": None,
                "config_revision": 1,
                "supervision_active": False,
                "runtime_id": "a" * 64,
                "failure_count": 0,
            }
        },
    )
    # Run once to measure reads before idle-job status read, then tighten budget so Idle Job read trips it.
    b_no_idle = QueueObservationBudget()
    build_queue_view(cfg, worker="g1", now=now_dt, budget=b_no_idle)
    b_with_idle = QueueObservationBudget()
    build_queue_view(cfg, worker="g1", local_runtime_root=runtime.root, now=now_dt, budget=b_with_idle)
    assert b_with_idle.file_reads_consumed > b_no_idle.file_reads_consumed
    assert b_with_idle.bytes_consumed > b_no_idle.bytes_consumed

    # (Finding 4) Direct --worker lookup propagates non-missing OSError (e.g., EACCES) instead of QueueFilterError.
    real_lstat = Path.lstat

    def _eacces_on_g1(self: Path):
        if self.name == "g1" and self.parent.name == "machines":
            raise PermissionError(13, "Permission denied", str(self))
        return real_lstat(self)

    monkeypatch.setattr(Path, "lstat", _eacces_on_g1)
    with pytest.raises(PermissionError):
        build_queue_view(cfg, worker="g1", now=now_dt)


def test_astra_round4_host_identity_budget_idle_job_tight_budget_and_nonstring_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression (#28 Findings 1-3): host identity budget/fallback, real Idle Job read exhaustion, non-string reservation state."""
    cfg, runtime, _cfgs = _setup_project(tmp_path, ("g1",))
    now_dt = datetime.now(timezone.utc)
    now_iso = now_dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")
    _publish_machine(cfg, visible=[0, 1], reserved=[0, 1], observed_at=now_iso)

    # (Finding 3) Non-string unhashable reservation state ([] / {}) must not raise TypeError.
    g1_sum_path = shared_paths(cfg.shared_root)["machines"] / "g1" / "state" / "summary.json"
    for bad_state in ([], {}):
        g1_sum = read_json(g1_sum_path)
        g1_sum["summary"]["machine_reservations"] = [{"gpu_ids": [0], "state": bad_state}]
        atomic_replace(g1_sum_path, g1_sum)
        v_bad = build_queue_view(cfg, worker="g1", now=now_dt)
        slots_by_id = {s["gpu_id"]: s["state"] for s in v_bad["machines"][0]["gpu_slots"]}
        assert slots_by_id[0] == "reserved_unattributed"
        assert slots_by_id[1] == "reserved_unattributed"
        assert "malformed_machine_reservations" in v_bad["machines"][0]["warnings"]

    _publish_machine(cfg, visible=[0, 1], reserved=[], observed_at=now_iso)

    # (Finding 2) Speculative charge_at / charge_boot_id helpers are gone.
    assert not hasattr(QueueObservationBudget, "charge_at")
    assert not hasattr(QueueObservationBudget, "charge_boot_id")

    # Prepare local Idle Job evidence (ownership + config + status + boot_id validation).
    from qqtools.plugins.qexp.agent.idle_job_process import current_boot_id

    idle_dir = runtime.root / "idle-job"
    idle_dir.mkdir(parents=True, exist_ok=True)
    explicit_runtime_id = "b" * 64
    atomic_replace(runtime.root / "identity.json", {"machine_runtime": {"runtime_id": explicit_runtime_id}})
    atomic_replace(
        idle_dir / "config.json",
        {
            "idle_job": {
                "version": 1,
                "enabled": True,
                "command": "sleep 10",
                "gpu_ids": [0],
                "idle_delay_seconds": 60,
                "stop_timeout_seconds": 10,
                "working_directory": None,
                "revision": 1,
            }
        },
    )
    atomic_replace(
        idle_dir / "ownership.json",
        {
            "idle_job": {
                "version": 2,
                "runtime_id": explicit_runtime_id,
                "boot_id": current_boot_id(),
                "instance_id": "0" * 32,
                "phase": "running",
                "config_revision": 1,
                "gpu_ids": [0],
                "parent_pid": 12345,
                "parent_start_ticks": 1,
                "created_at": now_iso,
            }
        },
    )
    atomic_replace(
        idle_dir / "status.json",
        {
            "idle_job_status": {
                "version": 1,
                "state": "running",
                "reason": "running",
                "configured_gpu_ids": [0],
                "resolved_gpu_ids": [0],
                "process": None,
                "started_at": now_iso,
                "last_exit_reason": None,
                "next_retry_at": None,
                "log_path": None,
                "config_revision": 1,
                "supervision_active": True,
                "runtime_id": explicit_runtime_id,
                "failure_count": 0,
            }
        },
    )

    # Isolate Idle Job enrichment directly to prove ownership/status/boot_id/config reads enforce the budget.
    from qqtools.plugins.qexp.commands.queue_view import QueueBudgetExhausted, _read_local_idle_job

    b_idle_full = QueueObservationBudget()
    idle_res = _read_local_idle_job(runtime.root, b_idle_full, agent_fresh=True)
    assert idle_res["observable"] is True
    assert idle_res["state"] == "running"
    # identity.json + ownership.json + status.json + boot_id + config.json = 5 reads
    assert b_idle_full.file_reads_consumed == 5

    b_idle_tight_reads = QueueObservationBudget(max_file_reads=b_idle_full.file_reads_consumed - 1)
    with pytest.raises(QueueBudgetExhausted, match="file_reads"):
        _read_local_idle_job(runtime.root, b_idle_tight_reads, agent_fresh=True)
    assert b_idle_tight_reads.exhausted_reason == "file_reads"

    b_idle_tight_bytes = QueueObservationBudget(max_total_bytes=b_idle_full.bytes_consumed - 1)
    with pytest.raises(QueueBudgetExhausted, match="bytes"):
        _read_local_idle_job(runtime.root, b_idle_tight_bytes, agent_fresh=True)
    assert b_idle_tight_bytes.exhausted_reason == "bytes"

    b_full = QueueObservationBudget()
    v_full = build_queue_view(cfg, worker="g1", local_runtime_root=runtime.root, now=now_dt, budget=b_full)
    assert v_full["completeness"] == "complete"
    assert v_full["machines"][0]["idle_job"]["observable"] is True

    # (Finding 1) Seed-only identity.json (no runtime_id) derives host identity through QueueObservationBudget,
    # charges rejected oversized primary reads before fallback, and falls back cleanly when unavailable.
    (idle_dir / "ownership.json").unlink()
    atomic_replace(
        idle_dir / "status.json",
        {
            "idle_job_status": {
                "version": 1,
                "state": "waiting",
                "reason": "waiting",
                "configured_gpu_ids": [0],
                "resolved_gpu_ids": None,
                "process": None,
                "started_at": None,
                "last_exit_reason": None,
                "next_retry_at": None,
                "log_path": None,
                "config_revision": 1,
                "supervision_active": False,
                "runtime_id": None,
                "failure_count": 0,
            }
        },
    )
    b_explicit_no_own = QueueObservationBudget()
    build_queue_view(cfg, worker="g1", local_runtime_root=runtime.root, now=now_dt, budget=b_explicit_no_own)

    atomic_replace(runtime.root / "identity.json", {"machine_runtime": {"instance_id": "s" * 64}})
    b_seed = QueueObservationBudget()
    v_seed = build_queue_view(cfg, worker="g1", local_runtime_root=runtime.root, now=now_dt, budget=b_seed)
    assert v_seed["completeness"] == "complete"
    assert b_seed.file_reads_consumed > b_explicit_no_own.file_reads_consumed
    assert b_seed.bytes_consumed > b_explicit_no_own.bytes_consumed

    # Oversized primary /etc/machine-id (>256B) + valid fallback /var/lib/dbus/machine-id:
    # rejected 257 bytes MUST be charged before attempting fallback.
    import io

    real_open = Path.open
    oversized_primary = b"x" * 300
    valid_fallback = b"0123456789abcdef0123456789abcdef\n"

    def _oversized_primary_valid_fallback(self: Path, *args, **kwargs):
        if self == Path("/etc/machine-id"):
            return io.BytesIO(oversized_primary)
        if self == Path("/var/lib/dbus/machine-id"):
            return io.BytesIO(valid_fallback)
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", _oversized_primary_valid_fallback)
    b_fallback = QueueObservationBudget()
    res_fallback = _read_local_idle_job(runtime.root, b_fallback, agent_fresh=True)
    assert res_fallback["observable"] is True
    # Must include 257 rejected primary bytes + 33 fallback bytes + identity + status + config.
    assert b_fallback.bytes_consumed >= 257 + len(valid_fallback)

    # Tightening max_total_bytes so rejected primary + fallback exceeds cap must raise QueueBudgetExhausted("bytes").
    identity_size = (runtime.root / "identity.json").stat().st_size
    b_fallback_tight = QueueObservationBudget(max_total_bytes=identity_size + 257 + len(valid_fallback) - 1)
    with pytest.raises(QueueBudgetExhausted, match="bytes"):
        _read_local_idle_job(runtime.root, b_fallback_tight, agent_fresh=True)
    assert b_fallback_tight.exhausted_reason == "bytes"

    def _missing_machine_id(self: Path, *args, **kwargs):
        if self in {Path("/etc/machine-id"), Path("/var/lib/dbus/machine-id")}:
            raise FileNotFoundError(str(self))
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", _missing_machine_id)
    v_no_host_id = build_queue_view(cfg, worker="g1", local_runtime_root=runtime.root, now=now_dt)
    assert v_no_host_id["completeness"] == "complete"
    assert v_no_host_id["machines"][0]["idle_job"]["observable"] is True
