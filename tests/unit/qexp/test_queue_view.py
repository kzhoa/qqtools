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
from qqtools.plugins.qexp.commands.group import change_worker, create_group
from qqtools.plugins.qexp.commands.queue_view import QueueFilterError, QueueObservationBudget, build_queue_view
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.layout import initialize_shared_root
from qqtools.plugins.qexp.machine_state import _write_machine_snapshots_locked
from qqtools.plugins.qexp.runtime.paths import local_paths, shared_paths, submission_path
from qqtools.plugins.qexp.runtime.project_format import project_id as compute_project_id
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


def test_zero_mutation_proof_with_damaged_receipt_missing_locks_and_expired_cpu_provisional(tmp_path: Path) -> None:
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
    create_group(cfg, "grp-b", workers=["g1"])

    t_ext = _submit_one(cfg, name="ext-hol", gpus=4, group="grp-b", home_machine="g1")
    t_infeas = _submit_one(cfg, name="too-wide", gpus=3, group="grp-a", home_machine="g1")
    t_ok = _submit_one(cfg, name="target", gpus=2, group="grp-a", home_machine="g1")
    change_worker(cfg, "grp-a", "g1", "set", gpu_limit_gpus=2, has_gpu_limit=True)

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


def test_host_identity_budget_idle_job_tight_budget_and_nonstring_state(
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


def test_worker_width_queue_and_why(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.cli.output import CliOutput, OutputKind, render
    from qqtools.plugins.qexp.commands.summary import build_task_why

    cfg, runtime, _ = _setup_project(tmp_path, ("g1",))
    _publish_machine(cfg, visible=[0, 1, 2, 3], reserved=[], observed_state="active")
    create_group(cfg, "grp", workers=["g1"])
    task = _submit_one(cfg, name="wide", gpus=3, group="grp", home_machine="g1")
    change_worker(cfg, "grp", "g1", "set", gpu_limit_gpus=2, has_gpu_limit=True)
    view = build_queue_view(cfg, local_machine_name="g1", local_runtime_root=runtime.root)
    assert view["machines"][0]["waiting_candidates"][0]["reason"] == "infeasible_width"
    # Read the same published evidence without a local hardware probe.
    observer = MachineRuntime(tmp_path / "observer")
    why = build_task_why(cfg, observer, task["task_id"])
    assert why["task"]["task"]["state"]["projection"] == "queued"
    diag = why["gather_diagnostics"]
    assert diag["status"] == "infeasible_width"
    assert diag["requested_gpus"] == 3
    detail = "Needs 3 GPUs; g1 structural ceiling is 4. Worker GPU limit is 2."
    assert diag["machine_waits"] == [
        {"machine_name": "g1", "reason": "infeasible_width", "c_structural": 4, "group_gpu_limit": 2, "detail": detail}
    ]
    assert f"Wait (g1): infeasible_width ({detail})" in render(CliOutput(OutputKind.TASK_WHY, why), "human")

    _publish_machine(
        cfg, visible=[0, 1, 2, 3], reserved=[], observed_state="active", observed_at="2020-01-01T00:00:00Z"
    )
    assert "gather_diagnostics" not in build_task_why(cfg, observer, task["task_id"])


@pytest.mark.parametrize(
    "mode,pins,width,expected",
    [
        ("machines", ["g1", "g2"], 2, None),
        ("machines", ["g1", "g2", "g3", "g4"], 2, "invalid_group_worker"),
        ("machines", ["g1", "g3"], 2, "invalid_group_worker"),
        ("machines", ["g1"], 2, "worker_gpu_limit_exceeded"),
        ("group", [], 2, None),
        ("group", [], 3, "worker_gpu_limit_exceeded"),
        ("machines", ["g1"], 0, None),
    ],
)
def test_ranked_submit_and_edit_worker_targets(tmp_path: Path, mode, pins, width, expected) -> None:
    from qqtools.plugins.qexp.runtime.records import TaskRecord, TaskSpec
    from qqtools.plugins.qexp.runtime.submission_plan import (
        SubmissionTargetInvalid,
        _validate_placement_against_workers,
    )
    from qqtools.plugins.qexp.runtime.task_queue_controls import validate_ranked_placement_targets

    cfg, _, _ = _setup_project(tmp_path)
    create_group(cfg, "grp", workers=["g1", "g2"])
    workers = {f"g{i}": {"gpu_limit_gpus": i} for i in (1, 2)}
    for name, worker in workers.items():
        change_worker(cfg, "grp", name, "set", has_gpu_limit=True, **worker)
    task = TaskRecord.new_ranked(
        task_id="task-wide",
        machine="g1",
        queue_rank=1,
        group_name="grp",
        placement_mode="group",
        spec=TaskSpec(
            command=["echo"],
            working_directory=str(tmp_path),
            requested_gpus=width,
            lane="gpu" if width else "cpu",
            requested_cpus=1 if not width else None,
        ),
    )
    item = {"home_machine": "g1", "placement_mode": mode, "placement_machines": pins, "requested_gpus": width}
    error = validate_ranked_placement_targets(cfg, task, mode=mode, machines=pins)
    if expected is None:
        assert error is None
        _validate_placement_against_workers([item], group_name="grp", planned_workers=workers, is_ranked=True)
        _validate_placement_against_workers(
            [item], group_name="grp", planned_workers={"g1": {}, "g2": {}}, is_ranked=True
        )
    else:
        assert error is not None and error[0] == expected
        with pytest.raises(SubmissionTargetInvalid) as caught:
            _validate_placement_against_workers([item], group_name="grp", planned_workers=workers, is_ranked=True)
        if expected == "invalid_group_worker":
            assert error[1] == "Worker 'g3' is not an active member of Group 'grp'."
            assert str(caught.value) == "tasks placement target 'g3' is not an active worker in Group 'grp'."
        else:
            assert str(caught.value) == error[1]


@pytest.mark.parametrize(
    "limit,used,expected",
    [
        (4, 0, ("fits", "queued")),
        (3, 0, ("unknown", "unresolved")),
        (3, 2, ("needs_more_gpus", "group_gpu_limit")),
        (None, 0, ("fits", "queued")),
    ],
)
def test_queue_bounds_unknown_usage(tmp_path: Path, limit, used, expected) -> None:
    from qqtools.plugins.qexp.commands.queue_view import _classify_gpu_fit_and_reason
    from qqtools.plugins.qexp.runtime.records import TaskRecord, TaskSpec

    task = TaskRecord.new_ranked(
        task_id="task-wide",
        machine="g1",
        queue_rank=1,
        group_name="grp",
        placement_mode="group",
        spec=TaskSpec(command=["echo"], working_directory=str(tmp_path), requested_gpus=2),
    )
    assert (
        _classify_gpu_fit_and_reason(
            task=task,
            machine_view={
                "freshness": "fresh",
                "resource_freshness": "fresh",
                "visible_gpu_ids": [0, 1, 2, 3],
                "reserved_gpu_ids": [0, 1],
                "unreserved_gpu_ids": [2, 3],
                "usable_unreserved_gpu_ids": [2, 3],
            },
            admission_role="primary",
            gpu_limit_gpus=limit,
            group_used_gpus=used,
            group_gpu_usage_known=False,
            has_primary_demand=False,
            is_observed_candidate=False,
        )
        == expected
    )


def test_paused_task_remains_visible_beside_ranked_entries(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.runtime.task_queue_controls import pause_tasks

    cfg, runtime, _ = _setup_project(tmp_path, ("g1",))
    _publish_machine(cfg, visible=[0], reserved=[], observed_state="active")
    paused = _submit_one(cfg, name="paused")["task_id"]
    ready = _submit_one(cfg, name="ready")["task_id"]
    pause_tasks(cfg, [paused])
    view = build_queue_view(cfg, local_machine_name="g1", local_runtime_root=runtime.root)
    rows = view["machines"][0]["waiting_candidates"]
    assert sorted(row["task_id"] for row in rows) == sorted([paused, ready])
    assert [row["task_id"] for row in rows if row["reason"] == "task_paused"] == [paused]
