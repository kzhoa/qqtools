"""Stage 1 foundation contract tests for ranked-queue-v1 Phase 3 purge & consolidation."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.agent.project_io.protocol.records import (
    ProjectIORequest,
    ProjectIOResult,
    _freeze_json,
    _json_copy,
)
from qqtools.plugins.qexp.commands.group import change_worker
from qqtools.plugins.qexp.commands.task import retry
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.layout import ensure_machine_layout
from qqtools.plugins.qexp.machine_config import save_machine_config
from qqtools.plugins.qexp.runtime.operation_store import active_operation_path, archive_operation
from qqtools.plugins.qexp.runtime.paths import attempt_path, group_path, shared_paths, submission_path, task_path
from qqtools.plugins.qexp.runtime.placement import (
    TaskPlacement,
    base_placement,
    effective_dispatch_eligibility,
    post_transition_eligibility,
)
from qqtools.plugins.qexp.runtime.rank_authority import initialize_rank_authority, rank_authority_path
from qqtools.plugins.qexp.runtime.ready_v3 import (
    MAX_SUBSETS_PER_OWNER,
    HealthFinding,
    MatchedBucket,
    RankedContinuation,
    ReadyIndex,
    ReadyV3StorageError,
    bucket_address_for_task,
    capture_ready_v3_witness,
    has_dirty_markers,
    list_matching_buckets,
    read_ready_v3_state,
    ready_v3_dirty_marker_path,
    ready_v3_owner_manifest_path,
    ready_v3_state_path,
)
from qqtools.plugins.qexp.runtime.records import (
    AttemptRecord,
    TaskRecord,
    TaskSpec,
    new_group,
    new_submission,
    new_worker_member,
    utc_now,
)
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.submission import submit_specs
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task
from qqtools.plugins.qexp.runtime.upgrade.ranked_queue_activation import activate_ranked_queue
from qqtools.plugins.qexp.runtime.worker_eligibility import dispatch_blocker, ranked_worker_error
from qqtools.plugins.qexp.runtime.worker_removal import reconcile_worker_removal
from qqtools.plugins.qexp.runtime.worker_removal_discovery import (
    advance_removal_discovery_locked,
    initialize_removal_discovery,
)


def _make_ranked_project(tmp_path: Path, machine: str = "g1") -> RootConfig:
    project_root = tmp_path / "proj"
    shared_root = project_root / ".qexp"
    runtime_root = tmp_path / "runtime"
    cfg = init_shared_root(shared_root, machine, runtime_root=runtime_root)
    activate_ranked_queue(cfg)
    return cfg


def _register_machine(cfg: RootConfig, machine: str) -> None:
    peer_cfg = replace(cfg, machine_name=machine)
    ensure_machine_layout(peer_cfg)
    save_machine_config(peer_cfg, agent_mode="on_demand")


def _snapshot_tree(root: Path) -> dict[Path, bytes]:
    return {path: path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


def _ranked_task(
    tmp_path: Path,
    task_id: str = "task00000001",
    *,
    rank: int = 1,
    group_name: str | None = None,
    placement_mode: str | None = None,
    placement_machines: list[str] | None = None,
    paused: bool = False,
    gather: dict | None = None,
    ready_generation: int = 1,
    submission_operation_id: str | None = None,
) -> TaskRecord:
    task = TaskRecord.new_ranked(
        task_id=task_id,
        machine="g1",
        spec=TaskSpec(command=["echo", task_id], working_directory=str(tmp_path), requested_gpus=1),
        queue_rank=rank,
        group_name=group_name,
        placement_mode=placement_mode,
        placement_machines=placement_machines,
        operation_id=submission_operation_id,
        paused=paused,
        gather=gather,
    )
    task.ready_generation = ready_generation
    return task


# ---------------------------------------------------------------------------
# 1. Permanent historical terminal TaskRecord codec
# ---------------------------------------------------------------------------


def _legacy_task_doc(
    *,
    task_id: str,
    machine: str,
    spec: TaskSpec,
    phase: str = "queued",
    group_name: str | None = None,
    sharing_mode: str = "private",
    fallback: str | list[str] = "group",
) -> dict[str, object]:
    raw = TaskRecord.new_ranked(
        task_id=task_id,
        machine=machine,
        spec=spec,
        queue_rank=1,
        group_name=group_name,
    ).to_dict()
    task_body = raw["task"]
    task_body.pop("placement")
    task_body.pop("scheduling")
    task_body["placement_policy"] = {
        "home_machine": machine,
        "sharing_mode": sharing_mode,
        "fallback_constraint": fallback,
        "offer_after_seconds": None,
    }
    task_body["placement_runtime"] = {
        "queue_scope": "home",
        "offer_eligible_at": None,
        "offer_clock_evidence": None,
    }
    task_body["state"]["projection"] = phase
    return raw


@pytest.mark.parametrize("phase", ["succeeded", "failed", "cancelled"])
@pytest.mark.parametrize(
    ("group_name", "sharing_mode", "fallback", "expected_placement"),
    [
        (None, "private", "group", {"mode": "machines", "machines": ["g1"]}),
        ("exp", "private", "group", {"mode": "machines", "machines": ["g1"]}),
        ("exp", "spillover", "group", {"mode": "group", "machines": []}),
        ("exp", "spillover", ["g3", "g2"], {"mode": "machines", "machines": ["g1", "g2", "g3"]}),
    ],
)
def test_historical_terminal_legacy_task_normalizes_at_decode_time(
    tmp_path: Path,
    phase: str,
    group_name: str | None,
    sharing_mode: str,
    fallback: str | list[str],
    expected_placement: dict[str, object],
) -> None:
    raw = _legacy_task_doc(
        task_id="hist00000001",
        machine="g1",
        spec=TaskSpec(command=["python", "train.py"], working_directory=str(tmp_path), requested_gpus=1),
        phase=phase,
        group_name=group_name,
        sharing_mode=sharing_mode,
        fallback=fallback,
    )
    assert "placement_policy" in raw["task"]
    assert "placement_runtime" in raw["task"]

    decoded = TaskRecord.from_dict(raw)
    assert decoded.placement_policy is None
    assert decoded.placement_runtime is None
    assert decoded.placement == expected_placement
    assert decoded.scheduling is None
    assert decoded.queue_rank is None
    assert decoded.is_paused is False
    assert decoded.gather_state is None
    assert decoded.gather_target is None
    assert decoded.is_ranked_queue is False

    serialized = decoded.to_dict()
    assert "placement_policy" not in serialized["task"]
    assert "placement_runtime" not in serialized["task"]
    assert serialized["task"]["placement"] == expected_placement
    assert serialized["task"]["scheduling"] is None

    round_tripped = TaskRecord.from_dict(serialized)
    assert round_tripped == decoded


def test_task_record_gather_target_and_non_terminal_constraints(tmp_path: Path) -> None:
    ranked_with_gather = _ranked_task(
        tmp_path,
        group_name="exp",
        placement_mode="group",
        gather={"gather_id": "gth_1", "target_machine": "g2", "generation": 1},
    )
    assert ranked_with_gather.gather_target == "g2"
    assert ranked_with_gather.gather_state == {"gather_id": "gth_1", "target_machine": "g2", "generation": 1}

    ranked_no_gather = _ranked_task(tmp_path, group_name="exp", placement_mode="group")
    assert ranked_no_gather.gather_target is None

    # Non-terminal ranked records still strictly reject scheduling=None
    raw_non_terminal = ranked_no_gather.to_dict()
    raw_non_terminal["task"]["scheduling"] = None
    with pytest.raises(ValueError, match="placement and scheduling"):
        TaskRecord.from_dict(raw_non_terminal)

    # Non-terminal legacy records fail closed for ordinary readers, while activation opt-in decodes them
    legacy_queued_raw = _legacy_task_doc(
        task_id="legq00000001",
        machine="g1",
        spec=TaskSpec(command=["echo", "hi"], working_directory=str(tmp_path), requested_gpus=1),
        phase="queued",
    )
    with pytest.raises(ValueError, match="Non-terminal legacy cursor_v1 TaskRecord"):
        TaskRecord.from_dict(legacy_queued_raw)
    decoded_legacy = TaskRecord.from_dict(legacy_queued_raw, allow_legacy_non_terminal=True)
    assert decoded_legacy.placement_policy is not None
    assert decoded_legacy.placement is None


def test_ranked_retry_accepts_decoded_historical_terminal_task(tmp_path: Path) -> None:
    cfg = _make_ranked_project(tmp_path, machine="g1")
    raw = _legacy_task_doc(
        task_id="hist_retry_01",
        machine="g1",
        spec=TaskSpec(command=["echo", "retry"], working_directory=str(tmp_path), requested_gpus=1),
        phase="failed",
    )
    raw["task"]["attempt_control"] = {
        "next_attempt_number": 2,
        "current_attempt_id": "hist_retry_01-attempt-1",
        "current_attempt_number": 1,
    }
    atomic_replace(task_path(cfg.shared_root, "hist_retry_01"), raw)
    attempt_file = attempt_path(cfg.shared_root, "hist_retry_01", 1)
    attempt_file.parent.mkdir(parents=True, exist_ok=True)
    attempt_doc = AttemptRecord(
        attempt_id="hist_retry_01-attempt-1",
        task_id="hist_retry_01",
        attempt_number=1,
        phase="failed",
        machine_name="g1",
        assigned_gpus=[0],
        reservation_id="res_1",
        current_fencing_token=1,
        token_history=[1],
        lease={},
        authority_mode=None,
        authorization={},
        process={},
        termination={},
        timestamps={},
        result={},
        meta=raw["meta"],
    ).to_dict()
    atomic_replace(attempt_file, attempt_doc)

    retried = retry(cfg, "hist_retry_01")
    assert retried.is_ranked_queue
    assert retried.placement == {"mode": "machines", "machines": ["g1"]}
    assert retried.queue_rank == 1


# ---------------------------------------------------------------------------
# 2. TaskPlacement, 3 domain queries, & worker_removal_discovery regression
# ---------------------------------------------------------------------------


def test_task_placement_value_object_and_domain_queries(tmp_path: Path) -> None:
    group_pl = TaskPlacement(mode="group")
    assert group_pl.allows_machine("g1")
    assert group_pl.allows_machine("g9")
    assert group_pl.to_dict() == {"mode": "group", "machines": []}
    assert TaskPlacement.from_dict(_freeze_json(group_pl.to_dict())) == group_pl

    machines_pl = TaskPlacement(mode="machines", machines=("g1", "g2"))
    assert machines_pl.allows_machine("g1")
    assert not machines_pl.allows_machine("g3")
    assert TaskPlacement.from_dict(_freeze_json(machines_pl.to_dict())) == machines_pl

    with pytest.raises(ValueError):
        TaskPlacement(mode="group", machines=("g1",))
    with pytest.raises(ValueError):
        TaskPlacement(mode="machines", machines=())
    with pytest.raises(ValueError):
        TaskPlacement(mode="machines", machines=("g2", "g1"))

    group = new_group("exp", "g1")
    group["group"]["worker_set"] = {
        "g1": new_worker_member(gpu_limit_gpus=2),
        "g2": new_worker_member(gpu_limit_gpus=1),
        "g3": {**new_worker_member(), "state": "draining"},
    }

    pinned_with_gather = _ranked_task(
        tmp_path,
        group_name="exp",
        placement_mode="machines",
        placement_machines=["g1"],
        gather={"gather_id": "gth_1", "target_machine": "g2", "generation": 1},
    )
    # 1) base_placement ignores temporary Gather overlay
    assert base_placement(pinned_with_gather) == TaskPlacement(mode="machines", machines=("g1",))

    # 2) effective_dispatch_eligibility respects Gather overlay, pause, group/worker active, & GPU limits
    assert not effective_dispatch_eligibility(pinned_with_gather, group, "g1")
    assert not effective_dispatch_eligibility(pinned_with_gather, group, "g2")

    matching_gather = _ranked_task(
        tmp_path,
        group_name="exp",
        placement_mode="machines",
        placement_machines=["g1", "g2"],
        gather={"gather_id": "gth_2", "target_machine": "g2", "generation": 1},
    )
    assert not effective_dispatch_eligibility(matching_gather, group, "g1")
    assert effective_dispatch_eligibility(matching_gather, group, "g2")

    paused_task = _ranked_task(tmp_path, group_name="exp", placement_mode="group", paused=True)
    assert not effective_dispatch_eligibility(paused_task, group, "g1")

    # 3) post_transition_eligibility ignores Gather overlays and checks durable base placement + GPU limit
    assert not post_transition_eligibility(pinned_with_gather, group, exclude_machine="g1")
    assert post_transition_eligibility(pinned_with_gather, group, exclude_machine="g2")
    assert post_transition_eligibility(matching_gather, group, exclude_machine="g1")

    wide_task = TaskRecord.new_ranked(
        task_id="wide00000001",
        machine="g1",
        spec=TaskSpec(command=["echo", "wide"], working_directory=str(tmp_path), requested_gpus=2),
        queue_rank=2,
        group_name="exp",
        placement_mode="group",
    )

    assert ranked_worker_error("group", [], {}, 0) == ("invalid_group_worker", None)
    assert dispatch_blocker(wide_task, group, "g2") == "worker_width"
    assert effective_dispatch_eligibility(wide_task, group, "g1")
    assert not effective_dispatch_eligibility(wide_task, group, "g2")
    assert not post_transition_eligibility(wide_task, group, exclude_machine="g1")

    wide_task.placement = {"mode": "machines", "machines": ["g1"]}
    assert dispatch_blocker(wide_task, group, "g2") == "blocked"
    wide_task.placement = {"mode": "group", "machines": []}
    wide_task.scheduling["paused"] = True
    assert dispatch_blocker(wide_task, group, "g2") == "blocked"


def test_worker_removal_discovery_evaluates_durable_base_placement_ignoring_gather(tmp_path: Path) -> None:
    cfg = _make_ranked_project(tmp_path, machine="g1")
    _register_machine(cfg, "g1")
    _register_machine(cfg, "g2")

    submitted = submit_specs(
        cfg,
        [
            {
                "name": "pinned_g1_gather_g2",
                "command": ["echo", "1"],
                "requested_gpus": 1,
                "working_directory": str(tmp_path),
                "home_machine": "g1",
                "placement_mode": "machines",
                "placement_machines": ["g1"],
            },
            {
                "name": "both_g1_g2_gather_g1",
                "command": ["echo", "2"],
                "requested_gpus": 1,
                "working_directory": str(tmp_path),
                "home_machine": "g1",
                "placement_mode": "machines",
                "placement_machines": ["g1", "g2"],
            },
        ],
        group_name="exp",
        kind="bulk",
        worker_set=["g1", "g2"],
    )
    assert len(submitted) == 2
    t1_id, t2_id = submitted[0].task_id, submitted[1].task_id

    # Inject active Gather overlays pointing elsewhere for both tasks:
    # - t1_id has base=["g1"] but Gather targets "g2"
    # - t2_id has base=["g1", "g2"] and Gather targets "g1"
    t1 = load_task(cfg, t1_id)
    assert t1.scheduling is not None
    t1.scheduling["gather"] = {"gather_id": "gth_a", "target_machine": "g2", "generation": 1}
    save_task(cfg, t1)

    t2 = load_task(cfg, t2_id)
    assert t2.scheduling is not None
    t2.scheduling["gather"] = {"gather_id": "gth_b", "target_machine": "g1", "generation": 1}
    save_task(cfg, t2)

    from tests.helpers.qexp_discovery import discover_group

    discover_group(cfg, "exp")

    # Attempting to remove g2: neither task has g2 as its only durable base machine -> g2 removal NOT blocked!
    gdata = read_json(group_path(cfg.shared_root, "exp"))
    ctrl_g2 = {
        "operation_id": "rem_g2_op",
        "operation_type": "worker_remove_v2",
        "group_name": "exp",
        "machine_name": "g2",
        "state": "preparing",
        "terminate_running": False,
        "blockers": [],
    }
    initialize_removal_discovery(cfg, ctrl_g2, gdata)
    for _ in range(32):
        step = advance_removal_discovery_locked(cfg, ctrl_g2, gdata)
        if step.ready or not step.runnable:
            break
    assert step.ready
    assert ctrl_g2["blockers"] == []
    assert ctrl_g2["discovery"]["sensitive"]["1"]["classification"] == "queued_other_home"
    assert ctrl_g2["discovery"]["sensitive"]["2"]["classification"] == "queued_shared"

    # Attempting to remove g1 via real worker removal:
    # - t1_id MUST be a blocker (even though Gather points to g2!)
    # - t2_id MUST NOT be a blocker (even though Gather points to g1, g2 is in durable base placement!)
    result = change_worker(cfg, "exp", "g1", "remove")
    removal_op_id = result["group"]["worker_set"]["g1"]["removal_operation_id"]
    op_path = active_operation_path(cfg, "group_control", removal_op_id)
    for _ in range(32):
        reconcile_worker_removal(cfg, op_path, "exp")
        if read_json(op_path)["group_control"]["state"] in {"waiting_ack", "blocked"}:
            break

    persisted_op = read_json(op_path)["group_control"]
    assert persisted_op["state"] == "waiting_ack"
    assert set(persisted_op["blockers"]) == {t1_id}
    assert persisted_op["discovery"]["sensitive"]["1"]["classification"] == "queued_shared_blocked"
    assert persisted_op["discovery"]["sensitive"]["2"]["classification"] == "queued_shared"
    archive_operation(cfg, "group_control", removal_op_id, read_json(op_path))


# ---------------------------------------------------------------------------
# 3. Crash-safe write-ahead ReadyIndex facade & strictly read-only inspect_health
# ---------------------------------------------------------------------------


def test_ready_index_write_ahead_lifecycle_crash_recovery_and_health(tmp_path: Path) -> None:
    cfg = _make_ranked_project(tmp_path, machine="g1")
    index = ReadyIndex(cfg)
    assert index.inspect_health() == []

    # Bracketed transaction: prepare_locked -> save_task -> publish_locked -> clear_dirty
    t1 = _ranked_task(tmp_path, "task_wa_0001", rank=1, group_name="exp", placement_mode="group")
    gdoc = new_group("exp", "g1")
    gdoc["group"]["worker_set"] = {"g1": new_worker_member(), "g2": new_worker_member()}
    atomic_replace(group_path(cfg.shared_root, "exp"), gdoc)

    state_before = read_ready_v3_state(cfg)
    assert state_before is not None
    op_id = index.prepare_locked(previous_task=None, current_task=t1, op_id="op_wa_1")
    assert ready_v3_dirty_marker_path(cfg.shared_root, op_id).exists()

    # Keep an unrelated dirty marker to verify clear_dirty removes ONLY its own marker
    other_op = index.prepare_locked(
        task_ids=["unrelated_task"],
        old_bucket_keys=[],
        new_buckets=[],
        expected_ready_gen={"unrelated_task": 1},
        op_id="op_other",
    )
    save_task(cfg, t1)
    new_rev = index.publish_locked(previous_task=None, current_task=t1, op_id=op_id)
    assert new_rev > int(state_before["index_revision"])
    index.clear_dirty(op_id)
    assert not ready_v3_dirty_marker_path(cfg.shared_root, op_id).exists()
    assert ready_v3_dirty_marker_path(cfg.shared_root, other_op).exists()
    index.clear_dirty(other_op)
    initialize_rank_authority(cfg, min_rank=0, max_rank=1, revision=1)

    assert index.inspect_health() == []
    assert index.compute_task_relative_position(t1) == 1

    # Simulated crash after prepare_locked + save_task (before publish_locked)
    t2 = _ranked_task(tmp_path, "task_wa_0002", rank=2, group_name="exp", placement_mode="group")
    crash_op = index.prepare_locked(previous_task=None, current_task=t2, op_id="op_crash_2")
    save_task(cfg, t2)
    initialize_rank_authority(cfg, min_rank=0, max_rank=2, revision=2)

    # inspect_health MUST detect dirty marker without mutating any disk file
    before_bytes = _snapshot_tree(cfg.shared_root)
    dirty_findings = index.inspect_health()
    after_bytes = _snapshot_tree(cfg.shared_root)
    assert before_bytes == after_bytes
    assert any(isinstance(f, HealthFinding) and f.code == "ready_v3_dirty_markers" for f in dirty_findings)

    # recover_dirty reconciles t2 into ready_v3 and clears the marker
    assert index.recover_dirty() == 1
    assert not has_dirty_markers(cfg)
    assert not ready_v3_dirty_marker_path(cfg.shared_root, crash_op).exists()
    assert index.compute_task_relative_position(t2) == 2
    assert index.inspect_health() == []


def test_ready_index_subset_cap_precheck_and_submission_hooks(tmp_path: Path) -> None:
    cfg = _make_ranked_project(tmp_path, machine="g1")
    index = ReadyIndex(cfg)

    # Fill MAX_SUBSETS_PER_OWNER distinct machine subsets under standalone
    for i in range(MAX_SUBSETS_PER_OWNER):
        m_a = f"m_{i:03d}_a"
        m_b = f"m_{i:03d}_b"
        t = _ranked_task(
            tmp_path,
            f"subtask_{i:03d}",
            rank=i + 1,
            placement_mode="machines",
            placement_machines=[m_a, m_b],
        )
        op = index.prepare_locked(previous_task=None, current_task=t)
        save_task(cfg, t)
        index.publish_locked(previous_task=None, current_task=t, op_id=op)
        index.clear_dirty(op)
    initialize_rank_authority(cfg, min_rank=0, max_rank=MAX_SUBSETS_PER_OWNER, revision=1)

    overflow_task = _ranked_task(
        tmp_path,
        "subtask_overflow",
        rank=MAX_SUBSETS_PER_OWNER + 1,
        placement_mode="machines",
        placement_machines=["z_extra_a", "z_extra_b"],
    )
    with pytest.raises(RuntimeError, match="subset cap"):
        index.prepare_locked(previous_task=None, current_task=overflow_task)
    assert not task_path(cfg.shared_root, "subtask_overflow").exists()

    # Submission hooks: prepare_submission -> commit_submission -> durable-commit invariant
    sub_id = "sub_op_commit_01"
    s_task = _ranked_task(
        tmp_path,
        "sub_committed_task",
        rank=MAX_SUBSETS_PER_OWNER + 2,
        placement_mode="machines",
        placement_machines=["g1"],
        submission_operation_id=sub_id,
    )
    sdoc = new_submission(
        operation_id=sub_id,
        kind="single",
        key="k1",
        raw_digest="d" * 64,
        machine="g1",
        target_group=None,
        resolved_context={"task_ids": [s_task.task_id]},
    )
    sdoc["submission"]["state"] = "committing"
    sdoc["submission"]["commit_plan"]["allocated_ranks"] = [s_task.queue_rank]
    atomic_replace(submission_path(cfg.shared_root, sub_id), sdoc)

    dirty_op = index.prepare_submission(sub_id, [s_task])
    assert ready_v3_dirty_marker_path(cfg.shared_root, dirty_op).exists()

    # OutcomeUnknown MUST NEVER abort/delete or remove dirty marker
    with pytest.raises(ReadyV3StorageError, match="OutcomeUnknown"):
        index.abort_submission(sub_id, [s_task], outcome_unknown=True)
    assert ready_v3_dirty_marker_path(cfg.shared_root, dirty_op).exists()

    # Persist committed submission + Task, then commit_submission
    save_task(cfg, s_task)
    sdoc["submission"]["state"] = "committed"
    atomic_replace(submission_path(cfg.shared_root, sub_id), sdoc)
    initialize_rank_authority(cfg, min_rank=0, max_rank=s_task.queue_rank, revision=2)
    index.commit_submission(sub_id, [s_task])
    assert not ready_v3_dirty_marker_path(cfg.shared_root, dirty_op).exists()

    # Already-committed submission MUST NEVER be routed into abort_submission
    with pytest.raises(ReadyV3StorageError, match="already-committed"):
        index.abort_submission(sub_id, [s_task])
    assert index.inspect_health() == []

    # Aborted submission cleans up cleanly
    abort_id = "sub_op_abort_02"
    a_task = _ranked_task(
        tmp_path,
        "sub_aborted_task",
        rank=MAX_SUBSETS_PER_OWNER + 3,
        placement_mode="machines",
        placement_machines=["g1"],
        submission_operation_id=abort_id,
    )
    adoc = new_submission(
        operation_id=abort_id,
        kind="single",
        key="k2",
        raw_digest="e" * 64,
        machine="g1",
        target_group=None,
        resolved_context={"task_ids": [a_task.task_id]},
    )
    adoc["submission"]["state"] = "aborted"
    atomic_replace(submission_path(cfg.shared_root, abort_id), adoc)
    a_dirty = index.prepare_submission(abort_id, [a_task])
    assert ready_v3_dirty_marker_path(cfg.shared_root, a_dirty).exists()
    index.abort_submission(abort_id, [a_task])
    assert not ready_v3_dirty_marker_path(cfg.shared_root, a_dirty).exists()


def test_ready_index_inspect_health_detects_corruptions_and_rank_mismatch_readonly(tmp_path: Path) -> None:
    cfg = _make_ranked_project(tmp_path, machine="g1")
    index = ReadyIndex(cfg)

    t1 = _ranked_task(tmp_path, "task_health_01", rank=5, placement_mode="machines", placement_machines=["g1"])
    op = index.prepare_locked(previous_task=None, current_task=t1)
    save_task(cfg, t1)
    index.publish_locked(previous_task=None, current_task=t1, op_id=op)
    index.clear_dirty(op)
    initialize_rank_authority(cfg, min_rank=0, max_rank=5, revision=1)
    assert index.inspect_health() == []

    # 1) Rank authority mismatch (task rank > max_rank)
    initialize_rank_authority(cfg, min_rank=0, max_rank=2, revision=2)
    snap_1 = _snapshot_tree(cfg.shared_root)
    findings_ra = index.inspect_health()
    assert _snapshot_tree(cfg.shared_root) == snap_1
    assert any(
        f.code == "rank_authority_mismatch" and f.severity == "error" and f.task_id == "task_health_01"
        for f in findings_ra
    )
    initialize_rank_authority(cfg, min_rank=0, max_rank=5, revision=3)

    # 2) Owner manifest revision mismatch / missing page
    mpath = ready_v3_owner_manifest_path(cfg.shared_root, "machine.g1")
    mdoc = read_json(mpath)
    mdoc["manifest"]["revision"] += 99
    atomic_replace(mpath, mdoc)
    snap_2 = _snapshot_tree(cfg.shared_root)
    findings_rev = index.inspect_health()
    assert _snapshot_tree(cfg.shared_root) == snap_2
    assert any(f.code == "ready_v3_owner_revision_mismatch" and f.severity == "error" for f in findings_rev)

    # 3) Missing/corrupt state repaired by rebuild & advance_build
    ready_v3_state_path(cfg.shared_root).write_text("CORRUPT", encoding="utf-8")
    snap_3 = _snapshot_tree(cfg.shared_root)
    findings_state = index.inspect_health()
    assert _snapshot_tree(cfg.shared_root) == snap_3
    assert any(f.code == "ready_v3_state_corrupt" and f.severity == "error" for f in findings_state)

    rebuilt = index.rebuild()
    assert rebuilt["state"] == "active"
    assert index.inspect_health() == []
    assert list_matching_buckets(cfg, machine_name="g1", lane="gpu")

    # Compact stale prefix & advance_build
    t1.state["projection"] = "cancelled"
    save_task(cfg, t1)
    removed = index.compact_stale_prefix(
        bucket_address_for_task(t1).bucket_key,
        [(t1.task_id, t1.ready_generation)],
    )
    assert removed == 1
    assert index.advance_build()["state"] == "active"
    assert index.inspect_health() == []

    # Missing rank-authority.json
    rank_authority_path(cfg.shared_root).unlink()
    findings_missing_ra = index.inspect_health()
    assert any(f.code == "rank_authority_missing" and f.severity == "error" for f in findings_missing_ra)


# ---------------------------------------------------------------------------
# 4. Recursive (MappingProxyType + tuple) frozen-payload codec round-trips
# ---------------------------------------------------------------------------


def test_recursive_frozen_payload_round_trips_ready_v3_and_project_io_codecs(tmp_path: Path) -> None:
    # 1) MatchedBucket with non-empty page_bounds
    bucket = MatchedBucket(
        owner_key="group.exp",
        bucket_name="pool.gpu.1",
        bucket_key="group.exp/pool.gpu.1",
        eligibility_key="pool",
        lane="gpu",
        width=1,
        revision=3,
        page_count=2,
        entry_count=4,
        group_name="exp",
        page_bounds=((1, "t1", 2, "t2", 2), (3, "t3", 4, "t4", 2)),
    )
    frozen_bucket = _freeze_json(bucket.to_dict())
    assert isinstance(frozen_bucket, MappingProxyType)
    assert isinstance(frozen_bucket["page_bounds"], tuple)
    assert MatchedBucket.from_dict(frozen_bucket) == bucket

    # 2) RankedContinuation including discovered_buckets, resolved_heads, witness_parts
    cont = RankedContinuation(
        index_revision=7,
        rebuild_generation=1,
        activation_epoch="1" * 32,
        activation_sequence=5,
        after_rank=2,
        after_task_id="t2",
        groups_digest="abcd1234abcd1234",
        lane="gpu",
        admission_role="primary",
        free_capacity=4,
        group_usage_digest="ef0123456789abcd",
        dependency_task_id="dep_t",
        dependency_after_index=1,
        discovery_after_owner="group.exp",
        discovery_done=True,
        discovered_buckets=(bucket,),
        resolved_heads={"group.exp/pool.gpu.1": (0, 1, 2, "t2")},
        witness_phase="post",
        witness_after_owner="group.exp",
        witness_parts=("exp:1:active:0:0",),
        witness_owners_digest="0123456789abcdef",
        cursor_active=True,
    )
    frozen_cont = _freeze_json(cont.to_dict())
    assert isinstance(frozen_cont["discovered_buckets"], tuple)
    assert isinstance(frozen_cont["witness_parts"], tuple)
    assert RankedContinuation.from_dict(frozen_cont) == cont

    # 3) ready_v3 witness + ProjectIORequest / ProjectIOResult round-trips under _freeze_json
    cfg = _make_ranked_project(tmp_path, machine="g1")
    t1 = _ranked_task(tmp_path, "frozen_t1", rank=1, placement_mode="machines", placement_machines=["g1"])
    idx = ReadyIndex(cfg)
    op = idx.prepare_locked(previous_task=None, current_task=t1)
    save_task(cfg, t1)
    idx.publish_locked(previous_task=None, current_task=t1, op_id=op)
    idx.clear_dirty(op)
    witness = capture_ready_v3_witness(cfg)
    assert witness is not None
    frozen_witness = _freeze_json(witness)
    assert isinstance(frozen_witness, MappingProxyType)

    base_meta = {
        "protocol_version": 1,
        "runtime_id": "a" * 64,
        "executor_epoch": "b" * 32,
        "request_id": "c" * 32,
        "project_id": "0123456789abcdef",
        "canonical_shared_root": str(cfg.shared_root),
        "registration_generation": "reg_1",
        "registry_revision": 1,
        "source_revisions": {},
        "provisional_offer_id": None,
        "prepared_at": "2026-12-13T00:00:00Z",
    }

    # 3a) scheduler_observe + ranked witness + continuation
    obs_req = ProjectIORequest(
        **base_meta,
        operation_kind="scheduler_observe",
        parameters={
            "machine_name": "g1",
            "lane": "gpu",
            "admission_role": "primary",
            "cursor_namespace": "ns_1",
            "free_capacity": 2,
            "group_gpu_usage": {"exp": 1},
            "ranked_continuation": cont.to_dict(),
        },
    )
    assert ProjectIORequest.from_dict(_freeze_json(obs_req.to_dict())) == obs_req

    obs_res = ProjectIOResult(
        request=obs_req,
        status="completed",
        reason_code=None,
        completed_at="2026-12-13T00:00:01Z",
        evidence={
            "scheduling_model": "ranked_queue_v1",
            "outcome": "candidate",
            "reason": "candidate_ready",
            "source_revisions": {},
            "candidate": {
                "scheduling_model": "ranked_queue_v1",
                "kind": "ready_v3_bucket_entry",
                "task_id": "frozen_t1",
                "task_revision": 1,
                "ready_generation": 1,
                "queue_rank": 1,
                "group_name": None,
                "admission_role": "primary",
                "lane": "gpu",
                "requested_gpus": 1,
                "requested_cpus": 0,
                "attempt_number": 1,
                "attempt_id": "frozen_t1-attempt-1",
                "fencing_token": 1,
                "bucket_key": "machine.g1/pin.g1.gpu.1",
                "bucket_revision": 1,
            },
            "cursor": None,
            "continuation": cont.to_dict(),
            "witness": witness,
        },
    )
    assert ProjectIOResult.from_dict(_freeze_json(obs_res.to_dict())) == obs_res

    # 3b) scheduler_quiescence_probe & idle_job_probe with ranked_queue_v1 probe_state
    for q_kind in ("scheduler_quiescence_probe", "idle_job_probe"):
        q_params: dict[str, object] = {
            "machine_name": "g1",
            "probe_state": {"scheduling_model": "ranked_queue_v1", "continuation": cont.to_dict()},
        }
        if q_kind == "idle_job_probe":
            q_params.update({"gpu_capacity": 2, "cpu_capacity": 4})
        q_req = ProjectIORequest(**base_meta, operation_kind=q_kind, parameters=q_params)
        assert ProjectIORequest.from_dict(_freeze_json(q_req.to_dict())) == q_req
        q_res = ProjectIOResult(
            request=q_req,
            status="completed",
            reason_code=None,
            completed_at="2026-12-13T00:00:01Z",
            evidence={
                "scheduling_model": "ranked_queue_v1",
                "state": "quiescent",
                "probe_state": {"scheduling_model": "ranked_queue_v1", "continuation": None},
            },
        )
        assert ProjectIOResult.from_dict(_freeze_json(q_res.to_dict())) == q_res

    # 3c) scheduler_primary_probe with ranked_queue_v1 emptiness_witness
    pp_req = ProjectIORequest(
        **base_meta,
        operation_kind="scheduler_primary_probe",
        parameters={
            "machine_name": "g1",
            "lane": "gpu",
            "round_id": "d" * 32,
            "phase": "scan",
            "capacity_digest": hashlib.sha256(b"cap").hexdigest(),
            "visible_capacity": 2,
            "free_capacity": 2,
            "group_gpu_usage": {"exp": 0},
            "probe_state": {"scheduling_model": "ranked_queue_v1", "continuation": cont.to_dict()},
        },
    )
    assert ProjectIORequest.from_dict(_freeze_json(pp_req.to_dict())) == pp_req
    with pytest.raises(ValueError, match="free capacity exceeds visible capacity"):
        ProjectIORequest(
            **base_meta,
            operation_kind="scheduler_primary_probe",
            parameters={**pp_req.parameters, "visible_capacity": 1},
        )
    pp_res = ProjectIOResult(
        request=pp_req,
        status="completed",
        reason_code=None,
        completed_at="2026-12-13T00:00:01Z",
        evidence={
            "scheduling_model": "ranked_queue_v1",
            "demand": "no_primary_demand",
            "probe_state": {"scheduling_model": "ranked_queue_v1", "continuation": None},
            "route_revisions": None,
            "emptiness_witness": {
                **witness,
                "min_aggregation_needed": None,
                "min_exceeded_visible_needed": None,
                "limit_blocked_group_usage": {"exp": 1},
                "earliest_offer_deadline_utc": None,
            },
        },
    )
    assert ProjectIOResult.from_dict(_freeze_json(pp_res.to_dict())) == pp_res

    # 3d) scheduler_verify_primary_emptiness + scheduler_ready_index_build + scheduler_claim
    emp_req = ProjectIORequest(
        **base_meta,
        operation_kind="scheduler_verify_primary_emptiness",
        parameters={
            "lane": "gpu",
            "round_id": "e" * 32,
            "targets": [
                {
                    **witness,
                    "project_id": "0123456789abcdef",
                    "shared_root": str(cfg.shared_root),
                    "machine_name": "g1",
                }
            ],
        },
    )
    assert ProjectIORequest.from_dict(_freeze_json(emp_req.to_dict())) == emp_req
    emp_res = ProjectIOResult(
        request=emp_req,
        status="completed",
        reason_code=None,
        completed_at="2026-12-13T00:00:01Z",
        evidence={"verified_project_ids": ["0123456789abcdef"], "stale_project_ids": []},
    )
    assert ProjectIOResult.from_dict(_freeze_json(emp_res.to_dict())) == emp_res

    build_req = ProjectIORequest(
        **base_meta,
        operation_kind="scheduler_ready_index_build",
        parameters={"machine_name": "g1"},
    )
    assert ProjectIORequest.from_dict(_freeze_json(build_req.to_dict())) == build_req
    build_res = ProjectIOResult(
        request=build_req,
        status="completed",
        reason_code=None,
        completed_at="2026-12-13T00:00:01Z",
        evidence={"state": "active", "revision": 2, "build_id": None, "phase": None},
    )
    assert ProjectIOResult.from_dict(_freeze_json(build_res.to_dict())) == build_res

    claim_meta = {**base_meta, "provisional_offer_id": "0011223344556677"}
    claim_req = ProjectIORequest(
        **claim_meta,
        operation_kind="scheduler_claim",
        parameters={
            "machine_name": "g1",
            "lane": "gpu",
            "admission_role": "primary",
            "candidate": _json_copy(obs_res.evidence["candidate"]),
            "offer": {
                "offer_id": "0011223344556677",
                "acquisition_id": "1122334455667788",
                "reservation_id": "0011223344556677",
                "executor_epoch": "b" * 32,
                "request_id": "c" * 32,
                "project_id": "0123456789abcdef",
                "shared_root": str(cfg.shared_root),
                "registration_generation": "reg_1",
                "task_id": "frozen_t1",
                "attempt_id": "frozen_t1-attempt-1",
                "attempt_number": 1,
                "fencing_token": 1,
                "lane": "gpu",
                "gpu_ids": [0],
                "cpu_slots": 0,
                "group_name": None,
                "group_dispatch_epoch": None,
                "group_worker_set_epoch": None,
                "worker_state_epoch": None,
                "worker_scheduling_role": None,
                "gpu_limit_gpus": None,
                "admitted_as_borrow": False,
            },
            "cursor": None,
        },
    )
    assert ProjectIORequest.from_dict(_freeze_json(claim_req.to_dict())) == claim_req
    claim_res = ProjectIOResult(
        request=claim_req,
        status="completed",
        reason_code=None,
        completed_at="2026-12-13T00:00:01Z",
        evidence={
            "outcome": "claimed",
            "attempt_id": "frozen_t1-attempt-1",
            "attempt_number": 1,
            "fencing_token": 1,
            "reservation_id": "0011223344556677",
            "gpu_ids": [0],
            "cpu_slots": 0,
            "cursor_routes": None,
        },
    )
    assert ProjectIOResult.from_dict(_freeze_json(claim_res.to_dict())) == claim_res
