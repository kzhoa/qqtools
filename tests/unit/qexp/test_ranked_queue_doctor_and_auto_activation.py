"""Real-boundary unit tests for ranked-queue-v1 doctor/maintenance/cleanup and L1 auto-activation."""

from __future__ import annotations

import ast
import hashlib
import shutil
from pathlib import Path

from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.agent.upgrade_discovery import (
    advance_registered_upgrades,
    discover_registered_upgrades,
    inspect_registered_upgrades,
)
from qqtools.plugins.qexp.commands.cleanup import _cleanup_required_machines, clean
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.doctor import rebuild_indexes, repair_metadata, verify_integrity
from qqtools.plugins.qexp.layout import ensure_shared_layout
from qqtools.plugins.qexp.runtime import maintenance_full_audit, maintenance_service
from qqtools.plugins.qexp.runtime.attempt_logs import initialize_empty_log_inventory
from qqtools.plugins.qexp.runtime.dependency_projection import (
    advance_rebuild,
    initialize_empty_projection,
    mark_degraded,
)
from qqtools.plugins.qexp.runtime.group_discovery.activation import initialize_empty_group_service
from qqtools.plugins.qexp.runtime.group_namespace import (
    activate_group_authority_locked,
    initialize_group_authority,
    inspect_group_authority,
)
from qqtools.plugins.qexp.runtime.group_working_set import initialize_index as initialize_group_working_set
from qqtools.plugins.qexp.runtime.lease import default_lease_policy_document
from qqtools.plugins.qexp.runtime.locks import schema_lock
from qqtools.plugins.qexp.runtime.maintenance_outbox import activate_work, prepare_work
from qqtools.plugins.qexp.runtime.observation.projection import initialize_empty as initialize_observation_empty
from qqtools.plugins.qexp.runtime.paths import (
    attempt_path,
    group_path,
    machine_path,
    machine_registration_path,
    shared_paths,
    submission_path,
    task_path,
)
from qqtools.plugins.qexp.runtime.project_contract import validate_project_layout, validate_root_contract
from qqtools.plugins.qexp.runtime.project_format import (
    PROJECT_FORMAT_VERSION,
    RANKED_QUEUE_CAPABILITY,
    TASK_EVENTS_CAPABILITY,
    is_ranked_queue_activating,
    is_ranked_queue_project,
    project_id,
    read_project_schema,
    schema_version_path,
    validate_project_schema_for_activation,
)
from qqtools.plugins.qexp.runtime.rank_authority import (
    initialize_rank_authority,
    rank_authority_path,
    read_rank_authority,
)
from qqtools.plugins.qexp.runtime.ready_v3 import (
    BucketEntry,
    BucketMutation,
    ReadyIndex,
    apply_task_ready_v3_update,
    bucket_address_for_task,
    ensure_ready_v3_initialized,
    list_matching_buckets,
    ready_v3_dirty_dir,
    ready_v3_owners_path,
)
from qqtools.plugins.qexp.runtime.records import (
    RECORD_SCHEMA_VERSION,
    AttemptRecord,
    TaskRecord,
    TaskSpec,
    new_group,
    new_id,
    new_worker_member,
    utc_now,
)
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.submission_control import initialize_empty as initialize_submission_control_empty
from qqtools.plugins.qexp.runtime.tasks import load_task
from qqtools.plugins.qexp.runtime.upgrade.ranked_queue_activation import activate_ranked_queue

REPO_ROOT = Path(__file__).resolve().parents[3]
OWNED_SOURCE_FILES = (
    "src/qqtools/plugins/qexp/doctor.py",
    "src/qqtools/plugins/qexp/runtime/maintenance_full_audit.py",
    "src/qqtools/plugins/qexp/runtime/maintenance_service.py",
    "src/qqtools/plugins/qexp/runtime/maintenance_steps.py",
    "src/qqtools/plugins/qexp/runtime/group_namespace.py",
    "src/qqtools/plugins/qexp/runtime/cleanup_maintenance.py",
    "src/qqtools/plugins/qexp/commands/cleanup.py",
    "src/qqtools/plugins/qexp/runtime/project_contract.py",
    "src/qqtools/plugins/qexp/agent/upgrade_discovery.py",
)


def _make_full_ranked_project(tmp_path: Path, machine: str = "g1") -> RootConfig:
    """Create a complete ranked-queue-v1 Project WITHOUT legacy ready/ or availability/ or offer-deadlines/."""
    project_root = tmp_path / "project"
    shared_root = project_root / ".qexp"
    runtime_root = tmp_path / "runtime"
    shared_root.mkdir(parents=True, exist_ok=True)
    runtime_root.mkdir(parents=True, exist_ok=True)
    cfg = RootConfig(
        shared_root=shared_root,
        project_root=project_root,
        machine_name=machine,
        runtime_root=runtime_root,
    )
    ensure_shared_layout(cfg)

    # Explicitly remove legacy directories that ranked-queue-v1 does not require
    for obsolete_dir in (
        shared_root / "indexes" / "ready",
        shared_root / "indexes" / "offer-deadlines",
        shared_root / "operations" / "availability",
    ):
        if obsolete_dir.exists():
            shutil.rmtree(obsolete_dir)

    pid = project_id(shared_root)
    assert initialize_empty_log_inventory(shared_root, pid)
    atomic_replace(
        shared_paths(shared_root)["project"] / "identity.json",
        {"project": {"project_id": pid, "shared_root": str(shared_root)}},
    )
    atomic_replace(
        schema_version_path(cfg),
        {
            "schema": {
                "name": "qexp-runtime",
                "version": PROJECT_FORMAT_VERSION,
                "minimum_reader_version": PROJECT_FORMAT_VERSION,
                "created_at": utc_now(),
                "required_capabilities": [TASK_EVENTS_CAPABILITY, RANKED_QUEUE_CAPABILITY],
            }
        },
    )
    initialize_empty_projection(cfg)
    initialize_group_authority(shared_root, pid)
    initialize_empty_group_service(cfg)
    initialize_group_working_set(shared_root)
    initialize_observation_empty(cfg)
    initialize_submission_control_empty(cfg)
    initialize_rank_authority(cfg, min_rank=0, max_rank=0, revision=0)
    ensure_ready_v3_initialized(cfg)
    atomic_replace(shared_paths(shared_root)["lease_policy"], default_lease_policy_document())
    atomic_replace(
        machine_path(shared_root, machine),
        {"machine": {"machine_name": machine, "agent_runtime": "machine", "runtime_root": str(runtime_root)}},
    )
    return cfg


def _make_legacy_cursor_project(tmp_path: Path, machine: str = "g1") -> RootConfig:
    """Create a complete un-activated legacy cursor_v1 Project for L1 upgrade-discovery testing."""
    cfg = _make_full_ranked_project(tmp_path, machine=machine)
    shutil.rmtree(cfg.shared_root / "indexes" / "ready_v3", ignore_errors=True)
    rank_authority_path(cfg.shared_root).unlink(missing_ok=True)
    atomic_replace(
        schema_version_path(cfg),
        {
            "schema": {
                "name": "qexp-runtime",
                "version": PROJECT_FORMAT_VERSION,
                "minimum_reader_version": PROJECT_FORMAT_VERSION,
                "created_at": utc_now(),
                "required_capabilities": [TASK_EVENTS_CAPABILITY],
            }
        },
    )
    return cfg


def _write_committed_submission(
    cfg: RootConfig, operation_id: str, task_ids: list[str], ranks: list[int] | None = None
) -> None:
    now = utc_now()
    sub: dict[str, object] = {
        "operation_id": operation_id,
        "state": "committed",
        "created_at": now,
        "updated_at": now,
        "resolved_context": {"task_ids": list(task_ids)},
    }
    if ranks is not None:
        sub["allocated_ranks"] = list(ranks)
    atomic_replace(
        submission_path(cfg.shared_root, operation_id),
        {
            "meta": {
                "schema_version": RECORD_SCHEMA_VERSION,
                "revision": 1,
                "created_at": now,
                "updated_at": now,
            },
            "submission": sub,
        },
    )


def _add_group(cfg: RootConfig, name: str, workers: list[str], *, next_seq: int = 1) -> None:
    group = new_group(name, cfg.machine_name)
    group["group"]["dispatch_state"] = "active"
    group["group"]["next_membership_sequence"] = next_seq
    group["group"]["worker_set"] = {
        m: new_worker_member(scheduling_role="primary", gpu_limit_gpus=None) for m in workers
    }
    atomic_replace(group_path(cfg.shared_root, name), group)


def _add_committed_ranked_task(
    cfg: RootConfig,
    task_id: str,
    *,
    rank: int,
    submission_id: str,
    group_name: str | None = None,
    group_seq: int | None = None,
    placement_mode: str | None = None,
    placement_machines: list[str] | None = None,
    phase: str = "queued",
) -> TaskRecord:
    spec = TaskSpec(command=["echo", task_id], working_directory=str(cfg.project_root), requested_gpus=1, lane="gpu")
    task = TaskRecord.new_ranked(
        task_id=task_id,
        machine=cfg.machine_name,
        spec=spec,
        queue_rank=rank,
        group_name=group_name,
        operation_id=submission_id,
        placement_mode=placement_mode,
        placement_machines=placement_machines,
    )
    task.group_membership_sequence = group_seq
    task.ready_generation = 1
    task.state["projection"] = phase
    if phase in {"succeeded", "failed", "cancelled"}:
        task.state["reason"] = f"test_{phase}"
    atomic_replace(task_path(cfg.shared_root, task_id), task.to_dict())
    if phase == "queued":
        apply_task_ready_v3_update(cfg, previous_task=None, current_task=task)
    return task


def _legacy_task_doc(
    *,
    task_id: str,
    machine: str,
    spec: TaskSpec,
    operation_id: str | None = None,
    group_name: str | None = None,
    group_seq: int | None = None,
    sharing_mode: str = "private",
    fallback_machines: str | list[str] = "group",
    phase: str = "queued",
) -> dict[str, object]:
    raw = TaskRecord.new_ranked(
        task_id=task_id,
        machine=machine,
        spec=spec,
        queue_rank=1,
        group_name=group_name,
        operation_id=operation_id,
    ).to_dict()
    task_body = raw["task"]
    task_body.pop("placement")
    task_body.pop("scheduling")
    task_body["group_membership_sequence"] = group_seq
    task_body["placement_policy"] = {
        "home_machine": machine,
        "sharing_mode": sharing_mode,
        "fallback_constraint": fallback_machines,
        "offer_after_seconds": None,
    }
    task_body["placement_runtime"] = {
        "queue_scope": "home",
        "offer_eligible_at": None,
        "offer_clock_evidence": None,
    }
    task_body["state"]["projection"] = phase
    return raw


def _snapshot_tree(root: Path) -> dict[str, tuple[int, bytes]]:
    snapshot: dict[str, tuple[int, bytes]] = {}
    if not root.exists():
        return snapshot
    for path in sorted(root.rglob("*")):
        rel = str(path.relative_to(root))
        st = path.lstat()
        if path.is_file() and not path.is_symlink():
            digest = hashlib.sha256(path.read_bytes()).digest()
            snapshot[rel] = (st.st_size, digest)
        else:
            snapshot[rel] = (st.st_mode, b"")
    return snapshot


def _finish_repair(cfg: RootConfig) -> dict[str, object]:
    repaired_all: list[str] = []
    last: dict[str, object] = {}
    for _ in range(128):
        last = repair_metadata(cfg, reservation_runtime_root=cfg.runtime_root)
        repaired_all.extend(last["repaired"])
        if last["complete"] or last["outcome"] == "blocked":
            return {**last, "all_repaired": repaired_all}
    raise AssertionError(f"repair_metadata did not converge within 128 slices: {last}")


def _register_peer_on_project(
    cfg: RootConfig,
    machine_name: str,
    *,
    caps: list[str],
    state: str = "eligible",
    runtime_root: Path | None = None,
) -> None:
    pid = project_id(cfg.shared_root)
    rt = runtime_root or (cfg.runtime_root.parent / f"rt-{machine_name}")
    rt.mkdir(parents=True, exist_ok=True)
    atomic_replace(
        machine_path(cfg.shared_root, machine_name),
        {"machine": {"machine_name": machine_name, "agent_runtime": "machine", "runtime_root": str(rt)}},
    )
    reg_body: dict[str, object] = {
        "version": 1,
        "project_id": pid,
        "shared_root": str(cfg.shared_root),
        "machine_name": machine_name,
        "generation": f"gen-{machine_name}",
        "runtime_instance_id": f"inst-{machine_name}",
        "runtime_root": str(rt),
        "state": state,
        "eligibility_expires_at": "2099-01-01T00:00:00Z",
        "registered_at": utc_now(),
        "recovery_prepared": True,
    }
    if state == "retired":
        reg_body.update(
            {
                "retired_generation": f"gen-{machine_name}",
                "retired_at": utc_now(),
                "retired_by_machine": cfg.machine_name,
                "retired_reason": "test_retired",
            }
        )
    atomic_replace(
        machine_registration_path(cfg.shared_root, machine_name),
        {"registration": reg_body},
    )
    atomic_replace(
        shared_paths(cfg.shared_root)["machines"] / machine_name / "state" / "agent.json",
        {
            "agent": {
                "machine_name": machine_name,
                "registration_generation": f"gen-{machine_name}",
                "observed_state": "active",
                "heartbeat_at": utc_now(),
                "heartbeat_interval_seconds": 30.0,
                "writer_capabilities": list(caps),
            }
        },
    )


# ---------------------------------------------------------------------------
# 1. Static & layout boundary contracts across owned files
# ---------------------------------------------------------------------------


def test_owned_modules_have_zero_legacy_ready_availability_or_raw_placement_reads() -> None:
    assert maintenance_full_audit.PHASES == (
        "submission",
        "cleanup",
        "group_cancel",
        "orphan_recovery",
        "rank_authority",
        "ready_v3",
        "task_observation",
        "submission_control",
        "final_verification",
    )
    for rel_path in OWNED_SOURCE_FILES:
        source_path = REPO_ROOT / rel_path
        tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=rel_path)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                parts = mod.split(".")
                assert "availability" not in parts, f"{rel_path}:{node.lineno} imports availability: {mod}"
                assert "ready" not in parts, f"{rel_path}:{node.lineno} imports legacy ready: {mod}"
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    parts = alias.name.split(".")
                    assert "availability" not in parts, f"{rel_path}:{node.lineno} imports availability"
                    assert "ready" not in parts, f"{rel_path}:{node.lineno} imports legacy ready"
            elif isinstance(node, ast.Attribute):
                assert node.attr not in {"placement_policy", "placement_runtime"}, (
                    f"{rel_path}:{node.lineno} accesses raw {node.attr}"
                )


def test_project_contract_and_group_authority_succeed_without_legacy_directories(tmp_path: Path) -> None:
    cfg = _make_full_ranked_project(tmp_path)
    assert not (cfg.shared_root / "indexes" / "ready").exists()
    assert not (cfg.shared_root / "indexes" / "offer-deadlines").exists()
    assert not (cfg.shared_root / "operations" / "availability").exists()

    validate_project_layout(cfg)
    validate_root_contract(cfg)
    assert inspect_group_authority(cfg) == {"state": "active", "directory": "groups-v2", "diagnostic_only": True}
    with schema_lock(cfg.shared_root):
        assert activate_group_authority_locked(cfg) is True
    assert not (cfg.shared_root / "indexes" / "ready").exists()


# ---------------------------------------------------------------------------
# 2. Strictly read-only doctor.verify_integrity() on healthy ranked Projects
# ---------------------------------------------------------------------------


def test_doctor_verify_integrity_healthy_and_strictly_readonly_on_ranked_project(tmp_path: Path) -> None:
    cfg = _make_full_ranked_project(tmp_path, machine="g1")
    _add_group(cfg, "grp", ["g1", "g2"], next_seq=3)

    _write_committed_submission(cfg, "sub001", ["task_stand01", "task_group01", "task_sub0001"], ranks=[1, 2, 3])
    _write_committed_submission(cfg, "sub_hist01", ["hist_term001"])
    initialize_rank_authority(cfg, min_rank=0, max_rank=3, revision=1)

    _add_committed_ranked_task(cfg, "task_stand01", rank=1, submission_id="sub001")
    _add_committed_ranked_task(
        cfg,
        "task_group01",
        rank=2,
        submission_id="sub001",
        group_name="grp",
        group_seq=1,
        placement_mode="group",
    )
    _add_committed_ranked_task(
        cfg,
        "task_sub0001",
        rank=3,
        submission_id="sub001",
        group_name="grp",
        group_seq=2,
        placement_mode="machines",
        placement_machines=["g1", "g2"],
    )

    # Also store a historical terminal legacy TaskRecord JSON on disk
    legacy_spec = TaskSpec(command=["echo", "hist"], working_directory=str(cfg.project_root), requested_gpus=1)
    hist_dict = _legacy_task_doc(
        task_id="hist_term001",
        machine="g1",
        spec=legacy_spec,
        operation_id="sub_hist01",
        phase="succeeded",
    )
    atomic_replace(task_path(cfg.shared_root, "hist_term001"), hist_dict)

    # Remove schema.lock before verify_integrity so we also prove verify_integrity does not create lock files
    (cfg.shared_root / "locks" / "schema.lock").unlink(missing_ok=True)

    shared_before = _snapshot_tree(cfg.shared_root)
    runtime_before = _snapshot_tree(cfg.runtime_root)

    report = verify_integrity(cfg, reservation_runtime_root=cfg.runtime_root)

    assert report["healthy"] is True, report
    assert report["complete"] is True
    assert report["outcome"] == "healthy"
    assert report["issues"] == []
    assert report["tasks_checked"] == 4
    assert report["ready_v3"]["state"] == "active"
    assert report["rank_authority"]["state"] == "active"
    assert report["rank_authority"]["max_rank"] == 3
    assert not (cfg.shared_root / "indexes" / "ready").exists()
    assert _snapshot_tree(cfg.shared_root) == shared_before
    assert _snapshot_tree(cfg.runtime_root) == runtime_before


# ---------------------------------------------------------------------------
# 3. doctor.verify_integrity() + doctor.repair_metadata() for ready_v3 & rank_authority
# ---------------------------------------------------------------------------


def test_doctor_detects_and_repairs_rank_authority_corruption_and_mismatch(tmp_path: Path) -> None:
    cfg = _make_full_ranked_project(tmp_path, machine="g1")
    _write_committed_submission(cfg, "sub_ra", ["task_ra_0001", "task_ra_0002"], ranks=[5, 12])
    initialize_rank_authority(cfg, min_rank=0, max_rank=12, revision=1)
    _add_committed_ranked_task(cfg, "task_ra_0001", rank=5, submission_id="sub_ra")
    _add_committed_ranked_task(cfg, "task_ra_0002", rank=12, submission_id="sub_ra")

    # 1. Corrupt rank-authority.json
    ra_file = rank_authority_path(cfg.shared_root)
    ra_file.write_text("{corrupt-json", encoding="utf-8")

    bad_report = verify_integrity(cfg, reservation_runtime_root=cfg.runtime_root)
    assert bad_report["healthy"] is False
    assert any(item["code"] == "rank_authority_corrupt" for item in bad_report["issues"])

    repair_res = _finish_repair(cfg)
    assert repair_res["complete"] is True
    assert "rank_authority" in repair_res["all_repaired"]
    assert not (cfg.shared_root / "indexes" / "ready").exists()
    repaired_ra = read_rank_authority(cfg)
    assert repaired_ra["min_rank"] <= 0
    assert repaired_ra["max_rank"] >= 12

    healthy_report = verify_integrity(cfg, reservation_runtime_root=cfg.runtime_root)
    assert healthy_report["healthy"] is True
    assert healthy_report["issues"] == []

    # 2. Reset rank-authority.json bounds too narrow (mismatch against existing rank 12)
    initialize_rank_authority(cfg, min_rank=0, max_rank=2, revision=3)
    mismatch_report = verify_integrity(cfg, reservation_runtime_root=cfg.runtime_root)
    assert mismatch_report["healthy"] is False
    assert any(item["code"] == "rank_authority_mismatch" for item in mismatch_report["issues"])

    repair_res_2 = _finish_repair(cfg)
    assert repair_res_2["complete"] is True
    assert "rank_authority" in repair_res_2["all_repaired"]
    assert read_rank_authority(cfg)["max_rank"] == 12
    assert verify_integrity(cfg, reservation_runtime_root=cfg.runtime_root)["healthy"] is True


def test_doctor_and_outbox_recover_ready_v3_dirty_markers_and_structural_damage(tmp_path: Path) -> None:
    cfg = _make_full_ranked_project(tmp_path, machine="g1")
    _add_group(cfg, "grp", ["g1", "g2"], next_seq=2)
    _write_committed_submission(cfg, "sub_rv3", ["t_rv3_1", "t_rv3_2"], ranks=[1, 2])
    initialize_rank_authority(cfg, min_rank=0, max_rank=2, revision=1)

    t1 = _add_committed_ranked_task(cfg, "t_rv3_1", rank=1, submission_id="sub_rv3")
    t2 = _add_committed_ranked_task(
        cfg,
        "t_rv3_2",
        rank=2,
        submission_id="sub_rv3",
        group_name="grp",
        group_seq=1,
        placement_mode="machines",
        placement_machines=["g1", "g2"],
    )

    # 1. Leave an unrecovered write-ahead dirty marker and advance via maintenance_service outbox
    idx = ReadyIndex(cfg)
    op_id = idx.prepare_locked(previous_task=t1, current_task=t1, op_id="dirty_op_01")
    assert (ready_v3_dirty_dir(cfg.shared_root) / f"{op_id}.json").exists()

    dirty_report = verify_integrity(cfg, reservation_runtime_root=cfg.runtime_root)
    assert dirty_report["healthy"] is False
    assert any(item["code"] == "ready_v3_dirty_markers" for item in dirty_report["issues"])

    work_gen = new_id()
    desc = prepare_work(cfg, kind="ready_v3", target_id="project", work_generation=work_gen, phase="audit", cursor={})
    activate_work(cfg, desc)
    outbox_res = maintenance_service.advance_maintenance_work(cfg, reservation_runtime_root=cfg.runtime_root)
    assert outbox_res["maintenance_state"] == "completed"
    assert not (ready_v3_dirty_dir(cfg.shared_root) / f"{op_id}.json").exists()
    assert verify_integrity(cfg, reservation_runtime_root=cfg.runtime_root)["healthy"] is True

    # 2. Corrupt ready_v3 owners.json, delete owner bucket pages, and drop a corrupt dirty marker file
    ready_v3_owners_path(cfg.shared_root).write_text("{corrupt", encoding="utf-8")
    shutil.rmtree(cfg.shared_root / "indexes" / "ready_v3" / "owners", ignore_errors=True)
    corrupt_dirty = ready_v3_dirty_dir(cfg.shared_root) / "corrupt_marker.json"
    corrupt_dirty.parent.mkdir(parents=True, exist_ok=True)
    corrupt_dirty.write_text("{bad-marker", encoding="utf-8")

    damaged_report = verify_integrity(cfg, reservation_runtime_root=cfg.runtime_root)
    assert damaged_report["healthy"] is False
    damaged_codes = {item["code"] for item in damaged_report["issues"]}
    assert "ready_v3_owners_corrupt" in damaged_codes
    assert "ready_v3_dirty_marker_corrupt" in damaged_codes

    repair_res = _finish_repair(cfg)
    assert repair_res["complete"] is True
    assert "ready_v3" in repair_res["all_repaired"]
    assert not corrupt_dirty.exists()
    assert not (cfg.shared_root / "indexes" / "ready").exists()

    post_report = verify_integrity(cfg, reservation_runtime_root=cfg.runtime_root)
    assert post_report["healthy"] is True, post_report
    assert post_report["issues"] == []

    # Both tasks are re-indexed and discoverable in ready_v3
    buckets = list_matching_buckets(cfg, machine_name="g1", lane="gpu")
    indexed_ids = {
        t1.task_id,
        t2.task_id,
    }
    assert len(buckets) == 2
    assert rebuild_indexes(cfg)["rebuilt"] is True
    assert verify_integrity(cfg, reservation_runtime_root=cfg.runtime_root)["tasks_checked"] == len(indexed_ids)


# ---------------------------------------------------------------------------
# 4. Cleanup on ranked terminal Tasks & decoded historical terminal legacy Tasks
# ---------------------------------------------------------------------------


def test_cleanup_handles_ranked_and_historical_terminal_tasks_without_legacy_ready(tmp_path: Path) -> None:
    cfg = _make_full_ranked_project(tmp_path, machine="g1")
    _add_group(cfg, "grp", ["g1", "g2"], next_seq=3)
    _write_committed_submission(cfg, "sub_clean", ["ranked_done1", "ranked_sub_done", "hist_done01"], ranks=[1, 2, 3])
    initialize_rank_authority(cfg, min_rank=0, max_rank=3, revision=1)

    ranked_done = _add_committed_ranked_task(
        cfg,
        "ranked_done1",
        rank=1,
        submission_id="sub_clean",
        phase="succeeded",
    )
    ranked_sub_done = _add_committed_ranked_task(
        cfg,
        "ranked_sub_done",
        rank=2,
        submission_id="sub_clean",
        group_name="grp",
        group_seq=1,
        placement_mode="machines",
        placement_machines=["g1", "g2"],
        phase="failed",
    )

    # Historical terminal legacy TaskRecord on disk (spillover with fallback list -> normalized to base_placement)
    spec = TaskSpec(command=["echo", "hist"], working_directory=str(cfg.project_root), requested_gpus=1)
    legacy_raw = _legacy_task_doc(
        task_id="hist_done01",
        machine="g1",
        spec=spec,
        group_name="grp",
        group_seq=2,
        operation_id="sub_clean",
        sharing_mode="spillover",
        fallback_machines=["g2"],
        phase="failed",
    )
    atomic_replace(task_path(cfg.shared_root, "hist_done01"), legacy_raw)
    mark_degraded(cfg, "seed_tasks_for_cleanup_test")
    while advance_rebuild(cfg, max_items=64)["state"] != "complete":
        pass
    decoded_hist = load_task(cfg, "hist_done01")
    assert decoded_hist.placement_policy is None
    assert decoded_hist.placement is not None

    # Verify _cleanup_required_machines uses base_placement(task) cleanly for both shapes
    assert _cleanup_required_machines(cfg, ranked_done) == ["g1"]
    assert _cleanup_required_machines(cfg, ranked_sub_done) == ["g1", "g2"]
    assert _cleanup_required_machines(cfg, decoded_hist) == ["g1", "g2"]

    # Clean single-machine ranked terminal task directly
    clean_res = clean(cfg, task_id="ranked_done1", reservation_runtime_root=cfg.runtime_root)
    assert clean_res["outcome"] == "completed"
    assert clean_res["removed_task_ids"] == ["ranked_done1"]
    assert "group_ready_member_archive_cleanup" not in clean_res
    assert not task_path(cfg.shared_root, "ranked_done1").exists()
    assert not (cfg.shared_root / "indexes" / "ready").exists()

    # Clean multi-machine historical terminal task across g1 and g2, finishing finalization via repair_metadata
    clean_multi = clean(cfg, task_id="hist_done01", reservation_runtime_root=cfg.runtime_root)
    assert clean_multi["outcome"] == "waiting"
    assert clean_multi["pending_task_ids"] == ["hist_done01"]

    cfg_g2 = RootConfig(
        shared_root=cfg.shared_root,
        project_root=cfg.project_root,
        machine_name="g2",
        runtime_root=tmp_path / "rt-g2",
    )
    cfg_g2.runtime_root.mkdir(parents=True, exist_ok=True)
    repair_g2 = _finish_repair(cfg_g2)
    assert repair_g2["complete"] is True
    assert not task_path(cfg.shared_root, "hist_done01").exists()
    assert not (cfg.shared_root / "indexes" / "ready").exists()
    assert verify_integrity(cfg, reservation_runtime_root=cfg.runtime_root)["healthy"] is True


# ---------------------------------------------------------------------------
# 5. agent/upgrade_discovery.py L1 peer-gated automatic activation of legacy cursor_v1 Projects
# ---------------------------------------------------------------------------


def test_upgrade_discovery_skips_legacy_project_until_all_active_peers_advertise_ranked_queue(tmp_path: Path) -> None:
    cfg = _make_full_ranked_project(tmp_path / "legacy_proj", machine="g1")
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "g1", agent_mode="on_demand")
    binding = runtime.add_binding(cfg.shared_root, "g1")

    # Simulate an existing registered Project on disk prior to machine-rolling upgrade to 1.5.0
    shutil.rmtree(cfg.shared_root / "indexes" / "ready_v3", ignore_errors=True)
    rank_authority_path(cfg.shared_root).unlink(missing_ok=True)
    atomic_replace(
        schema_version_path(cfg),
        {
            "schema": {
                "name": "qexp-runtime",
                "version": PROJECT_FORMAT_VERSION,
                "minimum_reader_version": PROJECT_FORMAT_VERSION,
                "created_at": utc_now(),
                "required_capabilities": [TASK_EVENTS_CAPABILITY],
            }
        },
    )
    _add_group(cfg, "grp", ["g1", "g2"], next_seq=3)

    # Populate 2 live queued cursor_v1 tasks + 1 historical failed cursor_v1 task
    _write_committed_submission(cfg, "sub_leg", ["leg_live_1", "leg_live_2", "leg_hist_1"])
    spec = TaskSpec(command=["echo", "leg"], working_directory=str(cfg.project_root), requested_gpus=1)
    t_live_1_raw = _legacy_task_doc(task_id="leg_live_1", machine="g1", spec=spec, operation_id="sub_leg")
    t_live_2_raw = _legacy_task_doc(
        task_id="leg_live_2",
        machine="g1",
        spec=spec,
        group_name="grp",
        group_seq=1,
        operation_id="sub_leg",
        sharing_mode="spillover",
        fallback_machines=["g2"],
    )
    t_hist_1_raw = _legacy_task_doc(
        task_id="leg_hist_1",
        machine="g1",
        spec=spec,
        operation_id="sub_leg",
        phase="failed",
    )
    t_hist_1 = TaskRecord.from_dict(t_hist_1_raw)
    hist_attempt = AttemptRecord.claimed(
        t_hist_1,
        "g1",
        [0],
        "res-leg-1",
        1,
        authority_mode="holder_bound",
        clock_evidence=None,
        attempt_id="leg_hist_1-attempt-1",
    )
    hist_attempt.phase = "failed"
    hist_attempt.authority_mode = None
    t_hist_1_raw["task"]["attempt_control"].update(
        {"next_attempt_number": 2, "current_attempt_id": None, "current_attempt_number": 1}
    )
    atomic_replace(task_path(cfg.shared_root, "leg_live_1"), t_live_1_raw)
    atomic_replace(task_path(cfg.shared_root, "leg_live_2"), t_live_2_raw)
    atomic_replace(task_path(cfg.shared_root, "leg_hist_1"), t_hist_1_raw)
    atomic_replace(attempt_path(cfg.shared_root, "leg_hist_1", 1), hist_attempt.to_dict())

    # Publish fresh agent.json for bound local machine g1 (ranked-capable),
    # active peer g2 (lacking ranked-queue-v1), and retired peer g_old (lacking ranked-queue-v1).
    atomic_replace(
        shared_paths(cfg.shared_root)["machines"] / "g1" / "state" / "agent.json",
        {
            "agent": {
                "machine_name": "g1",
                "registration_generation": binding.registration_generation,
                "observed_state": "active",
                "heartbeat_at": utc_now(),
                "heartbeat_interval_seconds": 30.0,
                "writer_capabilities": [TASK_EVENTS_CAPABILITY, RANKED_QUEUE_CAPABILITY],
            }
        },
    )
    _register_peer_on_project(
        cfg,
        "g2",
        caps=["ready-v2", "group-ready-members-v1"],
    )
    _register_peer_on_project(
        cfg,
        "g_old",
        caps=["ready-v2"],
        state="retired",
    )

    # Phase 1: While active peer g2 lacks ranked-queue-v1, discovery & advance MUST skip activation!
    inspected = inspect_registered_upgrades(runtime)
    assert inspected["aggregate_state"] == "pending"
    assert inspected["pending_project_ids"] == [binding.project_id]
    upg_status = inspected["projects"][0]["upgrade"]
    assert upg_status["root_state"] == "legacy"
    assert upg_status["state"] == "waiting"
    assert upg_status["can_run"] is False
    assert upg_status["admission_blocked"] is True
    assert upg_status["blockers"] == ["peers_missing_ranked_queue_v1:g2"]

    disc_waiting = discover_registered_upgrades(runtime)
    assert disc_waiting["pending_project_ids"] == [binding.project_id]
    assert disc_waiting["runnable_project_ids"] == []
    assert binding.project_id in runtime.upgrade_admission_blocked_projects

    adv_waiting = advance_registered_upgrades(runtime)
    assert adv_waiting["slices"] == 0
    assert adv_waiting["pending_project_ids"] == [binding.project_id]
    assert adv_waiting["all_roots_complete"] is False
    assert is_ranked_queue_project(cfg) is False
    assert validate_project_schema_for_activation(read_project_schema(cfg)) == "legacy"

    # Phase 2: Peer g2 upgrades and advertises ranked-queue-v1 -> automatic activation converges!
    _register_peer_on_project(
        cfg,
        "g2",
        caps=[TASK_EVENTS_CAPABILITY, RANKED_QUEUE_CAPABILITY],
    )

    # Call advance_registered_upgrades WITHOUT force_discovery=True to verify automatic re-probe of waiting legacy project
    adv_done = advance_registered_upgrades(runtime)
    assert adv_done["slices"] == 1
    assert adv_done["pending_project_ids"] == []
    assert adv_done["aggregate_state"] == "complete"
    assert adv_done["all_roots_complete"] is True
    assert runtime.upgrade_pending_projects == set()
    assert runtime.upgrade_admission_blocked_projects == set()

    assert is_ranked_queue_project(cfg) is True
    assert validate_project_schema_for_activation(read_project_schema(cfg)) == "ranked"

    # Live tasks converted to Fork B+ ranked-queue-v1 and indexed in ready_v3
    conv_1 = load_task(cfg, "leg_live_1")
    conv_2 = load_task(cfg, "leg_live_2")
    assert conv_1.is_ranked_queue is True
    assert conv_1.placement == {"mode": "machines", "machines": ["g1"]}
    assert conv_2.is_ranked_queue is True
    assert conv_2.placement == {"mode": "machines", "machines": ["g1", "g2"]}
    assert {conv_1.queue_rank, conv_2.queue_rank} == {1, 2}
    assert len(list_matching_buckets(cfg, machine_name="g1", lane="gpu")) == 2

    # Historical terminal task raw JSON remained untouched on disk and decodes cleanly
    raw_hist = read_json(task_path(cfg.shared_root, "leg_hist_1"))["task"]
    assert "placement_policy" in raw_hist
    decoded_hist = load_task(cfg, "leg_hist_1")
    assert decoded_hist.placement == {"mode": "machines", "machines": ["g1"]}
    assert decoded_hist.scheduling is None

    # doctor.verify_integrity passes on the auto-activated Project with zero issues!
    report = verify_integrity(cfg, reservation_runtime_root=cfg.runtime_root)
    assert report["healthy"] is True, report
    assert report["issues"] == []


def test_upgrade_discovery_resumes_interrupted_activating_project(tmp_path: Path) -> None:
    cfg = _make_full_ranked_project(tmp_path / "fenced_proj", machine="g1")
    runtime = MachineRuntime(tmp_path / "machine-runtime-fenced")
    initialize_machine(runtime, "g1", agent_mode="on_demand")
    binding = runtime.add_binding(cfg.shared_root, "g1")

    shutil.rmtree(cfg.shared_root / "indexes" / "ready_v3", ignore_errors=True)
    rank_authority_path(cfg.shared_root).unlink(missing_ok=True)
    atomic_replace(
        schema_version_path(cfg),
        {
            "schema": {
                "name": "qexp-runtime",
                "version": PROJECT_FORMAT_VERSION,
                "minimum_reader_version": PROJECT_FORMAT_VERSION,
                "created_at": utc_now(),
                "required_capabilities": [TASK_EVENTS_CAPABILITY],
            }
        },
    )
    _write_committed_submission(cfg, "sub_fenced", ["fenced_live_1"])
    spec = TaskSpec(command=["echo", "fenced"], working_directory=str(cfg.project_root), requested_gpus=1)
    t_live_raw = _legacy_task_doc(task_id="fenced_live_1", machine="g1", spec=spec, operation_id="sub_fenced")
    atomic_replace(task_path(cfg.shared_root, "fenced_live_1"), t_live_raw)
    atomic_replace(
        shared_paths(cfg.shared_root)["machines"] / "g1" / "state" / "agent.json",
        {
            "agent": {
                "machine_name": "g1",
                "registration_generation": binding.registration_generation,
                "observed_state": "active",
                "heartbeat_at": utc_now(),
                "heartbeat_interval_seconds": 30.0,
                "writer_capabilities": [TASK_EVENTS_CAPABILITY, RANKED_QUEUE_CAPABILITY],
            }
        },
    )

    def _crash_after_fence() -> None:
        raise RuntimeError("simulated crash after activating fence")

    try:
        activate_ranked_queue(cfg, after_fence_hook=_crash_after_fence)
    except RuntimeError:
        pass
    assert is_ranked_queue_activating(cfg) is True

    disc = discover_registered_upgrades(runtime)
    assert disc["pending_project_ids"] == [binding.project_id]
    assert disc["runnable_project_ids"] == [binding.project_id]
    assert disc["projects"][0]["root_state"] == "activating"

    adv = advance_registered_upgrades(runtime)
    assert adv["slices"] == 1
    assert adv["pending_project_ids"] == []
    assert adv["all_roots_complete"] is True
    assert is_ranked_queue_project(cfg) is True
    assert is_ranked_queue_activating(cfg) is False
    assert load_task(cfg, "fenced_live_1").queue_rank == 1
