"""Unit tests for Phase 2 Lustre metadata I/O reduction (batch submit, L2 outbox, BorrowAdmissionGrant)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from qqtools.plugins.qexp.agent.dispatch_probe import PrimaryProbeSession
from qqtools.plugins.qexp.agent.primary_probe_transport import decode_probe_session, encode_probe_session
from qqtools.plugins.qexp.agent.project_io.handlers.scheduler_ops import _scheduler_verify_primary_emptiness
from qqtools.plugins.qexp.agent.project_io.protocol.records import PROJECT_IO_PROTOCOL_VERSION, ProjectIORequest
from qqtools.plugins.qexp.machine_config import init_shared_root
from qqtools.plugins.qexp.runtime import maintenance_outbox, project_format, store
from qqtools.plugins.qexp.runtime.availability.offer_deadlines import (
    earliest_active_offer_deadline,
    sync_deadline_index,
)
from qqtools.plugins.qexp.runtime.observation import projection
from qqtools.plugins.qexp.runtime.project_activation import project_activation_transaction, read_project_activation
from qqtools.plugins.qexp.runtime.ready import routes as ready_routes
from qqtools.plugins.qexp.runtime.records import TaskRecord, TaskSpec, utc_now
from qqtools.plugins.qexp.runtime.submission import submit_specs
from qqtools.plugins.qexp.scheduling.grants import PrimaryEmptinessProof


def test_batch_submit_15_tasks_uses_one_observation_sync_and_zero_sqlite(tmp_path: Path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    obs_lock_acquires = 0
    original_publish_batch = projection.publish_new_tasks_batch

    def spy_publish_batch(c, tasks):
        nonlocal obs_lock_acquires
        obs_lock_acquires += 1
        return original_publish_batch(c, tasks)

    monkeypatch.setattr("qqtools.plugins.qexp.runtime.submission.publish_new_tasks_batch", spy_publish_batch)

    specs = [
        {"command": ["echo", f"task-{i}"], "working_directory": str(tmp_path), "requested_gpus": 1} for i in range(15)
    ]
    result = submit_specs(cfg, specs, group_name="batch-15", kind="batch", worker_set=["gpu-1"])
    task_ids = [task.task_id for task in result]

    assert len(task_ids) == 15
    assert obs_lock_acquires == 1
    assert not (cfg.shared_root / "operations" / "maintenance-v1" / "queue-index.sqlite3").exists()

    state = projection.read_state(cfg)
    assert state is not None
    assert state["dirty"] is False
    from qqtools.plugins.qexp import observer

    summary = observer.read_dashboard_summary(cfg)
    assert summary["counts_exact"] is True
    assert summary["phase_counts"]["queued"] == 15

    for task_id in task_ids:
        ref = ready_routes.reference_for_generation(cfg, task_id, 1)
        assert ref is not None
        assert ready_routes.publication_state(cfg, ref) == ready_routes.READY_PUBLICATION_COMMITTED
        assert ready_routes.is_reference_indexed(cfg, ref) is True


def test_l2_outbox_adopts_legacy_141_queue_and_deletes_sqlite(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    record = maintenance_outbox.activate_work(
        cfg,
        maintenance_outbox.prepare_work(
            cfg,
            kind="ready",
            target_id="legacy-work",
            work_generation="gen-1",
            cursor={"step": 1},
        ),
        publish_activation=False,
    )
    maint_root = cfg.shared_root / "operations" / "maintenance-v1"
    # Simulate a legacy 1.4.1 project root: queue.json without active_slots + queue-index.sqlite3 present.
    store.atomic_replace(
        maint_root / "queue.json",
        {"maintenance_queue": {"next_position": 2, "revision": 1, "slot_version": 1}},
    )
    legacy_db = maint_root / "queue-index.sqlite3"
    legacy_db.write_bytes(b"legacy-sqlite-bytes")

    selected = maintenance_outbox.select_due_work(cfg)
    assert not legacy_db.exists()
    assert selected["descriptor"] is not None
    assert selected["descriptor"]["identity"] == record["identity"]

    # Next prepare allocates position >= 2 without colliding with position 1.
    second = maintenance_outbox.prepare_work(
        cfg,
        kind="ready",
        target_id="new-work",
        work_generation="gen-2",
    )
    assert second["queue_position"] >= 2


def test_outbox_selection_revision_cache_skips_idle_and_invalidates_on_change(tmp_path: Path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    future_due = (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat().replace("+00:00", "Z")
    record = maintenance_outbox.prepare_work(
        cfg,
        kind="ready",
        target_id="delayed-work",
        work_generation="gen-1",
    )
    maintenance_outbox.update_work(
        cfg,
        kind="ready",
        target_id="delayed-work",
        work_generation="gen-1",
        state="waiting",
        due_at=future_due,
        publish_activation=False,
    )

    first = maintenance_outbox.select_due_work(cfg)
    assert first["descriptor"] is None
    assert first["next_due_at"] == future_due

    # Second call with unchanged selection_revision must hit cache without reading candidate descriptors.
    monkeypatch.setattr(
        maintenance_outbox,
        "_candidate_record",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should use selection_revision cache")),
    )
    cached = maintenance_outbox.select_due_work(cfg)
    assert cached == {"descriptor": None, "next_due_at": future_due, "more": False}

    # Updating due_at back to now bumps selection_revision so the cache invalidates immediately.
    monkeypatch.undo()
    maintenance_outbox.update_work(
        cfg,
        kind="ready",
        target_id="delayed-work",
        work_generation="gen-1",
        state="pending",
        due_at=utc_now(),
        publish_activation=False,
    )
    due = maintenance_outbox.select_due_work(cfg)
    assert due["descriptor"] is not None
    assert due["descriptor"]["identity"] == record["identity"]


def test_primary_emptiness_proof_invalidates_on_all_four_witnesses():
    now = datetime(2026, 9, 18, 12, 0, 0, tzinfo=timezone.utc)
    proof = PrimaryEmptinessProof(
        lane="gpu",
        activation_epoch="a" * 32,
        activation_sequence=5,
        shared_revision=2,
        home_revision=3,
        min_aggregation_needed=4,
        min_exceeded_visible_needed=8,
        limit_blocked_group_usage=(("grp-a", 2),),
        earliest_offer_deadline_utc="2026-09-18T12:05:00Z",
    )

    assert proof.is_locally_valid(
        visible_capacity=4,
        free_capacity=2,
        group_gpu_usage={"grp-a": 2},
        now_utc=now,
    )
    # 1. Aggregation headroom satisfied
    assert not proof.is_locally_valid(
        visible_capacity=4,
        free_capacity=4,
        group_gpu_usage={"grp-a": 2},
        now_utc=now,
    )
    # 2. Upward visible_gpu_ids expansion
    assert not proof.is_locally_valid(
        visible_capacity=8,
        free_capacity=2,
        group_gpu_usage={"grp-a": 2},
        now_utc=now,
    )
    # 3. Local failed/cancelled Attempt releases group GPU below limit-blocked usage
    assert not proof.is_locally_valid(
        visible_capacity=4,
        free_capacity=2,
        group_gpu_usage={"grp-a": 1},
        now_utc=now,
    )
    # 4. Dormant Project offer deadline elapsed
    assert not proof.is_locally_valid(
        visible_capacity=4,
        free_capacity=2,
        group_gpu_usage={"grp-a": 2},
        now_utc=now + timedelta(minutes=5),
    )


def test_earliest_active_offer_deadline_and_batch_verifier_rpc(tmp_path: Path):
    cfg_a = init_shared_root(tmp_path / "proj-a" / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    cfg_b = init_shared_root(tmp_path / "proj-b" / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    assert earliest_active_offer_deadline(cfg_a) is None

    task = TaskRecord.new(
        task_id="spillover-1",
        machine="gpu-1",
        spec=TaskSpec(command=["echo", "hi"], working_directory=str(tmp_path), requested_gpus=1),
        group_name="g1",
        sharing_mode="spillover",
        offer_after_seconds=60,
        offer_eligible_at="2026-09-18T14:37:00Z",
        offer_clock_evidence={
            "creator_observation": {
                "observation_id": "obs-1",
                "provider": "test",
                "observed_at": utc_now(),
                "monotonic_observed_at": 100.0,
                "boot_id": "boot-1",
                "lower_error_seconds": 0.0,
                "upper_error_seconds": 0.0,
                "max_drift_rate": 0.0,
                "provider_margin_seconds": 0.0,
            },
            "deadline_monotonic_at": 160.0,
        },
    )
    sync_deadline_index(cfg_a, task)
    assert earliest_active_offer_deadline(cfg_a) == "2026-09-18T14:00:00Z"

    with project_activation_transaction(cfg_a, "seed"):
        pass
    cp_a = read_project_activation(cfg_a.shared_root)["project_activation"]
    cp_b = read_project_activation(cfg_b.shared_root)
    cp_b_act = cp_b["project_activation"] if cp_b else None

    pid_a = project_format.project_id(cfg_a.shared_root)
    pid_b = project_format.project_id(cfg_b.shared_root)
    targets = [
        {
            "project_id": pid_a,
            "shared_root": str(cfg_a.shared_root),
            "machine_name": "gpu-1",
            "activation_epoch": cp_a["epoch"],
            "activation_sequence": cp_a["sequence"],
            "shared_revision": ready_routes.ready_index_route_revision(cfg_a, "shared", primary_only=True, lane="gpu"),
            "home_revision": ready_routes.ready_index_route_revision(cfg_a, "home", primary_only=True, lane="gpu"),
        },
        {
            "project_id": pid_b,
            "shared_root": str(cfg_b.shared_root),
            "machine_name": "gpu-1",
            "activation_epoch": cp_b_act["epoch"] if cp_b_act else None,
            "activation_sequence": cp_b_act["sequence"] if cp_b_act else None,
            "shared_revision": ready_routes.ready_index_route_revision(cfg_b, "shared", primary_only=True, lane="gpu"),
            "home_revision": ready_routes.ready_index_route_revision(cfg_b, "home", primary_only=True, lane="gpu"),
        },
    ]
    request = ProjectIORequest(
        protocol_version=PROJECT_IO_PROTOCOL_VERSION,
        request_id="1" * 32,
        runtime_id="0" * 64,
        executor_epoch="e" * 32,
        project_id=pid_a,
        canonical_shared_root=str(cfg_a.shared_root),
        registration_generation="a" * 32,
        registry_revision=1,
        operation_kind="scheduler_verify_primary_emptiness",
        parameters={"lane": "gpu", "round_id": "b" * 32, "targets": targets},
        source_revisions={},
        provisional_offer_id=None,
        prepared_at=utc_now(),
    )
    res_clean = _scheduler_verify_primary_emptiness(request)
    assert res_clean == {"verified_project_ids": [pid_a, pid_b], "stale_project_ids": []}

    # Advance proj-b primary_lane_revisions without touching proj-a; verifier flags only proj-b.
    ready_routes.bump_primary_ready_revision(cfg_b, "home", "gpu-1", lane="gpu")
    res_stale = _scheduler_verify_primary_emptiness(request)
    assert res_stale == {"verified_project_ids": [pid_a], "stale_project_ids": [pid_b]}


def test_primary_probe_session_preserves_route_witnesses_across_transport():
    session = PrimaryProbeSession()
    key = ("proj-x", "shared", "gpu")
    session.begin_route(key, 3)
    session.record_route_witness(key, exceeded_visible=8)
    session.record_route_witness(key, limit_blocked_group=("grp-1", 2))
    session.finish_route(key, 3)

    encoded = encode_probe_session(session, "proj-x", "gpu")
    restored = decode_probe_session(encoded, "proj-x", "gpu-1", "gpu")
    witness = restored.aggregated_witness([("proj-x", "shared", "gpu"), ("proj-x", "home", "gpu")])
    assert witness == {
        "min_aggregation_needed": None,
        "min_exceeded_visible_needed": 8,
        "limit_blocked_group_usage": {"grp-1": 2},
    }
