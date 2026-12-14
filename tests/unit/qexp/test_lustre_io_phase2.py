"""Unit tests for Phase 2 Lustre metadata I/O reduction (batch submit, L2 outbox, BorrowAdmissionGrant)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from qqtools.plugins.qexp.agent.project_io.handlers.scheduler_ops import _scheduler_verify_primary_emptiness
from qqtools.plugins.qexp.agent.project_io.protocol.records import PROJECT_IO_PROTOCOL_VERSION, ProjectIORequest
from qqtools.plugins.qexp.machine_config import init_shared_root
from qqtools.plugins.qexp.runtime import maintenance_outbox, project_format, store
from qqtools.plugins.qexp.runtime.observation import projection
from qqtools.plugins.qexp.runtime.project_activation import project_activation_transaction
from qqtools.plugins.qexp.runtime.ready_v3 import ReadyIndex, bucket_address_for_task, verify_ranked_bucket_membership
from qqtools.plugins.qexp.runtime.records import utc_now
from qqtools.plugins.qexp.runtime.submission import submit_specs
from qqtools.plugins.qexp.scheduling.grants import PrimaryEmptinessProof
from qqtools.plugins.qexp.scheduling.ranked_dispatch import _capture_witness_bounded


def test_batch_submit_15_tasks_uses_one_ready_publish_and_zero_sqlite(tmp_path: Path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    publish_calls = 0
    original_publish_locked = ReadyIndex.publish_locked

    def spy_publish_locked(self, *args, **kwargs):
        nonlocal publish_calls
        publish_calls += 1
        return original_publish_locked(self, *args, **kwargs)

    monkeypatch.setattr(ReadyIndex, "publish_locked", spy_publish_locked)

    specs = [
        {"command": ["echo", f"task-{i}"], "working_directory": str(tmp_path), "requested_gpus": 1} for i in range(15)
    ]
    result = submit_specs(cfg, specs, group_name="batch-15", kind="batch", worker_set=["gpu-1"])
    task_ids = [task.task_id for task in result]

    assert len(task_ids) == 15
    assert publish_calls == 1
    assert not (cfg.shared_root / "operations" / "maintenance-v1" / "queue-index.sqlite3").exists()

    from qqtools.plugins.qexp import observer

    summary = observer.read_dashboard_summary(cfg)
    assert summary["counts_exact"] is True
    assert summary["phase_counts"]["queued"] == 15
    state = projection.read_state(cfg)
    assert state is not None
    assert state["dirty"] is False

    for task in result:
        assert task.queue_rank is not None
        assert (
            verify_ranked_bucket_membership(
                cfg,
                bucket_address_for_task(task).bucket_key,
                task_id=task.task_id,
                queue_rank=task.queue_rank,
                ready_gen=task.ready_generation,
            )
            is True
        )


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


def test_primary_emptiness_proof_invalidates_on_all_local_witnesses():
    now = datetime(2026, 9, 18, 12, 0, 0, tzinfo=timezone.utc)
    proof = PrimaryEmptinessProof(
        lane="gpu",
        activation_epoch="a" * 32,
        activation_sequence=5,
        min_aggregation_needed=4,
        min_exceeded_visible_needed=8,
        limit_blocked_group_usage=(("grp-a", 2),),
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


def test_batch_verifier_rpc_verifies_ranked_witness_and_flags_stale_project(tmp_path: Path):
    cfg_a = init_shared_root(tmp_path / "proj-a" / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    cfg_b = init_shared_root(tmp_path / "proj-b" / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")

    with project_activation_transaction(cfg_a, "seed"):
        pass
    witness_a = _capture_witness_bounded(cfg_a)
    witness_b = _capture_witness_bounded(cfg_b)
    assert witness_a is not None and witness_b is not None

    pid_a = project_format.project_id(cfg_a.shared_root)
    pid_b = project_format.project_id(cfg_b.shared_root)
    targets = [
        {
            "project_id": pid_a,
            "shared_root": str(cfg_a.shared_root),
            "machine_name": "gpu-1",
            "scheduling_model": "ranked_queue_v1",
            **witness_a,
        },
        {
            "project_id": pid_b,
            "shared_root": str(cfg_b.shared_root),
            "machine_name": "gpu-1",
            "scheduling_model": "ranked_queue_v1",
            **witness_b,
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

    # Advance proj-b ready_v3 index_revision without touching proj-a; verifier flags only proj-b.
    submit_specs(
        cfg_b,
        [{"command": ["echo", "new"], "working_directory": str(tmp_path), "requested_gpus": 1}],
    )
    res_stale = _scheduler_verify_primary_emptiness(request)
    assert res_stale == {"verified_project_ids": [pid_a], "stale_project_ids": [pid_b]}
