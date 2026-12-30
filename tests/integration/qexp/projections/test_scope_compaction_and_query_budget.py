"""Integration regressions for ScopeFence compaction and queue query budget resilience."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.agent import (
    AgentReactor,
    DispatchCoordinator,
    LocalCommitLane,
    ReactorState,
    WorkingSetManager,
)
from qqtools.plugins.qexp.entry.worker import (
    REGISTRY_FILENAME,
    REGISTRY_SCHEMA_VERSION,
    StorageBindingAuthorityGuard,
    build_worker_registry,
)
from qqtools.plugins.qexp.isolation import (
    PROTOCOL_VERSION,
    AdvanceObligationStepRequestPayload,
    AdvanceObligationStepResponsePayload,
    BindingKey,
    EpochFenceStore,
    ObserveScopeStateRequestPayload,
    ObserveScopeStateResponsePayload,
    OperationKind,
    PublishMachineSnapshotResponsePayload,
    RequestEnvelope,
    ValidateAndRenewRegistrationResponsePayload,
)
from qqtools.plugins.qexp.isolation.worker import WorkerMutationFence
from qqtools.plugins.qexp.machine import MachinePaths, ProjectBinding
from qqtools.plugins.qexp.project.dependency_graph import DependencyGraphStore
from qqtools.plugins.qexp.project.task_cell import (
    TaskActor,
    TaskAggregate,
    TaskCellStore,
    TaskSchedulingState,
    TaskSpecRef,
)
from qqtools.plugins.qexp.projections import coverage as cov
from qqtools.plugins.qexp.projections import dependencies as deps
from qqtools.plugins.qexp.projections import observation as obs
from qqtools.plugins.qexp.projections import ready as rdy
from qqtools.plugins.qexp.projections import runner
from qqtools.plugins.qexp.projections.runner import audit as audit_mod
from qqtools.plugins.qexp.projections.runner.scope_compaction import (
    ScopeCompactionCursor,
    run_background_scope_compaction_step,
    scope_compaction_cursor_path,
)

_T0 = datetime(2026, 12, 29, 12, 0, 0, tzinfo=timezone.utc)
_T0_STR = "2026-12-29T12:00:00Z"
_PID = kernel.ProjectId("proj-compact-budget")
_M1 = kernel.MachineName("gpu-01")
_RT = kernel.RuntimeId("b" * 64)
_HOST = kernel.HostId("h" * 32)
_CLI = kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=_M1)


def _agent_actor() -> kernel.VerifiedActor:
    return kernel.VerifiedActor(
        principal=kernel.PrincipalKind.LIVE_AGENT,
        machine_name=_M1,
        capabilities=kernel.effective_capabilities(kernel.PrincipalKind.LIVE_AGENT),
        runtime_id=_RT,
        executor_epoch=kernel.Epoch(1),
        registration_generation=kernel.Incarnation("reg-gen-1"),
    )


def _budget(
    items: int = 256,
    ops: int = 1024,
    bytes_limit: int = 8 * 1024 * 1024,
    deadline_ms: int = 10_000,
) -> kernel.WorkBudget:
    tick = [0]

    def _clock() -> int:
        tick[0] += 1_000
        return tick[0]

    return kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=items,
            operations_limit=ops,
            bytes_limit=bytes_limit,
            soft_deadline_ms=deadline_ms,
            initial_batch_size=min(4, items),
        ),
        clock_ns=_clock,
    )


def _tid(seed: int) -> kernel.TaskId:
    return kernel.TaskId.from_entropy(seed.to_bytes(8, "big"))


def _dig(label: str) -> kernel.Digest:
    return kernel.Digest(storage.canonical_json_digest({"label": label}))


def _version_files(cell_dir: Path) -> list[str]:
    if not cell_dir.is_dir():
        return []
    return sorted(n for n in os.listdir(cell_dir) if n.startswith("v") and n.endswith(".json"))


def _seed_scope_versions(store: project.ProjectStore, scope_key: kernel.ScopeKey, target_rev: int) -> None:
    """Append valid hash-chained CAS versions up to ``target_rev`` keeping the scope clean."""
    cell_dir = store.layout.scope_dir(scope_key)
    files = _version_files(cell_dir)
    assert files, f"Scope {scope_key.value} must be initialized before seeding."
    head_path = cell_dir / files[-1]
    raw = head_path.read_bytes()
    doc = json.loads(raw.decode("utf-8"))
    cell = dict(doc["cell"])
    payload = dict(doc["payload"])
    cur_rev = int(cell["rev"])
    prev_digest = storage.sha256_bytes(raw)
    keep_clean = payload.get("covered_rev") == cur_rev
    for rev in range(cur_rev + 1, target_rev + 1):
        if keep_clean:
            payload["covered_rev"] = rev
        payload_bytes = storage.canonical_json_bytes(payload, record_type="cas_cell_payload")
        cell["rev"] = rev
        cell["prev_rev"] = rev - 1
        cell["prev_digest"] = prev_digest
        cell["tx_id"] = f"seed-{scope_key.value}-{rev}"
        cell["commit_nonce"] = f"nonce-{rev:010d}"
        cell["payload_sha256"] = storage.sha256_bytes(payload_bytes)
        env_bytes = storage.canonical_json_bytes({"cell": cell, "payload": payload}, record_type="cas_cell_envelope")
        (cell_dir / f"v{rev:010d}.json").write_bytes(env_bytes)
        prev_digest = storage.sha256_bytes(env_bytes)


def _init_project(tmp_path: Path) -> project.ProjectStore:
    root = tmp_path / "shared" / ".qexp"
    store = project.ProjectStore(root, storage=storage.DurableStore())
    store.initialize_project(actor=_CLI, project_id=_PID, updated_at=_T0)
    store.register_machine(
        project.RegisterMachineRequest(
            machine_name=_M1,
            runtime_id=_RT,
            shared_root=root,
            host_id=_HOST,
            now_utc=_T0,
        ),
        actor=_CLI,
    )
    fences = project.ScopeFenceStore(store.layout, project_id=_PID, storage=store._storage, locks=store.locks)
    for idx in range(project.OBSERVATION_SHARD_COUNT):
        sk = kernel.ScopeKey(f"obs:{idx:02x}")
        with (
            store.locks.shared(store.locks.schema_key(), create=False),
            store.locks.exclusive(store.locks.scope_key(sk)),
        ):
            if fences.read_scope_fence(sk, ensure_durable=False) is None:
                fences.commit_scope_rebuild(
                    project.CommitScopeRebuildRequest(
                        scope_key=sk,
                        expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
                        tx_id=kernel.TxId(f"init-obs-{idx:02x}"),
                        covered_rev=1,
                        scope_incarnation=kernel.Incarnation(f"inc-obs-{idx:02x}"),
                        updated_at=_T0,
                    )
                )
    for idx in range(project.DEPENDENCY_SHARD_COUNT):
        sk = kernel.ScopeKey(f"dep:{idx:02x}")
        with (
            store.locks.shared(store.locks.schema_key(), create=False),
            store.locks.exclusive(store.locks.scope_key(sk)),
        ):
            if fences.read_scope_fence(sk, ensure_durable=False) is None:
                fences.commit_scope_rebuild(
                    project.CommitScopeRebuildRequest(
                        scope_key=sk,
                        expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
                        tx_id=kernel.TxId(f"init-dep-{idx:02x}"),
                        covered_rev=1,
                        scope_incarnation=kernel.Incarnation(f"inc-dep-{idx:02x}"),
                        updated_at=_T0,
                    )
                )
    return store


def _put_queued_task(store: project.ProjectStore, seed: int) -> TaskAggregate:
    from qqtools.plugins.qexp.project.tx import ProjectTx

    tid = _tid(seed)
    fences = project.ScopeFenceStore(store.layout, project_id=_PID, storage=store._storage, locks=store.locks)
    tasks = TaskCellStore(store.layout, storage=store._storage, locks=store.locks)
    ptx = ProjectTx(store.layout, project_id=_PID, storage=store._storage, locks=store.locks, scope_fences=fences)
    agg = TaskAggregate(
        task_id=tid,
        name=f"t-{seed}",
        group_name=None,
        phase="queued",
        placement=kernel.TaskPlacement(
            mode=kernel.PlacementMode.MACHINES, machines=(_M1, kernel.MachineName("gpu-02"))
        ),
        spec_ref=TaskSpecRef(
            lane=kernel.Lane.GPU,
            requested_gpus=1,
            requested_cpus=None,
            working_directory="/tmp/work",
            spec_digest=_dig(f"spec-{seed}"),
            inline_spec={"cmd": ["echo", f"t-{seed}"]},
        ),
        actor=TaskActor(principal=kernel.PrincipalKind.CLI, machine_name=_M1),
        scheduling=TaskSchedulingState(queue_rank=seed * 10, ready_generation=1),
        phase_changed_at=_T0_STR,
        created_at=_T0_STR,
        updated_at=_T0_STR,
    )
    res = tasks.publish_task_via_tx(
        ptx,
        tid,
        expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
        tx_id=kernel.TxId(f"tx-create-{seed}"),
        build_update=lambda _cur: (agg, lambda: None, ()),
        actor=_CLI,
        updated_at=_T0_STR,
    )
    assert res.outcome == "won" and res.task is not None
    return res.task


def _rebuild_obs_and_ready(store: project.ProjectStore) -> tuple[rdy.ReadyIndex, obs.ObservationIndex]:
    obs_idx = obs.ObservationIndex(
        store.layout, project_id=_PID, storage=store._storage, locks=store.locks, project_store=store
    )
    ready_idx = rdy.ReadyIndex(
        store.layout, project_id=_PID, storage=store._storage, locks=store.locks, project_store=store
    )
    for idx in range(project.OBSERVATION_SHARD_COUNT):
        obs_idx.rebuild_shard(f"{idx:02x}", actor=_CLI, updated_at=_T0)
    ready_idx.rebuild_owner(kernel.ScopeKey("ready:standalone"), actor=_CLI, updated_at=_T0)
    return ready_idx, obs_idx


# ============================================================================
# Phase 1: QueueInspectBudget Narrow Option 4B & Live Read Admission
# ============================================================================


def test_queue_snapshot_verified_with_production_shaped_and_uniform_obs_versions(tmp_path: Path) -> None:
    store = _init_project(tmp_path)
    _put_queued_task(store, 1)
    ready_idx, _obs_idx = _rebuild_obs_and_ready(store)

    # Production-shaped lieformer distribution: 100..237 versions/shard (~2,620 files).
    counts = [100, 130, 145, 160, 175, 190, 200, 210, 120, 150, 165, 180, 237, 140, 155, 163]
    for idx, target in enumerate(counts):
        _seed_scope_versions(store, kernel.ScopeKey(f"obs:{idx:02x}"), target)

    views = {
        _M1.value: kernel.MachineView(
            machine_name=_M1,
            capacity_known=True,
            visible_gpus=(0,),
            unreserved_gpu_capacity=1,
            unreserved_cpu_capacity=4,
        )
    }
    with storage.read_only_guard():
        snap = rdy.build_queue_snapshot(
            ready_idx,
            rdy.QueueInspectQuery(worker=_M1.value),
            machine_views=views,
        )
    assert snap.budget_exhausted is False
    assert snap.coverage.state is cov.CoverageState.VERIFIED
    assert snap.machines[0].gather.phase == "IDLE"
    assert len(snap.lanes["gpu"]) == 1

    # Uniform 200 versions/shard (3,200 files total) still passes under default budget.
    for idx in range(project.OBSERVATION_SHARD_COUNT):
        _seed_scope_versions(store, kernel.ScopeKey(f"obs:{idx:02x}"), 200)
    with storage.read_only_guard():
        stress = rdy.build_queue_snapshot(
            ready_idx,
            rdy.QueueInspectQuery(worker=_M1.value),
            machine_views=views,
        )
    assert stress.budget_exhausted is False
    assert stress.coverage.state is cov.CoverageState.VERIFIED


def test_queue_snapshot_live_admission_cold_cache_two_level_and_spilled_ready(tmp_path: Path) -> None:
    store = _init_project(tmp_path)
    _put_queued_task(store, 1)
    ready_idx, _obs_idx = _rebuild_obs_and_ready(store)
    views = {
        _M1.value: kernel.MachineView(
            machine_name=_M1,
            capacity_known=True,
            visible_gpus=(0,),
            unreserved_gpu_capacity=1,
            unreserved_cpu_capacity=4,
        )
    }

    # Cold QueueEngine default reader (resolver-backed) must never exceed max_file_reads=1.
    cold_engine = rdy.QueueEngine(rdy.ReadyIndex(store.layout))
    with storage.read_only_guard():
        engine_tight = cold_engine.inspect_queue(
            rdy.QueueInspectQuery(worker=_M1.value),
            machine_views=views,
            budget=rdy.QueueInspectBudget(max_file_reads=1),
        )
    assert engine_tight.budget_exhausted is True
    assert engine_tight.file_reads <= 1

    # Supplied verifier with a separate cold ProjectTruthReader must also stay within max_file_reads=1.
    cold_ver_reader = project.ProjectTruthReader(store.layout, storage=storage.DurableStore())
    cold_verifier = cov.CoverageVerifier(store.layout, project_id=_PID, reader=cold_ver_reader)
    with storage.read_only_guard():
        ver_tight = rdy.build_queue_snapshot(
            rdy.ReadyIndex(store.layout),
            rdy.QueueInspectQuery(worker=_M1.value),
            machine_views=views,
            verifier=cold_verifier,
            budget=rdy.QueueInspectBudget(max_file_reads=1),
        )
    assert ver_tight.budget_exhausted is True
    assert ver_tight.file_reads <= 1

    # Cold ReadyIndex.read_owner_manifest(view_root=None) must reject before reading project identity.
    reject_ready = rdy.ReadyIndex(store.layout)
    io_reads = 0

    def _count_io(name: str, _amount: int) -> None:
        nonlocal io_reads
        if name == "store.read_bytes":
            io_reads += 1

    with storage.observe_storage_io(on_count=_count_io):
        with pytest.raises(cov.ProjectionUnavailableError) as reject_exc:
            reject_ready.read_owner_manifest(kernel.ScopeKey("ready:standalone"), admit_read=lambda _cap: False)
    assert reject_exc.value.reason == cov.ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref()
    assert io_reads == 0

    # Cold ReadyIndex (no prewarmed reader, verifier, obs_qs, or project_id) with tight max_file_reads=2.
    cold_ready = rdy.ReadyIndex(store.layout)
    with storage.read_only_guard():
        tight = rdy.build_queue_snapshot(
            cold_ready,
            rdy.QueueInspectQuery(worker=_M1.value),
            machine_views=views,
            budget=rdy.QueueInspectBudget(max_file_reads=2),
        )
    assert tight.budget_exhausted is True
    assert tight.coverage.state is cov.CoverageState.INCOMPLETE
    assert tight.coverage.reason == cov.ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref()
    assert tight.file_reads <= 2

    # Build a synthetic 2-level + spilled Ready owner manifest and verify live admission enforces caps.
    owner_scope = kernel.ScopeKey("ready:standalone")
    owner_dir = rdy.ready_owner_dir(store.layout, "standalone")
    cow = cov.CowPageStore(owner_dir, project_id=_PID, domain="ready", scope_key=owner_scope, storage=store._storage)
    fence = store.reader.read_scope_fence(owner_scope, ensure_durable=False)
    assert fence is not None and fence.view_root is not None
    orig_manifest = cow.read_manifest(fence.view_root, expected_digest=fence.view_root_digest)
    page_refs = cow.iter_manifest_page_refs(orig_manifest)
    dir_ref = cow.write_dir_node(
        incarnation=orig_manifest["incarnation"],
        dir_rev=99,
        dir_index=0,
        page_refs=page_refs,
        rel_path="dirs/d0000.r0000000099.abcd1234.json",
    )
    spill_ref = cow.write_page(
        incarnation=orig_manifest["incarnation"],
        page_rev=99,
        page_index=0,
        entries=[{"key": k, "value": v} for k, v in sorted(orig_manifest["buckets"].items())],
        min_key=(min(orig_manifest["buckets"]),),
        max_key=(max(orig_manifest["buckets"]),),
        rel_path="pages/cat.bkt.p0000.r0000000099.deadbeef.json",
    )
    two_level_extra = {
        "owner_key": "standalone",
        "subsets": orig_manifest["subsets"],
        "buckets": {},
        "bucket_catalog_refs": [spill_ref.to_dict()],
        "deletion_floors": orig_manifest["deletion_floors"],
    }
    rel_m, dig_m = cow.write_manifest_with_dir_refs(
        incarnation=orig_manifest["incarnation"],
        rev=99,
        dir_refs=[dir_ref],
        rel_path="manifests/m.r0000000099.abcd1234.json",
        extra_fields=two_level_extra,
    )
    # 1 read admits manifest only; decoding spilled catalog page + dir node must fail closed at <= 1 read.
    admit_calls: list[int] = []

    def _admit_one(cap: int) -> bool:
        admit_calls.append(cap)
        return len(admit_calls) <= 1

    with pytest.raises(cov.ProjectionUnavailableError) as exc_info:
        cold_ready.read_owner_manifest(
            owner_scope,
            view_root=rel_m,
            view_root_digest=dig_m,
            admit_read=_admit_one,
            project_id=_PID,
        )
    assert exc_info.value.reason == cov.ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref()
    assert len(admit_calls) == 2

    # 2 reads admit manifest + spilled page; 2-level dir node read (3rd) must be rejected.
    admit_calls.clear()

    def _admit_two(cap: int) -> bool:
        admit_calls.append(cap)
        return len(admit_calls) <= 2

    with pytest.raises(cov.ProjectionUnavailableError) as exc_info2:
        cold_ready.read_owner_manifest(
            owner_scope,
            view_root=rel_m,
            view_root_digest=dig_m,
            admit_read=_admit_two,
            project_id=_PID,
        )
    assert exc_info2.value.reason == cov.ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref()
    assert len(admit_calls) == 3

    # 3 reads admit manifest + spilled page + dir node and succeed completely.
    admit_calls.clear()
    decoded = cold_ready.read_owner_manifest(
        owner_scope,
        view_root=rel_m,
        view_root_digest=dig_m,
        admit_read=lambda cap: admit_calls.append(cap) or len(admit_calls) <= 3,
        project_id=_PID,
    )
    assert decoded is not None and len(decoded.buckets) == len(orig_manifest["buckets"])
    assert len(admit_calls) == 3


# ============================================================================
# Phase 2: Batched Ancestry-Safe Compaction, Partial Settlement & Nonblocking
# ============================================================================


def test_compact_authority_cell_respects_parent_budget_ancestry_and_batching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _init_project(tmp_path)
    sk = kernel.ScopeKey("obs:00")
    _seed_scope_versions(store, sk, 160)

    # Parent budget with 63 of 64 items consumed -> child sub_budget must sweep at most 1 revision.
    parent = _budget(items=64, ops=512)
    for _ in range(63):
        parent.consume_item()
    child = parent.sub_budget()
    out: list[project.CompactionOutcome] = []
    swept = store.compact_authority_cell("scope", sk.value, budget=child, actor=_CLI, result_out=out)
    assert swept == 1
    assert parent.snapshot().items_consumed == 64
    assert out[-1].swept_count == 1
    assert out[-1].remaining_eligible > 0
    assert out[-1].budget_exhausted is True

    # Remaining 157 eligible versions sweep in <= 3 batched cell.compact() calls (not 157).
    compact_calls = 0
    orig_compact = storage.VersionedCasCell.compact

    def _spy_compact(self: storage.VersionedCasCell, **kw: Any) -> Any:
        nonlocal compact_calls
        compact_calls += 1
        return orig_compact(self, **kw)

    monkeypatch.setattr(storage.VersionedCasCell, "compact", _spy_compact)
    fresh = _budget(items=256, ops=512)
    out2: list[project.CompactionOutcome] = []
    swept2 = store.compact_authority_cell("scope", sk.value, budget=fresh, actor=_CLI, result_out=out2)
    assert swept2 == 157
    assert compact_calls == 3
    assert fresh.snapshot().items_consumed == 157
    assert out2[-1] == project.CompactionOutcome(157, 0, False, False)
    assert len(_version_files(store.layout.scope_dir(sk))) == 2


def test_compact_authority_cell_partial_unlink_and_fsync_failure_settlement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _init_project(tmp_path)
    sk = kernel.ScopeKey("obs:01")
    _seed_scope_versions(store, sk, 200)

    # Inject failure on unlink #21 inside a 64-file batch.
    from qqtools.plugins.qexp.storage import cas_cell as cas_mod

    orig_unlink = cas_mod.unlink_if_same_inode
    calls = 0

    def _fail_on_21(*args: Any, **kwargs: Any) -> bool:
        nonlocal calls
        calls += 1
        if calls == 21:
            raise OSError("injected unlink failure")
        return orig_unlink(*args, **kwargs)

    monkeypatch.setattr(cas_mod, "unlink_if_same_inode", _fail_on_21)
    b1 = _budget(items=128, ops=256)
    out1: list[project.CompactionOutcome] = []
    with pytest.raises(OSError, match="injected unlink failure"):
        store.compact_authority_cell("scope", sk.value, budget=b1, actor=_CLI, result_out=out1)
    assert b1.snapshot().operations_reserved == 0
    assert b1.snapshot().items_consumed == 20
    assert out1[-1].swept_count == 20
    assert out1[-1].remaining_eligible is None

    # Inject failure on final fsync_directory after a full 64-file batch.
    monkeypatch.setattr(cas_mod, "unlink_if_same_inode", orig_unlink)

    def _fail_fsync(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("injected fsync failure")

    monkeypatch.setattr(cas_mod, "fsync_directory", _fail_fsync)
    b2 = _budget(items=64, ops=256)
    out2: list[project.CompactionOutcome] = []
    with pytest.raises(OSError, match="injected fsync failure"):
        store.compact_authority_cell("scope", sk.value, budget=b2, actor=_CLI, result_out=out2)
    assert b2.snapshot().operations_reserved == 0
    assert b2.snapshot().items_consumed == 64
    assert out2[-1].swept_count == 64
    assert out2[-1].remaining_eligible is None


def test_nonblocking_compaction_and_scope_read_fail_fast_cross_process(tmp_path: Path) -> None:
    store = _init_project(tmp_path)
    sk = kernel.ScopeKey("obs:02")
    _seed_scope_versions(store, sk, 140)

    def _hold_lock(lock_path: Path) -> subprocess.Popen[str]:
        code = (
            "import fcntl, sys; "
            "f = open(sys.argv[1], 'r+b'); "
            "fcntl.flock(f.fileno(), fcntl.LOCK_EX); "
            "print('LOCKED', flush=True); "
            "sys.stdin.read()"
        )
        proc = subprocess.Popen(
            [sys.executable, "-c", code, str(lock_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        assert proc.stdout is not None and proc.stdout.readline().strip() == "LOCKED"
        return proc

    for lock_path in (store.layout.schema_lock_file, store.layout.scope_lock_file(sk)):
        proc = _hold_lock(lock_path)
        try:
            cold_store = project.ProjectStore(store.layout.shared_root, storage=storage.DurableStore())
            t0 = time.monotonic()
            out: list[project.CompactionOutcome] = []
            with pytest.raises(kernel.FailClosedError) as compact_exc:
                cold_store.compact_authority_cell(
                    "scope", sk.value, budget=_budget(), actor=_CLI, blocking=False, result_out=out
                )
            assert time.monotonic() - t0 < 2.0
            assert compact_exc.value.reason == project.project_reason(project.ProjectReasonCode.LOCK_CONTENDED)
            assert out[-1].contended is True

            # Cold ProjectStore.reader (resolver-backed) must also fail fast nonblockingly.
            cold_store_for_read = project.ProjectStore(store.layout.shared_root, storage=storage.DurableStore())
            t_sr = time.monotonic()
            with pytest.raises(kernel.FailClosedError) as store_read_exc:
                cold_store_for_read.reader.read_scope_fence(sk, ensure_durable=False, blocking=False)
            assert time.monotonic() - t_sr < 2.0
            assert store_read_exc.value.reason == project.project_reason(project.ProjectReasonCode.LOCK_CONTENDED)

            cold_reader = project.ProjectTruthReader(store.layout, storage=storage.DurableStore())
            t1 = time.monotonic()
            with pytest.raises(kernel.FailClosedError) as read_exc:
                cold_reader.read_scope_fence(sk, ensure_durable=False, blocking=False)
            assert time.monotonic() - t1 < 2.0
            assert read_exc.value.reason == project.project_reason(project.ProjectReasonCode.LOCK_CONTENDED)
        finally:
            if proc.stdin is not None:
                proc.stdin.close()
            proc.wait(timeout=5)


# ============================================================================
# Phase 3: FullAuditCoordinator Resumable Full-Scope Compaction
# ============================================================================


def test_full_audit_compacts_all_scope_kinds_without_new_cursor_keys_and_resumes_at_items_limit_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _init_project(tmp_path)
    _put_queued_task(store, 1)
    _rebuild_obs_and_ready(store)

    # Initialize dep:graph, dep:00, and ready:gather.gpu-01 scopes.
    fences = project.ScopeFenceStore(store.layout, project_id=_PID, storage=store._storage, locks=store.locks)
    dep_graph_scope = kernel.ScopeKey("dep:graph")
    with (
        store.locks.shared(store.locks.schema_key(), create=False),
        store.locks.exclusive(store.locks.scope_key(dep_graph_scope)),
    ):
        if fences.read_scope_fence(dep_graph_scope, ensure_durable=False) is None:
            fences.commit_scope_rebuild(
                project.CommitScopeRebuildRequest(
                    scope_key=dep_graph_scope,
                    expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
                    tx_id=kernel.TxId("init-dep-graph"),
                    covered_rev=1,
                    scope_incarnation=kernel.Incarnation("inc-dep-graph"),
                    updated_at=_T0,
                )
            )
    dep_idx = deps.DependencyIndex(
        store.layout, project_id=_PID, storage=store._storage, locks=store.locks, project_store=store
    )
    for idx in range(project.DEPENDENCY_SHARD_COUNT):
        dep_idx.rebuild_shard(f"{idx:02x}", actor=_CLI, updated_at=_T0)
    gather_scope = kernel.ScopeKey(f"ready:gather.{_M1.value}")
    with (
        store.locks.shared(store.locks.schema_key(), create=False),
        store.locks.exclusive(store.locks.scope_key(gather_scope)),
    ):
        fences.commit_scope_rebuild(
            project.CommitScopeRebuildRequest(
                scope_key=gather_scope,
                expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
                tx_id=kernel.TxId("init-gather-m1"),
                covered_rev=1,
                scope_incarnation=kernel.Incarnation("inc-gather-m1"),
                updated_at=_T0,
            )
        )

    # Seed > 128 versions across every writable scope kind; keep obs:01 at <= 128.
    seeded_over = [
        kernel.ScopeKey("ready:catalog"),
        kernel.ScopeKey("dep:graph"),
        kernel.ScopeKey("ready:standalone"),
        gather_scope,
        kernel.ScopeKey("obs:00"),
        kernel.ScopeKey("dep:00"),
    ]
    for sk in seeded_over:
        _seed_scope_versions(store, sk, 132)
    _seed_scope_versions(store, kernel.ScopeKey("obs:01"), 128)

    compact_targets: list[str] = []
    orig_compact = store.compact_authority_cell

    def _spy_compact(kind: str, entity_id: str, **kw: Any) -> int:
        compact_targets.append(entity_id)
        return orig_compact(kind, entity_id, **kw)

    monkeypatch.setattr(store, "compact_authority_cell", _spy_compact)

    ctx = runner.RunnerContext(
        project_id=_PID,
        layout=store.layout,
        local_machine_name=_M1,
        store=store,
        reader=store.reader,
        now_utc=lambda: _T0,
        locks=store.locks.hierarchy,
    )
    # Drive with tight items_limit=1 to verify zero livelock and unmodified cursor schema.
    cursor_path = store.layout.obligations_dir / "full_audit_cursor.json"
    allowed_inner_keys = frozenset(
        {"cookie", "more", "rb", "rb_pending", "idx", "ref", "dig", "pg", "ent", "steps", "rec"}
    )
    turns = 0
    report = None
    while turns < 1500:
        turns += 1
        coord = runner.FullAuditCoordinator(cursor_path=cursor_path)
        report = coord.advance(ctx, _budget(items=1, ops=64), actor=_CLI, repair_projections=True)
        if cursor_path.exists():
            raw_cur = json.loads(cursor_path.read_text(encoding="utf-8"))
            assert set(raw_cur.get("inner_meta", {})).issubset(allowed_inner_keys)
        if not report.incomplete:
            break
    assert report is not None and not report.incomplete and report.outcome == "completed", (
        f"turns={turns} phase={getattr(report, 'current_phase', None)} "
        f"counts={[(sk.value, len(_version_files(store.layout.scope_dir(sk)))) for sk in seeded_over]}"
    )

    for sk in seeded_over:
        assert len(_version_files(store.layout.scope_dir(sk))) == 2, f"{sk.value} not compacted"
    assert len(_version_files(store.layout.scope_dir(kernel.ScopeKey("obs:01")))) == 128

    # Second pass: all high-rev scopes are already compacted (0 eligible); ready:standalone is compacted once (o1 only).
    compact_targets.clear()
    second_budget = _budget(items=256, ops=1024)
    report2 = coord.advance(ctx, second_budget, actor=_CLI, repair_projections=True)
    assert not report2.incomplete and report2.outcome == "completed"
    assert compact_targets.count("ready:standalone") == 1

    # Direct exact 1-item accounting verification for an already-compacted high-rev scope (rev > 128, 0 eligible).
    unit_budget = _budget(items=8, ops=32)
    unit_env = audit_mod._PhaseEnv(
        state=audit_mod._AuditState.new(_PID.value, "audit-unit-1", _T0_STR),
        layout=store.layout,
        project_id=_PID,
        reader=store.reader,
        durable=store._storage,
        locks=store.locks,
        budget=unit_budget,
        options=audit_mod._AuditRunOptions(
            ctx=ctx,
            actor=_CLI,
            now_utc=_T0,
            retry_intervention=False,
            repair_projections=True,
        ),
    )
    assert audit_mod._compact_scope_cell(unit_env, kernel.ScopeKey("obs:00"), probe_fence=True, consume_if_zero=True)
    assert unit_budget.snapshot().items_consumed == 1

    # Corrupt gather fence must record an audit finding rather than aborting advance(..., repair_projections=True).
    g_dir = store.layout.scope_dir(gather_scope)
    (g_dir / _version_files(g_dir)[-1]).write_text("{corrupt", encoding="utf-8")
    corrupt_gather_report = runner.FullAuditCoordinator().advance(
        ctx, _budget(items=256, ops=1024), actor=_CLI, repair_projections=True
    )
    assert not corrupt_gather_report.incomplete
    assert "gather_fence_corrupt" in {f.code for f in corrupt_gather_report.findings}

    # Corrupt catalog fence must record projection_unverified without crashing _check_catalog_step.
    cat_store = _init_project(tmp_path / "cat-corrupt")
    cat_ctx = runner.RunnerContext(
        project_id=_PID,
        layout=cat_store.layout,
        local_machine_name=_M1,
        store=cat_store,
        reader=cat_store.reader,
        now_utc=lambda: _T0,
        locks=cat_store.locks.hierarchy,
    )
    cat_dir = cat_store.layout.scope_dir(kernel.ScopeKey("ready:catalog"))
    (cat_dir / _version_files(cat_dir)[-1]).write_text("{corrupt", encoding="utf-8")
    corrupt_cat_report = runner.FullAuditCoordinator().advance(
        cat_ctx, _budget(items=256, ops=1024), actor=_CLI, repair_projections=True
    )
    assert not corrupt_cat_report.incomplete
    assert "projection_unverified" in {f.code for f in corrupt_cat_report.findings}

    # Corrupt obs:00 fence under repair_projections=True records projection_repair_incomplete instead of aborting.
    obs_corrupt_store = _init_project(tmp_path / "obs-corrupt")
    obs_corrupt_ctx = runner.RunnerContext(
        project_id=_PID,
        layout=obs_corrupt_store.layout,
        local_machine_name=_M1,
        store=obs_corrupt_store,
        reader=obs_corrupt_store.reader,
        now_utc=lambda: _T0,
        locks=obs_corrupt_store.locks.hierarchy,
    )
    obs0_dir = obs_corrupt_store.layout.scope_dir(kernel.ScopeKey("obs:00"))
    (obs0_dir / _version_files(obs0_dir)[-1]).write_text("{corrupt", encoding="utf-8")
    corrupt_obs_report = runner.FullAuditCoordinator().advance(
        obs_corrupt_ctx, _budget(items=256, ops=1024), actor=_CLI, repair_projections=True
    )
    assert not corrupt_obs_report.incomplete
    assert "projection_repair_incomplete" in {f.code for f in corrupt_obs_report.findings}


# ============================================================================
# Phase 4: Converging Background Maintenance, Cursor, Worker & Reactor Modes
# ============================================================================


def test_background_compaction_converges_anti_starvation_cursor_and_fallback(tmp_path: Path) -> None:
    store = _init_project(tmp_path)
    runtime_root = tmp_path / "rt"
    fences = project.ScopeFenceStore(store.layout, project_id=_PID, storage=store._storage, locks=store.locks)
    dep_graph_scope = kernel.ScopeKey("dep:graph")
    with (
        store.locks.shared(store.locks.schema_key(), create=False),
        store.locks.exclusive(store.locks.scope_key(dep_graph_scope)),
    ):
        if fences.read_scope_fence(dep_graph_scope, ensure_durable=False) is None:
            fences.commit_scope_rebuild(
                project.CommitScopeRebuildRequest(
                    scope_key=dep_graph_scope,
                    expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
                    tx_id=kernel.TxId("init-dep-graph-bg"),
                    covered_rev=1,
                    scope_incarnation=kernel.Incarnation("inc-dep-graph-bg"),
                    updated_at=_T0,
                )
            )
    gather_scope = kernel.ScopeKey(f"ready:gather.{_M1.value}")
    with (
        store.locks.shared(store.locks.schema_key(), create=False),
        store.locks.exclusive(store.locks.scope_key(gather_scope)),
    ):
        fences.commit_scope_rebuild(
            project.CommitScopeRebuildRequest(
                scope_key=gather_scope,
                expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
                tx_id=kernel.TxId("init-gather-bg"),
                covered_rev=1,
                scope_incarnation=kernel.Incarnation("inc-gather-bg"),
                updated_at=_T0,
            )
        )

    targets = [
        (kernel.ScopeKey("ready:catalog"), 220),
        (kernel.ScopeKey("dep:graph"), 160),
        (kernel.ScopeKey("obs:00"), 190),
        (gather_scope, 150),
    ]
    for sk, rev in targets:
        _seed_scope_versions(store, sk, rev)

    # Anti-starvation: after compacting 1 batch of ready:catalog, cursor advances to dep:graph even with remaining backlog.
    actor = _agent_actor()
    r1 = run_background_scope_compaction_step(
        store=store, project_id=_PID, budget=_budget(items=128, ops=256), actor=actor, runtime_root=runtime_root
    )
    assert r1.swept_count == 64
    assert r1.has_more_backlog is True
    cursor_file = scope_compaction_cursor_path(runtime_root, _PID)
    assert cursor_file.exists()
    cur1 = ScopeCompactionCursor.from_dict(json.loads(cursor_file.read_text("utf-8")), expected_project_id=_PID.value)
    assert cur1.segment == "fixed" and cur1.fixed_index == 1  # moved past ready:catalog to dep:graph!

    # Next turn compacts dep:graph (not starved by ready:catalog!).
    r2 = run_background_scope_compaction_step(
        store=store, project_id=_PID, budget=_budget(items=128, ops=256), actor=actor, runtime_root=runtime_root
    )
    assert r2.swept_count == 64
    assert len(_version_files(store.layout.scope_dir(kernel.ScopeKey("dep:graph")))) < 160

    # Corrupt cursor recovers cleanly without raising.
    cursor_file.write_text("{corrupt json", encoding="utf-8")
    r_recover = run_background_scope_compaction_step(
        store=store, project_id=_PID, budget=_budget(items=128, ops=256), actor=actor, runtime_root=runtime_root
    )
    assert r_recover.swept_count > 0

    # Full convergence with zero subsequent mutations across all fixed and dynamic scopes.
    for _ in range(40):
        run_background_scope_compaction_step(
            store=store, project_id=_PID, budget=_budget(items=128, ops=256), actor=actor, runtime_root=runtime_root
        )
        if all(len(_version_files(store.layout.scope_dir(sk))) == 2 for sk, _ in targets):
            break
    for sk, _ in targets:
        assert len(_version_files(store.layout.scope_dir(sk))) == 2, f"{sk.value} failed to converge"

    # Malformed out-of-range int64 dynamic_cookie recovers cleanly instead of poisoning subsequent turns.
    bad_cookie_doc = ScopeCompactionCursor(
        cursor_rev=99, segment="dynamic", fixed_index=0, dynamic_cookie=1 << 63, dynamic_more=True
    ).to_dict(_PID.value)
    cursor_file.write_text(json.dumps(bad_cookie_doc), encoding="utf-8")
    _seed_scope_versions(store, kernel.ScopeKey("ready:catalog"), 260)
    r_bad_cookie = run_background_scope_compaction_step(
        store=store, project_id=_PID, budget=_budget(items=128, ops=256), actor=actor, runtime_root=runtime_root
    )
    assert r_bad_cookie.swept_count == 40

    # Oversized scope (>256 entries, triggering the 16-batch probe cap) still compacts under 256-op worker budget
    # and advances the cursor without stalling later scopes.
    _seed_scope_versions(store, kernel.ScopeKey("obs:03"), 320)
    for _ in range(15):
        run_background_scope_compaction_step(
            store=store, project_id=_PID, budget=_budget(items=64, ops=256), actor=actor, runtime_root=runtime_root
        )
        if len(_version_files(store.layout.scope_dir(kernel.ScopeKey("obs:03")))) < 320:
            break
    assert len(_version_files(store.layout.scope_dir(kernel.ScopeKey("obs:03")))) < 320

    # Unwritable maintenance-cursors dir retains in-memory fallback rotation instead of resetting to 0.
    unwritable_rt = tmp_path / "rt-ro-cursors"
    (unwritable_rt / "locks").mkdir(parents=True, exist_ok=True)
    # Place a regular file at maintenance-cursors so cursor persistence fails while lock dir works.
    (unwritable_rt / "maintenance-cursors").write_text("not-a-dir", encoding="utf-8")
    _seed_scope_versions(store, kernel.ScopeKey("obs:04"), 150)
    for _ in range(25):
        run_background_scope_compaction_step(
            store=store, project_id=_PID, budget=_budget(items=128, ops=256), actor=actor, runtime_root=unwritable_rt
        )
        if len(_version_files(store.layout.scope_dir(kernel.ScopeKey("obs:04")))) == 2:
            break
    assert len(_version_files(store.layout.scope_dir(kernel.ScopeKey("obs:04")))) == 2

    # Pass-boundary backlog retention: a backlog on obs:0e keeps has_more_backlog=True across pass wrap
    # until a full clean pass finishes with zero backlog.
    wrap_rt = tmp_path / "rt-wrap"
    _seed_scope_versions(store, kernel.ScopeKey("obs:0e"), 220)
    saw_wrap_retained = False
    for _ in range(12):
        step = run_background_scope_compaction_step(
            store=store, project_id=_PID, budget=_budget(items=128, ops=256), actor=actor, runtime_root=wrap_rt
        )
        cur_w = ScopeCompactionCursor.from_dict(
            json.loads(scope_compaction_cursor_path(wrap_rt, _PID).read_text("utf-8")),
            expected_project_id=_PID.value,
        )
        if cur_w.prev_pass_had_backlog and step.swept_count == 0:
            assert step.has_more_backlog is True
            saw_wrap_retained = True
            break
    assert saw_wrap_retained

    # runtime_root=None in-memory fallback works and rotates cleanly.
    _seed_scope_versions(store, kernel.ScopeKey("obs:05"), 150)
    swept_mem = 0
    for _ in range(25):
        res_mem = run_background_scope_compaction_step(
            store=store, project_id=_PID, budget=_budget(items=128, ops=256), actor=actor, runtime_root=None
        )
        swept_mem += res_mem.swept_count
        if len(_version_files(store.layout.scope_dir(kernel.ScopeKey("obs:05")))) == 2:
            break
    assert swept_mem > 0
    assert len(_version_files(store.layout.scope_dir(kernel.ScopeKey("obs:05")))) == 2


def test_worker_and_reactor_background_compaction_effect_honesty_and_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _init_project(tmp_path)
    runtime_root = tmp_path / "rt"
    runtime_root.mkdir(parents=True, exist_ok=True)
    _seed_scope_versions(store, kernel.ScopeKey("ready:catalog"), 160)

    # Set up isolated worker registry + epoch fence.
    binding_gen = kernel.Incarnation("reg-gen-1")
    epoch = kernel.Epoch(1)
    reg_doc = {
        "schema_version": REGISTRY_SCHEMA_VERSION,
        "revision": 1,
        "bindings": [
            {
                "project_id": _PID.value,
                "shared_root": os.fspath(store.layout.shared_root),
                "machine_name": _M1.value,
                "enabled": True,
                "binding_generation": binding_gen.value,
                "runtime_id": _RT.value,
                "runtime_root": os.fspath(runtime_root),
                "recovery_operation_id": None,
                "recovery_previous_generation": None,
                "recovery_confirmed_at": None,
            }
        ],
        "active_recoveries": {},
    }
    (runtime_root / REGISTRY_FILENAME).write_text(json.dumps(reg_doc, sort_keys=True), encoding="utf-8")
    epoch_store = EpochFenceStore(runtime_root)
    epoch_store.publish(epoch, active=True, mode="normal")
    guard = StorageBindingAuthorityGuard(runtime_root)
    registry = build_worker_registry(runtime_root, authority_guard=guard)
    handler = registry.get(OperationKind.ADVANCE_OBLIGATION_STEP)
    bk = BindingKey(_RT, _PID, binding_gen)
    req = RequestEnvelope(
        protocol_version=PROTOCOL_VERSION,
        runtime_id=_RT,
        executor_epoch=epoch,
        request_id=kernel.RequestId("req-bg-1"),
        tx_id=kernel.TxId("tx-bg-1"),
        operation_kind=OperationKind.ADVANCE_OBLIGATION_STEP,
        binding_key=bk,
        canonical_shared_root=os.fspath(store.layout.shared_root),
        registry_revision=kernel.Revision(1),
        delegator_principal=kernel.PrincipalKind.LIVE_AGENT,
        binding_enabled=True,
        source_revisions={},
        deadline_mono=time.monotonic() + 5.0,
        payload=AdvanceObligationStepRequestPayload(None, None, None, None),
    )
    fence = WorkerMutationFence(epoch_store, req, authority_guard=guard)
    worker_actor = kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.WORKER,
        machine_name=_M1,
        delegator=kernel.PrincipalKind.LIVE_AGENT,
        capabilities=kernel.effective_capabilities(
            kernel.PrincipalKind.WORKER, delegator=kernel.PrincipalKind.LIVE_AGENT
        ),
        runtime_id=_RT,
        executor_epoch=epoch,
        registration_generation=binding_gen,
    )

    # First turn sweeps 64 versions from ready:catalog -> EffectStatus.COMMITTED.
    res1 = handler(req, worker_actor, fence, _budget(items=128, ops=256))
    assert res1.effect_status is kernel.EffectStatus.COMMITTED
    assert res1.payload.more is False and res1.payload.idle_blocking is False

    # Inject fsync failure after unlinks -> worker must report EffectStatus.UNKNOWN.
    from qqtools.plugins.qexp.storage import cas_cell as cas_mod

    _seed_scope_versions(store, kernel.ScopeKey("obs:00"), 150)
    orig_fsync = cas_mod.fsync_directory
    monkeypatch.setattr(cas_mod, "fsync_directory", lambda *_a, **_k: (_ for _ in ()).throw(OSError("fsync boom")))
    res_err = handler(req, worker_actor, fence, _budget(items=128, ops=256))
    assert res_err.effect_status is kernel.EffectStatus.UNKNOWN
    monkeypatch.setattr(cas_mod, "fsync_directory", orig_fsync)

    # Controlled-clock reactor test: daemon dispatches on 10s backlog cadence then relaxes to 300s;
    # on_demand does NOT dispatch recurring maintenance after dormancy and exits cleanly.
    from qqtools.plugins.qexp.execution import DetachedRunnerLauncher
    from qqtools.plugins.qexp.machine import RegistrySnapshot
    from tests.integration.qexp.agent.test_reactor import (
        MACH_1,
        FakePort,
        _binding,
        _complete_normal_quiescence,
        _EmptySupervisor,
        _mk_runtime,
        _state,
    )

    def _run_reactor_mode(mode: str) -> tuple[int, bool]:
        rt_dir = tmp_path / f"rt-{mode}"
        rt_dir.mkdir(parents=True, exist_ok=True)
        _paths, rid, ledger = _mk_runtime(rt_dir)
        b1 = _binding(rid, 1, rt_dir)
        loop_s = 15.0 if mode == "daemon" else 5.0
        st = _state(rid, [], agent_mode=mode, loop_interval_s=loop_s, census=True)  # type: ignore[arg-type]
        port = FakePort()
        lane = LocalCommitLane(ledger)
        dispatch = DispatchCoordinator(st, port, lane, ledger=ledger, machine_name=MACH_1)
        ws = WorkingSetManager(state=st)
        exited: list[Any] = []
        reactor = AgentReactor(
            st,
            port,
            lane,
            dispatch,
            working_set=ws,
            supervisor=_EmptySupervisor(),  # type: ignore[arg-type]
            launcher=DetachedRunnerLauncher(),
            registry_loader=lambda: RegistrySnapshot(kernel.Revision(1), (b1,), {}),
            on_idle_exit=(lambda p: exited.append(p) or True) if mode == "on_demand" else None,
        )
        try:
            _complete_normal_quiescence(reactor, port, b1, start_t=10.0)
            bk1 = next(iter(st.bindings))
            reactor.run_once(now_mono=12.0, now_wall=1_766_365_212.0)
            assert st.bindings[bk1].residency == "dormant"
            adv_before = sum(1 for r, _ in port.submitted if r.operation_kind is OperationKind.ADVANCE_OBLIGATION_STEP)
            if mode == "daemon":
                # Answer dormant cold probe at 22.0, then backlog continuation _OB_ADV fires while dormant.
                obs_before = sum(1 for r, _ in port.submitted if r.operation_kind is OperationKind.OBSERVE_SCOPE_STATE)
                reactor.run_once(now_mono=22.0, now_wall=1_766_365_222.0)
                obs_reqs = [r for r, _ in port.submitted if r.operation_kind is OperationKind.OBSERVE_SCOPE_STATE]
                if len(obs_reqs) > obs_before:
                    port.queue_event(
                        obs_reqs[-1],
                        effect=kernel.EffectStatus.COMMITTED,
                        payload=ObserveScopeStateResponsePayload(
                            scope_kind="scope_fence",
                            verdict=kernel.ProofVerdict.VERIFIED,
                            scope_vector_digest=st.bindings[bk1].scope_vector_digest,
                            quiescent=True,
                            outbox_revision=1,
                        ),
                    )
                reactor.run_once(now_mono=22.5, now_wall=1_766_365_222.5)
                adv_after = [r for r, _ in port.submitted if r.operation_kind is OperationKind.ADVANCE_OBLIGATION_STEP]
                assert len(adv_after) == adv_before + 1
                assert st.bindings[bk1].residency == "dormant"
                # Reply PROVEN_NO_EFFECT -> relaxes to 300s idle cadence, staying dormant.
                port.queue_event(
                    adv_after[-1],
                    effect=kernel.EffectStatus.PROVEN_NO_EFFECT,
                    payload=AdvanceObligationStepResponsePayload(
                        None, kernel.ProgressScope.NONE, kernel.WaitScope.NONE, None, False, False, outbox_revision=1
                    ),
                )
                reactor.run_once(now_mono=23.0, now_wall=1_766_365_223.0)
                assert st.bindings[bk1].residency == "dormant"
                reactor.run_once(now_mono=50.0, now_wall=1_766_365_250.0)
                adv_idle = sum(
                    1 for r, _ in port.submitted if r.operation_kind is OperationKind.ADVANCE_OBLIGATION_STEP
                )
                assert adv_idle == len(adv_after)
                return adv_idle - adv_before, False
            # on_demand: no extra maintenance _OB_ADV during idle-proof window; commits idle exit cleanly.
            o_exit = reactor.run_once(now_mono=17.5, now_wall=1_766_365_217.5)
            adv_after_n = sum(1 for r, _ in port.submitted if r.operation_kind is OperationKind.ADVANCE_OBLIGATION_STEP)
            return adv_after_n - adv_before, bool(o_exit.idle_exit_committed)
        finally:
            reactor.close()
            lane.stop()
            port.close()

    daemon_extra, _ = _run_reactor_mode("daemon")
    assert daemon_extra == 1
    ondemand_extra, ondemand_exited = _run_reactor_mode("on_demand")
    assert ondemand_extra == 0 and ondemand_exited is True


def test_identity_authority_boundary_and_audit_mutation_fence_propagation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _init_project(tmp_path)
    _put_queued_task(store, 1)
    _rebuild_obs_and_ready(store)

    # 1. Read-side ReadyIndex with wrong project_id cannot poison a cold ProjectStore's authoritative identity.
    cold_store = project.ProjectStore(store.layout.shared_root, storage=store._storage)
    wrong_pid = kernel.ProjectId("proj-wrong-attacker")
    poison_ready_idx = rdy.ReadyIndex(
        store.layout,
        project_id=wrong_pid,
        reader=cold_store.reader,
        storage=cold_store._storage,
        locks=cold_store.locks,
    )
    with pytest.raises((cov.ProjectionUnavailableError, kernel.FailClosedError, storage.StorageError)):
        poison_ready_idx.read_owner_manifest(
            kernel.ScopeKey("ready:standalone"),
            admit_read=lambda _n: True,
        )
    assert cold_store._services().project_id == _PID

    # 2. Cold ReadyIndex and cold ObservationQueryStore enforce live admit_read for identity reads.
    cold_ready_reader = project.ProjectTruthReader(store.layout, storage=store._storage, locks=store.locks)
    cold_ready_idx = rdy.ReadyIndex(
        store.layout,
        project_id=_PID,
        reader=cold_ready_reader,
        storage=store._storage,
        locks=store.locks,
    )
    with pytest.raises(cov.ProjectionUnavailableError) as ready_exc:
        cold_ready_idx.read_owner_manifest(
            kernel.ScopeKey("ready:standalone"),
            admit_read=lambda _n: False,
        )
    assert ready_exc.value.reason == cov.ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref()

    cold_ver_reader = project.ProjectTruthReader(store.layout, storage=store._storage, locks=store.locks)
    cold_verifier = cov.CoverageVerifier(
        store.layout,
        project_id=_PID,
        reader=cold_ver_reader,
        storage=store._storage,
        locks=store.locks.hierarchy,
    )
    obs_idx = obs.ObservationIndex(store.layout, project_id=_PID, storage=store._storage, locks=store.locks)
    cold_qs = obs.ObservationQueryStore(
        obs_idx,
        reader=project.ProjectTruthReader(store.layout, storage=store._storage, locks=store.locks),
        verifier=cold_verifier,
        storage=store._storage,
        locks=store.locks,
    )
    _page, env_denied = cold_qs.query_paused_queued(
        budget=_budget(items=64, ops=1024),
        admit_read=lambda _n: False,
    )
    assert env_denied.reason == cov.ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref()

    # 3. Cold ProjectStore.reader inside supplied verifier must still obey max_file_reads=1!
    cold_store_for_ver = project.ProjectStore(store.layout.shared_root, storage=store._storage)
    cold_store_ver = cov.CoverageVerifier(store.layout, project_id=_PID, reader=cold_store_for_ver.reader)
    with storage.read_only_guard():
        cold_store_snap = rdy.build_queue_snapshot(
            rdy.ReadyIndex(store.layout),
            rdy.QueueInspectQuery(worker=_M1.value),
            verifier=cold_store_ver,
            budget=rdy.QueueInspectBudget(max_file_reads=1),
        )
    assert cold_store_snap.budget_exhausted is True
    assert cold_store_snap.file_reads <= 1

    # 4. build_queue_snapshot(..., reader=q_reader) reuses captured vector_before in load_manifests:
    #    ready:standalone fence is read exactly 2x (Phase 1 capture + Phase 2 finalize), NOT 3x!
    fence_read_counts: dict[str, int] = {}
    q_reader = project.ProjectTruthReader(store.layout, storage=store._storage, locks=store.locks)
    orig_read_fence = q_reader.read_scope_fence

    def _counting_read_fence(sk: kernel.ScopeKey, **kw: Any) -> Any:
        fence_read_counts[sk.value] = fence_read_counts.get(sk.value, 0) + 1
        return orig_read_fence(sk, **kw)

    monkeypatch.setattr(q_reader, "read_scope_fence", _counting_read_fence)
    q_ready_idx = rdy.ReadyIndex(store.layout, reader=q_reader, storage=store._storage, locks=store.locks)
    q_views = {
        _M1.value: kernel.MachineView(
            machine_name=_M1,
            capacity_known=True,
            visible_gpus=(0,),
            unreserved_gpu_capacity=1,
            unreserved_cpu_capacity=4,
        )
    }
    q_view = rdy.build_queue_snapshot(
        q_ready_idx,
        rdy.QueueInspectQuery(worker=_M1.value),
        machine_views=q_views,
        reader=q_reader,
    )
    assert q_view.coverage.verdict is kernel.ProofVerdict.VERIFIED
    assert q_view.shared_pools, "expected ready:standalone pool manifest to be loaded"
    assert fence_read_counts.get("ready:standalone", 0) == 2

    # 4. FullAuditCoordinator._compact_scope_cell must propagate MutationFenceError instead of swallowing it.
    _seed_scope_versions(store, kernel.ScopeKey("obs:00"), 140)
    monkeypatch.setattr(
        store,
        "compact_authority_cell",
        lambda *_a, **_k: (_ for _ in ()).throw(storage.MutationFenceError("fenced")),
    )
    ctx = runner.RunnerContext(
        project_id=_PID,
        layout=store.layout,
        local_machine_name=_M1,
        store=store,
        reader=store.reader,
        now_utc=lambda: _T0,
        locks=store.locks.hierarchy,
    )
    env = audit_mod._PhaseEnv(
        state=audit_mod._AuditState.new(_PID.value, "audit-fence-1", _T0_STR),
        layout=store.layout,
        project_id=_PID,
        reader=store.reader,
        durable=store._storage,
        locks=store.locks,
        budget=_budget(items=32, ops=128),
        options=audit_mod._AuditRunOptions(
            ctx=ctx,
            actor=_CLI,
            now_utc=_T0,
            retry_intervention=False,
            repair_projections=True,
        ),
    )
    with pytest.raises(storage.MutationFenceError):
        audit_mod._compact_scope_cell(env, kernel.ScopeKey("obs:00"), probe_fence=True, consume_if_zero=True)


def test_reactor_resident_candidate_enqueue_skips_same_turn_maintenance(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.agent.state import QuiescenceLane
    from qqtools.plugins.qexp.execution import DetachedRunnerLauncher
    from qqtools.plugins.qexp.machine import RegistrySnapshot
    from tests.integration.qexp.agent.test_reactor import (
        MACH_1,
        FakePort,
        _binding,
        _complete_normal_quiescence,
        _mk_runtime,
        _state,
    )

    rt_dir = tmp_path / "rt-cand-maint"
    rt_dir.mkdir(parents=True, exist_ok=True)
    _paths, rid, ledger = _mk_runtime(rt_dir)
    b1 = _binding(rid, 1, rt_dir)
    st = _state(rid, [], agent_mode="daemon", loop_interval_s=15.0, census=True)
    port = FakePort()
    lane = LocalCommitLane(ledger)
    launcher = DetachedRunnerLauncher()
    dispatch = DispatchCoordinator(
        st,
        port,
        lane,
        ledger=ledger,
        launcher=launcher,
        machine_name=MACH_1,
        runtime_root=_paths.root,
        available_gpus=(0,),
        runner_argv_builder=lambda **_kw: ("/usr/bin/python3",),
    )
    ws = WorkingSetManager(state=st)
    reactor = AgentReactor(
        st,
        port,
        lane,
        dispatch,
        working_set=ws,
        launcher=launcher,
        registry_loader=lambda: RegistrySnapshot(kernel.Revision(1), (b1,), {}),
    )
    try:
        _complete_normal_quiescence(reactor, port, b1, start_t=10.0)
        bk1 = next(iter(st.bindings))
        # Resident binding with active scheduler lane (eligible for primary candidate observation while
        # primary_demand_targets is empty) plus overdue maintenance: must NOT co-schedule maintenance.
        dig = kernel.Digest("a" * 64)
        ws.mark_lane_state(bk1.project_id, QuiescenceLane.SCHEDULER, "active", scope_vector_digest=dig, now_mono=11.0)
        st.bindings[bk1].residency = "resident"
        reactor._last_res_obs_mono[bk1] = 11.0
        reactor._scope_maint_next_mono[bk1] = 0.0
        before = len(port.submitted)
        reactor.run_once(now_mono=12.0, now_wall=1_766_365_212.0)
        emitted = [r.operation_kind for r, _ in port.submitted[before:]]
        assert OperationKind.OBSERVE_CANDIDATES in emitted
        assert OperationKind.ADVANCE_OBLIGATION_STEP not in emitted
    finally:
        reactor.close()
        lane.stop()
        port.close()


def test_dynamic_stamp_wrap_scan_bytes_and_dep_dig_pinning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from qqtools.plugins.qexp.projections.runner import scope_compaction as sc_mod

    store = _init_project(tmp_path)
    runtime_root = tmp_path / "rt-r4"

    # 1. Dynamic scan stamp_changed wraps to fixed segment (does not starve fixed scopes) and keeps backlog active.
    stamp = storage.DirectoryStamp(dev=1, ino=2, ctime_ns=3)
    monkeypatch.setattr(
        storage,
        "scan_directory_resumable_page",
        lambda *_a, **_k: storage.ResumableDirectoryPage(
            paths=(),
            entries_visited=0,
            bytes_read=0,
            is_complete=False,
            next_cookie=None,
            stamp=stamp,
            stamp_changed=True,
        ),
    )
    start_dyn = ScopeCompactionCursor(
        cursor_rev=1,
        segment="dynamic",
        fixed_index=0,
        dynamic_cookie=42,
        dynamic_stamp=(1, 2, 1),
        dynamic_more=True,
    )
    sk, wrapped_cur, wrapped, exhausted = sc_mod._next_candidate_scope(
        start_dyn,
        scheduling_scopes_dir=store.layout.scheduling_scopes_dir,
        budget=_budget(items=16, ops=64),
    )
    assert sk is None and wrapped is True and exhausted is False
    assert wrapped_cur.segment == "fixed" and wrapped_cur.fixed_index == 0
    assert wrapped_cur.prev_pass_had_backlog is True

    # 2. Multi-syscall dynamic scan returning > 4096 bytes settles cleanly within reservation (no InvariantViolationError).
    monkeypatch.setattr(
        storage,
        "scan_directory_resumable_page",
        lambda *_a, **_k: storage.ResumableDirectoryPage(
            paths=(store.layout.scheduling_scopes_dir / "standalone",),
            entries_visited=4,
            bytes_read=sc_mod._DYNAMIC_SCAN_BUFFER_BYTES + 512,
            is_complete=True,
            next_cookie=None,
            stamp=stamp,
            stamp_changed=False,
        ),
    )
    sk2, adv2, wrapped2, exhausted2 = sc_mod._next_candidate_scope(
        ScopeCompactionCursor(segment="dynamic", dynamic_more=True),
        scheduling_scopes_dir=store.layout.scheduling_scopes_dir,
        budget=_budget(items=16, ops=64),
    )
    assert sk2 == kernel.ScopeKey("ready:standalone")
    assert wrapped2 is False and exhausted2 is False and adv2.dynamic_more is False
    monkeypatch.undo()

    # 3. Audit _phase_dependencies preserves pinned dep_dig across dep:graph compaction yield and flags mutation.
    fences = project.ScopeFenceStore(store.layout, project_id=_PID, storage=store._storage, locks=store.locks)
    dep_scope = kernel.ScopeKey("dep:graph")
    with (
        store.locks.shared(store.locks.schema_key(), create=False),
        store.locks.exclusive(store.locks.scope_key(dep_scope)),
    ):
        if fences.read_scope_fence(dep_scope, ensure_durable=False) is None:
            fences.commit_scope_rebuild(
                project.CommitScopeRebuildRequest(
                    scope_key=dep_scope,
                    expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
                    tx_id=kernel.TxId("init-dep-r4"),
                    covered_rev=1,
                    scope_incarnation=kernel.Incarnation("inc-dep-r4"),
                    updated_at=_T0,
                )
            )
    _seed_scope_versions(store, dep_scope, 200)
    ctx = runner.RunnerContext(
        project_id=_PID,
        layout=store.layout,
        local_machine_name=_M1,
        store=store,
        reader=store.reader,
        now_utc=lambda: _T0,
        locks=store.locks.hierarchy,
    )
    state = audit_mod._AuditState.new(_PID.value, "audit-dep-pin", _T0_STR)
    # Turn 1: dep:graph has 200 versions -> 1 batch (64) compacted and yields with dep_dig pinned.
    env1 = audit_mod._PhaseEnv(
        state=state,
        layout=store.layout,
        project_id=_PID,
        reader=store.reader,
        durable=store._storage,
        locks=store.locks,
        budget=_budget(items=1, ops=64),
        options=audit_mod._AuditRunOptions(
            ctx=ctx,
            actor=_CLI,
            now_utc=_T0,
            retry_intervention=False,
            repair_projections=True,
        ),
    )
    assert audit_mod._phase_dependencies(env1) is False
    pinned_dig = state.d["dep_dig"]
    assert pinned_dig is not None and state.d["inner_key"] is None

    # Mutate graph digest on Turn 2 and finish dep:graph compaction -> must keep pinned_dig & record finding!
    from dataclasses import replace

    orig_read_graph = store.reader.read_dependency_graph
    fake_graph = orig_read_graph()
    mutated_graph = replace(fake_graph, graph_rev=fake_graph.graph_rev + 1)
    monkeypatch.setattr(store.reader, "read_dependency_graph", lambda *_a, **_k: mutated_graph)
    done = False
    for _ in range(6):
        env2 = audit_mod._PhaseEnv(
            state=state,
            layout=store.layout,
            project_id=_PID,
            reader=store.reader,
            durable=store._storage,
            locks=store.locks,
            budget=_budget(items=64, ops=512),
            options=audit_mod._AuditRunOptions(
                ctx=ctx,
                actor=_CLI,
                now_utc=_T0,
                retry_intervention=False,
                repair_projections=True,
            ),
        )
        if audit_mod._phase_dependencies(env2):
            done = True
            break
    assert done is True
    assert state.d["dep_dig"] == pinned_dig
    assert state.d["dir_changed"] is True
    assert sum(1 for f in state.findings if f.code == "snapshot_changed_during_audit") == 1
    assert runtime_root.exists() is False


def test_production_budget_oversized_identity_deadline_steady_skip_and_fairness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qqtools.plugins.qexp.projections.runner import scope_compaction as sc_mod

    store = _init_project(tmp_path)
    runtime_root = tmp_path / "rt-prod"
    actor = _agent_actor()

    def _prod_budget() -> kernel.WorkBudget:
        # Exact production ADVANCE_OBLIGATION_STEP limits (isolation/contracts.py: 64 / 256 / 256 KiB / 2s).
        return _budget(items=64, ops=256, bytes_limit=256 * 1024, deadline_ms=2_000)

    # 1. Oversized scope (>256 versions) with mismatched project_id must fail closed with 0 unlinks!
    bad_sk = kernel.ScopeKey("obs:02")
    _seed_scope_versions(store, bad_sk, 270)
    bad_dir = store.layout.scope_dir(bad_sk)
    bad_cell = storage.VersionedCasCell(
        bad_dir,
        storage.StagingArea(store.layout.tmp_dir, "test", "bad-tenant"),
        max_bytes=project.SCOPE_FENCE_MAX_BYTES,
        lock_key=store.locks.scope_key(bad_sk),
    )
    head_read = bad_cell.read_latest(ensure_durable=False)
    assert isinstance(head_read, storage.CellReadPresent)
    bad_payload = dict(head_read.snapshot.payload)
    bad_payload["project_id"] = "proj-other-tenant"
    with (
        store.locks.shared(store.locks.schema_key(), create=False),
        store.locks.exclusive(store.locks.scope_key(bad_sk)),
    ):
        pub = bad_cell.cas_publish(
            270,
            bad_payload,
            tx_id="tx-bad-tenant-271",
            commit_nonce="badtenantnonce0001",
            causal_chain_verifier=lambda hr, _t, n: bad_cell.verify_hash_chain_membership(hr, 271, n),
            expected_incarnation=head_read.snapshot.cell_incarnation,
        )
        assert isinstance(pub, storage.Won)
    before_bad_files = len(_version_files(bad_dir))
    with pytest.raises(kernel.FailClosedError) as mis_exc:
        store.compact_authority_cell(
            "scope",
            bad_sk.value,
            budget=_prod_budget(),
            actor=actor,
            blocking=False,
            expected_scope_project_id=_PID,
        )
    assert mis_exc.value.code == "scope_fence_invalid_for_compact"
    assert len(_version_files(bad_dir)) == before_bad_files

    # 1b. Stale binding project_id (expected != store's on-disk _PID) must also fail closed with 0 unlinks!
    stale_sk = kernel.ScopeKey("obs:03")
    _seed_scope_versions(store, stale_sk, 270)
    before_stale = len(_version_files(store.layout.scope_dir(stale_sk)))
    with pytest.raises(kernel.FailClosedError) as stale_exc:
        store.compact_authority_cell(
            "scope",
            stale_sk.value,
            budget=_prod_budget(),
            actor=actor,
            blocking=False,
            expected_scope_project_id=kernel.ProjectId("proj-stale-binding"),
        )
    assert stale_exc.value.code == "scope_fence_invalid_for_compact"
    assert len(_version_files(store.layout.scope_dir(stale_sk))) == before_stale

    # 1c. Oversized root scope with forbidden view_root normalizes to scope_fence_invalid_for_compact (0 unlinks)
    #     and is cleanly skipped by run_background_scope_compaction_step without aborting the turn.
    dep_g_sk = kernel.ScopeKey("dep:graph")
    dep_f = project.ScopeFenceStore(store.layout, project_id=_PID, storage=store._storage, locks=store.locks)
    with (
        store.locks.shared(store.locks.schema_key(), create=False),
        store.locks.exclusive(store.locks.scope_key(dep_g_sk)),
    ):
        if dep_f.read_scope_fence(dep_g_sk, ensure_durable=False) is None:
            dep_f.commit_scope_rebuild(
                project.CommitScopeRebuildRequest(
                    scope_key=dep_g_sk,
                    expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
                    tx_id=kernel.TxId("init-dep-g-prod"),
                    covered_rev=1,
                    scope_incarnation=kernel.Incarnation("inc-dep-g-prod"),
                    updated_at=_T0,
                )
            )
    _seed_scope_versions(store, dep_g_sk, 270)
    dep_g_dir = store.layout.scope_dir(dep_g_sk)
    dep_g_cell = storage.VersionedCasCell(
        dep_g_dir,
        storage.StagingArea(store.layout.tmp_dir, "test", "bad-view-root"),
        max_bytes=project.SCOPE_FENCE_MAX_BYTES,
        lock_key=store.locks.scope_key(dep_g_sk),
    )
    dep_head = dep_g_cell.read_latest(ensure_durable=False)
    assert isinstance(dep_head, storage.CellReadPresent)
    dep_bad_payload = dict(dep_head.snapshot.payload)
    dep_bad_payload["view_root"] = "manifests/forbidden.json"
    with (
        store.locks.shared(store.locks.schema_key(), create=False),
        store.locks.exclusive(store.locks.scope_key(dep_g_sk)),
    ):
        pub_dep = dep_g_cell.cas_publish(
            270,
            dep_bad_payload,
            tx_id="tx-bad-vr-271",
            commit_nonce="badvrnonce000001",
            causal_chain_verifier=lambda hr, _t, n: dep_g_cell.verify_hash_chain_membership(hr, 271, n),
            expected_incarnation=dep_head.snapshot.cell_incarnation,
        )
        assert isinstance(pub_dep, storage.Won)
    before_dep_g = len(_version_files(dep_g_dir))

    # 2. Valid oversized scope (280 versions) converges under production budget across worker replacements
    #    (even with tampered oversized obs:02 and bad view_root dep:graph present -> both untouched!),
    #    and healthy durable commits leave 0 entries in _IN_MEMORY_CURSORS.
    valid_sk = kernel.ScopeKey("ready:catalog")
    _seed_scope_versions(store, valid_sk, 280)
    for _ in range(30):
        sc_mod._IN_MEMORY_CURSORS.clear()
        run_background_scope_compaction_step(
            store=store, project_id=_PID, budget=_prod_budget(), actor=actor, runtime_root=runtime_root
        )
        assert not sc_mod._IN_MEMORY_CURSORS
        if len(_version_files(store.layout.scope_dir(valid_sk))) == 2:
            break
    assert len(_version_files(store.layout.scope_dir(valid_sk))) == 2
    assert len(_version_files(bad_dir)) == before_bad_files
    assert len(_version_files(dep_g_dir)) == before_dep_g

    # 3. Steady-state optimization: already-compacted high-rev scopes (rev=280, 2 files) do 0 exclusive compactions!
    compact_calls = 0
    orig_compact = store.compact_authority_cell

    def _count_compact(*a: Any, **kw: Any) -> int:
        nonlocal compact_calls
        compact_calls += 1
        return orig_compact(*a, **kw)

    monkeypatch.setattr(store, "compact_authority_cell", _count_compact)
    import shutil

    shutil.rmtree(bad_dir)
    shutil.rmtree(dep_g_dir)
    shutil.rmtree(store.layout.scope_dir(stale_sk))
    for _ in range(6):
        run_background_scope_compaction_step(
            store=store, project_id=_PID, budget=_prod_budget(), actor=actor, runtime_root=runtime_root
        )
    assert compact_calls == 0
    monkeypatch.undo()

    # 4. Compaction enforces 3-read durable byte admission (denies < 3 * SCOPE_FENCE_MAX_BYTES with 0 unlinks)
    #    AND respects deadline mid-sweep while charging actual durable read bytes.
    dl_sk = kernel.ScopeKey("obs:07")
    _seed_scope_versions(store, dl_sk, 180)
    tight_bytes_out: list[project.CompactionOutcome] = []
    tight_bytes_budget = _budget(items=64, ops=256, bytes_limit=2 * project.SCOPE_FENCE_MAX_BYTES, deadline_ms=2_000)
    swept_tight = store.compact_authority_cell(
        "scope", dl_sk.value, budget=tight_bytes_budget, actor=actor, result_out=tight_bytes_out
    )
    assert swept_tight == 0
    assert tight_bytes_out and tight_bytes_out[-1].budget_exhausted is True
    assert tight_bytes_out[-1].remaining_eligible is None
    assert len(_version_files(store.layout.scope_dir(dl_sk))) == 180

    head_size = (store.layout.scope_dir(dl_sk) / _version_files(store.layout.scope_dir(dl_sk))[-1]).stat().st_size
    now_ns = [0]
    dl_budget = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(items_limit=64, operations_limit=256, bytes_limit=256 * 1024, soft_deadline_ms=10),
        clock_ns=lambda: now_ns[0],
    )
    from qqtools.plugins.qexp.storage import cas_cell as cas_mod

    orig_unlink = cas_mod.unlink_if_same_inode
    unlinks_seen = 0

    def _ticking_unlink(*a: Any, **kw: Any) -> bool:
        nonlocal unlinks_seen
        unlinks_seen += 1
        if unlinks_seen >= 3:
            now_ns[0] = 20_000_000  # 20ms > 10ms soft_deadline_ms
        return orig_unlink(*a, **kw)

    monkeypatch.setattr(cas_mod, "unlink_if_same_inode", _ticking_unlink)
    dl_out: list[project.CompactionOutcome] = []
    swept_dl = store.compact_authority_cell("scope", dl_sk.value, budget=dl_budget, actor=actor, result_out=dl_out)
    monkeypatch.undo()
    assert swept_dl == 3
    assert dl_budget.snapshot().bytes_consumed >= 2 * head_size
    assert dl_out and dl_out[-1].budget_exhausted is True
    assert dl_out[-1].remaining_eligible is not None and dl_out[-1].remaining_eligible > 100

    # 5. Reactor oldest-due maintenance selection prevents starvation under alternating eligibility [A,B] / [B,C].
    from qqtools.plugins.qexp.agent.dispatch import RegistrationRenewalHealth
    from qqtools.plugins.qexp.execution import DetachedRunnerLauncher
    from qqtools.plugins.qexp.machine import RegistrySnapshot
    from tests.integration.qexp.agent.test_reactor import (
        MACH_1,
        FakePort,
        _binding,
        _EmptySupervisor,
        _mk_runtime,
        _state,
    )

    rt_fair = tmp_path / "rt-fair"
    rt_fair.mkdir(parents=True, exist_ok=True)
    _paths, rid, ledger = _mk_runtime(rt_fair)
    b_a, b_b, b_c = _binding(rid, 1, rt_fair), _binding(rid, 2, rt_fair), _binding(rid, 3, rt_fair)
    st = _state(rid, [b_a, b_b, b_c], agent_mode="daemon", loop_interval_s=15.0, census=True)
    port = FakePort()
    lane = LocalCommitLane(ledger)
    dispatch = DispatchCoordinator(st, port, lane, ledger=ledger, machine_name=MACH_1)
    ws = WorkingSetManager(state=st)
    reactor = AgentReactor(
        st,
        port,
        lane,
        dispatch,
        working_set=ws,
        supervisor=_EmptySupervisor(),  # type: ignore[arg-type]
        launcher=DetachedRunnerLauncher(),
        registry_loader=lambda: RegistrySnapshot(kernel.Revision(1), (b_a, b_b, b_c), {}),
    )
    try:
        dispatch._sync_roster()
        bks = sorted(st.bindings, key=lambda bk: bk.project_id.value)
        bk_a, bk_b, bk_c = bks
        for bk in bks:
            dispatch._snaps[bk].due = 999.0
            entry = st.bindings[bk]
            entry.snapshot_instance_id = st.instance_id
            entry.snapshot_overdue = False
            entry.outbox_tail_confirmed = True
            entry.residency = "dormant"
            entry.last_cold_probe_mono = 11.0
            entry.scope_vector_digest = kernel.Digest("a" * 64)
            dispatch._rhealth[bk] = RegistrationRenewalHealth(bk)
            dispatch._rhealth[bk].status = "renewed"
            dispatch._rhealth[bk].last_renewed_mono = 10.0
            reactor._last_res_obs_mono[bk] = 11.0
            reactor._scope_maint_next_mono[bk] = 5.0
        # Alternating eligible sets [A,B] then [B,C]: oldest-due selects A then B (B is never starved!).
        reactor._adv_wait_backoff_until[bk_c] = 999.0
        before1 = len(port.submitted)
        reactor.run_once(now_mono=12.0, now_wall=1_766_365_212.0)
        t1_adv = [
            r.binding_key
            for r, _ in port.submitted[before1:]
            if r.operation_kind is OperationKind.ADVANCE_OBLIGATION_STEP
        ]
        assert t1_adv == [bk_a]
        reactor._adv_wait_backoff_until.pop(bk_c, None)
        reactor._adv_wait_backoff_until[bk_a] = 999.0
        before2 = len(port.submitted)
        reactor.run_once(now_mono=12.1, now_wall=1_766_365_212.1)
        t2_adv = [
            r.binding_key
            for r, _ in port.submitted[before2:]
            if r.operation_kind is OperationKind.ADVANCE_OBLIGATION_STEP
        ]
        assert t2_adv == [bk_b]
    finally:
        reactor.close()
        lane.stop()
        port.close()

    # 6. Audit _phase_dependencies records transient A -> B (yield) -> A graph change without dropping finding.
    dep_store = _init_project(tmp_path / "dep-aba")
    dep_scope = kernel.ScopeKey("dep:graph")
    dep_fences = project.ScopeFenceStore(
        dep_store.layout, project_id=_PID, storage=dep_store._storage, locks=dep_store.locks
    )
    with (
        dep_store.locks.shared(dep_store.locks.schema_key(), create=False),
        dep_store.locks.exclusive(dep_store.locks.scope_key(dep_scope)),
    ):
        if dep_fences.read_scope_fence(dep_scope, ensure_durable=False) is None:
            dep_fences.commit_scope_rebuild(
                project.CommitScopeRebuildRequest(
                    scope_key=dep_scope,
                    expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
                    tx_id=kernel.TxId("init-dep-aba"),
                    covered_rev=1,
                    scope_incarnation=kernel.Incarnation("inc-dep-aba"),
                    updated_at=_T0,
                )
            )
    _seed_scope_versions(dep_store, dep_scope, 200)
    dep_ctx = runner.RunnerContext(
        project_id=_PID,
        layout=dep_store.layout,
        local_machine_name=_M1,
        store=dep_store,
        reader=dep_store.reader,
        now_utc=lambda: _T0,
        locks=dep_store.locks.hierarchy,
    )
    aba_state = audit_mod._AuditState.new(_PID.value, "audit-dep-aba", _T0_STR)
    # Even when global dir_changed is already True from an earlier phase, dep_dig mismatch must still record once!
    aba_state.d["dir_changed"] = True
    from dataclasses import replace as _dc_replace

    orig_graph_a = dep_store.reader.read_dependency_graph()
    graph_b = _dc_replace(orig_graph_a, graph_rev=orig_graph_a.graph_rev + 1)
    call_idx = [0]
    graphs = [orig_graph_a, graph_b, orig_graph_a, orig_graph_a, orig_graph_a, orig_graph_a]

    def _aba_graph() -> Any:
        i = min(call_idx[0], len(graphs) - 1)
        call_idx[0] += 1
        return graphs[i]

    monkeypatch.setattr(dep_store.reader, "read_dependency_graph", _aba_graph)
    finished = False
    for _ in range(8):
        aba_env = audit_mod._PhaseEnv(
            state=aba_state,
            layout=dep_store.layout,
            project_id=_PID,
            reader=dep_store.reader,
            durable=dep_store._storage,
            locks=dep_store.locks,
            budget=_budget(items=64, ops=128),
            options=audit_mod._AuditRunOptions(
                ctx=dep_ctx,
                actor=_CLI,
                now_utc=_T0,
                retry_intervention=False,
                repair_projections=True,
            ),
        )
        if audit_mod._phase_dependencies(aba_env):
            finished = True
            break
    assert finished is True
    assert aba_state.d["dir_changed"] is True
    assert sum(1 for f in aba_state.findings if f.code == "snapshot_changed_during_audit") == 1
