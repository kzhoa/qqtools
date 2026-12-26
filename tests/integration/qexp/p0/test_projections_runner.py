"""P0 fault-injection invariants for ``projections.runner`` obligations and ``QueueEngine``.

Verifies the P0-A workload and P0-C runner/eligibility/idle invariants end-to-end
against real ``ProjectStore`` and ``projections/`` state:
1. Paginated ``group_cancel`` and ``worker_remove`` convergence (``[1..H]`` precision,
   zero collateral damage to ``>H``, epoch guard, concurrent stale-safe double-run).
2. Gather ``ARMING`` power-loss recovery and offline/infeasible release.
3. ``AB-02`` ``OutboxTailProof`` all 4 ``(more, idle_blocking)`` exit-gate combinations.
4. ``AD-02`` worker ``local_cleanup_port=None`` -> 8-field ``LocalCleanupIntent`` ->
   ``completed_local_acks`` -> ``CleanupAckRequest`` -> ``ProjectStore.record_cleanup_ack``
   (plus ``none_present`` rejection and live-dependent blocking).
5. ``AB-01`` concurrent Phase-2 double-run (zero ``OBLIGATIONS(70)`` held, zero
   ``70 -> 10..69`` inversion) and ``gc_unreferenced_blob`` ``SCHEMA(10, EX)`` race protection.
6. ``LocalEligibilityStore`` ``merge_seq`` CAS, FIFO rotation, and zero nested locks.
7. ``QueueEngine.probe_quiescence(mode="idle_job_probe")`` ``G-13`` isolation.
"""

from __future__ import annotations

import concurrent.futures
import os
import secrets
import threading
import time
from contextlib import contextmanager
from dataclasses import fields
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import isolation, kernel, project, storage
from qqtools.plugins.qexp.project.dependency_graph import DependencyEditRequest, DependencyGraphStore
from qqtools.plugins.qexp.project.layout import observation_shard_scope_key
from qqtools.plugins.qexp.project.task_cell import (
    TaskActor,
    TaskAggregate,
    TaskCellStore,
    TaskSchedulingState,
    TaskSpecRef,
)
from qqtools.plugins.qexp.project.tx import ProjectTx
from qqtools.plugins.qexp.projections import coverage as cov
from qqtools.plugins.qexp.projections import dependencies as deps
from qqtools.plugins.qexp.projections import observation as obs
from qqtools.plugins.qexp.projections import ready as rdy
from qqtools.plugins.qexp.projections import runner

_T0 = datetime(2026, 12, 21, 23, 0, 0, tzinfo=timezone.utc)
_T0_STR = "2026-12-21T23:00:00Z"
_PROJECT_ID = kernel.ProjectId("proj-p0-g2-runner")
_GROUP = kernel.GroupName("grp-p0")
_MACHINE_A = kernel.MachineName("gpu-01")
_MACHINE_B = kernel.MachineName("gpu-02")
_RUNTIME_A = kernel.RuntimeId("a" * 64)
_RUNTIME_B = kernel.RuntimeId("b" * 64)
_REG_GEN_A = kernel.Incarnation("c" * 32)
_REG_GEN_B = kernel.Incarnation("d" * 32)
_HOST_A = kernel.HostId("host-a")
_HOST_B = kernel.HostId("host-b")
_BOOT = kernel.BootId("11111111-2222-3333-4444-555555555555")
_CLI = kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=_MACHINE_A)
_AGENT = kernel.VerifiedActor(
    principal=kernel.PrincipalKind.LIVE_AGENT,
    machine_name=_MACHINE_A,
    capabilities=kernel.effective_capabilities(kernel.PrincipalKind.LIVE_AGENT),
    runtime_id=_RUNTIME_A,
    executor_epoch=kernel.Epoch(1),
    registration_generation=_REG_GEN_A,
)
_AGENT_B = kernel.VerifiedActor(
    principal=kernel.PrincipalKind.LIVE_AGENT,
    machine_name=_MACHINE_B,
    capabilities=kernel.effective_capabilities(kernel.PrincipalKind.LIVE_AGENT),
    runtime_id=_RUNTIME_B,
    executor_epoch=kernel.Epoch(1),
    registration_generation=_REG_GEN_B,
)


def _ts(offset_seconds: int = 0) -> datetime:
    return _T0 + timedelta(seconds=offset_seconds)


def _digest(label: str) -> kernel.Digest:
    return kernel.Digest(storage.canonical_json_digest({"label": label}))


def _task_id(seed: int) -> kernel.TaskId:
    return kernel.TaskId.from_entropy(seed.to_bytes(8, "big"))


def _clock(
    now: datetime = _T0,
    *,
    obs_id: str = "clk-p0-a2",
    monotonic_observed_at: float = 100.0,
) -> kernel.ClockObservation:
    return kernel.ClockObservation(
        observation_id=obs_id,
        provider=kernel.ClockProviderKind.CHRONY,
        observed_at=now,
        monotonic_observed_at=monotonic_observed_at,
        boot_id=_BOOT,
        lower_error_seconds=-0.001,
        upper_error_seconds=0.001,
        max_drift_rate=0.0001,
        provider_margin_seconds=0.001,
    )


def _budget(
    *,
    items_limit: int = 64,
    operations_limit: int = 512,
    bytes_limit: int = 4 * 1024 * 1024,
    soft_deadline_ms: int = 5000,
) -> kernel.WorkBudget:
    return kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=items_limit,
            operations_limit=operations_limit,
            bytes_limit=bytes_limit,
            soft_deadline_ms=soft_deadline_ms,
            initial_batch_size=min(4, items_limit),
        ),
        clock_ns=time.monotonic_ns,
    )


class _RecordingLockHierarchy(storage.LockHierarchy):
    """Thread-safe lock hierarchy recorder detecting cross-domain and rank inversions."""

    def __init__(self) -> None:
        super().__init__()
        self._mu = threading.Lock()
        self.edges: list[tuple[tuple[str, int], tuple[str, int]]] = []
        self.acquisitions: list[tuple[str, int, str]] = []

    def _record(self, key: storage.LockKey, mode: str) -> None:
        held = self.held_locks()
        with self._mu:
            self.acquisitions.append((key.domain, key.rank, mode))
            if held:
                top_key, _ = held[-1]
                self.edges.append(((top_key.domain, top_key.rank), (key.domain, key.rank)))

    def shared(self, key: storage.LockKey, *, blocking: bool = True, create: bool = False):  # type: ignore[override]
        self._record(key, "shared")
        return super().shared(key, blocking=blocking, create=create)

    def exclusive(self, key: storage.LockKey, *, blocking: bool = True, create: bool = False):  # type: ignore[override]
        self._record(key, "exclusive")
        return super().exclusive(key, blocking=blocking, create=create)


def _assert_no_lock_inversions(rec: _RecordingLockHierarchy) -> None:
    for (parent_domain, parent_rank), (child_domain, child_rank) in rec.edges:
        assert parent_domain == child_domain, (
            f"Cross-domain lock nesting: ({parent_domain}, {parent_rank}) -> ({child_domain}, {child_rank})"
        )
        if parent_domain == "shared" and parent_rank == 70:
            assert child_rank > 70, f"Forbidden Rank-70 inversion: 70 -> {child_rank}"
    assert rec.held_locks() == ()


def _make_env(
    tmp_path: Path,
    *,
    locks: project.ProjectLockManager | None = None,
    now_dt: datetime = _T0,
) -> tuple[project.ProjectStore, runner.RunnerContext, project.ObligationStore, storage.DurableStore]:
    root = tmp_path / "shared" / ".qexp"
    durable = storage.DurableStore()
    store = project.ProjectStore(root, storage=durable, locks=locks)
    store.initialize_project(actor=_CLI, project_id=_PROJECT_ID, updated_at=now_dt)
    store.register_machine(
        project.RegisterMachineRequest(
            machine_name=_MACHINE_A,
            runtime_id=_RUNTIME_A,
            shared_root=root,
            host_id=_HOST_A,
            registration_generation=_REG_GEN_A,
            now_utc=now_dt,
        ),
        actor=_CLI,
    )
    obl_store = project.ObligationStore(store.layout, storage=durable, locks=store.locks)
    ctx = runner.RunnerContext(
        project_id=_PROJECT_ID,
        layout=store.layout,
        local_machine_name=_MACHINE_A,
        store=store,
        reader=store.reader,
        now_utc=lambda: now_dt,
        locks=None
        if locks is not None and type(locks.hierarchy) is not storage.LockHierarchy
        else store.locks.hierarchy,
    )
    return store, ctx, obl_store, durable


def _make_items(
    count: int,
    *,
    group_placement: bool = True,
    machine: kernel.MachineName = _MACHINE_A,
    name_prefix: str = "job",
    command: tuple[str, ...] | None = None,
    extra_spec: dict[str, Any] | None = None,
) -> tuple[project.SubmissionItemInput, ...]:
    placement = (
        kernel.TaskPlacement(mode=kernel.PlacementMode.GROUP)
        if group_placement
        else kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(machine,))
    )
    return tuple(
        project.SubmissionItemInput(
            command=command if command is not None else ("python", "-c", f"print({i})"),
            working_directory="/work",
            lane=kernel.Lane.GPU,
            requested_gpus=1,
            name=f"{name_prefix}-{i:03d}",
            placement=placement,
            extra_spec=extra_spec or {},
        )
        for i in range(count)
    )


def _submit_group_tasks(
    store: project.ProjectStore,
    count: int,
    *,
    idem_key: str,
    create_group: bool = False,
    worker_delta: dict[str, dict[str, str]] | None = None,
    name_prefix: str = "job",
    command: tuple[str, ...] | None = None,
    updated_at: datetime = _T0,
) -> project.SubmissionCommitResult:
    prep = store.prepare_submission(
        project.SubmissionRequest(
            items=_make_items(count, group_placement=True, name_prefix=name_prefix, command=command),
            target_group=_GROUP,
            create_group=create_group,
            worker_delta=worker_delta,
            idempotency_key=idem_key,
        ),
        actor=_CLI,
        updated_at=updated_at,
    )
    return store.continue_submission(
        prep.operation_id,
        kernel.ExpectedRevision(prep.prepared_rev),
        actor=_CLI,
        updated_at=updated_at,
    )


def _put_task(
    store: project.ProjectStore,
    durable: storage.DurableStore,
    task_id: kernel.TaskId,
    *,
    phase: str = "succeeded",
    group: kernel.GroupName | None = None,
    rank: int = 10,
    lane: kernel.Lane = kernel.Lane.GPU,
    gpus: int = 1,
    cpus: int | None = None,
    paused: bool = False,
    depends_on: tuple[kernel.TaskId, ...] = (),
    gather: kernel.GatherBinding | None = None,
    expected_rev: int = 0,
    tx_suffix: str = "init",
) -> TaskAggregate:
    fences = project.ScopeFenceStore(store.layout, project_id=_PROJECT_ID, storage=durable, locks=store.locks)
    task_store = TaskCellStore(store.layout, storage=durable, locks=store.locks)
    ptx = ProjectTx(
        store.layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=store.locks,
        scope_fences=fences,
    )
    placement = (
        kernel.TaskPlacement(mode=kernel.PlacementMode.GROUP)
        if group is not None
        else kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(_MACHINE_A,))
    )
    agg = TaskAggregate(
        task_id=task_id,
        name=f"t-{task_id.value}",
        group_name=group,
        phase=phase,  # type: ignore[arg-type]
        placement=placement,
        spec_ref=TaskSpecRef(
            lane=lane,
            requested_gpus=gpus,
            requested_cpus=cpus,
            working_directory="/tmp/work",
            spec_digest=_digest(task_id.value),
            inline_spec={"cmd": ["echo", task_id.value]},
        ),
        actor=TaskActor(principal=kernel.PrincipalKind.CLI, machine_name=_MACHINE_A),
        scheduling=TaskSchedulingState(
            ready_generation=1,
            queue_rank=rank,
            paused=paused,
            paused_at=_T0_STR if paused else None,
            gather=gather,
        ),
        depends_on_task_ids=tuple(sorted(depends_on)),
        phase_changed_at=_T0_STR,
        created_at=_T0_STR,
        updated_at=_T0_STR,
    )
    res = task_store.publish_task_via_tx(
        ptx,
        task_id,
        expected_rev=kernel.ExpectedRevision(kernel.Revision(expected_rev)),
        tx_id=kernel.TxId(f"tx-{task_id.value}-{tx_suffix}"),
        build_update=lambda _cur: (agg, lambda: None, ()),
        actor=_CLI,
        updated_at=_T0_STR,
    )
    assert res.outcome == "won" and res.task is not None
    return res.task


def _sync_dep_shards(
    store: project.ProjectStore,
    durable: storage.DurableStore,
    *,
    tag: str,
) -> deps.DependencyIndex:
    dep_index = deps.DependencyIndex(
        store.layout, project_id=_PROJECT_ID, storage=durable, locks=store.locks, project_store=store
    )
    graph = store.reader.read_dependency_graph(ensure_durable=True)
    dep_scope = kernel.ScopeKey("dep:graph")
    cur = store.reader.read_scope_fence(dep_scope, ensure_durable=True)
    exp = kernel.ExpectedRevision(kernel.Revision(0 if cur is None else cur.rev.value))
    covered = (0 if cur is None else cur.rev.value) + 1
    clear_ids = () if cur is None else tuple(intent.tx_id for intent in cur.pending.values())
    with (
        store.locks.shared(store.locks.schema_key(), create=False),
        store.locks.exclusive(store.locks.scope_key(dep_scope)),
    ):
        store.commit_scope_rebuild(
            project.CommitScopeRebuildRequest(
                scope_key=dep_scope,
                expected_rev=exp,
                tx_id=kernel.TxId(f"tx-dep-{tag}"),
                covered_rev=covered,
                domain_meta={"covered_graph_rev": graph.graph_rev},
                clear_tx_ids=clear_ids,
                updated_at=_T0,
            ),
            actor=_CLI,
        )
    for idx in range(project.DEPENDENCY_SHARD_COUNT):
        hx = f"{idx:02x}"
        dep_index.rebuild_shard(hx, actor=_CLI, updated_at=_T0)
    return dep_index


def _clean_scope(store: project.ProjectStore, scope: kernel.ScopeKey, tx_name: str) -> None:
    cur = store.reader.read_scope_fence(scope, ensure_durable=True)
    with (
        store.locks.shared(store.locks.schema_key()),
        store.locks.exclusive(store.locks.scope_key(scope)),
    ):
        cur = store.reader.read_scope_fence(scope, ensure_durable=True)
        exp = kernel.ExpectedRevision(kernel.Revision(0) if cur is None else cur.rev)
        next_rev = 1 if cur is None else cur.rev.value + 1
        inc = kernel.Incarnation(f"inc-{tx_name}") if cur is None else cur.scope_incarnation
        store.commit_scope_rebuild(
            project.CommitScopeRebuildRequest(
                scope_key=scope,
                expected_rev=exp,
                tx_id=kernel.TxId(tx_name),
                covered_rev=next_rev,
                scope_incarnation=inc,
                clear_tx_ids=() if cur is None else tuple(it.tx_id for it in cur.pending.values()),
                view_root=None if cur is None else cur.view_root,
                view_root_digest=None if cur is None else cur.view_root_digest,
                updated_at=_T0,
            ),
            actor=_CLI,
        )


def _mv(
    *,
    visible: tuple[int, ...] = (0, 1),
    cpus: int = 8,
) -> kernel.MachineView:
    return kernel.MachineView(
        machine_name=_MACHINE_A,
        visible_gpus=visible,
        draining_gpus=(),
        reserved_gpus=(),
        external_busy_gpus=(),
        external_vram_policy=kernel.ExternalVramPolicy.SKIP_BUSY,
        unreserved_gpu_capacity=len(visible),
        unreserved_cpu_capacity=cpus,
        group_gpu_usage={},
    )


def _publish_obs_rows(
    store: project.ProjectStore,
    obs_idx: obs.ObservationIndex,
    tasks: list[TaskAggregate],
    tag: str,
) -> None:
    for task in tasks:
        assert task.rev is not None
        sk = project.observation_shard_scope_key(task.task_id)
        tx = kernel.TxId(f"obs-{task.task_id.value}-{tag}")
        touch = project.ScopeTouch(
            sk, "task", task.task_id.value, task.rev.value, "upsert", kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION
        )
        store.bump_scope_fences(project.BumpScopeFencesRequest((touch,), tx, _T0), actor=_CLI)
        row = obs.ObservationRow(
            task_id=task.task_id.value,
            source_task_rev=task.rev.value,
            tombstone_bit=0,
            submission_op_id=None,
            name=task.name,
            group_name=None if task.group_name is None else task.group_name.value,
            phase=task.phase,
            paused=task.scheduling.paused,
            phase_changed_at=task.phase_changed_at,
            lane=task.spec_ref.lane.value,
            requested_gpus=task.spec_ref.requested_gpus,
            requested_cpus=task.spec_ref.requested_cpus,
            queue_rank=task.scheduling.queue_rank,
            claim_machine=None,
            current_attempt_id=None,
            created_at=task.created_at,
        )
        delta = cov.MonotonicDelta(tx, task.task_id.value, (row.source_task_rev, 0), "upsert", 0, row.to_dict())
        assert obs_idx.apply_task_deltas(sk, tx, (delta,), actor=_CLI) == "published"


def _put_gather_slot(
    store: project.ProjectStore,
    durable: storage.DurableStore,
    slot: project.GatherSlotSnapshot,
) -> None:
    with (
        store.locks.shared(store.locks.schema_key()),
        store.locks.exclusive(store.locks.gather_key(slot.machine_name)),
    ):
        cell = storage.VersionedCasCell(
            store.layout.gather_dir(slot.machine_name),
            storage.StagingArea(store.layout.tmp_dir, "test", "gather"),
            max_bytes=project.GATHER_SLOT_MAX_BYTES,
            lock_key=store.locks.gather_key(slot.machine_name),
        )
        cur = cell.read_latest(ensure_durable=True)
        exp = 0 if isinstance(cur, storage.CellReadEmpty) else cur.snapshot.rev
        target_rev = exp + 1
        cell.cas_publish(
            exp,
            slot.to_payload(),
            tx_id=f"gth-{slot.machine_name.value}-{target_rev}",
            commit_nonce=secrets.token_hex(16),
            causal_chain_verifier=lambda hr, _t, n: cell.verify_hash_chain_membership(hr, target_rev, n),
        )
    _clean_scope(store, kernel.ScopeKey(f"ready:gather.{slot.machine_name.value}"), f"gth-cln-{slot.generation}")


def _make_queue_harness(tmp_path: Path):
    store, ctx, obl_store, durable = _make_env(tmp_path)
    layout = store.layout
    locks = store.locks
    fences = project.ScopeFenceStore(layout, project_id=_PROJECT_ID, storage=durable, locks=locks)
    groups = project.GroupCellStore(layout, storage=durable, locks=locks)
    ready_idx = rdy.ReadyIndex(layout, project_id=_PROJECT_ID, storage=durable, locks=locks, project_store=store)
    obs_idx = obs.ObservationIndex(layout, project_id=_PROJECT_ID, storage=durable, locks=locks, project_store=store)
    obs_qs = obs.ObservationQueryStore(obs_idx, reader=store.reader, storage=durable, locks=locks)
    verifier = cov.CoverageVerifier(
        layout, project_id=_PROJECT_ID, reader=store.reader, storage=durable, locks=locks.hierarchy
    )
    queue_engine = rdy.QueueEngine(
        ready_idx, obs_query_store=obs_qs, verifier=verifier, reader=store.reader, storage=durable, locks=locks
    )
    _clean_scope(store, kernel.ScopeKey("ready:catalog"), "cat-init")
    for idx in range(project.OBSERVATION_SHARD_COUNT):
        _clean_scope(store, kernel.ScopeKey(f"obs:{idx:02x}"), f"obs-init-{idx:02x}")
    with locks.shared(locks.schema_key()), locks.exclusive(locks.group_key(_GROUP)):
        cell = groups.cell(_GROUP)
        payload = groups.prepare_group_write(
            group_name=_GROUP,
            tx_id=kernel.TxId("grp-init-1"),
            dispatch_state="active",
            worker_set={_MACHINE_A.value: project.GroupWorkerEntry("active", "primary", None, 0)},
            next_seq=2,
            updated_at=_T0,
            actor=_CLI,
        )
        cell.cas_publish(
            0,
            payload,
            tx_id="grp-init-1",
            commit_nonce=secrets.token_hex(16),
            causal_chain_verifier=lambda hr, _t, n: cell.verify_hash_chain_membership(hr, 1, n),
        )
    _clean_scope(store, kernel.ScopeKey(f"ready:group.{_GROUP.value}"), "grp-init")
    assert fences is not None
    return store, ctx, obl_store, durable, ready_idx, obs_idx, queue_engine


def test_p0_paginated_group_cancel_via_runner_preserves_above_high_watermark(tmp_path: Path) -> None:
    store, ctx, _obl_store, _durable = _make_env(tmp_path)
    # 14 byte-packed tasks span 3 uneven submission pages ([6, 6, 2], seq 1..14).
    sub1 = _submit_group_tasks(
        store,
        14,
        idem_key="p0-gc-1",
        create_group=True,
        worker_delta={_MACHINE_A.value: {"role": "primary"}},
        name_prefix="early",
        command=("python", "run.py", "a" * 1800),
    )
    assert sub1.manifest.page_count == 3
    assert [page.item_count for page in sub1.manifest.pages] == [6, 6, 2]
    assert sub1.group_seq_range == {"seq_start": 1, "seq_end": 14}

    started = store.begin_group_cancel(_GROUP, terminate_running=False, actor=_CLI, updated_at=_T0)
    assert started.high_watermark == 14

    sub2 = _submit_group_tasks(store, 3, idem_key="p0-gc-2", name_prefix="late", updated_at=_ts(1))
    assert sub2.group_seq_range == {"seq_start": 15, "seq_end": 17}

    eng = runner.ObligationRunner()
    steps = 0
    last_report: runner.ObligationStepReport | None = None
    while steps < 24:
        steps += 1
        # items_limit=4 is non-divisible by page size 6, forcing mid-page resume and cross-page transitions.
        step_budget = _budget(items_limit=4, operations_limit=512)
        rep = eng.advance_step(ctx, step_budget, actor=_CLI)
        assert step_budget.snapshot().items_consumed <= 4
        assert rep.obligation_id == started.obligation_id
        last_report = rep
        if rep.progress_scope is runner.ProgressScope.OUTBOX_DRAINED:
            break

    assert steps >= 4
    assert last_report is not None
    assert last_report.idle_clear is True
    assert last_report.tail_proof.confirmed_global_empty is True

    for tid in sub1.task_ids:
        task = store.reader.read_task(tid, ensure_durable=True)
        assert task is not None and task.phase == "cancelled"
    for tid in sub2.task_ids:
        task = store.reader.read_task(tid, ensure_durable=True)
        assert task is not None and task.phase == "queued"


def test_p0_worker_remove_epoch_guard_and_concurrent_runner_double_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec_a = _RecordingLockHierarchy()
    rec_b = _RecordingLockHierarchy()
    root = tmp_path / "shared" / ".qexp"
    layout = project.ProjectLayout(root)
    locks_a = project.ProjectLockManager(layout, hierarchy=rec_a)
    locks_b = project.ProjectLockManager(layout, hierarchy=rec_b)

    store, ctx_a, obl_store, _durable = _make_env(tmp_path, locks=locks_a)
    store.register_machine(
        project.RegisterMachineRequest(
            machine_name=_MACHINE_B,
            runtime_id=_RUNTIME_B,
            shared_root=root,
            host_id=_HOST_B,
            registration_generation=_REG_GEN_B,
            now_utc=_T0,
        ),
        actor=_CLI,
    )

    # 14 byte-packed tasks span 3 uneven submission pages ([6, 6, 2], seq 1..14).
    sub1 = _submit_group_tasks(
        store,
        14,
        idem_key="p0-wr-1",
        create_group=True,
        worker_delta={
            _MACHINE_A.value: {"role": "primary"},
            _MACHINE_B.value: {"role": "primary"},
        },
        name_prefix="wr-early",
        command=("python", "run.py", "a" * 1800),
    )
    assert sub1.manifest.page_count == 3
    page_counts = [page.item_count for page in sub1.manifest.pages]
    assert page_counts == [6, 6, 2]
    assert sub1.group_seq_range == {"seq_start": 1, "seq_end": 14}

    # Claim one task on page 0 and a non-first task on the final partial page on _MACHINE_A
    # (derived from manifest boundaries), plus one peer task on _MACHINE_B.
    last_page_start = sum(page_counts[:-1])
    assert page_counts[0] >= 2 and page_counts[-1] >= 2
    t_a_p0, t_b_p0, t_a_p1 = sub1.task_ids[0], sub1.task_ids[1], sub1.task_ids[last_page_start + 1]
    c_a_p0 = store.commit_claim(
        project.CommitClaimRequest(
            task_id=t_a_p0,
            tx_id=kernel.TxId("tx-claim-wr-a0"),
            machine_name=_MACHINE_A,
            acquisition_id=kernel.AcquisitionId("acq-wr-a0"),
            assigned_gpus=(0,),
            clock_observation=_clock(_T0),
            lease_ttl_seconds=60.0,
            updated_at=_T0,
        ),
        actor=_AGENT,
    )
    c_a_p1 = store.commit_claim(
        project.CommitClaimRequest(
            task_id=t_a_p1,
            tx_id=kernel.TxId("tx-claim-wr-a1"),
            machine_name=_MACHINE_A,
            acquisition_id=kernel.AcquisitionId("acq-wr-a1"),
            assigned_gpus=(1,),
            clock_observation=_clock(_T0),
            lease_ttl_seconds=60.0,
            updated_at=_T0,
        ),
        actor=_AGENT,
    )
    c_b_p0 = store.commit_claim(
        project.CommitClaimRequest(
            task_id=t_b_p0,
            tx_id=kernel.TxId("tx-claim-wr-b0"),
            machine_name=_MACHINE_B,
            acquisition_id=kernel.AcquisitionId("acq-wr-b0"),
            assigned_gpus=(0,),
            clock_observation=_clock(_T0),
            lease_ttl_seconds=60.0,
            updated_at=_T0,
        ),
        actor=_AGENT_B,
    )
    assert c_a_p0.status == "committed" and c_a_p0.active_claim is not None
    assert c_a_p1.status == "committed" and c_a_p1.active_claim is not None
    assert c_b_p0.status == "committed" and c_b_p0.active_claim is not None

    started = store.begin_worker_removal(_GROUP, _MACHINE_A, terminate_running=True, actor=_CLI, updated_at=_T0)
    sub2 = _submit_group_tasks(store, 3, idem_key="p0-wr-2", name_prefix="wr-late", updated_at=_ts(1))
    assert sub2.group_seq_range == {"seq_start": 15, "seq_end": 17}

    obl = obl_store.read_obligation_item(started.obligation_id, ensure_durable=True)
    assert obl is not None

    # Stale expected_worker_state_epoch MUST return noop_stale without altering group or active tasks.
    stale_obl = project.ObligationRecord(
        rev=obl.rev,
        cell_incarnation=obl.cell_incarnation,
        obligation_id=obl.obligation_id,
        obligation_kind=obl.obligation_kind,
        target_id=obl.target_id,
        generation=obl.generation,
        state=obl.state,
        phase=obl.phase,
        cursor=obl.cursor,
        cursor_digest=obl.cursor_digest,
        progress_rev=obl.progress_rev,
        due_at=obl.due_at,
        retry_count=obl.retry_count,
        payload={**dict(obl.payload), "expected_worker_state_epoch": started.expected_worker_state_epoch + 7},
        draining_eligible=obl.draining_eligible,
        idle_blocking=obl.idle_blocking,
        retirement_proof=obl.retirement_proof,
        updated_at=obl.updated_at,
        created_at=obl.created_at,
        wait_scope=obl.wait_scope,
    )
    stale_res = runner.handle_worker_remove(ctx_a, stale_obl, _budget(items_limit=10), actor=_CLI)
    assert stale_res.status == "noop_stale"
    assert stale_res.completed is False
    grp_mid = store.reader.read_group(_GROUP, ensure_durable=True)
    assert grp_mid is not None and grp_mid.worker_set[_MACHINE_A.value].state == "draining"
    for tid in (t_a_p0, t_a_p1):
        unchanged = store.reader.read_task(tid, ensure_durable=True)
        assert unchanged is not None and unchanged.control.terminate_running is False

    # Paginate across [1..14] with non-divisible items_limit=4: signals _MACHINE_A tasks across page boundaries.
    eng = runner.ObligationRunner()
    slices = 0
    while slices < 12:
        slices += 1
        step_budget = _budget(items_limit=4, operations_limit=512)
        rep = eng.advance_step(ctx_a, step_budget, actor=_CLI)
        assert step_budget.snapshot().items_consumed <= 4
        assert rep.obligation_id == started.obligation_id
        if rep.wait_scope in {runner.WaitScope.RETRY_BACKOFF, runner.WaitScope.SHARED}:
            break

    assert slices >= 4
    grp_draining = store.reader.read_group(_GROUP, ensure_durable=True)
    assert grp_draining is not None and grp_draining.worker_set[_MACHINE_A.value].state == "draining"
    for tid in (t_a_p0, t_a_p1):
        signalled = store.reader.read_task(tid, ensure_durable=True)
        assert signalled is not None
        assert signalled.control.terminate_running is True
        assert signalled.control.cancellation_requested_at is not None
    # Peer task on _MACHINE_B and >H tasks (seq 15..17) remain completely untouched.
    peer_task = store.reader.read_task(t_b_p0, ensure_durable=True)
    assert peer_task is not None
    assert peer_task.phase == "running"
    assert peer_task.control.terminate_running is False
    assert peer_task.control.cancellation_requested_at is None
    for tid in sub2.task_ids:
        late_task = store.reader.read_task(tid, ensure_durable=True)
        assert late_task is not None and late_task.phase == "queued"
        assert late_task.control.terminate_running is False
        assert late_task.control.cancellation_requested_at is None

    # Settle both _MACHINE_A claims so final paginated verification can transition _MACHINE_A -> removing.
    for task_id, claim_obj in ((t_a_p0, c_a_p0.active_claim), (t_a_p1, c_a_p1.active_claim)):
        term = store.commit_terminal(
            project.CommitTerminalRequest(
                task_id=task_id,
                attempt_id=claim_obj.attempt_id,
                fencing_token=claim_obj.fencing_token,
                terminal_phase="cancelled",
                completed_at=_ts(2),
                reason="worker_removed",
            ),
            actor=_AGENT,
        )
        assert term.status == "committed"

    # Synchronize two independent runners strictly INSIDE Phase 2 (after both select the same obligation).
    store_b = project.ProjectStore(root, storage=storage.DurableStore(), locks=locks_b)
    ctx_a_due = runner.RunnerContext(
        project_id=_PROJECT_ID,
        layout=layout,
        local_machine_name=_MACHINE_A,
        store=store,
        reader=store.reader,
        now_utc=lambda: _ts(30),
        locks=None,
    )
    ctx_b_due = runner.RunnerContext(
        project_id=_PROJECT_ID,
        layout=layout,
        local_machine_name=_MACHINE_A,
        store=store_b,
        reader=store_b.reader,
        now_utc=lambda: _ts(30),
        locks=None,
    )

    orig_wr = runner.engine.handle_worker_remove
    barrier = threading.Barrier(2)
    phase2_selected: list[kernel.OperationId] = []
    phase2_locks_held: list[tuple[Any, ...]] = []
    obs_mu = threading.Lock()

    def _sync_wr(ctx: runner.RunnerContext, obligation: project.ObligationRecord, *args: Any, **kwargs: Any):
        with obs_mu:
            phase2_selected.append(obligation.obligation_id)
            phase2_locks_held.append(ctx.store.locks.hierarchy.held_locks())
        barrier.wait(timeout=5.0)
        return orig_wr(ctx, obligation, *args, **kwargs)

    monkeypatch.setattr(runner.engine, "handle_worker_remove", _sync_wr)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(eng.advance_step, ctx_a_due, _budget(items_limit=128, operations_limit=2048), actor=_CLI)
        f2 = pool.submit(eng.advance_step, ctx_b_due, _budget(items_limit=128, operations_limit=2048), actor=_CLI)
        r1, r2 = f1.result(), f2.result()

    assert phase2_selected == [started.obligation_id, started.obligation_id]
    assert all(held == () for held in phase2_locks_held)
    _assert_no_lock_inversions(rec_a)
    _assert_no_lock_inversions(rec_b)

    # Exact 1 Phase-3 CAS winner + 1 Phase-3 CAS loser (neither runner selected None).
    assert r1.obligation_id == started.obligation_id and r2.obligation_id == started.obligation_id
    winners = [r for r in (r1, r2) if r.next_cursor is not None]
    losers = [r for r in (r1, r2) if r.next_cursor is None]
    assert len(winners) == 1 and len(losers) == 1
    assert winners[0].progress_scope in {
        runner.ProgressScope.OUTBOX_DRAINED,
        runner.ProgressScope.OBLIGATION_COMPLETE,
    }
    assert losers[0].items_processed == 0
    assert losers[0].wait_scope is runner.WaitScope.NONE
    assert losers[0].reason is not None

    final_obl = store.reader.read_obligation_item(started.obligation_id, ensure_durable=True)
    assert final_obl is not None and final_obl.state == "COMPLETED"
    grp_final = store.reader.read_group(_GROUP, ensure_durable=True)
    assert grp_final is not None
    assert grp_final.worker_set[_MACHINE_A.value].state == "removing"
    assert grp_final.worker_set[_MACHINE_B.value].state == "active"
    peer_final = store.reader.read_task(t_b_p0, ensure_durable=True)
    assert peer_final is not None and peer_final.phase == "running" and peer_final.control.terminate_running is False
    for tid in sub2.task_ids:
        task = store.reader.read_task(tid, ensure_durable=True)
        assert task is not None and task.phase == "queued" and task.control.terminate_running is False
    assert eng.probe_outbox_tail(ctx_a_due).confirmed_global_empty is True


def test_p0_gather_arming_power_loss_recovery_and_infeasible_release(tmp_path: Path) -> None:
    store, ctx, obl_store, _durable = _make_env(tmp_path)
    sub = _submit_group_tasks(
        store,
        2,
        idem_key="p0-gth-1",
        create_group=True,
        worker_delta={_MACHINE_A.value: {"role": "primary"}},
        name_prefix="gth",
    )
    old_tid, new_tid = sub.task_ids

    armed = store.arm_gather(
        project.ArmGatherRequest(machine_name=_MACHINE_A, task_id=old_tid, gather_id=kernel.GatherId("gth-old")),
        actor=_CLI,
        updated_at=_T0,
    )
    assert armed.status == "armed"

    gathers = store._services().gather_store  # noqa: SLF001
    with pytest.raises(RuntimeError, match="power-loss-arming"):
        gathers.arm_gather(
            project.ArmGatherRequest(
                machine_name=_MACHINE_A,
                task_id=new_tid,
                gather_id=kernel.GatherId("gth-new"),
                replace_existing=True,
            ),
            actor=_CLI,
            updated_at=_T0,
            failpoint=lambda pt: (
                (_ for _ in ()).throw(RuntimeError("power-loss-arming")) if pt == "after_arming" else None
            ),
        )
    slot_arming = store.reader.read_gather_slot(_MACHINE_A, ensure_durable=True)
    assert slot_arming.phase == "ARMING"
    assert slot_arming.generation == 2
    assert slot_arming.old_task_id == old_tid
    assert slot_arming.old_group == _GROUP
    assert slot_arming.old_gen == kernel.Generation(1)

    eng = runner.ObligationRunner()

    # Stale generation obligation retires as SUPERSEDED without touching ARMING slot.
    stale_enq = obl_store.enqueue_obligation(
        obligation_id=kernel.OperationId("obl-gth-stale"),
        obligation_kind="gather_recovery",
        target_id=_MACHINE_A.value,
        tx_id=kernel.TxId("tx-enq-gth-stale"),
        actor=_CLI,
        payload={"machine_name": _MACHINE_A.value, "generation": 99},
        due_at=_T0_STR,
        created_at=_T0_STR,
        dedup_active_target=False,
    )
    assert stale_enq.record is not None
    stale_rep = eng.advance_step(ctx, _budget(items_limit=4), actor=_CLI, expected_key=stale_enq.record.key)
    assert stale_rep.progress_scope is runner.ProgressScope.OUTBOX_DRAINED
    stale_after = store.reader.read_obligation_item(stale_enq.record.obligation_id, ensure_durable=True)
    assert stale_after is not None and stale_after.state == "SUPERSEDED"
    assert store.reader.read_gather_slot(_MACHINE_A, ensure_durable=True).phase == "ARMING"

    # Matching gen=2 obligation recovers ARMING slot, clears old owner binding, returns to IDLE.
    rec_enq = obl_store.enqueue_obligation(
        obligation_id=kernel.OperationId("obl-gth-rec"),
        obligation_kind="gather_recovery",
        target_id=_MACHINE_A.value,
        tx_id=kernel.TxId("tx-enq-gth-rec"),
        actor=_CLI,
        payload={"machine_name": _MACHINE_A.value, "generation": 2},
        due_at=_T0_STR,
        created_at=_T0_STR,
        dedup_active_target=False,
    )
    assert rec_enq.record is not None
    rec_rep = eng.advance_step(ctx, _budget(items_limit=4), actor=_CLI, expected_key=rec_enq.record.key)
    assert rec_rep.progress_scope is runner.ProgressScope.OUTBOX_DRAINED
    assert rec_rep.items_processed == 1
    assert store.reader.read_gather_slot(_MACHINE_A, ensure_durable=True).phase == "IDLE"
    old_task = store.reader.read_task(old_tid, ensure_durable=True)
    assert old_task is not None and old_task.scheduling.gather is None

    # Arm gen=3, retire machine (offline/infeasible), then drive gather_recovery via runner.
    rearmed = store.arm_gather(
        project.ArmGatherRequest(machine_name=_MACHINE_A, task_id=new_tid, gather_id=kernel.GatherId("gth-offline")),
        actor=_CLI,
        updated_at=_T0,
    )
    assert rearmed.status == "armed" and rearmed.slot is not None and rearmed.slot.generation == 3

    store.validate_and_renew_registration(
        project.RegistrationRenewRequest(
            machine_name=_MACHINE_A,
            runtime_id=_RUNTIME_A,
            registration_generation=_REG_GEN_A,
            lease_ttl_seconds=10.0,
            now_utc=_T0,
        ),
        actor=_CLI,
    )
    ret_clock = _clock(_T0 + timedelta(days=1), obs_id="clk-retire-gth", monotonic_observed_at=time.monotonic())
    store.retire_machine(
        project.RetireMachineRequest(
            machine_name=_MACHINE_A,
            expected_generation=_REG_GEN_A,
            reason="offline",
            now_utc=_T0 + timedelta(days=1),
            now_monotonic=ret_clock.monotonic_observed_at,
        ),
        reclaimer_clock=ret_clock,
        actor=_CLI,
    )
    rel_enq = obl_store.enqueue_obligation(
        obligation_id=kernel.OperationId("obl-gth-rel"),
        obligation_kind="gather_recovery",
        target_id=_MACHINE_A.value,
        tx_id=kernel.TxId("tx-enq-gth-rel"),
        actor=_CLI,
        payload={"machine_name": _MACHINE_A.value, "generation": 3},
        due_at=_T0_STR,
        created_at=_T0_STR,
        dedup_active_target=False,
    )
    assert rel_enq.record is not None
    rel_rep = eng.advance_step(ctx, _budget(items_limit=4), actor=_CLI, expected_key=rel_enq.record.key)
    assert rel_rep.progress_scope is runner.ProgressScope.OUTBOX_DRAINED
    assert rel_rep.tail_proof.confirmed_global_empty is True
    assert store.reader.read_gather_slot(_MACHINE_A, ensure_durable=True).phase == "IDLE"
    new_task = store.reader.read_task(new_tid, ensure_durable=True)
    assert new_task is not None and new_task.scheduling.gather is None


def test_p0_ab02_outbox_tail_proof_all_four_combinations(tmp_path: Path) -> None:
    store, ctx, obl_store, _durable = _make_env(tmp_path)
    elig_store = runner.LocalEligibilityStore(tmp_path / "local", project_key=_PROJECT_ID.value)
    eng = runner.ObligationRunner(local_eligibility_store=elig_store)

    # Combination 4a: (more=False, idle_blocking=False, confirmed_global_empty=True) -> ALLOWED.
    p_empty = eng.probe_outbox_tail(ctx)
    assert (p_empty.more, p_empty.idle_blocking, p_empty.confirmed_global_empty) == (False, False, True)
    assert runner.is_outbox_idle_clear(p_empty) is True

    # Combination 4b: (more=False, idle_blocking=False, confirmed_global_empty=False) via WAITING+PEER_LOCAL -> ALLOWED.
    future_15 = kernel.format_utc_seconds(_ts(15))
    peer_tid = _task_id(201)
    peer_enq = obl_store.enqueue_obligation(
        obligation_id=kernel.OperationId("obl-ab02-peer"),
        obligation_kind="task_cleanup",
        target_id=peer_tid.value,
        tx_id=kernel.TxId("tx-enq-ab02-peer"),
        actor=_CLI,
        phase="awaiting_acks",
        state="WAITING",
        due_at=future_15,
        created_at=_T0_STR,
        idle_blocking=False,
        wait_scope=runner.WaitScope.PEER_LOCAL,
        payload={
            "task_id": peer_tid.value,
            "cleanup_revision": 1,
            "required_machines": [_MACHINE_B.value],
            "exempted_machines": {},
            "acknowledgements": {},
        },
        dedup_active_target=False,
    )
    assert peer_enq.record is not None
    snap0 = elig_store.read_local_eligibility_view()
    elig_store.merge_step_result(
        obligation_id="obl-ab02-peer",
        wait_scope=runner.WaitScope.PEER_LOCAL,
        now_utc=_T0,
        expected_merge_seq=snap0.merge_seq,
    )
    p_peer = eng.probe_outbox_tail(ctx)
    assert (p_peer.more, p_peer.idle_blocking, p_peer.confirmed_global_empty) == (False, False, False)
    assert p_peer.deferred_count == 1
    assert runner.is_outbox_idle_clear(p_peer) is True

    # Even if a WAITING+PEER_LOCAL slot is past due, confirm_outbox_tail never emits (more=True, idle_blocking=False).
    past_ctx = runner.RunnerContext(
        project_id=_PROJECT_ID,
        layout=store.layout,
        local_machine_name=_MACHINE_A,
        store=store,
        reader=store.reader,
        now_utc=lambda: _ts(30),
        locks=store.locks.hierarchy,
    )
    p_peer_past = eng.probe_outbox_tail(past_ctx)
    assert (p_peer_past.more, p_peer_past.idle_blocking, p_peer_past.confirmed_global_empty) == (False, False, False)
    assert runner.is_outbox_idle_clear(p_peer_past) is True

    # Combination 2: (more=True, idle_blocking=False) -> exit gate BLOCKED.
    # Structural note: project.obligations.ObligationStore.confirm_outbox_tail() has no
    # max_scan/budget parameter and sets has_due=True only in the else branch that also sets
    # any_idle_blocking=True (and pending_sync / cas_conflict / tx_indeterminate all return
    # (True, True, False)); past-due WAITING+PEER_LOCAL above likewise yields (False, False, False).
    # Verify the exit-gate predicate still blocks (more=True, idle_blocking=False) defensively.
    synthetic_c2 = runner.OutboxTailProof(
        more=True,
        idle_blocking=False,
        confirmed_global_empty=False,
        outbox_rev=p_peer.outbox_rev,
        active_slot_count=1,
        deferred_count=0,
    )
    assert runner.is_outbox_idle_clear(synthetic_c2) is False

    # Combination 3a: (more=False, idle_blocking=True) via active LOCAL_BLOCKER deferral -> BLOCKED.
    snap1 = elig_store.read_local_eligibility_view()
    elig_store.merge_step_result(
        obligation_id="obl-ab02-peer",
        wait_scope=runner.WaitScope.LOCAL_BLOCKER,
        now_utc=_T0,
        expected_merge_seq=snap1.merge_seq,
    )
    p_local_block = eng.probe_outbox_tail(ctx)
    assert (p_local_block.more, p_local_block.idle_blocking, p_local_block.confirmed_global_empty) == (
        False,
        True,
        False,
    )
    assert runner.is_outbox_idle_clear(p_local_block) is False

    # Clear local deferral and verify Combination 3b: future-due WAITING+RETRY_BACKOFF -> (False, True) BLOCKED.
    snap2 = elig_store.read_local_eligibility_view()
    elig_store.merge_step_result(
        obligation_id="obl-ab02-peer",
        wait_scope=runner.WaitScope.NONE,
        now_utc=_T0,
        expected_merge_seq=snap2.merge_seq,
        clear_entry=True,
    )
    store.commit_obligation_step(
        project.CommitObligationStepRequest(
            expected_key=peer_enq.record.key,
            tx_id=kernel.TxId("tx-step-ab02-retry"),
            next_state="WAITING",
            next_phase="awaiting_acks",
            next_cursor={},
            next_due_at=kernel.format_utc_seconds(_ts(10)),
            idle_blocking=True,
            wait_scope=runner.WaitScope.RETRY_BACKOFF,
            updated_at=_T0,
        ),
        actor=_CLI,
    )
    p_retry = eng.probe_outbox_tail(ctx)
    assert (p_retry.more, p_retry.idle_blocking, p_retry.confirmed_global_empty) == (False, True, False)
    assert runner.is_outbox_idle_clear(p_retry) is False

    # Combination 1: (more=True, idle_blocking=True) via active due PENDING obligation -> BLOCKED.
    due_enq = obl_store.enqueue_obligation(
        obligation_id=kernel.OperationId("obl-ab02-due"),
        obligation_kind="closed_gc",
        target_id="gc-ab02",
        tx_id=kernel.TxId("tx-enq-ab02-due"),
        actor=_CLI,
        phase="unreferenced_blobs",
        due_at=_T0_STR,
        created_at=_T0_STR,
        dedup_active_target=False,
    )
    assert due_enq.record is not None
    p_due = eng.probe_outbox_tail(ctx)
    assert (p_due.more, p_due.idle_blocking, p_due.confirmed_global_empty) == (True, True, False)
    assert runner.is_outbox_idle_clear(p_due) is False

    # Exhausted budget with due work also yields (more=True, idle_blocking=True) -> BLOCKED.
    exhausted = _budget(items_limit=1, operations_limit=1)
    assert exhausted.reserve(max_operations=1) is not None
    rep_ex = eng.advance_step(ctx, exhausted, actor=_CLI)
    assert rep_ex.wait_scope is runner.WaitScope.BUDGET_EXHAUSTED
    assert (rep_ex.tail_proof.more, rep_ex.tail_proof.idle_blocking) == (True, True)
    assert rep_ex.idle_clear is False


def test_p0_ad02_worker_local_cleanup_intent_ack_roundtrip_and_live_dependent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, ctx, _obl_store, durable = _make_env(tmp_path)
    prereq = _task_id(301)
    dependent = _task_id(302)
    prereq_attempt = kernel.AttemptId(prereq, 1)
    _put_task(store, durable, prereq, phase="succeeded")
    _put_task(store, durable, dependent, phase="queued")

    # Wire live dependent edge before cleanup preparation, then bypass only prepare_task_cleanup's
    # pre-check so we exercise the runner's defense-in-depth DependencyIndex guard.
    task_store = TaskCellStore(store.layout, storage=durable, locks=store.locks)
    fences = project.ScopeFenceStore(store.layout, project_id=_PROJECT_ID, storage=durable, locks=store.locks)
    ptx = ProjectTx(
        store.layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=store.locks,
        scope_fences=fences,
    )
    dep_graph = DependencyGraphStore(
        store.layout,
        project_id=_PROJECT_ID,
        storage_store=durable,
        locks=store.locks,
        task_store=task_store,
        project_tx=ptx,
    )
    dep_graph.edit_dependencies(
        DependencyEditRequest(task_id=dependent, depends_on_task_ids=(prereq,)),
        actor=_CLI,
        updated_at=_T0,
    )

    with monkeypatch.context() as mp:
        mp.setattr(DependencyGraphStore, "has_live_dependents", lambda *_a, **_kw: False)
        prepared = store.prepare_task_cleanup(
            project.CleanupPrepareRequest(
                task_id=prereq,
                participating_machines=(_MACHINE_A,),
                expected_attempt_ids_by_machine={_MACHINE_A.value: frozenset({prereq_attempt})},
                due_at=_T0,
            ),
            actor=_CLI,
            updated_at=_T0,
        )
    obl = store.reader.read_obligation_item(prepared.obligation_id, ensure_durable=True)
    assert obl is not None

    elig_store = runner.LocalEligibilityStore(tmp_path / "local", project_key=_PROJECT_ID.value)
    eng = runner.ObligationRunner(local_eligibility_store=elig_store)

    # Worker mode (local_cleanup_port=None) emits exact 8-field LocalCleanupIntent with zero local FS access.
    forbidden_local = tmp_path / "worker-machine-root"
    with storage.forbid_root_io_guard((forbidden_local,), reason="ad02_worker_no_local_io"):
        rep1 = eng.advance_step(ctx, _budget(), actor=_AGENT, expected_key=obl.key, local_cleanup_port=None)

    assert rep1.wait_scope is runner.WaitScope.LOCAL_BLOCKER
    assert rep1.idle_clear is False
    assert isinstance(rep1.local_cleanup_intent, runner.LocalCleanupIntent)
    intent = rep1.local_cleanup_intent
    assert tuple(f.name for f in fields(intent)) == tuple(f.name for f in fields(isolation.LocalCleanupIntent))
    assert len(fields(intent)) == 8
    assert intent.obligation_id == prepared.obligation_id
    assert intent.task_id == prereq
    assert intent.cleanup_revision == prepared.final_task_rev
    assert intent.required_local_machine == _MACHINE_A
    assert intent.expected_attempt_ids == (prereq_attempt,)
    assert intent.shared_proof_kind == "task_terminal"
    assert intent.shared_proof_ref.startswith(f"tasks/{prereq.value}/")
    assert type(intent.shared_proof_digest) is kernel.Digest

    # Unverified "none_present" proof kind MUST be rejected.
    with pytest.raises(kernel.ValidationError, match="cleanup_receipt"):
        runner.LocalCleanupAckEvidence.from_wire_fields(
            obligation_id=intent.obligation_id,
            task_id=prereq,
            cleanup_revision=intent.cleanup_revision,
            machine_name=_MACHINE_A,
            proof_kind="none_present",
            receipt_id="rcpt-invalid",
            receipt_digest=_digest("rcpt-invalid"),
            cleaned_acquisition_ids=(),
            verified_attempt_ids=(prereq_attempt,),
            completed_at=_T0_STR,
        )

    # Rebuild DependencyIndex before finalization to exercise runner dep proof.
    _sync_dep_shards(store, durable, tag="ad02-init")

    # Build valid 10-field ack via wire-field factory and verify 1-to-1 CleanupAckRequest mapping.
    ack = runner.LocalCleanupAckEvidence.from_wire_fields(
        obligation_id=intent.obligation_id,
        task_id=prereq,
        cleanup_revision=intent.cleanup_revision,
        machine_name=_MACHINE_A,
        proof_kind="cleanup_receipt",
        receipt_id="rcpt-ad02-ok",
        receipt_digest=_digest("rcpt-ad02-ok"),
        cleaned_acquisition_ids=(),
        verified_attempt_ids=(prereq_attempt,),
        completed_at=_T0_STR,
        expected_attempt_ids=intent.expected_attempt_ids,
    )
    ack_req = ack.to_cleanup_ack_request(expected_attempt_ids=intent.expected_attempt_ids)
    assert type(ack_req) is project.CleanupAckRequest
    assert (ack_req.obligation_id, ack_req.task_id, ack_req.machine_name, ack_req.receipt_id) == (
        prepared.obligation_id,
        prereq,
        _MACHINE_A,
        "rcpt-ad02-ok",
    )

    # Step 2: deliver ack while dependent is live -> ack recorded idempotently, cleanup blocked on live dependent.
    ctx_t5 = runner.RunnerContext(
        project_id=_PROJECT_ID,
        layout=store.layout,
        local_machine_name=_MACHINE_A,
        store=store,
        reader=store.reader,
        now_utc=lambda: _ts(5),
        locks=store.locks.hierarchy,
    )
    obl_cur = store.reader.read_obligation_item(prepared.obligation_id, ensure_durable=True)
    assert obl_cur is not None
    rep_blocked = eng.advance_step(
        ctx_t5,
        _budget(),
        actor=_AGENT,
        expected_key=obl_cur.key,
        local_cleanup_port=None,
        completed_local_acks=(ack,),
    )
    assert rep_blocked.wait_scope is runner.WaitScope.SHARED
    assert rep_blocked.reason == kernel.ReasonRef("projections", "task_has_live_dependents")
    assert store.reader.read_task_tombstone(prereq, ensure_durable=True) is None
    obl_acked = store.reader.read_obligation_item(prepared.obligation_id, ensure_durable=True)
    assert obl_acked is not None
    assert _MACHINE_A.value in obl_acked.payload["acknowledgements"]

    # Re-delivering the exact same ack is idempotent and still blocks until dependent is cleaned.
    rep_idemp = eng.advance_step(
        runner.RunnerContext(
            project_id=_PROJECT_ID,
            layout=store.layout,
            local_machine_name=_MACHINE_A,
            store=store,
            reader=store.reader,
            now_utc=lambda: _ts(10),
            locks=store.locks.hierarchy,
        ),
        _budget(),
        actor=_AGENT,
        expected_key=obl_acked.key,
        local_cleanup_port=None,
        completed_local_acks=(ack,),
    )
    assert rep_idemp.reason == kernel.ReasonRef("projections", "task_has_live_dependents")

    # Finish & clean dependent to tombstone via ObligationRunner -> prereq cleanup now completes cleanly.
    dep_now = store.reader.read_task(dependent, ensure_durable=True)
    assert dep_now is not None and dep_now.rev is not None
    task_store.publish_task_via_tx(
        ptx,
        dependent,
        expected_rev=kernel.ExpectedRevision(dep_now.rev),
        tx_id=kernel.TxId(f"tx-{dependent.value}-done"),
        build_update=lambda cur: (
            TaskAggregate(
                task_id=cur.task_id,  # type: ignore[union-attr]
                name=cur.name,  # type: ignore[union-attr]
                group_name=cur.group_name,  # type: ignore[union-attr]
                phase="succeeded",
                placement=cur.placement,  # type: ignore[union-attr]
                spec_ref=cur.spec_ref,  # type: ignore[union-attr]
                actor=cur.actor,  # type: ignore[union-attr]
                scheduling=cur.scheduling,  # type: ignore[union-attr]
                depends_on_task_ids=cur.depends_on_task_ids,  # type: ignore[union-attr]
                dependency_graph_rev=cur.dependency_graph_rev,  # type: ignore[union-attr]
                tx_decisions=cur.tx_decisions,  # type: ignore[union-attr]
                phase_changed_at=kernel.format_utc_seconds(_ts(15)),
                created_at=cur.created_at,  # type: ignore[union-attr]
                updated_at=kernel.format_utc_seconds(_ts(15)),
            ),
            lambda: None,
            (),
        ),
        actor=_CLI,
        updated_at=kernel.format_utc_seconds(_ts(15)),
    )
    dep_prep = store.prepare_task_cleanup(
        project.CleanupPrepareRequest(task_id=dependent, participating_machines=(_MACHINE_A,), due_at=_ts(15)),
        actor=_CLI,
        updated_at=_ts(15),
    )
    dep_obl = store.reader.read_obligation_item(dep_prep.obligation_id, ensure_durable=True)
    assert dep_obl is not None
    dep_ack = runner.LocalCleanupAckEvidence.from_wire_fields(
        obligation_id=dep_prep.obligation_id,
        task_id=dependent,
        cleanup_revision=dep_prep.final_task_rev,
        machine_name=_MACHINE_A,
        proof_kind="verified_no_local_residue",
        receipt_id="rcpt-dep-clean",
        receipt_digest=_digest("rcpt-dep-clean"),
        cleaned_acquisition_ids=(),
        verified_attempt_ids=(),
        completed_at=kernel.format_utc_seconds(_ts(15)),
    )
    _sync_dep_shards(store, durable, tag="ad02-dep-done")
    ctx_t15 = runner.RunnerContext(
        project_id=_PROJECT_ID,
        layout=store.layout,
        local_machine_name=_MACHINE_A,
        store=store,
        reader=store.reader,
        now_utc=lambda: _ts(15),
        locks=store.locks.hierarchy,
    )
    dep_rep = eng.advance_step(
        ctx_t15,
        _budget(),
        actor=_AGENT,
        expected_key=dep_obl.key,
        local_cleanup_port=None,
        completed_local_acks=(dep_ack,),
    )
    # The bare store leaves the removed edge for bounded dependency shard rebuilding.
    for _ in range(16):
        if dep_rep.progress_scope is runner.ProgressScope.OBLIGATION_COMPLETE:
            break
        assert dep_rep.progress_scope is runner.ProgressScope.SHARED
        assert dep_rep.wait_scope is runner.WaitScope.BUDGET_EXHAUSTED
        assert store.reader.read_task_tombstone(dependent, ensure_durable=True) is not None
        assert store.reader.read_task_tombstone(prereq, ensure_durable=True) is None
        pending = store.reader.read_obligation_item(dep_prep.obligation_id, ensure_durable=True)
        assert pending is not None and pending.progress_rev.value > dep_obl.progress_rev.value
        dep_obl = pending
        dep_rep = eng.advance_step(ctx_t15, _budget(), actor=_AGENT, expected_key=dep_obl.key, local_cleanup_port=None)
    assert dep_rep.progress_scope is runner.ProgressScope.OBLIGATION_COMPLETE
    assert store.reader.read_task_tombstone(dependent, ensure_durable=True) is not None

    # Refresh dependency projection after dependent's cleanup via DependencyIndex.rebuild_shard directly.
    _sync_dep_shards(store, durable, tag="ad02-dep-cleaned")

    obl_ready = store.reader.read_obligation_item(prepared.obligation_id, ensure_durable=True)
    assert obl_ready is not None
    rep_done = eng.advance_step(
        ctx_t15,
        _budget(),
        actor=_AGENT,
        expected_key=obl_ready.key,
        local_cleanup_port=None,
    )
    assert rep_done.progress_scope is runner.ProgressScope.OUTBOX_DRAINED
    assert rep_done.idle_clear is True
    assert rep_done.tail_proof.confirmed_global_empty is True
    assert store.reader.read_task_tombstone(prereq, ensure_durable=True) is not None
    assert not store.layout.task_dir(prereq).exists()


def test_p0_ab01_concurrent_phase2_double_run_and_lock_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec_a = _RecordingLockHierarchy()
    rec_b = _RecordingLockHierarchy()
    root = tmp_path / "shared" / ".qexp"
    layout = project.ProjectLayout(root)
    locks_a = project.ProjectLockManager(layout, hierarchy=rec_a)
    locks_b = project.ProjectLockManager(layout, hierarchy=rec_b)

    store_a, ctx_a, _obl_store, _durable = _make_env(tmp_path, locks=locks_a)
    store_b = project.ProjectStore(root, storage=storage.DurableStore(), locks=locks_b)
    ctx_b = runner.RunnerContext(
        project_id=_PROJECT_ID,
        layout=layout,
        local_machine_name=_MACHINE_A,
        store=store_b,
        reader=store_b.reader,
        now_utc=lambda: _T0,
        locks=None,
    )

    sub1 = _submit_group_tasks(
        store_a,
        4,
        idem_key="p0-ab01-1",
        create_group=True,
        worker_delta={_MACHINE_A.value: {"role": "primary"}},
    )
    started = store_a.begin_group_cancel(_GROUP, terminate_running=False, actor=_CLI, updated_at=_T0)
    sub2 = _submit_group_tasks(store_a, 2, idem_key="p0-ab01-2", updated_at=_ts(1))

    # Synchronize both runners strictly inside Phase 2 so both execute concurrently on the same obligation.
    orig_gc = runner.engine.handle_group_cancel
    barrier = threading.Barrier(2)
    phase2_locks_held: list[tuple[Any, ...]] = []
    held_mu = threading.Lock()

    def _sync_gc(ctx: runner.RunnerContext, *args: Any, **kwargs: Any):
        with held_mu:
            phase2_locks_held.append(ctx.store.locks.hierarchy.held_locks())
        barrier.wait(timeout=5.0)
        return orig_gc(ctx, *args, **kwargs)

    monkeypatch.setattr(runner.engine, "handle_group_cancel", _sync_gc)

    eng = runner.ObligationRunner()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(eng.advance_step, ctx_a, _budget(items_limit=16), actor=_CLI)
        f2 = pool.submit(eng.advance_step, ctx_b, _budget(items_limit=16), actor=_CLI)
        r1, r2 = f1.result(), f2.result()

    assert len(phase2_locks_held) == 2
    assert all(held == () for held in phase2_locks_held)
    _assert_no_lock_inversions(rec_a)
    _assert_no_lock_inversions(rec_b)

    # Exactly one runner wins Phase-3 CAS (emitting next_cursor); the other loses cleanly (0 items, no cursor).
    winners = [r for r in (r1, r2) if r.next_cursor is not None]
    losers = [r for r in (r1, r2) if r.next_cursor is None]
    assert len(winners) == 1
    assert len(losers) == 1
    assert winners[0].progress_scope in {
        runner.ProgressScope.OUTBOX_DRAINED,
        runner.ProgressScope.OBLIGATION_COMPLETE,
    }
    assert losers[0].items_processed == 0
    assert losers[0].wait_scope is runner.WaitScope.NONE
    assert losers[0].reason is not None

    for tid in sub1.task_ids:
        task = store_a.reader.read_task(tid, ensure_durable=True)
        assert task is not None and task.phase == "cancelled"
    for tid in sub2.task_ids:
        task = store_a.reader.read_task(tid, ensure_durable=True)
        assert task is not None and task.phase == "queued"
    final_obl = store_a.reader.read_obligation_item(started.obligation_id, ensure_durable=True)
    assert final_obl is not None and final_obl.state == "COMPLETED"
    assert eng.probe_outbox_tail(ctx_a).confirmed_global_empty is True


def test_p0_ab01_closed_gc_schema_ex_race_protection_and_cow_reclaim(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = _RecordingLockHierarchy()
    rec_b = _RecordingLockHierarchy()
    root = tmp_path / "shared" / ".qexp"
    layout = project.ProjectLayout(root)
    locks = project.ProjectLockManager(layout, hierarchy=rec)
    store, ctx, obl_store, durable = _make_env(tmp_path, locks=locks)

    blobs = project.ProjectBlobStore(store.layout, storage=durable, locks=locks)
    sub_stamp_before = storage.directory_stamp(store.layout.submissions_dir)

    # Create a real PREPARED submission whose oversized spec spills into an ACTUAL referenced blob.
    spilled_extra = {"payload": "z" * (project.TASK_SPEC_INLINE_MAX_BYTES + 512)}
    shared_items = _make_items(1, group_placement=False, name_prefix="keep", extra_spec=spilled_extra)
    prepared_sub = store.prepare_submission(
        project.SubmissionRequest(items=shared_items, idempotency_key="p0-ab01-prep"),
        actor=_CLI,
        updated_at=_T0,
    )
    assert prepared_sub.manifest.state == "PREPARED"
    page0 = store.reader.read_submission_page(prepared_sub.operation_id, 0, ensure_durable=True)
    prep_blob_ref = page0.items[0].spec_ref.blob_ref
    assert prep_blob_ref is not None
    prep_digest = project.parse_blob_ref(prep_blob_ref)
    prep_stat = blobs.stat_blob(prep_digest)
    assert prep_stat is not None
    assert store.layout.blob_file(prep_digest).exists()

    # Create a truly unreferenced blob to reclaim after validating protection on the real PREPARED blob.
    unref_blob = blobs.put_json({"kind": "truly-unref"})
    unref_stat = blobs.stat_blob(kernel.Digest(unref_blob.sha256))
    assert unref_stat is not None

    # Prepare live vs expired retired vs young retired CoW pages + symlink guard.
    tid = _task_id(501)
    _put_task(store, durable, tid, phase="succeeded")
    obs_idx = obs.ObservationIndex(
        store.layout, project_id=_PROJECT_ID, storage=durable, locks=locks, project_store=store
    )
    obs_scope = observation_shard_scope_key(tid)
    obs_idx.rebuild_shard(obs_scope.value.removeprefix("obs:"), actor=_CLI, updated_at=_T0)
    leaf_dir = cov.default_leaf_base_dir(store.layout, obs_scope)
    fence_now = store.reader.read_scope_fence(obs_scope, ensure_durable=True)
    assert fence_now is not None and fence_now.view_root is not None
    live_manifest_path = leaf_dir / fence_now.view_root
    cow = cov.CowPageStore(leaf_dir, project_id=_PROJECT_ID, domain="observation", scope_key=obs_scope, storage=durable)
    live_manifest = cow.read_manifest(fence_now.view_root, expected_digest=fence_now.view_root_digest)
    live_page_path = leaf_dir / cow.iter_manifest_page_refs(live_manifest)[0].page_path

    old_inc = "2" * 32
    old_page = cow.write_page(
        incarnation=old_inc,
        page_rev=1,
        page_index=0,
        entries=({"k": "expired"},),
        min_key=("a",),
        max_key=("a",),
        rel_path="pages/expired-old.json",
    )
    old_m_rel, _ = cow.write_manifest(incarnation=old_inc, rev=1, page_refs=(old_page,))
    old_page_path = leaf_dir / old_page.page_path
    old_m_path = leaf_dir / old_m_rel
    young_page = cow.write_page(
        incarnation=old_inc,
        page_rev=2,
        page_index=1,
        entries=({"k": "young"},),
        min_key=("b",),
        max_key=("b",),
        rel_path="pages/young-old.json",
    )
    young_page_path = leaf_dir / young_page.page_path
    old_mtime = _T0.timestamp() - 300.0
    young_mtime = _T0.timestamp() - 5.0
    for p in (old_page_path, old_m_path, live_manifest_path, live_page_path):
        os.utime(p, (old_mtime, old_mtime))
    os.utime(young_page_path, (young_mtime, young_mtime))
    symlink_target = tmp_path / "outside-keep.txt"
    symlink_target.write_text("do-not-unlink", encoding="utf-8")
    symlink_path = leaf_dir / "pages" / "escape-link.json"
    os.symlink(symlink_target, symlink_path)

    eng = runner.ObligationRunner()

    # 1) Stale submissions_dir_stamp MUST refuse deleting the REAL PREPARED blob under SCHEMA(10, EX).
    rec.acquisitions.clear()
    enq_stale = obl_store.enqueue_obligation(
        obligation_id=kernel.OperationId("obl-gc-stale-stamp"),
        obligation_kind="closed_gc",
        target_id="gc-stale",
        tx_id=kernel.TxId("tx-enq-gc-stale"),
        actor=_CLI,
        payload={
            "audit_proof": {
                "audit_id": "audit-stale",
                "captured_at": _T0_STR,
                "submissions_dir_stamp": {
                    "dev": sub_stamp_before.dev,
                    "ino": sub_stamp_before.ino,
                    "ctime_ns": sub_stamp_before.ctime_ns,
                },
                "unreferenced_digests": [prep_digest.value],
            },
            "unreferenced_blobs": [
                {
                    "blob_ref": prep_blob_ref,
                    "expected_stat": [prep_stat.st_dev, prep_stat.st_ino, prep_stat.st_ctime_ns],
                }
            ],
        },
        due_at=_T0_STR,
        created_at=_T0_STR,
        dedup_active_target=False,
    )
    assert enq_stale.record is not None
    rep_stale = eng.advance_step(ctx, _budget(), actor=_CLI, expected_key=enq_stale.record.key)
    assert rep_stale.progress_scope is runner.ProgressScope.OUTBOX_DRAINED
    assert ("shared", 10, "exclusive") in rec.acquisitions
    assert store.layout.blob_file(prep_digest).exists()

    # 2) Concurrent prepare_submission reusing the EXACT SAME spec blob raced against closed_gc.
    pre_race_stamp = storage.directory_stamp(store.layout.submissions_dir)
    pre_race_stat = blobs.stat_blob(prep_digest)
    assert pre_race_stat is not None
    sh_acquired = threading.Event()
    gc_started = threading.Event()

    class _ReuseLockHierarchy(storage.LockHierarchy):
        @contextmanager
        def shared(self, key: storage.LockKey, *, blocking: bool = True, create: bool = False):  # type: ignore[override]
            with super().shared(key, blocking=blocking, create=create) as acq:
                if key.domain == "shared" and key.rank == 10 and not sh_acquired.is_set():
                    sh_acquired.set()
                    gc_started.wait(timeout=2.0)
                    time.sleep(0.05)
                yield acq

    store_reuse = project.ProjectStore(
        root,
        storage=storage.DurableStore(),
        locks=project.ProjectLockManager(layout, hierarchy=_ReuseLockHierarchy()),
    )
    enq_race = obl_store.enqueue_obligation(
        obligation_id=kernel.OperationId("obl-gc-reuse-race"),
        obligation_kind="closed_gc",
        target_id="gc-reuse-race",
        tx_id=kernel.TxId("tx-enq-gc-reuse-race"),
        actor=_CLI,
        payload={
            "audit_proof": {
                "audit_id": "audit-pre-race",
                "captured_at": _T0_STR,
                "submissions_dir_stamp": {
                    "dev": pre_race_stamp.dev,
                    "ino": pre_race_stamp.ino,
                    "ctime_ns": pre_race_stamp.ctime_ns,
                },
                "unreferenced_digests": [prep_digest.value],
            },
            "unreferenced_blobs": [
                {
                    "blob_ref": prep_blob_ref,
                    "expected_stat": [pre_race_stat.st_dev, pre_race_stat.st_ino, pre_race_stat.st_ctime_ns],
                }
            ],
        },
        due_at=_T0_STR,
        created_at=_T0_STR,
        dedup_active_target=False,
    )
    assert enq_race.record is not None
    rec.acquisitions.clear()
    time.sleep(0.01)

    def _run_reuse_prepare() -> project.PreparedSubmission:
        return store_reuse.prepare_submission(
            project.SubmissionRequest(items=shared_items, idempotency_key="p0-ab01-prep-reuse"),
            actor=_CLI,
            updated_at=_ts(1),
        )

    def _run_racing_gc() -> runner.ObligationStepReport:
        assert sh_acquired.wait(timeout=2.0)
        gc_started.set()
        return eng.advance_step(ctx, _budget(), actor=_CLI, expected_key=enq_race.record.key)  # type: ignore[union-attr]

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f_prep = pool.submit(_run_reuse_prepare)
        f_gc = pool.submit(_run_racing_gc)
        reused_sub, rep_race = f_prep.result(), f_gc.result()

    reused_page0 = store.reader.read_submission_page(reused_sub.operation_id, 0, ensure_durable=True)
    assert reused_page0.items[0].spec_ref.blob_ref == prep_blob_ref
    assert rep_race.progress_scope is runner.ProgressScope.OUTBOX_DRAINED
    assert ("shared", 10, "exclusive") in rec.acquisitions
    assert store.layout.blob_file(prep_digest).exists()

    # 3) Direct EEXIST stat/ctime_ns mismatch also refuses deletion under fresh submissions_dir_stamp.
    fresh_stamp = storage.directory_stamp(store.layout.submissions_dir)
    fresh_proof = project.ClosedAuditProof(
        audit_id="audit-fresh",
        captured_at=_T0_STR,
        submissions_dir_stamp=fresh_stamp,
        unreferenced_digests=frozenset({prep_digest, kernel.Digest(unref_blob.sha256)}),
    )
    assert (
        store.gc_unreferenced_blob(
            prep_blob_ref,
            audit_proof=fresh_proof,
            expected_stat=(pre_race_stat.st_dev, pre_race_stat.st_ino, pre_race_stat.st_ctime_ns),
            expected_submissions_dir_stamp=fresh_stamp,
            actor=_CLI,
        )
        is False
    )
    assert store.layout.blob_file(prep_digest).exists()

    # 4) Concurrent Phase-2 double-run of closed_gc reclaims unreferenced blob + expired CoW pages idempotently.
    store_b = project.ProjectStore(
        root,
        storage=storage.DurableStore(),
        locks=project.ProjectLockManager(layout, hierarchy=rec_b),
    )
    ctx_b = runner.RunnerContext(
        project_id=_PROJECT_ID,
        layout=layout,
        local_machine_name=_MACHINE_A,
        store=store_b,
        reader=store_b.reader,
        now_utc=lambda: _T0,
        locks=None,
    )
    enq_gc = obl_store.enqueue_obligation(
        obligation_id=kernel.OperationId("obl-gc-reclaim"),
        obligation_kind="closed_gc",
        target_id="gc-reclaim",
        tx_id=kernel.TxId("tx-enq-gc-reclaim"),
        actor=_CLI,
        payload={
            "audit_proof": {
                "audit_id": "audit-fresh",
                "captured_at": _T0_STR,
                "submissions_dir_stamp": {
                    "dev": fresh_stamp.dev,
                    "ino": fresh_stamp.ino,
                    "ctime_ns": fresh_stamp.ctime_ns,
                },
                "unreferenced_digests": [unref_blob.sha256],
            },
            "unreferenced_blobs": [
                {
                    "blob_ref": project.format_blob_ref(unref_blob.sha256),
                    "expected_stat": [unref_stat.st_dev, unref_stat.st_ino, unref_stat.st_ctime_ns],
                }
            ],
            "cow_gc_scopes": [obs_scope.value],
            "grace_seconds": 60.0,
            "retain_manifests": 2,
        },
        due_at=_T0_STR,
        created_at=_T0_STR,
        dedup_active_target=False,
    )
    assert enq_gc.record is not None
    orig_gc = runner.engine.handle_closed_gc
    gc_barrier = threading.Barrier(2)
    gc_selected: list[kernel.OperationId] = []
    gc_held: list[tuple[Any, ...]] = []
    gc_mu = threading.Lock()

    def _sync_closed_gc(cur_ctx: runner.RunnerContext, obligation: project.ObligationRecord, *args: Any, **kwargs: Any):
        with gc_mu:
            gc_selected.append(obligation.obligation_id)
            gc_held.append(cur_ctx.store.locks.hierarchy.held_locks())
        gc_barrier.wait(timeout=5.0)
        return orig_gc(cur_ctx, obligation, *args, **kwargs)

    monkeypatch.setattr(runner.engine, "handle_closed_gc", _sync_closed_gc)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(eng.advance_step, ctx, _budget(), actor=_CLI, expected_key=enq_gc.record.key)
        f2 = pool.submit(eng.advance_step, ctx_b, _budget(), actor=_CLI, expected_key=enq_gc.record.key)
        r1, r2 = f1.result(), f2.result()

    assert gc_selected == [enq_gc.record.obligation_id, enq_gc.record.obligation_id]
    assert all(held == () for held in gc_held)
    winners = [r for r in (r1, r2) if r.next_cursor is not None]
    losers = [r for r in (r1, r2) if r.next_cursor is None]
    assert len(winners) == 1 and len(losers) == 1
    assert winners[0].progress_scope is runner.ProgressScope.OUTBOX_DRAINED
    assert losers[0].items_processed == 0
    assert losers[0].wait_scope is runner.WaitScope.NONE
    assert losers[0].reason is not None

    assert not store.layout.blob_file(kernel.Digest(unref_blob.sha256)).exists()
    assert store.layout.blob_file(prep_digest).exists()
    assert not old_page_path.exists()
    assert not old_m_path.exists()
    assert live_manifest_path.exists()
    assert live_page_path.exists()
    assert young_page_path.exists()
    assert symlink_path.is_symlink()
    assert symlink_target.exists()
    _assert_no_lock_inversions(rec)
    _assert_no_lock_inversions(rec_b)


def test_p0_local_eligibility_merge_seq_cas_fifo_and_zero_nesting(tmp_path: Path) -> None:
    locks = storage.LockHierarchy()
    elig_store = runner.LocalEligibilityStore(tmp_path / "rt", project_key=_PROJECT_ID.value, locks=locks)

    # Stale worker with older merge_seq cannot resurrect cleared local_blocker or peer_local.
    w1 = elig_store.merge_step_result(
        obligation_id="obl-1",
        wait_scope=runner.WaitScope.LOCAL_BLOCKER,
        now_utc=_T0,
        expected_merge_seq=0,
    )
    assert w1.applied is True and w1.merge_seq == 1
    w2 = elig_store.merge_step_result(
        obligation_id="obl-1",
        wait_scope=runner.WaitScope.NONE,
        now_utc=_ts(1),
        expected_merge_seq=1,
        clear_entry=True,
    )
    assert w2.applied is True and w2.merge_seq == 2
    assert "obl-1" not in w2.snapshot.entries

    stale_lb = elig_store.merge_step_result(
        obligation_id="obl-1",
        wait_scope=runner.WaitScope.LOCAL_BLOCKER,
        now_utc=_ts(2),
        expected_merge_seq=0,
    )
    stale_pl = elig_store.merge_step_result(
        obligation_id="obl-1",
        wait_scope=runner.WaitScope.PEER_LOCAL,
        now_utc=_ts(2),
        expected_merge_seq=1,
    )
    assert stale_lb.applied is False and stale_lb.conflict is True and stale_lb.merge_seq == 2
    assert stale_pl.applied is False and stale_pl.conflict is True and stale_pl.merge_seq == 2
    assert "obl-1" not in elig_store.read_local_eligibility_view().entries

    # Concurrent competing workers using the same expected_merge_seq: exactly one wins.
    barrier = threading.Barrier(2)

    def _compete(idx: int) -> runner.EligibilityMergeResult:
        worker_store = runner.LocalEligibilityStore(
            tmp_path / "rt", project_key=_PROJECT_ID.value, locks=storage.LockHierarchy()
        )
        barrier.wait(timeout=5.0)
        return worker_store.merge_step_result(
            obligation_id=f"obl-race-{idx}",
            wait_scope=runner.WaitScope.PEER_LOCAL,
            now_utc=_ts(3),
            expected_merge_seq=2,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_compete, 1)
        f2 = pool.submit(_compete, 2)
        c1, c2 = f1.result(), f2.result()
    assert sorted((c1.applied, c2.applied)) == [False, True]
    assert sorted((c1.conflict, c2.conflict)) == [False, True]
    assert elig_store.read_local_eligibility_view().merge_seq == 3

    # FIFO fair rotation across 5 obligations.
    seq = 3
    order_ids = ("fifo-0", "fifo-1", "fifo-2", "fifo-3", "fifo-4")
    for oid in order_ids:
        out = elig_store.merge_step_result(
            obligation_id=oid, wait_scope=runner.WaitScope.NONE, now_utc=_ts(4), expected_merge_seq=seq
        )
        seq = out.merge_seq
    tail_order = elig_store.read_local_eligibility_view().local_order[-5:]
    assert tail_order == order_ids
    rot = elig_store.merge_step_result(
        obligation_id="fifo-0", wait_scope=runner.WaitScope.NONE, now_utc=_ts(5), expected_merge_seq=seq
    )
    assert rot.snapshot.local_order[-5:] == ("fifo-1", "fifo-2", "fifo-3", "fifo-4", "fifo-0")

    # Zero cross-authority or local lock nesting allowed under LockHierarchy.
    for domain, rank in (("shared", 10), ("shared", 70), ("shared", 80), ("local", 20), ("local", 90)):
        key = storage.LockKey(domain=domain, rank=rank, path=tmp_path / f"{domain}-{rank}.lock")
        with locks.exclusive(key, create=True):
            with pytest.raises(storage.LockOrderViolationError):
                elig_store.read_local_eligibility_view()
            with pytest.raises(storage.LockOrderViolationError):
                elig_store.merge_step_result(
                    obligation_id="obl-nest",
                    wait_scope=runner.WaitScope.LOCAL_BLOCKER,
                    now_utc=_ts(6),
                    expected_merge_seq=rot.merge_seq,
                )
    locks.assert_stack_empty()


def test_p0_idle_job_probe_gather_infeasible_isolation_g13(tmp_path: Path) -> None:
    store, _ctx, obl_store, durable, ready_idx, obs_idx, queue_engine = _make_queue_harness(tmp_path)
    g_scope = kernel.ScopeKey(f"ready:group.{_GROUP.value}")

    # Queue only a 4-GPU Gather-bound task on a 2-GPU machine (permanently infeasible, G-13).
    g_id = kernel.GatherId("gth-p0-infeas")
    t_gather = _put_task(
        store,
        durable,
        _task_id(701),
        group=_GROUP,
        phase="queued",
        rank=1,
        lane=kernel.Lane.GPU,
        gpus=4,
        gather=kernel.GatherBinding(g_id, _MACHINE_A, kernel.Generation(1)),
    )
    _publish_obs_rows(store, obs_idx, [t_gather], "g13-1")
    ready_idx.rebuild_owner(g_scope, actor=_CLI, updated_at=_T0)
    _clean_scope(store, g_scope, "g13-grp-1")
    _clean_scope(store, kernel.ScopeKey("ready:catalog"), "g13-cat-1")
    _clean_scope(store, observation_shard_scope_key(t_gather.task_id), "g13-obs-1")
    _put_gather_slot(
        store,
        durable,
        project.GatherSlotSnapshot(
            machine_name=_MACHINE_A,
            phase="ACTIVE",
            generation=1,
            op_id=kernel.OperationId("gthop-p0-1"),
            gather_id=g_id,
            active_target=project.GatherTargetRef(t_gather.task_id, _GROUP, g_id, kernel.Generation(1)),
            requested_gpus=4,
            updated_at=_T0_STR,
        ),
    )

    # Background maintenance retry obligation must NOT pollute idle_job_probe.
    obl_store.enqueue_obligation(
        obligation_id=kernel.OperationId("obl-g13-maint"),
        obligation_kind="closed_gc",
        target_id="gc-g13",
        tx_id=kernel.TxId("tx-enq-g13-maint"),
        actor=_CLI,
        phase="unreferenced_blobs",
        state="WAITING",
        due_at=kernel.format_utc_seconds(_ts(30)),
        created_at=_T0_STR,
        idle_blocking=True,
        wait_scope=runner.WaitScope.RETRY_BACKOFF,
        dedup_active_target=False,
    )

    mv_two = _mv(visible=(0, 1), cpus=8)
    idle_res = queue_engine.probe_quiescence(mv_two, mode="idle_job_probe")
    assert idle_res.quiescent is True
    assert idle_res.gather_infeasible is True
    assert idle_res.has_runnable_candidate is False

    normal_res = queue_engine.probe_quiescence(mv_two, mode="normal")
    assert normal_res.gather_infeasible is True
    assert normal_res.has_runnable_candidate is False

    # Adding a real runnable candidate immediately flips idle_job_probe to active training demand.
    t_cpu = _put_task(
        store,
        durable,
        _task_id(702),
        group=_GROUP,
        phase="queued",
        rank=2,
        lane=kernel.Lane.CPU,
        gpus=0,
        cpus=2,
    )
    _publish_obs_rows(store, obs_idx, [t_cpu], "g13-2")
    ready_idx.rebuild_owner(g_scope, actor=_CLI, updated_at=_T0)
    _clean_scope(store, g_scope, "g13-grp-2")
    _clean_scope(store, kernel.ScopeKey("ready:catalog"), "g13-cat-2")
    _clean_scope(store, observation_shard_scope_key(t_cpu.task_id), "g13-obs-2")

    active_res = queue_engine.probe_quiescence(mv_two, mode="idle_job_probe")
    assert active_res.quiescent is False
    assert active_res.has_runnable_candidate is True
    assert active_res.state == "active"
