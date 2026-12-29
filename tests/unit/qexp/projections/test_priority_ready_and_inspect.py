"""End-to-end unit tests for Wave 2B priority ready-index, selector, inspect, and readiness explanation."""

from __future__ import annotations

import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.project.task_cell import (
    TaskActor,
    TaskAggregate,
    TaskCellStore,
    TaskSchedulingState,
    TaskSpecRef,
)
from qqtools.plugins.qexp.project.tx import ProjectTx
from qqtools.plugins.qexp.projections.coverage import (
    CoverageState,
    CoverageVerifier,
    MonotonicDelta,
    ProjectionUnavailableError,
)
from qqtools.plugins.qexp.projections.observation import ObservationIndex, ObservationQueryStore, ObservationRow
from qqtools.plugins.qexp.projections.ready import (
    PersistedBucketAddress,
    QueueEngine,
    QueueInspectBudget,
    QueueInspectQuery,
    ReadyIndex,
    build_queue_snapshot,
    ready_owner_dir,
)
from qqtools.plugins.qexp.projections.ready import layout as _layout
from qqtools.plugins.qexp.projections.ready import selector as _selector
from qqtools.plugins.qexp.projections.sink import _ready_upsert

_UTC = datetime(2026, 12, 29, 5, 0, 0, tzinfo=timezone.utc)
_UTC_STR = "2026-12-29T05:00:00Z"
_PID = kernel.ProjectId("proj-priority-2b")
_M1 = kernel.MachineName("gpu-01")
_M2 = kernel.MachineName("gpu-02")


def _actor(
    name: str = "gpu-01", principal: kernel.PrincipalKind = kernel.PrincipalKind.LIVE_AGENT
) -> kernel.VerifiedActor:
    caps = kernel.effective_capabilities(principal)
    needs_claim = kernel.PrincipalCapabilities.CLAIM_AND_RENEW in caps
    return kernel.VerifiedActor(
        principal=principal,
        machine_name=kernel.MachineName(name),
        capabilities=caps,
        runtime_id=kernel.RuntimeId("b" * 64) if needs_claim else None,
        executor_epoch=kernel.Epoch(1) if needs_claim else None,
        registration_generation=kernel.Incarnation("reg-gen-1") if needs_claim else None,
    )


def _tid(seed: int) -> kernel.TaskId:
    return kernel.TaskId.from_entropy(seed.to_bytes(8, "big"))


def _dig(label: str) -> kernel.Digest:
    return kernel.Digest(storage.canonical_json_digest({"label": label}))


def _sel_ctx(
    machine: kernel.MachineName = _M1,
    *,
    lane: kernel.Lane = kernel.Lane.GPU,
    free_capacity: int = 4,
    admission_role: kernel.AdmissionRole = kernel.AdmissionRole.BORROW,
) -> kernel.SelectionContext:
    return kernel.SelectionContext(
        machine_name=machine,
        lane=lane,
        admission_role=admission_role,
        binding_generation=None,
        free_capacity=free_capacity,
    )


def _mv(machine: kernel.MachineName = _M1, *, free_gpus: int = 4, free_cpus: int = 8) -> kernel.MachineView:
    return kernel.MachineView(
        machine_name=machine,
        visible_gpus=(0, 1, 2, 3),
        unreserved_gpu_capacity=free_gpus,
        unreserved_cpu_capacity=free_cpus,
        capacity_known=True,
        group_usage_known=True,
    )


class _Harness:
    def __init__(self, tmp_path: Path) -> None:
        self.store = storage.DurableStore()
        self.root = tmp_path / "shared" / ".qexp"
        self.proj = project.ProjectStore(self.root, storage=self.store)
        self.proj.initialize_project(actor=_actor(), project_id=_PID, updated_at=_UTC)
        self.layout = self.proj.layout
        self.locks = self.proj.locks
        self.fences = project.ScopeFenceStore(self.layout, project_id=_PID, storage=self.store, locks=self.locks)
        self.tasks = TaskCellStore(self.layout, storage=self.store, locks=self.locks)
        self.groups = project.GroupCellStore(self.layout, storage=self.store, locks=self.locks)
        self.ptx = ProjectTx(
            self.layout, project_id=_PID, storage=self.store, locks=self.locks, scope_fences=self.fences
        )
        self.ready = ReadyIndex(
            self.layout, project_id=_PID, storage=self.store, locks=self.locks, project_store=self.proj
        )
        self.obs_idx = ObservationIndex(
            self.layout, project_id=_PID, storage=self.store, locks=self.locks, project_store=self.proj
        )
        self.obs_qs = ObservationQueryStore(self.obs_idx, reader=self.proj.reader, storage=self.store, locks=self.locks)
        self.verifier = CoverageVerifier(
            self.layout, project_id=_PID, reader=self.proj.reader, storage=self.store, locks=self.locks.hierarchy
        )
        self.engine = QueueEngine(
            self.ready,
            obs_query_store=self.obs_qs,
            verifier=self.verifier,
            reader=self.proj.reader,
            storage=self.store,
            locks=self.locks,
        )
        self.catalog_owners: set[str] = set()
        self.init_scope(kernel.ScopeKey("ready:catalog"), "cat-init")
        for idx in range(project.OBSERVATION_SHARD_COUNT):
            self.init_scope(kernel.ScopeKey(f"obs:{idx:02x}"), f"obs-init-{idx:02x}")

    def init_scope(self, scope: kernel.ScopeKey, tx: str) -> None:
        with self.locks.shared(self.locks.schema_key()):
            with self.locks.exclusive(self.locks.scope_key(scope)):
                cur = self.proj.reader.read_scope_fence(scope, ensure_durable=True)
                exp = kernel.ExpectedRevision(kernel.Revision(0) if cur is None else cur.rev)
                next_rev = 1 if cur is None else cur.rev.value + 1
                inc = cur.scope_incarnation if cur is not None else kernel.Incarnation(f"inc-{tx}")
                self.proj.commit_scope_rebuild(
                    project.CommitScopeRebuildRequest(
                        scope_key=scope,
                        expected_rev=exp,
                        tx_id=kernel.TxId(tx),
                        covered_rev=next_rev,
                        scope_incarnation=inc,
                        updated_at=_UTC,
                        view_root=None if cur is None else cur.view_root,
                        view_root_digest=None if cur is None else cur.view_root_digest,
                    ),
                    actor=_actor(),
                )

    def put_group(
        self,
        name: str,
        *,
        priority: kernel.GroupPriority = kernel.GroupPriority.NORMAL,
        role: str = "primary",
        machines: tuple[kernel.MachineName, ...] = (_M1,),
        rev: int = 1,
        dispatch_epoch: int = 1,
    ) -> kernel.GroupName:
        gname = kernel.GroupName(name)
        workers = {
            m.value: project.GroupWorkerEntry(
                state="active",
                scheduling_role=role,  # type: ignore[arg-type]
                gpu_limit_gpus=None,
                state_epoch=1,
            )
            for m in machines
        }
        with self.locks.shared(self.locks.schema_key()):
            with self.locks.exclusive(self.locks.group_key(gname)):
                cell = self.groups.cell(gname)
                cur = cell.read_latest(ensure_durable=True)
                exp_rev = 0 if isinstance(cur, storage.CellReadEmpty) else cur.snapshot.rev
                target_rev = exp_rev + 1
                payload = self.groups.prepare_group_write(
                    group_name=gname,
                    tx_id=kernel.TxId(f"grp-{gname.value}-{target_rev}"),
                    dispatch_state="active",
                    worker_set=workers,
                    priority=priority,
                    dispatch_epoch=dispatch_epoch,
                    next_seq=2,
                    updated_at=_UTC,
                    actor=_actor(principal=kernel.PrincipalKind.CLI),
                )
                cell.cas_publish(
                    exp_rev,
                    payload,
                    tx_id=f"grp-{gname.value}-{target_rev}",
                    commit_nonce=secrets.token_hex(16),
                    causal_chain_verifier=lambda hr, _t, n: cell.verify_hash_chain_membership(hr, target_rev, n),
                )
        scope = kernel.ScopeKey(f"ready:group.{gname.value}")
        if self.proj.reader.read_scope_fence(scope, ensure_durable=True) is None:
            self.init_scope(scope, f"init-{gname.value}")
        else:
            self.init_scope(scope, f"grp-fence-{gname.value}-{target_rev}")
        return gname

    def register_machine(self, machine: kernel.MachineName) -> None:
        self.proj.register_machine(
            project.RegisterMachineRequest(
                machine_name=machine,
                runtime_id=kernel.RuntimeId("c" * 64 if machine == _M1 else "d" * 64),
                shared_root=self.root,
                host_id=kernel.HostId("h" * 32),
                registration_generation=kernel.Incarnation(f"reg-{machine.value}"),
                lease_ttl_seconds=3600,
                now_utc=_UTC,
            ),
            actor=_actor(machine.value),
        )

    def register_owner(self, owner_scope: kernel.ScopeKey, tx: str) -> None:
        key = owner_scope.value.removeprefix("ready:")
        if key in self.catalog_owners:
            return
        self.catalog_owners.add(key)
        self.init_scope(owner_scope, f"init-{tx}")

    def put_task(
        self,
        seed: int,
        *,
        group: kernel.GroupName | None = None,
        queue_rank: int = 0,
        expedited: bool = False,
        lane: kernel.Lane = kernel.Lane.GPU,
        gpus: int = 1,
        cpus: int = 1,
        machines: tuple[kernel.MachineName, ...] = (_M1,),
        rev: int = 1,
        ready_generation: int = 1,
        index_expedited: bool | None = None,
        update_index: bool = True,
    ) -> TaskAggregate:
        tid = _tid(seed)
        placement = (
            kernel.TaskPlacement(mode=kernel.PlacementMode.GROUP)
            if group is not None
            else kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=tuple(sorted(machines)))
        )
        agg = TaskAggregate(
            task_id=tid,
            name=f"task-{seed}",
            group_name=group,
            phase="queued",
            placement=placement,
            spec_ref=TaskSpecRef(
                lane=lane,
                requested_gpus=gpus if lane is kernel.Lane.GPU else 0,
                requested_cpus=cpus if lane is kernel.Lane.CPU else None,
                working_directory="/tmp/work",
                spec_digest=_dig(f"sp-{seed}"),
                inline_spec={"cmd": ["echo", str(seed)]},
            ),
            actor=TaskActor(principal=kernel.PrincipalKind.CLI, machine_name=_M1),
            scheduling=TaskSchedulingState(
                ready_generation=ready_generation,
                queue_rank=queue_rank,
                paused=False,
                expedited=expedited,
            ),
            phase_changed_at=_UTC_STR,
            created_at=_UTC_STR,
            updated_at=_UTC_STR,
        )
        cur = self.proj.reader.read_task(tid, ensure_durable=True)
        cur_rev = kernel.Revision(0) if cur is None or cur.rev is None else cur.rev
        exp = kernel.ExpectedRevision(cur_rev)
        tx_id = kernel.TxId(f"put-{tid.value}-{cur_rev.value + 1}")
        res = self.tasks.publish_task_via_tx(
            self.ptx,
            tid,
            expected_rev=exp,
            tx_id=tx_id,
            build_update=lambda _c: (agg, lambda: None, ()),
            actor=_actor(principal=kernel.PrincipalKind.CLI),
            updated_at=_UTC_STR,
        )
        assert res.task is not None
        published = res.task
        actual_rev = published.rev.value if published.rev is not None else rev
        if update_index:
            owner_scope = project.ready_owner_scope_key(published.placement, group_name=published.group_name)
            self.register_owner(owner_scope, f"own-{owner_scope.value.replace(':', '-')}")
            delta_tx = kernel.TxId(f"tx-idx-{seed}-r{actual_rev}")
            touch = project.ScopeTouch(
                owner_scope,
                "task",
                published.task_id.value,
                actual_rev,
                "upsert",
                kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
            )
            self.proj.bump_scope_fences(project.BumpScopeFencesRequest((touch,), delta_tx, _UTC), actor=_actor())
            delta = _ready_upsert(published, delta_tx, actual_rev)
            if index_expedited is not None:
                payload = dict(delta.payload)
                payload["expedited"] = index_expedited
                delta = MonotonicDelta(
                    tx_id=delta.tx_id,
                    entity_id=delta.entity_id,
                    source_rev=delta.monotonic_key,
                    op=delta.op,
                    payload=payload,
                )
            res_idx = self.ready.apply_ready_deltas(owner_scope, delta_tx, (delta,), actor=_actor())
            assert res_idx == "published", f"apply_ready_deltas returned {res_idx!r}"
            obs_scope = project.observation_shard_scope_key(published.task_id)
            obs_tx = kernel.TxId(f"obs-pub-{published.task_id.value}-r{actual_rev}")
            obs_touch = project.ScopeTouch(
                obs_scope,
                "task",
                published.task_id.value,
                actual_rev,
                "upsert",
                kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
            )
            self.proj.bump_scope_fences(project.BumpScopeFencesRequest((obs_touch,), obs_tx, _UTC), actor=_actor())
            row = ObservationRow(
                task_id=published.task_id.value,
                source_task_rev=actual_rev,
                tombstone_bit=0,
                submission_op_id=None,
                name=published.name,
                group_name=None if published.group_name is None else published.group_name.value,
                phase=published.phase,
                paused=published.scheduling.paused,
                phase_changed_at=published.phase_changed_at,
                lane=published.spec_ref.lane.value,
                requested_gpus=published.spec_ref.requested_gpus,
                requested_cpus=published.spec_ref.requested_cpus,
                queue_rank=published.scheduling.queue_rank,
                claim_machine=None,
                current_attempt_id=None,
                created_at=published.created_at,
            )
            obs_delta = MonotonicDelta(obs_tx, published.task_id.value, (actual_rev, 0), "upsert", 0, row.to_dict())
            assert self.obs_idx.apply_task_deltas(obs_scope, obs_tx, (obs_delta,), actor=_actor()) == "published"
        return published


def test_persisted_bucket_address_sparse_expedited_round_trip() -> None:
    regular = PersistedBucketAddress("group.g1", "any", "gpu", 1)
    assert regular.expedited is False
    assert regular.bucket_name == "any.gpu.w1"
    assert regular.to_dict() == {"owner_key": "group.g1", "eligibility_key": "any", "lane": "gpu", "width": 1}
    assert PersistedBucketAddress.from_dict(regular.to_dict()) == regular

    exp = PersistedBucketAddress("group.g1", "any", "gpu", 1, expedited=True)
    assert exp.expedited is True
    assert exp.bucket_name == "any.gpu.w1.expedited"
    assert exp.to_dict() == {
        "owner_key": "group.g1",
        "eligibility_key": "any",
        "lane": "gpu",
        "width": 1,
        "expedited": True,
    }
    assert PersistedBucketAddress.from_dict(exp.to_dict()) == exp

    for bad in (1, "true", None, []):
        raw: dict[str, Any] = {
            "owner_key": "group.g1",
            "eligibility_key": "any",
            "lane": "gpu",
            "width": 1,
            "expedited": bad,
        }
        with pytest.raises(ProjectionUnavailableError):
            PersistedBucketAddress.from_dict(raw)

    with pytest.raises(ProjectionUnavailableError):
        PersistedBucketAddress.from_dict({**regular.to_dict(), "unknown": True})

    assert _layout.bucket_priority_band(kernel.GroupPriority.LOW, expedited=True) == 0
    assert _layout.stream_priority_prefix(1, kernel.GroupPriority.HIGH, expedited=False) == (1, 1)


def test_ready_index_upsert_migration_and_rebuild(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    g = h.put_group("mig", priority=kernel.GroupPriority.NORMAL)
    scope = kernel.ScopeKey(f"ready:group.{g.value}")

    h.put_task(1, group=g, queue_rank=10, expedited=False, rev=1)
    man1 = h.ready.read_owner_manifest(scope)
    assert man1 is not None
    assert "any.gpu.w1" in man1.buckets
    assert "any.gpu.w1.expedited" not in man1.buckets

    # Migrate to expedited bucket
    h.put_task(1, group=g, queue_rank=10, expedited=True, rev=2)
    man2 = h.ready.read_owner_manifest(scope)
    assert man2 is not None
    assert "any.gpu.w1.expedited" in man2.buckets
    assert man2.buckets["any.gpu.w1.expedited"].entry_count == 1
    assert "any.gpu.w1" not in man2.buckets or man2.buckets["any.gpu.w1"].entry_count == 0

    # Migrate back to regular bucket
    h.put_task(1, group=g, queue_rank=10, expedited=False, rev=3)
    man3 = h.ready.read_owner_manifest(scope)
    assert man3 is not None
    assert "any.gpu.w1" in man3.buckets
    assert man3.buckets["any.gpu.w1"].entry_count == 1
    assert "any.gpu.w1.expedited" not in man3.buckets or man3.buckets["any.gpu.w1.expedited"].entry_count == 0

    # Update live aggregate to expedited without updating index, then cold rebuild
    h.put_task(1, group=g, queue_rank=10, expedited=True, rev=4, update_index=False)
    h.ready.rebuild_owner(scope, actor=_actor(), updated_at=_UTC)
    man4 = h.ready.read_owner_manifest(scope)
    assert man4 is not None
    assert "any.gpu.w1.expedited" in man4.buckets
    assert man4.buckets["any.gpu.w1.expedited"].entry_count == 1
    assert "any.gpu.w1" not in man4.buckets


def test_selector_priority_role_first_fit_and_stale_revalidation(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    g_low = h.put_group("g-low", priority=kernel.GroupPriority.LOW, role="primary")
    g_norm = h.put_group("g-norm", priority=kernel.GroupPriority.NORMAL, role="primary")
    g_high = h.put_group("g-high", priority=kernel.GroupPriority.HIGH, role="primary")
    g_borrow = h.put_group("g-borrow", priority=kernel.GroupPriority.HIGH, role="borrow")

    t_borrow_exp = h.put_task(10, group=g_borrow, queue_rank=1, expedited=True, gpus=1)
    t_low = h.put_task(11, group=g_low, queue_rank=1, expedited=False, gpus=1)
    t_norm = h.put_task(12, group=g_norm, queue_rank=100, expedited=False, gpus=1)
    t_high = h.put_task(13, group=g_high, queue_rank=200, expedited=False, gpus=1)
    t_low_exp = h.put_task(14, group=g_low, queue_rank=300, expedited=True, gpus=1)
    # Stale index entry: live task is expedited=False, index bucket says expedited=True
    h.put_task(15, group=g_low, queue_rank=5, expedited=False, gpus=1, index_expedited=True)

    # First-Fit: wide high/expedited task does not block narrower low-priority task
    t_wide_exp = h.put_task(16, group=g_high, queue_rank=1, expedited=True, gpus=4)
    res_fit = h.engine.select_next(
        _sel_ctx(free_capacity=2),
        _mv(free_gpus=2),
    )
    assert isinstance(res_fit.outcome, kernel.Selected)
    assert res_fit.outcome.candidate.task_id == t_low_exp.task_id
    assert res_fit.outcome.candidate.priority_band == 0

    # When 4 GPUs are free, wide expedited task wins
    res_wide = h.engine.select_next(
        _sel_ctx(free_capacity=4),
        _mv(free_gpus=4),
    )
    assert isinstance(res_wide.outcome, kernel.Selected)
    assert res_wide.outcome.candidate.task_id == t_wide_exp.task_id

    # Check relative order via inspect_queue with free_gpus=4:
    # primary(expedited): t_wide_exp (rank 1), t_low_exp (rank 300) — stale task 15 rejected
    # primary(high): t_high (rank 200)
    # primary(normal): t_norm (rank 100)
    # primary(low): t_low (rank 1)
    # borrow(expedited): t_borrow_exp (rank 1)
    snap = build_queue_snapshot(
        h.ready,
        QueueInspectQuery(worker=_M1.value, include_gather_hints=False),
        reader=h.proj.reader,
        obs_query_store=h.obs_qs,
        verifier=h.verifier,
        machine_views={_M1.value: _mv(free_gpus=4)},
    )
    ids = [c.task_id for c in snap.machines[0].candidates]
    assert ids == [
        t_wide_exp.task_id.value,
        t_low_exp.task_id.value,
        t_high.task_id.value,
        t_norm.task_id.value,
        t_low.task_id.value,
        t_borrow_exp.task_id.value,
    ]


def test_selector_continuation_negative_rank_and_group_priority_change(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    g_high = h.put_group("chigh", priority=kernel.GroupPriority.HIGH, role="primary")
    g_norm = h.put_group("cnorm", priority=kernel.GroupPriority.NORMAL, role="primary")

    # High-priority wide task at rank=100 (won't fit in free_gpus=1)
    h.put_task(100, group=g_high, queue_rank=100, gpus=4)
    # Normal-priority narrow task at rank=-500 (MUST NOT be skipped after rank=100!)
    t_neg = h.put_task(101, group=g_norm, queue_rank=-500, gpus=1)

    step1 = h.engine.select_next(
        _sel_ctx(free_capacity=1),
        _mv(free_gpus=1),
        max_task_hydrations=1,
    )
    assert isinstance(step1.outcome, kernel.BudgetExhausted)
    assert step1.outcome.next_continuation is not None
    assert step1.outcome.next_continuation["after_key"] == (0, 1, 100, _tid(100).value)

    step2 = h.engine.select_next(
        _sel_ctx(free_capacity=1),
        _mv(free_gpus=1),
        continuation=step1.outcome.next_continuation,
        max_task_hydrations=1,
    )
    assert isinstance(step2.outcome, kernel.Selected)
    assert step2.outcome.candidate.task_id == t_neg.task_id
    assert step2.outcome.candidate.priority_band == 2

    # Stale v1 3-tuple after_key is rejected
    with pytest.raises(kernel.ValidationError):
        _selector._parse_continuation({"after_key": [0, 100, _tid(100).value]})

    # Promoting group priority mid-continuation bumps the existing ScopeFence so
    # the selector invalidates/restarts instead of skipping t_neg (now ahead of cutoff).
    scope_norm = kernel.ScopeKey(f"ready:group.{g_norm.value}")
    fence_before = h.proj.reader.read_scope_fence(scope_norm, ensure_durable=True)
    assert fence_before is not None
    h.put_group("cnorm", priority=kernel.GroupPriority.HIGH, role="primary", dispatch_epoch=2)
    fence_after = h.proj.reader.read_scope_fence(scope_norm, ensure_durable=True)
    assert fence_after is not None and fence_after.rev.value > fence_before.rev.value
    step2_after_prio = h.engine.select_next(
        _sel_ctx(free_capacity=1),
        _mv(free_gpus=1),
        continuation=step1.outcome.next_continuation,
        max_task_hydrations=1,
    )
    assert isinstance(step2_after_prio.outcome, kernel.Selected)
    assert step2_after_prio.outcome.candidate.task_id == t_neg.task_id
    assert step2_after_prio.outcome.candidate.priority_band == 1

    # Positional QueueInspectQuery constructor keeps lane at the end.
    pos_q = QueueInspectQuery("gpu-01", None, None, False)
    assert pos_q.worker == "gpu-01"
    assert pos_q.include_gather_hints is False
    assert pos_q.lane is None


def test_inspect_priority_truncation_lane_pushdown_and_read_only(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    h.register_machine(_M1)
    h.register_machine(_M2)
    g_aaa = h.put_group("aaa", priority=kernel.GroupPriority.LOW, machines=(_M1, _M2))
    g_zzz = h.put_group("zzz", priority=kernel.GroupPriority.HIGH, machines=(_M1, _M2))

    # 70 low-priority GPU tasks in group.aaa
    for i in range(70):
        h.put_task(200 + i, group=g_aaa, queue_rank=i, lane=kernel.Lane.GPU, gpus=1)
    # 1 high-priority GPU task in group.zzz
    t_high = h.put_task(300, group=g_zzz, queue_rank=999, lane=kernel.Lane.GPU, gpus=1)
    # 64 high-priority CPU tasks in group.zzz
    for i in range(64):
        h.put_task(400 + i, group=g_zzz, queue_rank=i, lane=kernel.Lane.CPU, cpus=1)

    with storage.read_only_guard():
        snap = build_queue_snapshot(
            h.ready,
            QueueInspectQuery(include_gather_hints=False),
            budget=QueueInspectBudget(max_candidates_per_route=64),
            reader=h.proj.reader,
            obs_query_store=h.obs_qs,
            verifier=h.verifier,
            machine_views={_M1.value: _mv(_M1), _M2.value: _mv(_M2)},
        )

    assert snap.budget_exhausted is True
    assert snap.coverage.state is CoverageState.PARTIAL
    assert len(snap.machines) == 2
    for mv_out in snap.machines:
        assert "candidate_limit_reached" in mv_out.warnings
        assert len(mv_out.candidates) == 64

    # High-priority CPU tasks + GPU task surface before any low-priority group.aaa task
    first_m1 = snap.machines[0].candidates[0]
    assert first_m1.group_name == "zzz"
    assert first_m1.group_priority == "high"
    assert first_m1.effective_priority == "high"
    assert first_m1.expedited is False

    # Lane pushdown: 64 high-priority CPU tasks must NOT starve lane="gpu"
    with storage.read_only_guard():
        gpu_snap = build_queue_snapshot(
            h.ready,
            QueueInspectQuery(worker=_M1.value, lane="gpu", include_gather_hints=False),
            budget=QueueInspectBudget(max_candidates_per_route=64),
            reader=h.proj.reader,
            obs_query_store=h.obs_qs,
            verifier=h.verifier,
            machine_views={_M1.value: _mv(_M1)},
        )
    m1_gpu_cands = gpu_snap.machines[0].candidates
    assert m1_gpu_cands[0].task_id == t_high.task_id.value
    assert all(c.lane == "gpu" for c in m1_gpu_cands)


def test_explain_task_readiness_priority_fields(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    g_high = h.put_group("exp-h", priority=kernel.GroupPriority.HIGH)
    g_low = h.put_group("exp-l", priority=kernel.GroupPriority.LOW)

    t_gh = h.put_task(501, group=g_high, queue_rank=12, expedited=False)
    t_gl_exp = h.put_task(502, group=g_low, queue_rank=34, expedited=True)
    t_solo = h.put_task(503, group=None, queue_rank=-7, expedited=False)
    t_solo_exp = h.put_task(504, group=None, queue_rank=9, expedited=True)

    e_gh = h.obs_qs.explain_task_readiness(t_gh.task_id)
    assert (e_gh.group_priority, e_gh.expedited, e_gh.effective_priority, e_gh.queue_rank) == (
        "high",
        False,
        "high",
        12,
    )

    e_gl = h.obs_qs.explain_task_readiness(t_gl_exp.task_id)
    assert (e_gl.group_priority, e_gl.expedited, e_gl.effective_priority, e_gl.queue_rank) == (
        "low",
        True,
        "expedited",
        34,
    )

    e_solo = h.obs_qs.explain_task_readiness(t_solo.task_id)
    assert (e_solo.group_priority, e_solo.expedited, e_solo.effective_priority, e_solo.queue_rank) == (
        "normal",
        False,
        "normal",
        -7,
    )

    e_solo_exp = h.obs_qs.explain_task_readiness(t_solo_exp.task_id)
    assert (e_solo_exp.group_priority, e_solo_exp.expedited, e_solo_exp.effective_priority, e_solo_exp.queue_rank) == (
        "normal",
        True,
        "expedited",
        9,
    )
