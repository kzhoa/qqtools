"""Integration tests for ``QueueEngine``, ``PrimaryEmptinessWitness``, and ``inspect_queue`` (G2-PR07)."""

from __future__ import annotations

import os
import secrets
from datetime import datetime, timedelta, timezone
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
    ProjectionReasonCode,
    scope_lock_key,
)
from qqtools.plugins.qexp.projections.observation import ObservationIndex, ObservationQueryStore, ObservationRow
from qqtools.plugins.qexp.projections.ready import (
    PrimaryEmptinessWitness,
    QueueEngine,
    QueueInspectBudget,
    QueueInspectQuery,
    ReadyIndex,
    build_queue_snapshot,
    compute_primary_emptiness_witness_digest,
    ready_owner_dir,
)

_UTC = datetime(2026, 12, 21, 19, 30, 0, tzinfo=timezone.utc)
_UTC_STR = "2026-12-21T19:30:00Z"
_PID = kernel.ProjectId("proj-queue-eng")
_M1 = kernel.MachineName("gpu-01")
_M2 = kernel.MachineName("gpu-02")
_G_PRIM = kernel.GroupName("prim-grp")
_G_PRIM2 = kernel.GroupName("prim-grp-2")
_G_BORROW = kernel.GroupName("borrow-grp")
_RT = kernel.RuntimeId("c" * 64)


def _actor(principal: kernel.PrincipalKind = kernel.PrincipalKind.LIVE_AGENT) -> kernel.VerifiedActor:
    caps = kernel.effective_capabilities(principal)
    needs_claim = kernel.PrincipalCapabilities.CLAIM_AND_RENEW in caps
    return kernel.VerifiedActor(
        principal=principal,
        machine_name=_M1,
        capabilities=caps,
        runtime_id=_RT if needs_claim else None,
        executor_epoch=kernel.Epoch(1) if needs_claim else None,
        registration_generation=kernel.Incarnation("reg-gen-1") if needs_claim else None,
    )


def _tid(seed: int) -> kernel.TaskId:
    return kernel.TaskId.from_entropy(seed.to_bytes(8, "big"))


def _dig(label: str) -> kernel.Digest:
    return kernel.Digest(storage.canonical_json_digest({"label": label}))


class _Env:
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
        self.gathers = project.GatherStore(
            self.layout,
            project_id=_PID,
            storage=self.store,
            locks=self.locks,
            task_store=self.tasks,
            group_store=self.groups,
            scope_fences=self.fences,
        )
        self.ptx = ProjectTx(
            self.layout,
            project_id=_PID,
            storage=self.store,
            locks=self.locks,
            scope_fences=self.fences,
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
        self.init_clean_scope(kernel.ScopeKey("ready:catalog"), "cat-init")
        for idx in range(project.OBSERVATION_SHARD_COUNT):
            self.init_clean_scope(kernel.ScopeKey(f"obs:{idx:02x}"), f"obs-init-{idx:02x}")

    def init_clean_scope(self, scope: kernel.ScopeKey, tx: str) -> project.ScopeFenceSnapshot:
        with self.locks.shared(self.locks.schema_key()):
            with self.locks.exclusive(self.locks.scope_key(scope)):
                cur = self.proj.reader.read_scope_fence(scope, ensure_durable=True)
                exp = kernel.ExpectedRevision(kernel.Revision(0) if cur is None else cur.rev)
                next_rev = 1 if cur is None else cur.rev.value + 1
                inc = cur.scope_incarnation if cur is not None else kernel.Incarnation(f"inc-{tx}")
                return self.proj.commit_scope_rebuild(
                    project.CommitScopeRebuildRequest(
                        scope_key=scope,
                        expected_rev=exp,
                        tx_id=kernel.TxId(tx),
                        covered_rev=next_rev,
                        scope_incarnation=inc,
                        updated_at=_UTC,
                    ),
                    actor=_actor(),
                )

    def clean_scope(self, scope: kernel.ScopeKey, tx: str) -> None:
        cur = self.proj.reader.read_scope_fence(scope, ensure_durable=True)
        if cur is None:
            self.init_clean_scope(scope, tx)
            return
        with self.locks.shared(self.locks.schema_key()):
            with self.locks.exclusive(self.locks.scope_key(scope)):
                cur = self.proj.reader.read_scope_fence(scope, ensure_durable=True)
                assert cur is not None
                self.proj.commit_scope_rebuild(
                    project.CommitScopeRebuildRequest(
                        scope_key=scope,
                        expected_rev=kernel.ExpectedRevision(cur.rev),
                        tx_id=kernel.TxId(tx),
                        covered_rev=cur.rev.value + 1,
                        scope_incarnation=cur.scope_incarnation,
                        clear_tx_ids=tuple(it.tx_id for it in cur.pending.values()),
                        view_root=cur.view_root,
                        view_root_digest=cur.view_root_digest,
                        updated_at=_UTC,
                    ),
                    actor=_actor(),
                )

    def clean_all_obs_and_catalog(self, tag: str) -> None:
        self.clean_scope(kernel.ScopeKey("ready:catalog"), f"cat-{tag}")
        for idx in range(project.OBSERVATION_SHARD_COUNT):
            sk = kernel.ScopeKey(f"obs:{idx:02x}")
            cur = self.proj.reader.read_scope_fence(sk, ensure_durable=True)
            if cur is not None and not (cur.pending_empty and cur.covered_rev == cur.rev.value):
                self.clean_scope(sk, f"obs-{idx:02x}-{tag}")

    def put_group(
        self,
        name: kernel.GroupName,
        workers: dict[str, project.GroupWorkerEntry],
        *,
        dispatch_state: project.GroupDispatchStateLiteral = "active",
    ) -> project.GroupAggregate:
        with self.locks.shared(self.locks.schema_key()):
            with self.locks.exclusive(self.locks.group_key(name)):
                cell = self.groups.cell(name)
                cur = cell.read_latest(ensure_durable=True)
                exp_rev = 0 if isinstance(cur, storage.CellReadEmpty) else cur.snapshot.rev
                target_rev = exp_rev + 1
                payload = self.groups.prepare_group_write(
                    group_name=name,
                    tx_id=kernel.TxId(f"grp-{name.value}-{target_rev}"),
                    dispatch_state=dispatch_state,
                    worker_set=workers,
                    next_seq=2,
                    updated_at=_UTC,
                    actor=_actor(kernel.PrincipalKind.CLI),
                )
                cell.cas_publish(
                    exp_rev,
                    payload,
                    tx_id=f"grp-{name.value}-{target_rev}",
                    commit_nonce=secrets.token_hex(16),
                    causal_chain_verifier=lambda hr, _t, n: cell.verify_hash_chain_membership(hr, target_rev, n),
                )
        scope = kernel.ScopeKey(f"ready:group.{name.value}")
        if self.proj.reader.read_scope_fence(scope, ensure_durable=True) is None:
            self.init_clean_scope(scope, f"init-{name.value}")
        grp = self.proj.reader.read_group(name, ensure_durable=True)
        assert grp is not None
        return grp

    def put_task(
        self,
        tid: kernel.TaskId,
        *,
        group: kernel.GroupName | None = _G_PRIM,
        machines: tuple[kernel.MachineName, ...] | None = None,
        phase: str = "queued",
        paused: bool = False,
        rank: int = 10,
        lane: kernel.Lane = kernel.Lane.GPU,
        gpus: int = 1,
        cpus: int | None = None,
        deps: tuple[kernel.TaskId, ...] = (),
        gather: kernel.GatherBinding | None = None,
    ) -> TaskAggregate:
        placement = (
            kernel.TaskPlacement(mode=kernel.PlacementMode.GROUP)
            if group is not None
            else kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=tuple(sorted(machines or (_M1,))))
        )
        agg = TaskAggregate(
            task_id=tid,
            name=f"task-{tid.value}",
            group_name=group,
            phase=phase,  # type: ignore[arg-type]
            placement=placement,
            spec_ref=TaskSpecRef(
                lane=lane,
                requested_gpus=gpus,
                requested_cpus=cpus,
                working_directory="/tmp/work",
                spec_digest=_dig(tid.value),
                inline_spec={"cmd": ["echo", tid.value]},
            ),
            actor=TaskActor(principal=kernel.PrincipalKind.CLI, machine_name=_M1),
            scheduling=TaskSchedulingState(
                ready_generation=1,
                queue_rank=rank,
                paused=paused,
                paused_at=_UTC_STR if paused else None,
                gather=gather,
            ),
            depends_on_task_ids=tuple(sorted(deps)),
            phase_changed_at=_UTC_STR,
            created_at=_UTC_STR,
            updated_at=_UTC_STR,
        )
        cur = self.proj.reader.read_task(tid, ensure_durable=True)
        rev = kernel.Revision(0) if cur is None or cur.rev is None else cur.rev
        exp = kernel.ExpectedRevision(rev)
        tx_id = kernel.TxId(f"put-{tid.value}-{rev.value + 1}")
        res = self.tasks.publish_task_via_tx(
            self.ptx,
            tid,
            expected_rev=exp,
            tx_id=tx_id,
            build_update=lambda _c: (agg, lambda: None, ()),
            actor=_actor(kernel.PrincipalKind.CLI),
            updated_at=_UTC_STR,
        )
        assert res.task is not None
        return res.task

    def publish_obs(self, tasks: list[TaskAggregate], tag: str) -> None:
        for t in tasks:
            sk = project.observation_shard_scope_key(t.task_id)
            tx = kernel.TxId(f"obs-pub-{t.task_id.value}-{tag}")
            touch = project.ScopeTouch(
                sk, "task", t.task_id.value, t.rev.value, "upsert", kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION
            )  # type: ignore[union-attr]
            self.proj.bump_scope_fences(project.BumpScopeFencesRequest((touch,), tx, _UTC), actor=_actor())
            row = ObservationRow(
                task_id=t.task_id.value,
                source_task_rev=t.rev.value,  # type: ignore[union-attr]
                tombstone_bit=0,
                submission_op_id=None,
                name=t.name,
                group_name=None if t.group_name is None else t.group_name.value,
                phase=t.phase,
                paused=t.scheduling.paused,
                phase_changed_at=t.phase_changed_at,
                lane=t.spec_ref.lane.value,
                requested_gpus=t.spec_ref.requested_gpus,
                requested_cpus=t.spec_ref.requested_cpus,
                queue_rank=t.scheduling.queue_rank,
                claim_machine=None,
                current_attempt_id=None,
                created_at=t.created_at,
            )
            delta = MonotonicDelta(tx, t.task_id.value, (row.source_task_rev, 0), "upsert", 0, row.to_dict())
            assert self.obs_idx.apply_task_deltas(sk, tx, (delta,), actor=_actor()) == "published"

    def rebuild_owners(self, scopes: list[kernel.ScopeKey], tag: str) -> None:
        for sk in scopes:
            self.ready.rebuild_owner(sk, actor=_actor(), updated_at=_UTC)
            self.clean_scope(sk, f"cln-{sk.value.replace(':', '-')}-{tag}")

    def mark_dirty(self, scope: kernel.ScopeKey, tx: str) -> None:
        self.proj.bump_scope_fences(
            project.BumpScopeFencesRequest(
                (
                    project.ScopeTouch(
                        scope, "task", "000000000001", 1, "upsert", kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION
                    ),
                ),
                kernel.TxId(tx),
                _UTC,
            ),
            actor=_actor(),
        )

    def put_gather_slot(self, slot: project.GatherSlotSnapshot) -> None:
        with self.locks.shared(self.locks.schema_key()):
            with self.locks.exclusive(self.locks.gather_key(slot.machine_name)):
                cell = storage.VersionedCasCell(
                    self.layout.gather_dir(slot.machine_name),
                    storage.StagingArea(self.layout.tmp_dir, "test", "gather"),
                    max_bytes=project.GATHER_SLOT_MAX_BYTES,
                    lock_key=self.locks.gather_key(slot.machine_name),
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
        gscope = kernel.ScopeKey(f"ready:gather.{slot.machine_name.value}")
        self.clean_scope(gscope, f"gth-cln-{slot.generation}")


def _mv(
    machine: kernel.MachineName = _M1,
    *,
    visible: tuple[int, ...] = (0, 1, 2, 3),
    draining: tuple[int, ...] = (),
    reserved: tuple[int, ...] = (),
    busy: tuple[int, ...] = (),
    policy: kernel.ExternalVramPolicy = kernel.ExternalVramPolicy.SKIP_BUSY,
    cpus: int = 8,
    usage: dict[kernel.GroupName, int] | None = None,
) -> kernel.MachineView:
    usable = len(
        set(visible)
        - set(draining)
        - set(reserved)
        - (set(busy) if policy is kernel.ExternalVramPolicy.SKIP_BUSY else set())
    )
    return kernel.MachineView(
        machine_name=machine,
        visible_gpus=visible,
        draining_gpus=draining,
        reserved_gpus=reserved,
        external_busy_gpus=busy,
        external_vram_policy=policy,
        unreserved_gpu_capacity=usable,
        unreserved_cpu_capacity=cpus,
        group_gpu_usage=usage or {},
    )


def _ctx(
    free_capacity: int = 2,
    *,
    role: kernel.AdmissionRole = kernel.AdmissionRole.PRIMARY,
    lane: kernel.Lane = kernel.Lane.GPU,
    machine: kernel.MachineName = _M1,
    usage: dict[kernel.GroupName, int] | None = None,
) -> kernel.SelectionContext:
    return kernel.SelectionContext(machine, lane, role, None, free_capacity, usage or {})


def test_first_fit_kway_merge_wide_never_blocks_narrow(tmp_path: Path) -> None:
    env = _Env(tmp_path)
    env.put_group(_G_PRIM, {_M1.value: project.GroupWorkerEntry("active", "primary", None, 0)})
    env.put_group(_G_PRIM2, {_M1.value: project.GroupWorkerEntry("active", "primary", None, 0)})
    t_wide = env.put_task(_tid(1), group=_G_PRIM, rank=1, gpus=4)
    t_narrow_other = env.put_task(_tid(2), group=_G_PRIM2, rank=2, gpus=1)
    t_narrow_same = env.put_task(_tid(3), group=_G_PRIM, rank=3, gpus=1)
    env.publish_obs([t_wide, t_narrow_other, t_narrow_same], "ff")
    env.rebuild_owners(
        [kernel.ScopeKey(f"ready:group.{_G_PRIM.value}"), kernel.ScopeKey(f"ready:group.{_G_PRIM2.value}")], "ff"
    )
    env.clean_all_obs_and_catalog("ff")

    res = env.engine.select_next(_ctx(2), _mv(visible=(0, 1, 2, 3)))
    assert isinstance(res.outcome, kernel.Selected)
    assert res.outcome.candidate.task_id == t_narrow_other.task_id
    assert res.coverage_proof is not None
    assert env.engine.verify_coverage(res.coverage_proof).verdict is kernel.ProofVerdict.VERIFIED
    assert env.engine.compute_relative_position(t_narrow_same.task_id) == 0


@pytest.mark.parametrize("change", ["capacity", "quota", "unchanged"])
def test_first_fit_resumes_only_under_equivalent_local_conditions(tmp_path: Path, change: str) -> None:
    env = _Env(tmp_path)
    env.put_group(_G_PRIM, {_M1.value: project.GroupWorkerEntry("active", "primary", 2, 0)})
    tasks = [env.put_task(_tid(i), rank=i, gpus=2 if i <= 16 else 1) for i in range(1, 18)]
    env.publish_obs(tasks, "resume")
    env.rebuild_owners([kernel.ScopeKey(f"ready:group.{_G_PRIM.value}")], "resume")
    env.clean_all_obs_and_catalog("resume")

    initial = _mv(visible=(0, 1), usage={_G_PRIM: 1}) if change == "quota" else _mv(visible=(0, 1), busy=(1,))
    first = env.engine.select_next(_ctx(2), initial, max_task_hydrations=16)
    assert isinstance(first.outcome, kernel.BudgetExhausted)
    current = initial if change == "unchanged" else _mv(visible=(0, 1))
    resumed = env.engine.select_next(
        _ctx(2), current, continuation=first.outcome.next_continuation, max_task_hydrations=16
    )
    assert isinstance(resumed.outcome, kernel.Selected)
    assert resumed.outcome.candidate.task_id == tasks[-1 if change == "unchanged" else 0].task_id
    assert resumed.coverage_proof is not None


def test_primary_demand_rechecks_skipped_cpu_prefix_after_capacity_increase(tmp_path: Path) -> None:
    env = _Env(tmp_path)
    env.put_group(_G_PRIM, {_M1.value: project.GroupWorkerEntry("active", "primary", None, 0)})
    tasks = [env.put_task(_tid(i), rank=i, lane=kernel.Lane.CPU, gpus=0, cpus=i + 1) for i in (1, 2)]
    env.publish_obs(tasks, "cpu")
    env.rebuild_owners([kernel.ScopeKey(f"ready:group.{_G_PRIM.value}")], "cpu")
    env.clean_all_obs_and_catalog("cpu")
    first = env.engine.probe_primary_demand(_mv(cpus=1), 1, "cpu", max_task_hydrations=1)
    assert first.next_continuation is not None
    resumed = env.engine.probe_primary_demand(_mv(cpus=2), 2, "cpu", continuation=first.next_continuation)
    assert resumed.state is kernel.PrimaryDemandState.PRIMARY_DEMAND
    assert resumed.blocking_task_id == tasks[0].task_id
    assert resumed.witness is None


def test_primary_before_borrow_and_witness_mint_or_refuse(tmp_path: Path) -> None:
    env = _Env(tmp_path)
    env.put_group(_G_PRIM, {_M1.value: project.GroupWorkerEntry("active", "primary", None, 0)})
    env.put_group(_G_BORROW, {_M1.value: project.GroupWorkerEntry("active", "borrow", None, 0)})
    t_borrow = env.put_task(_tid(10), group=_G_BORROW, rank=1, gpus=1)
    t_prim = env.put_task(_tid(11), group=_G_PRIM, rank=100, gpus=1)
    env.publish_obs([t_borrow, t_prim], "pb1")
    scopes = [kernel.ScopeKey(f"ready:group.{_G_PRIM.value}"), kernel.ScopeKey(f"ready:group.{_G_BORROW.value}")]
    env.rebuild_owners(scopes, "pb1")
    env.clean_all_obs_and_catalog("pb1")

    # Primary (rank=100) strictly beats higher-ranked borrowable owner (rank=1).
    sel = env.engine.select_next(_ctx(2, role=kernel.AdmissionRole.BORROW), _mv())
    assert isinstance(sel.outcome, kernel.Selected)
    assert sel.outcome.candidate.task_id == t_prim.task_id
    assert sel.outcome.candidate.admission_role is kernel.AdmissionRole.PRIMARY

    # Non-empty primary refuses to mint PrimaryEmptinessWitness.
    demand = env.engine.probe_primary_demand(_mv(), 2, "gpu")
    assert demand.state is kernel.PrimaryDemandState.PRIMARY_DEMAND
    assert demand.witness is None
    assert demand.blocking_task_id == t_prim.task_id

    # Pause primary task -> primary provably empty -> mints verified PrimaryEmptinessWitness.
    t_prim_paused = env.put_task(_tid(11), group=_G_PRIM, rank=100, gpus=1, paused=True)
    env.publish_obs([t_prim_paused], "pb2")
    env.rebuild_owners(scopes, "pb2")
    env.clean_all_obs_and_catalog("pb2")

    empty = env.engine.probe_primary_demand(_mv(), 2, "gpu")
    assert empty.state is kernel.PrimaryDemandState.NO_PRIMARY_DEMAND
    assert empty.witness is not None
    expected_dig = compute_primary_emptiness_witness_digest(
        lane="gpu",
        machine_name=_M1,
        coverage_proof=empty.witness.coverage_proof,
        min_aggregation_needed=empty.witness.min_aggregation_needed,
        min_exceeded_visible_needed=empty.witness.min_exceeded_visible_needed,
        limit_blocked_group_usage=empty.witness.limit_blocked_group_usage,
    )
    assert empty.witness.witness_digest == expected_dig
    assert kernel.ScopeKey(f"ready:group.{_G_PRIM.value}") in empty.witness.verified_scopes
    assert empty.witness.verified_revisions["ready:catalog"] >= 1

    # Forged witness digest must be rejected by strict validation.
    with pytest.raises(kernel.ValidationError) as exc_info:
        PrimaryEmptinessWitness("gpu", _M1, empty.witness.coverage_proof, None, None, {}, _dig("forged"))
    assert exc_info.value.code == "witness_digest_mismatch"

    # Dirty ready:catalog fence -> refuses to mint PrimaryEmptinessWitness.
    env.mark_dirty(kernel.ScopeKey("ready:catalog"), "tx-dirty-cat")
    unverified = env.engine.probe_primary_demand(_mv(), 2, "gpu")
    assert unverified.state is kernel.PrimaryDemandState.UNRESOLVED
    assert unverified.witness is None
    assert env.engine.compute_relative_position(t_borrow.task_id) is None


def test_gather_set_subtraction_and_g13_idle_probe(tmp_path: Path) -> None:
    env = _Env(tmp_path)
    env.put_group(_G_PRIM, {_M1.value: project.GroupWorkerEntry("active", "primary", 4, 0)})
    env.put_group(_G_PRIM2, {_M1.value: project.GroupWorkerEntry("active", "primary", None, 0)})
    # Set subtraction: {0,1,2,3} - draining{3} - reserved{2} - busy{1} = {0} (usable == 1).
    t_two = env.put_task(_tid(20), group=_G_PRIM, rank=1, gpus=2)
    t_one = env.put_task(_tid(21), group=_G_PRIM, rank=2, gpus=1)
    t_cpu = env.put_task(_tid(22), group=_G_PRIM, rank=3, lane=kernel.Lane.CPU, gpus=0, cpus=2)
    scopes = [kernel.ScopeKey(f"ready:group.{_G_PRIM.value}"), kernel.ScopeKey(f"ready:group.{_G_PRIM2.value}")]
    env.publish_obs([t_two, t_one, t_cpu], "g1")
    env.rebuild_owners(scopes, "g1")
    env.clean_all_obs_and_catalog("g1")

    mv_sub = _mv(visible=(0, 1, 2, 3), draining=(3,), reserved=(2,), busy=(1,))
    sel = env.engine.select_next(_ctx(4), mv_sub)
    assert isinstance(sel.outcome, kernel.Selected)
    assert sel.outcome.candidate.task_id == t_one.task_id

    # Gather ACCUMULATING: target wants 4 GPUs while 2 GPUs free -> blocks GPU competitors, CPU exempt (G-09).
    g_id = kernel.GatherId("gth-accum-1")
    t_tgt = env.put_task(
        _tid(23),
        group=_G_PRIM,
        rank=0,
        gpus=4,
        gather=kernel.GatherBinding(g_id, _M1, kernel.Generation(1)),
    )
    env.publish_obs([t_tgt], "g2")
    env.rebuild_owners(scopes, "g2")
    env.clean_all_obs_and_catalog("g2")
    env.put_gather_slot(
        project.GatherSlotSnapshot(
            machine_name=_M1,
            phase="ACTIVE",
            generation=1,
            op_id=kernel.OperationId("gthop-1"),
            gather_id=g_id,
            active_target=project.GatherTargetRef(t_tgt.task_id, _G_PRIM, g_id, kernel.Generation(1)),
            requested_gpus=4,
            updated_at=_UTC_STR,
        )
    )
    mv_two = _mv(visible=(0, 1, 2, 3), reserved=(2, 3))
    gpu_sel = env.engine.select_next(_ctx(2, lane=kernel.Lane.GPU), mv_two)
    assert isinstance(gpu_sel.outcome, kernel.Exhausted)
    assert gpu_sel.gather_decision is not None
    assert gpu_sel.gather_decision.state is kernel.GatherPolicyState.ACCUMULATING

    cpu_sel = env.engine.select_next(_ctx(4, lane=kernel.Lane.CPU), mv_two)
    assert isinstance(cpu_sel.outcome, kernel.Selected)
    assert cpu_sel.outcome.candidate.task_id == t_cpu.task_id

    # G-13 idle_job_probe: pause CPU task so only gather-blocked GPU tasks remain.
    t_cpu_paused = env.put_task(_tid(22), group=_G_PRIM, rank=3, lane=kernel.Lane.CPU, gpus=0, cpus=2, paused=True)
    env.publish_obs([t_cpu_paused], "g3")
    env.rebuild_owners(scopes, "g3")
    env.clean_all_obs_and_catalog("g3")

    idle_res = env.engine.probe_quiescence(mv_two, mode="idle_job_probe")
    assert idle_res.quiescent is True
    assert idle_res.gather_blocked is True
    assert idle_res.has_runnable_candidate is False
    assert idle_res.has_primary_demand is True

    normal_res = env.engine.probe_quiescence(mv_two, mode="normal")
    assert normal_res.quiescent is False
    assert normal_res.state == "active"

    # Permanently infeasible Gather (visible only 2 GPUs for 4-GPU target): idle_job_probe reports gather_infeasible.
    t_one_paused = env.put_task(_tid(21), group=_G_PRIM, rank=2, gpus=1, paused=True)
    t_two_paused = env.put_task(_tid(20), group=_G_PRIM, rank=1, gpus=2, paused=True)
    env.publish_obs([t_one_paused, t_two_paused], "g4")
    env.rebuild_owners(scopes, "g4")
    env.clean_all_obs_and_catalog("g4")
    infeas = env.engine.probe_quiescence(_mv(visible=(0, 1)), mode="idle_job_probe")
    assert infeas.quiescent is True
    assert infeas.gather_infeasible is True

    # Real runnable candidate makes idle_job_probe non-quiescent (active).
    t_cpu_live = env.put_task(_tid(22), group=_G_PRIM, rank=3, lane=kernel.Lane.CPU, gpus=0, cpus=2, paused=False)
    env.publish_obs([t_cpu_live], "g5")
    env.rebuild_owners(scopes, "g5")
    env.clean_all_obs_and_catalog("g5")
    active_idle = env.engine.probe_quiescence(mv_two, mode="idle_job_probe")
    assert active_idle.quiescent is False
    assert active_idle.has_runnable_candidate is True

    # ARMING gather slot fails closed (G-17 UNRESOLVED) for GPU and probe_quiescence.
    env.put_gather_slot(
        project.GatherSlotSnapshot(
            machine_name=_M1,
            phase="ARMING",
            generation=2,
            op_id=kernel.OperationId("gthop-2"),
            gather_id=kernel.GatherId("gth-arm-2"),
            arming_new_target=project.GatherTargetRef(
                t_tgt.task_id, _G_PRIM, kernel.GatherId("gth-arm-2"), kernel.Generation(2)
            ),
            requested_gpus=4,
            updated_at=_UTC_STR,
        )
    )
    arm_res = env.engine.probe_quiescence(mv_two, mode="idle_job_probe")
    assert arm_res.state == "unresolved"
    assert arm_res.quiescent is False


def test_gather_local_quota_draining_and_runnable_surplus(tmp_path: Path) -> None:
    env = _Env(tmp_path)
    env.put_group(_G_PRIM, {_M1.value: project.GroupWorkerEntry("active", "primary", 4, 0)})
    env.put_group(_G_PRIM2, {_M1.value: project.GroupWorkerEntry("active", "primary", None, 0)})
    g_id = kernel.GatherId("gth-quota-1")
    t_tgt = env.put_task(
        _tid(50),
        group=_G_PRIM,
        rank=5,
        gpus=3,
        gather=kernel.GatherBinding(g_id, _M1, kernel.Generation(1)),
    )
    t_same = env.put_task(_tid(51), group=_G_PRIM, rank=1, gpus=1)
    t_other = env.put_task(_tid(52), group=_G_PRIM2, rank=2, gpus=1)
    scopes = [kernel.ScopeKey(f"ready:group.{_G_PRIM.value}"), kernel.ScopeKey(f"ready:group.{_G_PRIM2.value}")]
    env.publish_obs([t_tgt, t_same, t_other], "q1")
    env.rebuild_owners(scopes, "q1")
    env.clean_all_obs_and_catalog("q1")
    env.put_gather_slot(
        project.GatherSlotSnapshot(
            machine_name=_M1,
            phase="ACTIVE",
            generation=1,
            op_id=kernel.OperationId("gthop-q1"),
            gather_id=g_id,
            active_target=project.GatherTargetRef(t_tgt.task_id, _G_PRIM, g_id, kernel.Generation(1)),
            requested_gpus=3,
            updated_at=_UTC_STR,
        )
    )
    # LOCAL_QUOTA_DRAINING: used=2, limit=4, req=3 -> same-group blocked, cross-group allowed iff remaining_u >= 3.
    mv_drain = _mv(visible=(0, 1, 2, 3), usage={_G_PRIM: 2})
    sel_drain = env.engine.select_next(_ctx(4, usage={_G_PRIM: 2}), mv_drain)
    assert isinstance(sel_drain.outcome, kernel.Selected)
    assert sel_drain.outcome.candidate.task_id == t_other.task_id
    assert sel_drain.gather_decision is not None
    assert sel_drain.gather_decision.state is kernel.GatherPolicyState.LOCAL_QUOTA_DRAINING

    # RUNNABLE surplus: used=0, limit=4, target=3, visible=4 -> 1-GPU same-group surplus admitted (0+1+3 <= 4).
    mv_run = _mv(visible=(0, 1, 2, 3), usage={_G_PRIM: 0})
    sel_run = env.engine.select_next(_ctx(4, usage={_G_PRIM: 0}), mv_run)
    assert isinstance(sel_run.outcome, kernel.Selected)
    assert sel_run.outcome.candidate.task_id == t_same.task_id
    assert sel_run.gather_decision is not None
    assert sel_run.gather_decision.state is kernel.GatherPolicyState.RUNNABLE


def test_dependencies_waiting_pins_obs_shard_and_rejects_race(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = _Env(tmp_path)
    env.put_group(_G_PRIM, {_M1.value: project.GroupWorkerEntry("active", "primary", None, 0)})
    t_prereq = env.put_task(_tid(30), group=_G_PRIM, rank=1, phase="running", gpus=1)
    t_wait = env.put_task(_tid(31), group=_G_PRIM, rank=2, gpus=1, deps=(t_prereq.task_id,))
    p_obs = project.observation_shard_scope_key(t_prereq.task_id)
    scopes = [kernel.ScopeKey(f"ready:group.{_G_PRIM.value}")]
    env.publish_obs([t_prereq, t_wait], "d1")
    env.rebuild_owners(scopes, "d1")
    env.clean_all_obs_and_catalog("d1")

    # Without race: Exhausted & PrimaryEmptinessWitness MUST pin prereq obs:<shard> in extra_prereq_scopes.
    sel = env.engine.select_next(_ctx(2), _mv())
    assert isinstance(sel.outcome, kernel.Exhausted)
    assert sel.skipped_dependencies_waiting == (t_wait.task_id,)
    assert sel.pinned_prereq_scopes == (p_obs,)
    assert sel.coverage_proof is not None
    assert p_obs in {e.scope_key for e in sel.coverage_proof.extra_prereq_scopes}

    prim = env.engine.probe_primary_demand(_mv(), 2, "gpu")
    assert prim.state is kernel.PrimaryDemandState.NO_PRIMARY_DEMAND
    assert prim.witness is not None
    assert p_obs in prim.witness.verified_scopes

    # Simulate prereq completing cleanly (pending_empty, covered_rev == rev) BETWEEN Phase 1 and Phase 2.
    orig_finalize = env.verifier.finalize_proof
    raced = False

    def _racing_finalize(v_before: Any, *, extra_prereq_scope_keys: Any = ()) -> Any:
        nonlocal raced
        if not raced and p_obs in extra_prereq_scope_keys:
            raced = True
            t_done = env.put_task(_tid(30), group=_G_PRIM, rank=1, phase="succeeded", gpus=1)
            env.publish_obs([t_done], "d2-race")
            env.clean_scope(p_obs, "obs-race-clean")
        return orig_finalize(v_before, extra_prereq_scope_keys=extra_prereq_scope_keys)

    monkeypatch.setattr(env.verifier, "finalize_proof", _racing_finalize)

    raced_sel = env.engine.select_next(_ctx(2), _mv())
    assert raced is True
    assert isinstance(raced_sel.outcome, kernel.Unresolved)
    assert raced_sel.coverage_proof is None

    # Reset prereq back to running so probe_primary_demand also hits the Phase-1->Phase-2 race.
    t_running_again = env.put_task(_tid(30), group=_G_PRIM, rank=1, phase="running", gpus=1)
    env.publish_obs([t_running_again], "d2-reset")
    env.clean_all_obs_and_catalog("d2-reset")
    raced = False
    raced_prim = env.engine.probe_primary_demand(_mv(), 2, "gpu")
    assert raced is True
    assert raced_prim.state is kernel.PrimaryDemandState.UNRESOLVED
    assert raced_prim.witness is None

    # Dirty prereq obs:<shard> fence fails closed immediately.
    monkeypatch.setattr(env.verifier, "finalize_proof", orig_finalize)
    env.mark_dirty(p_obs, "tx-dirty-prereq")
    dirty_prim = env.engine.probe_primary_demand(_mv(), 2, "gpu")
    assert dirty_prim.state is kernel.PrimaryDemandState.UNRESOLVED
    assert dirty_prim.witness is None


def test_inspect_queue_readonly_guard_budget_and_degradation(tmp_path: Path) -> None:
    env = _Env(tmp_path)
    env.put_group(_G_PRIM, {_M1.value: project.GroupWorkerEntry("active", "primary", None, 0)})
    t_run = env.put_task(_tid(40), group=_G_PRIM, rank=1, gpus=1)
    t_paused = env.put_task(_tid(41), group=_G_PRIM, rank=2, gpus=1, paused=True)
    t_prereq = env.put_task(_tid(42), group=_G_PRIM, rank=3, phase="running", gpus=1)
    t_wait = env.put_task(_tid(43), group=_G_PRIM, rank=4, gpus=1, deps=(t_prereq.task_id,))
    t_cpu = env.put_task(_tid(44), group=_G_PRIM, rank=5, lane=kernel.Lane.CPU, gpus=0, cpus=16)
    g_id = kernel.GatherId("gth-insp-1")
    t_g = env.put_task(
        _tid(45),
        group=_G_PRIM,
        rank=6,
        gpus=8,
        gather=kernel.GatherBinding(g_id, _M1, kernel.Generation(1)),
    )
    scopes = [kernel.ScopeKey(f"ready:group.{_G_PRIM.value}")]
    env.publish_obs([t_run, t_paused, t_prereq, t_wait, t_cpu, t_g], "i1")
    env.rebuild_owners(scopes, "i1")
    env.clean_all_obs_and_catalog("i1")
    env.put_gather_slot(
        project.GatherSlotSnapshot(
            machine_name=_M1,
            phase="ACTIVE",
            generation=1,
            op_id=kernel.OperationId("gthop-insp-1"),
            gather_id=g_id,
            active_target=project.GatherTargetRef(t_g.task_id, _G_PRIM, g_id, kernel.Generation(1)),
            requested_gpus=8,
            updated_at=_UTC_STR,
        )
    )

    mviews = {_M1.value: _mv(visible=(0, 1, 2, 3), cpus=4)}
    real_files, real_bytes = 0, 0

    def _obs_io(name: str, amount: int) -> None:
        nonlocal real_files, real_bytes
        if name == "store.read_bytes":
            real_files += 1
            real_bytes += amount

    with storage.read_only_guard(), storage.observe_storage_io(on_count=_obs_io):
        snap = env.engine.inspect_queue(QueueInspectQuery(worker=_M1.value), machine_views=mviews)
    assert snap.coverage.state is CoverageState.VERIFIED
    assert snap.paused_queued_task_ids == (t_paused.task_id.value,)
    assert t_wait.task_id.value in snap.waiting_breakdown.dependencies_waiting
    assert t_cpu.task_id.value in snap.waiting_breakdown.cpu_waiting
    assert snap.shared_pools
    assert snap.gather_recommendations and "infeasible" in snap.gather_recommendations[0]
    assert "gpu" in snap.lanes and "cpu" in snap.lanes
    assert f"group.{_G_PRIM.value}" in snap.owners
    assert snap.file_reads == real_files and snap.file_reads > 0
    assert snap.bytes_read == real_bytes and snap.bytes_read > 0

    # Strict 1-byte / 1-file caps halt before reading identity/coverage/paused paths.
    with storage.read_only_guard():
        tiny = build_queue_snapshot(
            env.ready,
            QueueInspectQuery(worker=_M1.value),
            obs_query_store=env.obs_qs,
            machine_views=mviews,
            budget=QueueInspectBudget(max_total_bytes=1, max_file_reads=1),
            verifier=env.verifier,
            reader=env.proj.reader,
        )
    assert tiny.budget_exhausted is True
    assert tiny.coverage.state is CoverageState.INCOMPLETE
    assert tiny.coverage.reason == ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref()
    assert tiny.file_reads == 0 and tiny.bytes_read == 0

    # max_total_bytes and max_file_reads are strictly enforced before reads and report accurate counters.
    with storage.read_only_guard():
        byte_cap = max(1, snap.bytes_read // 2)
        byte_capped = build_queue_snapshot(
            env.ready,
            QueueInspectQuery(worker=_M1.value),
            obs_query_store=env.obs_qs,
            machine_views=mviews,
            budget=QueueInspectBudget(max_total_bytes=byte_cap),
            verifier=env.verifier,
            reader=env.proj.reader,
        )
    assert byte_capped.budget_exhausted is True
    assert byte_capped.coverage.state is CoverageState.INCOMPLETE
    assert byte_capped.coverage.reason == ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref()
    assert 0 < byte_capped.bytes_read <= byte_cap

    with storage.read_only_guard():
        file_cap = max(1, snap.file_reads // 2)
        file_capped = build_queue_snapshot(
            env.ready,
            QueueInspectQuery(worker=_M1.value),
            obs_query_store=env.obs_qs,
            machine_views=mviews,
            budget=QueueInspectBudget(max_file_reads=file_cap),
            verifier=env.verifier,
            reader=env.proj.reader,
        )
    assert file_capped.budget_exhausted is True
    assert file_capped.coverage.state is CoverageState.INCOMPLETE
    assert file_capped.coverage.reason == ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref()
    assert 0 < file_capped.file_reads <= file_cap
    assert file_capped.bytes_read > 0

    # >2 observation pages in one shard must never overrun max_file_reads / max_total_bytes.
    obs_pages_dir = env.layout.observation_shards_dir / "00" / "pages"
    obs_pages_dir.mkdir(parents=True, exist_ok=True)
    for extra_i in range(4):
        (obs_pages_dir / f"p{extra_i + 1:04d}.r0000000099.deadbeef.json").write_bytes(b"x" * 2048)
    with storage.read_only_guard():
        obs_capped = build_queue_snapshot(
            env.ready,
            QueueInspectQuery(worker=_M1.value),
            obs_query_store=env.obs_qs,
            machine_views=mviews,
            budget=QueueInspectBudget(max_total_bytes=8192, max_file_reads=38),
            verifier=env.verifier,
            reader=env.proj.reader,
        )
    assert obs_capped.budget_exhausted is True
    assert obs_capped.coverage.state is CoverageState.INCOMPLETE
    assert obs_capped.coverage.reason == ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref()
    assert obs_capped.file_reads <= 38
    assert obs_capped.bytes_read <= 8192
    for extra_i in range(4):
        (obs_pages_dir / f"p{extra_i + 1:04d}.r0000000099.deadbeef.json").unlink()

    # Bounded candidate budget triggers honest PARTIAL degradation.
    with storage.read_only_guard():
        capped = build_queue_snapshot(
            env.ready,
            QueueInspectQuery(worker=_M1.value),
            obs_query_store=env.obs_qs,
            machine_views=mviews,
            budget=QueueInspectBudget(max_candidates_per_route=1),
            verifier=env.verifier,
            reader=env.proj.reader,
        )
    assert capped.budget_exhausted is True
    assert capped.coverage.state is CoverageState.PARTIAL

    # Dirty scope degrades coverage honestly to INCOMPLETE.
    env.mark_dirty(kernel.ScopeKey("ready:catalog"), "tx-insp-dirty")
    with storage.read_only_guard():
        dirty_snap = env.engine.inspect_queue(QueueInspectQuery(worker=_M1.value), machine_views=mviews)
    assert dirty_snap.coverage.state is CoverageState.INCOMPLETE

    # Corrupt manifest + missing lock file + chmod 0555 directory -> zero writes, honest UNVERIFIED.
    env.clean_scope(kernel.ScopeKey("ready:catalog"), "tx-insp-reclean")
    owner_dir = ready_owner_dir(env.layout, f"group.{_G_PRIM.value}")
    fence = env.proj.reader.read_scope_fence(scopes[0], ensure_durable=True)
    assert fence is not None and fence.view_root is not None
    os.unlink(scope_lock_key(env.layout, scopes[0]).path)
    man_path = owner_dir / fence.view_root
    man_path.write_text("{corrupt", encoding="utf-8")
    locked_dir = env.root / "locks" / "scopes" / "ready"
    orig_mode = locked_dir.stat().st_mode & 0o777
    try:
        os.chmod(locked_dir, 0o555)
        with storage.read_only_guard():
            degraded = env.engine.inspect_queue(QueueInspectQuery(worker=_M1.value), machine_views=mviews)
        assert degraded.coverage.state is CoverageState.UNVERIFIED
        assert not scope_lock_key(env.layout, scopes[0]).path.exists()
    finally:
        os.chmod(locked_dir, orig_mode)


def test_queue_uses_active_rows_and_rechecks_catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = _Env(tmp_path)
    tasks = [env.put_task(_tid(1), group=None), env.put_task(_tid(2), group=None, machines=(_M1, _M2))]
    scopes = [project.ready_owner_scope_key(t.placement) for t in tasks]
    env.publish_obs(tasks, "routes")
    env.rebuild_owners(scopes, "routes")
    env.clean_all_obs_and_catalog("routes")

    def forbidden(*args, **kwargs):
        pytest.fail("queue enumerated historical owner directories")

    monkeypatch.setattr("qqtools.plugins.qexp.projections.ready.inspect.discover_owner_scopes", forbidden)
    snap = env.engine.inspect_queue(QueueInspectQuery(worker=_M1.value), machine_views={_M1.value: _mv()})
    assert snap.coverage.state is CoverageState.VERIFIED
    assert {p.scope_key for p in snap.shared_pools} == {sk.value for sk in scopes}
    original = env.obs_qs.query_paused_queued

    def changed(**kwargs):
        env.mark_dirty(kernel.ScopeKey("ready:catalog"), "new-owner")
        env.clean_scope(kernel.ScopeKey("ready:catalog"), "new-owner")
        return original(**kwargs)

    monkeypatch.setattr(env.obs_qs, "query_paused_queued", changed)
    assert env.engine.inspect_queue().coverage.verdict is kernel.ProofVerdict.STALE


def test_queue_hydrates_only_matching_ungrouped_candidates(tmp_path: Path) -> None:
    env = _Env(tmp_path)
    tasks = [env.put_task(_tid(i), group=None, machines=(m,)) for i, m in enumerate((_M1, _M2), 1)]
    env.publish_obs(tasks, "pinned")
    env.rebuild_owners([project.ready_owner_scope_key(t.placement) for t in tasks], "pinned")
    env.clean_all_obs_and_catalog("pinned")
    views = {_M1.value: _mv()}
    snap = env.engine.inspect_queue(
        QueueInspectQuery(worker=_M1.value), machine_views=views, budget=QueueInspectBudget(max_task_hydrations=1)
    )
    assert snap.coverage.state is CoverageState.VERIFIED
    assert snap.task_hydrations == 1
    assert [c.task_id for c in snap.lanes["gpu"]] == [tasks[0].task_id.value]
    assert env.engine.inspect_queue(machine_views=views).coverage.state is CoverageState.UNVERIFIED


def test_unreadable_gather_cannot_prove_idle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = _Env(tmp_path)

    def broken(*_args, **_kwargs):
        raise OSError("gather read failed")

    monkeypatch.setattr(env.proj.reader, "read_gather_slot", broken)
    snap = env.engine.inspect_queue(QueueInspectQuery(worker=_M1.value))
    assert snap.coverage.state is CoverageState.UNVERIFIED
    assert snap.machines[0].gather.phase == "UNKNOWN"
    assert not snap.machines[0].candidates


def test_expired_queue_snapshot_starts_no_shared_reads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = _Env(tmp_path)

    def forbidden():
        pytest.fail("identity read after deadline")

    monkeypatch.setattr(env.proj.reader, "read_project_identity", forbidden)
    snap = env.engine.inspect_queue(budget=QueueInspectBudget(deadline_mono=0))
    assert snap.budget_exhausted and not snap.file_reads
    assert snap.coverage.state is CoverageState.INCOMPLETE


def _register_live_machine(
    env: _Env,
    machine: kernel.MachineName,
    *,
    runtime_id: kernel.RuntimeId,
    reg_gen: str,
    now_utc: datetime,
    lease_ttl_seconds: float | None = 600.0,
) -> project.RegistrationRecord:
    return env.proj.register_machine(
        project.RegisterMachineRequest(
            machine_name=machine,
            runtime_id=runtime_id,
            shared_root=env.root,
            host_id=kernel.HostId("h" * 32),
            registration_generation=kernel.Incarnation(reg_gen),
            lease_ttl_seconds=lease_ttl_seconds,
            now_utc=now_utc,
        ),
        actor=_actor(kernel.PrincipalKind.CLI),
    )


def _publish_summary(
    env: _Env,
    rec: project.RegistrationRecord,
    payload: dict[str, Any],
    *,
    updated_at: datetime,
) -> None:
    m_actor = kernel.VerifiedActor(
        principal=kernel.PrincipalKind.LIVE_AGENT,
        machine_name=rec.machine_name,
        capabilities=kernel.effective_capabilities(kernel.PrincipalKind.LIVE_AGENT),
        runtime_id=rec.runtime_id,
        executor_epoch=kernel.Epoch(1),
        registration_generation=rec.registration_generation,
    )
    env.proj.publish_machine_snapshot(
        project.MachineSnapshotRequest(
            machine_name=rec.machine_name,
            runtime_id=rec.runtime_id,
            registration_generation=rec.registration_generation,
            section="summary",
            payload=payload,
            updated_at=updated_at,
        ),
        actor=m_actor,
    )


def test_inspect_queue_remote_summary_advisory_gate_caps_and_boundaries(tmp_path: Path) -> None:
    env = _Env(tmp_path)
    now_utc = datetime.now(timezone.utc)
    reg_at = now_utc - timedelta(seconds=60)
    obs_str = kernel.format_utc_seconds(now_utc - timedelta(seconds=5))

    m3 = kernel.MachineName("gpu-03")
    m_zero = kernel.MachineName("cpu-only")
    m_nodisc = kernel.MachineName("gpu-nodisc")
    m_retired = kernel.MachineName("gpu-retired")
    m_nolease = kernel.MachineName("gpu-nolease")
    m_expired = kernel.MachineName("gpu-expired")

    env.put_group(
        _G_PRIM,
        {
            _M1.value: project.GroupWorkerEntry("active", "primary", 2, 0),
            _M2.value: project.GroupWorkerEntry("active", "primary", 2, 0),
            m3.value: project.GroupWorkerEntry("active", "primary", None, 0),
            m_nodisc.value: project.GroupWorkerEntry("active", "primary", None, 0),
        },
    )
    t_gpu1 = env.put_task(_tid(101), group=_G_PRIM, rank=1, gpus=1)
    t_gpu3 = env.put_task(_tid(102), group=_G_PRIM, rank=2, gpus=3)
    t_cpu2 = env.put_task(_tid(103), group=_G_PRIM, rank=3, lane=kernel.Lane.CPU, gpus=0, cpus=2)
    env.publish_obs([t_gpu1, t_gpu3, t_cpu2], "rem1")
    env.rebuild_owners([kernel.ScopeKey(f"ready:group.{_G_PRIM.value}")], "rem1")
    env.clean_all_obs_and_catalog("rem1")

    rec1 = _register_live_machine(env, _M1, runtime_id=_RT, reg_gen="gen-m1", now_utc=reg_at)
    rec2 = _register_live_machine(env, _M2, runtime_id=kernel.RuntimeId("2" * 64), reg_gen="gen-m2", now_utc=reg_at)
    rec3 = _register_live_machine(env, m3, runtime_id=kernel.RuntimeId("3" * 64), reg_gen="gen-m3", now_utc=reg_at)
    rec_zero = _register_live_machine(
        env, m_zero, runtime_id=kernel.RuntimeId("4" * 64), reg_gen="gen-z", now_utc=reg_at
    )
    rec_nodisc = _register_live_machine(
        env, m_nodisc, runtime_id=kernel.RuntimeId("5" * 64), reg_gen="gen-nd", now_utc=reg_at
    )
    rec_ret = _register_live_machine(
        env,
        m_retired,
        runtime_id=kernel.RuntimeId("6" * 64),
        reg_gen="gen-ret",
        now_utc=now_utc - timedelta(seconds=120),
        lease_ttl_seconds=30.0,
    )
    rec_nl = _register_live_machine(
        env, m_nolease, runtime_id=kernel.RuntimeId("7" * 64), reg_gen="gen-nl", now_utc=reg_at, lease_ttl_seconds=None
    )
    rec_exp = _register_live_machine(
        env,
        m_expired,
        runtime_id=kernel.RuntimeId("8" * 64),
        reg_gen="gen-exp",
        now_utc=now_utc - timedelta(seconds=120),
        lease_ttl_seconds=30.0,
    )
    env.proj.retire_machine(
        project.RetireMachineRequest(
            machine_name=m_retired,
            expected_generation=rec_ret.registration_generation,
            reason="retired_for_test",
            now_utc=now_utc,
        ),
        reclaimer_clock=kernel.ClockObservation(
            observation_id="obs-retire-1",
            provider=kernel.ClockProviderKind.CHRONY,
            observed_at=now_utc,
            monotonic_observed_at=100.0,
            boot_id=kernel.BootId("11111111-2222-3333-4444-555555555555"),
            lower_error_seconds=-0.002,
            upper_error_seconds=0.002,
            max_drift_rate=1e-6,
            provider_margin_seconds=0.001,
        ),
        actor=_actor(kernel.PrincipalKind.CLI),
    )

    # m2: live remote with partial draining + skip-busy; m3: backpressure cap (reserved=[0], free_gpu_count=0).
    base_valid = {
        "stop_snapshot": False,
        "observed_at": obs_str,
        "usable_gpu_count": 2,
        "free_gpu_count": 1,
        "free_cpu_count": 4,
        "drain_active": True,
        "visible_gpu_ids": [5, 2],
        "reserved_gpu_ids": [],
        "draining_gpu_ids": [2],
        "external_busy_gpu_ids": [],
        "external_vram_policy": "skip-busy",
        "gpu_discovery_status": "available",
    }
    _publish_summary(
        env, rec1, dict(base_valid, visible_gpu_ids=[0, 1], draining_gpu_ids=[], drain_active=False), updated_at=now_utc
    )
    _publish_summary(env, rec2, base_valid, updated_at=now_utc)
    _publish_summary(
        env,
        rec3,
        {
            "stop_snapshot": False,
            "observed_at": obs_str,
            "usable_gpu_count": 4,
            "free_gpu_count": 0,
            "free_cpu_count": 0,
            "drain_active": False,
            "visible_gpu_ids": [0, 1, 2, 3],
            "reserved_gpu_ids": [0],
            "draining_gpu_ids": [],
            "external_busy_gpu_ids": [],
            "external_vram_policy": "prefer-clean",
            "gpu_discovery_status": "available",
        },
        updated_at=now_utc,
    )
    _publish_summary(
        env,
        rec_zero,
        {
            "stop_snapshot": False,
            "observed_at": obs_str,
            "usable_gpu_count": 0,
            "free_gpu_count": 0,
            "free_cpu_count": 12,
            "drain_active": False,
            "visible_gpu_ids": [],
            "reserved_gpu_ids": [],
            "draining_gpu_ids": [],
            "external_busy_gpu_ids": [],
            "gpu_discovery_status": "available",
        },
        updated_at=now_utc,
    )
    _publish_summary(
        env,
        rec_nodisc,
        {
            "stop_snapshot": False,
            "observed_at": obs_str,
            "usable_gpu_count": 0,
            "free_gpu_count": 0,
            "free_cpu_count": 4,
            "drain_active": False,
            "visible_gpu_ids": [],
            "gpu_discovery_status": "unavailable",
        },
        updated_at=now_utc,
    )
    for rec in (rec_nl, rec_exp):
        _publish_summary(env, rec, dict(base_valid), updated_at=now_utc)
    env.store.atomic_replace_json(env.layout.machine_state_file(m_retired, "summary"), dict(base_valid))

    with storage.read_only_guard():
        snap = env.engine.inspect_queue(QueueInspectQuery())
    assert snap.coverage.state is CoverageState.VERIFIED
    by_m = {m.machine_name: m for m in snap.machines}

    # m2: partial draining keeps capacity_known=True, deducts only draining GPU 2 -> usable_gpus=1;
    # quota-limited 1G task stays unknown_capacity (group_usage_unknown), 3G waits for GPUs, 2C is runnable.
    assert by_m[_M2.value].capacity_known is True
    assert by_m[_M2.value].gpu_capacity_known is True
    assert by_m[_M2.value].visible_gpus == (2, 5)
    assert by_m[_M2.value].usable_gpus == 1
    assert by_m[_M2.value].free_cpus == 4
    m2_cands = {c.task_id: c for c in by_m[_M2.value].candidates}
    assert m2_cands[t_gpu1.task_id.value].status == "unknown_capacity"
    assert m2_cands[t_gpu1.task_id.value].reasons == ("group_usage_unknown",)
    assert m2_cands[t_gpu3.task_id.value].status == "waiting_capacity"
    assert m2_cands[t_cpu2.task_id.value].status == "runnable"

    # m3: backpressure cap -> usable_gpus=0 (never 3), 1G task waiting_capacity, CPU task waiting_cpus.
    assert by_m[m3.value].capacity_known is True
    assert by_m[m3.value].usable_gpus == 0
    assert by_m[m3.value].free_cpus == 0
    m3_cands = {c.task_id: c for c in by_m[m3.value].candidates}
    assert m3_cands[t_gpu1.task_id.value].status == "waiting_capacity"
    assert m3_cands[t_gpu1.task_id.value].reasons == ("waiting_gpus",)
    assert m3_cands[t_cpu2.task_id.value].status == "waiting_cpus"

    # Zero-GPU machine: capacity_known=True, gpu_capacity_known=True, visible_gpus=(), free_cpus=12.
    assert by_m[m_zero.value].capacity_known is True
    assert by_m[m_zero.value].gpu_capacity_known is True
    assert by_m[m_zero.value].visible_gpus == ()
    assert by_m[m_zero.value].usable_gpus == 0
    assert by_m[m_zero.value].free_cpus == 12

    # gpu_discovery_status == unavailable: CPU known, GPU unknown -> GPU tasks unknown_capacity, CPU task runnable.
    assert by_m[m_nodisc.value].capacity_known is True
    assert by_m[m_nodisc.value].gpu_capacity_known is False
    assert by_m[m_nodisc.value].usable_gpus == 0
    assert by_m[m_nodisc.value].free_cpus == 4
    nd_cands = {c.task_id: c for c in by_m[m_nodisc.value].candidates}
    assert nd_cands[t_gpu1.task_id.value].status == "unknown_capacity"
    assert nd_cands[t_gpu1.task_id.value].reasons == ("capacity_unknown",)
    assert nd_cands[t_cpu2.task_id.value].status == "runnable"

    # Retired, lease-less, and expired registrations fail closed without degrading coverage or Gather.
    for rejected in (m_retired, m_nolease, m_expired):
        assert by_m[rejected.value].capacity_known is False
        assert by_m[rejected.value].gather.phase == "IDLE"
        assert not any("gather_unreadable" in w for w in by_m[rejected.value].warnings)

    # Advisory gate rejections on live eligible m2: malformed/stopped/stale-gen/corrupt/missing-lock.
    summary_path = env.layout.machine_state_file(_M2, "summary")
    invalid_payloads: list[dict[str, Any] | str] = [
        dict(base_valid, stop_snapshot=True),
        dict(base_valid, stop_snapshot=0),
        dict(base_valid, stop_snapshot="false"),
        dict(base_valid, observed_at=kernel.format_utc_seconds(reg_at - timedelta(seconds=1))),
        dict(base_valid, observed_at="not-a-timestamp"),
        dict(base_valid, visible_gpu_ids=7),
        {
            "stop_snapshot": False,
            "observed_at": obs_str,
            "usable_gpu_count": kernel.MAX_GPU_INDEX + 2,
            "free_gpu_count": 0,
            "free_cpu_count": 4,
            "drain_active": False,
        },
        dict(base_valid, visible_gpu_ids=[0, 0]),
        dict(base_valid, visible_gpu_ids=[-1]),
        {"updated_at": obs_str, "visible_gpus": [0, 1], "usable_gpus": 2, "free_cpus": 4},
        "{corrupt json",
    ]
    for bad in invalid_payloads:
        if isinstance(bad, str):
            summary_path.write_text(bad, encoding="utf-8")
        else:
            env.store.atomic_replace_json(summary_path, bad)
        with storage.read_only_guard():
            bad_snap = env.engine.inspect_queue(QueueInspectQuery(worker=_M2.value))
        assert bad_snap.coverage.state is CoverageState.VERIFIED
        assert bad_snap.machines[0].capacity_known is False
        assert bad_snap.machines[0].gather.phase == "IDLE"
        assert not any("gather_unreadable" in w for w in bad_snap.machines[0].warnings)

    # Missing summary.json and missing machine lock fail closed without degrading coverage.
    summary_path.unlink()
    assert env.engine.inspect_queue(QueueInspectQuery(worker=_M2.value)).machines[0].capacity_known is False

    env.store.atomic_replace_json(summary_path, dict(base_valid))
    mlock = env.layout.machine_lock_file(_M2)
    mlock.unlink()
    no_lock_snap = env.engine.inspect_queue(QueueInspectQuery(worker=_M2.value))
    assert no_lock_snap.coverage.state is CoverageState.VERIFIED
    assert no_lock_snap.machines[0].capacity_known is False
    assert not mlock.exists()
    mlock.write_text("", encoding="utf-8")

    # Documented advisory boundaries: same-second observed_at == registered_at, future skew, active lease old snapshot,
    # and remote active Gather staying unresolved under group_usage_known=False.
    for boundary_ts in (
        rec2.registered_at,
        kernel.format_utc_seconds(now_utc + timedelta(hours=1)),
        kernel.format_utc_seconds(reg_at + timedelta(seconds=1)),
    ):
        env.store.atomic_replace_json(summary_path, dict(base_valid, observed_at=boundary_ts))
        b_snap = env.engine.inspect_queue(QueueInspectQuery(worker=_M2.value))
        assert b_snap.machines[0].capacity_known is True

    g_id = kernel.GatherId("gth-rem-1")
    t_g = env.put_task(
        _tid(104),
        group=_G_PRIM,
        rank=0,
        gpus=2,
        gather=kernel.GatherBinding(g_id, _M2, kernel.Generation(1)),
    )
    env.publish_obs([t_g], "rem-g")
    env.rebuild_owners([kernel.ScopeKey(f"ready:group.{_G_PRIM.value}")], "rem-g")
    env.clean_all_obs_and_catalog("rem-g")
    env.put_gather_slot(
        project.GatherSlotSnapshot(
            machine_name=_M2,
            phase="ACTIVE",
            generation=1,
            op_id=kernel.OperationId("gthop-rem-1"),
            gather_id=g_id,
            active_target=project.GatherTargetRef(t_g.task_id, _G_PRIM, g_id, kernel.Generation(1)),
            requested_gpus=2,
            updated_at=obs_str,
        )
    )
    g_snap = env.engine.inspect_queue(QueueInspectQuery(worker=_M2.value))
    assert g_snap.machines[0].capacity_known is True
    assert g_snap.machines[0].gather.phase == "ACTIVE"
    assert g_snap.machines[0].gather.policy_state == "unresolved"


def test_inspect_queue_unknown_capacity_classification_and_summary_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qqtools.plugins.qexp.projections.ready import inspect as inspect_mod

    env = _Env(tmp_path)
    now_utc = datetime.now(timezone.utc)
    rec1 = _register_live_machine(
        env, _M1, runtime_id=_RT, reg_gen="gen-unk-1", now_utc=now_utc - timedelta(seconds=30)
    )
    _publish_summary(
        env,
        rec1,
        {
            "stop_snapshot": False,
            "observed_at": kernel.format_utc_seconds(now_utc),
            "usable_gpu_count": 2,
            "free_gpu_count": 2,
            "free_cpu_count": 4,
            "drain_active": False,
            "visible_gpu_ids": [0, 1],
            "reserved_gpu_ids": [],
            "draining_gpu_ids": [],
            "external_busy_gpu_ids": [],
            "gpu_discovery_status": "available",
        },
        updated_at=now_utc,
    )
    g_paused = kernel.GroupName("paused-grp")
    env.put_group(_G_PRIM, {_M1.value: project.GroupWorkerEntry("active", "primary", None, 0)})
    env.put_group(
        g_paused, {_M1.value: project.GroupWorkerEntry("active", "primary", None, 0)}, dispatch_state="paused"
    )

    g_id = kernel.GatherId("gth-unk-1")
    t_gpu = env.put_task(_tid(201), group=_G_PRIM, rank=1, gpus=1)
    t_cpu = env.put_task(_tid(202), group=_G_PRIM, rank=2, lane=kernel.Lane.CPU, gpus=0, cpus=2)
    t_paused = env.put_task(_tid(203), group=_G_PRIM, rank=3, gpus=1, paused=True)
    t_pre = env.put_task(_tid(204), group=_G_PRIM, rank=4, phase="running", gpus=1)
    t_dep = env.put_task(_tid(205), group=_G_PRIM, rank=5, gpus=1, deps=(t_pre.task_id,))
    t_gp = env.put_task(_tid(206), group=g_paused, rank=6, gpus=1)
    t_gt = env.put_task(
        _tid(207), group=_G_PRIM, rank=0, gpus=2, gather=kernel.GatherBinding(g_id, _M1, kernel.Generation(1))
    )
    scopes = [kernel.ScopeKey(f"ready:group.{_G_PRIM.value}"), kernel.ScopeKey(f"ready:group.{g_paused.value}")]
    env.publish_obs([t_gpu, t_cpu, t_paused, t_pre, t_dep, t_gp, t_gt], "unk1")
    env.rebuild_owners(scopes, "unk1")
    env.clean_all_obs_and_catalog("unk1")
    env.put_gather_slot(
        project.GatherSlotSnapshot(
            machine_name=_M1,
            phase="ACTIVE",
            generation=1,
            op_id=kernel.OperationId("gthop-unk-1"),
            gather_id=g_id,
            active_target=project.GatherTargetRef(t_gt.task_id, _G_PRIM, g_id, kernel.Generation(1)),
            requested_gpus=2,
            updated_at=kernel.format_utc_seconds(now_utc),
        )
    )

    # Disabling fallback forces capacity_known=False: precedence holds, ordinary GPU/CPU tasks -> unknown_capacity.
    unk_snap = env.engine.inspect_queue(QueueInspectQuery(worker=_M1.value, allow_shared_summary_fallback=False))
    assert unk_snap.coverage.state is CoverageState.VERIFIED
    assert unk_snap.machines[0].capacity_known is False
    cands = {c.task_id: c for c in unk_snap.machines[0].candidates}
    assert cands[t_gpu.task_id.value].status == "unknown_capacity"
    assert cands[t_gpu.task_id.value].reasons == ("capacity_unknown",)
    assert cands[t_cpu.task_id.value].status == "unknown_capacity"
    assert cands[t_cpu.task_id.value].reasons == ("capacity_unknown",)
    assert cands[t_dep.task_id.value].status == "dependencies_waiting"
    assert cands[t_gp.task_id.value].status == "ineligible"
    assert cands[t_gp.task_id.value].reasons == ("group_paused",)
    assert cands[t_gt.task_id.value].status == "gather_target"
    assert t_paused.task_id.value in unk_snap.paused_queued_task_ids
    assert unk_snap.waiting_breakdown.gpu_waiting == ()
    assert unk_snap.waiting_breakdown.cpu_waiting == ()

    # Exhausting deadline specifically between registration and remote summary.json returns partial coverage honestly.
    baseline = env.engine.inspect_queue(QueueInspectQuery(worker=_M1.value, allow_shared_summary_fallback=False))
    summary_reads = env.engine.inspect_queue(QueueInspectQuery(worker=_M1.value, allow_shared_summary_fallback=True))
    assert summary_reads.file_reads == baseline.file_reads + 1

    clock_now = [100.0]
    seen_summary_read = False
    orig_read_state = env.proj.reader.read_machine_state

    def _expire_on_summary(machine_name: kernel.MachineName, section: Any) -> Any:
        nonlocal seen_summary_read
        res = orig_read_state(machine_name, section)
        if section == "summary":
            seen_summary_read = True
            clock_now[0] = 200.0
        return res

    monkeypatch.setattr(inspect_mod.time, "monotonic", lambda: clock_now[0])
    monkeypatch.setattr(env.proj.reader, "read_machine_state", _expire_on_summary)
    capped = build_queue_snapshot(
        env.ready,
        QueueInspectQuery(worker=_M1.value, allow_shared_summary_fallback=True),
        obs_query_store=env.obs_qs,
        budget=QueueInspectBudget(deadline_mono=150.0),
        verifier=env.verifier,
        reader=env.proj.reader,
    )
    assert seen_summary_read is True
    assert capped.budget_exhausted is True
    assert capped.coverage.state is CoverageState.PARTIAL
    assert capped.machines[0].registration_status == "eligible"
    assert capped.machines[0].capacity_known is False
    assert "budget_exhausted" in capped.machines[0].warnings
