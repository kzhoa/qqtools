"""Unit tests for qexp_v2 kernel policies (T7) and full 9-file kernel facade/purity (T1)."""

from __future__ import annotations

import ast
import dataclasses
import importlib
from datetime import datetime, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp import kernel
from qqtools.plugins.qexp.kernel import (
    AdmissionRole,
    Candidate,
    DependencyGateState,
    Epoch,
    ExternalVramPolicy,
    GatherBinding,
    GatherId,
    GatherPolicyDecision,
    GatherPolicyState,
    Generation,
    GroupDispatchState,
    GroupName,
    GroupPriority,
    GroupRecord,
    Lane,
    MachineName,
    MachineView,
    OperationId,
    PlacementMode,
    PrerequisiteEvidence,
    PrerequisiteStatus,
    PrimaryDemandState,
    QuiescenceState,
    ReasonRef,
    Revision,
    TaskControl,
    TaskId,
    TaskPhase,
    TaskPlacement,
    TaskRecord,
    TaskScheduling,
    TaskSpec,
    ValidationError,
    WorkerMember,
    WorkerState,
    admission_role_rank,
    allocate_rank_block,
    bucket_address_for_task,
    bucket_matches_machine,
    candidate_sort_key,
    compute_usable_gpus,
    dispatch_blocker,
    effective_priority_label,
    evaluate_dependency_gate,
    evaluate_gather_competitor_admission,
    evaluate_gather_policy,
    first_fit_select,
    fits_worker_gpu_limit,
    group_worker_admits,
    is_ready_queue_member,
    order_free_gpus_by_external_vram,
    parse_bucket_key,
    post_transition_eligibility,
    priority_band,
    ranked_worker_error,
    task_gather_blocks_machine,
    task_local_scheduling_block,
    task_machine_matches,
    validate_candidate_group_worker,
)

T0 = datetime(2026, 12, 20, 12, 0, 0, tzinfo=timezone.utc)
M_A = MachineName("gpu-a")
M_B = MachineName("gpu-b")
M_C = MachineName("gpu-c")
G_MAIN = GroupName("train")
G_OTHER = GroupName("eval")
TID_1 = TaskId("000000000001")
TID_2 = TaskId("000000000002")
TID_3 = TaskId("000000000003")
TID_4 = TaskId("000000000004")


def _make_task(
    *,
    task_id: TaskId = TID_1,
    group_name: GroupName | None = G_MAIN,
    lane: Lane = Lane.GPU,
    requested_gpus: int = 2,
    requested_cpus: int | None = None,
    placement: TaskPlacement | None = None,
    queue_rank: int = 0,
    paused: bool = False,
    gather: GatherBinding | None = None,
    phase: TaskPhase = TaskPhase.QUEUED,
    cancel_requested: bool = False,
    cleanup_operation_id: OperationId | None = None,
) -> TaskRecord:
    if lane is Lane.CPU:
        requested_gpus = 0
        if requested_cpus is None:
            requested_cpus = 4
    resolved_placement = (
        placement
        if placement is not None
        else (
            TaskPlacement(PlacementMode.GROUP)
            if group_name is not None
            else TaskPlacement(PlacementMode.MACHINES, (M_A,))
        )
    )
    return TaskRecord(
        task_id=task_id,
        revision=Revision(1),
        created_at=T0,
        group_name=group_name,
        group_membership_sequence=1 if group_name is not None else None,
        submission_operation_id=None,
        name="job",
        depends_on=(),
        ready_generation=Generation(1),
        spec=TaskSpec(
            command=("python3", "train.py"),
            working_directory="/work",
            lane=lane,
            requested_gpus=requested_gpus,
            requested_cpus=requested_cpus,
        ),
        placement=resolved_placement,
        scheduling=TaskScheduling(
            queue_rank=queue_rank,
            paused=paused,
            paused_at=T0 if paused else None,
            gather=gather,
        ),
        phase=phase,
        reason=None,
        phase_changed_at=T0,
        control=TaskControl(
            cancel_requested=cancel_requested,
            cancel_requested_at=T0 if cancel_requested else None,
            cleanup_operation_id=cleanup_operation_id,
        ),
        next_attempt_number=1,
        current_attempt_id=None,
        fencing_epoch=Epoch(0),
        active_claim=None,
    )


def _make_group(
    *,
    name: GroupName = G_MAIN,
    dispatch_state: GroupDispatchState = GroupDispatchState.ACTIVE,
    workers: dict[MachineName, WorkerMember] | None = None,
) -> GroupRecord:
    resolved_workers = (
        workers
        if workers is not None
        else {
            M_A: WorkerMember(M_A, WorkerState.ACTIVE, AdmissionRole.PRIMARY, 4, Epoch(1)),
            M_B: WorkerMember(M_B, WorkerState.ACTIVE, AdmissionRole.PRIMARY, 2, Epoch(1)),
        }
    )
    return GroupRecord(
        name=name,
        revision=Revision(1),
        creation_operation_id=None,
        dispatch_state=dispatch_state,
        dispatch_epoch=Epoch(1),
        worker_set_epoch=Epoch(1),
        next_membership_sequence=1,
        pending_submission=None,
        workers=resolved_workers,
    )


def _make_candidate(
    task_id: TaskId,
    *,
    queue_rank: int = 0,
    lane: Lane = Lane.GPU,
    requested_gpus: int = 1,
    requested_cpus: int = 0,
    group_name: GroupName | None = G_MAIN,
    gpu_limit_gpus: int | None = None,
) -> Candidate:
    if lane is Lane.CPU:
        requested_gpus = 0
        if requested_cpus == 0:
            requested_cpus = 2
    return Candidate(
        task_id=task_id,
        task_revision=Revision(1),
        ready_generation=Generation(1),
        lane=lane,
        admission_role=AdmissionRole.PRIMARY,
        requested_gpus=requested_gpus,
        requested_cpus=requested_cpus,
        group_name=group_name,
        gpu_limit_gpus=gpu_limit_gpus,
        queue_rank=queue_rank,
    )


# ---------------------------------------------------------------------------
# T7: Gather 6-state decision table & competitor admission
# ---------------------------------------------------------------------------


def test_compute_usable_gpus_and_provisional_offer_dedup() -> None:
    mv = MachineView(
        machine_name=M_A,
        visible_gpus=(0, 1, 2, 3),
        draining_gpus=(3,),
        reserved_gpus=(0,),
        external_busy_gpus=(2,),
        external_vram_policy=ExternalVramPolicy.SKIP_BUSY,
        unreserved_gpu_capacity=1,
        provisional_offer_deducted=True,
        provisional_offer_task_id=TID_1,
        provisional_offer_gpus=1,
    )
    # Without matching target: c_structural=3, c_ext=2, u=1
    assert compute_usable_gpus(mv) == (3, 2, 1)
    assert compute_usable_gpus(mv, target_task_id=TID_2, requested_gpus=1) == (3, 2, 1)
    # Matching target adds back provisional offer (capped at c_ext=2).
    assert compute_usable_gpus(mv, target_task_id=TID_1, requested_gpus=1) == (3, 2, 2)
    # PREFER_CLEAN / IGNORE do not deduct external_busy_gpus from c_ext.
    mv_prefer = MachineView(
        machine_name=M_A,
        visible_gpus=(0, 1, 2, 3),
        external_busy_gpus=(2, 3),
        external_vram_policy=ExternalVramPolicy.PREFER_CLEAN,
        unreserved_gpu_capacity=4,
    )
    assert compute_usable_gpus(mv_prefer) == (4, 4, 4)


@pytest.mark.parametrize(
    ("authority_known", "is_stale", "capacity_known", "group_usage_known"),
    [
        (False, False, True, True),
        (True, True, True, True),
        (True, False, False, True),
        (True, False, True, False),
    ],
)
def test_evaluate_gather_policy_g17_unresolved_fail_closed(
    authority_known: bool,
    is_stale: bool,
    capacity_known: bool,
    group_usage_known: bool,
) -> None:
    mv = MachineView(
        machine_name=M_A,
        visible_gpus=(0, 1, 2, 3),
        unreserved_gpu_capacity=4,
        capacity_known=capacity_known,
        group_usage_known=group_usage_known,
        is_stale=is_stale,
    )
    decision = evaluate_gather_policy(
        mv,
        requested_gpus=2,
        target_task_id=TID_1,
        authority_known=authority_known,
    )
    assert decision.state is GatherPolicyState.UNRESOLVED
    assert decision.primary_demand is PrimaryDemandState.UNRESOLVED
    assert decision.quiescence is QuiescenceState.PENDING
    assert decision.barrier_active is True
    assert decision.target_runnable is False
    assert decision.c_structural == 0
    assert decision.c_ext == 0
    assert decision.u_usable == 0
    assert decision.reason == ReasonRef("kernel.gather", "unresolved_evidence")


def test_evaluate_gather_policy_all_remaining_five_states() -> None:
    # 1. PERMANENTLY_INFEASIBLE (structural, explicit flag, or group limit < width)
    mv_small = MachineView(machine_name=M_A, visible_gpus=(0, 1, 2), draining_gpus=(2,), unreserved_gpu_capacity=2)
    infeasible = evaluate_gather_policy(mv_small, requested_gpus=3, target_task_id=TID_1)
    assert infeasible.state is GatherPolicyState.PERMANENTLY_INFEASIBLE
    assert infeasible.primary_demand is PrimaryDemandState.NO_PRIMARY_DEMAND
    assert infeasible.quiescence is QuiescenceState.QUIESCENT
    assert infeasible.barrier_active is False
    assert infeasible.target_runnable is False
    assert infeasible.maintenance_hint == ReasonRef("kernel.gather", "gather_released_infeasible")

    assert (
        evaluate_gather_policy(
            MachineView(machine_name=M_A, visible_gpus=(0, 1, 2, 3), unreserved_gpu_capacity=4),
            requested_gpus=2,
            target_structurally_infeasible=True,
        ).state
        is GatherPolicyState.PERMANENTLY_INFEASIBLE
    )
    assert (
        evaluate_gather_policy(
            MachineView(machine_name=M_A, visible_gpus=(0, 1, 2, 3), unreserved_gpu_capacity=4),
            requested_gpus=3,
            group_gpu_limit=2,
        ).state
        is GatherPolicyState.PERMANENTLY_INFEASIBLE
    )

    # 2. EXTERNAL_VRAM_SUSPENDED: c_ext < W <= c_structural
    mv_ext = MachineView(
        machine_name=M_A,
        visible_gpus=(0, 1, 2, 3),
        external_busy_gpus=(2, 3),
        external_vram_policy=ExternalVramPolicy.SKIP_BUSY,
        unreserved_gpu_capacity=2,
    )
    ext_dec = evaluate_gather_policy(mv_ext, requested_gpus=3, target_task_id=TID_1)
    assert ext_dec.state is GatherPolicyState.EXTERNAL_VRAM_SUSPENDED
    assert ext_dec.primary_demand is PrimaryDemandState.NO_PRIMARY_DEMAND
    assert ext_dec.quiescence is QuiescenceState.QUIESCENT
    assert ext_dec.barrier_active is False
    assert ext_dec.target_runnable is False
    assert ext_dec.reason == ReasonRef("kernel.gather", "external_vram_hold")

    # 3. LOCAL_QUOTA_DRAINING: used + W > limit
    mv_ok = MachineView(machine_name=M_A, visible_gpus=(0, 1, 2, 3), unreserved_gpu_capacity=4)
    drain_dec = evaluate_gather_policy(
        mv_ok, requested_gpus=2, group_gpu_usage=2, group_gpu_limit=3, target_task_id=TID_1
    )
    assert drain_dec.state is GatherPolicyState.LOCAL_QUOTA_DRAINING
    assert drain_dec.primary_demand is PrimaryDemandState.PRIMARY_DEMAND
    assert drain_dec.quiescence is QuiescenceState.PENDING
    assert drain_dec.barrier_active is True
    assert drain_dec.target_runnable is False
    assert drain_dec.reason == ReasonRef("kernel.gather", "group_gpu_limit")

    # 4. ACCUMULATING: u_usable < W
    mv_acc = MachineView(machine_name=M_A, visible_gpus=(0, 1, 2, 3), unreserved_gpu_capacity=1)
    acc_dec = evaluate_gather_policy(mv_acc, requested_gpus=2, target_task_id=TID_1)
    assert acc_dec.state is GatherPolicyState.ACCUMULATING
    assert acc_dec.primary_demand is PrimaryDemandState.PRIMARY_DEMAND
    assert acc_dec.quiescence is QuiescenceState.PENDING
    assert acc_dec.barrier_active is True
    assert acc_dec.target_runnable is False
    assert acc_dec.reason == ReasonRef("kernel.gather", "waiting_gpus")

    # 5. RUNNABLE (including provisional offer anti-double-count!)
    mv_offer = MachineView(
        machine_name=M_A,
        visible_gpus=(0, 1, 2, 3),
        unreserved_gpu_capacity=1,
        provisional_offer_deducted=True,
        provisional_offer_task_id=TID_1,
        provisional_offer_gpus=2,
    )
    run_dec = evaluate_gather_policy(mv_offer, requested_gpus=2, target_task_id=TID_1)
    assert run_dec.state is GatherPolicyState.RUNNABLE
    assert run_dec.primary_demand is PrimaryDemandState.PRIMARY_DEMAND
    assert run_dec.quiescence is QuiescenceState.PENDING
    assert run_dec.barrier_active is True
    assert run_dec.target_runnable is True
    assert run_dec.u_usable == 3
    assert run_dec.reason == ReasonRef("kernel.gather", "active_gather_target")


def test_evaluate_gather_competitor_admission_full_matrix() -> None:
    mv_ok = MachineView(machine_name=M_A, visible_gpus=(0, 1, 2, 3), unreserved_gpu_capacity=4)
    states: dict[GatherPolicyState, GatherPolicyDecision] = {
        GatherPolicyState.UNRESOLVED: evaluate_gather_policy(mv_ok, requested_gpus=2, authority_known=False),
        GatherPolicyState.PERMANENTLY_INFEASIBLE: evaluate_gather_policy(
            mv_ok, requested_gpus=2, target_structurally_infeasible=True, target_task_id=TID_1
        ),
        GatherPolicyState.EXTERNAL_VRAM_SUSPENDED: evaluate_gather_policy(
            MachineView(
                machine_name=M_A,
                visible_gpus=(0, 1, 2, 3),
                external_busy_gpus=(2, 3),
                external_vram_policy=ExternalVramPolicy.SKIP_BUSY,
                unreserved_gpu_capacity=2,
            ),
            requested_gpus=3,
            target_task_id=TID_1,
        ),
        GatherPolicyState.LOCAL_QUOTA_DRAINING: evaluate_gather_policy(
            mv_ok, requested_gpus=2, group_gpu_usage=2, group_gpu_limit=3, target_task_id=TID_1
        ),
        GatherPolicyState.ACCUMULATING: evaluate_gather_policy(
            MachineView(machine_name=M_A, visible_gpus=(0, 1, 2, 3), unreserved_gpu_capacity=1),
            requested_gpus=2,
            target_task_id=TID_1,
        ),
        GatherPolicyState.RUNNABLE: evaluate_gather_policy(
            mv_ok, requested_gpus=2, group_gpu_usage=1, group_gpu_limit=4, target_task_id=TID_1
        ),
    }

    # G-09: CPU competitor (0 GPUs) is ALWAYS admitted under every Gather state.
    for state, decision in states.items():
        res = evaluate_gather_competitor_admission(decision, competitor_gpus=0, same_group=True)
        assert res.allowed is True, f"CPU competitor must be allowed under {state}"

    # UNRESOLVED blocks GPU competitor.
    unres = evaluate_gather_competitor_admission(
        states[GatherPolicyState.UNRESOLVED], competitor_gpus=1, same_group=False
    )
    assert unres.allowed is False
    assert unres.reason == ReasonRef("kernel.gather", "gather_unresolved")

    # PERMANENTLY_INFEASIBLE allows GPU competitor.
    assert (
        evaluate_gather_competitor_admission(
            states[GatherPolicyState.PERMANENTLY_INFEASIBLE], competitor_gpus=2, same_group=True
        ).allowed
        is True
    )

    # EXTERNAL_VRAM_SUSPENDED allows fitting GPU competitor, rejects overflowing one.
    assert (
        evaluate_gather_competitor_admission(
            states[GatherPolicyState.EXTERNAL_VRAM_SUSPENDED], competitor_gpus=2, same_group=True
        ).allowed
        is True
    )
    ext_deny = evaluate_gather_competitor_admission(
        states[GatherPolicyState.EXTERNAL_VRAM_SUSPENDED], competitor_gpus=3, same_group=False
    )
    assert ext_deny.allowed is False
    assert ext_deny.reason == ReasonRef("kernel.gather", "waiting_gpus")

    # LOCAL_QUOTA_DRAINING blocks same-group, allows cross-group iff remaining_u >= W.
    drain_same = evaluate_gather_competitor_admission(
        states[GatherPolicyState.LOCAL_QUOTA_DRAINING], competitor_gpus=1, same_group=True
    )
    assert drain_same.allowed is False
    assert drain_same.reason == ReasonRef("kernel.gather", "held_by_gather")
    assert drain_same.held_by_task_id == TID_1
    assert (
        evaluate_gather_competitor_admission(
            states[GatherPolicyState.LOCAL_QUOTA_DRAINING], competitor_gpus=2, same_group=False
        ).allowed
        is True
    )
    assert (
        evaluate_gather_competitor_admission(
            states[GatherPolicyState.LOCAL_QUOTA_DRAINING], competitor_gpus=3, same_group=False
        ).allowed
        is False
    )

    # ACCUMULATING blocks GPU competitor.
    acc_deny = evaluate_gather_competitor_admission(
        states[GatherPolicyState.ACCUMULATING], competitor_gpus=1, same_group=False
    )
    assert acc_deny.allowed is False
    assert acc_deny.reason == ReasonRef("kernel.gather", "held_by_gather")
    assert acc_deny.held_by_task_id == TID_1

    # RUNNABLE: A=1, W=2, L=4, U=4 -> same-group w=1 (1+1+2=4 <= 4, 4-1=3 >= 2) allowed!
    run_dec = states[GatherPolicyState.RUNNABLE]
    assert evaluate_gather_competitor_admission(run_dec, competitor_gpus=1, same_group=True).allowed is True
    # same-group w=2 (1+2+2=5 > 4) denied even though remaining_u=2 >= 2!
    run_quota_deny = evaluate_gather_competitor_admission(run_dec, competitor_gpus=2, same_group=True)
    assert run_quota_deny.allowed is False
    assert run_quota_deny.reason == ReasonRef("kernel.gather", "held_by_gather")
    # cross-group w=2 (remaining_u=2 >= 2) allowed, w=3 (remaining_u=1 < 2) denied!
    assert evaluate_gather_competitor_admission(run_dec, competitor_gpus=2, same_group=False).allowed is True
    assert evaluate_gather_competitor_admission(run_dec, competitor_gpus=3, same_group=False).allowed is False

    # provisional_offer_deducted anti-double-count for competitor!
    mv_comp_offer = MachineView(
        machine_name=M_A,
        visible_gpus=(0, 1, 2, 3),
        unreserved_gpu_capacity=2,
        provisional_offer_deducted=True,
        provisional_offer_task_id=TID_2,
        provisional_offer_gpus=2,
    )
    run_tight = evaluate_gather_policy(
        MachineView(machine_name=M_A, visible_gpus=(0, 1, 2, 3), unreserved_gpu_capacity=2),
        requested_gpus=2,
        target_task_id=TID_1,
    )
    # Without matching provisional offer, subtracting w=2 leaves 0 < 2 -> denied.
    assert evaluate_gather_competitor_admission(run_tight, competitor_gpus=2, same_group=False).allowed is False
    # With matching provisional offer, w=2 is NOT deducted again -> remaining_u=2 >= 2 -> allowed!
    assert (
        evaluate_gather_competitor_admission(
            run_tight,
            competitor_gpus=2,
            same_group=False,
            machine_view=mv_comp_offer,
            competitor_task_id=TID_2,
        ).allowed
        is True
    )


# ---------------------------------------------------------------------------
# T7: Placement, worker eligibility, bucket addressing, rank, first-fit, VRAM, deps
# ---------------------------------------------------------------------------


def test_placement_eligibility_and_post_transition_ignores_gather() -> None:
    group = _make_group()
    gather_on_b = GatherBinding(GatherId("g-1"), M_B, Generation(1))
    task = _make_task(
        requested_gpus=3,
        placement=TaskPlacement(PlacementMode.MACHINES, (M_A, M_B)),
        gather=gather_on_b,
    )
    assert fits_worker_gpu_limit(2, 4, used=2) is True
    assert fits_worker_gpu_limit(3, 4, used=2) is False
    assert fits_worker_gpu_limit(100, None, used=10) is True
    assert task_gather_blocks_machine(task, M_A) is True
    assert task_gather_blocks_machine(task, M_B) is False
    assert task_machine_matches(task, M_A) is False
    assert task_machine_matches(task, M_B) is True
    assert is_ready_queue_member(task) is True
    assert task_local_scheduling_block(_make_task(paused=True)) == ReasonRef("kernel.policy", "task_paused")
    assert task_local_scheduling_block(_make_task(phase=TaskPhase.RUNNING)) == ReasonRef("kernel.policy", "not_queued")
    assert task_local_scheduling_block(_make_task(cancel_requested=True)) == ReasonRef(
        "kernel.policy", "cancellation_pending"
    )
    assert task_local_scheduling_block(_make_task(cleanup_operation_id=OperationId("op-1"))) == ReasonRef(
        "kernel.policy", "cleanup_in_progress"
    )

    # post_transition_eligibility MUST ignore transient gather binding targeting M_B!
    # M_A fits 3 <= 4, M_B only has limit 2 < 3.
    assert post_transition_eligibility(task, group, exclude_machine=M_B) is True
    assert post_transition_eligibility(task, group, exclude_machine=M_A) is False

    # group_worker_admits, validate_candidate_group_worker, dispatch_blocker, ranked_worker_error
    assert group_worker_admits(group.workers[M_A], requested_gpus=2, group_gpu_usage=2) is None
    assert group_worker_admits(group.workers[M_A], requested_gpus=3, group_gpu_usage=2) == ReasonRef(
        "kernel.policy", "worker_gpu_limit_exceeded"
    )
    draining_worker = WorkerMember(M_A, WorkerState.DRAINING, AdmissionRole.PRIMARY, 4, Epoch(1))
    assert group_worker_admits(draining_worker, requested_gpus=1) == ReasonRef("kernel.policy", "worker_not_active")

    clean_task = _make_task(requested_gpus=2)
    assert validate_candidate_group_worker(clean_task, group, M_A) is None
    assert validate_candidate_group_worker(clean_task, None, M_A) == ReasonRef("kernel.policy", "group_changed")
    assert validate_candidate_group_worker(clean_task, _make_group(name=G_OTHER), M_A) == ReasonRef(
        "kernel.policy", "group_changed"
    )
    assert dispatch_blocker(clean_task, M_A, group=group, group_gpu_usage=1) is None
    assert dispatch_blocker(clean_task, M_A, group=group, group_gpu_usage=3) == ReasonRef(
        "kernel.policy", "worker_gpu_limit_exceeded"
    )
    assert ranked_worker_error(_make_task(requested_gpus=3), group, M_A) is None
    assert ranked_worker_error(_make_task(requested_gpus=5), group, M_A) == ReasonRef(
        "kernel.policy", "worker_gpu_limit_exceeded"
    )
    assert ranked_worker_error(
        _make_task(placement=TaskPlacement(PlacementMode.MACHINES, (M_A, M_C))),
        group,
        M_A,
    ) == ReasonRef("kernel.policy", "invalid_group_worker")


def test_bucket_addressing_roundtrip_and_matching() -> None:
    group = _make_group(
        workers={
            M_A: WorkerMember(M_A, WorkerState.ACTIVE, AdmissionRole.PRIMARY, 4, Epoch(1)),
            M_B: WorkerMember(M_B, WorkerState.ACTIVE, AdmissionRole.PRIMARY, 4, Epoch(1)),
        }
    )

    # Group pool
    pool_addr = bucket_address_for_task(_make_task(requested_gpus=2))
    assert pool_addr.owner_key == "group.train"
    assert pool_addr.eligibility_key == "pool"
    parsed_pool = parse_bucket_key(pool_addr.bucket_key)
    assert parsed_pool == pool_addr
    assert bucket_matches_machine(pool_addr, M_A, group=group) is True
    assert bucket_matches_machine(pool_addr, M_C, group=group) is False

    # Standalone single machine
    single_addr = bucket_address_for_task(
        _make_task(group_name=None, requested_gpus=1, placement=TaskPlacement(PlacementMode.MACHINES, (M_A,)))
    )
    assert single_addr.bucket_key == "machine.gpu-a/pin.gpu-a.gpu.1"
    assert parse_bucket_key(single_addr.bucket_key) == single_addr
    assert bucket_matches_machine(single_addr, M_A) is True
    assert bucket_matches_machine(single_addr, M_B) is False

    # Standalone multi-machine subset
    subset_addr = bucket_address_for_task(
        _make_task(
            group_name=None,
            lane=Lane.CPU,
            requested_cpus=4,
            placement=TaskPlacement(PlacementMode.MACHINES, (M_A, M_B)),
        )
    )
    assert subset_addr.owner_key == "standalone"
    assert subset_addr.eligibility_key.startswith("subset.")
    parsed_subset = parse_bucket_key(subset_addr.bucket_key)
    assert parsed_subset.owner_key == subset_addr.owner_key
    assert parsed_subset.eligibility_key == subset_addr.eligibility_key
    assert parsed_subset.lane is Lane.CPU
    assert parsed_subset.width == 4
    assert bucket_matches_machine(subset_addr, M_A) is True
    assert bucket_matches_machine(subset_addr, M_B) is True
    assert bucket_matches_machine(subset_addr, M_C) is False
    # Without subset_machines metadata, fail closed!
    assert bucket_matches_machine(parsed_subset, M_A) is False

    for bad_key in ("nope", "standalone/pool.gpu.1", "group.train/pin.gpu-a.gpu.0", "group.train/pin.gpu-a.tpu.1"):
        with pytest.raises(ValidationError):
            parse_bucket_key(bad_key)


def test_allocate_rank_block_front_back_and_huge_ints() -> None:
    ranks_back, new_min, new_max = allocate_rank_block(0, 0, 3, position="back")
    assert ranks_back == (1, 2, 3)
    assert (new_min, new_max) == (0, 3)

    ranks_front, new_min, new_max = allocate_rank_block(0, 3, 2, position="front")
    assert ranks_front == (-2, -1)
    assert (new_min, new_max) == (-2, 3)

    huge = 10**40
    big_ranks, bmin, bmax = allocate_rank_block(-huge, huge, 2, position="back")
    assert big_ranks == (huge + 1, huge + 2)
    assert (bmin, bmax) == (-huge, huge + 2)

    with pytest.raises(ValidationError):
        allocate_rank_block(5, 4, 1, position="back")
    with pytest.raises(ValidationError):
        allocate_rank_block(0, 0, 0, position="back")
    with pytest.raises(ValidationError):
        allocate_rank_block(0, 0, True, position="back")


def test_first_fit_select_order_and_gather_barrier() -> None:
    wide = _make_candidate(TID_1, queue_rank=1, requested_gpus=4)
    narrow_tie_b = _make_candidate(TID_3, queue_rank=2, requested_gpus=2)
    narrow_tie_a = _make_candidate(TID_2, queue_rank=2, requested_gpus=2)
    cpu_task = _make_candidate(TID_4, queue_rank=5, lane=Lane.CPU, requested_cpus=2)

    assert candidate_sort_key(narrow_tie_a) < candidate_sort_key(narrow_tie_b)

    # Wide task does NOT block narrower subsequent task; ties broken by task_id ascending.
    chosen = first_fit_select([narrow_tie_b, wide, narrow_tie_a, cpu_task], free_gpu_capacity=2, free_cpu_capacity=4)
    assert chosen == narrow_tie_a

    # Under ACCUMULATING Gather barrier, GPU competitors are skipped while CPU task proceeds (G-09).
    acc = evaluate_gather_policy(
        MachineView(machine_name=M_A, visible_gpus=(0, 1, 2, 3), unreserved_gpu_capacity=2),
        requested_gpus=4,
        target_task_id=TID_1,
    )
    assert acc.state is GatherPolicyState.ACCUMULATING
    chosen_under_gather = first_fit_select(
        [wide, narrow_tie_a, cpu_task],
        free_gpu_capacity=2,
        free_cpu_capacity=4,
        gather_decision=acc,
    )
    assert chosen_under_gather == cpu_task


def test_priority_helpers_and_validation() -> None:
    assert admission_role_rank(AdmissionRole.PRIMARY) == 0
    assert admission_role_rank(AdmissionRole.BORROW) == 1
    with pytest.raises(ValidationError):
        admission_role_rank("primary")  # type: ignore[arg-type]

    assert priority_band(GroupPriority.HIGH) == 1
    assert priority_band(GroupPriority.NORMAL) == 2
    assert priority_band(GroupPriority.LOW) == 3
    assert priority_band("high") == 1
    assert priority_band("normal") == 2
    assert priority_band("low") == 3
    assert priority_band(GroupPriority.LOW, expedited=True) == 0

    assert effective_priority_label(GroupPriority.HIGH) == "high"
    assert effective_priority_label("normal") == "normal"
    assert effective_priority_label(GroupPriority.LOW) == "low"
    assert effective_priority_label("low", expedited=True) == "expedited"

    # Invalid group_priority must fail even when expedited=True.
    for bad_priority in ("urgent", "HIGH", "", 1, True, None):
        with pytest.raises(ValidationError) as exc_info:
            priority_band(bad_priority, expedited=True)  # type: ignore[arg-type]
        assert exc_info.value.code == "invalid_group_priority"
        with pytest.raises(ValidationError) as exc_info:
            effective_priority_label(bad_priority, expedited=True)  # type: ignore[arg-type]
        assert exc_info.value.code == "invalid_group_priority"

    # Non-bool expedited must fail strictly.
    for bad_exp in (1, 0, "true", None):
        with pytest.raises(ValidationError):
            priority_band(GroupPriority.NORMAL, expedited=bad_exp)  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            effective_priority_label(GroupPriority.NORMAL, expedited=bad_exp)  # type: ignore[arg-type]


def test_candidate_sort_key_and_first_fit_priority_order() -> None:
    def _cand(
        tid: TaskId,
        *,
        role: AdmissionRole,
        band: int,
        rank: int,
        gpus: int = 1,
    ) -> Candidate:
        return Candidate(
            task_id=tid,
            task_revision=Revision(1),
            ready_generation=Generation(1),
            lane=Lane.GPU,
            admission_role=role,
            requested_gpus=gpus,
            group_name=G_MAIN,
            queue_rank=rank,
            priority_band=band,
        )

    with pytest.raises(ValidationError):
        _cand(TID_1, role=AdmissionRole.PRIMARY, band=-1, rank=0)
    with pytest.raises(ValidationError):
        _cand(TID_1, role=AdmissionRole.PRIMARY, band=4, rank=0)
    with pytest.raises(ValidationError):
        _cand(TID_1, role=AdmissionRole.PRIMARY, band=True, rank=0)  # type: ignore[arg-type]

    borrow_exp = _cand(TID_1, role=AdmissionRole.BORROW, band=0, rank=0)
    primary_low = _cand(TID_2, role=AdmissionRole.PRIMARY, band=3, rank=99)
    primary_high_wide = _cand(TID_3, role=AdmissionRole.PRIMARY, band=1, rank=10, gpus=4)
    primary_normal = _cand(TID_4, role=AdmissionRole.PRIMARY, band=2, rank=5, gpus=2)

    assert candidate_sort_key(primary_low) == (0, 3, 99, TID_2.value)
    assert candidate_sort_key(borrow_exp) == (1, 0, 0, TID_1.value)
    assert candidate_sort_key(primary_low) < candidate_sort_key(borrow_exp)

    # Primary always beats borrow, even when borrow is expedited and earlier in queue_rank.
    assert first_fit_select([borrow_exp, primary_low], free_gpu_capacity=2, free_cpu_capacity=0) == primary_low
    # First-fit still skips a wide high-priority task to run a fitting normal-priority task.
    assert (
        first_fit_select(
            [borrow_exp, primary_low, primary_high_wide, primary_normal],
            free_gpu_capacity=2,
            free_cpu_capacity=0,
        )
        == primary_normal
    )


def test_first_fit_select_same_group_gather_protection() -> None:
    mv_six = MachineView(machine_name=M_A, visible_gpus=(0, 1, 2, 3, 4, 5), unreserved_gpu_capacity=6)

    # RUNNABLE target (W=4, group=G_MAIN, A=2, L=6) is OUTSIDE the candidate slice.
    # Same-group w=1 violates A + w + W = 2 + 1 + 4 = 7 > 6 and MUST be rejected.
    runnable_tight = evaluate_gather_policy(
        mv_six,
        requested_gpus=4,
        group_gpu_usage=2,
        group_gpu_limit=6,
        target_task_id=TID_4,
        target_group_name=G_MAIN,
    )
    assert runnable_tight.state is GatherPolicyState.RUNNABLE
    assert runnable_tight.target_group_name == G_MAIN
    same_group_comp = _make_candidate(TID_1, queue_rank=1, requested_gpus=1, group_name=G_MAIN, gpu_limit_gpus=6)
    other_group_comp = _make_candidate(TID_2, queue_rank=2, requested_gpus=1, group_name=G_OTHER, gpu_limit_gpus=6)
    assert (
        first_fit_select([same_group_comp], free_gpu_capacity=6, free_cpu_capacity=4, gather_decision=runnable_tight)
        is None
    )
    assert (
        first_fit_select(
            [same_group_comp, other_group_comp],
            free_gpu_capacity=6,
            free_cpu_capacity=4,
            gather_decision=runnable_tight,
        )
        == other_group_comp
    )

    # Exact boundary A + w + W == L (2 + 1 + 4 == 7) allows same-group competitor.
    runnable_exact = evaluate_gather_policy(
        mv_six,
        requested_gpus=4,
        group_gpu_usage=2,
        group_gpu_limit=7,
        target_task_id=TID_4,
        target_group_name=G_MAIN,
    )
    assert (
        first_fit_select(
            [same_group_comp, other_group_comp],
            free_gpu_capacity=6,
            free_cpu_capacity=4,
            gather_decision=runnable_exact,
        )
        == same_group_comp
    )

    # LOCAL_QUOTA_DRAINING blocks same-group competitor while admitting other-group or CPU (G-09).
    draining = evaluate_gather_policy(
        mv_six,
        requested_gpus=4,
        group_gpu_usage=3,
        group_gpu_limit=6,
        target_task_id=TID_4,
        target_group_name=G_MAIN,
    )
    assert draining.state is GatherPolicyState.LOCAL_QUOTA_DRAINING
    same_group_cpu = _make_candidate(TID_3, queue_rank=3, lane=Lane.CPU, requested_cpus=1, group_name=G_MAIN)
    assert (
        first_fit_select([same_group_comp], free_gpu_capacity=6, free_cpu_capacity=4, gather_decision=draining) is None
    )
    assert (
        first_fit_select(
            [same_group_comp, other_group_comp],
            free_gpu_capacity=6,
            free_cpu_capacity=4,
            gather_decision=draining,
        )
        == other_group_comp
    )
    assert (
        first_fit_select(
            [same_group_comp, same_group_cpu],
            free_gpu_capacity=6,
            free_cpu_capacity=4,
            gather_decision=draining,
        )
        == same_group_cpu
    )


def test_first_fit_select_omitted_target_group_name() -> None:
    mv_six = MachineView(machine_name=M_A, visible_gpus=(0, 1, 2, 3, 4, 5), unreserved_gpu_capacity=6)
    target_in_slice = _make_candidate(TID_4, queue_rank=10, requested_gpus=4, group_name=G_MAIN, gpu_limit_gpus=6)
    same_group_comp = _make_candidate(TID_1, queue_rank=1, requested_gpus=1, group_name=G_MAIN, gpu_limit_gpus=6)
    other_group_comp = _make_candidate(TID_2, queue_rank=2, requested_gpus=1, group_name=G_OTHER, gpu_limit_gpus=6)
    groupless_comp = _make_candidate(TID_3, queue_rank=3, requested_gpus=1, group_name=None, gpu_limit_gpus=None)
    cpu_comp = _make_candidate(TID_3, queue_rank=4, lane=Lane.CPU, requested_cpus=1, group_name=G_MAIN)

    # RUNNABLE with omitted target_group_name (W=4, A=2, L=6):
    runnable_no_group = evaluate_gather_policy(
        mv_six,
        requested_gpus=4,
        group_gpu_usage=2,
        group_gpu_limit=6,
        target_task_id=TID_4,
    )
    assert runnable_no_group.target_group_name is None

    # 1. Target inside slice: derive G_MAIN from target_in_slice -> reject same-group, allow other-group.
    assert (
        first_fit_select(
            [same_group_comp, target_in_slice],
            free_gpu_capacity=6,
            free_cpu_capacity=4,
            gather_decision=runnable_no_group,
        )
        == target_in_slice
    )
    assert (
        first_fit_select(
            [same_group_comp, other_group_comp, target_in_slice],
            free_gpu_capacity=6,
            free_cpu_capacity=4,
            gather_decision=runnable_no_group,
        )
        == other_group_comp
    )

    # 2. Target outside slice with binding group_gpu_limit: grouped GPU competitors fail closed;
    #    groupless GPU competitor and CPU competitor remain eligible.
    assert (
        first_fit_select(
            [same_group_comp, other_group_comp],
            free_gpu_capacity=6,
            free_cpu_capacity=4,
            gather_decision=runnable_no_group,
        )
        is None
    )
    assert (
        first_fit_select(
            [same_group_comp, groupless_comp],
            free_gpu_capacity=6,
            free_cpu_capacity=4,
            gather_decision=runnable_no_group,
        )
        == groupless_comp
    )
    assert (
        first_fit_select(
            [same_group_comp, cpu_comp],
            free_gpu_capacity=6,
            free_cpu_capacity=4,
            gather_decision=runnable_no_group,
        )
        == cpu_comp
    )

    # 3. Standalone target (group_name=None) inside slice: known groupless target does not block grouped competitors.
    standalone_target = _make_candidate(TID_4, queue_rank=10, requested_gpus=4, group_name=None)
    assert (
        first_fit_select(
            [same_group_comp, standalone_target],
            free_gpu_capacity=6,
            free_cpu_capacity=4,
            gather_decision=runnable_no_group,
        )
        == same_group_comp
    )

    # 4. LOCAL_QUOTA_DRAINING with omitted target_group_name:
    draining_no_group = evaluate_gather_policy(
        mv_six,
        requested_gpus=4,
        group_gpu_usage=3,
        group_gpu_limit=6,
        target_task_id=TID_4,
    )
    assert draining_no_group.state is GatherPolicyState.LOCAL_QUOTA_DRAINING
    assert draining_no_group.target_group_name is None
    # Inside slice: same-group blocked (target itself is not runnable), other-group allowed.
    assert (
        first_fit_select(
            [same_group_comp, target_in_slice],
            free_gpu_capacity=6,
            free_cpu_capacity=4,
            gather_decision=draining_no_group,
        )
        is None
    )
    assert (
        first_fit_select(
            [same_group_comp, other_group_comp, target_in_slice],
            free_gpu_capacity=6,
            free_cpu_capacity=4,
            gather_decision=draining_no_group,
        )
        == other_group_comp
    )
    # Outside slice: grouped GPU competitors fail closed; CPU competitor remains exempt (G-09).
    assert (
        first_fit_select(
            [same_group_comp, other_group_comp],
            free_gpu_capacity=6,
            free_cpu_capacity=4,
            gather_decision=draining_no_group,
        )
        is None
    )
    assert (
        first_fit_select(
            [same_group_comp, cpu_comp],
            free_gpu_capacity=6,
            free_cpu_capacity=4,
            gather_decision=draining_no_group,
        )
        == cpu_comp
    )


def test_order_free_gpus_by_external_vram_all_policies() -> None:
    free = (3, 1, 2, 0)
    busy = {1, 0}

    assert order_free_gpus_by_external_vram(
        free, busy_gpu_ids=busy, policy=ExternalVramPolicy.PREFER_CLEAN, telemetry_available=True
    ) == ((3, 2, 1, 0), ())
    assert order_free_gpus_by_external_vram(
        free, busy_gpu_ids=busy, policy=ExternalVramPolicy.SKIP_BUSY, telemetry_available=True
    ) == ((3, 2), (1, 0))
    assert order_free_gpus_by_external_vram(
        free, busy_gpu_ids=busy, policy=ExternalVramPolicy.IGNORE, telemetry_available=True
    ) == ((3, 1, 2, 0), ())
    for policy in ExternalVramPolicy:
        assert order_free_gpus_by_external_vram(free, busy_gpu_ids=busy, policy=policy, telemetry_available=False) == (
            (3, 1, 2, 0),
            (),
        )


def test_evaluate_dependency_gate_priority_matrix() -> None:
    # Empty -> READY
    assert evaluate_dependency_gate({}).state is DependencyGateState.READY
    assert evaluate_dependency_gate({}).is_ready is True

    # All SUCCEEDED -> READY
    assert (
        evaluate_dependency_gate({TID_1: PrerequisiteEvidence(TID_1, PrerequisiteStatus.SUCCEEDED)}).state
        is DependencyGateState.READY
    )

    # Waiting statuses -> WAITING
    for wait_status in (
        PrerequisiteStatus.QUEUED,
        PrerequisiteStatus.CLAIMED,
        PrerequisiteStatus.STARTING,
        PrerequisiteStatus.RUNNING,
    ):
        gate = evaluate_dependency_gate(
            {
                TID_1: PrerequisiteEvidence(TID_1, PrerequisiteStatus.SUCCEEDED),
                TID_2: PrerequisiteEvidence(TID_2, wait_status),
            }
        )
        assert gate.state is DependencyGateState.WAITING
        assert gate.reasons == (ReasonRef("kernel.dependency", wait_status.value),)

    # BLOCKED beats WAITING
    for block_status in (PrerequisiteStatus.FAILED, PrerequisiteStatus.CANCELLED):
        gate = evaluate_dependency_gate(
            {
                TID_1: PrerequisiteEvidence(TID_1, PrerequisiteStatus.RUNNING),
                TID_2: PrerequisiteEvidence(TID_2, block_status),
            }
        )
        assert gate.state is DependencyGateState.BLOCKED
        assert gate.reasons == (ReasonRef("kernel.dependency", block_status.value),)

    # INVALID beats BLOCKED and WAITING
    for invalid_status in (
        PrerequisiteStatus.MISSING,
        PrerequisiteStatus.MALFORMED,
        PrerequisiteStatus.CLEANING,
        PrerequisiteStatus.UNCOMMITTED,
    ):
        gate = evaluate_dependency_gate(
            {
                TID_1: PrerequisiteEvidence(TID_1, PrerequisiteStatus.FAILED),
                TID_2: PrerequisiteEvidence(TID_2, PrerequisiteStatus.QUEUED),
                TID_3: PrerequisiteEvidence(TID_3, invalid_status),
            }
        )
        assert gate.state is DependencyGateState.INVALID
        assert gate.reasons == (ReasonRef("kernel.dependency", invalid_status.value),)


# ---------------------------------------------------------------------------
# T1: Full 9-file kernel purity, dataclass immutability/slots, and facade completeness
# ---------------------------------------------------------------------------

_KERNEL_MODULES = ("errors", "ids", "algebra", "capabilities", "clock", "budget", "models", "policies")
_REJECTED_SYMBOLS = frozenset(
    {
        "StableReasonCode",
        "OBSERVATION_SHARD_COUNT",
        "would_create_cycle",
        "route_resolution",
        "classify_lane_health",
        "evaluate_idle_go",
        "CoverageProof",
        "QuiescenceProof",
    }
)


# Independent pinned set of all 172 kernel public exports (171 from 01-kernel.md §3.3 + TERMINAL_TASK_PHASES).
EXPECTED_KERNEL_EXPORTS: frozenset[str] = frozenset(
    {
        # errors.py (9)
        "AuthorityDomain",
        "AuthorityStaleError",
        "BudgetExhaustedError",
        "ConflictError",
        "FailClosedError",
        "InvariantViolationError",
        "QexpError",
        "ReasonRef",
        "ValidationError",
        # ids.py (45 + ResourceVector shared with budget.py)
        "MAX_GPU_INDEX",
        "AcquisitionId",
        "AttemptId",
        "BindingOwner",
        "BootId",
        "CasPrecondition",
        "ConsumeLaunchStatus",
        "Digest",
        "Epoch",
        "ExpectedRevision",
        "FencingToken",
        "GatherId",
        "Generation",
        "GroupName",
        "HostId",
        "Incarnation",
        "InstanceId",
        "LaunchClaimant",
        "LaunchId",
        "MachineName",
        "Nonce",
        "OperationId",
        "ProcessIdentity",
        "ProjectId",
        "ProtocolBounds",
        "RequestId",
        "ResourceVector",
        "Revision",
        "RuntimeId",
        "ScopeKey",
        "TaskId",
        "TxDecisionStatus",
        "TxId",
        "TxSubjectKind",
        "canonical_gpu_ids",
        "machine_subset_id",
        "parse_gpu_id_list",
        "require_bounded_utf8",
        "require_canonical_uuid",
        "require_finite_float",
        "require_hex_token",
        "require_identifier",
        "require_strict_bool",
        "require_strict_int",
        "stable_shard_index",
        "validate_agent_version",
        # algebra.py (14)
        "AuthorityStatus",
        "EffectStatus",
        "MonotonicCompletionDecision",
        "MonotonicCompletionGuard",
        "MonotonicCompletionKey",
        "OutcomeEnvelope",
        "ProgressScope",
        "ProjectionStatus",
        "ProofVerdict",
        "TransitionResult",
        "VersionVector",
        "WaitScope",
        "apply_guarded_transition",
        "should_clear_scope_fence_intent",
        # capabilities.py (7)
        "PRINCIPAL_CAPABILITY_CEILINGS",
        "WORKER_SANDBOX_CEILING",
        "CapabilityDeniedError",
        "PrincipalCapabilities",
        "PrincipalKind",
        "VerifiedActor",
        "effective_capabilities",
        # clock.py (20)
        "AuthorityMode",
        "ClockCapability",
        "ClockCapabilityStatus",
        "ClockObservation",
        "ClockProviderKind",
        "LeasePolicy",
        "LeaseRenewalOutcome",
        "advance_periodic_deadline",
        "can_reclaim_prelaunch_lease",
        "clock_observation_from_sample",
        "compute_backoff_delay",
        "evaluate_clock_capability",
        "evaluate_probed_clock_capability",
        "format_utc_seconds",
        "holder_safe_deadline",
        "is_bounded_lease_current",
        "is_valid_utc_timestamp",
        "parse_utc_strict",
        "reclaim_allowed_at",
        "select_authority_mode",
        # budget.py (8 unique + ResourceVector re-exported from ids.py)
        "AdaptiveBatchSizer",
        "BudgetReservation",
        "ExhaustionReason",
        "ObligationKey",
        "ObligationStepResult",
        "WorkBudget",
        "WorkBudgetPolicy",
        "WorkBudgetState",
        # models.py (50)
        "ENV_KEY_RE",
        "RESERVED_ENV_KEYS",
        "RESERVED_ENV_PREFIXES",
        "TERMINAL_TASK_PHASES",
        "ActiveClaim",
        "AdmissionRole",
        "AgentMode",
        "AttemptPhase",
        "AttemptRecord",
        "BucketAddress",
        "BudgetExhausted",
        "CancellationBarrier",
        "Candidate",
        "DependencyGate",
        "DependencyGateState",
        "EffectivePriority",
        "Exhausted",
        "ExternalVramPolicy",
        "GatherBinding",
        "GroupDispatchState",
        "GroupPriority",
        "GroupRecord",
        "IdleJobState",
        "Lane",
        "LaunchState",
        "MachinePolicy",
        "MachineView",
        "NoFreeCapacity",
        "PendingSubmissionCommit",
        "PlacementMode",
        "RecoveryOutcome",
        "RepairRequired",
        "RepairScope",
        "Selected",
        "SelectionContext",
        "SelectionKey",
        "SelectionOutcome",
        "TaskControl",
        "TaskEnvSpec",
        "TaskPhase",
        "TaskPlacement",
        "TaskRecord",
        "TaskScheduling",
        "TaskSpec",
        "TerminationResult",
        "Unresolved",
        "WorkerMember",
        "WorkerState",
        "is_reserved_env_key",
        "is_valid_env_key",
        # policies.py (35)
        "EVIDENCE_MAX_BYTES",
        "WINNER_PROOF_NONCE_MAX_BYTES",
        "GatherCompetitorDecision",
        "GatherPolicyDecision",
        "GatherPolicyState",
        "PrerequisiteEvidence",
        "PrerequisiteStatus",
        "PrimaryDemandState",
        "QuiescenceState",
        "admission_role_rank",
        "allocate_rank_block",
        "bucket_address_for_task",
        "bucket_matches_machine",
        "candidate_sort_key",
        "compute_usable_gpus",
        "dispatch_blocker",
        "effective_priority_label",
        "estimate_launch_intent_max_bytes",
        "evaluate_dependency_gate",
        "evaluate_gather_competitor_admission",
        "evaluate_gather_policy",
        "first_fit_select",
        "fits_worker_gpu_limit",
        "group_worker_admits",
        "is_ready_queue_member",
        "order_free_gpus_by_external_vram",
        "parse_bucket_key",
        "post_transition_eligibility",
        "priority_band",
        "ranked_worker_error",
        "reduce_dependency_gate_state",
        "task_gather_blocks_machine",
        "task_local_scheduling_block",
        "task_machine_matches",
        "validate_candidate_group_worker",
    }
)


def test_t1_kernel_nine_file_facade_and_purity() -> None:
    kernel_dir = Path(kernel.__file__).resolve().parent
    py_files = sorted(p.name for p in kernel_dir.glob("*.py"))
    assert py_files == sorted(["__init__.py", *(f"{m}.py" for m in _KERNEL_MODULES)])

    facade_all = tuple(kernel.__all__)
    assert len(facade_all) == len(set(facade_all)) == len(EXPECTED_KERNEL_EXPORTS) == 189
    assert not any(name.startswith("_") for name in facade_all)
    assert set(facade_all) == EXPECTED_KERNEL_EXPORTS

    seen_exports: set[str] = set()
    for mod_name in _KERNEL_MODULES:
        mod = importlib.import_module(f"qqtools.plugins.qexp.kernel.{mod_name}")
        mod_all = tuple(mod.__all__)
        assert not any(name.startswith("_") for name in mod_all), f"{mod_name} leaks private export"
        seen_exports.update(mod_all)
        for name in mod_all:
            obj = getattr(mod, name)
            assert getattr(kernel, name) is obj, f"kernel.{name} must re-export {mod_name}.{name}"
            if dataclasses.is_dataclass(obj) and isinstance(obj, type):
                params = obj.__dataclass_params__
                assert params.frozen is True, f"{mod_name}.{name} must be frozen=True"
                assert params.slots is True, f"{mod_name}.{name} must be slots=True"
                assert "__slots__" in obj.__dict__
                assert "__dict__" not in obj.__dict__

    assert seen_exports == EXPECTED_KERNEL_EXPORTS
    assert kernel.ids.ResourceVector is kernel.budget.ResourceVector is kernel.ResourceVector

    for filename in py_files:
        source = (kernel_dir / filename).read_text(encoding="utf-8")
        tree = ast.parse(source, filename=filename)
        for rejected in _REJECTED_SYMBOLS:
            assert rejected not in source, f"Rejected symbol {rejected!r} found in kernel/{filename}"
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level > 0:
                for alias in node.names:
                    assert not alias.name.startswith("_"), (
                        f"Private cross-module import in kernel/{filename}: {alias.name}"
                    )
