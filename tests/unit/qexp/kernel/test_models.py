"""Unit tests for qexp_v2 kernel immutable domain value models (T6)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, is_dataclass
from datetime import datetime, timedelta, timezone
from types import MappingProxyType

import pytest

from qqtools.plugins.qexp.kernel import budget, ids, models
from qqtools.plugins.qexp.kernel.clock import AuthorityMode, ClockProviderKind
from qqtools.plugins.qexp.kernel.errors import InvariantViolationError, ReasonRef, ValidationError
from qqtools.plugins.qexp.kernel.ids import (
    AcquisitionId,
    AttemptId,
    BootId,
    Epoch,
    FencingToken,
    GatherId,
    Generation,
    GroupName,
    HostId,
    Incarnation,
    LaunchClaimant,
    LaunchId,
    MachineName,
    Nonce,
    OperationId,
    ProcessIdentity,
    ProjectId,
    ProtocolBounds,
    Revision,
    RuntimeId,
    TaskId,
)
from qqtools.plugins.qexp.kernel.models import (
    TERMINAL_TASK_PHASES,
    ActiveClaim,
    AdmissionRole,
    AgentMode,
    AttemptPhase,
    AttemptRecord,
    BucketAddress,
    BudgetExhausted,
    CancellationBarrier,
    Candidate,
    DependencyGate,
    DependencyGateState,
    Exhausted,
    ExternalVramPolicy,
    GatherBinding,
    GroupDispatchState,
    GroupRecord,
    IdleJobState,
    Lane,
    LaunchState,
    MachinePolicy,
    MachineView,
    NoFreeCapacity,
    PendingSubmissionCommit,
    PlacementMode,
    RecoveryOutcome,
    RepairRequired,
    RepairScope,
    Selected,
    SelectionContext,
    TaskControl,
    TaskEnvSpec,
    TaskPhase,
    TaskPlacement,
    TaskRecord,
    TaskScheduling,
    TaskSpec,
    TerminationResult,
    Unresolved,
    WorkerMember,
    WorkerState,
)

T0 = datetime(2026, 12, 20, 12, 0, 0, tzinfo=timezone.utc)
T1 = T0 + timedelta(seconds=10)
T2 = T0 + timedelta(seconds=60)
BOOT_UUID = BootId("12345678-1234-4234-8234-123456789abc")
TID_A = TaskId("0123456789ab")
TID_B = TaskId("0123456789ac")
TID_C = TaskId("0123456789ad")
ATT_A1 = AttemptId(TID_A, 1)
ATT_B1 = AttemptId(TID_B, 1)
MACH_A = MachineName("gpu-a")
MACH_B = MachineName("gpu-b")
GROUP_A = GroupName("exp-a")
GROUP_B = GroupName("exp-b")
ACQ_1 = AcquisitionId("acq-1")
OP_1 = OperationId("op-1")
LAUNCH_1 = LaunchId("launch-1")
LAUNCH_2 = LaunchId("launch-2")
TOK_1 = FencingToken(1)
TOK_2 = FencingToken(2)
RUNTIME_1 = RuntimeId("a" * 64)
NONCE_1 = Nonce("b" * 32)
HOST_1 = HostId("host-1")
PROJECT_1 = ProjectId("proj-1")
BINDING_1 = Incarnation("bind-1")
REASON_1 = ReasonRef("kernel.test", "sample_reason")


def _claimant(
    *,
    attempt_id: AttemptId = ATT_A1,
    fencing_token: FencingToken = TOK_1,
    launch_id: LaunchId = LAUNCH_1,
) -> LaunchClaimant:
    return LaunchClaimant(
        runtime_id=RUNTIME_1,
        project_id=PROJECT_1,
        binding_gen=BINDING_1,
        acquisition_id=ACQ_1,
        attempt_id=attempt_id,
        fencing_token=fencing_token,
        launch_id=launch_id,
        runner_nonce=NONCE_1,
        host_id=HOST_1,
        boot_id=BOOT_UUID,
        pid_ns=4026531836,
        wrapper_pid=1234,
        wrapper_start_ticks=5678,
    )


def _proc_id() -> ProcessIdentity:
    return ProcessIdentity(
        host_id=HOST_1,
        boot_id=BOOT_UUID,
        pid_ns=4026531836,
        wrapper_pid=1234,
        wrapper_start_ticks=5678,
        process_group_id=1234,
        process_group_start_ticks=5678,
    )


def _gpu_spec(gpus: int = 2) -> TaskSpec:
    return TaskSpec(
        command=("python", "train.py"),
        working_directory="/workspace/run",
        lane=Lane.GPU,
        requested_gpus=gpus,
    )


def _bounded_claim() -> ActiveClaim:
    return ActiveClaim(
        claim_id="claim-1",
        attempt_id=ATT_A1,
        machine_name=MACH_A,
        acquisition_id=ACQ_1,
        fencing_token=TOK_1,
        claimed_at=T0,
        authority_mode=AuthorityMode.BOUNDED_LEASE,
        launch_state=LaunchState.CLAIMED,
        lease_expires_at=T2,
        clock_error_bound_seconds=0.5,
        clock_provider=ClockProviderKind.CHRONY,
        clock_observation_id="obs-1",
    )


def _task_record(**overrides: object) -> TaskRecord:
    defaults: dict[str, object] = {
        "task_id": TID_A,
        "revision": Revision(1),
        "created_at": T0,
        "group_name": GROUP_A,
        "group_membership_sequence": 1,
        "submission_operation_id": OP_1,
        "name": "train-run",
        "depends_on": (),
        "ready_generation": Generation(1),
        "spec": _gpu_spec(),
        "placement": TaskPlacement(mode=PlacementMode.GROUP),
        "scheduling": TaskScheduling(queue_rank=0),
        "phase": TaskPhase.QUEUED,
        "reason": None,
        "phase_changed_at": T0,
        "control": TaskControl(),
        "next_attempt_number": 1,
        "current_attempt_id": None,
        "fencing_epoch": Epoch(0),
        "active_claim": None,
    }
    defaults.update(overrides)
    return TaskRecord(**defaults)  # type: ignore[arg-type]


def _candidate() -> Candidate:
    return Candidate(
        task_id=TID_A,
        task_revision=Revision(1),
        ready_generation=Generation(1),
        lane=Lane.GPU,
        admission_role=AdmissionRole.PRIMARY,
        requested_gpus=2,
        requested_cpus=0,
        group_name=GROUP_A,
        attempt_number=1,
    )


# ---------------------------------------------------------------------------
# Exports, Dataclass Frozen+Slots, and Enum Contracts
# ---------------------------------------------------------------------------


def test_all_exported_dataclasses_are_frozen_with_slots() -> None:
    expected_exports = {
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
    }
    assert set(models.__all__) == expected_exports
    for name in models.__all__:
        obj = getattr(models, name)
        if is_dataclass(obj):
            assert obj.__dataclass_params__.frozen is True, f"{name} must be frozen=True"
            assert hasattr(obj, "__slots__"), f"{name} must use slots=True"
            assert "__dict__" not in obj.__slots__, f"{name} must not have __dict__"
    assert models.is_valid_env_key("OMP_NUM_THREADS") is True
    assert models.is_valid_env_key("1BAD") is False
    assert models.is_valid_env_key(None) is False
    assert models.is_reserved_env_key("CUDA_VISIBLE_DEVICES") is True
    assert models.is_reserved_env_key("NVIDIA_VISIBLE_DEVICES") is True
    assert models.is_reserved_env_key("QEXP_TASK_ID") is True
    assert models.is_reserved_env_key("OMP_NUM_THREADS") is False


def test_enum_contracts_and_no_orphaned_attempt_phase() -> None:
    assert [p.value for p in TaskPhase] == [
        "queued",
        "claimed",
        "starting",
        "running",
        "succeeded",
        "failed",
        "cancelled",
    ]
    assert TERMINAL_TASK_PHASES == frozenset({TaskPhase.SUCCEEDED, TaskPhase.FAILED, TaskPhase.CANCELLED})
    assert [p.value for p in AttemptPhase] == [
        "claimed",
        "starting",
        "running",
        "succeeded",
        "failed",
        "cancelled",
    ]
    assert "orphaned" not in {p.value for p in AttemptPhase}
    assert [s.value for s in LaunchState] == ["claimed", "starting", "running"]
    assert [s.value for s in GroupDispatchState] == ["active", "paused"]
    assert [s.value for s in WorkerState] == ["active", "draining", "removing"]
    assert [r.value for r in AdmissionRole] == ["primary", "borrow"]
    assert [m.value for m in AgentMode] == ["on_demand", "daemon"]
    assert [p.value for p in ExternalVramPolicy] == ["prefer-clean", "skip-busy", "ignore"]
    assert [s.value for s in DependencyGateState] == ["ready", "waiting", "blocked", "invalid"]
    assert [s.value for s in RepairScope] == ["dirty_recovery", "index_rebuild"]
    assert [o.value for o in RecoveryOutcome] == ["clean", "progressed", "deferred", "repair_required"]
    assert [r.value for r in TerminationResult] == [
        "signalled",
        "already_exited",
        "timed_out",
        "killed",
        "failed",
        "unknown",
    ]


def test_idle_job_state_public_seven_states() -> None:
    assert [s.value for s in IdleJobState] == [
        "disabled",
        "waiting",
        "running",
        "stopping",
        "backoff",
        "blocked",
        "unknown",
    ]
    assert not hasattr(IdleJobState, "blocks_training_admission")


# ---------------------------------------------------------------------------
# TaskSpec, TaskPlacement, GatherBinding, TaskScheduling
# ---------------------------------------------------------------------------


def test_task_spec_gpu_and_cpu_invariants() -> None:
    gpu = _gpu_spec(4)
    assert gpu.width == 4
    assert budget.ResourceVector is ids.ResourceVector
    assert isinstance(gpu.resources, budget.ResourceVector)
    assert gpu.resources == budget.ResourceVector(gpus=4, cpus=0)
    with pytest.raises(FrozenInstanceError):
        gpu.requested_gpus = 1  # type: ignore[misc]

    cpu = TaskSpec(
        command=["python", "-m", "worker"],  # type: ignore[arg-type]
        working_directory="/tmp",
        lane=Lane.CPU,
        requested_gpus=0,
        requested_cpus=8,
    )
    assert isinstance(cpu.command, tuple)
    assert cpu.width == 8
    assert isinstance(cpu.resources, budget.ResourceVector)
    assert cpu.resources == budget.ResourceVector(gpus=0, cpus=8)

    for kwargs in (
        {"command": (), "working_directory": "/", "lane": Lane.GPU, "requested_gpus": 1},
        {"command": ("a", "b\x00c"), "working_directory": "/", "lane": Lane.GPU, "requested_gpus": 1},
        {"command": ("a", "\ud800"), "working_directory": "/", "lane": Lane.GPU, "requested_gpus": 1},
        {"command": ("a",), "working_directory": "relative/dir", "lane": Lane.GPU, "requested_gpus": 1},
        {"command": ("a",), "working_directory": "/a\x00b", "lane": Lane.GPU, "requested_gpus": 1},
        {"command": ("a",), "working_directory": "/", "lane": Lane.GPU, "requested_gpus": 0},
        {"command": ("a",), "working_directory": "/", "lane": Lane.GPU, "requested_gpus": True},
        {"command": ("a",), "working_directory": "/", "lane": Lane.GPU, "requested_gpus": 1, "requested_cpus": 1},
        {"command": ("a",), "working_directory": "/", "lane": Lane.CPU, "requested_gpus": 1, "requested_cpus": 2},
        {"command": ("a",), "working_directory": "/", "lane": Lane.CPU, "requested_gpus": 0, "requested_cpus": None},
        {"command": ("a",), "working_directory": "/", "lane": Lane.CPU, "requested_gpus": 0, "requested_cpus": True},
        {"command": ("a",), "working_directory": "/", "lane": Lane.CPU, "requested_gpus": 0, "requested_cpus": 0},
    ):
        with pytest.raises(ValidationError):
            TaskSpec(**kwargs)  # type: ignore[arg-type]


def test_task_placement_and_scheduling_invariants() -> None:
    assert TaskPlacement(PlacementMode.GROUP).machines == ()
    assert TaskPlacement(PlacementMode.MACHINES, [MACH_A, MACH_B]).machines == (MACH_A, MACH_B)  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        TaskPlacement(PlacementMode.GROUP, (MACH_A,))
    with pytest.raises(ValidationError):
        TaskPlacement(PlacementMode.MACHINES, ())
    with pytest.raises(ValidationError):
        TaskPlacement(PlacementMode.MACHINES, (MACH_B, MACH_A))
    with pytest.raises(ValidationError):
        TaskPlacement(PlacementMode.MACHINES, (MACH_A, MACH_A))

    gather = GatherBinding(GatherId("g-1"), MACH_A, Generation(2))
    sched = TaskScheduling(queue_rank=-5, paused=True, paused_at=T0, gather=gather)
    assert sched.queue_rank == -5
    assert TaskScheduling(queue_rank=0).paused is False

    with pytest.raises(ValidationError):
        TaskScheduling(queue_rank=True)
    with pytest.raises(ValidationError):
        TaskScheduling(queue_rank=0, paused=True, paused_at=None)
    with pytest.raises(ValidationError):
        TaskScheduling(queue_rank=0, paused=False, paused_at=T0)
    with pytest.raises(ValidationError):
        TaskScheduling(queue_rank=0, paused=True, paused_at=datetime(2026, 12, 20, 12, 0, 0))


# ---------------------------------------------------------------------------
# ActiveClaim (all 4 hard constructor invariants)
# ---------------------------------------------------------------------------


def test_active_claim_four_hard_invariants() -> None:
    assert len(fields(ActiveClaim)) == 18

    bounded = _bounded_claim()
    assert bounded.authority_mode is AuthorityMode.BOUNDED_LEASE

    holder_running = ActiveClaim(
        claim_id="claim-2",
        attempt_id=ATT_A1,
        machine_name=MACH_A,
        acquisition_id=ACQ_1,
        fencing_token=TOK_1,
        claimed_at=T0,
        authority_mode=AuthorityMode.HOLDER_BOUND,
        launch_state=LaunchState.RUNNING,
        launch_id=LAUNCH_1,
        launch_consumed=True,
        launch_claimant=_claimant(),
        launch_authorized_at=T1,
    )
    assert holder_running.launch_consumed is True

    # Invariant 1: BOUNDED_LEASE + STARTING rejected; missing clock field rejected.
    with pytest.raises(InvariantViolationError):
        ActiveClaim(
            claim_id="claim-bad-1",
            attempt_id=ATT_A1,
            machine_name=MACH_A,
            acquisition_id=ACQ_1,
            fencing_token=TOK_1,
            claimed_at=T0,
            authority_mode=AuthorityMode.BOUNDED_LEASE,
            launch_state=LaunchState.STARTING,
            launch_id=LAUNCH_1,
            launch_authorized_at=T1,
            lease_expires_at=T2,
            clock_error_bound_seconds=0.5,
            clock_provider=ClockProviderKind.CHRONY,
            clock_observation_id="obs-1",
        )
    with pytest.raises(InvariantViolationError):
        ActiveClaim(
            claim_id="claim-bad-2",
            attempt_id=ATT_A1,
            machine_name=MACH_A,
            acquisition_id=ACQ_1,
            fencing_token=TOK_1,
            claimed_at=T0,
            authority_mode=AuthorityMode.BOUNDED_LEASE,
            launch_state=LaunchState.CLAIMED,
            lease_expires_at=T2,
            clock_error_bound_seconds=0.5,
            clock_provider=ClockProviderKind.CHRONY,
            clock_observation_id=None,
        )

    # Invariant 2: HOLDER_BOUND with any lease/clock field rejected.
    with pytest.raises(InvariantViolationError):
        ActiveClaim(
            claim_id="claim-bad-3",
            attempt_id=ATT_A1,
            machine_name=MACH_A,
            acquisition_id=ACQ_1,
            fencing_token=TOK_1,
            claimed_at=T0,
            authority_mode=AuthorityMode.HOLDER_BOUND,
            launch_state=LaunchState.CLAIMED,
            lease_expires_at=T2,
        )

    # Invariant 3: STARTING/RUNNING missing launch_id or launch_authorized_at rejected.
    with pytest.raises(InvariantViolationError):
        ActiveClaim(
            claim_id="claim-bad-4",
            attempt_id=ATT_A1,
            machine_name=MACH_A,
            acquisition_id=ACQ_1,
            fencing_token=TOK_1,
            claimed_at=T0,
            authority_mode=AuthorityMode.HOLDER_BOUND,
            launch_state=LaunchState.STARTING,
            launch_id=None,
            launch_authorized_at=T1,
        )
    with pytest.raises(InvariantViolationError):
        ActiveClaim(
            claim_id="claim-bad-5",
            attempt_id=ATT_A1,
            machine_name=MACH_A,
            acquisition_id=ACQ_1,
            fencing_token=TOK_1,
            claimed_at=T0,
            authority_mode=AuthorityMode.HOLDER_BOUND,
            launch_state=LaunchState.RUNNING,
            launch_id=LAUNCH_1,
            launch_authorized_at=None,
        )

    # Invariant 4: launch_consumed=True requires claimant matching (attempt_id, fencing_token, launch_id).
    with pytest.raises(InvariantViolationError):
        ActiveClaim(
            claim_id="claim-bad-6",
            attempt_id=ATT_A1,
            machine_name=MACH_A,
            acquisition_id=ACQ_1,
            fencing_token=TOK_1,
            claimed_at=T0,
            authority_mode=AuthorityMode.HOLDER_BOUND,
            launch_state=LaunchState.STARTING,
            launch_id=LAUNCH_1,
            launch_consumed=True,
            launch_claimant=None,
            launch_authorized_at=T1,
        )
    for bad_claimant in (
        _claimant(attempt_id=ATT_B1),
        _claimant(fencing_token=TOK_2),
        _claimant(launch_id=LAUNCH_2),
    ):
        with pytest.raises(InvariantViolationError):
            ActiveClaim(
                claim_id="claim-bad-7",
                attempt_id=ATT_A1,
                machine_name=MACH_A,
                acquisition_id=ACQ_1,
                fencing_token=TOK_1,
                claimed_at=T0,
                authority_mode=AuthorityMode.HOLDER_BOUND,
                launch_state=LaunchState.STARTING,
                launch_id=LAUNCH_1,
                launch_consumed=True,
                launch_claimant=bad_claimant,
                launch_authorized_at=T1,
            )

    # Non-UTC timestamp and non-finite bound rejected.
    with pytest.raises(ValidationError):
        ActiveClaim(
            claim_id="claim-bad-8",
            attempt_id=ATT_A1,
            machine_name=MACH_A,
            acquisition_id=ACQ_1,
            fencing_token=TOK_1,
            claimed_at=datetime(2026, 12, 20, 12, 0, 0),
            authority_mode=AuthorityMode.HOLDER_BOUND,
            launch_state=LaunchState.CLAIMED,
        )
    with pytest.raises(ValidationError):
        ActiveClaim(
            claim_id="claim-bad-9",
            attempt_id=ATT_A1,
            machine_name=MACH_A,
            acquisition_id=ACQ_1,
            fencing_token=TOK_1,
            claimed_at=T0,
            authority_mode=AuthorityMode.BOUNDED_LEASE,
            launch_state=LaunchState.CLAIMED,
            lease_expires_at=T2,
            clock_error_bound_seconds=float("nan"),
            clock_provider=ClockProviderKind.CHRONY,
            clock_observation_id="obs-1",
        )


# ---------------------------------------------------------------------------
# TaskRecord and AttemptRecord
# ---------------------------------------------------------------------------


def test_task_record_invariants() -> None:
    task = _task_record(depends_on=[TID_B, TID_C])
    assert task.depends_on == (TID_B, TID_C)

    claimed = _task_record(
        phase=TaskPhase.CLAIMED,
        current_attempt_id=ATT_A1,
        fencing_epoch=Epoch(1),
        active_claim=_bounded_claim(),
    )
    assert claimed.active_claim is not None

    # Non-UTC created_at
    with pytest.raises(ValidationError):
        _task_record(created_at=datetime(2026, 12, 20, 12, 0, 0))
    # phase_changed_at < created_at
    with pytest.raises(InvariantViolationError):
        _task_record(created_at=T1, phase_changed_at=T0)
    # Self-dependency and unsorted/duplicate dependencies
    with pytest.raises(ValidationError):
        _task_record(depends_on=(TID_A,))
    with pytest.raises(ValidationError):
        _task_record(depends_on=(TID_C, TID_B))
    with pytest.raises(ValidationError):
        _task_record(depends_on=(TID_B, TID_B))
    # Groupless Task with GROUP placement
    with pytest.raises(ValidationError):
        _task_record(group_name=None, placement=TaskPlacement(PlacementMode.GROUP))
    # Terminal Task with active_claim or current_attempt_id
    with pytest.raises(InvariantViolationError):
        _task_record(
            phase=TaskPhase.SUCCEEDED,
            current_attempt_id=ATT_A1,
            fencing_epoch=Epoch(1),
            active_claim=_bounded_claim(),
        )
    with pytest.raises(InvariantViolationError):
        _task_record(phase=TaskPhase.FAILED, current_attempt_id=ATT_A1)
    # Fencing epoch mismatch
    with pytest.raises(InvariantViolationError):
        _task_record(
            phase=TaskPhase.CLAIMED,
            current_attempt_id=ATT_A1,
            fencing_epoch=Epoch(9),
            active_claim=_bounded_claim(),
        )
    # current_attempt_id mismatch
    with pytest.raises(InvariantViolationError):
        _task_record(
            phase=TaskPhase.CLAIMED,
            current_attempt_id=None,
            fencing_epoch=Epoch(1),
            active_claim=_bounded_claim(),
        )


def test_attempt_record_invariants() -> None:
    running = AttemptRecord(
        attempt_id=ATT_A1,
        phase=AttemptPhase.RUNNING,
        machine_name=MACH_A,
        lane=Lane.GPU,
        assigned_gpus=(0, 1),
        assigned_cpus=None,
        acquisition_id=ACQ_1,
        current_fencing_token=TOK_2,
        token_history=(TOK_1, TOK_2),
        authority_mode=AuthorityMode.HOLDER_BOUND,
        launch_id=LAUNCH_1,
        launch_claimant=_claimant(fencing_token=TOK_2),
        process_identity=_proc_id(),
    )
    assert running.token_history == (TOK_1, TOK_2)

    terminal = AttemptRecord(
        attempt_id=ATT_A1,
        phase=AttemptPhase.SUCCEEDED,
        machine_name=MACH_A,
        lane=Lane.CPU,
        assigned_gpus=(),
        assigned_cpus=4,
        acquisition_id=ACQ_1,
        current_fencing_token=TOK_1,
        token_history=(TOK_1,),
        authority_mode=None,
        termination_result=TerminationResult.ALREADY_EXITED,
        exit_code=0,
    )
    assert terminal.authority_mode is None

    # RUNNING without process_identity
    with pytest.raises(InvariantViolationError):
        AttemptRecord(
            attempt_id=ATT_A1,
            phase=AttemptPhase.RUNNING,
            machine_name=MACH_A,
            lane=Lane.GPU,
            assigned_gpus=(0,),
            assigned_cpus=None,
            acquisition_id=ACQ_1,
            current_fencing_token=TOK_1,
            token_history=(TOK_1,),
            authority_mode=AuthorityMode.HOLDER_BOUND,
            process_identity=None,
        )
    # STARTING with BOUNDED_LEASE
    with pytest.raises(InvariantViolationError):
        AttemptRecord(
            attempt_id=ATT_A1,
            phase=AttemptPhase.STARTING,
            machine_name=MACH_A,
            lane=Lane.GPU,
            assigned_gpus=(0,),
            assigned_cpus=None,
            acquisition_id=ACQ_1,
            current_fencing_token=TOK_1,
            token_history=(TOK_1,),
            authority_mode=AuthorityMode.BOUNDED_LEASE,
        )
    # Non-terminal with authority_mode=None
    with pytest.raises(InvariantViolationError):
        AttemptRecord(
            attempt_id=ATT_A1,
            phase=AttemptPhase.CLAIMED,
            machine_name=MACH_A,
            lane=Lane.GPU,
            assigned_gpus=(0,),
            assigned_cpus=None,
            acquisition_id=ACQ_1,
            current_fencing_token=TOK_1,
            token_history=(TOK_1,),
            authority_mode=None,
        )
    # Non-monotonic token_history & tail mismatch
    with pytest.raises(InvariantViolationError):
        AttemptRecord(
            attempt_id=ATT_A1,
            phase=AttemptPhase.CLAIMED,
            machine_name=MACH_A,
            lane=Lane.GPU,
            assigned_gpus=(0,),
            assigned_cpus=None,
            acquisition_id=ACQ_1,
            current_fencing_token=TOK_2,
            token_history=(TOK_2, TOK_1),
            authority_mode=AuthorityMode.HOLDER_BOUND,
        )
    with pytest.raises(InvariantViolationError):
        AttemptRecord(
            attempt_id=ATT_A1,
            phase=AttemptPhase.CLAIMED,
            machine_name=MACH_A,
            lane=Lane.GPU,
            assigned_gpus=(0,),
            assigned_cpus=None,
            acquisition_id=ACQ_1,
            current_fencing_token=TOK_2,
            token_history=(TOK_1,),
            authority_mode=AuthorityMode.HOLDER_BOUND,
        )


# ---------------------------------------------------------------------------
# GroupRecord, MachinePolicy, MachineView, and Mutation Resistance
# ---------------------------------------------------------------------------


def test_group_record_and_mapping_proxy_immutability() -> None:
    worker = WorkerMember(
        machine_name=MACH_A,
        state=WorkerState.ACTIVE,
        scheduling_role=AdmissionRole.PRIMARY,
        gpu_limit_gpus=4,
        state_epoch=Epoch(1),
    )
    raw_workers = {MACH_A: worker}
    barrier = CancellationBarrier(obligation_id=OP_1, high_watermark=10, terminate_running=True)
    pending = PendingSubmissionCommit(operation_id=OP_1, seq_start=1, seq_end=5)
    group = GroupRecord(
        name=GROUP_A,
        revision=Revision(2),
        creation_operation_id=OP_1,
        dispatch_state=GroupDispatchState.ACTIVE,
        dispatch_epoch=Epoch(1),
        worker_set_epoch=Epoch(2),
        next_membership_sequence=6,
        pending_submission=pending,
        workers=raw_workers,
        cancellation_barriers=(barrier,),
    )
    raw_workers.clear()
    assert MACH_A in group.workers
    assert isinstance(group.workers, MappingProxyType)
    with pytest.raises(TypeError):
        group.workers[MACH_B] = worker  # type: ignore[index]

    with pytest.raises(InvariantViolationError):
        GroupRecord(
            name=GROUP_A,
            revision=Revision(1),
            creation_operation_id=None,
            dispatch_state=GroupDispatchState.ACTIVE,
            dispatch_epoch=Epoch(0),
            worker_set_epoch=Epoch(0),
            next_membership_sequence=1,
            pending_submission=None,
            workers={MACH_B: worker},
        )


def test_machine_policy_and_machine_view() -> None:
    assert MachinePolicy.for_mode(AgentMode.ON_DEMAND).exit_when_idle is True
    assert MachinePolicy.for_mode(AgentMode.DAEMON).exit_when_idle is False

    raw_usage = {GROUP_A: 2}
    mv = MachineView(
        machine_name=MACH_A,
        visible_gpus=(0, 1, 2, 3),
        draining_gpus=(3,),
        reserved_gpus=(0,),
        external_busy_gpus=(2,),
        external_vram_policy=ExternalVramPolicy.SKIP_BUSY,
        unreserved_gpu_capacity=2,
        unreserved_cpu_capacity=16,
        group_gpu_usage=raw_usage,
        provisional_offer_deducted=True,
        provisional_offer_task_id=TID_A,
        provisional_offer_gpus=1,
        snapshot_generation=BINDING_1,
    )
    raw_usage[GROUP_B] = 99
    assert isinstance(mv.group_gpu_usage, MappingProxyType)
    assert GROUP_B not in mv.group_gpu_usage
    with pytest.raises(TypeError):
        mv.group_gpu_usage[GROUP_B] = 1  # type: ignore[index]

    with pytest.raises(ValidationError):
        MachineView(machine_name=MACH_A, visible_gpus=(1, 0))
    with pytest.raises(ValidationError):
        MachineView(machine_name=MACH_A, visible_gpus=(0, 0))
    with pytest.raises(ValidationError):
        MachineView(machine_name=MACH_A, group_gpu_usage={GROUP_A: -1})
    with pytest.raises(InvariantViolationError):
        MachineView(machine_name=MACH_A, provisional_offer_deducted=True, provisional_offer_gpus=1)
    with pytest.raises(InvariantViolationError):
        MachineView(machine_name=MACH_A, provisional_offer_deducted=False, provisional_offer_gpus=1)


# ---------------------------------------------------------------------------
# SelectionOutcome (all 6 variants), BucketAddress, DependencyGate
# ---------------------------------------------------------------------------


def test_selection_context_and_all_six_outcomes() -> None:
    ctx = SelectionContext(
        machine_name=MACH_A,
        lane=Lane.GPU,
        admission_role=AdmissionRole.PRIMARY,
        binding_generation=BINDING_1,
        free_capacity=4,
        group_gpu_usage={GROUP_A: 2},
    )
    assert isinstance(ctx.group_gpu_usage, MappingProxyType)

    raw_evidence = {"bucket": "pool.gpu.2"}
    raw_cont = {"page": 2}
    outcomes = (
        Selected(candidate=_candidate(), queue_evidence=raw_evidence),
        Exhausted(),
        BudgetExhausted(next_continuation=raw_cont),
        NoFreeCapacity(),
        RepairRequired(scope=RepairScope.INDEX_REBUILD, detail="missing page"),
        Unresolved(reason=REASON_1),
    )
    raw_evidence["bucket"] = "mutated"
    raw_cont["page"] = 999
    assert outcomes[0].queue_evidence["bucket"] == "pool.gpu.2"
    assert isinstance(outcomes[0].queue_evidence, MappingProxyType)
    assert outcomes[2].next_continuation["page"] == 2
    assert isinstance(outcomes[2].next_continuation, MappingProxyType)

    # Deep recursive freezing across nested containers (P1 #12).
    nested_items = ["a", {"inner": [1, 2]}]
    nested_tags = {"t1"}
    raw_nested_cont = {"items": nested_items, "tags": nested_tags}
    budget_ex = BudgetExhausted(next_continuation=raw_nested_cont)
    nested_items.append("mutated")
    nested_items[1]["inner"].append(3)  # type: ignore[union-attr]
    nested_tags.add("mutated")
    raw_nested_cont["extra"] = "bad"
    assert "extra" not in budget_ex.next_continuation
    assert budget_ex.next_continuation["items"] == ("a", {"inner": (1, 2)})
    assert isinstance(budget_ex.next_continuation["items"], tuple)
    assert not hasattr(budget_ex.next_continuation["items"], "append")
    assert isinstance(budget_ex.next_continuation["items"][1], MappingProxyType)
    assert isinstance(budget_ex.next_continuation["items"][1]["inner"], tuple)
    assert isinstance(budget_ex.next_continuation["tags"], frozenset)
    assert budget_ex.next_continuation["tags"] == frozenset({"t1"})

    nested_ev = {"nested": [10, 20]}
    selected = Selected(candidate=_candidate(), queue_evidence=nested_ev)
    nested_ev["nested"].append(30)
    assert selected.queue_evidence["nested"] == (10, 20)

    # Unsupported mutable payloads rejected.
    class _MutableObj:
        pass

    for bad_payload in ({"b": bytearray(b"x")}, {"obj": _MutableObj()}):
        with pytest.raises(ValidationError):
            BudgetExhausted(next_continuation=bad_payload)


def test_bucket_address_and_dependency_gate() -> None:
    addr = BucketAddress(
        owner_key="group.exp-a",
        eligibility_key="subset.0123456789ab",
        lane=Lane.GPU,
        width=2,
        subset_machines=(MACH_A, MACH_B),
    )
    assert addr.bucket_name == "subset.0123456789ab.gpu.2"
    assert addr.bucket_key == "group.exp-a/subset.0123456789ab.gpu.2"
    assert addr.lock_id == "group.exp-a__subset.0123456789ab.gpu.2"

    with pytest.raises(ValidationError):
        BucketAddress("group.exp-a", "pool", Lane.GPU, 0)
    with pytest.raises(ValidationError):
        BucketAddress("group.exp-a", "pool", Lane.GPU, 2, subset_machines=(MACH_B, MACH_A))

    ready = DependencyGate(DependencyGateState.READY)
    waiting = DependencyGate(DependencyGateState.WAITING, reasons=(REASON_1,))
    assert ready.is_ready is True
    assert waiting.is_ready is False


# ---------------------------------------------------------------------------
# TaskEnvSpec
# ---------------------------------------------------------------------------


def test_task_env_spec_validation_and_limits() -> None:
    raw = {"Z_KEY": "2", "A_KEY": "1"}
    env = TaskEnvSpec(inherit_mode="auto", explicit_env=raw)
    raw["NEW_KEY"] = "3"
    assert list(env.explicit_env.keys()) == ["A_KEY", "Z_KEY"]
    assert isinstance(env.explicit_env, MappingProxyType)
    with pytest.raises(TypeError):
        env.explicit_env["X"] = "1"  # type: ignore[index]

    # Reserved keys
    for reserved in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "QEXP_LAUNCH_ID", "QEXP_FOO"):
        with pytest.raises(ValidationError):
            TaskEnvSpec(explicit_env={reserved: "0"})

    # Invalid key syntax, NUL, lone surrogate, invalid inherit_mode
    for bad_key in ("", "1ABC", "BAD-KEY", "BAD KEY", "A" * 129):
        with pytest.raises(ValidationError):
            TaskEnvSpec(explicit_env={bad_key: "v"})
    with pytest.raises(ValidationError):
        TaskEnvSpec(explicit_env={"OK": "a\x00b"})
    with pytest.raises(ValidationError):
        TaskEnvSpec(explicit_env={"OK": "\ud800"})
    with pytest.raises(ValidationError):
        TaskEnvSpec(inherit_mode="invalid")  # type: ignore[arg-type]

    # Exact MAX_ENV_KEYS (128 ok, 129 rejected)
    assert len(TaskEnvSpec(explicit_env={f"K{i}": "v" for i in range(ProtocolBounds.MAX_ENV_KEYS)}).explicit_env) == 128
    with pytest.raises(ValidationError):
        TaskEnvSpec(explicit_env={f"K{i}": "v" for i in range(ProtocolBounds.MAX_ENV_KEYS + 1)})

    # Exact MAX_ENV_VALUE_BYTES (16384 ok, 16385 rejected)
    TaskEnvSpec(explicit_env={"K": "a" * ProtocolBounds.MAX_ENV_VALUE_BYTES})
    with pytest.raises(ValidationError):
        TaskEnvSpec(explicit_env={"K": "a" * (ProtocolBounds.MAX_ENV_VALUE_BYTES + 1)})

    # Exact MAX_ENV_TOTAL_BYTES (65536 ok, 65537 rejected)
    exact_payload = {
        "K0": "a" * (16 * 1024 - 2),
        "K1": "a" * (16 * 1024 - 2),
        "K2": "a" * (16 * 1024 - 2),
        "K3": "a" * (16 * 1024 - 2),
    }
    TaskEnvSpec(explicit_env=exact_payload)
    overflow_payload = dict(exact_payload)
    overflow_payload["K3"] = overflow_payload["K3"] + "a"
    with pytest.raises(ValidationError):
        TaskEnvSpec(explicit_env=overflow_payload)
