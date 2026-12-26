"""Integration tests for ``qexp_v2.project.registration`` (Wave 1 G1-P08)."""

from __future__ import annotations

import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest

from qqtools.plugins.qexp.kernel import (
    BootId,
    CapabilityDeniedError,
    ClockObservation,
    ClockProviderKind,
    ConflictError,
    Epoch,
    FailClosedError,
    HostId,
    Incarnation,
    MachineName,
    OperationId,
    PrincipalKind,
    Revision,
    RuntimeId,
    TaskId,
    ValidationError,
    VerifiedActor,
    WorkBudget,
    WorkBudgetPolicy,
)
from qqtools.plugins.qexp.project.format import initialize_shared_root
from qqtools.plugins.qexp.project.layout import (
    MACHINE_STATE_AGENT_MAX_BYTES,
    MACHINE_STATE_GPU_MAX_BYTES,
    MACHINE_STATE_SUMMARY_MAX_BYTES,
    ProjectLayout,
)
from qqtools.plugins.qexp.project.locks import ProjectLockManager
from qqtools.plugins.qexp.project.registration import (
    MachineSnapshotRequest,
    RegisterMachineRequest,
    RegistrationRenewRequest,
    RegistrationStore,
    RetireMachineRequest,
    SharedRegistrationLockRank,
    SuccessorPrecheckRequest,
)
from qqtools.plugins.qexp.storage import (
    CellReadPresent,
    DurableStore,
    LockOrderViolationError,
    MutationFence,
    MutationFenceError,
    ReadOnlyViolationError,
    RecordSizeError,
    StagingArea,
    SymlinkRejectedError,
    VersionedCasCell,
    read_only_guard,
)

_T0 = datetime(2026, 12, 21, 10, 0, 0, tzinfo=timezone.utc)
_T1 = _T0 + timedelta(minutes=1)
_T2 = _T0 + timedelta(minutes=2)
_T3 = _T0 + timedelta(minutes=10)
_RT1 = RuntimeId("a" * 64)
_RT2 = RuntimeId("b" * 64)
_GEN1 = Incarnation("gen-1-" + "1" * 16)
_GEN2 = Incarnation("gen-2-" + "2" * 16)
_GEN3 = Incarnation("gen-3-" + "3" * 16)
_MACHINE = MachineName("gpu-01")
_HOST = HostId("host-node-01")
_BOOT = BootId(str(uuid4()))


def _cli_actor() -> VerifiedActor:
    return VerifiedActor.for_principal(PrincipalKind.CLI, machine_name=_MACHINE)


def _agent_actor(runtime_id: RuntimeId = _RT1, generation: Incarnation = _GEN1) -> VerifiedActor:
    return VerifiedActor.for_principal(
        PrincipalKind.LIVE_AGENT,
        machine_name=_MACHINE,
        runtime_id=runtime_id,
        executor_epoch=Epoch(1),
        registration_generation=generation,
    )


def _clock(obs_id: str = "obs-01", at: datetime = _T0) -> ClockObservation:
    return ClockObservation(
        observation_id=obs_id,
        provider=ClockProviderKind.CHRONY,
        observed_at=at,
        monotonic_observed_at=time.monotonic(),
        boot_id=_BOOT,
        lower_error_seconds=0.001,
        upper_error_seconds=0.001,
        max_drift_rate=1e-5,
        provider_margin_seconds=0.001,
    )


def _init(tmp_path: Path) -> tuple[ProjectLayout, DurableStore, ProjectLockManager, RegistrationStore]:
    storage = DurableStore()
    root = tmp_path / "proj" / ".qexp"
    initialize_shared_root(root, storage=storage, created_at=_T0)
    layout = ProjectLayout(root)
    locks = ProjectLockManager(layout)
    reg = RegistrationStore(layout, storage=storage, locks=locks)
    return layout, storage, locks, reg


def _deny_fence(root: Path, calls: list[str]) -> MutationFence:
    def _deny() -> None:
        calls.append("denied")
        raise MutationFenceError("fence_denied")

    return MutationFence(root=root, before_write=_deny)


def test_lock_ranks_and_aa03_symlink_canonicalization(tmp_path: Path) -> None:
    assert list(SharedRegistrationLockRank) == [
        SharedRegistrationLockRank.REGISTRATIONS,
        SharedRegistrationLockRank.MACHINE,
    ]
    assert SharedRegistrationLockRank.REGISTRATIONS.value == 66
    assert SharedRegistrationLockRank.MACHINE.value == 67

    layout, _storage, locks, reg = _init(tmp_path)
    actor = _cli_actor()

    # Symlink pointing to real shared root must be hard-rejected (AA-03).
    sym_root = tmp_path / "proj-link"
    os.symlink(layout.shared_root, sym_root)
    with pytest.raises(SymlinkRejectedError):
        reg.register_machine(
            RegisterMachineRequest(
                machine_name=_MACHINE,
                runtime_id=_RT1,
                shared_root=sym_root,
                host_id=_HOST,
                registration_generation=_GEN1,
                now_utc=_T0,
            ),
            actor=actor,
        )
    assert not layout.machine_record_file(_MACHINE).exists()
    locks.assert_stack_empty()

    # Parent traversal '..' must be rejected.
    traversal_root = layout.shared_root / ".." / ".qexp"
    with pytest.raises(ValidationError):
        reg.register_machine(
            RegisterMachineRequest(
                machine_name=_MACHINE,
                runtime_id=_RT1,
                shared_root=traversal_root,
                registration_generation=_GEN1,
                now_utc=_T0,
            ),
            actor=actor,
        )

    # Canonical shared root succeeds and persists zero-symlink path in both files.
    other_root = tmp_path / "other" / ".qexp"
    with pytest.raises(ConflictError):
        reg.register_machine(
            RegisterMachineRequest(
                machine_name=_MACHINE,
                runtime_id=_RT1,
                shared_root=other_root,
                registration_generation=_GEN1,
                now_utc=_T0,
            ),
            actor=actor,
        )

    record = reg.register_machine(
        RegisterMachineRequest(
            machine_name=_MACHINE,
            runtime_id=_RT1,
            shared_root=layout.shared_root,
            host_id=_HOST,
            registration_generation=_GEN1,
            lease_ttl_seconds=120.0,
            now_utc=_T0,
        ),
        actor=actor,
    )
    assert type(record.registration_generation) is Incarnation
    assert record.registration_generation == _GEN1
    assert record.status == "eligible"
    assert record.canonical_shared_root == os.fspath(layout.shared_root)
    assert record.rev == Revision(1)
    assert record.lease_expires_at is not None

    decl = reg.read_machine_record(_MACHINE)
    assert decl is not None
    assert decl.canonical_shared_root == os.fspath(layout.shared_root)
    assert decl.host_id == _HOST
    assert decl.runtime_id == _RT1
    locks.assert_stack_empty()


def test_generation_lifecycle_retired_and_superseded_reject_renew(tmp_path: Path) -> None:
    layout, _storage, locks, reg = _init(tmp_path)
    actor = _agent_actor()

    # Initial eligible registration and ordinary renew.
    r1 = reg.register_machine(
        RegisterMachineRequest(
            machine_name=_MACHINE,
            runtime_id=_RT1,
            shared_root=layout.shared_root,
            registration_generation=_GEN1,
            lease_ttl_seconds=60.0,
            now_utc=_T0,
        ),
        actor=actor,
    )
    assert r1.rev == Revision(1)

    renewed = reg.validate_and_renew_registration(
        RegistrationRenewRequest(
            machine_name=_MACHINE,
            runtime_id=_RT1,
            registration_generation=_GEN1,
            lease_ttl_seconds=10.0,
            now_utc=_T1,
        ),
        actor=actor,
    )
    assert renewed.status == "renewed"
    assert renewed.record is not None
    assert renewed.record.rev == Revision(2)
    assert renewed.record.last_renewed_at == "2026-12-21T10:01:00Z"

    # Mismatch checks do not mutate.
    mismatch_rt = reg.validate_and_renew_registration(
        RegistrationRenewRequest(machine_name=_MACHINE, runtime_id=_RT2, registration_generation=_GEN1, now_utc=_T1),
        actor=actor,
    )
    assert mismatch_rt.status == "runtime_mismatch"
    mismatch_gen = reg.validate_and_renew_registration(
        RegistrationRenewRequest(machine_name=_MACHINE, runtime_id=_RT1, registration_generation=_GEN2, now_utc=_T1),
        actor=actor,
    )
    assert mismatch_gen.status == "generation_mismatch"

    # Explicit conflict without supersede_existing or reservation.
    with pytest.raises(ConflictError):
        reg.register_machine(
            RegisterMachineRequest(
                machine_name=_MACHINE,
                runtime_id=_RT2,
                shared_root=layout.shared_root,
                registration_generation=_GEN2,
                now_utc=_T1,
            ),
            actor=actor,
        )

    # Retire gen1 -> ordinary renew MUST be rejected and never resurrect.
    # (First renew with short TTL so lease expires at _T2 > _T1 + 10s.)
    reg.validate_and_renew_registration(
        RegistrationRenewRequest(
            machine_name=_MACHINE,
            runtime_id=_RT1,
            registration_generation=_GEN1,
            lease_ttl_seconds=10.0,
            now_utc=_T1,
        ),
        actor=actor,
    )
    retired = reg.retire_machine(
        RetireMachineRequest(machine_name=_MACHINE, expected_generation=_GEN1, reason="decommissioned", now_utc=_T2),
        reclaimer_clock=_clock(),
        actor=actor,
    )
    assert retired.status == "retired"
    assert retired.retired_at == "2026-12-21T10:02:00Z"
    assert retired.lease_expires_at is None
    # Idempotent retire returns same record.
    assert (
        reg.retire_machine(
            RetireMachineRequest(machine_name=_MACHINE, expected_generation=_GEN1, reason="again", now_utc=_T2),
            reclaimer_clock=_clock(),
            actor=actor,
        ).rev
        == retired.rev
    )
    for validate_only in (True, False):
        out = reg.validate_and_renew_registration(
            RegistrationRenewRequest(
                machine_name=_MACHINE,
                runtime_id=_RT1,
                registration_generation=_GEN1,
                validate_only=validate_only,
                now_utc=_T2,
            ),
            actor=actor,
        )
        assert out.status == "retired"

    # Reusing retired generation is forbidden.
    with pytest.raises(ConflictError):
        reg.register_machine(
            RegisterMachineRequest(
                machine_name=_MACHINE,
                runtime_id=_RT1,
                shared_root=layout.shared_root,
                registration_generation=_GEN1,
                now_utc=_T2,
            ),
            actor=actor,
        )

    # Explicit new generation gen2 installs cleanly.
    r2 = reg.register_machine(
        RegisterMachineRequest(
            machine_name=_MACHINE,
            runtime_id=_RT2,
            shared_root=layout.shared_root,
            registration_generation=_GEN2,
            now_utc=_T2,
        ),
        actor=actor,
    )
    assert r2.status == "eligible"
    assert r2.registration_generation == _GEN2

    # Explicit eligible -> superseded transition rejects renew.
    sup = reg.supersede_registration(
        _MACHINE,
        expected_generation=_GEN2,
        superseded_by_generation=_GEN3,
        now_utc=_T2,
        actor=actor,
    )
    assert sup.status == "superseded"
    assert sup.superseded_by_generation == _GEN3
    for validate_only in (True, False):
        out = reg.validate_and_renew_registration(
            RegistrationRenewRequest(
                machine_name=_MACHINE,
                runtime_id=_RT2,
                registration_generation=_GEN2,
                validate_only=validate_only,
                now_utc=_T2,
            ),
            actor=actor,
        )
        assert out.status == "superseded"

    # register_machine(gen3) succeeds after superseded, and supersede_existing records history.
    r3 = reg.register_machine(
        RegisterMachineRequest(
            machine_name=_MACHINE,
            runtime_id=_RT1,
            shared_root=layout.shared_root,
            registration_generation=_GEN3,
            lease_ttl_seconds=10.0,
            now_utc=_T2,
        ),
        actor=actor,
    )
    assert r3.status == "eligible"
    assert r3.registration_generation == _GEN3

    r4_gen = Incarnation("gen-4-" + "4" * 16)
    r4 = reg.register_machine(
        RegisterMachineRequest(
            machine_name=_MACHINE,
            runtime_id=_RT2,
            shared_root=layout.shared_root,
            registration_generation=r4_gen,
            supersede_existing=True,
            now_utc=_T3,
        ),
        actor=actor,
    )
    assert r4.status == "eligible"
    assert r4.rev == Revision(r3.rev.value + 2)
    cell = VersionedCasCell(
        layout.machine_registration_dir(_MACHINE),
        StagingArea(layout.tmp_dir, "test", "reg"),
        max_bytes=8192,
    )
    sup_hist = cell.read_version(r3.rev.value + 1, ensure_durable=False)
    assert isinstance(sup_hist, CellReadPresent)
    assert sup_hist.snapshot.payload["status"] == "superseded"
    assert sup_hist.snapshot.payload["superseded_by_generation"] == r4_gen.value
    locks.assert_stack_empty()


def test_reservation_mutual_exclusion_and_release(tmp_path: Path) -> None:
    layout, _storage, locks, reg = _init(tmp_path)
    actor = _cli_actor()
    res_id = OperationId("res-001")
    wrong_res_id = OperationId("res-wrong")

    reg.register_machine(
        RegisterMachineRequest(
            machine_name=_MACHINE,
            runtime_id=_RT1,
            shared_root=layout.shared_root,
            registration_generation=_GEN1,
            now_utc=_T0,
        ),
        actor=actor,
    )

    reservation = reg.reserve_registration(
        _MACHINE,
        reservation_id=res_id,
        reserved_for_runtime_id=_RT2,
        previous_generation=_GEN1,
        ttl_seconds=120.0,
        now_utc=_T0,
        actor=actor,
    )
    assert reservation.reservation_id == res_id
    assert reg.read_reservation(_MACHINE) == reservation

    # Foreign runtime is blocked while reservation is active.
    with pytest.raises(ConflictError):
        reg.register_machine(
            RegisterMachineRequest(
                machine_name=_MACHINE,
                runtime_id=_RT1,
                shared_root=layout.shared_root,
                registration_generation=_GEN2,
                supersede_existing=True,
                now_utc=_T1,
            ),
            actor=actor,
        )

    # Matching runtime with wrong reservation_id is blocked.
    with pytest.raises(ConflictError):
        reg.register_machine(
            RegisterMachineRequest(
                machine_name=_MACHINE,
                runtime_id=_RT2,
                shared_root=layout.shared_root,
                registration_generation=_GEN2,
                reservation_id=wrong_res_id,
                now_utc=_T1,
            ),
            actor=actor,
        )

    # Matching runtime_id + reservation_id succeeds and consumes the reservation.
    replaced = reg.register_machine(
        RegisterMachineRequest(
            machine_name=_MACHINE,
            runtime_id=_RT2,
            shared_root=layout.shared_root,
            registration_generation=_GEN2,
            reservation_id=res_id,
            lease_ttl_seconds=10.0,
            now_utc=_T1,
        ),
        actor=actor,
    )
    assert replaced.runtime_id == _RT2
    assert replaced.registration_generation == _GEN2
    assert reg.read_reservation(_MACHINE) is None

    # Explicit release flow and expired reservation cleanup.
    res_id_2 = OperationId("res-002")
    reg.reserve_registration(
        _MACHINE,
        reservation_id=res_id_2,
        reserved_for_runtime_id=_RT1,
        ttl_seconds=60.0,
        now_utc=_T1,
        actor=actor,
    )
    with pytest.raises(ConflictError):
        reg.release_reservation(_MACHINE, reservation_id=wrong_res_id, actor=actor)
    assert reg.release_reservation(_MACHINE, reservation_id=res_id_2, actor=actor) is True
    assert reg.release_reservation(_MACHINE, reservation_id=res_id_2, actor=actor) is False

    # Expired reservation no longer blocks foreign runtime.
    reg.reserve_registration(
        _MACHINE,
        reservation_id=OperationId("res-003"),
        reserved_for_runtime_id=_RT1,
        ttl_seconds=60.0,
        now_utc=_T1,
        actor=actor,
    )
    r3 = reg.register_machine(
        RegisterMachineRequest(
            machine_name=_MACHINE,
            runtime_id=_RT2,
            shared_root=layout.shared_root,
            registration_generation=_GEN3,
            supersede_existing=True,
            now_utc=_T3,
        ),
        actor=actor,
    )
    assert r3.registration_generation == _GEN3
    locks.assert_stack_empty()


def test_retirement_evidence_and_successor_precheck(tmp_path: Path) -> None:
    layout, _storage, locks, reg = _init(tmp_path)
    actor = _cli_actor()
    clk = _clock("obs-retire-1")
    tid = TaskId.from_entropy(b"\x01\x02\x03\x04\x05\x06\x07\x08")

    # Missing machine cannot be retired.
    missing_report = reg.inspect_retirement_evidence(_MACHINE, reclaimer_clock=clk, now_utc=_T0)
    assert missing_report.can_retire is False
    assert missing_report.clock_observation_id == "obs-retire-1"

    reg.register_machine(
        RegisterMachineRequest(
            machine_name=_MACHINE,
            runtime_id=_RT1,
            shared_root=layout.shared_root,
            registration_generation=_GEN1,
            lease_ttl_seconds=10.0,
            now_utc=_T0,
        ),
        actor=actor,
    )

    # Active tasks block retirement.
    blocked_report = reg.inspect_retirement_evidence(_MACHINE, reclaimer_clock=clk, active_task_ids=(tid,), now_utc=_T1)
    assert blocked_report.can_retire is False
    assert blocked_report.active_task_ids == (tid,)
    assert len(blocked_report.blockers) == 1
    with pytest.raises(ConflictError):
        reg.retire_machine(
            RetireMachineRequest(
                machine_name=_MACHINE,
                expected_generation=_GEN1,
                reason="drain",
                active_task_ids_observed=(tid,),
                now_utc=_T1,
            ),
            reclaimer_clock=clk,
            actor=actor,
        )

    # Clean eligible machine with expired lease can retire.
    ready_report = reg.inspect_retirement_evidence(_MACHINE, reclaimer_clock=clk, now_utc=_T1)
    assert ready_report.can_retire is True
    assert ready_report.blockers == ()

    # Successor precheck fails while old generation is still eligible.
    pre_while_eligible = reg.precheck_successor_registration(
        SuccessorPrecheckRequest(
            machine_name=_MACHINE,
            previous_generation=_GEN1,
            successor_runtime_id=_RT2,
            successor_generation=_GEN2,
            shared_root=layout.shared_root,
        ),
        now_utc=_T0,
    )
    assert pre_while_eligible.passed is False
    assert pre_while_eligible.failure_reasons

    # Successor precheck fails on symlink shared root.
    sym_root = tmp_path / "sym-qexp"
    os.symlink(layout.shared_root, sym_root)
    reg.retire_machine(
        RetireMachineRequest(machine_name=_MACHINE, expected_generation=_GEN1, reason="replace", now_utc=_T1),
        reclaimer_clock=clk,
        actor=actor,
    )
    pre_symlink = reg.precheck_successor_registration(
        SuccessorPrecheckRequest(
            machine_name=_MACHINE,
            previous_generation=_GEN1,
            successor_runtime_id=_RT2,
            successor_generation=_GEN2,
            shared_root=sym_root,
        ),
        now_utc=_T1,
    )
    assert pre_symlink.passed is False
    assert pre_symlink.canonical_shared_root is None

    # Successor precheck passes cleanly after retirement with canonical root.
    pre_ok = reg.precheck_successor_registration(
        SuccessorPrecheckRequest(
            machine_name=_MACHINE,
            previous_generation=_GEN1,
            successor_runtime_id=_RT2,
            successor_generation=_GEN2,
            shared_root=layout.shared_root,
        ),
        now_utc=_T1,
    )
    assert pre_ok.passed is True
    assert pre_ok.canonical_shared_root == os.fspath(layout.shared_root)
    assert pre_ok.failure_reasons == ()
    assert len(pre_ok.precheck_digest.value) == 64

    # Same generation fails precheck even after retirement.
    pre_same_gen = reg.precheck_successor_registration(
        SuccessorPrecheckRequest(
            machine_name=_MACHINE,
            previous_generation=_GEN1,
            successor_runtime_id=_RT2,
            successor_generation=_GEN1,
            shared_root=layout.shared_root,
        ),
        now_utc=_T1,
    )
    assert pre_same_gen.passed is False
    locks.assert_stack_empty()


def test_publish_machine_snapshot_limits_and_stale_rejection(tmp_path: Path) -> None:
    layout, _storage, locks, reg = _init(tmp_path)
    actor = _agent_actor()

    reg.register_machine(
        RegisterMachineRequest(
            machine_name=_MACHINE,
            runtime_id=_RT1,
            shared_root=layout.shared_root,
            registration_generation=_GEN1,
            lease_ttl_seconds=10.0,
            now_utc=_T0,
        ),
        actor=actor,
    )

    for section, limit in (
        ("agent", MACHINE_STATE_AGENT_MAX_BYTES),
        ("gpu", MACHINE_STATE_GPU_MAX_BYTES),
        ("summary", MACHINE_STATE_SUMMARY_MAX_BYTES),
    ):
        payload = {"section": section, "ok": True}
        out = reg.publish_machine_snapshot(
            MachineSnapshotRequest(
                machine_name=_MACHINE,
                runtime_id=_RT1,
                registration_generation=_GEN1,
                section=section,  # type: ignore[arg-type]
                payload=payload,
                updated_at=_T0,
            ),
            actor=actor,
        )
        assert out.published is True
        assert out.digest is not None
        assert reg.read_machine_state(_MACHINE, section) == payload  # type: ignore[arg-type]

        # Exceeding exact byte limit must raise RecordSizeError.
        oversized = {"blob": "x" * limit}
        with pytest.raises(RecordSizeError):
            reg.publish_machine_snapshot(
                MachineSnapshotRequest(
                    machine_name=_MACHINE,
                    runtime_id=_RT1,
                    registration_generation=_GEN1,
                    section=section,  # type: ignore[arg-type]
                    payload=oversized,
                ),
                actor=actor,
            )

    # Stale generation is rejected without overwriting existing snapshot.
    stale = reg.publish_machine_snapshot(
        MachineSnapshotRequest(
            machine_name=_MACHINE,
            runtime_id=_RT1,
            registration_generation=_GEN2,
            section="agent",
            payload={"section": "agent", "stale": True},
        ),
        actor=actor,
    )
    assert stale.published is False
    assert stale.digest is None
    assert reg.read_machine_state(_MACHINE, "agent") == {"section": "agent", "ok": True}

    # Retired machine is rejected without overwriting existing snapshot.
    reg.retire_machine(
        RetireMachineRequest(machine_name=_MACHINE, expected_generation=_GEN1, reason="offline", now_utc=_T1),
        reclaimer_clock=_clock(),
        actor=actor,
    )
    after_retire = reg.publish_machine_snapshot(
        MachineSnapshotRequest(
            machine_name=_MACHINE,
            runtime_id=_RT1,
            registration_generation=_GEN1,
            section="summary",
            payload={"section": "summary", "stale": True},
        ),
        actor=actor,
    )
    assert after_retire.published is False
    assert reg.read_machine_state(_MACHINE, "summary") == {"section": "summary", "ok": True}
    locks.assert_stack_empty()


def test_read_only_guard_zero_writes_zero_lock_creation(tmp_path: Path) -> None:
    layout, _storage, locks, reg = _init(tmp_path)
    clk = _clock()
    machine_lock = layout.machine_lock_file(_MACHINE)

    # Before any registration: dynamic lock file does not exist and must NOT be created.
    assert not machine_lock.exists()
    with read_only_guard("reg_ro_empty"):
        assert reg.read_machine_record(_MACHINE) is None
        assert reg.read_machine_registration(_MACHINE) is None
        assert reg.read_machine_state(_MACHINE, "agent") is None
        assert reg.read_reservation(_MACHINE) is None
        assert (
            reg.validate_and_renew_registration(
                RegistrationRenewRequest(
                    machine_name=_MACHINE,
                    runtime_id=_RT1,
                    registration_generation=_GEN1,
                    validate_only=True,
                )
            ).status
            == "not_registered"
        )
        assert reg.inspect_retirement_evidence(_MACHINE, reclaimer_clock=clk, now_utc=_T0).can_retire is False
        assert (
            reg.precheck_successor_registration(
                SuccessorPrecheckRequest(
                    machine_name=_MACHINE,
                    previous_generation=_GEN1,
                    successor_runtime_id=_RT2,
                    successor_generation=_GEN2,
                    shared_root=layout.shared_root,
                ),
                now_utc=_T0,
            ).passed
            is True
        )
    assert not machine_lock.exists()
    locks.assert_stack_empty()

    # Register & publish snapshot, then verify all read-only methods succeed under guard.
    actor = _agent_actor()
    reg.register_machine(
        RegisterMachineRequest(
            machine_name=_MACHINE,
            runtime_id=_RT1,
            shared_root=layout.shared_root,
            registration_generation=_GEN1,
            lease_ttl_seconds=10.0,
            now_utc=_T0,
        ),
        actor=actor,
    )
    reg.publish_machine_snapshot(
        MachineSnapshotRequest(
            machine_name=_MACHINE,
            runtime_id=_RT1,
            registration_generation=_GEN1,
            section="gpu",
            payload={"gpus": [0, 1]},
        ),
        actor=actor,
    )
    with read_only_guard("reg_ro_present"):
        assert reg.read_machine_record(_MACHINE) is not None
        assert reg.read_machine_registration(_MACHINE, ensure_durable=True) is not None
        assert reg.read_machine_state(_MACHINE, "gpu") == {"gpus": [0, 1]}
        assert (
            reg.validate_and_renew_registration(
                RegistrationRenewRequest(
                    machine_name=_MACHINE,
                    runtime_id=_RT1,
                    registration_generation=_GEN1,
                    validate_only=True,
                )
            ).status
            == "valid"
        )
        assert reg.inspect_retirement_evidence(_MACHINE, reclaimer_clock=clk, now_utc=_T1).can_retire is True
        assert (
            reg.precheck_successor_registration(
                SuccessorPrecheckRequest(
                    machine_name=_MACHINE,
                    previous_generation=_GEN1,
                    successor_runtime_id=_RT2,
                    successor_generation=_GEN2,
                    shared_root=layout.shared_root,
                ),
                now_utc=_T0,
            ).passed
            is False
        )
        with pytest.raises(ReadOnlyViolationError):
            reg.validate_and_renew_registration(
                RegistrationRenewRequest(
                    machine_name=_MACHINE,
                    runtime_id=_RT1,
                    registration_generation=_GEN1,
                    validate_only=False,
                    now_utc=_T1,
                ),
                actor=actor,
            )
    locks.assert_stack_empty()


def test_p1_7_no_generation_reuse_across_runtimes_or_after_terminal(tmp_path: Path) -> None:
    layout, _storage, locks, reg = _init(tmp_path)
    actor = _cli_actor()

    reg.register_machine(
        RegisterMachineRequest(
            machine_name=_MACHINE,
            runtime_id=_RT1,
            shared_root=layout.shared_root,
            registration_generation=_GEN1,
            lease_ttl_seconds=10.0,
            now_utc=_T0,
        ),
        actor=actor,
    )

    # (a) Runtime B trying to supersede Runtime A using A's current generation is rejected.
    with pytest.raises(ConflictError) as exc_same_gen:
        reg.register_machine(
            RegisterMachineRequest(
                machine_name=_MACHINE,
                runtime_id=_RT2,
                shared_root=layout.shared_root,
                registration_generation=_GEN1,
                supersede_existing=True,
                now_utc=_T1,
            ),
            actor=actor,
        )
    assert exc_same_gen.value.code == "generation_already_used"

    # (b) Gen A retired -> Gen B registered -> explicit attempt to re-register Gen A (old or new runtime) rejected.
    reg.retire_machine(
        RetireMachineRequest(machine_name=_MACHINE, expected_generation=_GEN1, reason="retired", now_utc=_T1),
        reclaimer_clock=_clock(),
        actor=actor,
    )
    marker_gen1 = layout.machine_registration_dir(_MACHINE) / "retired-generations" / f"{_GEN1.value}.json"
    assert marker_gen1.is_file()

    reg.register_machine(
        RegisterMachineRequest(
            machine_name=_MACHINE,
            runtime_id=_RT2,
            shared_root=layout.shared_root,
            registration_generation=_GEN2,
            lease_ttl_seconds=10.0,
            now_utc=_T1,
        ),
        actor=actor,
    )
    for rt in (_RT1, _RT2):
        with pytest.raises(ConflictError) as exc_reuse:
            reg.register_machine(
                RegisterMachineRequest(
                    machine_name=_MACHINE,
                    runtime_id=rt,
                    shared_root=layout.shared_root,
                    registration_generation=_GEN1,
                    supersede_existing=True,
                    now_utc=_T2,
                ),
                actor=actor,
            )
        assert exc_reuse.value.code == "generation_already_used"

    # Superseding Gen B with Gen C also writes durable marker for Gen B and blocks future reuse.
    reg.register_machine(
        RegisterMachineRequest(
            machine_name=_MACHINE,
            runtime_id=_RT1,
            shared_root=layout.shared_root,
            registration_generation=_GEN3,
            lease_ttl_seconds=10.0,
            supersede_existing=True,
            now_utc=_T2,
        ),
        actor=actor,
    )
    marker_gen2 = layout.machine_registration_dir(_MACHINE) / "retired-generations" / f"{_GEN2.value}.json"
    assert marker_gen2.is_file()
    with pytest.raises(ConflictError) as exc_gen2:
        reg.register_machine(
            RegisterMachineRequest(
                machine_name=_MACHINE,
                runtime_id=_RT2,
                shared_root=layout.shared_root,
                registration_generation=_GEN2,
                supersede_existing=True,
                now_utc=_T3,
            ),
            actor=actor,
        )
    assert exc_gen2.value.code == "generation_already_used"

    # precheck_successor_registration rejects a previously retired generation even after another gen is retired.
    reg.retire_machine(
        RetireMachineRequest(machine_name=_MACHINE, expected_generation=_GEN3, reason="done", now_utc=_T3),
        reclaimer_clock=_clock(),
        actor=actor,
    )
    pre_reused = reg.precheck_successor_registration(
        SuccessorPrecheckRequest(
            machine_name=_MACHINE,
            previous_generation=_GEN3,
            successor_runtime_id=_RT1,
            successor_generation=_GEN1,
            shared_root=layout.shared_root,
        ),
        now_utc=_T3,
    )
    assert pre_reused.passed is False
    locks.assert_stack_empty()


def test_p2_10_preheld_lock_assertions(tmp_path: Path) -> None:
    layout, _storage, locks, reg = _init(tmp_path)
    actor = _cli_actor()

    reg.register_machine(
        RegisterMachineRequest(
            machine_name=_MACHINE,
            runtime_id=_RT1,
            shared_root=layout.shared_root,
            registration_generation=_GEN1,
            lease_ttl_seconds=10.0,
            now_utc=_T0,
        ),
        actor=actor,
    )

    # Holding SCHEMA(10, SH) + MACHINE(67, SH) must reject writes (SH -> EX).
    with locks.shared(locks.schema_key(), create=False), locks.shared(locks.machine_key(_MACHINE), create=False):
        with pytest.raises(LockOrderViolationError):
            reg.validate_and_renew_registration(
                RegistrationRenewRequest(
                    machine_name=_MACHINE,
                    runtime_id=_RT1,
                    registration_generation=_GEN1,
                    validate_only=False,
                    now_utc=_T1,
                ),
                actor=actor,
            )
        with pytest.raises(LockOrderViolationError):
            reg.publish_machine_snapshot(
                MachineSnapshotRequest(
                    machine_name=_MACHINE,
                    runtime_id=_RT1,
                    registration_generation=_GEN1,
                    section="agent",
                    payload={"ok": True},
                ),
                actor=actor,
            )
    locks.assert_stack_empty()

    # Holding REGISTRATIONS(66, EX) without SCHEMA(10, SH) must fail with LockOrderViolationError.
    with locks.exclusive(locks.registrations_key(), create=True):
        with pytest.raises(LockOrderViolationError):
            reg.register_machine(
                RegisterMachineRequest(
                    machine_name=_MACHINE,
                    runtime_id=_RT2,
                    shared_root=layout.shared_root,
                    registration_generation=_GEN2,
                    supersede_existing=True,
                    now_utc=_T1,
                ),
                actor=actor,
            )
        with pytest.raises(LockOrderViolationError):
            reg.reserve_registration(
                _MACHINE,
                reservation_id=OperationId("res-no-schema"),
                reserved_for_runtime_id=_RT2,
                now_utc=_T1,
                actor=actor,
            )
    locks.assert_stack_empty()

    # Holding SCHEMA(10, SH) + MACHINE(67, EX) without REGISTRATIONS(66, EX) fails global writes.
    with locks.shared(locks.schema_key(), create=False), locks.exclusive(locks.machine_key(_MACHINE), create=True):
        with pytest.raises(LockOrderViolationError):
            reg.register_machine(
                RegisterMachineRequest(
                    machine_name=_MACHINE,
                    runtime_id=_RT2,
                    shared_root=layout.shared_root,
                    registration_generation=_GEN2,
                    supersede_existing=True,
                    now_utc=_T1,
                ),
                actor=actor,
            )
    locks.assert_stack_empty()

    # Holding SCHEMA(10, SH) + REGISTRATIONS(66, EX) succeeds cleanly.
    with locks.shared(locks.schema_key(), create=False), locks.exclusive(locks.registrations_key(), create=True):
        updated = reg.register_machine(
            RegisterMachineRequest(
                machine_name=_MACHINE,
                runtime_id=_RT2,
                shared_root=layout.shared_root,
                registration_generation=_GEN2,
                supersede_existing=True,
                now_utc=_T2,
            ),
            actor=actor,
        )
        assert updated.registration_generation == _GEN2
    locks.assert_stack_empty()


def test_denying_mutation_fence_and_capability_checks(tmp_path: Path) -> None:
    layout, _storage, locks, reg = _init(tmp_path)
    actor = _cli_actor()
    calls: list[str] = []
    fence = _deny_fence(layout.shared_root, calls)
    machine_lock = layout.machine_lock_file(_MACHINE)

    # Denying MutationFence must prevent dynamic lock creation and writes.
    with pytest.raises(MutationFenceError):
        reg.register_machine(
            RegisterMachineRequest(
                machine_name=_MACHINE,
                runtime_id=_RT1,
                shared_root=layout.shared_root,
                registration_generation=_GEN1,
                now_utc=_T0,
            ),
            actor=actor,
            mutation_fence=fence,
        )
    assert calls
    assert not machine_lock.exists()
    assert not layout.machine_record_file(_MACHINE).exists()
    locks.assert_stack_empty()

    # Register without fence, then verify fence blocks reserve, renew, snapshot, retire.
    reg.register_machine(
        RegisterMachineRequest(
            machine_name=_MACHINE,
            runtime_id=_RT1,
            shared_root=layout.shared_root,
            registration_generation=_GEN1,
            now_utc=_T0,
        ),
        actor=actor,
    )
    with pytest.raises(MutationFenceError):
        reg.reserve_registration(
            _MACHINE,
            reservation_id=OperationId("res-fenced"),
            reserved_for_runtime_id=_RT2,
            now_utc=_T1,
            actor=actor,
            mutation_fence=fence,
        )
    assert not layout.registration_reservation_file(_MACHINE).exists()

    with pytest.raises(MutationFenceError):
        reg.validate_and_renew_registration(
            RegistrationRenewRequest(
                machine_name=_MACHINE,
                runtime_id=_RT1,
                registration_generation=_GEN1,
                now_utc=_T1,
            ),
            actor=actor,
            mutation_fence=fence,
        )
    with pytest.raises(MutationFenceError):
        reg.publish_machine_snapshot(
            MachineSnapshotRequest(
                machine_name=_MACHINE,
                runtime_id=_RT1,
                registration_generation=_GEN1,
                section="agent",
                payload={"ok": True},
            ),
            actor=actor,
            mutation_fence=fence,
        )
    assert not layout.machine_state_file(_MACHINE, "agent").exists()

    with pytest.raises(MutationFenceError):
        reg.retire_machine(
            RetireMachineRequest(machine_name=_MACHINE, expected_generation=_GEN1, reason="fenced", now_utc=_T1),
            reclaimer_clock=_clock(),
            actor=actor,
            mutation_fence=fence,
        )
    after = reg.read_machine_registration(_MACHINE)
    assert after is not None and after.status == "eligible"

    # CLI_DRAIN lacks MUTATE_REGISTRATION capability.
    drain_actor = VerifiedActor.for_principal(PrincipalKind.CLI_DRAIN, machine_name=_MACHINE)
    with pytest.raises(CapabilityDeniedError):
        reg.register_machine(
            RegisterMachineRequest(
                machine_name=_MACHINE,
                runtime_id=_RT1,
                shared_root=layout.shared_root,
                registration_generation=_GEN2,
                now_utc=_T1,
            ),
            actor=drain_actor,
        )
    with pytest.raises(FailClosedError):
        reg.retire_machine(
            RetireMachineRequest(machine_name=MachineName("gpu-99"), expected_generation=_GEN1, reason="missing"),
            reclaimer_clock=_clock(),
            actor=actor,
        )
    locks.assert_stack_empty()


def test_renewal_sweeps_only_after_durable_win_with_spare_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout, _, locks, reg = _init(tmp_path)
    actor = _agent_actor()
    reg.register_machine(
        RegisterMachineRequest(
            machine_name=_MACHINE,
            runtime_id=_RT1,
            shared_root=layout.shared_root,
            registration_generation=_GEN1,
            now_utc=_T0,
        ),
        actor=actor,
    )
    req = RegistrationRenewRequest(machine_name=_MACHINE, runtime_id=_RT1, registration_generation=_GEN1, now_utc=_T1)
    root = layout.machine_registration_dir(_MACHINE)

    def budget(ops: int = 256) -> WorkBudget:
        return WorkBudget(WorkBudgetPolicy(operations_limit=ops), clock_ns=lambda: 0)

    for _ in range(127):
        reg.validate_and_renew_registration(req, actor=actor, budget=budget())
    assert len(list(root.glob("v*.json"))) == 128
    reg.validate_and_renew_registration(req, actor=actor)
    reg.validate_and_renew_registration(req, actor=actor, budget=budget(1))
    assert len(list(root.glob("v*.json"))) == 130
    with monkeypatch.context() as patch:

        def fail(*args: object, **kwargs: object) -> bool:
            raise OSError("unlink failed")

        patch.setattr("qqtools.plugins.qexp.storage.cas_cell.unlink_if_same_inode", fail)
        assert reg.validate_and_renew_registration(req, actor=actor, budget=budget()).status == "renewed"
    # Two slow renewals leave no sweep time. The next ordinary renewal catches up.
    now_ns = 0
    for _ in range(2):
        slow = WorkBudget(WorkBudgetPolicy(soft_deadline_ms=5000), clock_ns=lambda: now_ns)
        now_ns += 5_100_000_000
        assert reg.validate_and_renew_registration(req, actor=actor, budget=slow).status == "renewed"
    assert len(list(root.glob("v*.json"))) == 133
    reg.validate_and_renew_registration(req, actor=actor, budget=budget(3))
    assert sorted(root.glob("v*.json"))[0].name == "v0000000003.json"
    reg.validate_and_renew_registration(req, actor=actor, budget=budget())
    assert sorted(root.glob("v*.json")) == [root / f"v{i:010d}.json" for i in range(67, 136)]
    assert reg.read_machine_registration(_MACHINE, ensure_durable=True).rev == Revision(135)
    locks.assert_stack_empty()
