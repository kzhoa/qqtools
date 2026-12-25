"""Integration tests for ``qexp_v2.machine.recovery``."""

from __future__ import annotations

import fcntl
import inspect
import json
import os
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import storage as qexp_storage
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    Digest,
    HostId,
    Incarnation,
    MachineName,
    OperationId,
    ProjectId,
    ReasonRef,
    TaskId,
)
from qqtools.plugins.qexp.machine.capacity import CapacityLedger
from qqtools.plugins.qexp.machine.errors import (
    BusyLockYield,
    MachineError,
    MachineReasonCode,
    RecoveryMutationBlocked,
    RegistryError,
)
from qqtools.plugins.qexp.machine.identity import compute_runtime_id
from qqtools.plugins.qexp.machine.paths import MachinePaths
from qqtools.plugins.qexp.machine.recovery import (
    RecoveryOperation,
    RecoveryPreview,
    RecoveryReceipt,
    RecoveryStore,
    SharedPrecheckOutcome,
    SharedRetirementEvidence,
)
from qqtools.plugins.qexp.machine.registry import (
    MAX_CONFIRMED_RECOVERIES,
    ConfirmedRecoveryRecord,
    ProjectBinding,
    ProjectRegistry,
    RegistrySnapshot,
)
from qqtools.plugins.qexp.machine.responsibilities import (
    LocalResponsibilityRecord,
    LocalResponsibilityState,
    ResponsibilityExecution,
    ResponsibilityIdentity,
    ResponsibilityResources,
    ResponsibilitySendGate,
    ResponsibilitySettlement,
)
from qqtools.plugins.qexp.storage import (
    CellDurabilityError,
    atomic_replace_json,
    forbid_root_io_guard,
    read_host_machine_id,
    read_only_guard,
)

_UTC_RETIRED = "2026-12-21T09:00:00Z"
_UTC_CHECKED = "2026-12-21T09:01:00Z"
_DIGEST_PROOF = Digest("1" * 64)
_DIGEST_PRECHECK = Digest("2" * 64)


class _InjectedCrash(RuntimeError):
    """Simulated process crash injected right after a durable write."""


def _setup_fixture(
    tmp_path: Path,
) -> tuple[MachinePaths, ProjectRegistry, CapacityLedger, RecoveryStore, ProjectBinding, Path]:
    from qqtools.plugins.qexp.machine import MachineIdentity

    paths = MachinePaths(tmp_path / "runtime", allow_volatile_for_test=True)
    shared_root = tmp_path / "shared" / ".qexp"
    shared_root.mkdir(parents=True)
    ident = MachineIdentity(paths).load_or_initialize()
    registry = ProjectRegistry(paths)
    ledger = CapacityLedger(paths)
    store = RecoveryStore(paths, registry, ledger)
    rid = ident.runtime_id
    binding = ProjectBinding(
        project_id=ProjectId("proj-rec-01"),
        shared_root=str(shared_root),
        machine_name=MachineName("gpu-01"),
        enabled=True,
        binding_generation=Incarnation("gen-1"),
        runtime_id=rid,
        runtime_root=str(paths.root),
    )
    snap = registry.upsert_binding(binding)
    assert isinstance(snap, RegistrySnapshot)
    return paths, registry, ledger, store, binding, shared_root


def _fresh_store(paths: MachinePaths) -> tuple[ProjectRegistry, RecoveryStore]:
    reg = ProjectRegistry(paths)
    return reg, RecoveryStore(paths, reg, CapacityLedger(paths))


def _register_unrelated_project(
    tmp_path: Path, registry: ProjectRegistry, binding: ProjectBinding, suffix: str
) -> None:
    other_root = tmp_path / f"unrelated-{suffix}" / ".qexp"
    other_root.mkdir(parents=True, exist_ok=True)
    other = ProjectBinding(
        project_id=ProjectId(f"proj-other-{suffix}"),
        shared_root=str(other_root),
        machine_name=binding.machine_name,
        enabled=True,
        binding_generation=Incarnation("gen-1"),
        runtime_id=binding.runtime_id,
        runtime_root=binding.runtime_root,
    )
    assert isinstance(registry.upsert_binding(other), RegistrySnapshot)


def _proof(
    binding: ProjectBinding,
    *,
    retired_generation: Incarnation | None = None,
    successor_generation: Incarnation | None = None,
    shared_root: str | None = None,
    digest: Digest = _DIGEST_PROOF,
) -> SharedRetirementEvidence:
    return SharedRetirementEvidence(
        project_id=binding.project_id,
        machine_name=binding.machine_name,
        retired_generation=binding.binding_generation if retired_generation is None else retired_generation,
        successor_generation=Incarnation("gen-2") if successor_generation is None else successor_generation,
        retirement_proof_digest=digest,
        retired_at=_UTC_RETIRED,
        shared_root=shared_root,
    )


def _precheck(
    op_id: OperationId,
    project_id: ProjectId,
    successor_generation: Incarnation,
    *,
    passed: bool,
    digest: Digest = _DIGEST_PRECHECK,
    failure_reasons: tuple[ReasonRef, ...] = (),
) -> SharedPrecheckOutcome:
    return SharedPrecheckOutcome(
        operation_id=op_id,
        project_id=project_id,
        successor_generation=successor_generation,
        passed=passed,
        precheck_digest=digest,
        checked_at=_UTC_CHECKED,
        failure_reasons=failure_reasons,
    )


def _write_live_responsibility(paths: MachinePaths, binding: ProjectBinding) -> None:
    acq_id = AcquisitionId("a1b2c3d4e5f60708192a3b4c5d6e7f80")
    record = LocalResponsibilityRecord(
        schema_version=2,
        acquisition_id=acq_id,
        rev=1,
        state=LocalResponsibilityState.RESERVED_UNSENT,
        capacity_held=True,
        identity=ResponsibilityIdentity(
            runtime_id=binding.runtime_id,
            project_id=binding.project_id,
            shared_root=binding.shared_root,
            machine_name=binding.machine_name,
            binding_generation=binding.binding_generation,
            task_id=TaskId("0123456789ab"),
            group_name=None,
            attempt_id=None,
            attempt_number=None,
            fencing_token=None,
        ),
        resources=ResponsibilityResources(
            lane="gpu",
            gpu_ids=(0,),
            cpu_slots=None,
            admission_role="primary",
            admitted_as_borrow=False,
            borrow_grant_id=None,
            gpu_limit_gpus=1,
            group_worker_set_epoch=None,
            worker_state_epoch=None,
        ),
        send_gate=ResponsibilitySendGate(),
        execution=ResponsibilityExecution(),
        settlement=ResponsibilitySettlement(),
        cleanup_receipt=None,
        created_at=_UTC_RETIRED,
        updated_at=_UTC_RETIRED,
    )
    paths.responsibilities_dir.mkdir(parents=True, exist_ok=True)
    atomic_replace_json(paths.responsibility_file(acq_id), record.to_dict(), max_bytes=32_768, mode=0o644)


def _crash_on_call(monkeypatch: pytest.MonkeyPatch, target: object, attr: str, *, on_hit: int = 1) -> None:
    original = getattr(target, attr)
    calls = 0

    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == on_hit:
            raise _InjectedCrash(f"injected crash on {attr} #{calls}")
        return original(*args, **kwargs)

    monkeypatch.setattr(target, attr, _wrapped)


def test_full_recovery_happy_path_and_guards(tmp_path: Path) -> None:
    paths, registry, _ledger, store, binding, shared_root = _setup_fixture(tmp_path)
    op_id = OperationId("op-rec-happy-01")
    proof = _proof(binding)
    other_root = tmp_path / "other" / ".qexp"
    other_root.mkdir(parents=True)

    with forbid_root_io_guard([shared_root, other_root], reason="test_recovery_zero_shared_io"):
        with read_only_guard("test_recovery_preview_readonly"):
            assert store.read_stage(binding) is None
            assert store.read_operation(op_id) is None
            assert store.read_receipt(op_id) is None
            preview = store.preview(binding.project_id, proof)
            assert isinstance(preview, RecoveryPreview)
            assert preview.can_prepare is True
            assert preview.blockers == ()

        prepared = store.prepare(
            binding.project_id,
            operation_id=op_id,
            expected_digest=preview.expected_digest,
            shared_proof=proof,
        )
        assert isinstance(prepared, RecoveryOperation)
        assert prepared.phase == "prepared"
        snap_p = registry.load_uncached()
        assert snap_p.bindings[0].enabled is False
        assert snap_p.bindings[0].binding_generation == binding.binding_generation
        assert snap_p.active_recoveries[binding.project_id].phase == "prepared"
        assert store.read_stage(snap_p.bindings[0]) == "prepared"

        for expected_phase in ("prepared", "awaiting_precheck", "awaiting_confirmation"):
            current_binding = registry.load_uncached().bindings[0]
            assert store.read_stage(current_binding) == expected_phase
            with pytest.raises(RecoveryMutationBlocked):
                registry.upsert_binding(current_binding)
            with pytest.raises(RecoveryMutationBlocked):
                registry.set_enabled(binding.project_id, True, expected_machine_name=binding.machine_name)
            with pytest.raises(RecoveryMutationBlocked):
                registry.remove_binding(binding.project_id)

            if expected_phase == "prepared":
                nxt = store.install_disabled_successor(binding.project_id, op_id)
                assert isinstance(nxt, RecoveryOperation)
                assert nxt.phase == "awaiting_precheck"
                succ_binding = registry.load_uncached().bindings[0]
                assert succ_binding.enabled is False
                assert succ_binding.binding_generation == Incarnation("gen-2")
                assert succ_binding.recovery_previous_generation == Incarnation("gen-1")
                assert succ_binding.recovery_confirmed_at is None
            elif expected_phase == "awaiting_precheck":
                nxt = store.record_precheck_result(
                    binding.project_id,
                    op_id,
                    _precheck(op_id, binding.project_id, Incarnation("gen-2"), passed=True),
                )
                assert isinstance(nxt, RecoveryOperation)
                assert nxt.phase == "awaiting_confirmation"

        receipt = store.confirm_enablement(binding.project_id, op_id, confirm_generation=Incarnation("gen-2"))
        assert isinstance(receipt, RecoveryReceipt)
        assert receipt.schema_version == 2
        assert receipt.successor_generation == Incarnation("gen-2")
        assert receipt.previous_generation == Incarnation("gen-1")

        final_snap = registry.load_uncached()
        final_binding = final_snap.bindings[0]
        assert final_binding.enabled is True
        assert final_binding.binding_generation == Incarnation("gen-2")
        assert final_binding.recovery_operation_id == op_id
        assert final_binding.recovery_confirmed_at == receipt.confirmed_at
        assert final_snap.revision == receipt.registry_revision.next()
        assert binding.project_id not in final_snap.active_recoveries
        assert op_id not in final_snap.confirmed_recoveries
        assert len(final_snap.confirmed_recoveries) == 0

        with read_only_guard("test_recovery_final_readonly"):
            assert store.read_stage(final_binding) == "confirmed"
            assert store.read_stage(binding) == "confirmed"
            loaded_op = store.read_operation(op_id)
            assert loaded_op is not None and loaded_op.phase == "confirmed"
            assert loaded_op.confirmed_registry_revision == receipt.registry_revision
            assert loaded_op.receipt_digest == receipt.receipt_digest
            assert store.read_receipt(op_id) == receipt


def test_live_responsibility_and_extra_blockers_block_preview_and_prepare(tmp_path: Path) -> None:
    paths, _registry, _ledger, store, binding, _shared_root = _setup_fixture(tmp_path)
    _write_live_responsibility(paths, binding)
    proof = _proof(binding)
    op_id = OperationId("op-rec-blocked-01")
    before_bytes = paths.projects_registry_file.read_bytes()

    preview = store.preview(binding.project_id, proof)
    assert preview.can_prepare is False
    assert ReasonRef("machine", "responsibility_active") in preview.blockers

    with pytest.raises(MachineError) as exc_info:
        store.prepare(
            binding.project_id, operation_id=op_id, expected_digest=preview.expected_digest, shared_proof=proof
        )
    assert exc_info.value.code == "recovery_blocked"
    assert paths.projects_registry_file.read_bytes() == before_bytes
    assert not (paths.project_recovery_dir / "ops" / f"{op_id.value}.json").exists()

    for entry in paths.responsibilities_dir.iterdir():
        entry.unlink()
    clean_preview = store.preview(binding.project_id, proof)
    assert clean_preview.can_prepare is True
    with pytest.raises(MachineError) as extra_exc:
        store.prepare(
            binding.project_id,
            operation_id=op_id,
            expected_digest=clean_preview.expected_digest,
            shared_proof=proof,
            extra_blockers=(ReasonRef("project", "manual_hold"),),
        )
    assert extra_exc.value.code == "recovery_blocked"
    assert extra_exc.value.reason == ReasonRef("project", "manual_hold")
    assert paths.projects_registry_file.read_bytes() == before_bytes
    assert not (paths.project_recovery_dir / "ops" / f"{op_id.value}.json").exists()


def test_digest_generation_mismatch_and_failed_precheck_rejected(tmp_path: Path) -> None:
    _paths, registry, _ledger, store, binding, _shared_root = _setup_fixture(tmp_path)
    proof = _proof(binding)
    op_id = OperationId("op-rec-fail-01")
    preview = store.preview(binding.project_id, proof)
    before_bytes = registry.paths.projects_registry_file.read_bytes()

    with pytest.raises(MachineError) as digest_exc:
        store.prepare(binding.project_id, operation_id=op_id, expected_digest=Digest("f" * 64), shared_proof=proof)
    assert digest_exc.value.reason == MachineReasonCode.CAS_CONFLICT.to_reason_ref()
    assert registry.paths.projects_registry_file.read_bytes() == before_bytes
    assert not (registry.paths.project_recovery_dir / "ops" / f"{op_id.value}.json").exists()

    assert isinstance(
        store.prepare(
            binding.project_id, operation_id=op_id, expected_digest=preview.expected_digest, shared_proof=proof
        ),
        RecoveryOperation,
    )
    assert isinstance(store.install_disabled_successor(binding.project_id, op_id), RecoveryOperation)

    failed_outcome = _precheck(
        op_id,
        binding.project_id,
        Incarnation("gen-2"),
        passed=False,
        failure_reasons=(ReasonRef("project", "registration_missing"),),
    )
    after_fail = store.record_precheck_result(binding.project_id, op_id, failed_outcome)
    assert isinstance(after_fail, RecoveryOperation)
    assert after_fail.phase == "awaiting_precheck"
    assert after_fail.precheck_outcome == failed_outcome
    assert registry.load_uncached().active_recoveries[binding.project_id].phase == "awaiting_precheck"

    with pytest.raises(MachineError) as confirm_before_pass:
        store.confirm_enablement(binding.project_id, op_id, confirm_generation=Incarnation("gen-2"))
    assert confirm_before_pass.value.reason == MachineReasonCode.CAS_CONFLICT.to_reason_ref()

    passed_op = store.record_precheck_result(
        binding.project_id, op_id, _precheck(op_id, binding.project_id, Incarnation("gen-2"), passed=True)
    )
    assert isinstance(passed_op, RecoveryOperation)
    assert passed_op.phase == "awaiting_confirmation"

    with pytest.raises(MachineError) as gen_exc:
        store.confirm_enablement(binding.project_id, op_id, confirm_generation=Incarnation("gen-9"))
    assert gen_exc.value.reason == MachineReasonCode.CAS_CONFLICT.to_reason_ref()
    assert registry.load_uncached().bindings[0].enabled is False


def test_no_blocking_admission_param_and_busy_lock_yield(tmp_path: Path) -> None:
    paths, _registry, _ledger, store, binding, _shared_root = _setup_fixture(tmp_path)
    for name in ("prepare", "install_disabled_successor", "record_precheck_result", "confirm_enablement"):
        assert "blocking_admission" not in inspect.signature(getattr(store, name)).parameters

    proof = _proof(binding)
    op_id = OperationId("op-rec-busy-01")
    preview = store.preview(binding.project_id, proof)
    passing = _precheck(op_id, binding.project_id, Incarnation("gen-2"), passed=True)
    paths.locks_dir.mkdir(parents=True, exist_ok=True)

    for step in (
        lambda: store.prepare(
            binding.project_id, operation_id=op_id, expected_digest=preview.expected_digest, shared_proof=proof
        ),
        lambda: store.install_disabled_successor(binding.project_id, op_id),
        lambda: store.record_precheck_result(binding.project_id, op_id, passing),
        lambda: store.confirm_enablement(binding.project_id, op_id, confirm_generation=Incarnation("gen-2")),
    ):
        fd = os.open(paths.local_admission_lock, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = step()
            assert isinstance(result, BusyLockYield)
            assert result.lock_name == "local_admission"
        finally:
            os.close(fd)
        assert isinstance(step(), (RecoveryOperation, RecoveryReceipt))


def test_crash_replay_prepare_install_and_precheck(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Crash 1A & 1B: prepare wrote ops/<op_id>.json then crashed before registry fence commit.
    paths, registry, _ledger, store, binding, _shared_root = _setup_fixture(tmp_path)
    op_id = OperationId("op-rec-crash-123")
    proof = _proof(binding)
    preview = store.preview(binding.project_id, proof)

    _crash_on_call(monkeypatch, registry, "commit_recovery_transition_locked")
    with pytest.raises(_InjectedCrash):
        store.prepare(
            binding.project_id, operation_id=op_id, expected_digest=preview.expected_digest, shared_proof=proof
        )
    monkeypatch.undo()
    assert registry.load_uncached().active_recoveries == {}
    assert store.read_operation(op_id) is not None

    reg_retry, fresh = _fresh_store(paths)
    with pytest.raises(MachineError, match="conflicts with existing"):
        fresh.prepare(
            binding.project_id,
            operation_id=op_id,
            expected_digest=preview.expected_digest,
            shared_proof=_proof(binding, digest=Digest("9" * 64)),
        )
    replayed_prep = fresh.prepare(
        binding.project_id, operation_id=op_id, expected_digest=preview.expected_digest, shared_proof=proof
    )
    assert isinstance(replayed_prep, RecoveryOperation)
    assert reg_retry.load_uncached().active_recoveries[binding.project_id].phase == "prepared"
    assert (
        fresh.prepare(
            binding.project_id, operation_id=op_id, expected_digest=preview.expected_digest, shared_proof=proof
        )
        == replayed_prep
    )

    # Crash 2 (retry install_disabled_successor): registry committed awaiting_precheck, ops still prepared.
    _crash_on_call(monkeypatch, fresh, "_save_op")
    with pytest.raises(_InjectedCrash):
        fresh.install_disabled_successor(binding.project_id, op_id)
    monkeypatch.undo()
    assert reg_retry.load_uncached().active_recoveries[binding.project_id].phase == "awaiting_precheck"
    assert fresh.read_operation(op_id).phase == "prepared"  # type: ignore[union-attr]

    _reg2, fresh2 = _fresh_store(paths)
    reconciled_inst = fresh2.install_disabled_successor(binding.project_id, op_id)
    assert isinstance(reconciled_inst, RecoveryOperation)
    assert reconciled_inst.phase == "awaiting_precheck"
    assert fresh2.read_operation(op_id).phase == "awaiting_precheck"  # type: ignore[union-attr]

    # Crash 3A: record_precheck_result(passed=True) persisted outcome to ops, crashed before registry commit.
    passing = _precheck(op_id, binding.project_id, Incarnation("gen-2"), passed=True)
    _crash_on_call(monkeypatch, _reg2, "commit_recovery_transition_locked")
    with pytest.raises(_InjectedCrash):
        fresh2.record_precheck_result(binding.project_id, op_id, passing)
    monkeypatch.undo()
    assert _reg2.load_uncached().active_recoveries[binding.project_id].phase == "awaiting_precheck"
    op_3a = fresh2.read_operation(op_id)
    assert op_3a is not None and op_3a.phase == "awaiting_precheck" and op_3a.precheck_outcome == passing

    reg3, fresh3 = _fresh_store(paths)
    with pytest.raises(MachineError, match="Conflicting outcome"):
        fresh3.record_precheck_result(
            binding.project_id, op_id, _precheck(op_id, binding.project_id, Incarnation("gen-2"), passed=False)
        )
    # Crash 3B: precheck persisted AND registry committed awaiting_confirmation, crashed before ops.phase update.
    _crash_on_call(monkeypatch, fresh3, "_save_op")
    with pytest.raises(_InjectedCrash):
        fresh3.record_precheck_result(binding.project_id, op_id, passing)
    monkeypatch.undo()
    assert reg3.load_uncached().active_recoveries[binding.project_id].phase == "awaiting_confirmation"
    assert fresh3.read_operation(op_id).phase == "awaiting_precheck"  # type: ignore[union-attr]

    _reg4, fresh4 = _fresh_store(paths)
    with pytest.raises(MachineError, match="Conflicting outcome"):
        fresh4.record_precheck_result(
            binding.project_id,
            op_id,
            _precheck(op_id, binding.project_id, Incarnation("gen-2"), passed=True, digest=Digest("8" * 64)),
        )
    # Directly proceeding to confirm_enablement reconciles Crash 3B and completes cleanly.
    receipt = fresh4.confirm_enablement(binding.project_id, op_id, confirm_generation=Incarnation("gen-2"))
    assert isinstance(receipt, RecoveryReceipt)
    assert fresh4.read_operation(op_id).phase == "confirmed"  # type: ignore[union-attr]


def test_crash_2_proceed_directly_to_record_precheck(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths, _registry, _ledger, store, binding, _shared_root = _setup_fixture(tmp_path)
    op_id = OperationId("op-rec-crash-2dir")
    proof = _proof(binding)
    preview = store.preview(binding.project_id, proof)
    assert isinstance(
        store.prepare(
            binding.project_id, operation_id=op_id, expected_digest=preview.expected_digest, shared_proof=proof
        ),
        RecoveryOperation,
    )
    _crash_on_call(monkeypatch, store, "_save_op")
    with pytest.raises(_InjectedCrash):
        store.install_disabled_successor(binding.project_id, op_id)
    monkeypatch.undo()

    _reg2, fresh = _fresh_store(paths)
    assert fresh.read_operation(op_id).phase == "prepared"  # type: ignore[union-attr]
    passing = _precheck(op_id, binding.project_id, Incarnation("gen-2"), passed=True)
    after_pre = fresh.record_precheck_result(binding.project_id, op_id, passing)
    assert isinstance(after_pre, RecoveryOperation)
    assert after_pre.phase == "awaiting_confirmation"


def _advance_to_awaiting_confirmation(
    tmp_path: Path, op_name: str
) -> tuple[MachinePaths, ProjectRegistry, RecoveryStore, ProjectBinding, OperationId]:
    paths, registry, _ledger, store, binding, _shared_root = _setup_fixture(tmp_path)
    op_id = OperationId(op_name)
    proof = _proof(binding)
    preview = store.preview(binding.project_id, proof)
    assert isinstance(
        store.prepare(
            binding.project_id, operation_id=op_id, expected_digest=preview.expected_digest, shared_proof=proof
        ),
        RecoveryOperation,
    )
    assert isinstance(store.install_disabled_successor(binding.project_id, op_id), RecoveryOperation)
    assert isinstance(
        store.record_precheck_result(
            binding.project_id, op_id, _precheck(op_id, binding.project_id, Incarnation("gen-2"), passed=True)
        ),
        RecoveryOperation,
    )
    return paths, registry, store, binding, op_id


def test_crash_4a_confirm_intent_persisted_before_registry_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths, registry, store, binding, op_id = _advance_to_awaiting_confirmation(tmp_path, "op-rec-crash-4a")
    _crash_on_call(monkeypatch, registry, "commit_recovery_transition_locked")
    with pytest.raises(_InjectedCrash):
        store.confirm_enablement(binding.project_id, op_id, confirm_generation=Incarnation("gen-2"))
    monkeypatch.undo()

    intent_op = store.read_operation(op_id)
    assert intent_op is not None and intent_op.phase == "awaiting_confirmation"
    assert intent_op.confirmed_at is not None and intent_op.confirmed_registry_revision is not None
    assert intent_op.receipt_digest is not None
    assert store.read_receipt(op_id) is None

    # Advance registry via an unrelated project before replay; intent updates target rev while keeping confirmed_at.
    reg2, fresh = _fresh_store(paths)
    _register_unrelated_project(tmp_path, reg2, binding, "bump4a")
    expected_rev = reg2.load_uncached().revision.next()
    receipt = fresh.confirm_enablement(binding.project_id, op_id, confirm_generation=Incarnation("gen-2"))
    assert isinstance(receipt, RecoveryReceipt)
    assert receipt.confirmed_at == intent_op.confirmed_at
    assert receipt.registry_revision == expected_rev
    assert fresh.read_operation(op_id).phase == "confirmed"  # type: ignore[union-attr]
    assert fresh.read_receipt(op_id) == receipt


def test_crash_4b_atomic_commit_before_receipt_with_drift_disable_remove_rebind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # (a) Crash after single atomic registry commit, before receipt write: unrelated bump + disablement.
    paths, _registry, store, binding, op_id = _advance_to_awaiting_confirmation(tmp_path, "op-rec-crash-4b")
    _crash_on_call(monkeypatch, store, "_save_receipt")
    with pytest.raises(_InjectedCrash):
        store.confirm_enablement(binding.project_id, op_id, confirm_generation=Incarnation("gen-2"))
    monkeypatch.undo()

    reg2, fresh = _fresh_store(paths)
    committed_snap = reg2.load_uncached()
    committed_rev = committed_snap.revision
    committed_binding = committed_snap.bindings[0]
    committed_at = committed_binding.recovery_confirmed_at
    assert binding.project_id not in committed_snap.active_recoveries
    assert op_id in committed_snap.confirmed_recoveries
    assert committed_binding.enabled is True
    assert committed_at is not None
    assert fresh.read_stage(committed_binding) == "confirmed"
    assert fresh.read_receipt(op_id) is None
    assert fresh.read_operation(op_id).phase == "awaiting_confirmation"  # type: ignore[union-attr]

    _register_unrelated_project(tmp_path, reg2, binding, "bump4b")
    reg2.set_enabled(binding.project_id, False, expected_machine_name=binding.machine_name)
    assert reg2.load_uncached().revision > committed_rev

    receipt = fresh.confirm_enablement(binding.project_id, op_id, confirm_generation=Incarnation("gen-2"))
    assert isinstance(receipt, RecoveryReceipt)
    assert receipt.registry_revision == committed_rev
    assert receipt.confirmed_at == committed_at
    assert receipt.receipt_digest == committed_snap.confirmed_recoveries[op_id].receipt_digest
    loaded_op = fresh.read_operation(op_id)
    assert loaded_op is not None and loaded_op.phase == "confirmed"
    assert loaded_op.registry_revision == committed_rev
    assert fresh.read_receipt(op_id) == receipt

    # (b) Same Crash 4B window with remove_binding + rebind + brand-new recovery before replay.
    sub_tmp = tmp_path / "case-b"
    paths_b, _reg_b, store_b, binding_b, op_id_b = _advance_to_awaiting_confirmation(sub_tmp, "op-rec-crash-4b-rm")
    _crash_on_call(monkeypatch, store_b, "_save_receipt")
    with pytest.raises(_InjectedCrash):
        store_b.confirm_enablement(binding_b.project_id, op_id_b, confirm_generation=Incarnation("gen-2"))
    monkeypatch.undo()

    reg_b2, fresh_b = _fresh_store(paths_b)
    snap_b = reg_b2.load_uncached()
    assert binding_b.project_id not in snap_b.active_recoveries
    assert op_id_b in snap_b.confirmed_recoveries
    expected_b = snap_b.confirmed_recoveries[op_id_b]

    reg_b2.remove_binding(binding_b.project_id)
    rebound_root = sub_tmp / "shared-rebound" / ".qexp"
    rebound_root.mkdir(parents=True)
    rebound = ProjectBinding(
        project_id=binding_b.project_id,
        shared_root=str(rebound_root),
        machine_name=binding_b.machine_name,
        enabled=True,
        binding_generation=Incarnation("gen-10"),
        runtime_id=binding_b.runtime_id,
        runtime_root=binding_b.runtime_root,
    )
    assert isinstance(reg_b2.upsert_binding(rebound), RegistrySnapshot)
    new_proof = _proof(rebound, retired_generation=Incarnation("gen-10"), successor_generation=Incarnation("gen-11"))
    new_preview = fresh_b.preview(binding_b.project_id, new_proof)
    assert isinstance(
        fresh_b.prepare(
            binding_b.project_id,
            operation_id=OperationId("op-rec-new-4b"),
            expected_digest=new_preview.expected_digest,
            shared_proof=new_proof,
        ),
        RecoveryOperation,
    )
    snap_before_replay = reg_b2.load_uncached()

    replayed_b = fresh_b.confirm_enablement(binding_b.project_id, op_id_b, confirm_generation=Incarnation("gen-2"))
    assert isinstance(replayed_b, RecoveryReceipt)
    assert replayed_b.registry_revision == expected_b.registry_revision
    assert replayed_b.confirmed_at == expected_b.confirmed_at
    assert replayed_b.receipt_digest == expected_b.receipt_digest
    assert fresh_b.read_operation(op_id_b).phase == "confirmed"  # type: ignore[union-attr]
    assert fresh_b.read_receipt(op_id_b) == replayed_b
    after_b = reg_b2.load_uncached()
    assert after_b.bindings == snap_before_replay.bindings
    assert after_b.active_recoveries == snap_before_replay.active_recoveries
    assert after_b.confirmed_recoveries == {}


def test_crash_4c_after_remove_rebind_and_new_recovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths, _registry, store, binding, op_id = _advance_to_awaiting_confirmation(tmp_path, "op-rec-crash-4c")
    # _save_op #1 writes confirmation intent; _save_op #2 marks final phase="confirmed".
    _crash_on_call(monkeypatch, store, "_save_op", on_hit=2)
    with pytest.raises(_InjectedCrash):
        store.confirm_enablement(binding.project_id, op_id, confirm_generation=Incarnation("gen-2"))
    monkeypatch.undo()

    receipt_path = paths.project_recovery_dir / "receipts" / f"{op_id.value}.json"
    receipt_bytes_before = receipt_path.read_bytes()
    reg2, fresh = _fresh_store(paths)
    assert binding.project_id not in reg2.load_uncached().active_recoveries
    assert fresh.read_operation(op_id).phase == "awaiting_confirmation"  # type: ignore[union-attr]

    # Remove binding, install a brand-new binding, and start a brand-new recovery on the same project_id.
    reg2.remove_binding(binding.project_id)
    new_root = tmp_path / "shared-rebound" / ".qexp"
    new_root.mkdir(parents=True)
    new_binding = ProjectBinding(
        project_id=binding.project_id,
        shared_root=str(new_root),
        machine_name=binding.machine_name,
        enabled=True,
        binding_generation=Incarnation("gen-10"),
        runtime_id=binding.runtime_id,
        runtime_root=binding.runtime_root,
    )
    assert isinstance(reg2.upsert_binding(new_binding), RegistrySnapshot)
    new_proof = _proof(
        new_binding, retired_generation=Incarnation("gen-10"), successor_generation=Incarnation("gen-11")
    )
    new_preview = fresh.preview(binding.project_id, new_proof)
    new_op_id = OperationId("op-rec-new-02")
    assert isinstance(
        fresh.prepare(
            binding.project_id,
            operation_id=new_op_id,
            expected_digest=new_preview.expected_digest,
            shared_proof=new_proof,
        ),
        RecoveryOperation,
    )
    snap_before_replay = reg2.load_uncached()

    replayed = fresh.confirm_enablement(binding.project_id, op_id, confirm_generation=Incarnation("gen-2"))
    assert isinstance(replayed, RecoveryReceipt)
    assert receipt_path.read_bytes() == receipt_bytes_before
    loaded_op = fresh.read_operation(op_id)
    assert loaded_op is not None and loaded_op.phase == "confirmed"
    assert loaded_op.receipt_digest == replayed.receipt_digest
    # New binding and new recovery fence remain completely undisturbed while old confirmed record is compacted.
    after_c = reg2.load_uncached()
    assert after_c.bindings == snap_before_replay.bindings
    assert after_c.active_recoveries == snap_before_replay.active_recoveries
    assert after_c.confirmed_recoveries == {}


def test_replay_durability_failure_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths, _registry, _ledger, store, binding, _shared_root = _setup_fixture(tmp_path)
    op_id = OperationId("op-rec-dur-01")
    proof = _proof(binding)
    preview = store.preview(binding.project_id, proof)
    assert isinstance(
        store.prepare(
            binding.project_id, operation_id=op_id, expected_digest=preview.expected_digest, shared_proof=proof
        ),
        RecoveryOperation,
    )

    # Crash 2: install committed awaiting_precheck fence, crashed before updating ops.
    _crash_on_call(monkeypatch, store, "_save_op")
    with pytest.raises(_InjectedCrash):
        store.install_disabled_successor(binding.project_id, op_id)
    monkeypatch.undo()

    orig_durable = qexp_storage.ensure_file_and_parent_durable

    def _fail_registry_durable(target: Path, *args: Any, **kwargs: Any) -> Any:
        if Path(target) == paths.projects_registry_file:
            raise CellDurabilityError("simulated registry dir fsync failure")
        return orig_durable(target, *args, **kwargs)

    reg2, fresh2 = _fresh_store(paths)
    monkeypatch.setattr(qexp_storage, "ensure_file_and_parent_durable", _fail_registry_durable)
    with pytest.raises(MachineError) as dur_exc_2:
        fresh2.install_disabled_successor(binding.project_id, op_id)
    assert dur_exc_2.value.code == "recovery_registry_durability_error"
    assert fresh2.read_operation(op_id).phase == "prepared"  # type: ignore[union-attr]
    monkeypatch.undo()

    # Recovery succeeds once registry durability passes.
    assert isinstance(fresh2.install_disabled_successor(binding.project_id, op_id), RecoveryOperation)
    assert fresh2.read_operation(op_id).phase == "awaiting_precheck"  # type: ignore[union-attr]
    assert isinstance(
        fresh2.record_precheck_result(
            binding.project_id, op_id, _precheck(op_id, binding.project_id, Incarnation("gen-2"), passed=True)
        ),
        RecoveryOperation,
    )

    # Crash 4B: confirm committed atomically (enabled=True, fence cleared, confirmed_recoveries recorded).
    _crash_on_call(monkeypatch, fresh2, "_save_receipt")
    with pytest.raises(_InjectedCrash):
        fresh2.confirm_enablement(binding.project_id, op_id, confirm_generation=Incarnation("gen-2"))
    monkeypatch.undo()

    _reg3, fresh3 = _fresh_store(paths)
    monkeypatch.setattr(qexp_storage, "ensure_file_and_parent_durable", _fail_registry_durable)
    with pytest.raises(MachineError) as dur_exc_4b:
        fresh3.confirm_enablement(binding.project_id, op_id, confirm_generation=Incarnation("gen-2"))
    assert dur_exc_4b.value.code == "recovery_registry_durability_error"
    assert fresh3.read_receipt(op_id) is None
    assert fresh3.read_operation(op_id).phase == "awaiting_confirmation"  # type: ignore[union-attr]
    assert binding.project_id not in reg2.load_uncached().active_recoveries
    assert op_id in reg2.load_uncached().confirmed_recoveries
    monkeypatch.undo()

    receipt = fresh3.confirm_enablement(binding.project_id, op_id, confirm_generation=Incarnation("gen-2"))
    assert isinstance(receipt, RecoveryReceipt)
    assert fresh3.read_operation(op_id).phase == "confirmed"  # type: ignore[union-attr]
    assert binding.project_id not in reg2.load_uncached().active_recoveries


def test_cross_root_rebind_and_strict_validation(tmp_path: Path) -> None:
    paths, registry, _ledger, store, binding, _shared_root = _setup_fixture(tmp_path)
    new_root = tmp_path / "shared-new" / ".qexp"
    new_root.mkdir(parents=True)
    symlink_root = tmp_path / "shared-symlink"
    symlink_root.symlink_to(new_root)

    bad_proof = _proof(binding, shared_root=str(symlink_root))
    bad_preview = store.preview(binding.project_id, bad_proof)
    with pytest.raises(RegistryError, match="symlink component"):
        store.prepare(
            binding.project_id,
            operation_id=OperationId("op-rec-badroot"),
            expected_digest=bad_preview.expected_digest,
            shared_proof=bad_proof,
        )

    op_id = OperationId("op-rec-rebind-01")
    proof = _proof(binding, shared_root=str(new_root))
    preview = store.preview(binding.project_id, proof)
    assert isinstance(
        store.prepare(
            binding.project_id, operation_id=op_id, expected_digest=preview.expected_digest, shared_proof=proof
        ),
        RecoveryOperation,
    )
    assert isinstance(store.install_disabled_successor(binding.project_id, op_id), RecoveryOperation)
    assert registry.load_uncached().bindings[0].shared_root == str(new_root)
    assert isinstance(
        store.record_precheck_result(
            binding.project_id, op_id, _precheck(op_id, binding.project_id, Incarnation("gen-2"), passed=True)
        ),
        RecoveryOperation,
    )
    receipt = store.confirm_enablement(binding.project_id, op_id, confirm_generation=Incarnation("gen-2"))
    assert isinstance(receipt, RecoveryReceipt)
    assert receipt.shared_root == str(new_root)

    receipt_path = paths.project_recovery_dir / "receipts" / f"{op_id.value}.json"
    raw_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    raw_receipt["receipt_digest"] = "0" * 64
    receipt_path.write_text(json.dumps(raw_receipt), encoding="utf-8")
    with pytest.raises(MachineError, match="receipt_digest mismatch"):
        store.read_receipt(op_id)

    with pytest.raises(MachineError):
        _proof(binding, retired_generation=Incarnation("gen-1"), successor_generation=Incarnation("gen-1"))
    with pytest.raises(MachineError):
        _precheck(
            op_id, binding.project_id, Incarnation("gen-2"), passed=True, failure_reasons=(ReasonRef("machine", "bad"),)
        )
    other_paths = MachinePaths(tmp_path / "other-runtime", allow_volatile_for_test=True)
    with pytest.raises(MachineError, match="roots must match"):
        RecoveryStore(other_paths, registry, CapacityLedger(paths))

    bad_id = OperationId("op-rec-badver")
    ops_dir = paths.project_recovery_dir / "ops"
    bad_op_path = ops_dir / f"{bad_id.value}.json"
    bad_op_path.write_text(json.dumps({"schema_version": 2.0, "operation_id": bad_id.value}), encoding="utf-8")
    with pytest.raises(MachineError):
        store.read_operation(bad_id)

    mismatched_id = OperationId("op-rec-mismatch")
    (ops_dir / f"{mismatched_id.value}.json").write_text(
        (ops_dir / f"{op_id.value}.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    with pytest.raises(MachineError, match="filename disagrees"):
        store.read_operation(mismatched_id)


def test_confirmed_recoveries_compaction_near_limit_op_id_reuse_and_null_rejection(tmp_path: Path) -> None:
    """R4: finalized confirmed_recoveries compact safely at cap, op_id reuse stays blocked, explicit null rejected."""
    paths, reg, _ledger, store, binding, _shared_root = _setup_fixture(tmp_path)

    # Reject explicit JSON null for confirmed_recoveries in RegistrySnapshot.from_dict.
    raw_valid = reg.load_uncached().to_dict()
    with pytest.raises(RegistryError, match="confirmed_recoveries must be an object"):
        RegistrySnapshot.from_dict({**raw_valid, "confirmed_recoveries": None})

    # Complete one real recovery, confirm it auto-prunes confirmed_recoveries to empty, and blocks op_id reuse.
    first_op = OperationId("op-rec-pruned-0001")
    proof1 = _proof(binding, retired_generation=Incarnation("gen-1"), successor_generation=Incarnation("gen-2"))
    prev1 = store.preview(binding.project_id, proof1)
    assert isinstance(
        store.prepare(
            binding.project_id, operation_id=first_op, expected_digest=prev1.expected_digest, shared_proof=proof1
        ),
        RecoveryOperation,
    )
    assert isinstance(store.install_disabled_successor(binding.project_id, first_op), RecoveryOperation)
    assert isinstance(
        store.record_precheck_result(
            binding.project_id, first_op, _precheck(first_op, binding.project_id, Incarnation("gen-2"), passed=True)
        ),
        RecoveryOperation,
    )
    first_receipt = store.confirm_enablement(binding.project_id, first_op, confirm_generation=Incarnation("gen-2"))
    assert isinstance(first_receipt, RecoveryReceipt)
    assert reg.load_uncached().confirmed_recoveries == {}

    # Even if ops/<first_op>.json were removed, receipts/<first_op>.json still blocks op_id reuse in prepare().
    (paths.project_recovery_dir / "ops" / f"{first_op.value}.json").unlink()
    proof2 = _proof(
        reg.load_uncached().bindings[0],
        retired_generation=Incarnation("gen-2"),
        successor_generation=Incarnation("gen-3"),
    )
    prev2 = store.preview(binding.project_id, proof2)
    with pytest.raises(MachineError, match="already confirmed"):
        store.prepare(
            binding.project_id, operation_id=first_op, expected_digest=prev2.expected_digest, shared_proof=proof2
        )

    # Seed MAX_CONFIRMED_RECOVERIES finalized records in projects-registry.json (simulating pre-prune crashes)
    # and prove a new recovery auto-compacts them cleanly without hitting MAX_CONFIRMED_RECOVERIES or REGISTRY_MAX_BYTES.
    snap = reg.load_uncached()
    seeded_confirmed: dict[str, dict[str, object]] = {}
    ops_dir = paths.project_recovery_dir / "ops"
    receipts_dir = paths.project_recovery_dir / "receipts"
    for idx in range(MAX_CONFIRMED_RECOVERIES):
        oid = OperationId(f"op-rec-seed-{idx:04d}")
        # Re-key receipt & confirmed op for this seeded op so compaction validates durability & digest.
        seeded_proof = _proof(
            binding, retired_generation=Incarnation("gen-1"), successor_generation=Incarnation("gen-2")
        )
        seeded_pre = _precheck(oid, binding.project_id, Incarnation("gen-2"), passed=True)
        seeded_receipt_dict = first_receipt.to_dict()
        seeded_receipt_dict["operation_id"] = oid.value
        seeded_receipt_dict["precheck_digest"] = seeded_pre.precheck_digest.value
        body = {k: v for k, v in seeded_receipt_dict.items() if k != "receipt_digest"}
        from qqtools.plugins.qexp.storage import canonical_json_bytes, canonical_json_digest

        seeded_digest = Digest(canonical_json_digest(body))
        seeded_receipt_dict["receipt_digest"] = seeded_digest.value
        (receipts_dir / f"{oid.value}.json").write_bytes(canonical_json_bytes(seeded_receipt_dict))
        seeded_op = RecoveryOperation(
            schema_version=2,
            operation_id=oid,
            project_id=binding.project_id,
            shared_root=binding.shared_root,
            machine_name=binding.machine_name,
            previous_generation=Incarnation("gen-1"),
            successor_generation=Incarnation("gen-2"),
            expected_digest=prev1.expected_digest,
            phase="confirmed",
            registry_revision=first_receipt.registry_revision,
            shared_proof=seeded_proof,
            precheck_outcome=seeded_pre,
            created_at=first_receipt.confirmed_at,
            updated_at=first_receipt.confirmed_at,
            confirmed_at=first_receipt.confirmed_at,
            confirmed_registry_revision=first_receipt.registry_revision,
            receipt_digest=seeded_digest,
        )
        (ops_dir / f"{oid.value}.json").write_text(json.dumps(seeded_op.to_dict()), encoding="utf-8")
        seeded_rec = ConfirmedRecoveryRecord(
            operation_id=oid,
            project_id=binding.project_id,
            successor_generation=Incarnation("gen-2"),
            confirmed_at=first_receipt.confirmed_at,
            registry_revision=first_receipt.registry_revision,
            receipt_digest=seeded_digest,
        )
        seeded_confirmed[oid.value] = seeded_rec.to_dict()
    raw_full = snap.to_dict()
    raw_full["confirmed_recoveries"] = seeded_confirmed
    paths.projects_registry_file.write_text(json.dumps(raw_full), encoding="utf-8")
    assert len(reg.load_uncached().confirmed_recoveries) == MAX_CONFIRMED_RECOVERIES

    # Now execute recovery #129 — confirm_enablement auto-compacts all 128 finalized entries and succeeds!
    op_129 = OperationId("op-rec-129")
    prev_129 = store.preview(binding.project_id, proof2)
    assert isinstance(
        store.prepare(
            binding.project_id, operation_id=op_129, expected_digest=prev_129.expected_digest, shared_proof=proof2
        ),
        RecoveryOperation,
    )
    assert isinstance(store.install_disabled_successor(binding.project_id, op_129), RecoveryOperation)
    assert isinstance(
        store.record_precheck_result(
            binding.project_id, op_129, _precheck(op_129, binding.project_id, Incarnation("gen-3"), passed=True)
        ),
        RecoveryOperation,
    )
    rec_129 = store.confirm_enablement(binding.project_id, op_129, confirm_generation=Incarnation("gen-3"))
    assert isinstance(rec_129, RecoveryReceipt)
    assert reg.load_uncached().confirmed_recoveries == {}
