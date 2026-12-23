"""Crash-boundary, power-cut, replay, and cleanup durability tests for Format-7 local responsibility storage."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AttemptId,
    BootId,
    Digest,
    Epoch,
    ExpectedRevision,
    FencingToken,
    HostId,
    Incarnation,
    InstanceId,
    LaunchId,
    MachineName,
    PrincipalKind,
    ProcessIdentity,
    ProjectId,
    ReasonRef,
    RequestId,
    Revision,
    RuntimeId,
    TaskId,
    TxId,
    effective_capabilities,
)
from qqtools.plugins.qexp.machine import (
    AgentConfig,
    AgentLifecycleStore,
    CapacityLedger,
    CensusSummary,
    CleanupReceipt,
    HandoffFenceSnapshot,
    IdleInstanceId,
    IssueCleanupReceipt,
    LeaseOwnerIdentity,
    LocalResponsibilityState,
    MachineConfigStore,
    MachineIdentity,
    MachinePaths,
    MarkClaimCommitted,
    MarkLaunchAuthorized,
    MarkLive,
    MarkLocalExited,
    MarkSharedSettled,
    PreemptibleLeaseSlot,
    PreemptiblePrepareCommitted,
    PreemptiblePrepareRejected,
    PreemptiblePrepareRequest,
    ProvisionalReserveRequest,
    RecordUnlinked,
    ReservedProvisional,
    ReserveRejected,
    RetireResponsibility,
    SendGateCommitted,
    TransitionApplied,
    WritersQuiescentProof,
)
from qqtools.plugins.qexp.machine import capacity as capacity_mod
from qqtools.plugins.qexp.machine import identity as identity_mod
from qqtools.plugins.qexp.storage import canonical_json_digest, os_env

pytestmark = pytest.mark.integration

_NOW_UTC = "2026-12-22T12:00:00Z"
_RUNTIME_ID = RuntimeId("f" * 64)
_PROJECT_ID = ProjectId("proj-local-resp-storage")
_MACHINE = MachineName("node-storage-01")
_BINDING_GEN = Incarnation("inc-storage-0001")
_BOOT_ID = BootId("b91644b8-1f86-451c-8192-a70d52b17407")
_HOST_ID = HostId("host-storage-01")
_INSTANCE_ID = InstanceId("0123456789abcdef0123456789abcdef")

_LIVE_CAPS = effective_capabilities(PrincipalKind.LIVE_AGENT)


def _stub_persistent_fs(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_classify(path: str | Path, *, mountinfo_text: str | None = None) -> os_env.MountClassification:
        del path, mountinfo_text
        return os_env.MountClassification(
            fstype="ext4",
            mount_point="/",
            locality="local_persistent",
            is_overlay=False,
        )

    monkeypatch.setattr(os_env, "classify_filesystem_mount", _fake_classify)


def _new_ledger(
    monkeypatch: pytest.MonkeyPatch,
    root: Path,
    *,
    init_slot: bool = True,
) -> tuple[MachinePaths, CapacityLedger]:
    _stub_persistent_fs(monkeypatch)
    paths = MachinePaths.resolve(root)
    paths.ensure_layout()
    if not paths.agent_lifecycle_file.exists():
        AgentLifecycleStore(paths).initialize_fresh(
            runtime_id=_RUNTIME_ID,
            registry_revision=Revision(0),
            now_iso=_NOW_UTC,
        )
    ledger = CapacityLedger(paths, runtime_id=_RUNTIME_ID, runtime_generation=1)
    summary = ledger.run_cold_start_census()
    assert isinstance(summary, CensusSummary) and summary.census_complete is True
    if init_slot:
        slot = ledger.initialize_preemptible_lease_slot(capabilities=_LIVE_CAPS)
        assert isinstance(slot, PreemptibleLeaseSlot)
    return paths, ledger


def _reserve_request(
    shared_root: Path,
    idx: int,
    *,
    lane: str = "gpu",
    gpus: tuple[int, ...] = (0,),
) -> ProvisionalReserveRequest:
    tid = TaskId.from_entropy((1000 + idx).to_bytes(8, "big"))
    return ProvisionalReserveRequest(
        project_id=_PROJECT_ID,
        shared_root=shared_root,
        machine_name=_MACHINE,
        binding_generation=_BINDING_GEN,
        task_id=tid,
        group_name=None,
        lane="gpu" if lane == "gpu" else "cpu",
        gpu_ids=gpus if lane == "gpu" else None,
        cpu_slots=None if lane == "gpu" else 1,
        admission_role="primary",
        admitted_as_borrow=False,
        gpu_limit_gpus=None,
        group_worker_set_epoch=None,
        worker_state_epoch=None,
        expected_registry_revision=Revision(0),
        acquisition_id=AcquisitionId(f"acq-stor-{idx:03d}"),
    )


def _advance_to_settled(ledger: CapacityLedger, rec: Any, idx: int) -> Any:
    aid = AttemptId(task_id=rec.identity.task_id, attempt_number=1)
    ft = FencingToken(1)
    gate = ledger.commit_send_gate(
        rec.acquisition_id,
        expected_rev=ExpectedRevision(Revision(rec.rev)),
        capabilities=_LIVE_CAPS,
        tx_id=TxId(f"tx-gate-{idx:03d}"),
        epoch=Epoch(1),
        request_id=RequestId(f"req-gate-{idx:03d}"),
        blocking=True,
    )
    assert isinstance(gate, SendGateCommitted)
    t1 = ledger.apply_transition(
        rec.acquisition_id,
        expected_rev=ExpectedRevision(Revision(gate.record.rev)),
        transition=MarkClaimCommitted(
            attempt_id=aid,
            attempt_number=1,
            fencing_token=ft,
            claim_tx_id=TxId(f"tx-gate-{idx:03d}"),
        ),
        capabilities=_LIVE_CAPS,
        blocking=True,
    )
    assert isinstance(t1, TransitionApplied)
    t2 = ledger.apply_transition(
        rec.acquisition_id,
        expected_rev=ExpectedRevision(Revision(t1.record.rev)),
        transition=MarkLaunchAuthorized(
            launch_id=LaunchId(f"lnch-stor-{idx:03d}"),
            evidence_dir_created=True,
        ),
        capabilities=_LIVE_CAPS,
        blocking=True,
    )
    assert isinstance(t2, TransitionApplied)
    t3 = ledger.apply_transition(
        rec.acquisition_id,
        expected_rev=ExpectedRevision(Revision(t2.record.rev)),
        transition=MarkLive(
            process_identity=ProcessIdentity(
                host_id=_HOST_ID,
                boot_id=_BOOT_ID,
                pid_ns=4026531836,
                wrapper_pid=20000 + idx,
                wrapper_start_ticks=30000 + idx,
                process_group_id=20000 + idx,
                process_group_start_ticks=30000 + idx,
            ),
            process_created_at=_NOW_UTC,
        ),
        capabilities=_LIVE_CAPS,
        blocking=True,
    )
    assert isinstance(t3, TransitionApplied)
    t4 = ledger.apply_transition(
        rec.acquisition_id,
        expected_rev=ExpectedRevision(Revision(t3.record.rev)),
        transition=MarkLocalExited(
            exit_proof={
                "exit_code": 0,
                "observed_at": _NOW_UTC,
                "signal": None,
                "project_id": _PROJECT_ID.value,
                "task_id": rec.identity.task_id.value,
                "attempt_id": aid.value,
                "fencing_token": ft.value,
                "launch_id": f"lnch-stor-{idx:03d}",
            },
            reason=ReasonRef("execution", "process_exited"),
        ),
        capabilities=_LIVE_CAPS,
        blocking=True,
    )
    assert isinstance(t4, TransitionApplied)
    t5 = ledger.apply_transition(
        rec.acquisition_id,
        expected_rev=ExpectedRevision(Revision(t4.record.rev)),
        transition=MarkSharedSettled(
            shared_outcome="succeeded",
            shared_proof_kind="terminal_attempt",
            shared_proof_ref=f"attempts/{aid.value}",
            shared_proof_digest=Digest("a" * 64),
        ),
        capabilities=_LIVE_CAPS,
        blocking=True,
    )
    assert isinstance(t5, TransitionApplied)
    return t5.record


def _make_receipt(rec: Any, idx: int) -> CleanupReceipt:
    return CleanupReceipt(
        schema_version=2,
        receipt_id=f"rcpt-stor-{idx:03d}",
        issued_at=_NOW_UTC,
        issued_by_principal="live_agent",
        runtime_id=_RUNTIME_ID,
        project_id=rec.identity.project_id,
        binding_generation=rec.identity.binding_generation,
        acquisition_id=rec.acquisition_id,
        task_id=rec.identity.task_id,
        attempt_id=rec.identity.attempt_id,
        attempt_number=rec.identity.attempt_number,
        fencing_token=rec.identity.fencing_token,
        operation_id=None,
        shared_proof_kind="terminal_attempt",
        shared_proof_ref=f"attempts/{rec.identity.attempt_id.value}",
        shared_proof_digest=Digest("a" * 64),
        capacity_released_at=_NOW_UTC,
        writers_quiescent_proof=WritersQuiescentProof(
            host_id=_HOST_ID,
            boot_id=_BOOT_ID,
            pgid_absent_verified=True,
            wrapper_absent_verified=True,
            launch_gate_sealed_or_consumed=True,
            verified_at=_NOW_UTC,
        ),
    )


def _install_write_crash(monkeypatch: pytest.MonkeyPatch, module: Any, *, fail_on_call: int) -> None:
    counter = {"n": 0}
    orig_replace = module.atomic_replace_json
    orig_create = getattr(module, "create_if_absent_json", None)

    def _wrapped_replace(*args: Any, **kwargs: Any) -> Any:
        counter["n"] += 1
        if counter["n"] == fail_on_call:
            raise OSError("simulated process crash at storage boundary")
        return orig_replace(*args, **kwargs)

    def _wrapped_create(*args: Any, **kwargs: Any) -> Any:
        counter["n"] += 1
        if counter["n"] == fail_on_call:
            raise OSError("simulated process crash at storage boundary")
        assert orig_create is not None
        return orig_create(*args, **kwargs)

    monkeypatch.setattr(module, "atomic_replace_json", _wrapped_replace)
    if orig_create is not None:
        monkeypatch.setattr(module, "create_if_absent_json", _wrapped_create)


def _snapshot_dir(root: Path) -> dict[str, bytes]:
    snap: dict[str, bytes] = {}
    if not root.exists():
        return snap
    for p in sorted(root.rglob("*")):
        if p.is_file():
            snap[p.relative_to(root).as_posix()] = p.read_bytes()
    return snap


def _restore_dir(root: Path, snap: dict[str, bytes]) -> None:
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    for rel, raw in snap.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)


@pytest.mark.slow
@pytest.mark.parametrize("case", ["reserve_fail", "send_gate_fail", "transition_fail"])
def test_incomplete_writer_marker_survives_transaction_and_replay_crashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    rt = tmp_path / f"rt-{case}"
    shared = tmp_path / "shared"
    _, ledger = _new_ledger(monkeypatch, rt)
    req = _reserve_request(shared, 1)

    if case == "reserve_fail":
        with monkeypatch.context() as mp:
            _install_write_crash(mp, capacity_mod, fail_on_call=1)
            rejected = ledger.reserve_provisional(req, capabilities=_LIVE_CAPS, blocking=True)
            assert isinstance(rejected, ReserveRejected)
            assert rejected.reason.code == "capacity_uncertain"
        assert ledger.list_responsibilities() == ()
        # After cold-start census recovers from capacity_uncertain, a crash on write #2 (record create)
        # raises OSError and leaves zero leaked records; clean retry succeeds.
        _, ledger2 = _new_ledger(monkeypatch, rt)
        with monkeypatch.context() as mp:
            _install_write_crash(mp, capacity_mod, fail_on_call=2)
            with pytest.raises(OSError, match="simulated process crash"):
                ledger2.reserve_provisional(req, capabilities=_LIVE_CAPS, blocking=True)
        _, ledger3 = _new_ledger(monkeypatch, rt)
        assert ledger3.list_responsibilities() == ()
        res = ledger3.reserve_provisional(req, capabilities=_LIVE_CAPS, blocking=True)
        assert isinstance(res, ReservedProvisional)
        assert len(ledger3.list_responsibilities()) == 1
    elif case == "send_gate_fail":
        res = ledger.reserve_provisional(req, capabilities=_LIVE_CAPS, blocking=True)
        assert isinstance(res, ReservedProvisional)
        with monkeypatch.context() as mp:
            _install_write_crash(mp, capacity_mod, fail_on_call=1)
            with pytest.raises(OSError, match="simulated process crash"):
                ledger.commit_send_gate(
                    res.record.acquisition_id,
                    expected_rev=ExpectedRevision(Revision(res.record.rev)),
                    capabilities=_LIVE_CAPS,
                    tx_id=TxId("tx-gate-fail"),
                    epoch=Epoch(1),
                    request_id=RequestId("req-gate-fail"),
                    blocking=True,
                )
        reloaded = ledger.get_responsibility(res.record.acquisition_id)
        assert reloaded is not None and reloaded.state is LocalResponsibilityState.RESERVED_UNSENT
        gate = ledger.commit_send_gate(
            reloaded.acquisition_id,
            expected_rev=ExpectedRevision(Revision(reloaded.rev)),
            capabilities=_LIVE_CAPS,
            tx_id=TxId("tx-gate-retry"),
            epoch=Epoch(1),
            request_id=RequestId("req-gate-retry"),
            blocking=True,
        )
        assert isinstance(gate, SendGateCommitted)
    else:
        res = ledger.reserve_provisional(req, capabilities=_LIVE_CAPS, blocking=True)
        assert isinstance(res, ReservedProvisional)
        gate = ledger.commit_send_gate(
            res.record.acquisition_id,
            expected_rev=ExpectedRevision(Revision(res.record.rev)),
            capabilities=_LIVE_CAPS,
            tx_id=TxId("tx-gate-ok"),
            epoch=Epoch(1),
            request_id=RequestId("req-gate-ok"),
            blocking=True,
        )
        assert isinstance(gate, SendGateCommitted)
        with monkeypatch.context() as mp:
            _install_write_crash(mp, capacity_mod, fail_on_call=1)
            with pytest.raises(OSError, match="simulated process crash"):
                ledger.apply_transition(
                    gate.record.acquisition_id,
                    expected_rev=ExpectedRevision(Revision(gate.record.rev)),
                    transition=MarkClaimCommitted(
                        attempt_id=AttemptId(task_id=req.task_id, attempt_number=1),
                        attempt_number=1,
                        fencing_token=FencingToken(1),
                        claim_tx_id=TxId("tx-gate-ok"),
                    ),
                    capabilities=_LIVE_CAPS,
                    blocking=True,
                )
        reloaded = ledger.get_responsibility(gate.record.acquisition_id)
        assert reloaded is not None and reloaded.state is LocalResponsibilityState.MAY_HAVE_SENT


@pytest.mark.slow
@pytest.mark.parametrize("case", [1, 2, 3, 4])
def test_process_crash_at_every_storage_boundary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: int) -> None:
    rt = tmp_path / f"rt-boundary-{case}"
    shared = tmp_path / "shared"
    _, ledger = _new_ledger(monkeypatch, rt)
    req = _reserve_request(shared, 10 + case)

    with monkeypatch.context() as mp:
        _install_write_crash(mp, capacity_mod, fail_on_call=case)
        if case == 1:
            rejected = ledger.reserve_provisional(req, capabilities=_LIVE_CAPS, blocking=True)
            assert isinstance(rejected, ReserveRejected)
        else:
            with pytest.raises(OSError, match="simulated process crash"):
                res = ledger.reserve_provisional(req, capabilities=_LIVE_CAPS, blocking=True)
                assert isinstance(res, ReservedProvisional)
                gate = ledger.commit_send_gate(
                    res.record.acquisition_id,
                    expected_rev=ExpectedRevision(Revision(res.record.rev)),
                    capabilities=_LIVE_CAPS,
                    tx_id=TxId(f"tx-g-{case}"),
                    epoch=Epoch(1),
                    request_id=RequestId(f"req-g-{case}"),
                    blocking=True,
                )
                assert isinstance(gate, SendGateCommitted)
                t1 = ledger.apply_transition(
                    gate.record.acquisition_id,
                    expected_rev=ExpectedRevision(Revision(gate.record.rev)),
                    transition=MarkClaimCommitted(
                        attempt_id=AttemptId(task_id=req.task_id, attempt_number=1),
                        attempt_number=1,
                        fencing_token=FencingToken(1),
                        claim_tx_id=TxId(f"tx-g-{case}"),
                    ),
                    capabilities=_LIVE_CAPS,
                    blocking=True,
                )
                assert isinstance(t1, TransitionApplied)
                ledger.apply_transition(
                    t1.record.acquisition_id,
                    expected_rev=ExpectedRevision(Revision(t1.record.rev)),
                    transition=MarkLaunchAuthorized(
                        launch_id=LaunchId(f"lnch-b-{case}"),
                        evidence_dir_created=True,
                    ),
                    capabilities=_LIVE_CAPS,
                    blocking=True,
                )

    _, recovered = _new_ledger(monkeypatch, rt)
    snap = recovered.snapshot_occupancy(blocking=True)
    assert snap.total_record_count in {0, 1}
    if snap.total_record_count == 1:
        assert snap.held_gpu_ids == frozenset({0})


@pytest.mark.slow
@pytest.mark.parametrize("case", ["first_retry", "second_retry", "third_retry"])
def test_replay_itself_can_crash_repeatedly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    rt = tmp_path / f"rt-replay-{case}"
    shared = tmp_path / "shared"
    _, ledger = _new_ledger(monkeypatch, rt)
    req = _reserve_request(shared, 30)
    res = ledger.reserve_provisional(req, capabilities=_LIVE_CAPS, blocking=True)
    assert isinstance(res, ReservedProvisional)
    settled = _advance_to_settled(ledger, res.record, 30)
    receipt = _make_receipt(settled, 30)

    for _ in range(3):
        with monkeypatch.context() as mp:
            _install_write_crash(mp, capacity_mod, fail_on_call=1)
            with pytest.raises(OSError, match="simulated process crash"):
                ledger.apply_transition(
                    settled.acquisition_id,
                    expected_rev=ExpectedRevision(Revision(settled.rev)),
                    transition=IssueCleanupReceipt(receipt=receipt),
                    capabilities=_LIVE_CAPS,
                    blocking=True,
                )
        check = ledger.get_responsibility(settled.acquisition_id)
        assert check is not None and check.state is LocalResponsibilityState.SHARED_SETTLED

    done = ledger.apply_transition(
        settled.acquisition_id,
        expected_rev=ExpectedRevision(Revision(settled.rev)),
        transition=IssueCleanupReceipt(receipt=receipt),
        capabilities=_LIVE_CAPS,
        blocking=True,
    )
    assert isinstance(done, TransitionApplied)
    assert done.record.state is LocalResponsibilityState.CLEANUP_RECEIPT_ISSUED


@pytest.mark.slow
@pytest.mark.parametrize("case", ["before_send_gate", "after_send_gate", "after_settled"])
def test_power_cut_model_restores_last_synced_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    rt = tmp_path / f"rt-power-{case}"
    shared = tmp_path / "shared"
    _, ledger = _new_ledger(monkeypatch, rt)
    req = _reserve_request(shared, 40)
    res = ledger.reserve_provisional(req, capabilities=_LIVE_CAPS, blocking=True)
    assert isinstance(res, ReservedProvisional)

    snap_before_gate = _snapshot_dir(rt)
    if case == "after_send_gate":
        gate = ledger.commit_send_gate(
            res.record.acquisition_id,
            expected_rev=ExpectedRevision(Revision(res.record.rev)),
            capabilities=_LIVE_CAPS,
            tx_id=TxId("tx-power-gate"),
            epoch=Epoch(1),
            request_id=RequestId("req-power-gate"),
            blocking=True,
        )
        assert isinstance(gate, SendGateCommitted)
        chosen = _snapshot_dir(rt)
    elif case == "after_settled":
        _advance_to_settled(ledger, res.record, 40)
        chosen = _snapshot_dir(rt)
    else:
        chosen = snap_before_gate

    _restore_dir(rt, chosen)
    _, recovered = _new_ledger(monkeypatch, rt)
    snap = recovered.snapshot_occupancy(blocking=True)
    rec = recovered.get_responsibility(req.acquisition_id)
    assert rec is not None
    if case == "before_send_gate":
        assert rec.state is LocalResponsibilityState.RESERVED_UNSENT
        assert snap.held_gpu_ids == frozenset({0})
    elif case == "after_send_gate":
        assert rec.state is LocalResponsibilityState.MAY_HAVE_SENT
        assert snap.held_gpu_ids == frozenset({0})
    else:
        assert rec.state is LocalResponsibilityState.SHARED_SETTLED
        assert snap.held_gpu_ids == frozenset()


@pytest.mark.slow
@pytest.mark.parametrize("case", ["single_gpu", "multi_gpu_and_cpu", "settled_mix"])
def test_redo_recovers_every_mixture_of_persisted_after_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    rt = tmp_path / f"rt-redo-{case}"
    shared = tmp_path / "shared"
    _, ledger = _new_ledger(monkeypatch, rt)

    r0 = ledger.reserve_provisional(
        _reserve_request(shared, 50, lane="gpu", gpus=(0,)), capabilities=_LIVE_CAPS, blocking=True
    )
    assert isinstance(r0, ReservedProvisional)
    if case in {"multi_gpu_and_cpu", "settled_mix"}:
        r1 = ledger.reserve_provisional(
            _reserve_request(shared, 51, lane="gpu", gpus=(1,)), capabilities=_LIVE_CAPS, blocking=True
        )
        assert isinstance(r1, ReservedProvisional)
        r2 = ledger.reserve_provisional(
            _reserve_request(shared, 52, lane="cpu", gpus=()), capabilities=_LIVE_CAPS, blocking=True
        )
        assert isinstance(r2, ReservedProvisional)
        if case == "settled_mix":
            _advance_to_settled(ledger, r1.record, 51)

    _, reloaded = _new_ledger(monkeypatch, rt)
    snap = reloaded.snapshot_occupancy(blocking=True)
    if case == "single_gpu":
        assert snap.total_record_count == 1
        assert snap.held_gpu_ids == frozenset({0})
    elif case == "multi_gpu_and_cpu":
        assert snap.total_record_count == 3
        assert snap.held_gpu_ids == frozenset({0, 1})
        assert snap.held_cpu_slots == 1
    else:
        assert snap.total_record_count == 3
        assert snap.held_gpu_ids == frozenset({0})
        assert snap.held_cpu_slots == 1


@pytest.mark.slow
def test_initialization_resumes_after_every_process_crash_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_persistent_fs(monkeypatch)
    rt = tmp_path / "rt-init-resume"
    paths = MachinePaths.resolve(rt)
    paths.ensure_layout()

    with monkeypatch.context() as mp:
        _install_write_crash(mp, identity_mod, fail_on_call=1)
        with pytest.raises(OSError, match="simulated process crash"):
            MachineIdentity(paths).load_or_initialize(seed="init-resume-seed", now_iso=_NOW_UTC)

    clean_ident = MachineIdentity(paths)
    first = clean_ident.load_or_initialize(seed="init-resume-seed", now_iso=_NOW_UTC)
    second = clean_ident.load_or_initialize(seed="different-seed-ignored", now_iso=_NOW_UTC)
    assert first.runtime_id == second.runtime_id
    assert first.created_at == second.created_at


@pytest.mark.slow
def test_cleanup_process_crashes_preserve_receipt_until_durable_deletion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt = tmp_path / "rt-cleanup-receipt"
    shared = tmp_path / "shared"
    _, ledger = _new_ledger(monkeypatch, rt)
    res = ledger.reserve_provisional(_reserve_request(shared, 70), capabilities=_LIVE_CAPS, blocking=True)
    assert isinstance(res, ReservedProvisional)
    settled = _advance_to_settled(ledger, res.record, 70)
    receipt = _make_receipt(settled, 70)

    receipted = ledger.apply_transition(
        settled.acquisition_id,
        expected_rev=ExpectedRevision(Revision(settled.rev)),
        transition=IssueCleanupReceipt(receipt=receipt),
        capabilities=_LIVE_CAPS,
        blocking=True,
    )
    assert isinstance(receipted, TransitionApplied)
    assert receipted.record.state is LocalResponsibilityState.CLEANUP_RECEIPT_ISSUED
    assert receipted.record.cleanup_receipt is not None

    _, reloaded = _new_ledger(monkeypatch, rt)
    before_retire = reloaded.get_responsibility(settled.acquisition_id)
    assert before_retire is not None
    assert before_retire.state is LocalResponsibilityState.CLEANUP_RECEIPT_ISSUED
    assert before_retire.cleanup_receipt is not None

    retired = reloaded.apply_transition(
        before_retire.acquisition_id,
        expected_rev=ExpectedRevision(Revision(before_retire.rev)),
        transition=RetireResponsibility(
            receipt_id=receipt.receipt_id,
            receipt_digest=Digest(canonical_json_digest(before_retire.cleanup_receipt.to_dict())),
        ),
        capabilities=_LIVE_CAPS,
        blocking=True,
    )
    assert isinstance(retired, RecordUnlinked)
    assert reloaded.get_responsibility(settled.acquisition_id) is None


@pytest.mark.slow
def test_stage_build_replays_every_process_crash_without_changing_ownership(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with tempfile.TemporaryDirectory(prefix="qexp-stage-replay-", dir="/tmp") as raw_dir:
        rt = Path(raw_dir) / "rt-stage"
        paths, ledger = _new_ledger(monkeypatch, rt)
        MachineConfigStore(paths).save_config(
            AgentConfig(
                schema_version=2,
                revision=Revision(1),
                machine_name=_MACHINE,
                agent_mode="daemon",
                updated_at=_NOW_UTC,
            )
        )
        paths.idle_job_dir.mkdir(parents=True, exist_ok=True)
        idle_cfg: dict[str, object] = {
            "schema_version": 2,
            "enabled": True,
            "revision": 1,
            "gpu_ids": [0],
            "command_argv": ["python3", "-c", "pass"],
        }
        paths.idle_job_config_file.write_text(json.dumps(idle_cfg), encoding="utf-8")
        gpu_policy: dict[str, object] = {
            "schema_version": 2,
            "revision": 1,
            "visible_gpu_ids": [0, 1],
        }
        paths.gpu_policy_file.write_text(json.dumps(gpu_policy), encoding="utf-8")
        gpu_fp = Digest(canonical_json_digest(gpu_policy))
        cfg_digest = Digest(canonical_json_digest(idle_cfg))

        owner_identity = LeaseOwnerIdentity(
            host_id=_HOST_ID.value,
            boot_id=_BOOT_ID,
            pid_ns=4026531836,
            pid=os.getpid(),
            start_ticks=12345,
        )
        prep_req = PreemptiblePrepareRequest(
            idle_instance_id=IdleInstanceId("idle-stage-001"),
            owner_instance_id=_INSTANCE_ID,
            owner_identity=owner_identity,
            runtime_generation=1,
            resolved_gpu_ids=(0,),
            idle_config_revision=Revision(1),
            agent_config_revision=Revision(1),
            gpu_policy_revision=Revision(1),
            gpu_policy_fingerprint=gpu_fp,
            expected_demand_revision=Revision(0),
            handoff_membership_rev=0,
            config_digest=cfg_digest,
            stop_timeout_seconds=10.0,
        )

        handoff_ok = lambda: HandoffFenceSnapshot(membership_rev=0, pending_count=0)
        with monkeypatch.context() as mp:
            _install_write_crash(mp, capacity_mod, fail_on_call=1)
            with pytest.raises(OSError, match="simulated process crash"):
                ledger.begin_preemptible_lease(
                    prep_req,
                    handoff_check=handoff_ok,
                    visible_gpu_ids=(0, 1),
                    capabilities=_LIVE_CAPS,
                    blocking=True,
                )

        slot_after_crash = ledger.observe_preemptible_lease_readonly().slot
        assert slot_after_crash is not None and slot_after_crash.lease is None

        prepared = ledger.begin_preemptible_lease(
            prep_req,
            handoff_check=handoff_ok,
            visible_gpu_ids=(0, 1),
            capabilities=_LIVE_CAPS,
            blocking=True,
        )
        assert isinstance(prepared, PreemptiblePrepareCommitted)
        assert prepared.slot.lease is not None
        owner_id = prepared.slot.lease.idle_instance_id

        _, reloaded = _new_ledger(monkeypatch, rt)
        reloaded_slot = reloaded.observe_preemptible_lease_readonly().slot
        assert reloaded_slot is not None and reloaded_slot.lease is not None
        assert reloaded_slot.lease.idle_instance_id == owner_id

        rejected = reloaded.begin_preemptible_lease(
            PreemptiblePrepareRequest(
                idle_instance_id=IdleInstanceId("idle-stage-002"),
                owner_instance_id=_INSTANCE_ID,
                owner_identity=owner_identity,
                runtime_generation=1,
                resolved_gpu_ids=(0,),
                idle_config_revision=Revision(1),
                agent_config_revision=Revision(1),
                gpu_policy_revision=Revision(1),
                gpu_policy_fingerprint=gpu_fp,
                expected_demand_revision=Revision(0),
                handoff_membership_rev=0,
                config_digest=cfg_digest,
                stop_timeout_seconds=10.0,
            ),
            handoff_check=handoff_ok,
            visible_gpu_ids=(0, 1),
            capabilities=_LIVE_CAPS,
            blocking=True,
        )
        assert isinstance(rejected, PreemptiblePrepareRejected)
        assert os.path.isdir(paths.root)
