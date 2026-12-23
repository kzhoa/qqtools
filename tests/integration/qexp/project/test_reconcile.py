"""Integration tests for ``qexp_v2.project.reconcile`` (G1-P16)."""

from __future__ import annotations

import errno
import os
import secrets
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, storage
from qqtools.plugins.qexp.machine.responsibilities import (
    CloseExistingClaimAction,
    HoldAndReconcileAction,
    LocalResponsibilityRecord,
    LocalResponsibilityState,
    ReleaseClaimOfferAction,
    ResponsibilityExecution,
    ResponsibilityIdentity,
    ResponsibilityResources,
    ResponsibilitySendGate,
    ResponsibilitySettlement,
    RetainProcessAndEvidenceAction,
    ScopedResolution,
    VerifyTombstoneAndSettleAction,
    route_resolution,
)
from qqtools.plugins.qexp.project.config import REQUIRED_CLASS_A_CHECKS, MountQualificationRecord, ProjectConfigStore
from qqtools.plugins.qexp.project.events import ProjectReasonCode
from qqtools.plugins.qexp.project.format import initialize_shared_root
from qqtools.plugins.qexp.project.layout import ProjectLayout
from qqtools.plugins.qexp.project.locks import LockSpec, ProjectLockManager
from qqtools.plugins.qexp.project.reconcile import ReconcileMode, ReconcileService, ReconcileTxRequest, Resolution
from qqtools.plugins.qexp.project.task_cell import (
    TASK_HOT_DECISIONS_MAX_ITEMS,
    TaskActor,
    TaskAggregate,
    TaskCellStore,
    TaskSchedulingState,
    TaskSpecRef,
    TaskTombstone,
    TxDecisionRecord,
)
from qqtools.plugins.qexp.project.tx import ProjectTx

_UTC = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
_UTC_STR = "2026-12-21T12:00:00Z"
_PROJECT_ID = kernel.ProjectId("proj-reconcile-test")
_TASK_ID = kernel.TaskId("0123456789ab")
_ATTEMPT_ID = kernel.AttemptId(_TASK_ID, 1)
_ACQ_ID = kernel.AcquisitionId("acq-1")
_GROUP = kernel.GroupName("alpha")
_MACHINE = kernel.MachineName("gpu-01")
_RUNTIME_ID = kernel.RuntimeId("a" * 64)
_OP_ID = kernel.OperationId("op-cleanup-1")
_DIGEST = kernel.Digest("b" * 64)


def _actor(
    principal: kernel.PrincipalKind,
    *,
    delegator: kernel.PrincipalKind | None = None,
) -> kernel.VerifiedActor:
    caps = kernel.effective_capabilities(principal, delegator=delegator)
    needs_claim_meta = kernel.PrincipalCapabilities.CLAIM_AND_RENEW in caps
    return kernel.VerifiedActor(
        principal=principal,
        machine_name=_MACHINE,
        capabilities=caps,
        delegator=delegator,
        runtime_id=_RUNTIME_ID if needs_claim_meta else None,
        executor_epoch=kernel.Epoch(1) if needs_claim_meta else None,
        registration_generation=kernel.Incarnation("reg-gen-1") if needs_claim_meta else None,
    )


def _install_class_a(layout: ProjectLayout, store: storage.DurableStore, locks: ProjectLockManager) -> None:
    config = ProjectConfigStore(layout, storage=store, locks=locks)
    config.write_mount_qualification(
        MountQualificationRecord(
            qualified=True,
            qualification_mode="two_endpoint",
            class_a_qualified=True,
            canonical_shared_root=os.fspath(layout.shared_root),
            qualified_at="2026-12-21T11:50:00Z",
            endpoints=("host-a", "host-b"),
            report_digest=kernel.Digest("c" * 64),
            checks=tuple((name, True) for name in sorted(REQUIRED_CLASS_A_CHECKS)),
        )
    )


class _SpyLockManager(ProjectLockManager):
    def __init__(self, layout: ProjectLayout) -> None:
        super().__init__(layout)
        self.acquired_specs: list[tuple[tuple[int, str, str], ...]] = []

    def acquire_specs(self, specs: Sequence[LockSpec]) -> Any:
        snapshot = tuple(sorted((spec.key.rank, spec.mode, spec.key.canonical_path) for spec in specs))
        self.acquired_specs.append(snapshot)
        return super().acquire_specs(specs)


def _setup(
    tmp_path: Path,
    *,
    require_class_a: bool = False,
    install_class_a: bool = False,
) -> tuple[ProjectLayout, storage.DurableStore, _SpyLockManager, TaskCellStore, ProjectTx, ReconcileService]:
    store = storage.DurableStore()
    root = tmp_path / "proj" / ".qexp"
    initialize_shared_root(root, storage=store, project_id=_PROJECT_ID, created_at=_UTC)
    layout = ProjectLayout(root)
    locks = _SpyLockManager(layout)
    if install_class_a:
        _install_class_a(layout, store, locks)
    task_store = TaskCellStore(layout, storage=store, locks=locks)
    project_tx = ProjectTx(
        layout,
        project_id=_PROJECT_ID,
        storage=store,
        locks=locks,
        require_class_a_for_multiwriter=require_class_a,
    )
    service = ReconcileService(
        layout,
        project_id=_PROJECT_ID,
        storage=store,
        locks=locks,
        task_store=task_store,
        project_tx=project_tx,
        require_class_a_for_multiwriter=require_class_a,
    )
    return layout, store, locks, task_store, project_tx, service


def _create_task(
    task_store: TaskCellStore,
    project_tx: ProjectTx,
    *,
    task_id: kernel.TaskId = _TASK_ID,
    tx_id: kernel.TxId | None = None,
    actor: kernel.VerifiedActor | None = None,
) -> TaskAggregate:
    init_tx = tx_id if tx_id is not None else kernel.TxId("tx-init-1")
    init_actor = actor if actor is not None else _actor(kernel.PrincipalKind.LIVE_AGENT)
    nonce = kernel.Nonce(secrets.token_hex(16))

    def _build(current: TaskAggregate | None) -> tuple[TaskAggregate, Any, tuple[()]]:
        assert current is None
        spec = TaskSpecRef(
            lane=kernel.Lane.GPU,
            requested_gpus=1,
            requested_cpus=None,
            working_directory="/tmp",
            spec_digest=kernel.Digest("1" * 64),
            inline_spec={"command": ["python", "train.py"]},
        )
        decision = TxDecisionRecord(
            tx_id=init_tx,
            subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
            op_kind="task_create",
            outcome="committed",
            commit_nonce=nonce.value,
            input_digest=kernel.Digest("2" * 64),
            rev=1,
            summary={"note": "created"},
        )
        agg = TaskAggregate(
            task_id=task_id,
            name="train-job",
            created_at=_UTC_STR,
            updated_at=_UTC_STR,
            phase="queued",
            phase_changed_at=_UTC_STR,
            spec_ref=spec,
            placement=kernel.TaskPlacement(mode=kernel.PlacementMode.GROUP),
            scheduling=TaskSchedulingState(queue_rank=10),
            actor=TaskActor.from_verified(init_actor),
            group_name=_GROUP,
            group_seq=1,
        )
        return task_store.prepare_overflows(agg, tx_id=init_tx, add_decisions=(decision,)) + ((),)

    result = task_store.publish_task_via_tx(
        project_tx,
        task_id,
        expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
        tx_id=init_tx,
        build_update=_build,
        actor=init_actor,
        updated_at=_UTC_STR,
        commit_nonce=nonce,
    )
    assert result.outcome == "won" and result.task is not None
    return result.task


def _append_decision(
    task_store: TaskCellStore,
    project_tx: ProjectTx,
    task: TaskAggregate,
    *,
    tx_id: kernel.TxId,
    subject_kind: kernel.TxSubjectKind = kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
    outcome: str = "committed",
    input_digest: kernel.Digest = _DIGEST,
    summary: dict[str, Any] | None = None,
) -> TaskAggregate:
    assert task.rev is not None
    actor = _actor(kernel.PrincipalKind.LIVE_AGENT)
    nonce = kernel.Nonce(secrets.token_hex(16))

    def _build(current: TaskAggregate | None) -> tuple[TaskAggregate, Any, tuple[()]]:
        assert current is not None and current.rev is not None
        rec = TxDecisionRecord(
            tx_id=tx_id,
            subject_kind=subject_kind,
            op_kind=f"op_{subject_kind.value}",
            outcome=outcome,  # type: ignore[arg-type]
            commit_nonce=nonce.value,
            input_digest=input_digest,
            rev=current.rev.value + 1,
            summary=summary or {},
        )
        bounded, pre_commit = task_store.prepare_overflows(
            current,
            tx_id=tx_id,
            add_decisions=(rec,),
            updated_at=_UTC_STR,
        )
        return bounded, pre_commit, ()

    res = task_store.publish_task_via_tx(
        project_tx,
        task.task_id,
        expected_rev=kernel.ExpectedRevision(task.rev),
        tx_id=tx_id,
        build_update=_build,
        actor=actor,
        updated_at=_UTC_STR,
        commit_nonce=nonce,
    )
    assert res.outcome == "won" and res.task is not None
    return res.task


def _make_responsibility(
    tx_id: kernel.TxId,
    *,
    acquisition_id: kernel.AcquisitionId = _ACQ_ID,
    attempt_id: kernel.AttemptId | None = None,
) -> LocalResponsibilityRecord:
    state = LocalResponsibilityState.MAY_HAVE_SENT if attempt_id is None else LocalResponsibilityState.AUTH_PENDING
    return LocalResponsibilityRecord(
        schema_version=2,
        acquisition_id=acquisition_id,
        rev=2,
        state=state,
        capacity_held=True,
        identity=ResponsibilityIdentity(
            runtime_id=_RUNTIME_ID,
            project_id=_PROJECT_ID,
            shared_root="/tmp/proj/.qexp",
            machine_name=_MACHINE,
            binding_generation=kernel.Incarnation("reg-gen-1"),
            task_id=_TASK_ID,
            group_name=_GROUP,
            attempt_id=attempt_id,
            attempt_number=None if attempt_id is None else attempt_id.attempt_number,
            fencing_token=None if attempt_id is None else kernel.FencingToken(1),
        ),
        resources=ResponsibilityResources(
            lane="gpu",
            gpu_ids=(0,),
            cpu_slots=None,
            admission_role="primary",
            admitted_as_borrow=False,
            borrow_grant_id=None,
            gpu_limit_gpus=None,
            group_worker_set_epoch=None,
            worker_state_epoch=None,
        ),
        send_gate=ResponsibilitySendGate(
            tx_id=tx_id,
            executor_epoch=kernel.Epoch(1),
            request_id=kernel.RequestId("req-1"),
            committed_at=_UTC_STR,
        ),
        execution=ResponsibilityExecution(),
        settlement=ResponsibilitySettlement(),
        cleanup_receipt=None,
        created_at=_UTC_STR,
        updated_at=_UTC_STR,
    )


def _to_scoped(res: Resolution) -> ScopedResolution:
    assert res.input_digest is not None
    return ScopedResolution(
        authority_status=res.authority_status,
        effect_status=res.effect_status,
        subject_kind=res.subject_kind,
        decision=res.decision,
        task_id=res.task_id,
        attempt_id=res.attempt_id,
        acquisition_id=res.acquisition_id,
        tx_id=res.tx_id,
        input_digest=res.input_digest,
        current_disposition=res.current_disposition,
    )


# ---------------------------------------------------------------------------
# 1. Dual-mode capability matrix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "principal", "delegator", "allowed"),
    [
        ("execution_reconcile", kernel.PrincipalKind.LIVE_AGENT, None, True),
        ("execution_reconcile", kernel.PrincipalKind.WORKER, kernel.PrincipalKind.LIVE_AGENT, True),
        ("execution_reconcile", kernel.PrincipalKind.CLI_DRAIN, None, True),
        ("execution_reconcile", kernel.PrincipalKind.WORKER, kernel.PrincipalKind.CLI_DRAIN, True),
        ("execution_reconcile", kernel.PrincipalKind.CLI, None, False),
        ("execution_reconcile", kernel.PrincipalKind.WORKER, kernel.PrincipalKind.CLI, False),
        ("execution_reconcile", kernel.PrincipalKind.RUNNER, None, False),
        ("scope_fence_seal", kernel.PrincipalKind.LIVE_AGENT, None, True),
        ("scope_fence_seal", kernel.PrincipalKind.CLI, None, True),
        ("scope_fence_seal", kernel.PrincipalKind.WORKER, kernel.PrincipalKind.LIVE_AGENT, True),
        ("scope_fence_seal", kernel.PrincipalKind.WORKER, kernel.PrincipalKind.CLI, True),
        ("scope_fence_seal", kernel.PrincipalKind.CLI_DRAIN, None, False),
        ("scope_fence_seal", kernel.PrincipalKind.WORKER, kernel.PrincipalKind.CLI_DRAIN, False),
        ("scope_fence_seal", kernel.PrincipalKind.RUNNER, None, False),
    ],
)
def test_dual_mode_capability_matrix(
    tmp_path: Path,
    mode: ReconcileMode,
    principal: kernel.PrincipalKind,
    delegator: kernel.PrincipalKind | None,
    allowed: bool,
) -> None:
    _layout, _store, _locks, task_store, project_tx, service = _setup(tmp_path)
    _create_task(task_store, project_tx)
    actor = _actor(principal, delegator=delegator)
    req = ReconcileTxRequest(
        task_id=_TASK_ID,
        tx_id=kernel.TxId(f"tx-cap-{principal.value}-{delegator.value if delegator else 'none'}-{mode}"),
        subject_kind=kernel.TxSubjectKind.COMMIT_CLAIM,
        mode=mode,
        input_digest=_DIGEST,
    )
    if allowed:
        res = service.resolve_or_seal_tx(req, actor=actor, updated_at=_UTC)
        assert res.decision is kernel.TxDecisionStatus.SEALED_REJECTED
        assert res.effect_status is kernel.EffectStatus.PROVEN_NO_EFFECT
    else:
        with pytest.raises(kernel.CapabilityDeniedError):
            service.resolve_or_seal_tx(req, actor=actor, updated_at=_UTC)


# ---------------------------------------------------------------------------
# 2. Tombstone-first (B6) & absent task & lock stack precondition
# ---------------------------------------------------------------------------


def test_tombstone_first_returns_task_cleaned_and_routes_verify_tombstone(tmp_path: Path) -> None:
    layout, _store, _locks, task_store, _project_tx, service = _setup(tmp_path)
    tombstone = TaskTombstone(
        task_id=_TASK_ID,
        cleanup_obligation_id=_OP_ID,
        cleaned_at=_UTC_STR,
        cleaned_by_machine=_MACHINE,
        final_task_rev=kernel.Revision(7),
        required_machines=(_MACHINE,),
        last_attempt_number=2,
        fencing_epoch=3,
        group_name=_GROUP,
    )
    task_store.write_tombstone(tombstone)
    assert not layout.task_dir(_TASK_ID).exists()

    tx_id = kernel.TxId("tx-after-clean")
    res = service.resolve_or_seal_tx(
        ReconcileTxRequest(
            task_id=_TASK_ID,
            tx_id=tx_id,
            subject_kind=kernel.TxSubjectKind.COMMIT_CLAIM,
            input_digest=_DIGEST,
            acquisition_id=_ACQ_ID,
        ),
        actor=_actor(kernel.PrincipalKind.CLI_DRAIN),
        updated_at=_UTC,
    )
    assert res.decision is kernel.TxDecisionStatus.TASK_CLEANED
    assert res.authority_status is kernel.AuthorityStatus.CURRENT
    assert res.effect_status is not kernel.EffectStatus.PROVEN_NO_EFFECT
    assert res.effect_status is kernel.EffectStatus.COMMITTED
    assert res.winner_rev == kernel.Revision(7)
    assert res.reason == ProjectReasonCode.TASK_CLEANED.to_reason_ref()
    assert not layout.task_lock_file(_TASK_ID).exists()

    action = route_resolution(_make_responsibility(tx_id), _to_scoped(res))
    assert isinstance(action, VerifyTombstoneAndSettleAction)


def test_absent_task_without_tombstone_fails_closed_unknown(tmp_path: Path) -> None:
    _layout, _store, _locks, _task_store, _project_tx, service = _setup(tmp_path)
    res = service.resolve_or_seal_tx(
        ReconcileTxRequest(
            task_id=_TASK_ID,
            tx_id=kernel.TxId("tx-missing-task"),
            subject_kind=kernel.TxSubjectKind.COMMIT_CLAIM,
            input_digest=_DIGEST,
        ),
        actor=_actor(kernel.PrincipalKind.LIVE_AGENT),
        updated_at=_UTC,
    )
    assert res.effect_status is kernel.EffectStatus.UNKNOWN
    assert res.authority_status is kernel.AuthorityStatus.CURRENT
    assert res.reason == ProjectReasonCode.TASK_NOT_FOUND.to_reason_ref()


def test_rejects_non_empty_lock_stack_including_scope_locks(tmp_path: Path) -> None:
    _layout, _store, locks, task_store, project_tx, service = _setup(tmp_path)
    _create_task(task_store, project_tx)
    req = ReconcileTxRequest(
        task_id=_TASK_ID,
        tx_id=kernel.TxId("tx-held-scope"),
        subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
        mode="scope_fence_seal",
    )
    with locks.exclusive(locks.scope_key(kernel.ScopeKey("ready:catalog"))):
        with pytest.raises(storage.LockOrderViolationError):
            service.resolve_or_seal_tx(req, actor=_actor(kernel.PrincipalKind.CLI), updated_at=_UTC)


# ---------------------------------------------------------------------------
# 3. Hot & cold tx_decisions lookup hits (B1)
# ---------------------------------------------------------------------------


def test_hot_committed_and_sealed_hits_and_subject_kind_preservation(tmp_path: Path) -> None:
    _layout, _store, _locks, task_store, project_tx, service = _setup(tmp_path)
    task = _create_task(task_store, project_tx)
    committed_tx = kernel.TxId("tx-auth-commit")
    sealed_tx = kernel.TxId("tx-auth-sealed")
    digest_c = kernel.Digest("c" * 64)
    digest_s = kernel.Digest("d" * 64)
    task = _append_decision(
        task_store,
        project_tx,
        task,
        tx_id=committed_tx,
        subject_kind=kernel.TxSubjectKind.AUTHORIZE_LAUNCH,
        outcome="committed",
        input_digest=digest_c,
    )
    _append_decision(
        task_store,
        project_tx,
        task,
        tx_id=sealed_tx,
        subject_kind=kernel.TxSubjectKind.AUTHORIZE_LAUNCH,
        outcome="sealed_rejected",
        input_digest=digest_s,
        summary={"current_disposition": "custom_launch_denied_keep_claim"},
    )

    res_c = service.resolve_or_seal_tx(
        ReconcileTxRequest(
            task_id=_TASK_ID,
            tx_id=committed_tx,
            subject_kind=kernel.TxSubjectKind.COMMIT_CLAIM,
            input_digest=_DIGEST,
        ),
        actor=_actor(kernel.PrincipalKind.LIVE_AGENT),
        updated_at=_UTC,
    )
    assert res_c.decision is kernel.TxDecisionStatus.COMMITTED
    assert res_c.effect_status is kernel.EffectStatus.COMMITTED
    assert res_c.subject_kind is kernel.TxSubjectKind.AUTHORIZE_LAUNCH
    assert res_c.input_digest == digest_c
    assert res_c.decision_record is not None and res_c.decision_record.tx_id == committed_tx

    res_s = service.resolve_or_seal_tx(
        ReconcileTxRequest(
            task_id=_TASK_ID,
            tx_id=sealed_tx,
            subject_kind=kernel.TxSubjectKind.COMMIT_CLAIM,
            input_digest=_DIGEST,
        ),
        actor=_actor(kernel.PrincipalKind.LIVE_AGENT),
        updated_at=_UTC,
    )
    assert res_s.decision is kernel.TxDecisionStatus.SEALED_REJECTED
    assert res_s.effect_status is kernel.EffectStatus.PROVEN_NO_EFFECT
    assert res_s.subject_kind is kernel.TxSubjectKind.AUTHORIZE_LAUNCH
    assert res_s.input_digest == digest_s
    assert res_s.current_disposition == "custom_launch_denied_keep_claim"


def test_cold_archive_hits_for_committed_and_sealed_decisions_after_overflow(tmp_path: Path) -> None:
    _layout, _store, _locks, task_store, project_tx, service = _setup(tmp_path)
    task = _create_task(task_store, project_tx)
    early_committed = kernel.TxId("tx-early-commit")
    early_sealed = kernel.TxId("tx-early-sealed")
    task = _append_decision(
        task_store,
        project_tx,
        task,
        tx_id=early_committed,
        subject_kind=kernel.TxSubjectKind.COMMIT_CLAIM,
        outcome="committed",
        input_digest=kernel.Digest("1" * 64),
    )
    task = _append_decision(
        task_store,
        project_tx,
        task,
        tx_id=early_sealed,
        subject_kind=kernel.TxSubjectKind.AUTHORIZE_LAUNCH,
        outcome="sealed_rejected",
        input_digest=kernel.Digest("2" * 64),
    )
    for idx in range(TASK_HOT_DECISIONS_MAX_ITEMS + 4):
        task = _append_decision(
            task_store,
            project_tx,
            task,
            tx_id=kernel.TxId(f"tx-fill-{idx:03d}"),
            subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
        )

    assert early_committed.value not in task.tx_decisions.hot
    assert early_sealed.value not in task.tx_decisions.hot
    assert task.tx_decisions.cold_count >= 2

    res_c = service.resolve_or_seal_tx(
        ReconcileTxRequest(
            task_id=_TASK_ID,
            tx_id=early_committed,
            subject_kind=kernel.TxSubjectKind.COMMIT_CLAIM,
        ),
        actor=_actor(kernel.PrincipalKind.LIVE_AGENT),
        updated_at=_UTC,
    )
    assert res_c.decision is kernel.TxDecisionStatus.COMMITTED
    assert res_c.effect_status is kernel.EffectStatus.COMMITTED
    assert res_c.input_digest == kernel.Digest("1" * 64)

    res_s = service.resolve_or_seal_tx(
        ReconcileTxRequest(
            task_id=_TASK_ID,
            tx_id=early_sealed,
            subject_kind=kernel.TxSubjectKind.AUTHORIZE_LAUNCH,
        ),
        actor=_actor(kernel.PrincipalKind.CLI_DRAIN),
        updated_at=_UTC,
    )
    assert res_s.decision is kernel.TxDecisionStatus.SEALED_REJECTED
    assert res_s.effect_status is kernel.EffectStatus.PROVEN_NO_EFFECT
    assert res_s.input_digest == kernel.Digest("2" * 64)
    assert "claim_still_held" in res_s.current_disposition


# ---------------------------------------------------------------------------
# 4. Winning sealed_rejected across all 6 TxSubjectKind + full-table eviction + lock trace
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("subject_kind", "attempt_id", "expected_substr", "expected_action_cls"),
    [
        (kernel.TxSubjectKind.COMMIT_CLAIM, None, "provisional_releasable", ReleaseClaimOfferAction),
        (kernel.TxSubjectKind.AUTHORIZE_LAUNCH, _ATTEMPT_ID, "claim_still_held", CloseExistingClaimAction),
        (
            kernel.TxSubjectKind.TERMINATION_SIGNAL,
            _ATTEMPT_ID,
            "retain_process_and_evidence",
            RetainProcessAndEvidenceAction,
        ),
        (
            kernel.TxSubjectKind.TERMINAL_ATTEMPT,
            _ATTEMPT_ID,
            "retain_process_and_evidence",
            RetainProcessAndEvidenceAction,
        ),
        (
            kernel.TxSubjectKind.HISTORICAL_TERMINAL,
            _ATTEMPT_ID,
            "retain_process_and_evidence",
            RetainProcessAndEvidenceAction,
        ),
        (kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION, None, "not_committed", HoldAndReconcileAction),
    ],
)
def test_seal_rejected_all_six_subject_kinds_blocks_replay_and_aligns_with_route_resolution(
    tmp_path: Path,
    subject_kind: kernel.TxSubjectKind,
    attempt_id: kernel.AttemptId | None,
    expected_substr: str,
    expected_action_cls: type[Any],
) -> None:
    _layout, _store, _locks, task_store, project_tx, service = _setup(tmp_path)
    _create_task(task_store, project_tx)
    tx_id = kernel.TxId(f"tx-seal-{subject_kind.value}")
    req = ReconcileTxRequest(
        task_id=_TASK_ID,
        tx_id=tx_id,
        subject_kind=subject_kind,
        mode="execution_reconcile",
        input_digest=_DIGEST,
        attempt_id=attempt_id,
        acquisition_id=_ACQ_ID,
    )

    res = service.resolve_or_seal_tx(req, actor=_actor(kernel.PrincipalKind.LIVE_AGENT), updated_at=_UTC)
    assert res.decision is kernel.TxDecisionStatus.SEALED_REJECTED
    assert res.authority_status is kernel.AuthorityStatus.CURRENT
    assert res.effect_status is kernel.EffectStatus.PROVEN_NO_EFFECT
    assert res.subject_kind is subject_kind
    assert res.input_digest == _DIGEST
    assert expected_substr in res.current_disposition
    assert res.winner_rev == kernel.Revision(2)
    assert res.decision_record is not None and res.decision_record.outcome == "sealed_rejected"

    action = route_resolution(_make_responsibility(tx_id), _to_scoped(res))
    assert isinstance(action, expected_action_cls)

    # Re-resolving returns the exact same decision without advancing task rev.
    res_again = service.resolve_or_seal_tx(req, actor=_actor(kernel.PrincipalKind.LIVE_AGENT), updated_at=_UTC)
    assert res_again.winner_rev == kernel.Revision(2)
    assert res_again.decision is kernel.TxDecisionStatus.SEALED_REJECTED
    assert res_again.effect_status is kernel.EffectStatus.PROVEN_NO_EFFECT

    # Any subsequent task write attempting to reuse the sealed tx_id must fail.
    latest = task_store.read_task(_TASK_ID, ensure_durable=True)
    assert latest is not None and latest.rev == kernel.Revision(2)
    with pytest.raises(kernel.ConflictError) as exc_info:
        _append_decision(task_store, project_tx, latest, tx_id=tx_id, subject_kind=subject_kind)
    assert exc_info.value.code == "tx_decision_already_exists"


def test_seal_when_hot_table_full_triggers_cold_eviction_and_persists_durably(tmp_path: Path) -> None:
    _layout, _store, _locks, task_store, project_tx, service = _setup(tmp_path)
    task = _create_task(task_store, project_tx)
    for idx in range(14):
        task = _append_decision(
            task_store,
            project_tx,
            task,
            tx_id=kernel.TxId(f"tx-hot-{idx:03d}"),
            subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
        )
    # Hot table is saturated by the 4 KiB byte cap before reaching 32 items.
    prev_cold_count = task.tx_decisions.cold_count
    oldest_hot_key = min(task.tx_decisions.hot, key=lambda key: (task.tx_decisions.hot[key].rev, key))
    oldest_hot_tx = kernel.TxId(oldest_hot_key)
    oldest_outcome = task.tx_decisions.hot[oldest_hot_key].outcome
    assert len(task.tx_decisions.hot) < TASK_HOT_DECISIONS_MAX_ITEMS

    seal_tx = kernel.TxId("tx-seal-overflow")
    res = service.resolve_or_seal_tx(
        ReconcileTxRequest(
            task_id=_TASK_ID,
            tx_id=seal_tx,
            subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
            mode="scope_fence_seal",
        ),
        actor=_actor(kernel.PrincipalKind.CLI),
        updated_at=_UTC,
    )
    assert res.decision is kernel.TxDecisionStatus.SEALED_REJECTED
    assert res.effect_status is kernel.EffectStatus.PROVEN_NO_EFFECT

    reloaded = task_store.read_task(_TASK_ID, ensure_durable=True)
    assert reloaded is not None
    assert len(reloaded.tx_decisions.hot) <= TASK_HOT_DECISIONS_MAX_ITEMS
    assert reloaded.tx_decisions.cold_count > prev_cold_count
    assert seal_tx.value in reloaded.tx_decisions.hot
    assert oldest_hot_key not in reloaded.tx_decisions.hot

    # Evicted oldest entry remains resolvable from cold storage.
    oldest_res = service.resolve_or_seal_tx(
        ReconcileTxRequest(
            task_id=_TASK_ID,
            tx_id=oldest_hot_tx,
            subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
            mode="scope_fence_seal",
        ),
        actor=_actor(kernel.PrincipalKind.CLI),
        updated_at=_UTC,
    )
    expected_decision = (
        kernel.TxDecisionStatus.COMMITTED if oldest_outcome == "committed" else kernel.TxDecisionStatus.SEALED_REJECTED
    )
    expected_effect = (
        kernel.EffectStatus.COMMITTED if oldest_outcome == "committed" else kernel.EffectStatus.PROVEN_NO_EFFECT
    )
    assert oldest_res.decision is expected_decision
    assert oldest_res.effect_status is expected_effect


@pytest.mark.parametrize("require_class_a", [False, True])
def test_scope_fence_seal_acquires_only_schema_task_and_optional_config_locks(
    tmp_path: Path,
    require_class_a: bool,
) -> None:
    _layout, _store, locks, task_store, project_tx, service = _setup(
        tmp_path,
        require_class_a=require_class_a,
        install_class_a=require_class_a,
    )
    _create_task(task_store, project_tx)
    locks.acquired_specs.clear()

    res = service.resolve_or_seal_tx(
        ReconcileTxRequest(
            task_id=_TASK_ID,
            tx_id=kernel.TxId("tx-scope-seal-locks"),
            subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
            mode="scope_fence_seal",
        ),
        actor=_actor(kernel.PrincipalKind.CLI),
        updated_at=_UTC,
    )
    assert res.decision is kernel.TxDecisionStatus.SEALED_REJECTED
    assert res.effect_status is kernel.EffectStatus.PROVEN_NO_EFFECT
    all_ranks = {rank for batch in locks.acquired_specs for rank, _mode, _path in batch}
    assert 80 not in all_ranks and 81 not in all_ranks
    expected = [(10, "shared"), (50, "exclusive")]
    if require_class_a:
        expected.append((69, "shared"))
    tx_batches = [
        [(rank, mode) for rank, mode, _path in batch]
        for batch in locks.acquired_specs
        if any(rank == 50 for rank, _mode, _path in batch)
    ]
    assert tx_batches == [expected]


def test_cas_lost_retries_and_resolves_concurrent_winner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _layout, _store, _locks, task_store, project_tx, service = _setup(tmp_path)
    task = _create_task(task_store, project_tx)
    tx_id = kernel.TxId("tx-race-win")
    real_publish = task_store.publish_task_via_tx
    injected = [False]

    def _race_once(*args: Any, **kwargs: Any) -> Any:
        if not injected[0]:
            injected[0] = True
            _append_decision(
                task_store,
                project_tx,
                task,
                tx_id=tx_id,
                subject_kind=kernel.TxSubjectKind.COMMIT_CLAIM,
                outcome="committed",
                input_digest=kernel.Digest("9" * 64),
            )
        return real_publish(*args, **kwargs)

    monkeypatch.setattr(task_store, "publish_task_via_tx", _race_once)
    res = service.resolve_or_seal_tx(
        ReconcileTxRequest(
            task_id=_TASK_ID,
            tx_id=tx_id,
            subject_kind=kernel.TxSubjectKind.COMMIT_CLAIM,
            input_digest=_DIGEST,
        ),
        actor=_actor(kernel.PrincipalKind.LIVE_AGENT),
        updated_at=_UTC,
    )
    assert injected[0] is True
    assert res.decision is kernel.TxDecisionStatus.COMMITTED
    assert res.effect_status is kernel.EffectStatus.COMMITTED
    assert res.input_digest == kernel.Digest("9" * 64)


# ---------------------------------------------------------------------------
# 5. Indeterminate / durability failures -> EffectStatus.UNKNOWN
# ---------------------------------------------------------------------------


def test_cell_read_indeterminate_returns_unknown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _layout, _store, _locks, task_store, project_tx, service = _setup(tmp_path)
    _create_task(task_store, project_tx)
    real_cell = task_store.cell

    class _IndeterminateCellProxy:
        def __init__(self, inner: storage.VersionedCasCell) -> None:
            self._inner = inner

        def read_latest(self, *, ensure_durable: bool = False) -> storage.CellReadResult:
            return storage.CellReadIndeterminate("simulated_fsync_failure")

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    monkeypatch.setattr(task_store, "cell", lambda task_id: _IndeterminateCellProxy(real_cell(task_id)))
    res = service.resolve_or_seal_tx(
        ReconcileTxRequest(
            task_id=_TASK_ID,
            tx_id=kernel.TxId("tx-indeterminate"),
            subject_kind=kernel.TxSubjectKind.COMMIT_CLAIM,
            input_digest=_DIGEST,
        ),
        actor=_actor(kernel.PrincipalKind.LIVE_AGENT),
        updated_at=_UTC,
    )
    assert res.effect_status is kernel.EffectStatus.UNKNOWN
    assert res.reason == ProjectReasonCode.DURABILITY_UNKNOWN.to_reason_ref()


def test_corrupt_cold_decision_returns_unknown(tmp_path: Path) -> None:
    layout, _store, _locks, task_store, project_tx, service = _setup(tmp_path)
    task = _create_task(task_store, project_tx)
    evicted_tx = kernel.TxId("tx-corrupt-cold")
    task = _append_decision(task_store, project_tx, task, tx_id=evicted_tx)
    for idx in range(TASK_HOT_DECISIONS_MAX_ITEMS + 2):
        task = _append_decision(task_store, project_tx, task, tx_id=kernel.TxId(f"tx-ev-{idx:03d}"))

    cold_file = layout.task_decision_file(_TASK_ID, evicted_tx)
    assert cold_file.exists()
    cold_file.write_bytes(b"{corrupt json")

    res = service.resolve_or_seal_tx(
        ReconcileTxRequest(
            task_id=_TASK_ID,
            tx_id=evicted_tx,
            subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
        ),
        actor=_actor(kernel.PrincipalKind.LIVE_AGENT),
        updated_at=_UTC,
    )
    assert res.effect_status is kernel.EffectStatus.UNKNOWN
    assert res.reason == ProjectReasonCode.DURABILITY_UNKNOWN.to_reason_ref()


def test_tombstone_durability_failure_returns_unknown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _layout, store, _locks, task_store, _project_tx, service = _setup(tmp_path)
    task_store.write_tombstone(
        TaskTombstone(
            task_id=_TASK_ID,
            cleanup_obligation_id=_OP_ID,
            cleaned_at=_UTC_STR,
            cleaned_by_machine=_MACHINE,
            final_task_rev=kernel.Revision(4),
            required_machines=(_MACHINE,),
            last_attempt_number=1,
            fencing_epoch=1,
        )
    )

    def _boom(*_args: Any, **_kwargs: Any) -> None:
        raise OSError(errno.EIO, "fsync failed")

    monkeypatch.setattr(store, "ensure_file_and_parent_durable", _boom)
    res = service.resolve_or_seal_tx(
        ReconcileTxRequest(
            task_id=_TASK_ID,
            tx_id=kernel.TxId("tx-tomb-fsync-fail"),
            subject_kind=kernel.TxSubjectKind.COMMIT_CLAIM,
        ),
        actor=_actor(kernel.PrincipalKind.LIVE_AGENT),
        updated_at=_UTC,
    )
    assert res.decision is kernel.TxDecisionStatus.TASK_CLEANED
    assert res.effect_status is kernel.EffectStatus.UNKNOWN
    assert res.reason == ProjectReasonCode.DURABILITY_UNKNOWN.to_reason_ref()


def test_cas_unknown_outcome_returns_unknown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _layout, _store, _locks, task_store, project_tx, service = _setup(tmp_path)
    _create_task(task_store, project_tx)
    real_cell = task_store.cell

    class _UnknownCasCellProxy:
        def __init__(self, inner: storage.VersionedCasCell) -> None:
            self._inner = inner

        def cas_publish(self, *args: Any, **kwargs: Any) -> storage.CasOutcome:
            return storage.Unknown(stage="post_link", reason="dir fsync failed")

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    monkeypatch.setattr(task_store, "cell", lambda task_id: _UnknownCasCellProxy(real_cell(task_id)))
    res = service.resolve_or_seal_tx(
        ReconcileTxRequest(
            task_id=_TASK_ID,
            tx_id=kernel.TxId("tx-cas-unknown"),
            subject_kind=kernel.TxSubjectKind.COMMIT_CLAIM,
            input_digest=_DIGEST,
        ),
        actor=_actor(kernel.PrincipalKind.LIVE_AGENT),
        updated_at=_UTC,
    )
    assert res.effect_status is kernel.EffectStatus.UNKNOWN
    assert res.reason == ProjectReasonCode.DURABILITY_UNKNOWN.to_reason_ref()


# ---------------------------------------------------------------------------
# 6. Stale MutationFence
# ---------------------------------------------------------------------------


def test_stale_mutation_fence_returns_stale_fenced_unknown_without_writing(tmp_path: Path) -> None:
    layout, _store, _locks, task_store, project_tx, service = _setup(tmp_path)
    _create_task(task_store, project_tx)

    def _reject_fence() -> None:
        raise storage.MutationFenceError("executor epoch superseded")

    stale_fence = storage.MutationFence(root=layout.shared_root, before_write=_reject_fence)
    tx_id = kernel.TxId("tx-stale-fence")
    res = service.resolve_or_seal_tx(
        ReconcileTxRequest(
            task_id=_TASK_ID,
            tx_id=tx_id,
            subject_kind=kernel.TxSubjectKind.COMMIT_CLAIM,
            input_digest=_DIGEST,
        ),
        actor=_actor(kernel.PrincipalKind.LIVE_AGENT),
        fence=stale_fence,
        updated_at=_UTC,
    )
    assert res.authority_status is kernel.AuthorityStatus.STALE_FENCED
    assert res.effect_status is kernel.EffectStatus.UNKNOWN

    reloaded = task_store.read_task(_TASK_ID, ensure_durable=True)
    assert reloaded is not None
    assert reloaded.rev == kernel.Revision(1)
    assert tx_id.value not in reloaded.tx_decisions.hot


def test_reconcile_recovers_stored_identities_and_rejects_conflicting_replay_hot_and_cold(tmp_path: Path) -> None:
    _layout, _store, _locks, task_store, project_tx, service = _setup(tmp_path)
    task = _create_task(task_store, project_tx)
    acq_a = kernel.AcquisitionId("acq-a")
    acq_b = kernel.AcquisitionId("acq-b")
    attempt_1 = kernel.AttemptId(_TASK_ID, 1)
    attempt_2 = kernel.AttemptId(_TASK_ID, 2)
    tx_id = kernel.TxId("tx-auth-acq-a")

    sealed = service.resolve_or_seal_tx(
        ReconcileTxRequest(
            task_id=_TASK_ID,
            tx_id=tx_id,
            subject_kind=kernel.TxSubjectKind.AUTHORIZE_LAUNCH,
            mode="execution_reconcile",
            input_digest=_DIGEST,
            attempt_id=attempt_1,
            acquisition_id=acq_a,
        ),
        actor=_actor(kernel.PrincipalKind.LIVE_AGENT),
        updated_at=_UTC,
    )
    assert sealed.decision is kernel.TxDecisionStatus.SEALED_REJECTED
    assert sealed.effect_status is kernel.EffectStatus.PROVEN_NO_EFFECT
    assert sealed.attempt_id == attempt_1
    assert sealed.acquisition_id == acq_a

    # Hot-table replay omitting ids recovers stored acquisition A and attempt 1.
    hot_recovered = service.resolve_or_seal_tx(
        ReconcileTxRequest(
            task_id=_TASK_ID,
            tx_id=tx_id,
            subject_kind=kernel.TxSubjectKind.AUTHORIZE_LAUNCH,
        ),
        actor=_actor(kernel.PrincipalKind.LIVE_AGENT),
        updated_at=_UTC,
    )
    assert hot_recovered.effect_status is kernel.EffectStatus.PROVEN_NO_EFFECT
    assert hot_recovered.attempt_id == attempt_1
    assert hot_recovered.acquisition_id == acq_a

    # Hot-table replay with acquisition B fails closed as UNKNOWN and never closes B's claim.
    hot_acq_conflict = service.resolve_or_seal_tx(
        ReconcileTxRequest(
            task_id=_TASK_ID,
            tx_id=tx_id,
            subject_kind=kernel.TxSubjectKind.AUTHORIZE_LAUNCH,
            attempt_id=attempt_1,
            acquisition_id=acq_b,
        ),
        actor=_actor(kernel.PrincipalKind.LIVE_AGENT),
        updated_at=_UTC,
    )
    assert hot_acq_conflict.effect_status is kernel.EffectStatus.UNKNOWN
    assert hot_acq_conflict.authority_status is kernel.AuthorityStatus.CURRENT
    assert hot_acq_conflict.attempt_id == attempt_1
    assert hot_acq_conflict.acquisition_id == acq_a
    assert hot_acq_conflict.current_disposition == "decision_identity_mismatch"
    assert hot_acq_conflict.reason == ProjectReasonCode.TX_INDETERMINATE.to_reason_ref()
    action_hot = route_resolution(
        _make_responsibility(tx_id, acquisition_id=acq_b, attempt_id=attempt_1),
        _to_scoped(hot_acq_conflict),
    )
    assert isinstance(action_hot, HoldAndReconcileAction)
    assert not isinstance(action_hot, CloseExistingClaimAction)

    # Hot-table replay with a different attempt_id also fails closed as UNKNOWN.
    hot_attempt_conflict = service.resolve_or_seal_tx(
        ReconcileTxRequest(
            task_id=_TASK_ID,
            tx_id=tx_id,
            subject_kind=kernel.TxSubjectKind.AUTHORIZE_LAUNCH,
            attempt_id=attempt_2,
            acquisition_id=acq_a,
        ),
        actor=_actor(kernel.PrincipalKind.LIVE_AGENT),
        updated_at=_UTC,
    )
    assert hot_attempt_conflict.effect_status is kernel.EffectStatus.UNKNOWN
    assert hot_attempt_conflict.attempt_id == attempt_1
    assert hot_attempt_conflict.acquisition_id == acq_a
    assert hot_attempt_conflict.current_disposition == "decision_identity_mismatch"
    action_attempt = route_resolution(
        _make_responsibility(tx_id, acquisition_id=acq_a, attempt_id=attempt_2),
        _to_scoped(hot_attempt_conflict),
    )
    assert isinstance(action_attempt, HoldAndReconcileAction)

    # Evict the sealed decision to cold archive and verify identical protection.
    task = task_store.read_task(_TASK_ID, ensure_durable=True)
    assert task is not None
    for idx in range(TASK_HOT_DECISIONS_MAX_ITEMS + 2):
        task = _append_decision(
            task_store,
            project_tx,
            task,
            tx_id=kernel.TxId(f"tx-evict-id-{idx:03d}"),
            subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
        )
    assert tx_id.value not in task.tx_decisions.hot

    cold_recovered = service.resolve_or_seal_tx(
        ReconcileTxRequest(
            task_id=_TASK_ID,
            tx_id=tx_id,
            subject_kind=kernel.TxSubjectKind.AUTHORIZE_LAUNCH,
        ),
        actor=_actor(kernel.PrincipalKind.LIVE_AGENT),
        updated_at=_UTC,
    )
    assert cold_recovered.effect_status is kernel.EffectStatus.PROVEN_NO_EFFECT
    assert cold_recovered.attempt_id == attempt_1
    assert cold_recovered.acquisition_id == acq_a

    cold_acq_conflict = service.resolve_or_seal_tx(
        ReconcileTxRequest(
            task_id=_TASK_ID,
            tx_id=tx_id,
            subject_kind=kernel.TxSubjectKind.AUTHORIZE_LAUNCH,
            attempt_id=attempt_1,
            acquisition_id=acq_b,
        ),
        actor=_actor(kernel.PrincipalKind.LIVE_AGENT),
        updated_at=_UTC,
    )
    assert cold_acq_conflict.effect_status is kernel.EffectStatus.UNKNOWN
    assert cold_acq_conflict.authority_status is kernel.AuthorityStatus.CURRENT
    assert cold_acq_conflict.attempt_id == attempt_1
    assert cold_acq_conflict.acquisition_id == acq_a
    assert cold_acq_conflict.current_disposition == "decision_identity_mismatch"
    assert cold_acq_conflict.reason == ProjectReasonCode.TX_INDETERMINATE.to_reason_ref()
    action_cold = route_resolution(
        _make_responsibility(tx_id, acquisition_id=acq_b, attempt_id=attempt_1),
        _to_scoped(cold_acq_conflict),
    )
    assert isinstance(action_cold, HoldAndReconcileAction)
    assert not isinstance(action_cold, CloseExistingClaimAction)


def test_corrupt_stored_summary_identity_fails_closed_unknown(tmp_path: Path) -> None:
    _layout, _store, _locks, task_store, project_tx, service = _setup(tmp_path)
    task = _create_task(task_store, project_tx)
    bad_tx = kernel.TxId("tx-bad-summary-id")
    other_task_attempt = kernel.AttemptId(kernel.TaskId("abcdefghjkm9"), 1)
    _append_decision(
        task_store,
        project_tx,
        task,
        tx_id=bad_tx,
        subject_kind=kernel.TxSubjectKind.AUTHORIZE_LAUNCH,
        outcome="sealed_rejected",
        summary={"attempt_id": other_task_attempt.value, "acquisition_id": 123},
    )

    res = service.resolve_or_seal_tx(
        ReconcileTxRequest(
            task_id=_TASK_ID,
            tx_id=bad_tx,
            subject_kind=kernel.TxSubjectKind.AUTHORIZE_LAUNCH,
            acquisition_id=_ACQ_ID,
        ),
        actor=_actor(kernel.PrincipalKind.LIVE_AGENT),
        updated_at=_UTC,
    )
    assert res.effect_status is kernel.EffectStatus.UNKNOWN
    assert res.attempt_id is None
    assert res.acquisition_id is None
    assert res.current_disposition == "decision_identity_mismatch"
    assert res.reason == ProjectReasonCode.TX_INDETERMINATE.to_reason_ref()
