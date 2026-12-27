"""Pure unit tests for ``qexp_v2.isolation.{send_gate, arbiter}``."""

from __future__ import annotations

import ast
import copy
import pickle
from dataclasses import fields
from pathlib import Path
from types import MappingProxyType

import pytest

from qqtools.plugins.qexp.isolation.arbiter import (
    BACKOFF_BASE_SECONDS,
    BACKOFF_CAP_SECONDS,
    MAX_CRITICAL_CHAIN_CREDIT,
    MAX_PROGRESS_COLD_CREDIT,
    MAX_URGENT_AUTHORITY_BATCH,
    ProjectArbiter,
    WorkIntent,
)
from qqtools.plugins.qexp.isolation.contracts import (
    OPERATION_CONTRACTS,
    AdvanceObligationStepRequestPayload,
    AuthorizeLaunchRequestPayload,
    BindingKey,
    CommitClaimRequestPayload,
    CommitTerminalAttemptRequestPayload,
    CommitTerminationSignalRequestPayload,
    IsolationReasonCode,
    ObserveCandidatesRequestPayload,
    ObserveScopeStateRequestPayload,
    OperationKind,
    PortRequest,
    PublishMachineSnapshotRequestPayload,
    PublishProgressRequestPayload,
    ReconcileTxRequestPayload,
    SyncRunningAttemptRequestPayload,
    ValidateAndRenewRegistrationRequestPayload,
)
from qqtools.plugins.qexp.isolation.send_gate import (
    AdmitSend,
    AuthoritySnapshot,
    CommitSendGate,
    PendingGateSpec,
    SendGateError,
    SendGateTicket,
    SendGateTokenReusedError,
    StaleGateCompletion,
)
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AttemptId,
    Digest,
    Epoch,
    ExpectedRevision,
    FencingToken,
    Generation,
    Incarnation,
    InstanceId,
    LaunchId,
    MachineName,
    OperationId,
    PrincipalKind,
    ProjectId,
    RequestId,
    Revision,
    RuntimeId,
    TaskId,
    TxId,
    TxSubjectKind,
    effective_capabilities,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_RUNTIME_ID = RuntimeId("a" * 64)
_RUNTIME_ID_2 = RuntimeId("c" * 64)
_INSTANCE_ID = InstanceId("b" * 32)
_INSTANCE_ID_2 = InstanceId("d" * 32)
_DIGEST = Digest("1" * 64)
_MACHINE = MachineName("node-01")
_TASK_ID = TaskId("0123456789ab")
_ATTEMPT_ID = AttemptId(_TASK_ID, 1)
_ACQ_ID = AcquisitionId("acq-0001")
_OP_ID = OperationId("op-0001")
_TX_ID = TxId("tx-0001")
_TX_ID_2 = TxId("tx-0002")
_REQ_ID = RequestId("req-0001")
_REQ_ID_2 = RequestId("req-0002")
_LAUNCH_ID = LaunchId("launch-0001")


def _binding(idx: int = 0, *, runtime_id: RuntimeId = _RUNTIME_ID) -> BindingKey:
    return BindingKey(
        runtime_id=runtime_id,
        project_id=ProjectId(f"proj-{idx:03d}"),
        binding_gen=Incarnation(f"gen-{idx:04d}"),
    )


def _claim_request(
    *,
    binding_key: BindingKey | None = None,
    request_id: RequestId = _REQ_ID,
    tx_id: TxId = _TX_ID,
    registry_revision: Revision = Revision(5),
    binding_enabled: bool = True,
) -> PortRequest[CommitClaimRequestPayload]:
    bkey = _binding(0) if binding_key is None else binding_key
    caps = effective_capabilities(PrincipalKind.WORKER, delegator=PrincipalKind.LIVE_AGENT)
    payload = CommitClaimRequestPayload(
        task_id=_TASK_ID,
        acquisition_id=_ACQ_ID,
        machine_name=_MACHINE,
        lane="gpu",
        expected_task_rev=ExpectedRevision(Revision(1)),
        claim_digest=_DIGEST,
        gpu_ids=(0,),
    )
    return PortRequest(
        request_id=request_id,
        tx_id=tx_id,
        operation_kind=OperationKind.COMMIT_CLAIM,
        binding_key=bkey,
        canonical_shared_root="/srv/shared/proj-000",
        registry_revision=registry_revision,
        delegator_principal=PrincipalKind.LIVE_AGENT,
        actor_capabilities=caps,
        binding_enabled=binding_enabled,
        source_revisions=MappingProxyType({}),
        payload=payload,
    )


def _non_gate_request(kind: OperationKind) -> PortRequest[object]:
    caps = effective_capabilities(PrincipalKind.WORKER, delegator=PrincipalKind.LIVE_AGENT)
    payloads: dict[OperationKind, object] = {
        OperationKind.VALIDATE_AND_RENEW_REGISTRATION: ValidateAndRenewRegistrationRequestPayload(
            action="validate", machine_name=_MACHINE
        ),
        OperationKind.PUBLISH_MACHINE_SNAPSHOT: PublishMachineSnapshotRequestPayload(
            machine_name=_MACHINE,
            instance_id=_INSTANCE_ID,
            snapshot_seq=Revision(1),
            stop_snapshot=False,
            observed_at="2026-12-21T00:00:00Z",
        ),
        OperationKind.OBSERVE_SCOPE_STATE: ObserveScopeStateRequestPayload(scope_kind="quiescence"),
        OperationKind.OBSERVE_CANDIDATES: ObserveCandidatesRequestPayload(
            lane="gpu", admission_role="primary", round_id=_OP_ID
        ),
        OperationKind.AUTHORIZE_LAUNCH: AuthorizeLaunchRequestPayload(
            task_id=_TASK_ID,
            attempt_id=_ATTEMPT_ID,
            fencing_token=FencingToken(1),
            launch_id=_LAUNCH_ID,
            acquisition_id=_ACQ_ID,
            expected_task_rev=ExpectedRevision(Revision(1)),
            authorization_digest=_DIGEST,
        ),
        OperationKind.RECONCILE_TX: ReconcileTxRequestPayload(
            mode="execution_reconcile",
            subject_kind=TxSubjectKind.COMMIT_CLAIM,
            task_id=_TASK_ID,
            original_tx_id=_TX_ID,
            input_digest=_DIGEST,
        ),
        OperationKind.SYNC_RUNNING_ATTEMPT: SyncRunningAttemptRequestPayload(
            sync_kind="renew_lease",
            task_id=_TASK_ID,
            attempt_id=_ATTEMPT_ID,
            fencing_token=FencingToken(1),
        ),
        OperationKind.COMMIT_TERMINATION_SIGNAL: CommitTerminationSignalRequestPayload(
            task_id=_TASK_ID,
            attempt_id=_ATTEMPT_ID,
            fencing_token=FencingToken(1),
            signal_kind="sigterm",
            decision_id=_OP_ID,
            requested_at="2026-12-21T00:00:00Z",
        ),
        OperationKind.COMMIT_TERMINAL_ATTEMPT: CommitTerminalAttemptRequestPayload(
            mode="active_terminal",
            task_id=_TASK_ID,
            attempt_id=_ATTEMPT_ID,
            fencing_token=FencingToken(1),
            transition_digest=_DIGEST,
        ),
        OperationKind.ADVANCE_OBLIGATION_STEP: AdvanceObligationStepRequestPayload(
            obligation_id=_OP_ID,
            obligation_kind="terminal_cleanup",
            generation=Generation(1),
            phase="scan",
        ),
        OperationKind.PUBLISH_PROGRESS: PublishProgressRequestPayload(
            task_id=_TASK_ID,
            attempt_id=_ATTEMPT_ID,
            fencing_token=FencingToken(1),
            producer_context_id="ctx-1",
            progress_seq=1,
            payload_json="{}",
            payload_digest=_DIGEST,
        ),
    }
    return PortRequest(
        request_id=_REQ_ID,
        tx_id=_TX_ID,
        operation_kind=kind,
        binding_key=_binding(0),
        canonical_shared_root="/srv/shared/proj-000",
        registry_revision=Revision(5),
        delegator_principal=PrincipalKind.LIVE_AGENT,
        actor_capabilities=caps,
        binding_enabled=True,
        source_revisions=MappingProxyType({}),
        payload=payloads[kind],
    )


def _ticket(
    *,
    binding_key: BindingKey | None = None,
    owner_instance_id: InstanceId = _INSTANCE_ID,
    executor_epoch: Epoch = Epoch(2),
    registry_revision: Revision = Revision(5),
    request_id: RequestId = _REQ_ID,
    tx_id: TxId = _TX_ID,
) -> SendGateTicket:
    return SendGateTicket(
        acquisition_id=_ACQ_ID,
        committed_rev=Revision(9),
        tx_id=tx_id,
        request_id=request_id,
        executor_epoch=executor_epoch,
        registry_revision=registry_revision,
        binding_key=_binding(0) if binding_key is None else binding_key,
        op_id=_OP_ID,
        owner_instance_id=owner_instance_id,
    )


def _authority(
    *,
    binding_key: BindingKey | None = None,
    owner_instance_id: InstanceId = _INSTANCE_ID,
    executor_epoch: Epoch = Epoch(2),
    registry_revision: Revision = Revision(5),
    binding_enabled: bool = True,
) -> AuthoritySnapshot:
    return AuthoritySnapshot(
        owner_instance_id=owner_instance_id,
        executor_epoch=executor_epoch,
        registry_revision=registry_revision,
        binding_key=_binding(0) if binding_key is None else binding_key,
        binding_enabled=binding_enabled,
    )


# ---------------------------------------------------------------------------
# CommitSendGate & AdmitSend Tests
# ---------------------------------------------------------------------------


def test_send_gate_dto_field_shapes_and_strict_types() -> None:
    assert len(fields(PendingGateSpec)) == 8
    assert len(fields(SendGateTicket)) == 9
    assert len(fields(AuthoritySnapshot)) == 5

    with pytest.raises(SendGateError):
        PendingGateSpec(
            acquisition_id="acq-raw",  # type: ignore[arg-type]
            expected_rev=ExpectedRevision(Revision(1)),
            tx_id=_TX_ID,
            request_id=_REQ_ID,
            executor_epoch=Epoch(1),
            registry_revision=Revision(1),
            binding_key=_binding(0),
            owner_instance_id=_INSTANCE_ID,
        )
    with pytest.raises(SendGateError):
        AuthoritySnapshot(
            owner_instance_id=_INSTANCE_ID,
            executor_epoch=Epoch(1),
            registry_revision=Revision(1),
            binding_key=_binding(0),
            binding_enabled=1,  # type: ignore[arg-type]
        )


def test_admit_send_forgery_and_cloning_blocked() -> None:
    ticket = _ticket()
    with pytest.raises(SendGateError):
        AdmitSend()
    with pytest.raises(SendGateError):
        AdmitSend(ticket)
    with pytest.raises(SendGateError):
        AdmitSend(ticket=ticket)
    with pytest.raises(SendGateError):
        AdmitSend(_mint_sentinel=object(), ticket=ticket)

    gate = CommitSendGate()
    decision = gate.verify_and_admit(ticket, _authority(), _claim_request())
    assert isinstance(decision, AdmitSend)
    with pytest.raises(SendGateError):
        copy.copy(decision)
    with pytest.raises(SendGateError):
        copy.deepcopy(decision)
    with pytest.raises(SendGateError):
        pickle.dumps(decision)


def test_prepare_gate_spec_accepts_commit_claim_and_rejects_other_ops() -> None:
    gate = CommitSendGate()
    req = _claim_request()
    spec = gate.prepare_gate_spec(
        req,
        acquisition_id=_ACQ_ID,
        expected_rev=ExpectedRevision(Revision(3)),
        executor_epoch=Epoch(2),
        owner_instance_id=_INSTANCE_ID,
    )
    assert spec == PendingGateSpec(
        acquisition_id=_ACQ_ID,
        expected_rev=ExpectedRevision(Revision(3)),
        tx_id=req.tx_id,
        request_id=req.request_id,
        executor_epoch=Epoch(2),
        registry_revision=req.registry_revision,
        binding_key=req.binding_key,
        owner_instance_id=_INSTANCE_ID,
    )

    non_gate_kinds = [kind for kind, contract in OPERATION_CONTRACTS.items() if not contract.requires_send_gate]
    assert len(non_gate_kinds) == 11
    for kind in non_gate_kinds:
        with pytest.raises(SendGateError):
            gate.prepare_gate_spec(
                _non_gate_request(kind),
                acquisition_id=_ACQ_ID,
                expected_rev=ExpectedRevision(Revision(0)),
                executor_epoch=Epoch(2),
                owner_instance_id=_INSTANCE_ID,
            )


def test_admit_send_single_use_and_mismatch_burning() -> None:
    gate = CommitSendGate()
    ticket = _ticket()
    token = gate.verify_and_admit(ticket, _authority(), _claim_request())
    assert isinstance(token, AdmitSend)
    assert token.ticket == ticket
    assert token.request_id == _REQ_ID
    assert token.tx_id == _TX_ID
    assert token.executor_epoch == Epoch(2)
    assert token.consumed is False

    consumed_ticket = token.consume(request_id=_REQ_ID, tx_id=_TX_ID, executor_epoch=Epoch(2))
    assert consumed_ticket == ticket
    assert token.consumed is True
    with pytest.raises(SendGateTokenReusedError):
        token.consume(request_id=_REQ_ID, tx_id=_TX_ID, executor_epoch=Epoch(2))

    # Mismatches raise SendGateError on first use and burn the token so reuse raises SendGateTokenReusedError.
    for bad_req, bad_tx, bad_epoch in (
        (_REQ_ID_2, _TX_ID, Epoch(2)),
        (_REQ_ID, _TX_ID_2, Epoch(2)),
        (_REQ_ID, _TX_ID, Epoch(9)),
    ):
        fresh = gate.verify_and_admit(ticket, _authority(), _claim_request())
        assert isinstance(fresh, AdmitSend)
        with pytest.raises(SendGateError) as exc_info:
            fresh.consume(request_id=bad_req, tx_id=bad_tx, executor_epoch=bad_epoch)
        assert not isinstance(exc_info.value, SendGateTokenReusedError)
        assert fresh.consumed is True
        with pytest.raises(SendGateTokenReusedError):
            fresh.consume(request_id=_REQ_ID, tx_id=_TX_ID, executor_epoch=Epoch(2))


@pytest.mark.parametrize(
    "case",
    [
        "non_send_gate_op",
        "binding_disabled",
        "owner_instance_mismatch",
        "executor_epoch_mismatch",
        "ticket_vs_current_registry_rev",
        "current_vs_request_registry_rev",
        "ticket_vs_current_binding_key",
        "current_vs_request_binding_key",
        "request_id_mismatch",
        "tx_id_mismatch",
    ],
)
def test_verify_and_admit_returns_stale_for_every_mismatch(case: str) -> None:
    gate = CommitSendGate()
    ticket = _ticket()
    current = _authority()
    request = _claim_request()

    if case == "non_send_gate_op":
        request = _non_gate_request(OperationKind.AUTHORIZE_LAUNCH)  # type: ignore[assignment]
    elif case == "binding_disabled":
        current = _authority(binding_enabled=False)
    elif case == "owner_instance_mismatch":
        current = _authority(owner_instance_id=_INSTANCE_ID_2)
    elif case == "executor_epoch_mismatch":
        current = _authority(executor_epoch=Epoch(3))
    elif case == "ticket_vs_current_registry_rev":
        ticket = _ticket(registry_revision=Revision(4))
    elif case == "current_vs_request_registry_rev":
        request = _claim_request(registry_revision=Revision(6))
    elif case == "ticket_vs_current_binding_key":
        ticket = _ticket(binding_key=_binding(1))
    elif case == "current_vs_request_binding_key":
        request = _claim_request(binding_key=_binding(0, runtime_id=_RUNTIME_ID_2))
    elif case == "request_id_mismatch":
        request = _claim_request(request_id=_REQ_ID_2)
    elif case == "tx_id_mismatch":
        request = _claim_request(tx_id=_TX_ID_2)

    decision = gate.verify_and_admit(ticket, current, request)
    assert isinstance(decision, StaleGateCompletion)
    assert decision.must_reconcile_tx is True
    assert decision.reason == IsolationReasonCode.COMMIT_SEND_GATE_STALE.to_ref()
    assert decision.acquisition_id == ticket.acquisition_id
    assert decision.tx_id == ticket.tx_id
    assert decision.request_id == ticket.request_id
    assert decision.detail


# ---------------------------------------------------------------------------
# ProjectArbiter Tests
# ---------------------------------------------------------------------------


def test_discovery_window_and_reconcile_bindings_preserve_cursor() -> None:
    arbiter = ProjectArbiter()
    assert arbiter.discovery_window("primary", limit=64) == ()

    bindings = [_binding(i) for i in range(100)]
    arbiter.reconcile_bindings(bindings)
    assert arbiter.discovery_window("primary", limit=0) == ()

    round_1 = arbiter.discovery_window("primary", limit=64)
    round_2 = arbiter.discovery_window("primary", limit=64)
    assert len(round_1) == 64
    assert len(round_2) == 64
    assert set(round_1) | set(round_2) == set(bindings)
    assert round_1 == tuple(bindings[:64])
    assert round_2[:36] == tuple(bindings[64:])
    assert round_2[36:] == tuple(bindings[:28])

    # Remove bindings around the cursor (index 28..30) and append #100: cursor advances to #31.
    updated = [b for i, b in enumerate(bindings) if i not in (28, 29, 30)] + [_binding(100)]
    arbiter.reconcile_bindings(updated)
    next_win = arbiter.discovery_window("primary", limit=3)
    assert next_win == (_binding(31), _binding(32), _binding(33))

    # Removing the final cursor wraps cleanly to the first surviving binding.
    small = [_binding(1), _binding(2), _binding(3)]
    arbiter.reconcile_bindings(small)
    assert arbiter.discovery_window("background", limit=2) == (_binding(1), _binding(2))
    arbiter.reconcile_bindings([_binding(1), _binding(2)])
    assert arbiter.discovery_window("background", limit=1) == (_binding(1),)

    arbiter.reconcile_bindings([])
    assert arbiter.discovery_window("authority", limit=4) == ()


def test_hundred_plus_bindings_fair_service_under_continuous_load() -> None:
    arbiter = ProjectArbiter()
    bindings = [_binding(i) for i in range(105)]
    arbiter.reconcile_bindings(bindings)

    intents = [
        WorkIntent(
            binding_key=b,
            service_class="primary",
            operation_kind=OperationKind.OBSERVE_CANDIDATES,
            work_family="candidates",
            work_key=(),
        )
        for b in bindings
    ]

    served: list[BindingKey] = []
    # Every tick all 105 bindings are continuously eligible with 4 free slots.
    for tick in range(27):
        now = float(tick)
        batch = arbiter.select(intents, in_flight=(), free_slots=4, now_mono=now)
        assert len(batch) == 4
        assert len({item.binding_key for item in batch}) == 4
        for item in batch:
            served.append(item.binding_key)
            arbiter.confirm_dispatched(item, now_mono=now)

    # All 105 bindings — including #65..#104 — must be served within 27 ticks (ceil(105 / 4)).
    assert set(bindings[65:]).issubset(set(served))
    assert set(bindings).issubset(set(served))
    assert served[:105] == bindings

    # Even when every binding continuously submits a non-empty causal work_key,
    # critical-chain continuation stays bounded and all 105 bindings are served within 36 ticks.
    chain_arbiter = ProjectArbiter()
    chain_arbiter.reconcile_bindings(bindings)
    chain_intents = [
        WorkIntent(
            binding_key=b,
            service_class="primary",
            operation_kind=OperationKind.OBSERVE_CANDIDATES,
            work_family="candidates",
            work_key=(f"chain-{i}",),
        )
        for i, b in enumerate(bindings)
    ]
    chain_served: set[BindingKey] = set()
    for tick in range(36):
        now = float(tick)
        batch = chain_arbiter.select(chain_intents, in_flight=(), free_slots=4, now_mono=now)
        assert len(batch) == 4
        for item in batch:
            chain_served.add(item.binding_key)
            chain_arbiter.confirm_dispatched(item, now_mono=now)
    assert set(bindings[65:]).issubset(chain_served)
    assert chain_served == set(bindings)


def test_per_binding_in_flight_cap_and_select_purity() -> None:
    arbiter = ProjectArbiter()
    b0, b1 = _binding(0), _binding(1)
    arbiter.reconcile_bindings([b0, b1])

    intents = [
        WorkIntent(b0, "authority", OperationKind.SYNC_RUNNING_ATTEMPT, "lease", ("k0",)),
        WorkIntent(b0, "primary", OperationKind.COMMIT_CLAIM, "claim", ("k1",)),
        WorkIntent(b1, "background", OperationKind.ADVANCE_OBLIGATION_STEP, "ob", ("k2",)),
    ]

    first = arbiter.select(intents, in_flight=(), free_slots=4, now_mono=1.0)
    second = arbiter.select(intents, in_flight=(), free_slots=4, now_mono=1.0)
    assert first == second
    assert len(first) == 2
    assert {item.binding_key for item in first} == {b0, b1}

    only_b1 = arbiter.select(intents, in_flight={b0}, free_slots=4, now_mono=1.0)
    assert len(only_b1) == 1
    assert only_b1[0].binding_key == b1


def test_weighted_rotation_and_work_conserving_fallthrough() -> None:
    arbiter = ProjectArbiter()
    b0, b1, b2 = _binding(0), _binding(1), _binding(2)
    arbiter.reconcile_bindings([b0, b1, b2])

    intents = [
        WorkIntent(b0, "authority", OperationKind.SYNC_RUNNING_ATTEMPT, "lease", ("a",)),
        WorkIntent(b1, "primary", OperationKind.OBSERVE_CANDIDATES, "cand", ("p",)),
        WorkIntent(b2, "background", OperationKind.ADVANCE_OBLIGATION_STEP, "ob", ("bg",)),
    ]

    picked_classes: list[str] = []
    for tick in range(8):
        now = float(tick)
        batch = arbiter.select(intents, in_flight=(), free_slots=1, now_mono=now)
        assert len(batch) == 1
        picked_classes.append(batch[0].service_class)
        arbiter.confirm_dispatched(batch[0], now_mono=now)

    assert picked_classes == [
        "authority",
        "primary",
        "authority",
        "background",
        "authority",
        "primary",
        "authority",
        "background",
    ]

    # When authority has no eligible work, arbiter falls through without idling.
    non_auth = [intents[1], intents[2]]
    fallback = arbiter.select(non_auth, in_flight=(), free_slots=1, now_mono=10.0)
    assert len(fallback) == 1
    assert fallback[0].service_class == "primary"


def test_urgent_authority_stream_yields_after_max_batch() -> None:
    arbiter = ProjectArbiter()
    b_auth, b_pri, b_bg = _binding(0), _binding(1), _binding(2)
    arbiter.reconcile_bindings([b_auth, b_pri, b_bg])

    intents = [
        WorkIntent(b_auth, "authority", OperationKind.SYNC_RUNNING_ATTEMPT, "lease", ("u",), deadline_mono=1.0),
        WorkIntent(b_pri, "primary", OperationKind.OBSERVE_CANDIDATES, "cand", ("p",)),
        WorkIntent(b_bg, "background", OperationKind.ADVANCE_OBLIGATION_STEP, "ob", ("bg",)),
    ]

    classes: list[str] = []
    for _ in range(8):
        batch = arbiter.select(intents, in_flight=(), free_slots=1, now_mono=5.0)
        assert len(batch) == 1
        classes.append(batch[0].service_class)
        arbiter.confirm_dispatched(batch[0], now_mono=5.0)

    assert MAX_URGENT_AUTHORITY_BATCH == 3
    assert classes == [
        "authority",
        "authority",
        "authority",
        "primary",
        "authority",
        "authority",
        "authority",
        "background",
    ]

    # Without any non-authority intent, urgent authority remains work-conserving.
    solo = arbiter.select([intents[0]], in_flight=(), free_slots=1, now_mono=5.0)
    assert solo == (intents[0],)


def test_urgent_authority_and_overdue_snapshot_do_not_starve_primary() -> None:
    """102 bindings (1 urgent auth, 1 overdue snapshot, 100 primary) must never starve primary."""
    auth_binding = _binding(0)
    snap_binding = _binding(1)
    primary_bindings = [_binding(i) for i in range(2, 102)]

    auth_intent = WorkIntent(
        auth_binding, "authority", OperationKind.SYNC_RUNNING_ATTEMPT, "lease", ("u",), deadline_mono=1.0
    )
    snap_intent = WorkIntent(
        snap_binding,
        "background",
        OperationKind.PUBLISH_MACHINE_SNAPSHOT,
        "snapshot",
        ("s",),
        deadline_mono=1.0,
    )
    primary_intents = [WorkIntent(b, "primary", OperationKind.OBSERVE_CANDIDATES, "cand", ()) for b in primary_bindings]
    intents = [auth_intent, snap_intent, *primary_intents]

    # Single-slot: 1,000 grants matching Astra's exact reproduction.
    arbiter = ProjectArbiter()
    arbiter.reconcile_bindings([auth_binding, snap_binding, *primary_bindings])
    counts = {"authority": 0, "primary": 0, "background": 0}
    served_primary: set[BindingKey] = set()
    urgent_streak = 0
    ordinary_since_boost = 1

    for tick in range(1000):
        now = 10.0 + tick
        batch = arbiter.select(intents, in_flight=(), free_slots=1, now_mono=now)
        assert len(batch) == 1
        pick = batch[0]
        counts[pick.service_class] += 1
        if pick.service_class == "authority":
            urgent_streak += 1
            assert urgent_streak <= MAX_URGENT_AUTHORITY_BATCH
        elif pick.operation_kind is OperationKind.PUBLISH_MACHINE_SNAPSHOT:
            assert ordinary_since_boost >= 1
            ordinary_since_boost = 0
        else:
            served_primary.add(pick.binding_key)
            urgent_streak = 0
            ordinary_since_boost += 1
        arbiter.confirm_dispatched(pick, now_mono=now)

    assert counts["authority"] > 0
    assert counts["background"] > 0
    assert counts["primary"] >= len(primary_bindings)
    assert served_primary == set(primary_bindings)

    # Multi-slot saturated: 4 urgent auth, 4 overdue snapshots, 100 primary with free_slots=4.
    sat_auth = [_binding(i) for i in range(4)]
    sat_snap = [_binding(i) for i in range(4, 8)]
    sat_primary = [_binding(i) for i in range(8, 108)]
    sat_intents = [
        *[
            WorkIntent(b, "authority", OperationKind.SYNC_RUNNING_ATTEMPT, "lease", (f"u{i}",), deadline_mono=1.0)
            for i, b in enumerate(sat_auth)
        ],
        *[
            WorkIntent(
                b,
                "background",
                OperationKind.PUBLISH_MACHINE_SNAPSHOT,
                "snapshot",
                (f"s{i}",),
                deadline_mono=1.0,
            )
            for i, b in enumerate(sat_snap)
        ],
        *[WorkIntent(b, "primary", OperationKind.OBSERVE_CANDIDATES, "cand", ()) for b in sat_primary],
    ]
    multi_arbiter = ProjectArbiter()
    multi_arbiter.reconcile_bindings([*sat_auth, *sat_snap, *sat_primary])
    multi_counts = {"authority": 0, "primary": 0, "background": 0}
    multi_served_primary: set[BindingKey] = set()
    urgent_streak = 0
    ordinary_since_boost = 1
    total_grants = 0
    tick = 0
    while total_grants < 1000:
        now = 10.0 + tick
        tick += 1
        batch = multi_arbiter.select(sat_intents, in_flight=(), free_slots=4, now_mono=now)
        assert len(batch) == 4
        for pick in batch:
            total_grants += 1
            multi_counts[pick.service_class] += 1
            if pick.service_class == "authority":
                urgent_streak += 1
                assert urgent_streak <= MAX_URGENT_AUTHORITY_BATCH
            elif pick.operation_kind is OperationKind.PUBLISH_MACHINE_SNAPSHOT:
                assert ordinary_since_boost >= 1
                ordinary_since_boost = 0
            else:
                multi_served_primary.add(pick.binding_key)
                urgent_streak = 0
                ordinary_since_boost += 1
            multi_arbiter.confirm_dispatched(pick, now_mono=now)

    assert multi_counts["authority"] > 0
    assert multi_counts["background"] > 0
    assert multi_counts["primary"] >= len(sat_primary)
    assert multi_served_primary == set(sat_primary)

    # Confirming a snapshot boost must not reset urgent_auth_streak, and urgent auth must not replenish boost.
    iso_arbiter = ProjectArbiter()
    b_a, b_s, b_p = _binding(0), _binding(1), _binding(2)
    iso_arbiter.reconcile_bindings([b_a, b_s, b_p])
    u_a = WorkIntent(b_a, "authority", OperationKind.SYNC_RUNNING_ATTEMPT, "lease", ("u",), deadline_mono=1.0)
    o_s = WorkIntent(b_s, "background", OperationKind.PUBLISH_MACHINE_SNAPSHOT, "snap", ("s",), deadline_mono=1.0)
    o_p = WorkIntent(b_p, "primary", OperationKind.OBSERVE_CANDIDATES, "cand", ())

    iso_arbiter.confirm_dispatched(u_a, now_mono=10.0)
    iso_arbiter.confirm_dispatched(u_a, now_mono=10.0)
    iso_arbiter.confirm_dispatched(o_s, now_mono=10.0)
    # Boost consumed boost eligibility without resetting urgent_auth_streak (still 2).
    assert iso_arbiter.select([u_a, o_s, o_p], in_flight=(), free_slots=1, now_mono=10.0) == (u_a,)
    iso_arbiter.confirm_dispatched(u_a, now_mono=10.0)
    # 3 urgent grants now complete -> MUST yield directly to primary (not snapshot boost!).
    assert iso_arbiter.select([u_a, o_s, o_p], in_flight=(), free_slots=1, now_mono=10.0) == (o_p,)


def test_urgent_authority_and_overdue_snapshot_do_not_starve_background() -> None:
    """Boosted snapshots must preserve independent ordinary background rotation (zero starvation)."""
    auth_binding = _binding(0)
    snap_binding = _binding(1)
    bg_bindings = [_binding(i) for i in range(2, 102)]

    auth_intent = WorkIntent(
        auth_binding, "authority", OperationKind.SYNC_RUNNING_ATTEMPT, "lease", ("u",), deadline_mono=1.0
    )
    snap_intent = WorkIntent(
        snap_binding,
        "background",
        OperationKind.PUBLISH_MACHINE_SNAPSHOT,
        "snapshot",
        ("s",),
        deadline_mono=1.0,
    )
    bg_intents = [WorkIntent(b, "background", OperationKind.ADVANCE_OBLIGATION_STEP, "ob", ()) for b in bg_bindings]
    intents = [auth_intent, snap_intent, *bg_intents]

    # Single-slot: 1,000 grants at the same timestamp matching Astra's exact fair.py schedule.
    arbiter = ProjectArbiter()
    arbiter.reconcile_bindings([auth_binding, snap_binding, *bg_bindings])
    hist: dict[BindingKey, int] = {}
    urgent_streak = 0
    ordinary_since_boost = 1

    for _ in range(1000):
        batch = arbiter.select(intents, in_flight=(), free_slots=1, now_mono=10.0)
        assert len(batch) == 1
        pick = batch[0]
        hist[pick.binding_key] = hist.get(pick.binding_key, 0) + 1
        if pick.service_class == "authority":
            urgent_streak += 1
            assert urgent_streak <= MAX_URGENT_AUTHORITY_BATCH
        elif pick.operation_kind is OperationKind.PUBLISH_MACHINE_SNAPSHOT:
            assert ordinary_since_boost >= 1
            ordinary_since_boost = 0
        else:
            urgent_streak = 0
            ordinary_since_boost += 1
        arbiter.confirm_dispatched(pick, now_mono=10.0)

    assert hist[auth_binding] == 600
    assert hist[snap_binding] == 200
    served_bg = {b: hist.get(b, 0) for b in bg_bindings}
    assert all(count >= 2 for count in served_bg.values()), f"Starved background bindings: {served_bg}"

    # Multi-slot saturated: 4 urgent auth, 4 overdue snapshots, 100 ordinary background with free_slots=4.
    sat_auth = [_binding(i) for i in range(4)]
    sat_snap = [_binding(i) for i in range(4, 8)]
    sat_bg = [_binding(i) for i in range(8, 108)]
    sat_intents = [
        *[
            WorkIntent(b, "authority", OperationKind.SYNC_RUNNING_ATTEMPT, "lease", (f"u{i}",), deadline_mono=1.0)
            for i, b in enumerate(sat_auth)
        ],
        *[
            WorkIntent(
                b,
                "background",
                OperationKind.PUBLISH_MACHINE_SNAPSHOT,
                "snapshot",
                (f"s{i}",),
                deadline_mono=1.0,
            )
            for i, b in enumerate(sat_snap)
        ],
        *[WorkIntent(b, "background", OperationKind.ADVANCE_OBLIGATION_STEP, "ob", ()) for b in sat_bg],
    ]
    multi_arbiter = ProjectArbiter()
    multi_arbiter.reconcile_bindings([*sat_auth, *sat_snap, *sat_bg])
    multi_served_bg: set[BindingKey] = set()
    multi_served_snap: set[BindingKey] = set()
    urgent_streak = 0
    ordinary_since_boost = 1
    total_grants = 0
    while total_grants < 1000:
        batch = multi_arbiter.select(sat_intents, in_flight=(), free_slots=4, now_mono=10.0)
        assert len(batch) == 4
        for pick in batch:
            total_grants += 1
            if pick.service_class == "authority":
                urgent_streak += 1
                assert urgent_streak <= MAX_URGENT_AUTHORITY_BATCH
            elif pick.operation_kind is OperationKind.PUBLISH_MACHINE_SNAPSHOT:
                assert ordinary_since_boost >= 1
                ordinary_since_boost = 0
                multi_served_snap.add(pick.binding_key)
            else:
                multi_served_bg.add(pick.binding_key)
                urgent_streak = 0
                ordinary_since_boost += 1
            multi_arbiter.confirm_dispatched(pick, now_mono=10.0)

    assert multi_served_snap == set(sat_snap)
    assert multi_served_bg == set(sat_bg)

    # Removing a boosted binding must keep ordinary background rotation advancing independently.
    reconcile_arbiter = ProjectArbiter()
    b_snap_rm, b_bg0, b_bg1, b_bg2 = _binding(10), _binding(11), _binding(12), _binding(13)
    reconcile_arbiter.reconcile_bindings([b_snap_rm, b_bg0, b_bg1, b_bg2])
    s_rm = WorkIntent(
        b_snap_rm, "background", OperationKind.PUBLISH_MACHINE_SNAPSHOT, "snap", ("sr",), deadline_mono=1.0
    )
    ob0 = WorkIntent(b_bg0, "background", OperationKind.ADVANCE_OBLIGATION_STEP, "ob", ())
    ob1 = WorkIntent(b_bg1, "background", OperationKind.ADVANCE_OBLIGATION_STEP, "ob", ())
    ob2 = WorkIntent(b_bg2, "background", OperationKind.ADVANCE_OBLIGATION_STEP, "ob", ())
    reconcile_arbiter.confirm_dispatched(s_rm, now_mono=10.0)
    reconcile_arbiter.confirm_dispatched(ob0, now_mono=10.0)
    reconcile_arbiter.reconcile_bindings([b_bg0, b_bg1, b_bg2])
    nxt = reconcile_arbiter.select([ob0, ob1, ob2], in_flight=(), free_slots=1, now_mono=10.0)
    assert nxt == (ob1,)


def test_critical_chain_continuation_credit_capped_at_three() -> None:
    arbiter = ProjectArbiter()
    b0, b1 = _binding(0), _binding(1)
    arbiter.reconcile_bindings([b0, b1])

    chain = WorkIntent(b0, "primary", OperationKind.COMMIT_CLAIM, "claim", ("ep-1", "att-1"))
    other = WorkIntent(b1, "primary", OperationKind.OBSERVE_CANDIDATES, "cand", ("ep-1", "att-2"))

    picked: list[BindingKey] = []
    for tick in range(4):
        batch = arbiter.select([chain, other], in_flight=(), free_slots=1, now_mono=float(tick))
        assert len(batch) == 1
        picked.append(batch[0].binding_key)
        arbiter.confirm_dispatched(batch[0], now_mono=float(tick))

    assert MAX_CRITICAL_CHAIN_CREDIT == 3
    assert picked == [b0, b0, b0, b1]


def test_publish_machine_snapshot_boost_requires_ordinary_grant_spacing() -> None:
    arbiter = ProjectArbiter()
    b_snap1, b_snap2, b_pri, b_bg = _binding(0), _binding(1), _binding(2), _binding(3)
    arbiter.reconcile_bindings([b_snap1, b_snap2, b_pri, b_bg])

    snap_1 = WorkIntent(
        b_snap1,
        "background",
        OperationKind.PUBLISH_MACHINE_SNAPSHOT,
        "snapshot",
        ("s1",),
        deadline_mono=1.0,
    )
    snap_2 = WorkIntent(
        b_snap2,
        "background",
        OperationKind.PUBLISH_MACHINE_SNAPSHOT,
        "snapshot",
        ("s2",),
        deadline_mono=2.0,
    )
    primary = WorkIntent(b_pri, "primary", OperationKind.OBSERVE_CANDIDATES, "cand", ("p",))
    other_bg = WorkIntent(b_bg, "background", OperationKind.ADVANCE_OBLIGATION_STEP, "ob", ("bg",))

    # Even in a single 3-slot batch, boost -> ordinary -> boost spacing is enforced.
    batch = arbiter.select([snap_1, snap_2, primary, other_bg], in_flight=(), free_slots=3, now_mono=10.0)
    assert [item.binding_key for item in batch] == [b_snap1, b_pri, b_snap2]

    # Same spacing holds step-by-step across confirm_dispatched calls and with only background work.
    step_arbiter = ProjectArbiter()
    step_arbiter.reconcile_bindings([b_snap1, b_snap2, b_bg])
    step_picks: list[BindingKey] = []
    step_in_flight: set[BindingKey] = set()
    for tick in range(3):
        selected = step_arbiter.select(
            [snap_1, snap_2, other_bg], in_flight=step_in_flight, free_slots=1, now_mono=10.0 + tick
        )
        assert len(selected) == 1
        step_picks.append(selected[0].binding_key)
        step_in_flight.add(selected[0].binding_key)
        step_arbiter.confirm_dispatched(selected[0], now_mono=10.0 + tick)
    assert step_picks == [b_snap1, b_bg, b_snap2]

    # Non-overdue snapshot does NOT preempt primary.
    future_snap = WorkIntent(
        b_snap1,
        "background",
        OperationKind.PUBLISH_MACHINE_SNAPSHOT,
        "snapshot",
        ("s1",),
        deadline_mono=100.0,
    )
    calm_arbiter = ProjectArbiter()
    calm_arbiter.reconcile_bindings([b_snap1, b_pri])
    calm_pick = calm_arbiter.select([future_snap, primary], in_flight=(), free_slots=1, now_mono=10.0)
    assert calm_pick == (primary,)


def test_publish_progress_cold_continuation_yields_after_two_grants() -> None:
    arbiter = ProjectArbiter()
    b_prog, b_ob = _binding(0), _binding(1)
    arbiter.reconcile_bindings([b_prog, b_ob])

    progress = WorkIntent(b_prog, "background", OperationKind.PUBLISH_PROGRESS, "progress", ())
    obligation = WorkIntent(b_ob, "background", OperationKind.ADVANCE_OBLIGATION_STEP, "obligation", ())

    ops: list[OperationKind] = []
    for tick in range(4):
        batch = arbiter.select([progress, obligation], in_flight=(), free_slots=1, now_mono=float(tick))
        assert len(batch) == 1
        ops.append(batch[0].operation_kind)
        arbiter.confirm_dispatched(batch[0], now_mono=float(tick))

    assert MAX_PROGRESS_COLD_CREDIT == 2
    assert ops == [
        OperationKind.PUBLISH_PROGRESS,
        OperationKind.PUBLISH_PROGRESS,
        OperationKind.ADVANCE_OBLIGATION_STEP,
        OperationKind.PUBLISH_PROGRESS,
    ]


def test_backoff_exponential_cap_success_and_unknown_envelope_no_op() -> None:
    arbiter = ProjectArbiter()
    b0, b1 = _binding(0), _binding(1)
    arbiter.reconcile_bindings([b0, b1])

    # Exponential backoff: 0.5, 1.0, 2.0, ..., capped at 60.0 (no overflow even at 100 failures).
    expected_delays = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 60.0, 60.0]
    assert BACKOFF_BASE_SECONDS == 0.5
    assert BACKOFF_CAP_SECONDS == 60.0
    for expected in expected_delays:
        retry_at = arbiter.record_failure(b0, OperationKind.COMMIT_CLAIM, now_mono=100.0)
        assert retry_at == pytest.approx(100.0 + expected)

    for _ in range(100):
        retry_at = arbiter.record_failure(b0, OperationKind.COMMIT_CLAIM, now_mono=100.0)
        assert retry_at == pytest.approx(160.0)

    claim_b0 = WorkIntent(b0, "primary", OperationKind.COMMIT_CLAIM, "claim", ("c0",))
    obs_b0 = WorkIntent(b0, "primary", OperationKind.OBSERVE_CANDIDATES, "cand", ("o0",))
    assert arbiter.select([claim_b0], in_flight=(), free_slots=1, now_mono=159.9) == ()
    assert arbiter.select([obs_b0], in_flight=(), free_slots=1, now_mono=159.9) == (obs_b0,)
    assert arbiter.select([claim_b0], in_flight=(), free_slots=1, now_mono=160.0) == (claim_b0,)

    # Remove b0 from reconciled bindings, record failure on b1 as well, then call prune_backoffs("unknown").
    arbiter.record_failure(b1, OperationKind.COMMIT_CLAIM, now_mono=100.0)
    arbiter.reconcile_bindings([b1])
    arbiter.prune_backoffs(registry_revision=Revision(9), executor_epoch=Epoch(4), envelope="unknown")
    # Both removed b0 and active b1 MUST remain backed off after envelope="unknown"!
    assert arbiter.select([claim_b0], in_flight=(), free_slots=1, now_mono=159.9) == ()
    claim_b1 = WorkIntent(b1, "primary", OperationKind.COMMIT_CLAIM, "claim", ("c1",))
    assert arbiter.select([claim_b1], in_flight=(), free_slots=1, now_mono=100.4) == ()

    # Healthy prune removes stale b0 backoff while preserving active b1 backoff.
    arbiter.prune_backoffs(registry_revision=Revision(9), executor_epoch=Epoch(4), envelope="healthy")
    assert arbiter.select([claim_b0], in_flight=(), free_slots=1, now_mono=159.9) == (claim_b0,)
    assert arbiter.select([claim_b1], in_flight=(), free_slots=1, now_mono=100.4) == ()

    # record_success clears backoff immediately.
    arbiter.record_success(b1, OperationKind.COMMIT_CLAIM)
    assert arbiter.select([claim_b1], in_flight=(), free_slots=1, now_mono=100.1) == (claim_b1,)


def test_arbiter_scoped_backoff_isolation_cap_and_prune() -> None:
    arbiter = ProjectArbiter()
    b0, b1 = _binding(0), _binding(1)
    arbiter.reconcile_bindings([b0, b1])

    default_obs = WorkIntent(b0, "background", OperationKind.OBSERVE_SCOPE_STATE, "obs", ("obs0",))
    sup_obs = WorkIntent(
        b0,
        "background",
        OperationKind.OBSERVE_SCOPE_STATE,
        "obs",
        ("sup0",),
        backoff_scope="supervisor_attempt_observe",
    )

    # Back off default scope to 60s; scoped supervisor intent remains immediately selectable.
    for _ in range(10):
        arbiter.record_failure(b0, OperationKind.OBSERVE_SCOPE_STATE, now_mono=100.0)
    assert arbiter._is_backed_off(b0, OperationKind.OBSERVE_SCOPE_STATE, 159.9) is True
    assert arbiter._is_backed_off(b0, OperationKind.OBSERVE_SCOPE_STATE, 159.9, "supervisor_attempt_observe") is False
    assert arbiter.select([default_obs, sup_obs], in_flight=(), free_slots=1, now_mono=159.9) == (sup_obs,)

    # Scoped backoff progresses 0.5 -> 1 -> 2 -> 4 -> 5 -> 5 (even across 100 failures).
    for expected in (0.5, 1.0, 2.0, 4.0, 5.0, 5.0):
        retry_at = arbiter.record_failure(
            b0,
            OperationKind.OBSERVE_SCOPE_STATE,
            now_mono=200.0,
            backoff_scope="supervisor_attempt_observe",
            cap_seconds=5.0,
        )
        assert retry_at == pytest.approx(200.0 + expected)
    for _ in range(100):
        retry_at = arbiter.record_failure(
            b0,
            OperationKind.OBSERVE_SCOPE_STATE,
            now_mono=200.0,
            backoff_scope="supervisor_attempt_observe",
            cap_seconds=5.0,
        )
        assert retry_at == pytest.approx(205.0)

    # Exact retry_after boundary is eligible; success resets only that scope to 0.5s.
    assert arbiter.select([sup_obs], in_flight=(), free_slots=1, now_mono=204.999) == ()
    assert arbiter.select([sup_obs], in_flight=(), free_slots=1, now_mono=205.0) == (sup_obs,)
    arbiter.record_success(b0, OperationKind.OBSERVE_SCOPE_STATE, backoff_scope="supervisor_attempt_observe")
    assert arbiter._is_backed_off(b0, OperationKind.OBSERVE_SCOPE_STATE, 159.9) is True
    assert arbiter.record_failure(
        b0,
        OperationKind.OBSERVE_SCOPE_STATE,
        now_mono=210.0,
        backoff_scope="supervisor_attempt_observe",
        cap_seconds=5.0,
    ) == pytest.approx(210.5)

    # cap_seconds < BACKOFF_BASE_SECONDS caps even the first failure cleanly.
    tiny_retry = arbiter.record_failure(
        b1, OperationKind.COMMIT_TERMINATION_SIGNAL, now_mono=300.0, backoff_scope="tiny", cap_seconds=0.1
    )
    assert tiny_retry == pytest.approx(300.1)
    tiny_intent = WorkIntent(
        b1, "authority", OperationKind.COMMIT_TERMINATION_SIGNAL, "term", ("t1",), backoff_scope="tiny"
    )
    assert arbiter.select([tiny_intent], in_flight=(), free_slots=1, now_mono=300.09) == ()
    assert arbiter.select([tiny_intent], in_flight=(), free_slots=1, now_mono=300.1) == (tiny_intent,)

    # prune_backoffs preserves scoped keys on "unknown" and prunes removed binding's scoped keys on "healthy".
    arbiter.reconcile_bindings([b1])
    arbiter.prune_backoffs(registry_revision=Revision(10), executor_epoch=Epoch(4), envelope="unknown")
    assert arbiter._is_backed_off(b0, OperationKind.OBSERVE_SCOPE_STATE, 210.4, "supervisor_attempt_observe") is True
    arbiter.prune_backoffs(registry_revision=Revision(10), executor_epoch=Epoch(4), envelope="healthy")
    assert arbiter._is_backed_off(b0, OperationKind.OBSERVE_SCOPE_STATE, 210.4, "supervisor_attempt_observe") is False
    assert arbiter._is_backed_off(b1, OperationKind.COMMIT_TERMINATION_SIGNAL, 300.05, "tiny") is True

    # Validation fails closed on invalid backoff_scope / cap_seconds.
    with pytest.raises(ValueError, match="backoff_scope"):
        WorkIntent(b1, "background", OperationKind.OBSERVE_SCOPE_STATE, "obs", ("x",), backoff_scope="")
    with pytest.raises(ValueError, match="backoff_scope"):
        arbiter.record_failure(b1, OperationKind.OBSERVE_SCOPE_STATE, now_mono=1.0, backoff_scope=123)  # type: ignore[arg-type]
    for bad_cap in (0.0, -1.0, float("nan"), BACKOFF_CAP_SECONDS + 1.0, True):
        with pytest.raises(ValueError, match="cap_seconds"):
            arbiter.record_failure(b1, OperationKind.OBSERVE_SCOPE_STATE, now_mono=1.0, cap_seconds=bad_cap)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Static Import & Zero-I/O Purity Check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("filename", ["send_gate.py", "arbiter.py"])
def test_module_imports_remain_pure_zero_io(filename: str) -> None:
    module_path = Path(__file__).resolve().parents[4] / "src/qqtools/plugins/qexp/isolation" / filename
    tree = ast.parse(module_path.read_text(encoding="utf-8"), filename=str(module_path))

    forbidden = {
        "json",
        "hashlib",
        "fcntl",
        "threading",
        "asyncio",
        "os",
        "pathlib",
        "subprocess",
        "multiprocessing",
        "socket",
        "storage",
        "machine",
        "project",
        "projections",
        "execution",
        "agent",
        "app",
        "entry",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden, f"Forbidden import {alias.name!r} in {filename}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            top = mod.split(".")[0]
            assert top not in forbidden, f"Forbidden from-import {mod!r} in {filename}"
        elif isinstance(node, ast.Attribute):
            assert node.attr != "resolve", f"Unexpected .resolve() call in {filename}"
