"""Unit tests for ``qexp_v2.kernel.algebra`` (T6 subset) and ``capabilities`` (T3)."""

from __future__ import annotations

import dataclasses
from types import MappingProxyType

import pytest

from qqtools.plugins.qexp.kernel import algebra, capabilities
from qqtools.plugins.qexp.kernel.algebra import (
    AuthorityStatus,
    EffectStatus,
    MonotonicCompletionDecision,
    MonotonicCompletionGuard,
    MonotonicCompletionKey,
    OutcomeEnvelope,
    ProgressScope,
    ProjectionStatus,
    ProofVerdict,
    TransitionResult,
    VersionVector,
    WaitScope,
    apply_guarded_transition,
    should_clear_scope_fence_intent,
)
from qqtools.plugins.qexp.kernel.capabilities import (
    PRINCIPAL_CAPABILITY_CEILINGS,
    WORKER_SANDBOX_CEILING,
    CapabilityDeniedError,
    PrincipalCapabilities,
    PrincipalKind,
    VerifiedActor,
    effective_capabilities,
)
from qqtools.plugins.qexp.kernel.errors import InvariantViolationError, QexpError, ReasonRef, ValidationError
from qqtools.plugins.qexp.kernel.ids import (
    Epoch,
    ExpectedRevision,
    Incarnation,
    InstanceId,
    MachineName,
    Revision,
    RuntimeId,
)

_MACHINE = MachineName("gpu-node-1")
_RUNTIME_ID = RuntimeId("0123456789abcdef" * 4)
_INSTANCE_1 = InstanceId("a" * 32)
_INSTANCE_2 = InstanceId("b" * 32)
_REG_GEN = Incarnation("reg-gen-1")
_REASON = ReasonRef("kernel.test", "rejected")

_ALL_15_CAPABILITY_BITS: tuple[PrincipalCapabilities, ...] = (
    PrincipalCapabilities.OBSERVE,
    PrincipalCapabilities.SUBMIT_WORK,
    PrincipalCapabilities.MUTATE_QUEUE_CONTROL,
    PrincipalCapabilities.MUTATE_GROUP_WORKERS,
    PrincipalCapabilities.MUTATE_REGISTRATION,
    PrincipalCapabilities.ADVANCE_OBLIGATION,
    PrincipalCapabilities.CLAIM_AND_RENEW,
    PrincipalCapabilities.PUBLISH_EXECUTION_STATE,
    PrincipalCapabilities.CONSUME_LAUNCH_GATE,
    PrincipalCapabilities.WRITE_RUNNER_EVIDENCE,
    PrincipalCapabilities.SPAWN_RUNNER,
    PrincipalCapabilities.SEND_SIGNAL,
    PrincipalCapabilities.MUTATE_CAPACITY,
    PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP,
    PrincipalCapabilities.CLEANUP_RECEIPT,
)

# Complete T3 truth table: 8 rows (5 raw/sandbox ceilings + 3 delegated intersections) x 15 bits = 120 cells.
EXPECTED_TRUTH_TABLE: dict[tuple[PrincipalKind, PrincipalKind | None], frozenset[PrincipalCapabilities]] = {
    (PrincipalKind.LIVE_AGENT, None): frozenset(
        {
            PrincipalCapabilities.OBSERVE,
            PrincipalCapabilities.MUTATE_REGISTRATION,
            PrincipalCapabilities.ADVANCE_OBLIGATION,
            PrincipalCapabilities.CLAIM_AND_RENEW,
            PrincipalCapabilities.PUBLISH_EXECUTION_STATE,
            PrincipalCapabilities.SPAWN_RUNNER,
            PrincipalCapabilities.SEND_SIGNAL,
            PrincipalCapabilities.MUTATE_CAPACITY,
            PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP,
            PrincipalCapabilities.CLEANUP_RECEIPT,
        }
    ),
    (PrincipalKind.CLI, None): frozenset(
        {
            PrincipalCapabilities.OBSERVE,
            PrincipalCapabilities.SUBMIT_WORK,
            PrincipalCapabilities.MUTATE_QUEUE_CONTROL,
            PrincipalCapabilities.MUTATE_GROUP_WORKERS,
            PrincipalCapabilities.MUTATE_REGISTRATION,
            PrincipalCapabilities.ADVANCE_OBLIGATION,
        }
    ),
    (PrincipalKind.CLI_DRAIN, None): frozenset(
        {
            PrincipalCapabilities.OBSERVE,
            PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP,
            PrincipalCapabilities.CLEANUP_RECEIPT,
        }
    ),
    (PrincipalKind.WORKER, None): frozenset(
        {
            PrincipalCapabilities.OBSERVE,
            PrincipalCapabilities.SUBMIT_WORK,
            PrincipalCapabilities.MUTATE_QUEUE_CONTROL,
            PrincipalCapabilities.MUTATE_GROUP_WORKERS,
            PrincipalCapabilities.MUTATE_REGISTRATION,
            PrincipalCapabilities.ADVANCE_OBLIGATION,
            PrincipalCapabilities.CLAIM_AND_RENEW,
            PrincipalCapabilities.PUBLISH_EXECUTION_STATE,
            PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP,
        }
    ),
    (PrincipalKind.RUNNER, None): frozenset(
        {
            PrincipalCapabilities.CONSUME_LAUNCH_GATE,
            PrincipalCapabilities.WRITE_RUNNER_EVIDENCE,
        }
    ),
    (PrincipalKind.WORKER, PrincipalKind.LIVE_AGENT): frozenset(
        {
            PrincipalCapabilities.OBSERVE,
            PrincipalCapabilities.MUTATE_REGISTRATION,
            PrincipalCapabilities.ADVANCE_OBLIGATION,
            PrincipalCapabilities.CLAIM_AND_RENEW,
            PrincipalCapabilities.PUBLISH_EXECUTION_STATE,
            PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP,
        }
    ),
    (PrincipalKind.WORKER, PrincipalKind.CLI): frozenset(
        {
            PrincipalCapabilities.OBSERVE,
            PrincipalCapabilities.SUBMIT_WORK,
            PrincipalCapabilities.MUTATE_QUEUE_CONTROL,
            PrincipalCapabilities.MUTATE_GROUP_WORKERS,
            PrincipalCapabilities.MUTATE_REGISTRATION,
            PrincipalCapabilities.ADVANCE_OBLIGATION,
        }
    ),
    (PrincipalKind.WORKER, PrincipalKind.CLI_DRAIN): frozenset(
        {
            PrincipalCapabilities.OBSERVE,
            PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP,
        }
    ),
}


def _mask_from_set(bits: frozenset[PrincipalCapabilities]) -> PrincipalCapabilities:
    mask = PrincipalCapabilities.NONE
    for bit in bits:
        mask |= bit
    return mask


# ---------------------------------------------------------------------------
# Module structure and enum surface
# ---------------------------------------------------------------------------


def test_exports_and_dataclass_frozen_slots() -> None:
    assert set(algebra.__all__) == {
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
    }
    assert set(capabilities.__all__) == {
        "PRINCIPAL_CAPABILITY_CEILINGS",
        "WORKER_SANDBOX_CEILING",
        "CapabilityDeniedError",
        "PrincipalCapabilities",
        "PrincipalKind",
        "VerifiedActor",
        "effective_capabilities",
    }

    for cls in (OutcomeEnvelope, VersionVector, TransitionResult, MonotonicCompletionKey, VerifiedActor):
        assert dataclasses.is_dataclass(cls)
        assert cls.__dataclass_params__.frozen is True
        assert hasattr(cls, "__slots__")


def test_algebra_enum_surfaces() -> None:
    assert {m.value for m in AuthorityStatus} == {"current", "stale_fenced"}
    assert {m.value for m in EffectStatus} == {"proven_no_effect", "committed", "partial", "unknown"}
    assert {m.value for m in ProjectionStatus} == {"published", "not_published", "unpublished", "unknown"}
    assert len(ProgressScope) == 6
    assert {m.value for m in ProgressScope} == {
        "none",
        "shared",
        "local",
        "phase_complete",
        "obligation_complete",
        "outbox_drained",
    }
    assert len(WaitScope) == 8
    assert {m.value for m in WaitScope} == {
        "none",
        "shared",
        "peer_local",
        "local_blocker",
        "budget_exhausted",
        "lock_contended",
        "retry_backoff",
        "draining_only",
    }
    assert len(ProofVerdict) == 5
    assert {m.value for m in ProofVerdict} == {"verified", "unverified", "stale", "corrupt", "incomplete"}
    for forbidden in ("VALID", "INDETERMINATE", "INVALID"):
        assert not hasattr(ProofVerdict, forbidden)
    assert {m.value for m in MonotonicCompletionDecision} == {
        "accept",
        "stale_instance",
        "stale_epoch",
        "stale_sequence",
    }


# ---------------------------------------------------------------------------
# T3: PrincipalCapabilities 8 x 15 = 120-cell truth table & VerifiedActor
# ---------------------------------------------------------------------------


def test_t3_capability_truth_table_120_cells() -> None:
    assert len(_ALL_15_CAPABILITY_BITS) == 15
    assert len(EXPECTED_TRUTH_TABLE) == 8
    assert len(EXPECTED_TRUTH_TABLE) * len(_ALL_15_CAPABILITY_BITS) == 120
    assert isinstance(PRINCIPAL_CAPABILITY_CEILINGS, MappingProxyType)
    assert set(PrincipalKind) == {
        PrincipalKind.LIVE_AGENT,
        PrincipalKind.CLI,
        PrincipalKind.CLI_DRAIN,
        PrincipalKind.WORKER,
        PrincipalKind.RUNNER,
    }
    assert [b.value for b in _ALL_15_CAPABILITY_BITS] == [1 << i for i in range(15)]

    checked_cells = 0
    for (principal, delegator), expected_bits in EXPECTED_TRUTH_TABLE.items():
        if principal is PrincipalKind.WORKER and delegator is None:
            actual_mask = WORKER_SANDBOX_CEILING
            assert actual_mask == PRINCIPAL_CAPABILITY_CEILINGS[PrincipalKind.WORKER]
        elif delegator is None:
            actual_mask = PRINCIPAL_CAPABILITY_CEILINGS[principal]
            assert effective_capabilities(principal) == actual_mask
        else:
            actual_mask = effective_capabilities(principal, delegator=delegator)

        assert actual_mask == _mask_from_set(expected_bits)
        assert actual_mask.value.bit_count() == len(expected_bits)

        for bit in _ALL_15_CAPABILITY_BITS:
            assert (bit in actual_mask) is (bit in expected_bits), (
                f"Mismatch for ({principal}, {delegator}) bit {bit.name}"
            )
            checked_cells += 1

    assert checked_cells == 120


def test_t3_exact_counts_and_cli_drain_distinction() -> None:
    assert PRINCIPAL_CAPABILITY_CEILINGS[PrincipalKind.LIVE_AGENT].value.bit_count() == 10
    assert PRINCIPAL_CAPABILITY_CEILINGS[PrincipalKind.CLI].value.bit_count() == 6
    assert PRINCIPAL_CAPABILITY_CEILINGS[PrincipalKind.CLI_DRAIN].value.bit_count() == 3
    assert WORKER_SANDBOX_CEILING.value.bit_count() == 9
    assert PRINCIPAL_CAPABILITY_CEILINGS[PrincipalKind.RUNNER].value.bit_count() == 2

    worker_live = effective_capabilities(PrincipalKind.WORKER, delegator=PrincipalKind.LIVE_AGENT)
    worker_cli = effective_capabilities(PrincipalKind.WORKER, delegator=PrincipalKind.CLI)
    worker_drain = effective_capabilities(PrincipalKind.WORKER, delegator=PrincipalKind.CLI_DRAIN)

    assert worker_live.value.bit_count() == 6
    assert worker_cli.value.bit_count() == 6
    assert worker_drain.value.bit_count() == 2

    # Critical AA-01/AD-01 distinction: raw CLI_DRAIN (3 bits) vs WORKER & CLI_DRAIN (2 bits)
    assert PrincipalCapabilities.CLEANUP_RECEIPT in PRINCIPAL_CAPABILITY_CEILINGS[PrincipalKind.CLI_DRAIN]
    assert PrincipalCapabilities.CLEANUP_RECEIPT not in worker_drain
    assert worker_drain == (PrincipalCapabilities.OBSERVE | PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP)

    # All 6 local/runner bits are physically stripped from WORKER_SANDBOX_CEILING
    for stripped in (
        PrincipalCapabilities.CONSUME_LAUNCH_GATE,
        PrincipalCapabilities.WRITE_RUNNER_EVIDENCE,
        PrincipalCapabilities.SPAWN_RUNNER,
        PrincipalCapabilities.SEND_SIGNAL,
        PrincipalCapabilities.MUTATE_CAPACITY,
        PrincipalCapabilities.CLEANUP_RECEIPT,
    ):
        assert stripped not in WORKER_SANDBOX_CEILING

    # Only LIVE_AGENT holds SPAWN_RUNNER / SEND_SIGNAL / MUTATE_CAPACITY
    for exclusive_bit in (
        PrincipalCapabilities.SPAWN_RUNNER,
        PrincipalCapabilities.SEND_SIGNAL,
        PrincipalCapabilities.MUTATE_CAPACITY,
    ):
        for kind in PrincipalKind:
            expected = kind is PrincipalKind.LIVE_AGENT
            assert (exclusive_bit in PRINCIPAL_CAPABILITY_CEILINGS[kind]) is expected

    # Only RUNNER holds CONSUME_LAUNCH_GATE / WRITE_RUNNER_EVIDENCE
    for runner_bit in (
        PrincipalCapabilities.CONSUME_LAUNCH_GATE,
        PrincipalCapabilities.WRITE_RUNNER_EVIDENCE,
    ):
        for kind in PrincipalKind:
            expected = kind is PrincipalKind.RUNNER
            assert (runner_bit in PRINCIPAL_CAPABILITY_CEILINGS[kind]) is expected


def test_t3_effective_capabilities_rejects_invalid_delegation() -> None:
    with pytest.raises(ValidationError) as exc_missing:
        effective_capabilities(PrincipalKind.WORKER)
    assert exc_missing.value.code == "worker_requires_delegator"

    for nested in (PrincipalKind.WORKER, PrincipalKind.RUNNER):
        with pytest.raises(ValidationError) as exc_nested:
            effective_capabilities(PrincipalKind.WORKER, delegator=nested)
        assert exc_nested.value.code == "invalid_worker_delegator"

    for non_worker in (
        PrincipalKind.LIVE_AGENT,
        PrincipalKind.CLI,
        PrincipalKind.CLI_DRAIN,
        PrincipalKind.RUNNER,
    ):
        with pytest.raises(ValidationError) as exc_unexpected:
            effective_capabilities(non_worker, delegator=PrincipalKind.LIVE_AGENT)
        assert exc_unexpected.value.code == "unexpected_delegator"

    with pytest.raises(ValidationError):
        effective_capabilities("cli")  # type: ignore[arg-type]


def test_t3_verified_actor_invariants_and_require() -> None:
    # LIVE_AGENT with CLAIM_AND_RENEW requires runtime_id, executor_epoch, registration_generation
    live_actor = VerifiedActor.for_principal(
        PrincipalKind.LIVE_AGENT,
        machine_name=_MACHINE,
        runtime_id=_RUNTIME_ID,
        instance_id=_INSTANCE_1,
        executor_epoch=Epoch(1),
        registration_generation=_REG_GEN,
    )
    live_actor.require(
        PrincipalCapabilities.SPAWN_RUNNER | PrincipalCapabilities.MUTATE_CAPACITY,
        operation="spawn_attempt",
    )

    with pytest.raises(CapabilityDeniedError) as exc_denied:
        live_actor.require(PrincipalCapabilities.CONSUME_LAUNCH_GATE, operation="consume_gate")
    assert isinstance(exc_denied.value, QexpError)
    assert exc_denied.value.code == "capability_denied"
    assert exc_denied.value.principal is PrincipalKind.LIVE_AGENT
    assert exc_denied.value.delegator is None
    assert exc_denied.value.required is PrincipalCapabilities.CONSUME_LAUNCH_GATE
    assert exc_denied.value.granted == live_actor.capabilities
    assert exc_denied.value.operation == "consume_gate"

    # Missing any of the three CLAIM_AND_RENEW metadata fields is rejected
    for missing_kwargs in (
        {"executor_epoch": Epoch(1), "registration_generation": _REG_GEN},
        {"runtime_id": _RUNTIME_ID, "registration_generation": _REG_GEN},
        {"runtime_id": _RUNTIME_ID, "executor_epoch": Epoch(1)},
    ):
        with pytest.raises(ValidationError) as exc_meta:
            VerifiedActor.for_principal(PrincipalKind.LIVE_AGENT, machine_name=_MACHINE, **missing_kwargs)
        assert exc_meta.value.code == "claim_actor_missing_metadata"

    # CLI_DRAIN can reconcile and issue receipts, cannot mutate capacity or signal
    drain_actor = VerifiedActor.for_principal(PrincipalKind.CLI_DRAIN, machine_name=_MACHINE)
    drain_actor.require(
        PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP | PrincipalCapabilities.CLEANUP_RECEIPT,
        operation="drain_finish",
    )
    for forbidden in (
        PrincipalCapabilities.SEND_SIGNAL,
        PrincipalCapabilities.MUTATE_CAPACITY,
        PrincipalCapabilities.CLAIM_AND_RENEW,
        PrincipalCapabilities.MUTATE_QUEUE_CONTROL,
    ):
        with pytest.raises(CapabilityDeniedError):
            drain_actor.require(forbidden, operation="forbidden_op")

    # WORKER delegated by CLI_DRAIN cannot issue CLEANUP_RECEIPT
    worker_drain = VerifiedActor.for_principal(
        PrincipalKind.WORKER,
        machine_name=_MACHINE,
        delegator=PrincipalKind.CLI_DRAIN,
    )
    worker_drain.require(PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP, operation="reconcile")
    with pytest.raises(CapabilityDeniedError) as exc_wd:
        worker_drain.require(PrincipalCapabilities.CLEANUP_RECEIPT, operation="issue_receipt")
    assert exc_wd.value.delegator is PrincipalKind.CLI_DRAIN

    # WORKER delegated by CLI cannot escalate to CLAIM_AND_RENEW
    with pytest.raises(ValidationError) as exc_esc:
        VerifiedActor(
            principal=PrincipalKind.WORKER,
            machine_name=_MACHINE,
            delegator=PrincipalKind.CLI,
            capabilities=PrincipalCapabilities.CLAIM_AND_RENEW,
            runtime_id=_RUNTIME_ID,
            executor_epoch=Epoch(1),
            registration_generation=_REG_GEN,
        )
    assert exc_esc.value.code == "capability_exceeds_ceiling"

    # Undefined high bit escalation must also be rejected
    with pytest.raises(ValidationError) as exc_high:
        VerifiedActor(
            principal=PrincipalKind.RUNNER,
            machine_name=_MACHINE,
            capabilities=PrincipalCapabilities.CONSUME_LAUNCH_GATE | PrincipalCapabilities(1 << 20),
        )
    assert exc_high.value.code == "capability_exceeds_ceiling"

    # WORKER without delegator / nested delegator rejected
    with pytest.raises(ValidationError):
        VerifiedActor.for_principal(PrincipalKind.WORKER, machine_name=_MACHINE)
    with pytest.raises(ValidationError):
        VerifiedActor.for_principal(
            PrincipalKind.WORKER,
            machine_name=_MACHINE,
            delegator=PrincipalKind.RUNNER,
        )

    # RUNNER denied everything outside its 2 bits (even OBSERVE)
    runner_actor = VerifiedActor.for_principal(PrincipalKind.RUNNER, machine_name=_MACHINE)
    runner_actor.require(
        PrincipalCapabilities.CONSUME_LAUNCH_GATE | PrincipalCapabilities.WRITE_RUNNER_EVIDENCE,
        operation="runner_launch",
    )
    with pytest.raises(CapabilityDeniedError):
        runner_actor.require(PrincipalCapabilities.OBSERVE, operation="runner_observe")

    # Subset capabilities below ceiling are permitted
    narrow_cli = VerifiedActor.for_principal(
        PrincipalKind.CLI,
        machine_name=_MACHINE,
        capabilities=PrincipalCapabilities.OBSERVE,
    )
    narrow_cli.require(PrincipalCapabilities.OBSERVE, operation="status")
    with pytest.raises(CapabilityDeniedError):
        narrow_cli.require(PrincipalCapabilities.SUBMIT_WORK, operation="submit")

    # Wrong field types rejected
    with pytest.raises(ValidationError):
        VerifiedActor(
            principal=PrincipalKind.CLI,
            machine_name="gpu-node-1",  # type: ignore[arg-type]
            capabilities=PrincipalCapabilities.OBSERVE,
        )
    with pytest.raises(ValidationError):
        VerifiedActor(
            principal=PrincipalKind.CLI,
            machine_name=_MACHINE,
            capabilities=1,  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# T6 algebra subset
# ---------------------------------------------------------------------------


def test_t6_outcome_envelope_invariants() -> None:
    ok_with_receipt = OutcomeEnvelope(
        authority_status=AuthorityStatus.CURRENT,
        effect_status=EffectStatus.COMMITTED,
        receipt_id="rcpt-1",
    )
    assert ok_with_receipt.receipt_id == "rcpt-1"

    ok_with_value = OutcomeEnvelope(
        authority_status=AuthorityStatus.CURRENT,
        effect_status=EffectStatus.COMMITTED,
        value={"ok": True},
    )
    assert ok_with_value.value == {"ok": True}

    ok_stale_committed = OutcomeEnvelope(
        authority_status=AuthorityStatus.STALE_FENCED,
        effect_status=EffectStatus.COMMITTED,
        receipt_id="rcpt-prior",
        reason=_REASON,
    )
    assert ok_stale_committed.receipt_id == "rcpt-prior"

    ok_no_effect = OutcomeEnvelope(
        authority_status=AuthorityStatus.STALE_FENCED,
        effect_status=EffectStatus.PROVEN_NO_EFFECT,
        reason=_REASON,
    )
    assert ok_no_effect.receipt_id is None

    # COMMITTED without receipt_id or value
    with pytest.raises(InvariantViolationError) as exc_missing:
        OutcomeEnvelope(
            authority_status=AuthorityStatus.CURRENT,
            effect_status=EffectStatus.COMMITTED,
        )
    assert exc_missing.value.code == "committed_missing_evidence"

    # PROVEN_NO_EFFECT carrying receipt_id
    with pytest.raises(InvariantViolationError) as exc_no_eff:
        OutcomeEnvelope(
            authority_status=AuthorityStatus.CURRENT,
            effect_status=EffectStatus.PROVEN_NO_EFFECT,
            receipt_id="rcpt-should-not-exist",
        )
    assert exc_no_eff.value.code == "no_effect_with_receipt"

    # STALE_FENCED + COMMITTED without explicit receipt_id (value alone is insufficient)
    with pytest.raises(InvariantViolationError) as exc_stale:
        OutcomeEnvelope(
            authority_status=AuthorityStatus.STALE_FENCED,
            effect_status=EffectStatus.COMMITTED,
            value="payload",
        )
    assert exc_stale.value.code == "stale_committed_missing_receipt"

    # Bad receipt_id / enum / reason types
    with pytest.raises(ValidationError):
        OutcomeEnvelope(
            authority_status=AuthorityStatus.CURRENT,
            effect_status=EffectStatus.COMMITTED,
            receipt_id="",
        )
    with pytest.raises(ValidationError):
        OutcomeEnvelope(
            authority_status=AuthorityStatus.CURRENT,
            effect_status=EffectStatus.COMMITTED,
            receipt_id="a" * 129,
        )
    with pytest.raises(ValidationError):
        OutcomeEnvelope(
            authority_status="current",  # type: ignore[arg-type]
            effect_status=EffectStatus.UNKNOWN,
        )
    with pytest.raises(ValidationError):
        OutcomeEnvelope(
            authority_status=AuthorityStatus.CURRENT,
            effect_status=EffectStatus.UNKNOWN,
            reason="bad",  # type: ignore[arg-type]
        )


def test_t6_version_vector_immutability_dominates_and_diff_keys() -> None:
    inc_a = Incarnation("inc-a")
    inc_b = Incarnation("inc-b")
    inc_c = Incarnation("inc-c")

    source = {"scope.a": (inc_a, Revision(3)), "scope.b": (inc_b, Revision(7))}
    v1 = VersionVector(source)
    source["scope.c"] = (inc_c, Revision(1))

    assert isinstance(v1.entries, MappingProxyType)
    assert "scope.c" not in v1.entries
    with pytest.raises(TypeError):
        v1.entries["scope.d"] = (inc_a, Revision(0))  # type: ignore[index]

    v_same = VersionVector({"scope.a": (inc_a, Revision(3)), "scope.b": (inc_b, Revision(7))})
    v_higher = VersionVector({"scope.a": (inc_a, Revision(4)), "scope.b": (inc_b, Revision(7))})
    v_recreated = VersionVector({"scope.a": (inc_a, Revision(3)), "scope.b": (inc_c, Revision(7))})
    v_regressed = VersionVector({"scope.a": (inc_a, Revision(2)), "scope.b": (inc_b, Revision(7))})
    v_extra = VersionVector(
        {
            "scope.a": (inc_a, Revision(3)),
            "scope.b": (inc_b, Revision(7)),
            "scope.c": (inc_c, Revision(0)),
        }
    )

    assert v1 == v_same
    assert v1.dominates(v_same) is True
    assert v_higher.dominates(v1) is True
    assert v1.dominates(v_higher) is False
    assert v1.dominates(v_recreated) is False
    assert v_recreated.dominates(v1) is False
    assert v_regressed.dominates(v1) is False
    assert v_extra.dominates(v1) is False
    assert v1.dominates(v_extra) is False

    assert v1.diff_keys(v_same) == frozenset()
    assert v1.diff_keys(v_higher) == frozenset({"scope.a"})
    assert v1.diff_keys(v_recreated) == frozenset({"scope.b"})
    assert v1.diff_keys(v_regressed) == frozenset({"scope.a"})
    assert v1.diff_keys(v_extra) == frozenset({"scope.c"})

    # Validation failures
    with pytest.raises(ValidationError):
        VersionVector({"": (inc_a, Revision(0))})
    with pytest.raises(ValidationError):
        VersionVector({"x" * 257: (inc_a, Revision(0))})
    with pytest.raises(ValidationError):
        VersionVector({"scope.a": (Revision(1), inc_a)})  # type: ignore[dict-item]
    with pytest.raises(ValidationError):
        VersionVector({"scope.a": (inc_a,)})  # type: ignore[dict-item]


def test_t6_apply_guarded_transition() -> None:
    edges: dict[str, frozenset[str]] = {
        "idle": frozenset({"running"}),
        "running": frozenset({"done"}),
    }

    accepted = apply_guarded_transition(
        current="idle",
        target="running",
        allowed_edges=edges,
        actual_revision=Revision(5),
        expected_revision=ExpectedRevision(Revision(5)),
        reject_reason=_REASON,
    )
    assert accepted == TransitionResult(
        accepted=True,
        previous="idle",
        current="running",
        new_revision=Revision(6),
        reason=None,
    )

    mismatch = apply_guarded_transition(
        current="idle",
        target="running",
        allowed_edges=edges,
        actual_revision=Revision(6),
        expected_revision=ExpectedRevision(Revision(5)),
        reject_reason=_REASON,
    )
    assert mismatch == TransitionResult(
        accepted=False,
        previous="idle",
        current="idle",
        new_revision=None,
        reason=_REASON,
    )

    forbidden = apply_guarded_transition(
        current="idle",
        target="done",
        allowed_edges=edges,
        actual_revision=Revision(5),
        expected_revision=ExpectedRevision(Revision(5)),
        reject_reason=_REASON,
    )
    assert forbidden == TransitionResult(
        accepted=False,
        previous="idle",
        current="idle",
        new_revision=None,
        reason=_REASON,
    )

    # TransitionResult invariants
    with pytest.raises(InvariantViolationError):
        TransitionResult(accepted=True, previous="a", current="b", new_revision=None)
    with pytest.raises(InvariantViolationError):
        TransitionResult(accepted=False, previous="a", current="a", new_revision=Revision(1))
    with pytest.raises(ValidationError):
        TransitionResult(accepted=1, previous="a", current="b", new_revision=Revision(1))  # type: ignore[arg-type]


def test_t6_monotonic_completion_guard() -> None:
    # Instance mismatch takes priority over epoch and sequence
    assert (
        MonotonicCompletionGuard.evaluate(
            active_instance=_INSTANCE_2,
            active_epoch=Epoch(4),
            last_applied_sequence=Revision(10),
            candidate=MonotonicCompletionKey(_INSTANCE_1, Epoch(3), Revision(99)),
        )
        is MonotonicCompletionDecision.STALE_INSTANCE
    )
    # Epoch mismatch (both lower and higher) rejected as STALE_EPOCH
    assert (
        MonotonicCompletionGuard.evaluate(
            active_instance=_INSTANCE_2,
            active_epoch=Epoch(4),
            last_applied_sequence=Revision(10),
            candidate=MonotonicCompletionKey(_INSTANCE_2, Epoch(3), Revision(99)),
        )
        is MonotonicCompletionDecision.STALE_EPOCH
    )
    assert (
        MonotonicCompletionGuard.evaluate(
            active_instance=_INSTANCE_2,
            active_epoch=Epoch(4),
            last_applied_sequence=Revision(10),
            candidate=MonotonicCompletionKey(_INSTANCE_2, Epoch(5), Revision(11)),
        )
        is MonotonicCompletionDecision.STALE_EPOCH
    )
    # Equal or smaller sequence rejected as STALE_SEQUENCE
    for seq in (Revision(9), Revision(10)):
        assert (
            MonotonicCompletionGuard.evaluate(
                active_instance=_INSTANCE_2,
                active_epoch=Epoch(4),
                last_applied_sequence=Revision(10),
                candidate=MonotonicCompletionKey(_INSTANCE_2, Epoch(4), seq),
            )
            is MonotonicCompletionDecision.STALE_SEQUENCE
        )
    # Strictly increasing sequence accepted
    assert (
        MonotonicCompletionGuard.evaluate(
            active_instance=_INSTANCE_2,
            active_epoch=Epoch(4),
            last_applied_sequence=Revision(10),
            candidate=MonotonicCompletionKey(_INSTANCE_2, Epoch(4), Revision(11)),
        )
        is MonotonicCompletionDecision.ACCEPT
    )
    # Initial sequence (including 0) accepted when last_applied_sequence is None
    assert (
        MonotonicCompletionGuard.evaluate(
            active_instance=_INSTANCE_2,
            active_epoch=Epoch(4),
            last_applied_sequence=None,
            candidate=MonotonicCompletionKey(_INSTANCE_2, Epoch(4), Revision(0)),
        )
        is MonotonicCompletionDecision.ACCEPT
    )


def test_t6_should_clear_scope_fence_intent_exhaustive_4x4() -> None:
    allowed = {
        (EffectStatus.COMMITTED, ProjectionStatus.PUBLISHED),
        (EffectStatus.PROVEN_NO_EFFECT, ProjectionStatus.NOT_PUBLISHED),
    }
    checked = 0
    for effect in EffectStatus:
        for projection in ProjectionStatus:
            expected = (effect, projection) in allowed
            assert should_clear_scope_fence_intent(effect, projection) is expected
            checked += 1
    assert checked == 16

    with pytest.raises(ValidationError):
        should_clear_scope_fence_intent("committed", ProjectionStatus.PUBLISHED)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        should_clear_scope_fence_intent(EffectStatus.COMMITTED, "published")  # type: ignore[arg-type]
