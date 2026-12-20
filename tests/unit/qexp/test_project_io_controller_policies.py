from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.agent.bindings import ProjectBinding
from qqtools.plugins.qexp.agent.project_io.controller import RECOVERY_IO_OPERATIONS, ProjectIOController
from qqtools.plugins.qexp.agent.project_io.ledger import OperationLedger
from qqtools.plugins.qexp.agent.project_io.protocol import PROJECT_IO_OPERATIONS, ValidationIdentity
from qqtools.plugins.qexp.agent.project_io.scheduling.ready_index import ReadyIndexBuildPolicy
from qqtools.plugins.qexp.agent.project_io.scheduling.rotation import BindingRotation, binding_window


def _identity(
    project_id: str,
    *,
    generation: str = "a" * 32,
    revision: int = 1,
    executor_epoch: str = "e" * 32,
) -> ValidationIdentity:
    return ValidationIdentity(
        runtime_id="r" * 64,
        executor_epoch=executor_epoch,
        project_id=project_id,
        shared_root=f"/tmp/{project_id}",
        machine_name="gpu-1",
        registration_generation=generation,
        runtime_root="/tmp/runtime",
        registry_revision=revision,
    )


def _binding(project_id: str, *, generation: str = "a" * 32) -> ProjectBinding:
    return ProjectBinding(
        project_id=project_id,
        shared_root=Path(f"/tmp/{project_id}"),
        machine_name="gpu-1",
        enabled=True,
        registration_generation=generation,
    )


class _StubRuntime:
    pass


class _RejectingExecutor:
    runtime_id = "r" * 64

    def _reconcile_locked(self, **_kwargs: Any) -> Any:
        raise AssertionError("invalid input reached mutating executor reconciliation")

    def unresolved_requests(self, *_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("invalid input reached mutating executor reconciliation")

    def admission_snapshot(self, *_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("invalid input reached executor admission snapshot")


# ---------------------------------------------------------------------------
# BindingRotation / binding_window
# ---------------------------------------------------------------------------


def test_binding_rotation_empty_and_cannot_start_behavior() -> None:
    rotation = BindingRotation(4)
    identities = [_identity("p1"), _identity("p2")]

    assert list(rotation.candidates(identities, can_start=False)) == []
    assert rotation.cursor is None

    assert list(rotation.candidates(identities, can_start=True)) == identities
    assert rotation.cursor == ("p2", "a" * 32)

    assert list(rotation.candidates(identities, can_start=False)) == []
    assert rotation.cursor == ("p2", "a" * 32)

    assert list(rotation.candidates([], can_start=True)) == []
    assert rotation.cursor is None


def test_binding_rotation_reaches_binding_outside_first_sixty_four() -> None:
    rotation = BindingRotation(64)
    identities = [_identity(f"project-{index:03d}") for index in range(65)]
    backed_off = set(identities[:64])

    first_pass = [item for item in rotation.candidates(identities, can_start=True) if item not in backed_off]
    assert first_pass == []

    second_pass = [item for item in rotation.candidates(identities, can_start=True) if item not in backed_off]
    assert second_pass == [identities[-1]]


def test_binding_window_wraps_around_sorted_owners() -> None:
    identities = [_identity("c"), _identity("a"), _identity("b")]
    visited = [identity.project_id for _owner, identity in binding_window(identities, ("a", "a" * 32), 2)]
    assert visited == ["b", "c"]

    wrapped = [identity.project_id for _owner, identity in binding_window(identities, ("b", "a" * 32), 3)]
    assert wrapped == ["c", "a", "b"]


# ---------------------------------------------------------------------------
# ReadyIndexBuildPolicy
# ---------------------------------------------------------------------------


def test_ready_index_build_policy_rotation_reaches_binding_outside_first_sixty_four() -> None:
    policy = ReadyIndexBuildPolicy(64)
    identities = [_identity(f"project-{index:03d}") for index in range(65)]
    backed_off = set(identities[:64])

    first_selected = [item for item in policy.candidates(identities, can_start=True) if item not in backed_off]
    assert first_selected == []

    second_selected = [item for item in policy.candidates(identities, can_start=True) if item not in backed_off]
    assert second_selected == [identities[-1]]


def test_ready_index_repair_intents_are_bounded_and_re_admit_healthy_eviction() -> None:
    policy = ReadyIndexBuildPolicy(64)
    identities = [_identity(f"project-{index:03d}") for index in range(65)]
    backed_off: set[ValidationIdentity] = set()

    for identity in identities:
        policy.mark_needed(identity, lambda item: item in backed_off)

    assert len(policy.needed) == 64
    assert identities[0] not in policy.needed
    assert identities[-1] in policy.needed

    backed_off.update(identities[1:])
    for identity in identities:
        policy.mark_needed(identity, lambda item: item in backed_off)

    assert len(policy.needed) == 64
    assert identities[0] in policy.needed

    eligible = {identity: _binding(identity.project_id) for identity in identities}
    filtered = policy.refresh_bindings(eligible, observed_only=True)
    selected = [item for item in policy.candidates(filtered, can_start=True) if item not in backed_off]
    assert selected == [identities[0]]


def test_ready_index_compaction_and_completion_settlement_bounds() -> None:
    policy = ReadyIndexBuildPolicy(2)
    a, b, c = _identity("a"), _identity("b"), _identity("c")
    backed_off = {b}

    policy.mark_compaction_needed(a, lambda item: item in backed_off)
    policy.mark_compaction_needed(b, lambda item: item in backed_off)
    policy.mark_compaction_needed(c, lambda item: item in backed_off)

    assert set(policy.compaction_needed) == {a, c}

    policy.on_completion(a, {"state": "active"})
    assert a not in policy.compaction_needed
    assert a in policy.settled
    assert list(policy.candidates([a, c], can_start=True)) == [c]

    policy.on_completion(b, {"state": "degraded"})
    policy.on_completion(c, {"state": "active"})
    assert list(policy.settled) == [b, c]

    policy.mark_needed(b, lambda _item: False)
    assert b not in policy.settled
    assert b in policy.needed


# ---------------------------------------------------------------------------
# OperationLedger
# ---------------------------------------------------------------------------


def test_operation_ledger_backoff_and_due_schedules() -> None:
    now = [100.0]
    ledger: OperationLedger[ValidationIdentity, str] = OperationLedger(
        monotonic=lambda: now[0],
        initial_backoff_seconds=5.0,
        max_backoff_seconds=20.0,
    )
    key = _identity("p1")

    assert ledger.is_due(key)
    assert ledger.retry_is_due(key)

    due = ledger.schedule_delay(key, 3.0)
    assert due == 103.0
    assert not ledger.is_due(key)
    now[0] = 103.0
    assert ledger.is_due(key)
    assert ledger.clear_due(key) == 103.0

    first = ledger.record_failure(key)
    assert (first.consecutive_failures, first.retry_at) == (1, 108.0)
    assert not ledger.retry_is_due(key)

    second = ledger.record_failure(key)
    assert (second.consecutive_failures, second.retry_at) == (2, 113.0)

    third = ledger.record_failure(key)
    assert (third.consecutive_failures, third.retry_at) == (3, 123.0)

    now[0] = 123.0
    assert ledger.retry_is_due(key)
    ledger.clear_failure(key)
    assert ledger.retry_is_due(key)


def test_operation_ledger_prune_preserves_unknown_envelope_and_dormant_backoffs() -> None:
    now = [10.0]
    ledger: OperationLedger[tuple[ValidationIdentity, str], str] = OperationLedger(monotonic=lambda: now[0])
    deferred = _identity("deferred", revision=1, executor_epoch="e1")
    healthy = _identity("healthy", revision=1, executor_epoch="e1")
    retained = _identity("retained", revision=1, executor_epoch="e1")

    deferred_key = (deferred, "recovery_admission")
    healthy_key = (healthy, "observation_service")
    retained_key = (retained, "maintenance")

    ledger.set(deferred_key, "d")
    ledger.schedule_due(deferred_key, 20.0)
    ledger.record_failure(deferred_key)
    ledger.set(healthy_key, "h")
    ledger.record_failure(retained_key)

    # Unknown envelope never wipes retry, due, or domain state.
    ledger.prune(
        registry_revision=2,
        executor_epoch="e2",
        envelope="unknown",
        active_identities=(),
    )
    assert deferred_key in ledger
    assert deferred_key in ledger.due_at
    assert deferred_key in ledger.backoffs

    # Subset active_identities scopes entries/due_at but keeps dormant current-epoch/rev backoff.
    ledger.prune(
        registry_revision=1,
        executor_epoch="e1",
        envelope="healthy",
        active_identities=(healthy,),
    )
    assert deferred_key not in ledger
    assert deferred_key not in ledger.due_at
    assert deferred_key in ledger.backoffs
    assert healthy_key in ledger

    # Revision/epoch change prunes stale backoffs unless retained by an unresolved request.
    ledger.prune(
        registry_revision=2,
        executor_epoch="e1",
        envelope="healthy",
        retained_request_identities=(retained,),
        active_identities=(),
    )
    assert deferred_key not in ledger.backoffs
    assert retained_key in ledger.backoffs


def test_operation_ledger_rejects_invalid_key_type() -> None:
    ledger: OperationLedger[Any, str] = OperationLedger()
    ledger.set("not-an-identity", "v")
    with pytest.raises(TypeError, match="ValidationIdentity"):
        ledger.prune_entries(())


# ---------------------------------------------------------------------------
# Controller pure input-rejection rules
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("method_name", "kwargs"),
    [
        ("advance_binding_validation", {"registry_revision": -1}),
        ("advance_scheduler_observations", {"lane": "invalid", "admission_role": "primary"}),
        (
            "advance_scheduler_claims",
            {
                "lane": "invalid",
                "admission_role": "primary",
                "observations": {},
                "available_gpu_ids": [],
                "available_cpu_slots": 0,
            },
        ),
        ("advance_scheduler_launch_authorizations", {"reservations": "invalid"}),
        ("advance_registration_renewals", {"renewal_horizon_seconds": -1}),
        ("advance_activation_observations", {"registry_revision": -1}),
    ],
)
def test_invalid_public_service_input_never_enters_executor_reconciliation(
    method_name: str,
    kwargs: dict[str, Any],
) -> None:
    controller = ProjectIOController(_StubRuntime(), _RejectingExecutor())  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        getattr(controller, method_name)([], **{"registry_revision": 0, **kwargs})


def test_scheduler_observation_rejects_invalid_service_identity_before_mutation() -> None:
    controller = ProjectIOController(_StubRuntime(), _RejectingExecutor())  # type: ignore[arg-type]
    bindings = [_binding("project-a")]

    with pytest.raises(ValueError, match="lane"):
        controller.advance_scheduler_observations(
            bindings,
            1,
            lane="memory",
            admission_role="primary",
        )
    with pytest.raises(ValueError, match="admission_role"):
        controller.advance_scheduler_observations(
            bindings,
            1,
            lane="gpu",
            admission_role="opportunistic",
        )


def test_advance_recovery_io_enforces_closed_operation_set_before_executor_reconciliation() -> None:
    controller = ProjectIOController(_StubRuntime(), _RejectingExecutor())  # type: ignore[arg-type]
    assert RECOVERY_IO_OPERATIONS == (
        "recovery_admission",
        "recovery_source_hold",
        "legacy_capture_scan",
        "legacy_capture_read",
        "recovery_capture_transition",
        "recovery_group_authority",
        "recovery_source_release",
    )
    non_recovery = sorted(PROJECT_IO_OPERATIONS - set(RECOVERY_IO_OPERATIONS))
    assert non_recovery
    for invalid_kind in (*non_recovery, "", "unknown_recovery_op", None, 123):
        with pytest.raises(ValueError, match="unsupported recovery Project I/O operation"):
            controller.advance_recovery_io(invalid_kind, [], 0, {})  # type: ignore[arg-type]
