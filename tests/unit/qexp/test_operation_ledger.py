"""Unit tests for OperationLedger retention, backoff, and due-at invariants."""

from __future__ import annotations

from qqtools.plugins.qexp.agent.project_io.ledger import FailureBackoff, OperationLedger
from qqtools.plugins.qexp.agent.project_io.protocol import ValidationIdentity


def _identity(project_id: str, *, epoch: str = "epoch-1", revision: int = 1) -> ValidationIdentity:
    return ValidationIdentity(
        runtime_id="runtime-1",
        executor_epoch=epoch,
        project_id=project_id,
        shared_root=f"/shared/{project_id}",
        machine_name="gpu-1",
        registration_generation=f"gen-{project_id}",
        runtime_root="/var/lib/qexp/machine",
        registry_revision=revision,
    )


def test_operation_ledger_exponential_backoff_and_due_at_scheduling() -> None:
    now = [100.0]
    ledger: OperationLedger[ValidationIdentity, dict[str, object]] = OperationLedger(monotonic=lambda: now[0])
    ident = _identity("proj-a")

    assert ledger.retry_is_due(ident)
    assert ledger.is_due(ident)

    first = ledger.record_failure(ident)
    assert first == FailureBackoff(1, 105.0)
    assert not ledger.retry_is_due(ident)

    now[0] = 105.0
    assert ledger.retry_is_due(ident)

    second = ledger.record_failure(ident)
    assert second == FailureBackoff(2, 115.0)

    # Cap at 300s (exponent clamped at 6 -> 5 * 64 = 320 -> 300).
    for _ in range(8):
        capped = ledger.record_failure(ident)
    assert capped.retry_at == 105.0 + 300.0

    ledger.clear_failure(ident)
    assert ledger.retry_is_due(ident)

    due = ledger.schedule_delay(ident, 12.5)
    assert due == 105.0 + 12.5
    assert not ledger.is_due(ident)
    now[0] = 117.5
    assert ledger.is_due(ident)


def test_operation_ledger_preserves_state_on_unknown_busy_lock_envelope() -> None:
    now = [10.0]
    ledger: OperationLedger[tuple[ValidationIdentity, str, str, str], str] = OperationLedger(monotonic=lambda: now[0])
    ident = _identity("proj-a", epoch="epoch-1", revision=1)
    key = (ident, "scheduler_observe", "gpu", "primary")
    ledger.set(key, "cached")
    ledger.record_failure(key)
    ledger.schedule_delay(key, 30.0)

    ledger.prune(
        registry_revision=2,
        executor_epoch="epoch-2",
        envelope="unknown",
        retained_request_identities=(),
    )

    assert ledger.get(key) == "cached"
    assert key in ledger.backoffs
    assert key in ledger.due_at
    assert not ledger.retry_is_due(key)


def test_operation_ledger_prunes_on_epoch_rotation_and_revision_advance_respecting_retained_requests() -> None:
    now = [10.0]
    ledger: OperationLedger[tuple[ValidationIdentity, str, str, str], str] = OperationLedger(monotonic=lambda: now[0])
    old_epoch_ident = _identity("proj-old-epoch", epoch="epoch-1", revision=2)
    old_rev_ident = _identity("proj-old-rev", epoch="epoch-2", revision=1)
    retained_ident = _identity("proj-retained", epoch="epoch-1", revision=1)
    current_ident = _identity("proj-current", epoch="epoch-2", revision=2)

    keys = {
        "old_epoch": (old_epoch_ident, "upgrade_service", "upgrade", "advance"),
        "old_rev": (old_rev_ident, "upgrade_service", "upgrade", "advance"),
        "retained": (retained_ident, "authority_terminal_publish", "authority", "attempt"),
        "current": (current_ident, "registration_renew", "renewal", "registration"),
    }
    for name, key in keys.items():
        ledger.set(key, name)
        ledger.record_failure(key)
        ledger.schedule_delay(key, 5.0)

    ledger.prune(
        registry_revision=2,
        executor_epoch="epoch-2",
        envelope="healthy",
        retained_request_identities={retained_ident},
    )

    assert keys["old_epoch"] not in ledger.entries
    assert keys["old_epoch"] not in ledger.backoffs
    assert keys["old_epoch"] not in ledger.due_at

    assert keys["old_rev"] not in ledger.entries
    assert keys["old_rev"] not in ledger.backoffs
    assert keys["old_rev"] not in ledger.due_at

    assert ledger.get(keys["retained"]) == "retained"
    assert keys["retained"] in ledger.backoffs
    assert keys["retained"] in ledger.due_at

    assert ledger.get(keys["current"]) == "current"
    assert keys["current"] in ledger.backoffs
    assert keys["current"] in ledger.due_at


def test_operation_ledger_resident_subset_never_evicts_dormant_binding_backoff() -> None:
    now = [50.0]
    ledger: OperationLedger[tuple[ValidationIdentity, str, str, str], str] = OperationLedger(monotonic=lambda: now[0])
    resident_ident = _identity("proj-resident", epoch="epoch-1", revision=3)
    dormant_ident = _identity("proj-dormant", epoch="epoch-1", revision=3)

    resident_key = (resident_ident, "scheduler_observe", "gpu", "primary")
    dormant_key = (dormant_ident, "scheduler_observe", "gpu", "primary")
    for key in (resident_key, dormant_key):
        ledger.set(key, "state")
        ledger.record_failure(key)
        ledger.schedule_delay(key, 20.0)

    # Prune domain entries to the resident subset only.
    ledger.prune(
        registry_revision=3,
        executor_epoch="epoch-1",
        envelope="healthy",
        active_identities={resident_ident},
    )

    assert resident_key in ledger.entries
    assert dormant_key not in ledger.entries
    assert dormant_key not in ledger.due_at
    # Dormant binding's current backoff MUST survive resident-subset scoping.
    assert dormant_key in ledger.backoffs
    assert not ledger.retry_is_due(dormant_key)

    # Direct prune_entries also preserves backoffs for dormant bindings.
    ledger.set(dormant_key, "re-added")
    ledger.prune_entries({resident_ident})
    assert dormant_key not in ledger.entries
    assert dormant_key in ledger.backoffs
