"""Shared Format-7 task cleanup protocol, ack verification, and closed GC primitives.

Owns ``CleanupService`` and the per-machine cleanup request/outcome contracts.
Declares zero lock-rank ``IntEnum`` constants; never imports peer service modules,
``machine/``, ``execution/``, or legacy ``qexp``; never accepts unverified ``none_present``.
"""

from __future__ import annotations

import hashlib
import os
import secrets
import stat
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal, NoReturn

from .. import kernel, storage
from ._common import DECISION_INDEX_PAGE_MAX_BYTES as _DECISION_INDEX_PAGE_MAX_BYTES
from ._common import MAX_PLAN_RETRIES as _MAX_PLAN_RETRIES
from ._common import empty_mapping as _empty_mapping
from ._common import fail_closed as _fail
from ._common import normalize_utc as _normalize_utc
from ._common import require_type as _require_type
from .blobs import ProjectBlobStore, format_blob_ref
from .dependency_graph import DependencyGraphStore
from .events import (
    NULL_PROJECTION_SINK,
    DomainEvent,
    ProjectionSink,
    ProjectReasonCode,
    TaskCleanedEvent,
    TaskUpsertedEvent,
    project_reason,
    write_activity_hint_monotonic,
)
from .format import FORMAT_VERSION
from .layout import (
    ATTEMPT_ARCHIVE_MAX_BYTES,
    CLAIM_ARCHIVE_MAX_BYTES,
    DEPENDENCY_GRAPH_MAX_BYTES,
    GATHER_SLOT_MAX_BYTES,
    GROUP_MAX_BYTES,
    OBLIGATION_ITEM_MAX_BYTES,
    OBLIGATION_OUTBOX_MAX_BYTES,
    RANK_AUTHORITY_MAX_BYTES,
    REGISTRATION_MAX_BYTES,
    SCOPE_FENCE_MAX_BYTES,
    TASK_MAX_BYTES,
    TOMBSTONE_MAX_BYTES,
    ProjectLayout,
    dependency_shard_index,
    dependency_shard_scope_key,
    observation_shard_scope_key,
    ready_owner_scope_key,
)
from .locks import LockSpec, ProjectLockManager
from .obligations import (
    TERMINAL_OBLIGATION_STATES,
    CommitObligationStepRequest,
    ObligationBusinessStepResult,
    ObligationRecord,
    ObligationState,
    ObligationStore,
)
from .registration import RegistrationRecord, RegistrationStore, find_first_owned_task
from .scope_fence import ScopeFenceSnapshot, ScopeFenceStore, ScopeTouch
from .task_cell import PageChainRoot, TaskActor, TaskAggregate, TaskCellStore, TaskTombstone, TxDecisionRecord
from .tx import ProjectTx

CleanupProofKind = Literal["cleanup_receipt", "verified_no_local_residue"]
CleanupAckStatus = Literal["recorded", "already_recorded", "rejected"]
CompactCellKind = Literal[
    "task",
    "group",
    "gather",
    "dependency_graph",
    "rank_authority",
    "obligation_outbox",
    "obligation_item",
    "registration",
    "scope",
]

_COMPACT_MAX_BATCH_SIZE: Final = 64


@dataclass(frozen=True, slots=True)
class CompactionOutcome:
    """Structured outcome recorded by ``compact_authority_cell`` when requested."""

    swept_count: int
    remaining_eligible: int | None
    budget_exhausted: bool
    contended: bool = False


def _charge_completed_items(budget: kernel.WorkBudget, count: int) -> None:
    if count <= 0:
        return
    rem_items, _ = budget.remaining_items_and_operations()
    for _ in range(min(count, rem_items)):
        budget.consume_item()


_VALID_PROOF_KINDS: Final[frozenset[str]] = frozenset({"cleanup_receipt", "verified_no_local_residue"})
_EXEMPT_REGISTRATION_STATUSES: Final[frozenset[str]] = frozenset({"retired", "superseded"})
_EXEMPT_WAIVED_REASONS: Final[frozenset[str]] = frozenset({"machine_retired", "machine_superseded"})
KNOWN_WAIVED_REASONS: Final[frozenset[str]] = frozenset(
    {
        "machine_retired",
        "machine_superseded",
        "operator_waived_unregistered_machine",
        "operator_waived_offline_machine",
    }
)
_ORPHAN_SUBDIRS: Final[frozenset[str]] = frozenset({"detached", "releases", "decisions"})
_CLEANUP_DIR_LABELS: Final[frozenset[str]] = frozenset({"attempts", "claims_archive", "logs", "progress_v3", "task"})
_CLEANUP_PLAN_KIND: Final[str] = "task_cleanup_plan"
_CLEANUP_PLAN_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_format",
        "kind",
        "task_id",
        "obligation_id",
        "group_name",
        "required_machines",
        "expected_attempt_ids_by_machine",
        "exempted_machines",
        "last_attempt_number",
        "fencing_epoch",
        "submission_op_id",
        "previous_ready_owner",
    }
)
_MAX_RECEIPT_ID_BYTES: Final[int] = 128
_MAX_WAIVER_REASON_BYTES: Final[int] = 512
_MAX_ACK_RETRIES: Final[int] = 4

_PREPARE_CAPABILITIES: Final[kernel.PrincipalCapabilities] = (
    kernel.PrincipalCapabilities.MUTATE_QUEUE_CONTROL | kernel.PrincipalCapabilities.ADVANCE_OBLIGATION
)
_ACK_ANY_CAPABILITIES: Final[kernel.PrincipalCapabilities] = (
    kernel.PrincipalCapabilities.CLEANUP_RECEIPT
    | kernel.PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP
    | kernel.PrincipalCapabilities.ADVANCE_OBLIGATION
)
_FINALIZE_ANY_CAPABILITIES: Final[kernel.PrincipalCapabilities] = (
    kernel.PrincipalCapabilities.ADVANCE_OBLIGATION | kernel.PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP
)


def _conflict(code: str, message: str, reason: ProjectReasonCode = ProjectReasonCode.INVARIANT_VIOLATION) -> NoReturn:
    raise kernel.ConflictError(code, message, reason=project_reason(reason))


def _require_actor(actor: object) -> kernel.VerifiedActor:
    if type(actor) is not kernel.VerifiedActor:
        raise kernel.ValidationError("invalid_actor", f"Expected VerifiedActor, got {type(actor).__name__}.")
    return actor


def _require_any_capability(
    actor: kernel.VerifiedActor,
    allowed: kernel.PrincipalCapabilities,
    *,
    fallback_required: kernel.PrincipalCapabilities,
    operation: str,
) -> kernel.VerifiedActor:
    checked = _require_actor(actor)
    if (checked.capabilities.value & allowed.value) == 0:
        checked.require(fallback_required, operation=operation)
    return checked


def _validate_receipt_id(raw: object) -> str:
    text = kernel.require_bounded_utf8(raw, "receipt_id", max_bytes=_MAX_RECEIPT_ID_BYTES, allow_empty=False)
    if not text.strip():
        raise kernel.ValidationError("invalid_receipt_id", "receipt_id must not be blank or whitespace-only.")
    return text


def _validate_safe_segment(raw: object, name: str) -> str:
    if type(raw) is not str or not raw or raw in {".", ".."} or "/" in raw or "\\" in raw or "\x00" in raw:
        raise kernel.ValidationError(f"invalid_{name}", f"{name} must be a safe single path segment: {raw!r}.")
    return raw


def _derive_bounded_id(prefix: str, value: str) -> str:
    candidate = f"{prefix}-{value}"
    if len(candidate) <= kernel.ProtocolBounds.MAX_IDENTIFIER_LENGTH:
        return candidate
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:24]
    return f"{prefix}-{digest}"


def _new_tx_id(prefix: str) -> kernel.TxId:
    return kernel.TxId(f"{prefix}-{secrets.token_hex(10)}")


def _freeze_attempt_map(
    raw: Mapping[str, frozenset[kernel.AttemptId]],
    task_id: kernel.TaskId,
) -> Mapping[str, frozenset[kernel.AttemptId]]:
    if not isinstance(raw, Mapping):
        raise kernel.ValidationError(
            "invalid_expected_attempt_ids_by_machine",
            "expected_attempt_ids_by_machine must be a Mapping.",
        )
    frozen: dict[str, frozenset[kernel.AttemptId]] = {}
    for machine_key, attempt_ids in sorted(raw.items()):
        name = kernel.MachineName(machine_key).value
        if type(attempt_ids) is not frozenset or any(type(aid) is not kernel.AttemptId for aid in attempt_ids):
            raise kernel.ValidationError(
                "invalid_expected_attempt_ids_by_machine",
                f"Expected frozenset[AttemptId] for machine {name!r}.",
            )
        for aid in attempt_ids:
            if aid.task_id != task_id:
                raise kernel.ValidationError(
                    "attempt_task_mismatch",
                    f"Attempt {aid.value!r} does not belong to task {task_id.value!r}.",
                )
        frozen[name] = attempt_ids
    return MappingProxyType(frozen)


def _freeze_waivers(
    raw: Mapping[str, str], *, field_name: str = "operator_waived_unregistered_machine"
) -> Mapping[str, str]:
    if not isinstance(raw, Mapping):
        raise kernel.ValidationError(
            f"invalid_{field_name}",
            f"{field_name} must be a Mapping.",
        )
    frozen: dict[str, str] = {}
    for machine_key, reason in sorted(raw.items()):
        name = kernel.MachineName(machine_key).value
        checked = kernel.require_bounded_utf8(
            reason,
            "waiver_reason",
            max_bytes=_MAX_WAIVER_REASON_BYTES,
            allow_empty=False,
        )
        if not checked.strip():
            raise kernel.ValidationError(
                "invalid_waiver_reason",
                f"Waiver reason for machine {name!r} must be non-empty.",
            )
        frozen[name] = checked
    return MappingProxyType(frozen)


def build_waiver_acknowledgement(
    *,
    acknowledged_at: str,
    waived_reason: str,
    waived_by_machine: kernel.MachineName,
    retired_at: str | None = None,
    superseded_at: str | None = None,
    registration_generation: str | None = None,
    superseded_by_generation: str | None = None,
    lease_expires_at: str | None = None,
    operator_waiver_reason: str | None = None,
) -> dict[str, Any]:
    """Build a persisted waiver acknowledgement entry shared by cleanup and lifecycle handlers."""
    entry: dict[str, Any] = {
        "acknowledged_at": acknowledged_at,
        "removed": [],
        "waived": True,
        "waived_reason": waived_reason,
        "waived_by_machine": waived_by_machine.value,
    }
    if waived_reason == "machine_retired":
        entry["retired_at"] = retired_at
        entry["retired_generation"] = registration_generation
    elif waived_reason == "machine_superseded":
        entry["superseded_at"] = superseded_at
        entry["superseded_generation"] = registration_generation
        if superseded_by_generation is not None:
            entry["superseded_by_generation"] = superseded_by_generation
    elif waived_reason == "operator_waived_unregistered_machine" and operator_waiver_reason is not None:
        entry["operator_waiver_reason"] = operator_waiver_reason
    elif waived_reason == "operator_waived_offline_machine":
        if operator_waiver_reason is not None:
            entry["operator_waiver_reason"] = operator_waiver_reason
        if registration_generation is not None:
            entry["registration_generation"] = registration_generation
        if lease_expires_at is not None:
            entry["lease_expires_at"] = lease_expires_at
    return entry


def is_valid_waiver_acknowledgement(entry: object) -> bool:
    """Validate that a persisted acknowledgement entry is a known waiver with required provenance."""
    if not isinstance(entry, Mapping):
        return False
    if entry.get("waived") is not True:
        return False
    reason = entry.get("waived_reason")
    if type(reason) is not str or reason not in KNOWN_WAIVED_REASONS:
        return False
    acked_at = entry.get("acknowledged_at")
    if type(acked_at) is not str or not kernel.is_valid_utc_timestamp(acked_at):
        return False
    waived_by = entry.get("waived_by_machine")
    if type(waived_by) is not str or not waived_by.strip():
        return False
    if reason == "machine_retired":
        retired_at = entry.get("retired_at")
        retired_gen = entry.get("retired_generation")
        return (
            type(retired_at) is str
            and kernel.is_valid_utc_timestamp(retired_at)
            and type(retired_gen) is str
            and bool(retired_gen.strip())
        )
    if reason == "machine_superseded":
        sup_at = entry.get("superseded_at")
        sup_gen = entry.get("superseded_generation")
        return (
            type(sup_at) is str
            and kernel.is_valid_utc_timestamp(sup_at)
            and type(sup_gen) is str
            and bool(sup_gen.strip())
        )
    if reason == "operator_waived_unregistered_machine":
        op_reason = entry.get("operator_waiver_reason")
        return type(op_reason) is str and bool(op_reason.strip())
    if reason == "operator_waived_offline_machine":
        op_reason = entry.get("operator_waiver_reason")
        reg_gen = entry.get("registration_generation")
        lease_exp = entry.get("lease_expires_at")
        return (
            type(op_reason) is str
            and bool(op_reason.strip())
            and type(reg_gen) is str
            and bool(reg_gen.strip())
            and type(lease_exp) is str
            and kernel.is_valid_utc_timestamp(lease_exp)
        )
    return False


def is_valid_cleanup_acknowledgement(
    entry: object,
    *,
    task_id: kernel.TaskId,
    expected_attempt_ids: Sequence[str] | frozenset[kernel.AttemptId] = (),
) -> bool:
    """Validate that a persisted per-machine cleanup acknowledgement is a valid waiver or valid real ACK."""
    if not isinstance(entry, Mapping):
        return False
    if entry.get("waived") is True:
        return is_valid_waiver_acknowledgement(entry)
    proof_kind = entry.get("proof_kind")
    if type(proof_kind) is not str or proof_kind not in _VALID_PROOF_KINDS:
        return False
    receipt_id = entry.get("receipt_id")
    if type(receipt_id) is not str or not receipt_id.strip() or len(receipt_id.encode("utf-8")) > _MAX_RECEIPT_ID_BYTES:
        return False
    raw_digest = entry.get("receipt_digest")
    if type(raw_digest) is not str:
        return False
    try:
        kernel.Digest(raw_digest)
    except kernel.ValidationError:
        return False
    acked_at = entry.get("acknowledged_at")
    if type(acked_at) is not str or not kernel.is_valid_utc_timestamp(acked_at):
        return False
    raw_attempts = entry.get("verified_attempt_ids")
    if not isinstance(raw_attempts, (list, tuple)):
        return False
    try:
        verified = {kernel.AttemptId.parse(item) for item in raw_attempts}
    except kernel.ValidationError:
        return False
    if any(aid.task_id != task_id for aid in verified):
        return False
    verified_strs = {aid.value for aid in verified}
    expected_strs = {aid.value if isinstance(aid, kernel.AttemptId) else str(aid) for aid in expected_attempt_ids}
    return verified_strs >= expected_strs


def _matches_ack_proof_signature(entry: Mapping[str, Any], incoming_sig: tuple[str, str, str, tuple[str, ...]]) -> bool:
    if entry.get("waived") is True:
        return False
    if not all(key in entry for key in ("proof_kind", "receipt_id", "receipt_digest", "verified_attempt_ids")):
        return False
    if not isinstance(entry.get("verified_attempt_ids"), (list, tuple)):
        return False
    return _ack_proof_signature(entry) == incoming_sig


@dataclass(frozen=True, slots=True)
class WaiverPartition:
    """Classification of requested operator waivers against an existing obligation payload."""

    new_unregistered: Mapping[str, str]
    new_offline: Mapping[str, str]
    satisfied_unregistered: Mapping[str, str]
    satisfied_offline: Mapping[str, str]
    unrelated_unregistered: Mapping[str, str]
    unrelated_offline: Mapping[str, str]


def _placeholder_pending_ack_entry(expected_attempts: Sequence[str]) -> dict[str, Any]:
    """Return the larger worst-case acknowledgement entry (real ACK vs lifecycle waiver) for budget checks."""
    max_id_len = kernel.ProtocolBounds.MAX_IDENTIFIER_LENGTH
    # Backslashes double under JSON escaping, giving a conservative upper bound on _MAX_RECEIPT_ID_BYTES UTF-8.
    real_ack: dict[str, Any] = {
        "proof_kind": "verified_no_local_residue",
        "receipt_id": "\\" * _MAX_RECEIPT_ID_BYTES,
        "receipt_digest": "0" * 64,
        "verified_attempt_ids": sorted(expected_attempts),
        "acknowledged_at": "9999-12-31T23:59:59.999999Z",
    }
    lifecycle_waiver: dict[str, Any] = {
        "acknowledged_at": "9999-12-31T23:59:59.999999Z",
        "removed": [],
        "waived": True,
        "waived_reason": "machine_superseded",
        "waived_by_machine": "m" * kernel.ProtocolBounds.MAX_MACHINE_NAME_LENGTH,
        "superseded_at": "9999-12-31T23:59:59.999999Z",
        "superseded_generation": "g" * max_id_len,
        "superseded_by_generation": "g" * max_id_len,
    }
    if len(storage.canonical_json_bytes(real_ack)) >= len(storage.canonical_json_bytes(lifecycle_waiver)):
        return real_ack
    return lifecycle_waiver


def check_cleanup_ack_size(
    record: ObligationRecord, acks: Mapping[str, Any], now: str, *, reserve_pending: bool = False
) -> None:
    """Reserve future evidence at admission only. A frozen plan pays for actual ACKs."""
    payload = record.payload
    _check_tombstone_size_budget(
        task_id=kernel.TaskId(record.target_id),
        obligation_id=record.obligation_id,
        cleaned_at=now,
        final_task_rev=kernel.Revision(max(1, int(payload.get("final_task_rev", 1)))),
        required_machines=tuple(kernel.MachineName(m) for m in payload["required_machines"]),
        last_attempt_number=int(payload.get("last_attempt_number", 0)),
        fencing_epoch=int(payload.get("fencing_epoch", 0)),
        group_name=kernel.GroupName(payload["group_name"]) if payload.get("group_name") else None,
        submission_op_id=kernel.OperationId(payload["submission_op_id"]) if payload.get("submission_op_id") else None,
        acknowledgements=acks,
        expected_attempt_ids_by_machine=payload.get("expected_attempt_ids_by_machine", {}) if reserve_pending else None,
        exempted_machines=payload.get("exempted_machines", {}),
    )


def cleanup_cursor(**hints: Any) -> dict[str, Any]:
    return {
        k: v
        for k, v in hints.items()
        if k in ("active_dir", "active_subpath", "waiver_after_machine", "rebuild_cursor", "scope_index") and v
    }


def _check_tombstone_size_budget(
    *,
    task_id: kernel.TaskId,
    obligation_id: kernel.OperationId,
    cleaned_at: str,
    final_task_rev: kernel.Revision,
    required_machines: Sequence[kernel.MachineName],
    last_attempt_number: int,
    fencing_epoch: int,
    group_name: kernel.GroupName | None,
    submission_op_id: kernel.OperationId | None,
    acknowledgements: Mapping[str, Any],
    expected_attempt_ids_by_machine: Mapping[str, Any] | None = None,
    exempted_machines: Mapping[str, Any] = MappingProxyType({}),
) -> None:
    """Fail closed before freezing a plan or committing waivers if projected tombstone exceeds ``TOMBSTONE_MAX_BYTES``.

    When given a plan, reserve space for each still-unacknowledged required machine
    (largest of bounded real ACK with expected attempts vs automatic lifecycle waiver).
    """
    placeholder_cleaner = kernel.MachineName("m" * kernel.ProtocolBounds.MAX_MACHINE_NAME_LENGTH)
    projected_acks: dict[str, Any] = {str(k): v for k, v in acknowledgements.items()}
    for machine in required_machines:
        m_val = machine.value
        if expected_attempt_ids_by_machine is None or m_val in projected_acks or m_val in exempted_machines:
            continue
        raw_expected = expected_attempt_ids_by_machine.get(m_val, ())
        expected_strs = [aid.value if isinstance(aid, kernel.AttemptId) else str(aid) for aid in raw_expected]
        projected_acks[m_val] = _placeholder_pending_ack_entry(expected_strs)
    try:
        TaskTombstone(
            task_id=task_id,
            cleanup_obligation_id=obligation_id,
            cleaned_at=cleaned_at,
            cleaned_by_machine=placeholder_cleaner,
            final_task_rev=final_task_rev,
            required_machines=tuple(required_machines),
            last_attempt_number=last_attempt_number,
            fencing_epoch=fencing_epoch,
            group_name=group_name,
            submission_op_id=submission_op_id,
            acknowledgements=projected_acks,
        )
    except (storage.RecordSizeError, kernel.ValidationError) as exc:
        _conflict(
            "cleanup_tombstone_too_large",
            f"Projected cleanup tombstone for {task_id.value!r} exceeds tombstone size limit "
            f"({TOMBSTONE_MAX_BYTES} bytes): {exc}",
        )


def partition_cleanup_waivers_against_payload(
    payload: Mapping[str, Any],
    unreg: Mapping[str, str],
    offline: Mapping[str, str],
    *,
    plan_label: str,
) -> WaiverPartition:
    """Partition requested waivers against an existing obligation payload.

    Distinguishes new waivers, already-satisfied waivers (identical replay, lifecycle
    exemptions, or recorded real ACKs), and unrelated machines; conflicting waiver kinds
    or reasons fail closed with ``cleanup_plan_mismatch``.
    """
    required_set = {str(m) for m in payload.get("required_machines", ())}
    exempted_set = {str(m) for m in payload.get("exempted_machines", ())}
    raw_acks = payload.get("acknowledgements")
    acks = raw_acks if isinstance(raw_acks, Mapping) else {}
    new_unreg: dict[str, str] = {}
    new_offline: dict[str, str] = {}
    sat_unreg: dict[str, str] = {}
    sat_offline: dict[str, str] = {}
    unrel_unreg: dict[str, str] = {}
    unrel_offline: dict[str, str] = {}
    for requested_map, expected_kind, new_out, sat_out, unrel_out in (
        (unreg, "operator_waived_unregistered_machine", new_unreg, sat_unreg, unrel_unreg),
        (offline, "operator_waived_offline_machine", new_offline, sat_offline, unrel_offline),
    ):
        for m_name, requested_reason in requested_map.items():
            if m_name in exempted_set:
                sat_out[m_name] = requested_reason
                continue
            existing = acks.get(m_name)
            if isinstance(existing, Mapping):
                if is_valid_waiver_acknowledgement(existing):
                    recorded_kind = existing.get("waived_reason")
                    if recorded_kind in _EXEMPT_WAIVED_REASONS:
                        sat_out[m_name] = requested_reason
                        continue
                    if recorded_kind == expected_kind and existing.get("operator_waiver_reason") == requested_reason:
                        sat_out[m_name] = requested_reason
                        continue
                    _conflict(
                        "cleanup_plan_mismatch",
                        f"Conflicting cleanup waiver for machine {m_name!r} in {plan_label}: "
                        f"recorded {recorded_kind!r} ({existing.get('operator_waiver_reason')!r}) "
                        f"vs requested {expected_kind!r} ({requested_reason!r}).",
                    )
                if existing.get("waived") is True:
                    _conflict(
                        "cleanup_plan_mismatch",
                        f"Existing waiver entry for machine {m_name!r} in {plan_label} is malformed.",
                    )
                sat_out[m_name] = requested_reason
                continue
            if m_name in required_set:
                new_out[m_name] = requested_reason
            else:
                unrel_out[m_name] = requested_reason
    return WaiverPartition(
        new_unregistered=MappingProxyType(new_unreg),
        new_offline=MappingProxyType(new_offline),
        satisfied_unregistered=MappingProxyType(sat_unreg),
        satisfied_offline=MappingProxyType(sat_offline),
        unrelated_unregistered=MappingProxyType(unrel_unreg),
        unrelated_offline=MappingProxyType(unrel_offline),
    )


def _is_registration_lease_expired(
    registrations: RegistrationStore,
    reg: RegistrationRecord,
    *,
    now_dt: datetime,
    explicit_now_utc: bool,
    reclaimer_clock: kernel.ClockObservation | None,
    clock_skew_allowance_seconds: float | None,
    now_monotonic: float | None,
    lease_policy: kernel.LeasePolicy | None = None,
) -> bool:
    if reg.lease_expires_at is None:
        return False
    if reclaimer_clock is None:
        raise kernel.ValidationError(
            "missing_reclaimer_clock",
            "Offline-machine lease expiry verification requires reclaimer_clock.",
        )
    if type(reclaimer_clock) is not kernel.ClockObservation:
        raise kernel.ValidationError(
            "invalid_reclaimer_clock",
            f"Expected ClockObservation, got {type(reclaimer_clock).__name__}.",
        )
    exp_dt = kernel.parse_utc_strict(reg.lease_expires_at)
    policy = lease_policy if lease_policy is not None else registrations._read_lease_policy()
    if clock_skew_allowance_seconds is None:
        skew = policy.max_clock_skew_seconds
    else:
        checked_skew = kernel.require_finite_float(
            clock_skew_allowance_seconds, "clock_skew_allowance_seconds", min_value=0.0
        )
        skew = max(policy.max_clock_skew_seconds, checked_skew)
    if reclaimer_clock.provider not in policy.clock_provider_priority:
        _conflict(
            "reclaimer_clock_provider_disallowed",
            f"Reclaimer clock provider {reclaimer_clock.provider.value!r} is not permitted by lease policy.",
        )
    wall_age = (now_dt - reclaimer_clock.observed_at).total_seconds()
    if -wall_age > policy.max_clock_skew_seconds:
        _conflict(
            "reclaimer_clock_unhealthy",
            "Reclaimer clock observation timestamp is ahead of current UTC beyond policy skew limit.",
        )
    if wall_age > policy.clock_observation_max_age_seconds:
        _conflict(
            "reclaimer_clock_unhealthy",
            "Reclaimer clock observation wall-clock age exceeds maximum age allowed by lease policy.",
        )
    effective_margin = max(
        reclaimer_clock.provider_margin_seconds,
        policy.clock_provider_margin_seconds,
    )
    wall_bound = (
        reclaimer_clock.observed_bound_seconds + max(0.0, wall_age) * reclaimer_clock.max_drift_rate + effective_margin
    )
    # Always enforce monotonic forward-jump, rollback, and conservative effective_now_dt checks
    # (even when callers supply explicit now_utc/updated_at).
    del explicit_now_utc
    mono = (
        time.monotonic()
        if now_monotonic is None
        else kernel.require_finite_float(now_monotonic, "now_monotonic", min_value=0.0)
    )
    if mono < reclaimer_clock.monotonic_observed_at:
        _conflict(
            "clock_monotonic_regression",
            "now_monotonic precedes reclaimer clock observation.",
        )
    mono_age = mono - reclaimer_clock.monotonic_observed_at
    if wall_age + policy.max_clock_skew_seconds < mono_age:
        _conflict(
            "reclaimer_clock_unhealthy",
            "Wall clock rolled back relative to monotonic clock beyond policy skew limit.",
        )
    if wall_age - mono_age > policy.max_clock_skew_seconds:
        _conflict(
            "reclaimer_clock_unhealthy",
            "Wall clock jumped forward relative to monotonic clock beyond policy skew limit.",
        )
    if mono_age > policy.clock_observation_max_age_seconds:
        _conflict(
            "reclaimer_clock_unhealthy",
            "Reclaimer clock observation exceeds maximum age allowed by lease policy.",
        )
    divergence_delta = abs(mono_age - wall_age)
    mono_bound = reclaimer_clock.observed_bound_seconds + mono_age * reclaimer_clock.max_drift_rate + effective_margin
    reclaimer_bound = max(mono_bound + divergence_delta, wall_bound)
    # Never allow a forward wall-clock step (even within skew) to advance reclaim time beyond observed_at + mono_age.
    mono_utc = reclaimer_clock.observed_at + timedelta(seconds=mono_age)
    effective_now_dt = min(now_dt, mono_utc)
    if reclaimer_bound > policy.max_clock_skew_seconds:
        _conflict(
            "reclaimer_clock_unhealthy",
            "Reclaimer clock error bound exceeds lease policy limit.",
        )
    return kernel.can_reclaim_prelaunch_lease(exp_dt, skew, reclaimer_bound, now_utc=effective_now_dt)


def validate_cleanup_waivers(
    registrations: RegistrationStore,
    waivers: Mapping[str, str],
    *,
    offline_waivers: Mapping[str, str] = MappingProxyType({}),
    local_machine_name: kernel.MachineName | None = None,
    tasks: Any | None = None,
    layout: Any | None = None,
    ensure_durable: bool = False,
    now_utc: datetime | None = None,
    reclaimer_clock: kernel.ClockObservation | None = None,
    clock_skew_allowance_seconds: float | None = None,
    now_monotonic: float | None = None,
    lease_policy: kernel.LeasePolicy | None = None,
) -> Mapping[str, str]:
    """Validate unregistered- and offline-machine cleanup waivers without mutating state."""
    frozen = _freeze_waivers(waivers, field_name="operator_waived_unregistered_machine")
    frozen_offline = _freeze_waivers(offline_waivers, field_name="operator_waived_offline_machine")
    overlap = sorted(set(frozen) & set(frozen_offline))
    if overlap:
        _conflict(
            "conflicting_cleanup_waiver",
            f"Machine(s) cannot be waived as both unregistered and offline: {', '.join(overlap)}.",
        )
    if not frozen and not frozen_offline:
        return frozen
    explicit_now_utc = now_utc is not None
    now_dt = datetime.now(timezone.utc) if now_utc is None else now_utc
    waived_machines: list[kernel.MachineName] = []
    offline_eligible_regs: list[tuple[str, RegistrationRecord]] = []
    for waived_name in sorted(frozen):
        m_name = kernel.MachineName(waived_name)
        reg = registrations.read_machine_registration(m_name, ensure_durable=ensure_durable)
        if reg is not None:
            if reg.status == "eligible":
                _conflict(
                    "cannot_waive_eligible_machine",
                    f"Cannot waive live eligible registered machine {waived_name!r}, even under a frozen cleanup plan.",
                )
            _conflict(
                "cannot_waive_registered_machine",
                f"Cannot waive machine {waived_name!r} with existing registration ({reg.status}).",
            )
        if local_machine_name is not None and m_name == local_machine_name:
            _conflict(
                "cannot_waive_local_machine",
                f"Cannot waive local machine {waived_name!r}.",
            )
        res = registrations.read_reservation(m_name)
        if res is not None and res.is_active_at(now_dt):
            _conflict(
                "cannot_waive_reserved_machine",
                f"Cannot waive machine {waived_name!r} with active registration reservation {res.reservation_id.value!r}.",
            )
        waived_machines.append(m_name)
    for waived_name in sorted(frozen_offline):
        m_name = kernel.MachineName(waived_name)
        if local_machine_name is not None and m_name == local_machine_name:
            _conflict(
                "cannot_waive_local_machine",
                f"Cannot waive local machine {waived_name!r}.",
            )
        reg = registrations.read_machine_registration(m_name, ensure_durable=ensure_durable)
        if reg is None:
            _conflict(
                "cannot_waive_unregistered_as_offline",
                f"Machine {waived_name!r} has no registration; use --waive-unregistered-machine.",
            )
        if reg.status == "eligible":
            if not _is_registration_lease_expired(
                registrations,
                reg,
                now_dt=now_dt,
                explicit_now_utc=explicit_now_utc,
                reclaimer_clock=reclaimer_clock,
                clock_skew_allowance_seconds=clock_skew_allowance_seconds,
                now_monotonic=now_monotonic,
                lease_policy=lease_policy,
            ):
                _conflict(
                    "cannot_waive_eligible_machine",
                    f"Cannot waive live eligible machine {waived_name!r}; lease {reg.lease_expires_at!r} has not expired beyond clock allowance.",
                )
            offline_eligible_regs.append((waived_name, reg))
        res = registrations.read_reservation(m_name)
        if res is not None and res.is_active_at(now_dt):
            _conflict(
                "cannot_waive_reserved_machine",
                f"Cannot waive machine {waived_name!r} with active registration reservation {res.reservation_id.value!r}.",
            )
        waived_machines.append(m_name)
    if waived_machines:
        if tasks is None or layout is None:
            raise kernel.ValidationError(
                "missing_ownership_store",
                "Nonempty cleanup waiver validation requires tasks and layout.",
            )
        blocker = find_first_owned_task(
            layout,
            registrations._storage,
            waived_machines,
            tasks=tasks,
            ensure_durable=ensure_durable,
        )
        if blocker is not None:
            m_name, tid = blocker
            _conflict(
                "cannot_waive_machine_with_unresolved_work",
                f"Cannot waive machine {m_name.value!r} with unresolved shared work on {tid.value!r}.",
            )
        if offline_eligible_regs and not explicit_now_utc and now_monotonic is None:
            post_now_dt = datetime.now(timezone.utc)
            post_mono = time.monotonic()
            for waived_name, reg in offline_eligible_regs:
                if not _is_registration_lease_expired(
                    registrations,
                    reg,
                    now_dt=post_now_dt,
                    explicit_now_utc=False,
                    reclaimer_clock=reclaimer_clock,
                    clock_skew_allowance_seconds=clock_skew_allowance_seconds,
                    now_monotonic=post_mono,
                    lease_policy=lease_policy,
                ):
                    _conflict(
                        "cannot_waive_eligible_machine",
                        f"Cannot waive live eligible machine {waived_name!r}; lease {reg.lease_expires_at!r} has not expired beyond clock allowance.",
                    )
    if not frozen_offline:
        return frozen
    return MappingProxyType({**frozen, **frozen_offline})


def _freeze_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze_value(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_value(item) for item in value)
    if isinstance(value, tuple):
        return tuple(_freeze_value(item) for item in value)
    if isinstance(value, set):
        return frozenset(_freeze_value(item) for item in value)
    return value


def _freeze_exemptions(raw: Mapping[str, Mapping[str, Any]]) -> Mapping[str, Mapping[str, Any]]:
    if not isinstance(raw, Mapping):
        raise kernel.ValidationError("invalid_exempted_machines", "exempted_machines must be a Mapping.")
    frozen: dict[str, Mapping[str, Any]] = {}
    for machine_key, info in sorted(raw.items()):
        name = kernel.MachineName(machine_key).value
        if not isinstance(info, Mapping):
            raise kernel.ValidationError("invalid_exempted_machines", f"Exemption for {name!r} must be a Mapping.")
        frozen[name] = MappingProxyType({k: _freeze_value(v) for k, v in info.items()})
    return MappingProxyType(frozen)


@dataclass(frozen=True, slots=True)
class CleanupPrepareRequest:
    """Request to freeze participating machines and enqueue a ``task_cleanup`` obligation."""

    task_id: kernel.TaskId
    obligation_id: kernel.OperationId | None = None
    tx_id: kernel.TxId | None = None
    participating_machines: tuple[kernel.MachineName, ...] = ()
    expected_attempt_ids_by_machine: Mapping[str, frozenset[kernel.AttemptId]] = field(default_factory=_empty_mapping)
    operator_waived_unregistered_machine: Mapping[str, str] = field(default_factory=_empty_mapping)
    due_at: datetime | str | None = None
    older_than_cutoff_utc: str | None = None
    operator_waived_offline_machine: Mapping[str, str] = field(default_factory=_empty_mapping)

    def __post_init__(self) -> None:
        _require_type("task_id", self.task_id, kernel.TaskId)
        _require_type("obligation_id", self.obligation_id, kernel.OperationId, optional=True)
        _require_type("tx_id", self.tx_id, kernel.TxId, optional=True)
        if isinstance(self.participating_machines, (str, bytes, bytearray)) or not isinstance(
            self.participating_machines, Sequence
        ):
            raise kernel.ValidationError(
                "invalid_participating_machines", "participating_machines must be a sequence of MachineName."
            )
        machines = tuple(self.participating_machines)
        if any(type(m) is not kernel.MachineName for m in machines):
            raise kernel.ValidationError("invalid_participating_machines", "Expected MachineName entries.")
        object.__setattr__(self, "participating_machines", tuple(sorted(set(machines))))
        object.__setattr__(
            self,
            "expected_attempt_ids_by_machine",
            _freeze_attempt_map(self.expected_attempt_ids_by_machine, self.task_id),
        )
        frozen_unreg = _freeze_waivers(
            self.operator_waived_unregistered_machine, field_name="operator_waived_unregistered_machine"
        )
        frozen_offline = _freeze_waivers(
            self.operator_waived_offline_machine, field_name="operator_waived_offline_machine"
        )
        overlap = sorted(set(frozen_unreg) & set(frozen_offline))
        if overlap:
            raise kernel.ValidationError(
                "conflicting_cleanup_waiver",
                f"Machine(s) cannot be waived as both unregistered and offline: {', '.join(overlap)}.",
            )
        object.__setattr__(self, "operator_waived_unregistered_machine", frozen_unreg)
        object.__setattr__(self, "operator_waived_offline_machine", frozen_offline)
        if self.due_at is not None:
            object.__setattr__(self, "due_at", _normalize_utc(self.due_at, "due_at"))
        if self.older_than_cutoff_utc is not None and not kernel.is_valid_utc_timestamp(self.older_than_cutoff_utc):
            raise kernel.ValidationError(
                "invalid_older_than_cutoff_utc",
                f"older_than_cutoff_utc must be strict UTC ISO-8601, got {self.older_than_cutoff_utc!r}.",
            )


@dataclass(frozen=True, slots=True)
class CleanupPrepared:
    """Result returned by ``CleanupService.prepare_task_cleanup``."""

    obligation_id: kernel.OperationId
    task_id: kernel.TaskId
    final_task_rev: kernel.Revision
    required_machines: tuple[kernel.MachineName, ...]
    expected_attempt_ids_by_machine: Mapping[str, frozenset[kernel.AttemptId]] = field(default_factory=_empty_mapping)
    exempted_machines: Mapping[str, Mapping[str, Any]] = field(default_factory=_empty_mapping)
    acknowledgements: Mapping[str, Mapping[str, Any]] = field(default_factory=_empty_mapping)
    all_required_acknowledged: bool = False
    created: bool = True
    tx_id: kernel.TxId | None = None

    def __post_init__(self) -> None:
        _require_type("obligation_id", self.obligation_id, kernel.OperationId)
        _require_type("task_id", self.task_id, kernel.TaskId)
        _require_type("final_task_rev", self.final_task_rev, kernel.Revision)
        _require_type("tx_id", self.tx_id, kernel.TxId, optional=True)
        if type(self.required_machines) is not tuple or any(
            type(m) is not kernel.MachineName for m in self.required_machines
        ):
            raise kernel.ValidationError("invalid_required_machines", "Expected tuple[MachineName, ...].")
        kernel.require_strict_bool(self.all_required_acknowledged, "all_required_acknowledged")
        kernel.require_strict_bool(self.created, "created")
        object.__setattr__(
            self,
            "expected_attempt_ids_by_machine",
            _freeze_attempt_map(self.expected_attempt_ids_by_machine, self.task_id),
        )
        object.__setattr__(self, "exempted_machines", _freeze_exemptions(self.exempted_machines))
        object.__setattr__(self, "acknowledgements", _freeze_exemptions(self.acknowledgements))


@dataclass(frozen=True, slots=True)
class CleanupAckRequest:
    """Strongly evidenced per-machine cleanup acknowledgement request."""

    obligation_id: kernel.OperationId
    task_id: kernel.TaskId
    machine_name: kernel.MachineName
    proof_kind: CleanupProofKind
    receipt_id: str
    receipt_digest: kernel.Digest
    verified_attempt_ids: frozenset[kernel.AttemptId]
    acknowledged_at: str

    def __post_init__(self) -> None:
        _require_type("obligation_id", self.obligation_id, kernel.OperationId)
        _require_type("task_id", self.task_id, kernel.TaskId)
        _require_type("machine_name", self.machine_name, kernel.MachineName)
        if type(self.proof_kind) is not str or self.proof_kind not in _VALID_PROOF_KINDS:
            raise kernel.ValidationError(
                "invalid_cleanup_proof_kind",
                f"proof_kind must be one of {sorted(_VALID_PROOF_KINDS)}, got {self.proof_kind!r}.",
            )
        _validate_receipt_id(self.receipt_id)
        _require_type("receipt_digest", self.receipt_digest, kernel.Digest)
        if type(self.verified_attempt_ids) is not frozenset or any(
            type(aid) is not kernel.AttemptId for aid in self.verified_attempt_ids
        ):
            raise kernel.ValidationError(
                "invalid_verified_attempt_ids",
                "verified_attempt_ids must be a frozenset of AttemptId.",
            )
        for aid in self.verified_attempt_ids:
            if aid.task_id != self.task_id:
                raise kernel.ValidationError(
                    "attempt_task_mismatch",
                    f"Attempt {aid.value!r} does not belong to task {self.task_id.value!r}.",
                )
        if not kernel.is_valid_utc_timestamp(self.acknowledged_at):
            raise kernel.ValidationError(
                "invalid_acknowledged_at",
                f"acknowledged_at must be strict UTC ISO-8601, got {self.acknowledged_at!r}.",
            )


@dataclass(frozen=True, slots=True)
class CleanupAckOutcome:
    """Outcome returned by ``CleanupService.record_cleanup_ack``."""

    status: CleanupAckStatus
    obligation_id: kernel.OperationId
    machine_name: kernel.MachineName
    all_required_acknowledged: bool
    reason: kernel.ReasonRef | None = None

    def __post_init__(self) -> None:
        if type(self.status) is not str or self.status not in {"recorded", "already_recorded", "rejected"}:
            raise kernel.ValidationError("invalid_cleanup_ack_status", f"Invalid status: {self.status!r}.")
        _require_type("obligation_id", self.obligation_id, kernel.OperationId)
        _require_type("machine_name", self.machine_name, kernel.MachineName)
        kernel.require_strict_bool(self.all_required_acknowledged, "all_required_acknowledged")
        _require_type("reason", self.reason, kernel.ReasonRef, optional=True)


@dataclass(frozen=True, slots=True)
class FinalizeTaskCleanupStepRequest:
    """Request to run one bounded B6 tombstone-first cleanup step."""

    obligation_id: kernel.OperationId
    task_id: kernel.TaskId
    tx_id: kernel.TxId | None = None
    cleaned_at: datetime | str | None = None

    def __post_init__(self) -> None:
        _require_type("obligation_id", self.obligation_id, kernel.OperationId)
        _require_type("task_id", self.task_id, kernel.TaskId)
        _require_type("tx_id", self.tx_id, kernel.TxId, optional=True)
        if self.cleaned_at is not None:
            object.__setattr__(self, "cleaned_at", _normalize_utc(self.cleaned_at, "cleaned_at"))


def _ack_proof_signature(entry: Mapping[str, Any]) -> tuple[str, str, str, tuple[str, ...]]:
    return (
        str(entry["proof_kind"]),
        str(entry["receipt_id"]),
        str(entry["receipt_digest"]),
        tuple(sorted(str(x) for x in entry["verified_attempt_ids"])),
    )


def _extract_machine_and_attempt(
    doc: Mapping[str, Any],
    task_id: kernel.TaskId,
    *,
    record_type: str,
    label: str,
) -> tuple[kernel.MachineName | None, kernel.AttemptId | None, int | None]:
    nested = doc.get("claim")
    source = nested if isinstance(nested, Mapping) else doc
    raw_machine = doc.get("machine_name")
    if raw_machine is None and source is not doc:
        raw_machine = source.get("machine_name")
    machine: kernel.MachineName | None = None
    if raw_machine is not None:
        if type(raw_machine) is not str or not raw_machine:
            _fail(
                "cleanup_archive_corrupt",
                f"Invalid machine_name {raw_machine!r} in {record_type} {label!r} for task {task_id.value!r}.",
            )
        try:
            machine = kernel.MachineName(raw_machine)
        except kernel.ValidationError as exc:
            raise kernel.FailClosedError(
                "cleanup_archive_corrupt",
                f"Invalid machine_name {raw_machine!r} in {record_type} {label!r}: {exc}",
                reason=project_reason(ProjectReasonCode.INVARIANT_VIOLATION),
            ) from exc

    raw_attempt = doc.get("attempt_id")
    if raw_attempt is None and source is not doc:
        raw_attempt = source.get("attempt_id")
    raw_num = doc.get("attempt_number")
    if raw_num is None and source is not doc:
        raw_num = source.get("attempt_number")

    attempt_num: int | None = None
    if raw_num is not None:
        if type(raw_num) is not int or raw_num < 1:
            _fail(
                "cleanup_archive_corrupt",
                f"Invalid attempt_number {raw_num!r} in {record_type} {label!r} for task {task_id.value!r}.",
            )
        attempt_num = raw_num

    attempt_id: kernel.AttemptId | None = None
    if raw_attempt is not None:
        if type(raw_attempt) is not str or not raw_attempt:
            _fail(
                "cleanup_archive_corrupt",
                f"Invalid attempt_id {raw_attempt!r} in {record_type} {label!r} for task {task_id.value!r}.",
            )
        try:
            parsed = kernel.AttemptId.parse(raw_attempt)
        except kernel.ValidationError as exc:
            raise kernel.FailClosedError(
                "cleanup_archive_corrupt",
                f"Malformed attempt_id {raw_attempt!r} in {record_type} {label!r}: {exc}",
                reason=project_reason(ProjectReasonCode.INVARIANT_VIOLATION),
            ) from exc
        if parsed.task_id != task_id:
            _fail(
                "cleanup_archive_corrupt",
                f"Cross-task attempt_id {parsed.value!r} in {record_type} {label!r} for task {task_id.value!r}.",
            )
        if attempt_num is not None and parsed.attempt_number != attempt_num:
            _fail(
                "cleanup_archive_corrupt",
                f"attempt_id {parsed.value!r} disagrees with attempt_number={attempt_num} in {record_type} {label!r}.",
            )
        attempt_id = parsed
    elif attempt_num is not None:
        attempt_id = kernel.AttemptId(task_id=task_id, attempt_number=attempt_num)

    if record_type == "attempt_archive" and attempt_id is None:
        _fail(
            "cleanup_archive_corrupt",
            f"Attempt archive {label!r} for task {task_id.value!r} lacks attempt_id and attempt_number.",
        )

    raw_token = doc.get("fencing_token")
    if raw_token is None and source is not doc:
        raw_token = source.get("fencing_token")
    token: int | None = None
    if raw_token is not None:
        if type(raw_token) is not int or raw_token < 1:
            _fail(
                "cleanup_archive_corrupt",
                f"Invalid fencing_token {raw_token!r} in {record_type} {label!r} for task {task_id.value!r}.",
            )
        token = raw_token
    return machine, attempt_id, token


def _validate_plan_compatibility(
    plan: Mapping[str, Any],
    req: CleanupPrepareRequest,
    *,
    plan_label: str,
) -> None:
    """Reject caller inputs incompatible with an already frozen cleanup plan."""
    frozen_required = {str(m) for m in plan.get("required_machines", ())}
    frozen_exempted = {str(m) for m in plan.get("exempted_machines", ())}
    frozen_all = frozen_required | frozen_exempted
    frozen_attempts = {
        str(m): {str(aid) for aid in aids} for m, aids in plan.get("expected_attempt_ids_by_machine", {}).items()
    }
    for supplied_machine in req.participating_machines:
        if supplied_machine.value not in frozen_all:
            _conflict(
                "cleanup_plan_mismatch",
                f"Machine {supplied_machine.value!r} is not part of frozen cleanup plan {plan_label}.",
            )
    for m_str, aids in req.expected_attempt_ids_by_machine.items():
        if m_str not in frozen_all or not {aid.value for aid in aids}.issubset(frozen_attempts.get(m_str, set())):
            _conflict(
                "cleanup_plan_mismatch",
                f"Expected attempts for {m_str!r} conflict with frozen cleanup plan {plan_label}.",
            )
    for waived_name, requested_reason in req.operator_waived_unregistered_machine.items():
        if waived_name in frozen_required:
            recorded_acks = plan.get("acknowledgements")
            entry = recorded_acks.get(waived_name) if isinstance(recorded_acks, Mapping) else None
            if (
                isinstance(entry, Mapping)
                and entry.get("waived") is True
                and entry.get("waived_reason") == "operator_waived_unregistered_machine"
                and entry.get("operator_waiver_reason") == requested_reason
            ):
                continue
            _conflict(
                "cleanup_plan_mismatch",
                f"Cannot waive required machine {waived_name!r} in frozen cleanup plan {plan_label}.",
            )
    for waived_name, requested_reason in req.operator_waived_offline_machine.items():
        if waived_name in frozen_required:
            recorded_acks = plan.get("acknowledgements")
            entry = recorded_acks.get(waived_name) if isinstance(recorded_acks, Mapping) else None
            if (
                isinstance(entry, Mapping)
                and entry.get("waived") is True
                and entry.get("waived_reason") == "operator_waived_offline_machine"
                and entry.get("operator_waiver_reason") == requested_reason
            ):
                continue
            _conflict(
                "cleanup_plan_mismatch",
                f"Cannot waive required machine {waived_name!r} in frozen cleanup plan {plan_label}.",
            )


def _parse_orphan_artifact_ref(task_id: kernel.TaskId, artifact_ref: str) -> tuple[str, str]:
    """Validate strict project-relative ``tasks/<task_id>/{detached,releases,decisions}/<leaf>``."""
    if type(artifact_ref) is not str or not artifact_ref or "\x00" in artifact_ref or "\\" in artifact_ref:
        raise kernel.ValidationError("invalid_artifact_ref", f"Invalid artifact_ref: {artifact_ref!r}.")
    if artifact_ref.startswith("/"):
        raise kernel.ValidationError("invalid_artifact_ref", f"Absolute artifact_ref rejected: {artifact_ref!r}.")
    parts = artifact_ref.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise kernel.ValidationError("invalid_artifact_ref", f"Traversal artifact_ref rejected: {artifact_ref!r}.")
    if len(parts) != 4 or parts[0] != "tasks" or parts[1] != task_id.value or parts[2] not in _ORPHAN_SUBDIRS:
        raise kernel.ValidationError(
            "invalid_artifact_ref",
            f"artifact_ref must match 'tasks/{task_id.value}/{{detached,releases,decisions}}/<file>', "
            f"got {artifact_ref!r}.",
        )
    return parts[2], parts[3]


def _task_ready_owner(task: TaskAggregate) -> kernel.ScopeKey:
    return ready_owner_scope_key(task.placement, group_name=task.group_name)


def _check_ancestor_dirs_no_symlink(parts: Sequence[Path]) -> bool:
    """Return ``True`` if every existing path in ``parts`` is a non-symlink directory, else ``False`` if absent."""
    for candidate in parts:
        storage.check_io_boundary(candidate)
        try:
            st = os.lstat(candidate)
        except FileNotFoundError:
            return False
        if stat.S_ISLNK(st.st_mode):
            raise storage.SymlinkRejectedError(f"symlink rejected for cleanup directory: {candidate}")
        if not stat.S_ISDIR(st.st_mode):
            raise storage.InvalidFileTypeError(f"expected directory for cleanup path: {candidate}")
    return True


def _assert_before_delete(path: Path) -> None:
    storage.check_io_boundary(path)
    storage.assert_writable(path)
    storage.check_mutation_fence(path)


def _validate_subpath_components(raw: object) -> tuple[str, ...]:
    """Validate a persisted relative subpath cursor (reject traversal, separators, and NUL)."""
    if raw is None:
        return ()
    if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, Sequence):
        raise kernel.ValidationError("invalid_active_subpath", "active_subpath must be a sequence of segment strings.")
    return tuple(_validate_safe_segment(part, "active_subpath") for part in raw)


def _resolve_existing_subpath(directory: Path, start_relpath: tuple[str, ...]) -> list[str]:
    """Walk ``start_relpath`` under ``directory`` rejecting symlinks/non-dirs; trim vanished tail."""
    active: list[str] = []
    current = directory
    for part in start_relpath:
        nxt = current / part
        storage.check_io_boundary(nxt)
        try:
            st = os.lstat(nxt)
        except FileNotFoundError:
            break
        if stat.S_ISLNK(st.st_mode):
            raise storage.SymlinkRejectedError(f"symlink rejected for cleanup subpath: {nxt}")
        if not stat.S_ISDIR(st.st_mode):
            raise storage.InvalidFileTypeError(f"expected directory for cleanup subpath: {nxt}")
        active.append(part)
        current = nxt
    return active


def _unlink_tree_within_budget(
    directory: Path,
    *,
    budget: kernel.WorkBudget,
    parent_to_sync: Path,
    durable: storage.DurableStore,
    start_relpath: tuple[str, ...] = (),
) -> tuple[bool, bool, tuple[str, ...]]:
    """Delete entries under ``directory`` bottom-up within ``budget`` with a resumable subpath cursor.

    Enumerates lazily via ``os.scandir`` (never materializing full directories),
    charges directory descents and disappeared entries against ``budget``,
    enforces per-write ``MutationFence`` checks for every ``unlink`` and ``rmdir``,
    and returns ``(removed_all, budget_exhausted, next_relpath)``.
    """
    validated_rel = _validate_subpath_components(start_relpath)
    storage.check_io_boundary(directory)
    try:
        st = os.lstat(directory)
    except FileNotFoundError:
        return True, False, ()
    if stat.S_ISLNK(st.st_mode):
        raise storage.SymlinkRejectedError(f"symlink rejected for cleanup directory: {directory}")
    if not stat.S_ISDIR(st.st_mode):
        raise storage.InvalidFileTypeError(f"expected directory for cleanup target: {directory}")

    active = _resolve_existing_subpath(directory, validated_rel)
    while True:
        current = directory.joinpath(*active) if active else directory
        changed = False
        descended = False
        try:
            with storage.open_directory_nofollow(current) as dir_fd:
                try:
                    with os.scandir(dir_fd) as it:
                        for entry in it:
                            res = budget.reserve(max_operations=1)
                            if res is None:
                                return False, True, tuple(active)
                            name = entry.name
                            try:
                                entry_stat = os.lstat(name, dir_fd=dir_fd)
                            except FileNotFoundError:
                                # Charge disappeared entry traversal against budget.
                                budget.consume_item()
                                budget.commit(res, actual_operations=1)
                                if not budget.can_admit(max_operations=1):
                                    return False, True, tuple(active)
                                continue
                            if stat.S_ISDIR(entry_stat.st_mode) and not stat.S_ISLNK(entry_stat.st_mode):
                                # Charge recursive directory descent and jump straight to child on resume.
                                budget.consume_item()
                                budget.commit(res, actual_operations=1)
                                active.append(name)
                                if not budget.can_admit(max_operations=1):
                                    return False, True, tuple(active)
                                descended = True
                                break
                            try:
                                deleted = durable.unlink_if_same_inode(
                                    current / name,
                                    entry_stat.st_dev,
                                    entry_stat.st_ino,
                                    sync_parent=False,
                                )
                            except BaseException:
                                budget.release(res)
                                raise
                            if deleted:
                                changed = True
                            budget.consume_item()
                            budget.commit(res, actual_operations=1)
                            if not budget.can_admit(max_operations=1):
                                return False, True, tuple(active)
                finally:
                    if changed:
                        os.fsync(dir_fd)
        except FileNotFoundError:
            if not active:
                return True, False, ()
            active.pop()
            continue

        if descended:
            continue

        res = budget.reserve(max_operations=1)
        if res is None:
            return False, True, tuple(active)
        try:
            with storage.open_directory_nofollow(current.parent) as p_fd:
                _assert_before_delete(current)
                try:
                    os.rmdir(current.name, dir_fd=p_fd)
                except FileNotFoundError:
                    pass
                os.fsync(p_fd)
        except FileNotFoundError:
            pass
        except BaseException:
            budget.release(res)
            raise
        budget.consume_item()
        budget.commit(res, actual_operations=1)
        if not active:
            if parent_to_sync.exists():
                durable.fsync_directory(parent_to_sync)
            return True, False, ()
        active.pop()
        if not budget.can_admit(max_operations=1):
            return False, True, tuple(active)


class CleanupService:
    """Format-7 shared task cleanup orchestrator and closed GC primitives."""

    def __init__(
        self,
        layout: ProjectLayout | Path,
        *,
        project_id: kernel.ProjectId | str,
        storage: storage.DurableStore | None = None,
        locks: ProjectLockManager | None = None,
        scope_fences: ScopeFenceStore | None = None,
        blob_store: ProjectBlobStore | None = None,
        task_store: TaskCellStore | None = None,
        registration_store: RegistrationStore | None = None,
        obligation_store: ObligationStore | None = None,
        dependency_graph: DependencyGraphStore | None = None,
        project_tx: ProjectTx | None = None,
        projection_sink: ProjectionSink = NULL_PROJECTION_SINK,
        staging: storage.StagingArea | None = None,
    ) -> None:
        self._layout = layout if type(layout) is ProjectLayout else ProjectLayout(layout)
        self._project_id = project_id if type(project_id) is kernel.ProjectId else kernel.ProjectId(project_id)
        self._storage = storage if storage is not None else _default_storage()
        self._locks = locks if locks is not None else ProjectLockManager(self._layout)
        self._staging = staging if staging is not None else _default_staging(self._layout)
        self._scope_fences = (
            scope_fences
            if scope_fences is not None
            else ScopeFenceStore(self._layout, project_id=self._project_id, storage=self._storage, locks=self._locks)
        )
        self._blobs = (
            blob_store
            if blob_store is not None
            else ProjectBlobStore(self._layout, storage=self._storage, locks=self._locks)
        )
        self._tx = (
            project_tx
            if project_tx is not None
            else ProjectTx(
                self._layout,
                project_id=self._project_id,
                storage=self._storage,
                locks=self._locks,
                scope_fences=self._scope_fences,
                projection_sink=projection_sink,
            )
        )
        self._tasks = (
            task_store
            if task_store is not None
            else TaskCellStore(
                self._layout,
                storage=self._storage,
                locks=self._locks,
                blob_store=self._blobs,
                staging=self._staging,
            )
        )
        self._registrations = (
            registration_store
            if registration_store is not None
            else RegistrationStore(self._layout, storage=self._storage, locks=self._locks, staging=self._staging)
        )
        self._obligations = (
            obligation_store
            if obligation_store is not None
            else ObligationStore(self._layout, storage=self._storage, locks=self._locks, staging=self._staging)
        )
        self._deps = (
            dependency_graph
            if dependency_graph is not None
            else DependencyGraphStore(
                self._layout,
                project_id=self._project_id,
                storage_store=self._storage,
                locks=self._locks,
                task_store=self._tasks,
                project_tx=self._tx,
                staging=self._staging,
            )
        )

    def _scan_archive_dir(
        self,
        directory: Path,
        *,
        max_bytes: int,
        record_type: str,
        task_id: kernel.TaskId,
    ) -> list[tuple[kernel.MachineName | None, kernel.AttemptId | None, int | None, str]]:
        if not _check_ancestor_dirs_no_symlink((directory,)):
            return []
        found: list[tuple[kernel.MachineName | None, kernel.AttemptId | None, int | None, str]] = []
        with storage.open_directory_nofollow(directory) as dir_fd:
            with os.scandir(dir_fd) as it:
                names = sorted(entry.name for entry in it if entry.name.endswith(".json"))
            for name in names:
                try:
                    raw = self._storage.read_bytes_limited_at(
                        dir_fd, name, max_bytes=max_bytes, record_type=record_type
                    )
                    doc = storage.decode_strict_json_object(raw, max_bytes=max_bytes, record_type=record_type)
                except (storage.StorageError, OSError, kernel.ValidationError) as exc:
                    _fail(
                        "cleanup_archive_corrupt",
                        f"Failed reading {record_type} {directory / name}: {exc}",
                        ProjectReasonCode.DURABILITY_UNKNOWN,
                    )
                machine, attempt_id, token = _extract_machine_and_attempt(
                    doc, task_id, record_type=record_type, label=name
                )
                found.append((machine, attempt_id, token, name))
        return found

    def _collect_participation(
        self,
        task: TaskAggregate,
        req: CleanupPrepareRequest,
        *,
        actor: kernel.VerifiedActor | None = None,
    ) -> tuple[tuple[kernel.MachineName, ...], dict[str, set[kernel.AttemptId]]]:
        del actor  # Non-participating CLI initiators are not added to required_machines.
        machines: set[kernel.MachineName] = set(req.participating_machines)
        machines.update(task.placement.machines)
        attempts_by_machine: dict[str, set[kernel.AttemptId]] = {}
        for m_str, aids in req.expected_attempt_ids_by_machine.items():
            m_name = kernel.MachineName(m_str)
            machines.add(m_name)
            attempts_by_machine.setdefault(m_str, set()).update(aids)

        claim_records = self._scan_archive_dir(
            self._layout.task_claim_archive_dir(task.task_id),
            max_bytes=CLAIM_ARCHIVE_MAX_BYTES,
            record_type="claim_archive",
            task_id=task.task_id,
        )
        attempt_records = self._scan_archive_dir(
            self._layout.attempt_archive_dir(task.task_id),
            max_bytes=ATTEMPT_ARCHIVE_MAX_BYTES,
            record_type="attempt_archive",
            task_id=task.task_id,
        )
        token_to_machine: dict[int, kernel.MachineName] = {}

        def _register_claim(
            machine: kernel.MachineName | None,
            attempt_id: kernel.AttemptId | None,
            token: int | None,
            label: str,
        ) -> None:
            if machine is None:
                _fail(
                    "cleanup_machine_unresolvable",
                    f"Claim archive {label!r} for task {task.task_id.value!r} lacks machine_name.",
                )
            machines.add(machine)
            if token is not None:
                prior = token_to_machine.get(token)
                if prior is not None and prior != machine:
                    _fail(
                        "cleanup_archive_corrupt",
                        f"Conflicting machines ({prior.value!r} vs {machine.value!r}) for fencing_token={token} "
                        f"of task {task.task_id.value!r}.",
                    )
                token_to_machine[token] = machine
            if attempt_id is not None:
                attempts_by_machine.setdefault(machine.value, set()).add(attempt_id)

        for machine, attempt_id, token, name in claim_records:
            _register_claim(machine, attempt_id, token, name)

        if task.last_archive_ref is not None:
            loaded_last: dict[str, Mapping[str, Any]] = {}
            for ref, max_bytes, rec_type, expected_prefix in (
                (
                    task.last_archive_ref.claim_ref,
                    CLAIM_ARCHIVE_MAX_BYTES,
                    "claim_archive",
                    f"claims/archive/{task.task_id.value}/",
                ),
                (
                    task.last_archive_ref.attempt_ref,
                    ATTEMPT_ARCHIVE_MAX_BYTES,
                    "attempt_archive",
                    f"attempts/{task.task_id.value}/",
                ),
            ):
                if not ref.startswith(expected_prefix) or ".." in ref.split("/"):
                    _fail(
                        "cleanup_archive_invalid",
                        f"Invalid last_archive_ref {ref!r} for task {task.task_id.value!r}.",
                    )
                path = self._layout.shared_root / ref
                try:
                    doc = self._storage.read_json_limited(path, max_bytes=max_bytes, record_type=rec_type)
                except FileNotFoundError as exc:
                    raise kernel.FailClosedError(
                        "cleanup_archive_missing",
                        f"Authoritative last_archive_ref {ref!r} missing for task {task.task_id.value!r}.",
                        reason=project_reason(ProjectReasonCode.DURABILITY_UNKNOWN),
                    ) from exc
                except (storage.StorageError, OSError, kernel.ValidationError) as exc:
                    raise kernel.FailClosedError(
                        "cleanup_archive_corrupt",
                        f"Authoritative last_archive_ref {ref!r} unreadable for task {task.task_id.value!r}: {exc}",
                        reason=project_reason(ProjectReasonCode.DURABILITY_UNKNOWN),
                    ) from exc
                loaded_last[rec_type] = doc

            expected_pair_digest = storage.canonical_json_digest(
                {
                    "attempt_ref": task.last_archive_ref.attempt_ref,
                    "claim_ref": task.last_archive_ref.claim_ref,
                    "attempt_digest": storage.canonical_json_digest(loaded_last["attempt_archive"]),
                    "claim_digest": storage.canonical_json_digest(loaded_last["claim_archive"]),
                }
            )
            if expected_pair_digest != task.last_archive_ref.digest.value:
                _fail(
                    "cleanup_archive_corrupt",
                    f"last_archive_ref digest mismatch for task {task.task_id.value!r}.",
                    ProjectReasonCode.DURABILITY_UNKNOWN,
                )

            c_machine, c_attempt, c_token = _extract_machine_and_attempt(
                loaded_last["claim_archive"],
                task.task_id,
                record_type="claim_archive",
                label=task.last_archive_ref.claim_ref,
            )
            _register_claim(c_machine, c_attempt, c_token, task.last_archive_ref.claim_ref)
            a_machine, a_attempt, a_token = _extract_machine_and_attempt(
                loaded_last["attempt_archive"],
                task.task_id,
                record_type="attempt_archive",
                label=task.last_archive_ref.attempt_ref,
            )
            attempt_records.append((a_machine, a_attempt, a_token, task.last_archive_ref.attempt_ref))

        for machine, attempt_id, token, label in attempt_records:
            claim_machine = None if token is None else token_to_machine.get(token)
            if machine is not None and claim_machine is not None and machine != claim_machine:
                _fail(
                    "cleanup_archive_corrupt",
                    f"Conflicting machines ({machine.value!r} vs claim {claim_machine.value!r}) "
                    f"for fencing_token={token} in attempt archive {label!r} of task {task.task_id.value!r}.",
                )
            resolved_machine = machine if machine is not None else claim_machine
            if resolved_machine is None:
                _fail(
                    "cleanup_machine_unresolvable",
                    f"Attempt archive {label!r} (token={token!r}) for task {task.task_id.value!r} "
                    "cannot be resolved to any machine_name.",
                )
            if attempt_id is None:
                _fail(
                    "cleanup_archive_corrupt",
                    f"Attempt archive {label!r} for task {task.task_id.value!r} lacks attempt_id.",
                )
            machines.add(resolved_machine)
            attempts_by_machine.setdefault(resolved_machine.value, set()).add(attempt_id)

        return tuple(sorted(machines)), attempts_by_machine

    def _classify_machines(
        self,
        participating: Sequence[kernel.MachineName],
        waivers: Mapping[str, str],
        *,
        offline_waivers: Mapping[str, str] = MappingProxyType({}),
        actor: kernel.VerifiedActor,
        acknowledged_at: str,
        ensure_durable: bool = False,
        now_utc: datetime | None = None,
        reclaimer_clock: kernel.ClockObservation | None = None,
        clock_skew_allowance_seconds: float | None = None,
        now_monotonic: float | None = None,
        lease_policy: kernel.LeasePolicy | None = None,
    ) -> tuple[tuple[kernel.MachineName, ...], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
        """Classify participating machines (call under ``MACHINE(67, SH)`` for authoritative checks)."""
        validate_cleanup_waivers(
            self._registrations,
            waivers,
            offline_waivers=offline_waivers,
            local_machine_name=actor.machine_name,
            tasks=self._tasks,
            layout=self._layout,
            ensure_durable=ensure_durable,
            now_utc=now_utc,
            reclaimer_clock=reclaimer_clock,
            clock_skew_allowance_seconds=clock_skew_allowance_seconds,
            now_monotonic=now_monotonic,
            lease_policy=lease_policy,
        )
        required = tuple(sorted(set(participating)))
        acknowledgements: dict[str, dict[str, Any]] = {}
        for machine in required:
            if machine == actor.machine_name:
                continue
            reg = self._registrations.read_machine_registration(machine, ensure_durable=ensure_durable)
            status = None if reg is None else reg.status
            if status in _EXEMPT_REGISTRATION_STATUSES:
                waived_reason = "machine_retired" if status == "retired" else "machine_superseded"
                acknowledgements[machine.value] = build_waiver_acknowledgement(
                    acknowledged_at=acknowledged_at,
                    waived_reason=waived_reason,
                    waived_by_machine=actor.machine_name,
                    retired_at=reg.retired_at if reg is not None else None,
                    superseded_at=reg.updated_at if reg is not None else None,
                    registration_generation=reg.registration_generation.value if reg is not None else None,
                    superseded_by_generation=(
                        reg.superseded_by_generation.value
                        if reg is not None and reg.superseded_by_generation is not None
                        else None
                    ),
                )
            elif status is None and machine.value in waivers:
                acknowledgements[machine.value] = build_waiver_acknowledgement(
                    acknowledged_at=acknowledged_at,
                    waived_reason="operator_waived_unregistered_machine",
                    waived_by_machine=actor.machine_name,
                    operator_waiver_reason=waivers[machine.value],
                )
            elif status == "eligible" and reg is not None and machine.value in offline_waivers:
                acknowledgements[machine.value] = build_waiver_acknowledgement(
                    acknowledged_at=acknowledged_at,
                    waived_reason="operator_waived_offline_machine",
                    waived_by_machine=actor.machine_name,
                    operator_waiver_reason=offline_waivers[machine.value],
                    registration_generation=reg.registration_generation.value,
                    lease_expires_at=reg.lease_expires_at,
                )
        return required, acknowledgements, {}

    def _validate_task_cleanable_fields(self, task: TaskAggregate) -> None:
        if task.phase not in kernel.TERMINAL_TASK_PHASES:
            _conflict(
                "task_not_terminal",
                f"Task {task.task_id.value!r} phase {task.phase!r} is not terminal.",
            )
        if task.active_claim is not None:
            _conflict("task_has_active_claim", f"Task {task.task_id.value!r} still has an active claim.")
        if task.current_attempt is not None:
            _conflict("task_has_current_attempt", f"Task {task.task_id.value!r} still has a live current attempt.")
        if task.detached_live_attempts.total_live_count != 0:
            _conflict(
                "task_has_detached_live_attempts",
                f"Task {task.task_id.value!r} still has {task.detached_live_attempts.total_live_count} detached "
                "live attempt(s).",
            )
        if task.pending_releases.total_pending_count != 0:
            _conflict(
                "task_has_pending_releases",
                f"Task {task.task_id.value!r} still has {task.pending_releases.total_pending_count} pending "
                "release(s).",
            )

    def _validate_task_cleanable_locked(self, task: TaskAggregate, *, ensure_durable: bool = True) -> None:
        self._validate_task_cleanable_fields(task)
        if self._deps.has_live_dependents(task.task_id, ensure_durable=ensure_durable):
            _conflict(
                "task_has_live_dependents",
                f"Task {task.task_id.value!r} still has direct dependents in the dependency graph.",
            )

    def assess_cleanup_eligibility(
        self,
        task_ids: Sequence[kernel.TaskId],
        *,
        waived_unregistered_machines: Sequence[str] = (),
        waived_offline_machines: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Assess cleanup eligibility read-only, including terminal state, live claims/attempts, and dependents."""
        waived_names = {str(m) for m in (*waived_unregistered_machines, *waived_offline_machines)}
        eligible: list[str] = []
        blocked: dict[str, list[dict[str, str]]] = {}
        for raw_tid in task_ids:
            tid = raw_tid if type(raw_tid) is kernel.TaskId else kernel.TaskId(raw_tid)
            if self._tasks.has_tombstone(tid):
                blocked[tid.value] = [{"code": "task_cleaned", "message": f"Task {tid.value!r} is already cleaned."}]
                continue
            task = self._tasks.read_task(tid, ensure_durable=False)
            if task is None:
                blocked[tid.value] = [{"code": "task_not_found", "message": f"Task {tid.value!r} not found."}]
                continue
            if task.control.cleanup_pending:
                if waived_names:
                    obl_id = (
                        task.control.cleanup_op_id
                        if task.control.cleanup_op_id is not None
                        else kernel.OperationId(_derive_bounded_id("cleanup", task.task_id.value))
                    )
                    obl = self._obligations.read_obligation_item(obl_id, ensure_durable=False)
                    if (
                        obl is not None
                        and obl.obligation_kind == "task_cleanup"
                        and obl.target_id == tid.value
                        and obl.state not in TERMINAL_OBLIGATION_STATES
                        and obl.phase == "awaiting_acks"
                    ):
                        required = {str(m) for m in obl.payload.get("required_machines", ())}
                        exempted = {str(m) for m in obl.payload.get("exempted_machines", ())}
                        acks = obl.payload.get("acknowledgements", {})
                        unacked = required - exempted - {str(m) for m in acks}
                        if unacked & waived_names:
                            eligible.append(tid.value)
                            continue
                blocked[tid.value] = [
                    {"code": "task_cleanup_already_prepared", "message": f"Task {tid.value!r} is pending cleanup."}
                ]
                continue
            try:
                self._validate_task_cleanable_locked(task, ensure_durable=False)
            except (kernel.ConflictError, kernel.FailClosedError) as exc:
                blocked[tid.value] = [{"code": getattr(exc, "code", "cleanup_blocked"), "message": str(exc)}]
                continue
            eligible.append(tid.value)
        return {
            "eligible_task_ids": eligible,
            "blocked_task_ids": sorted(blocked),
            "blocked": blocked,
        }

    def _find_prepare_cleanup_decision(
        self,
        task: TaskAggregate,
        obligation_id: kernel.OperationId,
    ) -> TxDecisionRecord:
        for rec in task.tx_decisions.hot.values():
            if rec.op_kind == "prepare_task_cleanup" and rec.summary.get("obligation_id") == obligation_id.value:
                return rec
        cursor = task.tx_decisions.cold_index_root
        seen: set[str] = set()
        base_dir = self._layout.task_dir(task.task_id)
        while cursor is not None:
            if cursor.page_ref in seen:
                _fail("decision_index_cycle", f"Cycle in decision index chain for {task.task_id.value!r}.")
            seen.add(cursor.page_ref)
            raw_page = storage.read_immutable_page(
                base_dir / cursor.page_ref,
                max_bytes=_DECISION_INDEX_PAGE_MAX_BYTES,
                expected_sha256=cursor.digest.value,
                ensure_durable=True,
            )
            items = raw_page.get("items")
            if type(items) is not list:
                _fail("corrupt_decision_index", f"Invalid items in {cursor.page_ref}.")
            for item in items:
                if not isinstance(item, Mapping) or type(item.get("tx_id")) is not str:
                    _fail("corrupt_decision_index", f"Invalid entry in {cursor.page_ref}.")
                rec = self._tasks.lookup_tx_decision(
                    task.task_id,
                    kernel.TxId(item["tx_id"]),
                    snapshot=task,
                    ensure_durable=True,
                )
                if (
                    rec is not None
                    and rec.op_kind == "prepare_task_cleanup"
                    and rec.summary.get("obligation_id") == obligation_id.value
                ):
                    return rec
            prev_raw = raw_page.get("prev_page")
            if prev_raw is None:
                cursor = None
            else:
                if not isinstance(prev_raw, Mapping):
                    _fail("corrupt_decision_index", f"Invalid prev_page in {cursor.page_ref}.")
                cursor = _page_ref_cursor(prev_raw)
        _fail(
            "cleanup_plan_missing",
            f"Missing prepare_task_cleanup decision for task {task.task_id.value!r} "
            f"and obligation {obligation_id.value!r}.",
            ProjectReasonCode.DURABILITY_UNKNOWN,
        )

    def _recover_frozen_cleanup_plan(
        self,
        task: TaskAggregate,
        obligation_id: kernel.OperationId,
        req: CleanupPrepareRequest,
    ) -> dict[str, Any]:
        decision = self._find_prepare_cleanup_decision(task, obligation_id)
        plan_blob_ref = decision.summary.get("plan_blob_ref")
        plan_digest_raw = decision.summary.get("plan_digest")
        if type(plan_blob_ref) is not str or type(plan_digest_raw) is not str:
            _fail(
                "cleanup_plan_missing",
                f"prepare_task_cleanup decision for {task.task_id.value!r} lacks frozen plan_blob_ref/plan_digest.",
                ProjectReasonCode.DURABILITY_UNKNOWN,
            )
        plan_digest = kernel.Digest(plan_digest_raw)
        raw_plan = self._blobs.read_json(plan_blob_ref, expected_digest=plan_digest)
        try:
            plan = storage.require_mapping_exact_keys(
                raw_plan, _CLEANUP_PLAN_KEYS, optional=("acknowledgements",), record_type="task_cleanup_plan"
            )
        except storage.StrictJsonError as exc:
            raise kernel.FailClosedError(
                "cleanup_plan_corrupt",
                str(exc),
                reason=project_reason(ProjectReasonCode.INVARIANT_VIOLATION),
            ) from exc
        if (
            plan["schema_format"] != FORMAT_VERSION
            or plan["kind"] != _CLEANUP_PLAN_KIND
            or plan["task_id"] != req.task_id.value
            or plan["obligation_id"] != obligation_id.value
        ):
            _fail("cleanup_plan_corrupt", f"Frozen cleanup plan header mismatch for {req.task_id.value!r}.")

        _validate_plan_compatibility(plan, req, plan_label=plan_blob_ref)
        raw_acks = plan.get("acknowledgements")
        recovered_acks = (
            {str(m): dict(v) for m, v in raw_acks.items() if isinstance(v, Mapping)}
            if isinstance(raw_acks, Mapping)
            else {}
        )

        return {
            "task_id": str(plan["task_id"]),
            "group_name": plan["group_name"],
            "required_machines": [str(m) for m in plan["required_machines"]],
            "expected_attempt_ids_by_machine": {
                str(m): [str(aid) for aid in aids] for m, aids in plan["expected_attempt_ids_by_machine"].items()
            },
            "exempted_machines": {str(m): dict(info) for m, info in plan["exempted_machines"].items()},
            "acknowledgements": recovered_acks,
            "last_attempt_number": int(plan["last_attempt_number"]),
            "fencing_epoch": int(plan["fencing_epoch"]),
            "submission_op_id": plan["submission_op_id"],
            "previous_ready_owner": plan["previous_ready_owner"],
            "plan_blob_ref": plan_blob_ref,
            "plan_digest": plan_digest.value,
        }

    def _prepared_from_obligation(
        self,
        record: ObligationRecord,
        *,
        created: bool,
        tx_id: kernel.TxId | None,
    ) -> CleanupPrepared:
        payload = record.payload
        task_id = kernel.TaskId(str(payload["task_id"]))
        required = tuple(kernel.MachineName(str(m)) for m in payload.get("required_machines", ()))
        raw_attempts = payload.get("expected_attempt_ids_by_machine", {})
        expected_map = {
            str(m): frozenset(kernel.AttemptId.parse(str(aid)) for aid in aids) for m, aids in raw_attempts.items()
        }
        exempted = {str(m): dict(info) for m, info in payload.get("exempted_machines", {}).items()}
        acks_raw = payload.get("acknowledgements", {})
        acks = {str(m): dict(entry) for m, entry in acks_raw.items()}
        all_acked = all(m.value in acks or m.value in exempted for m in required)
        return CleanupPrepared(
            obligation_id=record.obligation_id,
            task_id=task_id,
            final_task_rev=kernel.Revision(int(payload["final_task_rev"])),
            required_machines=required,
            expected_attempt_ids_by_machine=expected_map,
            exempted_machines=exempted,
            acknowledgements=acks,
            all_required_acknowledged=all_acked,
            created=created,
            tx_id=tx_id,
        )

    def _apply_waivers_to_existing_obligation(
        self,
        existing_obl: ObligationRecord,
        req: CleanupPrepareRequest,
        base_req: CleanupPrepareRequest,
        *,
        actor: kernel.VerifiedActor,
        now_str: str,
        now_dt: datetime,
        explicit_now_utc: bool,
        fence: storage.MutationFence | None,
        reclaimer_clock: kernel.ClockObservation | None,
        clock_skew_allowance_seconds: float | None,
        now_monotonic: float | None,
    ) -> ObligationRecord:
        """Atomically validate and apply operator waivers to an active cleanup obligation."""
        unreg = req.operator_waived_unregistered_machine
        offline = req.operator_waived_offline_machine
        if not unreg and not offline:
            return existing_obl
        machines_to_lock = tuple(sorted({kernel.MachineName(m) for m in (*unreg, *offline)}))
        # Stage 1 lock stack: SCHEMA(10, SH) -> MACHINE(67, EX)* -> [PROJECT_CONFIG(69, SH)].
        # Holding MACHINE(67, EX) continuously prevents registration, lease renewal, or claim commit
        # (67 SH) on target machines, while allowing the potentially slow whole-project ownership scan
        # to complete BEFORE acquiring global OBLIGATIONS(70, EX) for the brief atomic commit.
        stage1_specs: list[LockSpec] = [
            LockSpec(self._locks.schema_key(), mode="shared", create=False),
            *(LockSpec(self._locks.machine_key(m), mode="exclusive", create=True) for m in machines_to_lock),
        ]
        if offline:
            stage1_specs.append(LockSpec(self._locks.project_config_key(), mode="shared", create=True))

        with storage.fenced_mutations(fence), ExitStack() as stack:
            acqs = stack.enter_context(self._locks.acquire_specs(stage1_specs))
            failed = next((item for item in acqs if not item.acquired), None)
            if failed is not None:
                _fail(
                    "lock_unavailable",
                    f"Failed acquiring {failed.key.canonical_path}: {failed.reason}",
                    ProjectReasonCode.LOCK_CONTENDED,
                )
            record = self._obligations.read_obligation_item(existing_obl.obligation_id, ensure_durable=True)
            if record is None:
                _conflict(
                    "cleanup_obligation_missing",
                    f"Cleanup obligation {existing_obl.obligation_id.value!r} no longer exists.",
                )
            if record.obligation_kind != "task_cleanup" or record.target_id != req.task_id.value:
                _conflict(
                    "obligation_id_conflict",
                    f"Obligation {existing_obl.obligation_id.value!r} already exists for another kind/target.",
                )
            if record.state in TERMINAL_OBLIGATION_STATES:
                _conflict(
                    "cleanup_obligation_terminal",
                    f"Cleanup obligation {existing_obl.obligation_id.value!r} is already {record.state}.",
                )
            plan_label = str(record.payload.get("plan_blob_ref", record.obligation_id.value))
            _validate_plan_compatibility(record.payload, base_req, plan_label=plan_label)
            part = partition_cleanup_waivers_against_payload(
                record.payload,
                unreg,
                offline,
                plan_label=plan_label,
            )
            # Validate both newly applied waivers AND unrelated machines (so live/local machines
            # cannot be silently accepted), while skipping already-satisfied idempotent replays.
            val_unreg = {**part.new_unregistered, **part.unrelated_unregistered}
            val_offline = {**part.new_offline, **part.unrelated_offline}
            if not val_unreg and not val_offline:
                return record
            lease_policy = self._registrations._read_lease_policy() if val_offline else None
            val_machines = tuple(sorted({kernel.MachineName(m) for m in (*val_unreg, *val_offline)}))
            _, validated_waiver_acks, _ = self._classify_machines(
                val_machines,
                val_unreg,
                offline_waivers=val_offline,
                actor=actor,
                acknowledged_at=now_str,
                ensure_durable=True,
                now_utc=now_dt if explicit_now_utc else None,
                reclaimer_clock=reclaimer_clock,
                clock_skew_allowance_seconds=clock_skew_allowance_seconds,
                now_monotonic=now_monotonic,
                lease_policy=lease_policy,
            )
            if not part.new_unregistered and not part.new_offline:
                return record
            if record.phase != "awaiting_acks":
                return record

            # Stage 2: Acquire OBLIGATIONS(70, EX) while STILL holding 10(SH) -> 67(EX)* -> [69(SH)],
            # durably re-read obligation, re-check live clock, check projected tombstone budget, and commit.
            obl_acqs = stack.enter_context(
                self._locks.acquire_specs((LockSpec(self._locks.obligations_key(), mode="exclusive", create=True),))
            )
            failed_obl = next((item for item in obl_acqs if not item.acquired), None)
            if failed_obl is not None:
                _fail(
                    "lock_unavailable",
                    f"Failed acquiring {failed_obl.key.canonical_path}: {failed_obl.reason}",
                    ProjectReasonCode.LOCK_CONTENDED,
                )
            record = self._obligations.read_obligation_item(existing_obl.obligation_id, ensure_durable=True)
            if record is None:
                _conflict(
                    "cleanup_obligation_missing",
                    f"Cleanup obligation {existing_obl.obligation_id.value!r} no longer exists.",
                )
            if record.obligation_kind != "task_cleanup" or record.target_id != req.task_id.value:
                _conflict(
                    "obligation_id_conflict",
                    f"Obligation {existing_obl.obligation_id.value!r} already exists for another kind/target.",
                )
            if record.state in TERMINAL_OBLIGATION_STATES:
                _conflict(
                    "cleanup_obligation_terminal",
                    f"Cleanup obligation {existing_obl.obligation_id.value!r} is already {record.state}.",
                )
            plan_label = str(record.payload.get("plan_blob_ref", record.obligation_id.value))
            _validate_plan_compatibility(record.payload, base_req, plan_label=plan_label)
            part2 = partition_cleanup_waivers_against_payload(
                record.payload,
                unreg,
                offline,
                plan_label=plan_label,
            )
            if not part2.new_unregistered and not part2.new_offline:
                return record
            if record.phase != "awaiting_acks":
                return record
            if part2.new_offline and not explicit_now_utc and now_monotonic is None:
                commit_now_dt = datetime.now(timezone.utc)
                commit_mono = time.monotonic()
                for m_str in sorted(part2.new_offline):
                    reg = self._registrations.read_machine_registration(kernel.MachineName(m_str), ensure_durable=True)
                    if reg is not None and reg.status == "eligible":
                        if not _is_registration_lease_expired(
                            self._registrations,
                            reg,
                            now_dt=commit_now_dt,
                            explicit_now_utc=False,
                            reclaimer_clock=reclaimer_clock,
                            clock_skew_allowance_seconds=clock_skew_allowance_seconds,
                            now_monotonic=commit_mono,
                            lease_policy=lease_policy,
                        ):
                            _conflict(
                                "cannot_waive_eligible_machine",
                                f"Cannot waive live eligible machine {m_str!r}; lease {reg.lease_expires_at!r} has not expired beyond clock allowance.",
                            )

            payload = record.payload
            required_list = [str(m) for m in payload.get("required_machines", ())]
            exempted_map = payload.get("exempted_machines", {})
            acks = {str(m): dict(entry) for m, entry in payload.get("acknowledgements", {}).items()}
            added = False
            for m_name in (*part2.new_unregistered, *part2.new_offline):
                entry = validated_waiver_acks.get(m_name)
                if entry is not None and m_name in required_list and m_name not in acks and m_name not in exempted_map:
                    acks[m_name] = dict(entry)
                    added = True
            if not added:
                return record

            check_cleanup_ack_size(record, acks, now_str, reserve_pending=True)

            unacked_after = [m for m in required_list if m not in acks and m not in exempted_map]
            all_acked_after = not unacked_after
            local_needs_ack = actor.machine_name.value in unacked_after
            next_phase = "ready_to_finalize" if all_acked_after else "awaiting_acks"
            next_state: ObligationState = "PENDING" if (all_acked_after or local_needs_ack) else "WAITING"
            next_wait_scope = None if (all_acked_after or local_needs_ack) else kernel.WaitScope.PEER_LOCAL
            next_cursor = cleanup_cursor()
            outcome = self._obligations.commit_obligation_step(
                CommitObligationStepRequest(
                    expected_key=record.key,
                    tx_id=_new_tx_id("obl-waive"),
                    next_state=next_state,
                    next_phase=next_phase,
                    next_cursor=next_cursor,
                    next_due_at=now_dt,
                    retry_count=0 if all_acked_after else record.retry_count,
                    idle_blocking=all_acked_after or local_needs_ack,
                    wait_scope=next_wait_scope,
                    payload_updates={"acknowledgements": acks},
                    updated_at=now_dt,
                ),
                actor=actor,
                mutation_fence=fence,
            )
            if outcome.status == "committed" and outcome.record is not None:
                return outcome.record
            if outcome.status == "already_terminal":
                _conflict(
                    "cleanup_obligation_terminal",
                    f"Cleanup obligation {existing_obl.obligation_id.value!r} reached terminal state concurrently.",
                )
            if outcome.status == "not_found":
                _conflict(
                    "cleanup_obligation_missing",
                    f"Cleanup obligation {existing_obl.obligation_id.value!r} disappeared concurrently.",
                )
            _conflict(
                "cleanup_waiver_conflict",
                f"Failed committing cleanup waivers to obligation {existing_obl.obligation_id.value!r}: "
                f"{outcome.status}.",
            )

    def prepare_task_cleanup(
        self,
        req: CleanupPrepareRequest,
        *,
        actor: kernel.VerifiedActor,
        updated_at: datetime | str | None = None,
        fence: storage.MutationFence | None = None,
        verify_reverse_coverage: Callable[[kernel.TaskId], None] | None = None,
        reclaimer_clock: kernel.ClockObservation | None = None,
        clock_skew_allowance_seconds: float | None = None,
        now_monotonic: float | None = None,
    ) -> CleanupPrepared:
        """Validate cleanability, freeze participating machines, set ``cleanup_pending``, and enqueue obligation."""
        _require_type("req", req, CleanupPrepareRequest)
        checked_actor = _require_actor(actor)
        checked_actor.require(_PREPARE_CAPABILITIES, operation="prepare_task_cleanup")
        _require_type("fence", fence, storage.MutationFence, optional=True)
        self._locks.assert_stack_empty()

        resolved_obl_id = (
            req.obligation_id
            if req.obligation_id is not None
            else kernel.OperationId(_derive_bounded_id("cleanup", req.task_id.value))
        )
        tx_id = req.tx_id if req.tx_id is not None else _new_tx_id("prep-clean")
        explicit_now_utc = updated_at is not None
        now_str = _normalize_utc(updated_at)
        now_dt = kernel.parse_utc_strict(now_str)
        due_str = now_str if req.due_at is None else str(req.due_at)
        has_waivers = bool(req.operator_waived_unregistered_machine or req.operator_waived_offline_machine)
        base_req = (
            CleanupPrepareRequest(
                task_id=req.task_id,
                obligation_id=req.obligation_id,
                tx_id=req.tx_id,
                participating_machines=req.participating_machines,
                expected_attempt_ids_by_machine=req.expected_attempt_ids_by_machine,
                due_at=req.due_at,
                older_than_cutoff_utc=req.older_than_cutoff_utc,
            )
            if has_waivers
            else req
        )

        existing_obl = self._obligations.read_obligation_item(resolved_obl_id, ensure_durable=False)
        if existing_obl is not None:
            if existing_obl.obligation_kind != "task_cleanup" or existing_obl.target_id != req.task_id.value:
                _conflict(
                    "obligation_id_conflict",
                    f"Obligation {resolved_obl_id.value!r} already exists for another kind/target.",
                )
            if existing_obl.state in TERMINAL_OBLIGATION_STATES:
                _conflict(
                    "cleanup_obligation_terminal",
                    f"Cleanup obligation {resolved_obl_id.value!r} is already {existing_obl.state}.",
                )
            if has_waivers:
                updated_obl = self._apply_waivers_to_existing_obligation(
                    existing_obl,
                    req,
                    base_req,
                    actor=checked_actor,
                    now_str=now_str,
                    now_dt=now_dt,
                    explicit_now_utc=explicit_now_utc,
                    fence=fence,
                    reclaimer_clock=reclaimer_clock,
                    clock_skew_allowance_seconds=clock_skew_allowance_seconds,
                    now_monotonic=now_monotonic,
                )
                self._locks.assert_stack_empty()
                return self._prepared_from_obligation(updated_obl, created=False, tx_id=None)
            _validate_plan_compatibility(
                existing_obl.payload,
                req,
                plan_label=str(existing_obl.payload.get("plan_blob_ref", resolved_obl_id.value)),
            )
            return self._prepared_from_obligation(existing_obl, created=False, tx_id=None)

        obl_payload: dict[str, Any] | None = None
        final_task_rev: kernel.Revision | None = None
        committed_task: TaskAggregate | None = None
        marked_task = False
        recovered_pending = False
        waived_machine_set = {kernel.MachineName(m) for m in req.operator_waived_unregistered_machine} | {
            kernel.MachineName(m) for m in req.operator_waived_offline_machine
        }

        for _attempt in range(_MAX_PLAN_RETRIES):
            if self._tasks.has_tombstone(req.task_id):
                _conflict(
                    "task_cleaned",
                    f"Task {req.task_id.value!r} has already been cleaned.",
                    ProjectReasonCode.TASK_CLEANED,
                )
            pre_task = self._tasks.read_task(req.task_id, ensure_durable=False)
            if pre_task is None:
                _fail("task_not_found", f"Task {req.task_id.value!r} not found.", ProjectReasonCode.TASK_NOT_FOUND)
            if pre_task.control.cleanup_pending:
                if pre_task.control.cleanup_op_id not in (None, resolved_obl_id):
                    _conflict(
                        "task_cleanup_already_prepared",
                        f"Task {req.task_id.value!r} is pending cleanup under {pre_task.control.cleanup_op_id!r}.",
                    )
                pre_machines: tuple[kernel.MachineName, ...] = ()
                machines_to_lock: tuple[kernel.MachineName, ...] = ()
            else:
                pre_machines, _ = self._collect_participation(pre_task, req, actor=checked_actor)
                machines_to_lock = tuple(sorted(set(pre_machines) | waived_machine_set))
            pre_owner = _task_ready_owner(pre_task)
            obs_scope = observation_shard_scope_key(req.task_id)
            core_lock_specs: list[LockSpec] = [
                LockSpec(self._locks.schema_key(), mode="shared", create=False),
                LockSpec(self._locks.dependency_graph_key(), mode="exclusive"),
            ]
            if pre_task.group_name is not None:
                core_lock_specs.append(LockSpec(self._locks.group_key(pre_task.group_name), mode="exclusive"))
            core_lock_specs.append(LockSpec(self._locks.task_key(req.task_id), mode="exclusive"))
            # Waived machines take MACHINE(67, EX) to serialize against concurrent register/renew/claim_commit;
            # non-waived machines take MACHINE(67, SH).
            for machine in machines_to_lock:
                mode: Literal["shared", "exclusive"] = "exclusive" if machine in waived_machine_set else "shared"
                core_lock_specs.append(LockSpec(self._locks.machine_key(machine), mode=mode, create=True))
            if req.operator_waived_offline_machine and not pre_task.control.cleanup_pending:
                core_lock_specs.append(LockSpec(self._locks.project_config_key(), mode="shared", create=True))
            scope_lock_specs: list[LockSpec] = [LockSpec(self._locks.scope_key(pre_owner), mode="exclusive")]
            if obs_scope != pre_owner:
                scope_lock_specs.append(LockSpec(self._locks.scope_key(obs_scope), mode="exclusive"))
            lock_specs = (
                core_lock_specs if verify_reverse_coverage is not None else [*core_lock_specs, *scope_lock_specs]
            )

            replan = False
            with storage.fenced_mutations(fence), ExitStack() as stack:
                acqs = stack.enter_context(self._locks.acquire_specs(lock_specs))
                failed = next((item for item in acqs if not item.acquired), None)
                if failed is not None:
                    _fail(
                        "lock_unavailable",
                        f"Failed acquiring {failed.key.canonical_path}: {failed.reason}",
                        ProjectReasonCode.LOCK_CONTENDED,
                    )
                if self._tasks.has_tombstone(req.task_id):
                    _conflict(
                        "task_cleaned",
                        f"Task {req.task_id.value!r} has already been cleaned.",
                        ProjectReasonCode.TASK_CLEANED,
                    )
                task = self._tasks.read_task(req.task_id, ensure_durable=True)
                if task is None:
                    _fail("task_not_found", f"Task {req.task_id.value!r} not found.", ProjectReasonCode.TASK_NOT_FOUND)
                if task.rev is None or task.cell_incarnation is None:
                    _fail("corrupt_task_record", f"Task {req.task_id.value!r} missing rev/cell_incarnation.")
                if task.group_name != pre_task.group_name or _task_ready_owner(task) != pre_owner:
                    replan = True
                elif task.control.cleanup_pending:
                    if task.control.cleanup_op_id not in (None, resolved_obl_id):
                        _conflict(
                            "task_cleanup_already_prepared",
                            f"Task {req.task_id.value!r} is pending cleanup under {task.control.cleanup_op_id!r}.",
                        )
                    recovered = self._recover_frozen_cleanup_plan(task, resolved_obl_id, base_req)
                    final_task_rev = task.rev
                    obl_payload = {
                        **recovered,
                        "final_task_rev": final_task_rev.value,
                    }
                    recovered_pending = True
                else:
                    if pre_task.control.cleanup_pending:
                        replan = True
                    else:
                        self._validate_task_cleanable_fields(task)
                        if verify_reverse_coverage is not None:
                            verify_reverse_coverage(task.task_id)
                            scope_acqs = stack.enter_context(self._locks.acquire_specs(scope_lock_specs))
                            failed_scope = next((item for item in scope_acqs if not item.acquired), None)
                            if failed_scope is not None:
                                _fail(
                                    "lock_unavailable",
                                    f"Failed acquiring {failed_scope.key.canonical_path}: {failed_scope.reason}",
                                    ProjectReasonCode.LOCK_CONTENDED,
                                )
                        self._validate_task_cleanable_locked(task)
                        if req.older_than_cutoff_utc is not None:
                            cutoff_dt = kernel.parse_utc_strict(req.older_than_cutoff_utc)
                            terminal_ts = task.phase_changed_at
                            if terminal_ts is None or kernel.parse_utc_strict(terminal_ts) > cutoff_dt:
                                _conflict(
                                    "not_older_than_cutoff",
                                    f"Task {req.task_id.value!r} terminal timestamp {terminal_ts!r} "
                                    f"is newer than cutoff {req.older_than_cutoff_utc!r}.",
                                )
                        locked_machines, expected_by_machine = self._collect_participation(
                            task, req, actor=checked_actor
                        )
                        if not set(locked_machines).issubset(set(machines_to_lock)):
                            replan = True
                        else:
                            # Authoritative revalidation under held MACHINE(67) + PROJECT_CONFIG(69, SH) locks.
                            lease_policy = (
                                self._registrations._read_lease_policy()
                                if req.operator_waived_offline_machine
                                else None
                            )
                            locked_required, locked_acks, locked_exempted = self._classify_machines(
                                locked_machines,
                                req.operator_waived_unregistered_machine,
                                offline_waivers=req.operator_waived_offline_machine,
                                actor=checked_actor,
                                acknowledged_at=now_str,
                                ensure_durable=True,
                                now_utc=now_dt if explicit_now_utc else None,
                                reclaimer_clock=reclaimer_clock,
                                clock_skew_allowance_seconds=clock_skew_allowance_seconds,
                                now_monotonic=now_monotonic,
                                lease_policy=lease_policy,
                            )
                            target_rev = task.rev.value + 1
                            expected_frozen = {m: frozenset(aids) for m, aids in sorted(expected_by_machine.items())}
                            _check_tombstone_size_budget(
                                task_id=req.task_id,
                                obligation_id=resolved_obl_id,
                                cleaned_at=now_str,
                                final_task_rev=kernel.Revision(target_rev),
                                required_machines=locked_required,
                                last_attempt_number=task.next_attempt_number - 1,
                                fencing_epoch=task.fencing_epoch,
                                group_name=task.group_name,
                                submission_op_id=task.submission_op_id,
                                acknowledgements=locked_acks,
                                expected_attempt_ids_by_machine=expected_frozen,
                                exempted_machines=locked_exempted,
                            )
                            plan_body: dict[str, Any] = {
                                "schema_format": FORMAT_VERSION,
                                "kind": _CLEANUP_PLAN_KIND,
                                "task_id": req.task_id.value,
                                "obligation_id": resolved_obl_id.value,
                                "group_name": None if task.group_name is None else task.group_name.value,
                                "required_machines": [m.value for m in locked_required],
                                "expected_attempt_ids_by_machine": {
                                    m: sorted(aid.value for aid in aids) for m, aids in sorted(expected_frozen.items())
                                },
                                "exempted_machines": locked_exempted,
                                "acknowledgements": locked_acks,
                                "last_attempt_number": task.next_attempt_number - 1,
                                "fencing_epoch": task.fencing_epoch,
                                "submission_op_id": (
                                    None if task.submission_op_id is None else task.submission_op_id.value
                                ),
                                "previous_ready_owner": pre_owner.value,
                            }
                            plan_blob = self._blobs.put_json(plan_body, mutation_fence=fence)
                            plan_blob_ref = format_blob_ref(plan_blob.sha256)
                            plan_digest = kernel.Digest(plan_blob.sha256)
                            nonce = secrets.token_hex(16)
                            input_digest = kernel.Digest(
                                storage.canonical_json_digest(
                                    {
                                        "task_id": req.task_id.value,
                                        "obligation_id": resolved_obl_id.value,
                                        "plan_blob_ref": plan_blob_ref,
                                        "plan_digest": plan_digest.value,
                                    }
                                )
                            )
                            decision = TxDecisionRecord(
                                tx_id=tx_id,
                                subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
                                op_kind="prepare_task_cleanup",
                                outcome="committed",
                                commit_nonce=nonce,
                                input_digest=input_digest,
                                rev=target_rev,
                                summary={
                                    "obligation_id": resolved_obl_id.value,
                                    "plan_blob_ref": plan_blob_ref,
                                    "plan_digest": plan_digest.value,
                                    "required_count": len(locked_required),
                                    "exempted_count": len(locked_exempted),
                                },
                            )
                            updated_control = replace(
                                task.control,
                                cleanup_pending=True,
                                cleanup_op_id=resolved_obl_id,
                            )
                            bounded_task, pre_commit = self._tasks.prepare_overflows(
                                task,
                                tx_id=tx_id,
                                add_decisions=(decision,),
                                updated_at=now_str,
                                control=updated_control,
                                actor=TaskActor.from_verified(checked_actor),
                            )
                            for scope_key in dict.fromkeys((pre_owner, obs_scope)):
                                self._scope_fences.mark_pending_pre_write(
                                    ScopeTouch(
                                        scope_key=scope_key,
                                        entity_kind="task",
                                        subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
                                        subject_id=req.task_id.value,
                                        min_source_rev=target_rev,
                                        op_kind="prepare_task_cleanup",
                                    ),
                                    tx_id=tx_id,
                                    updated_at=now_str,
                                    actor=checked_actor,
                                    bump_on_existing=True,
                                )
                            pre_commit()
                            cas_outcome = self._tasks.cell(req.task_id).cas_publish(
                                task.rev.value,
                                bounded_task.to_payload(),
                                tx_id=tx_id.value,
                                commit_nonce=nonce,
                                causal_chain_verifier=self._tasks.build_causal_chain_verifier(req.task_id),
                                expected_incarnation=task.cell_incarnation.value,
                            )
                            if isinstance(cas_outcome, storage.Lost):
                                replan = True
                            elif isinstance(cas_outcome, storage.Unknown):
                                _fail(
                                    "cleanup_prepare_indeterminate",
                                    cas_outcome.reason,
                                    ProjectReasonCode.TX_INDETERMINATE,
                                )
                            else:
                                final_task_rev = kernel.Revision(cas_outcome.proof.rev)
                                obl_payload = {
                                    "task_id": plan_body["task_id"],
                                    "group_name": plan_body["group_name"],
                                    "final_task_rev": final_task_rev.value,
                                    "required_machines": plan_body["required_machines"],
                                    "expected_attempt_ids_by_machine": plan_body["expected_attempt_ids_by_machine"],
                                    "exempted_machines": plan_body["exempted_machines"],
                                    "acknowledgements": locked_acks,
                                    "last_attempt_number": plan_body["last_attempt_number"],
                                    "fencing_epoch": plan_body["fencing_epoch"],
                                    "submission_op_id": plan_body["submission_op_id"],
                                    "previous_ready_owner": plan_body["previous_ready_owner"],
                                    "plan_blob_ref": plan_blob_ref,
                                    "plan_digest": plan_digest.value,
                                }
                                committed_task = bounded_task
                                marked_task = True
            self._locks.assert_stack_empty()
            if not replan:
                break
        else:
            _conflict("cleanup_prepare_conflict", f"Exceeded retries preparing cleanup for {req.task_id.value!r}.")

        if marked_task and committed_task is not None and final_task_rev is not None:
            committed_owner = _task_ready_owner(committed_task)
            self._tx.dispatch_committed_events(
                (
                    TaskUpsertedEvent(
                        task_id=req.task_id,
                        task_rev=final_task_rev,
                        tx_id=tx_id,
                        previous_ready_owner=committed_owner,
                        current_ready_owner=committed_owner,
                        entered_terminal=False,
                        snapshot=committed_task,
                    ),
                ),
                tx_id=tx_id,
                updated_at=now_str,
            )

        assert obl_payload is not None and final_task_rev is not None
        acks_init = obl_payload.get("acknowledgements", {})
        exempt_init = obl_payload.get("exempted_machines", {})
        unacked_init = [m for m in obl_payload["required_machines"] if m not in acks_init and m not in exempt_init]
        all_ready = not unacked_init
        local_needs_ack = checked_actor.machine_name.value in unacked_init
        initial_phase = "ready_to_finalize" if all_ready else "awaiting_acks"
        initial_state = "PENDING" if (all_ready or local_needs_ack) else "WAITING"
        initial_wait_scope = None if (all_ready or local_needs_ack) else kernel.WaitScope.PEER_LOCAL
        enqueue_outcome = self._obligations.enqueue_obligation(
            obligation_id=resolved_obl_id,
            obligation_kind="task_cleanup",
            target_id=req.task_id.value,
            tx_id=_new_tx_id("obl-clean"),
            actor=checked_actor,
            phase=initial_phase,
            cursor=cleanup_cursor(),
            payload=obl_payload,
            state=initial_state,
            due_at=due_str,
            draining_eligible=True,
            idle_blocking=all_ready or local_needs_ack,
            wait_scope=initial_wait_scope,
            dedup_active_target=True,
            created_at=now_str,
            mutation_fence=fence,
        )
        if enqueue_outcome.status != "committed" or enqueue_outcome.record is None:
            if (
                req.obligation_id is None
                and enqueue_outcome.status == "conflict"
                and enqueue_outcome.record is not None
                and enqueue_outcome.record.obligation_kind == "task_cleanup"
                and enqueue_outcome.record.target_id == req.task_id.value
                and enqueue_outcome.record.state not in TERMINAL_OBLIGATION_STATES
            ):
                if has_waivers:
                    updated_obl = self._apply_waivers_to_existing_obligation(
                        enqueue_outcome.record,
                        req,
                        base_req,
                        actor=checked_actor,
                        now_str=now_str,
                        now_dt=now_dt,
                        explicit_now_utc=explicit_now_utc,
                        fence=fence,
                        reclaimer_clock=reclaimer_clock,
                        clock_skew_allowance_seconds=clock_skew_allowance_seconds,
                        now_monotonic=now_monotonic,
                    )
                    self._locks.assert_stack_empty()
                    return self._prepared_from_obligation(updated_obl, created=False, tx_id=None)
                _validate_plan_compatibility(
                    enqueue_outcome.record.payload,
                    req,
                    plan_label=str(
                        enqueue_outcome.record.payload.get("plan_blob_ref", enqueue_outcome.record.obligation_id.value)
                    ),
                )
                return self._prepared_from_obligation(enqueue_outcome.record, created=False, tx_id=None)
            _conflict(
                "cleanup_enqueue_failed",
                f"Failed to enqueue task_cleanup obligation {resolved_obl_id.value!r}: {enqueue_outcome.status}",
                ProjectReasonCode.OBLIGATION_CONFLICT,
            )
        final_record = enqueue_outcome.record
        if recovered_pending and has_waivers:
            final_record = self._apply_waivers_to_existing_obligation(
                final_record,
                req,
                base_req,
                actor=checked_actor,
                now_str=now_str,
                now_dt=now_dt,
                explicit_now_utc=explicit_now_utc,
                fence=fence,
                reclaimer_clock=reclaimer_clock,
                clock_skew_allowance_seconds=clock_skew_allowance_seconds,
                now_monotonic=now_monotonic,
            )
            self._locks.assert_stack_empty()
        return self._prepared_from_obligation(
            final_record,
            created=marked_task,
            tx_id=tx_id if marked_task else None,
        )

    def record_cleanup_ack(
        self,
        req: CleanupAckRequest,
        *,
        actor: kernel.VerifiedActor,
        fence: storage.MutationFence | None = None,
    ) -> CleanupAckOutcome:
        """Record a strongly evidenced per-machine cleanup acknowledgement idempotently."""
        _require_type("req", req, CleanupAckRequest)
        checked_actor = _require_any_capability(
            actor,
            _ACK_ANY_CAPABILITIES,
            fallback_required=kernel.PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP,
            operation="record_cleanup_ack",
        )
        _require_type("fence", fence, storage.MutationFence, optional=True)
        self._locks.assert_stack_empty()

        # Defense-in-depth in case a caller bypassed dataclass __post_init__.
        if (
            type(req.proof_kind) is not str
            or req.proof_kind not in _VALID_PROOF_KINDS
            or type(req.receipt_id) is not str
            or not req.receipt_id.strip()
            or len(req.receipt_id.encode("utf-8")) > _MAX_RECEIPT_ID_BYTES
            or type(req.receipt_digest) is not kernel.Digest
            or type(req.verified_attempt_ids) is not frozenset
            or any(type(aid) is not kernel.AttemptId for aid in req.verified_attempt_ids)
        ):
            return CleanupAckOutcome(
                status="rejected",
                obligation_id=req.obligation_id,
                machine_name=req.machine_name,
                all_required_acknowledged=False,
                reason=project_reason(ProjectReasonCode.VALIDATION_FAILED),
            )

        # Bind acknowledgement machine identity strictly to actor.machine_name.
        if checked_actor.machine_name != req.machine_name:
            all_acked_cur = False
            cur_obl = self._obligations.read_obligation_item(req.obligation_id, ensure_durable=False)
            if cur_obl is not None and cur_obl.obligation_kind == "task_cleanup":
                cur_req = [str(m) for m in cur_obl.payload.get("required_machines", ())]
                cur_ex = cur_obl.payload.get("exempted_machines", {})
                cur_acks = cur_obl.payload.get("acknowledgements", {})
                all_acked_cur = all(m in cur_acks or m in cur_ex for m in cur_req)
            return CleanupAckOutcome(
                status="rejected",
                obligation_id=req.obligation_id,
                machine_name=req.machine_name,
                all_required_acknowledged=all_acked_cur,
                reason=project_reason(ProjectReasonCode.INVARIANT_VIOLATION),
            )

        incoming_entry: dict[str, Any] = {
            "proof_kind": req.proof_kind,
            "receipt_id": req.receipt_id,
            "receipt_digest": req.receipt_digest.value,
            "verified_attempt_ids": sorted(aid.value for aid in req.verified_attempt_ids),
            "acknowledged_at": req.acknowledged_at,
        }
        incoming_sig = _ack_proof_signature(incoming_entry)

        for _attempt in range(_MAX_ACK_RETRIES):
            record = self._obligations.read_obligation_item(req.obligation_id, ensure_durable=True)
            if record is None:
                tombstone = self._tasks.read_tombstone(req.task_id, ensure_durable=True)
                if tombstone is not None and tombstone.cleanup_obligation_id == req.obligation_id:
                    tomb_existing = tombstone.acknowledgements.get(req.machine_name.value)
                    if isinstance(tomb_existing, Mapping) and (
                        is_valid_waiver_acknowledgement(tomb_existing)
                        or _matches_ack_proof_signature(tomb_existing, incoming_sig)
                    ):
                        return CleanupAckOutcome(
                            status="already_recorded",
                            obligation_id=req.obligation_id,
                            machine_name=req.machine_name,
                            all_required_acknowledged=True,
                        )
                return CleanupAckOutcome(
                    status="rejected",
                    obligation_id=req.obligation_id,
                    machine_name=req.machine_name,
                    all_required_acknowledged=False,
                    reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
                )
            if record.obligation_kind != "task_cleanup" or record.target_id != req.task_id.value:
                return CleanupAckOutcome(
                    status="rejected",
                    obligation_id=req.obligation_id,
                    machine_name=req.machine_name,
                    all_required_acknowledged=False,
                    reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
                )

            payload = record.payload
            required_list = [str(m) for m in payload.get("required_machines", ())]
            exempted_map = payload.get("exempted_machines", {})
            acks_raw = payload.get("acknowledgements", {})
            acks = {str(m): dict(entry) for m, entry in acks_raw.items()}
            all_acked_before = all(m in acks or m in exempted_map for m in required_list)

            if req.machine_name.value not in required_list:
                return CleanupAckOutcome(
                    status="rejected",
                    obligation_id=req.obligation_id,
                    machine_name=req.machine_name,
                    all_required_acknowledged=all_acked_before,
                    reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
                )

            expected_raw = payload.get("expected_attempt_ids_by_machine", {}).get(req.machine_name.value, ())
            expected_ids = frozenset(kernel.AttemptId.parse(str(aid)) for aid in expected_raw)
            if not (req.verified_attempt_ids >= expected_ids):
                return CleanupAckOutcome(
                    status="rejected",
                    obligation_id=req.obligation_id,
                    machine_name=req.machine_name,
                    all_required_acknowledged=all_acked_before,
                    reason=project_reason(ProjectReasonCode.VALIDATION_FAILED),
                )

            existing = acks.get(req.machine_name.value)
            if existing is not None:
                if record.state == "COMPLETED" or record.state not in TERMINAL_OBLIGATION_STATES:
                    if is_valid_waiver_acknowledgement(existing) or _matches_ack_proof_signature(
                        existing, incoming_sig
                    ):
                        return CleanupAckOutcome(
                            status="already_recorded",
                            obligation_id=req.obligation_id,
                            machine_name=req.machine_name,
                            all_required_acknowledged=all_acked_before,
                        )
                return CleanupAckOutcome(
                    status="rejected",
                    obligation_id=req.obligation_id,
                    machine_name=req.machine_name,
                    all_required_acknowledged=all_acked_before,
                    reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
                )

            if record.state in TERMINAL_OBLIGATION_STATES:
                return CleanupAckOutcome(
                    status="rejected",
                    obligation_id=req.obligation_id,
                    machine_name=req.machine_name,
                    all_required_acknowledged=False,
                    reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
                )

            acks[req.machine_name.value] = incoming_entry
            try:
                check_cleanup_ack_size(record, acks, req.acknowledged_at)
            except kernel.ConflictError:
                return CleanupAckOutcome(
                    status="rejected",
                    obligation_id=req.obligation_id,
                    machine_name=req.machine_name,
                    all_required_acknowledged=all_acked_before,
                    reason=project_reason(ProjectReasonCode.VALIDATION_FAILED),
                )
            all_acked_after = all(m in acks or m in exempted_map for m in required_list)
            next_phase = "ready_to_finalize" if all_acked_after else "awaiting_acks"
            commit_req = CommitObligationStepRequest(
                expected_key=record.key,
                tx_id=_new_tx_id("ack-clean"),
                next_state="PENDING" if all_acked_after else "WAITING",
                next_phase=next_phase,
                next_cursor=cleanup_cursor(),
                next_due_at=req.acknowledged_at,
                idle_blocking=all_acked_after,
                wait_scope=None if all_acked_after else kernel.WaitScope.PEER_LOCAL,
                payload_updates={"acknowledgements": acks},
                updated_at=req.acknowledged_at,
            )
            step_outcome = self._obligations.commit_obligation_step(
                commit_req,
                actor=checked_actor,
                mutation_fence=fence,
            )
            if step_outcome.status == "committed":
                return CleanupAckOutcome(
                    status="recorded",
                    obligation_id=req.obligation_id,
                    machine_name=req.machine_name,
                    all_required_acknowledged=all_acked_after,
                )
            if step_outcome.status != "conflict":
                return CleanupAckOutcome(
                    status="rejected",
                    obligation_id=req.obligation_id,
                    machine_name=req.machine_name,
                    all_required_acknowledged=all_acked_before,
                    reason=step_outcome.reason or project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
                )

        return CleanupAckOutcome(
            status="rejected",
            obligation_id=req.obligation_id,
            machine_name=req.machine_name,
            all_required_acknowledged=False,
            reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
        )

    def _ensure_tombstone_first(
        self,
        req: FinalizeTaskCleanupStepRequest,
        *,
        obligation: ObligationRecord,
        actor: kernel.VerifiedActor,
        cleaned_at_str: str,
        fence: storage.MutationFence | None,
        verify_reverse_coverage: Callable[[kernel.TaskId], kernel.ReasonRef | None] | None,
    ) -> TaskTombstone | ObligationBusinessStepResult:
        payload = obligation.payload
        required = tuple(kernel.MachineName(str(m)) for m in payload.get("required_machines", ()))
        acks = {str(m): dict(entry) for m, entry in payload.get("acknowledgements", {}).items()}
        # Acquire SCHEMA(10, SH) -> DEPENDENCY_GRAPH(30, EX) -> TASK(50, EX) in strict ascending rank
        # order so no new dependent can commit between zero-dependent proof and tombstone creation.
        lock_specs = (
            LockSpec(self._locks.schema_key(), mode="shared", create=False),
            LockSpec(self._locks.dependency_graph_key(), mode="exclusive"),
            LockSpec(self._locks.task_key(req.task_id), mode="exclusive"),
        )
        with storage.fenced_mutations(fence), self._locks.acquire_specs(lock_specs) as acqs:
            failed = next((item for item in acqs if not item.acquired), None)
            if failed is not None:
                _fail(
                    "lock_unavailable",
                    f"Failed acquiring {failed.key.canonical_path}: {failed.reason}",
                    ProjectReasonCode.LOCK_CONTENDED,
                )
            existing = self._tasks.read_tombstone(req.task_id, ensure_durable=True)
            if existing is not None:
                if existing.cleanup_obligation_id != req.obligation_id:
                    _conflict(
                        "tombstone_obligation_mismatch",
                        f"Existing tombstone for {req.task_id.value!r} belongs to "
                        f"{existing.cleanup_obligation_id.value!r}.",
                    )
                return existing
            if verify_reverse_coverage is not None:
                reason = verify_reverse_coverage(req.task_id)
                if reason is not None:
                    return ObligationBusinessStepResult(
                        status="waiting",
                        next_phase="ready_to_finalize",
                        next_cursor=cleanup_cursor(),
                        wait_scope=kernel.WaitScope.SHARED,
                        reason=reason,
                    )
            if self._deps.has_live_dependents(req.task_id, ensure_durable=True):
                _conflict(
                    "task_has_dependents",
                    f"Cannot finalize cleanup of task {req.task_id.value!r}: live dependent tasks exist.",
                )
            # Derive final_task_rev from the latest durable Task head under TASK(50, EX).
            task = self._tasks.read_task(req.task_id, ensure_durable=True)
            if task is None:
                _fail(
                    "cleanup_task_missing",
                    f"Task {req.task_id.value!r} missing before tombstone creation.",
                    ProjectReasonCode.TASK_NOT_FOUND,
                )
            if task.rev is None:
                _fail("corrupt_task_record", f"Task {req.task_id.value!r} missing rev.")
            if not task.control.cleanup_pending or task.control.cleanup_op_id not in (None, req.obligation_id):
                _conflict(
                    "task_cleanup_not_pending",
                    f"Task {req.task_id.value!r} is not pending cleanup for {req.obligation_id.value!r}.",
                )
            self._validate_task_cleanable_fields(task)
            tombstone = TaskTombstone(
                task_id=req.task_id,
                cleanup_obligation_id=req.obligation_id,
                cleaned_at=cleaned_at_str,
                cleaned_by_machine=actor.machine_name,
                final_task_rev=task.rev,
                required_machines=required,
                last_attempt_number=task.next_attempt_number - 1,
                fencing_epoch=task.fencing_epoch,
                group_name=task.group_name,
                submission_op_id=task.submission_op_id,
                acknowledgements=acks,
            )
            self._tasks.write_tombstone(tombstone, mutation_fence=fence)
            verified = self._tasks.read_tombstone(req.task_id, ensure_durable=True)
            if verified is None:
                _fail(
                    "tombstone_durability_failed",
                    f"Tombstone missing after durable write for {req.task_id.value!r}.",
                    ProjectReasonCode.DURABILITY_UNKNOWN,
                )
            return verified

    def _remove_edges_and_push_fences(
        self,
        task_id: kernel.TaskId,
        *,
        final_task_rev: kernel.Revision,
        previous_ready_owner: kernel.ScopeKey | None,
        tx_id: kernel.TxId,
        cleaned_at_str: str,
        actor: kernel.VerifiedActor,
        fence: storage.MutationFence | None,
    ) -> DomainEvent | None:
        graph_scope = kernel.ScopeKey("dep:graph")
        specs = (
            LockSpec(self._locks.schema_key(), mode="shared", create=False),
            LockSpec(self._locks.dependency_graph_key(), mode="exclusive"),
        )
        with storage.fenced_mutations(fence), ExitStack() as stack:

            def acquire(specs: Sequence[LockSpec]) -> None:
                for held in stack.enter_context(self._locks.acquire_specs(specs)):
                    if not held.acquired:
                        _fail(
                            "lock_unavailable",
                            f"Failed acquiring {held.key.canonical_path}: {held.reason}",
                            ProjectReasonCode.LOCK_CONTENDED,
                        )

            def mark(graph_rev: int | None, shards: tuple[str, ...]) -> None:
                # Keep the exact scope locks through the graph CAS. Only a real write invalidates a prior read.
                scopes = [observation_shard_scope_key(task_id), *(kernel.ScopeKey(f"dep:{shard}") for shard in shards)]
                if previous_ready_owner is not None:
                    scopes.append(previous_ready_owner)
                keys = [graph_scope, *scopes] if graph_rev is not None else scopes
                acquire([LockSpec(self._locks.scope_key(sk), mode="exclusive") for sk in keys])
                for sk in scopes:
                    self._scope_fences.mark_pending_pre_write(
                        ScopeTouch(
                            scope_key=sk,
                            entity_kind="task",
                            subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
                            subject_id=task_id.value,
                            min_source_rev=final_task_rev.value,
                            op_kind="task_cleanup",
                            permanent_delete=True,
                        ),
                        tx_id=tx_id,
                        updated_at=cleaned_at_str,
                        actor=actor,
                        bump_on_existing=graph_rev is not None,
                    )
                if graph_rev is not None:
                    self._scope_fences.mark_pending_pre_write(
                        ScopeTouch(
                            scope_key=graph_scope,
                            entity_kind="dependency",
                            subject_id="dependency-graph",
                            min_source_rev=graph_rev,
                            expected_graph_rev=graph_rev,
                            op_kind="task_cleanup",
                        ),
                        tx_id=tx_id,
                        updated_at=cleaned_at_str,
                        actor=actor,
                        bump_on_existing=True,
                    )

            acquire(specs)
            _, dep_event = self._deps.remove_task_edges_locked(
                task_id,
                tx_id=tx_id,
                op_kind="task_cleanup",
                updated_at=cleaned_at_str,
                mutation_fence=fence,
                _before_write=mark,
            )
            if dep_event is None and self._layout.task_dir(task_id).exists():
                mark(None, (f"{dependency_shard_index(task_id):02x}",))
        return dep_event

    def _clean_task_directories(
        self,
        task_id: kernel.TaskId,
        *,
        budget: kernel.WorkBudget,
        fence: storage.MutationFence | None,
        active_dir: str | None = None,
        active_subpath: tuple[str, ...] = (),
    ) -> tuple[str | None, tuple[str, ...]]:
        """Clean task artifact dirs in exact B6 order; ``tasks/<id>/`` strictly last."""
        targets: tuple[tuple[str, Path, Path, bool], ...] = (
            ("attempts", self._layout.attempt_archive_dir(task_id), self._layout.attempts_dir, False),
            ("claims_archive", self._layout.task_claim_archive_dir(task_id), self._layout.claims_archive_dir, False),
            ("logs", self._layout.task_logs_dir(task_id), self._layout.logs_dir, False),
            ("progress_v3", self._layout.task_progress_dir(task_id), self._layout.progress_dir, True),
            ("task", self._layout.task_dir(task_id), self._layout.tasks_dir, False),
        )
        for label, target_dir, parent_dir, needs_progress_lock in targets:
            if not _check_ancestor_dirs_no_symlink((parent_dir, target_dir)):
                continue
            start_rel = active_subpath if active_dir == label else ()
            lock_specs: list[LockSpec] = [
                LockSpec(self._locks.schema_key(), mode="shared", create=False),
                LockSpec(self._locks.task_key(task_id), mode="exclusive"),
            ]
            if needs_progress_lock:
                # Strictly ascending: SCHEMA(10, SH) -> TASK(50, EX) -> PROGRESS_PROJECTION(75, EX).
                lock_specs.append(LockSpec(self._locks.progress_projection_key(task_id), mode="exclusive"))
            with storage.fenced_mutations(fence), self._locks.acquire_specs(lock_specs) as acqs:
                failed = next((item for item in acqs if not item.acquired), None)
                if failed is not None:
                    _fail(
                        "lock_unavailable",
                        f"Failed acquiring {failed.key.canonical_path}: {failed.reason}",
                        ProjectReasonCode.LOCK_CONTENDED,
                    )
                done, _, next_rel = _unlink_tree_within_budget(
                    target_dir,
                    budget=budget,
                    parent_to_sync=parent_dir,
                    durable=self._storage,
                    start_relpath=start_rel,
                )
            self._locks.assert_stack_empty()
            if not done:
                return label, next_rel
        return None, ()

    def finalize_task_cleanup_step(
        self,
        req: FinalizeTaskCleanupStepRequest,
        *,
        budget: kernel.WorkBudget,
        actor: kernel.VerifiedActor,
        fence: storage.MutationFence | None = None,
        verify_reverse_coverage: Callable[[kernel.TaskId], kernel.ReasonRef | None] | None = None,
        failpoint: Callable[[str], None] | None = None,
    ) -> ObligationBusinessStepResult:
        """Finalize a fully acknowledged ``task_cleanup`` obligation tombstone-first within ``budget``."""
        _require_type("req", req, FinalizeTaskCleanupStepRequest)
        _require_type("budget", budget, kernel.WorkBudget)
        checked_actor = _require_any_capability(
            actor,
            _FINALIZE_ANY_CAPABILITIES,
            fallback_required=kernel.PrincipalCapabilities.ADVANCE_OBLIGATION,
            operation="finalize_task_cleanup_step",
        )
        _require_type("fence", fence, storage.MutationFence, optional=True)
        if failpoint is not None and not callable(failpoint):
            raise kernel.ValidationError("invalid_failpoint", "failpoint must be callable or None.")
        self._locks.assert_stack_empty()

        obligation = self._obligations.read_obligation_item(req.obligation_id, ensure_durable=True)
        if obligation is None or obligation.state in TERMINAL_OBLIGATION_STATES:
            return ObligationBusinessStepResult(
                status="noop_stale",
                reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
            )
        if obligation.obligation_kind != "task_cleanup" or obligation.target_id != req.task_id.value:
            return ObligationBusinessStepResult(
                status="intervention",
                reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
            )

        payload = obligation.payload
        required = tuple(kernel.MachineName(str(m)) for m in payload.get("required_machines", ()))
        exempted = payload.get("exempted_machines", {})
        acks = payload.get("acknowledgements", {})
        expected_map = payload.get("expected_attempt_ids_by_machine", {})
        for m in required:
            if m.value in exempted:
                continue
            if m.value not in acks:
                return ObligationBusinessStepResult(
                    status="waiting",
                    next_phase="awaiting_acks",
                    next_cursor=cleanup_cursor(**obligation.cursor),
                    wait_scope=kernel.WaitScope.PEER_LOCAL,
                    idle_blocking=False,
                    reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
                )
            expected_for_m = expected_map.get(m.value, ()) if isinstance(expected_map, Mapping) else ()
            if not is_valid_cleanup_acknowledgement(
                acks[m.value], task_id=req.task_id, expected_attempt_ids=expected_for_m
            ):
                return ObligationBusinessStepResult(
                    status="intervention",
                    reason=project_reason(ProjectReasonCode.INVARIANT_VIOLATION),
                )

        tx_id = (
            req.tx_id if req.tx_id is not None else kernel.TxId(_derive_bounded_id("cleanup-fin", req.task_id.value))
        )
        cleaned_at_str = _normalize_utc(req.cleaned_at, "cleaned_at")
        prev_owner_raw = payload.get("previous_ready_owner")
        previous_ready_owner = None if prev_owner_raw is None else kernel.ScopeKey(str(prev_owner_raw))

        # Step 1 (B6 HARD ORDER): persist immutable tombstone BEFORE deleting any task artifact.
        tombstone = self._ensure_tombstone_first(
            req,
            obligation=obligation,
            verify_reverse_coverage=verify_reverse_coverage,
            actor=checked_actor,
            cleaned_at_str=cleaned_at_str,
            fence=fence,
        )
        if isinstance(tombstone, ObligationBusinessStepResult):
            return tombstone
        if failpoint is not None:
            failpoint("after_tombstone")

        # Step 2: push permanent_delete=True ScopeFence intents and remove outgoing dep edges.
        dep_event: DomainEvent | None = None
        if obligation.phase != "cleaning_artifacts":
            dep_event = self._remove_edges_and_push_fences(
                req.task_id,
                final_task_rev=tombstone.final_task_rev,
                previous_ready_owner=previous_ready_owner,
                tx_id=tx_id,
                cleaned_at_str=tombstone.cleaned_at,
                actor=checked_actor,
                fence=fence,
            )

        # Step 3: bounded directory cleanup with resumable subpath cursor (never touches locks/).
        raw_active_dir = obligation.cursor.get("active_dir")
        if raw_active_dir is not None and (
            type(raw_active_dir) is not str or raw_active_dir not in _CLEANUP_DIR_LABELS
        ):
            _fail("corrupt_cleanup_cursor", f"Invalid active_dir cursor value: {raw_active_dir!r}.")
        active_subpath = _validate_subpath_components(obligation.cursor.get("active_subpath"))
        next_active_dir, next_active_subpath = self._clean_task_directories(
            req.task_id,
            budget=budget,
            fence=fence,
            active_dir=raw_active_dir,
            active_subpath=active_subpath,
        )
        if next_active_dir is not None:
            if dep_event is not None:
                self._tx.dispatch_committed_events((dep_event,), tx_id=tx_id, updated_at=tombstone.cleaned_at)
            return ObligationBusinessStepResult(
                status="progressed",
                next_phase="cleaning_artifacts",
                next_cursor=cleanup_cursor(active_dir=next_active_dir, active_subpath=list(next_active_subpath)),
                next_due_at=cleaned_at_str,
                wait_scope=kernel.WaitScope.BUDGET_EXHAUSTED,
                idle_blocking=True,
            )

        # Step 4: all artifacts removed; emit post-lock TaskCleanedEvent and complete obligation.
        events: list[DomainEvent] = []
        if dep_event is not None:
            events.append(dep_event)
        events.append(
            TaskCleanedEvent(
                task_id=req.task_id,
                final_task_rev=tombstone.final_task_rev,
                tx_id=tx_id,
                previous_ready_owner=previous_ready_owner,
            )
        )
        self._tx.dispatch_committed_events(events, tx_id=tx_id, updated_at=tombstone.cleaned_at)
        return ObligationBusinessStepResult(
            status="completed",
            next_phase="cleaned",
            next_cursor=cleanup_cursor(),
            retirement_proof={
                "tombstone_ref": f"tombstones/{req.task_id.value}.json",
                "final_task_rev": tombstone.final_task_rev.value,
                "tx_id": tx_id.value,
                "cleaned_at": tombstone.cleaned_at,
            },
        )

    def gc_unreferenced_blob(
        self,
        blob_ref: str,
        *,
        audit_proof: Any,
        expected_stat: tuple[int, int, int] | os.stat_result,
        expected_submissions_dir_stamp: storage.DirectoryStamp,
        actor: kernel.VerifiedActor,
        fence: storage.MutationFence | None = None,
    ) -> bool:
        """Delete an unreferenced blob via ``ProjectBlobStore`` (``SCHEMA(10, EX)`` recheck)."""
        _require_actor(actor).require(kernel.PrincipalCapabilities.ADVANCE_OBLIGATION, operation="gc_unreferenced_blob")
        outcome = self._blobs.gc_unreferenced_blob(
            blob_ref,
            audit_proof=audit_proof,
            expected_stat=expected_stat,
            expected_submissions_dir_stamp=expected_submissions_dir_stamp,
            mutation_fence=fence,
        )
        return outcome.status == "deleted"

    def _is_artifact_referenced(
        self,
        head: TaskAggregate,
        subdir: str,
        rel_key: str,
        *,
        budget: kernel.WorkBudget | None = None,
        scan_cursor: dict[str, Any] | None = None,
    ) -> bool:
        """Return ``True`` iff task-relative ``rel_key`` is reachable from winning ``head``.

        When ``budget`` and ``scan_cursor`` are provided, traverses strictly from the saved
        ``(task_rev, target_rel, stage, next_ref)`` cursor with zero re-reads of earlier pages.
        """
        head_rev = 0 if head.rev is None else head.rev.value
        resume_ref: str | None = None
        resume_digest: kernel.Digest | None = None
        if (
            isinstance(scan_cursor, dict)
            and scan_cursor.get("task_rev") == head_rev
            and scan_cursor.get("target_rel") == rel_key
            and scan_cursor.get("stage") == subdir
            and type(scan_cursor.get("next_ref")) is str
            and type(scan_cursor.get("next_digest")) is str
        ):
            try:
                resume_digest = kernel.Digest(scan_cursor["next_digest"])
                resume_ref = str(scan_cursor["next_ref"])
            except kernel.ValidationError:
                resume_ref = None
                resume_digest = None

        def _charge_page(page_ref: str, page_digest: kernel.Digest) -> None:
            if budget is None:
                return
            res = budget.reserve(max_operations=1)
            if res is None:
                if isinstance(scan_cursor, dict):
                    scan_cursor.clear()
                    scan_cursor["task_rev"] = head_rev
                    scan_cursor["target_rel"] = rel_key
                    scan_cursor["stage"] = subdir
                    scan_cursor["next_ref"] = page_ref
                    scan_cursor["next_digest"] = page_digest.value
                raise kernel.FailClosedError(
                    "budget_exhausted",
                    "Budget exhausted while traversing task artifact reference chain.",
                    reason=kernel.ReasonRef("projections", "budget_exhausted"),
                )
            budget.commit(res, actual_operations=1)

        if subdir == "detached":
            cursor = head.detached_live_attempts.detached_attempts_root
            if resume_ref is not None and resume_digest is not None and cursor is not None:
                cursor = PageChainRoot(page_ref=resume_ref, page_index=0, digest=resume_digest, total_live=1)
            seen: set[str] = set()
            while cursor is not None:
                if cursor.page_ref in seen:
                    _fail("detached_page_cycle", f"Cycle in detached chain for {head.task_id.value!r}.")
                seen.add(cursor.page_ref)
                if rel_key == cursor.page_ref:
                    return True
                _charge_page(cursor.page_ref, cursor.digest)
                page = self._tasks.read_detached_attempts_page(
                    head.task_id, cursor.page_ref, expected_digest=cursor.digest, ensure_durable=True
                )
                cursor = page.prev_page
            return False

        if subdir == "releases":
            cursor = head.pending_releases.pending_releases_root
            if resume_ref is not None and resume_digest is not None and cursor is not None:
                cursor = PageChainRoot(page_ref=resume_ref, page_index=0, digest=resume_digest, total_live=1)
            seen = set()
            while cursor is not None:
                if cursor.page_ref in seen:
                    _fail("release_page_cycle", f"Cycle in releases chain for {head.task_id.value!r}.")
                seen.add(cursor.page_ref)
                if rel_key == cursor.page_ref:
                    return True
                _charge_page(cursor.page_ref, cursor.digest)
                page = self._tasks.read_pending_releases_page(
                    head.task_id, cursor.page_ref, expected_digest=cursor.digest, ensure_durable=True
                )
                cursor = page.prev_page
            return False

        # subdir == "decisions": check hot tx_ids on fresh scan, then walk cold index pages.
        if resume_ref is None:
            for hot_tx_id in head.tx_decisions.hot:
                if rel_key == f"decisions/{hot_tx_id}.json":
                    return True
        cursor = head.tx_decisions.cold_index_root
        if resume_ref is not None and resume_digest is not None and cursor is not None:
            cursor = PageChainRoot(page_ref=resume_ref, page_index=0, digest=resume_digest, total_live=1)
        seen = set()
        base_dir = self._layout.task_dir(head.task_id)
        while cursor is not None:
            if cursor.page_ref in seen:
                _fail("decision_index_cycle", f"Cycle in decision index chain for {head.task_id.value!r}.")
            seen.add(cursor.page_ref)
            if rel_key == cursor.page_ref:
                return True
            _charge_page(cursor.page_ref, cursor.digest)
            raw_page = storage.read_immutable_page(
                base_dir / cursor.page_ref,
                max_bytes=_DECISION_INDEX_PAGE_MAX_BYTES,
                expected_sha256=cursor.digest.value,
                ensure_durable=True,
            )
            items = raw_page.get("items")
            if type(items) is not list:
                _fail("corrupt_decision_index", f"Invalid items in {cursor.page_ref}.")
            for item in items:
                if not isinstance(item, Mapping) or type(item.get("tx_id")) is not str:
                    _fail("corrupt_decision_index", f"Invalid entry in {cursor.page_ref}.")
                if rel_key == f"decisions/{item['tx_id']}.json":
                    return True
            prev_raw = raw_page.get("prev_page")
            if prev_raw is None:
                cursor = None
            else:
                if not isinstance(prev_raw, Mapping):
                    _fail("corrupt_decision_index", f"Invalid prev_page in {cursor.page_ref}.")
                cursor = _page_ref_cursor(prev_raw)
        return False

    def gc_orphan_task_artifact(
        self,
        task_id: kernel.TaskId,
        artifact_ref: str,
        *,
        actor: kernel.VerifiedActor,
        fence: storage.MutationFence | None = None,
        budget: kernel.WorkBudget | None = None,
        scan_cursor: dict[str, Any] | None = None,
    ) -> bool:
        """Delete an unreferenced file under ``tasks/<id>/{detached,releases,decisions}/``."""
        _require_actor(actor).require(
            kernel.PrincipalCapabilities.ADVANCE_OBLIGATION, operation="gc_orphan_task_artifact"
        )
        _require_type("task_id", task_id, kernel.TaskId)
        _require_type("fence", fence, storage.MutationFence, optional=True)
        _require_type("budget", budget, kernel.WorkBudget, optional=True)
        subdir, leaf = _parse_orphan_artifact_ref(task_id, artifact_ref)
        rel_key = f"{subdir}/{leaf}"

        task_dir = self._layout.task_dir(task_id)
        subdir_dir = task_dir / subdir
        target_path = subdir_dir / leaf
        lock_specs = (
            LockSpec(self._locks.schema_key(), mode="shared", create=False),
            LockSpec(self._locks.task_key(task_id), mode="exclusive"),
        )
        with storage.fenced_mutations(fence), self._locks.acquire_specs(lock_specs) as acqs:
            failed = next((item for item in acqs if not item.acquired), None)
            if failed is not None:
                _fail(
                    "lock_unavailable",
                    f"Failed acquiring {failed.key.canonical_path}: {failed.reason}",
                    ProjectReasonCode.LOCK_CONTENDED,
                )
            tombstoned = self._tasks.has_tombstone(task_id)
            head = self._tasks.read_task(task_id, ensure_durable=True)
            if head is None and not tombstoned:
                return False
            if head is not None and self._is_artifact_referenced(
                head, subdir, rel_key, budget=budget, scan_cursor=scan_cursor
            ):
                return False
            if not _check_ancestor_dirs_no_symlink((self._layout.tasks_dir, task_dir, subdir_dir)):
                return False
            with storage.open_directory_nofollow(subdir_dir) as dir_fd:
                try:
                    st = os.lstat(leaf, dir_fd=dir_fd)
                except FileNotFoundError:
                    return False
                if stat.S_ISLNK(st.st_mode):
                    raise storage.SymlinkRejectedError(f"symlink rejected for orphan artifact: {target_path}")
                if not stat.S_ISREG(st.st_mode):
                    raise storage.InvalidFileTypeError(f"non-regular orphan artifact: {target_path}")
            return self._storage.unlink_if_same_inode(target_path, st.st_dev, st.st_ino, sync_parent=True)

    def _resolve_compact_target(self, cell_kind: str, entity_id: str) -> tuple[storage.LockKey, Path, int]:
        if cell_kind == "task":
            tid = kernel.TaskId(entity_id)
            return self._locks.task_key(tid), self._layout.task_dir(tid), TASK_MAX_BYTES
        if cell_kind == "group":
            gn = kernel.GroupName(entity_id)
            return self._locks.group_key(gn), self._layout.group_dir(gn), GROUP_MAX_BYTES
        if cell_kind == "gather":
            mn = kernel.MachineName(entity_id)
            return self._locks.gather_key(mn), self._layout.gather_dir(mn), GATHER_SLOT_MAX_BYTES
        if cell_kind == "dependency_graph":
            return (
                self._locks.dependency_graph_key(),
                self._layout.dependency_graph_dir,
                DEPENDENCY_GRAPH_MAX_BYTES,
            )
        if cell_kind == "rank_authority":
            return (
                self._locks.rank_authority_key(),
                self._layout.rank_authority_dir,
                RANK_AUTHORITY_MAX_BYTES,
            )
        if cell_kind == "obligation_outbox":
            return (
                self._locks.obligations_key(),
                self._layout.obligation_outbox_dir,
                OBLIGATION_OUTBOX_MAX_BYTES,
            )
        if cell_kind == "obligation_item":
            oid = kernel.OperationId(entity_id)
            return (
                self._locks.obligations_key(),
                self._layout.obligation_item_dir(oid),
                OBLIGATION_ITEM_MAX_BYTES,
            )
        if cell_kind == "registration":
            mn = kernel.MachineName(entity_id)
            return (
                self._locks.machine_key(mn),
                self._layout.machine_registration_dir(mn),
                REGISTRATION_MAX_BYTES,
            )
        if cell_kind == "scope":
            sk = kernel.ScopeKey(entity_id)
            return self._locks.scope_key(sk), self._layout.scope_dir(sk), SCOPE_FENCE_MAX_BYTES
        raise kernel.ValidationError("invalid_cell_kind", f"Unsupported cell_kind for compaction: {cell_kind!r}.")

    def compact_authority_cell(
        self,
        cell_kind: CompactCellKind | str,
        entity_id: str,
        *,
        budget: kernel.WorkBudget,
        actor: kernel.VerifiedActor,
        fence: storage.MutationFence | None = None,
        blocking: bool = True,
        result_out: list[CompactionOutcome] | None = None,
        expected_scope_project_id: kernel.ProjectId | None = None,
    ) -> int:
        """Compact obsolete versions of one authority ``VersionedCasCell`` within ``budget``."""
        _require_actor(actor).require(
            kernel.PrincipalCapabilities.ADVANCE_OBLIGATION, operation="compact_authority_cell"
        )
        _require_type("budget", budget, kernel.WorkBudget)
        _require_type("fence", fence, storage.MutationFence, optional=True)
        kernel.require_strict_bool(blocking, "blocking")
        _require_type("expected_scope_project_id", expected_scope_project_id, kernel.ProjectId, optional=True)
        if result_out is not None and type(result_out) is not list:
            raise kernel.ValidationError("invalid_result_out", "result_out must be a list or None.")
        if type(cell_kind) is not str or type(entity_id) is not str:
            raise kernel.ValidationError("invalid_compact_args", "cell_kind and entity_id must be strings.")
        entity_lock_key, cell_dir, max_bytes = self._resolve_compact_target(cell_kind, entity_id)
        schema_key = self._locks.schema_key()
        schema_held = any(
            held.domain == "shared" and held.canonical_path == schema_key.canonical_path
            for held, _ in self._locks.held_locks()
        )
        lock_specs: tuple[LockSpec, ...] = (
            (LockSpec(entity_lock_key, mode="exclusive", blocking=blocking, create=False),)
            if schema_held
            else (
                LockSpec(schema_key, mode="shared", blocking=blocking, create=False),
                LockSpec(entity_lock_key, mode="exclusive", blocking=blocking, create=False),
            )
        )
        swept_total = 0
        remaining_eligible: int | None = 0
        budget_exhausted = False
        with storage.fenced_mutations(fence), self._locks.acquire_specs(lock_specs) as acqs:
            if any(acq.is_missing for acq in acqs):
                if result_out is not None:
                    result_out.append(CompactionOutcome(0, 0, False, False))
                return 0
            failed = next((item for item in acqs if not item.acquired), None)
            if failed is not None:
                if result_out is not None:
                    result_out.append(CompactionOutcome(0, 0, False, True))
                _fail(
                    "lock_unavailable",
                    f"Failed acquiring {failed.key.canonical_path}: {failed.reason}",
                    ProjectReasonCode.LOCK_CONTENDED,
                )
            cell = storage.VersionedCasCell(
                cell_dir,
                self._staging,
                max_bytes=max_bytes,
                lock_key=entity_lock_key,
            )
            validate_head: Callable[[storage.CellSnapshot], None] | None = None
            if cell_kind == "scope" and expected_scope_project_id is not None:
                expected_scope = kernel.ScopeKey(entity_id)
                if self._project_id != expected_scope_project_id:
                    if result_out is not None:
                        result_out.append(CompactionOutcome(0, None, False, False))
                    _fail(
                        "scope_fence_invalid_for_compact",
                        f"Store project_id ({self._project_id.value}) does not match expected "
                        f"{expected_scope_project_id.value} for {expected_scope.value}.",
                        ProjectReasonCode.INVARIANT_VIOLATION,
                    )

                def _validate_scope_head(snap: storage.CellSnapshot) -> None:
                    try:
                        parsed = ScopeFenceSnapshot.from_cell_snapshot(snap)
                    except (kernel.FailClosedError, kernel.ValidationError, storage.StorageError, TypeError) as exc:
                        raise kernel.FailClosedError(
                            "scope_fence_invalid_for_compact",
                            f"Invalid ScopeFence head during compact for {expected_scope.value}: {exc}",
                            reason=project_reason(ProjectReasonCode.INVARIANT_VIOLATION),
                        ) from exc
                    if parsed.project_id != expected_scope_project_id or parsed.scope_key != expected_scope:
                        _fail(
                            "scope_fence_invalid_for_compact",
                            f"ScopeFence identity mismatch during compact for {expected_scope.value}.",
                            ProjectReasonCode.INVARIANT_VIOLATION,
                        )

                validate_head = _validate_scope_head

            first = True
            while True:
                if budget.deadline_exceeded():
                    budget_exhausted = True
                    break
                rem_items, rem_ops = budget.remaining_items_and_operations()
                batch_size = min(_COMPACT_MAX_BATCH_SIZE, rem_items, rem_ops)
                if batch_size <= 0:
                    budget_exhausted = True
                    break
                swept_in_batch = 0
                unlink_budget_exhausted = False

                def _admit_head_read(cap: int) -> Callable[[int], None] | None:
                    head_res = budget.reserve(max_operations=1, max_bytes=cap, allow_first_overrun=False)
                    if head_res is None:
                        return None

                    def _commit_head(actual_bytes: int) -> None:
                        budget.commit(head_res, actual_operations=1, actual_bytes=actual_bytes)

                    return _commit_head

                def _admit_unlink() -> bool:
                    nonlocal unlink_budget_exhausted
                    if budget.deadline_exceeded():
                        unlink_budget_exhausted = True
                        return False
                    u_res = budget.reserve(max_operations=1, max_bytes=0, allow_first_overrun=False)
                    if u_res is None:
                        unlink_budget_exhausted = True
                        return False
                    budget.commit(u_res, actual_operations=1, actual_bytes=0)
                    return True

                def _on_unlink(_rev: int) -> None:
                    nonlocal swept_in_batch
                    swept_in_batch += 1

                failed_batch = False
                try:
                    comp = cell.compact(
                        max_unlink=batch_size,
                        verify_head_durable=first,
                        on_unlink=_on_unlink,
                        validate_head=validate_head if first else None,
                        admit_head_read=_admit_head_read,
                        admit_unlink=_admit_unlink,
                    )
                    if comp.budget_exhausted:
                        budget_exhausted = True
                        remaining_eligible = None
                        break
                    first = False
                    remaining_eligible = comp.remaining_eligible
                except BaseException:
                    failed_batch = True
                    raise
                finally:
                    _charge_completed_items(budget, swept_in_batch)
                    swept_total += swept_in_batch
                    if failed_batch and result_out is not None:
                        result_out.append(CompactionOutcome(swept_total, None, False, False))
                if (unlink_budget_exhausted or budget.deadline_exceeded()) and remaining_eligible > 0:
                    budget_exhausted = True
                    break
                if swept_in_batch == 0 or remaining_eligible == 0:
                    break
        if result_out is not None:
            result_out.append(CompactionOutcome(swept_total, remaining_eligible, budget_exhausted, False))
        return swept_total

    def gc_closed_tmp_generation(
        self,
        runtime_id: kernel.RuntimeId | str,
        build_gen: str,
        *,
        budget: kernel.WorkBudget,
        actor: kernel.VerifiedActor,
        fence: storage.MutationFence | None = None,
    ) -> int:
        """Delete files in ``.tmp/<runtime_id>/<build_gen>/`` within ``budget`` and rmdir if empty."""
        _require_actor(actor).require(
            kernel.PrincipalCapabilities.ADVANCE_OBLIGATION, operation="gc_closed_tmp_generation"
        )
        _require_type("budget", budget, kernel.WorkBudget)
        _require_type("fence", fence, storage.MutationFence, optional=True)
        rt_seg = (
            runtime_id.value
            if type(runtime_id) is kernel.RuntimeId
            else _validate_safe_segment(runtime_id, "runtime_id")
        )
        gen_seg = _validate_safe_segment(build_gen, "build_gen")

        rt_dir = self._layout.tmp_dir / rt_seg
        gen_dir = rt_dir / gen_seg
        if not _check_ancestor_dirs_no_symlink((self._layout.tmp_dir, rt_dir, gen_dir)):
            return 0

        removed = 0
        saw_remaining = False
        with storage.fenced_mutations(fence):
            with storage.open_directory_nofollow(gen_dir) as dir_fd:
                try:
                    with os.scandir(dir_fd) as it:
                        for entry in it:
                            res = budget.reserve(max_operations=1)
                            if res is None:
                                saw_remaining = True
                                break
                            name = entry.name
                            try:
                                st = os.lstat(name, dir_fd=dir_fd)
                            except FileNotFoundError:
                                # Charge disappeared entry traversal against budget.
                                budget.consume_item()
                                budget.commit(res, actual_operations=1)
                                if not budget.can_admit(max_operations=1):
                                    saw_remaining = True
                                    break
                                continue
                            if stat.S_ISLNK(st.st_mode):
                                budget.release(res)
                                raise storage.SymlinkRejectedError(
                                    f"symlink rejected in tmp generation: {gen_dir / name}"
                                )
                            if not stat.S_ISREG(st.st_mode):
                                budget.release(res)
                                raise storage.InvalidFileTypeError(
                                    f"non-regular entry in tmp generation: {gen_dir / name}"
                                )
                            try:
                                deleted = self._storage.unlink_if_same_inode(
                                    gen_dir / name,
                                    st.st_dev,
                                    st.st_ino,
                                    sync_parent=False,
                                )
                            except BaseException:
                                budget.release(res)
                                raise
                            if deleted:
                                removed += 1
                            budget.consume_item()
                            budget.commit(res, actual_operations=1)
                            if not budget.can_admit(max_operations=1):
                                saw_remaining = True
                                break
                finally:
                    if removed > 0:
                        os.fsync(dir_fd)

            if not saw_remaining:
                rmdir_res = budget.reserve(max_operations=1)
                if rmdir_res is not None:
                    try:
                        with storage.open_directory_nofollow(rt_dir) as rt_fd:
                            _assert_before_delete(gen_dir)
                            try:
                                os.rmdir(gen_seg, dir_fd=rt_fd)
                            except OSError:
                                pass
                            else:
                                os.fsync(rt_fd)
                    except FileNotFoundError:
                        pass
                    except BaseException:
                        budget.release(rmdir_res)
                        raise
                    budget.consume_item()
                    budget.commit(rmdir_res, actual_operations=1)
        return removed


def _default_storage() -> storage.DurableStore:
    return storage.DurableStore()


def _default_staging(layout: ProjectLayout) -> storage.StagingArea:
    return storage.StagingArea(layout.tmp_dir, "project", "cleanup")


def _page_ref_cursor(prev_raw: Mapping[str, Any]) -> PageChainRoot:
    return PageChainRoot(
        page_ref=str(prev_raw["page_ref"]),
        page_index=int(prev_raw["page_index"]),
        digest=kernel.Digest(str(prev_raw["digest"])),
        total_live=1,
    )


__all__ = (
    "CleanupAckOutcome",
    "CleanupAckRequest",
    "CleanupAckStatus",
    "CleanupPrepareRequest",
    "CleanupPrepared",
    "CleanupProofKind",
    "CleanupService",
    "CompactCellKind",
    "CompactionOutcome",
    "FinalizeTaskCleanupStepRequest",
)
