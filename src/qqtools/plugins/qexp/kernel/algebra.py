"""Minimal domain outcome algebra, version vectors, guarded transitions, and monotonic guards."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Final, Generic, TypeVar

from .errors import InvariantViolationError, ReasonRef, ValidationError
from .ids import (
    Epoch,
    ExpectedRevision,
    Incarnation,
    InstanceId,
    ProtocolBounds,
    Revision,
    require_bounded_utf8,
    require_strict_bool,
)

T = TypeVar("T")
S = TypeVar("S")

_VERSION_VECTOR_KEY_MAX_BYTES: Final[int] = 256


class AuthorityStatus(StrEnum):
    """Whether the caller's authority remained current across the isolated boundary."""

    CURRENT = "current"
    STALE_FENCED = "stale_fenced"


class EffectStatus(StrEnum):
    """Observed remote write effect status, orthogonal to ``AuthorityStatus``."""

    PROVEN_NO_EFFECT = "proven_no_effect"
    COMMITTED = "committed"
    PARTIAL = "partial"
    UNKNOWN = "unknown"


class ProjectionStatus(StrEnum):
    """Publication status of derived projections corresponding to a shared write."""

    PUBLISHED = "published"
    NOT_PUBLISHED = "not_published"
    UNPUBLISHED = "unpublished"
    UNKNOWN = "unknown"


class ProgressScope(StrEnum):
    """Frozen six-state progress scope reported by bounded obligation/maintenance steps."""

    NONE = "none"
    SHARED = "shared"
    LOCAL = "local"
    PHASE_COMPLETE = "phase_complete"
    OBLIGATION_COMPLETE = "obligation_complete"
    OUTBOX_DRAINED = "outbox_drained"


class WaitScope(StrEnum):
    """Frozen eight-state wait scope distinguishing peer-local from local cleanup blockers."""

    NONE = "none"
    SHARED = "shared"
    PEER_LOCAL = "peer_local"
    LOCAL_BLOCKER = "local_blocker"
    BUDGET_EXHAUSTED = "budget_exhausted"
    LOCK_CONTENDED = "lock_contended"
    RETRY_BACKOFF = "retry_backoff"
    DRAINING_ONLY = "draining_only"


class ProofVerdict(StrEnum):
    """Generic five-state verification verdict (carries no business proof payload)."""

    VERIFIED = "verified"
    UNVERIFIED = "unverified"
    STALE = "stale"
    CORRUPT = "corrupt"
    INCOMPLETE = "incomplete"


_CLEARABLE_SCOPE_FENCE_STATES: Final[frozenset[tuple[EffectStatus, ProjectionStatus]]] = frozenset(
    {
        (EffectStatus.COMMITTED, ProjectionStatus.PUBLISHED),
        (EffectStatus.PROVEN_NO_EFFECT, ProjectionStatus.NOT_PUBLISHED),
    }
)


@dataclass(frozen=True, slots=True)
class OutcomeEnvelope(Generic[T]):
    """Two-axis isolated call outcome separating authority validity from write effect."""

    authority_status: AuthorityStatus
    effect_status: EffectStatus
    value: T | None = None
    receipt_id: str | None = None
    reason: ReasonRef | None = None

    def __post_init__(self) -> None:
        if type(self.authority_status) is not AuthorityStatus:
            raise ValidationError(
                "invalid_authority_status",
                f"authority_status must be AuthorityStatus, got {type(self.authority_status).__name__}.",
            )
        if type(self.effect_status) is not EffectStatus:
            raise ValidationError(
                "invalid_effect_status",
                f"effect_status must be EffectStatus, got {type(self.effect_status).__name__}.",
            )
        if self.reason is not None and type(self.reason) is not ReasonRef:
            raise ValidationError(
                "invalid_reason",
                f"reason must be ReasonRef or None, got {type(self.reason).__name__}.",
            )
        if self.receipt_id is not None:
            require_bounded_utf8(
                self.receipt_id,
                "receipt_id",
                max_bytes=ProtocolBounds.MAX_IDENTIFIER_LENGTH,
                allow_empty=False,
            )

        if self.effect_status is EffectStatus.COMMITTED and self.receipt_id is None and self.value is None:
            raise InvariantViolationError(
                "committed_missing_evidence",
                "OutcomeEnvelope with COMMITTED effect requires receipt_id or value.",
            )
        if self.effect_status is EffectStatus.PROVEN_NO_EFFECT and self.receipt_id is not None:
            raise InvariantViolationError(
                "no_effect_with_receipt",
                "OutcomeEnvelope with PROVEN_NO_EFFECT effect must not carry receipt_id.",
            )
        if (
            self.authority_status is AuthorityStatus.STALE_FENCED
            and self.effect_status is EffectStatus.COMMITTED
            and self.receipt_id is None
        ):
            raise InvariantViolationError(
                "stale_committed_missing_receipt",
                "OutcomeEnvelope with STALE_FENCED and COMMITTED requires an explicit receipt_id.",
            )


@dataclass(frozen=True, slots=True)
class VersionVector:
    """Payload-free immutable version vector mapping keys to ``(Incarnation, Revision)``."""

    entries: Mapping[str, tuple[Incarnation, Revision]]

    def __post_init__(self) -> None:
        if not isinstance(self.entries, Mapping):
            raise ValidationError(
                "invalid_version_vector",
                f"VersionVector.entries must be a Mapping, got {type(self.entries).__name__}.",
            )
        copied: dict[str, tuple[Incarnation, Revision]] = {}
        for key, pair in self.entries.items():
            require_bounded_utf8(
                key,
                "version_vector_key",
                max_bytes=_VERSION_VECTOR_KEY_MAX_BYTES,
                allow_empty=False,
            )
            if type(pair) is not tuple or len(pair) != 2:
                raise ValidationError(
                    "invalid_version_vector_entry",
                    f"VersionVector entry for {key!r} must be a 2-tuple (Incarnation, Revision).",
                )
            incarnation, revision = pair
            if type(incarnation) is not Incarnation or type(revision) is not Revision:
                raise ValidationError(
                    "invalid_version_vector_entry",
                    f"VersionVector entry for {key!r} must be (Incarnation, Revision).",
                )
            copied[key] = (incarnation, revision)
        object.__setattr__(self, "entries", MappingProxyType(copied))

    def dominates(self, other: VersionVector) -> bool:
        """Return True iff key sets match, every Incarnation matches, and every Revision >= other."""
        if type(other) is not VersionVector:
            raise ValidationError("type_mismatch", "VersionVector.dominates requires a VersionVector.")
        if self.entries.keys() != other.entries.keys():
            return False
        for key, (self_inc, self_rev) in self.entries.items():
            other_inc, other_rev = other.entries[key]
            if self_inc != other_inc or self_rev < other_rev:
                return False
        return True

    def diff_keys(self, other: VersionVector) -> frozenset[str]:
        """Return keys missing on either side or differing in Incarnation or Revision."""
        if type(other) is not VersionVector:
            raise ValidationError("type_mismatch", "VersionVector.diff_keys requires a VersionVector.")
        all_keys = self.entries.keys() | other.entries.keys()
        return frozenset(key for key in all_keys if self.entries.get(key) != other.entries.get(key))


@dataclass(frozen=True, slots=True)
class TransitionResult(Generic[S]):
    """Generic payload-free state transition outcome."""

    accepted: bool
    previous: S
    current: S
    new_revision: Revision | None = None
    reason: ReasonRef | None = None

    def __post_init__(self) -> None:
        require_strict_bool(self.accepted, "accepted")
        if self.reason is not None and type(self.reason) is not ReasonRef:
            raise ValidationError(
                "invalid_reason",
                f"reason must be ReasonRef or None, got {type(self.reason).__name__}.",
            )
        if self.accepted:
            if type(self.new_revision) is not Revision:
                raise InvariantViolationError(
                    "accepted_missing_revision",
                    "Accepted TransitionResult requires a Revision in new_revision.",
                )
        elif self.new_revision is not None:
            raise InvariantViolationError(
                "rejected_with_revision",
                "Rejected TransitionResult must have new_revision=None.",
            )


def apply_guarded_transition(
    *,
    current: S,
    target: S,
    allowed_edges: Mapping[S, frozenset[S]],
    actual_revision: Revision,
    expected_revision: ExpectedRevision,
    reject_reason: ReasonRef,
) -> TransitionResult[S]:
    """Validate CAS revision first, then directed graph edge membership."""
    if type(actual_revision) is not Revision:
        raise ValidationError("type_mismatch", "actual_revision must be a Revision.")
    if type(expected_revision) is not ExpectedRevision:
        raise ValidationError("type_mismatch", "expected_revision must be an ExpectedRevision.")
    if type(reject_reason) is not ReasonRef:
        raise ValidationError("invalid_reason", "reject_reason must be a ReasonRef.")
    if not isinstance(allowed_edges, Mapping):
        raise ValidationError("invalid_allowed_edges", "allowed_edges must be a Mapping.")

    if not expected_revision.matches(actual_revision):
        return TransitionResult(
            accepted=False,
            previous=current,
            current=current,
            new_revision=None,
            reason=reject_reason,
        )

    allowed_targets = allowed_edges.get(current, frozenset())
    if target not in allowed_targets:
        return TransitionResult(
            accepted=False,
            previous=current,
            current=current,
            new_revision=None,
            reason=reject_reason,
        )

    return TransitionResult(
        accepted=True,
        previous=current,
        current=target,
        new_revision=actual_revision.next(),
        reason=None,
    )


@dataclass(frozen=True, slots=True)
class MonotonicCompletionKey:
    """Monotonic generation key guarding writers against late out-of-order completions."""

    owner_instance: InstanceId
    epoch: Epoch
    sequence: Revision

    def __post_init__(self) -> None:
        if type(self.owner_instance) is not InstanceId:
            raise ValidationError("invalid_instance_id", "owner_instance must be an InstanceId.")
        if type(self.epoch) is not Epoch:
            raise ValidationError("invalid_epoch", "epoch must be an Epoch.")
        if type(self.sequence) is not Revision:
            raise ValidationError("invalid_revision", "sequence must be a Revision.")


class MonotonicCompletionDecision(StrEnum):
    """Decision emitted by ``MonotonicCompletionGuard.evaluate``."""

    ACCEPT = "accept"
    STALE_INSTANCE = "stale_instance"
    STALE_EPOCH = "stale_epoch"
    STALE_SEQUENCE = "stale_sequence"


class MonotonicCompletionGuard:
    """Pure monotonic completion filter accepting only same-instance, same-epoch, increasing sequence."""

    @staticmethod
    def evaluate(
        *,
        active_instance: InstanceId,
        active_epoch: Epoch,
        last_applied_sequence: Revision | None,
        candidate: MonotonicCompletionKey,
    ) -> MonotonicCompletionDecision:
        """Evaluate whether ``candidate`` strictly advances the active completion stream."""
        if type(active_instance) is not InstanceId:
            raise ValidationError("invalid_instance_id", "active_instance must be an InstanceId.")
        if type(active_epoch) is not Epoch:
            raise ValidationError("invalid_epoch", "active_epoch must be an Epoch.")
        if last_applied_sequence is not None and type(last_applied_sequence) is not Revision:
            raise ValidationError("invalid_revision", "last_applied_sequence must be a Revision or None.")
        if type(candidate) is not MonotonicCompletionKey:
            raise ValidationError("invalid_completion_key", "candidate must be a MonotonicCompletionKey.")

        if candidate.owner_instance != active_instance:
            return MonotonicCompletionDecision.STALE_INSTANCE
        if candidate.epoch != active_epoch:
            return MonotonicCompletionDecision.STALE_EPOCH
        if last_applied_sequence is not None and candidate.sequence <= last_applied_sequence:
            return MonotonicCompletionDecision.STALE_SEQUENCE
        return MonotonicCompletionDecision.ACCEPT


def should_clear_scope_fence_intent(effect: EffectStatus, projection: ProjectionStatus) -> bool:
    """Return True strictly for ``(COMMITTED, PUBLISHED)`` or ``(PROVEN_NO_EFFECT, NOT_PUBLISHED)``."""
    if type(effect) is not EffectStatus:
        raise ValidationError("invalid_effect_status", f"effect must be EffectStatus, got {type(effect).__name__}.")
    if type(projection) is not ProjectionStatus:
        raise ValidationError(
            "invalid_projection_status",
            f"projection must be ProjectionStatus, got {type(projection).__name__}.",
        )
    return (effect, projection) in _CLEARABLE_SCOPE_FENCE_STATES


__all__ = (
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
)
