"""Pre-send durability gate and unforgeable single-use ``AdmitSend`` token for ``qexp.isolation``.

Ensures every operation contract with ``requires_send_gate=True`` (notably ``CommitClaim``)
completes a durable local commit before writing to a worker socket, and re-verifies the
live authority snapshot before minting a one-shot send capability.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Final

from ..kernel import (
    AcquisitionId,
    Epoch,
    ExpectedRevision,
    InstanceId,
    OperationId,
    QexpError,
    ReasonRef,
    RequestId,
    Revision,
    TxId,
)
from .contracts import OPERATION_CONTRACTS, BindingKey, IsolationReasonCode, PortRequest

_ADMIT_MINT_SENTINEL: Final[object] = object()


class SendGateError(QexpError):
    """Raised on invalid, forged, or mismatched ``CommitSendGate`` operations."""


class SendGateTokenReusedError(SendGateError):
    """Raised whenever an ``AdmitSend`` token is consumed more than once."""


def _require_exact(value: object, expected_type: type[Any], field_name: str) -> None:
    if type(value) is not expected_type:
        raise SendGateError(
            "invalid_send_gate_type",
            f"{field_name} must be {expected_type.__name__}, got {type(value).__name__}.",
        )


@dataclass(frozen=True, slots=True)
class PendingGateSpec:
    """Strongly typed durable gate preparation request handed to ``LocalCommitLane``."""

    acquisition_id: AcquisitionId
    expected_rev: ExpectedRevision
    tx_id: TxId
    request_id: RequestId
    executor_epoch: Epoch
    registry_revision: Revision
    binding_key: BindingKey
    owner_instance_id: InstanceId

    def __post_init__(self) -> None:
        _require_exact(self.acquisition_id, AcquisitionId, "PendingGateSpec.acquisition_id")
        _require_exact(self.expected_rev, ExpectedRevision, "PendingGateSpec.expected_rev")
        _require_exact(self.tx_id, TxId, "PendingGateSpec.tx_id")
        _require_exact(self.request_id, RequestId, "PendingGateSpec.request_id")
        _require_exact(self.executor_epoch, Epoch, "PendingGateSpec.executor_epoch")
        _require_exact(self.registry_revision, Revision, "PendingGateSpec.registry_revision")
        _require_exact(self.binding_key, BindingKey, "PendingGateSpec.binding_key")
        _require_exact(self.owner_instance_id, InstanceId, "PendingGateSpec.owner_instance_id")


@dataclass(frozen=True, slots=True)
class SendGateTicket:
    """Ticket assembled after ``LocalCommitLane`` durably commits ``MAY_HAVE_SENT``."""

    acquisition_id: AcquisitionId
    committed_rev: Revision
    tx_id: TxId
    request_id: RequestId
    executor_epoch: Epoch
    registry_revision: Revision
    binding_key: BindingKey
    op_id: OperationId
    owner_instance_id: InstanceId

    def __post_init__(self) -> None:
        _require_exact(self.acquisition_id, AcquisitionId, "SendGateTicket.acquisition_id")
        _require_exact(self.committed_rev, Revision, "SendGateTicket.committed_rev")
        _require_exact(self.tx_id, TxId, "SendGateTicket.tx_id")
        _require_exact(self.request_id, RequestId, "SendGateTicket.request_id")
        _require_exact(self.executor_epoch, Epoch, "SendGateTicket.executor_epoch")
        _require_exact(self.registry_revision, Revision, "SendGateTicket.registry_revision")
        _require_exact(self.binding_key, BindingKey, "SendGateTicket.binding_key")
        _require_exact(self.op_id, OperationId, "SendGateTicket.op_id")
        _require_exact(self.owner_instance_id, InstanceId, "SendGateTicket.owner_instance_id")


@dataclass(frozen=True, slots=True)
class AuthoritySnapshot:
    """Current live authority snapshot checked right before socket transmission."""

    owner_instance_id: InstanceId
    executor_epoch: Epoch
    registry_revision: Revision
    binding_key: BindingKey
    binding_enabled: bool

    def __post_init__(self) -> None:
        _require_exact(self.owner_instance_id, InstanceId, "AuthoritySnapshot.owner_instance_id")
        _require_exact(self.executor_epoch, Epoch, "AuthoritySnapshot.executor_epoch")
        _require_exact(self.registry_revision, Revision, "AuthoritySnapshot.registry_revision")
        _require_exact(self.binding_key, BindingKey, "AuthoritySnapshot.binding_key")
        _require_exact(self.binding_enabled, bool, "AuthoritySnapshot.binding_enabled")


class AdmitSend:
    """Unforgeable single-use capability token minted exclusively by ``CommitSendGate``."""

    __slots__ = ("_ticket", "_request_id", "_tx_id", "_executor_epoch", "_consumed")

    def __init__(
        self,
        *args: object,
        _mint_sentinel: object = None,
        ticket: SendGateTicket | None = None,
        **kwargs: object,
    ) -> None:
        if args or kwargs or _mint_sentinel is not _ADMIT_MINT_SENTINEL or type(ticket) is not SendGateTicket:
            raise SendGateError(
                "admit_send_forgery",
                "AdmitSend tokens can only be minted by CommitSendGate.verify_and_admit().",
            )
        self._ticket = ticket
        self._request_id = ticket.request_id
        self._tx_id = ticket.tx_id
        self._executor_epoch = ticket.executor_epoch
        self._consumed = False

    def __copy__(self) -> Any:
        raise SendGateError("admit_send_uncloneable", "AdmitSend tokens cannot be copied.")

    def __deepcopy__(self, memo: object) -> Any:
        raise SendGateError("admit_send_uncloneable", "AdmitSend tokens cannot be deep-copied.")

    def __reduce__(self) -> Any:
        raise SendGateError("admit_send_uncloneable", "AdmitSend tokens cannot be serialized.")

    @property
    def ticket(self) -> SendGateTicket:
        """Return the bound ``SendGateTicket``."""
        return self._ticket

    @property
    def request_id(self) -> RequestId:
        """Return the bound ``RequestId``."""
        return self._request_id

    @property
    def tx_id(self) -> TxId:
        """Return the bound ``TxId``."""
        return self._tx_id

    @property
    def executor_epoch(self) -> Epoch:
        """Return the bound executor ``Epoch``."""
        return self._executor_epoch

    @property
    def consumed(self) -> bool:
        """Return True once ``consume()`` has been called."""
        return self._consumed

    def consume(
        self,
        *,
        request_id: RequestId,
        tx_id: TxId,
        executor_epoch: Epoch,
    ) -> SendGateTicket:
        """Consume this token once and verify its bound ``(request_id, tx_id, executor_epoch)``."""
        if self._consumed:
            raise SendGateTokenReusedError(
                "send_gate_token_reused",
                "AdmitSend token has already been consumed.",
                reason=IsolationReasonCode.COMMIT_SEND_GATE_STALE.to_ref(),
            )
        self._consumed = True
        if (
            type(request_id) is not RequestId
            or request_id != self._request_id
            or type(tx_id) is not TxId
            or tx_id != self._tx_id
            or type(executor_epoch) is not Epoch
            or executor_epoch != self._executor_epoch
        ):
            raise SendGateError(
                "admit_send_mismatch",
                "AdmitSend token identity does not match (request_id, tx_id, executor_epoch).",
                reason=IsolationReasonCode.COMMIT_SEND_GATE_STALE.to_ref(),
            )
        return self._ticket


@dataclass(frozen=True, slots=True)
class StaleGateCompletion:
    """Returned when a late ``SendGateTicket`` fails live authority re-verification."""

    acquisition_id: AcquisitionId
    tx_id: TxId
    request_id: RequestId
    reason: ReasonRef = field(default_factory=IsolationReasonCode.COMMIT_SEND_GATE_STALE.to_ref)
    must_reconcile_tx: bool = True
    detail: str = ""


GateDecision = AdmitSend | StaleGateCompletion


class CommitSendGate:
    """Coordinates pre-send durable gate preparation and live authority re-verification."""

    def prepare_gate_spec(
        self,
        request: PortRequest[Any],
        *,
        acquisition_id: AcquisitionId,
        expected_rev: ExpectedRevision,
        executor_epoch: Epoch,
        owner_instance_id: InstanceId,
    ) -> PendingGateSpec:
        """Build a ``PendingGateSpec`` for an operation whose contract requires the send gate."""
        if not isinstance(request, PortRequest):
            raise SendGateError(
                "invalid_port_request",
                f"request must be PortRequest, got {type(request).__name__}.",
            )
        contract = OPERATION_CONTRACTS.get(request.operation_kind)
        if contract is None or not contract.requires_send_gate:
            raise SendGateError(
                "send_gate_not_required",
                f"Operation {request.operation_kind!r} does not require CommitSendGate.",
            )
        return PendingGateSpec(
            acquisition_id=acquisition_id,
            expected_rev=expected_rev,
            tx_id=request.tx_id,
            request_id=request.request_id,
            executor_epoch=executor_epoch,
            registry_revision=request.registry_revision,
            binding_key=request.binding_key,
            owner_instance_id=owner_instance_id,
        )

    def verify_and_admit(
        self,
        ticket: SendGateTicket,
        current: AuthoritySnapshot,
        request: PortRequest[Any],
    ) -> GateDecision:
        """Re-verify ``ticket`` against ``current`` and ``request`` before minting ``AdmitSend``."""
        _require_exact(ticket, SendGateTicket, "ticket")
        _require_exact(current, AuthoritySnapshot, "current")
        if not isinstance(request, PortRequest):
            raise SendGateError(
                "invalid_port_request",
                f"request must be PortRequest, got {type(request).__name__}.",
            )

        stale_detail = _find_stale_reason(ticket, current, request)
        if stale_detail is not None:
            return StaleGateCompletion(
                acquisition_id=ticket.acquisition_id,
                tx_id=ticket.tx_id,
                request_id=ticket.request_id,
                reason=IsolationReasonCode.COMMIT_SEND_GATE_STALE.to_ref(),
                must_reconcile_tx=True,
                detail=stale_detail,
            )
        return AdmitSend(_mint_sentinel=_ADMIT_MINT_SENTINEL, ticket=ticket)


def _find_stale_reason(
    ticket: SendGateTicket,
    current: AuthoritySnapshot,
    request: PortRequest[Any],
) -> str | None:
    contract = OPERATION_CONTRACTS.get(request.operation_kind)
    if contract is None or not contract.requires_send_gate:
        return f"operation {request.operation_kind!r} does not require send gate"
    if not current.binding_enabled:
        return "binding is disabled in current authority snapshot"
    if ticket.owner_instance_id != current.owner_instance_id:
        return "owner_instance_id changed"
    if ticket.executor_epoch != current.executor_epoch:
        return "executor_epoch changed"
    if ticket.registry_revision != current.registry_revision or current.registry_revision != request.registry_revision:
        return "registry_revision mismatch"
    if ticket.binding_key != current.binding_key or current.binding_key != request.binding_key:
        return "binding_key mismatch"
    if ticket.request_id != request.request_id:
        return "request_id mismatch"
    if ticket.tx_id != request.tx_id:
        return "tx_id mismatch"
    return None


__all__ = (
    "AdmitSend",
    "AuthoritySnapshot",
    "CommitSendGate",
    "GateDecision",
    "PendingGateSpec",
    "SendGateError",
    "SendGateTicket",
    "SendGateTokenReusedError",
    "StaleGateCompletion",
)
