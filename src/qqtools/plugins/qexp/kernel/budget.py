"""Non-overrunnable four-dimensional work budget, resource vectors, and obligation step contracts."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum

from .algebra import ProgressScope, WaitScope
from .errors import InvariantViolationError, ValidationError
from .ids import (
    Digest,
    Generation,
    OperationId,
    ProtocolBounds,
    ResourceVector,
    Revision,
    require_bounded_utf8,
    require_identifier,
    require_strict_bool,
    require_strict_int,
)


class ExhaustionReason(StrEnum):
    """First budget dimension that stopped work admission."""

    ITEMS = "items"
    OPERATIONS = "operations"
    BYTES = "bytes"
    DEADLINE = "deadline"


@dataclass(frozen=True, slots=True)
class WorkBudgetPolicy:
    """Environment-independent hard limits and batch-sizing bounds for one slice."""

    items_limit: int = 64
    operations_limit: int = 256
    bytes_limit: int = 256 * 1024
    soft_deadline_ms: int = 50
    minimum_batch_size: int = 1
    initial_batch_size: int = 4
    growth_observations: int = 3

    def __post_init__(self) -> None:
        items = require_strict_int(self.items_limit, "items_limit", min_value=1)
        require_strict_int(self.operations_limit, "operations_limit", min_value=1)
        require_strict_int(self.bytes_limit, "bytes_limit", min_value=1)
        require_strict_int(self.soft_deadline_ms, "soft_deadline_ms", min_value=1)
        minimum = require_strict_int(self.minimum_batch_size, "minimum_batch_size", min_value=1)
        initial = require_strict_int(self.initial_batch_size, "initial_batch_size", min_value=1)
        require_strict_int(self.growth_observations, "growth_observations", min_value=1)
        if minimum > initial:
            raise ValidationError(
                "invalid_batch_bounds",
                f"minimum_batch_size ({minimum}) must be <= initial_batch_size ({initial}).",
            )
        if initial > items:
            raise ValidationError(
                "invalid_batch_bounds",
                f"initial_batch_size ({initial}) must be <= items_limit ({items}).",
            )


@dataclass(frozen=True, slots=True)
class WorkBudgetState:
    """Immutable snapshot of a ``WorkBudget`` ledger's counters and deadline status."""

    items_consumed: int
    operations_consumed: int
    operations_reserved: int
    bytes_consumed: int
    bytes_reserved: int
    started_ns: int
    deadline_ns: int
    exhaustion_reason: ExhaustionReason | None
    deadline_overrun_ms: int

    def __post_init__(self) -> None:
        require_strict_int(self.items_consumed, "items_consumed", min_value=0)
        require_strict_int(self.operations_consumed, "operations_consumed", min_value=0)
        require_strict_int(self.operations_reserved, "operations_reserved", min_value=0)
        require_strict_int(self.bytes_consumed, "bytes_consumed", min_value=0)
        require_strict_int(self.bytes_reserved, "bytes_reserved", min_value=0)
        started = require_strict_int(self.started_ns, "started_ns")
        deadline = require_strict_int(self.deadline_ns, "deadline_ns")
        if deadline < started:
            raise ValidationError(
                "invalid_deadline",
                f"deadline_ns ({deadline}) must be >= started_ns ({started}).",
            )
        if self.exhaustion_reason is not None and type(self.exhaustion_reason) is not ExhaustionReason:
            raise ValidationError(
                "invalid_exhaustion_reason",
                "exhaustion_reason must be ExhaustionReason or None.",
            )
        require_strict_int(self.deadline_overrun_ms, "deadline_overrun_ms", min_value=0)


_RESERVATION_TOKEN = object()


class BudgetReservation:
    """Single-use conservation token representing reserved operations and bytes."""

    __slots__ = ("_budget", "_operations", "_bytes", "_active")

    def __init__(
        self,
        budget: WorkBudget,
        operations: int,
        bytes_amount: int,
        *,
        _token: object | None = None,
    ) -> None:
        if _token is not _RESERVATION_TOKEN:
            raise InvariantViolationError(
                "unissued_reservation",
                "BudgetReservation can only be issued by WorkBudget.reserve() or split().",
            )
        self._budget = budget
        self._operations = operations
        self._bytes = bytes_amount
        self._active = True

    def __copy__(self) -> BudgetReservation:
        raise InvariantViolationError(
            "reservation_not_copyable",
            "BudgetReservation cannot be copied.",
        )

    def __deepcopy__(self, memo: object) -> BudgetReservation:
        raise InvariantViolationError(
            "reservation_not_copyable",
            "BudgetReservation cannot be deep-copied.",
        )

    @property
    def operations(self) -> int:
        """Reserved operation count currently held by this token."""
        return self._operations

    @property
    def bytes(self) -> int:
        """Reserved byte count currently held by this token."""
        return self._bytes

    @property
    def active(self) -> bool:
        """Whether this reservation has not yet been committed or released."""
        return self._active

    def commit(self, *, actual_operations: int, actual_bytes: int = 0) -> None:
        """Commit actual consumption bounded by this reservation."""
        self._budget.commit(self, actual_operations=actual_operations, actual_bytes=actual_bytes)

    def release(self) -> None:
        """Release all remaining reserved budget back to the owning ledger."""
        self._budget.release(self)

    def __enter__(self) -> BudgetReservation:
        """Enter a scoped block that auto-releases remaining reserved budget on exit."""
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if not self._active:
            return
        if exc_type is None:
            self.release()
            return
        try:
            self.release()
        except Exception as cleanup_exc:
            if isinstance(exc, BaseException):
                exc.add_note(f"BudgetReservation.release() failed during unwind: {cleanup_exc!r}")


class WorkBudget:
    """Non-overrunnable invocation-level budget ledger with caller-injected monotonic clock."""

    __slots__ = (
        "_policy",
        "_clock_ns",
        "_state",
        "_live_reservations",
        "_first_overrun_used",
        "_parent",
        "_parent_reservations",
    )

    def __init__(
        self,
        policy: WorkBudgetPolicy,
        *,
        clock_ns: Callable[[], int],
        _parent: WorkBudget | None = None,
    ) -> None:
        if type(policy) is not WorkBudgetPolicy:
            raise ValidationError("invalid_budget_policy", "policy must be a WorkBudgetPolicy.")
        if not callable(clock_ns):
            raise ValidationError("invalid_clock", "clock_ns must be callable.")
        if _parent is not None and type(_parent) is not WorkBudget:
            raise ValidationError("invalid_parent_budget", "_parent must be a WorkBudget or None.")
        self._policy = policy
        self._clock_ns = clock_ns
        self._live_reservations: dict[int, BudgetReservation] = {}
        self._first_overrun_used = False
        self._parent = _parent
        self._parent_reservations: dict[int, BudgetReservation] = {}
        started_ns = self._now_ns()
        raw_deadline_ns = started_ns + policy.soft_deadline_ms * 1_000_000
        if _parent is not None:
            deadline_ns = max(started_ns, min(raw_deadline_ns, _parent._state.deadline_ns))
        else:
            deadline_ns = raw_deadline_ns
        self._state = WorkBudgetState(
            items_consumed=0,
            operations_consumed=0,
            operations_reserved=0,
            bytes_consumed=0,
            bytes_reserved=0,
            started_ns=started_ns,
            deadline_ns=deadline_ns,
            exhaustion_reason=None,
            deadline_overrun_ms=0,
        )

    def _now_ns(self) -> int:
        return require_strict_int(self._clock_ns(), "clock_ns()")

    @property
    def policy(self) -> WorkBudgetPolicy:
        """Return the immutable ``WorkBudgetPolicy`` governing this budget."""
        return self._policy

    def elapsed_ms(self) -> int:
        """Return pure read-only elapsed monotonic wall time in milliseconds."""
        return max(0, (self._now_ns() - self._state.started_ns) // 1_000_000)

    def remaining_ms(self) -> int:
        """Return pure read-only remaining monotonic wall time in milliseconds."""
        return max(0, (self._state.deadline_ns - self._now_ns()) // 1_000_000)

    def deadline_exceeded(self) -> bool:
        """Return pure read-only check whether current monotonic clock reached ``deadline_ns``."""
        return self._now_ns() >= self._state.deadline_ns

    def _has_activity(self) -> bool:
        state = self._state
        return bool(
            state.items_consumed
            or state.operations_consumed
            or state.operations_reserved
            or state.bytes_consumed
            or state.bytes_reserved
        )

    def _replace_state(
        self,
        *,
        items_consumed: int | None = None,
        operations_consumed: int | None = None,
        operations_reserved: int | None = None,
        bytes_consumed: int | None = None,
        bytes_reserved: int | None = None,
        exhaustion_reason: ExhaustionReason | None = None,
        deadline_overrun_ms: int | None = None,
    ) -> None:
        s = self._state
        self._state = WorkBudgetState(
            items_consumed=s.items_consumed if items_consumed is None else items_consumed,
            operations_consumed=s.operations_consumed if operations_consumed is None else operations_consumed,
            operations_reserved=s.operations_reserved if operations_reserved is None else operations_reserved,
            bytes_consumed=s.bytes_consumed if bytes_consumed is None else bytes_consumed,
            bytes_reserved=s.bytes_reserved if bytes_reserved is None else bytes_reserved,
            started_ns=s.started_ns,
            deadline_ns=s.deadline_ns,
            exhaustion_reason=s.exhaustion_reason if s.exhaustion_reason is not None else exhaustion_reason,
            deadline_overrun_ms=s.deadline_overrun_ms if deadline_overrun_ms is None else deadline_overrun_ms,
        )

    def _record_deadline_overrun(self, now_ns: int) -> None:
        s = self._state
        if now_ns <= s.deadline_ns:
            return
        overrun_ms = (now_ns - s.deadline_ns + 999_999) // 1_000_000
        new_overrun = max(s.deadline_overrun_ms, overrun_ms)
        self._replace_state(
            exhaustion_reason=ExhaustionReason.DEADLINE,
            deadline_overrun_ms=new_overrun,
        )

    def _issue_reservation(self, operations: int, bytes_amount: int) -> BudgetReservation:
        reservation = BudgetReservation(self, operations, bytes_amount, _token=_RESERVATION_TOKEN)
        self._live_reservations[id(reservation)] = reservation
        return reservation

    def _retire_reservation(self, reservation: BudgetReservation) -> None:
        self._live_reservations.pop(id(reservation), None)
        reservation._active = False

    def _validate_reservation(self, reservation: BudgetReservation) -> None:
        if type(reservation) is not BudgetReservation or reservation._budget is not self:
            raise InvariantViolationError(
                "foreign_reservation",
                "BudgetReservation does not belong to this WorkBudget.",
            )
        live = self._live_reservations.get(id(reservation))
        if live is not reservation:
            if not reservation._active:
                raise InvariantViolationError(
                    "reservation_inactive",
                    "BudgetReservation is no longer active.",
                )
            raise InvariantViolationError(
                "unissued_reservation",
                "BudgetReservation is not a live reservation issued by this WorkBudget.",
            )
        if not reservation._active:
            raise InvariantViolationError(
                "reservation_inactive",
                "BudgetReservation is no longer active.",
            )

    def _evaluate_admission(
        self,
        *,
        max_operations: int,
        max_bytes: int,
        allow_first_overrun: bool,
        record_state: bool,
    ) -> tuple[bool, bool]:
        ops = require_strict_int(max_operations, "max_operations", min_value=1)
        bts = require_strict_int(max_bytes, "max_bytes", min_value=0)
        first_ok = require_strict_bool(allow_first_overrun, "allow_first_overrun")

        s = self._state
        p = self._policy
        if s.items_consumed >= p.items_limit:
            if record_state:
                self._replace_state(exhaustion_reason=ExhaustionReason.ITEMS)
            return False, False
        if s.operations_consumed + s.operations_reserved + ops > p.operations_limit:
            if record_state:
                self._replace_state(exhaustion_reason=ExhaustionReason.OPERATIONS)
            return False, False
        if s.bytes_consumed + s.bytes_reserved + bts > p.bytes_limit:
            if record_state:
                self._replace_state(exhaustion_reason=ExhaustionReason.BYTES)
            return False, False

        now = self._now_ns()
        if now >= s.deadline_ns:
            if first_ok and not self._first_overrun_used and not self._has_activity():
                return True, True
            if record_state:
                overrun_ms = (now - s.deadline_ns + 999_999) // 1_000_000 if now > s.deadline_ns else 0
                self._replace_state(
                    exhaustion_reason=ExhaustionReason.DEADLINE,
                    deadline_overrun_ms=max(s.deadline_overrun_ms, overrun_ms),
                )
            return False, False
        return True, False

    def can_admit(
        self,
        *,
        max_operations: int = 1,
        max_bytes: int = 0,
        allow_first_overrun: bool = False,
    ) -> bool:
        """Pure read-only probe returning whether a step can be admitted."""
        admitted, _ = self._evaluate_admission(
            max_operations=max_operations,
            max_bytes=max_bytes,
            allow_first_overrun=allow_first_overrun,
            record_state=False,
        )
        if not admitted:
            return False
        if self._parent is not None:
            return self._parent.can_admit(
                max_operations=max_operations,
                max_bytes=max_bytes,
                allow_first_overrun=allow_first_overrun,
            )
        return True

    def remaining_items_and_operations(self) -> tuple[int, int]:
        """Return ``(remaining_items, remaining_operations)`` across the full budget ancestry."""
        cur: WorkBudget | None = self
        rem_items: int | None = None
        rem_ops: int | None = None
        while cur is not None:
            s = cur._state
            p = cur._policy
            cur_items = max(0, p.items_limit - s.items_consumed)
            cur_ops = max(0, p.operations_limit - s.operations_consumed - s.operations_reserved)
            rem_items = cur_items if rem_items is None else min(rem_items, cur_items)
            rem_ops = cur_ops if rem_ops is None else min(rem_ops, cur_ops)
            cur = cur._parent
        return (0 if rem_items is None else rem_items, 0 if rem_ops is None else rem_ops)

    def sub_budget(
        self,
        *,
        items_limit: int | None = None,
        operations_limit: int | None = None,
        bytes_limit: int | None = None,
        soft_deadline_ms: int | None = None,
    ) -> WorkBudget:
        """Create a child ``WorkBudget`` bounded by both its own caps and this parent ledger.

        Returns a genuine ``WorkBudget`` instance so delegated callers cannot escape
        parent limits across ``reserve``, ``split``, ``commit``, ``release``,
        ``consume_item``, or ``charge_unreserved``.
        """
        p = self._policy
        items = p.items_limit if items_limit is None else require_strict_int(items_limit, "items_limit", min_value=1)
        ops = (
            p.operations_limit
            if operations_limit is None
            else require_strict_int(operations_limit, "operations_limit", min_value=1)
        )
        bts = p.bytes_limit if bytes_limit is None else require_strict_int(bytes_limit, "bytes_limit", min_value=1)
        ms = (
            p.soft_deadline_ms
            if soft_deadline_ms is None
            else require_strict_int(soft_deadline_ms, "soft_deadline_ms", min_value=1)
        )
        capped_items = min(items, p.items_limit)
        capped_ops = min(ops, p.operations_limit)
        capped_bts = min(bts, p.bytes_limit)
        capped_ms = min(ms, p.soft_deadline_ms)
        child_policy = WorkBudgetPolicy(
            items_limit=capped_items,
            operations_limit=capped_ops,
            bytes_limit=capped_bts,
            soft_deadline_ms=capped_ms,
            minimum_batch_size=min(p.minimum_batch_size, capped_items),
            initial_batch_size=min(p.initial_batch_size, capped_items),
            growth_observations=p.growth_observations,
        )
        return WorkBudget(child_policy, clock_ns=self._clock_ns, _parent=self)

    def reserve(
        self,
        *,
        max_operations: int = 1,
        max_bytes: int = 0,
        allow_first_overrun: bool = False,
    ) -> BudgetReservation | None:
        """Reserve worst-case operations and bytes if admissible, else return ``None``."""
        admitted, used_first_overrun = self._evaluate_admission(
            max_operations=max_operations,
            max_bytes=max_bytes,
            allow_first_overrun=allow_first_overrun,
            record_state=True,
        )
        if not admitted:
            return None
        parent_res: BudgetReservation | None = None
        if self._parent is not None:
            parent_res = self._parent.reserve(
                max_operations=max_operations,
                max_bytes=max_bytes,
                allow_first_overrun=allow_first_overrun,
            )
            if parent_res is None:
                ps = self._parent._state
                self._replace_state(
                    exhaustion_reason=ps.exhaustion_reason,
                    deadline_overrun_ms=max(self._state.deadline_overrun_ms, ps.deadline_overrun_ms),
                )
                return None
        if used_first_overrun:
            self._first_overrun_used = True
        s = self._state
        self._replace_state(
            operations_reserved=s.operations_reserved + max_operations,
            bytes_reserved=s.bytes_reserved + max_bytes,
        )
        child_res = self._issue_reservation(max_operations, max_bytes)
        if parent_res is not None:
            self._parent_reservations[id(child_res)] = parent_res
        return child_res

    def split(
        self,
        reservation: BudgetReservation,
        *,
        operations: int,
        bytes_amount: int = 0,
    ) -> BudgetReservation:
        """Split part of an active reservation into an independently owned token.

        The caller owns the returned token separately; releasing or exiting the
        parent token's context releases only the parent's remaining budget.
        """
        self._validate_reservation(reservation)
        ops = require_strict_int(operations, "operations", min_value=1)
        bts = require_strict_int(bytes_amount, "bytes_amount", min_value=0)
        if ops >= reservation._operations:
            raise InvariantViolationError(
                "invalid_split_operations",
                "split must leave at least 1 operation in the parent reservation.",
            )
        if bts > reservation._bytes:
            raise InvariantViolationError(
                "invalid_split_bytes",
                "split bytes_amount must not exceed the parent reservation bytes.",
            )
        parent_child_res: BudgetReservation | None = None
        if self._parent is not None:
            parent_res = self._parent_reservations[id(reservation)]
            parent_child_res = self._parent.split(parent_res, operations=ops, bytes_amount=bts)
        reservation._operations -= ops
        reservation._bytes -= bts
        child_res = self._issue_reservation(ops, bts)
        if parent_child_res is not None:
            self._parent_reservations[id(child_res)] = parent_child_res
        return child_res

    def _commit_at(
        self,
        reservation: BudgetReservation,
        *,
        actual_operations: int,
        actual_bytes: int,
        now_ns: int,
    ) -> None:
        self._validate_reservation(reservation)
        ops = require_strict_int(actual_operations, "actual_operations")
        bts = require_strict_int(actual_bytes, "actual_bytes")
        if ops < 0 or ops > reservation._operations:
            raise InvariantViolationError(
                "actual_exceeds_reserved",
                f"actual_operations ({ops}) must be within [0, {reservation._operations}].",
            )
        if bts < 0 or bts > reservation._bytes:
            raise InvariantViolationError(
                "actual_bytes_exceed_reserved",
                f"actual_bytes ({bts}) must be within [0, {reservation._bytes}].",
            )
        if self._parent is not None:
            parent_res = self._parent_reservations[id(reservation)]
            self._parent._commit_at(parent_res, actual_operations=ops, actual_bytes=bts, now_ns=now_ns)
            self._parent_reservations.pop(id(reservation), None)
        s = self._state
        self._replace_state(
            operations_consumed=s.operations_consumed + ops,
            operations_reserved=s.operations_reserved - reservation._operations,
            bytes_consumed=s.bytes_consumed + bts,
            bytes_reserved=s.bytes_reserved - reservation._bytes,
        )
        self._retire_reservation(reservation)
        self._record_deadline_overrun(now_ns)

    def commit(
        self,
        reservation: BudgetReservation,
        *,
        actual_operations: int,
        actual_bytes: int = 0,
    ) -> None:
        """Commit actual usage bounded by ``reservation`` and return the unused remainder."""
        self._validate_reservation(reservation)
        ops = require_strict_int(actual_operations, "actual_operations")
        bts = require_strict_int(actual_bytes, "actual_bytes")
        if ops < 0 or ops > reservation._operations:
            raise InvariantViolationError(
                "actual_exceeds_reserved",
                f"actual_operations ({ops}) must be within [0, {reservation._operations}].",
            )
        if bts < 0 or bts > reservation._bytes:
            raise InvariantViolationError(
                "actual_bytes_exceed_reserved",
                f"actual_bytes ({bts}) must be within [0, {reservation._bytes}].",
            )
        now_ns = self._now_ns()
        self._commit_at(reservation, actual_operations=ops, actual_bytes=bts, now_ns=now_ns)

    def _release_at(self, reservation: BudgetReservation, *, now_ns: int) -> None:
        self._validate_reservation(reservation)
        if self._parent is not None:
            parent_res = self._parent_reservations[id(reservation)]
            self._parent._release_at(parent_res, now_ns=now_ns)
            self._parent_reservations.pop(id(reservation), None)
        s = self._state
        self._replace_state(
            operations_reserved=s.operations_reserved - reservation._operations,
            bytes_reserved=s.bytes_reserved - reservation._bytes,
        )
        self._retire_reservation(reservation)
        self._record_deadline_overrun(now_ns)

    def release(self, reservation: BudgetReservation) -> None:
        """Release an active reservation without charging any consumption."""
        self._validate_reservation(reservation)
        now_ns = self._now_ns()
        self._release_at(reservation, now_ns=now_ns)

    def consume_item(self) -> None:
        """Consume one semantic item, raising ``InvariantViolationError`` at the limit."""
        s = self._state
        if s.items_consumed >= self._policy.items_limit:
            self._replace_state(exhaustion_reason=ExhaustionReason.ITEMS)
            raise InvariantViolationError("items_limit_exceeded", "WorkBudget items_limit exceeded.")
        if self._parent is not None:
            try:
                self._parent.consume_item()
            except InvariantViolationError:
                self._replace_state(exhaustion_reason=self._parent._state.exhaustion_reason)
                raise
        self._replace_state(items_consumed=s.items_consumed + 1)

    def _charge_unreserved_at(self, *, operations: int, bytes_amount: int, now_ns: int) -> None:
        s = self._state
        p = self._policy
        if s.operations_consumed + s.operations_reserved + operations > p.operations_limit:
            self._replace_state(exhaustion_reason=ExhaustionReason.OPERATIONS)
            raise InvariantViolationError("operations_limit_exceeded", "WorkBudget operations_limit exceeded.")
        if s.bytes_consumed + s.bytes_reserved + bytes_amount > p.bytes_limit:
            self._replace_state(exhaustion_reason=ExhaustionReason.BYTES)
            raise InvariantViolationError("bytes_limit_exceeded", "WorkBudget bytes_limit exceeded.")
        if self._parent is not None:
            try:
                self._parent._charge_unreserved_at(operations=operations, bytes_amount=bytes_amount, now_ns=now_ns)
            except InvariantViolationError:
                ps = self._parent._state
                self._replace_state(
                    exhaustion_reason=ps.exhaustion_reason,
                    deadline_overrun_ms=max(s.deadline_overrun_ms, ps.deadline_overrun_ms),
                )
                raise
        self._replace_state(
            operations_consumed=s.operations_consumed + operations,
            bytes_consumed=s.bytes_consumed + bytes_amount,
        )
        self._record_deadline_overrun(now_ns)

    def charge_unreserved(self, *, operations: int = 0, bytes_amount: int = 0) -> None:
        """Charge unreserved operations and bytes against the remaining hard limits."""
        ops = require_strict_int(operations, "operations", min_value=0)
        bts = require_strict_int(bytes_amount, "bytes_amount", min_value=0)
        now_ns = self._now_ns()
        self._charge_unreserved_at(operations=ops, bytes_amount=bts, now_ns=now_ns)

    @contextmanager
    def admitted(
        self,
        *,
        max_operations: int,
        max_bytes: int = 0,
        charge: Callable[[], tuple[int, int]],
        allow_first_overrun: bool = False,
    ) -> Iterator[BudgetReservation | None]:
        """Reserve budget for a scoped block and auto-commit measured usage if still active."""
        reservation = self.reserve(
            max_operations=max_operations,
            max_bytes=max_bytes,
            allow_first_overrun=allow_first_overrun,
        )
        try:
            yield reservation
        finally:
            if reservation is not None and reservation._active:
                settled = False
                try:
                    measured = charge()
                    if type(measured) is not tuple or len(measured) != 2:
                        raise ValidationError(
                            "invalid_charge_result",
                            "charge() must return a (actual_operations, actual_bytes) 2-tuple.",
                        )
                    actual_ops, actual_bytes = measured
                    self.commit(reservation, actual_operations=actual_ops, actual_bytes=actual_bytes)
                    settled = True
                finally:
                    if not settled and reservation._active:
                        self.commit(
                            reservation,
                            actual_operations=reservation._operations,
                            actual_bytes=reservation._bytes,
                        )

    def snapshot(self) -> WorkBudgetState:
        """Return an immutable snapshot reflecting current counters and any deadline overrun."""
        s = self._state
        p = self._policy
        now = self._now_ns()
        overrun_ms = s.deadline_overrun_ms
        if now > s.deadline_ns:
            overrun_ms = max(overrun_ms, (now - s.deadline_ns + 999_999) // 1_000_000)
        reason = s.exhaustion_reason
        if reason is None:
            if s.items_consumed >= p.items_limit:
                reason = ExhaustionReason.ITEMS
            elif s.operations_consumed + s.operations_reserved >= p.operations_limit:
                reason = ExhaustionReason.OPERATIONS
            elif s.bytes_consumed + s.bytes_reserved >= p.bytes_limit:
                reason = ExhaustionReason.BYTES
            elif now >= s.deadline_ns:
                reason = ExhaustionReason.DEADLINE
        if self._parent is not None:
            parent_snap = self._parent.snapshot()
            overrun_ms = max(overrun_ms, parent_snap.deadline_overrun_ms)
            if reason is None and parent_snap.exhaustion_reason is not None:
                reason = parent_snap.exhaustion_reason
        return WorkBudgetState(
            items_consumed=s.items_consumed,
            operations_consumed=s.operations_consumed,
            operations_reserved=s.operations_reserved,
            bytes_consumed=s.bytes_consumed,
            bytes_reserved=s.bytes_reserved,
            started_ns=s.started_ns,
            deadline_ns=s.deadline_ns,
            exhaustion_reason=reason,
            deadline_overrun_ms=overrun_ms,
        )


class AdaptiveBatchSizer:
    """Conservatively adapts batch size between ``minimum_batch_size`` and ``items_limit``."""

    __slots__ = ("_policy", "_batch_size", "_estimated_record_ns", "_growth_streak")

    def __init__(self, policy: WorkBudgetPolicy | None = None) -> None:
        resolved = WorkBudgetPolicy() if policy is None else policy
        if type(resolved) is not WorkBudgetPolicy:
            raise ValidationError("invalid_budget_policy", "policy must be a WorkBudgetPolicy or None.")
        self._policy = resolved
        self._batch_size = resolved.initial_batch_size
        self._estimated_record_ns: int | None = None
        self._growth_streak = 0

    @property
    def policy(self) -> WorkBudgetPolicy:
        """Policy bounding batch sizing decisions."""
        return self._policy

    @property
    def batch_size(self) -> int:
        """Current recommended batch size."""
        return self._batch_size

    @property
    def estimated_record_ns(self) -> int | None:
        """Conservative EWMA estimate of per-record duration in nanoseconds."""
        return self._estimated_record_ns

    def observe(self, elapsed_ns: int) -> int:
        """Update batch size from one positive elapsed duration sample (in nanoseconds)."""
        elapsed = require_strict_int(elapsed_ns, "elapsed_ns", min_value=1)
        if self._estimated_record_ns is None:
            self._estimated_record_ns = elapsed
        else:
            average_ns = (3 * self._estimated_record_ns + elapsed + 3) // 4
            self._estimated_record_ns = max(average_ns, elapsed)

        deadline_ns = self._policy.soft_deadline_ms * 1_000_000
        target = max(
            self._policy.minimum_batch_size,
            min(self._policy.items_limit, deadline_ns // self._estimated_record_ns),
        )
        if target < self._batch_size:
            halved = max(self._policy.minimum_batch_size, self._batch_size // 2)
            self._batch_size = max(self._policy.minimum_batch_size, min(target, halved))
            self._growth_streak = 0
        elif target > self._batch_size:
            self._growth_streak += 1
            if self._growth_streak >= self._policy.growth_observations:
                self._batch_size = min(self._policy.items_limit, self._batch_size + 1)
                self._growth_streak = 0
        else:
            self._growth_streak = 0
        return self._batch_size


@dataclass(frozen=True, slots=True)
class ObligationKey:
    """CAS cursor and generation key for bounded obligation progression steps."""

    obligation_id: OperationId
    generation: Generation
    phase: str
    expected_cursor: str | None = None
    expected_cursor_digest: Digest | None = None
    expected_progress_rev: Revision | None = None

    def __post_init__(self) -> None:
        if type(self.obligation_id) is not OperationId:
            raise ValidationError("invalid_operation_id", "obligation_id must be an OperationId.")
        if type(self.generation) is not Generation:
            raise ValidationError("invalid_generation", "generation must be a Generation.")
        require_identifier(self.phase, "phase")
        if self.expected_cursor is not None:
            require_bounded_utf8(
                self.expected_cursor,
                "expected_cursor",
                max_bytes=ProtocolBounds.MAX_PATH_BYTES,
                allow_empty=True,
            )
        if self.expected_cursor_digest is not None and type(self.expected_cursor_digest) is not Digest:
            raise ValidationError(
                "invalid_digest",
                "expected_cursor_digest must be a Digest or None.",
            )
        if self.expected_progress_rev is not None and type(self.expected_progress_rev) is not Revision:
            raise ValidationError(
                "invalid_revision",
                "expected_progress_rev must be a Revision or None.",
            )


@dataclass(frozen=True, slots=True)
class ObligationStepResult:
    """Result envelope for one bounded obligation step enforcing tail-proof invariants."""

    key: ObligationKey
    next_cursor: str | None
    progress: ProgressScope
    wait: WaitScope
    more: bool
    budget: WorkBudgetState

    def __post_init__(self) -> None:
        if type(self.key) is not ObligationKey:
            raise ValidationError("invalid_obligation_key", "key must be an ObligationKey.")
        if self.next_cursor is not None:
            require_bounded_utf8(
                self.next_cursor,
                "next_cursor",
                max_bytes=ProtocolBounds.MAX_PATH_BYTES,
                allow_empty=True,
            )
        if type(self.progress) is not ProgressScope:
            raise ValidationError("invalid_progress_scope", "progress must be a ProgressScope.")
        if type(self.wait) is not WaitScope:
            raise ValidationError("invalid_wait_scope", "wait must be a WaitScope.")
        require_strict_bool(self.more, "more")
        if type(self.budget) is not WorkBudgetState:
            raise ValidationError("invalid_budget_state", "budget must be a WorkBudgetState.")
        if self.progress in {ProgressScope.OUTBOX_DRAINED, ProgressScope.OBLIGATION_COMPLETE} and self.more:
            raise InvariantViolationError(
                "invalid_tail_proof",
                f"{self.progress} requires more=False.",
            )


__all__ = (
    "AdaptiveBatchSizer",
    "BudgetReservation",
    "ExhaustionReason",
    "ObligationKey",
    "ObligationStepResult",
    "ResourceVector",
    "WorkBudget",
    "WorkBudgetPolicy",
    "WorkBudgetState",
)
