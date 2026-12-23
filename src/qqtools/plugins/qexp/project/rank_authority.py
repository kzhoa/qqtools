"""Monotonic dual-ended rank authority cell for ``qexp.project``.

Owns ``SharedRankAuthorityLockRank.RANK_AUTHORITY = 65`` (leaf lock: never
acquires ranks ``70..90`` while holding ``65``).
"""

from __future__ import annotations

import secrets
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import IntEnum
from typing import Any, Final

from ..kernel import (
    ConflictError,
    FailClosedError,
    Revision,
    TxId,
    ValidationError,
    VerifiedActor,
    format_utc_seconds,
    is_valid_utc_timestamp,
    require_strict_bool,
    require_strict_int,
)
from ..storage import (
    CellReadEmpty,
    CellReadIndeterminate,
    CellReadPresent,
    DurableStore,
    Lost,
    MutationFence,
    StagingArea,
    Unknown,
    VersionedCasCell,
    Won,
    fenced_mutations,
    require_mapping_exact_keys,
)
from .events import ProjectReasonCode, project_reason
from .format import FORMAT_VERSION
from .layout import RANK_AUTHORITY_MAX_BYTES, ProjectLayout
from .locks import ProjectLockManager

_EMPTY_UTC: Final[str] = "1970-01-01T00:00:00Z"
_PAYLOAD_KIND: Final[str] = "rank_authority"
_PAYLOAD_KEYS: Final[frozenset[str]] = frozenset(
    {"schema_format", "kind", "min_rank", "max_rank", "empty", "updated_at", "actor"}
)
_ACTOR_KEYS: Final[frozenset[str]] = frozenset({"principal", "machine_name", "runtime_id"})


class SharedRankAuthorityLockRank(IntEnum):
    """Shared lock rank owned exclusively by ``project/rank_authority.py``."""

    RANK_AUTHORITY = 65


def _require_type(value: object, expected: type[Any], name: str) -> None:
    if type(value) is not expected:
        raise ValidationError(f"invalid_{name}", f"{name} must be {expected.__name__}, got {type(value).__name__}.")


def _fail(code: str, msg: str, reason_code: ProjectReasonCode) -> FailClosedError:
    return FailClosedError(code, msg, reason=project_reason(reason_code))


@dataclass(frozen=True, slots=True)
class RankBounds:
    """Authoritative monotonic queue-rank bounds in ``scheduling/rank-authority/``."""

    min_rank: int
    max_rank: int
    rev: Revision
    updated_at: str
    empty: bool = False

    def __post_init__(self) -> None:
        require_strict_int(self.min_rank, "min_rank")
        require_strict_int(self.max_rank, "max_rank")
        _require_type(self.rev, Revision, "revision")
        require_strict_bool(self.empty, "empty")
        if not is_valid_utc_timestamp(self.updated_at):
            raise ValidationError("invalid_updated_at", f"updated_at must be strict UTC: {self.updated_at!r}.")
        if self.empty and (self.min_rank != 0 or self.max_rank != 0):
            raise ValidationError("invalid_rank_bounds", "Empty RankBounds must have min_rank=max_rank=0.")
        if not self.empty and self.min_rank > self.max_rank:
            raise ValidationError("invalid_rank_bounds", f"min_rank ({self.min_rank}) > max_rank ({self.max_rank}).")


@dataclass(frozen=True, slots=True)
class RankRange:
    """Contiguous allocated rank block ``[start, end]``."""

    start: int
    end: int
    count: int
    rev: Revision

    def __post_init__(self) -> None:
        require_strict_int(self.start, "start")
        require_strict_int(self.end, "end")
        require_strict_int(self.count, "count", min_value=1)
        _require_type(self.rev, Revision, "revision")
        if self.end - self.start + 1 != self.count:
            raise ValidationError(
                "invalid_rank_range", f"[{self.start}, {self.end}] does not match count {self.count}."
            )


def _empty_bounds() -> RankBounds:
    return RankBounds(min_rank=0, max_rank=0, rev=Revision(0), updated_at=_EMPTY_UTC, empty=True)


def _serialize_actor(actor: VerifiedActor | None) -> dict[str, str | None] | None:
    if actor is None:
        return None
    _require_type(actor, VerifiedActor, "actor")
    return {
        "principal": actor.principal.value,
        "machine_name": actor.machine_name.value,
        "runtime_id": None if actor.runtime_id is None else actor.runtime_id.value,
    }


def _decode_bounds(rev: int, payload: object) -> RankBounds:
    try:
        mapping = require_mapping_exact_keys(payload, _PAYLOAD_KEYS, record_type="rank_authority")
        fmt = require_strict_int(mapping["schema_format"], "schema_format")
        if fmt != FORMAT_VERSION or mapping["kind"] != _PAYLOAD_KIND:
            raise _fail(
                "corrupt_rank_authority",
                f"Unexpected rank_authority format={fmt!r} kind={mapping['kind']!r}.",
                ProjectReasonCode.SCHEMA_VERSION_MISMATCH,
            )
        if mapping["actor"] is not None:
            require_mapping_exact_keys(mapping["actor"], _ACTOR_KEYS, record_type="rank_authority_actor")
        return RankBounds(
            min_rank=mapping["min_rank"],  # type: ignore[arg-type]
            max_rank=mapping["max_rank"],  # type: ignore[arg-type]
            rev=Revision(rev),
            updated_at=mapping["updated_at"],  # type: ignore[arg-type]
            empty=mapping["empty"],  # type: ignore[arg-type]
        )
    except FailClosedError:
        raise
    except Exception as exc:
        raise _fail("corrupt_rank_authority", str(exc), ProjectReasonCode.INVARIANT_VIOLATION) from exc


class RankAuthorityStore:
    """CAS-backed monotonic rank allocator at ``layout.rank_authority_dir``."""

    def __init__(
        self,
        layout: ProjectLayout,
        *,
        storage: DurableStore,
        locks: ProjectLockManager | None = None,
        staging: StagingArea | None = None,
    ) -> None:
        _require_type(layout, ProjectLayout, "layout")
        if not isinstance(storage, DurableStore):
            raise ValidationError("invalid_storage", f"storage must be DurableStore, got {type(storage).__name__}.")
        self._layout: ProjectLayout = layout
        self._locks: ProjectLockManager = locks if locks is not None else ProjectLockManager(layout)
        self._staging: StagingArea = staging or StagingArea(layout.tmp_dir, "project", "rank-authority")
        self._cell: VersionedCasCell = VersionedCasCell(
            layout.rank_authority_dir,
            self._staging,
            max_bytes=RANK_AUTHORITY_MAX_BYTES,
            lock_key=self._locks.rank_authority_key(),
        )

    def _is_held(self, canonical_path: str) -> bool:
        return any(k.domain == "shared" and k.canonical_path == canonical_path for k, _ in self._locks.held_locks())

    @contextmanager
    def _locked(self, *, schema_exclusive: bool, take_rank: bool) -> Iterator[None]:
        schema_key, rank_key = self._locks.schema_key(), self._locks.rank_authority_key()
        with ExitStack() as stack:
            if take_rank and self._is_held(rank_key.canonical_path):
                self._locks.assert_held(schema_key, min_mode="exclusive" if schema_exclusive else "shared")
                self._locks.assert_held(rank_key, min_mode="exclusive")
                yield
                return
            if not self._is_held(schema_key.canonical_path):
                fn = self._locks.exclusive if schema_exclusive else self._locks.shared
                acq = stack.enter_context(fn(schema_key, create=False))
                if not acq.acquired:
                    msg = f"Cannot acquire schema lock ({acq.reason}): {schema_key.path}"
                    raise _fail("schema_lock_unavailable", msg, ProjectReasonCode.LOCK_CONTENDED)
            elif schema_exclusive:
                self._locks.assert_held(schema_key, min_mode="exclusive")
            if take_rank:
                stack.enter_context(self._locks.exclusive(rank_key, create=True))
            yield

    def _read_current(self, *, ensure_durable: bool) -> RankBounds | None:
        result = self._cell.read_latest(ensure_durable=ensure_durable)
        if isinstance(result, CellReadEmpty):
            return None
        if isinstance(result, CellReadIndeterminate):
            raise _fail("rank_authority_indeterminate", result.reason, ProjectReasonCode.TX_INDETERMINATE)
        assert isinstance(result, CellReadPresent)
        return _decode_bounds(result.snapshot.rev, result.snapshot.payload)

    def read_bounds(self, *, ensure_durable: bool = False) -> RankBounds:
        """Read current rank bounds under ``SCHEMA(10, SH, create=False)`` (read-only safe)."""
        require_strict_bool(ensure_durable, "ensure_durable")
        with self._locked(schema_exclusive=False, take_rank=False):
            cur = self._read_current(ensure_durable=ensure_durable)
            return _empty_bounds() if cur is None else cur

    def _publish_bounds(
        self, *, expected_rev: int, min_rank: int, max_rank: int, tx_id: TxId, actor: VerifiedActor | None
    ) -> RankBounds:
        updated_at = format_utc_seconds(datetime.now(timezone.utc))
        target_rev = expected_rev + 1
        payload: dict[str, Any] = {
            "schema_format": FORMAT_VERSION,
            "kind": _PAYLOAD_KIND,
            "min_rank": min_rank,
            "max_rank": max_rank,
            "empty": False,
            "updated_at": updated_at,
            "actor": _serialize_actor(actor),
        }
        outcome = self._cell.cas_publish(
            expected_rev,
            payload,
            tx_id=tx_id.value,
            commit_nonce=secrets.token_hex(16),
            causal_chain_verifier=lambda head_rev, _tx, nonce: self._cell.verify_hash_chain_membership(
                head_rev, target_rev, nonce
            ),
        )
        if isinstance(outcome, Won):
            return RankBounds(
                min_rank=min_rank, max_rank=max_rank, rev=Revision(outcome.proof.rev), updated_at=updated_at
            )
        if isinstance(outcome, Lost):
            raise ConflictError(
                "rank_authority_cas_lost",
                f"Lost rank authority CAS at rev {expected_rev} to winner rev {outcome.winner_rev}.",
                reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
            )
        assert isinstance(outcome, Unknown)
        raise _fail(
            "rank_authority_cas_unknown", f"{outcome.stage}: {outcome.reason}", ProjectReasonCode.TX_INDETERMINATE
        )

    def _allocate(
        self,
        count: int,
        *,
        direction: str,
        tx_id: TxId,
        actor: VerifiedActor | None,
        mutation_fence: MutationFence | None,
    ) -> RankRange:
        qty = require_strict_int(count, "count", min_value=1)
        _require_type(tx_id, TxId, "tx_id")
        with fenced_mutations(mutation_fence), self._locked(schema_exclusive=False, take_rank=True):
            cur = self._read_current(ensure_durable=True)
            exp_rev = 0 if cur is None else cur.rev.value
            if cur is None or cur.empty:
                start, end = (1, qty) if direction == "back" else (1 - qty, 0)
                new_min, new_max = start, end
            else:
                start, end = (
                    (cur.max_rank + 1, cur.max_rank + qty)
                    if direction == "back"
                    else (cur.min_rank - qty, cur.min_rank - 1)
                )
                new_min, new_max = min(cur.min_rank, start), max(cur.max_rank, end)
            pub = self._publish_bounds(
                expected_rev=exp_rev, min_rank=new_min, max_rank=new_max, tx_id=tx_id, actor=actor
            )
            return RankRange(start=start, end=end, count=qty, rev=pub.rev)

    def allocate_back(
        self,
        count: int,
        *,
        tx_id: TxId,
        actor: VerifiedActor | None = None,
        mutation_fence: MutationFence | None = None,
    ) -> RankRange:
        """Allocate ``count`` strictly increasing ranks above current ``max_rank``."""
        return self._allocate(count, direction="back", tx_id=tx_id, actor=actor, mutation_fence=mutation_fence)

    def allocate_front(
        self,
        count: int,
        *,
        tx_id: TxId,
        actor: VerifiedActor | None = None,
        mutation_fence: MutationFence | None = None,
    ) -> RankRange:
        """Allocate ``count`` contiguous ranks strictly below current ``min_rank``."""
        return self._allocate(count, direction="front", tx_id=tx_id, actor=actor, mutation_fence=mutation_fence)

    def repair_rank_authority(
        self,
        observed_ranks: Sequence[int],
        *,
        tx_id: TxId,
        actor: VerifiedActor | None = None,
        mutation_fence: MutationFence | None = None,
    ) -> RankBounds:
        """Widen rank bounds under ``SCHEMA(10, EX) -> RANK_AUTHORITY(65, EX)`` (never shrinks)."""
        _require_type(tx_id, TxId, "tx_id")
        if isinstance(observed_ranks, (str, bytes, bytearray)) or not isinstance(observed_ranks, Sequence):
            raise ValidationError("invalid_observed_ranks", "observed_ranks must be a sequence of strict ints.")
        ranks = tuple(require_strict_int(item, "observed_rank") for item in observed_ranks)
        with fenced_mutations(mutation_fence), self._locked(schema_exclusive=True, take_rank=True):
            cur = self._read_current(ensure_durable=True)
            candidates = list(ranks)
            if cur is not None and not cur.empty:
                candidates.extend((cur.min_rank, cur.max_rank))
            if not candidates:
                return _empty_bounds() if cur is None else cur
            new_min, new_max = min(candidates), max(candidates)
            if cur is not None and not cur.empty and (new_min, new_max) == (cur.min_rank, cur.max_rank):
                return cur
            exp_rev = 0 if cur is None else cur.rev.value
            return self._publish_bounds(
                expected_rev=exp_rev, min_rank=new_min, max_rank=new_max, tx_id=tx_id, actor=actor
            )


__all__ = ("RankAuthorityStore", "RankBounds", "RankRange", "SharedRankAuthorityLockRank")
