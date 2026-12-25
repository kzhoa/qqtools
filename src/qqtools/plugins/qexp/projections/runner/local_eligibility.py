"""Local maintenance eligibility and FIFO fair rotation store.

Owns ``LocalMaintenanceEligibilityLockRank.MAINTENANCE_LOCAL_ELIGIBILITY = 80``.
Never nests with any shared lock or other local lock; enforces ``merge_seq`` CAS
so stale worker reports cannot resurrect cleared blockers or peer deferrals.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import IntEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

from ... import kernel
from ... import storage as _storage
from ...project.obligations import _admits_settlement_io, _items_only_exhausted
from .. import coverage as _cov

PEER_LOCAL_RECHECK_SECONDS: Final[float] = 15.0
LOCAL_BLOCKER_RECHECK_SECONDS: Final[float] = 5.0
ELIGIBILITY_MAX_BYTES: Final[int] = 1_048_576
ELIGIBILITY_LAZY_VERIFY_BATCH: Final[int] = 16
ELIGIBILITY_SCHEMA_VERSION: Final[int] = 1

_ENTRY_KEYS: Final = frozenset(
    "obligation_id wait_scope defer_until recorded_at last_verified_at local_cleanup_revision reason".split()
)
_SNAPSHOT_KEYS: Final = frozenset(
    "schema_version project_key merge_seq entries local_order verify_cursor updated_at".split()
)
_REASON_KEYS: Final = frozenset({"namespace", "code"})
_PASSTHROUGH = (
    _storage.IoBoundaryViolationError,
    _storage.ReadOnlyViolationError,
    _storage.SymlinkRejectedError,
    _storage.InvalidFileTypeError,
    _storage.LockOrderViolationError,
)


class LocalMaintenanceEligibilityLockRank(IntEnum):
    """Local lock rank owned exclusively by ``projections/runner/local_eligibility.py``."""

    MAINTENANCE_LOCAL_ELIGIBILITY = 80


def local_eligibility_lock_path(runtime_root: Path) -> Path:
    """Return ``<runtime_root>/locks/maintenance-local-eligibility.lock``."""
    return Path(runtime_root) / "locks" / "maintenance-local-eligibility.lock"


def local_eligibility_lock_key(runtime_root: Path, *, lock_path: Path | None = None) -> _storage.LockKey:
    """Build the ``LOCAL:80 MAINTENANCE_LOCAL_ELIGIBILITY`` ``LockKey``."""
    path = local_eligibility_lock_path(runtime_root) if lock_path is None else Path(lock_path)
    return _storage.LockKey("local", int(LocalMaintenanceEligibilityLockRank.MAINTENANCE_LOCAL_ELIGIBILITY), path)


_RECHECK_SECONDS: Final[dict[kernel.WaitScope, float]] = {
    kernel.WaitScope.PEER_LOCAL: PEER_LOCAL_RECHECK_SECONDS,
    kernel.WaitScope.LOCAL_BLOCKER: LOCAL_BLOCKER_RECHECK_SECONDS,
}


def recheck_interval_for_wait_scope(wait_scope: kernel.WaitScope) -> float | None:
    """Return fixed recheck seconds for ``PEER_LOCAL`` (15 s) or ``LOCAL_BLOCKER`` (5 s)."""
    return _RECHECK_SECONDS.get(wait_scope)


def _chk_text(raw: object, name: str, max_bytes: int, bad: str = "\x00") -> str:
    text = kernel.require_bounded_utf8(raw, name, max_bytes=max_bytes, allow_empty=False)
    if (name == "project_key" and text in {".", ".."}) or any(c in text for c in bad):
        raise kernel.ValidationError(f"invalid_{name}", f"Unsafe {name}: {raw!r}.")
    return text


def _req_utc(dt: datetime | None, name: str) -> datetime:
    if type(dt) is not datetime or dt.tzinfo is not timezone.utc:
        raise kernel.ValidationError(f"invalid_{name}", f"{name} must be a UTC-aware datetime.")
    return dt


def _fmt_utc(dt: datetime) -> str:
    return kernel.format_utc_seconds(dt) if dt.microsecond == 0 else f"{dt:%Y-%m-%dT%H:%M:%S.%f}Z"


def _fail_unavailable(code: str, msg: str) -> kernel.FailClosedError:
    return kernel.FailClosedError(code, msg, reason=_cov.ProjectionReasonCode.INDEX_UNAVAILABLE.to_ref())


def _decode_reason(raw: object) -> kernel.ReasonRef | None:
    if raw is None:
        return None
    p = _storage.require_mapping_exact_keys(raw, _REASON_KEYS, record_type="eligibility_reason")
    return kernel.ReasonRef(namespace=p["namespace"], code=p["code"])


@dataclass(frozen=True, slots=True)
class LocalEligibilityEntry:
    """Single deferred obligation record persisted in the local eligibility store."""

    obligation_id: str
    wait_scope: kernel.WaitScope
    defer_until: str
    recorded_at: str
    last_verified_at: str | None = None
    local_cleanup_revision: int | None = None
    reason: kernel.ReasonRef | None = None

    def __post_init__(self) -> None:
        _chk_text(self.obligation_id, "obligation_id", 256)
        if type(self.wait_scope) is not kernel.WaitScope or self.wait_scope not in _RECHECK_SECONDS:
            raise kernel.ValidationError("invalid_wait_scope", f"Invalid deferral scope: {self.wait_scope!r}.")
        if type(self.defer_until) is not str or type(self.recorded_at) is not str:
            raise kernel.ValidationError("invalid_timestamp", "defer_until and recorded_at must be UTC strings.")
        for ts in (self.defer_until, self.recorded_at, self.last_verified_at):
            if ts is not None:
                kernel.parse_utc_strict(ts)
        if self.local_cleanup_revision is not None:
            kernel.require_strict_int(self.local_cleanup_revision, "local_cleanup_revision", min_value=0)
        if self.reason is not None and type(self.reason) is not kernel.ReasonRef:
            raise kernel.ValidationError("invalid_reason", "reason must be a ReasonRef or None.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "obligation_id": self.obligation_id,
            "wait_scope": self.wait_scope.value,
            "defer_until": self.defer_until,
            "recorded_at": self.recorded_at,
            "last_verified_at": self.last_verified_at,
            "local_cleanup_revision": self.local_cleanup_revision,
            "reason": None if self.reason is None else {"namespace": self.reason.namespace, "code": self.reason.code},
        }

    @classmethod
    def from_dict(cls, data: object) -> LocalEligibilityEntry:
        p = _storage.require_mapping_exact_keys(data, _ENTRY_KEYS, record_type="local_eligibility_entry")
        return cls(
            p["obligation_id"],
            kernel.WaitScope(p["wait_scope"]),
            p["defer_until"],
            p["recorded_at"],
            p["last_verified_at"],
            p["local_cleanup_revision"],
            _decode_reason(p["reason"]),
        )


@dataclass(frozen=True, slots=True)
class LocalEligibilitySnapshot:
    """Immutable view of local maintenance eligibility state and ``merge_seq``."""

    project_key: str
    merge_seq: int
    entries: Mapping[str, LocalEligibilityEntry]
    local_order: tuple[str, ...]
    verify_cursor: int = 0
    updated_at: str | None = None
    schema_version: int = ELIGIBILITY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if kernel.require_strict_int(self.schema_version, "schema_version") != ELIGIBILITY_SCHEMA_VERSION:
            raise kernel.ValidationError("unsupported_eligibility_schema", f"Bad version: {self.schema_version}.")
        _chk_text(self.project_key, "project_key", 128, "/\\\x00")
        kernel.require_strict_int(self.merge_seq, "merge_seq", min_value=0)
        kernel.require_strict_int(self.verify_cursor, "verify_cursor", min_value=0)
        if not isinstance(self.entries, Mapping):
            raise kernel.ValidationError("invalid_entries", "entries must be a mapping.")
        copied: dict[str, LocalEligibilityEntry] = {}
        for key, entry in sorted(self.entries.items()):
            _chk_text(key, "obligation_id", 256)
            if type(entry) is not LocalEligibilityEntry or entry.obligation_id != key:
                raise kernel.ValidationError("invalid_entries", f"Entry mismatch for {key!r}.")
            copied[key] = entry
        object.__setattr__(self, "entries", MappingProxyType(copied))
        if type(self.local_order) is not tuple:
            raise kernel.ValidationError("invalid_local_order", "local_order must be a tuple of str.")
        seen: set[str] = set()
        for oid in self.local_order:
            _chk_text(oid, "obligation_id", 256)
            if oid in seen:
                raise kernel.ValidationError("duplicate_local_order", f"Duplicate obligation_id {oid!r}.")
            seen.add(oid)
        if self.updated_at is not None:
            kernel.parse_utc_strict(self.updated_at)

    def active_deferrals(self, now_utc: datetime) -> dict[str, datetime]:
        """Return ``{obligation_id: defer_until}`` for deferrals still active at ``now_utc``."""
        now_dt = _req_utc(now_utc, "now_utc")
        return {
            oid: due
            for oid, entry in self.entries.items()
            if (due := kernel.parse_utc_strict(entry.defer_until)) > now_dt
        }

    def project_local_order(self) -> tuple[tuple[int, str | None], ...]:
        """Format ``local_order`` for ``ProjectStore.select_due_obligation(local_order=...)``."""
        return tuple((idx, oid) for idx, oid in enumerate(self.local_order))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "project_key": self.project_key,
            "merge_seq": self.merge_seq,
            "entries": {oid: entry.to_dict() for oid, entry in self.entries.items()},
            "local_order": list(self.local_order),
            "verify_cursor": self.verify_cursor,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: object) -> LocalEligibilitySnapshot:
        p = _storage.require_mapping_exact_keys(data, _SNAPSHOT_KEYS, record_type="local_eligibility_snapshot")
        if type(p["entries"]) is not dict or type(p["local_order"]) is not list:
            raise kernel.ValidationError("invalid_eligibility_snapshot", "entries must be dict and local_order list.")
        return cls(
            project_key=p["project_key"],
            merge_seq=p["merge_seq"],
            entries={k: LocalEligibilityEntry.from_dict(v) for k, v in p["entries"].items()},
            local_order=tuple(p["local_order"]),
            verify_cursor=p["verify_cursor"],
            updated_at=p["updated_at"],
            schema_version=p["schema_version"],
        )


@dataclass(frozen=True, slots=True)
class EligibilityMergeResult:
    """Outcome of a ``merge_seq`` CAS merge or lazy verification pass."""

    applied: bool
    conflict: bool
    merge_seq: int
    snapshot: LocalEligibilitySnapshot
    verified_count: int = 0
    evicted_count: int = 0
    reason: kernel.ReasonRef | None = None


def _empty_snapshot(project_key: str) -> LocalEligibilitySnapshot:
    return LocalEligibilitySnapshot(project_key=project_key, merge_seq=0, entries={}, local_order=())


def _drop_oid(entries: dict[str, LocalEligibilityEntry], order: list[str], oid: str) -> None:
    entries.pop(oid, None)
    order[:] = [item for item in order if item != oid]


def _run_lazy_verify_pass(
    entries: dict[str, LocalEligibilityEntry],
    order: list[str],
    verify_cursor: int,
    now_str: str,
    batch_limit: int,
    verify_entry: Callable[[LocalEligibilityEntry], bool] | None,
    max_verify: int | None,
) -> tuple[int, int, int]:
    if verify_entry is None or not entries:
        return 0, 0, 0 if not entries else verify_cursor % len(entries)
    limit = batch_limit if max_verify is None else min(max_verify, batch_limit)
    limit = kernel.require_strict_int(limit, "max_verify", min_value=0)
    if limit == 0:
        return 0, 0, verify_cursor % len(entries)
    keys = sorted(entries)
    start = verify_cursor % len(keys)
    count = min(limit, len(keys))
    next_key = keys[(start + count) % len(keys)] if count < len(keys) else None
    evicted = 0
    for offset in range(count):
        oid = keys[(start + offset) % len(keys)]
        entry = entries[oid]
        if not verify_entry(entry):
            _drop_oid(entries, order, oid)
            evicted += 1
        else:
            entries[oid] = LocalEligibilityEntry(
                oid,
                entry.wait_scope,
                entry.defer_until,
                entry.recorded_at,
                now_str,
                entry.local_cleanup_revision,
                entry.reason,
            )
    next_cursor = sorted(entries).index(next_key) if (next_key is not None and entries) else 0
    return count, evicted, next_cursor


class LocalEligibilityStore:
    """Single-lock (``LOCAL:80``) bounded local maintenance eligibility and FIFO store."""

    def __init__(
        self,
        runtime_root: Path | str,
        *,
        project_key: str,
        locks: _storage.LockHierarchy | None = None,
        durable: _storage.DurableStore | None = None,
        file_path: Path | None = None,
        lock_path: Path | None = None,
        max_bytes: int = ELIGIBILITY_MAX_BYTES,
        lazy_verify_batch: int = ELIGIBILITY_LAZY_VERIFY_BATCH,
    ) -> None:
        self._runtime_root = Path(runtime_root)
        self._project_key = _chk_text(project_key, "project_key", 128, "/\\\x00")
        self._locks = locks or _storage.LockHierarchy()
        self._durable = durable or _storage.DurableStore()
        default_file = self._runtime_root / "maintenance-cursors" / f"outbox-eligibility-{self._project_key}.json"
        self.file_path = default_file if file_path is None else Path(file_path)
        self.lock_key = local_eligibility_lock_key(self._runtime_root, lock_path=lock_path)
        self.max_bytes = kernel.require_strict_int(max_bytes, "max_bytes", min_value=256)
        if self.max_bytes > ELIGIBILITY_MAX_BYTES:
            raise kernel.ValidationError("invalid_max_bytes", f"max_bytes exceeds {ELIGIBILITY_MAX_BYTES}.")
        self.lazy_verify_batch = kernel.require_strict_int(lazy_verify_batch, "lazy_verify_batch", min_value=1)

    def _check_budget(self, budget: kernel.WorkBudget | None) -> kernel.WorkBudget | None:
        if budget is not None and type(budget) is not kernel.WorkBudget:
            raise kernel.ValidationError("invalid_budget", "budget must be a WorkBudget or None.")
        return budget

    def _read_unlocked(
        self,
        *,
        budget: kernel.WorkBudget | None = None,
        ignore_items_limit: bool = False,
    ) -> LocalEligibilitySnapshot:
        charge_unreserved = False
        res: kernel.BudgetReservation | None = None
        if budget is not None:
            if ignore_items_limit and _items_only_exhausted(budget):
                if not _admits_settlement_io(budget, max_operations=1, max_bytes=0):
                    raise _fail_unavailable(
                        "local_eligibility_budget_exhausted", "WorkBudget exhausted before eligibility read."
                    )
                charge_unreserved = True
            else:
                res = budget.reserve(max_operations=1, max_bytes=0)
                if res is None:
                    raise _fail_unavailable(
                        "local_eligibility_budget_exhausted", "WorkBudget exhausted before eligibility read."
                    )
        with ExitStack() as stack:
            if res is not None:
                stack.enter_context(res)
            actual_file_bytes: int | None = None
            if budget is not None:
                try:
                    actual_file_bytes = os.lstat(self.file_path).st_size
                except FileNotFoundError:
                    if res is not None:
                        res.commit(actual_operations=1, actual_bytes=0)
                    elif charge_unreserved:
                        budget.charge_unreserved(operations=1, bytes_amount=0)
                    return _empty_snapshot(self._project_key)
                except OSError:
                    actual_file_bytes = None
                needed_bytes = self.max_bytes if actual_file_bytes is None else min(self.max_bytes, actual_file_bytes)
                if not _admits_settlement_io(budget, max_operations=0, max_bytes=needed_bytes):
                    if res is not None:
                        res.commit(actual_operations=1, actual_bytes=0)
                    elif charge_unreserved:
                        budget.charge_unreserved(operations=1, bytes_amount=0)
                    raise _fail_unavailable(
                        "local_eligibility_budget_exhausted", "WorkBudget exhausted before eligibility read."
                    )
            try:
                raw = self._durable.read_json_limited(
                    self.file_path, max_bytes=self.max_bytes, record_type="local_eligibility_snapshot"
                )
            except FileNotFoundError:
                if res is not None:
                    res.commit(actual_operations=1, actual_bytes=0)
                elif charge_unreserved and budget is not None:
                    budget.charge_unreserved(operations=1, bytes_amount=0)
                return _empty_snapshot(self._project_key)
            except _PASSTHROUGH:
                if res is not None:
                    res.commit(actual_operations=1, actual_bytes=0)
                elif charge_unreserved and budget is not None:
                    budget.charge_unreserved(operations=1, bytes_amount=0)
                raise
            except (_storage.StorageError, OSError) as exc:
                if res is not None:
                    res.commit(actual_operations=1, actual_bytes=0)
                elif charge_unreserved and budget is not None:
                    budget.charge_unreserved(operations=1, bytes_amount=0)
                raise _fail_unavailable("corrupt_local_eligibility", str(exc)) from exc
            committed_bytes = actual_file_bytes if actual_file_bytes is not None else _storage.encoded_json_size(raw)
            if res is not None:
                res.commit(actual_operations=1, actual_bytes=0)
                if committed_bytes > 0:
                    budget.charge_unreserved(operations=0, bytes_amount=committed_bytes)
            elif charge_unreserved and budget is not None:
                budget.charge_unreserved(operations=1, bytes_amount=committed_bytes)
        try:
            snap = LocalEligibilitySnapshot.from_dict(raw)
        except (_storage.StrictJsonError, kernel.ValidationError, ValueError, TypeError) as exc:
            raise kernel.FailClosedError(
                "corrupt_local_eligibility", str(exc), reason=_cov.ProjectionReasonCode.DIGEST_MISMATCH.to_ref()
            ) from exc
        if snap.project_key != self._project_key:
            msg = f"Expected project_key {self._project_key!r}, got {snap.project_key!r}."
            raise kernel.FailClosedError(
                "local_eligibility_project_mismatch", msg, reason=_cov.ProjectionReasonCode.DIGEST_MISMATCH.to_ref()
            )
        return snap

    def _bound_snapshot(
        self,
        merge_seq: int,
        entries: dict[str, LocalEligibilityEntry],
        order: list[str],
        verify_cursor: int,
        now_dt: datetime,
        now_str: str,
    ) -> tuple[LocalEligibilitySnapshot, int]:
        evicted = 0

        def _build() -> LocalEligibilitySnapshot:
            cursor = 0 if not entries else verify_cursor % len(entries)
            return LocalEligibilitySnapshot(self._project_key, merge_seq, entries, tuple(order), cursor, now_str)

        snap = _build()
        if _storage.encoded_json_size(snap.to_dict()) <= self.max_bytes:
            return snap, evicted
        expired = sorted(
            (oid for oid, e in entries.items() if kernel.parse_utc_strict(e.defer_until) <= now_dt),
            key=lambda oid: entries[oid].defer_until,
        )
        for oid in expired:
            _drop_oid(entries, order, oid)
            evicted += 1
            snap = _build()
            if _storage.encoded_json_size(snap.to_dict()) <= self.max_bytes:
                return snap, evicted
        while _storage.encoded_json_size(snap.to_dict()) > self.max_bytes:
            untracked = [oid for oid in order if oid not in entries]
            if untracked:
                order.remove(untracked[0])
            elif entries:
                oldest = min(entries.values(), key=lambda e: (e.recorded_at, e.obligation_id))
                _drop_oid(entries, order, oldest.obligation_id)
            else:
                break
            evicted += 1
            snap = _build()
        if _storage.encoded_json_size(snap.to_dict()) > self.max_bytes:
            raise _fail_unavailable("local_eligibility_size_exceeded", f"Exceeds max_bytes ({self.max_bytes}).")
        return snap, evicted

    def _mutate(
        self,
        *,
        expected_merge_seq: int | None,
        now_utc: datetime,
        verify_entry: Callable[[LocalEligibilityEntry], bool] | None,
        max_verify: int | None,
        apply_fn: Callable[[dict[str, LocalEligibilityEntry], list[str], str], None] | None = None,
        budget: kernel.WorkBudget | None = None,
    ) -> EligibilityMergeResult:
        checked_budget = self._check_budget(budget)
        now_dt = _req_utc(now_utc, "now_utc")
        now_str = _fmt_utc(now_dt)
        self._locks.assert_stack_empty()
        with self._locks.exclusive(self.lock_key, blocking=True, create=True) as acq:
            if not acq.acquired:
                raise _fail_unavailable("local_eligibility_lock_unavailable", f"Lock unavailable: {acq.reason}")
            current = self._read_unlocked(budget=checked_budget, ignore_items_limit=True)
            if expected_merge_seq is not None and expected_merge_seq != current.merge_seq:
                return EligibilityMergeResult(
                    False, True, current.merge_seq, current, reason=_cov.ProjectionReasonCode.VECTOR_CHANGED.to_ref()
                )
            entries = dict(current.entries)
            order = list(current.local_order)
            if apply_fn is not None:
                apply_fn(entries, order, now_str)
            verified, v_evicted, next_cursor = _run_lazy_verify_pass(
                entries, order, current.verify_cursor, now_str, self.lazy_verify_batch, verify_entry, max_verify
            )
            updated, b_evicted = self._bound_snapshot(
                current.merge_seq + 1, entries, order, next_cursor, now_dt, now_str
            )
            payload = updated.to_dict()
            self._write_snapshot(payload, checked_budget)
            return EligibilityMergeResult(True, False, updated.merge_seq, updated, verified, v_evicted + b_evicted)

    def _write_snapshot(self, payload: dict[str, Any], budget: kernel.WorkBudget | None) -> None:
        encoded_bytes = _storage.encoded_json_size(payload)
        charge_unreserved = False
        write_res: kernel.BudgetReservation | None = None
        if budget is not None:
            if _items_only_exhausted(budget):
                if not _admits_settlement_io(budget, max_operations=1, max_bytes=encoded_bytes):
                    raise _fail_unavailable(
                        "local_eligibility_budget_exhausted", "WorkBudget exhausted before eligibility write."
                    )
                charge_unreserved = True
            else:
                write_res = budget.reserve(max_operations=1, max_bytes=encoded_bytes)
                if write_res is None:
                    raise _fail_unavailable(
                        "local_eligibility_budget_exhausted", "WorkBudget exhausted before eligibility write."
                    )
        with ExitStack() as stack:
            if write_res is not None:
                stack.enter_context(write_res)
            try:
                self._durable.ensure_directory(self.file_path.parent, mode=0o755)
                self._durable.atomic_replace_json(self.file_path, payload, max_bytes=self.max_bytes)
                self._durable.fsync_directory(self.file_path.parent)
            except BaseException:
                if write_res is not None:
                    write_res.commit(actual_operations=1, actual_bytes=0)
                elif charge_unreserved and budget is not None:
                    budget.charge_unreserved(operations=1, bytes_amount=0)
                raise
            if write_res is not None:
                write_res.commit(actual_operations=1, actual_bytes=encoded_bytes)
            elif charge_unreserved and budget is not None:
                budget.charge_unreserved(operations=1, bytes_amount=encoded_bytes)

    def read_local_eligibility_view(
        self, *, budget: kernel.WorkBudget | None = None, ignore_items_limit: bool = False
    ) -> LocalEligibilitySnapshot:
        """Read current snapshot and ``merge_seq`` under ``LOCAL:80 (SH, create=False)``."""
        checked_budget = self._check_budget(budget)
        self._locks.assert_stack_empty()
        with self._locks.shared(self.lock_key, blocking=True, create=False) as acq:
            if acq.is_missing:
                return _empty_snapshot(self._project_key)
            if not acq.acquired:
                raise _fail_unavailable("local_eligibility_lock_unavailable", f"Lock unavailable: {acq.reason}")
            return self._read_unlocked(budget=checked_budget, ignore_items_limit=ignore_items_limit)

    def merge_step_result(
        self,
        *,
        obligation_id: str,
        wait_scope: kernel.WaitScope | None,
        now_utc: datetime,
        expected_merge_seq: int,
        rotate_to_back: bool = True,
        clear_entry: bool = False,
        forget_from_order: bool = False,
        local_cleanup_revision: int | None = None,
        reason: kernel.ReasonRef | None = None,
        verify_entry: Callable[[LocalEligibilityEntry], bool] | None = None,
        max_verify: int | None = None,
        budget: kernel.WorkBudget | None = None,
    ) -> EligibilityMergeResult:
        """Merge one step outcome under ``LOCAL:80 (EX)`` guarded by ``merge_seq`` CAS."""
        oid = _chk_text(obligation_id, "obligation_id", 256)
        if wait_scope is not None and type(wait_scope) is not kernel.WaitScope:
            raise kernel.ValidationError("invalid_wait_scope", f"Expected WaitScope or None, got {wait_scope!r}.")
        expected_seq = kernel.require_strict_int(expected_merge_seq, "expected_merge_seq", min_value=0)
        for flag_name, flag in (
            ("rotate_to_back", rotate_to_back),
            ("clear_entry", clear_entry),
            ("forget_from_order", forget_from_order),
        ):
            kernel.require_strict_bool(flag, flag_name)
        if local_cleanup_revision is not None:
            kernel.require_strict_int(local_cleanup_revision, "local_cleanup_revision", min_value=0)
        if reason is not None and type(reason) is not kernel.ReasonRef:
            raise kernel.ValidationError("invalid_reason", "reason must be a ReasonRef or None.")

        def _apply(entries: dict[str, LocalEligibilityEntry], order: list[str], now_str: str) -> None:
            interval = None if (clear_entry or wait_scope is None) else recheck_interval_for_wait_scope(wait_scope)
            if interval is not None:
                defer_until = _fmt_utc(_req_utc(now_utc, "now_utc") + timedelta(seconds=interval))
                entries[oid] = LocalEligibilityEntry(
                    oid,
                    wait_scope,
                    defer_until,
                    now_str,
                    None,
                    local_cleanup_revision,
                    reason,  # type: ignore[arg-type]
                )
            else:
                entries.pop(oid, None)
            if forget_from_order or rotate_to_back:
                order[:] = [item for item in order if item != oid]
            if not forget_from_order and (rotate_to_back or oid not in order):
                order.append(oid)

        return self._mutate(
            expected_merge_seq=expected_seq,
            now_utc=now_utc,
            verify_entry=verify_entry,
            max_verify=max_verify,
            apply_fn=_apply,
            budget=budget,
        )

    def verify_batch(
        self,
        *,
        now_utc: datetime,
        verify_entry: Callable[[LocalEligibilityEntry], bool],
        max_items: int | None = None,
        budget: kernel.WorkBudget | None = None,
    ) -> EligibilityMergeResult:
        """Run one bounded (<= 16 item) lazy verification pass under ``LOCAL:80 (EX)``."""
        return self._mutate(
            expected_merge_seq=None,
            now_utc=now_utc,
            verify_entry=verify_entry,
            max_verify=max_items,
            budget=budget,
        )


__all__ = (
    "ELIGIBILITY_LAZY_VERIFY_BATCH",
    "ELIGIBILITY_MAX_BYTES",
    "ELIGIBILITY_SCHEMA_VERSION",
    "LOCAL_BLOCKER_RECHECK_SECONDS",
    "PEER_LOCAL_RECHECK_SECONDS",
    "EligibilityMergeResult",
    "LocalEligibilityEntry",
    "LocalEligibilitySnapshot",
    "LocalEligibilityStore",
    "LocalMaintenanceEligibilityLockRank",
    "local_eligibility_lock_key",
    "local_eligibility_lock_path",
    "recheck_interval_for_wait_scope",
)
