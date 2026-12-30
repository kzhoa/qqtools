"""Bounded, lock-separated background ``ScopeFence`` compaction sweep.

Owns ``LocalScopeCompactionLockRank.MAINTENANCE_SCOPE_COMPACTION = 81``.
Never holds a local lock across any shared-filesystem probe or compaction call;
persists a per-project local cursor under ``<runtime_root>/maintenance-cursors/``
with nonblocking local locking and compare-and-update revision protection,
falling back to bounded in-memory rotation when ``runtime_root`` is unavailable
or local persistence fails.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import IntEnum
from pathlib import Path
from typing import Any, Final, Literal

from ... import kernel, project
from ... import storage as _storage

SCOPE_COMPACTION_MAX_PROBES: Final[int] = 8
SCOPE_COMPACTION_MAX_BATCH: Final[int] = 64
SCOPE_COMPACTION_CURSOR_MAX_BYTES: Final[int] = 64 * 1024
SCOPE_COMPACTION_CURSOR_SCHEMA_VERSION: Final[int] = 1
_PROBE_META_BATCH_CAP: Final[int] = 16  # 16 * 16 = 256 dir entries (> 128 threshold)
_DYNAMIC_SCAN_LIMIT: Final[int] = 16
_DYNAMIC_SCAN_MAX_ENTRIES: Final[int] = 16
_DYNAMIC_SCAN_BUFFER_BYTES: Final[int] = 4_096
_DYNAMIC_SCAN_RESERVE_BYTES: Final[int] = _DYNAMIC_SCAN_MAX_ENTRIES * _DYNAMIC_SCAN_BUFFER_BYTES
_MAX_IN_MEMORY_CURSORS: Final[int] = 128
_INT64_MIN: Final[int] = -(1 << 63)
_INT64_MAX: Final[int] = (1 << 63) - 1

_CURSOR_KEYS: Final[frozenset[str]] = frozenset(
    (
        "schema_version",
        "project_id",
        "cursor_rev",
        "segment",
        "fixed_index",
        "dynamic_cookie",
        "dynamic_stamp",
        "dynamic_pending",
        "dynamic_more",
        "pass_had_backlog",
        "prev_pass_had_backlog",
    )
)

FIXED_COMPACTION_SCOPES: Final[tuple[kernel.ScopeKey, ...]] = (
    kernel.ScopeKey("ready:catalog"),
    kernel.ScopeKey("dep:graph"),
    *(kernel.ScopeKey(f"obs:{i:02x}") for i in range(project.OBSERVATION_SHARD_COUNT)),
    *(kernel.ScopeKey(f"dep:{i:02x}") for i in range(project.DEPENDENCY_SHARD_COUNT)),
)

_PASSTHROUGH_ERRORS: Final = (
    _storage.IoBoundaryViolationError,
    _storage.ReadOnlyViolationError,
    _storage.LockOrderViolationError,
    _storage.MutationFenceError,
)
_LOCK_CONTENDED_CODES: Final[frozenset[str]] = frozenset(
    {"lock_unavailable", "schema_lock_unavailable", "scope_lock_unavailable"}
)

_CursorReadStatus = Literal["ok", "missing", "corrupt", "unreadable"]


class LocalScopeCompactionLockRank(IntEnum):
    """Local lock rank owned exclusively by ``projections/runner/scope_compaction.py``."""

    MAINTENANCE_SCOPE_COMPACTION = 81


def scope_compaction_lock_path(runtime_root: Path) -> Path:
    """Return ``<runtime_root>/locks/maintenance-scope-compaction.lock``."""
    return Path(runtime_root) / "locks" / "maintenance-scope-compaction.lock"


def scope_compaction_cursor_path(runtime_root: Path, project_id: kernel.ProjectId | str) -> Path:
    """Return ``<runtime_root>/maintenance-cursors/scope-compaction-<project_id>.json``."""
    pid = project_id.value if isinstance(project_id, kernel.ProjectId) else kernel.ProjectId(project_id).value
    return Path(runtime_root) / "maintenance-cursors" / f"scope-compaction-{pid}.json"


@dataclass(frozen=True, slots=True)
class ScopeCompactionCursor:
    """Bounded local rotation state for background scope compaction."""

    cursor_rev: int = 0
    segment: Literal["fixed", "dynamic"] = "fixed"
    fixed_index: int = 0
    dynamic_cookie: int | None = None
    dynamic_stamp: tuple[int, int, int] | None = None
    dynamic_pending: tuple[str, ...] = ()
    dynamic_more: bool = False
    pass_had_backlog: bool = False
    prev_pass_had_backlog: bool = False

    def to_dict(self, project_id: str) -> dict[str, Any]:
        return {
            "schema_version": SCOPE_COMPACTION_CURSOR_SCHEMA_VERSION,
            "project_id": project_id,
            "cursor_rev": self.cursor_rev,
            "segment": self.segment,
            "fixed_index": self.fixed_index,
            "dynamic_cookie": self.dynamic_cookie,
            "dynamic_stamp": None if self.dynamic_stamp is None else list(self.dynamic_stamp),
            "dynamic_pending": list(self.dynamic_pending),
            "dynamic_more": self.dynamic_more,
            "pass_had_backlog": self.pass_had_backlog,
            "prev_pass_had_backlog": self.prev_pass_had_backlog,
        }

    @classmethod
    def from_dict(cls, raw: object, *, expected_project_id: str) -> ScopeCompactionCursor:
        p = _storage.require_mapping_exact_keys(raw, _CURSOR_KEYS, record_type="scope_compaction_cursor")
        if p["schema_version"] != SCOPE_COMPACTION_CURSOR_SCHEMA_VERSION:
            raise kernel.ValidationError(
                "invalid_cursor_schema", f"Unsupported schema_version: {p['schema_version']!r}."
            )
        if p["project_id"] != expected_project_id:
            raise kernel.ValidationError("cursor_project_mismatch", f"Unexpected project_id: {p['project_id']!r}.")
        cursor_rev = kernel.require_strict_int(p["cursor_rev"], "cursor_rev", min_value=0)
        segment = p["segment"]
        if segment not in ("fixed", "dynamic"):
            raise kernel.ValidationError("invalid_cursor_segment", f"Invalid segment: {segment!r}.")
        fixed_index = kernel.require_strict_int(
            p["fixed_index"], "fixed_index", min_value=0, max_value=len(FIXED_COMPACTION_SCOPES) - 1
        )
        raw_cookie = p["dynamic_cookie"]
        if raw_cookie is not None and (type(raw_cookie) is not int or not (_INT64_MIN <= raw_cookie <= _INT64_MAX)):
            raise kernel.ValidationError(
                "invalid_dynamic_cookie", "dynamic_cookie must be a signed 64-bit int or None."
            )
        raw_stamp = p["dynamic_stamp"]
        stamp: tuple[int, int, int] | None = None
        if raw_stamp is not None:
            if (
                not isinstance(raw_stamp, list)
                or len(raw_stamp) != 3
                or any(type(v) is not int or v < 0 for v in raw_stamp)
            ):
                raise kernel.ValidationError("invalid_dynamic_stamp", "dynamic_stamp must be 3 non-negative ints.")
            stamp = (raw_stamp[0], raw_stamp[1], raw_stamp[2])
        raw_pending = p["dynamic_pending"]
        if (
            not isinstance(raw_pending, list)
            or len(raw_pending) > _DYNAMIC_SCAN_MAX_ENTRIES
            or any(type(item) is not str or not item for item in raw_pending)
        ):
            raise kernel.ValidationError("invalid_dynamic_pending", "dynamic_pending must be a bounded list of names.")
        dynamic_more = kernel.require_strict_bool(p["dynamic_more"], "dynamic_more")
        pass_had_backlog = kernel.require_strict_bool(p["pass_had_backlog"], "pass_had_backlog")
        prev_pass_had_backlog = kernel.require_strict_bool(p["prev_pass_had_backlog"], "prev_pass_had_backlog")
        return cls(
            cursor_rev=cursor_rev,
            segment=segment,
            fixed_index=fixed_index,
            dynamic_cookie=raw_cookie,
            dynamic_stamp=stamp,
            dynamic_pending=tuple(raw_pending),
            dynamic_more=dynamic_more,
            pass_had_backlog=pass_had_backlog,
            prev_pass_had_backlog=prev_pass_had_backlog,
        )


@dataclass(frozen=True, slots=True)
class BackgroundCompactionResult:
    """Outcome of one bounded background scope compaction step."""

    swept_count: int = 0
    has_more_backlog: bool = False


# Maps (runtime_root_key, shared_root_key, project_id) -> unsaved fallback cursor only.
_IN_MEMORY_CURSORS: dict[tuple[str | None, str, str], ScopeCompactionCursor] = {}


def _mem_key(runtime_root: Path | None, shared_root: Path, project_id: str) -> tuple[str | None, str, str]:
    return (None if runtime_root is None else str(runtime_root), str(shared_root), project_id)


def _get_in_memory_cursor(key: tuple[str | None, str, str]) -> ScopeCompactionCursor | None:
    return _IN_MEMORY_CURSORS.get(key)


def _set_in_memory_cursor(key: tuple[str | None, str, str], cursor: ScopeCompactionCursor) -> None:
    _IN_MEMORY_CURSORS.pop(key, None)
    while len(_IN_MEMORY_CURSORS) >= _MAX_IN_MEMORY_CURSORS:
        _IN_MEMORY_CURSORS.pop(next(iter(_IN_MEMORY_CURSORS)), None)
    _IN_MEMORY_CURSORS[key] = cursor


def _clear_in_memory_cursor(key: tuple[str | None, str, str]) -> None:
    _IN_MEMORY_CURSORS.pop(key, None)


class _LocalCursorStore:
    """Strictly lock-separated nonblocking local persistence for ``ScopeCompactionCursor``."""

    __slots__ = ("_project_id", "_mem_key", "_file_path", "_lock_key", "_locks", "_durable")

    def __init__(
        self,
        runtime_root: Path,
        shared_root: Path,
        project_id: kernel.ProjectId,
        *,
        locks: _storage.LockHierarchy,
        durable: _storage.DurableStore,
    ) -> None:
        self._project_id = project_id.value
        self._mem_key = _mem_key(runtime_root, shared_root, project_id.value)
        self._file_path = scope_compaction_cursor_path(runtime_root, project_id)
        self._lock_key = _storage.LockKey(
            "local",
            int(LocalScopeCompactionLockRank.MAINTENANCE_SCOPE_COMPACTION),
            scope_compaction_lock_path(runtime_root),
        )
        self._locks = locks
        self._durable = durable

    def _read_unlocked(self) -> tuple[ScopeCompactionCursor, _CursorReadStatus, int]:
        """Return ``(cursor, status, actual_bytes_read)`` distinguishing missing/corrupt from unreadable."""
        raw_bytes = b""
        try:
            raw_bytes = self._durable.read_bytes_limited(
                self._file_path,
                max_bytes=SCOPE_COMPACTION_CURSOR_MAX_BYTES,
                record_type="scope_compaction_cursor",
            )
        except FileNotFoundError:
            return ScopeCompactionCursor(), "missing", 0
        except _storage.RecordSizeError:
            return ScopeCompactionCursor(), "corrupt", SCOPE_COMPACTION_CURSOR_MAX_BYTES
        except _PASSTHROUGH_ERRORS:
            raise
        except (_storage.StorageError, OSError):
            return ScopeCompactionCursor(), "unreadable", 0

        try:
            decoded = _storage.decode_strict_json_object(
                raw_bytes,
                max_bytes=SCOPE_COMPACTION_CURSOR_MAX_BYTES,
                record_type="scope_compaction_cursor",
            )
            cursor = ScopeCompactionCursor.from_dict(decoded, expected_project_id=self._project_id)
            return cursor, "ok", len(raw_bytes)
        except (_storage.StrictJsonError, _storage.RecordSizeError, kernel.QexpError, ValueError):
            return ScopeCompactionCursor(), "corrupt", len(raw_bytes)

    def read(self, budget: kernel.WorkBudget) -> tuple[ScopeCompactionCursor, int, bool]:
        """Read cursor nonblockingly under local shared lock; returns ``(cursor, disk_rev, durable_ok)``."""
        self._locks.assert_stack_empty()
        mem_cur = _get_in_memory_cursor(self._mem_key)
        res = budget.reserve(max_operations=1, max_bytes=SCOPE_COMPACTION_CURSOR_MAX_BYTES, allow_first_overrun=False)
        if res is None:
            cur = mem_cur if mem_cur is not None else ScopeCompactionCursor()
            return cur, cur.cursor_rev, False
        read_bytes = 0
        try:
            with self._locks.shared(self._lock_key, blocking=False, create=False) as acq:
                if acq.is_missing:
                    return (mem_cur if mem_cur is not None else ScopeCompactionCursor()), 0, True
                if not acq.acquired:
                    cur = mem_cur if mem_cur is not None else ScopeCompactionCursor()
                    return cur, cur.cursor_rev, False
                disk_cur, status, read_bytes = self._read_unlocked()
                if status == "unreadable":
                    cur = mem_cur if mem_cur is not None else ScopeCompactionCursor()
                    return cur, cur.cursor_rev, False
                disk_rev = disk_cur.cursor_rev if status == "ok" else 0
                if mem_cur is not None and disk_rev <= mem_cur.cursor_rev:
                    return mem_cur, disk_rev, True
                _clear_in_memory_cursor(self._mem_key)
                return disk_cur, disk_rev, True
        except _PASSTHROUGH_ERRORS:
            raise
        except (_storage.StorageError, OSError):
            cur = mem_cur if mem_cur is not None else ScopeCompactionCursor()
            return cur, cur.cursor_rev, False
        finally:
            budget.commit(res, actual_operations=1, actual_bytes=read_bytes)

    def commit(self, expected_disk_rev: int, next_cursor: ScopeCompactionCursor, budget: kernel.WorkBudget) -> bool:
        """Compare-and-update cursor nonblockingly under local exclusive lock with full byte accounting."""
        self._locks.assert_stack_empty()
        if budget.deadline_exceeded():
            return False
        updated = replace(next_cursor, cursor_rev=expected_disk_rev + 1)
        payload = updated.to_dict(self._project_id)
        encoded_bytes = _storage.encoded_json_size(payload)
        rem_items, rem_ops = budget.remaining_items_and_operations()
        if rem_ops < 2 or rem_items < 1:
            return False
        res = budget.reserve(
            max_operations=2,
            max_bytes=SCOPE_COMPACTION_CURSOR_MAX_BYTES + encoded_bytes,
            allow_first_overrun=False,
        )
        if res is None:
            return False
        actual_ops = 1
        actual_bytes = 0
        try:
            with self._locks.exclusive(self._lock_key, blocking=False, create=True) as acq:
                if not acq.acquired:
                    return False
                current, status, reread_bytes = self._read_unlocked()
                actual_bytes += reread_bytes
                if status == "unreadable":
                    return False
                cur_rev = current.cursor_rev if status == "ok" else 0
                if cur_rev != expected_disk_rev:
                    _clear_in_memory_cursor(self._mem_key)
                    return True
                self._durable.ensure_directory(self._file_path.parent, mode=0o755)
                actual_ops = 2
                actual_bytes += encoded_bytes
                self._durable.atomic_replace_json(
                    self._file_path,
                    payload,
                    max_bytes=SCOPE_COMPACTION_CURSOR_MAX_BYTES,
                )
                _clear_in_memory_cursor(self._mem_key)
                return True
        except _PASSTHROUGH_ERRORS:
            raise
        except (_storage.StorageError, OSError):
            return False
        finally:
            budget.commit(res, actual_operations=actual_ops, actual_bytes=actual_bytes)


def _is_lock_contended(exc: BaseException) -> bool:
    if not isinstance(exc, kernel.FailClosedError):
        return False
    return exc.reason == project.project_reason(project.ProjectReasonCode.LOCK_CONTENDED) or (
        exc.code in _LOCK_CONTENDED_CODES
    )


def _is_budget_exhausted(exc: BaseException) -> bool:
    return isinstance(exc, kernel.FailClosedError) and exc.code == "budget_exhausted"


def _budget_admit_attempt(budget: kernel.WorkBudget) -> Callable[[int], Callable[[int], None] | None]:
    def _admit(max_bytes: int) -> Callable[[int], None] | None:
        res = budget.reserve(max_operations=1, max_bytes=max_bytes, allow_first_overrun=False)
        if res is None:
            return None

        def _commit(actual_bytes: int) -> None:
            budget.commit(res, actual_operations=1, actual_bytes=actual_bytes)

        return _commit

    return _admit


def _parse_dynamic_scope(name: str) -> kernel.ScopeKey | None:
    if name == "catalog":
        return None
    try:
        return kernel.ScopeKey(f"ready:{name}")
    except kernel.ValidationError:
        return None


def _next_candidate_scope(
    cur: ScopeCompactionCursor,
    *,
    scheduling_scopes_dir: Path,
    budget: kernel.WorkBudget,
) -> tuple[kernel.ScopeKey | None, ScopeCompactionCursor, bool, bool]:
    """Return ``(scope_key, next_cursor, wrapped_full_pass, budget_exhausted)``."""
    if cur.segment == "fixed":
        scope_key = FIXED_COMPACTION_SCOPES[cur.fixed_index]
        if cur.fixed_index + 1 < len(FIXED_COMPACTION_SCOPES):
            return scope_key, replace(cur, fixed_index=cur.fixed_index + 1), False, False
        next_cur = replace(
            cur,
            segment="dynamic",
            fixed_index=0,
            dynamic_cookie=None,
            dynamic_stamp=None,
            dynamic_pending=(),
            dynamic_more=True,
        )
        return scope_key, next_cur, False, False

    state = cur
    while True:
        if state.dynamic_pending:
            name = state.dynamic_pending[0]
            rest = state.dynamic_pending[1:]
            state = replace(state, dynamic_pending=rest)
            parsed = _parse_dynamic_scope(name)
            if parsed is not None:
                return parsed, state, False, False
            continue
        if not state.dynamic_more:
            wrapped = ScopeCompactionCursor(
                cursor_rev=state.cursor_rev,
                segment="fixed",
                fixed_index=0,
                pass_had_backlog=False,
                prev_pass_had_backlog=state.pass_had_backlog,
            )
            return None, wrapped, True, False

        scan_res = budget.reserve(
            max_operations=_DYNAMIC_SCAN_MAX_ENTRIES,
            max_bytes=_DYNAMIC_SCAN_RESERVE_BYTES,
            allow_first_overrun=False,
        )
        if scan_res is None:
            return None, state, False, True
        visited = _DYNAMIC_SCAN_MAX_ENTRIES
        bytes_read = _DYNAMIC_SCAN_RESERVE_BYTES
        try:
            expected_stamp = (
                None
                if state.dynamic_stamp is None
                else _storage.DirectoryStamp(
                    dev=state.dynamic_stamp[0],
                    ino=state.dynamic_stamp[1],
                    ctime_ns=state.dynamic_stamp[2],
                )
            )
            page = _storage.scan_directory_resumable_page(
                scheduling_scopes_dir,
                limit=_DYNAMIC_SCAN_LIMIT,
                resume_cookie=state.dynamic_cookie,
                expected_stamp=expected_stamp,
                suffix="",
                select_dirs=True,
                max_entries_inspected=_DYNAMIC_SCAN_MAX_ENTRIES,
                buffer_bytes=_DYNAMIC_SCAN_BUFFER_BYTES,
            )
            visited = max(1, min(_DYNAMIC_SCAN_MAX_ENTRIES, page.entries_visited))
            bytes_read = page.bytes_read
        except FileNotFoundError:
            wrapped = ScopeCompactionCursor(
                cursor_rev=state.cursor_rev,
                segment="fixed",
                fixed_index=0,
                pass_had_backlog=False,
                prev_pass_had_backlog=state.pass_had_backlog,
            )
            return None, wrapped, True, False
        except _PASSTHROUGH_ERRORS:
            raise
        except (_storage.StorageError, OSError, ValueError):
            wrapped = ScopeCompactionCursor(
                cursor_rev=state.cursor_rev,
                segment="fixed",
                fixed_index=0,
                pass_had_backlog=False,
                prev_pass_had_backlog=True,
            )
            return None, wrapped, True, False
        finally:
            budget.commit(scan_res, actual_operations=visited, actual_bytes=bytes_read)

        if page.stamp_changed:
            wrapped = ScopeCompactionCursor(
                cursor_rev=state.cursor_rev,
                segment="fixed",
                fixed_index=0,
                pass_had_backlog=False,
                prev_pass_had_backlog=True,
            )
            return None, wrapped, True, False

        names = [p.name for p in page.paths if _parse_dynamic_scope(p.name) is not None]
        if state.dynamic_cookie is None and page.is_complete:
            names.sort()
        state = replace(
            state,
            dynamic_cookie=None if page.is_complete else page.next_cookie,
            dynamic_stamp=(page.stamp.dev, page.stamp.ino, page.stamp.ctime_ns),
            dynamic_pending=tuple(names),
            dynamic_more=not page.is_complete,
        )


def _persist_cursor(
    local_store: _LocalCursorStore | None,
    *,
    durable_ok: bool,
    expected_disk_rev: int,
    mem_key: tuple[str | None, str, str],
    cursor: ScopeCompactionCursor,
    budget: kernel.WorkBudget,
) -> None:
    persisted = False
    if local_store is not None and durable_ok:
        persisted = local_store.commit(expected_disk_rev, cursor, budget)
    if not persisted:
        _set_in_memory_cursor(mem_key, cursor)


def run_background_scope_compaction_step(
    *,
    store: project.ProjectStore,
    project_id: kernel.ProjectId,
    budget: kernel.WorkBudget,
    actor: kernel.VerifiedActor,
    fence: _storage.MutationFence | None = None,
    runtime_root: Path | None = None,
) -> BackgroundCompactionResult:
    """Probe up to ``SCOPE_COMPACTION_MAX_PROBES`` scopes nonblockingly and compact at most one bounded batch.

    Any non-fencing exception raised after entering ``compact_authority_cell`` propagates
    to the caller (after advancing the rotation cursor) so the worker reports
    ``EffectStatus.UNKNOWN`` instead of ``PROVEN_NO_EFFECT``.
    """
    lock_hierarchy = store.locks.hierarchy
    durable = _storage.DurableStore()
    mkey = _mem_key(runtime_root, store.layout.shared_root, project_id.value)
    local_store = (
        None
        if runtime_root is None
        else _LocalCursorStore(
            runtime_root,
            store.layout.shared_root,
            project_id,
            locks=lock_hierarchy,
            durable=durable,
        )
    )
    if local_store is not None:
        cur, expected_disk_rev, durable_ok = local_store.read(budget)
    else:
        mem_cur = _get_in_memory_cursor(mkey)
        cur = mem_cur if mem_cur is not None else ScopeCompactionCursor()
        expected_disk_rev, durable_ok = cur.cursor_rev, False
    start_cur = cur

    admit_attempt = _budget_admit_attempt(budget)
    probed = 0
    swept_total = 0
    wrapped_once = False

    while probed < SCOPE_COMPACTION_MAX_PROBES:
        # Leave 2 ops headroom for durable local cursor commit after shared work.
        rem_items, rem_ops = budget.remaining_items_and_operations()
        if rem_items < 1 or rem_ops < 4 or budget.deadline_exceeded():
            break
        scope_key, advanced_cur, wrapped, scan_exhausted = _next_candidate_scope(
            cur,
            scheduling_scopes_dir=store.layout.scheduling_scopes_dir,
            budget=budget,
        )
        if scan_exhausted:
            cur = advanced_cur
            break
        if wrapped:
            cur = advanced_cur
            if wrapped_once:
                break
            wrapped_once = True
            continue
        assert scope_key is not None
        probed += 1

        # Cap per-probe meta-batch scan at 16 batches (256 entries > 128 threshold):
        # if a scope exceeds 256 directory entries, stop scanning immediately and compact it directly.
        probe_batches = 0
        probe_hit_entry_cap = False

        def _admit_probe_meta_batch() -> bool:
            nonlocal probe_batches, probe_hit_entry_cap
            if probe_batches >= _PROBE_META_BATCH_CAP:
                probe_hit_entry_cap = True
                return False
            res = budget.reserve(max_operations=1, max_bytes=0, allow_first_overrun=False)
            if res is None:
                return False
            budget.commit(res, actual_operations=1, actual_bytes=0)
            probe_batches += 1
            return True

        needs_compaction = False
        try:
            snap = store.reader.read_scope_fence(
                scope_key,
                ensure_durable=False,
                admit_attempt=admit_attempt,
                admit_meta_batch=_admit_probe_meta_batch,
                blocking=False,
            )
            needs_compaction = (
                snap is not None
                and snap.rev.value > kernel.ProtocolBounds.CAS_NO_REUSE_DEPTH_THRESHOLD
                and (snap.retained_version_count is None or snap.retained_version_count > 2)
            )
        except _PASSTHROUGH_ERRORS:
            raise
        except kernel.FailClosedError as exc:
            if _is_budget_exhausted(exc):
                if probe_hit_entry_cap:
                    needs_compaction = True
                else:
                    if probed == 1:
                        cur = replace(advanced_cur, pass_had_backlog=True)
                    break
            elif _is_lock_contended(exc):
                cur = replace(advanced_cur, pass_had_backlog=True)
                continue
            else:
                cur = advanced_cur
                continue
        except (_storage.StorageError, OSError):
            cur = advanced_cur
            continue

        if not needs_compaction:
            cur = advanced_cur
            continue

        rem_items, rem_ops = budget.remaining_items_and_operations()
        # Reserve 2 ops + 1 item headroom when possible so durable cursor commit can succeed.
        avail_ops = max(0, rem_ops - 2) if rem_ops > 2 else rem_ops
        avail_items = max(0, rem_items - 1) if rem_items > 1 else rem_items
        batch_cap = min(SCOPE_COMPACTION_MAX_BATCH, avail_items, avail_ops)
        if batch_cap < 1 or budget.deadline_exceeded():
            if probed == 1:
                cur = replace(advanced_cur, pass_had_backlog=True)
            break
        compact_budget = budget.sub_budget(items_limit=batch_cap, operations_limit=avail_ops)
        out: list[project.CompactionOutcome] = []
        try:
            store.compact_authority_cell(
                "scope",
                scope_key.value,
                budget=compact_budget,
                actor=actor,
                fence=fence,
                blocking=False,
                result_out=out,
                expected_scope_project_id=project_id,
            )
        except _PASSTHROUGH_ERRORS:
            raise
        except (_storage.StorageError, kernel.FailClosedError, OSError) as exc:
            if (
                out
                and out[-1].swept_count == 0
                and isinstance(exc, kernel.FailClosedError)
                and exc.code == "scope_fence_invalid_for_compact"
            ):
                cur = advanced_cur
                continue
            cur = replace(advanced_cur, pass_had_backlog=True)
            if _is_lock_contended(exc):
                break
            _persist_cursor(
                local_store,
                durable_ok=durable_ok,
                expected_disk_rev=expected_disk_rev,
                mem_key=mkey,
                cursor=cur,
                budget=budget,
            )
            raise

        if not out:
            raise kernel.InvariantViolationError(
                "compact_outcome_missing",
                f"compact_authority_cell did not record CompactionOutcome for {scope_key.value}.",
            )
        outcome = out[-1]
        had_more = (outcome.remaining_eligible is None or outcome.remaining_eligible > 0) or outcome.budget_exhausted
        cur = replace(advanced_cur, pass_had_backlog=advanced_cur.pass_had_backlog or had_more)
        if outcome.swept_count > 0:
            swept_total += outcome.swept_count
            break
        if outcome.budget_exhausted:
            break

    if cur != start_cur:
        _persist_cursor(
            local_store,
            durable_ok=durable_ok,
            expected_disk_rev=expected_disk_rev,
            mem_key=mkey,
            cursor=cur,
            budget=budget,
        )

    return BackgroundCompactionResult(
        swept_count=swept_total,
        has_more_backlog=cur.pass_had_backlog or cur.prev_pass_had_backlog,
    )


__all__ = (
    "BackgroundCompactionResult",
    "FIXED_COMPACTION_SCOPES",
    "LocalScopeCompactionLockRank",
    "SCOPE_COMPACTION_CURSOR_MAX_BYTES",
    "SCOPE_COMPACTION_CURSOR_SCHEMA_VERSION",
    "SCOPE_COMPACTION_MAX_BATCH",
    "SCOPE_COMPACTION_MAX_PROBES",
    "ScopeCompactionCursor",
    "run_background_scope_compaction_step",
    "scope_compaction_cursor_path",
    "scope_compaction_lock_path",
)
