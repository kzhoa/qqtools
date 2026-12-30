"""Zero-write bounded observation query store and Format-7 pagination cursor.

All query methods operate safely under ``storage.read_only_guard()`` and
read-only (``0555``) directories with zero disk writes, zero lock creation,
and zero SQLite caches. Every result carries an explicit ``CoverageEnvelope``
enforced by two-phase ``CoverageProof`` verification and unified ``WorkBudget``
admission with untouched ``phase2_hold`` headroom.
"""

from __future__ import annotations

import base64
import binascii
import heapq
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final, Literal

from ... import kernel, project
from ... import storage as _storage
from ...project.layout import OBSERVATION_SHARD_COUNT
from .. import coverage as _cov
from .. import dependencies as _dep
from ..dependencies.index import read_task_depends_on_blob
from .index import ObservationIndex, observation_shard_hex, observation_shard_scope_key
from .layout import (
    ACTIVE_PHASES,
    NON_FAILED_TERMINAL_PHASES,
    OBSERVATION_PAGE_MAX_BYTES,
    TERMINAL_PHASES,
    VALID_LANES,
    VALID_PHASES,
    ActiveIndexRow,
    GroupMemberRow,
    HistoryIndexRow,
    ObservationRow,
    active_key,
    decode_name_entry,
    encode_inv_utc_us,
    encode_utc_us,
    group_key,
    history_key,
    name_key,
    prefix_interval_matches,
    primary_key,
    validate_observation_manifest_meta,
)

OBSERVATION_CURSOR_SCHEMA_VERSION: Final[int] = 1
OBSERVATION_CURSOR_FORMAT: Final[str] = "qexp-obs-cursor-v7"
OBSERVATION_CURSOR_MAX_BYTES: Final[int] = 2048
OBSERVATION_CURSOR_MAX_TOKEN_LEN: Final[int] = 4096

_ALL_SHARDS: Final = tuple(f"{i:02x}" for i in range(OBSERVATION_SHARD_COUNT))
_ALL_SCOPES: Final = tuple(kernel.ScopeKey(f"obs:{hx}") for hx in _ALL_SHARDS)
_CURSOR_KINDS: Final = frozenset(("tasks", "history"))
_PREFIX_STATUSES: Final = frozenset(("unique", "ambiguous", "not_found", "unverified"))
_STOP_REASONS: Final = frozenset(("exhausted", "page_full", "budget_exhausted", "candidate_limit"))
_TASK_ID_ALPHABET_SET: Final[frozenset[str]] = frozenset(kernel.ProtocolBounds.TASK_ID_ALPHABET)
_CURSOR_KEYS: Final[frozenset[str]] = frozenset(
    (
        "schema_version",
        "format",
        "kind",
        "incarnation_digest",
        "filter_digest",
        "sort_key",
        "emitted_count",
    )
)

_PASSTHROUGH = (_storage.IoBoundaryViolationError, _storage.ReadOnlyViolationError)
_CORRUPT = (
    _cov.ProjectionUnavailableError,
    _storage.StrictJsonError,
    _storage.BlobCorruptionError,
    _storage.JournalCorruptionError,
)
_READ_ERRORS = (*_CORRUPT, kernel.FailClosedError, _storage.StorageError, OSError)

CursorKind = Literal["tasks", "history"]
PrefixLookupStatus = Literal["unique", "ambiguous", "not_found", "unverified"]
StopReason = Literal["exhausted", "page_full", "budget_exhausted", "candidate_limit"]


class _IoBudgetStopped(Exception):
    """Internal control-flow signal when ``_BudgetedIo`` stops further page/dir reads."""


def _digest_obj(payload: Mapping[str, Any]) -> kernel.Digest:
    return kernel.Digest(_storage.canonical_json_digest(payload))


def _incarnation_digest(vector: _cov.CoverageVector) -> kernel.Digest:
    return _digest_obj({e.scope_key.value: e.incarnation for e in sorted(vector.entries, key=lambda x: x.scope_key)})


def _require_type(name: str, val: object, expected: type[Any], *, opt: bool = False) -> None:
    if not (opt and val is None) and type(val) is not expected:
        raise kernel.ValidationError(f"invalid_{name}", f"Expected {expected.__name__}, got {type(val).__name__}.")


def _typed_tuple(name: str, items: Sequence[Any], expected: type[Any]) -> tuple[Any, ...]:
    out = tuple(items)
    if any(type(x) is not expected for x in out):
        raise kernel.ValidationError(f"invalid_{name}", f"{name} must contain {expected.__name__} items.")
    return out


def _validate_filters(
    phase: str | None,
    group_name: str | None,
    name: str | None,
    paused: bool | None,
    lane: str | None,
    *,
    history_only: bool = False,
) -> None:
    if phase is not None:
        if type(phase) is not str or phase not in VALID_PHASES:
            raise kernel.ValidationError("invalid_task_phase", f"Invalid task phase filter: {phase!r}.")
        if history_only and phase not in TERMINAL_PHASES:
            raise kernel.ValidationError("invalid_history_phase", f"History phase must be terminal, got {phase!r}.")
    if group_name is not None:
        kernel.GroupName(group_name)
    if name is not None:
        kernel.require_bounded_utf8(name, "name", max_bytes=256)
    if paused is not None:
        kernel.require_strict_bool(paused, "paused")
    if lane is not None and (type(lane) is not str or lane not in VALID_LANES):
        raise kernel.ValidationError("invalid_lane", f"Invalid lane filter: {lane!r}.")


def _err_env(exc: BaseException, scopes: Sequence[kernel.ScopeKey] = ()) -> _cov.CoverageEnvelope:
    corrupt = isinstance(exc, _CORRUPT)
    verdict = kernel.ProofVerdict.CORRUPT if corrupt else kernel.ProofVerdict.UNVERIFIED
    fallback = _cov.ProjectionReasonCode.DIGEST_MISMATCH if corrupt else _cov.ProjectionReasonCode.INDEX_UNAVAILABLE
    reason = (getattr(exc, "reason", None) or fallback.to_ref()) if corrupt else fallback.to_ref()
    return _cov.CoverageEnvelope(_cov.CoverageState.UNVERIFIED, verdict, reason, tuple(sorted(set(scopes))))


def _cursor_env(*, corrupt: bool, dirty: Sequence[kernel.ScopeKey] = ()) -> _cov.CoverageEnvelope:
    verdict = kernel.ProofVerdict.CORRUPT if corrupt else kernel.ProofVerdict.STALE
    code = _cov.ProjectionReasonCode.DIGEST_MISMATCH if corrupt else _cov.ProjectionReasonCode.CURSOR_EXPIRED
    return _cov.CoverageEnvelope(_cov.CoverageState.UNVERIFIED, verdict, code.to_ref(), tuple(sorted(set(dirty))))


def _budget_exhausted_env(scopes: Sequence[kernel.ScopeKey] = ()) -> _cov.CoverageEnvelope:
    return _cov.CoverageEnvelope(
        _cov.CoverageState.INCOMPLETE,
        kernel.ProofVerdict.INCOMPLETE,
        _cov.ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref(),
        tuple(sorted(set(scopes))),
    )


def _round_robin(groups: Sequence[Sequence[Any]], limit: int | None = None) -> list[Any]:
    out: list[Any] = []
    idx = 0
    while limit is None or len(out) < limit:
        before = len(out)
        for items in groups:
            if idx < len(items):
                out.append(items[idx])
                if limit is not None and len(out) >= limit:
                    return out
        if len(out) == before:
            break
        idx += 1
    return out


def _sort_recent_items(items: Sequence[Any]) -> list[Any]:
    return sorted(items, key=lambda r: (-encode_utc_us(r.phase_changed_at), r.task_id))


def _fair_sample_from_buckets(
    by_phase_group: Mapping[str, Mapping[str, Sequence[Any]]],
    limit: int,
    *,
    active_order: bool,
) -> list[Any]:
    if limit <= 0 or not by_phase_group:
        return []
    phase_lists: list[list[Any]] = []
    for phase in sorted(by_phase_group):
        grp_lists: list[list[Any]] = []
        for grp in sorted(by_phase_group[phase]):
            items = list(by_phase_group[phase][grp])
            if not items:
                continue
            if active_order and phase == "queued":
                items.sort(key=lambda r: (r.queue_rank is None, r.queue_rank or 0, r.task_id))
            else:
                items = _sort_recent_items(items)
            grp_lists.append(items)
        if grp_lists:
            phase_lists.append(_round_robin(grp_lists))
    return _round_robin(phase_lists, limit=limit)


@dataclass(frozen=True, slots=True)
class ObservationCursor:
    """Format-7 terminal pagination cursor binding incarnation, filters, sort key, and emitted count."""

    kind: CursorKind
    incarnation_digest: kernel.Digest
    filter_digest: kernel.Digest
    sort_key: tuple[str, ...]
    emitted_count: int = 0
    schema_version: int = OBSERVATION_CURSOR_SCHEMA_VERSION
    format: str = OBSERVATION_CURSOR_FORMAT

    def __post_init__(self) -> None:
        if kernel.require_strict_int(self.schema_version, "schema_version", min_value=1) != (
            OBSERVATION_CURSOR_SCHEMA_VERSION
        ):
            raise kernel.ValidationError("invalid_cursor_version", f"Unsupported version: {self.schema_version}.")
        if self.format != OBSERVATION_CURSOR_FORMAT or type(self.format) is not str:
            raise kernel.ValidationError("invalid_cursor_format", f"Unsupported cursor format: {self.format!r}.")
        if self.kind not in _CURSOR_KINDS or type(self.kind) is not str:
            raise kernel.ValidationError("invalid_cursor_kind", f"Invalid cursor kind: {self.kind!r}.")
        _require_type("incarnation_digest", self.incarnation_digest, kernel.Digest)
        _require_type("filter_digest", self.filter_digest, kernel.Digest)
        kernel.require_strict_int(self.emitted_count, "emitted_count", min_value=0)
        if isinstance(self.sort_key, (str, bytes, bytearray)) or not isinstance(self.sort_key, Sequence):
            raise kernel.ValidationError("invalid_sort_key", "sort_key must be a tuple of strings.")
        kt = _typed_tuple("sort_key", self.sort_key, str)
        if self.kind == "tasks":
            bad_len = len(kt) not in (1, 2)
        else:
            bad_len = len(kt) != 2 or not kernel.is_valid_utc_timestamp(kt[0])
        if bad_len:
            raise kernel.ValidationError("invalid_sort_key", f"Invalid {self.kind} cursor sort_key: {kt!r}.")
        kernel.TaskId(kt[-1])
        object.__setattr__(self, "sort_key", kt)

    def to_mapping(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "format": self.format,
            "kind": self.kind,
            "incarnation_digest": self.incarnation_digest.value,
            "filter_digest": self.filter_digest.value,
            "sort_key": _storage.thaw_json_value(self.sort_key, field_name="sort_key"),
            "emitted_count": self.emitted_count,
        }

    def encode(self, *, codec: _storage.StrictJsonCodec | None = None) -> str:
        active = codec if codec is not None else _storage.StrictJsonCodec()
        raw = active.encode_canonical_bytes(
            self.to_mapping(), max_bytes=OBSERVATION_CURSOR_MAX_BYTES, record_type="observation_cursor"
        )
        return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")

    @classmethod
    def decode(cls, token: str, *, codec: _storage.StrictJsonCodec | None = None) -> ObservationCursor:
        invalid = (
            type(token) is not str
            or not token
            or len(token) > OBSERVATION_CURSOR_MAX_TOKEN_LEN
            or not token.isascii()
            or any(ch.isspace() for ch in token)
            or "=" in token
        )
        if invalid:
            raise kernel.ValidationError("invalid_observation_cursor", "Malformed observation cursor token.")
        padded = token + ("=" * ((4 - len(token) % 4) % 4))
        try:
            raw = base64.urlsafe_b64decode(padded.encode("ascii"))
        except (binascii.Error, ValueError) as exc:
            raise kernel.ValidationError("invalid_observation_cursor", f"Invalid base64url cursor: {exc}") from exc
        if base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=") != token:
            raise kernel.ValidationError("invalid_observation_cursor", "Non-canonical base64url cursor encoding.")
        active = codec if codec is not None else _storage.StrictJsonCodec()
        try:
            obj = active.decode_object(raw, max_bytes=OBSERVATION_CURSOR_MAX_BYTES, record_type="observation_cursor")
            payload = _storage.require_mapping_exact_keys(obj, _CURSOR_KEYS, record_type="observation_cursor")
            frozen = _storage.freeze_json_value(payload, field_name="observation_cursor")
            raw_key = frozen["sort_key"]
            if not isinstance(raw_key, tuple) or any(type(part) is not str for part in raw_key):
                raise kernel.ValidationError("invalid_sort_key", "Cursor sort_key must be a JSON string array.")
            return cls(
                kind=frozen["kind"],
                incarnation_digest=kernel.Digest(frozen["incarnation_digest"]),
                filter_digest=kernel.Digest(frozen["filter_digest"]),
                sort_key=raw_key,
                emitted_count=frozen["emitted_count"],
                schema_version=frozen["schema_version"],
                format=frozen["format"],
            )
        except (_storage.StrictJsonError, _storage.RecordSizeError, kernel.ValidationError) as exc:
            raise kernel.ValidationError("invalid_observation_cursor", str(exc)) from exc


@dataclass(frozen=True, slots=True)
class _PageResultBase:
    items: tuple[ObservationRow, ...]
    next_cursor: str | None
    has_more: bool
    total_matched: int | None
    scanned_count: int
    coverage: _cov.CoverageEnvelope
    proof_digest: kernel.Digest | None = None
    stop_reason: StopReason = "exhausted"
    omitted_count: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "items", _typed_tuple("items", self.items, ObservationRow))
        _require_type("next_cursor", self.next_cursor, str, opt=True)
        kernel.require_strict_bool(self.has_more, "has_more")
        if self.total_matched is not None:
            kernel.require_strict_int(self.total_matched, "total_matched", min_value=0)
        kernel.require_strict_int(self.scanned_count, "scanned_count", min_value=0)
        _require_type("coverage", self.coverage, _cov.CoverageEnvelope)
        _require_type("proof_digest", self.proof_digest, kernel.Digest, opt=True)
        if type(self.stop_reason) is not str or self.stop_reason not in _STOP_REASONS:
            raise kernel.ValidationError("invalid_stop_reason", f"Invalid stop_reason: {self.stop_reason!r}.")
        if self.omitted_count is not None:
            kernel.require_strict_int(self.omitted_count, "omitted_count", min_value=0)


@dataclass(frozen=True, slots=True)
class TaskPageResult(_PageResultBase):
    """Paginated task listing result with explicit ``CoverageEnvelope``."""


@dataclass(frozen=True, slots=True)
class HistoryPageResult(_PageResultBase):
    """Paginated terminal/historical task result with explicit ``CoverageEnvelope``."""


@dataclass(frozen=True, slots=True)
class GroupMemberPageResult:
    """Paginated compact group-member listing result (0 primary View '0' hydrations)."""

    items: tuple[GroupMemberRow, ...]
    next_cursor: str | None
    has_more: bool
    total_matched: int | None
    scanned_count: int
    coverage: _cov.CoverageEnvelope
    proof_digest: kernel.Digest | None = None
    stop_reason: StopReason = "exhausted"
    omitted_count: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "items", _typed_tuple("items", self.items, GroupMemberRow))
        _require_type("next_cursor", self.next_cursor, str, opt=True)
        kernel.require_strict_bool(self.has_more, "has_more")
        if self.total_matched is not None:
            kernel.require_strict_int(self.total_matched, "total_matched", min_value=0)
        kernel.require_strict_int(self.scanned_count, "scanned_count", min_value=0)
        _require_type("coverage", self.coverage, _cov.CoverageEnvelope)
        _require_type("proof_digest", self.proof_digest, kernel.Digest, opt=True)
        if type(self.stop_reason) is not str or self.stop_reason not in _STOP_REASONS:
            raise kernel.ValidationError("invalid_stop_reason", f"Invalid stop_reason: {self.stop_reason!r}.")
        if self.omitted_count is not None:
            kernel.require_strict_int(self.omitted_count, "omitted_count", min_value=0)


@dataclass(frozen=True, slots=True)
class PrefixLookupResult:
    """Unique/ambiguous/not-found prefix lookup result with explicit ``CoverageEnvelope``."""

    prefix: str
    status: PrefixLookupStatus
    matches: tuple[ObservationRow, ...]
    match: ObservationRow | None
    truncated: bool
    coverage: _cov.CoverageEnvelope

    def __post_init__(self) -> None:
        _require_type("prefix", self.prefix, str)
        if self.status not in _PREFIX_STATUSES:
            raise kernel.ValidationError("invalid_prefix_status", f"Invalid status: {self.status!r}.")
        matches = _typed_tuple("matches", self.matches, ObservationRow)
        object.__setattr__(self, "matches", matches)
        _require_type("match", self.match, ObservationRow, opt=True)
        if self.status == "unique" and (len(matches) != 1 or self.match != matches[0]):
            raise kernel.ValidationError("invalid_unique_match", "unique status requires exact single match.")
        if self.status != "unique" and self.match is not None:
            raise kernel.ValidationError("unexpected_match", "match must be None unless status is unique.")
        kernel.require_strict_bool(self.truncated, "truncated")
        _require_type("coverage", self.coverage, _cov.CoverageEnvelope)


@dataclass(frozen=True, slots=True)
class DashboardSummaryResult:
    """Aggregated exact counts and bounded fair samples with explicit ``CoverageEnvelope``."""

    phase_counts: Mapping[str, int]
    paused_queued_count: int
    total_tasks: int
    active_sample: tuple[ObservationRow, ...]
    recent_failed_sample: tuple[ObservationRow, ...]
    recent_terminal_sample: tuple[ObservationRow, ...]
    sampled_tasks: tuple[ObservationRow, ...]
    coverage: _cov.CoverageEnvelope

    def __post_init__(self) -> None:
        if not isinstance(self.phase_counts, Mapping):
            raise kernel.ValidationError("invalid_phase_counts", "phase_counts must be a mapping.")
        frozen = {
            str(p): kernel.require_strict_int(c, "phase_counts", min_value=0)
            for p, c in sorted(self.phase_counts.items())
            if c > 0
        }
        object.__setattr__(self, "phase_counts", MappingProxyType(frozen))
        kernel.require_strict_int(self.paused_queued_count, "paused_queued_count", min_value=0)
        kernel.require_strict_int(self.total_tasks, "total_tasks", min_value=0)
        for attr in ("active_sample", "recent_failed_sample", "recent_terminal_sample", "sampled_tasks"):
            object.__setattr__(self, attr, _typed_tuple(attr, getattr(self, attr), ObservationRow))
        _require_type("coverage", self.coverage, _cov.CoverageEnvelope)


@dataclass(frozen=True, slots=True)
class TaskReadinessExplanation:
    """Readiness diagnosis for one task with explicit ``CoverageEnvelope``."""

    task_id: str
    found: bool
    phase: str | None
    paused: bool | None
    group_name: str | None
    group_dispatch_state: str | None
    lane: str | None
    ready: bool
    reasons: tuple[str, ...]
    blocking_dependencies: tuple[str, ...]
    satisfied_dependencies: tuple[str, ...]
    coverage: _cov.CoverageEnvelope
    group_priority: str | None = None
    expedited: bool = False
    effective_priority: str | None = None
    queue_rank: int | None = None

    def __post_init__(self) -> None:
        _require_type("task_id", self.task_id, str)
        kernel.require_strict_bool(self.found, "found")
        if self.phase is not None and (type(self.phase) is not str or self.phase not in VALID_PHASES):
            raise kernel.ValidationError("invalid_task_phase", f"Invalid phase: {self.phase!r}.")
        if self.paused is not None:
            kernel.require_strict_bool(self.paused, "paused")
        _require_type("group_name", self.group_name, str, opt=True)
        _require_type("group_dispatch_state", self.group_dispatch_state, str, opt=True)
        if self.lane is not None and (type(self.lane) is not str or self.lane not in VALID_LANES):
            raise kernel.ValidationError("invalid_lane", f"Invalid lane: {self.lane!r}.")
        kernel.require_strict_bool(self.ready, "ready")
        for attr in ("reasons", "blocking_dependencies", "satisfied_dependencies"):
            object.__setattr__(self, attr, _typed_tuple(attr, getattr(self, attr), str))
        _require_type("coverage", self.coverage, _cov.CoverageEnvelope)
        _require_type("group_priority", self.group_priority, str, opt=True)
        kernel.require_strict_bool(self.expedited, "expedited")
        _require_type("effective_priority", self.effective_priority, str, opt=True)
        if self.queue_rank is not None:
            kernel.require_strict_int(self.queue_rank, "queue_rank")


class _BudgetedIo:
    """Unified ``WorkBudget`` admission adapter for ScopeFence CAS and CoW measured reads."""

    __slots__ = ("budget", "phase2_time_reserve_ms", "exhausted", "_pending_items", "_admit_read")

    def __init__(
        self,
        budget: kernel.WorkBudget | None,
        *,
        admit_read: Callable[[int], bool] | None = None,
    ) -> None:
        self.budget = budget
        self.phase2_time_reserve_ms = 0
        self.exhausted = False
        self._pending_items = 0
        self._admit_read = admit_read

    @property
    def has_read_gate(self) -> bool:
        return self._admit_read is not None

    def admit_attempt(self, max_bytes: int) -> Callable[[int], None] | None:
        if self._admit_read is not None and not self._admit_read(max_bytes):
            self.exhausted = True
            return None
        if self.budget is None:
            return lambda _actual_bytes: None
        res = self.budget.reserve(max_operations=1, max_bytes=max_bytes, allow_first_overrun=False)
        if res is None:
            self.exhausted = True
            return None

        def _commit(actual_bytes: int) -> None:
            assert self.budget is not None
            self.budget.commit(res, actual_operations=1, actual_bytes=actual_bytes)

        return _commit

    def admit_meta_batch(self) -> bool:
        if self.budget is None:
            return True
        res = self.budget.reserve(max_operations=1, max_bytes=0, allow_first_overrun=False)
        if res is None:
            self.exhausted = True
            return False
        self.budget.commit(res, actual_operations=1, actual_bytes=0)
        return True

    def check_time_reserve(self) -> None:
        if self.budget is not None and self.budget.remaining_ms() <= self.phase2_time_reserve_ms:
            self.exhausted = True
            raise _IoBudgetStopped

    def has_item_capacity(self) -> bool:
        if self.budget is None:
            return True
        if self.budget.snapshot().items_consumed + self._pending_items >= self.budget.policy.items_limit:
            self.exhausted = True
            return False
        return True

    def try_consume_item(self) -> bool:
        if not self.has_item_capacity():
            return False
        if self.budget is not None:
            self._pending_items += 1
        return True

    def commit_items(self) -> None:
        if self.budget is not None and self._pending_items > 0:
            count = self._pending_items
            self._pending_items = 0
            for _ in range(count):
                self.budget.consume_item()

    def read_manifest(
        self, cow: _cov.CowPageStore, rel_path: str, *, expected_digest: kernel.Digest | None
    ) -> dict[str, Any]:
        self.check_time_reserve()
        if self._admit_read is not None and not self._admit_read(_cov.COW_MANIFEST_MAX_BYTES):
            self.exhausted = True
            raise _IoBudgetStopped
        if self.budget is None:
            return cow.read_manifest(rel_path, expected_digest=expected_digest)
        res = self.budget.reserve(max_operations=1, max_bytes=_cov.COW_MANIFEST_MAX_BYTES, allow_first_overrun=False)
        if res is None:
            self.exhausted = True
            raise _IoBudgetStopped
        committed = False
        try:
            manifest, nbytes = cow.read_manifest_measured(
                rel_path, expected_digest=expected_digest, max_bytes=res.bytes
            )
            self.budget.commit(res, actual_operations=1, actual_bytes=nbytes)
            committed = True
            return manifest
        finally:
            if not committed and res.active:
                self.budget.commit(res, actual_operations=1, actual_bytes=res.bytes)

    def read_dir_node(self, cow: _cov.CowPageStore, dref: _cov.CowDirRef) -> _cov.CowPageDirNode:
        self.check_time_reserve()
        if self._admit_read is not None and not self._admit_read(_cov.COW_PAGE_MAX_BYTES):
            self.exhausted = True
            raise _IoBudgetStopped
        if self.budget is None:
            return cow.read_dir_node(dref.dir_path, expected_digest=dref.content_digest)
        res = self.budget.reserve(max_operations=1, max_bytes=_cov.COW_PAGE_MAX_BYTES, allow_first_overrun=False)
        if res is None:
            self.exhausted = True
            raise _IoBudgetStopped
        committed = False
        try:
            node, nbytes = cow.read_dir_node_measured(
                dref.dir_path, expected_digest=dref.content_digest, max_bytes=res.bytes
            )
            self.budget.commit(res, actual_operations=1, actual_bytes=nbytes)
            committed = True
            return node
        finally:
            if not committed and res.active:
                self.budget.commit(res, actual_operations=1, actual_bytes=res.bytes)

    def read_page(self, cow: _cov.CowPageStore, ref: _cov.CowPageRef) -> _cov.CowPageEnvelope:
        self.check_time_reserve()
        if self._admit_read is not None and not self._admit_read(OBSERVATION_PAGE_MAX_BYTES):
            self.exhausted = True
            raise _IoBudgetStopped
        if self.budget is None:
            return cow.read_page(
                ref.page_path, expected_digest=ref.content_digest, max_bytes=OBSERVATION_PAGE_MAX_BYTES
            )
        res = self.budget.reserve(max_operations=1, max_bytes=OBSERVATION_PAGE_MAX_BYTES, allow_first_overrun=False)
        if res is None:
            self.exhausted = True
            raise _IoBudgetStopped
        committed = False
        try:
            env, nbytes = cow.read_page_measured(ref.page_path, expected_digest=ref.content_digest, max_bytes=res.bytes)
            self.budget.commit(res, actual_operations=1, actual_bytes=nbytes)
            committed = True
            return env
        finally:
            if not committed and res.active:
                self.budget.commit(res, actual_operations=1, actual_bytes=res.bytes)


@dataclass(slots=True)
class _ShardHandle:
    shard_hex: str
    scope_key: kernel.ScopeKey
    cow: _cov.CowPageStore
    manifest: dict[str, Any]
    entry_count: int
    phase_counts: dict[str, int]
    paused_queued_count: int
    view_counts: dict[str, int]


class _LazyViewStream:
    """Lazy sorted page stream over one ``(shard, view_tag, [min_key, max_key])`` interval."""

    __slots__ = ("_cow", "_io", "_refs_iter", "_decode_fn", "_min_key", "_max_key", "_seek_after", "_buf", "_pos")

    def __init__(
        self,
        shard: _ShardHandle,
        io: _BudgetedIo,
        *,
        min_key: tuple[Any, ...],
        max_key: tuple[Any, ...],
        decode_fn: Callable[[Mapping[str, Any]], tuple[tuple[Any, ...], Any]],
        seek_after: tuple[Any, ...] | None = None,
        predicate: Callable[[_cov.CowPageRef | _cov.CowDirRef], bool] | None = None,
    ) -> None:
        self._cow = shard.cow
        self._io = io
        self._decode_fn = decode_fn
        self._min_key = min_key
        self._max_key = max_key
        self._seek_after = seek_after
        effective_min = min_key if seek_after is None or min_key >= seek_after else seek_after
        self._refs_iter: Iterator[_cov.CowPageRef] = shard.cow.iter_page_refs_in_range(
            shard.manifest,
            min_key=effective_min,
            max_key=max_key,
            predicate=predicate,
            read_dir_fn=lambda dref: io.read_dir_node(shard.cow, dref),
        )
        self._buf: list[tuple[tuple[Any, ...], Any]] = []
        self._pos = 0

    def next_item(self) -> tuple[tuple[Any, ...], Any] | None:
        while True:
            if self._pos < len(self._buf):
                item = self._buf[self._pos]
                self._pos += 1
                return item
            ref = next(self._refs_iter, None)
            if ref is None:
                return None
            if self._seek_after is not None and ref.max_key <= self._seek_after:
                continue
            env = self._io.read_page(self._cow, ref)
            decoded = [self._decode_fn(raw) for raw in env.entries]
            start = (
                bisect_right(decoded, self._seek_after, key=lambda pair: pair[0])
                if self._seek_after is not None
                else bisect_left(decoded, self._min_key, key=lambda pair: pair[0])
            )
            end = bisect_right(decoded, self._max_key, key=lambda pair: pair[0])
            decoded = decoded[start:end]
            if not decoded:
                continue
            self._buf = decoded
            self._pos = 1
            return decoded[0]


class _LazyKWayMerge:
    """Lazy-refill k-way merge yielding globally sorted ``(merge_key, item)`` across streams."""

    __slots__ = ("_heap", "_pending_refill", "_next_sid", "_streams")

    def __init__(
        self,
        streams: Sequence[tuple[_LazyViewStream, Callable[[tuple[Any, ...], Any], tuple[Any, ...]]]],
    ) -> None:
        self._heap: list[tuple[tuple[Any, ...], int, Any, _LazyViewStream, Callable[..., tuple[Any, ...]]]] = []
        self._pending_refill: tuple[int, _LazyViewStream, Callable[..., tuple[Any, ...]]] | None = None
        self._next_sid = 0
        self._streams = list(streams)

    def prime(self) -> None:
        """Prime all streams before emitting any item (ensures global minimum)."""
        for stream, merge_key_fn in self._streams:
            first = stream.next_item()
            if first is not None:
                raw_key, obj = first
                mkey = merge_key_fn(raw_key, obj)
                heapq.heappush(self._heap, (mkey, self._next_sid, obj, stream, merge_key_fn))
                self._next_sid += 1

    def next_item(self) -> tuple[tuple[Any, ...], Any] | None:
        if self._pending_refill is not None:
            sid, stream, merge_key_fn = self._pending_refill
            self._pending_refill = None
            nxt = stream.next_item()
            if nxt is not None:
                raw_key, obj = nxt
                mkey = merge_key_fn(raw_key, obj)
                heapq.heappush(self._heap, (mkey, sid, obj, stream, merge_key_fn))
        if not self._heap:
            return None
        mkey, sid, obj, stream, merge_key_fn = heapq.heappop(self._heap)
        self._pending_refill = (sid, stream, merge_key_fn)
        return mkey, obj


class _PrimaryHydrator:
    """Per-shard cached View '0' primary row hydrator bounded through ``_BudgetedIo``."""

    __slots__ = ("_shards", "_io", "_page_cache", "_row_cache")

    def __init__(self, shards: Mapping[str, _ShardHandle], io: _BudgetedIo) -> None:
        self._shards = shards
        self._io = io
        self._page_cache: dict[tuple[str, str], dict[str, ObservationRow]] = {}
        self._row_cache: dict[str, ObservationRow] = {}

    def seed(self, row: ObservationRow) -> None:
        self._row_cache[row.task_id] = row

    def hydrate_one(self, task_id: str, *, cache: bool = True) -> ObservationRow:
        if cache:
            cached = self._row_cache.get(task_id)
            if cached is not None:
                return cached
        hx = observation_shard_hex(task_id)
        shard = self._shards.get(hx)
        if shard is None or shard.view_counts["0"] == 0:
            raise _cov.ProjectionUnavailableError(
                "corrupt_observation_secondary_ref",
                f"Secondary view references missing primary task {task_id!r} in shard {hx}.",
                reason=_cov.ProjectionReasonCode.DIGEST_MISMATCH.to_ref(),
            )
        pk = primary_key(task_id)
        for ref in shard.cow.iter_page_refs_in_range(
            shard.manifest,
            min_key=pk,
            max_key=pk,
            read_dir_fn=lambda dref: self._io.read_dir_node(shard.cow, dref),
        ):
            cache_key = (hx, ref.page_path)
            page_map = self._page_cache.get(cache_key) if cache else None
            if page_map is None:
                env = self._io.read_page(shard.cow, ref)
                if not cache:
                    for raw in env.entries:
                        row = ObservationRow.from_dict(raw)
                        if row.task_id == task_id:
                            return row
                    continue
                page_map = {}
                for raw in env.entries:
                    row = ObservationRow.from_dict(raw)
                    page_map[row.task_id] = row
                    self._row_cache[row.task_id] = row
                self._page_cache[cache_key] = page_map
            found = page_map.get(task_id)
            if found is not None:
                return found
        raise _cov.ProjectionUnavailableError(
            "corrupt_observation_secondary_ref",
            f"Primary View '0' missing task {task_id!r} in shard {hx}.",
            reason=_cov.ProjectionReasonCode.DIGEST_MISMATCH.to_ref(),
        )


@dataclass(slots=True)
class _SessionState:
    vector: _cov.CoverageVector
    shards: dict[str, _ShardHandle]
    phase_counts: dict[str, int]
    paused_queued_count: int
    total_entries: int
    io: _BudgetedIo
    phase2_hold: kernel.BudgetReservation | None

    def release_hold(self) -> None:
        if self.phase2_hold is not None and self.phase2_hold.active:
            self.phase2_hold.release()


class ObservationQueryStore:
    """Zero-write bounded query entry point across all 16 observation shards."""

    def __init__(
        self,
        obs_index: ObservationIndex,
        *,
        dependency_index: _dep.DependencyIndex | None = None,
        verifier: _cov.CoverageVerifier | None = None,
        reader: project.ProjectTruthReader | None = None,
        storage: _storage.DurableStore | None = None,
        locks: project.ProjectLockManager | None = None,
        codec: _storage.StrictJsonCodec | None = None,
    ) -> None:
        if not isinstance(obs_index, ObservationIndex):
            raise kernel.ValidationError("invalid_obs_index", "Expected ObservationIndex instance.")
        self._obs_index = obs_index
        self._layout = obs_index.layout
        self._storage = storage if storage is not None else _storage.DurableStore()
        self._locks = locks if locks is not None else project.ProjectLockManager(self._layout)
        self._dependency_index = dependency_index
        self._codec = codec if codec is not None else _storage.StrictJsonCodec()
        self._project_id: kernel.ProjectId | None = None
        self._reader = reader or project.ProjectTruthReader(
            self._layout, storage=self._storage, locks=self._locks, project_id_resolver=self._pid
        )
        self._verifier = verifier

    def _pid(self) -> kernel.ProjectId:
        if self._project_id is None:
            cached = self._reader.cached_project_id
            self._project_id = cached if cached is not None else self._reader.read_project_identity().project_id
        return self._project_id

    def _get_verifier(self) -> _cov.CoverageVerifier:
        if self._verifier is None:
            self._verifier = _cov.CoverageVerifier(
                self._layout,
                project_id=self._pid(),
                reader=self._reader,
                storage=self._storage,
                locks=self._locks.hierarchy,
            )
        return self._verifier

    def _open_session(
        self,
        *,
        scopes: tuple[kernel.ScopeKey, ...] = _ALL_SCOPES,
        budget: kernel.WorkBudget | None = None,
        expected_vector_digest: kernel.Digest | None = None,
        load_manifests: bool = True,
        admit_read: Callable[[int], bool] | None = None,
    ) -> tuple[_SessionState | None, _cov.CoverageEnvelope | None]:
        """Run Phase-1 capture, reserve untouched ``phase2_hold``, and load validated observation manifests."""
        if budget is not None and type(budget) is not kernel.WorkBudget:
            raise kernel.ValidationError("invalid_budget", "budget must be a WorkBudget or None.")
        _require_type("expected_vector_digest", expected_vector_digest, kernel.Digest, opt=True)
        io = _BudgetedIo(budget, admit_read=admit_read)
        phase2_hold: kernel.BudgetReservation | None = None
        handed_off = False
        try:
            if (
                admit_read is not None
                and self._verifier is None
                and self._project_id is None
                and self._reader.cached_project_id is None
            ):
                if not admit_read(project.IDENTITY_MAX_BYTES):
                    io.exhausted = True
                    return None, _budget_exhausted_env(scopes)
            verifier = self._get_verifier()
            if admit_read is not None and verifier._reader.cached_project_id is None:
                if not admit_read(project.IDENTITY_MAX_BYTES):
                    io.exhausted = True
                    return None, _budget_exhausted_env(scopes)
                verifier._reader.read_project_identity()
            before_snap = budget.snapshot() if budget is not None else None
            t0_ms = budget.elapsed_ms() if budget is not None else 0
            check1, vector = verifier.capture_vector_checked(
                "observation",
                scopes,
                include_catalog=False,
                admit_attempt=io.admit_attempt if (budget is not None or io.has_read_gate) else None,
                admit_meta_batch=io.admit_meta_batch if budget is not None else None,
            )
            if check1.verdict is not kernel.ProofVerdict.VERIFIED or vector is None:
                return None, check1.envelope
            if expected_vector_digest is not None:
                cur_digest = _cov.compute_coverage_proof_digest(verifier.project_id, vector)
                if cur_digest != expected_vector_digest:
                    return None, _cov.CoverageEnvelope(
                        _cov.CoverageState.UNVERIFIED,
                        kernel.ProofVerdict.STALE,
                        _cov.ProjectionReasonCode.VECTOR_CHANGED.to_ref(),
                        scopes,
                    )

            if budget is not None and before_snap is not None:
                after_snap = budget.snapshot()
                p1_ops_used = after_snap.operations_consumed - before_snap.operations_consumed
                p1_elapsed_ms = max(0, budget.elapsed_ms() - t0_ms)
                budget_total_ms = max(1, (after_snap.deadline_ns - after_snap.started_ns) // 1_000_000)
                io.phase2_time_reserve_ms = max(min(200, budget_total_ms // 2), 2 * p1_elapsed_ms)
                p2_ops = max(len(scopes), p1_ops_used) * 2
                p2_bytes = 2 * len(scopes) * project.SCOPE_FENCE_MAX_BYTES
                phase2_hold = budget.reserve(max_operations=p2_ops, max_bytes=p2_bytes, allow_first_overrun=False)
                if phase2_hold is None:
                    io.exhausted = True
                    return None, _budget_exhausted_env(scopes)

            shards: dict[str, _ShardHandle] = {}
            totals: dict[str, int] = {}
            paused_total = 0
            total_entries = 0
            if load_manifests:
                for entry in vector.entries:
                    if entry.view_root is None:
                        continue
                    hx = entry.scope_key.value.removeprefix("obs:")
                    cow = self._obs_index.cow_store_for_shard(hx, project_id=verifier.project_id)
                    try:
                        manifest = io.read_manifest(cow, entry.view_root, expected_digest=entry.view_root_digest)
                        entry_count, phase_counts, paused, view_counts = validate_observation_manifest_meta(manifest)
                    except _IoBudgetStopped:
                        return None, _budget_exhausted_env(scopes)
                    except _PASSTHROUGH:
                        raise
                    except _READ_ERRORS as exc:
                        return None, _err_env(exc, (entry.scope_key,))
                    shards[hx] = _ShardHandle(
                        shard_hex=hx,
                        scope_key=entry.scope_key,
                        cow=cow,
                        manifest=manifest,
                        entry_count=entry_count,
                        phase_counts=phase_counts,
                        paused_queued_count=paused,
                        view_counts=view_counts,
                    )
                    for phase_name, cnt in phase_counts.items():
                        totals[phase_name] = totals.get(phase_name, 0) + cnt
                    paused_total += paused
                    total_entries += entry_count

            session = _SessionState(
                vector=vector,
                shards=shards,
                phase_counts=dict(sorted(totals.items())),
                paused_queued_count=paused_total,
                total_entries=total_entries,
                io=io,
                phase2_hold=phase2_hold,
            )
            handed_off = True
            return session, None
        except _PASSTHROUGH:
            raise
        except _READ_ERRORS as exc:
            return None, _err_env(exc, scopes)
        finally:
            if not handed_off and phase2_hold is not None and phase2_hold.active:
                phase2_hold.release()

    def _finalize_session(
        self,
        session: _SessionState,
        *,
        scopes: tuple[kernel.ScopeKey, ...] = _ALL_SCOPES,
    ) -> tuple[_cov.CoverageCheckResult | None, _cov.CoverageEnvelope | None]:
        """Release ``phase2_hold``, run Phase-2 ``finalize_proof``, and enforce post-Phase-2 deadline."""
        session.release_hold()
        budget = session.io.budget
        try:
            check2 = self._get_verifier().finalize_proof(
                session.vector,
                admit_attempt=session.io.admit_attempt if (budget is not None or session.io.has_read_gate) else None,
                admit_meta_batch=session.io.admit_meta_batch if budget is not None else None,
            )
        except _PASSTHROUGH:
            raise
        except _READ_ERRORS as exc:
            return None, _err_env(exc, scopes)
        if check2.verdict is not kernel.ProofVerdict.VERIFIED or check2.proof is None:
            return None, check2.envelope
        # Explicit post-Phase-2 soft-deadline guard (R5-1): discard proof & partial progress on overrun.
        if budget is not None and (budget.deadline_exceeded() or budget.snapshot().deadline_overrun_ms > 0):
            return None, _budget_exhausted_env(scopes)
        session.io.commit_items()
        return check2, None

    def _fail_page(
        self,
        env: _cov.CoverageEnvelope,
        *,
        is_group_members: bool = False,
    ) -> Any:
        is_budget = env.reason == _cov.ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref()
        cls = GroupMemberPageResult if is_group_members else _PageResultBase
        return cls(
            items=(),
            next_cursor=None,
            has_more=is_budget,
            total_matched=None,
            scanned_count=0,
            coverage=env,
            proof_digest=None,
            stop_reason="budget_exhausted" if is_budget else "exhausted",
            omitted_count=None,
        )

    def _parse_cursor(
        self,
        cursor: ObservationCursor | str | None,
        *,
        kind: CursorKind,
        filter_digest: kernel.Digest,
        candidate_limit: int | None,
    ) -> tuple[ObservationCursor | None, _cov.CoverageEnvelope | None]:
        if cursor is None:
            return None, None
        if isinstance(cursor, ObservationCursor):
            parsed = cursor
        else:
            try:
                parsed = ObservationCursor.decode(cursor, codec=self._codec)
            except kernel.ValidationError:
                return None, _cursor_env(corrupt=True)
        if parsed.kind != kind or parsed.filter_digest != filter_digest:
            return None, _cursor_env(corrupt=False)
        if candidate_limit is not None and parsed.emitted_count > candidate_limit:
            return None, _cursor_env(corrupt=True)
        return parsed, None

    def _execute_paged_stream(
        self,
        *,
        session: _SessionState,
        kind: CursorKind,
        merge: _LazyKWayMerge,
        match_fn: Callable[[Any], bool],
        hydrate_fn: Callable[[Any], Any] | None,
        watermark_fn: Callable[[Any], tuple[str, ...]],
        parsed: ObservationCursor | None,
        inc_digest: kernel.Digest,
        filter_digest: kernel.Digest,
        page_size: int,
        candidate_limit: int | None,
        manifest_total: int | None,
        allow_short_page: bool,
        require_non_empty_short: bool,
        hydrate_for_lookahead: bool = False,
    ) -> tuple[
        tuple[Any, ...],
        str | None,
        bool,
        int | None,
        int,
        _cov.CoverageEnvelope,
        kernel.Digest | None,
        StopReason,
        int | None,
    ]:
        """Core bounded stream engine implementing Case A, Case B, truncation-probe, and Phase-2 finalization."""
        try:
            prior = 0 if parsed is None else parsed.emitted_count
            if candidate_limit is not None:
                remaining = candidate_limit - prior
                effective_limit = min(page_size, remaining)
            else:
                remaining = None
                effective_limit = page_size

            is_truncation_probe = candidate_limit is not None and remaining == 0
            manifest_truncated = (
                manifest_total is not None and candidate_limit is not None and manifest_total > candidate_limit
            )
            manifest_omitted = (
                (manifest_total - candidate_limit)
                if manifest_truncated and manifest_total is not None and candidate_limit is not None
                else 0
            )

            items: list[Any] = []
            scanned = 0
            scan_watermark: tuple[str, ...] | None = None
            budget_stopped = False
            found_extra_match = False
            eos_reached = False

            try:
                merge.prime()
                if is_truncation_probe:
                    # Truncation-probe continuation (remaining == 0): emit items=(), probe for 1 extra match.
                    while True:
                        nxt = merge.next_item()
                        if nxt is None:
                            eos_reached = True
                            break
                        _mkey, raw_obj = nxt
                        scanned += 1
                        if not match_fn(raw_obj):
                            scan_watermark = watermark_fn(raw_obj)
                            continue
                        if hydrate_fn is not None and hydrate_for_lookahead:
                            row = hydrate_fn(raw_obj)
                            if row is None:
                                scan_watermark = watermark_fn(raw_obj)
                                continue
                        found_extra_match = True
                        break
                else:
                    # Phase 1 of scan: collect up to effective_limit matching items.
                    while len(items) < effective_limit:
                        nxt = merge.next_item()
                        if nxt is None:
                            eos_reached = True
                            break
                        _mkey, raw_obj = nxt
                        scanned += 1
                        if not match_fn(raw_obj):
                            scan_watermark = watermark_fn(raw_obj)
                            continue
                        if hydrate_fn is None:
                            if not session.io.try_consume_item():
                                budget_stopped = True
                                break
                            items.append(raw_obj)
                            scan_watermark = watermark_fn(raw_obj)
                        elif hydrate_for_lookahead:
                            row = hydrate_fn(raw_obj)
                            if row is None:
                                scan_watermark = watermark_fn(raw_obj)
                                continue
                            if not session.io.try_consume_item():
                                budget_stopped = True
                                break
                            items.append(row)
                            scan_watermark = watermark_fn(row)
                        else:
                            if not session.io.has_item_capacity():
                                budget_stopped = True
                                break
                            row = hydrate_fn(raw_obj)
                            if row is None:
                                scan_watermark = watermark_fn(raw_obj)
                                continue
                            session.io.try_consume_item()
                            items.append(row)
                            scan_watermark = watermark_fn(row)

                    # Phase 2 of scan: +1 lookahead when not already at EOS or stopped by budget.
                    if not eos_reached and not budget_stopped:
                        need_lookahead = True
                        if (
                            manifest_total is not None
                            and candidate_limit is not None
                            and prior + len(items) == candidate_limit
                        ):
                            # Manifest-known total already proves truncation vs exact fit at cap.
                            need_lookahead = False
                        if need_lookahead:
                            while True:
                                nxt = merge.next_item()
                                if nxt is None:
                                    eos_reached = True
                                    break
                                _mkey, raw_obj = nxt
                                scanned += 1
                                if not match_fn(raw_obj):
                                    scan_watermark = watermark_fn(raw_obj)
                                    continue
                                if hydrate_fn is not None and hydrate_for_lookahead:
                                    row = hydrate_fn(raw_obj)
                                    if row is None:
                                        scan_watermark = watermark_fn(raw_obj)
                                        continue
                                found_extra_match = True
                                # Do NOT advance scan_watermark past the +1 lookahead match!
                                break
            except _IoBudgetStopped:
                budget_stopped = True
            except _PASSTHROUGH:
                raise
            except _READ_ERRORS as exc:
                env = _err_env(exc, _ALL_SCOPES)
                return (), None, False, None, 0, env, None, "exhausted", None

            # Check whether budget stopped before making valid progress.
            if budget_stopped:
                if require_non_empty_short:
                    if not allow_short_page or not items:
                        return (
                            (),
                            None,
                            True,
                            None,
                            0,
                            _budget_exhausted_env(_ALL_SCOPES),
                            None,
                            "budget_exhausted",
                            None,
                        )
                else:
                    if not items and scan_watermark is None:
                        return (
                            (),
                            None,
                            True,
                            None,
                            0,
                            _budget_exhausted_env(_ALL_SCOPES),
                            None,
                            "budget_exhausted",
                            None,
                        )

            # Release phase2_hold and run Phase-2 finalize_proof + post-Phase-2 deadline check.
            check2, fin_err = self._finalize_session(session, scopes=_ALL_SCOPES)
            if fin_err is not None or check2 is None or check2.proof is None:
                env = fin_err or _budget_exhausted_env(_ALL_SCOPES)
                is_b = env.reason == _cov.ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref()
                return (), None, is_b, None, 0, env, None, ("budget_exhausted" if is_b else "exhausted"), None

            proof_digest = check2.proof.proof_digest
            verified_env = check2.envelope

            # Build result envelope, cursor, total_matched, omitted_count, stop_reason.
            if is_truncation_probe:
                if found_extra_match:
                    env = _cov.CoverageEnvelope(
                        _cov.CoverageState.PARTIAL, kernel.ProofVerdict.INCOMPLETE, omitted_count=0
                    )
                    return (), None, False, None, scanned, env, proof_digest, "candidate_limit", None
                if eos_reached:
                    return (), None, False, None, scanned, verified_env, proof_digest, "exhausted", 0
                # budget_stopped with scan_watermark > incoming_cursor
                assert scan_watermark is not None
                assert candidate_limit is not None
                nxt_cur = ObservationCursor(
                    kind, inc_digest, filter_digest, scan_watermark, emitted_count=candidate_limit
                ).encode(codec=self._codec)
                return (), nxt_cur, True, None, scanned, verified_env, proof_digest, "budget_exhausted", None

            # Normal collection (remaining is None or remaining > 0)
            if budget_stopped:
                assert scan_watermark is not None
                emitted_total = prior + len(items)
                nxt_cur = ObservationCursor(
                    kind, inc_digest, filter_digest, scan_watermark, emitted_count=emitted_total
                ).encode(codec=self._codec)
                if manifest_truncated:
                    env = _cov.CoverageEnvelope(
                        _cov.CoverageState.PARTIAL, kernel.ProofVerdict.INCOMPLETE, omitted_count=manifest_omitted
                    )
                    return (
                        tuple(items),
                        nxt_cur,
                        True,
                        None,
                        scanned,
                        env,
                        proof_digest,
                        "budget_exhausted",
                        manifest_omitted,
                    )
                total_out = manifest_total if manifest_total is not None else None
                return (
                    tuple(items),
                    nxt_cur,
                    True,
                    total_out,
                    scanned,
                    verified_env,
                    proof_digest,
                    "budget_exhausted",
                    None,
                )

            # Case A: manifest_total is known.
            if manifest_total is not None:
                if manifest_truncated:
                    assert candidate_limit is not None
                    at_cap = prior + len(items) >= candidate_limit
                    env = _cov.CoverageEnvelope(
                        _cov.CoverageState.PARTIAL, kernel.ProofVerdict.INCOMPLETE, omitted_count=manifest_omitted
                    )
                    if at_cap or not found_extra_match:
                        return (
                            tuple(items),
                            None,
                            False,
                            None,
                            scanned,
                            env,
                            proof_digest,
                            "candidate_limit",
                            manifest_omitted,
                        )
                    last_wm = watermark_fn(items[-1])
                    nxt_cur = ObservationCursor(
                        kind, inc_digest, filter_digest, last_wm, emitted_count=prior + len(items)
                    ).encode(codec=self._codec)
                    return (
                        tuple(items),
                        nxt_cur,
                        True,
                        None,
                        scanned,
                        env,
                        proof_digest,
                        "page_full",
                        manifest_omitted,
                    )
                if found_extra_match:
                    last_wm = watermark_fn(items[-1])
                    nxt_cur = ObservationCursor(
                        kind, inc_digest, filter_digest, last_wm, emitted_count=prior + len(items)
                    ).encode(codec=self._codec)
                    return (
                        tuple(items),
                        nxt_cur,
                        True,
                        manifest_total,
                        scanned,
                        verified_env,
                        proof_digest,
                        "page_full",
                        0,
                    )
                return tuple(items), None, False, manifest_total, scanned, verified_env, proof_digest, "exhausted", 0

            # Case B: manifest_total is None (residual-filtered or group members).
            if found_extra_match:
                if candidate_limit is not None and prior + len(items) == candidate_limit:
                    env = _cov.CoverageEnvelope(
                        _cov.CoverageState.PARTIAL, kernel.ProofVerdict.INCOMPLETE, omitted_count=0
                    )
                    return tuple(items), None, False, None, scanned, env, proof_digest, "candidate_limit", None
                last_wm = watermark_fn(items[-1])
                nxt_cur = ObservationCursor(
                    kind, inc_digest, filter_digest, last_wm, emitted_count=prior + len(items)
                ).encode(codec=self._codec)
                return tuple(items), nxt_cur, True, None, scanned, verified_env, proof_digest, "page_full", None

            # EOS reached with <= effective_limit matches.
            live_total = len(items) if parsed is None else None
            return tuple(items), None, False, live_total, scanned, verified_env, proof_digest, "exhausted", 0
        finally:
            session.release_hold()

    # ------------------------------------------------------------------
    # Path G1: Compact Group Members (View "1" only, 0 primary hydrations)
    # ------------------------------------------------------------------

    def list_group_members(
        self,
        *,
        group: str,
        phase: str | None = None,
        paused: bool | None = None,
        lane: str | None = None,
        page_size: int = 200,
        cursor: ObservationCursor | str | None = None,
        candidate_limit: int | None = None,
        expected_vector_digest: kernel.Digest | None = None,
        allow_short_page: bool = True,
        budget: kernel.WorkBudget | None = None,
    ) -> GroupMemberPageResult:
        """Return compact ``GroupMemberRow``s for ``group`` directly from View '1' (0 primary hydrations)."""
        kernel.GroupName(group)
        _validate_filters(phase, group, None, paused, lane)
        kernel.require_strict_int(page_size, "page_size", min_value=1)
        if candidate_limit is not None:
            kernel.require_strict_int(candidate_limit, "candidate_limit", min_value=1)
        kernel.require_strict_bool(allow_short_page, "allow_short_page")

        f_digest = _digest_obj(
            {
                "query": "group_members",
                "group_name": group,
                "phase": phase,
                "paused": paused,
                "lane": lane,
                "candidate_limit": candidate_limit,
            }
        )
        parsed, cur_err = self._parse_cursor(
            cursor, kind="tasks", filter_digest=f_digest, candidate_limit=candidate_limit
        )
        if cur_err is not None:
            return self._fail_page(cur_err, is_group_members=True)

        session, open_err = self._open_session(
            scopes=_ALL_SCOPES, budget=budget, expected_vector_digest=expected_vector_digest, load_manifests=True
        )
        if open_err is not None or session is None:
            return self._fail_page(open_err or _budget_exhausted_env(_ALL_SCOPES), is_group_members=True)

        try:
            inc_digest = _incarnation_digest(session.vector)
            if parsed is not None and parsed.incarnation_digest != inc_digest:
                return self._fail_page(_cursor_env(corrupt=False, dirty=_ALL_SCOPES), is_group_members=True)

            min_k = group_key(group, "")
            max_k = group_key(group, "~")
            seek_after = group_key(group, parsed.sort_key[0]) if parsed is not None else None

            def _decode_g(raw: Mapping[str, Any]) -> tuple[tuple[str, ...], GroupMemberRow]:
                row = GroupMemberRow.from_dict(raw)
                return group_key(row.group_name, row.task_id), row

            streams: list[tuple[_LazyViewStream, Callable[[tuple[Any, ...], Any], tuple[Any, ...]]]] = []
            for hx in _ALL_SHARDS:
                shard = session.shards.get(hx)
                if shard is None or shard.view_counts["1"] == 0:
                    continue
                streams.append(
                    (
                        _LazyViewStream(
                            shard, session.io, min_key=min_k, max_key=max_k, decode_fn=_decode_g, seek_after=seek_after
                        ),
                        lambda _k, row: (row.task_id,),
                    )
                )
            merge = _LazyKWayMerge(streams)

            def _match(row: GroupMemberRow) -> bool:
                return (
                    row.group_name == group
                    and (phase is None or row.phase == phase)
                    and (paused is None or row.paused is paused)
                    and (lane is None or row.lane == lane)
                )

            res = self._execute_paged_stream(
                session=session,
                kind="tasks",
                merge=merge,
                match_fn=_match,
                hydrate_fn=None,
                watermark_fn=lambda row: (row.task_id,),
                parsed=parsed,
                inc_digest=inc_digest,
                filter_digest=f_digest,
                page_size=page_size,
                candidate_limit=candidate_limit,
                manifest_total=None,
                allow_short_page=allow_short_page,
                require_non_empty_short=True,
            )
            return GroupMemberPageResult(*res)
        finally:
            session.release_hold()

    # ------------------------------------------------------------------
    # Paths T1-T4: list_tasks
    # ------------------------------------------------------------------

    def _execute_latest_tasks_page(
        self,
        *,
        session: _SessionState,
        merge: _LazyKWayMerge,
        match_fn: Callable[[Any], bool],
        hydrate_fn: Callable[[Any], ObservationRow | None] | None,
        compact_key_fn: Callable[[Any], tuple[int, str]] | None,
        parsed: ObservationCursor | None,
        inc_digest: kernel.Digest,
        filter_digest: kernel.Digest,
        page_size: int,
        candidate_limit: int | None,
        manifest_total: int | None,
    ) -> TaskPageResult:
        """Select bounded top-K compact candidates before hydrating full primary rows for ``order='latest'``."""
        prior = 0 if parsed is None else parsed.emitted_count
        effective_limit = min(page_size, candidate_limit - prior) if candidate_limit is not None else page_size
        cursor_key: tuple[int, str] | None = None
        if parsed is not None and len(parsed.sort_key) == 2:
            raw_cur_ts, raw_cur_tid = parsed.sort_key
            cur_ts_us = int(raw_cur_ts) if raw_cur_ts.isdigit() else encode_utc_us(raw_cur_ts)
            cursor_key = (cur_ts_us, raw_cur_tid)

        keep = max(1, effective_limit + 1) if effective_limit > 0 else 1
        top_heap: list[tuple[int, str, int, Any]] = []
        seq = 0
        scanned = 0
        budget_hit = False
        try:
            merge.prime()
            while True:
                raw_res = merge.next_item()
                if raw_res is None:
                    break
                _, obj = raw_res
                scanned += 1
                if not match_fn(obj):
                    continue
                if compact_key_fn is not None:
                    ts_us, tid = compact_key_fn(obj)
                    candidate: Any = obj
                else:
                    row = hydrate_fn(obj) if hydrate_fn is not None else obj
                    if row is None:
                        continue
                    ts_raw = row.phase_changed_at or row.created_at or ""
                    ts_us = encode_utc_us(ts_raw) if ts_raw else 0
                    tid = row.task_id
                    candidate = row
                if cursor_key is not None and (ts_us, tid) >= cursor_key:
                    continue
                seq += 1
                entry = (ts_us, tid, seq, candidate)
                if len(top_heap) < keep:
                    heapq.heappush(top_heap, entry)
                elif entry[:2] > top_heap[0][:2]:
                    heapq.heapreplace(top_heap, entry)
        except _IoBudgetStopped:
            budget_hit = True

        ordered = sorted(top_heap, key=lambda e: (e[0], e[1]), reverse=True)
        selected = ordered[:effective_limit] if effective_limit > 0 else []
        emitted: list[ObservationRow] = []
        try:
            for _ts_us, _tid, _seq, candidate in selected:
                if not session.io.try_consume_item():
                    budget_hit = True
                    break
                row = hydrate_fn(candidate) if (compact_key_fn is not None and hydrate_fn is not None) else candidate
                if row is not None:
                    emitted.append(row)
        except _IoBudgetStopped:
            budget_hit = True
        page_items = tuple(emitted)
        has_extra = len(ordered) > len(page_items)
        at_cap = candidate_limit is not None and (prior + len(page_items)) >= candidate_limit
        check2, fin_err = self._finalize_session(session, scopes=_ALL_SCOPES)
        if fin_err is not None or check2 is None or check2.proof is None:
            return self._task_fail(fin_err or _budget_exhausted_env(_ALL_SCOPES))
        proof_digest = check2.proof.proof_digest
        verified_env = check2.envelope
        if budget_hit:
            # Never emit a global-order continuation cursor from an incomplete unordered scan.
            env = _cov.CoverageEnvelope(
                _cov.CoverageState.PARTIAL,
                kernel.ProofVerdict.INCOMPLETE,
                reason=_cov.ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref(),
            )
            return TaskPageResult(
                items=page_items,
                next_cursor=None,
                has_more=False,
                total_matched=None,
                scanned_count=scanned,
                coverage=env,
                proof_digest=proof_digest,
                stop_reason="budget_exhausted",
                omitted_count=None,
            )
        if has_extra and at_cap:
            env = _cov.CoverageEnvelope(_cov.CoverageState.PARTIAL, kernel.ProofVerdict.INCOMPLETE, omitted_count=0)
            return TaskPageResult(
                items=page_items,
                next_cursor=None,
                has_more=False,
                total_matched=None,
                scanned_count=scanned,
                coverage=env,
                proof_digest=proof_digest,
                stop_reason="candidate_limit",
                omitted_count=None,
            )
        if has_extra and page_items:
            last_entry = ordered[len(page_items) - 1]
            nxt_cur = ObservationCursor(
                "tasks",
                inc_digest,
                filter_digest,
                (str(last_entry[0]), last_entry[1]),
                emitted_count=prior + len(page_items),
            ).encode(codec=self._codec)
            return TaskPageResult(
                items=page_items,
                next_cursor=nxt_cur,
                has_more=True,
                total_matched=manifest_total,
                scanned_count=scanned,
                coverage=verified_env,
                proof_digest=proof_digest,
                stop_reason="page_full",
                omitted_count=0 if manifest_total is not None else None,
            )
        total_out = manifest_total if manifest_total is not None else (len(page_items) if parsed is None else None)
        return TaskPageResult(
            items=page_items,
            next_cursor=None,
            has_more=False,
            total_matched=total_out,
            scanned_count=scanned,
            coverage=verified_env,
            proof_digest=proof_digest,
            stop_reason="exhausted",
            omitted_count=0,
        )

    def list_tasks(
        self,
        *,
        phase: str | None = None,
        group: str | None = None,
        name: str | None = None,
        paused: bool | None = None,
        lane: str | None = None,
        order: str = "task-id",
        page_size: int = 50,
        cursor: ObservationCursor | str | None = None,
        candidate_limit: int | None = None,
        budget: kernel.WorkBudget | None = None,
    ) -> TaskPageResult:
        """Return a deterministically ordered page of tasks across all 16 shards using fixed paths T1-T4."""
        _validate_filters(phase, group, name, paused, lane, history_only=False)
        if order not in ("task-id", "latest"):
            raise kernel.ValidationError("invalid_order", f"Invalid order: {order!r}.")
        kernel.require_strict_int(page_size, "page_size", min_value=1)
        if candidate_limit is not None:
            kernel.require_strict_int(candidate_limit, "candidate_limit", min_value=1)

        f_digest = _digest_obj(
            {
                "phase": phase,
                "group_name": group,
                "name": name,
                "paused": paused,
                "lane": lane,
                "order": order,
                "candidate_limit": candidate_limit,
            }
        )
        parsed, cur_err = self._parse_cursor(
            cursor, kind="tasks", filter_digest=f_digest, candidate_limit=candidate_limit
        )
        if cur_err is not None:
            return self._task_fail(cur_err)

        session, open_err = self._open_session(scopes=_ALL_SCOPES, budget=budget, load_manifests=True)
        if open_err is not None or session is None:
            return self._task_fail(open_err or _budget_exhausted_env(_ALL_SCOPES))

        try:
            inc_digest = _incarnation_digest(session.vector)
            if parsed is not None and parsed.incarnation_digest != inc_digest:
                return self._task_fail(_cursor_env(corrupt=False, dirty=_ALL_SCOPES))

            hydrator = _PrimaryHydrator(session.shards, session.io)
            cursor_tid = parsed.sort_key[-1] if parsed is not None else None
            use_latest = order == "latest"

            # Compute manifest_total when exact count is available in shard manifests.
            manifest_total: int | None = None
            if group is None and name is None and lane is None:
                if phase is None and paused is None:
                    manifest_total = session.total_entries
                elif phase == "queued" and paused is True:
                    manifest_total = session.paused_queued_count
                elif phase == "queued" and paused is False:
                    manifest_total = max(0, session.phase_counts.get("queued", 0) - session.paused_queued_count)
                elif phase is not None and paused is None:
                    manifest_total = session.phase_counts.get(phase, 0)

            streams: list[tuple[_LazyViewStream, Callable[[tuple[Any, ...], Any], tuple[Any, ...]]]] = []
            match_fn: Callable[[Any], bool]
            hydrate_fn: Callable[[Any], ObservationRow | None] | None
            compact_key_fn: Callable[[Any], tuple[int, str]] | None = None
            watermark_fn: Callable[[Any], tuple[Any, ...]]
            path_manifest_total: int | None = manifest_total
            hydrate_for_lookahead = False

            if name is not None:
                # Path T1: View "4" (by_name) exact range -> hydrate View "0" -> residual filter.
                min_k = name_key(name, "")
                max_k = name_key(name, "~")
                seek_after = name_key(name, cursor_tid) if (cursor_tid is not None and not use_latest) else None
                hydrate_for_lookahead = phase is not None or group is not None or paused is not None or lane is not None

                def _decode_n(raw: Mapping[str, Any]) -> tuple[tuple[str, ...], str]:
                    n_val, tid = decode_name_entry(raw)
                    return name_key(n_val, tid), tid

                for hx in _ALL_SHARDS:
                    shard = session.shards.get(hx)
                    if shard is None or shard.view_counts["4"] == 0:
                        continue
                    streams.append(
                        (
                            _LazyViewStream(
                                shard,
                                session.io,
                                min_key=min_k,
                                max_key=max_k,
                                decode_fn=_decode_n,
                                seek_after=seek_after,
                            ),
                            lambda _k, tid: (tid,),
                        )
                    )

                def _hydrate_t1(tid: str) -> ObservationRow | None:
                    row = hydrator.hydrate_one(tid, cache=not use_latest)
                    if (
                        (phase is None or row.phase == phase)
                        and (group is None or row.group_name == group)
                        and (paused is None or row.paused is paused)
                        and (lane is None or row.lane == lane)
                    ):
                        return row
                    return None

                match_fn = lambda _tid: True  # noqa: E731
                hydrate_fn = _hydrate_t1
                watermark_fn = lambda obj: (obj.task_id,) if isinstance(obj, ObservationRow) else (str(obj),)  # noqa: E731
                path_manifest_total = manifest_total if use_latest else None
            elif group is not None:
                # Path T2: View "1" (by_group) -> compact filter -> hydrate View "0" (only emitted rows).
                min_k = group_key(group, "")
                max_k = group_key(group, "~")
                seek_after = group_key(group, cursor_tid) if (cursor_tid is not None and not use_latest) else None

                def _decode_g(raw: Mapping[str, Any]) -> tuple[tuple[str, ...], GroupMemberRow]:
                    row = GroupMemberRow.from_dict(raw)
                    return group_key(row.group_name, row.task_id), row

                for hx in _ALL_SHARDS:
                    shard = session.shards.get(hx)
                    if shard is None or shard.view_counts["1"] == 0:
                        continue
                    streams.append(
                        (
                            _LazyViewStream(
                                shard,
                                session.io,
                                min_key=min_k,
                                max_key=max_k,
                                decode_fn=_decode_g,
                                seek_after=seek_after,
                            ),
                            lambda _k, row: (row.task_id,),
                        )
                    )

                match_fn = lambda row: (  # noqa: E731
                    (phase is None or row.phase == phase)
                    and (paused is None or row.paused is paused)
                    and (lane is None or row.lane == lane)
                )
                hydrate_fn = lambda row: hydrator.hydrate_one(row.task_id)  # noqa: E731
                compact_key_fn = lambda row: (
                    encode_utc_us(row.phase_changed_at) if row.phase_changed_at else 0,
                    row.task_id,
                )  # noqa: E731
                watermark_fn = lambda row: (row.task_id,)  # noqa: E731
                path_manifest_total = None
            elif phase is not None and phase in ACTIVE_PHASES:
                # Path T3: View "3" (by_active) -> compact filter -> hydrate View "0" (only emitted rows).
                if phase == "queued":
                    buckets: tuple[str, ...] = (
                        ("queued_paused",)
                        if paused is True
                        else (("queued_active",) if paused is False else ("queued_active", "queued_paused"))
                    )
                elif phase == "running":
                    buckets = ("running",)
                else:
                    buckets = ("blocked",)

                def _decode_a(raw: Mapping[str, Any]) -> tuple[tuple[str, ...], ActiveIndexRow]:
                    row = ActiveIndexRow.from_dict(raw)
                    return active_key(row.active_bucket, row.task_id), row

                for hx in _ALL_SHARDS:
                    shard = session.shards.get(hx)
                    if shard is None or shard.view_counts["3"] == 0:
                        continue
                    for bucket in buckets:
                        if bucket == "queued_paused" and shard.paused_queued_count == 0:
                            continue
                        if bucket in ("running", "blocked") and shard.phase_counts.get(bucket, 0) == 0:
                            continue
                        if (
                            bucket == "queued_active"
                            and (shard.phase_counts.get("queued", 0) - shard.paused_queued_count) <= 0
                        ):
                            continue
                        min_k = active_key(bucket, "")
                        max_k = active_key(bucket, "~")
                        seek_after = (
                            active_key(bucket, cursor_tid) if (cursor_tid is not None and not use_latest) else None
                        )
                        streams.append(
                            (
                                _LazyViewStream(
                                    shard,
                                    session.io,
                                    min_key=min_k,
                                    max_key=max_k,
                                    decode_fn=_decode_a,
                                    seek_after=seek_after,
                                ),
                                lambda _k, row: (row.task_id,),
                            )
                        )

                match_fn = lambda row: (  # noqa: E731
                    (phase is None or row.phase == phase)
                    and (paused is None or row.paused is paused)
                    and (lane is None or row.lane == lane)
                )
                hydrate_fn = lambda row: hydrator.hydrate_one(row.task_id)  # noqa: E731
                compact_key_fn = lambda row: (
                    encode_utc_us(row.phase_changed_at) if row.phase_changed_at else 0,
                    row.task_id,
                )  # noqa: E731
                watermark_fn = lambda row: (row.task_id,)  # noqa: E731
            else:
                # Path T4: View "0" (primary) 16-way lazy merge (includes paused=True with phase=None).
                min_k = primary_key("")
                max_k = primary_key("~")
                seek_after = primary_key(cursor_tid) if (cursor_tid is not None and not use_latest) else None

                def _decode_p(raw: Mapping[str, Any]) -> tuple[tuple[str, ...], ObservationRow]:
                    row = ObservationRow.from_dict(raw)
                    return primary_key(row.task_id), row

                for hx in _ALL_SHARDS:
                    shard = session.shards.get(hx)
                    if shard is None or shard.view_counts["0"] == 0:
                        continue
                    if phase is not None and shard.phase_counts.get(phase, 0) == 0:
                        continue
                    streams.append(
                        (
                            _LazyViewStream(
                                shard,
                                session.io,
                                min_key=min_k,
                                max_key=max_k,
                                decode_fn=_decode_p,
                                seek_after=seek_after,
                            ),
                            lambda _k, row: (row.task_id,),
                        )
                    )

                match_fn = lambda row: (  # noqa: E731
                    (phase is None or row.phase == phase)
                    and (paused is None or row.paused is paused)
                    and (lane is None or row.lane == lane)
                )
                hydrate_fn = None
                watermark_fn = lambda row: (row.task_id,)  # noqa: E731

            merge = _LazyKWayMerge(streams)
            if use_latest:
                return self._execute_latest_tasks_page(
                    session=session,
                    merge=merge,
                    match_fn=match_fn,
                    hydrate_fn=hydrate_fn,
                    compact_key_fn=compact_key_fn,
                    parsed=parsed,
                    inc_digest=inc_digest,
                    filter_digest=f_digest,
                    page_size=page_size,
                    candidate_limit=candidate_limit,
                    manifest_total=path_manifest_total,
                )
            res = self._execute_paged_stream(
                session=session,
                kind="tasks",
                merge=merge,
                match_fn=match_fn,
                hydrate_fn=hydrate_fn,
                watermark_fn=watermark_fn,
                parsed=parsed,
                inc_digest=inc_digest,
                filter_digest=f_digest,
                page_size=page_size,
                candidate_limit=candidate_limit,
                manifest_total=path_manifest_total,
                allow_short_page=True,
                require_non_empty_short=False,
                hydrate_for_lookahead=hydrate_for_lookahead,
            )
            return TaskPageResult(*res)
        finally:
            session.release_hold()

    def _task_fail(self, env: _cov.CoverageEnvelope) -> TaskPageResult:
        is_budget = env.reason == _cov.ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref()
        return TaskPageResult(
            items=(),
            next_cursor=None,
            has_more=is_budget,
            total_matched=None,
            scanned_count=0,
            coverage=env,
            proof_digest=None,
            stop_reason="budget_exhausted" if is_budget else "exhausted",
            omitted_count=None,
        )

    def _history_fail(self, env: _cov.CoverageEnvelope) -> HistoryPageResult:
        is_budget = env.reason == _cov.ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref()
        return HistoryPageResult(
            items=(),
            next_cursor=None,
            has_more=is_budget,
            total_matched=None,
            scanned_count=0,
            coverage=env,
            proof_digest=None,
            stop_reason="budget_exhausted" if is_budget else "exhausted",
            omitted_count=None,
        )

    # ------------------------------------------------------------------
    # Path H: Unified Resumable History (View "2" -> hydrate View "0")
    # ------------------------------------------------------------------

    def list_history(
        self,
        *,
        phase: str | None = None,
        group: str | None = None,
        name: str | None = None,
        paused: bool | None = None,
        lane: str | None = None,
        page_size: int = 20,
        cursor: ObservationCursor | str | None = None,
        candidate_limit: int | None = None,
        budget: kernel.WorkBudget | None = None,
    ) -> HistoryPageResult:
        """Return a deterministically ordered page of terminal tasks via unified resumable View '2'."""
        _validate_filters(phase, group, name, paused, lane, history_only=True)
        kernel.require_strict_int(page_size, "page_size", min_value=1)
        if candidate_limit is not None:
            kernel.require_strict_int(candidate_limit, "candidate_limit", min_value=1)

        f_digest = _digest_obj(
            {
                "phase": phase,
                "group_name": group,
                "name": name,
                "paused": paused,
                "lane": lane,
                "candidate_limit": candidate_limit,
            }
        )
        parsed, cur_err = self._parse_cursor(
            cursor, kind="history", filter_digest=f_digest, candidate_limit=candidate_limit
        )
        if cur_err is not None:
            return self._history_fail(cur_err)

        session, open_err = self._open_session(scopes=_ALL_SCOPES, budget=budget, load_manifests=True)
        if open_err is not None or session is None:
            return self._history_fail(open_err or _budget_exhausted_env(_ALL_SCOPES))

        try:
            inc_digest = _incarnation_digest(session.vector)
            if parsed is not None and parsed.incarnation_digest != inc_digest:
                return self._history_fail(_cursor_env(corrupt=False, dirty=_ALL_SCOPES))

            target_phases = (phase,) if phase is not None else ("cancelled", "failed", "succeeded")
            manifest_total: int | None = None
            if group is None and name is None and paused is None and lane is None:
                manifest_total = sum(session.phase_counts.get(p, 0) for p in target_phases)

            hydrator = _PrimaryHydrator(session.shards, session.io)
            cursor_inv_ts = encode_inv_utc_us(parsed.sort_key[0]) if parsed is not None else None
            cursor_tid = parsed.sort_key[1] if parsed is not None else None

            def _decode_h(raw: Mapping[str, Any]) -> tuple[tuple[str, ...], HistoryIndexRow]:
                row = HistoryIndexRow.from_dict(raw)
                return history_key(row.phase, row.phase_changed_at, row.task_id), row

            streams: list[tuple[_LazyViewStream, Callable[[tuple[Any, ...], Any], tuple[Any, ...]]]] = []
            for hx in _ALL_SHARDS:
                shard = session.shards.get(hx)
                if shard is None or shard.view_counts["2"] == 0:
                    continue
                for p in target_phases:
                    if shard.phase_counts.get(p, 0) == 0:
                        continue
                    min_k = ("2", p, "", "")
                    max_k = ("2", p, "~", "~")
                    seek_after = (
                        ("2", p, cursor_inv_ts, cursor_tid)
                        if cursor_inv_ts is not None and cursor_tid is not None
                        else None
                    )
                    streams.append(
                        (
                            _LazyViewStream(
                                shard,
                                session.io,
                                min_key=min_k,
                                max_key=max_k,
                                decode_fn=_decode_h,
                                seek_after=seek_after,
                            ),
                            lambda k, row: (k[2], row.task_id),
                        )
                    )

            res = self._execute_paged_stream(
                session=session,
                kind="history",
                merge=_LazyKWayMerge(streams),
                match_fn=lambda row: (
                    (group is None or row.group_name == group)
                    and (name is None or row.name == name)
                    and (paused is None or row.paused is paused)
                    and (lane is None or row.lane == lane)
                ),
                hydrate_fn=lambda row: hydrator.hydrate_one(row.task_id),
                watermark_fn=lambda row: (row.phase_changed_at, row.task_id),
                parsed=parsed,
                inc_digest=inc_digest,
                filter_digest=f_digest,
                page_size=page_size,
                candidate_limit=candidate_limit,
                manifest_total=manifest_total,
                allow_short_page=True,
                require_non_empty_short=False,
                hydrate_for_lookahead=False,
            )
            return HistoryPageResult(*res)
        finally:
            session.release_hold()

    # ------------------------------------------------------------------
    # Path L1: Prefix Lookup (View "0" + View "4", dedup before unique)
    # ------------------------------------------------------------------

    def lookup_id_prefix(
        self,
        prefix: str,
        *,
        phase: str | None = None,
        group: str | None = None,
        lane: str | None = None,
        limit: int = 20,
        budget: kernel.WorkBudget | None = None,
    ) -> PrefixLookupResult:
        """Resolve a task_id prefix solely from View '0' with explicit coverage proof."""
        return self._lookup_impl(
            prefix,
            phase=phase,
            group=group,
            lane=lane,
            limit=limit,
            budget=budget,
            include_ids=True,
            include_names=False,
            exact_name=False,
        )

    def lookup_exact_name(
        self,
        name: str,
        *,
        phase: str | None = None,
        group: str | None = None,
        lane: str | None = None,
        limit: int = 20,
        budget: kernel.WorkBudget | None = None,
    ) -> PrefixLookupResult:
        """Resolve an exact task name solely from View '4' with explicit coverage proof."""
        return self._lookup_impl(
            name,
            phase=phase,
            group=group,
            lane=lane,
            limit=limit,
            budget=budget,
            include_ids=False,
            include_names=True,
            exact_name=True,
        )

    def lookup_prefix(
        self,
        prefix: str,
        *,
        phase: str | None = None,
        group: str | None = None,
        lane: str | None = None,
        limit: int = 20,
        budget: kernel.WorkBudget | None = None,
    ) -> PrefixLookupResult:
        """Resolve a task_id or task name prefix with deduplication before uniqueness."""
        return self._lookup_impl(
            prefix,
            phase=phase,
            group=group,
            lane=lane,
            limit=limit,
            budget=budget,
            include_ids=True,
            include_names=True,
            exact_name=False,
        )

    def _lookup_impl(
        self,
        prefix: str,
        *,
        phase: str | None,
        group: str | None,
        lane: str | None,
        limit: int,
        budget: kernel.WorkBudget | None,
        include_ids: bool,
        include_names: bool,
        exact_name: bool,
    ) -> PrefixLookupResult:
        """Shared bounded lookup over View '0' (task_id) and/or View '4' (by_name)."""
        kernel.require_bounded_utf8(prefix, "prefix", max_bytes=256, allow_empty=False)
        _validate_filters(phase, group, None, None, lane)
        kernel.require_strict_int(limit, "limit", min_value=1)

        session, open_err = self._open_session(scopes=_ALL_SCOPES, budget=budget, load_manifests=True)
        if open_err is not None or session is None:
            env = open_err or _budget_exhausted_env(_ALL_SCOPES)
            is_budget = env.reason == _cov.ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref()
            return PrefixLookupResult(prefix, "unverified", (), None, is_budget, env)

        hydrator = _PrimaryHydrator(session.shards, session.io)
        candidate_ids: set[str] = set()
        has_residual = phase is not None or group is not None or lane is not None

        try:
            # 1. View "0" (primary) prefix scan (skip if non-Base32 or longer than TaskId).
            if include_ids:
                can_be_task_id = len(prefix) <= kernel.ProtocolBounds.TASK_ID_LENGTH and all(
                    ch in _TASK_ID_ALPHABET_SET for ch in prefix
                )
                if can_be_task_id:
                    target_shards = (
                        (observation_shard_hex(prefix),)
                        if len(prefix) == kernel.ProtocolBounds.TASK_ID_LENGTH
                        else _ALL_SHARDS
                    )
                    for hx in target_shards:
                        shard = session.shards.get(hx)
                        if shard is None or shard.view_counts["0"] == 0:
                            continue
                        for ref in shard.cow.iter_page_refs_in_range(
                            shard.manifest,
                            min_key=("0", prefix),
                            max_key=("1",),
                            predicate=lambda r: prefix_interval_matches(
                                r.min_key, r.max_key, view_tag="0", prefix=prefix
                            ),
                            read_dir_fn=lambda dref: session.io.read_dir_node(shard.cow, dref),
                        ):
                            env = session.io.read_page(shard.cow, ref)
                            rows = [ObservationRow.from_dict(raw) for raw in env.entries]
                            start = bisect_left(rows, prefix, key=lambda r: r.task_id)
                            past_prefix = False
                            for row in rows[start:]:
                                if not row.task_id.startswith(prefix):
                                    past_prefix = True
                                    break
                                hydrator.seed(row)
                                candidate_ids.add(row.task_id)
                            if past_prefix:
                                break
                else:
                    # Non-Base32 or overlong selectors cannot match a TaskId; probe at most
                    # the first View '0' page per non-empty shard (O(1) bounded <= 16 pages)
                    # to detect page corruption without an unbounded full-table scan.
                    for hx in _ALL_SHARDS:
                        shard = session.shards.get(hx)
                        if shard is None or shard.view_counts["0"] == 0:
                            continue
                        first_ref = next(
                            shard.cow.iter_page_refs_in_range(
                                shard.manifest,
                                min_key=("0",),
                                max_key=("1",),
                                read_dir_fn=lambda dref: session.io.read_dir_node(shard.cow, dref),
                            ),
                            None,
                        )
                        if first_ref is not None:
                            env = session.io.read_page(shard.cow, first_ref)
                            if env.entries:
                                ObservationRow.from_dict(env.entries[0])

            # 2. View "4" (by_name) scan across shards (bounded by exclusive next view tag ("5",)).
            if include_names:
                for hx in _ALL_SHARDS:
                    shard = session.shards.get(hx)
                    if shard is None or shard.view_counts["4"] == 0:
                        continue
                    for ref in shard.cow.iter_page_refs_in_range(
                        shard.manifest,
                        min_key=("4", prefix),
                        max_key=("5",),
                        predicate=lambda r: prefix_interval_matches(r.min_key, r.max_key, view_tag="4", prefix=prefix),
                        read_dir_fn=lambda dref: session.io.read_dir_node(shard.cow, dref),
                    ):
                        env = session.io.read_page(shard.cow, ref)
                        entries = [decode_name_entry(raw) for raw in env.entries]
                        start = bisect_left(entries, prefix, key=lambda pair: pair[0])
                        past_prefix = False
                        for n_val, tid in entries[start:]:
                            matches_name = (n_val == prefix) if exact_name else n_val.startswith(prefix)
                            if not matches_name:
                                past_prefix = True
                                break
                            candidate_ids.add(tid)
                        if past_prefix:
                            break

            # Deduplicate task_id BEFORE uniqueness, keep smallest limit+1 in task_id ASC.
            sorted_ids = sorted(candidate_ids)
            matched: list[ObservationRow] = []
            truncated = False
            if not has_residual:
                truncated = len(sorted_ids) > limit
                for tid in sorted_ids[:limit]:
                    if not session.io.try_consume_item():
                        raise _IoBudgetStopped
                    matched.append(hydrator.hydrate_one(tid))
            else:
                for tid in sorted_ids:
                    row = hydrator.hydrate_one(tid)
                    if (
                        (phase is None or row.phase == phase)
                        and (group is None or row.group_name == group)
                        and (lane is None or row.lane == lane)
                    ):
                        if len(matched) >= limit:
                            truncated = True
                            break
                        if not session.io.try_consume_item():
                            raise _IoBudgetStopped
                        matched.append(row)

            check2, fin_err = self._finalize_session(session, scopes=_ALL_SCOPES)
            if fin_err is not None or check2 is None:
                env = fin_err or _budget_exhausted_env(_ALL_SCOPES)
                is_budget = env.reason == _cov.ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref()
                return PrefixLookupResult(prefix, "unverified", (), None, is_budget, env)

            if not matched:
                return PrefixLookupResult(prefix, "not_found", (), None, False, check2.envelope)
            if len(matched) == 1 and not truncated:
                return PrefixLookupResult(prefix, "unique", (matched[0],), matched[0], False, check2.envelope)
            return PrefixLookupResult(prefix, "ambiguous", tuple(matched), None, truncated, check2.envelope)
        except _IoBudgetStopped:
            return PrefixLookupResult(prefix, "unverified", (), None, True, _budget_exhausted_env(_ALL_SCOPES))
        except _PASSTHROUGH:
            raise
        except _READ_ERRORS as exc:
            return PrefixLookupResult(prefix, "unverified", (), None, False, _err_env(exc, _ALL_SCOPES))
        finally:
            session.release_hold()

    # ------------------------------------------------------------------
    # Paths D1 & D2: Dashboard Summary
    # ------------------------------------------------------------------

    def _collect_top_history(
        self,
        session: _SessionState,
        *,
        phases: Sequence[str],
        limit: int,
        since_us: int | None = None,
    ) -> list[HistoryIndexRow]:
        if limit <= 0:
            return []

        def _decode_h(raw: Mapping[str, Any]) -> tuple[tuple[str, ...], HistoryIndexRow]:
            row = HistoryIndexRow.from_dict(raw)
            return history_key(row.phase, row.phase_changed_at, row.task_id), row

        streams: list[tuple[_LazyViewStream, Callable[[tuple[Any, ...], Any], tuple[Any, ...]]]] = []
        for hx in _ALL_SHARDS:
            shard = session.shards.get(hx)
            if shard is None or shard.view_counts["2"] == 0:
                continue
            for p in phases:
                if shard.phase_counts.get(p, 0) == 0:
                    continue
                streams.append(
                    (
                        _LazyViewStream(
                            shard, session.io, min_key=("2", p, "", ""), max_key=("2", p, "~", "~"), decode_fn=_decode_h
                        ),
                        lambda k, row: (k[2], row.task_id),
                    )
                )
        merge = _LazyKWayMerge(streams)
        merge.prime()
        out: list[HistoryIndexRow] = []
        while len(out) < limit:
            nxt = merge.next_item()
            if nxt is None:
                break
            _mkey, row = nxt
            if since_us is not None and encode_utc_us(row.phase_changed_at) < since_us:
                break
            out.append(row)
        return out

    def dashboard_summary(
        self,
        *,
        total_limit: int = 50,
        active_limit: int = 50,
        recent_failed_limit: int = 5,
        recent_terminal_limit: int = 5,
        group: str | None = None,
        recent_failed_since: str | None = None,
        budget: kernel.WorkBudget | None = None,
    ) -> DashboardSummaryResult:
        """Aggregate exact counts and bounded fair samples via Paths D1 (global) and D2 (group)."""
        lims = (total_limit, active_limit, recent_failed_limit, recent_terminal_limit)
        for fn, val in zip(("total_limit", "active_limit", "recent_failed_limit", "recent_terminal_limit"), lims):
            kernel.require_strict_int(val, fn, min_value=0)
        if group is not None:
            kernel.GroupName(group)
        since_us: int | None = None
        if recent_failed_since is not None:
            if not kernel.is_valid_utc_timestamp(recent_failed_since):
                raise kernel.ValidationError("invalid_recent_failed_since", f"Invalid UTC: {recent_failed_since!r}.")
            since_us = encode_utc_us(recent_failed_since)

        session, open_err = self._open_session(scopes=_ALL_SCOPES, budget=budget, load_manifests=True)
        if open_err is not None or session is None:
            return DashboardSummaryResult({}, 0, 0, (), (), (), (), open_err or _budget_exhausted_env(_ALL_SCOPES))

        hydrator = _PrimaryHydrator(session.shards, session.io)
        any_sample = any(lims)

        try:
            if group is None:
                # Path D1: global counts from manifests (0 data pages if all limits == 0).
                counts = dict(session.phase_counts)
                paused_q = session.paused_queued_count
                active_ids: list[str] = []
                failed_ids: list[str] = []
                terminal_ids: list[str] = []
                sampled_ids: list[str] = []

                if any_sample:
                    # Active rows from View "3" (0 terminal reads!).
                    active_rows: list[ActiveIndexRow] = []
                    if active_limit > 0 or total_limit > 0:
                        for hx in _ALL_SHARDS:
                            shard = session.shards.get(hx)
                            if shard is None or shard.view_counts["3"] == 0:
                                continue
                            for ref in shard.cow.iter_page_refs_in_range(
                                shard.manifest,
                                min_key=("3",),
                                max_key=("3", "\U0010ffff"),
                                read_dir_fn=lambda dref: session.io.read_dir_node(shard.cow, dref),
                            ):
                                env = session.io.read_page(shard.cow, ref)
                                active_rows.extend(ActiveIndexRow.from_dict(raw) for raw in env.entries)

                    if active_limit > 0 and active_rows:
                        act_by_pg: dict[str, dict[str, list[ActiveIndexRow]]] = {}
                        for row in active_rows:
                            act_by_pg.setdefault(row.phase, {}).setdefault(row.group_name or "", []).append(row)
                        active_ids = [
                            r.task_id for r in _fair_sample_from_buckets(act_by_pg, active_limit, active_order=True)
                        ]

                    # Recent failed & recent terminal from View "2".
                    # Active dashboards show recent failures separately (bounded by since_us);
                    # idle dashboards merge all terminal phases into recent_terminal_sample.
                    is_idle = sum(counts.get(p, 0) for p in ACTIVE_PHASES) == 0
                    if is_idle:
                        failed_ids = []
                        terminal_phases = tuple(sorted(TERMINAL_PHASES))
                    else:
                        failed_top = self._collect_top_history(
                            session, phases=("failed",), limit=recent_failed_limit, since_us=since_us
                        )
                        failed_ids = [r.task_id for r in failed_top]
                        terminal_phases = tuple(sorted(NON_FAILED_TERMINAL_PHASES))
                    terminal_top = self._collect_top_history(
                        session, phases=terminal_phases, limit=recent_terminal_limit
                    )
                    terminal_ids = [r.task_id for r in terminal_top]

                    # Bounded fair sampled_tasks: exact active phases + top-total_limit window per terminal partition.
                    if total_limit > 0:
                        sample_by_pg: dict[str, dict[str, list[Any]]] = {}
                        for row in active_rows:
                            sample_by_pg.setdefault(row.phase, {}).setdefault(row.group_name or "", []).append(row)
                        for p in ("cancelled", "failed", "succeeded"):
                            if counts.get(p, 0) == 0:
                                continue
                            win = self._collect_top_history(session, phases=(p,), limit=total_limit)
                            for hrow in win:
                                sample_by_pg.setdefault(hrow.phase, {}).setdefault(hrow.group_name or "", []).append(
                                    hrow
                                )
                        sampled_ids = [
                            r.task_id for r in _fair_sample_from_buckets(sample_by_pg, total_limit, active_order=False)
                        ]

                # Batch-hydrate only the final selected unique task_ids from View "0".
                needed_ids = dict.fromkeys((*active_ids, *failed_ids, *terminal_ids, *sampled_ids))
                hydrated_map: dict[str, ObservationRow] = {}
                for tid in needed_ids:
                    if not session.io.try_consume_item():
                        raise _IoBudgetStopped
                    hydrated_map[tid] = hydrator.hydrate_one(tid)

                active_sample = tuple(hydrated_map[tid] for tid in active_ids)
                recent_failed_sample = tuple(hydrated_map[tid] for tid in failed_ids)
                recent_terminal_sample = tuple(hydrated_map[tid] for tid in terminal_ids)
                sampled_tasks = tuple(hydrated_map[tid] for tid in sampled_ids)
            else:
                # Path D2: group-scoped summary from View "1" (by_group) only (0 primary hydrations when limits==0).
                min_k = group_key(group, "")
                max_k = group_key(group, "~")
                group_rows: list[GroupMemberRow] = []
                queued_shards: set[str] = set()
                for hx in _ALL_SHARDS:
                    shard = session.shards.get(hx)
                    if shard is None or shard.view_counts["1"] == 0:
                        continue
                    for ref in shard.cow.iter_page_refs_in_range(
                        shard.manifest,
                        min_key=min_k,
                        max_key=max_k,
                        read_dir_fn=lambda dref: session.io.read_dir_node(shard.cow, dref),
                    ):
                        env = session.io.read_page(shard.cow, ref)
                        for raw in env.entries:
                            grow = GroupMemberRow.from_dict(raw)
                            if grow.group_name == group:
                                group_rows.append(grow)
                                if grow.phase == "queued":
                                    queued_shards.add(hx)

                counts = {}
                paused_q = 0
                for grow in group_rows:
                    counts[grow.phase] = counts.get(grow.phase, 0) + 1
                    paused_q += int(grow.phase == "queued" and grow.paused)

                if not any_sample:
                    active_sample = ()
                    recent_failed_sample = ()
                    recent_terminal_sample = ()
                    sampled_tasks = ()
                else:
                    # Join queue_rank from View "3" for active queued members when active_limit > 0.
                    rank_by_tid: dict[str, int | None] = {}
                    if active_limit > 0 and queued_shards:
                        for hx in sorted(queued_shards):
                            shard = session.shards.get(hx)
                            if shard is None or shard.view_counts["3"] == 0:
                                continue
                            for bucket in ("queued_active", "queued_paused"):
                                for ref in shard.cow.iter_page_refs_in_range(
                                    shard.manifest,
                                    min_key=active_key(bucket, ""),
                                    max_key=active_key(bucket, "~"),
                                    read_dir_fn=lambda dref: session.io.read_dir_node(shard.cow, dref),
                                ):
                                    env = session.io.read_page(shard.cow, ref)
                                    for raw in env.entries:
                                        arow = ActiveIndexRow.from_dict(raw)
                                        if arow.group_name == group:
                                            rank_by_tid[arow.task_id] = arow.queue_rank

                    @dataclass(frozen=True, slots=True)
                    class _RankedGroupRow:
                        task_id: str
                        phase: str
                        group_name: str
                        phase_changed_at: str
                        queue_rank: int | None

                    active_ids = []
                    if active_limit > 0:
                        act_by_pg_g: dict[str, dict[str, list[_RankedGroupRow]]] = {}
                        for grow in group_rows:
                            if grow.phase in ACTIVE_PHASES:
                                act_by_pg_g.setdefault(grow.phase, {}).setdefault(grow.group_name, []).append(
                                    _RankedGroupRow(
                                        grow.task_id,
                                        grow.phase,
                                        grow.group_name,
                                        grow.phase_changed_at,
                                        rank_by_tid.get(grow.task_id),
                                    )
                                )
                        active_ids = [
                            r.task_id for r in _fair_sample_from_buckets(act_by_pg_g, active_limit, active_order=True)
                        ]

                    is_idle = sum(counts.get(p, 0) for p in ACTIVE_PHASES) == 0
                    if is_idle:
                        failed_ids = []
                        term_phase_set = TERMINAL_PHASES
                    else:
                        failed_rows = _sort_recent_items(
                            [
                                grow
                                for grow in group_rows
                                if grow.phase == "failed"
                                and (since_us is None or encode_utc_us(grow.phase_changed_at) >= since_us)
                            ]
                        )
                        failed_ids = [r.task_id for r in failed_rows[:recent_failed_limit]]
                        term_phase_set = NON_FAILED_TERMINAL_PHASES
                    term_rows = _sort_recent_items([grow for grow in group_rows if grow.phase in term_phase_set])
                    terminal_ids = [r.task_id for r in term_rows[:recent_terminal_limit]]

                    sampled_ids = []
                    if total_limit > 0:
                        samp_by_pg_g: dict[str, dict[str, list[GroupMemberRow]]] = {}
                        for grow in group_rows:
                            samp_by_pg_g.setdefault(grow.phase, {}).setdefault(grow.group_name, []).append(grow)
                        sampled_ids = [
                            r.task_id for r in _fair_sample_from_buckets(samp_by_pg_g, total_limit, active_order=False)
                        ]

                    needed_ids = dict.fromkeys((*active_ids, *failed_ids, *terminal_ids, *sampled_ids))
                    hydrated_map = {}
                    for tid in needed_ids:
                        if not session.io.try_consume_item():
                            raise _IoBudgetStopped
                        hydrated_map[tid] = hydrator.hydrate_one(tid)

                    active_sample = tuple(hydrated_map[tid] for tid in active_ids)
                    recent_failed_sample = tuple(hydrated_map[tid] for tid in failed_ids)
                    recent_terminal_sample = tuple(hydrated_map[tid] for tid in terminal_ids)
                    sampled_tasks = tuple(hydrated_map[tid] for tid in sampled_ids)

            check2, fin_err = self._finalize_session(session, scopes=_ALL_SCOPES)
            if fin_err is not None or check2 is None:
                return DashboardSummaryResult({}, 0, 0, (), (), (), (), fin_err or _budget_exhausted_env(_ALL_SCOPES))

            return DashboardSummaryResult(
                counts,
                paused_q,
                sum(counts.values()),
                active_sample,
                recent_failed_sample,
                recent_terminal_sample,
                sampled_tasks,
                check2.envelope,
            )
        except _IoBudgetStopped:
            return DashboardSummaryResult({}, 0, 0, (), (), (), (), _budget_exhausted_env(_ALL_SCOPES))
        except _PASSTHROUGH:
            raise
        except _READ_ERRORS as exc:
            return DashboardSummaryResult({}, 0, 0, (), (), (), (), _err_env(exc, _ALL_SCOPES))
        finally:
            session.release_hold()

    # ------------------------------------------------------------------
    # Path Q1: Queued discovery from compact View 3 rows
    # ------------------------------------------------------------------

    def query_paused_queued(
        self,
        *,
        group: str | None = None,
        limit: int = 256,
        budget: kernel.WorkBudget | None = None,
        inspect_active: Callable[[Iterator[ActiveIndexRow]], None] | None = None,
        admit_read: Callable[[int], bool] | None = None,
    ) -> tuple[tuple[str, ...], _cov.CoverageEnvelope]:
        """Collect paused IDs and optionally inspect active rows before the same vector recheck."""
        if group is not None:
            kernel.GroupName(group)
        kernel.require_strict_int(limit, "limit", min_value=1)

        session, open_err = self._open_session(
            scopes=_ALL_SCOPES, budget=budget, load_manifests=True, admit_read=admit_read
        )
        if open_err is not None or session is None:
            return (), open_err or _budget_exhausted_env(_ALL_SCOPES)

        total_paused = session.paused_queued_count
        collected: list[str] = []
        truncated = False

        def rows(bucket: str) -> Iterator[ActiveIndexRow]:
            def decode(raw: Mapping[str, Any]) -> tuple[tuple[str, ...], ActiveIndexRow]:
                row = ActiveIndexRow.from_dict(raw)
                return active_key(row.active_bucket, row.task_id), row

            streams = []
            for shard in session.shards.values():
                count = shard.paused_queued_count
                if bucket == "queued_active":
                    count = shard.phase_counts.get("queued", 0) - count
                if count:
                    stream = _LazyViewStream(
                        shard,
                        session.io,
                        min_key=active_key(bucket, ""),
                        max_key=active_key(bucket, "~"),
                        decode_fn=decode,
                    )
                    streams.append((stream, lambda _k, row: (row.task_id,)))
            merge = _LazyKWayMerge(streams)
            merge.prime()
            while (item := merge.next_item()) is not None:
                row = item[1]
                if group is None or row.group_name == group:
                    yield row

        try:
            for row in rows("queued_paused"):
                if len(collected) >= limit:
                    truncated = True
                    break
                if not session.io.try_consume_item():
                    raise _IoBudgetStopped
                collected.append(row.task_id)
                if group is None and len(collected) == limit:
                    truncated = total_paused > limit
                    break

            if inspect_active is not None:
                # Capture Ready while the original Observation vector is still pinned.
                inspect_active(rows("queued_active"))

            check2, fin_err = self._finalize_session(session, scopes=_ALL_SCOPES)
            if fin_err is not None or check2 is None:
                return (), fin_err or _budget_exhausted_env(_ALL_SCOPES)

            if truncated:
                omitted = (total_paused - limit) if group is None else 0
                env = _cov.CoverageEnvelope(
                    _cov.CoverageState.PARTIAL, kernel.ProofVerdict.INCOMPLETE, omitted_count=omitted
                )
                return tuple(collected), env
            return tuple(collected), check2.envelope
        except _IoBudgetStopped:
            return (), _budget_exhausted_env(_ALL_SCOPES)
        except _PASSTHROUGH:
            raise
        except _READ_ERRORS as exc:
            return (), _err_env(exc, _ALL_SCOPES)
        finally:
            session.release_hold()

    # ------------------------------------------------------------------
    # Path Q14: Authoritative Task Readiness Explanation (O(1 + |deps|))
    # ------------------------------------------------------------------

    def _verify_scopes_only(self, scopes: tuple[kernel.ScopeKey, ...]) -> _cov.CoverageEnvelope:
        session, open_err = self._open_session(scopes=scopes, load_manifests=False)
        if open_err is not None or session is None:
            return open_err or _budget_exhausted_env(scopes)
        try:
            check2, fin_err = self._finalize_session(session, scopes=scopes)
            if fin_err is not None or check2 is None:
                return fin_err or _budget_exhausted_env(scopes)
            return check2.envelope
        finally:
            session.release_hold()

    def _check_dependencies(
        self, task: project.TaskAggregate, task_scope: kernel.ScopeKey, record_env: Any
    ) -> tuple[list[str], list[str], list[str]]:
        blocking: list[str] = []
        satisfied: list[str] = []
        try:
            prereqs = read_task_depends_on_blob(task, self._reader)
        except _PASSTHROUGH:
            raise
        except _READ_ERRORS as exc:
            record_env(_err_env(exc, (task_scope,)))
            return ["dependency_unverified"], blocking, satisfied
        if not prereqs:
            return [], blocking, satisfied
        scopes = tuple(sorted({observation_shard_scope_key(p) for p in prereqs}))
        record_env(self._verify_scopes_only(scopes))
        if self._dependency_index is not None:
            for hx in sorted({_dep.dependency_shard_hex(p) for p in prereqs}):
                try:
                    health = self._dependency_index.check_health_readonly(hx)[0]
                    if not health.healthy:
                        record_env(health.coverage)
                except _PASSTHROUGH:
                    raise
                except _READ_ERRORS as exc:
                    record_env(_err_env(exc, (kernel.ScopeKey(f"dep:{hx}"),)))
        has_terminal_blocker = False
        for pid in prereqs:
            try:
                prereq = self._reader.read_task(pid, ensure_durable=False)
            except _PASSTHROUGH:
                raise
            except _READ_ERRORS as exc:
                blocking.append(pid.value)
                record_env(_err_env(exc, (observation_shard_scope_key(pid),)))
                continue
            if prereq is not None and prereq.phase == "succeeded":
                satisfied.append(pid.value)
            else:
                blocking.append(pid.value)
                if prereq is not None and prereq.phase in ("failed", "cancelled"):
                    has_terminal_blocker = True
        if not blocking:
            return [], blocking, satisfied
        dep_reason = "dependencies_blocked" if has_terminal_blocker else "dependencies_waiting"
        return [dep_reason], blocking, satisfied

    def explain_task_readiness(self, task_id: kernel.TaskId | str) -> TaskReadinessExplanation:
        """Explain why a task is ready or waiting with honest coverage metadata."""
        try:
            tid = task_id if isinstance(task_id, kernel.TaskId) else kernel.TaskId(task_id)
        except kernel.ValidationError:
            reason = _cov.ProjectionReasonCode.INDEX_UNAVAILABLE.to_ref()
            env = _cov.CoverageEnvelope(_cov.CoverageState.UNVERIFIED, kernel.ProofVerdict.UNVERIFIED, reason)
            return TaskReadinessExplanation(
                str(task_id), False, None, None, None, None, None, False, ("invalid_task_id",), (), (), env
            )
        task_scope = observation_shard_scope_key(tid)
        verdicts: list[_cov.CoverageEnvelope] = []
        dirty_scopes: set[kernel.ScopeKey] = set()

        def _record(env: _cov.CoverageEnvelope) -> None:
            verdicts.append(env)
            dirty_scopes.update(env.dirty_scope_ids)

        def _short(found_reason: str, env: _cov.CoverageEnvelope) -> TaskReadinessExplanation:
            return TaskReadinessExplanation(
                tid.value, False, None, None, None, None, None, False, (found_reason,), (), (), env
            )

        task_env = self._verify_scopes_only((task_scope,))
        _record(task_env)
        try:
            task = self._reader.read_task(tid, ensure_durable=False)
            if task is None:
                gone = self._reader.read_task_tombstone(tid, ensure_durable=False) is not None
                return _short("task_cleaned" if gone else "task_not_found", task_env)
        except _PASSTHROUGH:
            raise
        except _READ_ERRORS as exc:
            return _short("task_unreadable", _err_env(exc, (task_scope,)))

        reasons: list[str] = []
        if task.phase in TERMINAL_PHASES:
            reasons.append(f"phase_terminal:{task.phase}")
        elif task.phase in ("running", "blocked"):
            reasons.append(f"phase_{task.phase}")
        if task.scheduling.paused:
            reasons.append("task_paused")
        group_state: str | None = None
        group_priority: str | None = "normal"
        if task.group_name is not None:
            group_state, group_priority, grp_reasons = self._check_group_state(task, task_scope, _record)
            reasons.extend(grp_reasons)
        expedited = task.scheduling.expedited
        if group_priority is not None:
            effective_priority: str | None = kernel.effective_priority_label(group_priority, expedited=expedited)
        else:
            effective_priority = "expedited" if expedited else None
        dep_reasons, blocking, satisfied = self._check_dependencies(task, task_scope, _record)
        reasons.extend(dep_reasons)
        degraded = next((e for e in verdicts if e.state is _cov.CoverageState.UNVERIFIED), None) or next(
            (e for e in verdicts if e.state is not _cov.CoverageState.VERIFIED), None
        )
        if degraded is not None:
            env = _cov.CoverageEnvelope(degraded.state, degraded.verdict, degraded.reason, tuple(sorted(dirty_scopes)))
            if not reasons and task.phase == "queued":
                reasons.append("coverage_unverified")
        else:
            env = _cov.CoverageEnvelope(_cov.CoverageState.VERIFIED, kernel.ProofVerdict.VERIFIED)
        ready = task.phase == "queued" and not reasons and env.state is _cov.CoverageState.VERIFIED
        return TaskReadinessExplanation(
            tid.value,
            True,
            task.phase,
            task.scheduling.paused,
            None if task.group_name is None else task.group_name.value,
            group_state,
            task.spec_ref.lane.value,
            ready,
            ("ready_to_schedule",) if ready else tuple(reasons),
            tuple(sorted(blocking)),
            tuple(sorted(satisfied)),
            env,
            group_priority=group_priority,
            expedited=expedited,
            effective_priority=effective_priority,
            queue_rank=task.scheduling.queue_rank,
        )

    def _check_group_state(
        self, task: project.TaskAggregate, task_scope: kernel.ScopeKey, record_env: Any
    ) -> tuple[str | None, str | None, list[str]]:
        assert task.group_name is not None
        try:
            group = self._reader.read_group(task.group_name, ensure_durable=False)
        except _PASSTHROUGH:
            raise
        except _READ_ERRORS as exc:
            record_env(_err_env(exc, (task_scope,)))
            return None, None, ["group_unreadable"]
        if group is None:
            return None, None, ["group_missing"]
        found: list[str] = []
        if group.dispatch_state != "active":
            found.append(f"group_{group.dispatch_state}")
        if task.group_seq is not None and any(
            b.state == "active" and task.group_seq <= b.high_watermark for b in group.cancellation_barriers
        ):
            found.append("group_cancellation_barrier")
        return group.dispatch_state, group.priority.value, found


__all__ = (
    "OBSERVATION_CURSOR_FORMAT",
    "OBSERVATION_CURSOR_MAX_BYTES",
    "OBSERVATION_CURSOR_SCHEMA_VERSION",
    "CursorKind",
    "DashboardSummaryResult",
    "GroupMemberPageResult",
    "HistoryPageResult",
    "ObservationCursor",
    "ObservationQueryStore",
    "PrefixLookupResult",
    "PrefixLookupStatus",
    "StopReason",
    "TaskPageResult",
    "TaskReadinessExplanation",
)
