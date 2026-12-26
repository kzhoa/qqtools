"""16-shard reverse dependency index backed by immutable CoW pages."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Final, Literal

from ... import kernel, project
from ... import storage as _storage
from ...project.dependency_graph import (
    DependencyEdgeScanCursor,
    hold_verified_graph_locked,
    read_dependency_edge_page_step,
)
from ...project.layout import DEPENDENCY_GRAPH_MAX_BYTES as _GRAPH_HEAD_MAX_BYTES
from ...project.layout import DEPENDENCY_SHARD_COUNT, ready_owner_scope_key
from ...project.scope_fence import ScopeEvidence, ScopeFenceStore
from .. import coverage as _cov
from ..coverage.cow_pages import (
    COW_CANDIDATE_CHECKPOINT_REFS,
    CowCandidateBuilder,
    CowCandidateState,
    candidate_dir_rel,
    candidate_page_rel,
    effective_remaining_bytes,
    effective_remaining_ops,
)

DEPENDENCY_PAGE_MAX_ENTRIES: Final[int] = 256
DEPENDENCY_PAGE_MAX_BYTES: Final[int] = 49_152
DEPENDENCY_OUT_DEGREE_OVERFLOW_LIMIT: Final[int] = 256

_VALID_SHARDS: Final = frozenset(f"{i:02x}" for i in range(DEPENDENCY_SHARD_COUNT))
_ENTRY_KEYS: Final[frozenset[str]] = frozenset(
    (
        "prereq_task_id",
        "source_graph_rev",
        "source_task_rev",
        "tombstone_bit",
        "dependent_task_ids",
        "overflow_page_rel",
        "overflow_page_digest",
    )
)
_OVERFLOW_KEYS: Final[frozenset[str]] = frozenset(
    (
        "prereq_task_id",
        "source_graph_rev",
        "dependent_task_ids",
        "next_overflow_rel",
        "next_overflow_digest",
    )
)
_BLOB_KEYS: Final[frozenset[str]] = frozenset(
    (
        "schema_format",
        "kind",
        "task_id",
        "depends_on_task_ids",
    )
)
_ZERO_DIGEST: Final = "0" * 64
_READ_ERRORS = (_cov.ProjectionUnavailableError, kernel.FailClosedError, _storage.StorageError, OSError)
_PASSTHROUGH = (_storage.IoBoundaryViolationError, _storage.ReadOnlyViolationError)
_CORRUPT = (
    _cov.ProjectionUnavailableError,
    _storage.StrictJsonError,
    _storage.BlobCorruptionError,
    _storage.JournalCorruptionError,
)


def _req(name: str, val: object, expected: type[Any]) -> None:
    if type(val) is not expected:
        raise kernel.ValidationError(f"invalid_{name}", f"Expected {expected.__name__}, got {type(val).__name__}.")


def _tid(val: kernel.TaskId | str) -> kernel.TaskId:
    if type(val) is kernel.TaskId:
        return val
    if type(val) is str:
        return kernel.TaskId(val)
    raise kernel.ValidationError("invalid_prereq_task_id", f"Expected TaskId or str, got {type(val).__name__}.")


def _hex(hx: object) -> str:
    if type(hx) is not str or hx not in _VALID_SHARDS:
        raise kernel.ValidationError("invalid_dependency_shard", f"Invalid dependency shard hex: {hx!r}.")
    return hx


_OVERFLOW_PATH_RE: Final[re.Pattern[str]] = re.compile(
    r"^pages/dep_overflow\.([A-Za-z0-9_-]+)\.(?:r[0-9]{10,}(?:\.c[0-9]{4,})?|cand-[0-9]+-[0-9a-f]{12}\.[0-9]{4,})\.json\Z",
    re.ASCII,
)


def _overflow_path(raw: object) -> str:
    if type(raw) is not str:
        raise kernel.ValidationError("invalid_overflow_page_rel", f"Invalid overflow page path: {raw!r}.")
    match = _OVERFLOW_PATH_RE.fullmatch(raw)
    if match is None:
        raise kernel.ValidationError("invalid_overflow_page_rel", f"Invalid overflow page path: {raw!r}.")
    kernel.TaskId(match.group(1))
    return raw


def _corrupt(code: str, msg: str, cause: BaseException | None = None) -> _cov.ProjectionUnavailableError:
    err = _cov.ProjectionUnavailableError(code, msg, reason=_cov.ProjectionReasonCode.DIGEST_MISMATCH.to_ref())
    err.__cause__ = cause
    return err


def _err_env(exc: BaseException, scope: kernel.ScopeKey) -> _cov.CoverageEnvelope:
    if isinstance(exc, _CORRUPT):
        reason = getattr(exc, "reason", None) or _cov.ProjectionReasonCode.DIGEST_MISMATCH.to_ref()
        return _cov.CoverageEnvelope(_cov.CoverageState.UNVERIFIED, kernel.ProofVerdict.CORRUPT, reason, (scope,))
    code = _cov.ProjectionReasonCode.INDEX_UNAVAILABLE.to_ref()
    return _cov.CoverageEnvelope(_cov.CoverageState.UNVERIFIED, kernel.ProofVerdict.UNVERIFIED, code, (scope,))


def _stale_env(scope: kernel.ScopeKey) -> _cov.CoverageEnvelope:
    code = _cov.ProjectionReasonCode.INDEX_NOT_READY.to_ref()
    return _cov.CoverageEnvelope(_cov.CoverageState.INCOMPLETE, kernel.ProofVerdict.INCOMPLETE, code, (scope,))


def _norm_deps(values: object) -> tuple[kernel.TaskId, ...]:
    is_seq = isinstance(values, Sequence) and not isinstance(values, (str, bytes, bytearray))
    if not is_seq or any(type(item) is not kernel.TaskId for item in values):
        raise kernel.ValidationError("invalid_dependent_task_ids", "dependent_task_ids must be a TaskId sequence.")
    return tuple(sorted(set(values)))


def _m_int(manifest: Mapping[str, Any], field: str) -> int:
    try:
        return kernel.require_strict_int(manifest[field], field, min_value=0)
    except (KeyError, kernel.ValidationError) as exc:
        raise _corrupt("corrupt_dependency_manifest", f"Invalid {field}: {exc}", exc) from exc


def dependency_shard_hex(prereq_task_id: kernel.TaskId | str) -> str:
    """Return the PYTHONHASHSEED-independent 2-hex dependency shard name."""
    return f"{kernel.stable_shard_index(_tid(prereq_task_id).value, DEPENDENCY_SHARD_COUNT):02x}"


def dependency_shard_scope_key(prereq_task_id: kernel.TaskId | str) -> kernel.ScopeKey:
    """Return the canonical ``dep:<00..0f>`` ``ScopeKey`` for ``prereq_task_id``."""
    return kernel.ScopeKey(f"dep:{dependency_shard_hex(prereq_task_id)}")


@dataclass(frozen=True, slots=True)
class DependencyReverseEntry:
    """Reverse dependency entry mapping one prerequisite task to sorted direct dependents."""

    prereq_task_id: kernel.TaskId
    source_graph_rev: int
    source_task_rev: int
    tombstone_bit: Literal[0, 1]
    dependent_task_ids: tuple[kernel.TaskId, ...] = ()
    overflow_page_rel: str | None = None
    overflow_page_digest: kernel.Digest | None = None

    def __post_init__(self) -> None:
        _req("prereq_task_id", self.prereq_task_id, kernel.TaskId)
        kernel.require_strict_int(self.source_graph_rev, "source_graph_rev", min_value=0)
        kernel.require_strict_int(self.source_task_rev, "source_task_rev", min_value=0)
        bit = 1 if kernel.require_strict_int(self.tombstone_bit, "tombstone_bit", min_value=0, max_value=1) else 0
        object.__setattr__(self, "tombstone_bit", bit)
        object.__setattr__(self, "dependent_task_ids", _norm_deps(self.dependent_task_ids))
        if self.overflow_page_rel is not None:
            _overflow_path(self.overflow_page_rel)
            _req("overflow_page_digest", self.overflow_page_digest, kernel.Digest)
        elif self.overflow_page_digest is not None:
            raise kernel.ValidationError("unexpected_overflow_page_digest", "digest requires overflow_page_rel.")

    @property
    def monotonic_key(self) -> tuple[int, int, int]:
        return (self.source_graph_rev, self.source_task_rev, self.tombstone_bit)

    def to_dict(self) -> dict[str, Any]:
        dig = None if self.overflow_page_digest is None else self.overflow_page_digest.value
        return {
            "prereq_task_id": self.prereq_task_id.value,
            "source_graph_rev": self.source_graph_rev,
            "source_task_rev": self.source_task_rev,
            "tombstone_bit": self.tombstone_bit,
            "dependent_task_ids": [t.value for t in self.dependent_task_ids],
            "overflow_page_rel": self.overflow_page_rel,
            "overflow_page_digest": dig,
        }

    @classmethod
    def from_dict(cls, raw: object) -> DependencyReverseEntry:
        try:
            p = dict(_storage.require_mapping_exact_keys(raw, _ENTRY_KEYS, record_type="dependency_reverse_entry"))
            if type(p["dependent_task_ids"]) not in (list, tuple):
                raise _corrupt("corrupt_dependency_entry", "dependent_task_ids must be a JSON array.")
            p["prereq_task_id"] = kernel.TaskId(p["prereq_task_id"])
            p["dependent_task_ids"] = tuple(kernel.TaskId(x) for x in p["dependent_task_ids"])
            p["overflow_page_digest"] = (
                None if p["overflow_page_digest"] is None else kernel.Digest(p["overflow_page_digest"])
            )
            return cls(**p)
        except _cov.ProjectionUnavailableError:
            raise
        except (_storage.StrictJsonError, kernel.ValidationError, TypeError) as exc:
            raise _corrupt("corrupt_dependency_entry", str(exc), exc) from exc


@dataclass(frozen=True, slots=True)
class WakeupTargets:
    """Resolved downstream wakeup targets for a completed prerequisite task."""

    prereq_task_id: kernel.TaskId
    dependent_task_ids: tuple[kernel.TaskId, ...]
    ready_scope_keys: tuple[kernel.ScopeKey, ...]
    fallback_bump_catalog: bool
    coverage: _cov.CoverageEnvelope

    def __post_init__(self) -> None:
        _req("prereq_task_id", self.prereq_task_id, kernel.TaskId)
        object.__setattr__(self, "dependent_task_ids", _norm_deps(self.dependent_task_ids))
        scopes = tuple(sorted(set(self.ready_scope_keys)))
        if any(type(k) is not kernel.ScopeKey for k in scopes):
            raise kernel.ValidationError("invalid_ready_scope_keys", "ready_scope_keys must contain ScopeKey items.")
        object.__setattr__(self, "ready_scope_keys", scopes)
        kernel.require_strict_bool(self.fallback_bump_catalog, "fallback_bump_catalog")
        _req("coverage", self.coverage, _cov.CoverageEnvelope)


@dataclass(frozen=True, slots=True)
class DependencyShardHealth:
    """Read-only health status for one dependency reverse-index shard."""

    scope_key: kernel.ScopeKey
    healthy: bool
    covered_graph_rev: int | None
    entry_count: int
    coverage: _cov.CoverageEnvelope

    def __post_init__(self) -> None:
        _req("scope_key", self.scope_key, kernel.ScopeKey)
        kernel.require_strict_bool(self.healthy, "healthy")
        if self.covered_graph_rev is not None:
            kernel.require_strict_int(self.covered_graph_rev, "covered_graph_rev", min_value=0)
        kernel.require_strict_int(self.entry_count, "entry_count", min_value=0)
        _req("coverage", self.coverage, _cov.CoverageEnvelope)


@dataclass(frozen=True, slots=True)
class _ShardProbe:
    scope_key: kernel.ScopeKey
    envelope: _cov.CoverageEnvelope
    manifest: dict[str, Any] | None
    covered_graph_rev: int | None
    entry_count: int
    graph: project.DependencyGraphSnapshot | None
    is_current: bool
    vector: _cov.CoverageVector | None = None


def _ovf_rel(pid: kernel.TaskId, rev: int, idx: int) -> str:
    return f"pages/dep_overflow.{pid.value}.r{rev:010d}{'.json' if idx == 0 else f'.c{idx:04d}.json'}"


def _spill_meta_rel(candidate_gen: str, run_idx: int) -> str:
    return f"{candidate_dir_rel(candidate_gen)}/spill/r{run_idx:06d}.meta.json"


def _spill_page_rel(candidate_gen: str, run_idx: int, page_idx: int) -> str:
    return f"{candidate_dir_rel(candidate_gen)}/spill/r{run_idx:06d}_p{page_idx:06d}.json"


def _cand_ovf_rel(candidate_gen: str, pid: kernel.TaskId, _rev: int, idx: int) -> str:
    return f"pages/dep_overflow.{pid.value}.{candidate_gen}.{idx:04d}.json"


def _clear_plan_rel(candidate_gen: str) -> str:
    return f"{candidate_dir_rel(candidate_gen)}/plan/clear_plan.json"


def _write_clear_plan(
    cow: _cov.CowPageStore,
    rel_path: str,
    payload: Mapping[str, Any],
    *,
    budget: kernel.WorkBudget | None,
) -> None:
    encoded = _storage.canonical_json_bytes(payload, record_type="dep_clear_plan")
    reservation = None
    if budget is not None:
        reservation = budget.reserve(max_operations=1, max_bytes=len(encoded))
        if reservation is None:
            raise _cov.ProjectionUnavailableError(
                _cov.ProjectionReasonCode.BUDGET_EXHAUSTED.value,
                f"Budget exhausted before writing {rel_path}.",
                reason=_cov.ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref(),
            )
    committed = False
    try:
        target = cow._base_dir / rel_path
        cow._storage.ensure_directory(target.parent, mode=0o755)
        cow._storage.atomic_replace_bytes(target, encoded, mode=0o644)
        if budget is not None and reservation is not None:
            budget.commit(reservation, actual_operations=1, actual_bytes=len(encoded))
            committed = True
    finally:
        if budget is not None and reservation is not None and not committed:
            budget.release(reservation)


def _is_budget_err(exc: _cov.ProjectionUnavailableError) -> bool:
    return exc.reason is not None and exc.reason.code == _cov.ProjectionReasonCode.BUDGET_EXHAUSTED.value


def _manifest_target_rev(fence: project.ScopeFenceSnapshot | None, graph_rev: int) -> int:
    if fence is None:
        return max(1, graph_rev)
    tail = (fence.view_root or "").rsplit("/m", 1)[-1].split(".", 1)[0]
    prev_m_rev = int(tail) if fence.view_root and "/m" in fence.view_root and tail.isdigit() else 0
    return max(fence.rev.value + 1, graph_rev, prev_m_rev + 1)


def _intent_clearable(
    reader: project.ProjectTruthReader,
    intent: project.PendingTxIntent,
    graph_rev: int,
    *,
    budget: kernel.WorkBudget | None = None,
    unborn_cleared_tx_ids: frozenset[kernel.TxId] = frozenset(),
) -> tuple[bool | None, kernel.ExhaustionReason | None]:
    if intent.entity_kind == "dependency":
        if intent.tx_id in unborn_cleared_tx_ids:
            return True, None
        return (
            intent.min_source_rev <= graph_rev
            and (intent.expected_graph_rev is None or intent.expected_graph_rev <= graph_rev),
            None,
        )
    if intent.entity_kind == "task" and intent.op_kind == "task_cleanup":
        t_res: kernel.BudgetReservation | None = None
        if budget is not None:
            t_res = budget.reserve(max_operations=1, max_bytes=_TOMBSTONE_READ_BYTES)
            if t_res is None:
                return None, budget.snapshot().exhaustion_reason
        t_committed = False
        try:
            tomb = reader.read_task_tombstone(kernel.TaskId(intent.subject_id), ensure_durable=True)
            actual = 0 if tomb is None else len(_storage.canonical_json_bytes(tomb.to_dict(), record_type="tombstone"))
            if budget is not None and t_res is not None:
                budget.commit(t_res, actual_operations=1, actual_bytes=actual)
                t_committed = True
        except BaseException:
            if budget is not None and t_res is not None and not t_committed:
                budget.release(t_res)
            raise
        return tomb is not None and tomb.final_task_rev.value >= intent.min_source_rev, None
    return False, None


def _pack_spill_pages(pairs: Sequence[tuple[str, str]]) -> list[list[dict[str, str]]]:
    """Pack sorted unique ``(prereq, dep)`` pairs into bounded ``<= _SPILL_PAGE_MAX_BYTES`` pages."""
    pages: list[list[dict[str, str]]] = []
    cur: list[dict[str, str]] = []
    for prereq, dep in pairs:
        row = {"p": prereq, "d": dep}
        cand = [*cur, row]
        if cur and (
            len(cand) > _SPILL_PAGE_MAX_ITEMS
            or _page_bytes(cand, [cand[0]["p"], cand[0]["d"]], [cand[-1]["p"], cand[-1]["d"]]) > _SPILL_PAGE_MAX_BYTES
        ):
            pages.append(cur)
            cur = [row]
        else:
            cur = cand
    if cur:
        pages.append(cur)
    return pages


def _validate_page_chunks_streaming(
    items: Sequence[project.DependencyEdgeEntry],
    *,
    chunk_tid: str | None,
    chunk_expected_count: int,
    chunk_next_idx: int,
    shard_label: str,
) -> tuple[str | None, int, int]:
    """Validate chunk completeness/order in O(1) memory walking reverse-linked shard pages."""
    tid_cur, exp_cur, next_cur = chunk_tid, chunk_expected_count, chunk_next_idx
    for entry in reversed(items):
        e_tid = entry.task_id.value
        e_ci, e_cc = entry.chunk_index, entry.chunk_count
        if tid_cur is None:
            if e_ci != e_cc - 1:
                raise _corrupt(
                    "corrupt_dependency_edge_page",
                    f"Incomplete/out-of-order chunk ({e_ci}/{e_cc}) for task {e_tid!r} in {shard_label}.",
                )
            tid_cur, exp_cur, next_cur = e_tid, e_cc, e_ci - 1
        elif e_tid == tid_cur:
            if e_cc != exp_cur:
                raise _corrupt(
                    "corrupt_dependency_edge_page",
                    f"Inconsistent chunk_count ({e_cc} != {exp_cur}) for task {e_tid!r} in {shard_label}.",
                )
            if e_ci != next_cur:
                raise _corrupt(
                    "corrupt_dependency_edge_page",
                    f"Duplicate or missing chunk ({e_ci} != expected {next_cur}) for task {e_tid!r} in {shard_label}.",
                )
            next_cur -= 1
        else:
            if next_cur != -1:
                raise _corrupt(
                    "corrupt_dependency_edge_page",
                    f"Incomplete chunks for task {tid_cur!r} (missing down to 0, stopped at {next_cur}) in {shard_label}.",
                )
            if e_tid > tid_cur:
                raise _corrupt(
                    "corrupt_dependency_edge_page",
                    f"Out-of-order task chunks ({e_tid!r} after {tid_cur!r}) in {shard_label}.",
                )
            if e_ci != e_cc - 1:
                raise _corrupt(
                    "corrupt_dependency_edge_page",
                    f"Incomplete/out-of-order chunk ({e_ci}/{e_cc}) for task {e_tid!r} in {shard_label}.",
                )
            tid_cur, exp_cur, next_cur = e_tid, e_cc, e_ci - 1
    return tid_cur, exp_cur, next_cur


DependencyRebuildPhase = Literal["scan_forward", "merge", "emit_pages", "finalize", "publish"]
DependencyRebuildStatus = Literal["in_progress", "budget_exhausted", "published", "stale", "conflict"]

_SPILL_PAGE_MAX_ITEMS: Final[int] = 256
_SPILL_PAGE_MAX_BYTES: Final[int] = 32 * 1024
_MAX_OVERFLOW_CHAIN_HOPS: Final[int] = 4096
_SCOPE_FENCE_MAX_BYTES: Final[int] = 16_384


def _bounded_file_bytes(path: Path, cap: int = _cov.COW_PAGE_MAX_BYTES, floor: int = 4096) -> int:
    try:
        return min(cap, max(floor, os.stat(path).st_size))
    except OSError:
        return cap


_REBUILD_CURSOR_KEYS: Final[frozenset[str]] = frozenset(
    (
        "shard_hex",
        "phase",
        "graph_rev",
        "graph_incarnation",
        "scope_evidence",
        "candidate",
        "edge_cursor",
        "scan_item_idx",
        "chunk_tid",
        "chunk_expected_count",
        "chunk_next_idx",
        "merge_head",
        "merge_tail",
        "left_page_idx",
        "left_item_idx",
        "right_page_idx",
        "right_item_idx",
        "out_page_idx",
        "last_emitted_pair",
        "merge_meta_pending",
        "emit_page_idx",
        "emit_item_idx",
        "after_prereq_id",
        "ovf_prereq_id",
        "ovf_next_idx",
        "ovf_tail_rel",
        "ovf_tail_digest",
        "entry_count",
        "verify_page_idx",
    )
)
_REBUILD_CURSOR_OPTIONAL_KEYS: Final[frozenset[str]] = frozenset(
    (
        "verify_ovf_rel",
        "verify_ovf_digest",
        "verify_ovf_hops",
        "verify_ovf_entry_idx",
        "clear_plan_idx",
    )
)
_REBUILD_CURSOR_ALL_KEYS: Final[frozenset[str]] = _REBUILD_CURSOR_KEYS | _REBUILD_CURSOR_OPTIONAL_KEYS
_VALID_REBUILD_PHASES: Final[frozenset[str]] = frozenset(("scan_forward", "merge", "emit_pages", "finalize", "publish"))
_TOMBSTONE_READ_BYTES: Final[int] = 8_192
_TASK_READ_BYTES: Final[int] = 32_768


@dataclass(frozen=True, slots=True)
class DependencyRebuildCursor:
    """Fixed-size O(1) continuation cursor for resumable dependency shard rebuilds."""

    shard_hex: str
    phase: DependencyRebuildPhase
    graph_rev: int
    graph_incarnation: kernel.Incarnation | None
    scope_evidence: ScopeEvidence
    candidate: CowCandidateState
    edge_cursor: DependencyEdgeScanCursor | None = None
    scan_item_idx: int = 0
    chunk_tid: str | None = None
    chunk_expected_count: int = 0
    chunk_next_idx: int = 0
    merge_head: int = 0
    merge_tail: int = 0
    left_page_idx: int = 0
    left_item_idx: int = 0
    right_page_idx: int = 0
    right_item_idx: int = 0
    out_page_idx: int = 0
    last_emitted_pair: tuple[str, str] | None = None
    merge_meta_pending: bool = False
    emit_page_idx: int = 0
    emit_item_idx: int = 0
    after_prereq_id: str | None = None
    ovf_prereq_id: str | None = None
    ovf_next_idx: int = 0
    ovf_tail_rel: str | None = None
    ovf_tail_digest: kernel.Digest | None = None
    entry_count: int = 0
    verify_page_idx: int = 0
    verify_ovf_rel: str | None = None
    verify_ovf_digest: str | None = None
    verify_ovf_hops: int = 0
    verify_ovf_entry_idx: int = 0
    clear_plan_idx: int = 0

    def __post_init__(self) -> None:
        _hex(self.shard_hex)
        if self.phase not in _VALID_REBUILD_PHASES:
            raise kernel.ValidationError("invalid_rebuild_phase", f"Invalid rebuild phase: {self.phase!r}.")
        kernel.require_strict_int(self.graph_rev, "graph_rev", min_value=0)
        if self.graph_incarnation is not None and type(self.graph_incarnation) is not kernel.Incarnation:
            raise kernel.ValidationError("invalid_graph_incarnation", "Expected Incarnation or None.")
        _req("scope_evidence", self.scope_evidence, ScopeEvidence)
        _req("candidate", self.candidate, CowCandidateState)
        if self.edge_cursor is not None and type(self.edge_cursor) is not DependencyEdgeScanCursor:
            raise kernel.ValidationError("invalid_edge_cursor", "Expected DependencyEdgeScanCursor or None.")
        for fname in (
            "scan_item_idx",
            "chunk_expected_count",
            "merge_head",
            "merge_tail",
            "left_page_idx",
            "left_item_idx",
            "right_page_idx",
            "right_item_idx",
            "out_page_idx",
            "emit_page_idx",
            "emit_item_idx",
            "ovf_next_idx",
            "entry_count",
            "verify_page_idx",
            "verify_ovf_hops",
            "verify_ovf_entry_idx",
            "clear_plan_idx",
        ):
            kernel.require_strict_int(getattr(self, fname), fname, min_value=0)
        kernel.require_strict_int(self.chunk_next_idx, "chunk_next_idx", min_value=-1)
        if self.chunk_tid is not None:
            kernel.TaskId(self.chunk_tid)
        if self.merge_head > self.merge_tail:
            raise kernel.ValidationError("invalid_merge_bounds", "merge_head must be <= merge_tail.")
        if self.last_emitted_pair is not None:
            pair = tuple(self.last_emitted_pair)
            if len(pair) != 2:
                raise kernel.ValidationError("invalid_last_emitted_pair", "Expected 2-element pair.")
            kernel.TaskId(pair[0])
            kernel.TaskId(pair[1])
            object.__setattr__(self, "last_emitted_pair", pair)
        kernel.require_strict_bool(self.merge_meta_pending, "merge_meta_pending")
        if self.after_prereq_id is not None:
            kernel.TaskId(self.after_prereq_id)
        if self.ovf_prereq_id is not None:
            kernel.TaskId(self.ovf_prereq_id)
        if self.ovf_tail_rel is not None:
            _overflow_path(self.ovf_tail_rel)
            _req("ovf_tail_digest", self.ovf_tail_digest, kernel.Digest)
        elif self.ovf_tail_digest is not None:
            raise kernel.ValidationError("unexpected_ovf_tail_digest", "ovf_tail_digest requires ovf_tail_rel.")
        if (self.verify_ovf_rel is None) != (self.verify_ovf_digest is None):
            raise kernel.ValidationError(
                "invalid_verify_ovf_link", "verify_ovf_rel and verify_ovf_digest must both be set or None."
            )
        if self.verify_ovf_rel is not None:
            _overflow_path(self.verify_ovf_rel)
            assert self.verify_ovf_digest is not None
            kernel.Digest(self.verify_ovf_digest)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to canonical fixed-size JSON mapping."""
        return {
            "shard_hex": self.shard_hex,
            "phase": self.phase,
            "graph_rev": self.graph_rev,
            "graph_incarnation": None if self.graph_incarnation is None else self.graph_incarnation.value,
            "scope_evidence": self.scope_evidence.to_dict(),
            "candidate": self.candidate.to_dict(),
            "edge_cursor": None if self.edge_cursor is None else self.edge_cursor.to_dict(),
            "scan_item_idx": self.scan_item_idx,
            "chunk_tid": self.chunk_tid,
            "chunk_expected_count": self.chunk_expected_count,
            "chunk_next_idx": self.chunk_next_idx,
            "merge_head": self.merge_head,
            "merge_tail": self.merge_tail,
            "left_page_idx": self.left_page_idx,
            "left_item_idx": self.left_item_idx,
            "right_page_idx": self.right_page_idx,
            "right_item_idx": self.right_item_idx,
            "out_page_idx": self.out_page_idx,
            "last_emitted_pair": None if self.last_emitted_pair is None else list(self.last_emitted_pair),
            "merge_meta_pending": self.merge_meta_pending,
            "emit_page_idx": self.emit_page_idx,
            "emit_item_idx": self.emit_item_idx,
            "after_prereq_id": self.after_prereq_id,
            "ovf_prereq_id": self.ovf_prereq_id,
            "ovf_next_idx": self.ovf_next_idx,
            "ovf_tail_rel": self.ovf_tail_rel,
            "ovf_tail_digest": None if self.ovf_tail_digest is None else self.ovf_tail_digest.value,
            "entry_count": self.entry_count,
            "verify_page_idx": self.verify_page_idx,
            "verify_ovf_rel": self.verify_ovf_rel,
            "verify_ovf_digest": self.verify_ovf_digest,
            "verify_ovf_hops": self.verify_ovf_hops,
            "verify_ovf_entry_idx": self.verify_ovf_entry_idx,
            "clear_plan_idx": self.clear_plan_idx,
        }

    @classmethod
    def from_dict(cls, raw: object) -> DependencyRebuildCursor:
        """Strictly deserialize a ``DependencyRebuildCursor`` mapping."""
        try:
            if not isinstance(raw, Mapping):
                raise _storage.StrictJsonError("dependency_rebuild_cursor must be a mapping.")
            extra = set(raw) - _REBUILD_CURSOR_ALL_KEYS
            missing = _REBUILD_CURSOR_KEYS - set(raw)
            if extra or missing:
                raise _storage.StrictJsonError(
                    f"dependency_rebuild_cursor keys mismatch: missing={sorted(missing)}, extra={sorted(extra)}."
                )
            p = raw
            inc_raw = p["graph_incarnation"]
            last_pair_raw = p["last_emitted_pair"]
            ovf_dig_raw = p["ovf_tail_digest"]
            return cls(
                shard_hex=p["shard_hex"],
                phase=p["phase"],
                graph_rev=p["graph_rev"],
                graph_incarnation=None if inc_raw is None else kernel.Incarnation(inc_raw),
                scope_evidence=ScopeEvidence.from_dict(p["scope_evidence"]),
                candidate=CowCandidateState.from_dict(p["candidate"]),
                edge_cursor=(
                    None if p["edge_cursor"] is None else DependencyEdgeScanCursor.from_dict(p["edge_cursor"])
                ),
                scan_item_idx=p["scan_item_idx"],
                chunk_tid=p["chunk_tid"],
                chunk_expected_count=p["chunk_expected_count"],
                chunk_next_idx=p["chunk_next_idx"],
                merge_head=p["merge_head"],
                merge_tail=p["merge_tail"],
                left_page_idx=p["left_page_idx"],
                left_item_idx=p["left_item_idx"],
                right_page_idx=p["right_page_idx"],
                right_item_idx=p["right_item_idx"],
                out_page_idx=p["out_page_idx"],
                last_emitted_pair=None if last_pair_raw is None else tuple(last_pair_raw),
                merge_meta_pending=p["merge_meta_pending"],
                emit_page_idx=p["emit_page_idx"],
                emit_item_idx=p["emit_item_idx"],
                after_prereq_id=p["after_prereq_id"],
                ovf_prereq_id=p["ovf_prereq_id"],
                ovf_next_idx=p["ovf_next_idx"],
                ovf_tail_rel=p["ovf_tail_rel"],
                ovf_tail_digest=None if ovf_dig_raw is None else kernel.Digest(ovf_dig_raw),
                entry_count=p["entry_count"],
                verify_page_idx=p["verify_page_idx"],
                verify_ovf_rel=p.get("verify_ovf_rel"),
                verify_ovf_digest=p.get("verify_ovf_digest"),
                verify_ovf_hops=p.get("verify_ovf_hops", 0),
                verify_ovf_entry_idx=p.get("verify_ovf_entry_idx", 0),
                clear_plan_idx=p.get("clear_plan_idx", 0),
            )
        except (_storage.StrictJsonError, kernel.ValidationError, kernel.FailClosedError) as exc:
            raise _corrupt("corrupt_dependency_rebuild_cursor", str(exc), exc) from exc


@dataclass(frozen=True, slots=True)
class DependencyRebuildStepResult:
    """Outcome of one bounded step of ``DependencyIndex.rebuild_shard_step()``."""

    status: DependencyRebuildStatus
    cursor: DependencyRebuildCursor | None
    result: _cov.RebuildResult | None = None
    exhausted_reason: kernel.ExhaustionReason | None = None
    reclaimed: bool = False
    detail: str | None = None


def _page_bytes(entries: Sequence[dict[str, Any]], lo: list[Any], hi: list[Any]) -> int:
    # Conservative body size + fixed CoW envelope header reserve.
    return len(_storage.canonical_json_bytes({"entries": list(entries), "min_key": lo, "max_key": hi})) + 512


def _write_overflow(
    cow: _cov.CowPageStore,
    *,
    incarnation: str,
    page_rev: int,
    pid: kernel.TaskId,
    graph_rev: int,
    dep_ids: Sequence[kernel.TaskId],
    candidate_gen: str | None = None,
    budget: kernel.WorkBudget | None = None,
) -> tuple[str, kernel.Digest]:
    """Write immutable overflow page(s) bounded to ``COW_PAGE_MAX_BYTES`` (56 KiB)."""

    def _rel(idx: int) -> str:
        return (
            _ovf_rel(pid, page_rev, idx) if candidate_gen is None else _cand_ovf_rel(candidate_gen, pid, page_rev, idx)
        )

    remaining, chunks = sorted(set(dep_ids)), []
    while remaining:
        take, idx = min(len(remaining), 3000), len(chunks)
        while take > 1:
            sample = {
                "prereq_task_id": pid.value,
                "source_graph_rev": graph_rev,
                "dependent_task_ids": [t.value for t in remaining[:take]],
                "next_overflow_rel": _rel(idx + 1),
                "next_overflow_digest": _ZERO_DIGEST,
            }
            if _page_bytes((sample,), [pid.value, idx], [pid.value, idx]) <= _cov.COW_PAGE_MAX_BYTES:
                break
            take = max(1, take - max(1, take // 8))
        chunks.append(remaining[:take])
        remaining = remaining[take:]
    n_rel: str | None = None
    n_dig: kernel.Digest | None = None
    for idx in range(len(chunks) - 1, -1, -1):
        body = {
            "prereq_task_id": pid.value,
            "source_graph_rev": graph_rev,
            "dependent_task_ids": [t.value for t in chunks[idx]],
            "next_overflow_rel": n_rel,
            "next_overflow_digest": None if n_dig is None else n_dig.value,
        }
        key = (pid.value, idx)
        ref = cow.write_page(
            incarnation=incarnation,
            page_rev=page_rev,
            page_index=idx,
            entries=(body,),
            min_key=key,
            max_key=key,
            rel_path=_rel(idx),
            max_bytes=_cov.COW_PAGE_MAX_BYTES,
            budget=budget,
        )
        n_rel, n_dig = ref.page_path, ref.content_digest
    assert n_rel is not None and n_dig is not None
    return n_rel, n_dig


def _read_overflow(
    cow: _cov.CowPageStore, pid: kernel.TaskId, rel: str, digest: kernel.Digest
) -> tuple[kernel.TaskId, ...]:
    collected, seen = set(), set()
    cur_rel, cur_dig = rel, digest
    while cur_rel is not None:
        if cur_rel in seen:
            raise _corrupt("corrupt_dependency_overflow", f"Cycle in overflow chain at {cur_rel!r}.")
        seen.add(cur_rel)
        try:
            _overflow_path(cur_rel)
            env = cow.read_page(cur_rel, expected_digest=cur_dig, max_bytes=_cov.COW_PAGE_MAX_BYTES)
            if len(env.entries) != 1:
                raise _corrupt("corrupt_dependency_overflow", f"Overflow page {cur_rel!r} must hold 1 entry.")
            p = _storage.require_mapping_exact_keys(env.entries[0], _OVERFLOW_KEYS, record_type="dep_overflow")
            if p["prereq_task_id"] != pid.value or type(p["dependent_task_ids"]) not in (list, tuple):
                raise _corrupt("corrupt_dependency_overflow", f"Invalid overflow body in {cur_rel!r}.")
            collected.update(kernel.TaskId(x) for x in p["dependent_task_ids"])
            n_rel, n_dig = p["next_overflow_rel"], p["next_overflow_digest"]
            if (n_rel is None) != (n_dig is None):
                raise _corrupt("corrupt_dependency_overflow", f"Inconsistent overflow link in {cur_rel!r}.")
            cur_rel = None if n_rel is None else _overflow_path(n_rel)
            cur_dig = None if n_dig is None else kernel.Digest(n_dig)
        except _cov.ProjectionUnavailableError:
            raise
        except (_storage.StrictJsonError, kernel.ValidationError, TypeError) as exc:
            raise _corrupt("corrupt_dependency_overflow", str(exc), exc) from exc
    return tuple(sorted(collected))


def _write_shard(
    cow: _cov.CowPageStore,
    *,
    incarnation: str,
    page_rev: int,
    graph_rev: int,
    entries: Mapping[str, Mapping[str, Any]],
    floors: Mapping[str, _cov.DeletionFloor],
    spill_ids: set[str] | None = None,
) -> tuple[str, kernel.Digest]:
    rows: list[dict[str, Any]] = []
    for key in sorted(entries):
        e = DependencyReverseEntry.from_dict(entries[key])
        if len(e.dependent_task_ids) > DEPENDENCY_OUT_DEGREE_OVERFLOW_LIMIT and (
            spill_ids is None or key in spill_ids or e.overflow_page_rel is None
        ):
            rel, dig = _write_overflow(
                cow,
                incarnation=incarnation,
                page_rev=page_rev,
                pid=e.prereq_task_id,
                graph_rev=e.source_graph_rev,
                dep_ids=e.dependent_task_ids,
            )
            e = DependencyReverseEntry(
                e.prereq_task_id, e.source_graph_rev, e.source_task_rev, e.tombstone_bit, (), rel, dig
            )
        rows.append(e.to_dict())
    chunks: list[list[dict[str, Any]]] = []
    for row in rows:
        cand = [*chunks[-1], row] if chunks else [row]
        fits = (
            len(cand) <= DEPENDENCY_PAGE_MAX_ENTRIES
            and _page_bytes(cand, [cand[0]["prereq_task_id"]], [cand[-1]["prereq_task_id"]])
            <= DEPENDENCY_PAGE_MAX_BYTES
        )
        if chunks and fits:
            chunks[-1].append(row)
        else:
            chunks.append([row])
    refs = [
        cow.write_page(
            incarnation=incarnation,
            page_rev=page_rev,
            page_index=i,
            entries=c,
            min_key=(c[0]["prereq_task_id"],),
            max_key=(c[-1]["prereq_task_id"],),
            max_bytes=DEPENDENCY_PAGE_MAX_BYTES,
        )
        for i, c in enumerate(chunks)
    ]
    extra = {
        "covered_graph_rev": graph_rev,
        "entry_count": len(rows),
        "deletion_floors": {k: v.to_dict() for k, v in sorted(floors.items())},
    }
    return cow.write_manifest(incarnation=incarnation, rev=page_rev, page_refs=refs, extra_fields=extra)


def _iter_entries(
    cow: _cov.CowPageStore, manifest: Mapping[str, Any], target: str | None = None
) -> list[DependencyReverseEntry]:
    out: list[DependencyReverseEntry] = []
    for ref in cow.iter_manifest_page_refs(manifest):
        if target is not None and (
            not ref.min_key or not ref.max_key or not str(ref.min_key[0]) <= target <= str(ref.max_key[0])
        ):
            continue
        env = cow.read_page(ref.page_path, expected_digest=ref.content_digest, max_bytes=DEPENDENCY_PAGE_MAX_BYTES)
        for raw in env.entries:
            e = DependencyReverseEntry.from_dict(raw)
            if target is None or e.prereq_task_id.value == target:
                out.append(e)
        if target is not None:
            return out
    return out


def _resolve_deps(cow: _cov.CowPageStore, entry: DependencyReverseEntry) -> tuple[kernel.TaskId, ...]:
    if entry.overflow_page_rel is not None:
        assert entry.overflow_page_digest is not None
        return _read_overflow(cow, entry.prereq_task_id, entry.overflow_page_rel, entry.overflow_page_digest)
    if len(entry.dependent_task_ids) > DEPENDENCY_OUT_DEGREE_OVERFLOW_LIMIT:
        raise _corrupt("corrupt_dependency_entry", "Inline dependent_task_ids exceeds overflow limit.")
    return entry.dependent_task_ids


def _verify_overflow_chain(
    cow: _cov.CowPageStore,
    pid: kernel.TaskId,
    rel: str,
    digest: kernel.Digest,
    *,
    budget: kernel.WorkBudget | None = None,
    start_hops: int = 0,
    resumable: bool = False,
) -> tuple[str | None, kernel.Digest | None, int]:
    """Validate an overflow chain without materializing all dependent IDs in memory."""
    seen: set[str] = set()
    cur_rel: str | None = rel
    cur_dig: kernel.Digest | None = digest
    total_hops = start_hops
    hops_this_turn = 0
    while cur_rel is not None:
        if cur_rel in seen:
            raise _corrupt("corrupt_dependency_overflow", f"Cycle in overflow chain at {cur_rel!r}.")
        if total_hops >= _MAX_OVERFLOW_CHAIN_HOPS:
            raise _corrupt(
                "corrupt_dependency_overflow",
                f"Overflow chain exceeded {_MAX_OVERFLOW_CHAIN_HOPS} hops at {cur_rel!r}.",
            )
        try:
            _overflow_path(cur_rel)
        except (_storage.StrictJsonError, kernel.ValidationError, TypeError) as exc:
            raise _corrupt("corrupt_dependency_overflow", str(exc), exc) from exc
        hop_bytes = _bounded_file_bytes(cow._base_dir / cur_rel)
        if resumable and budget is not None and hops_this_turn >= 1:
            if effective_remaining_ops(budget) < 2 or effective_remaining_bytes(budget) < hop_bytes + 2048:
                return cur_rel, cur_dig, total_hops
        seen.add(cur_rel)
        try:
            env, _ = cow.read_page_measured(
                cur_rel,
                expected_digest=cur_dig,
                max_bytes=hop_bytes,
                budget=budget,
            )
            if len(env.entries) != 1:
                raise _corrupt("corrupt_dependency_overflow", f"Overflow page {cur_rel!r} must hold 1 entry.")
            p = _storage.require_mapping_exact_keys(env.entries[0], _OVERFLOW_KEYS, record_type="dep_overflow")
            if p["prereq_task_id"] != pid.value or type(p["dependent_task_ids"]) not in (list, tuple):
                raise _corrupt("corrupt_dependency_overflow", f"Invalid overflow body in {cur_rel!r}.")
            n_rel, n_dig = p["next_overflow_rel"], p["next_overflow_digest"]
            if (n_rel is None) != (n_dig is None):
                raise _corrupt("corrupt_dependency_overflow", f"Inconsistent overflow link in {cur_rel!r}.")
            cur_rel = None if n_rel is None else _overflow_path(n_rel)
            cur_dig = None if n_dig is None else kernel.Digest(n_dig)
        except _cov.ProjectionUnavailableError as exc:
            if resumable and _is_budget_err(exc) and hops_this_turn >= 1:
                return cur_rel, cur_dig, total_hops
            raise
        except (_storage.StrictJsonError, kernel.ValidationError, TypeError) as exc:
            raise _corrupt("corrupt_dependency_overflow", str(exc), exc) from exc
        total_hops += 1
        hops_this_turn += 1
    return None, None, total_hops


def _verify_manifest_overflow_chains(
    cow: _cov.CowPageStore,
    manifest: Mapping[str, Any],
    *,
    budget: kernel.WorkBudget | None = None,
) -> None:
    """Verify every overflow chain referenced by ``manifest`` exists and matches its digest."""
    for ref in cow.iter_manifest_page_refs(manifest, budget=budget):
        env, _ = cow.read_page_measured(
            ref.page_path,
            expected_digest=ref.content_digest,
            max_bytes=DEPENDENCY_PAGE_MAX_BYTES,
            budget=budget,
        )
        for raw in env.entries:
            entry = DependencyReverseEntry.from_dict(raw)
            if entry.overflow_page_rel is not None:
                assert entry.overflow_page_digest is not None
                _verify_overflow_chain(
                    cow,
                    entry.prereq_task_id,
                    entry.overflow_page_rel,
                    entry.overflow_page_digest,
                    budget=budget,
                )


class _DependencyLeafApplier:
    def __init__(
        self,
        cow: _cov.CowPageStore,
        pid: kernel.ProjectId,
        scope: kernel.ScopeKey,
        default_inc: str,
        graph_rev: int,
        min_rev: int,
    ) -> None:
        self._cow, self._pid, self._scope = cow, pid, scope
        self._default_inc, self._graph_rev, self._min_rev = default_inc, graph_rev, min_rev

    def apply_to_leaf(
        self, manifest: Mapping[str, Any] | None, deltas: Sequence[_cov.MonotonicDelta], *, clear_all_floors: bool
    ) -> _cov.LeafApplyResult:
        if manifest is None:
            entries, floors, inc, prev_rev, prev_graph = {}, {}, self._default_inc, 0, -1
        else:
            raw_floors = manifest.get("deletion_floors")
            if not isinstance(raw_floors, Mapping):
                raise _corrupt("corrupt_dependency_manifest", "Manifest deletion_floors must be a mapping.")
            entries = {e.prereq_task_id.value: e.to_dict() for e in _iter_entries(self._cow, manifest)}
            floors = {k: _cov.DeletionFloor.from_dict(v) for k, v in raw_floors.items()}
            inc, prev_rev, prev_graph = (
                str(manifest["incarnation"]),
                _m_int(manifest, "rev"),
                _m_int(manifest, "covered_graph_rev"),
            )
        next_entries, next_floors, changed = _cov.apply_monotonic_map_deltas(
            entries, floors, deltas, clear_all_floors=clear_all_floors
        )
        next_graph = max(prev_graph, self._graph_rev)
        if not (changed or manifest is None or next_graph > prev_graph):
            return _cov.LeafApplyResult(None, None, False, {"covered_graph_rev": next_graph})
        rel, dig = _write_shard(
            self._cow,
            incarnation=inc,
            page_rev=max(prev_rev + 1, self._min_rev),
            graph_rev=next_graph,
            entries=next_entries,
            floors=next_floors,
            spill_ids={d.entity_id for d in deltas if d.op == "upsert"},
        )
        return _cov.LeafApplyResult(rel, dig, True, {"covered_graph_rev": next_graph})


def _merge_chunks(entries: Sequence[project.DependencyEdgeEntry]) -> dict[str, tuple[kernel.TaskId, ...]]:
    grouped: dict[str, dict[int, tuple[int, tuple[kernel.TaskId, ...]]]] = {}
    for e in entries:
        chunks = grouped.setdefault(e.task_id.value, {})
        if e.chunk_index in chunks:
            raise _corrupt("corrupt_dependency_edge_page", f"Duplicate chunk for {e.task_id.value!r}.")
        chunks[e.chunk_index] = (e.chunk_count, e.depends_on)
    merged: dict[str, tuple[kernel.TaskId, ...]] = {}
    for tid_str, chunks in sorted(grouped.items()):
        counts = {cnt for cnt, _ in chunks.values()}
        if len(counts) != 1 or len(chunks) != next(iter(counts)):
            raise _corrupt("corrupt_dependency_edge_page", f"Incomplete edge chunks for {tid_str!r}.")
        merged[tid_str] = tuple(sorted({d for idx in sorted(chunks) for d in chunks[idx][1]}))
    return merged


def read_task_depends_on_blob(
    task: project.TaskAggregate,
    reader: project.ProjectTruthReader,
    *,
    allow_list_subclass: bool = False,
) -> tuple[kernel.TaskId, ...]:
    """Return a task's prerequisite IDs, validating overflow blob content when present."""
    if task.depends_on_blob_ref is None:
        return task.depends_on_task_ids
    payload = _storage.require_mapping_exact_keys(
        reader.read_blob(task.depends_on_blob_ref),
        _BLOB_KEYS,
        record_type="task_depends_on",
    )
    header = (payload["schema_format"], payload["kind"], payload["task_id"])
    raw_ids = payload["depends_on_task_ids"]
    valid_list = isinstance(raw_ids, list) if allow_list_subclass else type(raw_ids) is list
    if header != (project.FORMAT_VERSION, "task_depends_on", task.task_id.value) or not valid_list:
        raise _corrupt("corrupt_depends_on_blob", f"Invalid depends_on blob for {task.task_id.value!r}.")
    return tuple(sorted({kernel.TaskId(item) for item in raw_ids}))


def read_dependency_edge_shard(
    reader: project.ProjectTruthReader,
    shard_ref: project.DependencyEdgeShardRef,
    *,
    ensure_durable: bool,
) -> dict[str, tuple[kernel.TaskId, ...]]:
    """Read and validate one dependency edge shard page chain into merged forward edges."""
    raw_entries: list[project.DependencyEdgeEntry] = []
    seen_refs: set[str] = set()
    cursor: project.DependencyEdgeShardRef | None = shard_ref
    pages = 0
    while cursor is not None:
        if cursor.ref in seen_refs:
            raise _corrupt("corrupt_dependency_edge_page", f"Cycle in edge shard chain at {cursor.ref!r}.")
        seen_refs.add(cursor.ref)
        page = reader.read_dependency_edge_page(
            cursor.ref,
            expected_digest=cursor.digest,
            ensure_durable=ensure_durable,
        )
        pages += 1
        raw_entries.extend(page.items)
        cursor = page.prev_page
    if pages != shard_ref.page_count or len(raw_entries) != shard_ref.entry_count:
        raise _corrupt(
            "corrupt_dependency_edge_page",
            f"Edge shard chain mismatch: {pages}/{shard_ref.page_count}.",
        )
    return _merge_chunks(raw_entries)


def read_reverse_edge_shard_map(
    reader: project.ProjectTruthReader,
    graph: project.DependencyGraphSnapshot,
    shard_hexes: set[str] | frozenset[str],
    *,
    ensure_durable: bool = True,
) -> dict[str, dict[str, set[kernel.TaskId]]]:
    """Read graph edge shards and project live non-tombstoned reverse edges for ``shard_hexes``."""
    reverse: dict[str, dict[str, set[kernel.TaskId]]] = {hx: {} for hx in shard_hexes}
    tombstone_cache: dict[kernel.TaskId, bool] = {}
    for _, shard_ref in sorted(graph.edge_shards.items()):
        forward = read_dependency_edge_shard(reader, shard_ref, ensure_durable=ensure_durable)
        for dep_str, prereqs in sorted(forward.items()):
            matched = [prereq for prereq in prereqs if dependency_shard_hex(prereq) in shard_hexes]
            if not matched:
                continue
            dep_tid = kernel.TaskId(dep_str)
            if dep_tid not in tombstone_cache:
                tombstone_cache[dep_tid] = (
                    reader.read_task_tombstone(dep_tid, ensure_durable=ensure_durable) is not None
                )
            if not tombstone_cache[dep_tid]:
                for prereq in matched:
                    reverse[dependency_shard_hex(prereq)].setdefault(prereq.value, set()).add(dep_tid)
    return reverse


class DependencyIndex:
    """16-shard reverse dependency index backed by ``MonotonicProjectionPublisher``."""

    def __init__(
        self,
        layout: project.ProjectLayout | Path,
        *,
        project_id: kernel.ProjectId | str | None = None,
        storage: _storage.DurableStore | None = None,
        locks: project.ProjectLockManager | None = None,
        reader: project.ProjectTruthReader | None = None,
        project_store: project.ProjectStore | None = None,
        verifier: _cov.CoverageVerifier | None = None,
        publisher: _cov.MonotonicProjectionPublisher[_cov.MonotonicDelta] | None = None,
    ) -> None:
        self._layout = layout if isinstance(layout, project.ProjectLayout) else project.ProjectLayout(layout)
        self._storage = storage or _storage.DurableStore()
        self._project_store = project_store
        self._locks = locks or (
            project_store.locks if project_store is not None else project.ProjectLockManager(self._layout)
        )
        self._project_id = (
            None
            if project_id is None
            else (project_id if type(project_id) is kernel.ProjectId else kernel.ProjectId(project_id))
        )
        self._reader = reader or (
            project_store.reader
            if project_store is not None
            else project.ProjectTruthReader(
                self._layout, storage=self._storage, locks=self._locks, project_id_resolver=self._pid
            )
        )
        self._verifier, self._publisher = verifier, publisher

    @property
    def layout(self) -> project.ProjectLayout:
        return self._layout

    def _pid(self) -> kernel.ProjectId:
        if self._project_id is None:
            self._project_id = self._reader.read_project_identity().project_id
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

    def _get_publisher(self) -> _cov.MonotonicProjectionPublisher[_cov.MonotonicDelta]:
        if self._publisher is None:
            if self._project_store is None:
                raise kernel.ValidationError(
                    "project_store_required", "Write operations require project_store or publisher."
                )
            self._publisher = _cov.MonotonicProjectionPublisher(
                self._project_store, project_id=self._pid(), storage=self._storage, locks=self._locks
            )
        return self._publisher

    def _cow(self, scope: kernel.ScopeKey) -> _cov.CowPageStore:
        return _cov.CowPageStore(
            _cov.default_leaf_base_dir(self._layout, scope),
            project_id=self._pid(),
            domain="dependency",
            scope_key=scope,
            storage=self._storage,
        )

    def _read_edge_shard(
        self, shard_ref: project.DependencyEdgeShardRef, *, ensure_durable: bool
    ) -> dict[str, tuple[kernel.TaskId, ...]]:
        return read_dependency_edge_shard(self._reader, shard_ref, ensure_durable=ensure_durable)

    def _task_deps(self, task: project.TaskAggregate) -> tuple[kernel.TaskId, ...]:
        try:
            return read_task_depends_on_blob(task, self._reader)
        except (_storage.StrictJsonError, kernel.ValidationError) as exc:
            raise _corrupt("corrupt_depends_on_blob", str(exc), exc) from exc

    def _probe(self, scope: kernel.ScopeKey, *, ensure_durable: bool, raise_on_error: bool) -> _ShardProbe:
        verifier = self._get_verifier()
        status, v_before, dirty = verifier.capture_vector("dependency", (scope,), include_catalog=True)
        if status != _cov.CoverageStatus.VERIFIED or v_before is None:
            reason = _cov.ProjectionReasonCode.INDEX_UNAVAILABLE.to_ref()
            env = (
                verifier.finalize_proof(v_before).envelope
                if v_before is not None
                else _cov.CoverageEnvelope(_cov.CoverageState.UNVERIFIED, kernel.ProofVerdict.UNVERIFIED, reason, dirty)
            )
            if raise_on_error:
                raise _cov.ProjectionUnavailableError(
                    "dependency_coverage_unavailable",
                    f"{scope.value} not cleanly covered.",
                    reason=env.reason or reason,
                )
            return _ShardProbe(scope, env, None, None, 0, None, False)
        se = v_before.entries[0]
        try:
            if se.view_root is not None:
                manifest = self._cow(scope).read_manifest(se.view_root, expected_digest=se.view_root_digest)
                covered_rev, count = _m_int(manifest, "covered_graph_rev"), _m_int(manifest, "entry_count")
            else:
                fence = self._reader.read_scope_fence(scope, ensure_durable=ensure_durable)
                raw_rev = None if fence is None else fence.domain_meta.get("covered_graph_rev")
                manifest, covered_rev, count = None, (None if raw_rev is None else int(raw_rev)), 0
            graph = self._reader.read_dependency_graph(ensure_durable=ensure_durable)
        except _PASSTHROUGH:
            raise
        except _READ_ERRORS as exc:
            if raise_on_error:
                raise
            return _ShardProbe(scope, _err_env(exc, scope), None, None, 0, None, False)
        eff_rev = 0 if (covered_rev is None and graph.graph_rev == 0) else covered_rev
        current = eff_rev is not None and eff_rev == graph.graph_rev
        env = (
            _cov.CoverageEnvelope(_cov.CoverageState.VERIFIED, kernel.ProofVerdict.VERIFIED)
            if current
            else _stale_env(scope)
        )
        return _ShardProbe(scope, env, manifest, eff_rev, count, graph, current, v_before)

    def _read_and_finalize(
        self, tid: kernel.TaskId, probe: _ShardProbe
    ) -> tuple[tuple[kernel.TaskId, ...], _cov.CoverageEnvelope | None]:
        deps: tuple[kernel.TaskId, ...] = ()
        if probe.manifest is not None:
            cow = self._cow(probe.scope_key)
            matches = _iter_entries(cow, probe.manifest, tid.value)
            deps = _resolve_deps(cow, matches[0]) if matches else ()
        assert probe.vector is not None
        check = self._get_verifier().finalize_proof(probe.vector)
        if check.verdict is not kernel.ProofVerdict.VERIFIED or check.proof is None:
            return (), check.envelope
        return ((), _stale_env(probe.scope_key)) if not probe.is_current else (deps, None)

    def settle_covered_cleanup(self, scope: kernel.ScopeKey, tx: kernel.TxId, *, actor: kernel.VerifiedActor) -> bool:
        """An empty delta is sufficient only if no graph update was missed, including on a colliding shard."""
        fence = self._reader.read_scope_fence(scope, ensure_durable=True)
        if fence is None or fence.pending_empty:
            return True
        rev = self._reader.read_dependency_graph(ensure_durable=True).graph_rev
        if fence.domain_meta.get("covered_graph_rev", 0) < rev:
            return False
        self.apply_graph_delta(
            scope,
            tx,
            (),
            covered_graph_rev=rev,
            actor=actor,
            expected_fence_rev=fence.rev,
            expected_incarnation=fence.scope_incarnation,
        )
        return True

    def apply_graph_delta(
        self,
        shard_scope_key: kernel.ScopeKey,
        tx_id: kernel.TxId,
        deltas: Sequence[_cov.MonotonicDelta],
        *,
        covered_graph_rev: int,
        actor: kernel.VerifiedActor,
        expected_incarnation: str | kernel.Incarnation | None = None,
        expected_fence_rev: int | kernel.Revision | None = None,
        updated_at: datetime | str | None = None,
    ) -> _cov.PublishOutcome:
        """Publish monotonic reverse-edge deltas via ``MonotonicProjectionPublisher``."""
        _req("scope_key", shard_scope_key, kernel.ScopeKey)
        raw_sk = shard_scope_key.value
        if not raw_sk.startswith("dep:") or raw_sk == "dep:graph":
            raise kernel.ValidationError("invalid_dependency_scope", f"Expected dep:<shard>, got {raw_sk!r}.")
        _hex(raw_sk.removeprefix("dep:"))
        kernel.require_strict_int(covered_graph_rev, "covered_graph_rev", min_value=0)
        checked = tuple(deltas)
        for d in checked:
            if type(d) is not _cov.MonotonicDelta or len(d.monotonic_key) != 3:
                raise kernel.ValidationError("invalid_dependency_delta", "Expected 3-tuple key MonotonicDelta.")
            if d.op == "upsert":
                e = DependencyReverseEntry.from_dict(d.payload)
                if (
                    e.prereq_task_id.value != d.entity_id
                    or dependency_shard_scope_key(e.prereq_task_id) != shard_scope_key
                ):
                    raise kernel.ValidationError("delta_target_mismatch", "Delta entry does not match entity/shard.")
        pub, exp = self._get_publisher(), expected_incarnation
        fence = None if exp is not None else self._reader.read_scope_fence(shard_scope_key, ensure_durable=False)
        if exp is not None:
            inc = exp.value if type(exp) is kernel.Incarnation else exp
        else:
            inc = fence.scope_incarnation.value if fence is not None else f"dep-{tx_id.value[:24]}"
        applier = _DependencyLeafApplier(
            self._cow(shard_scope_key),
            self._pid(),
            shard_scope_key,
            inc,
            covered_graph_rev,
            1 if fence is None else fence.rev.value + 1,
        )
        return pub.publish_deltas(
            shard_scope_key,
            tx_id,
            checked,
            applier=applier,
            actor=actor,
            expected_incarnation=exp,
            expected_fence_rev=expected_fence_rev,
            updated_at=updated_at,
        )

    def resolve_wakeup_targets(self, prereq_task_id: kernel.TaskId | str) -> WakeupTargets:
        """Zero-write lookup of downstream wakeup targets; fails closed with ``fallback_bump_catalog=True``."""
        tid = _tid(prereq_task_id)
        scope = dependency_shard_scope_key(tid)
        probe = self._probe(scope, ensure_durable=False, raise_on_error=False)
        if probe.vector is None:
            return WakeupTargets(tid, (), (), True, probe.envelope)
        try:
            deps, fail_env = self._read_and_finalize(tid, probe)
        except _PASSTHROUGH:
            raise
        except _READ_ERRORS as exc:
            return WakeupTargets(tid, (), (), True, _err_env(exc, scope))
        if fail_env is not None:
            return WakeupTargets(tid, (), (), True, fail_env)
        ready_keys: set[kernel.ScopeKey] = set()
        fallback = False
        for dep_id in deps:
            try:
                task = self._reader.read_task(dep_id, ensure_durable=False)
                if task is None:
                    fallback = fallback or (self._reader.read_task_tombstone(dep_id, ensure_durable=False) is None)
                else:
                    ready_keys.add(ready_owner_scope_key(task.placement, group_name=task.group_name))
            except _PASSTHROUGH:
                raise
            except (*_READ_ERRORS, kernel.ValidationError):
                fallback = True
        return WakeupTargets(tid, deps, tuple(sorted(ready_keys)), fallback, probe.envelope)

    def prove_dependents_for_cleanup(self, prereq_task_id: kernel.TaskId | str) -> tuple[kernel.TaskId, ...]:
        """Prove live direct dependents under ``DEPENDENCY_GRAPH(30)`` (raises on unverified/stale)."""
        tid = _tid(prereq_task_id)
        self._locks.assert_held(
            _storage.LockKey(
                "shared", project.SHARED_LOCK_RANKS["DEPENDENCY_GRAPH"], self._layout.dependency_graph_lock_file
            ),
            min_mode="exclusive",
        )
        scope = dependency_shard_scope_key(tid)
        # On a freshly initialized zero-dependency project (graph_rev == 0, no edge shards, and absent
        # lazy shard fence dep:<xx>), a verified clean dep:graph catalog with covered_graph_rev == 0
        # proves zero direct dependents for both cleanup start and final deletion.
        if self._reader.read_scope_fence(scope, ensure_durable=True) is None:
            graph_empty = self._reader.read_dependency_graph(ensure_durable=True)
            if graph_empty.graph_rev == 0 and not graph_empty.edge_shards:
                verifier = self._get_verifier()
                status, v_before, _dirty = verifier.capture_vector("dependency", (), include_catalog=True)
                if status == _cov.CoverageStatus.VERIFIED and v_before is not None:
                    dep_graph_fence = self._reader.read_scope_fence(kernel.ScopeKey("dep:graph"), ensure_durable=True)
                    if (
                        dep_graph_fence is not None
                        and dep_graph_fence.domain_meta.get("covered_graph_rev") == 0
                        and verifier.finalize_proof(v_before).proof is not None
                    ):
                        return ()
        probe = self._probe(scope, ensure_durable=True, raise_on_error=True)
        assert probe.graph is not None
        if not probe.is_current:
            raise _cov.ProjectionUnavailableError(
                "dependency_shard_stale",
                f"{scope.value} covered_graph_rev ({probe.covered_graph_rev}) != graph_rev ({probe.graph.graph_rev}).",
                reason=_cov.ProjectionReasonCode.INDEX_NOT_READY.to_ref(),
            )
        candidates, fail_env = self._read_and_finalize(tid, probe)
        if fail_env is not None:
            raise _cov.ProjectionUnavailableError(
                "dependency_coverage_unverified",
                f"CoverageProof failed for {scope.value}.",
                reason=fail_env.reason or _cov.ProjectionReasonCode.INDEX_UNAVAILABLE.to_ref(),
            )
        live: list[kernel.TaskId] = []
        edge_cache: dict[str, dict[str, tuple[kernel.TaskId, ...]]] = {}
        for dep_id in candidates:
            if self._reader.read_task_tombstone(dep_id, ensure_durable=True) is not None:
                continue
            task = self._reader.read_task(dep_id, ensure_durable=True)
            if task is None:
                raise _cov.ProjectionUnavailableError(
                    "dependent_task_unverifiable",
                    f"{dep_id.value!r} missing without tombstone.",
                    reason=_cov.ProjectionReasonCode.INDEX_UNAVAILABLE.to_ref(),
                )
            if task.dependency_graph_rev < probe.graph.graph_rev:
                hx = dependency_shard_hex(dep_id)
                if hx not in edge_cache:
                    ref = probe.graph.edge_shards.get(hx)
                    edge_cache[hx] = {} if ref is None else self._read_edge_shard(ref, ensure_durable=True)
                deps = edge_cache[hx].get(dep_id.value, ())
            else:
                deps = self._task_deps(task)
            if tid in deps:
                live.append(dep_id)
        return tuple(sorted(live))

    def _scope_fences(self) -> ScopeFenceStore:
        return ScopeFenceStore(self._layout, project_id=self._pid(), storage=self._storage, locks=self._locks)

    def _read_graph_budgeted(
        self,
        *,
        budget: kernel.WorkBudget | None,
        ensure_durable: bool = True,
    ) -> tuple[project.DependencyGraphSnapshot | None, kernel.ExhaustionReason | None]:
        res: kernel.BudgetReservation | None = None
        if budget is not None:
            res = budget.reserve(max_operations=1, max_bytes=_GRAPH_HEAD_MAX_BYTES)
            if res is None:
                return None, budget.snapshot().exhaustion_reason
        committed = False
        try:
            graph = self._reader.read_dependency_graph(ensure_durable=ensure_durable)
            actual = len(_storage.canonical_json_bytes(graph.to_payload(), record_type="dependency_graph"))
            if budget is not None and res is not None:
                budget.commit(res, actual_operations=1, actual_bytes=actual)
                committed = True
        except BaseException:
            if budget is not None and res is not None and not committed:
                budget.release(res)
            raise
        return graph, None

    def _capture_scope_evidence_budgeted(
        self,
        scope: kernel.ScopeKey,
        *,
        budget: kernel.WorkBudget | None,
        ensure_durable: bool = True,
    ) -> tuple[ScopeEvidence | None, kernel.ExhaustionReason | None]:
        res: kernel.BudgetReservation | None = None
        if budget is not None:
            res = budget.reserve(max_operations=1, max_bytes=_SCOPE_FENCE_MAX_BYTES)
            if res is None:
                return None, budget.snapshot().exhaustion_reason
        committed = False
        try:
            ev = self._scope_fences().capture_scope_evidence((scope,), ensure_durable=ensure_durable)[0]
            actual = len(_storage.canonical_json_bytes(ev.to_dict(), record_type="scope_evidence"))
            if budget is not None and res is not None:
                budget.commit(res, actual_operations=1, actual_bytes=actual)
                committed = True
        except BaseException:
            if budget is not None and res is not None and not committed:
                budget.release(res)
            raise
        return ev, None

    def _read_scope_fence_budgeted(
        self,
        scope: kernel.ScopeKey,
        *,
        budget: kernel.WorkBudget | None,
        ensure_durable: bool = True,
    ) -> tuple[project.ScopeFenceSnapshot | None, bool, kernel.ExhaustionReason | None]:
        res: kernel.BudgetReservation | None = None
        if budget is not None:
            res = budget.reserve(max_operations=1, max_bytes=_SCOPE_FENCE_MAX_BYTES)
            if res is None:
                return None, False, budget.snapshot().exhaustion_reason
        committed = False
        try:
            fence = self._reader.read_scope_fence(scope, ensure_durable=ensure_durable)
            actual = (
                0
                if fence is None
                else len(_storage.canonical_json_bytes(fence.to_payload(), record_type="scope_fence"))
            )
            if budget is not None and res is not None:
                budget.commit(res, actual_operations=1, actual_bytes=actual)
                committed = True
        except BaseException:
            if budget is not None and res is not None and not committed:
                budget.release(res)
            raise
        return fence, True, None

    def _compute_rebuild_clear_plan(
        self,
        fence: project.ScopeFenceSnapshot | None,
        *,
        graph_rev: int,
        budget: kernel.WorkBudget | None = None,
        graph_snapshot: project.DependencyGraphSnapshot | None = None,
        allow_unborn_clear: bool = False,
        only_tx: kernel.TxId | None = None,
        precomputed_cleanup_clear_ids: frozenset[kernel.TxId] | None = None,
        precomputed_fence_rev: int | None = None,
    ) -> tuple[tuple[kernel.TxId, ...] | None, int, kernel.ExhaustionReason | None]:
        if fence is None:
            return (), 1, None
        if fence.pending_empty:
            return (), fence.rev.value + 1, None
        pending = self._scope_fences().iter_pending_intents(fence, ensure_durable=True)
        unborn_cleared: set[kernel.TxId] = set()
        if allow_unborn_clear and graph_snapshot is not None:
            won_tx_ids = {ref.tx_id for ref in graph_snapshot.unmaterialized_tx_refs}
            if graph_snapshot.latest_tx_ref is not None:
                won_tx_ids.add(graph_snapshot.latest_tx_ref.tx_id)
            for intent in pending:
                if (
                    intent.entity_kind == "dependency"
                    and (
                        intent.min_source_rev > graph_snapshot.graph_rev
                        or (
                            intent.expected_graph_rev is not None
                            and intent.expected_graph_rev > graph_snapshot.graph_rev
                        )
                    )
                    and intent.tx_id not in won_tx_ids
                ):
                    unborn_cleared.add(intent.tx_id)
        unborn_frozen = frozenset(unborn_cleared)
        use_precomputed = precomputed_cleanup_clear_ids is not None and precomputed_fence_rev == fence.rev.value
        clear_ids: list[kernel.TxId] = []
        for intent in pending:
            if only_tx is not None and intent.tx_id != only_tx:
                continue
            if (
                use_precomputed
                and precomputed_cleanup_clear_ids is not None
                and intent.entity_kind == "task"
                and intent.op_kind == "task_cleanup"
            ):
                if intent.tx_id in precomputed_cleanup_clear_ids:
                    clear_ids.append(intent.tx_id)
                continue
            ok, err = _intent_clearable(
                self._reader,
                intent,
                graph_rev,
                budget=budget,
                unborn_cleared_tx_ids=unborn_frozen,
            )
            if ok is None:
                return None, fence.covered_rev, err
            if ok:
                clear_ids.append(intent.tx_id)
        covered_rev = (fence.rev.value + 1) if len(clear_ids) == len(pending) else fence.covered_rev
        return tuple(clear_ids), covered_rev, None

    def _write_spill_run(
        self,
        cow: _cov.CowPageStore,
        cur: DependencyRebuildCursor,
        run_idx: int,
        pairs: Sequence[tuple[str, str]],
        *,
        budget: kernel.WorkBudget | None,
    ) -> int:
        pages = _pack_spill_pages(pairs)
        meta_bytes = _storage.canonical_json_bytes({"pages": len(pages)}, record_type="spill_meta")
        if budget is not None:
            est_bytes = sum(
                _page_bytes(rows, [rows[0]["p"], rows[0]["d"]], [rows[-1]["p"], rows[-1]["d"]]) for rows in pages
            ) + len(meta_bytes)
            if not budget.can_admit(max_operations=len(pages) + 1, max_bytes=est_bytes):
                raise _cov.ProjectionUnavailableError(
                    _cov.ProjectionReasonCode.BUDGET_EXHAUSTED.value,
                    "Budget exhausted before writing dependency spill run.",
                    reason=_cov.ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref(),
                )
        for p_idx, page_rows in enumerate(pages):
            cow.write_page(
                incarnation=cur.candidate.incarnation,
                page_rev=cur.candidate.target_rev,
                page_index=p_idx,
                entries=page_rows,
                min_key=(page_rows[0]["p"], page_rows[0]["d"]),
                max_key=(page_rows[-1]["p"], page_rows[-1]["d"]),
                rel_path=_spill_page_rel(cur.candidate.candidate_gen, run_idx, p_idx),
                max_bytes=_cov.COW_PAGE_MAX_BYTES,
                budget=budget,
            )
        cow._write(_spill_meta_rel(cur.candidate.candidate_gen, run_idx), meta_bytes, budget=budget)
        return len(pages)

    def _read_spill_meta(
        self,
        cow: _cov.CowPageStore,
        candidate_gen: str,
        run_idx: int,
        *,
        budget: kernel.WorkBudget | None,
    ) -> int:
        meta, _ = cow._read_json_measured(
            _spill_meta_rel(candidate_gen, run_idx),
            4096,
            "spill_meta",
            None,
            budget=budget,
        )
        return kernel.require_strict_int(meta["pages"], "pages", min_value=0)

    def _write_ovf_chunk(
        self,
        cow: _cov.CowPageStore,
        cur: DependencyRebuildCursor,
        pid: kernel.TaskId,
        dep_ids: Sequence[str],
        *,
        next_rel: str | None,
        next_dig: kernel.Digest | None,
        chunk_idx: int,
        budget: kernel.WorkBudget | None,
    ) -> tuple[str, kernel.Digest]:
        rel = _cand_ovf_rel(cur.candidate.candidate_gen, pid, cur.candidate.target_rev, chunk_idx)
        body = {
            "prereq_task_id": pid.value,
            "source_graph_rev": cur.graph_rev,
            "dependent_task_ids": sorted(set(dep_ids)),
            "next_overflow_rel": next_rel,
            "next_overflow_digest": None if next_dig is None else next_dig.value,
        }
        key = (pid.value, chunk_idx)
        ref = cow.write_page(
            incarnation=cur.candidate.incarnation,
            page_rev=cur.candidate.target_rev,
            page_index=chunk_idx,
            entries=(body,),
            min_key=key,
            max_key=key,
            rel_path=rel,
            max_bytes=_cov.COW_PAGE_MAX_BYTES,
            budget=budget,
        )
        # Refresh candidate dir mtime so active rebuilds lasting >60s keep overflow pages protected from GC.
        cand_dir = _cov.default_leaf_base_dir(
            self._layout, kernel.ScopeKey(f"dep:{cur.shard_hex}")
        ) / candidate_dir_rel(cur.candidate.candidate_gen)
        try:
            os.utime(cand_dir, None)
        except OSError:
            pass
        return ref.page_path, ref.content_digest

    def rebuild_shard_step(
        self,
        shard_hex: str,
        *,
        actor: kernel.VerifiedActor,
        budget: kernel.WorkBudget | None = None,
        cursor: DependencyRebuildCursor | None = None,
        only_tx: kernel.TxId | None = None,
        new_incarnation: kernel.Incarnation | str | None = None,
        checkpoint_refs: int | None = None,
        updated_at: datetime | str | None = None,
    ) -> DependencyRebuildStepResult:
        """Advance a resumable, budget-bounded CoW candidate rebuild for one dependency shard."""
        hx = _hex(shard_hex)
        scope = kernel.ScopeKey(f"dep:{hx}")
        publisher = self._get_publisher()
        cow = self._cow(scope)
        builder = CowCandidateBuilder(cow)

        def _exhausted(
            cur: DependencyRebuildCursor | None,
            reason: kernel.ExhaustionReason | None = None,
        ) -> DependencyRebuildStepResult:
            eff_reason = (
                reason if reason is not None else (None if budget is None else budget.snapshot().exhaustion_reason)
            )
            return DependencyRebuildStepResult(status="budget_exhausted", cursor=cur, exhausted_reason=eff_reason)

        def _abort(
            cur: DependencyRebuildCursor,
            status: Literal["stale", "conflict"],
            detail: str,
        ) -> DependencyRebuildStepResult:
            try:
                reclaimed = publisher.reclaim_candidate(scope, cur.candidate.candidate_gen, actor=actor)
            except kernel.ConflictError as exc:
                if exc.code != "candidate_in_use":
                    raise
                reclaimed = False
                detail = "candidate_in_use"
            return DependencyRebuildStepResult(status=status, cursor=None, reclaimed=reclaimed, detail=detail)

        if cursor is not None:
            _req("cursor", cursor, DependencyRebuildCursor)
            if cursor.shard_hex != hx:
                raise kernel.ValidationError(
                    "rebuild_cursor_shard_mismatch", f"Cursor shard {cursor.shard_hex!r} != {hx!r}."
                )
            cur = cursor
            live_graph, err = self._read_graph_budgeted(budget=budget, ensure_durable=True)
            if live_graph is None:
                return _exhausted(cur, err)
            if live_graph.graph_rev != cur.graph_rev or live_graph.cell_incarnation != cur.graph_incarnation:
                return _abort(
                    cur,
                    "stale",
                    f"Dependency graph moved from ({cur.graph_rev}, {cur.graph_incarnation}) "
                    f"to ({live_graph.graph_rev}, {live_graph.cell_incarnation}).",
                )
        else:
            live_graph, err = self._read_graph_budgeted(budget=budget, ensure_durable=True)
            if live_graph is None:
                return _exhausted(None, err)
            ev, ev_err = self._capture_scope_evidence_budgeted(scope, budget=budget, ensure_durable=True)
            if ev is None:
                return _exhausted(None, ev_err)
            fence, ok_fence, f_err = self._read_scope_fence_budgeted(scope, budget=budget, ensure_durable=True)
            if not ok_fence:
                return _exhausted(None, f_err)
            m_rev = _manifest_target_rev(fence, live_graph.graph_rev)
            inc = (
                kernel.Incarnation(
                    f"dep-{hx}-{_storage.canonical_json_digest({'scope': scope.value, 'graph_rev': live_graph.graph_rev, 'ev': ev.digest().value, 'rev': m_rev})[:24]}"
                )
                if new_incarnation is None
                else (
                    new_incarnation
                    if type(new_incarnation) is kernel.Incarnation
                    else kernel.Incarnation(new_incarnation)
                )
            )
            cand = builder.begin(
                incarnation=inc,
                target_rev=m_rev,
                source_evidence_digest=ev.digest(),
                source_scope_rev=ev.rev,
            )
            initial_phase: DependencyRebuildPhase = "scan_forward" if live_graph.edge_shards else "finalize"
            cur = DependencyRebuildCursor(
                shard_hex=hx,
                phase=initial_phase,
                graph_rev=live_graph.graph_rev,
                graph_incarnation=live_graph.cell_incarnation,
                scope_evidence=ev,
                candidate=cand,
            )

        if cur.phase == "scan_forward":
            step = read_dependency_edge_page_step(
                self._reader,
                live_graph,
                cursor=cur.edge_cursor,
                ensure_durable=True,
                budget=budget,
            )
            if step.stale:
                return _abort(cur, "stale", "Dependency graph changed during forward edge scan.")
            if step.exhausted_reason is not None:
                return _exhausted(cur, step.exhausted_reason)

            shard_name = step.shard or ""
            items = () if step.page is None else step.page.items
            chunk_tid, chunk_exp, chunk_next = cur.chunk_tid, cur.chunk_expected_count, cur.chunk_next_idx
            if cur.scan_item_idx == 0 and step.page is not None:
                chunk_tid, chunk_exp, chunk_next = _validate_page_chunks_streaming(
                    items,
                    chunk_tid=chunk_tid,
                    chunk_expected_count=chunk_exp,
                    chunk_next_idx=chunk_next,
                    shard_label=f"shard:{shard_name}",
                )

            pairs: set[tuple[str, str]] = set()
            tomb_cache: dict[str, bool] = {}
            idx = cur.scan_item_idx
            exhausted_mid_page = False
            while idx < len(items):
                entry = items[idx]
                matched = [p.value for p in entry.depends_on if dependency_shard_hex(p) == hx]
                if matched:
                    if pairs and (
                        len(pairs) >= _SPILL_PAGE_MAX_ITEMS
                        or (
                            budget is not None
                            and (
                                (
                                    budget.policy.operations_limit
                                    - budget.snapshot().operations_consumed
                                    - budget.snapshot().operations_reserved
                                )
                                <= 4
                                or (
                                    budget.policy.bytes_limit
                                    - budget.snapshot().bytes_consumed
                                    - budget.snapshot().bytes_reserved
                                )
                                <= _cov.COW_PAGE_MAX_BYTES + _TOMBSTONE_READ_BYTES + 1024
                            )
                        )
                    ):
                        exhausted_mid_page = True
                        break
                    dep_str = entry.task_id.value
                    if dep_str not in tomb_cache:
                        if not pairs and budget is not None:
                            if not budget.can_admit(max_operations=3, max_bytes=_TOMBSTONE_READ_BYTES + 1024):
                                exhausted_mid_page = True
                                break
                        t_res: kernel.BudgetReservation | None = None
                        if budget is not None:
                            t_res = budget.reserve(max_operations=1, max_bytes=_TOMBSTONE_READ_BYTES)
                            if t_res is None:
                                exhausted_mid_page = True
                                break
                        t_committed = False
                        try:
                            tomb = self._reader.read_task_tombstone(entry.task_id, ensure_durable=True)
                            actual_b = (
                                0
                                if tomb is None
                                else len(_storage.canonical_json_bytes(tomb.to_dict(), record_type="tombstone"))
                            )
                            if budget is not None and t_res is not None:
                                budget.commit(t_res, actual_operations=1, actual_bytes=actual_b)
                                t_committed = True
                        except BaseException:
                            if budget is not None and t_res is not None and not t_committed:
                                budget.release(t_res)
                            raise
                        tomb_cache[dep_str] = tomb is not None
                    if not tomb_cache[dep_str]:
                        for prereq_str in matched:
                            pairs.add((prereq_str, dep_str))
                idx += 1

            next_tail = cur.merge_tail
            if pairs:
                try:
                    self._write_spill_run(cow, cur, next_tail, sorted(pairs), budget=budget)
                except _cov.ProjectionUnavailableError as exc:
                    if _is_budget_err(exc):
                        return _exhausted(cur)
                    raise
                next_tail += 1

            if exhausted_mid_page:
                if idx == cur.scan_item_idx:
                    return _exhausted(cur)
                return DependencyRebuildStepResult(
                    status="in_progress",
                    cursor=replace(
                        cur,
                        scan_item_idx=idx,
                        chunk_tid=chunk_tid,
                        chunk_expected_count=chunk_exp,
                        chunk_next_idx=chunk_next,
                        merge_tail=next_tail,
                    ),
                )

            shard_finished = step.done or (step.next_cursor is not None and step.next_cursor.shard != shard_name)
            if shard_finished:
                if chunk_tid is not None and chunk_next != -1:
                    raise _corrupt(
                        "corrupt_dependency_edge_page",
                        f"Incomplete chunks for task {chunk_tid!r} at end of shard {shard_name!r}.",
                    )
                chunk_tid, chunk_exp, chunk_next = None, 0, 0

            if step.done:
                next_phase: DependencyRebuildPhase = (
                    "finalize" if next_tail == 0 else ("merge" if next_tail - cur.merge_head > 1 else "emit_pages")
                )
            else:
                next_phase = "scan_forward"
            next_cur = replace(
                cur,
                phase=next_phase,
                edge_cursor=step.next_cursor,
                scan_item_idx=0,
                chunk_tid=chunk_tid,
                chunk_expected_count=chunk_exp,
                chunk_next_idx=chunk_next,
                merge_tail=next_tail,
            )
            return DependencyRebuildStepResult(status="in_progress", cursor=next_cur)

        if cur.phase == "merge":
            if cur.merge_tail - cur.merge_head <= 1:
                next_phase = "finalize" if cur.merge_tail == cur.merge_head else "emit_pages"
                return DependencyRebuildStepResult(status="in_progress", cursor=replace(cur, phase=next_phase))
            cand_gen = cur.candidate.candidate_gen
            if cur.merge_meta_pending:
                meta_bytes = _storage.canonical_json_bytes({"pages": cur.out_page_idx}, record_type="spill_meta")
                try:
                    cow._write(_spill_meta_rel(cand_gen, cur.merge_tail), meta_bytes, budget=budget)
                except _cov.ProjectionUnavailableError as exc:
                    if _is_budget_err(exc):
                        return _exhausted(cur)
                    raise
                next_head = cur.merge_head + 2
                next_tail = cur.merge_tail + 1
                next_phase = "merge" if next_tail - next_head > 1 else "emit_pages"
                return DependencyRebuildStepResult(
                    status="in_progress",
                    cursor=replace(
                        cur,
                        phase=next_phase,
                        merge_head=next_head,
                        merge_tail=next_tail,
                        left_page_idx=0,
                        left_item_idx=0,
                        right_page_idx=0,
                        right_item_idx=0,
                        out_page_idx=0,
                        last_emitted_pair=None,
                        merge_meta_pending=False,
                    ),
                )
            try:
                left_pages = self._read_spill_meta(cow, cand_gen, cur.merge_head, budget=budget)
                right_pages = self._read_spill_meta(cow, cand_gen, cur.merge_head + 1, budget=budget)
                left_entries: Sequence[Mapping[str, Any]] = ()
                right_entries: Sequence[Mapping[str, Any]] = ()
                if cur.left_page_idx < left_pages:
                    left_rel = _spill_page_rel(cand_gen, cur.merge_head, cur.left_page_idx)
                    left_env, _ = cow.read_page_measured(
                        left_rel,
                        max_bytes=_bounded_file_bytes(cow._base_dir / left_rel),
                        budget=budget,
                    )
                    left_entries = left_env.entries
                if cur.right_page_idx < right_pages:
                    right_rel = _spill_page_rel(cand_gen, cur.merge_head + 1, cur.right_page_idx)
                    right_env, _ = cow.read_page_measured(
                        right_rel,
                        max_bytes=_bounded_file_bytes(cow._base_dir / right_rel),
                        budget=budget,
                    )
                    right_entries = right_env.entries

                lp, li = cur.left_page_idx, cur.left_item_idx
                rp, ri = cur.right_page_idx, cur.right_item_idx
                last_pair = cur.last_emitted_pair
                page_cap = _SPILL_PAGE_MAX_BYTES
                if budget is not None:
                    page_cap = min(_SPILL_PAGE_MAX_BYTES, max(0, effective_remaining_bytes(budget) - 2048))
                out_rows: list[dict[str, str]] = []
                while True:
                    has_l = lp < left_pages and li < len(left_entries)
                    has_r = rp < right_pages and ri < len(right_entries)
                    if not has_l and not has_r:
                        break
                    prev_li, prev_ri = li, ri
                    if has_l and has_r:
                        kl = (str(left_entries[li]["p"]), str(left_entries[li]["d"]))
                        kr = (str(right_entries[ri]["p"]), str(right_entries[ri]["d"]))
                        if kl <= kr:
                            chosen = kl
                            li += 1
                            if kl == kr:
                                ri += 1
                        else:
                            chosen = kr
                            ri += 1
                    elif has_l:
                        chosen = (str(left_entries[li]["p"]), str(left_entries[li]["d"]))
                        li += 1
                    else:
                        chosen = (str(right_entries[ri]["p"]), str(right_entries[ri]["d"]))
                        ri += 1
                    if chosen != last_pair:
                        row = {"p": chosen[0], "d": chosen[1]}
                        cand_rows = [*out_rows, row]
                        if out_rows and (
                            len(cand_rows) > _SPILL_PAGE_MAX_ITEMS
                            or _page_bytes(
                                cand_rows,
                                [cand_rows[0]["p"], cand_rows[0]["d"]],
                                [cand_rows[-1]["p"], cand_rows[-1]["d"]],
                            )
                            > page_cap
                        ):
                            li, ri = prev_li, prev_ri
                            break
                        out_rows = cand_rows
                        last_pair = chosen
                    if li >= len(left_entries) and lp < left_pages:
                        lp += 1
                        li = 0
                        if lp < left_pages:
                            break
                    if ri >= len(right_entries) and rp < right_pages:
                        rp += 1
                        ri = 0
                        if rp < right_pages:
                            break

                # Normalize end-of-page indices cleanly.
                if lp < left_pages and li >= len(left_entries):
                    lp += 1
                    li = 0
                if rp < right_pages and ri >= len(right_entries):
                    rp += 1
                    ri = 0

                out_page_idx = cur.out_page_idx
                if out_rows:
                    cow.write_page(
                        incarnation=cur.candidate.incarnation,
                        page_rev=cur.candidate.target_rev,
                        page_index=out_page_idx,
                        entries=out_rows,
                        min_key=(out_rows[0]["p"], out_rows[0]["d"]),
                        max_key=(out_rows[-1]["p"], out_rows[-1]["d"]),
                        rel_path=_spill_page_rel(cand_gen, cur.merge_tail, out_page_idx),
                        max_bytes=_cov.COW_PAGE_MAX_BYTES,
                        budget=budget,
                    )
                    out_page_idx += 1

                both_done = lp >= left_pages and rp >= right_pages
                if both_done:
                    meta_bytes = _storage.canonical_json_bytes({"pages": out_page_idx}, record_type="spill_meta")
                    try:
                        cow._write(_spill_meta_rel(cand_gen, cur.merge_tail), meta_bytes, budget=budget)
                    except _cov.ProjectionUnavailableError as exc:
                        if _is_budget_err(exc):
                            return DependencyRebuildStepResult(
                                status="in_progress",
                                cursor=replace(
                                    cur,
                                    left_page_idx=lp,
                                    left_item_idx=li,
                                    right_page_idx=rp,
                                    right_item_idx=ri,
                                    out_page_idx=out_page_idx,
                                    last_emitted_pair=last_pair,
                                    merge_meta_pending=True,
                                ),
                            )
                        raise
            except _cov.ProjectionUnavailableError as exc:
                if _is_budget_err(exc):
                    return _exhausted(cur)
                raise

            if both_done:
                next_head = cur.merge_head + 2
                next_tail = cur.merge_tail + 1
                next_phase = "merge" if next_tail - next_head > 1 else "emit_pages"
                return DependencyRebuildStepResult(
                    status="in_progress",
                    cursor=replace(
                        cur,
                        phase=next_phase,
                        merge_head=next_head,
                        merge_tail=next_tail,
                        left_page_idx=0,
                        left_item_idx=0,
                        right_page_idx=0,
                        right_item_idx=0,
                        out_page_idx=0,
                        last_emitted_pair=None,
                    ),
                )
            return DependencyRebuildStepResult(
                status="in_progress",
                cursor=replace(
                    cur,
                    left_page_idx=lp,
                    left_item_idx=li,
                    right_page_idx=rp,
                    right_item_idx=ri,
                    out_page_idx=out_page_idx,
                    last_emitted_pair=last_pair,
                ),
            )

        if cur.phase == "emit_pages":
            if cur.merge_head >= cur.merge_tail:
                return DependencyRebuildStepResult(status="in_progress", cursor=replace(cur, phase="finalize"))
            cand_gen = cur.candidate.candidate_gen
            try:
                total_pages = self._read_spill_meta(cow, cand_gen, cur.merge_head, budget=budget)
            except _cov.ProjectionUnavailableError as exc:
                if _is_budget_err(exc):
                    return _exhausted(cur)
                raise

            def _finalize_pending_ovf(
                ovf_pid_str: str,
                ovf_rel: str,
                ovf_dig: kernel.Digest,
                *,
                next_p: int,
                next_i: int,
            ) -> DependencyRebuildStepResult:
                pt_id = kernel.TaskId(ovf_pid_str)
                task_res: kernel.BudgetReservation | None = None
                if budget is not None:
                    task_res = budget.reserve(max_operations=1, max_bytes=_TASK_READ_BYTES)
                    if task_res is None:
                        return _exhausted(cur)
                task_committed = False
                try:
                    pt = self._reader.read_task(pt_id, ensure_durable=True)
                    actual_tb = (
                        0
                        if pt is None
                        else len(_storage.canonical_json_bytes(pt.to_payload(), record_type="task_record"))
                    )
                    if budget is not None and task_res is not None:
                        budget.commit(task_res, actual_operations=1, actual_bytes=actual_tb)
                        task_committed = True
                except BaseException:
                    if budget is not None and task_res is not None and not task_committed:
                        budget.release(task_res)
                    raise
                t_rev = 0 if (pt is None or pt.rev is None) else pt.rev.value
                rev_entry = DependencyReverseEntry(pt_id, cur.graph_rev, t_rev, 0, (), ovf_rel, ovf_dig).to_dict()
                appended = builder.append_page(
                    cur.candidate,
                    entries=[rev_entry],
                    min_key=(ovf_pid_str,),
                    max_key=(ovf_pid_str,),
                    scan_cursor=ovf_pid_str,
                    budget=budget,
                    max_bytes=DEPENDENCY_PAGE_MAX_BYTES,
                )
                if not appended.committed:
                    return _exhausted(cur, appended.exhausted_reason)
                done_emit = next_p >= total_pages
                return DependencyRebuildStepResult(
                    status="in_progress",
                    cursor=replace(
                        cur,
                        phase="finalize" if done_emit else "emit_pages",
                        candidate=appended.state,
                        emit_page_idx=next_p,
                        emit_item_idx=next_i,
                        after_prereq_id=ovf_pid_str,
                        ovf_prereq_id=None,
                        ovf_next_idx=0,
                        ovf_tail_rel=None,
                        ovf_tail_digest=None,
                        entry_count=cur.entry_count + 1,
                    ),
                )

            if cur.emit_page_idx >= total_pages:
                if cur.ovf_prereq_id is not None and cur.ovf_tail_rel is not None and cur.ovf_tail_digest is not None:
                    return _finalize_pending_ovf(
                        cur.ovf_prereq_id,
                        cur.ovf_tail_rel,
                        cur.ovf_tail_digest,
                        next_p=cur.emit_page_idx,
                        next_i=0,
                    )
                return DependencyRebuildStepResult(status="in_progress", cursor=replace(cur, phase="finalize"))

            try:
                emit_rel = _spill_page_rel(cand_gen, cur.merge_head, cur.emit_page_idx)
                env, _ = cow.read_page_measured(
                    emit_rel,
                    max_bytes=_bounded_file_bytes(cow._base_dir / emit_rel),
                    budget=budget,
                )
            except _cov.ProjectionUnavailableError as exc:
                if _is_budget_err(exc):
                    return _exhausted(cur)
                raise

            entries = env.entries
            pos = cur.emit_item_idx
            if pos >= len(entries):
                next_p = cur.emit_page_idx + 1
                if next_p >= total_pages and cur.ovf_prereq_id is None:
                    return DependencyRebuildStepResult(status="in_progress", cursor=replace(cur, phase="finalize"))
                return DependencyRebuildStepResult(
                    status="in_progress",
                    cursor=replace(cur, emit_page_idx=next_p, emit_item_idx=0),
                )

            # Group consecutive deps for the FIRST prereq starting at pos.
            first_prereq = str(entries[pos]["p"])
            if (
                cur.ovf_prereq_id is not None
                and cur.ovf_prereq_id != first_prereq
                and cur.ovf_tail_rel is not None
                and cur.ovf_tail_digest is not None
            ):
                return _finalize_pending_ovf(
                    cur.ovf_prereq_id,
                    cur.ovf_tail_rel,
                    cur.ovf_tail_digest,
                    next_p=cur.emit_page_idx,
                    next_i=pos,
                )

            group_deps: list[str] = []
            while pos < len(entries) and str(entries[pos]["p"]) == first_prereq:
                group_deps.append(str(entries[pos]["d"]))
                pos += 1
            # Peek next spill page's first key when at page end so mixed-prereq boundaries never lose overflow.
            continues_next = False
            peeked_next_continues: bool | None = None
            if pos >= len(entries) and (cur.emit_page_idx + 1 < total_pages):
                try:
                    next_rel = _spill_page_rel(cand_gen, cur.merge_head, cur.emit_page_idx + 1)
                    next_env, _ = cow.read_page_measured(
                        next_rel,
                        max_bytes=_bounded_file_bytes(cow._base_dir / next_rel),
                        budget=budget,
                    )
                except _cov.ProjectionUnavailableError as exc:
                    if _is_budget_err(exc):
                        return _exhausted(cur)
                    raise
                continues_next = bool(next_env.entries and str(next_env.entries[0]["p"]) == first_prereq)
                peeked_next_continues = continues_next
            continuing_ovf = cur.ovf_prereq_id == first_prereq
            needs_ovf = continuing_ovf or continues_next or len(group_deps) > DEPENDENCY_OUT_DEGREE_OVERFLOW_LIMIT

            if needs_ovf:
                ovf_cap = _cov.COW_PAGE_MAX_BYTES
                if budget is not None:
                    ovf_cap = min(ovf_cap, max(0, effective_remaining_bytes(budget) - 2048))
                ovf_chunk_idx = cur.ovf_next_idx if continuing_ovf else 0
                base_body = {
                    "prereq_task_id": first_prereq,
                    "source_graph_rev": cur.graph_rev,
                    "dependent_task_ids": [],
                    "next_overflow_rel": cur.ovf_tail_rel if continuing_ovf else None,
                    "next_overflow_digest": (
                        None if (not continuing_ovf or cur.ovf_tail_digest is None) else cur.ovf_tail_digest.value
                    ),
                }
                ovf_bytes = _page_bytes([base_body], [first_prereq, ovf_chunk_idx], [first_prereq, ovf_chunk_idx])
                ovf_deps: list[str] = []
                for dep_id in group_deps:
                    d_bytes = len(dep_id) + 3
                    if ovf_deps and ovf_bytes + d_bytes > ovf_cap:
                        break
                    ovf_deps.append(dep_id)
                    ovf_bytes += d_bytes
                ovf_partial = len(ovf_deps) < len(group_deps)
                ovf_pos = cur.emit_item_idx + len(ovf_deps)
                try:
                    ovf_rel, ovf_dig = self._write_ovf_chunk(
                        cow,
                        cur,
                        kernel.TaskId(first_prereq),
                        ovf_deps,
                        next_rel=cur.ovf_tail_rel if continuing_ovf else None,
                        next_dig=cur.ovf_tail_digest if continuing_ovf else None,
                        chunk_idx=ovf_chunk_idx,
                        budget=budget,
                    )
                except _cov.ProjectionUnavailableError as exc:
                    if _is_budget_err(exc):
                        return _exhausted(cur)
                    raise
                next_p = cur.emit_page_idx + (1 if ovf_pos >= len(entries) else 0)
                next_i = 0 if ovf_pos >= len(entries) else ovf_pos
                deferred_cur = replace(
                    cur,
                    emit_page_idx=next_p,
                    emit_item_idx=next_i,
                    ovf_prereq_id=first_prereq,
                    ovf_next_idx=ovf_chunk_idx + 1,
                    ovf_tail_rel=ovf_rel,
                    ovf_tail_digest=ovf_dig,
                )
                if (
                    continues_next
                    or ovf_partial
                    or (budget is not None and effective_remaining_bytes(budget) < _TASK_READ_BYTES + 4096)
                ):
                    return DependencyRebuildStepResult(status="in_progress", cursor=deferred_cur)
                fin_res = _finalize_pending_ovf(first_prereq, ovf_rel, ovf_dig, next_p=next_p, next_i=next_i)
                if fin_res.status == "budget_exhausted":
                    return DependencyRebuildStepResult(status="in_progress", cursor=deferred_cur)
                return fin_res

            # Inline path: emit one prereq (or multiple inline prereqs fitting on this page).
            chunk: list[dict[str, Any]] = []
            last_prereq: str = first_prereq
            cur_pos = cur.emit_item_idx
            while cur_pos < len(entries):
                p_str = str(entries[cur_pos]["p"])
                p_deps: list[str] = []
                end_pos = cur_pos
                while end_pos < len(entries) and str(entries[end_pos]["p"]) == p_str:
                    p_deps.append(str(entries[end_pos]["d"]))
                    end_pos += 1
                if end_pos >= len(entries) and cur.emit_page_idx + 1 < total_pages:
                    if chunk:
                        break
                    if cur_pos == cur.emit_item_idx and peeked_next_continues is not None:
                        if peeked_next_continues:
                            break
                    else:
                        try:
                            next_rel = _spill_page_rel(cand_gen, cur.merge_head, cur.emit_page_idx + 1)
                            next_env, _ = cow.read_page_measured(
                                next_rel,
                                max_bytes=_bounded_file_bytes(cow._base_dir / next_rel),
                                budget=budget,
                            )
                        except _cov.ProjectionUnavailableError as exc:
                            if _is_budget_err(exc):
                                return _exhausted(cur)
                            raise
                        if next_env.entries and str(next_env.entries[0]["p"]) == p_str:
                            break
                if len(p_deps) > DEPENDENCY_OUT_DEGREE_OVERFLOW_LIMIT:
                    break
                if budget is not None and chunk:
                    if effective_remaining_ops(budget) <= 2:
                        break
                    cur_chunk_bytes = _page_bytes(chunk, [chunk[0]["prereq_task_id"]], [chunk[-1]["prereq_task_id"]])
                    if cur_chunk_bytes + _TASK_READ_BYTES + 2048 >= effective_remaining_bytes(budget):
                        break
                pt_id = kernel.TaskId(p_str)
                task_res = None
                if budget is not None:
                    task_res = budget.reserve(max_operations=1, max_bytes=_TASK_READ_BYTES)
                    if task_res is None:
                        if not chunk:
                            try:
                                ovf_rel, ovf_dig = self._write_ovf_chunk(
                                    cow,
                                    cur,
                                    pt_id,
                                    p_deps,
                                    next_rel=None,
                                    next_dig=None,
                                    chunk_idx=0,
                                    budget=budget,
                                )
                            except _cov.ProjectionUnavailableError as exc:
                                if _is_budget_err(exc):
                                    return _exhausted(cur)
                                raise
                            next_p = cur.emit_page_idx + (1 if end_pos >= len(entries) else 0)
                            next_i = 0 if end_pos >= len(entries) else end_pos
                            return DependencyRebuildStepResult(
                                status="in_progress",
                                cursor=replace(
                                    cur,
                                    emit_page_idx=next_p,
                                    emit_item_idx=next_i,
                                    ovf_prereq_id=p_str,
                                    ovf_next_idx=1,
                                    ovf_tail_rel=ovf_rel,
                                    ovf_tail_digest=ovf_dig,
                                ),
                            )
                        break
                task_committed = False
                try:
                    pt = self._reader.read_task(pt_id, ensure_durable=True)
                    actual_tb = (
                        0
                        if pt is None
                        else len(_storage.canonical_json_bytes(pt.to_payload(), record_type="task_record"))
                    )
                    if budget is not None and task_res is not None:
                        budget.commit(task_res, actual_operations=1, actual_bytes=actual_tb)
                        task_committed = True
                except BaseException:
                    if budget is not None and task_res is not None and not task_committed:
                        budget.release(task_res)
                    raise
                t_rev = 0 if (pt is None or pt.rev is None) else pt.rev.value
                entry_dict = DependencyReverseEntry(
                    pt_id, cur.graph_rev, t_rev, 0, tuple(sorted(kernel.TaskId(d) for d in p_deps))
                ).to_dict()
                cand_chunk = [*chunk, entry_dict]
                page_cap = DEPENDENCY_PAGE_MAX_BYTES
                if budget is not None:
                    page_cap = min(page_cap, max(0, effective_remaining_bytes(budget) - 2048))
                fits = (
                    len(cand_chunk) <= DEPENDENCY_PAGE_MAX_ENTRIES
                    and _page_bytes(cand_chunk, [cand_chunk[0]["prereq_task_id"]], [cand_chunk[-1]["prereq_task_id"]])
                    <= page_cap
                )
                if chunk and not fits:
                    break
                chunk = cand_chunk
                last_prereq = p_str
                cur_pos = end_pos

            assert chunk
            appended = builder.append_page(
                cur.candidate,
                entries=chunk,
                min_key=(chunk[0]["prereq_task_id"],),
                max_key=(chunk[-1]["prereq_task_id"],),
                scan_cursor=last_prereq,
                budget=budget,
                max_bytes=DEPENDENCY_PAGE_MAX_BYTES,
            )
            if not appended.committed:
                return _exhausted(cur, appended.exhausted_reason)
            next_p = cur.emit_page_idx + (1 if cur_pos >= len(entries) else 0)
            next_i = 0 if cur_pos >= len(entries) else cur_pos
            done_emit = next_p >= total_pages
            return DependencyRebuildStepResult(
                status="in_progress",
                cursor=replace(
                    cur,
                    phase="finalize" if done_emit else "emit_pages",
                    candidate=appended.state,
                    emit_page_idx=next_p,
                    emit_item_idx=next_i,
                    after_prereq_id=last_prereq,
                    entry_count=cur.entry_count + len(chunk),
                ),
            )

        if cur.phase == "finalize":
            if checkpoint_refs is not None:
                eff_ckpt = checkpoint_refs
            elif budget is not None:
                avail_ops = max(1, effective_remaining_ops(budget) - 5)
                eff_ckpt = min(COW_CANDIDATE_CHECKPOINT_REFS, avail_ops)
            else:
                eff_ckpt = COW_CANDIDATE_CHECKPOINT_REFS
            finalized = builder.finalize_manifest(
                cur.candidate,
                extra_fields={
                    "covered_graph_rev": cur.graph_rev,
                    "entry_count": cur.entry_count,
                    "deletion_floors": {},
                },
                budget=budget,
                checkpoint_refs=eff_ckpt,
            )
            if not finalized.committed:
                return _exhausted(replace(cur, candidate=finalized.state), finalized.exhausted_reason)
            return DependencyRebuildStepResult(
                status="in_progress",
                cursor=replace(cur, phase="publish", candidate=finalized.state),
            )

        def _touch_cand_dir() -> None:
            cand_dir = cow._base_dir / candidate_dir_rel(cur.candidate.candidate_gen)
            try:
                os.utime(cand_dir, None)
            except OSError:
                pass

        # Phase: publish — first verify candidate overflow chains resumably OUTSIDE lock,
        # then hold 10(SH)->30(EX) and delegate to publisher.publish_candidate_rebuild (81 EX -> 90 EX).
        verify_progressed = False
        if cur.candidate.manifest_path is not None and cur.verify_ovf_rel is not None:
            try:
                assert cur.verify_ovf_digest is not None
                ovf_match = _OVERFLOW_PATH_RE.fullmatch(cur.verify_ovf_rel)
                if ovf_match is None:
                    raise _corrupt(
                        "corrupt_dependency_overflow",
                        f"Invalid resume overflow path {cur.verify_ovf_rel!r}.",
                    )
                resume_pid = kernel.TaskId(ovf_match.group(1))
                next_rel, next_dig, total_hops = _verify_overflow_chain(
                    cow,
                    resume_pid,
                    cur.verify_ovf_rel,
                    kernel.Digest(cur.verify_ovf_digest),
                    budget=budget,
                    start_hops=cur.verify_ovf_hops,
                    resumable=True,
                )
                if next_rel is not None:
                    cur = replace(
                        cur,
                        verify_ovf_rel=next_rel,
                        verify_ovf_digest=None if next_dig is None else next_dig.value,
                        verify_ovf_hops=total_hops,
                    )
                    _touch_cand_dir()
                    return DependencyRebuildStepResult(status="in_progress", cursor=cur)
                cur = replace(
                    cur,
                    verify_ovf_entry_idx=cur.verify_ovf_entry_idx + 1,
                    verify_ovf_rel=None,
                    verify_ovf_digest=None,
                    verify_ovf_hops=0,
                )
                verify_progressed = True
                _touch_cand_dir()
            except _cov.ProjectionUnavailableError as exc:
                if _is_budget_err(exc):
                    return _exhausted(cur)
                raise

        if cur.candidate.manifest_path is not None and cur.verify_page_idx < cur.candidate.pages_written:
            try:
                v_idx = cur.verify_page_idx
                completed_entry_on_page = False
                cur_e_idx: int | None = None
                try:
                    while v_idx < cur.candidate.pages_written:
                        completed_entry_on_page = False
                        cur_e_idx = None
                        page_rel = candidate_page_rel(cur.candidate.candidate_gen, v_idx, cur.candidate.target_rev)
                        leaf_max = _bounded_file_bytes(cow._base_dir / page_rel, cap=DEPENDENCY_PAGE_MAX_BYTES)
                        env, _ = cow.read_page_measured(
                            page_rel,
                            max_bytes=leaf_max,
                            budget=budget,
                        )
                        if (
                            env.incarnation != cur.candidate.incarnation
                            or env.page_rev != cur.candidate.target_rev
                            or env.page_index != v_idx
                        ):
                            raise _corrupt(
                                "corrupt_cow_candidate_page",
                                f"Candidate page identity mismatch at {page_rel}.",
                            )
                        start_e = cur.verify_ovf_entry_idx if v_idx == cur.verify_page_idx else 0
                        for e_idx in range(start_e, len(env.entries)):
                            entry = DependencyReverseEntry.from_dict(env.entries[e_idx])
                            if entry.overflow_page_rel is not None:
                                assert entry.overflow_page_digest is not None
                                if budget is not None:
                                    ovf_bytes = _bounded_file_bytes(
                                        cow._base_dir / entry.overflow_page_rel, cap=_cov.COW_PAGE_MAX_BYTES
                                    )
                                    if (
                                        effective_remaining_ops(budget) < 2
                                        or effective_remaining_bytes(budget) < ovf_bytes + 2048
                                    ):
                                        _touch_cand_dir()
                                        return DependencyRebuildStepResult(
                                            status="in_progress",
                                            cursor=replace(
                                                cur,
                                                verify_page_idx=v_idx,
                                                verify_ovf_entry_idx=e_idx,
                                                verify_ovf_rel=entry.overflow_page_rel,
                                                verify_ovf_digest=entry.overflow_page_digest.value,
                                                verify_ovf_hops=0,
                                            ),
                                        )
                                next_rel, next_dig, total_hops = _verify_overflow_chain(
                                    cow,
                                    entry.prereq_task_id,
                                    entry.overflow_page_rel,
                                    entry.overflow_page_digest,
                                    budget=budget,
                                    start_hops=0,
                                    resumable=True,
                                )
                                if next_rel is not None:
                                    _touch_cand_dir()
                                    return DependencyRebuildStepResult(
                                        status="in_progress",
                                        cursor=replace(
                                            cur,
                                            verify_page_idx=v_idx,
                                            verify_ovf_entry_idx=e_idx,
                                            verify_ovf_rel=next_rel,
                                            verify_ovf_digest=None if next_dig is None else next_dig.value,
                                            verify_ovf_hops=total_hops,
                                        ),
                                    )
                                completed_entry_on_page = True
                                cur_e_idx = e_idx + 1
                        v_idx += 1
                        completed_entry_on_page = False
                        cur_e_idx = None
                except _cov.ProjectionUnavailableError as exc:
                    if _is_budget_err(exc):
                        if completed_entry_on_page and cur_e_idx is not None:
                            _touch_cand_dir()
                            return DependencyRebuildStepResult(
                                status="in_progress",
                                cursor=replace(
                                    cur,
                                    verify_page_idx=v_idx,
                                    verify_ovf_entry_idx=cur_e_idx,
                                    verify_ovf_rel=None,
                                    verify_ovf_digest=None,
                                    verify_ovf_hops=0,
                                ),
                            )
                        if v_idx > cur.verify_page_idx or verify_progressed:
                            _touch_cand_dir()
                            return DependencyRebuildStepResult(
                                status="in_progress",
                                cursor=replace(
                                    cur,
                                    verify_page_idx=v_idx,
                                    verify_ovf_entry_idx=0 if v_idx > cur.verify_page_idx else cur.verify_ovf_entry_idx,
                                    verify_ovf_rel=None,
                                    verify_ovf_digest=None,
                                    verify_ovf_hops=0,
                                ),
                            )
                        return _exhausted(cur)
                    raise
                cur = replace(
                    cur,
                    verify_page_idx=v_idx,
                    verify_ovf_entry_idx=0,
                    verify_ovf_rel=None,
                    verify_ovf_digest=None,
                    verify_ovf_hops=0,
                )
                verify_progressed = True
                _touch_cand_dir()
            except _cov.ProjectionUnavailableError as exc:
                if _is_budget_err(exc):
                    if verify_progressed:
                        return DependencyRebuildStepResult(status="in_progress", cursor=cur)
                    return _exhausted(cur)
                raise

        # Incremental pre-resolution of pending task_cleanup intents outside lock so large
        # cleanup queues converge under tight ops/bytes budgets (e.g. ops=16 or 123_264 B).
        precomputed_cleanup_clear_ids: frozenset[kernel.TxId] | None = None
        precomputed_fence_rev: int | None = None
        if cur.scope_evidence.pending_count > 4 or cur.clear_plan_idx > 0:
            try:
                pre_fence, ok_pre_fence, pf_err = self._read_scope_fence_budgeted(
                    scope, budget=budget, ensure_durable=True
                )
                if not ok_pre_fence:
                    return (
                        DependencyRebuildStepResult(status="in_progress", cursor=cur)
                        if verify_progressed
                        else _exhausted(cur, pf_err)
                    )
                if pre_fence is not None and not pre_fence.pending_empty:
                    pending_pre = self._scope_fences().iter_pending_intents(pre_fence, ensure_durable=True)
                    has_cleanup = any(it.entity_kind == "task" and it.op_kind == "task_cleanup" for it in pending_pre)
                    if only_tx is None and has_cleanup and (len(pending_pre) > 4 or cur.clear_plan_idx > 0):
                        plan_rel = _clear_plan_rel(cur.candidate.candidate_gen)
                        start_idx = 0
                        clear_bits = 0
                        if cur.clear_plan_idx > 0 and (cow._base_dir / plan_rel).exists():
                            plan_limit = _bounded_file_bytes(cow._base_dir / plan_rel, cap=_cov.COW_PAGE_MAX_BYTES)
                            saved_plan, _ = cow._read_json_measured(
                                plan_rel, plan_limit, "dep_clear_plan", None, budget=budget
                            )
                            try:
                                if (
                                    type(saved_plan.get("fence_rev")) is not int
                                    or type(saved_plan.get("clear_bits")) is not str
                                ):
                                    raise ValueError("Invalid clear_plan field types.")
                                saved_bits = int(saved_plan["clear_bits"], 16)
                                if saved_bits < 0:
                                    raise ValueError("Negative clear_bits.")
                                if saved_plan["fence_rev"] == pre_fence.rev.value:
                                    start_idx = kernel.require_strict_int(
                                        saved_plan["resolved_count"],
                                        "resolved_count",
                                        min_value=0,
                                        max_value=len(pending_pre),
                                    )
                                    clear_bits = saved_bits
                            except (
                                _storage.StrictJsonError,
                                kernel.ValidationError,
                                KeyError,
                                TypeError,
                                ValueError,
                            ) as exc:
                                raise _corrupt("corrupt_dep_clear_plan", str(exc), exc) from exc
                        est_plan_bytes = (len(pending_pre) + 3) // 4 + 128
                        next_idx = start_idx
                        while next_idx < len(pending_pre):
                            intent = pending_pre[next_idx]
                            if intent.entity_kind == "task" and intent.op_kind == "task_cleanup":
                                if budget is not None and (
                                    effective_remaining_ops(budget) < 3
                                    or effective_remaining_bytes(budget) < _TOMBSTONE_READ_BYTES + est_plan_bytes + 2048
                                ):
                                    break
                                ok_item, _ = _intent_clearable(self._reader, intent, cur.graph_rev, budget=budget)
                                if ok_item is None:
                                    break
                                if ok_item:
                                    clear_bits |= 1 << next_idx
                            next_idx += 1
                        if next_idx > start_idx:
                            plan_payload = {
                                "fence_rev": pre_fence.rev.value,
                                "resolved_count": next_idx,
                                "clear_bits": format(clear_bits, "x"),
                            }
                            _write_clear_plan(cow, plan_rel, plan_payload, budget=budget)
                            cur = replace(cur, clear_plan_idx=next_idx)
                            verify_progressed = True
                            _touch_cand_dir()
                        if next_idx < len(pending_pre):
                            if verify_progressed:
                                return DependencyRebuildStepResult(status="in_progress", cursor=cur)
                            return _exhausted(cur)
                        precomputed_cleanup_clear_ids = frozenset(
                            pending_pre[i].tx_id for i in range(len(pending_pre)) if (clear_bits >> i) & 1
                        )
                        precomputed_fence_rev = pre_fence.rev.value
                        if budget is not None and (
                            effective_remaining_ops(budget) < 4 or effective_remaining_bytes(budget) < 8192
                        ):
                            return (
                                DependencyRebuildStepResult(status="in_progress", cursor=cur)
                                if verify_progressed
                                else _exhausted(cur)
                            )
            except _cov.ProjectionUnavailableError as exc:
                if _is_budget_err(exc):
                    if verify_progressed:
                        return DependencyRebuildStepResult(status="in_progress", cursor=cur)
                    return _exhausted(cur)
                raise

        abort_detail: str | None = None
        pub_result: _cov.RebuildResult | None = None
        try:
            with hold_verified_graph_locked(
                self._locks,
                lambda *, ensure_durable: self._reader.read_dependency_graph(ensure_durable=ensure_durable),
                expected_rev=cur.graph_rev,
                expected_incarnation=cur.graph_incarnation,
                ensure_durable=True,
            ) as (graph_matches, moved_graph):
                if not graph_matches:
                    abort_detail = (
                        f"Dependency graph moved from ({cur.graph_rev}, {cur.graph_incarnation}) "
                        f"to ({moved_graph.graph_rev}, {moved_graph.cell_incarnation})."
                    )
                else:
                    live_fence, ok_fence, f_err = self._read_scope_fence_budgeted(
                        scope, budget=budget, ensure_durable=True
                    )
                    if not ok_fence:
                        return (
                            DependencyRebuildStepResult(status="in_progress", cursor=cur)
                            if verify_progressed
                            else _exhausted(cur, f_err)
                        )
                    clear_ids, covered_rev, c_err = self._compute_rebuild_clear_plan(
                        live_fence,
                        graph_rev=cur.graph_rev,
                        budget=budget,
                        graph_snapshot=moved_graph,
                        allow_unborn_clear=True,
                        only_tx=only_tx,
                        precomputed_cleanup_clear_ids=precomputed_cleanup_clear_ids,
                        precomputed_fence_rev=precomputed_fence_rev,
                    )
                    if clear_ids is None:
                        return (
                            DependencyRebuildStepResult(status="in_progress", cursor=cur)
                            if verify_progressed
                            else _exhausted(cur, c_err)
                        )
                    pub_result = publisher.publish_candidate_rebuild(
                        scope,
                        cur.candidate,
                        expected_evidence=cur.scope_evidence,
                        covered_rev=covered_rev,
                        clear_tx_ids=clear_ids,
                        domain_meta={"covered_graph_rev": cur.graph_rev},
                        actor=actor,
                        budget=budget,
                        updated_at=updated_at,
                    )
        except _cov.ProjectionUnavailableError as exc:
            if _is_budget_err(exc):
                if verify_progressed:
                    return DependencyRebuildStepResult(status="in_progress", cursor=cur)
                return _exhausted(cur)
            raise
        except kernel.ConflictError as exc:
            return _abort(cur, "conflict", str(exc))

        if abort_detail is not None:
            return _abort(cur, "stale", abort_detail)
        assert pub_result is not None
        return DependencyRebuildStepResult(status="published", cursor=None, result=pub_result)

    def rebuild_shard(
        self,
        shard_hex: str,
        *,
        actor: kernel.VerifiedActor,
        graph_snapshot: project.DependencyGraphSnapshot | None = None,
        new_incarnation: kernel.Incarnation | str | None = None,
        updated_at: datetime | str | None = None,
    ) -> _cov.RebuildResult:
        """Deterministically rebuild one shard from authoritative graph edges and live tasks."""
        hx, publisher, scope = _hex(shard_hex), self._get_publisher(), kernel.ScopeKey(f"dep:{_hex(shard_hex)}")
        fence = self._reader.read_scope_fence(scope, ensure_durable=True)
        graph = (
            graph_snapshot if graph_snapshot is not None else self._reader.read_dependency_graph(ensure_durable=True)
        )
        forward: dict[str, tuple[kernel.TaskId, ...]] = {}
        for _, shard_ref in sorted(graph.edge_shards.items()):
            forward.update(self._read_edge_shard(shard_ref, ensure_durable=True))
        reverse_map: dict[kernel.TaskId, set[kernel.TaskId]] = {}
        for dep_str, prereq_ids in sorted(forward.items()):
            matched = [p for p in prereq_ids if dependency_shard_hex(p) == hx]
            if matched and self._reader.read_task_tombstone(kernel.TaskId(dep_str), ensure_durable=True) is None:
                for pt in matched:
                    reverse_map.setdefault(pt, set()).add(kernel.TaskId(dep_str))
        rebuilt: dict[str, dict[str, Any]] = {}
        for pt_id, deps in sorted(reverse_map.items()):
            pt = self._reader.read_task(pt_id, ensure_durable=True)
            t_rev = 0 if (pt is None or pt.rev is None) else pt.rev.value
            rebuilt[pt_id.value] = DependencyReverseEntry(
                pt_id, graph.graph_rev, t_rev, 0, tuple(sorted(deps))
            ).to_dict()
        inc = (
            kernel.Incarnation(
                f"dep-{hx}-{_storage.canonical_json_digest({'scope': scope.value, 'graph_rev': graph.graph_rev, 'entries': rebuilt})[:24]}"
            )
            if new_incarnation is None
            else (
                new_incarnation if type(new_incarnation) is kernel.Incarnation else kernel.Incarnation(new_incarnation)
            )
        )

        def _commit_rebuild(
            *,
            exp_rev: kernel.ExpectedRevision,
            covered_rev: int,
            clear_ids: tuple[kernel.TxId, ...],
            m_rev: int,
            eff_graph_rev: int,
        ) -> _cov.RebuildResult:
            return publisher.commit_rebuild(
                scope,
                inc,
                expected_rev=exp_rev,
                covered_rev=covered_rev,
                clear_tx_ids=clear_ids,
                domain_meta={"covered_graph_rev": eff_graph_rev},
                actor=actor,
                updated_at=updated_at,
                rebuild_writer=lambda cow, t_inc: _write_shard(
                    cow,
                    incarnation=t_inc.value,
                    page_rev=m_rev,
                    graph_rev=eff_graph_rev,
                    entries=rebuilt,
                    floors={},
                ),
            )

        if fence is None:
            return _commit_rebuild(
                exp_rev=kernel.ExpectedRevision(kernel.Revision(0)),
                covered_rev=1,
                clear_ids=(),
                m_rev=_manifest_target_rev(None, graph.graph_rev),
                eff_graph_rev=graph.graph_rev,
            )
        has_unborn_dep = not fence.pending_empty and any(
            it.entity_kind == "dependency"
            and (
                it.min_source_rev > graph.graph_rev
                or (it.expected_graph_rev is not None and it.expected_graph_rev > graph.graph_rev)
            )
            for it in self._scope_fences().iter_pending_intents(fence, ensure_durable=True)
        )
        exp_rev = kernel.ExpectedRevision(fence.rev)
        m_rev = _manifest_target_rev(fence, graph.graph_rev)
        if has_unborn_dep:
            with hold_verified_graph_locked(
                self._locks,
                lambda *, ensure_durable: self._reader.read_dependency_graph(ensure_durable=ensure_durable),
                expected_rev=graph.graph_rev,
                expected_incarnation=graph.cell_incarnation,
                ensure_durable=True,
            ) as (graph_matches, locked_graph):
                eff_graph = locked_graph if graph_matches else graph
                clear_ids_opt, covered_rev, _ = self._compute_rebuild_clear_plan(
                    fence,
                    graph_rev=eff_graph.graph_rev,
                    graph_snapshot=locked_graph if graph_matches else None,
                    allow_unborn_clear=graph_matches,
                )
                assert clear_ids_opt is not None
                return _commit_rebuild(
                    exp_rev=exp_rev,
                    covered_rev=covered_rev,
                    clear_ids=clear_ids_opt,
                    m_rev=m_rev,
                    eff_graph_rev=eff_graph.graph_rev,
                )
        clear_ids_opt, covered_rev, _ = self._compute_rebuild_clear_plan(fence, graph_rev=graph.graph_rev)
        assert clear_ids_opt is not None
        return _commit_rebuild(
            exp_rev=exp_rev,
            covered_rev=covered_rev,
            clear_ids=clear_ids_opt,
            m_rev=m_rev,
            eff_graph_rev=graph.graph_rev,
        )

    def check_health_readonly(self, shard_hex: str | None = None) -> tuple[DependencyShardHealth, ...]:
        """Zero-write health check for one or all dependency shards (``read_only_guard()`` safe)."""
        targets = (_hex(shard_hex),) if shard_hex is not None else tuple(sorted(_VALID_SHARDS))
        verifier, out = self._get_verifier(), []
        for hx in targets:
            scope = kernel.ScopeKey(f"dep:{hx}")
            probe = self._probe(scope, ensure_durable=False, raise_on_error=False)
            if probe.vector is None:
                out.append(DependencyShardHealth(scope, False, None, 0, probe.envelope))
                continue
            chk = verifier.finalize_proof(probe.vector)
            ok = chk.verdict is kernel.ProofVerdict.VERIFIED
            if ok and probe.is_current and probe.manifest is not None:
                try:
                    _verify_manifest_overflow_chains(self._cow(scope), probe.manifest)
                except _PASSTHROUGH:
                    raise
                except _READ_ERRORS as exc:
                    out.append(
                        DependencyShardHealth(
                            scope, False, probe.covered_graph_rev, probe.entry_count, _err_env(exc, scope)
                        )
                    )
                    continue
            env = _stale_env(scope) if (ok and not probe.is_current) else chk.envelope
            healthy = ok and probe.is_current
            out.append(DependencyShardHealth(scope, healthy, probe.covered_graph_rev, probe.entry_count, env))
        return tuple(out)


__all__ = (
    "DEPENDENCY_OUT_DEGREE_OVERFLOW_LIMIT",
    "DEPENDENCY_PAGE_MAX_BYTES",
    "DEPENDENCY_PAGE_MAX_ENTRIES",
    "DependencyIndex",
    "DependencyRebuildCursor",
    "DependencyRebuildPhase",
    "DependencyRebuildStatus",
    "DependencyRebuildStepResult",
    "DependencyReverseEntry",
    "DependencyShardHealth",
    "WakeupTargets",
    "dependency_shard_hex",
    "dependency_shard_scope_key",
)
