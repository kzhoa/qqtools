"""Per-owner ready-bucket index backed by immutable CoW pages."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal

from ... import kernel, project
from ... import storage as _storage
from ...project.scope_fence import ScopeEvidence
from .. import coverage as cov
from ..coverage import cow_pages as _cow_pages
from . import layout as _layout

_PASSTHROUGH = (_storage.IoBoundaryViolationError, _storage.ReadOnlyViolationError)
_READ_ERRORS = (cov.ProjectionUnavailableError, kernel.FailClosedError, _storage.StorageError, OSError)
_CORRUPT = (cov.ProjectionUnavailableError, _storage.StrictJsonError, _storage.RecordSizeError)
_UPSERT_KEYS: Final[frozenset[str]] = frozenset(
    (
        "queue_rank",
        "task_id",
        "ready_generation",
        "source_task_rev",
        "tombstone_bit",
        "eligibility_key",
        "lane",
        "width",
    )
)
_DESC_KEYS: Final[frozenset[str]] = frozenset(
    (
        "bucket_name",
        "address",
        "revision",
        "entry_count",
        "dead_prefix_count",
        "page_offset",
        "page_count",
    )
)
MIN_REBUILD_STEP_OPS: Final[int] = 16
_CAT_SPILL_BYTES: Final[int] = 24_000
_REBUILD_PHASES: Final[frozenset[str]] = frozenset(
    ("init_pending", "scan", "scan_tombstones", "merge", "emit", "finalize", "publish")
)
_REBUILD_CURSOR_OPT_KEYS: Final[frozenset[str]] = frozenset(
    (
        "pending_init_written",
        "tombstone_scan_idx",
        "pending_clear_idx",
        "clear_ids_ready",
    )
)
_REBUILD_CURSOR_REQUIRED_KEYS: Final[frozenset[str]] = frozenset(
    (
        "phase",
        "owner_key",
        "scope_evidence",
        "candidate",
        "dir_stamp",
        "dir_resume_cookie",
        "scan_done",
        "run_head",
        "run_tail",
        "merge_left_page",
        "merge_left_idx",
        "merge_right_page",
        "merge_right_idx",
        "merge_out_page",
        "emit_run_page",
        "emit_run_idx",
        "emit_run_total_pages",
        "emit_bucket_count",
        "emit_slice_pending",
        "emit_pending_meta",
        "emit_done",
        "finalize_slice_idx",
        "pending_count",
        "pending_expect_pages",
        "pending_obs_pages",
        "pending_resolve_idx",
        "group_epoch_digest",
        "group_rev",
        "worker_set_epoch",
        "catalog_rev",
    )
)
_REBUILD_CURSOR_KEYS: Final[frozenset[str]] = _REBUILD_CURSOR_REQUIRED_KEYS | _REBUILD_CURSOR_OPT_KEYS
_REBUILD_TASK_EST_BYTES: Final[int] = project.TASK_MAX_BYTES
_REBUILD_DIR_SCAN_RESERVE_BYTES: Final[int] = 65_536
_REBUILD_PLAN_MAX_BYTES: Final[int] = cov.COW_MANIFEST_MAX_BYTES
_REBUILD_SPILL_MAX_BYTES: Final[int] = 28 * 1024
_REBUILD_SPILL_HEADER_RESERVE: Final[int] = 512

RebuildPhase = Literal["init_pending", "scan", "scan_tombstones", "merge", "emit", "finalize", "publish"]
RebuildStepStatus = Literal["complete", "incomplete", "conflict"]


def _subset_err(owner: str) -> cov.ProjectionUnavailableError:
    return _err("ready_subset_limit_exceeded", f"{owner!r} exceeds MAX_SUBSETS_PER_OWNER (64).", unavail=True)


def _err(
    code: str, msg: str, *, unavail: bool = False, cause: BaseException | None = None
) -> cov.ProjectionUnavailableError:
    rc = cov.ProjectionReasonCode.INDEX_UNAVAILABLE if unavail else cov.ProjectionReasonCode.DIGEST_MISMATCH
    exc = cov.ProjectionUnavailableError(code, msg, reason=rc.to_ref())
    exc.__cause__ = cause
    return exc


def _read_page(
    cow: cov.CowPageStore, ref: cov.CowPageRef, limit: int = _layout.READY_PAGE_MAX_BYTES
) -> cov.CowPageEnvelope:
    return cow.read_page(ref.page_path, expected_digest=ref.content_digest, max_bytes=limit)


def _read_bucket(cow: cov.CowPageStore, meta: _layout.BucketMeta) -> list[_layout.BucketEntry]:
    return [_layout.BucketEntry.from_dict(item) for ref in meta.page_refs for item in _read_page(cow, ref).entries]


def _spill_map(
    cow: cov.CowPageStore,
    inc: str,
    rev: int,
    kind: str,
    items: Mapping[str, Any],
    *,
    rel_prefix: str = "pages",
    budget: kernel.WorkBudget | None = None,
    max_page_bytes: int = cov.COW_PAGE_MAX_BYTES,
) -> list[dict[str, Any]]:
    chunks, cbytes = [], 0
    for key, val in sorted(items.items()):
        row = {"key": key, "value": val}
        rbytes = len(_storage.canonical_json_bytes(row)) + 1
        if chunks and cbytes + rbytes + 768 <= max_page_bytes:
            chunks[-1].append(row)
            cbytes += rbytes
        else:
            chunks, cbytes = [*chunks, [row]], rbytes
    out = []
    for i, c in enumerate(chunks):
        dig = _storage.canonical_json_digest((inc, kind, rev, i, c))[:8]
        rel = f"{rel_prefix}/cat.{kind}.p{i:04d}.r{rev:010d}.{dig}.json"
        if budget is not None and (cow._base_dir / rel).exists():
            read_lim = min(
                cov.COW_PAGE_MAX_BYTES,
                max(4096, _cow_pages._bounded_file_bytes(cow._base_dir / rel)),
            )
            env, _ = cow.read_page_measured(rel, max_bytes=read_lim, budget=budget)
            if env.incarnation != inc or env.page_rev != rev or env.page_index != i or env.entry_count != len(c):
                raise _err("corrupt_ready_catalog_spill", f"Spill page identity mismatch at {rel}.")
            out.append(
                cov.CowPageRef(
                    rel, env.page_rev, env.min_key, env.max_key, env.entry_count, env.content_digest
                ).to_dict()
            )
            continue
        out.append(
            cow.write_page(
                incarnation=inc,
                page_rev=rev,
                page_index=i,
                entries=c,
                min_key=(c[0]["key"],),
                max_key=(c[-1]["key"],),
                rel_path=rel,
                max_bytes=cov.COW_PAGE_MAX_BYTES,
                budget=budget,
            ).to_dict()
        )
    return out


def _charge_cow_read(
    budget: kernel.WorkBudget | None,
    fn: Callable[[], Any],
    *,
    admit_read: Callable[[int], bool] | None = None,
    max_bytes: int = 0,
) -> Any:
    if admit_read is not None and not admit_read(max_bytes):
        raise cov.ProjectionUnavailableError(
            cov.ProjectionReasonCode.BUDGET_EXHAUSTED.value,
            "Budget exhausted reading ready manifest artifact.",
            reason=cov.ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref(),
        )
    if budget is None:
        return fn()
    res = budget.reserve(max_operations=1)
    if res is None:
        raise cov.ProjectionUnavailableError(
            cov.ProjectionReasonCode.BUDGET_EXHAUSTED.value,
            "Budget exhausted reading ready manifest artifact.",
            reason=cov.ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref(),
        )
    try:
        return fn()
    finally:
        res.commit(actual_operations=1)


def _load_spilled(
    cow: cov.CowPageStore,
    raw_refs: object,
    *,
    budget: kernel.WorkBudget | None = None,
    admit_read: Callable[[int], bool] | None = None,
) -> dict[str, Any]:
    if type(raw_refs) not in (list, tuple):
        raise _err("corrupt_ready_manifest", "catalog refs must be a JSON array.")
    out: dict[str, Any] = {}
    for item in raw_refs:
        ref = cov.CowPageRef.from_dict(item)
        env = _charge_cow_read(
            budget,
            lambda r=ref: _read_page(cow, r, cov.COW_PAGE_MAX_BYTES),
            admit_read=admit_read,
            max_bytes=cov.COW_PAGE_MAX_BYTES,
        )
        out.update((str(row["key"]), row["value"]) for row in env.entries)
    return out


def _decode_manifest(
    cow: cov.CowPageStore,
    raw: Mapping[str, Any],
    scope: kernel.ScopeKey,
    owner: str,
    *,
    budget: kernel.WorkBudget | None = None,
    admit_read: Callable[[int], bool] | None = None,
) -> ReadyOwnerManifest:
    r_sub, r_bkt, r_flr = raw.get("subsets"), raw.get("buckets"), raw.get("deletion_floors")
    if raw.get("owner_key") != owner or not all(isinstance(x, Mapping) for x in (r_sub, r_bkt, r_flr)):
        raise _err("corrupt_ready_manifest", f"Invalid manifest header for {owner!r}.")
    r_bkt = (
        {**_load_spilled(cow, raw["bucket_catalog_refs"], budget=budget, admit_read=admit_read), **r_bkt}
        if "bucket_catalog_refs" in raw
        else r_bkt
    )
    r_sub = (
        {**_load_spilled(cow, raw["subset_catalog_refs"], budget=budget, admit_read=admit_read), **r_sub}
        if "subset_catalog_refs" in raw
        else r_sub
    )
    r_flr = (
        {**_load_spilled(cow, raw["deletion_floor_refs"], budget=budget, admit_read=admit_read), **r_flr}
        if "deletion_floor_refs" in raw
        else r_flr
    )
    if len(r_sub) > _layout.MAX_SUBSETS_PER_OWNER:
        raise _subset_err(owner)
    all_refs = cow.iter_manifest_page_refs(raw, budget=budget, admit_read=admit_read)
    subsets, buckets = {}, {}
    try:
        for sid, machines in sorted(r_sub.items()):
            if type(machines) not in (list, tuple):
                raise _err("corrupt_ready_manifest", f"Subset {sid!r} machines must be a JSON array.")
            _, expected, ordered = _layout.eligibility_key_for_machines(machines)
            if sid != expected:
                raise _err("corrupt_ready_manifest", f"Subset ID mismatch: {sid!r} != {expected!r}.")
            subsets[sid] = ordered
        for name, desc in sorted(r_bkt.items()):
            p = _storage.require_mapping_exact_keys(desc, _DESC_KEYS, record_type="ready_bucket_desc")
            off = kernel.require_strict_int(p["page_offset"], "page_offset", min_value=0)
            cnt = kernel.require_strict_int(p["page_count"], "page_count", min_value=0)
            if off + cnt > len(all_refs):
                raise _err("corrupt_ready_manifest", f"Bucket {name!r} page slice out of bounds.")
            raw_refs = all_refs[off : off + cnt]
            norm_refs: list[cov.CowPageRef] = []
            for r in raw_refs:
                if len(r.min_key) == 3 and len(r.max_key) == 3:
                    if str(r.min_key[0]) != name or str(r.max_key[0]) != name:
                        raise _err("corrupt_ready_manifest", f"Bucket {name!r} page key prefix mismatch.")
                    norm_refs.append(replace(r, min_key=r.min_key[1:], max_key=r.max_key[1:]))
                else:
                    norm_refs.append(r)
            refs, addr = tuple(norm_refs), _layout.PersistedBucketAddress.from_dict(p["address"])
            m = _layout.BucketMeta(
                p["bucket_name"], addr, p["revision"], p["entry_count"], p["dead_prefix_count"], refs
            )
            total = sum(r.entry_count for r in refs)
            if name != m.bucket_name or m.address.owner_key != owner or total != m.entry_count:
                raise _err("corrupt_ready_manifest", f"Bucket metadata mismatch for {name!r}.")
            buckets[name] = m
        floors = {tid: cov.DeletionFloor.from_dict(v) for tid, v in sorted(r_flr.items())}
        rev = kernel.require_strict_int(raw["rev"], "rev", min_value=0)
    except cov.ProjectionUnavailableError:
        raise
    except (KeyError, _storage.StrictJsonError, kernel.ValidationError) as exc:
        raise _err("corrupt_ready_manifest", f"Invalid manifest content: {exc}", cause=exc) from exc
    return ReadyOwnerManifest(owner, scope, str(raw["incarnation"]), rev, subsets, buckets, floors)


def _write_manifest(
    cow: cov.CowPageStore,
    owner: str,
    inc: str,
    rev: int,
    subsets: Mapping[str, tuple[str, ...]],
    buckets: Mapping[str, _layout.BucketMeta],
    floors: Mapping[str, cov.DeletionFloor],
) -> tuple[str, kernel.Digest]:
    active = {m.address.eligibility_key[4:] for m in buckets.values() if m.address.eligibility_key.startswith("sub.")}
    pruned = {k: list(v) for k, v in sorted(subsets.items()) if k in active}
    if len(pruned) > _layout.MAX_SUBSETS_PER_OWNER:
        raise _subset_err(owner)
    all_refs, descs = [], {}
    for name, m in sorted(buckets.items()):
        base = {k: v for k, v in m.to_dict().items() if k != "page_refs"}
        descs[name] = {**base, "page_offset": len(all_refs), "page_count": len(m.page_refs)}
        all_refs.extend(m.page_refs)
    flr_map = {k: v.to_dict() for k, v in sorted(floors.items())}
    extra: dict[str, Any] = {"owner_key": owner, "subsets": pruned, "buckets": descs, "deletion_floors": flr_map}
    spill_specs = (
        ("deletion_floors", "deletion_floor_refs", "flr"),
        ("buckets", "bucket_catalog_refs", "bkt"),
        ("subsets", "subset_catalog_refs", "sub"),
    )
    for fld, ref_k, kind in spill_specs:
        if extra[fld] and len(_storage.canonical_json_bytes(extra)) > _CAT_SPILL_BYTES:
            extra[ref_k], extra[fld] = _spill_map(cow, inc, rev, kind, extra[fld]), {}
    return cow.write_manifest(incarnation=inc, rev=rev, page_refs=all_refs, extra_fields=extra)


def _parse_upsert(
    owner: str, d: cov.MonotonicDelta
) -> tuple[_layout.PersistedBucketAddress, _layout.BucketEntry, object]:
    try:
        p = _storage.require_mapping_exact_keys(
            d.payload, _UPSERT_KEYS, optional={"machines", "expedited"}, record_type="ready"
        )
    except _storage.StrictJsonError as exc:
        raise kernel.ValidationError("invalid_ready_delta_payload", str(exc)) from exc
    e = _layout.BucketEntry(
        p["queue_rank"], kernel.TaskId(p["task_id"]), p["ready_generation"], p["source_task_rev"], p["tombstone_bit"]
    )
    if p["task_id"] != d.entity_id or e.monotonic_key != d.monotonic_key:
        raise kernel.ValidationError("delta_target_mismatch", "Delta entity/monotonic key disagrees with payload.")
    expedited = kernel.require_strict_bool(p.get("expedited", False), "expedited")
    addr = _layout.PersistedBucketAddress(owner, p["eligibility_key"], p["lane"], p["width"], expedited=expedited)
    return addr, e, p.get("machines")


def _chk_seq(seq: object, label: str, cls: type[Any]) -> None:
    bad = isinstance(seq, (str, bytes, bytearray)) or not isinstance(seq, Sequence)
    if bad or any(type(i) is not cls for i in seq):
        raise kernel.ValidationError(f"invalid_{label}", f"{label} must be a sequence of {cls.__name__}.")


class _ReadyApplier:
    def __init__(self, cow: cov.CowPageStore, scope: kernel.ScopeKey, owner: str, inc: str, min_rev: int) -> None:
        self._cow, self._scope, self._owner, self._inc, self._min_rev = cow, scope, owner, inc, min_rev

    def apply_to_leaf(
        self, manifest: Mapping[str, Any] | None, deltas: Sequence[cov.MonotonicDelta], *, clear_all_floors: bool
    ) -> cov.LeafApplyResult:
        p = None if manifest is None else _decode_manifest(self._cow, manifest, self._scope, self._owner)
        inc, prev_rev = (self._inc, 0) if p is None else (p.incarnation, p.rev)
        subsets, old_bkts, floors = (
            ({} if p is None else dict(p.subsets)),
            ({} if p is None else dict(p.buckets)),
            ({} if p is None else dict(p.deletion_floors)),
        )
        b_ent = {n: {e.task_id.value: e for e in _read_bucket(self._cow, m)} for n, m in old_bkts.items()}
        b_addr = {n: m.address for n, m in old_bkts.items()}
        t_to_b = {tid: n for n, emap in b_ent.items() for tid in emap}
        dirty, changed = set(), False
        for d in deltas:
            if type(d) is not cov.MonotonicDelta or len(d.monotonic_key) != 2:
                raise kernel.ValidationError("invalid_ready_delta", "Expected 2-tuple monotonic key MonotonicDelta.")
            pb = t_to_b.get(d.entity_id)
            live, flr = (b_ent[pb].get(d.entity_id) if pb else None), floors.get(d.entity_id)
            live_k, flr_k = (live.monotonic_key if live else None), (flr.sort_key if flr else None)
            if not cov.is_delta_monotonic(d.monotonic_key, live_k, flr_k):
                continue
            changed = True
            if d.op == "upsert":
                addr, entry, raw_m = _parse_upsert(self._owner, d)
                elig = addr.eligibility_key
                if elig.startswith("sub.") and elig[4:] not in subsets:
                    if raw_m is None:
                        raise kernel.ValidationError("missing_subset_machines", f"Subset {elig[4:]!r} needs machines.")
                    dk, did, ordered = _layout.eligibility_key_for_machines(raw_m)  # type: ignore[arg-type]
                    if dk != elig or did != elig[4:]:
                        raise kernel.ValidationError("subset_id_mismatch", f"Subset ID {elig[4:]!r} != {did!r}.")
                    subsets[did] = ordered
                if pb and pb != addr.bucket_name:
                    b_ent[pb].pop(d.entity_id, None)
                    dirty.add(pb)
                b_ent.setdefault(addr.bucket_name, {})[d.entity_id] = entry
                b_addr[addr.bucket_name], t_to_b[d.entity_id] = addr, addr.bucket_name
                floors.pop(d.entity_id, None)
                dirty.add(addr.bucket_name)
            else:
                if pb:
                    b_ent[pb].pop(d.entity_id, None)
                    t_to_b.pop(d.entity_id, None)
                    dirty.add(pb)
                floors[d.entity_id] = cov.DeletionFloor((d.monotonic_key[0],), d.tombstone_bit)
        if clear_all_floors and floors:
            floors.clear()
            changed = True
        if not (changed or manifest is None):
            return cov.LeafApplyResult(None, None, False)
        nrev, nbkts = max(prev_rev + 1, self._min_rev), dict(old_bkts)
        for name in sorted(dirty):
            emap = b_ent.get(name, {})
            if emap:
                nbkts[name] = _layout.write_bucket_pages(self._cow, inc, b_addr[name], nrev, list(emap.values()))
            else:
                nbkts.pop(name, None)
        rel, digest = _write_manifest(self._cow, self._owner, inc, nrev, subsets, nbkts, floors)
        return cov.LeafApplyResult(rel, digest, True)


@dataclass(frozen=True, slots=True)
class ReadyOwnerManifest:
    """Immutable owner-level manifest referencing sorted ready bucket CoW pages."""

    owner_key: str
    scope_key: kernel.ScopeKey
    incarnation: str
    rev: int
    subsets: Mapping[str, tuple[str, ...]]
    buckets: Mapping[str, _layout.BucketMeta]
    deletion_floors: Mapping[str, cov.DeletionFloor]

    def __post_init__(self) -> None:
        if _layout.owner_key_from_scope_key(self.scope_key) != self.owner_key:
            raise kernel.ValidationError("owner_scope_mismatch", f"{self.owner_key!r} != {self.scope_key.value!r}.")
        kernel.Incarnation(self.incarnation)
        kernel.require_strict_int(self.rev, "rev", min_value=0)
        if len(self.subsets) > _layout.MAX_SUBSETS_PER_OWNER:
            raise kernel.ValidationError("ready_subset_limit_exceeded", f"subsets > {_layout.MAX_SUBSETS_PER_OWNER}.")
        object.__setattr__(self, "subsets", MappingProxyType({k: tuple(v) for k, v in sorted(self.subsets.items())}))
        object.__setattr__(self, "buckets", MappingProxyType(dict(sorted(self.buckets.items()))))
        object.__setattr__(self, "deletion_floors", MappingProxyType(dict(sorted(self.deletion_floors.items()))))


@dataclass(frozen=True, slots=True)
class ReadyOwnerHealth:
    """Read-only health status for one ready owner scope."""

    scope_key: kernel.ScopeKey
    healthy: bool
    bucket_count: int
    entry_count: int
    coverage: cov.CoverageEnvelope

    def __post_init__(self) -> None:
        _layout.owner_key_from_scope_key(self.scope_key)
        kernel.require_strict_bool(self.healthy, "healthy")
        kernel.require_strict_int(self.bucket_count, "bucket_count", min_value=0)
        kernel.require_strict_int(self.entry_count, "entry_count", min_value=0)
        if type(self.coverage) is not cov.CoverageEnvelope:
            raise kernel.ValidationError("invalid_coverage", "coverage must be a CoverageEnvelope.")


def _ref_entry_key(raw_key: Sequence[Any]) -> tuple[int, str]:
    if len(raw_key) == 3:
        return (int(raw_key[1]), str(raw_key[2]))
    return (int(raw_key[0]), str(raw_key[1]))


def _reserve_budget(
    budget: kernel.WorkBudget,
    *,
    max_operations: int = 1,
    max_bytes: int = 0,
) -> kernel.BudgetReservation | None:
    return budget.reserve(max_operations=max_operations, max_bytes=max_bytes)


def _row_sort_key(row: Mapping[str, Any]) -> tuple[str, int, str]:
    ent = row["entry"]
    return (str(row["bucket_name"]), int(ent["queue_rank"]), str(ent["task_id"]))


def _stamp_to_dict(stamp: _storage.DirectoryStamp) -> dict[str, int]:
    return {"dev": stamp.dev, "ino": stamp.ino, "ctime_ns": stamp.ctime_ns}


def _stamp_from_dict(raw: Mapping[str, Any] | None) -> _storage.DirectoryStamp | None:
    if raw is None:
        return None
    p = _storage.require_mapping_exact_keys(raw, frozenset(("dev", "ino", "ctime_ns")), record_type="dir_stamp")
    return _storage.DirectoryStamp(
        dev=kernel.require_strict_int(p["dev"], "dev", min_value=0),
        ino=kernel.require_strict_int(p["ino"], "ino", min_value=0),
        ctime_ns=kernel.require_strict_int(p["ctime_ns"], "ctime_ns", min_value=0),
    )


def _clearable(
    r: project.ProjectTruthReader,
    it: project.PendingTxIntent,
    revs: Mapping[str, int],
    *,
    pre_gather_revs: Mapping[str, int | None] | None = None,
) -> bool:
    sid = it.subject_id
    if it.entity_kind == "task":
        has_tomb = r.read_task_tombstone(kernel.TaskId(sid), ensure_durable=True) is not None
        return revs[sid] >= it.min_source_rev if sid in revs else has_tomb
    if it.entity_kind == "dependency" and it.op_kind == "dependency_wakeup":
        tid = kernel.TaskId(sid)
        tomb = r.read_task_tombstone(tid, ensure_durable=True)
        if tomb is not None:
            return tomb.final_task_rev.value >= it.min_source_rev
        t = r.read_task(tid, ensure_durable=True)
        return t is not None and t.rev is not None and t.rev.value >= it.min_source_rev
    if it.entity_kind == "submission":
        sm = r.read_submission_manifest(kernel.OperationId(sid), ensure_durable=True)
        return sm is not None and sm.state in ("COMMITTED", "ABORTED")
    if it.entity_kind == "group":
        g = r.read_group(kernel.GroupName(sid), ensure_durable=True)
        return g is not None and g.rev.value >= it.min_source_rev
    if it.entity_kind == "gather":
        if pre_gather_revs is not None:
            pre_rev = pre_gather_revs.get(sid)
            return pre_rev is not None and pre_rev >= it.min_source_rev
        slot = r.read_gather_slot(kernel.MachineName(sid), ensure_durable=True)
        return slot.rev is not None and slot.rev.value >= it.min_source_rev
    return it.entity_kind == "catalog" and r.read_scope_catalog(ensure_durable=True).rev.value >= it.min_source_rev


@dataclass(frozen=True, slots=True)
class ReadyRebuildCursor:
    """Compact fixed-size continuation cursor for resumable ``ReadyIndex.rebuild_owner_step``."""

    phase: RebuildPhase
    owner_key: str
    scope_evidence: ScopeEvidence
    candidate: _cow_pages.CowCandidateState
    dir_stamp: Mapping[str, int] | None = None
    dir_resume_cookie: int | None = None
    scan_done: bool = False
    run_head: int = 0
    run_tail: int = 0
    merge_left_page: int = 0
    merge_left_idx: int = 0
    merge_right_page: int = 0
    merge_right_idx: int = 0
    merge_out_page: int = 0
    emit_run_page: int = 0
    emit_run_idx: int = 0
    emit_run_total_pages: int = 0
    emit_bucket_count: int = 0
    emit_slice_pending: bool = False
    emit_pending_meta: Mapping[str, Any] | None = None
    emit_done: bool = False
    finalize_slice_idx: int = 0
    pending_count: int = 0
    pending_expect_pages: int = 0
    pending_init_written: int = 0
    tombstone_scan_idx: int = 0
    pending_obs_pages: int = 0
    pending_resolve_idx: int = 0
    pending_clear_idx: int = 0
    clear_ids_ready: bool = False
    group_epoch_digest: str | None = None
    group_rev: int | None = None
    worker_set_epoch: int | None = None
    catalog_rev: int | None = None

    def __post_init__(self) -> None:
        if self.phase not in _REBUILD_PHASES:
            raise kernel.ValidationError("invalid_rebuild_phase", f"Unknown rebuild phase: {self.phase!r}.")
        _layout.owner_key_from_scope_key(kernel.ScopeKey(f"ready:{self.owner_key}"))
        if type(self.scope_evidence) is not ScopeEvidence:
            raise kernel.ValidationError("invalid_scope_evidence", "scope_evidence must be a ScopeEvidence.")
        if type(self.candidate) is not _cow_pages.CowCandidateState:
            raise kernel.ValidationError("invalid_candidate_state", "candidate must be a CowCandidateState.")
        kernel.require_strict_bool(self.scan_done, "scan_done")
        kernel.require_strict_bool(self.emit_slice_pending, "emit_slice_pending")
        kernel.require_strict_bool(self.emit_done, "emit_done")
        kernel.require_strict_bool(self.clear_ids_ready, "clear_ids_ready")
        if self.emit_slice_pending != (self.emit_pending_meta is not None):
            raise kernel.ValidationError(
                "invalid_emit_pending_meta",
                "emit_slice_pending and emit_pending_meta must be set together.",
            )
        if self.emit_pending_meta is not None:
            frozen = _storage.freeze_json_value(self.emit_pending_meta, field_name="emit_pending_meta")
            object.__setattr__(self, "emit_pending_meta", frozen)
        if self.dir_stamp is not None:
            parsed_stamp = _stamp_from_dict(self.dir_stamp)
            assert parsed_stamp is not None
            object.__setattr__(self, "dir_stamp", MappingProxyType(_stamp_to_dict(parsed_stamp)))
        if self.dir_resume_cookie is not None:
            if type(self.dir_resume_cookie) is not int:
                raise kernel.ValidationError("invalid_dir_resume_cookie", "dir_resume_cookie must be an int.")
        for fname in (
            "run_head",
            "run_tail",
            "merge_left_page",
            "merge_left_idx",
            "merge_right_page",
            "merge_right_idx",
            "merge_out_page",
            "emit_run_page",
            "emit_run_idx",
            "emit_run_total_pages",
            "emit_bucket_count",
            "finalize_slice_idx",
            "pending_count",
            "pending_expect_pages",
            "pending_init_written",
            "tombstone_scan_idx",
            "pending_obs_pages",
            "pending_resolve_idx",
            "pending_clear_idx",
        ):
            kernel.require_strict_int(getattr(self, fname), fname, min_value=0)
        if self.pending_init_written > self.pending_expect_pages:
            raise kernel.ValidationError(
                "invalid_pending_init_written",
                f"pending_init_written ({self.pending_init_written}) > pending_expect_pages ({self.pending_expect_pages}).",
            )
        if self.pending_clear_idx > self.pending_expect_pages:
            raise kernel.ValidationError(
                "invalid_pending_clear_idx",
                f"pending_clear_idx ({self.pending_clear_idx}) > pending_expect_pages ({self.pending_expect_pages}).",
            )
        if self.run_head > self.run_tail:
            raise kernel.ValidationError("invalid_run_bounds", "run_head must be <= run_tail.")
        if self.group_epoch_digest is not None:
            kernel.Digest(self.group_epoch_digest)
        if self.group_rev is not None:
            kernel.require_strict_int(self.group_rev, "group_rev", min_value=0)
        if self.worker_set_epoch is not None:
            kernel.require_strict_int(self.worker_set_epoch, "worker_set_epoch", min_value=0)
        if self.catalog_rev is not None:
            kernel.require_strict_int(self.catalog_rev, "catalog_rev", min_value=0)

        active_runs = self.run_tail - self.run_head
        if self.phase == "merge" and (not self.scan_done or active_runs < 2):
            raise kernel.ValidationError("invalid_merge_cursor", "merge phase requires at least 2 active runs.")
        if self.phase == "emit" and (not self.scan_done or active_runs != 1):
            raise kernel.ValidationError("invalid_emit_cursor", "emit phase requires exactly 1 active run.")
        if self.emit_done and self.emit_run_page != self.emit_run_total_pages:
            raise kernel.ValidationError(
                "invalid_emit_eof",
                f"emit_done requires emit_run_page ({self.emit_run_page}) == emit_run_total_pages "
                f"({self.emit_run_total_pages}).",
            )
        if self.phase == "finalize":
            if not self.scan_done:
                raise kernel.ValidationError("invalid_finalize_cursor", "finalize requires scan_done.")
            if active_runs == 0 and self.candidate.pages_written == 0 and self.emit_bucket_count == 0:
                pass
            elif (
                active_runs == 1
                and self.emit_done
                and not self.emit_slice_pending
                and self.emit_bucket_count == self.candidate.pages_written
            ):
                pass
            else:
                raise kernel.ValidationError(
                    "invalid_finalize_cursor",
                    "finalize phase requires all runs emitted and emit_bucket_count == candidate.pages_written.",
                )
        if self.pending_resolve_idx > self.pending_obs_pages:
            raise kernel.ValidationError(
                "invalid_pending_resolve_idx",
                f"pending_resolve_idx ({self.pending_resolve_idx}) > pending_obs_pages ({self.pending_obs_pages}).",
            )
        if self.finalize_slice_idx > self.emit_bucket_count:
            raise kernel.ValidationError("invalid_finalize_cursor", "finalize_slice_idx exceeds emit_bucket_count.")
        if self.phase == "publish":
            if not self.candidate.is_finalized:
                raise kernel.ValidationError("invalid_publish_cursor", "publish phase requires finalized candidate.")
            if (
                self.finalize_slice_idx != self.emit_bucket_count
                or self.emit_bucket_count != self.candidate.pages_written
            ):
                raise kernel.ValidationError(
                    "invalid_publish_cursor",
                    "publish requires finalize_slice_idx == emit_bucket_count == candidate.pages_written.",
                )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to canonical fixed-size JSON-compatible mapping."""
        return {
            "phase": self.phase,
            "owner_key": self.owner_key,
            "scope_evidence": self.scope_evidence.to_dict(),
            "candidate": self.candidate.to_dict(),
            "dir_stamp": None if self.dir_stamp is None else dict(self.dir_stamp),
            "dir_resume_cookie": self.dir_resume_cookie,
            "scan_done": self.scan_done,
            "run_head": self.run_head,
            "run_tail": self.run_tail,
            "merge_left_page": self.merge_left_page,
            "merge_left_idx": self.merge_left_idx,
            "merge_right_page": self.merge_right_page,
            "merge_right_idx": self.merge_right_idx,
            "merge_out_page": self.merge_out_page,
            "emit_run_page": self.emit_run_page,
            "emit_run_idx": self.emit_run_idx,
            "emit_run_total_pages": self.emit_run_total_pages,
            "emit_bucket_count": self.emit_bucket_count,
            "emit_slice_pending": self.emit_slice_pending,
            "emit_pending_meta": (
                None if self.emit_pending_meta is None else _storage.thaw_json_value(self.emit_pending_meta)
            ),
            "emit_done": self.emit_done,
            "finalize_slice_idx": self.finalize_slice_idx,
            "pending_count": self.pending_count,
            "pending_expect_pages": self.pending_expect_pages,
            "pending_init_written": self.pending_init_written,
            "tombstone_scan_idx": self.tombstone_scan_idx,
            "pending_obs_pages": self.pending_obs_pages,
            "pending_resolve_idx": self.pending_resolve_idx,
            "pending_clear_idx": self.pending_clear_idx,
            "clear_ids_ready": self.clear_ids_ready,
            "group_epoch_digest": self.group_epoch_digest,
            "group_rev": self.group_rev,
            "worker_set_epoch": self.worker_set_epoch,
            "catalog_rev": self.catalog_rev,
        }

    @classmethod
    def from_dict(cls, raw: object) -> ReadyRebuildCursor:
        """Strictly deserialize a ``ReadyRebuildCursor`` mapping (L1-compatible with pre-R10 cursors)."""
        try:
            if not isinstance(raw, Mapping):
                raise _storage.StrictJsonError("ready_rebuild_cursor must be a mapping.")
            keys = frozenset(raw.keys())
            missing = _REBUILD_CURSOR_REQUIRED_KEYS - keys
            extra = keys - _REBUILD_CURSOR_KEYS
            if missing or extra:
                raise _storage.StrictJsonError(
                    f"ready_rebuild_cursor keys mismatch (missing={sorted(missing)}, extra={sorted(extra)})."
                )
            p = raw
            return cls(
                phase=p["phase"],
                owner_key=p["owner_key"],
                scope_evidence=ScopeEvidence.from_dict(p["scope_evidence"]),
                candidate=_cow_pages.CowCandidateState.from_dict(p["candidate"]),
                dir_stamp=p["dir_stamp"],
                dir_resume_cookie=p["dir_resume_cookie"],
                scan_done=p["scan_done"],
                run_head=p["run_head"],
                run_tail=p["run_tail"],
                merge_left_page=p["merge_left_page"],
                merge_left_idx=p["merge_left_idx"],
                merge_right_page=p["merge_right_page"],
                merge_right_idx=p["merge_right_idx"],
                merge_out_page=p["merge_out_page"],
                emit_run_page=p["emit_run_page"],
                emit_run_idx=p["emit_run_idx"],
                emit_run_total_pages=p["emit_run_total_pages"],
                emit_bucket_count=p["emit_bucket_count"],
                emit_slice_pending=p["emit_slice_pending"],
                emit_pending_meta=p["emit_pending_meta"],
                emit_done=p["emit_done"],
                finalize_slice_idx=p["finalize_slice_idx"],
                pending_count=p["pending_count"],
                pending_expect_pages=p["pending_expect_pages"],
                pending_init_written=p.get("pending_init_written", 0),
                tombstone_scan_idx=p.get("tombstone_scan_idx", 0),
                pending_obs_pages=p["pending_obs_pages"],
                pending_resolve_idx=p["pending_resolve_idx"],
                pending_clear_idx=p.get("pending_clear_idx", 0),
                clear_ids_ready=p.get("clear_ids_ready", False),
                group_epoch_digest=p["group_epoch_digest"],
                group_rev=p["group_rev"],
                worker_set_epoch=p["worker_set_epoch"],
                catalog_rev=p["catalog_rev"],
            )
        except (_storage.StrictJsonError, kernel.ValidationError, kernel.FailClosedError) as exc:
            raise _err("corrupt_ready_rebuild_cursor", f"Invalid rebuild cursor: {exc}", cause=exc) from exc


@dataclass(frozen=True, slots=True)
class ReadyRebuildStepResult:
    """Resumable outcome of one bounded ``ReadyIndex.rebuild_owner_step`` call."""

    status: RebuildStepStatus
    scope_key: kernel.ScopeKey
    cursor: ReadyRebuildCursor | None = None
    rebuild_result: cov.RebuildResult | None = None
    exhaustion_reason: kernel.ExhaustionReason | None = None
    candidate_reclaimed: bool = False
    conflict_code: str | None = None
    conflict_message: str | None = None


def _ready_task_bucket_row(
    owner: str,
    owner_scope_key: kernel.ScopeKey,
    task: project.TaskAggregate,
) -> dict[str, Any] | None:
    """Extract a canonical staged entry dict if ``task`` belongs to ``owner_scope_key`` and is ready."""
    c = task.control
    if task.phase != "queued" or task.scheduling.paused or c.cancellation_requested_at or c.terminate_running:
        return None
    if project.ready_owner_scope_key(task.placement, group_name=task.group_name) != owner_scope_key:
        return None
    rev = 0 if task.rev is None else task.rev.value
    machines = None if task.placement.mode is kernel.PlacementMode.GROUP else task.placement.machines
    elig, sid, ordered = _layout.eligibility_key_for_machines(machines)
    lane, spec = task.spec_ref.lane.value, task.spec_ref
    width = spec.requested_gpus if lane == "gpu" else (spec.requested_cpus or 0)
    addr = _layout.PersistedBucketAddress(owner, elig, lane, width, expedited=task.scheduling.expedited)
    entry = _layout.BucketEntry(task.scheduling.queue_rank, task.task_id, task.scheduling.ready_generation, rev)
    return {
        "bucket_name": addr.bucket_name,
        "address": addr.to_dict(),
        "subset_id": sid,
        "subset_machines": list(ordered) if sid is not None else None,
        "entry": entry.to_dict(),
    }


def _pack_spill_rows(rows: Sequence[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    chunks: list[list[dict[str, Any]]] = []
    cbytes = _REBUILD_SPILL_HEADER_RESERVE
    for row in rows:
        rbytes = len(_storage.canonical_json_bytes(row)) + 2
        if chunks and cbytes + rbytes <= _REBUILD_SPILL_MAX_BYTES:
            chunks[-1].append(row)
            cbytes += rbytes
        else:
            chunks.append([row])
            cbytes = _REBUILD_SPILL_HEADER_RESERVE + rbytes
    return chunks


def _run_meta_rel(cdir: str, run_id: int) -> str:
    return f"{cdir}/spill/r{run_id:06d}_meta.json"


def _run_obs_rel(cdir: str, run_id: int) -> str:
    return f"{cdir}/spill/r{run_id:06d}_obs.json"


def _run_page_rel(cdir: str, run_id: int, page_idx: int) -> str:
    return f"{cdir}/spill/r{run_id:06d}_p{page_idx:04d}.json"


def _measure_dir_record_bytes(path: Path) -> int:
    try:
        if path.is_dir():
            names = sorted(n for n in os.listdir(path) if n.startswith("v") and n.endswith(".json"))
            return os.lstat(path / names[-1]).st_size if names else 0
        return os.lstat(path).st_size
    except OSError:
        return 0


def _write_candidate_json(
    cow: cov.CowPageStore,
    rel_path: str,
    payload: Mapping[str, Any],
    *,
    budget: kernel.WorkBudget,
    max_bytes: int = _REBUILD_PLAN_MAX_BYTES,
) -> bool:
    encoded = _storage.canonical_json_bytes(payload, record_type="ready_rebuild_stage")
    if len(encoded) > max_bytes:
        raise _storage.RecordSizeError("ready_rebuild_stage", len(encoded), max_bytes)
    try:
        cow._write(rel_path, encoded, budget=budget)
        return True
    except cov.ProjectionUnavailableError as exc:
        if exc.reason is not None and exc.reason.code == cov.ProjectionReasonCode.BUDGET_EXHAUSTED.value:
            return False
        raise


def _read_candidate_json(
    cow: cov.CowPageStore,
    rel_path: str,
    *,
    budget: kernel.WorkBudget,
    max_bytes: int = _REBUILD_PLAN_MAX_BYTES,
) -> dict[str, Any] | None:
    eff_max = min(max_bytes, max(4096, _cow_pages._bounded_file_bytes(cow._base_dir / rel_path, cap=max_bytes)))
    try:
        decoded, _ = cow._read_json_measured(rel_path, eff_max, "ready_rebuild_stage", None, budget=budget)
        return decoded
    except cov.ProjectionUnavailableError as exc:
        if exc.reason is not None and exc.reason.code == cov.ProjectionReasonCode.BUDGET_EXHAUSTED.value:
            return None
        raise


class ReadyIndex:
    """Per-owner immutable CoW ready-bucket index published via ``MonotonicProjectionPublisher``."""

    def __init__(
        self,
        layout: project.ProjectLayout | Path,
        *,
        project_id: kernel.ProjectId | str | None = None,
        storage: _storage.DurableStore | None = None,
        locks: project.ProjectLockManager | None = None,
        reader: project.ProjectTruthReader | None = None,
        project_store: project.ProjectStore | None = None,
        verifier: cov.CoverageVerifier | None = None,
        publisher: cov.MonotonicProjectionPublisher[cov.MonotonicDelta] | None = None,
    ) -> None:
        self._layout = layout if isinstance(layout, project.ProjectLayout) else project.ProjectLayout(layout)
        self._storage, self._project_store = (storage or _storage.DurableStore()), project_store
        self._locks = locks or (project_store.locks if project_store else project.ProjectLockManager(self._layout))
        self._project_id = kernel.ProjectId(project_id) if type(project_id) is str else project_id
        self._reader = reader or (
            project_store.reader
            if project_store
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
            cached = self._reader.cached_project_id
            self._project_id = cached if cached is not None else self._reader.read_project_identity().project_id
        return self._project_id

    def _verifier_obj(self) -> cov.CoverageVerifier:
        if self._verifier is None:
            self._verifier = cov.CoverageVerifier(
                self._layout,
                project_id=self._pid(),
                reader=self._reader,
                storage=self._storage,
                locks=self._locks.hierarchy,
            )
        return self._verifier

    def _pub(self) -> cov.MonotonicProjectionPublisher[cov.MonotonicDelta]:
        if self._publisher is None:
            if self._project_store is None:
                raise kernel.ValidationError("project_store_required", "Writes require project_store or publisher.")
            self._publisher = cov.MonotonicProjectionPublisher(
                self._project_store,
                project_id=self._pid(),
                storage=self._storage,
                locks=self._locks,
            )
        return self._publisher

    def _cow(self, scope: kernel.ScopeKey, *, project_id: kernel.ProjectId | None = None) -> cov.CowPageStore:
        d = _layout.ready_owner_dir(self._layout, _layout.owner_key_from_scope_key(scope))
        pid = self._pid() if project_id is None else project_id
        return cov.CowPageStore(d, project_id=pid, domain="ready", scope_key=scope, storage=self._storage)

    def _iter_tasks(self) -> Iterator[project.TaskAggregate]:
        for name in sorted(os.listdir(self._layout.tasks_dir)) if self._layout.tasks_dir.is_dir() else ():
            try:
                tid = kernel.TaskId(name)
            except kernel.ValidationError:
                continue
            if (task := self._reader.read_task(tid, ensure_durable=True)) is not None:
                yield task

    def apply_ready_deltas(
        self,
        owner_scope_key: kernel.ScopeKey,
        tx_id: kernel.TxId,
        deltas: Sequence[cov.MonotonicDelta],
        *,
        actor: kernel.VerifiedActor,
        expected_incarnation: str | kernel.Incarnation | None = None,
        expected_fence_rev: int | kernel.Revision | None = None,
        updated_at: datetime | str | None = None,
    ) -> cov.PublishOutcome:
        """Publish monotonic ready-bucket deltas via ``MonotonicProjectionPublisher``."""
        owner = _layout.owner_key_from_scope_key(owner_scope_key)
        fence = self._reader.read_scope_fence(owner_scope_key)
        cow = self._cow(owner_scope_key)
        fallback_inc = fence.scope_incarnation.value if fence else f"ready-{owner}-{tx_id.value[:20]}"
        if expected_incarnation is not None:
            inc = (
                expected_incarnation.value if type(expected_incarnation) is kernel.Incarnation else expected_incarnation
            )
        else:
            inc = fallback_inc
        applier = _ReadyApplier(cow, owner_scope_key, owner, inc, 1 if fence is None else fence.rev.value + 1)
        return self._pub().publish_deltas(
            owner_scope_key,
            tx_id,
            deltas,
            applier=applier,
            actor=actor,
            expected_incarnation=expected_incarnation,
            expected_fence_rev=expected_fence_rev,
            updated_at=updated_at,
        )

    def read_owner_manifest(
        self,
        owner_scope_key: kernel.ScopeKey,
        *,
        view_root: str | None = None,
        view_root_digest: kernel.Digest | None = None,
        budget: kernel.WorkBudget | None = None,
        admit_read: Callable[[int], bool] | None = None,
        project_id: kernel.ProjectId | None = None,
    ) -> ReadyOwnerManifest | None:
        """Zero-write read of an owner's immutable manifest (``read_only_guard()`` safe)."""
        owner = _layout.owner_key_from_scope_key(owner_scope_key)
        need_identity_read = (
            admit_read is not None
            and self._reader.cached_project_id is None
            and ((project_id is None and self._project_id is None) or view_root is None)
        )
        if need_identity_read:
            if not admit_read(project.IDENTITY_MAX_BYTES):
                raise cov.ProjectionUnavailableError(
                    cov.ProjectionReasonCode.BUDGET_EXHAUSTED.value,
                    "Budget exhausted reading project identity.",
                    reason=cov.ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref(),
                )
            self._reader.read_project_identity()
        if view_root is None:
            admit_attempt = None if admit_read is None else (lambda cap: (lambda _b: None) if admit_read(cap) else None)
            fence = self._reader.read_scope_fence(
                owner_scope_key,
                ensure_durable=False,
                admit_attempt=admit_attempt,
            )
            if fence is None or fence.view_root is None:
                return None
            view_root, view_root_digest = fence.view_root, (view_root_digest or fence.view_root_digest)
        cow = self._cow(owner_scope_key, project_id=project_id)
        raw = _charge_cow_read(
            budget,
            lambda: cow.read_manifest(view_root, expected_digest=view_root_digest),
            admit_read=admit_read,
            max_bytes=cov.COW_MANIFEST_MAX_BYTES,
        )
        return _decode_manifest(cow, raw, owner_scope_key, owner, budget=budget, admit_read=admit_read)

    def iter_bucket_entries(
        self,
        owner_scope_key: kernel.ScopeKey,
        bucket_name: str,
        *,
        manifest: ReadyOwnerManifest | None = None,
        max_page_reads: int | None = None,
    ) -> Iterator[_layout.BucketEntry]:
        """Yield entries in strict ``(queue_rank, task_id)`` order, verifying every page digest."""
        if max_page_reads is not None:
            kernel.require_strict_int(max_page_reads, "max_page_reads", min_value=0)
        resolved = manifest if manifest is not None else self.read_owner_manifest(owner_scope_key)
        meta = None if resolved is None else resolved.buckets.get(bucket_name)
        if meta is None:
            return
        cow = self._cow(owner_scope_key)
        for reads, ref in enumerate(meta.page_refs):
            if max_page_reads is not None and reads >= max_page_reads:
                return
            for item in _read_page(cow, ref).entries:
                yield _layout.BucketEntry.from_dict(item)

    def compact_stale_prefix(
        self,
        owner_scope_key: kernel.ScopeKey,
        bucket_name: str,
        *,
        dead_entries: Sequence[_layout.BucketEntry] = (),
        dead_task_ids: Sequence[kernel.TaskId] = (),
        expected_bucket_rev: int | None = None,
        actor: kernel.VerifiedActor,
        force: bool = False,
        updated_at: datetime | str | None = None,
    ) -> bool:
        """Compact a bucket when its verified stale prefix reaches ``READY_STALE_PREFIX_COMPACT_THRESHOLD``."""
        owner = _layout.owner_key_from_scope_key(owner_scope_key)
        kernel.require_strict_bool(force, "force")
        if expected_bucket_rev is not None:
            kernel.require_strict_int(expected_bucket_rev, "expected_bucket_rev", min_value=0)
        _chk_seq(dead_entries, "dead_entries", _layout.BucketEntry)
        _chk_seq(dead_task_ids, "dead_task_ids", kernel.TaskId)
        if dead_task_ids and expected_bucket_rev is None:
            raise kernel.ValidationError("missing_stale_version_binding", "dead_task_ids needs expected_bucket_rev.")
        stale_v = {e.task_id.value: (e.source_task_rev, e.ready_generation) for e in dead_entries}
        dead_set = {tid.value for tid in dead_task_ids}

        def is_stale(e: _layout.BucketEntry) -> bool:
            ver = stale_v.get(e.task_id.value)
            return ((e.source_task_rev, e.ready_generation) == ver) if ver else (e.task_id.value in dead_set)

        fence = self._reader.read_scope_fence(owner_scope_key, ensure_durable=True)
        if fence is None or fence.view_root is None:
            return False
        vr, vd = fence.view_root, fence.view_root_digest
        manifest = self.read_owner_manifest(owner_scope_key, view_root=vr, view_root_digest=vd)
        meta = None if manifest is None else manifest.buckets.get(bucket_name)
        if meta is None or (expected_bucket_rev is not None and meta.revision != expected_bucket_rev):
            return False
        entries = _read_bucket(self._cow(owner_scope_key), meta)
        prefix = next((i for i, e in enumerate(entries) if not is_stale(e)), len(entries))
        if (prefix < _layout.READY_STALE_PREFIX_COMPACT_THRESHOLD and not force) or not any(
            is_stale(e) for e in entries
        ):
            return False

        def _write(cow: cov.CowPageStore, inc: kernel.Incarnation) -> tuple[str, kernel.Digest]:
            lf = self._reader.read_scope_fence(owner_scope_key, ensure_durable=True)
            if lf is None or lf.view_root is None or lf.rev != fence.rev:
                raise kernel.ConflictError("ready_fence_changed", f"Scope fence {owner_scope_key.value!r} changed.")
            raw = cow.read_manifest(lf.view_root, expected_digest=lf.view_root_digest)
            cur = _decode_manifest(cow, raw, owner_scope_key, owner)
            tgt = cur.buckets.get(bucket_name)
            if tgt is None or (expected_bucket_rev is not None and tgt.revision != expected_bucket_rev):
                raise kernel.ConflictError("ready_bucket_rev_changed", f"Bucket {bucket_name!r} changed concurrently.")
            live, dead = [], []
            for e in _read_bucket(cow, tgt):
                (dead if is_stale(e) else live).append(e)
            flrs = dict(cur.deletion_floors)
            if not lf.pending_empty:
                for e in dead:
                    cand = cov.DeletionFloor((e.source_task_rev,), 0)
                    if e.task_id.value not in flrs or cand.sort_key > flrs[e.task_id.value].sort_key:
                        flrs[e.task_id.value] = cand
            m_rev, bkts = max(cur.rev + 1, lf.rev.value + 1), dict(cur.buckets)
            if live:
                bkts[bucket_name] = _layout.write_bucket_pages(cow, inc.value, tgt.address, m_rev, live)
            else:
                bkts.pop(bucket_name, None)
            return _write_manifest(cow, owner, inc.value, m_rev, cur.subsets, bkts, flrs)

        dig = _storage.canonical_json_digest({"s": owner_scope_key.value, "b": bucket_name, "r": fence.rev.value + 1})
        cov_rev = fence.rev.value + 1 if fence.pending_empty else fence.covered_rev
        tx = kernel.TxId(f"compact-{dig[:24]}")
        self._pub().commit_rebuild(
            owner_scope_key,
            fence.scope_incarnation,
            tx_id=tx,
            expected_rev=kernel.ExpectedRevision(fence.rev),
            covered_rev=cov_rev,
            clear_tx_ids=(),
            actor=actor,
            rebuild_writer=_write,
            updated_at=updated_at,
        )
        return True

    def compute_task_relative_position(
        self,
        owner_scope_key: kernel.ScopeKey,
        bucket_name: str,
        task_id: kernel.TaskId,
        *,
        target_rank: int | None = None,
        max_page_reads: int = 256,
        manifest: ReadyOwnerManifest | None = None,
    ) -> int | str | None:
        """Return 0-based position via binary search across pages, ``f">{count}"`` on budget hit, or ``None``."""
        if type(task_id) is not kernel.TaskId:
            raise kernel.ValidationError("invalid_task_id", f"Expected TaskId, got {type(task_id).__name__}.")
        if target_rank is not None:
            kernel.require_strict_int(target_rank, "target_rank")
        budget = kernel.require_strict_int(max_page_reads, "max_page_reads", min_value=0)
        resolved = manifest if manifest is not None else self.read_owner_manifest(owner_scope_key)
        meta = None if resolved is None else resolved.buckets.get(bucket_name)
        if meta is None or not meta.page_refs:
            return None
        refs, cow = meta.page_refs, self._cow(owner_scope_key)
        if target_rank is None:
            task = self._reader.read_task(task_id, ensure_durable=False)
            target_rank = None if task is None else task.scheduling.queue_rank
        if target_rank is not None:
            key, lo, hi = (target_rank, task_id.value), 0, len(refs) - 1
            while lo <= hi:
                mid = (lo + hi) // 2
                ref = refs[mid]
                if key < _ref_entry_key(ref.min_key):
                    hi = mid - 1
                elif key > _ref_entry_key(ref.max_key):
                    lo = mid + 1
                else:
                    off = sum(r.entry_count for r in refs[:mid])
                    if budget == 0:
                        return f">{off}"
                    entries = [_layout.BucketEntry.from_dict(item) for item in _read_page(cow, ref).entries]
                    pos = _layout.compute_task_relative_position(target_rank, task_id, entries)
                    hit = pos is not None and pos < len(entries) and entries[pos].sort_key == key
                    return off + pos if hit else None
            return None
        seen = 0
        for reads, ref in enumerate(refs):
            if reads >= budget:
                return f">{seen}"
            for idx, item in enumerate(_read_page(cow, ref).entries):
                if _layout.BucketEntry.from_dict(item).task_id == task_id:
                    return seen + idx
            seen += ref.entry_count
        return None

    def _scope_fences(self) -> project.ScopeFenceStore:
        return project.ScopeFenceStore(
            self._layout,
            project_id=self._pid(),
            storage=self._storage,
            locks=self._locks,
        )

    def _reclaim_on_conflict(
        self,
        owner_scope_key: kernel.ScopeKey,
        cursor: ReadyRebuildCursor,
        *,
        actor: kernel.VerifiedActor,
        code: str,
        message: str,
    ) -> ReadyRebuildStepResult:
        try:
            reclaimed = self._pub().reclaim_candidate(
                owner_scope_key,
                cursor.candidate.candidate_gen,
                actor=actor,
            )
        except kernel.ConflictError as exc:
            if exc.code == "candidate_in_use":
                reclaimed = False
            else:
                raise
        return ReadyRebuildStepResult(
            status="conflict",
            scope_key=owner_scope_key,
            cursor=None,
            candidate_reclaimed=reclaimed,
            conflict_code=code,
            conflict_message=message,
        )

    def _incomplete(
        self,
        owner_scope_key: kernel.ScopeKey,
        cursor: ReadyRebuildCursor,
        budget: kernel.WorkBudget,
    ) -> ReadyRebuildStepResult:
        return ReadyRebuildStepResult(
            status="incomplete",
            scope_key=owner_scope_key,
            cursor=cursor,
            exhaustion_reason=budget.snapshot().exhaustion_reason,
        )

    @staticmethod
    def _base_pending_rows(pending: Sequence[project.PendingTxIntent]) -> list[dict[str, Any]]:
        return [
            {
                "tx_id": it.tx_id.value,
                "entity_kind": it.entity_kind,
                "subject_id": it.subject_id,
                "min_source_rev": it.min_source_rev,
                "op_kind": it.op_kind,
            }
            for it in pending
        ]

    def _attach_pre_gather_revs(
        self,
        chunk: Sequence[Mapping[str, Any]],
        cache: dict[str, int | None],
        *,
        budget: kernel.WorkBudget,
    ) -> list[dict[str, Any]] | None:
        out: list[dict[str, Any]] = []
        for row in chunk:
            if row["entity_kind"] == "gather":
                msid = str(row["subject_id"])
                if msid not in cache:
                    g_res = _reserve_budget(budget, max_operations=1, max_bytes=_REBUILD_TASK_EST_BYTES)
                    if g_res is None:
                        return None
                    try:
                        slot = self._reader.read_gather_slot(kernel.MachineName(msid), ensure_durable=True)
                        cache[msid] = None if slot.rev is None else slot.rev.value
                        g_res.commit(actual_operations=1, actual_bytes=1)
                    finally:
                        if g_res.active:
                            g_res.release()
                out.append({**row, "pre_gather_rev": cache[msid]})
            else:
                out.append(dict(row))
        return out

    def _begin_rebuild_cursor(
        self,
        owner_scope_key: kernel.ScopeKey,
        owner: str,
        cow: cov.CowPageStore,
        *,
        budget: kernel.WorkBudget,
    ) -> ReadyRebuildCursor | None:
        fence_est = max(1, _measure_dir_record_bytes(self._layout.scope_dir(owner_scope_key)))
        res = _reserve_budget(budget, max_operations=1, max_bytes=max(fence_est, project.SCOPE_FENCE_MAX_BYTES))
        if res is None:
            return None
        try:
            ev = self._scope_fences().capture_scope_evidence((owner_scope_key,), ensure_durable=True)[0]
            res.commit(actual_operations=1, actual_bytes=max(fence_est, 1))
        finally:
            if res.active:
                res.release()

        group_epoch_digest: str | None = None
        group_rev: int | None = None
        worker_set_epoch: int | None = None
        if owner.startswith("group."):
            gname = kernel.GroupName(owner[6:])
            g_est = max(1, _measure_dir_record_bytes(self._layout.group_dir(gname)))
            g_res = _reserve_budget(budget, max_operations=1, max_bytes=max(g_est, _REBUILD_TASK_EST_BYTES))
            if g_res is None:
                return None
            try:
                grp = self._reader.read_group(gname, ensure_durable=True)
                if grp is not None:
                    group_epoch_digest = grp.group_epoch_digest.value
                    group_rev = grp.rev.value
                    worker_set_epoch = grp.worker_set_epoch
                g_res.commit(actual_operations=1, actual_bytes=max(g_est, 1))
            finally:
                if g_res.active:
                    g_res.release()

        cat_est = max(1, _measure_dir_record_bytes(self._layout.scope_dir(kernel.ScopeKey("ready:catalog"))))
        c_res = _reserve_budget(budget, max_operations=1, max_bytes=max(cat_est, _REBUILD_TASK_EST_BYTES))
        if c_res is None:
            return None
        try:
            catalog_rev = self._reader.read_scope_catalog(ensure_durable=True).rev.value
            c_res.commit(actual_operations=1, actual_bytes=max(cat_est, 1))
        finally:
            if c_res.active:
                c_res.release()

        target_rev = ev.rev + 1
        dsrc = {
            "scope": owner_scope_key.value,
            "prev_incarnation": None if ev.scope_incarnation is None else ev.scope_incarnation.value,
            "prev_rev": ev.rev,
            "group_epoch_digest": group_epoch_digest,
            "worker_set_epoch": worker_set_epoch,
        }
        inc = kernel.Incarnation(f"ready-{owner}-{_storage.canonical_json_digest(dsrc)[:24]}")
        cand = _cow_pages.CowCandidateBuilder(cow).begin(
            incarnation=inc,
            target_rev=target_rev,
            source_evidence_digest=ev.digest(),
            source_scope_rev=ev.rev,
        )
        cdir = _cow_pages.candidate_dir_rel(cand.candidate_gen)

        pending_count = 0
        pending_expect_pages = 0
        pending_init_written = 0
        init_phase: RebuildPhase = "scan"
        if ev.pending_count > 0:
            p_res = _reserve_budget(budget, max_operations=1, max_bytes=max(project.SCOPE_FENCE_MAX_BYTES, fence_est))
            if p_res is None:
                return None
            try:
                sf = self._scope_fences()
                snap = sf.read_scope_fence(owner_scope_key, ensure_durable=True)
                pending = () if snap is None else sf.iter_pending_intents(snap, ensure_durable=True)
                p_res.commit(actual_operations=1, actual_bytes=max(fence_est, 1))
            finally:
                if p_res.active:
                    p_res.release()
            pending_rows = self._base_pending_rows(pending)
            pending_count = len(pending_rows)
            exp_chunks = _pack_spill_rows(pending_rows)
            pending_expect_pages = len(exp_chunks)
            gather_rev_cache: dict[str, int | None] = {}
            for p_idx, p_chunk in enumerate(exp_chunks):
                enriched_chunk = self._attach_pre_gather_revs(p_chunk, gather_rev_cache, budget=budget)
                if enriched_chunk is None or not _write_candidate_json(
                    cow,
                    f"{cdir}/pending_expect_p{p_idx:04d}.json",
                    {"items": enriched_chunk},
                    budget=budget,
                    max_bytes=_layout.READY_PAGE_MAX_BYTES,
                ):
                    pending_init_written = p_idx
                    init_phase = "init_pending"
                    break
            else:
                pending_init_written = pending_expect_pages
                pending_subjects = sorted(
                    {
                        str(row["subject_id"])
                        for row in pending_rows
                        if row["entity_kind"] == "task"
                        or (row["entity_kind"] == "dependency" and row["op_kind"] == "dependency_wakeup")
                    }
                )
                if not _write_candidate_json(
                    cow,
                    f"{cdir}/pending_subjects.json",
                    {"subjects": pending_subjects},
                    budget=budget,
                    max_bytes=_REBUILD_PLAN_MAX_BYTES,
                ):
                    init_phase = "init_pending"

        return ReadyRebuildCursor(
            phase=init_phase,
            owner_key=owner,
            scope_evidence=ev,
            candidate=cand,
            pending_count=pending_count,
            pending_expect_pages=pending_expect_pages,
            pending_init_written=pending_init_written,
            group_epoch_digest=group_epoch_digest,
            group_rev=group_rev,
            worker_set_epoch=worker_set_epoch,
            catalog_rev=catalog_rev,
        )

    def _rebuild_step_init_pending(
        self,
        owner_scope_key: kernel.ScopeKey,
        cursor: ReadyRebuildCursor,
        cow: cov.CowPageStore,
        *,
        actor: kernel.VerifiedActor,
        budget: kernel.WorkBudget,
    ) -> ReadyRebuildStepResult:
        fence_est = max(1, _measure_dir_record_bytes(self._layout.scope_dir(owner_scope_key)))
        p_res = _reserve_budget(budget, max_operations=1, max_bytes=max(project.SCOPE_FENCE_MAX_BYTES, fence_est))
        if p_res is None:
            return self._incomplete(owner_scope_key, cursor, budget)
        try:
            sf = self._scope_fences()
            snap = sf.read_scope_fence(owner_scope_key, ensure_durable=True)
            if snap is None or snap.rev.value != cursor.scope_evidence.rev:
                p_res.commit(actual_operations=1, actual_bytes=max(fence_est, 1))
                return self._reclaim_on_conflict(
                    owner_scope_key,
                    cursor,
                    actor=actor,
                    code="scope_evidence_changed",
                    message=f"Scope fence {owner_scope_key.value!r} changed during init_pending; candidate reclaimed.",
                )
            pending = sf.iter_pending_intents(snap, ensure_durable=True)
            p_res.commit(actual_operations=1, actual_bytes=max(fence_est, 1))
        finally:
            if p_res.active:
                p_res.release()

        pending_rows = self._base_pending_rows(pending)
        exp_chunks = _pack_spill_rows(pending_rows)
        if len(exp_chunks) != cursor.pending_expect_pages or len(pending_rows) != cursor.pending_count:
            return self._reclaim_on_conflict(
                owner_scope_key,
                cursor,
                actor=actor,
                code="scope_evidence_changed",
                message=f"Pending intents changed for {owner_scope_key.value!r} during init_pending.",
            )
        cdir = _cow_pages.candidate_dir_rel(cursor.candidate.candidate_gen)
        written = cursor.pending_init_written
        gather_rev_cache: dict[str, int | None] = {}
        for p_idx in range(written, len(exp_chunks)):
            enriched_chunk = self._attach_pre_gather_revs(exp_chunks[p_idx], gather_rev_cache, budget=budget)
            if enriched_chunk is None or not _write_candidate_json(
                cow,
                f"{cdir}/pending_expect_p{p_idx:04d}.json",
                {"items": enriched_chunk},
                budget=budget,
                max_bytes=_layout.READY_PAGE_MAX_BYTES,
            ):
                return self._incomplete(
                    owner_scope_key,
                    replace(cursor, pending_init_written=p_idx),
                    budget,
                )
            written = p_idx + 1

        pending_subjects = sorted(
            {
                str(row["subject_id"])
                for row in pending_rows
                if row["entity_kind"] == "task"
                or (row["entity_kind"] == "dependency" and row["op_kind"] == "dependency_wakeup")
            }
        )
        if not _write_candidate_json(
            cow,
            f"{cdir}/pending_subjects.json",
            {"subjects": pending_subjects},
            budget=budget,
            max_bytes=_REBUILD_PLAN_MAX_BYTES,
        ):
            return self._incomplete(
                owner_scope_key,
                replace(cursor, pending_init_written=written),
                budget,
            )
        return self._incomplete(
            owner_scope_key,
            replace(cursor, phase="scan", pending_init_written=written),
            budget,
        )

    def _finish_scan_phase(self, cursor: ReadyRebuildCursor) -> ReadyRebuildCursor:
        active_runs = cursor.run_tail - cursor.run_head
        if active_runs >= 2:
            next_phase: RebuildPhase = "merge"
        elif active_runs == 1:
            next_phase = "emit"
        else:
            next_phase = "finalize"
        return replace(cursor, phase=next_phase, scan_done=True)

    @staticmethod
    def _read_pending_subjects(
        cow: cov.CowPageStore,
        cdir: str,
        pending_expect_pages: int,
        *,
        budget: kernel.WorkBudget,
    ) -> set[str] | None:
        pending_subjects: set[str] = set()
        if pending_expect_pages <= 0:
            return pending_subjects
        subjects_rel = f"{cdir}/pending_subjects.json"
        if (cow._base_dir / subjects_rel).exists():
            s_limit = min(
                _REBUILD_PLAN_MAX_BYTES,
                max(
                    4096,
                    _cow_pages._bounded_file_bytes(cow._base_dir / subjects_rel, cap=_REBUILD_PLAN_MAX_BYTES),
                ),
            )
            s_doc = _read_candidate_json(cow, subjects_rel, budget=budget, max_bytes=s_limit)
            if s_doc is None:
                return None
            for sid in s_doc.get("subjects", ()):
                pending_subjects.add(str(sid))
            return pending_subjects
        for p_idx in range(pending_expect_pages):
            p_rel = f"{cdir}/pending_expect_p{p_idx:04d}.json"
            p_limit = min(
                _layout.READY_PAGE_MAX_BYTES,
                max(
                    4096,
                    _cow_pages._bounded_file_bytes(cow._base_dir / p_rel, cap=_layout.READY_PAGE_MAX_BYTES),
                ),
            )
            p_doc = _read_candidate_json(cow, p_rel, budget=budget, max_bytes=p_limit)
            if p_doc is None:
                return None
            for item in p_doc.get("items", ()):
                if item["entity_kind"] == "task" or (
                    item["entity_kind"] == "dependency" and item["op_kind"] == "dependency_wakeup"
                ):
                    pending_subjects.add(str(item["subject_id"]))
        return pending_subjects

    def _rebuild_step_scan(
        self,
        owner_scope_key: kernel.ScopeKey,
        cursor: ReadyRebuildCursor,
        cow: cov.CowPageStore,
        *,
        actor: kernel.VerifiedActor,
        budget: kernel.WorkBudget,
        scan_batch_size: int | None,
    ) -> ReadyRebuildStepResult:
        if cursor.phase == "scan_tombstones":
            return self._rebuild_step_scan_tombstones(owner_scope_key, cursor, cow, budget=budget)
        if not self._layout.tasks_dir.is_dir():
            if cursor.dir_stamp is not None:
                return self._reclaim_on_conflict(
                    owner_scope_key,
                    cursor,
                    actor=actor,
                    code="tasks_dir_changed",
                    message="tasks directory disappeared during resumable Ready scan; candidate reclaimed.",
                )
            # Even if tasks_dir never existed, hand off tombstone-only pending subjects to scan_tombstones.
            if cursor.pending_expect_pages > 0:
                cdir = _cow_pages.candidate_dir_rel(cursor.candidate.candidate_gen)
                pending_subjects = self._read_pending_subjects(cow, cdir, cursor.pending_expect_pages, budget=budget)
                if pending_subjects is None:
                    return self._incomplete(owner_scope_key, cursor, budget)
                if pending_subjects:
                    return self._incomplete(owner_scope_key, replace(cursor, phase="scan_tombstones"), budget)
            return self._incomplete(owner_scope_key, self._finish_scan_phase(cursor), budget)

        cdir = _cow_pages.candidate_dir_rel(cursor.candidate.candidate_gen)
        subjects_rel = f"{cdir}/pending_subjects.json"
        has_compact_subjects = cursor.pending_expect_pages > 0 and (cow._base_dir / subjects_rel).exists()
        if cursor.pending_expect_pages == 0:
            pending_read_ops = 0
            pending_headroom = 0
        elif has_compact_subjects:
            pending_read_ops = 1
            pending_headroom = _cow_pages._bounded_file_bytes(cow._base_dir / subjects_rel, cap=_REBUILD_PLAN_MAX_BYTES)
        else:
            pending_read_ops = cursor.pending_expect_pages
            pending_headroom = sum(
                _cow_pages._bounded_file_bytes(
                    cow._base_dir / f"{cdir}/pending_expect_p{p_idx:04d}.json", cap=_layout.READY_PAGE_MAX_BYTES
                )
                for p_idx in range(cursor.pending_expect_pages)
            )
        snap = budget.snapshot()
        remaining_items = max(0, budget.policy.items_limit - snap.items_consumed)
        remaining_ops = max(0, budget.policy.operations_limit - (snap.operations_consumed + snap.operations_reserved))
        remaining_bytes = max(0, budget.policy.bytes_limit - (snap.bytes_consumed + snap.bytes_reserved))
        per_entry_bytes = _REBUILD_TASK_EST_BYTES * (2 if cursor.pending_expect_pages else 1)
        spill_headroom = _REBUILD_SPILL_MAX_BYTES + _REBUILD_SPILL_HEADER_RESERVE
        if (
            remaining_items == 0
            or remaining_ops < 4 + pending_read_ops
            or remaining_bytes < _REBUILD_DIR_SCAN_RESERVE_BYTES
        ):
            return self._incomplete(owner_scope_key, cursor, budget)
        op_cap = (remaining_ops - 4 - pending_read_ops) // (2 if cursor.pending_expect_pages else 1)
        byte_cap = max(
            1,
            (remaining_bytes - _REBUILD_DIR_SCAN_RESERVE_BYTES - spill_headroom - pending_headroom) // per_entry_bytes,
        )
        raw_limit = (
            min(64, remaining_items)
            if scan_batch_size is None
            else min(kernel.require_strict_int(scan_batch_size, "scan_batch_size", min_value=1), remaining_items)
        )
        req_limit = min(raw_limit, op_cap, byte_cap)
        if req_limit <= 0:
            return self._incomplete(owner_scope_key, cursor, budget)

        d_res = _reserve_budget(budget, max_operations=1, max_bytes=_REBUILD_DIR_SCAN_RESERVE_BYTES)
        if d_res is None:
            return self._incomplete(owner_scope_key, cursor, budget)
        try:
            try:
                page = _storage.scan_directory_resumable_page(
                    self._layout.tasks_dir,
                    limit=req_limit,
                    resume_cookie=cursor.dir_resume_cookie,
                    expected_stamp=_stamp_from_dict(cursor.dir_stamp),
                    suffix="",
                    select_dirs=True,
                    max_entries_inspected=max(req_limit * 4, 32),
                )
            except (FileNotFoundError, NotADirectoryError):
                d_res.commit(actual_operations=1, actual_bytes=1)
                if cursor.dir_stamp is not None:
                    return self._reclaim_on_conflict(
                        owner_scope_key,
                        cursor,
                        actor=actor,
                        code="tasks_dir_changed",
                        message="tasks directory disappeared during resumable Ready scan; candidate reclaimed.",
                    )
                return self._incomplete(owner_scope_key, self._finish_scan_phase(cursor), budget)
            d_res.commit(
                actual_operations=1, actual_bytes=min(_REBUILD_DIR_SCAN_RESERVE_BYTES, max(1, page.bytes_read))
            )
        finally:
            if d_res.active:
                d_res.release()

        if page.stamp_changed:
            return self._reclaim_on_conflict(
                owner_scope_key,
                cursor,
                actor=actor,
                code="tasks_dir_changed",
                message="tasks directory changed during resumable Ready scan; candidate reclaimed.",
            )

        pending_subjects = self._read_pending_subjects(cow, cdir, cursor.pending_expect_pages, budget=budget)
        if pending_subjects is None:
            return self._incomplete(owner_scope_key, cursor, budget)

        rows: list[dict[str, Any]] = []
        obs_updates: dict[str, dict[str, Any]] = {}
        seen_pending_sids: set[str] = set()
        items_to_charge = 0
        for entry_path in page.paths:
            name = entry_path.name
            try:
                tid = kernel.TaskId(name)
            except kernel.ValidationError:
                continue
            t_est = max(1, _measure_dir_record_bytes(entry_path))
            t_res = _reserve_budget(budget, max_operations=1, max_bytes=max(t_est, _REBUILD_TASK_EST_BYTES))
            if t_res is None:
                return self._incomplete(owner_scope_key, cursor, budget)
            try:
                task = self._reader.read_task(tid, ensure_durable=True)
                t_res.commit(actual_operations=1, actual_bytes=max(t_est, 1))
            finally:
                if t_res.active:
                    t_res.release()
            items_to_charge += 1
            if tid.value in pending_subjects:
                seen_pending_sids.add(tid.value)
                if task is not None and task.rev is not None:
                    obs_updates[tid.value] = {"kind": "task", "rev": task.rev.value}
                else:
                    tomb_est = max(1, _measure_dir_record_bytes(self._layout.tombstone_file(tid)))
                    tb_res = _reserve_budget(budget, max_operations=1, max_bytes=max(tomb_est, _REBUILD_TASK_EST_BYTES))
                    if tb_res is None:
                        return self._incomplete(owner_scope_key, cursor, budget)
                    try:
                        tomb = self._reader.read_task_tombstone(tid, ensure_durable=True)
                        tb_res.commit(actual_operations=1, actual_bytes=max(tomb_est, 1))
                    finally:
                        if tb_res.active:
                            tb_res.release()
                    if tomb is not None:
                        obs_updates[tid.value] = {"kind": "tombstone", "rev": tomb.final_task_rev.value}
            if task is not None:
                row = _ready_task_bucket_row(cursor.owner_key, owner_scope_key, task)
                if row is not None:
                    rows.append(row)

        # Store pending observations in dedicated r<id>_obs.json so r<id>_meta.json stays tiny (< 1 KiB)
        # and run_tail + dir_resume_cookie still advance atomically together.
        next_tail = cursor.run_tail
        obs_rows = [{"sid": sid, **data} for sid, data in sorted(obs_updates.items())]
        if rows or obs_rows:
            if rows:
                rows.sort(key=_row_sort_key)
            chunks = _pack_spill_rows(rows) if rows else []
            meta_doc: dict[str, Any] = {"page_count": len(chunks)}
            obs_doc: dict[str, Any] | None = {"pending_obs": obs_rows} if obs_rows else None
            est_spill_bytes = (
                sum(len(_storage.canonical_json_bytes({"rows": chunk})) for chunk in chunks)
                + len(_storage.canonical_json_bytes(meta_doc))
                + (len(_storage.canonical_json_bytes(obs_doc)) if obs_doc is not None else 0)
            )
            est_ops = len(chunks) + 1 + (1 if obs_doc is not None else 0)
            if not budget.can_admit(max_operations=est_ops, max_bytes=est_spill_bytes):
                return self._incomplete(owner_scope_key, cursor, budget)
            for p_idx, chunk in enumerate(chunks):
                if not _write_candidate_json(
                    cow,
                    _run_page_rel(cdir, next_tail, p_idx),
                    {"rows": chunk},
                    budget=budget,
                    max_bytes=_REBUILD_SPILL_MAX_BYTES,
                ):
                    return self._incomplete(owner_scope_key, cursor, budget)
            if obs_doc is not None:
                if not _write_candidate_json(
                    cow,
                    _run_obs_rel(cdir, next_tail),
                    obs_doc,
                    budget=budget,
                    max_bytes=_REBUILD_PLAN_MAX_BYTES,
                ):
                    return self._incomplete(owner_scope_key, cursor, budget)
            if not _write_candidate_json(
                cow,
                _run_meta_rel(cdir, next_tail),
                meta_doc,
                budget=budget,
                max_bytes=_REBUILD_SPILL_MAX_BYTES,
            ):
                return self._incomplete(owner_scope_key, cursor, budget)
            next_tail += 1

        # Charge semantic items after spill flush so items_limit == scan_batch_size still commits its run.
        for _ in range(items_to_charge):
            budget.consume_item()

        next_cur = replace(
            cursor,
            dir_stamp=_stamp_to_dict(page.stamp),
            dir_resume_cookie=page.next_cookie,
            run_tail=next_tail,
            pending_obs_pages=next_tail,
        )
        if page.is_complete:
            # Flush the final tasks_dir page FIRST and hand off tombstone reconciliation to scan_tombstones
            # so resuming tombstones can NEVER re-scan or duplicate live ready rows from the final page.
            if pending_subjects:
                next_cur = replace(next_cur, phase="scan_tombstones", tombstone_scan_idx=0)
            else:
                next_cur = self._finish_scan_phase(next_cur)
        return self._incomplete(owner_scope_key, next_cur, budget)

    def _rebuild_step_scan_tombstones(
        self,
        owner_scope_key: kernel.ScopeKey,
        cursor: ReadyRebuildCursor,
        cow: cov.CowPageStore,
        *,
        budget: kernel.WorkBudget,
    ) -> ReadyRebuildStepResult:
        cdir = _cow_pages.candidate_dir_rel(cursor.candidate.candidate_gen)
        pending_subjects = self._read_pending_subjects(cow, cdir, cursor.pending_expect_pages, budget=budget)
        if pending_subjects is None:
            return self._incomplete(owner_scope_key, cursor, budget)
        sorted_pending = sorted(pending_subjects)
        t_idx = cursor.tombstone_scan_idx
        obs_updates: dict[str, dict[str, Any]] = {}
        while t_idx < len(sorted_pending):
            msid = sorted_pending[t_idx]
            tid = kernel.TaskId(msid)
            tomb_path = self._layout.tombstone_file(tid)
            if not tomb_path.exists():
                t_idx += 1
                continue
            tomb_est = max(1, _measure_dir_record_bytes(tomb_path))
            # Reserve obs-flush write headroom (r<id>_obs.json + r<id>_meta.json) BEFORE reading each tombstone
            # so every turn that reads >= 1 tombstone can ALWAYS persist and advance tombstone_scan_idx.
            obs_flush_bytes = 256 + len(obs_updates) * 128 + 256
            if not budget.can_admit(
                max_operations=3,
                max_bytes=max(tomb_est, _REBUILD_TASK_EST_BYTES) + obs_flush_bytes,
            ):
                break
            tb_res = _reserve_budget(budget, max_operations=1, max_bytes=max(tomb_est, _REBUILD_TASK_EST_BYTES))
            if tb_res is None:
                break
            try:
                tomb = self._reader.read_task_tombstone(tid, ensure_durable=True)
                tb_res.commit(actual_operations=1, actual_bytes=max(tomb_est, 1))
            finally:
                if tb_res.active:
                    tb_res.release()
            if tomb is not None:
                obs_updates[tid.value] = {"kind": "tombstone", "rev": tomb.final_task_rev.value}
            t_idx += 1

        next_tail = cursor.run_tail
        if obs_updates:
            obs_rows = [{"sid": sid, **data} for sid, data in sorted(obs_updates.items())]
            if not _write_candidate_json(
                cow,
                _run_obs_rel(cdir, next_tail),
                {"pending_obs": obs_rows},
                budget=budget,
                max_bytes=_REBUILD_PLAN_MAX_BYTES,
            ):
                return self._incomplete(owner_scope_key, cursor, budget)
            if not _write_candidate_json(
                cow,
                _run_meta_rel(cdir, next_tail),
                {"page_count": 0},
                budget=budget,
                max_bytes=_REBUILD_SPILL_MAX_BYTES,
            ):
                return self._incomplete(owner_scope_key, cursor, budget)
            next_tail += 1

        next_cur = replace(
            cursor,
            run_tail=next_tail,
            pending_obs_pages=next_tail,
            tombstone_scan_idx=t_idx,
        )
        if t_idx >= len(sorted_pending):
            next_cur = self._finish_scan_phase(next_cur)
        return self._incomplete(owner_scope_key, next_cur, budget)

    def _rebuild_step_merge(
        self,
        owner_scope_key: kernel.ScopeKey,
        cursor: ReadyRebuildCursor,
        cow: cov.CowPageStore,
        *,
        budget: kernel.WorkBudget,
    ) -> ReadyRebuildStepResult:
        cdir = _cow_pages.candidate_dir_rel(cursor.candidate.candidate_gen)
        left_id, right_id, out_id = cursor.run_head, cursor.run_head + 1, cursor.run_tail
        l_meta = _read_candidate_json(
            cow, _run_meta_rel(cdir, left_id), budget=budget, max_bytes=_REBUILD_SPILL_MAX_BYTES
        )
        r_meta = _read_candidate_json(
            cow, _run_meta_rel(cdir, right_id), budget=budget, max_bytes=_REBUILD_SPILL_MAX_BYTES
        )
        if l_meta is None or r_meta is None:
            return self._incomplete(owner_scope_key, cursor, budget)
        l_pages = int(l_meta["page_count"])
        r_pages = int(r_meta["page_count"])

        lp, li = cursor.merge_left_page, cursor.merge_left_idx
        rp, ri = cursor.merge_right_page, cursor.merge_right_idx
        out_p = cursor.merge_out_page

        l_rows: list[dict[str, Any]] = []
        r_rows: list[dict[str, Any]] = []
        if lp < l_pages:
            l_doc = _read_candidate_json(
                cow, _run_page_rel(cdir, left_id, lp), budget=budget, max_bytes=cov.COW_PAGE_MAX_BYTES
            )
            if l_doc is None:
                return self._incomplete(owner_scope_key, cursor, budget)
            l_rows = list(l_doc.get("rows", ()))
        if rp < r_pages:
            r_doc = _read_candidate_json(
                cow, _run_page_rel(cdir, right_id, rp), budget=budget, max_bytes=cov.COW_PAGE_MAX_BYTES
            )
            if r_doc is None:
                return self._incomplete(owner_scope_key, cursor, budget)
            r_rows = list(r_doc.get("rows", ()))

        out_rows: list[dict[str, Any]] = []
        out_bytes = _REBUILD_SPILL_HEADER_RESERVE
        avail_write_bytes = _cow_pages.effective_remaining_bytes(budget)
        page_cap = min(_REBUILD_SPILL_MAX_BYTES, avail_write_bytes)
        while lp < l_pages or rp < r_pages:
            if lp < l_pages and li >= len(l_rows):
                lp += 1
                li = 0
                if lp < l_pages:
                    break
                continue
            if rp < r_pages and ri >= len(r_rows):
                rp += 1
                ri = 0
                if rp < r_pages:
                    break
                continue
            if lp < l_pages and rp < r_pages:
                take_left = _row_sort_key(l_rows[li]) <= _row_sort_key(r_rows[ri])
            elif lp < l_pages:
                take_left = True
            else:
                take_left = False
            cand = l_rows[li] if take_left else r_rows[ri]
            cbytes = len(_storage.canonical_json_bytes(cand)) + 2
            if out_rows and out_bytes + cbytes > page_cap:
                break
            out_rows.append(cand)
            out_bytes += cbytes
            if take_left:
                li += 1
            else:
                ri += 1

        if out_rows:
            out_encoded_len = len(_storage.canonical_json_bytes({"rows": out_rows}, record_type="ready_rebuild_stage"))
            if not budget.can_admit(max_operations=1, max_bytes=out_encoded_len):
                return self._incomplete(owner_scope_key, cursor, budget)
            if not _write_candidate_json(
                cow,
                _run_page_rel(cdir, out_id, out_p),
                {"rows": out_rows},
                budget=budget,
                max_bytes=_REBUILD_SPILL_MAX_BYTES,
            ):
                return self._incomplete(owner_scope_key, cursor, budget)
            out_p += 1

        if lp >= l_pages and rp >= r_pages:
            # Flush metadata in its own step once all output pages have been written.
            if out_rows:
                next_cur = replace(
                    cursor,
                    merge_left_page=lp,
                    merge_left_idx=li,
                    merge_right_page=rp,
                    merge_right_idx=ri,
                    merge_out_page=out_p,
                )
                return self._incomplete(owner_scope_key, next_cur, budget)
            if not _write_candidate_json(
                cow,
                _run_meta_rel(cdir, out_id),
                {"page_count": out_p},
                budget=budget,
                max_bytes=_REBUILD_SPILL_MAX_BYTES,
            ):
                return self._incomplete(owner_scope_key, cursor, budget)
            # Keep immutable spill files under candidates/<gen>/spill/ for crash safety; reclaimed on abort.
            next_head = cursor.run_head + 2
            next_tail = cursor.run_tail + 1
            next_phase: RebuildPhase = "merge" if (next_tail - next_head) >= 2 else "emit"
            next_cur = replace(
                cursor,
                phase=next_phase,
                run_head=next_head,
                run_tail=next_tail,
                merge_left_page=0,
                merge_left_idx=0,
                merge_right_page=0,
                merge_right_idx=0,
                merge_out_page=0,
            )
            return self._incomplete(owner_scope_key, next_cur, budget)

        next_cur = replace(
            cursor,
            merge_left_page=lp,
            merge_left_idx=li,
            merge_right_page=rp,
            merge_right_idx=ri,
            merge_out_page=out_p,
        )
        return self._incomplete(owner_scope_key, next_cur, budget)

    def _rebuild_step_emit(
        self,
        owner_scope_key: kernel.ScopeKey,
        cursor: ReadyRebuildCursor,
        cow: cov.CowPageStore,
        *,
        budget: kernel.WorkBudget,
    ) -> ReadyRebuildStepResult:
        cdir = _cow_pages.candidate_dir_rel(cursor.candidate.candidate_gen)
        # If a prior turn committed append_page but hit budget before writing bp_*.json, flush ONLY bp_*.json.
        if cursor.emit_slice_pending:
            assert cursor.emit_pending_meta is not None
            if not _write_candidate_json(
                cow,
                f"{cdir}/plan/bp_{cursor.emit_bucket_count:06d}.json",
                cursor.emit_pending_meta,
                budget=budget,
                max_bytes=_REBUILD_SPILL_MAX_BYTES,
            ):
                return self._incomplete(owner_scope_key, cursor, budget)
            next_cur = replace(
                cursor,
                phase="finalize" if cursor.emit_done else "emit",
                emit_bucket_count=cursor.emit_bucket_count + 1,
                emit_slice_pending=False,
                emit_pending_meta=None,
            )
            return self._incomplete(owner_scope_key, next_cur, budget)

        run_id = cursor.run_head
        meta = _read_candidate_json(cow, _run_meta_rel(cdir, run_id), budget=budget, max_bytes=_REBUILD_SPILL_MAX_BYTES)
        if meta is None:
            return self._incomplete(owner_scope_key, cursor, budget)
        total_pages = int(meta["page_count"])
        if cursor.emit_run_page == total_pages:
            return self._incomplete(
                owner_scope_key,
                replace(cursor, phase="finalize", emit_run_total_pages=total_pages, emit_done=True),
                budget,
            )
        if cursor.emit_run_page > total_pages:
            raise _err("corrupt_ready_rebuild_cursor", f"emit_run_page {cursor.emit_run_page} > {total_pages}.")

        cur_page = cursor.emit_run_page
        cur_idx = cursor.emit_run_idx
        page_doc = _read_candidate_json(
            cow, _run_page_rel(cdir, run_id, cur_page), budget=budget, max_bytes=_REBUILD_SPILL_MAX_BYTES
        )
        if page_doc is None:
            return self._incomplete(owner_scope_key, cursor, budget)
        rows = list(page_doc.get("rows", ()))

        # Advance past empty tail page safely.
        while cur_idx >= len(rows) and cur_page < total_pages:
            cur_page += 1
            cur_idx = 0
            if cur_page >= total_pages:
                return self._incomplete(
                    owner_scope_key, replace(cursor, phase="finalize", run_head=cursor.run_tail), budget
                )
            page_doc = _read_candidate_json(
                cow, _run_page_rel(cdir, run_id, cur_page), budget=budget, max_bytes=_REBUILD_SPILL_MAX_BYTES
            )
            if page_doc is None:
                return self._incomplete(owner_scope_key, cursor, budget)
            rows = list(page_doc.get("rows", ()))

        first_row = rows[cur_idx]
        bname = str(first_row["bucket_name"])
        addr = _layout.PersistedBucketAddress.from_dict(first_row["address"])
        sid = first_row["subset_id"]
        sub_machines = first_row["subset_machines"]
        entry_dicts: list[dict[str, Any]] = []
        est_bytes = _REBUILD_SPILL_HEADER_RESERVE + len(_storage.canonical_json_bytes([bname, 0, ""])) * 2

        # Gather contiguous rows for this bucket in O(M) incremental byte accounting.
        scan_p, scan_i = cur_page, cur_idx
        scan_rows = rows
        last_good_p, last_good_i = scan_p, scan_i
        while scan_p < total_pages:
            if scan_i >= len(scan_rows):
                snap = budget.snapshot()
                rem_ops = budget.policy.operations_limit - (snap.operations_consumed + snap.operations_reserved)
                rem_bytes = budget.policy.bytes_limit - (snap.bytes_consumed + snap.bytes_reserved)
                # Keep op AND byte headroom for append_page + bp_*.json write before reading ahead.
                if entry_dicts and (rem_ops < 3 or rem_bytes < _REBUILD_SPILL_MAX_BYTES + _layout.READY_PAGE_MAX_BYTES):
                    break
                scan_p += 1
                scan_i = 0
                if scan_p >= total_pages:
                    break
                nxt = _read_candidate_json(
                    cow, _run_page_rel(cdir, run_id, scan_p), budget=budget, max_bytes=_REBUILD_SPILL_MAX_BYTES
                )
                if nxt is None:
                    break
                scan_rows = list(nxt.get("rows", ()))
                continue
            r = scan_rows[scan_i]
            if str(r["bucket_name"]) != bname:
                break
            e_dict = dict(r["entry"])
            r_bytes = len(_storage.canonical_json_bytes(e_dict)) + 2
            if entry_dicts and (
                len(entry_dicts) >= _layout.READY_PAGE_MAX_ENTRIES
                or est_bytes + r_bytes + 512 > _layout.READY_PAGE_MAX_BYTES
            ):
                break
            entry_dicts.append(e_dict)
            est_bytes += r_bytes
            scan_i += 1
            last_good_p, last_good_i = scan_p, scan_i
            if len(entry_dicts) >= _layout.READY_PAGE_MAX_ENTRIES:
                break

        if not entry_dicts:
            return self._incomplete(owner_scope_key, cursor, budget)

        # Keep 3-tuple bounds on CoW candidate manifest for cross-bucket monotonic ordering;
        # _decode_manifest normalizes them back to canonical 2-tuple bounds for ReadySelector/readers.
        min_k = [bname, entry_dicts[0]["queue_rank"], entry_dicts[0]["task_id"]]
        max_k = [bname, entry_dicts[-1]["queue_rank"], entry_dicts[-1]["task_id"]]
        page_offset = cursor.candidate.pages_written
        step = _cow_pages.CowCandidateBuilder(cow).append_page(
            cursor.candidate,
            entries=entry_dicts,
            min_key=min_k,
            max_key=max_k,
            budget=budget,
            max_bytes=_layout.READY_PAGE_MAX_BYTES,
        )
        if not step.committed:
            return self._incomplete(owner_scope_key, cursor, budget)

        # Persist tiny immutable per-bucket slice record for resumable finalize.
        done = last_good_p >= total_pages or (last_good_p == total_pages - 1 and last_good_i >= len(scan_rows))
        next_run_page = total_pages if done else last_good_p
        next_run_idx = 0 if done else last_good_i
        bkt_rec = {
            "bucket_name": bname,
            "address": addr.to_dict(),
            "subset_id": sid,
            "subset_machines": sub_machines,
            "entry_count": len(entry_dicts),
            "page_offset": page_offset,
            "page_count": 1,
        }
        if not _write_candidate_json(
            cow,
            f"{cdir}/plan/bp_{cursor.emit_bucket_count:06d}.json",
            bkt_rec,
            budget=budget,
            max_bytes=_REBUILD_SPILL_MAX_BYTES,
        ):
            # Record pending slice metadata in cursor so next turn NEVER re-appends this page.
            pending_cur = replace(
                cursor,
                candidate=step.state,
                emit_run_page=next_run_page,
                emit_run_idx=next_run_idx,
                emit_run_total_pages=total_pages,
                emit_slice_pending=True,
                emit_pending_meta=bkt_rec,
                emit_done=done,
            )
            return self._incomplete(owner_scope_key, pending_cur, budget)

        next_cur = replace(
            cursor,
            phase="finalize" if done else "emit",
            candidate=step.state,
            emit_run_page=next_run_page,
            emit_run_idx=next_run_idx,
            emit_run_total_pages=total_pages,
            emit_bucket_count=cursor.emit_bucket_count + 1,
            emit_slice_pending=False,
            emit_pending_meta=None,
            emit_done=done,
        )
        return self._incomplete(owner_scope_key, next_cur, budget)

    def _rebuild_step_finalize(
        self,
        owner_scope_key: kernel.ScopeKey,
        cursor: ReadyRebuildCursor,
        cow: cov.CowPageStore,
        *,
        budget: kernel.WorkBudget,
        checkpoint_refs: int,
    ) -> ReadyRebuildStepResult:
        cdir = _cow_pages.candidate_dir_rel(cursor.candidate.candidate_gen)
        target_rev = cursor.candidate.target_rev
        # Verify EOF against the persisted final run metadata whenever any run exists (including empty finalize).
        if cursor.run_tail > 0 and cursor.finalize_slice_idx == 0:
            fin_meta = _read_candidate_json(
                cow, _run_meta_rel(cdir, cursor.run_head), budget=budget, max_bytes=_REBUILD_SPILL_MAX_BYTES
            )
            if fin_meta is None:
                return self._incomplete(owner_scope_key, cursor, budget)
            persisted_total = int(fin_meta["page_count"])
            if cursor.emit_bucket_count == 0 and persisted_total != 0:
                raise _err(
                    "corrupt_ready_rebuild_cursor",
                    f"finalize has emit_bucket_count=0 but final run has {persisted_total} pages.",
                )
            if cursor.emit_run_total_pages != persisted_total or cursor.emit_run_page != persisted_total:
                raise _err(
                    "corrupt_ready_rebuild_cursor",
                    f"finalize EOF mismatch: cursor=({cursor.emit_run_page}/{cursor.emit_run_total_pages}) "
                    f"!= persisted {persisted_total}.",
                )
        # Phase A fast-path: whenever all emitted bucket slices are folded and candidate pages
        # are not yet checkpointed into dir nodes, advance checkpointing directly without
        # reading cat_{N}.json or running _spill_map.
        if (
            cursor.finalize_slice_idx == cursor.emit_bucket_count
            and cursor.candidate.pages_checkpointed < cursor.candidate.pages_written
        ):
            rem_ops = max(1, _cow_pages.effective_remaining_ops(budget))
            avail_ops = max(1, rem_ops - 7)
            eff_ckpt = min(checkpoint_refs, avail_ops)
            builder = _cow_pages.CowCandidateBuilder(cow)
            current = cursor.candidate
            try:
                while current.pages_checkpointed < current.pages_written:
                    step = builder._checkpoint_next_dir_node(
                        current, chunk_size=eff_ckpt, budget=budget, max_bytes=_REBUILD_PLAN_MAX_BYTES
                    )
                    current = step.state
                    if step.exhausted_reason is not None:
                        break
            except cov.ProjectionUnavailableError as exc:
                if exc.reason is not None and exc.reason.code == cov.ProjectionReasonCode.BUDGET_EXHAUSTED.value:
                    return self._incomplete(owner_scope_key, replace(cursor, candidate=current), budget)
                raise
            return self._incomplete(owner_scope_key, replace(cursor, phase="finalize", candidate=current), budget)

        subsets: dict[str, list[str]] = {}
        spilled_subset_ids: set[str] = set()
        bucket_descs: dict[str, dict[str, Any]] = {}
        bucket_cat_refs: list[dict[str, Any]] = []
        subset_cat_refs: list[dict[str, Any]] = []

        spilled_cat_rel = f"{cdir}/plan/cat_{cursor.finalize_slice_idx:06d}_spilled.json"
        spilled_bkt_rel = f"{cdir}/plan/cat_{cursor.finalize_slice_idx:06d}_spilled_bkt.json"
        if cursor.finalize_slice_idx > 0:
            if cursor.finalize_slice_idx == cursor.emit_bucket_count and (cow._base_dir / spilled_cat_rel).exists():
                cat_rel = spilled_cat_rel
            elif cursor.finalize_slice_idx == cursor.emit_bucket_count and (cow._base_dir / spilled_bkt_rel).exists():
                cat_rel = spilled_bkt_rel
            else:
                cat_rel = f"{cdir}/plan/cat_{cursor.finalize_slice_idx:06d}.json"
            prev_cat = _read_candidate_json(
                cow,
                cat_rel,
                budget=budget,
                max_bytes=_REBUILD_PLAN_MAX_BYTES,
            )
            if prev_cat is None:
                return self._incomplete(owner_scope_key, cursor, budget)
            subsets = dict(prev_cat.get("subsets", {}))
            spilled_subset_ids = {str(s) for s in prev_cat.get("spilled_subset_ids", ())}
            bucket_descs = dict(prev_cat.get("buckets", {}))
            bucket_cat_refs = list(prev_cat.get("bucket_catalog_refs", ()))
            subset_cat_refs = list(prev_cat.get("subset_catalog_refs", ()))

        # Accumulate emitted bucket slices incrementally (resumable across turns).
        slice_idx = cursor.finalize_slice_idx
        loaded_any = False
        while slice_idx < cursor.emit_bucket_count:
            if not loaded_any:
                if not budget.can_admit(max_operations=2, max_bytes=1):
                    break
            else:
                cur_cat_bytes = len(
                    _storage.canonical_json_bytes(
                        {
                            "subsets": subsets,
                            "spilled_subset_ids": sorted(spilled_subset_ids),
                            "buckets": bucket_descs,
                            "bucket_catalog_refs": bucket_cat_refs,
                            "subset_catalog_refs": subset_cat_refs,
                        }
                    )
                )
                if not budget.can_admit(max_operations=4, max_bytes=cur_cat_bytes + 8192):
                    break
            rec = _read_candidate_json(
                cow, f"{cdir}/plan/bp_{slice_idx:06d}.json", budget=budget, max_bytes=_REBUILD_SPILL_MAX_BYTES
            )
            if rec is None:
                break
            bname = str(rec["bucket_name"])
            sid = rec["subset_id"]
            if sid is not None and sid not in subsets and sid not in spilled_subset_ids:
                if len(subsets) + len(spilled_subset_ids) >= _layout.MAX_SUBSETS_PER_OWNER:
                    raise _subset_err(cursor.owner_key)
                subsets[sid] = list(rec["subset_machines"])
            if bname not in bucket_descs:
                bucket_descs[bname] = {
                    "bucket_name": bname,
                    "address": rec["address"],
                    "revision": target_rev,
                    "entry_count": int(rec["entry_count"]),
                    "dead_prefix_count": 0,
                    "page_offset": int(rec["page_offset"]),
                    "page_count": int(rec["page_count"]),
                }
            else:
                bucket_descs[bname]["entry_count"] += int(rec["entry_count"])
                bucket_descs[bname]["page_count"] += int(rec["page_count"])
            slice_idx += 1
            loaded_any = True
            # Measure the FULL cat_payload (subsets + spilled_subset_ids + buckets + catalog refs)
            # against _CAT_SPILL_BYTES. Spill subsets mid-fold too (preferring subsets when > 12 KiB
            # so large subsets never cause 1-bucket spill churn or livelock under 96 KiB), and break
            # immediately after spilling so the shrunk cat_*.json is persisted right away.
            mid_cat_payload: dict[str, Any] = {
                "subsets": subsets,
                "buckets": bucket_descs,
            }
            if spilled_subset_ids:
                mid_cat_payload["spilled_subset_ids"] = sorted(spilled_subset_ids)
            if bucket_cat_refs:
                mid_cat_payload["bucket_catalog_refs"] = bucket_cat_refs
            if subset_cat_refs:
                mid_cat_payload["subset_catalog_refs"] = subset_cat_refs
            if len(_storage.canonical_json_bytes(mid_cat_payload)) > _CAT_SPILL_BYTES:
                subsets_large = bool(subsets) and len(_storage.canonical_json_bytes({"subsets": subsets})) > (
                    _CAT_SPILL_BYTES // 2
                )
                try:
                    if subsets_large or (subsets and len(bucket_descs) <= 1):
                        new_refs = _spill_map(
                            cow,
                            cursor.candidate.incarnation,
                            target_rev,
                            f"sub{slice_idx:04d}",
                            subsets,
                            rel_prefix=f"{cdir}/pages",
                            budget=budget,
                            max_page_bytes=_CAT_SPILL_BYTES,
                        )
                        subset_cat_refs.extend(new_refs)
                        spilled_subset_ids.update(subsets.keys())
                        subsets = {}
                        break
                    if len(bucket_descs) > 1:
                        completed = {k: v for k, v in bucket_descs.items() if k != bname}
                        new_refs = _spill_map(
                            cow,
                            cursor.candidate.incarnation,
                            target_rev,
                            f"bkt{slice_idx:04d}",
                            completed,
                            rel_prefix=f"{cdir}/pages",
                            budget=budget,
                            max_page_bytes=_CAT_SPILL_BYTES,
                        )
                        bucket_cat_refs.extend(new_refs)
                        bucket_descs = {bname: bucket_descs[bname]}
                        break
                except cov.ProjectionUnavailableError as exc:
                    if exc.reason is not None and exc.reason.code == cov.ProjectionReasonCode.BUDGET_EXHAUSTED.value:
                        return self._incomplete(owner_scope_key, cursor, budget)
                    raise

        if loaded_any:
            cat_payload: dict[str, Any] = {
                "subsets": dict(sorted(subsets.items())),
                "buckets": dict(sorted(bucket_descs.items())),
            }
            if spilled_subset_ids:
                cat_payload["spilled_subset_ids"] = sorted(spilled_subset_ids)
            if bucket_cat_refs:
                cat_payload["bucket_catalog_refs"] = bucket_cat_refs
            if subset_cat_refs:
                cat_payload["subset_catalog_refs"] = subset_cat_refs
            if not _write_candidate_json(
                cow,
                f"{cdir}/plan/cat_{slice_idx:06d}.json",
                cat_payload,
                budget=budget,
                max_bytes=_REBUILD_PLAN_MAX_BYTES,
            ):
                return self._incomplete(owner_scope_key, cursor, budget)
            cursor = replace(cursor, finalize_slice_idx=slice_idx)
        # Recompute spilled cat paths from updated finalize_slice_idx so falling through
        # after the final slice never writes an orphan cat_{OLD_IDX}_spilled_*.json.
        spilled_cat_rel = f"{cdir}/plan/cat_{cursor.finalize_slice_idx:06d}_spilled.json"
        spilled_bkt_rel = f"{cdir}/plan/cat_{cursor.finalize_slice_idx:06d}_spilled_bkt.json"
        if slice_idx < cursor.emit_bucket_count:
            return self._incomplete(owner_scope_key, replace(cursor, finalize_slice_idx=slice_idx), budget)

        extra: dict[str, Any] = {
            "owner_key": cursor.owner_key,
            "subsets": dict(sorted(subsets.items())),
            "buckets": dict(sorted(bucket_descs.items())),
            "deletion_floors": {},
        }
        if bucket_cat_refs:
            extra["bucket_catalog_refs"] = bucket_cat_refs
        if subset_cat_refs:
            extra["subset_catalog_refs"] = subset_cat_refs
        # Spill large catalogs using candidate-relative paths, extending any already-spilled catalog refs.
        cur_dir_index_bytes = 0
        if cursor.candidate.dirs_written > 0:
            dir_idx_rel = _cow_pages.CowCandidateBuilder(cow)._resolve_dir_index_rel(cursor.candidate)
            cur_dir_index_bytes = _cow_pages._bounded_file_bytes(
                cow._base_dir / dir_idx_rel, cap=cov.COW_MANIFEST_MAX_BYTES
            )
        did_spill = False
        spilled_kind: str | None = None
        for fld, ref_k, kind, acc in (
            ("buckets", "bucket_catalog_refs", "bkt", bucket_cat_refs),
            ("subsets", "subset_catalog_refs", "sub", subset_cat_refs),
        ):
            extra_bytes = len(_storage.canonical_json_bytes(extra))
            if extra[fld] and (
                extra_bytes > _CAT_SPILL_BYTES
                or (cur_dir_index_bytes > 0 and extra_bytes + cur_dir_index_bytes > 46_000)
            ):
                try:
                    new_refs = _spill_map(
                        cow,
                        cursor.candidate.incarnation,
                        target_rev,
                        kind,
                        extra[fld],
                        rel_prefix=f"{cdir}/pages",
                        budget=budget,
                        max_page_bytes=_CAT_SPILL_BYTES,
                    )
                    acc.extend(new_refs)
                    extra[ref_k] = list(acc)
                    extra[fld] = {}
                    did_spill = True
                    spilled_kind = kind
                    # Persist one spill step per turn so buckets + subsets never exceed 96 KiB together.
                    break
                except cov.ProjectionUnavailableError as exc:
                    if exc.reason is not None and exc.reason.code == cov.ProjectionReasonCode.BUDGET_EXHAUSTED.value:
                        return self._incomplete(owner_scope_key, cursor, budget)
                    raise
        if did_spill:
            extra_bytes_after = len(_storage.canonical_json_bytes(extra))
            still_needs_subset_spill = bool(extra["subsets"]) and (
                extra_bytes_after > _CAT_SPILL_BYTES
                or (cur_dir_index_bytes > 0 and extra_bytes_after + cur_dir_index_bytes > 46_000)
            )
            target_spilled_rel = (
                spilled_bkt_rel if (spilled_kind == "bkt" and still_needs_subset_spill) else spilled_cat_rel
            )
            compact_cat: dict[str, Any] = {
                "subsets": extra["subsets"],
                "buckets": extra["buckets"],
            }
            if spilled_kind == "sub":
                spilled_subset_ids.update(subsets.keys())
            if spilled_subset_ids:
                compact_cat["spilled_subset_ids"] = sorted(spilled_subset_ids)
            if bucket_cat_refs:
                compact_cat["bucket_catalog_refs"] = list(bucket_cat_refs)
            if subset_cat_refs:
                compact_cat["subset_catalog_refs"] = list(subset_cat_refs)
            if not _write_candidate_json(
                cow,
                target_spilled_rel,
                compact_cat,
                budget=budget,
                max_bytes=_REBUILD_PLAN_MAX_BYTES,
            ):
                return self._incomplete(owner_scope_key, cursor, budget)
            return self._incomplete(owner_scope_key, cursor, budget)

        # Reserve 7 ops for prev dir_index read, tail dir_node read, replay check, dir_node + dir_index writes.
        rem_ops = max(1, _cow_pages.effective_remaining_ops(budget))
        avail_ops = max(1, rem_ops - 7)
        eff_ckpt = min(checkpoint_refs, avail_ops)
        step = _cow_pages.CowCandidateBuilder(cow).finalize_manifest(
            cursor.candidate,
            extra_fields=extra,
            budget=budget,
            checkpoint_refs=eff_ckpt,
        )
        next_phase: RebuildPhase = "publish" if step.committed else "finalize"
        return self._incomplete(owner_scope_key, replace(cursor, phase=next_phase, candidate=step.state), budget)

    def _fold_pending_obs_step(
        self,
        owner_scope_key: kernel.ScopeKey,
        cursor: ReadyRebuildCursor,
        cow: cov.CowPageStore,
        *,
        budget: kernel.WorkBudget,
    ) -> ReadyRebuildStepResult:
        cdir = _cow_pages.candidate_dir_rel(cursor.candidate.candidate_gen)
        observed: dict[str, dict[str, Any]] = {}
        if cursor.pending_resolve_idx > 0:
            prev_doc = _read_candidate_json(
                cow,
                f"{cdir}/plan/pobs_{cursor.pending_resolve_idx:06d}.json",
                budget=budget,
                max_bytes=_REBUILD_PLAN_MAX_BYTES,
            )
            if prev_doc is None:
                return self._incomplete(owner_scope_key, cursor, budget)
            for rec in prev_doc.get("observed", ()):
                observed[str(rec["sid"])] = rec

        r_idx = cursor.pending_resolve_idx
        loaded_any = False
        while r_idx < cursor.pending_obs_pages:
            if not loaded_any:
                if not budget.can_admit(max_operations=2, max_bytes=1):
                    break
            else:
                cur_obs_bytes = len(
                    _storage.canonical_json_bytes({"observed": [observed[k] for k in sorted(observed)]})
                )
                if not budget.can_admit(max_operations=3, max_bytes=cur_obs_bytes + 8192):
                    break
            obs_rel = _run_obs_rel(cdir, r_idx)
            if (cow._base_dir / obs_rel).exists():
                obs_doc = _read_candidate_json(cow, obs_rel, budget=budget, max_bytes=_REBUILD_PLAN_MAX_BYTES)
                if obs_doc is None:
                    break
                for rec in obs_doc.get("pending_obs", ()):
                    observed[str(rec["sid"])] = rec
            else:
                meta_doc = _read_candidate_json(
                    cow, _run_meta_rel(cdir, r_idx), budget=budget, max_bytes=_REBUILD_SPILL_MAX_BYTES
                )
                if meta_doc is None:
                    break
                for rec in meta_doc.get("pending_obs", ()):
                    observed[str(rec["sid"])] = rec
            r_idx += 1
            loaded_any = True

        if loaded_any:
            obs_payload = {"observed": [observed[k] for k in sorted(observed)]}
            if not _write_candidate_json(
                cow,
                f"{cdir}/plan/pobs_{r_idx:06d}.json",
                obs_payload,
                budget=budget,
                max_bytes=_REBUILD_PLAN_MAX_BYTES,
            ):
                return self._incomplete(owner_scope_key, cursor, budget)
            return self._incomplete(owner_scope_key, replace(cursor, pending_resolve_idx=r_idx), budget)
        return self._incomplete(owner_scope_key, cursor, budget)

    @staticmethod
    def _read_tombstone_obs(
        cow: cov.CowPageStore,
        cdir: str,
        observed: dict[str, dict[str, Any]],
        *,
        budget: kernel.WorkBudget,
    ) -> bool:
        t_idx = 0
        while True:
            tomb_obs_rel = f"{cdir}/pending_obs_p{t_idx:04d}.json"
            if not (cow._base_dir / tomb_obs_rel).exists():
                return True
            tomb_doc = _read_candidate_json(cow, tomb_obs_rel, budget=budget, max_bytes=_layout.READY_PAGE_MAX_BYTES)
            if tomb_doc is None:
                return False
            for rec in tomb_doc.get("observed", ()):
                observed[str(rec["sid"])] = rec
            t_idx += 1

    def _is_group_intent_clearable(
        self,
        owner_group: str | None,
        sid: str,
        min_rev: int,
        cursor: ReadyRebuildCursor,
    ) -> bool:
        if owner_group is None or sid != owner_group:
            return False
        if cursor.group_rev is not None and cursor.group_rev >= min_rev:
            return True
        self._locks.assert_stack_empty()
        gname = kernel.GroupName(sid)
        with self._locks.shared(self._locks.schema_key(), blocking=False, create=False) as s_acq:
            if not s_acq.acquired:
                return False
            with self._locks.exclusive(self._locks.group_key(gname), blocking=False, create=True) as g_acq:
                if not g_acq.acquired:
                    return False
                grp = self._reader.read_group(gname, ensure_durable=True)
                # ONLY clear if proven unborn (grp is None or rev < min_rev). If concurrently committed
                # after cursor.group_rev, this candidate was built before min_rev and must NOT clear it.
                return grp is None or grp.rev.value < min_rev

    def _is_gather_intent_clearable(
        self,
        sid: str,
        min_rev: int,
        *,
        pre_gather_rev: int | None = None,
    ) -> bool:
        if pre_gather_rev is not None and pre_gather_rev >= min_rev:
            return True
        mname = kernel.MachineName(sid)
        self._locks.assert_stack_empty()
        with self._locks.shared(self._locks.schema_key(), blocking=False, create=False) as s_acq:
            if not s_acq.acquired:
                return False
            with self._locks.exclusive(self._locks.gather_key(mname), blocking=False, create=True) as g_acq:
                if not g_acq.acquired:
                    return False
                slot = self._reader.read_gather_slot(mname, ensure_durable=True)
                # ONLY clear if proven unborn (rev is None or rev < min_rev). If committed
                # after pre_gather_rev snapshot (post-scan), keep pending so stale rows stay unverified.
                return slot.rev is None or slot.rev.value < min_rev

    def _evaluate_pending_item_clearable(
        self,
        item: Mapping[str, Any],
        *,
        observed: Mapping[str, Mapping[str, Any]],
        owner_group: str | None,
        cursor: ReadyRebuildCursor,
    ) -> bool:
        ekind = item["entity_kind"]
        sid = str(item["subject_id"])
        min_rev = int(item["min_source_rev"])
        op_kind = str(item["op_kind"])
        if ekind == "task" or (ekind == "dependency" and op_kind == "dependency_wakeup"):
            rec = observed.get(sid)
            return rec is not None and int(rec["rev"]) >= min_rev
        if ekind == "submission":
            sm = self._reader.read_submission_manifest(kernel.OperationId(sid), ensure_durable=True)
            return sm is not None and sm.state in ("COMMITTED", "ABORTED")
        if ekind == "group":
            return self._is_group_intent_clearable(owner_group, sid, min_rev, cursor)
        if ekind == "gather":
            raw_pre = item.get("pre_gather_rev")
            pre_rev = int(raw_pre) if isinstance(raw_pre, int) and not isinstance(raw_pre, bool) else None
            return self._is_gather_intent_clearable(sid, min_rev, pre_gather_rev=pre_rev)
        if ekind == "catalog":
            return cursor.catalog_rev is not None and cursor.catalog_rev >= min_rev
        return False

    def _resolve_clear_ids_step(
        self,
        owner_scope_key: kernel.ScopeKey,
        cursor: ReadyRebuildCursor,
        cow: cov.CowPageStore,
        *,
        budget: kernel.WorkBudget,
    ) -> ReadyRebuildStepResult:
        cdir = _cow_pages.candidate_dir_rel(cursor.candidate.candidate_gen)
        observed: dict[str, dict[str, Any]] = {}
        if cursor.pending_resolve_idx > 0:
            pobs_doc = _read_candidate_json(
                cow,
                f"{cdir}/plan/pobs_{cursor.pending_resolve_idx:06d}.json",
                budget=budget,
                max_bytes=_REBUILD_PLAN_MAX_BYTES,
            )
            if pobs_doc is None:
                return self._incomplete(owner_scope_key, cursor, budget)
            for rec in pobs_doc.get("observed", ()):
                observed[str(rec["sid"])] = rec

        owner_group = cursor.owner_key[6:] if cursor.owner_key.startswith("group.") else None
        p_idx = cursor.pending_clear_idx
        while p_idx < cursor.pending_expect_pages:
            clear_page_rel = f"{cdir}/plan/clear_p{p_idx:04d}.json"
            # Idempotent crash-retry: if this immutable page already exists, advance past it.
            if (cow._base_dir / clear_page_rel).exists():
                p_idx += 1
                continue
            exp_rel = f"{cdir}/pending_expect_p{p_idx:04d}.json"
            exp_limit = min(
                _layout.READY_PAGE_MAX_BYTES,
                max(4096, _cow_pages._bounded_file_bytes(cow._base_dir / exp_rel, cap=_layout.READY_PAGE_MAX_BYTES)),
            )
            if not budget.can_admit(max_operations=2, max_bytes=exp_limit + 14_336):
                break
            exp_doc = _read_candidate_json(cow, exp_rel, budget=budget, max_bytes=exp_limit)
            if exp_doc is None:
                break
            page_clear_ids = [
                str(item["tx_id"])
                for item in exp_doc.get("items", ())
                if self._evaluate_pending_item_clearable(
                    item, observed=observed, owner_group=owner_group, cursor=cursor
                )
            ]
            if not _write_candidate_json(
                cow,
                clear_page_rel,
                {"tx_ids": page_clear_ids},
                budget=budget,
                max_bytes=_REBUILD_SPILL_MAX_BYTES,
            ):
                break
            p_idx += 1

        is_ready = p_idx >= cursor.pending_expect_pages
        return self._incomplete(
            owner_scope_key,
            replace(cursor, pending_clear_idx=p_idx, clear_ids_ready=is_ready),
            budget,
        )

    def _compute_candidate_clear_ids(
        self,
        cursor: ReadyRebuildCursor,
        cow: cov.CowPageStore,
        *,
        budget: kernel.WorkBudget,
    ) -> tuple[kernel.TxId, ...] | None:
        if cursor.pending_count == 0:
            return ()
        cdir = _cow_pages.candidate_dir_rel(cursor.candidate.candidate_gen)
        observed: dict[str, dict[str, Any]] = {}
        if cursor.pending_resolve_idx > 0:
            pobs_doc = _read_candidate_json(
                cow,
                f"{cdir}/plan/pobs_{cursor.pending_resolve_idx:06d}.json",
                budget=budget,
                max_bytes=_REBUILD_PLAN_MAX_BYTES,
            )
            if pobs_doc is None:
                return None
            for rec in pobs_doc.get("observed", ()):
                observed[str(rec["sid"])] = rec
        # Also include any tombstone-only observations written when tasks_dir never existed.
        if not self._read_tombstone_obs(cow, cdir, observed, budget=budget):
            return None

        clear_ids: list[kernel.TxId] = []
        owner_group = cursor.owner_key[6:] if cursor.owner_key.startswith("group.") else None
        for p_idx in range(cursor.pending_expect_pages):
            exp_rel = f"{cdir}/pending_expect_p{p_idx:04d}.json"
            exp_limit = min(
                _layout.READY_PAGE_MAX_BYTES,
                max(4096, _cow_pages._bounded_file_bytes(cow._base_dir / exp_rel, cap=_layout.READY_PAGE_MAX_BYTES)),
            )
            exp_doc = _read_candidate_json(cow, exp_rel, budget=budget, max_bytes=exp_limit)
            if exp_doc is None:
                return None
            for item in exp_doc.get("items", ()):
                if self._evaluate_pending_item_clearable(
                    item, observed=observed, owner_group=owner_group, cursor=cursor
                ):
                    clear_ids.append(kernel.TxId(item["tx_id"]))
        return tuple(clear_ids)

    def _rebuild_step_publish(
        self,
        owner_scope_key: kernel.ScopeKey,
        cursor: ReadyRebuildCursor,
        cow: cov.CowPageStore,
        *,
        actor: kernel.VerifiedActor,
        budget: kernel.WorkBudget,
        updated_at: datetime | str | None,
    ) -> ReadyRebuildStepResult:
        if cursor.pending_count == 0:
            clear_ids: tuple[kernel.TxId, ...] = ()
        elif cursor.pending_resolve_idx < cursor.pending_obs_pages:
            return self._fold_pending_obs_step(owner_scope_key, cursor, cow, budget=budget)
        elif not cursor.clear_ids_ready:
            return self._resolve_clear_ids_step(owner_scope_key, cursor, cow, budget=budget)
        else:
            cdir = _cow_pages.candidate_dir_rel(cursor.candidate.candidate_gen)
            collected: list[kernel.TxId] = []
            for p_idx in range(cursor.pending_expect_pages):
                clear_doc = _read_candidate_json(
                    cow,
                    f"{cdir}/plan/clear_p{p_idx:04d}.json",
                    budget=budget,
                    max_bytes=_REBUILD_SPILL_MAX_BYTES,
                )
                if clear_doc is None:
                    return self._incomplete(owner_scope_key, cursor, budget)
                for tx in clear_doc.get("tx_ids", ()):
                    collected.append(kernel.TxId(str(tx)))
            clear_ids = tuple(collected)

        ev = cursor.scope_evidence
        cov_rev = 1 if not ev.exists else (ev.rev + 1 if len(clear_ids) == cursor.pending_count else ev.covered_rev)

        try:
            if cursor.owner_key.startswith("group."):
                gname = kernel.GroupName(cursor.owner_key[6:])
                # Hold 10(SH) -> 40(EX) across publish_candidate_rebuild (which skips re-acquiring 10).
                with self._locks.shared(self._locks.schema_key(), create=False) as s_acq:
                    if not s_acq.acquired:
                        raise kernel.ConflictError(
                            "schema_lock_unavailable", f"SCHEMA lock unavailable: {s_acq.reason}"
                        )
                    with self._locks.exclusive(self._locks.group_key(gname), create=True) as g_acq:
                        if not g_acq.acquired:
                            return self._reclaim_on_conflict(
                                owner_scope_key,
                                cursor,
                                actor=actor,
                                code="group_epoch_changed",
                                message=f"Group lock unavailable for {cursor.owner_key!r}; candidate reclaimed.",
                            )
                        grp = self._reader.read_group(gname, ensure_durable=True)
                        live_epoch = None if grp is None else grp.group_epoch_digest.value
                        live_ws_epoch = None if grp is None else grp.worker_set_epoch
                        if live_epoch != cursor.group_epoch_digest or live_ws_epoch != cursor.worker_set_epoch:
                            return self._reclaim_on_conflict(
                                owner_scope_key,
                                cursor,
                                actor=actor,
                                code="group_epoch_changed",
                                message=f"Group epoch changed for {cursor.owner_key!r}; candidate reclaimed.",
                            )
                        domain_meta = {} if live_epoch is None else {"group_epoch_digest": live_epoch}
                        rebuild_result = self._pub().publish_candidate_rebuild(
                            owner_scope_key,
                            cursor.candidate,
                            expected_evidence=ev,
                            covered_rev=cov_rev,
                            clear_tx_ids=clear_ids,
                            domain_meta=domain_meta,
                            actor=actor,
                            budget=budget,
                            updated_at=updated_at,
                        )
            else:
                rebuild_result = self._pub().publish_candidate_rebuild(
                    owner_scope_key,
                    cursor.candidate,
                    expected_evidence=ev,
                    covered_rev=cov_rev,
                    clear_tx_ids=clear_ids,
                    domain_meta=None,
                    actor=actor,
                    budget=budget,
                    updated_at=updated_at,
                )
        except cov.ProjectionUnavailableError as exc:
            if exc.reason is not None and exc.reason.code == cov.ProjectionReasonCode.BUDGET_EXHAUSTED.value:
                return self._incomplete(owner_scope_key, cursor, budget)
            raise
        except kernel.ConflictError as exc:
            if exc.code == "candidate_in_use":
                return ReadyRebuildStepResult(
                    status="conflict",
                    scope_key=owner_scope_key,
                    cursor=None,
                    candidate_reclaimed=False,
                    conflict_code=exc.code,
                    conflict_message=str(exc),
                )
            return self._reclaim_on_conflict(
                owner_scope_key,
                cursor,
                actor=actor,
                code=exc.code,
                message=str(exc),
            )

        return ReadyRebuildStepResult(
            status="complete",
            scope_key=owner_scope_key,
            cursor=None,
            rebuild_result=rebuild_result,
        )

    def rebuild_owner_step(
        self,
        owner_scope_key: kernel.ScopeKey,
        *,
        actor: kernel.VerifiedActor,
        budget: kernel.WorkBudget,
        cursor: ReadyRebuildCursor | Mapping[str, Any] | None = None,
        scan_batch_size: int | None = None,
        checkpoint_refs: int = _cow_pages.COW_CANDIDATE_CHECKPOINT_REFS,
        updated_at: datetime | str | None = None,
    ) -> ReadyRebuildStepResult:
        """Advance a resumable, invisible-candidate rebuild of one Ready owner under ``budget``."""
        owner = _layout.owner_key_from_scope_key(owner_scope_key)
        if not isinstance(budget, kernel.WorkBudget):
            raise kernel.ValidationError("invalid_work_budget", "budget must be a WorkBudget.")
        if budget.policy.operations_limit < MIN_REBUILD_STEP_OPS:
            raise kernel.ValidationError(
                "budget_too_small",
                f"operations_limit ({budget.policy.operations_limit}) must be >= {MIN_REBUILD_STEP_OPS}.",
            )
        cow = self._cow(owner_scope_key)

        if cursor is None:
            cur = self._begin_rebuild_cursor(owner_scope_key, owner, cow, budget=budget)
            if cur is None:
                return ReadyRebuildStepResult(
                    status="incomplete",
                    scope_key=owner_scope_key,
                    cursor=None,
                    exhaustion_reason=budget.snapshot().exhaustion_reason,
                )
        elif type(cursor) is ReadyRebuildCursor:
            cur = cursor
        else:
            cur = ReadyRebuildCursor.from_dict(cursor)

        if cur.owner_key != owner or cur.scope_evidence.scope_key != owner_scope_key:
            raise kernel.ValidationError(
                "rebuild_cursor_scope_mismatch",
                f"Cursor owner {cur.owner_key!r} does not match {owner!r}.",
            )

        if cur.phase == "init_pending":
            return self._rebuild_step_init_pending(owner_scope_key, cur, cow, actor=actor, budget=budget)
        if cur.phase == "scan":
            return self._rebuild_step_scan(
                owner_scope_key, cur, cow, actor=actor, budget=budget, scan_batch_size=scan_batch_size
            )
        if cur.phase == "scan_tombstones":
            return self._rebuild_step_scan_tombstones(owner_scope_key, cur, cow, budget=budget)
        if cur.phase == "merge":
            return self._rebuild_step_merge(owner_scope_key, cur, cow, budget=budget)
        if cur.phase == "emit":
            return self._rebuild_step_emit(owner_scope_key, cur, cow, budget=budget)
        if cur.phase == "finalize":
            return self._rebuild_step_finalize(
                owner_scope_key, cur, cow, budget=budget, checkpoint_refs=checkpoint_refs
            )
        return self._rebuild_step_publish(owner_scope_key, cur, cow, actor=actor, budget=budget, updated_at=updated_at)

    def rebuild_owner(
        self, owner_scope_key: kernel.ScopeKey, *, actor: kernel.VerifiedActor, updated_at: datetime | str | None = None
    ) -> cov.RebuildResult:
        """Deterministically rebuild one owner's ready buckets from authoritative queued, unpaused tasks."""
        owner, pub = _layout.owner_key_from_scope_key(owner_scope_key), self._pub()
        fence = self._reader.read_scope_fence(owner_scope_key, ensure_durable=True)
        pending = () if fence is None else pub.read_all_pending_intents(fence, ensure_durable=True)
        pre_gather_revs: dict[str, int | None] = {}
        for it in pending:
            if it.entity_kind == "gather" and it.subject_id not in pre_gather_revs:
                slot = self._reader.read_gather_slot(kernel.MachineName(it.subject_id), ensure_durable=True)
                pre_gather_revs[it.subject_id] = None if slot.rev is None else slot.rev.value
        subsets, grouped, revs = {}, {}, {}
        for task in self._iter_tasks():
            rev = 0 if task.rev is None else task.rev.value
            revs[task.task_id.value] = rev
            row = _ready_task_bucket_row(owner, owner_scope_key, task)
            if row is None:
                continue
            sid = row["subset_id"]
            if sid is not None and sid not in subsets:
                if len(subsets) >= _layout.MAX_SUBSETS_PER_OWNER:
                    raise _subset_err(owner)
                subsets[sid] = tuple(row["subset_machines"])
            addr = _layout.PersistedBucketAddress.from_dict(row["address"])
            entry = _layout.BucketEntry.from_dict(row["entry"])
            grouped.setdefault(addr.bucket_name, (addr, []))[1].append(entry)
        bkt_d = {
            b: [e.to_dict() for e in sorted(es, key=lambda x: x.sort_key)] for b, (_, es) in sorted(grouped.items())
        }
        dsrc = {
            "scope": owner_scope_key.value,
            "prev_incarnation": fence.scope_incarnation.value if fence else None,
            "prev_rev": fence.rev.value if fence else 0,
            "subsets": {k: list(v) for k, v in sorted(subsets.items())},
            "buckets": bkt_d,
        }
        inc = kernel.Incarnation(f"ready-{owner}-{_storage.canonical_json_digest(dsrc)[:24]}")
        grp = (
            self._reader.read_group(kernel.GroupName(owner[6:]), ensure_durable=True)
            if owner.startswith("group.")
            else None
        )
        meta = None if grp is None else {"group_epoch_digest": grp.group_epoch_digest.value}
        clear_ids = tuple(
            it.tx_id
            for it in pending
            if (
                self._is_gather_intent_clearable(
                    it.subject_id,
                    it.min_source_rev,
                    pre_gather_rev=pre_gather_revs.get(it.subject_id),
                )
                if it.entity_kind == "gather"
                else _clearable(self._reader, it, revs)
            )
        )
        exp_rev = kernel.ExpectedRevision(kernel.Revision(0) if fence is None else fence.rev)
        cov_rev = 1 if fence is None else (fence.rev.value + 1 if len(clear_ids) == len(pending) else fence.covered_rev)
        vr = fence.view_root if fence and fence.view_root and "/m" in fence.view_root else ""
        tail = vr.rsplit("/m", 1)[-1].split(".", 1)[0] if vr else ""
        m_rev = 1 if fence is None else max(fence.rev.value + 1, (int(tail) if tail.isdigit() else 0) + 1)

        def _write(cow: cov.CowPageStore, t_inc: kernel.Incarnation) -> tuple[str, kernel.Digest]:
            bkts = {
                b: _layout.write_bucket_pages(cow, t_inc.value, a, m_rev, es) for b, (a, es) in sorted(grouped.items())
            }
            return _write_manifest(cow, owner, t_inc.value, m_rev, subsets, bkts, {})

        return pub.commit_rebuild(
            owner_scope_key,
            inc,
            expected_rev=exp_rev,
            covered_rev=cov_rev,
            clear_tx_ids=clear_ids,
            domain_meta=meta,
            actor=actor,
            updated_at=updated_at,
            rebuild_writer=_write,
        )

    def check_health_readonly(self, owner_scope_key: kernel.ScopeKey) -> ReadyOwnerHealth:
        """Zero-write health verification for one ready owner scope (``read_only_guard()`` safe)."""
        _layout.owner_key_from_scope_key(owner_scope_key)
        verifier = self._verifier_obj()
        status, v_before, dirty = verifier.capture_vector("ready", (owner_scope_key,), include_catalog=True)
        if status != cov.CoverageStatus.VERIFIED or v_before is None:
            ref = cov.ProjectionReasonCode.INDEX_UNAVAILABLE.to_ref()
            env = (
                verifier.finalize_proof(v_before).envelope
                if v_before
                else cov.CoverageEnvelope(cov.CoverageState.UNVERIFIED, kernel.ProofVerdict.UNVERIFIED, ref, dirty)
            )
            return ReadyOwnerHealth(owner_scope_key, False, 0, 0, env)
        entry, vr = v_before.entries[0], v_before.entries[0].view_root
        try:
            vd = entry.view_root_digest
            manifest = self.read_owner_manifest(owner_scope_key, view_root=vr, view_root_digest=vd) if vr else None
            b_cnt, e_cnt = (0 if manifest is None else len(manifest.buckets)), 0
            for bname, meta in () if manifest is None else manifest.buckets.items():
                counted = sum(1 for _ in self.iter_bucket_entries(owner_scope_key, bname, manifest=manifest))
                if counted != meta.entry_count:
                    raise _err("corrupt_ready_bucket_count", f"{bname}: {counted} != {meta.entry_count}.")
                e_cnt += counted
        except _PASSTHROUGH:
            raise
        except _READ_ERRORS as exc:
            corrupt = isinstance(exc, _CORRUPT)
            code = cov.ProjectionReasonCode.DIGEST_MISMATCH if corrupt else cov.ProjectionReasonCode.INDEX_UNAVAILABLE
            verdict = kernel.ProofVerdict.CORRUPT if corrupt else kernel.ProofVerdict.UNVERIFIED
            ref = (getattr(exc, "reason", None) or code.to_ref()) if corrupt else code.to_ref()
            env = cov.CoverageEnvelope(cov.CoverageState.UNVERIFIED, verdict, ref, (owner_scope_key,))
            return ReadyOwnerHealth(owner_scope_key, False, 0, 0, env)
        chk = verifier.finalize_proof(v_before)
        ok = chk.verdict is kernel.ProofVerdict.VERIFIED
        return ReadyOwnerHealth(owner_scope_key, ok, b_cnt, e_cnt, chk.envelope)


__all__ = (
    "ReadyIndex",
    "ReadyOwnerHealth",
    "ReadyOwnerManifest",
    "ReadyRebuildCursor",
    "ReadyRebuildStepResult",
)
