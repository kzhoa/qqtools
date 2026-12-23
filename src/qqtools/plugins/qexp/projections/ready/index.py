"""Per-owner ready-bucket index backed by immutable CoW pages."""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

from ... import kernel, project
from ... import storage as _storage
from .. import coverage as cov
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
_CAT_SPILL_BYTES: Final[int] = 44_000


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


def _spill_map(cow: cov.CowPageStore, inc: str, rev: int, kind: str, items: Mapping[str, Any]) -> list[dict[str, Any]]:
    chunks, cbytes = [], 0
    for key, val in sorted(items.items()):
        row = {"key": key, "value": val}
        rbytes = len(_storage.canonical_json_bytes(row)) + 1
        if chunks and cbytes + rbytes + 768 <= cov.COW_PAGE_MAX_BYTES:
            chunks[-1].append(row)
            cbytes += rbytes
        else:
            chunks, cbytes = [*chunks, [row]], rbytes
    out = []
    for i, c in enumerate(chunks):
        dig = _storage.canonical_json_digest((inc, kind, rev, i, c))[:8]
        rel = f"pages/cat.{kind}.p{i:04d}.r{rev:010d}.{dig}.json"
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
            ).to_dict()
        )
    return out


def _load_spilled(cow: cov.CowPageStore, raw_refs: object) -> dict[str, Any]:
    if type(raw_refs) not in (list, tuple):
        raise _err("corrupt_ready_manifest", "catalog refs must be a JSON array.")
    out: dict[str, Any] = {}
    for item in raw_refs:
        env = _read_page(cow, cov.CowPageRef.from_dict(item), cov.COW_PAGE_MAX_BYTES)
        out.update((str(row["key"]), row["value"]) for row in env.entries)
    return out


def _decode_manifest(
    cow: cov.CowPageStore, raw: Mapping[str, Any], scope: kernel.ScopeKey, owner: str
) -> ReadyOwnerManifest:
    r_sub, r_bkt, r_flr = raw.get("subsets"), raw.get("buckets"), raw.get("deletion_floors")
    if raw.get("owner_key") != owner or not all(isinstance(x, Mapping) for x in (r_sub, r_bkt, r_flr)):
        raise _err("corrupt_ready_manifest", f"Invalid manifest header for {owner!r}.")
    r_bkt = {**_load_spilled(cow, raw["bucket_catalog_refs"]), **r_bkt} if "bucket_catalog_refs" in raw else r_bkt
    r_sub = {**_load_spilled(cow, raw["subset_catalog_refs"]), **r_sub} if "subset_catalog_refs" in raw else r_sub
    r_flr = {**_load_spilled(cow, raw["deletion_floor_refs"]), **r_flr} if "deletion_floor_refs" in raw else r_flr
    if len(r_sub) > _layout.MAX_SUBSETS_PER_OWNER:
        raise _subset_err(owner)
    all_refs, subsets, buckets = cow.iter_manifest_page_refs(raw), {}, {}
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
            refs, addr = all_refs[off : off + cnt], _layout.PersistedBucketAddress.from_dict(p["address"])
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
        p = _storage.require_mapping_exact_keys(d.payload, _UPSERT_KEYS, optional={"machines"}, record_type="ready")
    except _storage.StrictJsonError as exc:
        raise kernel.ValidationError("invalid_ready_delta_payload", str(exc)) from exc
    e = _layout.BucketEntry(
        p["queue_rank"], kernel.TaskId(p["task_id"]), p["ready_generation"], p["source_task_rev"], p["tombstone_bit"]
    )
    if p["task_id"] != d.entity_id or e.monotonic_key != d.monotonic_key:
        raise kernel.ValidationError("delta_target_mismatch", "Delta entity/monotonic key disagrees with payload.")
    return _layout.PersistedBucketAddress(owner, p["eligibility_key"], p["lane"], p["width"]), e, p.get("machines")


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


def _clearable(r: project.ProjectTruthReader, it: project.PendingTxIntent, revs: Mapping[str, int]) -> bool:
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
    if it.entity_kind == "group":
        g = r.read_group(kernel.GroupName(sid), ensure_durable=True)
        return g is not None and g.rev.value >= it.min_source_rev
    return it.entity_kind == "catalog" and r.read_scope_catalog(ensure_durable=True).rev.value >= it.min_source_rev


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
            self._project_id = self._reader.read_project_identity().project_id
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

    def _cow(self, scope: kernel.ScopeKey) -> cov.CowPageStore:
        d = _layout.ready_owner_dir(self._layout, _layout.owner_key_from_scope_key(scope))
        return cov.CowPageStore(d, project_id=self._pid(), domain="ready", scope_key=scope, storage=self._storage)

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
    ) -> ReadyOwnerManifest | None:
        """Zero-write read of an owner's immutable manifest (``read_only_guard()`` safe)."""
        owner = _layout.owner_key_from_scope_key(owner_scope_key)
        if view_root is None:
            fence = self._reader.read_scope_fence(owner_scope_key, ensure_durable=False)
            if fence is None or fence.view_root is None:
                return None
            view_root, view_root_digest = fence.view_root, (view_root_digest or fence.view_root_digest)
        cow = self._cow(owner_scope_key)
        raw = cow.read_manifest(view_root, expected_digest=view_root_digest)
        return _decode_manifest(cow, raw, owner_scope_key, owner)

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
                if key < (int(ref.min_key[0]), str(ref.min_key[1])):
                    hi = mid - 1
                elif key > (int(ref.max_key[0]), str(ref.max_key[1])):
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

    def rebuild_owner(
        self, owner_scope_key: kernel.ScopeKey, *, actor: kernel.VerifiedActor, updated_at: datetime | str | None = None
    ) -> cov.RebuildResult:
        """Deterministically rebuild one owner's ready buckets from authoritative queued, unpaused tasks."""
        owner, pub = _layout.owner_key_from_scope_key(owner_scope_key), self._pub()
        fence = self._reader.read_scope_fence(owner_scope_key, ensure_durable=True)
        subsets, grouped, revs = {}, {}, {}
        for task in self._iter_tasks():
            rev = 0 if task.rev is None else task.rev.value
            revs[task.task_id.value] = rev
            c = task.control
            if task.phase != "queued" or task.scheduling.paused or c.cancellation_requested_at or c.terminate_running:
                continue
            if project.ready_owner_scope_key(task.placement, group_name=task.group_name) != owner_scope_key:
                continue
            machines = None if task.placement.mode is kernel.PlacementMode.GROUP else task.placement.machines
            elig, sid, ordered = _layout.eligibility_key_for_machines(machines)
            if sid is not None and sid not in subsets:
                if len(subsets) >= _layout.MAX_SUBSETS_PER_OWNER:
                    raise _subset_err(owner)
                subsets[sid] = ordered
            lane, spec = task.spec_ref.lane.value, task.spec_ref
            width = spec.requested_gpus if lane == "gpu" else (spec.requested_cpus or 0)
            addr = _layout.PersistedBucketAddress(owner, elig, lane, width)
            entry = _layout.BucketEntry(task.scheduling.queue_rank, task.task_id, task.scheduling.ready_generation, rev)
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
        pending = () if fence is None else pub.read_all_pending_intents(fence, ensure_durable=True)
        clear_ids = tuple(it.tx_id for it in pending if _clearable(self._reader, it, revs))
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


__all__ = ("ReadyIndex", "ReadyOwnerHealth", "ReadyOwnerManifest")
