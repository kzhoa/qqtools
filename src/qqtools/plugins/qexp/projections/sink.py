"""Post-commit ``ProjectionSink`` fan-out to Ready, Observation, and Dependency indexes."""

from __future__ import annotations

import hashlib
import logging
import threading
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Final

from .. import kernel, project
from .. import storage as _storage
from . import coverage as _cov
from . import dependencies as _dep
from . import observation as _obs
from . import ready as _ready
from .dependencies.index import read_reverse_edge_shard_map

_LOGGER = logging.getLogger(__name__)
_CATALOG_SCOPE: Final = kernel.ScopeKey("ready:catalog")
_DEP_GRAPH_SCOPE: Final = kernel.ScopeKey("dep:graph")
_PASSTHROUGH = (
    _storage.LockOrderViolationError,
    _storage.IoBoundaryViolationError,
    _storage.ReadOnlyViolationError,
)
_DeltaKey = tuple[kernel.ScopeKey, kernel.TxId]
_DeltaBatch = dict[_DeltaKey, list[_cov.MonotonicDelta]]


@dataclass(frozen=True, slots=True)
class ProjectionErrorRecord:
    """Recorded non-fatal projection failure observed after authoritative commit."""

    event_type: str
    tx_id: str | None
    scope_key: str | None
    error_type: str
    message: str
    timestamp: str


class _NoopLeafApplier:
    def apply_to_leaf(self, *_args: Any, **_kwargs: Any) -> _cov.LeafApplyResult:
        return _cov.LeafApplyResult(None, None, False)


_NOOP_APPLIER: Final = _NoopLeafApplier()


def _sub_tx(prefix: str, *parts: str) -> kernel.TxId:
    digest = hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:24]
    return kernel.TxId(f"{prefix}-{digest}")


def _del(tx: kernel.TxId, entity_id: str, rev: int, bit: _cov.TombstoneBit = 0) -> _cov.MonotonicDelta:
    return _cov.MonotonicDelta(tx_id=tx, entity_id=entity_id, source_rev=(rev, bit), op="delete", tombstone_bit=bit)


def _is_runnable(agg: project.TaskAggregate, terminal: bool) -> bool:
    c, s = agg.control, agg.scheduling
    ok = not terminal and agg.phase == "queued" and s.queue_rank is not None
    return ok and not (s.paused or c.cancellation_requested_at or c.terminate_running)


def _ready_upsert(agg: project.TaskAggregate, tx: kernel.TxId, rev: int) -> _cov.MonotonicDelta:
    machines = None if agg.placement.mode is kernel.PlacementMode.GROUP else agg.placement.machines
    elig, sid, ordered = _ready.eligibility_key_for_machines(machines)
    lane, sp = agg.spec_ref.lane.value, agg.spec_ref
    pl = {
        "queue_rank": agg.scheduling.queue_rank,
        "task_id": agg.task_id.value,
        "ready_generation": agg.scheduling.ready_generation,
        "source_task_rev": rev,
        "tombstone_bit": 0,
        "eligibility_key": elig,
        "lane": lane,
        "width": sp.requested_gpus if lane == "gpu" else (sp.requested_cpus or 0),
        "expedited": agg.scheduling.expedited,
        **({"machines": list(ordered)} if sid is not None else {}),
    }
    return _cov.MonotonicDelta(tx_id=tx, entity_id=agg.task_id.value, source_rev=(rev, 0), op="upsert", payload=pl)


class ProjectionSinkImpl:
    """Post-commit sink fanning committed ``DomainEvent``s to all 3 projection indexes."""

    def __init__(
        self,
        project_store: project.ProjectStore,
        *,
        default_actor: kernel.VerifiedActor | None = None,
        ready_index: _ready.ReadyIndex | None = None,
        observation_index: _obs.ObservationIndex | None = None,
        dependency_index: _dep.DependencyIndex | None = None,
        publisher: _cov.MonotonicProjectionPublisher[_cov.MonotonicDelta] | None = None,
        storage: _storage.DurableStore | None = None,
        locks: project.ProjectLockManager | None = None,
        on_error: Callable[[ProjectionErrorRecord, BaseException], None] | None = None,
        max_recent_errors: int = 32,
    ) -> None:
        if not isinstance(project_store, project.ProjectStore):
            raise kernel.ValidationError("invalid_project_store", "Expected ProjectStore.")
        if default_actor is not None and type(default_actor) is not kernel.VerifiedActor:
            raise kernel.ValidationError("invalid_default_actor", "Expected VerifiedActor.")
        kernel.require_strict_int(max_recent_errors, "max_recent_errors", min_value=1)
        self._project_store, self._reader = project_store, project_store.reader
        self._storage, self._locks = storage or _storage.DurableStore(), locks or project_store.locks
        self._default_actor, self._on_error = default_actor, on_error
        self._err_lock, self._error_count = threading.Lock(), 0
        self._recent_errors: deque[ProjectionErrorRecord] = deque(maxlen=max_recent_errors)
        kw: dict[str, Any] = {"storage": self._storage, "locks": self._locks, "project_store": project_store}
        self._ready_index = ready_index or _ready.ReadyIndex(project_store.layout, **kw)
        self._observation_index = observation_index or _obs.ObservationIndex(project_store.layout, **kw)
        self._dependency_index = dependency_index or _dep.DependencyIndex(project_store.layout, **kw)
        self._publisher = publisher or _cov.MonotonicProjectionPublisher(**kw)

    @property
    def ready_index(self) -> _ready.ReadyIndex:
        return self._ready_index

    @property
    def observation_index(self) -> _obs.ObservationIndex:
        return self._observation_index

    @property
    def dependency_index(self) -> _dep.DependencyIndex:
        return self._dependency_index

    @property
    def error_count(self) -> int:
        with self._err_lock:
            return self._error_count

    @property
    def recent_errors(self) -> tuple[ProjectionErrorRecord, ...]:
        with self._err_lock:
            return tuple(self._recent_errors)

    def _record(
        self, exc: Exception, event_type: str, tx: kernel.TxId | None = None, sc: kernel.ScopeKey | None = None
    ) -> None:
        ts = kernel.format_utc_seconds(datetime.now(timezone.utc))
        rec = ProjectionErrorRecord(event_type, tx and tx.value, sc and sc.value, type(exc).__name__, str(exc), ts)
        with self._err_lock:
            self._error_count += 1
            self._recent_errors.append(rec)
        _LOGGER.warning("Projection sink error (%s): %s: %s", event_type, rec.error_type, rec.message)
        if self._on_error is not None:
            try:
                self._on_error(rec, exc)
            except _PASSTHROUGH:
                raise
            except Exception:
                _LOGGER.exception("ProjectionSinkImpl on_error callback failed.")

    @contextmanager
    def _guard(
        self, event_type: str, tx: kernel.TxId | None = None, sc: kernel.ScopeKey | None = None
    ) -> Iterator[None]:
        try:
            yield
        except _PASSTHROUGH:
            raise
        except Exception as exc:
            self._record(exc, event_type, tx, sc)

    def _verified_sub_tx(
        self,
        d: _cov.MonotonicDelta,
        tx: kernel.TxId,
        op_id: kernel.OperationId | None,
        pending: Mapping[kernel.TxId, project.PendingTxIntent],
        mans: dict[kernel.OperationId, Any],
    ) -> kernel.TxId | None:
        if d.op != "upsert" or d.tombstone_bit != 0 or op_id is None or tx != _sub_tx("sub-commit", op_id.value):
            return None
        tgt, rev = _sub_tx("sub-task", op_id.value, d.entity_id), d.monotonic_key[0]
        it = pending.get(tgt)
        if not it or it.op_kind != "submission_create" or it.min_source_rev != rev:
            return None
        matches_submission = it.entity_kind == "submission" and it.subject_id == op_id.value
        matches_legacy_task = it.entity_kind == "task" and it.subject_id == d.entity_id
        if not (matches_submission or matches_legacy_task):
            return None
        if op_id not in mans:
            mans[op_id] = self._reader.read_submission_manifest(op_id, ensure_durable=True)
        man = mans[op_id]
        if not man or man.state != "COMMITTED" or man.operation_id != op_id:
            return None
        tid = kernel.TaskId(d.entity_id)
        task = self._reader.read_task(tid, ensure_durable=True)
        dec = self._reader.read_task_decision(tid, tgt, ensure_durable=True)
        if not task or task.submission_op_id != op_id or not dec or dec.rev != rev:
            return None
        ok = dec.op_kind == "submission_create" and dec.outcome == "committed"
        return tgt if ok and dec.summary.get("submission_op_id") == op_id.value else None

    def _apply_leaf(
        self,
        fn: Callable[..., Any],
        sc: kernel.ScopeKey,
        tx: kernel.TxId,
        ds: list[_cov.MonotonicDelta],
        actor: kernel.VerifiedActor,
        sub_ev: Mapping[_DeltaKey, kernel.OperationId],
    ) -> None:
        if fn(sc, tx, ds, actor=actor) != "already_reconciled" or not any((tx, d.entity_id) in sub_ev for d in ds):
            return
        if (fence := self._reader.read_scope_fence(sc, ensure_durable=False)) is None:
            return
        pending = {i.tx_id: i for i in self._publisher.read_all_pending_intents(fence, ensure_durable=False)}
        mans: dict[kernel.OperationId, Any] = {}
        for d in ds:
            if (tgt := self._verified_sub_tx(d, tx, sub_ev.get((tx, d.entity_id)), pending, mans)) is not None:
                fn(sc, tgt, (replace(d, tx_id=tgt),), actor=actor)

    def _enqueue(
        self,
        agg: project.TaskAggregate,
        rev: kernel.Revision,
        tx: kernel.TxId,
        prev_o: kernel.ScopeKey | None,
        curr_o: kernel.ScopeKey | None,
        term: bool,
        batches: tuple[_DeltaBatch, _DeltaBatch],
    ) -> None:
        obs_b, ready_b = batches
        st = agg if agg.rev == rev else replace(agg, rev=rev)
        rv, tid = rev.value, st.task_id.value
        row = _obs.ObservationRow.from_task_aggregate(st).to_dict()
        obs_b.setdefault((_obs.observation_shard_scope_key(st.task_id), tx), []).append(
            _cov.MonotonicDelta(tx, tid, (rv, 0), "upsert", payload=row)
        )
        if prev_o is not None and prev_o != curr_o:
            ready_b.setdefault((prev_o, tx), []).append(_del(tx, tid, rv))
        if curr_o is not None:
            d = _ready_upsert(st, tx, rv) if _is_runnable(st, term) else _del(tx, tid, rv)
            ready_b.setdefault((curr_o, tx), []).append(d)

    def _sync_dep_event(self, ev: project.DependencyGraphUpdatedEvent, actor: kernel.VerifiedActor) -> None:
        graph = self._reader.read_dependency_graph(ensure_durable=True)
        g_rev = graph.graph_rev
        with self._guard("DependencyGraphUpdatedEvent", ev.tx_id, _DEP_GRAPH_SCOPE):
            meta = {"covered_graph_rev": g_rev}
            self._publisher.publish_deltas(_DEP_GRAPH_SCOPE, ev.tx_id, (), actor=actor, domain_meta_updates=meta)
        shards = tuple(sorted({s for s in ev.affected_dep_shards if s != _DEP_GRAPH_SCOPE}))
        if not shards:
            return
        rev_maps = read_reverse_edge_shard_map(
            self._reader,
            graph,
            {s.value.removeprefix("dep:") for s in shards},
            ensure_durable=True,
        )
        pid, layout = self._reader.read_project_identity().project_id, self._project_store.layout
        for sc in shards:
            with self._guard("DependencyGraphUpdatedEvent", ev.tx_id, sc):
                rmap, base = rev_maps[sc.value.removeprefix("dep:")], _cov.default_leaf_base_dir(layout, sc)
                cow = _cov.CowPageStore(base, project_id=pid, domain="dependency", scope_key=sc, storage=self._storage)
                fence = self._reader.read_scope_fence(sc, ensure_durable=False)
                old_map: dict[str, _dep.DependencyReverseEntry] = {}
                max_b = _dep.DEPENDENCY_PAGE_MAX_BYTES
                if fence and fence.view_root:
                    man = cow.read_manifest(fence.view_root, expected_digest=fence.view_root_digest)
                    for ref in cow.iter_manifest_page_refs(man):
                        pg = cow.read_page(ref.page_path, expected_digest=ref.content_digest, max_bytes=max_b)
                        for raw in pg.entries:
                            x = _dep.DependencyReverseEntry.from_dict(raw)
                            old_map[x.prereq_task_id.value] = x
                deltas: list[_cov.MonotonicDelta] = []
                for p_str in sorted(old_map.keys() | rmap.keys()):
                    deps, o = tuple(sorted(rmap.get(p_str, ()))), old_map.get(p_str)
                    if o and not o.overflow_page_rel and o.dependent_task_ids == deps and o.source_graph_rev >= g_rev:
                        continue
                    pt = self._reader.read_task(kernel.TaskId(p_str), ensure_durable=False)
                    t_rev = 0 if (pt is None or pt.rev is None) else pt.rev.value
                    pl = _dep.DependencyReverseEntry(kernel.TaskId(p_str), g_rev, t_rev, 0, deps).to_dict()
                    deltas.append(_cov.MonotonicDelta(ev.tx_id, p_str, (g_rev, t_rev, 0), "upsert", payload=pl))
                self._dependency_index.apply_graph_delta(sc, ev.tx_id, deltas, covered_graph_rev=g_rev, actor=actor)

    def _clear_wake(
        self, touches: tuple[project.ScopeTouch, ...], wake_tx: kernel.TxId, actor: kernel.VerifiedActor
    ) -> None:
        for t in touches:
            sc = t.scope_key
            is_meta = sc == _CATALOG_SCOPE or sc.value.startswith("ready:gather.")
            pub = self._publisher.publish_deltas if is_meta else self._ready_index.apply_ready_deltas
            with self._guard("TaskUpsertedEvent.clear_wakeup", wake_tx, sc):
                pub(sc, wake_tx, (), actor=actor)

    def _wake(self, tid: kernel.TaskId, tx: kernel.TxId, rev: kernel.Revision, actor: kernel.VerifiedActor) -> None:
        fallback, ready_keys = False, ()
        try:
            targets = self._dependency_index.resolve_wakeup_targets(tid)
            fallback, ready_keys = targets.fallback_bump_catalog, targets.ready_scope_keys
        except _PASSTHROUGH:
            raise
        except Exception as exc:
            self._record(exc, "TaskUpsertedEvent.wakeup", tx)
            fallback = True
        cat_touch = (project.ScopeTouch(_CATALOG_SCOPE, "catalog", _CATALOG_SCOPE.value, 0, "dependency_wakeup"),)
        touches = (
            *(cat_touch if fallback else ()),
            *(project.ScopeTouch(sk, "dependency", tid.value, rev.value, "dependency_wakeup") for sk in ready_keys),
        )
        if not touches:
            return
        dig = _storage.canonical_json_digest({"k": "dep_wake", "t": tid.value, "tx": tx.value, "r": rev.value})
        wake_tx = kernel.TxId(f"wake-{dig[:24]}")
        try:
            self._project_store.bump_scope_fences(project.BumpScopeFencesRequest(touches, wake_tx), actor=actor)
        except _PASSTHROUGH:
            raise
        except Exception as exc:
            self._record(exc, "TaskUpsertedEvent.bump_scope_fences", tx, touches[0].scope_key)
            if any(t.scope_key != _CATALOG_SCOPE for t in touches):
                fb_tx = kernel.TxId(f"wake-fb-{_storage.canonical_json_digest({'k': 'fb', 'd': dig})[:21]}")
                bumped = False
                with self._guard("TaskUpsertedEvent.bump_catalog_fallback", tx, _CATALOG_SCOPE):
                    self._project_store.bump_scope_fences(project.BumpScopeFencesRequest(cat_touch, fb_tx), actor=actor)
                    bumped = True
                if bumped:
                    self._clear_wake(cat_touch, fb_tx, actor)
        else:
            self._clear_wake(touches, wake_tx, actor)

    def on_committed_events(self, events: tuple[project.DomainEvent, ...]) -> None:
        """Synchronously fan out committed ``DomainEvent``s with zero locks held."""
        self._locks.assert_stack_empty()
        if not events:
            return
        if self._default_actor is None:
            err = kernel.ValidationError("missing_projection_actor", "default_actor required.")
            self._record(err, "on_committed_events")
            return
        actor = self._default_actor
        obs_b, ready_b, meta_b, sub_ev = {}, {}, {}, {}
        seen, dep_evs, dep_clean, wakeups, hydrate = set(), [], [], [], []
        for ev in events:
            if isinstance(ev, project.TaskUpsertedEvent):
                seen.add((ev.tx_id, ev.task_id))
                if isinstance(ev.snapshot, project.TaskAggregate):
                    with self._guard("TaskUpsertedEvent", ev.tx_id):
                        p, c = ev.previous_ready_owner, ev.current_ready_owner
                        self._enqueue(ev.snapshot, ev.task_rev, ev.tx_id, p, c, ev.entered_terminal, (obs_b, ready_b))
                if ev.entered_terminal:
                    wakeups.append((ev.task_id, ev.tx_id, ev.task_rev))
            elif isinstance(ev, project.TaskCleanedEvent):
                rv, tid, tx = ev.final_task_rev.value, ev.task_id.value, ev.tx_id
                obs_b.setdefault((_obs.observation_shard_scope_key(ev.task_id), tx), []).append(_del(tx, tid, rv, 1))
                dep_clean.append((_dep.dependency_shard_scope_key(ev.task_id), tx))
                if ev.previous_ready_owner is not None:
                    ready_b.setdefault((ev.previous_ready_owner, tx), []).append(_del(tx, tid, rv, 1))
            elif isinstance(ev, project.GroupUpdatedEvent):
                sk = kernel.ScopeKey(f"ready:group.{ev.group_name.value}")
                meta_b[(sk, ev.tx_id)] = ("GroupUpdatedEvent", {"group_epoch_digest": ev.group_epoch_digest.value})
                meta_b.setdefault((_CATALOG_SCOPE, ev.tx_id), ("GroupUpdatedEvent.catalog", None))
            elif isinstance(ev, project.GatherSlotUpdatedEvent):
                sk = kernel.ScopeKey(f"ready:gather.{ev.machine_name.value}")
                meta_b[(sk, ev.tx_id)] = ("GatherSlotUpdatedEvent", {"gather_rev": ev.gather_rev.value})
                hydrate.extend((tid, ev.tx_id, "GatherSlotUpdatedEvent") for tid in ev.affected_task_ids)
            elif isinstance(ev, project.ScopeCatalogChangedEvent):
                dig = ev.owner_keys_digest.value
                meta_b[(_CATALOG_SCOPE, ev.tx_id)] = ("ScopeCatalogChangedEvent", {"owner_keys_digest": dig})
            elif isinstance(ev, project.SubmissionCommittedEvent):
                for tid in ev.task_ids:
                    sub_ev[(ev.tx_id, tid.value)] = ev.operation_id
                    hydrate.append((tid, ev.tx_id, "SubmissionCommittedEvent"))
            elif isinstance(ev, project.DependencyGraphUpdatedEvent):
                dep_evs.append(ev)
        batches = (obs_b, ready_b)
        for tid, tx, name in hydrate:
            if (tx, tid) not in seen:
                seen.add((tx, tid))
                with self._guard(name, tx):
                    if (agg := self._reader.read_task(tid, ensure_durable=True)) is not None:
                        o = project.ready_owner_scope_key(agg.placement, group_name=agg.group_name)
                        self._enqueue(agg, agg.rev or kernel.Revision(1), tx, o, o, False, batches)
        for ev_name, batch, fn in (
            ("ObservationIndex.apply_task_deltas", obs_b, self._observation_index.apply_task_deltas),
            ("ReadyIndex.apply_ready_deltas", ready_b, self._ready_index.apply_ready_deltas),
        ):
            for (sc, tx), ds in batch.items():
                with self._guard(ev_name, tx, sc):
                    self._apply_leaf(fn, sc, tx, ds, actor, sub_ev)
        for (sc, tx), (name, meta) in meta_b.items():
            if (sc, tx) not in ready_b:
                ap = None if sc == _CATALOG_SCOPE or sc.value.startswith("ready:gather.") else _NOOP_APPLIER
                with self._guard(name, tx, sc):
                    self._publisher.publish_deltas(sc, tx, (), applier=ap, actor=actor, domain_meta_updates=meta)
        if sub_ev:
            with self._guard("SubmissionCommittedEvent.catalog", None, _CATALOG_SCOPE):
                if (cf := self._reader.read_scope_fence(_CATALOG_SCOPE, ensure_durable=False)) is not None:
                    cpend = {i.tx_id: i for i in self._publisher.read_all_pending_intents(cf, ensure_durable=False)}
                    pub, cmans = self._publisher.publish_deltas, {}
                    for (tx, eid), oid in sub_ev.items():
                        with self._guard("SubmissionCommittedEvent.catalog", tx, _CATALOG_SCOPE):
                            d = _cov.MonotonicDelta(tx, eid, (1, 0), "upsert", payload={})
                            if (tgt := self._verified_sub_tx(d, tx, oid, cpend, cmans)) is not None:
                                m = meta_b.get((_CATALOG_SCOPE, tx), (None, None))[1]
                                pub(_CATALOG_SCOPE, tgt, (), actor=actor, domain_meta_updates=m)
        dep_owned = {(sc, ev.tx_id) for ev in dep_evs for sc in ev.affected_dep_shards}
        for dep_ev in dep_evs:
            with self._guard("DependencyGraphUpdatedEvent", dep_ev.tx_id):
                self._sync_dep_event(dep_ev, actor)
        for dep_sc, dep_tx in dep_clean:
            if (dep_sc, dep_tx) not in dep_owned:
                with self._guard("TaskCleanedEvent.dependency", dep_tx, dep_sc):
                    self._dependency_index.settle_covered_cleanup(dep_sc, dep_tx, actor=actor)
        for tid, tx, rev in wakeups:
            self._wake(tid, tx, rev, actor)


__all__ = ("ProjectionErrorRecord", "ProjectionSinkImpl")
