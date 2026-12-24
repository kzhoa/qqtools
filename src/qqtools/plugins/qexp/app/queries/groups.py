"""Read-only groups and machines queries (``qexp.app.queries``); zero writes, zero lock creation."""

from __future__ import annotations

import base64
import bisect
import os
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final, TypeVar

from ... import kernel, storage
from ...project import GroupAggregate, ProjectTruthReader
from ...projections.coverage.vector import CoverageEnvelope, CoverageState, ProjectionReasonCode
from .facade import QueryFacade
from .models import (
    GroupListView,
    GroupShowView,
    GroupWorkersView,
    HintAction,
    MachineDetailView,
    MachineListView,
    ObservationMeta,
)

_T = TypeVar("_T")
_NS: Final[str] = "query.groups"
_READ_ERRORS = (kernel.FailClosedError, kernel.ValidationError, storage.StorageError, OSError)
_PASS_ERRORS = (storage.IoBoundaryViolationError, storage.ReadOnlyViolationError)
_GROUP_CURSOR_MAX_BYTES: Final[int] = 1024


def _reason(code: str) -> kernel.ReasonRef:
    return kernel.ReasonRef(_NS, code)


def _run_ro(facade: QueryFacade, fn: Callable[[], _T]) -> _T:
    if not isinstance(facade, QueryFacade):
        raise kernel.ValidationError("invalid_facade", "facade must be a QueryFacade.")
    return facade.run_read_only(fn)


def _safe_read(fn: Callable[[], _T], default: _T) -> tuple[_T, kernel.ReasonRef | None]:
    try:
        return fn(), None
    except _PASS_ERRORS:
        raise
    except _READ_ERRORS as exc:
        return default, getattr(exc, "reason", None) or _reason("read_failed")


def _meta(root: Path, project_id: str | None, cov: CoverageEnvelope, warnings: tuple[str, ...] = ()) -> ObservationMeta:
    return ObservationMeta(project_id=project_id, shared_root=os.fspath(root), coverage=cov, warnings=warnings)


def _int_tuple(raw: object) -> tuple[int, ...] | None:
    return (
        tuple(sorted(set(raw))) if type(raw) in (list, tuple) and all(type(v) is int and v >= 0 for v in raw) else None
    )


def _scan_dir_names(
    directory: Path, *, limit: int | None, after: str | None = None
) -> tuple[tuple[str, ...], int, int, bool, kernel.ReasonRef | None]:
    """Bounded ``limit`` lexicographic scan via ``DirectoryScanner`` returning ``(names, total, omitted, ok, err)``."""
    selected: list[str] = []
    total = 0
    take_size = 256 if limit is None else max(limit, 64)
    try:
        with storage.DirectoryScanner(directory, suffix="", select_dirs=True) as scanner:
            while True:
                page = scanner.take(take_size)
                for p in page.paths:
                    name = p.name
                    if after is not None and name <= after:
                        continue
                    total += 1
                    if limit is not None and len(selected) == limit and name >= selected[-1]:
                        continue
                    bisect.insort(selected, name)
                    if limit is not None and len(selected) > limit:
                        selected.pop()
                if page.is_complete:
                    break
    except FileNotFoundError:
        return (), 0, 0, False, _reason("directory_missing")
    except _PASS_ERRORS:
        raise
    except _READ_ERRORS as exc:
        return (), 0, 0, False, getattr(exc, "reason", None) or _reason("directory_unreadable")
    return tuple(selected), total, max(0, total - len(selected)), True, None


def _read_project(
    facade: QueryFacade, shared_root: Path | None
) -> tuple[ProjectTruthReader, Path, str | None, CoverageEnvelope | None]:
    r = facade.project_reader(shared_root)
    if not r.layout.schema_lock_file.exists():
        return r, r.shared_root, None, facade.unverified_coverage(ProjectionReasonCode.FENCE_LOCK_MISSING.to_ref())
    ident, err = _safe_read(r.read_project_identity, None)
    if err is not None or ident is None:
        return r, r.shared_root, None, facade.unverified_coverage(err or _reason("project_unreadable"))
    return r, r.shared_root, ident.project_id.value, None


def _collect_dir_entries(
    r: ProjectTruthReader,
    dir_attr: str,
    kind: str,
    fn: Callable[[ProjectTruthReader, str], _T | None],
    limit: int,
    *,
    offset: int = 0,
    predicate: Callable[[_T], bool] | None = None,
) -> tuple[list[_T], int, int, int, kernel.ReasonRef | None, list[str]]:
    scan_limit = None if (predicate is not None or offset > 0) else limit
    names, total, omitted, ok, scan_err = _scan_dir_names(getattr(r.layout, dir_attr), limit=scan_limit)
    if not ok:
        return [], 0, 0, 0, scan_err or _reason(f"{kind}s_dir_unreadable"), []
    if predicate is None:
        sliced = names[offset : offset + limit] if offset > 0 else names
        omitted = max(0, total - len(sliced))
        items: list[_T] = []
        warns: list[str] = []
        bad = 0
        for name in sliced:
            row, err = _safe_read(lambda n=name: fn(r, n), None)
            if err is not None or row is None:
                bad += 1
                warns.append(f"{kind}_{'unreadable' if err is not None else 'unresolved'}:{name}")
            else:
                items.append(row)
        return items, total, omitted, bad, None, warns
    matched_items: list[_T] = []
    warns = []
    bad = 0
    matched_total = 0
    for name in names:
        row, err = _safe_read(lambda n=name: fn(r, n), None)
        if err is not None or row is None:
            bad += 1
            warns.append(f"{kind}_{'unreadable' if err is not None else 'unresolved'}:{name}")
            continue
        if not predicate(row):
            continue
        if matched_total >= offset and len(matched_items) < limit:
            matched_items.append(row)
        matched_total += 1
    return matched_items, matched_total, max(0, matched_total - len(matched_items)), bad, None, warns


def _load_entity_list(
    facade: QueryFacade,
    shared_root: Path | None,
    *,
    limit: int,
    dir_attr: str,
    kind: str,
    load_entry: Callable[[ProjectTruthReader, str], dict[str, Any] | None],
    offset: int = 0,
    predicate: Callable[[dict[str, Any]], bool] | None = None,
) -> tuple[tuple[dict[str, Any], ...], int, CoverageEnvelope, tuple[str, ...], ObservationMeta]:
    r, root, pid, id_cov = _read_project(facade, shared_root)
    if id_cov is not None or pid is None:
        cov = id_cov or facade.unverified_coverage(_reason("project_unreadable"))
        return (), 0, cov, (), _meta(root, None, cov)
    items, total, omitted, bad, scan_err, warns = _collect_dir_entries(
        r, dir_attr, kind, load_entry, limit, offset=offset, predicate=predicate
    )
    if scan_err is not None:
        cov = facade.unverified_coverage(scan_err)
        return (), 0, cov, (), _meta(root, pid, cov)
    cov = (
        facade.incomplete_coverage(_reason(f"{kind}_incomplete"), omitted_count=omitted + bad)
        if bad > 0
        else (
            facade.incomplete_coverage(
                _reason(f"{kind}_list_truncated"), state=CoverageState.PARTIAL, omitted_count=omitted
            )
            if omitted > 0
            else facade.verified_coverage()
        )
    )
    return tuple(items), total, cov, tuple(warns), _meta(root, pid, cov, tuple(warns))


def _group_workers_tuple(group: GroupAggregate) -> tuple[dict[str, Any], ...]:
    return tuple(
        {
            "machine_name": name,
            "state": entry.state,
            "scheduling_role": entry.scheduling_role,
            "gpu_limit_gpus": entry.gpu_limit_gpus,
            "state_epoch": entry.state_epoch,
            "removal_obligation_id": None if entry.removal_obligation_id is None else entry.removal_obligation_id.value,
        }
        for name, entry in sorted(group.worker_set.items())
    )


def _load_group_state(
    facade: QueryFacade, shared_root: Path | None, gname: kernel.GroupName
) -> tuple[Path, str | None, GroupAggregate | None, CoverageEnvelope | None, tuple[str, ...]]:
    reader, root, pid, id_cov = _read_project(facade, shared_root)
    if id_cov is not None or pid is None:
        return root, None, None, id_cov or facade.unverified_coverage(_reason("project_unreadable")), ()
    group, grp_err = _safe_read(lambda: reader.read_group(gname, ensure_durable=False), None)
    if grp_err is not None or group is None:
        warns = ("group_unreadable",) if grp_err is not None else ()
        return root, pid, None, facade.unverified_coverage(grp_err or _reason("group_not_found")), warns
    return root, pid, group, None, ()


def _machine_caps(
    summary: Mapping[str, Any] | None, gpu: Mapping[str, Any] | None = None
) -> tuple[tuple[int, ...] | None, int | None, int | None]:
    sm = summary if isinstance(summary, Mapping) else {}
    gm = gpu if isinstance(gpu, Mapping) else {}
    vis = _int_tuple(gm.get("visible_gpus")) or _int_tuple(sm.get("visible_gpus"))
    raw_u = next(
        (v for v in (sm.get("usable_gpus"), sm.get("usable_gpu_count"), gm.get("usable_gpus")) if v is not None),
        None,
    )
    raw_c = sm.get("free_cpus") if sm.get("free_cpus") is not None else sm.get("free_cpu_count")
    return (
        vis,
        (raw_u if type(raw_u) is int and raw_u >= 0 else None),
        (raw_c if type(raw_c) is int and raw_c >= 0 else None),
    )


def is_group_working_set_active(_group_summary: Mapping[str, Any]) -> bool:
    """Return True for published groups in the Project working set.

    Per qexp_product_spec.md, working-set eviction is agent-owned after seven days of
    inactivity once coverage is complete and obligations are resolved; offline agents
    never hide groups. Format 7 v1.5.0 has no eviction producer yet, so published
    groups remain visible without a read-time TTL or standalone wake sidecar.
    """
    return True


def _load_group_summary(reader: ProjectTruthReader, raw_name: str) -> dict[str, Any] | None:
    g = reader.read_group(kernel.GroupName(raw_name), ensure_durable=False)
    if g is None:
        return None
    worker_states = {name: w.state for name, w in sorted(g.worker_set.items())}
    active_barriers = sum(1 for b in g.cancellation_barriers if b.state == "active")
    attention = (
        g.dispatch_state == "paused"
        or active_barriers > 0
        or g.pending_submission is not None
        or any(st != "active" for st in worker_states.values())
    )
    return {
        "group_name": g.name.value,
        "dispatch_state": g.dispatch_state,
        "worker_count": len(g.worker_set),
        "active_worker_count": sum(1 for st in worker_states.values() if st == "active"),
        "worker_states": worker_states,
        "attention": attention,
        "active_barriers": active_barriers,
        "pending_submission": g.pending_submission is not None,
        "next_seq": g.next_seq,
        "updated_at": g.updated_at,
    }


def _snapshot_age_seconds(*payloads: Mapping[str, Any] | None) -> float | None:
    for p in payloads:
        if not isinstance(p, Mapping):
            continue
        ts = p.get("updated_at") if p.get("updated_at") is not None else p.get("observed_at")
        if type(ts) is str and kernel.is_valid_utc_timestamp(ts):
            return max(0.0, (datetime.now(timezone.utc) - kernel.parse_utc_strict(ts)).total_seconds())
    return None


def _load_machine_summary(reader: ProjectTruthReader, raw_name: str) -> dict[str, Any] | None:
    m = kernel.MachineName(raw_name)
    decl = reader.read_machine_record(m)
    reg = reader.read_machine_registration(m, ensure_durable=False)
    summary = reader.read_machine_state(m, "summary")
    if decl is None and reg is None and summary is None:
        return None
    vis, usable, free_cpus = _machine_caps(summary)
    return {
        "machine_name": raw_name,
        "registration_status": reg.status if reg else None,
        "runtime_id": reg.runtime_id.value if reg else (decl.runtime_id.value if decl else None),
        "host_id": decl.host_id.value if (decl and decl.host_id) else None,
        "registration_generation": reg.registration_generation.value if reg else None,
        "registered_at": reg.registered_at if reg else None,
        "last_renewed_at": reg.last_renewed_at if reg else None,
        "lease_expires_at": reg.lease_expires_at if reg else None,
        "summary_available": summary is not None,
        "visible_gpus": list(vis) if vis is not None else None,
        "usable_gpus": usable,
        "free_cpus": free_cpus,
    }


def _encode_group_cursor(after: str, filter_digest: str) -> str:
    raw = storage.canonical_json_bytes(
        {"v": 1, "after": after, "f": filter_digest},
        max_bytes=_GROUP_CURSOR_MAX_BYTES,
        record_type="group_list_cursor",
    )
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _decode_group_cursor(cursor: str, expected_filter_digest: str) -> str:
    try:
        padded = cursor + ("=" * (-len(cursor) % 4))
        raw = base64.urlsafe_b64decode(padded.encode("ascii"))
        if len(raw) > _GROUP_CURSOR_MAX_BYTES:
            raise ValueError("cursor too large")
        payload = storage.decode_strict_json_object(
            raw,
            max_bytes=_GROUP_CURSOR_MAX_BYTES,
            record_type="group_list_cursor",
        )
    except Exception as exc:
        raise kernel.ValidationError("invalid_cursor", f"Invalid group list cursor {cursor!r}.") from exc
    if (
        not isinstance(payload, Mapping)
        or payload.get("v") != 1
        or type(payload.get("after")) is not str
        or not payload.get("after")
        or type(payload.get("f")) is not str
    ):
        raise kernel.ValidationError("invalid_cursor", f"Invalid group list cursor {cursor!r}.")
    if payload["f"] != expected_filter_digest:
        raise kernel.ValidationError("invalid_cursor", "Cursor does not match current group list filters.")
    return payload["after"]


def _group_page_payload(
    *,
    root: Path,
    pid: str | None,
    items: list[dict[str, Any]],
    scanned: int,
    next_cursor: str | None,
    has_more: bool,
    stop_reason: str,
    cov: CoverageEnvelope,
    warns: tuple[str, ...] = (),
    total_count: int | None = None,
    continuation_filters: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    view_dict = GroupListView(
        groups=(),
        total_count=0,
        coverage=cov,
        reason=cov.reason,
        warnings=warns,
        meta=_meta(root, pid, cov, warns),
    ).to_dict()
    view_dict.pop("groups", None)
    payload: dict[str, Any] = {
        **view_dict,
        "items": tuple(items),
        "total_count": total_count,
        "scanned_count": scanned,
        "next_cursor": next_cursor,
        "has_more": has_more,
        "stop_reason": stop_reason,
        "consistency": cov.state.value,
    }
    if continuation_filters is not None:
        payload["filters"] = dict(continuation_filters)
    return payload


def _scan_groups_page(
    facade: QueryFacade,
    shared_root: Path | None,
    *,
    page_size: int,
    after: str | None,
    candidate_limit: int,
    predicate: Callable[[Mapping[str, Any]], bool] | None,
    filter_digest: str | None,
    offset: int = 0,
    include_total: bool = False,
    continuation_filters: Mapping[str, Any] | None = None,
) -> tuple[
    Path,
    str | None,
    list[dict[str, Any]],
    int,
    str | None,
    bool,
    str,
    CoverageEnvelope,
    tuple[str, ...],
    int | None,
]:
    r, root, pid, id_cov = _read_project(facade, shared_root)
    if id_cov is not None or pid is None:
        cov = id_cov or facade.unverified_coverage(_reason("project_unreadable"))
        return root, None, [], 0, None, False, "exhausted", cov, (), None
    names, dir_total, _omitted, ok, scan_err = _scan_dir_names(
        r.layout.groups_dir, limit=candidate_limit + 1, after=after
    )
    if not ok:
        cov = facade.unverified_coverage(scan_err or _reason("groups_dir_unreadable"))
        return root, pid, [], 0, None, False, "exhausted", cov, (), None
    has_extra_names = len(names) > candidate_limit
    candidates = names[:candidate_limit]
    matched: list[dict[str, Any]] = []
    warns: list[str] = []
    bad = 0
    scanned = 0
    matched_seen = 0
    last_examined: str | None = None
    for idx, gname in enumerate(candidates):
        scanned += 1
        last_examined = gname
        row, err = _safe_read(lambda n=gname: _load_group_summary(r, n), None)
        if err is not None or row is None:
            bad += 1
            warns.append(f"group_{'unreadable' if err is not None else 'unresolved'}:{gname}")
            continue
        if predicate is not None and not predicate(row):
            continue
        if matched_seen < offset:
            matched_seen += 1
            continue
        matched_seen += 1
        if len(matched) >= page_size:
            continue
        matched.append(row)
        if len(matched) == page_size:
            more_after = (idx + 1 < len(candidates)) or has_extra_names
            if more_after:
                if include_total and predicate is None:
                    cov = (
                        facade.incomplete_coverage(_reason("group_incomplete"), omitted_count=bad)
                        if bad > 0
                        else facade.incomplete_coverage(
                            _reason("group_list_truncated"),
                            state=CoverageState.PARTIAL,
                            omitted_count=max(1, dir_total - len(matched)),
                        )
                    )
                    return root, pid, matched, scanned, None, True, "page_full", cov, tuple(warns), dir_total
                if not include_total:
                    nxt = _encode_group_cursor(gname, filter_digest) if filter_digest is not None else None
                    cov = (
                        facade.incomplete_coverage(_reason("group_incomplete"), omitted_count=bad)
                        if bad > 0
                        else facade.incomplete_coverage(
                            _reason("group_list_truncated"), state=CoverageState.PARTIAL, omitted_count=1
                        )
                    )
                    return root, pid, matched, scanned, nxt, True, "page_full", cov, tuple(warns), None
    if has_extra_names and last_examined is not None:
        nxt = _encode_group_cursor(last_examined, filter_digest) if filter_digest is not None else None
        cov = facade.incomplete_coverage(
            _reason("group_list_budget_exhausted"), state=CoverageState.PARTIAL, omitted_count=max(1, bad)
        )
        return root, pid, matched, scanned, nxt, True, "budget_exhausted", cov, tuple(warns), None
    cov = (
        facade.incomplete_coverage(_reason("group_incomplete"), omitted_count=bad)
        if bad > 0
        else (
            facade.incomplete_coverage(
                _reason("group_list_truncated"),
                state=CoverageState.PARTIAL,
                omitted_count=max(0, matched_seen - len(matched)),
            )
            if include_total and matched_seen > len(matched)
            else facade.verified_coverage()
        )
    )
    total_out = (dir_total if (include_total and predicate is None) else matched_seen) if after is None else None
    return root, pid, matched, scanned, None, False, "exhausted", cov, tuple(warns), total_out


def list_groups_page(
    facade: QueryFacade,
    *,
    shared_root: Path | None = None,
    page_size: int = 50,
    cursor: str | None = None,
    all_groups: bool = False,
    dispatch: str | None = None,
    worker_state: str | None = None,
    attention: bool = False,
    candidate_limit: int = 500,
) -> dict[str, Any]:
    """Bounded cursor-paginated group listing with filter-bound cursors and working-set visibility."""
    kernel.require_strict_int(page_size, "page_size", min_value=1, max_value=1000)
    kernel.require_strict_int(candidate_limit, "candidate_limit", min_value=1)
    filters = {
        "all_groups": bool(all_groups),
        "dispatch": dispatch,
        "worker_state": worker_state,
        "attention": bool(attention),
    }
    filter_digest = storage.canonical_json_digest(filters)
    after = _decode_group_cursor(cursor, filter_digest) if cursor is not None else None
    use_default_active = not all_groups and dispatch is None and worker_state is None and not attention
    continuation_filters = {**filters, "page_size": page_size}

    def _matches(row: Mapping[str, Any]) -> bool:
        if dispatch is not None and row.get("dispatch_state") != dispatch:
            return False
        if use_default_active and not is_group_working_set_active(row):
            return False
        if worker_state is not None:
            ws = row.get("worker_states")
            if not isinstance(ws, Mapping) or worker_state not in ws.values():
                return False
        if attention and not bool(row.get("attention") or row.get("pending_submission")):
            return False
        return True

    def _run() -> dict[str, Any]:
        root, pid, items, scanned, nxt, has_more, stop_reason, cov, warns, total_out = _scan_groups_page(
            facade,
            shared_root,
            page_size=page_size,
            after=after,
            candidate_limit=candidate_limit,
            predicate=_matches,
            filter_digest=filter_digest,
            continuation_filters=continuation_filters,
        )
        return _group_page_payload(
            root=root,
            pid=pid,
            items=items,
            scanned=scanned,
            next_cursor=nxt,
            has_more=has_more,
            stop_reason=stop_reason,
            cov=cov,
            warns=warns,
            total_count=total_out,
            continuation_filters=continuation_filters,
        )

    return _run_ro(facade, _run)


def list_groups(
    facade: QueryFacade,
    *,
    shared_root: Path | None = None,
    limit: int = 256,
    offset: int = 0,
    predicate: Callable[[dict[str, Any]], bool] | None = None,
) -> GroupListView:
    """List groups in the shared project strictly read-only via the shared group scanner."""
    kernel.require_strict_int(limit, "limit", min_value=1)
    kernel.require_strict_int(offset, "offset", min_value=0)

    def _run() -> GroupListView:
        root, pid, items, _scanned, _nxt, _has_more, _stop, cov, warns, total_out = _scan_groups_page(
            facade,
            shared_root,
            page_size=limit,
            after=None,
            candidate_limit=max(limit + offset, 500),
            predicate=predicate,
            filter_digest=None,
            offset=offset,
            include_total=True,
        )
        total = total_out if total_out is not None else len(items)
        return GroupListView(
            groups=tuple(items),
            total_count=total,
            coverage=cov,
            reason=cov.reason,
            warnings=warns,
            meta=_meta(root, pid, cov, warns),
        )

    return _run_ro(facade, _run)


def list_machines(facade: QueryFacade, *, shared_root: Path | None = None, limit: int = 256) -> MachineListView:
    """List registered/declared machines in the shared project strictly read-only."""
    kernel.require_strict_int(limit, "limit", min_value=1)

    def _run() -> MachineListView:
        it, tot, cov, w, m = _load_entity_list(
            facade, shared_root, limit=limit, dir_attr="machines_dir", kind="machine", load_entry=_load_machine_summary
        )
        return MachineListView(machines=it, total_count=tot, coverage=cov, reason=cov.reason, warnings=w, meta=m)

    return _run_ro(facade, _run)


def show_group(facade: QueryFacade, group_name: str, *, shared_root: Path | None = None) -> GroupShowView:
    """Return group aggregate state and observation member phase summary strictly read-only."""
    gname = kernel.GroupName(group_name)

    def _run() -> GroupShowView:
        root, pid, group, err_cov, warns = _load_group_state(facade, shared_root, gname)
        if err_cov is not None or group is None:
            cov = err_cov or facade.unverified_coverage(_reason("group_not_found"))
            hints = (
                () if warns or pid is None else (HintAction("List available groups.", "qexp group list", cov.reason),)
            )
            return GroupShowView(
                group_name=gname.value,
                dispatch_state="unknown",
                phase_counts={},
                coverage=cov,
                reason=cov.reason,
                warnings=warns,
                meta=_meta(root, pid, cov, warns),
                hints=hints,
            )
        dash, obs_err = _safe_read(
            lambda: facade.observation_query_store(root).dashboard_summary(
                group=gname.value,
                total_limit=0,
                active_limit=0,
                recent_failed_limit=0,
                recent_terminal_limit=0,
                budget=facade.cli_query_budget(),
            ),
            None,
        )
        obs_ok = obs_err is None and dash is not None
        obs_cov = dash.coverage if obs_ok else facade.unverified_coverage(obs_err or _reason("observation_unreadable"))
        warns = () if obs_ok else ("observation_unreadable",)
        hints = (
            ()
            if obs_cov.state is CoverageState.VERIFIED
            else (
                HintAction(
                    "Group member summary is incomplete; inspect project status.", "qexp project status", obs_cov.reason
                ),
            )
        )
        workers = _group_workers_tuple(group)
        return GroupShowView(
            group_name=group.name.value,
            dispatch_state=group.dispatch_state,
            worker_count=len(workers),
            workers=workers,
            active_barriers=sum(1 for b in group.cancellation_barriers if b.state == "active"),
            phase_counts=dict(dash.phase_counts) if obs_ok else {},
            pending_submission=group.pending_submission is not None,
            coverage=obs_cov,
            reason=obs_cov.reason,
            warnings=warns,
            meta=_meta(root, pid, obs_cov, warns),
            hints=hints,
        )

    return _run_ro(facade, _run)


def list_group_workers(facade: QueryFacade, group_name: str, *, shared_root: Path | None = None) -> GroupWorkersView:
    """List worker entries for ``group_name`` strictly read-only."""
    gname = kernel.GroupName(group_name)

    def _run() -> GroupWorkersView:
        _, _, group, err_cov, warns = _load_group_state(facade, shared_root, gname)
        if err_cov is not None or group is None:
            cov = err_cov or facade.unverified_coverage(_reason("group_not_found"))
            return GroupWorkersView(
                group_name=gname.value, workers=(), total_count=0, coverage=cov, reason=cov.reason, warnings=warns
            )
        workers = _group_workers_tuple(group)
        return GroupWorkersView(
            group_name=group.name.value, workers=workers, total_count=len(workers), coverage=facade.verified_coverage()
        )

    return _run_ro(facade, _run)


def _groups_for_machine(
    reader: ProjectTruthReader, machine_name: str, warnings: list[str]
) -> tuple[tuple[str, ...], bool]:
    groups, _tot, omitted, bad, scan_err, warns = _collect_dir_entries(
        reader, "groups_dir", "group", lambda r, n: r.read_group(kernel.GroupName(n), ensure_durable=False), 256
    )
    if scan_err is not None:
        warnings.append("groups_dir_unreadable")
        return (), True
    warnings.extend(warns)
    return tuple(sorted(g.name.value for g in groups if machine_name in g.worker_set)), bool(omitted or bad)


def machine_detail(facade: QueryFacade, machine_name: str, *, shared_root: Path | None = None) -> MachineDetailView:
    """Return detailed shared registration, published snapshots, and group membership for one machine."""
    mname = kernel.MachineName(machine_name)

    def _run() -> MachineDetailView:
        reader, root, pid, id_cov = _read_project(facade, shared_root)
        if id_cov is not None or pid is None:
            cov = id_cov or facade.unverified_coverage(_reason("project_unreadable"))
            return MachineDetailView(
                machine_name=mname.value, coverage=cov, reason=cov.reason, meta=_meta(root, None, cov)
            )
        warnings: list[str] = []
        decl, d_err = _safe_read(lambda: reader.read_machine_record(mname), None)
        reg, r_err = _safe_read(lambda: reader.read_machine_registration(mname, ensure_durable=False), None)
        had_err = d_err is not None or r_err is not None
        if had_err:
            warnings.append("machine_registration_unreadable")
        states: dict[str, Mapping[str, Any] | None] = {}
        for sec in ("agent", "gpu", "summary"):
            val, s_err = _safe_read(lambda s=sec: reader.read_machine_state(mname, s), None)  # type: ignore[arg-type]
            states[sec] = val
            if s_err is not None:
                had_err = True
                warnings.append(f"machine_state_{sec}_unreadable")
        if decl is None and reg is None and all(v is None for v in states.values()):
            reason = _reason("machine_unreadable" if had_err else "machine_not_found")
            cov, warn_t = facade.unverified_coverage(reason), tuple(warnings)
            hint = (HintAction("List registered machines.", "qexp machine list", reason),)
            return MachineDetailView(
                machine_name=mname.value,
                coverage=cov,
                reason=reason,
                warnings=warn_t,
                meta=_meta(root, pid, cov, warn_t),
                hints=hint,
            )
        groups, grp_err = _groups_for_machine(reader, mname.value, warnings)
        vis, usable, free_cpus = _machine_caps(states["summary"], states["gpu"])
        cov = (
            facade.incomplete_coverage(_reason("machine_detail_partial"))
            if (had_err or grp_err)
            else facade.verified_coverage()
        )
        warn_t = tuple(warnings)
        return MachineDetailView(
            machine_name=mname.value,
            registration_status=reg.status if reg else None,
            snapshot_age_seconds=_snapshot_age_seconds(states["summary"], states["agent"], states["gpu"]),
            visible_gpus=vis or (),
            usable_gpus=usable,
            free_cpus=free_cpus,
            groups=groups,
            agent_state=states["agent"],
            gpu_state=states["gpu"],
            summary_state=states["summary"],
            coverage=cov,
            reason=cov.reason,
            warnings=warn_t,
            meta=_meta(root, pid, cov, warn_t),
        )

    return _run_ro(facade, _run)


__all__ = (
    "is_group_working_set_active",
    "list_group_workers",
    "list_groups",
    "list_groups_page",
    "list_machines",
    "machine_detail",
    "show_group",
)
