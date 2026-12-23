"""Read-only groups and machines queries (``qexp.app.queries``); zero writes, zero lock creation."""

from __future__ import annotations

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


def _scan_dir_names(directory: Path, *, limit: int) -> tuple[tuple[str, ...], int, int, bool, kernel.ReasonRef | None]:
    """Bounded ``limit`` lexicographic scan via ``DirectoryScanner`` returning ``(names, total, omitted, ok, err)``."""
    selected: list[str] = []
    total = 0
    try:
        with storage.DirectoryScanner(directory, suffix="", select_dirs=True) as scanner:
            while True:
                page = scanner.take(max(limit, 64))
                for p in page.paths:
                    total += 1
                    bisect.insort(selected, p.name)
                    if len(selected) > limit:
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
    r: ProjectTruthReader, dir_attr: str, kind: str, fn: Callable[[ProjectTruthReader, str], _T | None], limit: int
) -> tuple[list[_T], int, int, int, kernel.ReasonRef | None, list[str]]:
    names, total, omitted, ok, scan_err = _scan_dir_names(getattr(r.layout, dir_attr), limit=limit)
    if not ok:
        return [], 0, 0, 0, scan_err or _reason(f"{kind}s_dir_unreadable"), []
    items: list[_T] = []
    warns: list[str] = []
    bad = 0
    for name in names:
        row, err = _safe_read(lambda n=name: fn(r, n), None)
        if err is not None or row is None:
            bad += 1
            warns.append(f"{kind}_{'unreadable' if err is not None else 'unresolved'}:{name}")
        else:
            items.append(row)
    return items, total, omitted, bad, None, warns


def _load_entity_list(
    facade: QueryFacade,
    shared_root: Path | None,
    *,
    limit: int,
    dir_attr: str,
    kind: str,
    load_entry: Callable[[ProjectTruthReader, str], dict[str, Any] | None],
) -> tuple[tuple[dict[str, Any], ...], int, CoverageEnvelope, tuple[str, ...], ObservationMeta]:
    r, root, pid, id_cov = _read_project(facade, shared_root)
    if id_cov is not None or pid is None:
        cov = id_cov or facade.unverified_coverage(_reason("project_unreadable"))
        return (), 0, cov, (), _meta(root, None, cov)
    items, total, omitted, bad, scan_err, warns = _collect_dir_entries(r, dir_attr, kind, load_entry, limit)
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


def list_groups(facade: QueryFacade, *, shared_root: Path | None = None, limit: int = 256) -> GroupListView:
    """List groups in the shared project strictly read-only."""
    kernel.require_strict_int(limit, "limit", min_value=1)

    def _run() -> GroupListView:
        it, tot, cov, w, m = _load_entity_list(
            facade, shared_root, limit=limit, dir_attr="groups_dir", kind="group", load_entry=_load_group_summary
        )
        return GroupListView(groups=it, total_count=tot, coverage=cov, reason=cov.reason, warnings=w, meta=m)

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


__all__ = ("list_group_workers", "list_groups", "list_machines", "machine_detail", "show_group")
