"""Strictly read-only dashboard summary, history, project status, and readiness queries.

All public functions execute inside ``QueryFacade.run_read_only(...)`` and surface
honest ``CoverageEnvelope`` verdicts without masking missing locks or dirty fences.
"""

from __future__ import annotations

import itertools
import math
import os
import shlex
import stat
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Final

from ...kernel import (
    AuthorityMode,
    FailClosedError,
    MachineName,
    ReasonRef,
    TaskId,
    ValidationError,
    WorkBudget,
    can_reclaim_prelaunch_lease,
    format_utc_seconds,
    parse_utc_strict,
)
from ...project import SHARED_LOCK_RANKS, ProjectLayout, ProjectTruthReader, SharedSchemaLockRank
from ...project.lease import read_task_lease
from ...projections.coverage.vector import CoverageEnvelope, CoverageState, ProjectionReasonCode
from ...projections.dependencies.index import read_task_depends_on_blob
from ...projections.observation.layout import ACTIVE_PHASES, encode_utc_us
from ...projections.observation.query_store import TaskReadinessExplanation
from ...storage import LockKey, StorageError, check_io_boundary
from ..progress.pull_log import LogPullRequest, pull_progress_batch
from ..progress.reader import _status_obs, arbitrate_progress, observe_task_progress, read_push_v3_snapshot
from ._task_io import PASSTHROUGH_ERRORS as _PASSTHROUGH_ERRORS
from ._task_io import (
    _load_archive_pair,
    _to_progress_view,
    archive_matches_terminal_task,
    assess_claim_ownership,
    is_supersede_attempt_eligible,
    observe_archived_progress,
    read_machine_registration_cached,
    supersede_attempt_hint,
    verified_attempt_location,
)
from .facade import QueryFacade
from .models import HintAction, HistoryPageView, ObservationMeta, ProjectStatusView, PsSummaryView, TaskReadinessView

_READ_ERRORS: Final = (FailClosedError, StorageError, OSError, ValidationError)
_COVERAGE_RANK: Final[dict[CoverageState, int]] = {
    CoverageState.VERIFIED: 0,
    CoverageState.PARTIAL: 1,
    CoverageState.INCOMPLETE: 2,
    CoverageState.UNVERIFIED: 3,
}


def _schema_lock_key(layout: ProjectLayout) -> LockKey:
    return LockKey(domain="shared", rank=SharedSchemaLockRank.SCHEMA.value, path=layout.schema_lock_file)


def _schema_lock_cov(facade: QueryFacade, layout: ProjectLayout) -> CoverageEnvelope | None:
    with facade.shared_lock_readonly(_schema_lock_key(layout)) as acq:
        return facade.coverage_for_lock_failure(acq)


def _merge_envelopes(envelopes: Sequence[CoverageEnvelope], facade: QueryFacade) -> CoverageEnvelope:
    """Combine coverage envelopes conservatively (``UNVERIFIED > INCOMPLETE > PARTIAL > VERIFIED``)."""
    if not envelopes:
        return facade.verified_coverage()
    worst = max(envelopes, key=lambda env: _COVERAGE_RANK.get(env.state, 3))
    dirty = tuple(sorted({scope for env in envelopes for scope in env.dirty_scope_ids}))
    omitted = sum(env.omitted_count for env in envelopes)
    overflow = sum(env.overflow_count for env in envelopes)
    full_rescan = any(env.full_rescan_required for env in envelopes)
    if worst.state is CoverageState.VERIFIED and not dirty and omitted == 0 and overflow == 0 and not full_rescan:
        return facade.verified_coverage()
    return CoverageEnvelope(
        state=worst.state,
        verdict=worst.verdict,
        reason=worst.reason,
        dirty_scope_ids=dirty,
        omitted_count=omitted,
        overflow_count=overflow,
        full_rescan_required=full_rescan,
    )


def _safe_project_id(facade: QueryFacade, reader: ProjectTruthReader, layout: ProjectLayout) -> str | None:
    try:
        if _schema_lock_cov(facade, layout) is not None:
            return None
        return reader.read_project_identity().project_id.value
    except _PASSTHROUGH_ERRORS:
        raise
    except _READ_ERRORS:
        return None


def _safe_meta(
    facade: QueryFacade,
    layout: ProjectLayout,
    project_id: str | None,
    coverage: CoverageEnvelope,
    warnings: tuple[str, ...] = (),
) -> ObservationMeta:
    return ObservationMeta(
        project_id=project_id,
        shared_root=os.fspath(layout.shared_root),
        runtime_root=None if facade.runtime_root is None else os.fspath(facade.runtime_root),
        coverage=coverage,
        warnings=warnings,
    )


def _machine_lock_key(layout: ProjectLayout, machine_name: MachineName) -> LockKey:
    return LockKey(
        domain="shared",
        rank=SHARED_LOCK_RANKS["MACHINE"],
        path=layout.machine_lock_file(machine_name),
    )


def _has_machine_artifacts(layout: ProjectLayout, machine_name: MachineName) -> bool:
    reg_dir = layout.machine_registration_dir(machine_name)
    candidates = (layout.machine_record_file(machine_name), reg_dir)
    for path in candidates:
        try:
            check_io_boundary(path)
            st = os.lstat(path)
        except _PASSTHROUGH_ERRORS:
            raise
        except FileNotFoundError:
            continue
        except OSError:
            return True
        if stat.S_ISDIR(st.st_mode):
            try:
                if os.listdir(path):
                    return True
            except _PASSTHROUGH_ERRORS:
                raise
            except OSError:
                return True
        else:
            return True
    return False


def _list_registered_machines_readonly(
    facade: QueryFacade,
    reader: ProjectTruthReader,
    layout: ProjectLayout,
) -> tuple[tuple[str, ...], list[str], list[CoverageEnvelope]]:
    """Enumerate active ``eligible`` machine registrations under ``schema`` (10) + ``machine`` (67) locks."""
    machines_dir = layout.machines_dir
    try:
        check_io_boundary(machines_dir)
        st = os.lstat(machines_dir)
    except _PASSTHROUGH_ERRORS:
        raise
    except FileNotFoundError:
        return (), [], []
    except OSError as exc:
        return (
            (),
            [f"machines_dir_unreadable:{type(exc).__name__}"],
            [facade.unverified_coverage(ReasonRef("query", "machines_unreadable"))],
        )
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        return (
            (),
            ["machines_dir_invalid_type"],
            [facade.unverified_coverage(ReasonRef("query", "machines_unreadable"))],
        )
    try:
        names = sorted(os.listdir(machines_dir))
    except _PASSTHROUGH_ERRORS:
        raise
    except OSError as exc:
        return (
            (),
            [f"machines_list_failed:{type(exc).__name__}"],
            [facade.unverified_coverage(ReasonRef("query", "machines_unreadable"))],
        )
    eligible: list[str] = []
    warnings: list[str] = []
    envelopes: list[CoverageEnvelope] = []
    with facade.shared_lock_readonly(_schema_lock_key(layout)) as sk_acq:
        if (sk_cov := facade.coverage_for_lock_failure(sk_acq)) is not None:
            return (), ["schema_lock_unavailable"], [sk_cov]
        for name in names:
            try:
                mname = MachineName(name)
            except ValidationError:
                continue
            entry_path = machines_dir / name
            try:
                check_io_boundary(entry_path)
                est = os.lstat(entry_path)
            except _PASSTHROUGH_ERRORS:
                raise
            except OSError as exc:
                warnings.append(f"machine_dir_unreadable:{name}:{type(exc).__name__}")
                envelopes.append(facade.unverified_coverage(ReasonRef("query", "machine_registration_unreadable")))
                continue
            if stat.S_ISLNK(est.st_mode) or not stat.S_ISDIR(est.st_mode):
                warnings.append(f"machine_dir_invalid_type:{name}")
                envelopes.append(facade.unverified_coverage(ReasonRef("query", "machine_registration_unreadable")))
                continue
            with facade.shared_lock_readonly(_machine_lock_key(layout, mname)) as mk_acq:
                if not mk_acq.acquired:
                    if mk_acq.is_missing:
                        if _has_machine_artifacts(layout, mname):
                            warnings.append(f"machine_lock_missing:{name}")
                            envelopes.append(
                                facade.unverified_coverage(ProjectionReasonCode.FENCE_LOCK_MISSING.to_ref())
                            )
                    else:
                        warnings.append(f"machine_lock_unavailable:{name}")
                        envelopes.append(facade.unverified_coverage(ReasonRef("query", "machine_lock_unavailable")))
                    continue
                try:
                    reg = reader.read_machine_registration(mname, ensure_durable=False)
                except _PASSTHROUGH_ERRORS:
                    raise
                except _READ_ERRORS as exc:
                    warnings.append(f"machine_registration_unreadable:{name}:{type(exc).__name__}")
                    envelopes.append(facade.unverified_coverage(ReasonRef("query", "machine_registration_unreadable")))
                    continue
                if reg is not None and reg.status == "eligible":
                    eligible.append(name)
    return tuple(eligible), warnings, envelopes


def _readiness_hints(exp: TaskReadinessExplanation) -> tuple[HintAction, ...]:
    hints: list[HintAction] = []
    if exp.coverage.state is not CoverageState.VERIFIED:
        hints.append(HintAction(label="Check project status", command="qexp project status"))
    if not exp.found:
        if "task_not_found" in exp.reasons:
            hints.append(HintAction(label="List tasks", command="qexp task list"))
        return tuple(hints)
    if exp.ready:
        hints.append(HintAction(label="Inspect queue", command="qexp queue"))
    elif "task_paused" in exp.reasons:
        hints.append(HintAction(label="Resume paused task", command=f"qexp task resume {exp.task_id}"))
    elif exp.blocking_dependencies:
        hints.append(
            HintAction(label="Inspect blocking dependency", command=f"qexp show {exp.blocking_dependencies[0]}")
        )
    elif exp.group_name and exp.group_dispatch_state and exp.group_dispatch_state != "active":
        hints.append(HintAction(label="Inspect group", command=f"qexp group show {exp.group_name}"))
    elif exp.phase == "failed":
        hints.append(HintAction(label="Diagnose failure", command=f"qexp why {exp.task_id}"))
    return tuple(hints)


def _to_readiness_view(exp: TaskReadinessExplanation, meta: ObservationMeta | None = None) -> TaskReadinessView:
    return TaskReadinessView(
        task_id=exp.task_id,
        found=exp.found,
        ready=exp.ready,
        phase=exp.phase,
        paused=exp.paused,
        group_name=exp.group_name,
        group_dispatch_state=exp.group_dispatch_state,
        lane=exp.lane,
        reasons=exp.reasons,
        blocking_dependencies=exp.blocking_dependencies,
        satisfied_dependencies=exp.satisfied_dependencies,
        group_priority=getattr(exp, "group_priority", None),
        expedited=bool(getattr(exp, "expedited", False)),
        effective_priority=getattr(exp, "effective_priority", None),
        queue_rank=getattr(exp, "queue_rank", None),
        coverage=exp.coverage,
        reason=exp.coverage.reason,
        meta=meta,
        hints=_readiness_hints(exp),
    )


_PS_ENRICH_BUDGET: Final[int] = 20
_PS_LIVE_PHASES: Final[frozenset[str]] = frozenset({"running", "starting", "claimed"})
_PS_PULL_ATTEMPT_PHASES: Final[frozenset[str]] = frozenset({"starting", "running"})


def _ps_progress_payload(obs: Mapping[str, Any]) -> dict[str, Any] | None:
    view = _to_progress_view(obs)
    return None if view is None else view.to_dict()


def _read_verified_archived_exit_code(facade: QueryFacade, layout: ProjectLayout, task: Any) -> int | None:
    ref = task.last_archive_ref
    if ref is None or ref.claim_ref is None:
        return None
    att_p, _, summary = _load_archive_pair(
        facade,
        layout,
        task.task_id,
        ref.attempt_ref,
        ref.claim_ref,
        ref.digest.value,
        [],
    )
    if summary is None or not archive_matches_terminal_task(task, att_p):
        return None
    return summary.exit_code


def _observe_live_progress_cached(
    layout: ProjectLayout,
    reader: ProjectTruthReader,
    agg: Any,
    store: Any,
    ownership: Any,
    registration_cache: dict[str, tuple[Any | None, str | None]],
) -> dict[str, Any]:
    """Observe Push v3 progress reusing cached registration reads (exact parity with ``progress/reader.py``)."""
    att = agg.current_attempt
    claim = agg.active_claim
    if att is None or claim is None:
        return observe_task_progress(layout, agg, store=store, enable_pull=False)
    if agg.control.cleanup_pending:
        return _status_obs("unavailable", "cleanup", agg.task_id.value, att.attempt_id.value)
    if agg.phase == "queued" or (agg.phase == "running" and att.phase == "claimed"):
        return _status_obs("pending", "not_started", agg.task_id.value, att.attempt_id.value)
    if agg.phase != "running" or ownership is None:
        return observe_task_progress(layout, agg, store=store, enable_pull=False)
    reg, read_err = read_machine_registration_cached(reader, claim.machine_name, registration_cache)
    if read_err is not None or reg is None:
        push_obs = _status_obs("unavailable", "registration_unreadable", agg.task_id.value, att.attempt_id.value)
    elif reg.status == "eligible" and reg.registration_generation == claim.registration_generation:
        push_obs = read_push_v3_snapshot(
            layout,
            task_id=agg.task_id,
            attempt_id=att.attempt_id,
            fencing_token=claim.fencing_token,
            registration_generation=claim.registration_generation,
            machine_name=claim.machine_name,
            cleanup_pending=agg.control.cleanup_pending,
            store=store,
        )
    else:
        push_obs = _status_obs("no_report", "registration_superseded", agg.task_id.value, att.attempt_id.value)
    return arbitrate_progress(push_obs, task_phase=agg.phase, attempt_phase=att.phase, pull_fn=None)


def _enrich_ps_rows(
    facade: QueryFacade,
    layout: ProjectLayout,
    reader: ProjectTruthReader,
    rows: Sequence[Any],
    *,
    budget: list[int],
    group_state_cache: dict[str, str | None] | None = None,
    dep_phase_cache: dict[str, str | None] | None = None,
    registration_cache: dict[str, tuple[Any | None, str | None]] | None = None,
    supersede_hints: list[HintAction] | None = None,
    include_dependencies: bool = True,
) -> tuple[dict[str, Any], ...]:
    """Best-effort read-only enrichment of sampled ``ps`` rows (progress, start time, deps, failure reason)."""
    enriched: list[dict[str, Any]] = []
    pull_targets: list[tuple[dict[str, Any], LogPullRequest]] = []
    grp_cache = {} if group_state_cache is None else group_state_cache
    dep_cache = {} if dep_phase_cache is None else dep_phase_cache
    reg_cache = {} if registration_cache is None else registration_cache
    for row in rows:
        item = row.to_dict() if hasattr(row, "to_dict") else dict(row)
        item["depends_on_task_ids"] = None
        phase = str(item.get("phase") or "").lower()
        if budget[0] > 0 and phase in (*_PS_LIVE_PHASES, "queued", "blocked", "succeeded", "failed", "cancelled"):
            budget[0] -= 1
            try:
                agg = reader.read_task(TaskId(str(item["task_id"])), ensure_durable=False)
            except _PASSTHROUGH_ERRORS:
                raise
            except _READ_ERRORS:
                agg = None
            if agg is not None:
                agg_rev = 0 if agg.rev is None else agg.rev.value
                agg_attempt = None if agg.current_attempt is None else agg.current_attempt.attempt_id.value
                if (
                    agg_rev != item.get("source_task_rev")
                    or agg_attempt != item.get("current_attempt_id")
                    or agg.phase != item.get("phase")
                ):
                    agg = None
            if agg is not None:
                frozen_lp = getattr(agg, "live_progress", None)
                if type(frozen_lp) is bool:
                    item["progress_policy_enabled"] = frozen_lp
                if phase not in {"succeeded", "failed", "cancelled"}:
                    item["placement_mode"] = agg.placement.mode.value
                    item["placement_machines"] = tuple(m.value for m in agg.placement.machines)
                loc = verified_attempt_location(facade, layout, agg)
                if loc is not None:
                    item["location"] = loc
                else:
                    item.pop("location", None)
                if (
                    include_dependencies
                    and phase not in {"queued", "blocked"}
                    and (hasattr(agg, "depends_on_blob_ref") or hasattr(agg, "depends_on_task_ids"))
                ):
                    try:
                        all_prereqs = read_task_depends_on_blob(agg, reader)
                    except _PASSTHROUGH_ERRORS:
                        raise
                    except _READ_ERRORS:
                        item["depends_on_task_ids"] = None
                    else:
                        item["depends_on_task_ids"] = tuple(t.value for t in all_prereqs)
                if phase in _PS_LIVE_PHASES:
                    ownership = assess_claim_ownership(reader, agg, registration_cache=reg_cache)
                    if ownership is not None:
                        item["ownership_observation"] = ownership.to_dict()
                        if ownership.unsupervised:
                            item["unsupervised_claim"] = True
                            if is_supersede_attempt_eligible(agg, ownership) and ownership.attempt_id is not None:
                                item["unsupervised_attempt_id"] = ownership.attempt_id
                                if supersede_hints is not None:
                                    supersede_hints.append(
                                        supersede_attempt_hint(
                                            ownership.task_id,
                                            ownership.attempt_id,
                                            ownership.reason,
                                            project_root=layout.shared_root,
                                        )
                                    )
                    if agg.current_attempt is not None:
                        ts = agg.current_attempt.timestamps
                        proc_at = ts.get("process_created_at")
                        run_at = ts.get("running_at")
                        started = proc_at or run_at
                        if isinstance(started, str) and started:
                            item["started_at"] = started
                        if isinstance(proc_at, str) and proc_at:
                            item["process_created_at"] = proc_at
                        if isinstance(run_at, str) and run_at:
                            item["running_at"] = run_at
                    try:
                        prog_obs = _observe_live_progress_cached(
                            layout, reader, agg, facade.store, ownership, reg_cache
                        )
                    except _PASSTHROUGH_ERRORS:
                        raise
                    except _READ_ERRORS:
                        prog_obs = {}
                    if prog_obs:
                        if (pv := _ps_progress_payload(prog_obs)) is not None:
                            item["progress"] = pv
                    if (
                        prog_obs.get("status") != "available"
                        and prog_obs.get("observation_state") == "no_report"
                        and agg.phase == "running"
                        and not agg.control.cleanup_pending
                        and agg.active_claim is not None
                        and agg.current_attempt is not None
                        and agg.current_attempt.phase in _PS_PULL_ATTEMPT_PHASES
                    ):
                        att = agg.current_attempt
                        pull_targets.append(
                            (
                                item,
                                LogPullRequest(
                                    task_id=agg.task_id.value,
                                    attempt_id=att.attempt_id.value,
                                    attempt_number=att.attempt_number,
                                    machine_name=agg.active_claim.machine_name.value,
                                    logs_root=layout.logs_dir,
                                    relative_path=Path(agg.task_id.value) / f"{att.attempt_id.value}.log",
                                ),
                            )
                        )
                elif phase in {"queued", "blocked"}:
                    prereqs = None
                    if include_dependencies:
                        try:
                            prereqs = read_task_depends_on_blob(agg, reader)
                        except _PASSTHROUGH_ERRORS:
                            raise
                        except _READ_ERRORS:
                            prereqs = None
                            item["depends_on_task_ids"] = None
                            item["reason"] = "dependencies_unreadable"
                        else:
                            item["depends_on_task_ids"] = tuple(t.value for t in prereqs)
                    if phase == "queued":
                        if agg.group_name is not None:
                            gkey = agg.group_name.value
                            if gkey not in grp_cache:
                                try:
                                    grp = reader.read_group(agg.group_name, ensure_durable=False)
                                except _PASSTHROUGH_ERRORS:
                                    raise
                                except _READ_ERRORS:
                                    grp = None
                                grp_cache[gkey] = None if grp is None else grp.dispatch_state
                            if grp_cache[gkey] == "paused":
                                item["group_dispatch_paused"] = True
                        if include_dependencies and prereqs:
                            failed_deps: list[str] = []
                            waiting_deps: list[str] = []
                            for dep_tid in prereqs:
                                dkey = dep_tid.value
                                if dkey not in dep_cache:
                                    try:
                                        dep_agg = reader.read_task(dep_tid, ensure_durable=False)
                                    except _PASSTHROUGH_ERRORS:
                                        raise
                                    except _READ_ERRORS:
                                        dep_agg = None
                                    dep_cache[dkey] = None if dep_agg is None else dep_agg.phase
                                dphase = dep_cache[dkey]
                                if dphase in {"failed", "cancelled"}:
                                    failed_deps.append(dkey)
                                elif dphase != "succeeded":
                                    waiting_deps.append(dkey)
                            if failed_deps:
                                item["blocking_dependencies"] = tuple(failed_deps)
                                item["reason"] = "dependencies_blocked"
                            if waiting_deps:
                                item["waiting_dependencies"] = tuple(waiting_deps)
                elif phase in {"succeeded", "failed", "cancelled"}:
                    if phase == "failed":
                        if agg.phase_reason:
                            item["reason"] = agg.phase_reason
                        ec = _read_verified_archived_exit_code(facade, layout, agg)
                        if ec is not None:
                            item["exit_code"] = ec
                    if agg.last_archive_ref is not None:
                        obs = observe_archived_progress(facade, layout, agg)
                        if isinstance(obs, Mapping) and (pv := _ps_progress_payload(obs)) is not None:
                            item["progress"] = pv
        enriched.append(item)
    if pull_targets:
        pulled = pull_progress_batch(tuple(req for _, req in pull_targets))
        for item, req in pull_targets:
            obs = pulled.get(req.attempt_id)
            if (
                isinstance(obs, Mapping)
                and obs.get("status") == "available"
                and isinstance(obs.get("progress"), Mapping)
                and obs.get("task_id") == req.task_id
                and obs.get("attempt_id") == req.attempt_id
            ):
                if (pv := _ps_progress_payload(obs)) is not None:
                    item["progress"] = pv
    return tuple(enriched)


_DEFAULT_RECENT_FAILED_SINCE: Final = object()


def _normalize_now_utc(now_utc: datetime | None) -> datetime:
    if now_utc is None:
        return datetime.now(timezone.utc)
    if not isinstance(now_utc, datetime) or now_utc.tzinfo is None or now_utc.utcoffset() is None:
        raise ValidationError("invalid_now_utc", "now_utc must be a timezone-aware datetime.")
    return now_utc.astimezone(timezone.utc)


def _default_recent_failed_since(now_utc: datetime) -> str:
    return format_utc_seconds(now_utc - timedelta(hours=24))


def build_ps_summary(
    facade: QueryFacade,
    *,
    shared_root: Path | None = None,
    group: str | None = None,
    total_limit: int = 50,
    active_limit: int = 50,
    recent_failed_limit: int = 5,
    recent_terminal_limit: int = 5,
    recent_failed_since: Any = _DEFAULT_RECENT_FAILED_SINCE,
    now_utc: datetime | None = None,
    budget: WorkBudget | None = None,
) -> PsSummaryView:
    """Build a read-only ``ps`` dashboard summary via ``ObservationQueryStore.dashboard_summary``.

    When ``recent_failed_since`` is omitted, a 24-hour UTC cutoff relative to ``now_utc``
    (or current UTC time) is applied. Passing ``recent_failed_since=None`` explicitly
    disables the recency filter on ``recent_failed_sample`` while failure hints remain
    restricted to failures within the 24-hour window.
    """

    def _run() -> PsSummaryView:
        ref_now = _normalize_now_utc(now_utc)
        cutoff_24h = _default_recent_failed_since(ref_now)
        effective_since: str | None = (
            cutoff_24h if recent_failed_since is _DEFAULT_RECENT_FAILED_SINCE else recent_failed_since
        )
        layout, reader = facade.project_layout(shared_root), facade.project_reader(shared_root)
        project_id = _safe_project_id(facade, reader, layout)
        if (lock_cov := _schema_lock_cov(facade, layout)) is not None:
            hint = (HintAction(label="Check project status", command="qexp project status", reason=lock_cov.reason),)
            return PsSummaryView(
                phase_counts={},
                paused_queued_count=0,
                total_tasks=0,
                project_name=project_id,
                group_filter=group,
                coverage=lock_cov,
                reason=lock_cov.reason,
                meta=_safe_meta(facade, layout, project_id, lock_cov),
                hints=hint,
            )
        summary = facade.observation_query_store(shared_root).dashboard_summary(
            total_limit=total_limit,
            active_limit=active_limit,
            recent_failed_limit=recent_failed_limit,
            recent_terminal_limit=recent_terminal_limit,
            group=group,
            recent_failed_since=effective_since,
            budget=facade.cli_query_budget() if budget is None else budget,
        )
        hints: list[HintAction] = []
        if summary.coverage.state is not CoverageState.VERIFIED:
            hints.append(
                HintAction(label="Check project status", command="qexp project status", reason=summary.coverage.reason)
            )
        active_count = sum(summary.phase_counts.get(p, 0) for p in ACTIVE_PHASES)
        cutoff_24h_us = encode_utc_us(cutoff_24h)
        if (
            summary.coverage.state is CoverageState.VERIFIED
            and active_count > 0
            and summary.recent_failed_sample
            and encode_utc_us(summary.recent_failed_sample[0].phase_changed_at) >= cutoff_24h_us
        ):
            hints.append(
                HintAction(
                    label="Inspect recent failure", command=f"qexp why {summary.recent_failed_sample[0].task_id}"
                )
            )
        enrich_budget = [_PS_ENRICH_BUDGET]
        reg_cache: dict[str, tuple[Any | None, str | None]] = {}
        active_rows = _enrich_ps_rows(
            facade,
            layout,
            reader,
            summary.active_sample,
            budget=enrich_budget,
            registration_cache=reg_cache,
            supersede_hints=hints,
        )
        failed_rows = _enrich_ps_rows(
            facade, layout, reader, summary.recent_failed_sample, budget=enrich_budget, registration_cache=reg_cache
        )
        return PsSummaryView(
            phase_counts=dict(summary.phase_counts),
            paused_queued_count=summary.paused_queued_count,
            total_tasks=summary.total_tasks,
            active_sample=active_rows,
            recent_failed_sample=failed_rows,
            recent_terminal_sample=tuple(
                {**row.to_dict(), "depends_on_task_ids": None} for row in summary.recent_terminal_sample
            ),
            sampled_tasks=tuple({**row.to_dict(), "depends_on_task_ids": None} for row in summary.sampled_tasks),
            project_name=project_id,
            group_filter=group,
            coverage=summary.coverage,
            reason=summary.coverage.reason,
            meta=_safe_meta(facade, layout, project_id, summary.coverage),
            hints=tuple(hints),
        )

    return facade.run_read_only(_run)


def build_history_page(
    facade: QueryFacade,
    *,
    shared_root: Path | None = None,
    phase: str | None = None,
    group: str | None = None,
    name: str | None = None,
    paused: bool | None = None,
    lane: str | None = None,
    limit: int = 20,
    cursor: str | None = None,
    candidate_limit: int | None = None,
    budget: WorkBudget | None = None,
) -> HistoryPageView:
    """Return a paginated terminal history view preserving empty-page and cursor semantics."""

    def _run() -> HistoryPageView:
        layout, reader = facade.project_layout(shared_root), facade.project_reader(shared_root)
        project_id = _safe_project_id(facade, reader, layout)
        if (lock_cov := _schema_lock_cov(facade, layout)) is not None:
            return HistoryPageView(
                items=(),
                next_cursor=None,
                has_more=False,
                total_matched=None,
                scanned_count=0,
                phase_filter=phase,
                group_filter=group,
                page_size=limit,
                coverage=lock_cov,
                reason=lock_cov.reason,
                meta=_safe_meta(facade, layout, project_id, lock_cov),
            )
        page = facade.observation_query_store(shared_root).list_history(
            phase=phase,
            group=group,
            name=name,
            paused=paused,
            lane=lane,
            page_size=limit,
            cursor=cursor,
            candidate_limit=candidate_limit,
            budget=facade.cli_query_budget() if budget is None else budget,
        )
        return HistoryPageView(
            items=tuple(row.to_dict() for row in page.items),
            next_cursor=page.next_cursor,
            has_more=page.has_more,
            total_matched=page.total_matched,
            scanned_count=page.scanned_count,
            stop_reason=page.stop_reason,
            phase_filter=phase,
            group_filter=group,
            page_size=limit,
            coverage=page.coverage,
            reason=page.coverage.reason,
            meta=_safe_meta(facade, layout, project_id, page.coverage),
        )

    return facade.run_read_only(_run)


def explain_task_readiness(
    facade: QueryFacade,
    task_id: TaskId | str,
    *,
    shared_root: Path | None = None,
) -> TaskReadinessView:
    """Explain scheduling readiness and blockers for one task with actionable hints."""

    def _run() -> TaskReadinessView:
        layout, reader = facade.project_layout(shared_root), facade.project_reader(shared_root)
        project_id = _safe_project_id(facade, reader, layout)
        if (lock_cov := _schema_lock_cov(facade, layout)) is not None:
            hint = (HintAction(label="Check project status", command="qexp project status", reason=lock_cov.reason),)
            return TaskReadinessView(
                task_id=task_id.value if type(task_id) is TaskId else str(task_id),
                found=False,
                ready=False,
                reasons=("schema_lock_unavailable",),
                coverage=lock_cov,
                reason=lock_cov.reason,
                meta=_safe_meta(facade, layout, project_id, lock_cov),
                hints=hint,
            )
        exp = facade.observation_query_store(shared_root).explain_task_readiness(task_id)
        return _to_readiness_view(exp, _safe_meta(facade, layout, project_id, exp.coverage))

    return facade.run_read_only(_run)


def inspect_project_status(
    facade: QueryFacade,
    *,
    shared_root: Path | None = None,
    task_ids: Sequence[TaskId | str] = (),
    include_readiness: bool = True,
    readiness_limit: int = 20,
) -> ProjectStatusView:
    """Inspect project schema, identity, dashboard summary, active machines, and task readiness."""

    def _run() -> ProjectStatusView:
        layout = facade.project_layout(shared_root)
        reader = facade.project_reader(shared_root)
        obs_store = facade.observation_query_store(shared_root)
        envelopes: list[CoverageEnvelope] = []
        warnings: list[str] = []
        project_id: str | None = None
        schema_format: int | None = None
        mount_qualified: bool | None = None
        machines: tuple[str, ...] = ()

        if (lock_cov := _schema_lock_cov(facade, layout)) is not None:
            envelopes.append(lock_cov)
            warnings.append("schema_lock_unavailable")
        else:
            try:
                schema_format = reader.read_project_schema().format
            except _PASSTHROUGH_ERRORS:
                raise
            except _READ_ERRORS as exc:
                envelopes.append(facade.unverified_coverage(ReasonRef("query", "schema_unreadable")))
                warnings.append(f"schema_unreadable:{type(exc).__name__}")
            try:
                project_id = reader.read_project_identity().project_id.value
            except _PASSTHROUGH_ERRORS:
                raise
            except _READ_ERRORS as exc:
                envelopes.append(facade.unverified_coverage(ReasonRef("query", "identity_unreadable")))
                warnings.append(f"identity_unreadable:{type(exc).__name__}")
            try:
                qual = reader.read_mount_qualification()
                mount_qualified = None if qual is None else bool(qual.qualified)
            except _PASSTHROUGH_ERRORS:
                raise
            except _READ_ERRORS:
                mount_qualified = None
                warnings.append("mount_qualification_unreadable")
            machines, m_warn, m_envs = _list_registered_machines_readonly(facade, reader, layout)
            warnings.extend(m_warn)
            envelopes.extend(m_envs)

        summary = obs_store.dashboard_summary(
            total_limit=max(0, readiness_limit),
            active_limit=max(0, readiness_limit),
            recent_failed_limit=0,
            recent_terminal_limit=0,
            budget=facade.cli_query_budget(),
        )
        envelopes.append(summary.coverage)

        readiness_views: list[TaskReadinessView] = []
        if include_readiness and readiness_limit > 0 and lock_cov is None:
            targets: list[TaskId | str] = (
                list(itertools.islice(task_ids, readiness_limit))
                if task_ids
                else [row.task_id for row in summary.active_sample[:readiness_limit]]
            )
            for target in targets:
                exp = obs_store.explain_task_readiness(target)
                envelopes.append(exp.coverage)
                readiness_views.append(_to_readiness_view(exp))

        coverage = _merge_envelopes(envelopes, facade)
        proj_arg = f"-p {shlex.quote(os.fspath(layout.shared_root))}"
        hints: list[HintAction] = []
        if coverage.state is not CoverageState.VERIFIED:
            hints.append(
                HintAction(
                    label="Verify project integrity",
                    command=f"qexp admin check {proj_arg}",
                    reason=coverage.reason,
                )
            )
        if mount_qualified is False:
            hints.append(
                HintAction(
                    label="Diagnose shared mount",
                    command=f"qexp admin qualify-mount {proj_arg}",
                )
            )
        if lock_cov is None:
            ref_now = datetime.now(timezone.utc)
            cap = max(0, readiness_limit)
            res_targets: list[TaskId | str] = (
                list(itertools.islice(task_ids, cap))
                if task_ids
                else [row.task_id for row in summary.active_sample[:cap]]
            )
            for target in res_targets:
                tid = target if type(target) is TaskId else None
                if tid is None:
                    try:
                        tid = TaskId(str(target))
                    except ValidationError:
                        continue
                try:
                    agg = reader.read_task(tid, ensure_durable=False)
                except _PASSTHROUGH_ERRORS:
                    raise
                except _READ_ERRORS:
                    continue
                if agg is None:
                    continue
                claim = agg.active_claim
                att = agg.current_attempt
                if (
                    claim is None
                    or claim.authority_mode is not AuthorityMode.BOUNDED_LEASE
                    or (att is not None and att.phase != "claimed")
                ):
                    continue
                try:
                    lease_rec = read_task_lease(
                        layout, storage=facade.store, task_id=tid, fencing_token=claim.fencing_token
                    )
                except _PASSTHROUGH_ERRORS:
                    raise
                except _READ_ERRORS:
                    continue
                raw_exp = lease_rec.lease_expires_at if lease_rec is not None else claim.initial_lease_expires_at
                if raw_exp is None:
                    continue
                try:
                    exp_dt = parse_utc_strict(raw_exp)
                except ValidationError:
                    continue
                if lease_rec is not None:
                    holder_bound = float(lease_rec.clock_error_bound_seconds)
                else:
                    ce = getattr(claim, "clock_evidence", None)
                    raw_bound = ce.get("bound_seconds") if isinstance(ce, Mapping) else None
                    holder_bound = (
                        float(raw_bound)
                        if isinstance(raw_bound, (int, float))
                        and not isinstance(raw_bound, bool)
                        and math.isfinite(raw_bound)
                        and raw_bound >= 0.0
                        else 0.0
                    )
                if can_reclaim_prelaunch_lease(exp_dt, holder_bound, holder_bound, now_utc=ref_now):
                    token = f"reservation:{claim.attempt_id.value}:{claim.fencing_token.value}"
                    tid_s = agg.task_id.value
                    unstick_cmd = (
                        f"qexp admin unstick {proj_arg} --expected-target {token} -- {tid_s}"
                        if tid_s.startswith("-")
                        else f"qexp admin unstick {tid_s} --expected-target {token} {proj_arg}"
                    )
                    hints.append(
                        HintAction(
                            label="Recover expired reservation",
                            command=unstick_cmd,
                            reason=ReasonRef("claim", "prelaunch_lease_expired"),
                        )
                    )
        blocked = [rv for rv in readiness_views if rv.found and rv.phase == "queued" and not rv.ready]
        if blocked:
            hints.append(HintAction(label="Inspect blocked task", command=f"qexp why {blocked[0].task_id}"))

        if project_id is not None and facade.runtime_root is not None:
            try:
                from ...kernel import QexpError
                from ...machine import ProjectRegistry
                from .agent_health import _assess_binding_name_mismatch, _read_lifecycle_and_identity

                mpaths = facade.machine_paths(facade.runtime_root)
                _cfg_warns: list[str] = []
                _, cfg, _, _ = _read_lifecycle_and_identity(mpaths, _cfg_warns)
                configured_name = cfg.machine_name.value if cfg is not None else None
                if configured_name is not None:
                    local_reg = ProjectRegistry(mpaths).load_uncached()
                    local_binding = next((b for b in local_reg.bindings if b.project_id.value == project_id), None)
                    mismatch = _assess_binding_name_mismatch(local_binding, configured_name)
                    if mismatch is not None:
                        b_name = mismatch["binding_machine_name"]
                        c_name = mismatch["configured_machine_name"]
                        opts = mismatch["repair_options"]
                        warnings.append(f"name_mismatch: binding={b_name} configured={c_name}")
                        hints.append(
                            HintAction(
                                label=f"Machine name mismatch: binding={b_name}, configured={c_name}",
                                command=opts[0],
                                reason=ReasonRef("machine", "name_mismatch"),
                            )
                        )
                        hints.append(
                            HintAction(
                                label="Or disable, drain, remove, and re-register project",
                                command=opts[1],
                                reason=ReasonRef("machine", "name_mismatch"),
                            )
                        )
            except _PASSTHROUGH_ERRORS:
                raise
            except (QexpError, *_READ_ERRORS):
                pass

        warn_tuple = tuple(warnings)
        return ProjectStatusView(
            project_id=project_id,
            shared_root=os.fspath(layout.shared_root),
            schema_format=schema_format,
            phase_counts=dict(summary.phase_counts),
            total_tasks=summary.total_tasks,
            registered_machines=machines,
            mount_qualified=mount_qualified,
            readiness=tuple(readiness_views),
            coverage=coverage,
            reason=coverage.reason,
            warnings=warn_tuple,
            meta=_safe_meta(facade, layout, project_id, coverage, warn_tuple),
            hints=tuple(hints),
        )

    return facade.run_read_only(_run)


__all__ = (
    "build_history_page",
    "build_ps_summary",
    "explain_task_readiness",
    "inspect_project_status",
)
