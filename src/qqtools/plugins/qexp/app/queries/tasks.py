"""Strictly read-only task inspection, listing, readiness, attempt, and log queries.

Every public query runs inside ``QueryFacade.run_read_only(...)`` with zero disk
writes, zero directory/lock creation, and honest ``CoverageEnvelope`` results.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ... import kernel
from ...project.layout import read_confined_log_tail
from ...projections.coverage.vector import CoverageEnvelope, CoverageState
from ._task_io import (
    DEFAULT_FAILURE_TAIL_BYTES,
    DEFAULT_LOG_RANGE_MAX_BYTES,
    DEFAULT_PULL_MAX_BYTES,
    DEFAULT_PULL_TIMEOUT_SECONDS,
    PASSTHROUGH_ERRORS,
    READ_ERRORS,
    attempt_detail,
    collect_attempts,
    coverage_from_warnings,
    latest_attempt_key,
    observe_live_progress,
    parse_aid,
    parse_tid,
    read_deps,
    read_log_bytes,
    read_task_safe,
    reason_ref,
    safe_meta,
    schema_lock_cov,
    task_selection_signature,
    validate_log_path_safe,
)
from .facade import QueryFacade
from .models import (
    AttemptDetailView,
    HintAction,
    TaskAttemptsView,
    TaskListView,
    TaskLogRangeView,
    TaskPageView,
    TaskShowView,
    TaskWhyView,
)


def _task_hints(tid: str, task: Any | None, blocking: tuple[str, ...]) -> tuple[HintAction, ...]:
    if task is None:
        return (HintAction("List tasks", "qexp task list"),)
    if task.phase == "failed":
        return (HintAction("Diagnose failure", f"qexp why {tid}"),)
    if blocking:
        return (HintAction("Inspect blocking dependency", f"qexp show {blocking[0]}"),)
    if task.phase == "queued":
        label, cmd = ("Resume paused task", "task resume") if task.scheduling.paused else ("Explain readiness", "why")
        return (HintAction(label, f"qexp {cmd} {tid}"),)
    return ()


def inspect_current_task(
    facade: QueryFacade,
    task_id: kernel.TaskId | str,
    *,
    shared_root: Path | None = None,
    enable_pull: bool = True,
    pull_fn: Any = None,
    max_pull_bytes: int = DEFAULT_PULL_MAX_BYTES,
    pull_timeout_seconds: float = DEFAULT_PULL_TIMEOUT_SECONDS,
) -> TaskShowView:
    """Inspect a task with a concurrent double-read signature fence."""

    def _run() -> TaskShowView:
        layout, reader = facade.project_layout(shared_root), facade.project_reader(shared_root)

        def _unavail(
            tid_s: str, phase: str, cov: CoverageEnvelope, r: kernel.ReasonRef | None, **kw: Any
        ) -> TaskShowView:
            warn, name = kw.pop("warnings", ()), kw.pop("name", tid_s)
            meta = safe_meta(facade, reader, layout, cov, warn)
            return TaskShowView(
                tid_s,
                name,
                phase,
                observation_state="unavailable",
                coverage=cov,
                reason=r,
                warnings=warn,
                meta=meta,
                **kw,
            )

        if (tid := parse_tid(task_id)) is None:
            r = reason_ref("invalid_task_id")
            return _unavail(str(task_id), "unknown", facade.unverified_coverage(r), r)
        if (lock_cov := schema_lock_cov(facade, layout)) is not None:
            return _unavail(
                tid.value,
                "unknown",
                lock_cov,
                lock_cov.reason,
                hints=(HintAction("Check project status", "qexp project status"),),
            )
        task_1, read_err = read_task_safe(reader, tid)
        if read_err is not None:
            r = reason_ref("task_unreadable")
            return _unavail(tid.value, "unknown", facade.unverified_coverage(r), r, warnings=(read_err,))
        if task_1 is None:
            try:
                gone = reader.read_task_tombstone(tid, ensure_durable=False) is not None
            except PASSTHROUGH_ERRORS:
                raise
            except READ_ERRORS:
                gone = False
            r = reason_ref("task_cleaned" if gone else "task_not_found")
            return _unavail(
                tid.value,
                "cleaned" if gone else "missing",
                facade.verified_coverage(),
                r,
                hints=_task_hints(tid.value, None, ()),
            )

        sig_1 = task_selection_signature(task_1)
        progress = observe_live_progress(
            facade, layout, task_1, enable_pull, pull_fn, max_pull_bytes, pull_timeout_seconds
        )
        attempts, warnings = collect_attempts(facade, reader, layout, tid, task_1)
        detail = (
            attempt_detail(layout, tid, task_1, attempts[latest_attempt_key(attempts)], progress) if attempts else None
        )
        deps, blocking, dep_warn = read_deps(task_1, reader)
        warnings.extend(dep_warn)
        task_2, err_2 = read_task_safe(reader, tid)
        if err_2 is not None or task_2 is None or task_selection_signature(task_2) != sig_1:
            r = reason_ref("concurrent_transition")
            return _unavail(
                tid.value,
                task_1.phase,
                facade.unverified_coverage(r, verdict=kernel.ProofVerdict.STALE),
                r,
                name=task_1.name,
                warnings=("concurrent_transition_detected",),
                hints=(HintAction("Retry task inspection", f"qexp show {tid.value}", r),),
                group_name=task_1.group_name.value if task_1.group_name else None,
                lane=task_1.spec_ref.lane.value,
            )
        cov = coverage_from_warnings(facade, warnings)
        if dep_warn and cov.state is CoverageState.VERIFIED:
            cov = facade.incomplete_coverage(reason_ref("dependency_unverified"))
        wt = tuple(warnings)
        raw_cmd: tuple[str, ...] | None = None
        try:
            raw_spec = (
                reader.read_blob(task_1.spec_ref.blob_ref)
                if task_1.spec_ref.blob_ref is not None
                else task_1.spec_ref.inline_spec
            )
        except PASSTHROUGH_ERRORS:
            raise
        except READ_ERRORS:
            raw_spec = None
        if isinstance(raw_spec, Mapping):
            cmd_val = raw_spec.get("command")
            if isinstance(cmd_val, (list, tuple)) and all(isinstance(x, str) for x in cmd_val) and cmd_val:
                raw_cmd = tuple(cmd_val)
        return TaskShowView(
            tid.value,
            task_1.name,
            task_1.phase,
            task_1.group_name.value if task_1.group_name else None,
            task_1.spec_ref.lane.value,
            task_1.scheduling.paused,
            task_1.spec_ref.requested_gpus,
            task_1.spec_ref.requested_cpus,
            task_1.scheduling.queue_rank,
            task_1.placement.mode.value,
            tuple(m.value for m in task_1.placement.machines),
            task_1.created_at,
            task_1.phase_changed_at,
            detail,
            len(attempts),
            progress,
            deps,
            blocking,
            "available",
            raw_cmd,
            coverage=cov,
            reason=reason_ref(task_1.phase_reason, "task") if task_1.phase_reason else None,
            warnings=wt,
            meta=safe_meta(facade, reader, layout, cov, wt),
            hints=_task_hints(tid.value, task_1, blocking),
        )

    return facade.run_read_only(_run)


def inspect_task(
    facade: QueryFacade,
    task_id: kernel.TaskId | str,
    *,
    shared_root: Path | None = None,
    enable_pull: bool = True,
    pull_fn: Any = None,
    max_pull_bytes: int = DEFAULT_PULL_MAX_BYTES,
    pull_timeout_seconds: float = DEFAULT_PULL_TIMEOUT_SECONDS,
) -> TaskShowView:
    """Read-only inspection of one task's current state, attempt, dependencies, and progress."""
    return inspect_current_task(
        facade,
        task_id,
        shared_root=shared_root,
        enable_pull=enable_pull,
        pull_fn=pull_fn,
        max_pull_bytes=max_pull_bytes,
        pull_timeout_seconds=pull_timeout_seconds,
    )


def list_tasks_page(
    facade: QueryFacade,
    *,
    shared_root: Path | None = None,
    phase: str | None = None,
    group: str | None = None,
    name: str | None = None,
    paused: bool | None = None,
    lane: str | None = None,
    page_size: int = 50,
    cursor: str | None = None,
    candidate_limit: int | None = None,
    budget: kernel.WorkBudget | None = None,
) -> TaskPageView:
    """Return a deterministically ordered task page from ``ObservationQueryStore.list_tasks``."""

    def _run() -> TaskPageView:
        layout, reader = facade.project_layout(shared_root), facade.project_reader(shared_root)
        if (lock_cov := schema_lock_cov(facade, layout)) is not None:
            return TaskPageView(
                (),
                None,
                False,
                None,
                0,
                coverage=lock_cov,
                reason=lock_cov.reason,
                meta=safe_meta(facade, reader, layout, lock_cov),
            )
        pg = facade.observation_query_store(shared_root).list_tasks(
            phase=phase,
            group=group,
            name=name,
            paused=paused,
            lane=lane,
            page_size=page_size,
            cursor=cursor,
            candidate_limit=candidate_limit,
            budget=facade.cli_query_budget() if budget is None else budget,
        )
        return TaskPageView(
            tuple(r.to_dict() for r in pg.items),
            pg.next_cursor,
            pg.has_more,
            pg.total_matched,
            pg.scanned_count,
            pg.stop_reason,
            coverage=pg.coverage,
            reason=pg.coverage.reason,
            meta=safe_meta(facade, reader, layout, pg.coverage),
        )

    return facade.run_read_only(_run)


def list_tasks(
    facade: QueryFacade,
    *,
    shared_root: Path | None = None,
    phase: str | None = None,
    group: str | None = None,
    name: str | None = None,
    paused: bool | None = None,
    lane: str | None = None,
    limit: int = 50,
    candidate_limit: int | None = None,
    budget: kernel.WorkBudget | None = None,
) -> TaskListView:
    """Return a bounded task list view from ``ObservationQueryStore.list_tasks``."""
    pg = list_tasks_page(
        facade,
        shared_root=shared_root,
        phase=phase,
        group=group,
        name=name,
        paused=paused,
        lane=lane,
        page_size=limit,
        candidate_limit=candidate_limit,
        budget=budget,
    )
    raw_f = (("phase", phase), ("group", group), ("name", name), ("paused", paused), ("lane", lane))
    filters = {k: v for k, v in raw_f if v is not None}
    return TaskListView(
        pg.items, pg.total_matched, pg.scanned_count, filters, coverage=pg.coverage, reason=pg.reason, meta=pg.meta
    )


def build_task_why(
    facade: QueryFacade,
    task_id: kernel.TaskId | str,
    *,
    shared_root: Path | None = None,
    failure_log_tail_bytes: int = DEFAULT_FAILURE_TAIL_BYTES,
) -> TaskWhyView:
    """Explain why a task is waiting, running, or failed with confined failure log tail."""

    def _run() -> TaskWhyView:
        layout, reader = facade.project_layout(shared_root), facade.project_reader(shared_root)
        if (tid := parse_tid(task_id)) is None:
            r = reason_ref("invalid_task_id")
            cov = facade.unverified_coverage(r)
            return TaskWhyView(
                str(task_id),
                "unknown",
                False,
                "Invalid task ID.",
                ("invalid_task_id",),
                coverage=cov,
                reason=r,
                meta=safe_meta(facade, reader, layout, cov),
            )
        if (lock_cov := schema_lock_cov(facade, layout)) is not None:
            return TaskWhyView(
                tid.value,
                "unknown",
                False,
                "Schema lock unavailable.",
                ("schema_lock_unavailable",),
                coverage=lock_cov,
                reason=lock_cov.reason,
                meta=safe_meta(facade, reader, layout, lock_cov),
                hints=(HintAction("Check project status", "qexp project status", lock_cov.reason),),
            )
        exp = facade.observation_query_store(shared_root).explain_task_readiness(tid)
        task, task_err = read_task_safe(reader, tid) if exp.found else (None, None)
        attempts, warnings = collect_attempts(facade, reader, layout, tid, task)
        if task_err is not None:
            warnings.append(f"task_unreadable:{task_err}")
        last = attempts[latest_attempt_key(attempts)][2] if attempts else None
        is_failed = exp.phase == "failed"
        tail_text: str | None = None
        if is_failed and last and failure_log_tail_bytes > 0 and (aid := parse_aid(last.attempt_id, tid)):
            cap = min(failure_log_tail_bytes, DEFAULT_LOG_RANGE_MAX_BYTES)
            tail = read_confined_log_tail(layout.logs_dir, Path(tid.value) / f"{aid.value}.log", max_bytes=cap)
            tail_text = tail[0] if tail else None
        cov = exp.coverage
        if warnings and cov.state is CoverageState.VERIFIED:
            cov = coverage_from_warnings(facade, warnings, fatal_code="task_unreadable" if task_err else None)
        hints: list[HintAction] = []
        if cov.state is not CoverageState.VERIFIED:
            hints.append(HintAction("Check project status", "qexp project status"))
        if exp.blocking_dependencies:
            hints.append(HintAction("Inspect blocking dependency", f"qexp show {exp.blocking_dependencies[0]}"))
        if "task_paused" in exp.reasons:
            hints.append(HintAction("Resume paused task", f"qexp task resume {tid.value}"))
        if is_failed and last:
            hints.extend(
                (
                    HintAction("Inspect attempt logs", f"qexp logs {tid.value}"),
                    HintAction("Retry failed task", f"qexp retry {tid.value}"),
                )
            )
        if not exp.found:
            summary = f"Task {tid.value} unavailable: {', '.join(exp.reasons)}."
        elif exp.ready:
            summary = f"Task {tid.value} is ready to schedule."
        elif is_failed:
            note = f" (exit {last.exit_code})" if last and last.exit_code is not None else ""
            summary = f"Task {tid.value} failed{note}."
        else:
            summary = f"Task {tid.value} is {exp.phase}: {', '.join(exp.reasons)}."
        wt = tuple(warnings)
        return TaskWhyView(
            tid.value,
            exp.phase or "unknown",
            exp.ready,
            summary,
            exp.reasons,
            exp.blocking_dependencies,
            exp.satisfied_dependencies,
            exp.group_name,
            exp.group_dispatch_state,
            tail_text,
            last,
            coverage=cov,
            reason=cov.reason,
            warnings=wt,
            meta=safe_meta(facade, reader, layout, cov, wt),
            hints=tuple(hints),
        )

    return facade.run_read_only(_run)


def list_task_attempts(
    facade: QueryFacade, task_id: kernel.TaskId | str, *, shared_root: Path | None = None
) -> TaskAttemptsView:
    """List live, detached, and committed-archived attempts for a task without mutating state."""

    def _run() -> TaskAttemptsView:
        layout, reader = facade.project_layout(shared_root), facade.project_reader(shared_root)
        if (tid := parse_tid(task_id)) is None:
            r = reason_ref("invalid_task_id")
            return TaskAttemptsView(str(task_id), (), coverage=facade.unverified_coverage(r), reason=r)
        if (lock_cov := schema_lock_cov(facade, layout)) is not None:
            return TaskAttemptsView(tid.value, (), coverage=lock_cov, reason=lock_cov.reason)
        task, task_err = read_task_safe(reader, tid)
        if task_err is not None:
            r = reason_ref("task_unreadable")
            return TaskAttemptsView(
                tid.value, (), coverage=facade.unverified_coverage(r), reason=r, warnings=(task_err,)
            )
        if task is None:
            try:
                gone = reader.read_task_tombstone(tid, ensure_durable=False) is not None
            except PASSTHROUGH_ERRORS:
                raise
            except READ_ERRORS:
                gone = False
            r = reason_ref("task_cleaned" if gone else "task_not_found")
            return TaskAttemptsView(tid.value, (), 0, coverage=facade.verified_coverage(), reason=r)
        merged, warnings = collect_attempts(facade, reader, layout, tid, task)
        ordered = tuple(v[2] for _, v in sorted(merged.items(), key=lambda kv: (kv[1][2].attempt_number, kv[0])))
        cov = coverage_from_warnings(facade, warnings)
        return TaskAttemptsView(
            tid.value, ordered, len(ordered), coverage=cov, reason=cov.reason, warnings=tuple(warnings)
        )

    return facade.run_read_only(_run)


def show_task_attempt(
    facade: QueryFacade,
    task_id: kernel.TaskId | str,
    attempt_id: kernel.AttemptId | str | None = None,
    *,
    shared_root: Path | None = None,
    enable_pull: bool = True,
    pull_fn: Any = None,
    max_pull_bytes: int = DEFAULT_PULL_MAX_BYTES,
    pull_timeout_seconds: float = DEFAULT_PULL_TIMEOUT_SECONDS,
) -> AttemptDetailView | None:
    """Return detailed read-only metadata for one attempt, preserving archive/digest warnings."""

    def _run() -> AttemptDetailView | None:
        layout, reader = facade.project_layout(shared_root), facade.project_reader(shared_root)
        tid = parse_tid(task_id)
        target = None if tid is None or attempt_id is None else parse_aid(attempt_id, tid)
        if tid is None or (attempt_id is not None and target is None):
            return None
        if (lock_cov := schema_lock_cov(facade, layout)) is not None:
            return AttemptDetailView(
                target.value if target else "unavailable",
                tid.value,
                target.attempt_number if target else 1,
                "unavailable",
                reason=lock_cov.reason,
            )
        task, task_err = read_task_safe(reader, tid)
        if task_err is not None:
            return AttemptDetailView(
                target.value if target else "unavailable",
                tid.value,
                target.attempt_number if target else 1,
                "unavailable",
                reason=reason_ref("task_unreadable"),
            )
        if task is None:
            return None
        merged, warnings = collect_attempts(facade, reader, layout, tid, task)
        cov = coverage_from_warnings(facade, warnings)
        if target is None and warnings and cov.state is not CoverageState.VERIFIED:
            return AttemptDetailView(
                "unavailable",
                tid.value,
                1,
                "unavailable",
                reason=cov.reason,
            )
        entry = merged.get(target.value if target else latest_attempt_key(merged)) if merged else None
        if entry is None:
            if warnings:
                return AttemptDetailView(
                    target.value if target else "unavailable",
                    tid.value,
                    target.attempt_number if target else 1,
                    "unavailable",
                    reason=cov.reason,
                )
            return None
        is_live = bool(task.current_attempt and task.current_attempt.attempt_id.value == entry[2].attempt_id)
        prog = (
            observe_live_progress(facade, layout, task, enable_pull, pull_fn, max_pull_bytes, pull_timeout_seconds)
            if is_live
            else None
        )
        view = attempt_detail(layout, tid, task, entry, prog)
        if warnings and cov.state is not CoverageState.VERIFIED and view.reason is None:
            # Propagate degraded archive/digest status cleanly when no more specific reason exists.
            return AttemptDetailView(
                **{
                    **{
                        k: getattr(view, k)
                        for k in (
                            "attempt_id",
                            "task_id",
                            "attempt_number",
                            "phase",
                            "machine_name",
                            "lane",
                            "started_at",
                            "ended_at",
                            "exit_code",
                            "gpu_ids",
                            "cpu_slots",
                            "fencing_token",
                            "launch_id",
                            "log_path",
                            "evidence",
                            "progress",
                        )
                    },
                    "reason": cov.reason,
                }
            )
        return view

    return facade.run_read_only(_run)


def read_task_log_range(
    facade: QueryFacade,
    task_id: kernel.TaskId | str,
    *,
    attempt_id: kernel.AttemptId | str | None = None,
    tail_bytes: int = DEFAULT_LOG_RANGE_MAX_BYTES,
    offset: int | None = None,
    max_bytes: int = DEFAULT_LOG_RANGE_MAX_BYTES,
    shared_root: Path | None = None,
) -> TaskLogRangeView:
    """Safely read a bounded raw-byte range or tail of an attempt's shared log (``O_NOFOLLOW``)."""

    def _run() -> TaskLogRangeView:
        def _empty(
            t: str,
            a: str | None,
            cov: CoverageEnvelope,
            r: kernel.ReasonRef | None,
            off: int = 0,
            warn: tuple[str, ...] = (),
        ) -> TaskLogRangeView:
            return TaskLogRangeView(t, a, None, "", off, 0, None, True, coverage=cov, reason=r, warnings=warn)

        layout, reader = facade.project_layout(shared_root), facade.project_reader(shared_root)
        if (tid := parse_tid(task_id)) is None:
            r = reason_ref("invalid_task_id")
            return _empty(str(task_id), None, facade.unverified_coverage(r), r)
        kernel.require_strict_int(tail_bytes, "tail_bytes", min_value=1)
        kernel.require_strict_int(max_bytes, "max_bytes", min_value=1)
        if offset is not None:
            kernel.require_strict_int(offset, "offset", min_value=0)
        if (lock_cov := schema_lock_cov(facade, layout)) is not None:
            aid_s = (
                attempt_id.value
                if type(attempt_id) is kernel.AttemptId
                else (str(attempt_id) if attempt_id is not None else None)
            )
            return _empty(tid.value, aid_s, lock_cov, lock_cov.reason, offset or 0)
        aid: kernel.AttemptId | None = None
        warnings: list[str] = []
        if attempt_id is not None:
            if (aid := parse_aid(attempt_id, tid)) is None:
                r = reason_ref("invalid_attempt_id")
                return _empty(tid.value, str(attempt_id), facade.unverified_coverage(r), r, offset or 0)
        else:
            task, task_err = read_task_safe(reader, tid)
            if task_err is not None:
                r = reason_ref("task_unreadable")
                return _empty(tid.value, None, facade.unverified_coverage(r), r, offset or 0, (task_err,))
            if task and task.current_attempt:
                aid = task.current_attempt.attempt_id
            elif task:
                merged, warnings = collect_attempts(facade, reader, layout, tid, task)
                if merged:
                    aid = parse_aid(latest_attempt_key(merged), tid)
        if aid is None:
            cov = coverage_from_warnings(facade, warnings)
            return _empty(
                tid.value,
                None,
                cov,
                cov.reason if warnings else reason_ref("attempt_not_found"),
                offset or 0,
                tuple(warnings),
            )
        log_path, path_err = validate_log_path_safe(layout, tid, aid)
        if log_path is None or path_err is not None:
            r = reason_ref(path_err or "unsafe_log_path")
            return _empty(tid.value, aid.value, facade.unverified_coverage(r), r, offset or 0, tuple(warnings))
        cap = min(tail_bytes if offset is None else max_bytes, DEFAULT_LOG_RANGE_MAX_BYTES)
        res = read_log_bytes(layout.logs_dir, Path(tid.value) / f"{aid.value}.log", offset=offset, max_bytes=cap)
        if res[1] is None:
            err_code = res[0]
            r = reason_ref(err_code)
            cov = (
                coverage_from_warnings(facade, warnings)
                if (err_code == "log_not_found" and warnings)
                else (facade.verified_coverage() if err_code == "log_not_found" else facade.unverified_coverage(r))
            )
            return _empty(tid.value, aid.value, cov, r, offset or 0, tuple(warnings))
        content, start, raw_n, total, eof = res  # type: ignore[misc]
        cov = coverage_from_warnings(facade, warnings)
        return TaskLogRangeView(
            tid.value,
            aid.value,
            str(log_path),
            content,
            start,
            raw_n,
            total,
            eof,
            coverage=cov,
            reason=cov.reason,
            warnings=tuple(warnings),
        )

    return facade.run_read_only(_run)


__all__ = (
    "DEFAULT_FAILURE_TAIL_BYTES",
    "DEFAULT_LOG_RANGE_MAX_BYTES",
    "DEFAULT_PULL_MAX_BYTES",
    "DEFAULT_PULL_TIMEOUT_SECONDS",
    "build_task_why",
    "inspect_current_task",
    "inspect_task",
    "list_task_attempts",
    "list_tasks",
    "list_tasks_page",
    "read_task_log_range",
    "show_task_attempt",
)
