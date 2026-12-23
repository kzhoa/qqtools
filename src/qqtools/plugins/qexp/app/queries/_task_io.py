"""Internal read-only archive verification, detached-chain, and confined log-I/O helpers.

Shared exclusively by ``app.queries.tasks``; zero disk writes, zero lock creation,
zero forbidden write primitives or mutating method names.
"""

from __future__ import annotations

import errno
import math
import os
import posixpath
import re
import stat
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any, Final

from ... import kernel, project, storage
from ...projections.coverage.vector import CoverageEnvelope
from ...projections.dependencies.index import read_task_depends_on_blob
from ..progress.reader import observe_attempt_progress
from .facade import QueryFacade
from .models import AttemptDetailView, AttemptSummaryView, ObservationMeta, ProgressView

DEFAULT_PULL_MAX_BYTES: Final[int] = 65_536
DEFAULT_PULL_TIMEOUT_SECONDS: Final[float] = 0.30
DEFAULT_LOG_RANGE_MAX_BYTES: Final[int] = 65_536
DEFAULT_FAILURE_TAIL_BYTES: Final[int] = 8_192

PASSTHROUGH_ERRORS: Final = (storage.IoBoundaryViolationError, storage.ReadOnlyViolationError)
READ_ERRORS: Final = (kernel.FailClosedError, storage.StorageError, OSError, kernel.ValidationError)
_LIVE_PULL_PHASES = frozenset({"starting", "running"})
_REASON_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}\Z", re.ASCII)
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
_FILE_FLAGS = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
SUMMARY_KEYS = (
    "attempt_id",
    "task_id",
    "attempt_number",
    "phase",
    "machine_name",
    "lane",
    "started_at",
    "ended_at",
    "exit_code",
    "reason",
)
_MAX_DETACHED_PAGES: Final[int] = 128
# (attempt_payload, claim_payload, summary, is_final, is_live_or_detached)
AttemptEntry = tuple[dict[str, Any] | None, dict[str, Any] | None, AttemptSummaryView, bool, bool]


def reason_ref(code: str, ns: str = "query") -> kernel.ReasonRef:
    norm = code.lower()
    return kernel.ReasonRef(ns, norm if _REASON_RE.fullmatch(norm) else "unknown")


def schema_lock_cov(facade: QueryFacade, layout: project.ProjectLayout) -> CoverageEnvelope | None:
    key = storage.LockKey(domain="shared", rank=project.SharedSchemaLockRank.SCHEMA.value, path=layout.schema_lock_file)
    with facade.shared_lock_readonly(key) as acq:
        return facade.coverage_for_lock_failure(acq)


def parse_tid(value: kernel.TaskId | str) -> kernel.TaskId | None:
    if type(value) is kernel.TaskId:
        return value
    with suppress(kernel.ValidationError):
        return kernel.TaskId(value)
    return None


def parse_aid(value: kernel.AttemptId | str, tid: kernel.TaskId) -> kernel.AttemptId | None:
    with suppress(kernel.ValidationError):
        parsed = value if type(value) is kernel.AttemptId else kernel.AttemptId.parse(value)
        return parsed if parsed.task_id == tid else None
    return None


def opt_int(val: object, lo: int = 0) -> int | None:
    return val if type(val) is int and val >= lo else None


def opt_str(val: object) -> str | None:
    return val if type(val) is str and val else None


def opt_map(obj: Mapping[str, Any], key: str) -> Mapping[str, Any] | None:
    return v if isinstance((v := obj.get(key)), Mapping) else None


def _opt_eta(val: object) -> float | None:
    if type(val) in (int, float) and not isinstance(val, bool) and math.isfinite(f := float(val)) and f >= 0.0:
        return f
    return None


def read_task_safe(
    reader: project.ProjectTruthReader, tid: kernel.TaskId
) -> tuple[project.TaskAggregate | None, str | None]:
    try:
        return reader.read_task(tid, ensure_durable=False), None
    except PASSTHROUGH_ERRORS:
        raise
    except READ_ERRORS as exc:
        return None, type(exc).__name__


def safe_meta(
    facade: QueryFacade,
    reader: project.ProjectTruthReader,
    layout: project.ProjectLayout,
    cov: CoverageEnvelope,
    warn: tuple[str, ...] = (),
) -> ObservationMeta:
    pid: str | None = None
    try:
        if schema_lock_cov(facade, layout) is None:
            pid = reader.read_project_identity().project_id.value
    except PASSTHROUGH_ERRORS:
        raise
    except READ_ERRORS:
        pid = None
    rt = os.fspath(facade.runtime_root) if facade.runtime_root is not None else None
    return ObservationMeta(
        project_id=pid, shared_root=os.fspath(layout.shared_root), runtime_root=rt, coverage=cov, warnings=warn
    )


def _safe_rel_path(layout: project.ProjectLayout, rel: str, prefix: str) -> Path | None:
    if type(rel) is not str or not rel.startswith(prefix) or rel.startswith("/") or "\x00" in rel:
        return None
    parts = posixpath.normpath(rel).split("/")
    return None if any(p in ("", ".", "..") for p in parts) else layout.shared_root.joinpath(*parts)


def _read_json_safe(facade: QueryFacade, path: Path, max_bytes: int, rec_type: str) -> dict[str, Any] | None:
    try:
        data = facade.store.read_json_limited(path, max_bytes=max_bytes, record_type=rec_type)
        return data if isinstance(data, dict) else None
    except PASSTHROUGH_ERRORS:
        raise
    except READ_ERRORS:
        return None


def coverage_from_warnings(
    facade: QueryFacade, warnings: list[str], *, fatal_code: str | None = None
) -> CoverageEnvelope:
    if fatal_code is not None:
        return facade.unverified_coverage(reason_ref(fatal_code))
    if not warnings:
        return facade.verified_coverage()
    unv_prefixes = ("archive_digest_mismatch", "archive_corrupt", "detached_chain_", "task_unreadable")
    if any(w.startswith(unv_prefixes) for w in warnings):
        return facade.unverified_coverage(reason_ref("evidence_unverified"))
    return facade.incomplete_coverage(reason_ref("archive_partial"))


def task_selection_signature(task: project.TaskAggregate | None) -> tuple[Any, ...]:
    """Build a stable selection signature for the concurrent double-read fence."""
    if task is None:
        return ("missing",)
    c, a, r = task.active_claim, task.current_attempt, task.last_archive_ref
    return (
        task.task_id.value,
        task.rev.value if task.rev else None,
        task.cell_incarnation.value if task.cell_incarnation else None,
        task.phase,
        task.phase_changed_at,
        task.fencing_epoch,
        task.next_attempt_number,
        c.attempt_id.value if c else None,
        c.fencing_token.value if c else None,
        c.registration_generation.value if c else None,
        a.attempt_id.value if a else None,
        a.phase if a else None,
        r.digest.value if r else None,
        task.control.cleanup_pending,
    )


def validate_archive_payload(p: dict[str, Any] | None, tid: kernel.TaskId) -> AttemptSummaryView | None:
    """Validate both standard Format-7 and ``close_unconsumed_launch`` attempt archives."""
    if p is None:
        return None
    if "schema_format" in p or "kind" in p:
        if p.get("schema_format") != project.FORMAT_VERSION or p.get("kind") != "attempt_archive":
            return None
    else:
        # Authoritative close_unconsumed_launch shape (project/execution_claim.py:3108-3122)
        if not (
            p.get("launch_was_unconsumed") is True
            and p.get("launch_consumed") is False
            and opt_str(p.get("terminal_phase")) is not None
            and opt_str(p.get("closed_tx_id")) is not None
            and opt_str(p.get("closed_at")) is not None
        ):
            return None
    aid_s, p_tid, num = opt_str(p.get("attempt_id")), opt_str(p.get("task_id")), opt_int(p.get("attempt_number"), 1)
    if p_tid != tid.value or aid_s is None or num is None:
        return None
    if (aid := parse_aid(aid_s, tid)) is None or aid.attempt_number != num:
        return None
    ts, ec, rr = opt_map(p, "timestamps") or {}, p.get("exit_code"), opt_str(p.get("reason"))
    phase = opt_str(p.get("phase") or p.get("terminal_phase")) or "archived"
    started = opt_str(ts.get("started_at")) or opt_str(ts.get("claimed_at"))
    ended = opt_str(p.get("archived_at")) or opt_str(p.get("closed_at"))
    return AttemptSummaryView(
        aid_s,
        tid.value,
        num,
        phase,
        opt_str(p.get("machine_name")),
        None,
        started,
        ended,
        ec if type(ec) is int else None,
        reason_ref(rr, "attempt") if rr else None,
    )


def _load_archive_pair(
    facade: QueryFacade,
    layout: project.ProjectLayout,
    tid: kernel.TaskId,
    att_ref: str,
    claim_ref: str | None,
    expected_digest: str | None,
    warnings: list[str],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, AttemptSummaryView | None]:
    att_path = _safe_rel_path(layout, att_ref, f"attempts/{tid.value}/")
    if att_path is None:
        warnings.append(f"archive_corrupt:invalid_ref:{att_ref}")
        return None, None, None
    att_p = _read_json_safe(facade, att_path, project.ATTEMPT_ARCHIVE_MAX_BYTES, "attempt_archive")
    if (summary := validate_archive_payload(att_p, tid)) is None:
        warnings.append(f"archive_corrupt:{att_ref}")
        return None, None, None
    claim_p: dict[str, Any] | None = None
    if claim_ref is not None:
        claim_path = _safe_rel_path(layout, claim_ref, f"claims/archive/{tid.value}/")
        if claim_path is None:
            warnings.append(f"archive_corrupt:invalid_claim_ref:{claim_ref}")
            return None, None, None
        claim_p = _read_json_safe(facade, claim_path, project.CLAIM_ARCHIVE_MAX_BYTES, "claim_archive")
        if claim_p is None or claim_p.get("task_id") != tid.value or claim_p.get("attempt_id") != summary.attempt_id:
            warnings.append(f"archive_corrupt:claim:{claim_ref}")
            return None, None, None
        if expected_digest is not None:
            actual = storage.canonical_json_digest(
                {
                    "attempt_ref": att_ref,
                    "claim_ref": claim_ref,
                    "attempt_digest": storage.canonical_json_digest(att_p),
                    "claim_digest": storage.canonical_json_digest(claim_p),
                }
            )
            if actual != expected_digest:
                warnings.append(f"archive_digest_mismatch:{att_ref}")
                return None, None, None
    return att_p, claim_p, summary


def _read_detached_all(
    reader: project.ProjectTruthReader, tid: kernel.TaskId, task: project.TaskAggregate, warnings: list[str]
) -> list[project.task_cell.DetachedAttemptEntry]:
    items: list[project.task_cell.DetachedAttemptEntry] = []
    root = task.detached_live_attempts.detached_attempts_root
    seen: set[str] = set()
    cold_pages: list[Any] = []
    while root is not None:
        if root.page_ref in seen or len(seen) >= _MAX_DETACHED_PAGES:
            warnings.append("detached_chain_cycle_or_limit")
            break
        seen.add(root.page_ref)
        try:
            page = reader.read_detached_attempts_page(
                tid, root.page_ref, expected_digest=root.digest, ensure_durable=False
            )
        except PASSTHROUGH_ERRORS:
            raise
        except READ_ERRORS as exc:
            warnings.append(f"detached_chain_unreadable:{type(exc).__name__}")
            break
        cold_pages.append(page)
        root = page.prev_page
    for page in reversed(cold_pages):
        items.extend(page.items)
    items.extend(task.detached_live_attempts.hot)
    return items


def collect_attempts(
    facade: QueryFacade,
    reader: project.ProjectTruthReader,
    layout: project.ProjectLayout,
    tid: kernel.TaskId,
    task: project.TaskAggregate | None,
) -> tuple[dict[str, AttemptEntry], list[str]]:
    """Collect committed-referenced archives (including verified ``.final.``) plus live/detached attempts."""
    if task is None:
        return {}, []
    warnings: list[str] = []
    lane = task.spec_ref.lane.value
    merged: dict[str, AttemptEntry] = {}

    def _put_archive(
        att_ref: str,
        claim_ref: str | None,
        digest: str | None,
        *,
        is_final: bool,
        expected_dec: tuple[str | None, int | None, str | None] | None = None,
    ) -> None:
        att_p, claim_p, s = _load_archive_pair(facade, layout, tid, att_ref, claim_ref, digest, warnings)
        if s is None or att_p is None:
            return
        if is_final and expected_dec is not None:
            exp_aid, exp_ftok, exp_phase = expected_dec
            if (
                exp_aid is None
                or exp_ftok is None
                or exp_phase is None
                or att_p.get("final") is not True
                or s.attempt_id != exp_aid
                or opt_int(att_p.get("fencing_token"), 1) != exp_ftok
                or s.phase != exp_phase
            ):
                warnings.append(f"archive_corrupt:final_mismatch:{att_ref}")
                return
        s = AttemptSummaryView(**{**{k: getattr(s, k) for k in SUMMARY_KEYS}, "lane": lane})
        existing = merged.get(s.attempt_id)
        if existing is not None and (existing[4] and not is_final):
            return
        merged[s.attempt_id] = (att_p, claim_p, s, is_final, False)

    refs: list[tuple[int, str, str | None, str | None, bool, tuple[str | None, int | None, str | None] | None]] = []

    def _collect_decisions(decisions: Any) -> None:
        for dec in sorted(decisions, key=lambda d: (d.rev, d.tx_id.value)):
            if dec.outcome != "committed":
                continue
            sm = dec.summary
            if att_r := opt_str(sm.get("archive_attempt_ref")):
                refs.append(
                    (
                        dec.rev,
                        att_r,
                        opt_str(sm.get("archive_claim_ref")),
                        opt_str(sm.get("archive_digest")),
                        False,
                        None,
                    )
                )
            if fin_r := opt_str(sm.get("final_archive_ref")):
                exp = (
                    opt_str(sm.get("attempt_id")),
                    opt_int(sm.get("fencing_token"), 1),
                    opt_str(sm.get("terminal_phase")),
                )
                refs.append((dec.rev, fin_r, None, None, True, exp))

    _collect_decisions(task.tx_decisions.hot.values())
    if task.tx_decisions.cold_count > 0:
        iter_cold = getattr(reader, "iter_verified_cold_tx_decisions", None)
        if callable(iter_cold):
            try:
                cold_decisions, truncated = iter_cold(tid, snapshot=task, ensure_durable=False)
            except PASSTHROUGH_ERRORS:
                raise
            except READ_ERRORS as exc:
                warnings.append(f"archive_corrupt:cold_decisions:{type(exc).__name__}")
            else:
                _collect_decisions(cold_decisions)
                if truncated:
                    warnings.append("cold_decisions_unscanned")
        else:
            warnings.append("cold_decisions_unscanned")
    if (last_ref := task.last_archive_ref) is not None:
        refs.append(
            (
                task.rev.value if task.rev else 0,
                last_ref.attempt_ref,
                last_ref.claim_ref,
                last_ref.digest.value,
                False,
                None,
            )
        )

    seen: set[tuple[str, str | None, str | None, bool]] = set()
    for _, att_r, cl_r, dig, is_fin, _ in refs:
        key = (att_r, cl_r, dig, is_fin)
        if not is_fin and key not in seen:
            seen.add(key)
            _put_archive(att_r, cl_r, dig, is_final=False)
    for d in _read_detached_all(reader, tid, task, warnings):
        s = AttemptSummaryView(
            d.attempt_id.value,
            tid.value,
            d.attempt_number,
            "detached",
            d.machine_name.value,
            lane,
            ended_at=d.superseded_at,
        )
        merged[d.attempt_id.value] = (None, None, s, False, True)
    for _, att_r, cl_r, dig, is_fin, exp in refs:
        key = (att_r, cl_r, dig, is_fin)
        if is_fin and key not in seen:
            seen.add(key)
            _put_archive(att_r, cl_r, dig, is_final=True, expected_dec=exp)
    if (att := task.current_attempt) is not None:
        c = task.active_claim
        st = opt_str(att.timestamps.get("started_at")) or opt_str(att.timestamps.get("claimed_at"))
        rr = reason_ref(task.phase_reason, "task") if task.phase_reason else None
        s = AttemptSummaryView(
            att.attempt_id.value,
            tid.value,
            att.attempt_number,
            att.phase,
            c.machine_name.value if c else None,
            lane,
            st,
            reason=rr,
        )
        merged[att.attempt_id.value] = (None, None, s, False, True)
    return merged, warnings


def latest_attempt_key(merged: Mapping[str, AttemptEntry]) -> str:
    return max(merged, key=lambda k: (merged[k][2].attempt_number, k))


def validate_log_path_safe(
    layout: project.ProjectLayout, tid: kernel.TaskId, aid: kernel.AttemptId
) -> tuple[Path | None, str | None]:
    try:
        return project.validate_safe_attempt_log_path(layout.shared_root, tid, aid), None
    except PASSTHROUGH_ERRORS:
        raise
    except (storage.SymlinkRejectedError, storage.InvalidFileTypeError, kernel.ValidationError):
        return None, "unsafe_log_path"
    except OSError:
        return None, "log_unreadable"


def _log_path_if_regular(layout: project.ProjectLayout, tid: kernel.TaskId, aid: kernel.AttemptId) -> str | None:
    path, err = validate_log_path_safe(layout, tid, aid)
    if path is None or err is not None:
        return None
    try:
        return os.fspath(path) if stat.S_ISREG(os.lstat(path).st_mode) else None
    except PASSTHROUGH_ERRORS:
        raise
    except OSError:
        return None


def attempt_detail(
    layout: project.ProjectLayout,
    tid: kernel.TaskId,
    task: project.TaskAggregate | None,
    entry: AttemptEntry,
    progress: ProgressView | None = None,
) -> AttemptDetailView:
    p, claim_p, s, _, _ = entry
    base = {f: getattr(s, f) for f in SUMMARY_KEYS}
    if task and task.current_attempt and task.current_attempt.attempt_id.value == s.attempt_id:
        att, c = task.current_attempt, task.active_claim
        ev = (
            {"process_identity": att.process_identity.to_mapping()}
            if att.process_identity
            else ({"timestamps": dict(att.timestamps)} if att.timestamps else None)
        )
        return AttemptDetailView(
            **base,
            gpu_ids=c.assigned_gpus if c else (),
            cpu_slots=c.assigned_cpus if c else None,
            fencing_token=c.fencing_token.value if c else None,
            launch_id=att.launch_id.value if att.launch_id else None,
            log_path=_log_path_if_regular(layout, tid, att.attempt_id),
            evidence=ev,
            progress=progress,
        )
    if p is None:
        return AttemptDetailView(**base)
    inner = (opt_map(claim_p, "claim") or claim_p) if isinstance(claim_p, Mapping) else {}
    raw_gpus = inner.get("assigned_gpus")
    if raw_gpus is None:
        raw_gpus = p.get("assigned_gpus", ())
    gpus = tuple(g for g in raw_gpus if type(g) is int and g >= 0) if isinstance(raw_gpus, (list, tuple)) else ()
    raw_cpus = inner.get("assigned_cpus") if inner.get("assigned_cpus") is not None else p.get("assigned_cpus")
    ev = {k: dict(p[k]) for k in ("process_identity", "metadata") if isinstance(p.get(k), Mapping) and p[k]}
    ev.update({k: p[k] for k in ("signal", "termination_result") if p.get(k) is not None})
    aid = parse_aid(s.attempt_id, tid)
    ftok = opt_int(p.get("fencing_token"), 1) or opt_int(inner.get("fencing_token"), 1)
    return AttemptDetailView(
        **base,
        gpu_ids=gpus,
        cpu_slots=opt_int(raw_cpus),
        fencing_token=ftok,
        launch_id=opt_str(p.get("launch_id")),
        log_path=_log_path_if_regular(layout, tid, aid) if aid else None,
        evidence=ev or None,
    )


def _to_progress_view(obs: Mapping[str, Any] | None) -> ProgressView | None:
    if obs is None:
        return None
    status, rr, payload = (
        opt_str(obs.get("status")) or "unavailable",
        opt_str(obs.get("reason")),
        opt_map(obs, "progress"),
    )
    p_kw = {k: opt_map(payload, k) for k in ("activity", "overall", "metrics", "completeness")} if payload else {}
    return ProgressView(
        status=status,
        source=opt_str(obs.get("source")),
        protocol_version=opt_int(obs.get("protocol_version"), 1),
        reported_at=opt_str(obs.get("reported_at")),
        advanced_at=opt_str(obs.get("advanced_at")),
        eta_seconds=_opt_eta(obs.get("eta_seconds")),
        reason=reason_ref(rr, "progress") if rr else None,
        detail=opt_str(obs.get("observation_state")) if status != "available" else None,
        **p_kw,
    )


def observe_live_progress(
    facade: QueryFacade,
    layout: project.ProjectLayout,
    task: project.TaskAggregate,
    enable_pull: bool,
    pull_fn: Any,
    max_pull_bytes: int,
    pull_timeout_seconds: float,
) -> ProgressView | None:
    if task.phase == "queued":
        return ProgressView(status="unavailable", reason=reason_ref("not_started", "progress"), detail="pending")
    c, att = task.active_claim, task.current_attempt
    if task.phase != "running" or c is None or att is None:
        if task.phase in {"succeeded", "failed", "cancelled"} and task.last_archive_ref is not None:
            att_p, claim_p, _ = _load_archive_pair(
                facade,
                layout,
                task.task_id,
                task.last_archive_ref.attempt_ref,
                task.last_archive_ref.claim_ref,
                task.last_archive_ref.digest.value,
                [],
            )
            if isinstance(att_p, Mapping):
                aid = parse_aid(att_p.get("attempt_id"), task.task_id)
                inner = (opt_map(claim_p, "claim") or claim_p) if isinstance(claim_p, Mapping) else {}
                ftok_int = opt_int(att_p.get("fencing_token"), 1) or opt_int(inner.get("fencing_token"), 1)
                reg_str = opt_str(inner.get("registration_generation")) or opt_str(att_p.get("registration_generation"))
                mname = opt_str(att_p.get("machine_name")) or opt_str(inner.get("machine_name"))
                if aid is not None and ftok_int is not None and reg_str is not None and mname is not None:
                    try:
                        obs = observe_attempt_progress(
                            layout,
                            task_id=task.task_id,
                            attempt_id=aid,
                            fencing_token=kernel.FencingToken(ftok_int),
                            registration_generation=kernel.Incarnation(reg_str),
                            machine_name=kernel.MachineName(mname),
                            task_phase=task.phase,
                            attempt_phase=opt_str(att_p.get("phase")) or task.phase,
                            cleanup_pending=False,
                            store=facade.store,
                            enable_pull=False,
                        )
                    except PASSTHROUGH_ERRORS:
                        raise
                    except (*READ_ERRORS, kernel.ValidationError):
                        return None
                    if isinstance(obs, Mapping) and obs.get("status") == "available":
                        return _to_progress_view(obs)
        return None
    can_pull = enable_pull and att.phase in _LIVE_PULL_PHASES
    return _to_progress_view(
        observe_attempt_progress(
            layout,
            task_id=task.task_id,
            attempt_id=att.attempt_id,
            fencing_token=c.fencing_token,
            registration_generation=c.registration_generation,
            machine_name=c.machine_name,
            task_phase=task.phase,
            attempt_phase=att.phase,
            cleanup_pending=task.control.cleanup_pending,
            store=facade.store,
            enable_pull=can_pull,
            pull_fn=pull_fn if can_pull else None,
            max_pull_bytes=max_pull_bytes,
            pull_timeout_seconds=pull_timeout_seconds,
        )
    )


def read_deps(
    task: project.TaskAggregate, reader: project.ProjectTruthReader
) -> tuple[tuple[str, ...], tuple[str, ...], list[str]]:
    try:
        prereqs = read_task_depends_on_blob(task, reader)
    except PASSTHROUGH_ERRORS:
        raise
    except READ_ERRORS:
        return (), (), ["dependencies_unreadable"]
    blocking: list[str] = []
    warnings: list[str] = []
    for pid in prereqs:
        dep, err = read_task_safe(reader, pid)
        if err:
            blocking.append(pid.value)
            warnings.append(f"dependency_unreadable:{pid.value}")
        elif dep is None or dep.phase != "succeeded":
            blocking.append(pid.value)
    return tuple(p.value for p in prereqs), tuple(blocking), warnings


def read_log_bytes(
    logs_root: Path, rel: Path, *, offset: int | None, max_bytes: int
) -> tuple[str, int, int, int, bool] | tuple[str, None]:
    """Read raw bytes via one confined ``O_NOFOLLOW`` descriptor with exact byte accounting."""
    storage.check_io_boundary(logs_root)
    storage.check_io_boundary(logs_root / rel)
    try:
        dir_fd = os.open(logs_root, _DIR_FLAGS)
    except FileNotFoundError:
        return "log_not_found", None
    except OSError:
        return "log_unreadable", None
    file_fd = -1
    try:
        for part in rel.parts[:-1]:
            next_fd = os.open(part, _DIR_FLAGS, dir_fd=dir_fd)
            os.close(dir_fd)
            dir_fd = next_fd
        file_fd = os.open(rel.name, _FILE_FLAGS, dir_fd=dir_fd)
        st = os.fstat(file_fd)
        if not stat.S_ISREG(st.st_mode):
            return "unsafe_log_path", None
        total = st.st_size
        start = max(0, total - max_bytes) if offset is None else offset
        if start >= total:
            return "", start, 0, total, True
        os.lseek(file_fd, start, os.SEEK_SET)
        chunks, rem = [], min(max_bytes, total - start)
        while rem > 0 and (chunk := os.read(file_fd, rem)):
            chunks.append(chunk)
            rem -= len(chunk)
        raw = b"".join(chunks)
        return raw.decode("utf-8", errors="replace"), start, len(raw), total, (start + len(raw) >= total)
    except PASSTHROUGH_ERRORS:
        raise
    except FileNotFoundError:
        return "log_not_found", None
    except OSError as exc:
        return ("unsafe_log_path" if exc.errno == errno.ELOOP else "log_unreadable"), None
    except ValueError:
        return "log_unreadable", None
    finally:
        for fd in (file_fd, dir_fd):
            if fd >= 0:
                with suppress(OSError):
                    os.close(fd)
