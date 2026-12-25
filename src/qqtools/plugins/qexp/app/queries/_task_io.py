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
import shlex
import stat
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

from ... import kernel, project, storage
from ...projections.coverage.vector import CoverageEnvelope
from ...projections.dependencies.index import read_task_depends_on_blob
from ..progress.reader import observe_attempt_progress
from .facade import QueryFacade
from .models import (
    AttemptDetailView,
    AttemptSummaryView,
    HintAction,
    ObservationMeta,
    OwnershipObservationView,
    ProgressView,
)

DEFAULT_PULL_MAX_BYTES: Final[int] = 65_536
DEFAULT_PULL_TIMEOUT_SECONDS: Final[float] = 0.30
DEFAULT_LOG_RANGE_MAX_BYTES: Final[int] = 65_536
DEFAULT_FAILURE_TAIL_BYTES: Final[int] = 8_192

PASSTHROUGH_ERRORS: Final = (
    storage.IoBoundaryViolationError,
    storage.LockOrderViolationError,
    storage.MutationFenceError,
    storage.ReadOnlyViolationError,
)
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


def supersede_attempt_hint(
    task_id: str,
    attempt_id: str,
    reason: kernel.ReasonRef | None = None,
    *,
    project_root: Path | str | None = None,
) -> HintAction:
    """Build an actionable ``qexp cancel --supersede-attempt`` hint with exact IDs."""
    prefix = f"qexp cancel -p {shlex.quote(os.fspath(project_root))}" if project_root is not None else "qexp cancel"
    args = (
        f"--supersede-attempt {attempt_id} -- {task_id}"
        if task_id.startswith("-")
        else f"{task_id} --supersede-attempt {attempt_id}"
    )
    return HintAction(
        label="Supersede unsupervised attempt",
        command=f"{prefix} {args}",
        reason=reason,
    )


def read_machine_registration_cached(
    reader: project.ProjectTruthReader,
    machine_name: kernel.MachineName,
    cache: dict[str, tuple[Any | None, str | None]] | None = None,
) -> tuple[Any | None, str | None]:
    """Read shared machine registration read-only, reusing a per-turn cache when supplied."""
    key = machine_name.value
    if cache is not None and key in cache:
        return cache[key]
    try:
        res: tuple[Any | None, str | None] = (
            reader.read_machine_registration(machine_name, ensure_durable=False),
            None,
        )
    except PASSTHROUGH_ERRORS:
        raise
    except READ_ERRORS as exc:
        res = (None, type(exc).__name__)
    if cache is not None:
        cache[key] = res
    return res


def is_supersede_attempt_eligible(
    task: project.TaskAggregate,
    obs: OwnershipObservationView | None,
) -> bool:
    """Return True only when an unsupervised claim is a post-launch HOLDER_BOUND active attempt."""
    if obs is None or not obs.unsupervised or obs.attempt_id is None:
        return False
    claim = task.active_claim
    att = task.current_attempt
    return (
        claim is not None
        and claim.authority_mode is kernel.AuthorityMode.HOLDER_BOUND
        and att is not None
        and att.attempt_id == claim.attempt_id
        and att.phase in _LIVE_PULL_PHASES
    )


def assess_claim_ownership(
    reader: project.ProjectTruthReader,
    task: project.TaskAggregate,
    *,
    registration_cache: dict[str, tuple[Any | None, str | None]] | None = None,
) -> OwnershipObservationView | None:
    """Classify an active ``HOLDER_BOUND`` claim strictly from shared registration truth.

    Returns ``None`` when the task has no active ``HOLDER_BOUND`` claim. Never marks
    a claim ``unsupervised`` from heartbeat age, snapshot staleness, a transient read
    failure, or an offline agent.
    """
    claim = task.active_claim
    if claim is None or claim.authority_mode is not kernel.AuthorityMode.HOLDER_BOUND:
        return None

    att = task.current_attempt
    tid_s = task.task_id.value
    mname_s = claim.machine_name.value
    claim_rt = claim.runtime_id.value
    claim_gen = claim.registration_generation.value

    def _obs(
        state: Literal["supervised", "unsupervised", "unknown"],
        *,
        detail: str,
        attempt_id: str | None = None,
        reason: kernel.ReasonRef | None = None,
        reg_status: str | None = None,
        reg_rt: str | None = None,
        reg_gen: str | None = None,
    ) -> OwnershipObservationView:
        return OwnershipObservationView(
            state=state,
            unsupervised=(state == "unsupervised"),
            task_id=tid_s,
            attempt_id=attempt_id,
            machine_name=mname_s,
            claim_runtime_id=claim_rt,
            claim_registration_generation=claim_gen,
            registration_status=reg_status,
            registration_runtime_id=reg_rt,
            registration_generation=reg_gen,
            reason=reason,
            detail=detail,
        )

    if att is None or att.attempt_id != claim.attempt_id:
        return _obs(
            "unknown",
            attempt_id=None,
            reason=reason_ref("attempt_evidence_missing"),
            detail="Active HOLDER_BOUND claim has no matching current attempt.",
        )
    if att.phase not in _LIVE_PULL_PHASES:
        return None
    aid_s = att.attempt_id.value

    reg, read_err = read_machine_registration_cached(reader, claim.machine_name, registration_cache)
    if read_err is not None:
        return _obs(
            "unknown",
            attempt_id=aid_s,
            reason=reason_ref("registration_unreadable"),
            detail=f"Machine registration unreadable ({read_err}).",
        )
    if reg is None:
        return _obs(
            "unknown",
            attempt_id=aid_s,
            reason=reason_ref("registration_missing"),
            detail=f"Machine registration for {mname_s} not found.",
        )

    reg_status = reg.status
    reg_rt = reg.runtime_id.value
    reg_gen = reg.registration_generation.value
    if reg_status == "eligible" and reg_rt == claim_rt and reg_gen == claim_gen:
        return _obs(
            "supervised",
            attempt_id=aid_s,
            reg_status=reg_status,
            reg_rt=reg_rt,
            reg_gen=reg_gen,
            detail="Active claim matches current eligible registration.",
        )
    if reg_status == "retired":
        return _obs(
            "unsupervised",
            attempt_id=aid_s,
            reg_status=reg_status,
            reg_rt=reg_rt,
            reg_gen=reg_gen,
            reason=reason_ref("registration_retired"),
            detail=f"Machine {mname_s} registration is retired.",
        )
    if reg_status == "superseded":
        return _obs(
            "unsupervised",
            attempt_id=aid_s,
            reg_status=reg_status,
            reg_rt=reg_rt,
            reg_gen=reg_gen,
            reason=reason_ref("registration_superseded"),
            detail=f"Machine {mname_s} registration is superseded.",
        )
    if reg_status == "eligible":
        code = "registration_generation_mismatch" if reg_gen != claim_gen else "runtime_id_mismatch"
        return _obs(
            "unsupervised",
            attempt_id=aid_s,
            reg_status=reg_status,
            reg_rt=reg_rt,
            reg_gen=reg_gen,
            reason=reason_ref(code),
            detail=f"Active claim identity superseded by current registration on {mname_s}.",
        )
    return _obs(
        "unknown",
        attempt_id=aid_s,
        reg_status=reg_status if type(reg_status) is str else None,
        reg_rt=reg_rt,
        reg_gen=reg_gen,
        reason=reason_ref("registration_status_unknown"),
        detail=f"Unknown registration status: {reg_status!r}.",
    )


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
    started = opt_str(ts.get("process_created_at")) or opt_str(ts.get("running_at"))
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
    reader: project.ProjectTruthReader,
    tid: kernel.TaskId,
    task: project.TaskAggregate,
    warnings: list[str],
    *,
    target_attempt_number: int | None = None,
    max_logical_window: int | None = None,
) -> list[project.task_cell.DetachedAttemptEntry]:
    hot = task.detached_live_attempts.hot
    root = task.detached_live_attempts.detached_attempts_root
    if target_attempt_number is not None:
        hot_matches = [d for d in hot if d.attempt_number == target_attempt_number]
        # Detached chain is appended in attempt-number order; skip cold pages when hot covers target.
        if root is None or hot_matches or (hot and min(d.attempt_number for d in hot) < target_attempt_number):
            return hot_matches
    elif max_logical_window is not None:
        if max_logical_window <= 0:
            return []
        # Only detached hot entries and the live current_attempt may seed all_nums for early-stop.
        # Ordinary archives must NOT seed all_nums because a cold detached entry overrides an ordinary archive.
        all_nums: set[int] = {d.attempt_number for d in hot}
        if task.current_attempt is not None:
            all_nums.add(task.current_attempt.attempt_number)
        cutoff: int | None = None
        if len(all_nums) >= max_logical_window:
            cutoff = sorted(all_nums)[max_logical_window - 1]
            if cutoff == max_logical_window:
                return [d for d in hot if d.attempt_number <= cutoff]
        if root is None:
            return list(hot) if cutoff is None else [d for d in hot if d.attempt_number <= cutoff]
        seen: set[str] = set()
        kept_cold: list[project.task_cell.DetachedAttemptEntry] = []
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
            if page.items:
                for entry in page.items:
                    if cutoff is None or entry.attempt_number <= cutoff:
                        kept_cold.append(entry)
                        all_nums.add(entry.attempt_number)
                if len(all_nums) >= max_logical_window:
                    new_cutoff = sorted(all_nums)[max_logical_window - 1]
                    if cutoff is None or new_cutoff < cutoff:
                        cutoff = new_cutoff
                        kept_cold = [d for d in kept_cold if d.attempt_number <= cutoff]
                    if cutoff == max_logical_window:
                        break
                    min_missing = 1
                    while min_missing in all_nums:
                        min_missing += 1
                    # Detached chain is appended in attempt-number order; older pages cannot fill >= min_missing.
                    if max(d.attempt_number for d in page.items) < min_missing:
                        break
            root = page.prev_page
        kept_cold.sort(key=lambda d: d.attempt_number)
        kept_cold.extend(d for d in hot if cutoff is None or d.attempt_number <= cutoff)
        return kept_cold
    items: list[project.task_cell.DetachedAttemptEntry] = []
    seen = set()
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
        if target_attempt_number is not None:
            if any(d.attempt_number == target_attempt_number for d in page.items):
                break
            if page.items and max(d.attempt_number for d in page.items) < target_attempt_number:
                break
        root = page.prev_page
    for page in reversed(cold_pages):
        for entry in page.items:
            if target_attempt_number is None or entry.attempt_number == target_attempt_number:
                items.append(entry)
    for entry in hot:
        if target_attempt_number is None or entry.attempt_number == target_attempt_number:
            items.append(entry)
    return items


@dataclass(frozen=True, slots=True)
class _ArchiveRef:
    rev: int
    attempt_ref: str
    claim_ref: str | None
    digest: str | None
    is_final: bool
    expected_dec: tuple[str | None, int | None, str | None] | None
    attempt_number: int | None


def _canonical_attempt_num(tid: kernel.TaskId, num: int) -> int | None:
    if num < 1:
        return None
    try:
        return kernel.AttemptId(tid, num).attempt_number
    except kernel.ValidationError:
        return None


def _infer_attempt_number(tid: kernel.TaskId, att_ref: str, aid_str: str | None) -> int | None:
    if aid_str:
        parsed = parse_aid(aid_str, tid)
        if parsed is not None:
            return parsed.attempt_number
    name = Path(att_ref).name
    for suffix in (".final.json", ".json"):
        if name.endswith(suffix):
            stem = name[: -len(suffix)]
            if stem.isdigit():
                return _canonical_attempt_num(tid, int(stem))
            # Match writer filename f"attempts/{task_id.value}/{attempt_number}.{tx_h}.json".
            if "." in stem:
                head = stem.split(".", 1)[0]
                if head.isdigit():
                    return _canonical_attempt_num(tid, int(head))
            parsed = parse_aid(stem, tid)
            if parsed is not None:
                return parsed.attempt_number
            break
    return None


def collect_attempts_page(
    facade: QueryFacade,
    reader: project.ProjectTruthReader,
    layout: project.ProjectLayout,
    tid: kernel.TaskId,
    task: project.TaskAggregate | None,
    *,
    attempt_number: int | None = None,
    offset: int = 0,
    limit: int | None = None,
) -> tuple[dict[str, AttemptEntry], list[str], bool]:
    """Collect a bounded page of attempts and determine ``has_more`` before hydrating archives."""
    if task is None:
        return {}, [], False
    warnings: list[str] = []
    lane = task.spec_ref.lane.value
    merged: dict[str, AttemptEntry] = {}

    def _add_live_attempt() -> None:
        if (att := task.current_attempt) is None:
            return
        if attempt_number is not None and att.attempt_number != attempt_number:
            return
        c = task.active_claim
        st = opt_str(att.timestamps.get("process_created_at")) or opt_str(att.timestamps.get("running_at"))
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

    if attempt_number is not None and task.current_attempt is not None:
        if task.current_attempt.attempt_number == attempt_number:
            _add_live_attempt()
            return merged, warnings, False

    def _put_archive(ref: _ArchiveRef) -> None:
        att_p, claim_p, s = _load_archive_pair(
            facade, layout, tid, ref.attempt_ref, ref.claim_ref, ref.digest, warnings
        )
        if s is None or att_p is None:
            return
        if ref.is_final and ref.expected_dec is not None:
            exp_aid, exp_ftok, exp_phase = ref.expected_dec
            if (
                exp_aid is None
                or exp_ftok is None
                or exp_phase is None
                or att_p.get("final") is not True
                or s.attempt_id != exp_aid
                or opt_int(att_p.get("fencing_token"), 1) != exp_ftok
                or s.phase != exp_phase
            ):
                warnings.append(f"archive_corrupt:final_mismatch:{ref.attempt_ref}")
                return
        s = AttemptSummaryView(**{**{k: getattr(s, k) for k in SUMMARY_KEYS}, "lane": lane})
        existing = merged.get(s.attempt_id)
        if existing is not None and (existing[4] and not ref.is_final):
            return
        merged[s.attempt_id] = (att_p, claim_p, s, ref.is_final, False)

    refs: list[_ArchiveRef] = []

    def _collect_decisions(decisions: Any) -> None:
        for dec in sorted(decisions, key=lambda d: (d.rev, d.tx_id.value)):
            if dec.outcome != "committed":
                continue
            sm = dec.summary
            sm_aid = opt_str(sm.get("attempt_id"))
            if att_r := opt_str(sm.get("archive_attempt_ref")):
                refs.append(
                    _ArchiveRef(
                        rev=dec.rev,
                        attempt_ref=att_r,
                        claim_ref=opt_str(sm.get("archive_claim_ref")),
                        digest=opt_str(sm.get("archive_digest")),
                        is_final=False,
                        expected_dec=None,
                        attempt_number=_infer_attempt_number(tid, att_r, sm_aid),
                    )
                )
            if fin_r := opt_str(sm.get("final_archive_ref")):
                exp = (
                    sm_aid,
                    opt_int(sm.get("fencing_token"), 1),
                    opt_str(sm.get("terminal_phase")),
                )
                refs.append(
                    _ArchiveRef(
                        rev=dec.rev,
                        attempt_ref=fin_r,
                        claim_ref=None,
                        digest=None,
                        is_final=True,
                        expected_dec=exp,
                        attempt_number=_infer_attempt_number(tid, fin_r, sm_aid),
                    )
                )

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
            _ArchiveRef(
                rev=task.rev.value if task.rev else 0,
                attempt_ref=last_ref.attempt_ref,
                claim_ref=last_ref.claim_ref,
                digest=last_ref.digest.value,
                is_final=False,
                expected_dec=None,
                attempt_number=_infer_attempt_number(tid, last_ref.attempt_ref, None),
            )
        )

    # Deduplicate archive references once preserving order.
    unique_refs: list[_ArchiveRef] = []
    seen_keys: set[tuple[str, str | None, str | None, bool]] = set()
    for ref in refs:
        key = (ref.attempt_ref, ref.claim_ref, ref.digest, ref.is_final)
        if key not in seen_keys:
            seen_keys.add(key)
            unique_refs.append(ref)

    # Peek one logical attempt number beyond the page before hydrating so a corrupt lookahead archive
    # never degrades the current page or suppresses has_more.
    max_window = offset + limit + 1 if (attempt_number is None and limit is not None) else None
    detached_entries = _read_detached_all(
        reader,
        tid,
        task,
        warnings,
        target_attempt_number=attempt_number,
        max_logical_window=max_window,
    )
    has_more = False
    if attempt_number is not None:
        unknown_count = sum(1 for r in unique_refs if r.attempt_number is None)
        unique_refs = [r for r in unique_refs if r.attempt_number == attempt_number]
        if unknown_count:
            warnings.append("archive_number_unknown")
        selected_nums: set[int] | None = {attempt_number}
    elif limit is not None or offset > 0:
        unknown_count = sum(1 for r in unique_refs if r.attempt_number is None)
        logical_nums: set[int] = {r.attempt_number for r in unique_refs if r.attempt_number is not None}
        logical_nums.update(d.attempt_number for d in detached_entries)
        if task.current_attempt is not None:
            logical_nums.add(task.current_attempt.attempt_number)
        sorted_nums = sorted(logical_nums)
        if limit is not None:
            has_more = len(sorted_nums) > offset + limit
            selected_list = sorted_nums[offset : offset + limit]
        else:
            selected_list = sorted_nums[offset:]
        selected_nums = set(selected_list)
        unique_refs = [r for r in unique_refs if r.attempt_number in selected_nums]
        detached_entries = [d for d in detached_entries if d.attempt_number in selected_nums]
        if unknown_count:
            warnings.append("archive_number_unknown")
    else:
        selected_nums = None

    # Hydrate ordinary archives first, then detached live, then verified final archives so precedence is
    # always: verified final > detached > ordinary. Never early-return before checking detached/final.
    for ref in unique_refs:
        if not ref.is_final:
            _put_archive(ref)
    for d in detached_entries:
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
    for ref in unique_refs:
        if ref.is_final:
            _put_archive(ref)
    if task.current_attempt is not None and (
        selected_nums is None or task.current_attempt.attempt_number in selected_nums
    ):
        _add_live_attempt()
    if attempt_number is not None:
        merged = {k: v for k, v in merged.items() if v[2].attempt_number == attempt_number}
    return merged, warnings, has_more


def collect_attempts(
    facade: QueryFacade,
    reader: project.ProjectTruthReader,
    layout: project.ProjectLayout,
    tid: kernel.TaskId,
    task: project.TaskAggregate | None,
    *,
    attempt_number: int | None = None,
    offset: int = 0,
    limit: int | None = None,
) -> tuple[dict[str, AttemptEntry], list[str]]:
    """Collect committed-referenced archives (verified ``.final.`` > detached > ordinary) plus live attempts."""
    merged, warnings, _ = collect_attempts_page(
        facade,
        reader,
        layout,
        tid,
        task,
        attempt_number=attempt_number,
        offset=offset,
        limit=limit,
    )
    return merged, warnings


def verified_attempt_location(
    facade: QueryFacade,
    layout: project.ProjectLayout,
    task: project.TaskAggregate,
) -> str | None:
    """Return identity-checked attempt machine location; never inferred from claim alone."""
    att = task.current_attempt
    if att is not None:
        claim = task.active_claim
        lc = att.launch_claimant
        if (
            claim is not None
            and lc is not None
            and lc.attempt_id == att.attempt_id
            and lc.runtime_id == claim.runtime_id
            and lc.acquisition_id == claim.acquisition_id
        ):
            return claim.machine_name.value
        return None
    if task.phase not in {"succeeded", "failed", "cancelled"}:
        return None
    tid = task.task_id
    for dec in sorted(task.tx_decisions.hot.values(), key=lambda d: (d.rev, d.tx_id.value), reverse=True):
        if dec.outcome != "committed":
            continue
        sm = dec.summary
        fin_r = opt_str(sm.get("final_archive_ref"))
        exp_aid = opt_str(sm.get("attempt_id"))
        exp_ftok = opt_int(sm.get("fencing_token"), 1)
        exp_phase = opt_str(sm.get("terminal_phase"))
        if not (fin_r and exp_aid and exp_ftok is not None and exp_phase == task.phase):
            continue
        fin_path = _safe_rel_path(layout, fin_r, f"attempts/{tid.value}/")
        if fin_path is None:
            continue
        raw = _read_json_safe(facade, fin_path, project.ATTEMPT_ARCHIVE_MAX_BYTES, "attempt_archive")
        if (
            isinstance(raw, Mapping)
            and raw.get("final") is True
            and raw.get("task_id") == tid.value
            and raw.get("attempt_id") == exp_aid
            and parse_aid(exp_aid, tid) is not None
            and opt_int(raw.get("fencing_token"), 1) == exp_ftok
            and archive_matches_terminal_task(task, raw)
            and isinstance(raw.get("machine_name"), str)
            and raw["machine_name"]
        ):
            return raw["machine_name"]
    if task.last_archive_ref is not None:
        last_ref = task.last_archive_ref
        att_p, _, _ = _load_archive_pair(
            facade,
            layout,
            tid,
            last_ref.attempt_ref,
            last_ref.claim_ref,
            last_ref.digest.value,
            [],
        )
        if (
            isinstance(att_p, Mapping)
            and isinstance(att_p.get("attempt_id"), str)
            and parse_aid(att_p["attempt_id"], tid) is not None
            and archive_matches_terminal_task(task, att_p)
            and isinstance(att_p.get("machine_name"), str)
            and att_p["machine_name"]
        ):
            return att_p["machine_name"]
    return None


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
    except OSError as exc:
        return None, classify_log_os_error(exc)[1]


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
    status = opt_str(obs.get("status")) or "unavailable"
    rr = opt_str(obs.get("reason"))
    payload = opt_map(obs, "progress")
    obs_state = opt_str(obs.get("observation_state")) or ("available" if status == "available" else "unavailable")
    p_kw = {k: opt_map(payload, k) for k in ("activity", "overall", "metrics", "completeness")} if payload else {}
    return ProgressView(
        status=status,
        observation_state=obs_state,
        source=opt_str(obs.get("source")),
        protocol_version=opt_int(obs.get("protocol_version"), 1),
        reported_at=opt_str(obs.get("reported_at")),
        advanced_at=opt_str(obs.get("advanced_at")),
        eta_seconds=_opt_eta(obs.get("eta_seconds")),
        reason=reason_ref(rr, "progress") if rr else None,
        detail=obs_state if status != "available" else None,
        **p_kw,
    )


def archive_matches_terminal_task(task: project.TaskAggregate, att_p: Mapping[str, Any] | None) -> bool:
    """Return True only when ``att_p`` belongs to ``task``'s current terminal state."""
    if not isinstance(att_p, Mapping):
        return False
    if att_p.get("task_id") is not None and att_p.get("task_id") != task.task_id.value:
        return False
    if att_p.get("phase") != task.phase:
        return False
    archived_at = att_p.get("archived_at")
    if type(archived_at) is str and archived_at and archived_at != task.phase_changed_at:
        return False
    if task.rev is not None:
        for dec in task.tx_decisions.hot.values():
            if dec.rev == task.rev.value and dec.op_kind == "cancel" and dec.summary.get("immediate_cancel") is True:
                return False
    return True


def observe_archived_progress(
    facade: QueryFacade,
    layout: project.ProjectLayout,
    task: project.TaskAggregate,
) -> dict[str, Any] | None:
    """Read-only archived Push v3 observation for terminal ``task`` when its archive matches."""
    if task.phase not in {"succeeded", "failed", "cancelled"} or task.last_archive_ref is None:
        return None
    att_p, claim_p, _ = _load_archive_pair(
        facade,
        layout,
        task.task_id,
        task.last_archive_ref.attempt_ref,
        task.last_archive_ref.claim_ref,
        task.last_archive_ref.digest.value,
        [],
    )
    if not archive_matches_terminal_task(task, att_p):
        return None
    assert isinstance(att_p, Mapping)
    aid = parse_aid(att_p.get("attempt_id"), task.task_id)
    inner = (opt_map(claim_p, "claim") or claim_p) if isinstance(claim_p, Mapping) else {}
    ftok_int = opt_int(att_p.get("fencing_token"), 1) or opt_int(inner.get("fencing_token"), 1)
    reg_str = opt_str(inner.get("registration_generation")) or opt_str(att_p.get("registration_generation"))
    mname = opt_str(att_p.get("machine_name")) or opt_str(inner.get("machine_name"))
    if aid is None or ftok_int is None or reg_str is None or mname is None:
        return None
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
    return dict(obs) if isinstance(obs, Mapping) and obs.get("status") == "available" else None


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
        return ProgressView(
            status="unavailable",
            source="push",
            protocol_version=3,
            observation_state="pending",
            reason=reason_ref("not_started", "progress"),
            detail="pending",
        )
    c, att = task.active_claim, task.current_attempt
    if task.phase != "running" or c is None or att is None:
        obs = observe_archived_progress(facade, layout, task)
        return _to_progress_view(obs) if obs is not None else None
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


LogReadKind = Literal["ok", "missing", "transient", "permanent", "unsafe"]

_TRANSIENT_LOG_ERRNOS: Final[frozenset[int]] = frozenset(
    err
    for _name in ("ESTALE", "EIO", "EAGAIN", "EWOULDBLOCK", "EINTR", "ETIMEDOUT", "EBUSY")
    if (err := getattr(errno, _name, None)) is not None
)


def classify_log_os_error(exc: OSError) -> tuple[LogReadKind, str]:
    """Classify an ``OSError`` from confined log access into kind and reason code."""
    if isinstance(exc, FileNotFoundError) or exc.errno == errno.ENOENT:
        return "missing", "log_not_found"
    if exc.errno == errno.ELOOP:
        return "unsafe", "unsafe_log_path"
    if isinstance(exc, (PermissionError, IsADirectoryError, NotADirectoryError)):
        return "permanent", "log_unreadable"
    if exc.errno in _TRANSIENT_LOG_ERRNOS:
        return "transient", "log_transient_error"
    return "permanent", "log_unreadable"


def read_log_bytes(
    logs_root: Path, rel: Path, *, offset: int | None, max_bytes: int
) -> tuple[str, int, int, int, bool] | tuple[str, None]:
    """Read raw bytes via one confined ``O_NOFOLLOW`` descriptor with exact byte accounting."""
    storage.check_io_boundary(logs_root)
    storage.check_io_boundary(logs_root / rel)
    try:
        dir_fd = os.open(logs_root, _DIR_FLAGS)
    except OSError as exc:
        return classify_log_os_error(exc)[1], None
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
    except OSError as exc:
        return classify_log_os_error(exc)[1], None
    except ValueError:
        return "log_unreadable", None
    finally:
        for fd in (file_fd, dir_fd):
            if fd >= 0:
                with suppress(OSError):
                    os.close(fd)
