"""Isolated ``wait`` orchestration and raw-byte ``logs`` streaming for ``qexp.app.commands``.

Strict contracts:
- ``wait_for_task`` / ``wait_for_tasks`` with ``timeout_seconds`` route shared
  observation polls through ``isolation.OneShotIsolatedPort`` so a hung NFS mount
  cannot block the CLI past the wall-clock deadline.
- ``stream_task_logs`` resolves attempts via ``QueryFacade`` and reads raw bytes
  through confined ``O_NOFOLLOW`` descriptors (zero UTF-8 decode/re-encode on
  ``stdout``); all diagnostics, warnings, and rotation notices go strictly to
  ``stderr``.
"""

from __future__ import annotations

import errno
import os
import secrets
import stat
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Final, Literal, TextIO

from ... import _pkg, kernel, project
from ... import storage as _st
from ...isolation import (
    BindingKey,
    IsolationReasonCode,
    ObservedTaskState,
    ObserveScopeStateRequestPayload,
    OneShotIsolatedPort,
    OperationKind,
    PortRequest,
)
from ...machine.paths import MachinePaths
from ...machine.registry import ProjectRegistry
from ...projections.coverage.vector import CoverageEnvelope, CoverageState, ProjectionReasonCode
from ..queries.facade import QueryFacade
from ..queries.tasks import DEFAULT_LOG_RANGE_MAX_BYTES, inspect_task, read_task_log_range
from .context import resolve_target
from .models import MultiWaitResult, OperationalError, TimeoutCommandError, UsageError, WaitResult
from .task_ops import coerce_task_id

_TERMINAL_PHASES: Final[frozenset[str]] = frozenset({"succeeded", "failed", "cancelled", "cleaned"})
_WAIT_DONE_PHASES: Final[frozenset[str]] = _TERMINAL_PHASES | frozenset({"blocked", "superseded"})
_VALID_OBSERVED_PHASES: Final[frozenset[str]] = frozenset(
    {"queued", "running", "succeeded", "failed", "cancelled", "blocked"}
)
_TIMEOUT_REASON_CODES: Final[frozenset[str]] = frozenset({"oneshot_timeout", "timeout"})
_GROUP_SWEEP_PAGE_SIZE: Final[int] = 500
_DIR_FLAGS: Final[int] = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
_FILE_FLAGS: Final[int] = (
    os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
)
_DEFAULT_POLL_INTERVAL: Final[float] = 0.05
_READ_CHUNK_BYTES: Final[int] = 65_536

StdoutSink = BinaryIO | Callable[[bytes], Any] | Any
StderrSink = TextIO | BinaryIO | Callable[[str], Any] | Any


def _timeout_coverage() -> CoverageEnvelope:
    return CoverageEnvelope(
        state=CoverageState.UNVERIFIED,
        verdict=kernel.ProofVerdict.UNVERIFIED,
        reason=kernel.ReasonRef("isolation", "timeout"),
    )


def _write_stdout_bytes(stream: StdoutSink, data: bytes) -> None:
    if not data:
        return
    if callable(stream) and not hasattr(stream, "write"):
        stream(data)
        return
    target = getattr(stream, "buffer", stream)
    view = memoryview(data)
    offset = 0
    while offset < len(view):
        written = target.write(view[offset:])
        if written is None:
            raise OperationalError("stdout write returned None (incomplete write).", code="stdout_short_write")
        if written <= 0:
            raise OperationalError("stdout write made no progress.", code="stdout_short_write")
        offset += written
    flush = getattr(target, "flush", None)
    if callable(flush):
        flush()


def _write_stderr_line(stream: StderrSink | None, message: str) -> None:
    if stream is None:
        return
    line = message if message.endswith("\n") else f"{message}\n"
    if callable(stream) and not hasattr(stream, "write"):
        stream(line)
        return
    try:
        stream.write(line)
    except TypeError:
        stream.write(line.encode("utf-8", errors="replace"))
    flush = getattr(stream, "flush", None)
    if callable(flush):
        flush()


def _resolve_isolated_binding(
    shared_root: Path,
    *,
    runtime_root: Path | None,
    runtime_id: kernel.RuntimeId | None,
    binding_key: BindingKey | None,
    registry_revision: kernel.Revision | None,
    binding_enabled: bool | None,
    allow_volatile_for_test: bool,
) -> tuple[BindingKey, kernel.Revision, bool, str]:
    canonical = str(project.lexical_absolute_path(shared_root))
    if binding_key is not None and registry_revision is not None and binding_enabled is not None:
        return binding_key, registry_revision, binding_enabled, canonical
    if runtime_root is not None:
        with suppress(Exception):
            paths = MachinePaths.resolve(
                project.lexical_absolute_path(runtime_root), allow_volatile_for_test=allow_volatile_for_test
            )
            snapshot = ProjectRegistry(paths).load_snapshot()
            matched = next((b for b in snapshot.bindings if b.shared_root == canonical), None)
            if matched is not None:
                bk = binding_key or BindingKey(matched.runtime_id, matched.project_id, matched.binding_generation)
                rev = registry_revision if registry_revision is not None else snapshot.revision
                en = binding_enabled if binding_enabled is not None else matched.enabled
                return bk, rev, en, canonical
    eff_rt = runtime_id if runtime_id is not None else kernel.RuntimeId("0" * 64)
    fallback_bk = binding_key or BindingKey(
        eff_rt, kernel.ProjectId("proj-isolated-wait"), kernel.Incarnation("0" * 32)
    )
    return (
        fallback_bk,
        registry_revision or kernel.Revision(1),
        True if binding_enabled is None else binding_enabled,
        canonical,
    )


@dataclass(frozen=True, slots=True)
class _TaskPollOutcome:
    phase: str | None
    attempt_id: str | None
    terminal: bool
    timed_out: bool
    verified: bool
    verdict: kernel.ProofVerdict
    reason: kernel.ReasonRef | None = None
    detail: str | None = None


@dataclass(frozen=True, slots=True)
class _GroupSweepOutcome:
    status: Literal["complete", "timeout", "stale_restart", "incomplete", "unverified"]
    members: dict[str, str] | None = None
    proof_digest: kernel.Digest | None = None
    reason: kernel.ReasonRef | None = None
    detail: str | None = None


def _execute_isolated_rpc(
    req: PortRequest[Any],
    *,
    port: Any,
    deadline_mono: float,
    monotonic_fn: Callable[[], float],
) -> tuple[Any | None, bool, kernel.ReasonRef | None, str | None]:
    """Run one isolated RPC with unified pre/post-deadline and ``STALE_FENCED``-first guard."""
    # 1. Pre-RPC absolute deadline check.
    now = monotonic_fn()
    remaining = deadline_mono - now
    if remaining <= 0.0:
        return None, True, IsolationReasonCode.ONESHOT_TIMEOUT.to_ref(), "isolated worker timed out"
    # 2. Port execution.
    try:
        event = port.execute(req, timeout_seconds=max(0.001, remaining))
    except (TimeoutError, TimeoutCommandError):
        return None, True, IsolationReasonCode.ONESHOT_TIMEOUT.to_ref(), "isolated worker timed out"
    except Exception as exc:
        return None, False, None, f"{type(exc).__name__}: {exc}"
    reason = getattr(event, "reason", None)
    reason_ref = reason if isinstance(reason, kernel.ReasonRef) else None
    # 3. Port-reported timeout.
    if reason_ref is not None and (
        reason_ref == IsolationReasonCode.ONESHOT_TIMEOUT.to_ref() or reason_ref.code in _TIMEOUT_REASON_CODES
    ):
        return None, True, IsolationReasonCode.ONESHOT_TIMEOUT.to_ref(), "isolated worker timed out"
    # 4. Authority fence checked UNCONDITIONALLY before inspecting event.payload.
    auth_status = getattr(event, "authority_status", None)
    if auth_status is kernel.AuthorityStatus.STALE_FENCED:
        fence_reason = reason_ref or IsolationReasonCode.EXECUTOR_EPOCH_FENCED.to_ref()
        raise OperationalError(
            f"Isolated observation fenced: {fence_reason.namespace}:{fence_reason.code}",
            code=fence_reason.code,
            reason=fence_reason,
        )
    # 5. Post-RPC absolute deadline check: discard late replies even if VERIFIED.
    if monotonic_fn() >= deadline_mono:
        return None, True, IsolationReasonCode.ONESHOT_TIMEOUT.to_ref(), "isolated worker timed out"
    return event, False, reason_ref, None


def _poll_task_isolated(
    task_id: kernel.TaskId,
    *,
    port: Any,
    binding_key: BindingKey,
    canonical_shared_root: str,
    registry_revision: kernel.Revision,
    binding_enabled: bool,
    deadline_mono: float,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> _TaskPollOutcome:
    tok = secrets.token_hex(8)
    req = PortRequest(
        request_id=kernel.RequestId(f"wait-req-{tok}"),
        tx_id=kernel.TxId(f"wait-tx-{tok}"),
        operation_kind=OperationKind.OBSERVE_SCOPE_STATE,
        binding_key=binding_key,
        canonical_shared_root=canonical_shared_root,
        registry_revision=registry_revision,
        delegator_principal=kernel.PrincipalKind.CLI,
        actor_capabilities=kernel.PrincipalCapabilities.OBSERVE,
        binding_enabled=binding_enabled,
        source_revisions={},
        payload=ObserveScopeStateRequestPayload(scope_kind="attempt", task_id=task_id),
        deadline_mono=deadline_mono,
    )
    event, timed_out, reason_ref, detail = _execute_isolated_rpc(
        req,
        port=port,
        deadline_mono=deadline_mono,
        monotonic_fn=monotonic_fn,
    )
    if timed_out:
        return _TaskPollOutcome(None, None, False, True, False, kernel.ProofVerdict.UNVERIFIED, reason_ref, detail)
    if event is None:
        return _TaskPollOutcome(None, None, False, False, False, kernel.ProofVerdict.UNVERIFIED, reason_ref, detail)
    payload = getattr(event, "payload", None)
    verdict = getattr(payload, "verdict", None) if payload is not None else None
    entries = getattr(payload, "summary_entries", None) if payload is not None else None
    if entries is not None and not isinstance(entries, dict) and hasattr(entries, "get"):
        entries = dict(entries)
    if not isinstance(entries, dict) or (verdict is not None and verdict is not kernel.ProofVerdict.VERIFIED):
        eff_verdict = verdict if isinstance(verdict, kernel.ProofVerdict) else kernel.ProofVerdict.UNVERIFIED
        err_note = (
            f"{reason_ref.namespace}:{reason_ref.code}" if reason_ref is not None else f"verdict={eff_verdict.value}"
        )
        return _TaskPollOutcome(None, None, False, False, False, eff_verdict, reason_ref, err_note)
    if entries.get("task_tombstone") == "true":
        return _TaskPollOutcome("cleaned", None, True, False, True, kernel.ProofVerdict.VERIFIED, None, None)
    if entries.get("task_missing") == "true":
        return _TaskPollOutcome("missing", None, False, False, True, kernel.ProofVerdict.VERIFIED, None, None)
    phase = entries.get("task_phase")
    att_id = entries.get("attempt_id")
    if type(phase) is not str or not phase:
        return _TaskPollOutcome(
            None, None, False, False, False, kernel.ProofVerdict.UNVERIFIED, reason_ref, "missing task_phase"
        )
    terminal = phase in _WAIT_DONE_PHASES or entries.get("shared_settled") == "true"
    return _TaskPollOutcome(
        phase,
        att_id if type(att_id) is str else None,
        bool(terminal),
        False,
        True,
        kernel.ProofVerdict.VERIFIED,
        None,
        None,
    )


def _poll_group_isolated_sweep(
    group: str,
    *,
    port: Any,
    binding_key: BindingKey,
    canonical_shared_root: str,
    registry_revision: kernel.Revision,
    binding_enabled: bool,
    deadline_mono: float,
    monotonic_fn: Callable[[], float] = time.monotonic,
    max_entries: int = _GROUP_SWEEP_PAGE_SIZE,
) -> _GroupSweepOutcome:
    """Perform a single-snapshot multi-page group sweep under one absolute ``deadline_mono``."""
    accumulated: dict[str, str] = {}
    cursor: str | None = None
    seen_cursors: set[str] = set()
    pinned_digest: kernel.Digest | None = None
    last_tid: str | None = None

    while True:
        tok = secrets.token_hex(8)
        req = PortRequest(
            request_id=kernel.RequestId(f"wait-grp-req-{tok}"),
            tx_id=kernel.TxId(f"wait-grp-tx-{tok}"),
            operation_kind=OperationKind.OBSERVE_SCOPE_STATE,
            binding_key=binding_key,
            canonical_shared_root=canonical_shared_root,
            registry_revision=registry_revision,
            delegator_principal=kernel.PrincipalKind.CLI,
            actor_capabilities=kernel.PrincipalCapabilities.OBSERVE,
            binding_enabled=binding_enabled,
            source_revisions={},
            payload=ObserveScopeStateRequestPayload(
                scope_kind="attempt",
                scope_keys=(f"group:{group}",),
                task_id=None,
                expected_vector_digest=pinned_digest,
                continuation_cursor=cursor,
                max_entries=max_entries,
            ),
            deadline_mono=deadline_mono,
        )
        event, timed_out, reason_ref, detail = _execute_isolated_rpc(
            req,
            port=port,
            deadline_mono=deadline_mono,
            monotonic_fn=monotonic_fn,
        )
        if timed_out:
            return _GroupSweepOutcome("timeout", reason=reason_ref, detail=detail)
        if event is None:
            return _GroupSweepOutcome("unverified", reason=reason_ref, detail=detail)

        payload = getattr(event, "payload", None)
        if payload is None:
            err_note = f"{reason_ref.namespace}:{reason_ref.code}" if reason_ref is not None else "missing_payload"
            return _GroupSweepOutcome("unverified", reason=reason_ref, detail=err_note)

        verdict = getattr(payload, "verdict", kernel.ProofVerdict.UNVERIFIED)
        entries = getattr(payload, "summary_entries", None)
        if verdict is not kernel.ProofVerdict.VERIFIED:
            if verdict is kernel.ProofVerdict.STALE:
                return _GroupSweepOutcome(
                    "stale_restart",
                    reason=reason_ref or ProjectionReasonCode.VECTOR_CHANGED.to_ref(),
                    detail=f"verdict={verdict.value}",
                )
            if verdict is kernel.ProofVerdict.INCOMPLETE:
                return _GroupSweepOutcome(
                    "incomplete",
                    reason=reason_ref,
                    detail=f"verdict={verdict.value}",
                )
            verdict_val = verdict.value if isinstance(verdict, kernel.ProofVerdict) else str(verdict)
            return _GroupSweepOutcome("unverified", reason=reason_ref, detail=f"verdict={verdict_val}")

        if isinstance(entries, Mapping) and entries.get("coverage_state") not in (None, "verified"):
            return _GroupSweepOutcome(
                "unverified",
                reason=reason_ref,
                detail=f"coverage={entries.get('coverage_state')}",
            )

        page_digest = getattr(payload, "scope_vector_digest", None)
        if type(page_digest) is not kernel.Digest:
            return _GroupSweepOutcome("unverified", reason=reason_ref, detail="missing_scope_vector_digest")
        if pinned_digest is None:
            pinned_digest = page_digest
        elif page_digest != pinned_digest:
            return _GroupSweepOutcome(
                "stale_restart",
                reason=ProjectionReasonCode.VECTOR_CHANGED.to_ref(),
                detail="scope_vector_digest_changed",
            )

        raw_states = getattr(payload, "task_states", None)
        if not isinstance(raw_states, tuple):
            return _GroupSweepOutcome("unverified", reason=reason_ref, detail="invalid_task_states")
        for st in raw_states:
            if (
                type(st) is not ObservedTaskState
                or type(st.task_id) is not kernel.TaskId
                or st.phase not in _VALID_OBSERVED_PHASES
            ):
                return _GroupSweepOutcome("unverified", reason=reason_ref, detail="malformed_task_state")
            tid_s = st.task_id.value
            if last_tid is not None and tid_s <= last_tid:
                return _GroupSweepOutcome("unverified", reason=reason_ref, detail="non_monotonic_task_id")
            last_tid = tid_s
            accumulated[tid_s] = st.phase

        more = getattr(payload, "more", None)
        next_cursor = getattr(payload, "continuation_cursor", None)
        if type(more) is not bool:
            return _GroupSweepOutcome("unverified", reason=reason_ref, detail="invalid_more_flag")
        if more:
            if not raw_states:
                return _GroupSweepOutcome("unverified", reason=reason_ref, detail="empty_nonfinal_page")
            if type(next_cursor) is not str or not next_cursor:
                return _GroupSweepOutcome("unverified", reason=reason_ref, detail="missing_continuation_cursor")
            if next_cursor in seen_cursors:
                return _GroupSweepOutcome("unverified", reason=reason_ref, detail="cursor_cycle_detected")
            seen_cursors.add(next_cursor)
            cursor = next_cursor
            continue
        if next_cursor is not None:
            return _GroupSweepOutcome("unverified", reason=reason_ref, detail="trailing_cursor_on_final_page")
        return _GroupSweepOutcome("complete", members=accumulated, proof_digest=pinned_digest)


def _timeout_result(task_id: str, elapsed: float, detail: str | None = None) -> WaitResult:
    msg = f"Timed out waiting for {task_id} after {elapsed:.3f}s" + (f" ({detail})" if detail else "")
    return WaitResult(task_id, False, "timeout", max(0.0, elapsed), True, coverage=_timeout_coverage(), summary=msg)


def _aggregate_wait_results(results: Sequence[WaitResult], *, elapsed: float, timed_out: bool) -> MultiWaitResult:
    return MultiWaitResult(
        results=tuple(results),
        all_terminal=all(item.terminal for item in results),
        timed_out=timed_out,
        elapsed_seconds=max(0.0, elapsed),
        succeeded_count=sum(1 for item in results if item.phase == "succeeded"),
        failed_count=sum(1 for item in results if item.phase == "failed"),
        cancelled_count=sum(1 for item in results if item.phase == "cancelled"),
        pending_count=sum(1 for item in results if not item.terminal),
    )


def _poll_one(
    tid: kernel.TaskId,
    cur: WaitResult,
    *,
    qf: QueryFacade,
    root_path: Path,
    port: Any | None,
    binding_key: BindingKey,
    canonical: str,
    rev: kernel.Revision,
    enabled: bool,
    started: float,
    deadline: float | None,
    monotonic_fn: Callable[[], float],
) -> tuple[WaitResult, bool]:
    now = monotonic_fn()
    if deadline is not None and deadline - now <= 0.0:
        return _timeout_result(tid.value, max(0.0, now - started)), True
    if port is not None:
        assert deadline is not None
        pt = _poll_task_isolated(
            tid,
            port=port,
            binding_key=binding_key,
            canonical_shared_root=canonical,
            registry_revision=rev,
            binding_enabled=enabled,
            deadline_mono=deadline,
            monotonic_fn=monotonic_fn,
        )
        elapsed = max(0.0, monotonic_fn() - started)
        if pt.timed_out:
            return _timeout_result(tid.value, elapsed, pt.detail), True
        if pt.verified:
            eff_phase = pt.phase if pt.phase is not None else cur.phase
            cov = CoverageEnvelope(state=CoverageState.VERIFIED, verdict=kernel.ProofVerdict.VERIFIED)
            return WaitResult(
                tid.value,
                pt.terminal,
                eff_phase,
                elapsed,
                False,
                pt.attempt_id or cur.attempt_id,
                None,
                cov,
                f"Task {tid.value} is {eff_phase}.",
            ), False
        cov_err = CoverageEnvelope(
            state=(
                CoverageState.INCOMPLETE if pt.verdict is kernel.ProofVerdict.INCOMPLETE else CoverageState.UNVERIFIED
            ),
            verdict=pt.verdict,
            reason=pt.reason,
        )
        note = f" ({pt.detail})" if pt.detail else ""
        return WaitResult(
            tid.value,
            False,
            cur.phase,
            elapsed,
            False,
            cur.attempt_id,
            None,
            cov_err,
            f"Task {tid.value} observation unverified{note}.",
        ), False
    view = inspect_task(qf, tid, shared_root=root_path, enable_pull=False)
    att_id = view.current_attempt.attempt_id if view.current_attempt is not None else cur.attempt_id
    exit_code = view.current_attempt.exit_code if view.current_attempt is not None else None
    return WaitResult(
        tid.value,
        view.phase in _WAIT_DONE_PHASES,
        view.phase,
        max(0.0, monotonic_fn() - started),
        False,
        att_id,
        exit_code,
        view.coverage,
        f"Task {tid.value} is {view.phase}.",
    ), False


def wait_for_tasks(
    selectors: Sequence[str | kernel.TaskId] = (),
    *,
    shared_root: Path | str,
    runtime_root: Path | str | None = None,
    group: str | None = None,
    mode: Literal["all", "any"] = "all",
    timeout_seconds: float | None = None,
    poll_interval_seconds: float = _DEFAULT_POLL_INTERVAL,
    use_isolation: bool = True,
    isolated_port: Any | None = None,
    runtime_id: kernel.RuntimeId | None = None,
    worker_module: str | None = None,
    binding_key: BindingKey | None = None,
    registry_revision: kernel.Revision | None = None,
    binding_enabled: bool | None = None,
    allow_volatile_for_test: bool = False,
    facade: QueryFacade | None = None,
    scan_limit: int = 200,
    monotonic_fn: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> MultiWaitResult:
    """Wait on multiple tasks or a group target in ``all`` or ``any`` mode."""
    if mode not in {"all", "any"}:
        raise UsageError(f"mode must be 'all' or 'any', got {mode!r}.", code="invalid_wait_mode")
    if timeout_seconds is not None and timeout_seconds <= 0.0:
        raise UsageError("timeout_seconds must be > 0 when provided.", code="invalid_timeout")
    started = monotonic_fn()
    deadline = None if timeout_seconds is None else started + timeout_seconds
    root_path = Path(shared_root)
    rt_path = None if runtime_root is None else Path(runtime_root)

    if timeout_seconds is not None:
        if not use_isolation and isolated_port is None:
            raise UsageError(
                "Timed wait requires isolated observation (use_isolation=False is forbidden with timeout_seconds).",
                code="isolation_required",
            )
        if isolated_port is None and rt_path is None:
            raise UsageError(
                "Timed wait requires runtime_root (or injected isolated_port) for OneShotIsolatedPort.",
                code="isolation_required",
            )
        task_ids: list[kernel.TaskId] = []
        seen: set[kernel.TaskId] = set()
        for raw in selectors:
            tid = coerce_task_id(raw)
            if tid not in seen:
                seen.add(tid)
                task_ids.append(tid)
        if not task_ids and group is None:
            raise UsageError("At least one exact TaskId or --group is required for timed wait.", code="empty_targets")
        qf = facade if facade is not None else QueryFacade(rt_path, shared_root=root_path, process_wide_guard=False)
        if group is not None:
            bk, rev, enabled, canonical = _resolve_isolated_binding(
                root_path,
                runtime_root=rt_path,
                runtime_id=runtime_id,
                binding_key=binding_key,
                registry_revision=registry_revision,
                binding_enabled=binding_enabled,
                allow_volatile_for_test=allow_volatile_for_test,
            )
            port_grp: Any = (
                isolated_port
                if isolated_port is not None
                else OneShotIsolatedPort(
                    rt_path,  # type: ignore[arg-type]
                    runtime_id=runtime_id or bk.runtime_id,
                    worker_module=worker_module or _pkg.module_path("entry.worker"),
                )
            )
            assert deadline is not None
            grp_states: dict[str, WaitResult] = {
                tid.value: WaitResult(tid.value, False, "unknown", 0.0) for tid in task_ids
            }
            frozen_ids: list[str] | None = None
            while True:
                now = monotonic_fn()
                elapsed = max(0.0, now - started)
                if deadline - now <= 0.0:
                    if frozen_ids is not None:
                        final = [
                            grp_states[tid_s]
                            if (grp_states[tid_s].terminal or grp_states[tid_s].timed_out)
                            else _timeout_result(tid_s, elapsed)
                            for tid_s in frozen_ids
                        ]
                    elif grp_states:
                        final = [
                            item if (item.terminal or item.timed_out) else _timeout_result(item.task_id, elapsed)
                            for item in grp_states.values()
                        ]
                    else:
                        final = [_timeout_result(f"group:{group}", elapsed)]
                    return _aggregate_wait_results(final, elapsed=elapsed, timed_out=True)
                sweep = _poll_group_isolated_sweep(
                    group,
                    port=port_grp,
                    binding_key=bk,
                    canonical_shared_root=canonical,
                    registry_revision=rev,
                    binding_enabled=enabled,
                    deadline_mono=deadline,
                    monotonic_fn=monotonic_fn,
                )
                elapsed = max(0.0, monotonic_fn() - started)
                if sweep.status == "timeout":
                    if frozen_ids is not None:
                        final = [
                            grp_states[tid_s]
                            if (grp_states[tid_s].terminal or grp_states[tid_s].timed_out)
                            else _timeout_result(tid_s, elapsed, sweep.detail)
                            for tid_s in frozen_ids
                        ]
                    elif grp_states:
                        final = [
                            item
                            if (item.terminal or item.timed_out)
                            else _timeout_result(item.task_id, elapsed, sweep.detail)
                            for item in grp_states.values()
                        ]
                    else:
                        final = [_timeout_result(f"group:{group}", elapsed, sweep.detail)]
                    return _aggregate_wait_results(final, elapsed=elapsed, timed_out=True)
                if sweep.status == "stale_restart":
                    wait_slice = min(max(0.0, poll_interval_seconds), max(0.0, deadline - monotonic_fn()))
                    if wait_slice > 0.0:
                        sleep_fn(wait_slice)
                    continue
                if sweep.status == "incomplete":
                    if sweep.reason == ProjectionReasonCode.PENDING_WRITES.to_ref():
                        wait_slice = min(max(0.0, poll_interval_seconds), max(0.0, deadline - monotonic_fn()))
                        if wait_slice > 0.0:
                            sleep_fn(wait_slice)
                        continue
                    cov_inc = CoverageEnvelope(
                        state=CoverageState.INCOMPLETE,
                        verdict=kernel.ProofVerdict.INCOMPLETE,
                        reason=sweep.reason,
                    )
                    detail_str = (
                        f"{sweep.reason.namespace}:{sweep.reason.code}"
                        if sweep.reason is not None
                        else (sweep.detail or "incomplete")
                    )
                    msg = f"Group {group!r} observation incomplete ({detail_str})"
                    return _aggregate_wait_results(
                        [
                            WaitResult(
                                f"group:{group}", False, "unverified", elapsed, False, coverage=cov_inc, summary=msg
                            )
                        ],
                        elapsed=elapsed,
                        timed_out=False,
                    )
                if sweep.status != "complete" or sweep.members is None:
                    unver = CoverageEnvelope(
                        state=CoverageState.UNVERIFIED,
                        verdict=kernel.ProofVerdict.UNVERIFIED,
                        reason=sweep.reason,
                    )
                    msg = f"Group {group!r} observation unverified" + (f" ({sweep.detail})" if sweep.detail else "")
                    return _aggregate_wait_results(
                        [
                            WaitResult(
                                f"group:{group}", False, "unverified", elapsed, False, coverage=unver, summary=msg
                            )
                        ],
                        elapsed=elapsed,
                        timed_out=False,
                    )
                members = sweep.members
                if frozen_ids is None:
                    frozen_ids = sorted(set(grp_states) | set(members))
                    if not frozen_ids:
                        raise UsageError(
                            "At least one task selector or non-empty group is required.", code="empty_targets"
                        )
                cov_ok = CoverageEnvelope(state=CoverageState.VERIFIED, verdict=kernel.ProofVerdict.VERIFIED)
                # Pass 1: apply ALL complete Group sweep results before any point-fallback RPC.
                for tid_s in frozen_ids:
                    if tid_s in members:
                        phase = members[tid_s]
                        grp_states[tid_s] = WaitResult(
                            tid_s,
                            phase in _WAIT_DONE_PHASES,
                            phase,
                            elapsed,
                            False,
                            None,
                            None,
                            cov_ok,
                            f"Task {tid_s} is {phase}.",
                        )
                    elif tid_s not in grp_states:
                        grp_states[tid_s] = WaitResult(tid_s, False, "unknown", elapsed)

                ordered_grp = [grp_states[tid_s] for tid_s in frozen_ids]
                if (mode == "any" and any(item.terminal for item in ordered_grp)) or all(
                    item.terminal for item in ordered_grp
                ):
                    return _aggregate_wait_results(ordered_grp, elapsed=elapsed, timed_out=False)

                # Pass 2: point-fallback RPCs only for non-terminal tasks absent from the Group sweep.
                timed_out_grp = False
                for tid_s in frozen_ids:
                    if tid_s in members or grp_states[tid_s].terminal:
                        continue
                    cur_item = grp_states[tid_s]
                    pt = _poll_task_isolated(
                        kernel.TaskId(tid_s),
                        port=port_grp,
                        binding_key=bk,
                        canonical_shared_root=canonical,
                        registry_revision=rev,
                        binding_enabled=enabled,
                        deadline_mono=deadline,
                        monotonic_fn=monotonic_fn,
                    )
                    t_elapsed = max(0.0, monotonic_fn() - started)
                    if pt.timed_out:
                        grp_states[tid_s] = _timeout_result(tid_s, t_elapsed, pt.detail)
                        timed_out_grp = True
                    elif pt.verified:
                        eff_phase = pt.phase if pt.phase is not None else cur_item.phase
                        grp_states[tid_s] = WaitResult(
                            tid_s,
                            pt.terminal,
                            eff_phase,
                            t_elapsed,
                            False,
                            pt.attempt_id or cur_item.attempt_id,
                            None,
                            cov_ok,
                            f"Task {tid_s} is {eff_phase}.",
                        )
                        if mode == "any" and pt.terminal:
                            ordered_grp = [grp_states[k] for k in frozen_ids]
                            return _aggregate_wait_results(ordered_grp, elapsed=t_elapsed, timed_out=False)
                    else:
                        pt_cov = CoverageEnvelope(
                            state=(
                                CoverageState.INCOMPLETE
                                if pt.verdict is kernel.ProofVerdict.INCOMPLETE
                                else CoverageState.UNVERIFIED
                            ),
                            verdict=pt.verdict,
                            reason=pt.reason,
                        )
                        note = f" ({pt.detail})" if pt.detail else ""
                        grp_states[tid_s] = WaitResult(
                            tid_s,
                            False,
                            cur_item.phase,
                            t_elapsed,
                            False,
                            cur_item.attempt_id,
                            None,
                            pt_cov,
                            f"Task {tid_s} point observation unverified{note}.",
                        )
                ordered_grp = [grp_states[tid_s] for tid_s in frozen_ids]
                if all(item.terminal for item in ordered_grp):
                    return _aggregate_wait_results(
                        ordered_grp, elapsed=max(0.0, monotonic_fn() - started), timed_out=False
                    )
                if timed_out_grp:
                    return _aggregate_wait_results(
                        ordered_grp, elapsed=max(0.0, monotonic_fn() - started), timed_out=True
                    )
                wait_slice = min(max(0.0, poll_interval_seconds), max(0.0, deadline - monotonic_fn()))
                if wait_slice > 0.0:
                    sleep_fn(wait_slice)
    else:
        qf = facade if facade is not None else QueryFacade(rt_path, shared_root=root_path, process_wide_guard=False)
        task_ids = []
        seen = set()
        if group is not None:
            cursor: str | None = None
            while True:
                page = qf.run_read_only(
                    lambda c=cursor: qf.observation_query_store(root_path).list_group_members(
                        group=group, page_size=scan_limit, cursor=c, allow_short_page=True
                    )
                )
                if page.coverage.state is not CoverageState.VERIFIED:
                    raise OperationalError(
                        f"Cannot expand group {group!r} while observation coverage is {page.coverage.state.value}.",
                        code="coverage_unverified",
                        reason=page.coverage.reason,
                    )
                for row in page.items:
                    tid = kernel.TaskId(row.task_id)
                    if tid not in seen:
                        seen.add(tid)
                        task_ids.append(tid)
                if not page.has_more:
                    break
                if not page.next_cursor or page.next_cursor == cursor:
                    raise OperationalError(
                        f"Pagination cursor stalled expanding group {group!r}.",
                        code="coverage_unverified",
                    )
                cursor = page.next_cursor
        for raw in selectors:
            resolved_ids = (
                (raw,)
                if type(raw) is kernel.TaskId
                else qf.run_read_only(
                    lambda s=raw: resolve_target(
                        s,
                        shared_root=root_path,
                        runtime_root=rt_path,
                        query_store=qf.observation_query_store(root_path),
                        storage=qf.store,
                        mode="read",
                        scan_limit=scan_limit,
                    )
                ).task_ids
            )
            for tid in resolved_ids:
                if tid not in seen:
                    seen.add(tid)
                    task_ids.append(tid)
        if not task_ids:
            raise UsageError("At least one task selector or non-empty group is required.", code="empty_targets")

    bk, rev, enabled, canonical = _resolve_isolated_binding(
        root_path,
        runtime_root=rt_path,
        runtime_id=runtime_id,
        binding_key=binding_key,
        registry_revision=registry_revision,
        binding_enabled=binding_enabled,
        allow_volatile_for_test=allow_volatile_for_test,
    )
    if isolated_port is not None:
        port: Any | None = isolated_port
    elif timeout_seconds is not None and use_isolation and rt_path is not None:
        port = OneShotIsolatedPort(
            rt_path,
            runtime_id=runtime_id or bk.runtime_id,
            worker_module=worker_module or _pkg.module_path("entry.worker"),
        )
    else:
        port = None

    states = {tid: WaitResult(tid.value, False, "unknown", 0.0) for tid in task_ids}
    while True:
        timed_out_any = False
        for tid in task_ids:
            if states[tid].terminal:
                continue
            states[tid], timed_out = _poll_one(
                tid,
                states[tid],
                qf=qf,
                root_path=root_path,
                port=port,
                binding_key=bk,
                canonical=canonical,
                rev=rev,
                enabled=enabled,
                started=started,
                deadline=deadline,
                monotonic_fn=monotonic_fn,
            )
            timed_out_any = timed_out_any or timed_out
            if mode == "any" and states[tid].terminal:
                ordered = [states[t] for t in task_ids]
                return _aggregate_wait_results(ordered, elapsed=max(0.0, monotonic_fn() - started), timed_out=False)

        ordered = [states[tid] for tid in task_ids]
        elapsed = max(0.0, monotonic_fn() - started)
        if (mode == "any" and any(item.terminal for item in ordered)) or all(item.terminal for item in ordered):
            return _aggregate_wait_results(ordered, elapsed=elapsed, timed_out=False)
        if timed_out_any or (deadline is not None and deadline - monotonic_fn() <= 0.0):
            final = [
                item if (item.terminal or item.timed_out) else _timeout_result(item.task_id, elapsed)
                for item in ordered
            ]
            return _aggregate_wait_results(final, elapsed=elapsed, timed_out=True)

        wait_slice = max(0.0, poll_interval_seconds)
        if deadline is not None:
            wait_slice = min(wait_slice, max(0.0, deadline - monotonic_fn()))
        if wait_slice > 0.0:
            sleep_fn(wait_slice)


def wait_for_task(
    task_id: kernel.TaskId | str,
    *,
    shared_root: Path | str,
    runtime_root: Path | str | None = None,
    timeout_seconds: float | None = None,
    poll_interval_seconds: float = _DEFAULT_POLL_INTERVAL,
    use_isolation: bool = True,
    isolated_port: Any | None = None,
    runtime_id: kernel.RuntimeId | None = None,
    worker_module: str | None = None,
    binding_key: BindingKey | None = None,
    registry_revision: kernel.Revision | None = None,
    binding_enabled: bool | None = None,
    allow_volatile_for_test: bool = False,
    facade: QueryFacade | None = None,
    monotonic_fn: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> WaitResult:
    """Wait for one task to reach terminal state, isolating ``--timeout`` polls."""
    tid = coerce_task_id(task_id)
    return wait_for_tasks(
        (tid,),
        shared_root=shared_root,
        runtime_root=runtime_root,
        mode="all",
        timeout_seconds=timeout_seconds,
        poll_interval_seconds=poll_interval_seconds,
        use_isolation=use_isolation,
        isolated_port=isolated_port,
        runtime_id=runtime_id,
        worker_module=worker_module,
        binding_key=binding_key,
        registry_revision=registry_revision,
        binding_enabled=binding_enabled,
        allow_volatile_for_test=allow_volatile_for_test,
        facade=facade,
        monotonic_fn=monotonic_fn,
        sleep_fn=sleep_fn,
    ).results[0]


def _read_raw_log_slice(
    logs_root: Path, rel: Path, *, offset: int | None, max_bytes: int
) -> tuple[bytes, int, int, tuple[int, int]] | tuple[None, str]:
    """Read raw bytes via confined ``O_NOFOLLOW`` descriptors without decoding."""
    _st.check_io_boundary(logs_root)
    _st.check_io_boundary(logs_root / rel)
    try:
        dir_fd = os.open(logs_root, _DIR_FLAGS)
    except FileNotFoundError:
        return None, "log_not_found"
    except OSError:
        return None, "log_unreadable"
    file_fd = -1
    try:
        for part in rel.parts[:-1]:
            next_fd = os.open(part, _DIR_FLAGS, dir_fd=dir_fd)
            os.close(dir_fd)
            dir_fd = next_fd
        file_fd = os.open(rel.name, _FILE_FLAGS, dir_fd=dir_fd)
        st = os.fstat(file_fd)
        if not stat.S_ISREG(st.st_mode):
            return None, "unsafe_log_path"
        total = st.st_size
        start = max(0, total - max_bytes) if offset is None else offset
        if start >= total:
            return b"", start, total, (st.st_dev, st.st_ino)
        os.lseek(file_fd, start, os.SEEK_SET)
        remaining = min(max_bytes, total - start)
        chunks: list[bytes] = []
        while remaining > 0 and (chunk := os.read(file_fd, min(_READ_CHUNK_BYTES, remaining))):
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks), start, total, (st.st_dev, st.st_ino)
    except (_st.IoBoundaryViolationError, _st.ReadOnlyViolationError):
        raise
    except FileNotFoundError:
        return None, "log_not_found"
    except OSError as exc:
        return None, "unsafe_log_path" if exc.errno == errno.ELOOP else "log_unreadable"
    finally:
        for fd in (file_fd, dir_fd):
            if fd >= 0:
                with suppress(OSError):
                    os.close(fd)


def stream_task_logs(
    task_id: kernel.TaskId | str,
    *,
    shared_root: Path | str,
    stdout_stream: StdoutSink,
    stderr_stream: StderrSink | None = None,
    attempt_id: kernel.AttemptId | str | None = None,
    runtime_root: Path | str | None = None,
    tail_bytes: int | None = None,
    offset: int | None = None,
    max_bytes: int = DEFAULT_LOG_RANGE_MAX_BYTES,
    follow: bool = False,
    poll_interval_seconds: float = _DEFAULT_POLL_INTERVAL,
    max_follow_seconds: float | None = None,
    stop_event: threading.Event | None = None,
    facade: QueryFacade | None = None,
    monotonic_fn: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> int:
    """Stream raw log bytes verbatim to ``stdout_stream`` and diagnostics to ``stderr_stream``."""
    tid = coerce_task_id(task_id)
    root_path = Path(shared_root)
    rt_path = None if runtime_root is None else Path(runtime_root)
    qf = facade if facade is not None else QueryFacade(rt_path, shared_root=root_path, process_wide_guard=False)
    layout = project.ProjectLayout(root_path)
    started = monotonic_fn()
    total_written = 0
    cursor_offset: int | None = offset
    read_cap = tail_bytes if (offset is None and tail_bytes is not None) else max_bytes
    if read_cap < 1:
        raise UsageError("max_bytes/tail_bytes must be >= 1.", code="invalid_log_limit")

    meta = read_task_log_range(qf, tid, attempt_id=attempt_id, max_bytes=1, shared_root=root_path)
    if meta.attempt_id is None:
        reason_code = meta.reason.code if meta.reason is not None else "attempt_not_found"
        _write_stderr_line(stderr_stream, f"qexp logs: no attempt log for {tid.value} ({reason_code}).")
        if reason_code == "unsafe_log_path":
            raise OperationalError(f"Log path for {tid.value} is unsafe.", code="unsafe_log_path")
        return 0
    try:
        aid = kernel.AttemptId.parse(meta.attempt_id)
        project.validate_safe_attempt_log_path(layout.shared_root, tid, aid)
    except (_st.SymlinkRejectedError, _st.InvalidFileTypeError, kernel.ValidationError) as exc:
        _write_stderr_line(stderr_stream, f"qexp logs: unsafe log path for {tid.value}/{meta.attempt_id}.")
        raise OperationalError(f"Unsafe log path for {tid.value}/{meta.attempt_id}.", code="unsafe_log_path") from exc

    rel = Path(tid.value) / f"{aid.value}.log"
    last_inode: tuple[int, int] | None = None
    while True:
        res = qf.run_read_only(
            lambda: _read_raw_log_slice(layout.logs_dir, rel, offset=cursor_offset, max_bytes=read_cap)
        )
        if res[0] is None:
            err_code = res[1]
            if err_code == "unsafe_log_path":
                _write_stderr_line(stderr_stream, f"qexp logs: unsafe log path for {tid.value}/{aid.value}.")
                raise OperationalError(f"Unsafe log path for {tid.value}/{aid.value}.", code="unsafe_log_path")
            if err_code != "log_not_found" or not follow:
                _write_stderr_line(stderr_stream, f"qexp logs: {err_code} for {tid.value}/{aid.value}.")
                if not follow:
                    return total_written
        else:
            raw_bytes, start_pos, file_size, inode_key = res  # type: ignore[misc]
            if last_inode is not None and inode_key != last_inode:
                _write_stderr_line(stderr_stream, f"qexp logs: log rotated for {tid.value}/{aid.value}; restarting.")
                cursor_offset, last_inode = 0, inode_key
                continue
            if cursor_offset is not None and file_size < cursor_offset:
                _write_stderr_line(stderr_stream, f"qexp logs: log truncated for {tid.value}/{aid.value}; restarting.")
                cursor_offset, last_inode = 0, inode_key
                continue
            last_inode = inode_key
            if raw_bytes:
                _write_stdout_bytes(stdout_stream, raw_bytes)
                total_written += len(raw_bytes)
            cursor_offset = start_pos + len(raw_bytes)
            if cursor_offset < file_size:
                read_cap = _READ_CHUNK_BYTES
                continue

        if not follow or (stop_event is not None and stop_event.is_set()):
            return total_written
        if max_follow_seconds is not None and (monotonic_fn() - started) >= max_follow_seconds:
            _write_stderr_line(stderr_stream, f"qexp logs: follow limit reached for {tid.value}.")
            return total_written
        if inspect_task(qf, tid, shared_root=root_path, enable_pull=False).phase in _TERMINAL_PHASES:
            tail = qf.run_read_only(
                lambda: _read_raw_log_slice(layout.logs_dir, rel, offset=cursor_offset, max_bytes=_READ_CHUNK_BYTES)
            )
            if tail[0] is not None and tail[0]:
                raw_tail, tail_start, tail_total, _ = tail  # type: ignore[misc]
                _write_stdout_bytes(stdout_stream, raw_tail)
                total_written += len(raw_tail)
                cursor_offset = tail_start + len(raw_tail)
                if cursor_offset < tail_total:
                    continue
            return total_written
        if poll_interval_seconds > 0.0:
            sleep_fn(poll_interval_seconds)


def _tail_newline_bytes(data: bytes, tail_lines: int) -> bytes:
    if not data or tail_lines < 1:
        return b""
    if data.endswith(b"\n"):
        lines = [part + b"\n" for part in data[:-1].split(b"\n")]
    else:
        raw_parts = data.split(b"\n")
        lines = [part + b"\n" for part in raw_parts[:-1]] + [raw_parts[-1]]
    return b"".join(lines[-tail_lines:])


def read_task_log_tail_lines(
    task_id: kernel.TaskId | str,
    tail_lines: int,
    *,
    shared_root: Path | str,
    attempt_id: kernel.AttemptId | str | None = None,
    runtime_root: Path | str | None = None,
    stderr_stream: StderrSink | None = None,
    initial_chunk_bytes: int = _READ_CHUNK_BYTES,
    max_scan_bytes: int = 16 * 1024 * 1024,
    facade: QueryFacade | None = None,
) -> tuple[bytes, int]:
    """Read the last ``tail_lines`` raw ``\\n``-delimited lines without UTF-8 decoding."""
    if tail_lines < 1:
        raise UsageError("--tail must be a positive integer.", code="invalid_tail")
    tid = coerce_task_id(task_id)
    root_path = Path(shared_root)
    rt_path = None if runtime_root is None else Path(runtime_root)
    qf = facade if facade is not None else QueryFacade(rt_path, shared_root=root_path, process_wide_guard=False)
    layout = project.ProjectLayout(root_path)
    meta = read_task_log_range(qf, tid, attempt_id=attempt_id, max_bytes=1, shared_root=root_path)
    if meta.attempt_id is None:
        reason_code = meta.reason.code if meta.reason is not None else "attempt_not_found"
        _write_stderr_line(stderr_stream, f"qexp logs: no attempt log for {tid.value} ({reason_code}).")
        if reason_code == "unsafe_log_path":
            raise OperationalError(f"Log path for {tid.value} is unsafe.", code="unsafe_log_path")
        return b"", 0
    try:
        aid = kernel.AttemptId.parse(meta.attempt_id)
        project.validate_safe_attempt_log_path(layout.shared_root, tid, aid)
    except (_st.SymlinkRejectedError, _st.InvalidFileTypeError, kernel.ValidationError) as exc:
        _write_stderr_line(stderr_stream, f"qexp logs: unsafe log path for {tid.value}/{meta.attempt_id}.")
        raise OperationalError(f"Unsafe log path for {tid.value}/{meta.attempt_id}.", code="unsafe_log_path") from exc

    rel = Path(tid.value) / f"{aid.value}.log"
    head = qf.run_read_only(lambda: _read_raw_log_slice(layout.logs_dir, rel, offset=0, max_bytes=0))
    if head[0] is None:
        err_code = head[1]
        _write_stderr_line(stderr_stream, f"qexp logs: {err_code} for {tid.value}/{aid.value}.")
        if err_code == "unsafe_log_path":
            raise OperationalError(f"Unsafe log path for {tid.value}/{aid.value}.", code="unsafe_log_path")
        return b"", 0

    total = int(head[2])  # type: ignore[misc]
    win_end = total
    chunk_size = max(1, initial_chunk_bytes)
    chunks: list[bytes] = []
    scanned = 0
    newline_count = 0
    while win_end > 0 and scanned < max_scan_bytes:
        win_len = min(win_end, chunk_size, max_scan_bytes - scanned)
        win_start = win_end - win_len
        res = qf.run_read_only(
            lambda s=win_start, n=win_len: _read_raw_log_slice(layout.logs_dir, rel, offset=s, max_bytes=n)
        )
        if res[0] is None or not res[0]:
            break
        part = res[0]
        chunks.append(part)
        scanned += len(part)
        newline_count += part.count(b"\n")
        win_end = win_start
        if win_start == 0 or newline_count > tail_lines:
            break
        chunk_size = min(chunk_size * 2, max_scan_bytes - scanned)
    return _tail_newline_bytes(b"".join(reversed(chunks)), tail_lines), total


__all__ = (
    "read_task_log_tail_lines",
    "stream_task_logs",
    "wait_for_task",
    "wait_for_tasks",
)
