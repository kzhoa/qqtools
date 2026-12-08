"""Best-effort single-writer progress reporting for arbitrary applications.

Applications normally use only :func:`update` and :func:`flush`. The process
owns one bounded latest-value slot and one daemon file writer. Outside qexp this
module is a safe no-op. Progress never participates in task authority.
"""

from __future__ import annotations

import atexit
import hashlib
import math
import os
import threading
import time
import uuid
from pathlib import Path
from types import FunctionType
from typing import Any, Callable

from ._progress_arguments import Counter, _valid_text, _validate_update, normalize_overall, validate_update
from ._progress_protocol import replace_advisory_snapshot
from ._progress_protocol_v2 import MAX_METRICS, capture_metrics
from ._progress_protocol_v3 import MAX_PAYLOAD_V3_BYTES, fit_payload_v3, semantic_key_v3

__all__ = ["Counter", "flush", "update", "validate_update"]

DEFAULT_PROGRESS_INTERVAL_SECONDS = 30
_INITIAL_RETRY_DELAY_SECONDS = 1.0
_MAX_RETRY_DELAY_SECONDS = 60.0


def _safe_interval(value: Any) -> float:
    if type(value) not in (int, float) or value < 1:
        return float(DEFAULT_PROGRESS_INTERVAL_SECONDS)
    try:
        interval = float(value)
    except OverflowError:
        interval = float("inf")
    if isinstance(value, float) and not math.isfinite(value):
        return float(DEFAULT_PROGRESS_INTERVAL_SECONDS)
    return interval


def _environment_interval() -> float:
    raw = os.environ.get("QEXP_PROGRESS_INTERVAL_SECONDS")
    if raw is None:
        return float(DEFAULT_PROGRESS_INTERVAL_SECONDS)
    text = raw.strip()
    try:
        value: int | float = int(text, 10)
    except (TypeError, ValueError):
        try:
            value = float(text)
        except (TypeError, ValueError):
            return float(DEFAULT_PROGRESS_INTERVAL_SECONDS)
    return _safe_interval(value)


def _detail_enabled() -> bool:
    # Older runners supplied a v3 path without a detail setting.
    return os.environ.get("QEXP_PROGRESS_DETAIL", "1") == "1"


_MessageAtom = str | int | None
_MessageParts = tuple[_MessageAtom, ...]
_MessageRenderer = Callable[[_MessageParts], str | None]


def _valid_message_parts(parts: object) -> bool:
    if type(parts) is not tuple or len(parts) > 16:
        return False
    for atom in parts:
        if atom is None:
            continue
        if type(atom) is int:
            if not 0 <= atom <= 2**63 - 1:
                return False
        elif not _valid_text(atom, 256):
            return False
    return True


def _same_pending_update(
    pending: dict[str, Any] | None,
    candidate: dict[str, Any],
) -> bool:
    if pending is None or any(
        pending[name] != candidate[name]
        for name in ("stage", "current", "total", "unit", "_overall", "_metrics", "_completeness", "_message_parts")
    ):
        return False
    if candidate["_message_parts"] is None:
        return pending["message"] == candidate["message"]
    return pending["_render_message"] is candidate["_render_message"]


def _path_offset(path: Path, interval: float) -> float:
    digest = hashlib.sha256(os.fsencode(path)).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 * interval


def _next_deadline(deadline: float, now: float, interval: float) -> float:
    if not math.isfinite(deadline):
        return float("inf")
    target = now + interval
    if not math.isfinite(target):
        return float("inf")
    ratio = (target - deadline) / interval
    rounded = round(ratio)
    steps = max(
        1,
        rounded if math.isclose(ratio, rounded, rel_tol=1e-12, abs_tol=1e-12) else math.ceil(ratio),
    )
    candidate = deadline + steps * interval
    if not math.isfinite(candidate):
        return float("inf")
    return max(candidate, target)


def _is_primary() -> bool:
    for name in ("RANK", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK"):
        value = os.environ.get(name)
        if value is not None:
            return value == "0"
    return True


class _Reporter:
    """One process-local latest-value writer.

    Filesystem I/O happens only on the daemon writer. ``update`` uses a
    non-blocking state lock. The first accepted update may pay normal Python
    daemon-thread startup cost, but never waits for mailbox filesystem I/O.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        interval_seconds: float = DEFAULT_PROGRESS_INTERVAL_SECONDS,
        detail: bool = True,
    ) -> None:
        self.path = Path(path)
        self._detail = detail
        self._interval = _safe_interval(interval_seconds)
        self._pid = os.getpid()
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._close_requested = threading.Event()
        self._pending: dict[str, Any] | None = None
        self._inflight: dict[str, Any] | None = None
        self._last_written_source: dict[str, Any] | None = None
        self._last_written_key: tuple[Any, ...] | None = None
        self._next_due = float("-inf")
        self._retry_due = float("-inf")
        self._failure_delay_seconds = _INITIAL_RETRY_DELAY_SECONDS
        self._final_exception_available = True
        self._closing_failures = 0
        self._thread: threading.Thread | None = None
        self._managed = False

    def update(
        self,
        *,
        stage: str,
        current: int | None = None,
        total: int | None = None,
        unit: str | None = None,
        message: str | None = None,
        metrics: object = None,
        overall: Counter | None = None,
        _metrics_source_count: int | None = None,
        _message_parts: _MessageParts | None = None,
        _render_message: _MessageRenderer | None = None,
    ) -> bool:
        if os.getpid() != self._pid or not _is_primary():
            return False
        try:
            if _message_parts is None:
                if _render_message is not None:
                    return False
                # Use built-in strings without invoking subclass overrides.
                stage = str.__str__(stage) if isinstance(stage, str) else stage
                unit = str.__str__(unit) if isinstance(unit, str) else unit
                message = str.__str__(message) if isinstance(message, str) else message
            elif not _valid_message_parts(_message_parts) or type(_render_message) is not FunctionType:
                return False
            else:
                message = None
            if _validate_update(
                stage=stage,
                current=current,
                total=total,
                unit=unit,
                message=message,
                overall=overall,
                normalize_activity=False,
            ):
                return False

            captured_metrics = completeness = None
            if self._detail:
                captured_metrics, completeness = capture_metrics(metrics)
                if _metrics_source_count is not None:
                    if (
                        type(_metrics_source_count) is not int
                        or _metrics_source_count < len(captured_metrics)
                        or _metrics_source_count.bit_length() > 63
                    ):
                        return False
                    omitted = _metrics_source_count - len(captured_metrics)
                    reasons = list(completeness["reasons"])
                    if _metrics_source_count > MAX_METRICS and "metric_limit" not in reasons:
                        reasons.append("metric_limit")
                    if omitted > 0 and not reasons:
                        reasons.append("invalid_metrics")
                    if omitted == 0 and reasons:
                        return False
                    completeness = {
                        "complete": omitted == 0,
                        "omitted_metrics": omitted,
                        "reasons": reasons,
                    }
            candidate = {
                "stage": stage,
                "current": current,
                "total": total,
                "unit": unit,
                "message": message,
                "_overall": normalize_overall(overall) if self._detail else None,
                "_message_parts": _message_parts,
                "_render_message": _render_message,
                "_metrics": captured_metrics,
                "_completeness": completeness,
            }
            if not self._lock.acquire(blocking=False):
                return False
            try:
                if self._close_requested.is_set():
                    return False
                if _same_pending_update(self._pending, candidate):
                    return True
                active = self._inflight if self._inflight is not None else self._last_written_source
                if _same_pending_update(active, candidate):
                    # The current fact supersedes any queued change.
                    self._pending = None
                    return True
                wake = self._pending is None
                if self._thread is None:
                    # Serialize startup with close without holding the state lock across I/O.
                    thread = threading.Thread(target=self._run, name="qexp-progress-writer", daemon=True)
                    thread.start()
                    self._thread = thread
                self._pending = candidate
                if wake:
                    self._wake.set()
            finally:
                self._lock.release()
            return True
        except Exception:
            return False

    def request_managed_close(self) -> None:
        """Signal shutdown without taking either reporter lock or joining the writer."""
        if os.getpid() != self._pid:
            return
        self._close_requested.set()
        self._wake.set()

    def _build_payload(self, pending: dict[str, Any]) -> dict[str, Any] | None:
        renderer = pending["_render_message"]
        return fit_payload_v3(
            update_id=uuid.uuid4().hex,
            stage=pending["stage"],
            current=pending["current"],
            total=pending["total"],
            unit=pending["unit"],
            message=renderer(pending["_message_parts"]) if renderer is not None else pending["message"],
            overall=pending["_overall"],
            metrics=pending["_metrics"] or {},
            completeness=pending["_completeness"] or {"complete": True, "omitted_metrics": 0, "reasons": []},
        )

    def _run(self) -> None:
        delay: float | None = None
        while True:
            self._wake.wait(None if delay is None else min(delay, threading.TIMEOUT_MAX))
            self._wake.clear()
            with self._lock:
                pending = self._pending
                closing = self._close_requested.is_set()
                if closing and (not self._final_exception_available or self._closing_failures >= 3):
                    self._pending = None
                    return
                if pending is not None and _same_pending_update(self._last_written_source, pending):
                    self._pending = pending = None
                if pending is None:
                    if closing:
                        return
                    delay = None
                    continue
                deadline = self._retry_due if closing else max(self._retry_due, self._next_due)
                now = time.monotonic()
                if now < deadline:
                    delay = deadline - now
                    continue
                self._pending = None
                self._inflight = pending

            materialized = pending.get("_materialized")
            if materialized is None:
                try:
                    payload = self._build_payload(pending)
                    key = semantic_key_v3(payload) if payload is not None else None
                except Exception:
                    pass
                else:
                    pending["_materialized"] = materialized = payload, key
            payload, key = materialized if materialized is not None else (None, None)

            write = payload is not None and key != self._last_written_key
            failed = False
            if write:
                try:
                    replace_advisory_snapshot(self.path, payload, max_bytes=MAX_PAYLOAD_V3_BYTES)
                except Exception:
                    failed = True

            with self._lock:
                self._inflight = None
                if failed:
                    retry_delay = self._failure_delay_seconds
                    self._failure_delay_seconds = min(retry_delay * 2, _MAX_RETRY_DELAY_SECONDS)
                    self._retry_due = time.monotonic() + retry_delay
                    if closing:
                        self._closing_failures += 1
                    if self._pending is None and self._closing_failures < 3:
                        self._pending = pending
                elif materialized is not None:
                    pending.pop("_materialized")
                    self._last_written_source = pending
                    if write:
                        succeeded_at = time.monotonic()
                        if self._last_written_key is None:
                            self._next_due = succeeded_at + self._interval + _path_offset(self.path, self._interval)
                        elif not closing:
                            self._next_due = _next_deadline(self._next_due, succeeded_at, self._interval)
                        self._last_written_key = key
                        self._retry_due = float("-inf")
                        self._failure_delay_seconds = _INITIAL_RETRY_DELAY_SECONDS
                        if closing:
                            self._final_exception_available = False
                delay = 0.0 if self._pending is not None or self._close_requested.is_set() else None

    def close(self, *, timeout: float = 0.1) -> None:
        """Request shutdown immediately and wait only within the supplied budget."""
        if os.getpid() != self._pid:
            return
        self._close_requested.set()
        self._wake.set()
        try:
            budget = max(0.0, min(float(timeout), 1.0))
        except (TypeError, ValueError):
            budget = 0.1
        deadline = time.monotonic() + budget
        remaining = max(0.0, deadline - time.monotonic())
        try:
            if not self._lock.acquire(timeout=remaining):
                return
        except Exception:
            return
        try:
            thread = self._thread
        finally:
            self._lock.release()
        if thread is None:
            return
        remaining = max(0.0, deadline - time.monotonic())
        try:
            thread.join(timeout=remaining)
        except RuntimeError:
            pass

    def replaceable(self) -> bool:
        """Whether a new singleton can be created without overlapping writers."""
        thread = self._thread
        if thread is None:
            return self._close_requested.is_set()
        return not thread.is_alive()


_reporter: _Reporter | None = None
_reporter_lock = threading.Lock()


def _get_reporter() -> _Reporter | None:
    global _reporter
    path = os.environ.get("QEXP_PROGRESS_V3_PATH")
    if not path or not _is_primary():
        return None
    desired_path = Path(path)
    pid = os.getpid()
    current = _reporter
    if current is not None:
        if current._pid != pid:
            return None
        if not current.replaceable():
            # A later Attempt cannot use a still-running writer for an older path.
            return current if current.path == desired_path else None
    if not _reporter_lock.acquire(blocking=False):
        return None
    try:
        current = _reporter
        if current is not None:
            if current._pid != pid:
                return None
            if not current.replaceable():
                return current if current.path == desired_path else None
        _reporter = _Reporter(desired_path, interval_seconds=_environment_interval(), detail=_detail_enabled())
        return _reporter
    finally:
        _reporter_lock.release()


def update(
    *,
    stage: str,
    current: int | None = None,
    total: int | None = None,
    unit: str | None = None,
    message: str | None = None,
    metrics: object = None,
    overall: Counter | None = None,
) -> bool:
    """Offer progress to the current qexp Attempt, or safely do nothing."""
    try:
        if validate_update(
            stage=stage,
            current=current,
            total=total,
            unit=unit,
            message=message,
            metrics=metrics,
            overall=overall,
        ):
            return False
        reporter = _get_reporter()
        if reporter is None:
            return False
        return reporter.update(
            stage=stage,
            current=current,
            total=total,
            unit=unit,
            message=message,
            metrics=metrics,
            overall=overall,
        )
    except Exception:
        return False


def _offer_managed_progress(
    *,
    stage: str,
    current: int | None = None,
    total: int | None = None,
    unit: str | None = None,
    message_parts: _MessageParts,
    render_message: _MessageRenderer,
    metrics: object = None,
    overall: Counter | None = None,
    _metrics_source_count: int | None = None,
) -> bool:
    """Offer bounded primitive progress data for formatting by the writer."""
    try:
        if _validate_update(
            stage=stage,
            current=current,
            total=total,
            unit=unit,
            message=None,
            metrics=metrics,
            overall=overall,
            normalize_activity=False,
        ):
            return False
        reporter = _get_reporter()
        if reporter is None:
            return False
        accepted = reporter.update(
            stage=stage,
            current=current,
            total=total,
            unit=unit,
            metrics=metrics,
            overall=overall,
            _metrics_source_count=_metrics_source_count,
            _message_parts=message_parts,
            _render_message=render_message,
        )
        if accepted:
            reporter._managed = True
        return accepted
    except Exception:
        return False


def flush(*, timeout: float = 0.1) -> None:
    """Close the process writer; reset only after its daemon has actually exited."""
    global _reporter
    reporter = _reporter
    if reporter is not None and reporter._pid != os.getpid():
        return
    try:
        budget = max(0.0, min(float(timeout), 1.0))
    except (TypeError, ValueError):
        budget = 0.1
    deadline = time.monotonic() + budget
    remaining = max(0.0, deadline - time.monotonic())
    try:
        if not _reporter_lock.acquire(timeout=remaining):
            return
    except Exception:
        return
    try:
        reporter = _reporter
        if reporter is not None:
            reporter.close(timeout=max(0.0, deadline - time.monotonic()))
            # A writer blocked in the filesystem remains the singleton sentinel.
            # The independent close-request Event guarantees it eventually exits.
            if reporter.replaceable():
                _reporter = None
    finally:
        _reporter_lock.release()


def _close_managed_progress() -> None:
    """Request automatic managed shutdown without waiting on either reporter lock."""
    reporter = _reporter
    if reporter is not None and reporter._managed:
        reporter.request_managed_close()


def _close_at_exit() -> None:
    reporter = _reporter
    if reporter is not None and reporter._managed:
        reporter.request_managed_close()
    else:
        flush()


atexit.register(_close_at_exit)
