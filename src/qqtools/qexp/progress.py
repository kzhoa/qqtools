"""Pure-stdlib single-writer progress reporter for qexp wire v3.

When ``QEXP_PROGRESS_PATH`` is unset, :func:`update` returns ``False`` with
zero overhead and zero threads started. Never creates parent directories.
"""

from __future__ import annotations

import atexit
import errno
import math
import os
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any

from ._wire_v3 import (
    MAX_LABEL_BYTES,
    MAX_MESSAGE_BYTES,
    MAX_METRICS,
    MAX_PAYLOAD_V3_BYTES,
    MAX_STAGE_BYTES,
    MAX_UNIT_BYTES,
    PROGRESS_SEQ_STRIDE,
    capture_metrics,
    coerce_scalar_metric,
    fit_payload_v3,
    replace_advisory_snapshot,
    semantic_key_v3,
    valid_int64_nonnegative,
    valid_text,
)

__all__ = ("Counter", "_detail_enabled", "flush", "tqdm", "update", "validate_update")

DEFAULT_PROGRESS_INTERVAL_SECONDS = 30.0
_INITIAL_RETRY_DELAY = 1.0
_MAX_RETRY_DELAY = 60.0
_RANK_ENV_VARS = ("RANK", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK")

_MessageParts = tuple[str | int | None, ...]
_MessageRenderer = Callable[[_MessageParts], str | None]


@dataclass(frozen=True, slots=True)
class Counter:
    """Producer-declared completed-work counter for ``overall`` progress."""

    current: int
    total: int | None = None
    unit: str = "steps"
    label: str | None = None


def _norm_str(value: object) -> object:
    return str.__str__(value) if isinstance(value, str) else value


def _norm_counter(value: Counter | None) -> dict[str, Any] | None:
    if value is None:
        return None
    return {
        "current": value.current,
        "total": value.total,
        "unit": _norm_str(value.unit),
        "label": _norm_str(value.label),
    }


def _validate_fields(
    *,
    stage: object,
    current: object = None,
    total: object = None,
    unit: object = None,
    message: object = None,
    overall: object = None,
    normalize: bool,
) -> tuple[str, ...]:
    if normalize:
        stage, unit, message = _norm_str(stage), _norm_str(unit), _norm_str(message)
    errors: list[str] = []
    if not valid_text(stage, MAX_STAGE_BYTES):
        errors.append(f"stage: nonempty str <= {MAX_STAGE_BYTES} UTF-8 bytes")
    cur_ok = valid_int64_nonnegative(current, optional=True)
    tot_ok = valid_int64_nonnegative(total, optional=True)
    if not cur_ok:
        errors.append("current: nonnegative int64 or None")
    if not tot_ok:
        errors.append("total: nonnegative int64 or None")
    if cur_ok and tot_ok and current is not None and total is not None and current > total:
        errors.append("current: must not exceed total")
    if not valid_text(unit, MAX_UNIT_BYTES, optional=True):
        errors.append(f"unit: None or nonempty str <= {MAX_UNIT_BYTES} UTF-8 bytes")
    if not valid_text(message, MAX_MESSAGE_BYTES, optional=True):
        errors.append(f"message: None or str <= {MAX_MESSAGE_BYTES} UTF-8 bytes")
    if overall is not None:
        if type(overall) is not Counter:
            errors.append("overall: must be a Counter or None")
        else:
            norm = _norm_counter(overall)
            assert norm is not None
            oc, ot, ou, ol = norm["current"], norm["total"], norm["unit"], norm["label"]
            oc_ok = valid_int64_nonnegative(oc)
            ot_ok = valid_int64_nonnegative(ot, optional=True)
            if not oc_ok:
                errors.append("overall.current: nonnegative int64")
            if not ot_ok:
                errors.append("overall.total: nonnegative int64 or None")
            if oc_ok and ot_ok and ot is not None and oc > ot:
                errors.append("overall.current: must not exceed overall.total")
            if not valid_text(ou, MAX_UNIT_BYTES):
                errors.append(f"overall.unit: nonempty str <= {MAX_UNIT_BYTES} UTF-8 bytes")
            if not valid_text(ol, MAX_LABEL_BYTES, optional=True) or ol == "":
                errors.append(f"overall.label: None or nonempty str <= {MAX_LABEL_BYTES} UTF-8 bytes")
    return tuple(errors)


def validate_update(
    *,
    stage: str,
    current: int | None = None,
    total: int | None = None,
    unit: str | None = None,
    message: str | None = None,
    metrics: object = None,
    overall: Counter | None = None,
) -> tuple[str, ...]:
    """Return bounded, field-qualified errors without reading runtime state."""
    del metrics
    return _validate_fields(
        stage=stage, current=current, total=total, unit=unit, message=message, overall=overall, normalize=True
    )


def _safe_interval(value: Any, *, min_value: float = 1.0) -> float:
    if type(value) not in (int, float) or value < min_value:
        return DEFAULT_PROGRESS_INTERVAL_SECONDS
    try:
        interval = float(value)
    except OverflowError:
        return DEFAULT_PROGRESS_INTERVAL_SECONDS
    return interval if math.isfinite(interval) else DEFAULT_PROGRESS_INTERVAL_SECONDS


def _env_interval() -> float:
    raw = os.environ.get("QEXP_PROGRESS_INTERVAL_SECONDS")
    if raw is None:
        return DEFAULT_PROGRESS_INTERVAL_SECONDS
    text = raw.strip()
    for parser in (lambda s: int(s, 10), float):
        try:
            return _safe_interval(parser(text), min_value=1.0)
        except (TypeError, ValueError):
            continue
    return DEFAULT_PROGRESS_INTERVAL_SECONDS


def _detail_enabled() -> bool:
    return os.environ.get("QEXP_PROGRESS_DETAIL", "1") == "1"


def _is_primary() -> bool:
    for name in _RANK_ENV_VARS:
        value = os.environ.get(name)
        if value is not None:
            return value == "0"
    return True


def _same_candidate(left: dict[str, Any] | None, right: dict[str, Any]) -> bool:
    if left is None:
        return False
    return all(
        left[k] == right[k]
        for k in (
            "stage",
            "current",
            "total",
            "unit",
            "message",
            "_message_parts",
            "_overall",
            "_metrics",
            "_completeness",
        )
    )


_seq_high_water: dict[str, int] = {}
_seq_lock = threading.Lock()


def _snapshot_scalar(value: object) -> object:
    """Preserve immutable built-ins verbatim; snapshot mutable duck-typed scalars."""
    if type(value) in (int, float, bool, str, type(None)):
        return value
    return coerce_scalar_metric(value)


class _Reporter:
    """Single background daemon writer with timer-drained coalescing and immediate bypass."""

    def __init__(self, path: Path, *, interval_seconds: float, detail: bool) -> None:
        self.path = path
        self._path_key = os.fspath(path)
        self._detail = detail
        self._interval = _safe_interval(interval_seconds, min_value=0.001)
        self._pid = os.getpid()
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._close_requested = False
        self._managed = False
        self._pending: dict[str, Any] | None = None
        self._coalesced: dict[str, Any] | None = None
        self._fast_slot: tuple[Any, ...] | None = None
        self._inflight: dict[str, Any] | None = None
        self._last_written_source: dict[str, Any] | None = None
        self._last_written_key: tuple[Any, ...] | None = None
        self._seq_exhausted = False
        self._next_due = float("-inf")
        self._retry_due = float("-inf")
        self._retry_delay = _INITIAL_RETRY_DELAY
        self._had_write_error = False
        self._thread: threading.Thread | None = None
        self._starting = False
        self._last_stage: str | None = None

    def _build_candidate(
        self,
        *,
        stage: object,
        current: int | None,
        total: int | None,
        unit: object,
        message: object,
        metrics: object,
        overall: Counter | None,
        metrics_source_count: int | None,
        message_parts: _MessageParts | None,
        render_message: _MessageRenderer | None,
    ) -> dict[str, Any] | None:
        ns, nu, nm = _norm_str(stage), _norm_str(unit), _norm_str(message)
        if _validate_fields(
            stage=ns, current=current, total=total, unit=nu, message=nm, overall=overall, normalize=False
        ):
            return None
        assert type(ns) is str
        cap_m, comp = capture_metrics(metrics, source_count=metrics_source_count) if self._detail else (None, None)
        return {
            "stage": ns,
            "current": current,
            "total": total,
            "unit": nu,
            "message": nm,
            "_message_parts": message_parts,
            "_render_message": render_message,
            "_overall": _norm_counter(overall) if self._detail else None,
            "_metrics": cap_m,
            "_completeness": comp,
        }

    def offer(
        self,
        *,
        stage: object,
        current: int | None,
        total: int | None,
        unit: object,
        message: object,
        metrics: object,
        overall: Counter | None,
        metrics_source_count: int | None = None,
        message_parts: _MessageParts | None = None,
        render_message: _MessageRenderer | None = None,
        managed: bool = False,
    ) -> bool:
        if os.getpid() != self._pid or _forked_child or not _is_primary():
            return False
        if self._close_requested or self._seq_exhausted:
            return False
        try:
            # Validate bounded activity and Counter fields up front without capturing metrics or locking.
            ns, nu, nm = _norm_str(stage), _norm_str(unit), _norm_str(message)
            if _validate_fields(
                stage=ns, current=current, total=total, unit=nu, message=nm, overall=overall, normalize=False
            ):
                return False
            assert type(ns) is str
            is_complete = type(current) is int and type(total) is int and current == total
            last_stage = self._last_stage
            if (
                last_stage is not None
                and ns == last_stage
                and not is_complete
                and not self._starting
                and self._thread is not None
                and time.monotonic() < self._next_due
            ):
                if type(metrics) is dict:
                    snap_count = dict.__len__(metrics)
                    if type(metrics_source_count) is int and metrics_source_count > snap_count:
                        snap_count = metrics_source_count
                    snap_metrics: object = {k: _snapshot_scalar(v) for k, v in islice(dict.items(metrics), MAX_METRICS)}
                    snap_source_count: int | None = snap_count
                else:
                    snap_metrics = metrics
                    snap_source_count = metrics_source_count
                slot = (
                    ns,
                    current,
                    total,
                    nu,
                    nm,
                    snap_metrics,
                    overall,
                    snap_source_count,
                    message_parts,
                    render_message,
                )
                if not self._lock.acquire(blocking=False):
                    return False
                try:
                    if self._close_requested or self._seq_exhausted:
                        return False
                    if managed:
                        self._managed = True
                    self._fast_slot = slot
                    if time.monotonic() >= self._next_due:
                        self._cond.notify()
                finally:
                    self._lock.release()
                return True
            cand = self._build_candidate(
                stage=ns,
                current=current,
                total=total,
                unit=nu,
                message=nm,
                metrics=metrics,
                overall=overall,
                metrics_source_count=metrics_source_count,
                message_parts=message_parts,
                render_message=render_message,
            )
            if cand is None:
                return False
            ns = cand["stage"]
            if not self._lock.acquire(blocking=False):
                return False
            try:
                if self._close_requested or self._seq_exhausted:
                    return False
                if managed:
                    self._managed = True
                self._fast_slot = None
                is_first = self._last_stage is None
                stage_changed = (not is_first) and (ns != self._last_stage)
                is_complete = type(current) is int and type(total) is int and current == total
                immediate = is_first or stage_changed or is_complete
                cand["_immediate"] = immediate

                active = self._inflight if self._inflight is not None else self._last_written_source
                if not immediate and self._pending is not None:
                    # Preserve any queued immediate frame; coalesce same-stage update for timer drain.
                    self._coalesced = None if _same_candidate(self._pending, cand) else cand
                    self._last_stage = ns
                    return True
                if self._pending is None and _same_candidate(active, cand):
                    self._coalesced = None
                    return True
                if _same_candidate(self._pending, cand):
                    return True
                if self._thread is None:
                    self._starting = True
                    thread = threading.Thread(target=self._run, name="qexp-progress-writer", daemon=True)
                    self._thread = thread
                    try:
                        thread.start()
                    except BaseException:
                        self._thread = None
                        self._starting = False
                        raise
                    self._starting = False
                if not immediate and time.monotonic() < self._next_due:
                    self._coalesced = cand
                    self._last_stage = ns
                    self._cond.notify()
                    return True
                self._pending = cand
                self._coalesced = None
                self._last_stage = ns
                self._cond.notify()
            finally:
                self._lock.release()
            return True
        except Exception:
            return False

    def _next_local_seq(self) -> int:
        with _seq_lock:
            return _seq_high_water.get(self._path_key, 0) + 1

    def _commit_local_seq(self, seq: int) -> None:
        with _seq_lock:
            if seq > _seq_high_water.get(self._path_key, 0):
                _seq_high_water[self._path_key] = seq

    def _promote_fast_slot_locked(self) -> None:
        raw = self._fast_slot
        if raw is None:
            return
        self._fast_slot = None
        try:
            cand = self._build_candidate(
                stage=raw[0],
                current=raw[1],
                total=raw[2],
                unit=raw[3],
                message=raw[4],
                metrics=raw[5],
                overall=raw[6],
                metrics_source_count=raw[7],
                message_parts=raw[8],
                render_message=raw[9],
            )
        except Exception:
            cand = None
        if cand is not None:
            cand["_immediate"] = False
            self._coalesced = cand

    def _run(self) -> None:
        while True:
            with self._cond:
                while True:
                    closing = self._close_requested
                    now = time.monotonic()
                    if self._fast_slot is not None and (closing or now >= max(self._retry_due, self._next_due)):
                        self._promote_fast_slot_locked()
                    if self._pending is None and self._coalesced is not None:
                        if closing or now >= max(self._retry_due, self._next_due):
                            self._pending = self._coalesced
                            self._coalesced = None
                        else:
                            wait_s = max(self._retry_due, self._next_due) - now
                            self._cond.wait(timeout=min(wait_s, threading.TIMEOUT_MAX))
                            continue
                    pending = self._pending
                    if pending is not None and _same_candidate(self._last_written_source, pending):
                        self._pending = pending = None
                        continue
                    if pending is None:
                        if closing:
                            return
                        if now < self._next_due:
                            self._cond.wait(timeout=min(self._next_due - now, threading.TIMEOUT_MAX))
                            continue
                        self._cond.wait()
                        continue
                    immediate = bool(pending.get("_immediate"))
                    deadline = self._retry_due if (closing or immediate) else max(self._retry_due, self._next_due)
                    if now < deadline:
                        self._cond.wait(timeout=min(deadline - now, threading.TIMEOUT_MAX))
                        continue
                    next_seq = self._next_local_seq()
                    if next_seq >= PROGRESS_SEQ_STRIDE:
                        self._seq_exhausted = True
                        self._pending = None
                        self._coalesced = None
                        if closing:
                            return
                        continue
                    self._pending = None
                    self._inflight = pending
                    break

            try:
                rendered_msg = pending["message"]
                if rendered_msg is None and pending["_render_message"] is not None:
                    parts = pending["_message_parts"]
                    rendered_msg = pending["_render_message"](parts if parts is not None else ())
                    if rendered_msg is not None and not valid_text(rendered_msg, MAX_MESSAGE_BYTES):
                        rendered_msg = None
                payload = fit_payload_v3(
                    update_id=uuid.uuid4().hex,
                    stage=pending["stage"],
                    current=pending["current"],
                    total=pending["total"],
                    unit=pending["unit"],
                    message=rendered_msg,
                    overall=pending["_overall"],
                    metrics=pending["_metrics"] or {},
                    completeness=pending["_completeness"] or {"complete": True, "omitted_metrics": 0, "reasons": []},
                    local_seq=next_seq,
                )
                key = semantic_key_v3(payload) if payload is not None else None
            except Exception:
                payload = key = None

            should_write = payload is not None and key != self._last_written_key
            failed = terminal = False
            if should_write:
                try:
                    replace_advisory_snapshot(self.path, payload, max_bytes=MAX_PAYLOAD_V3_BYTES)
                except (FileNotFoundError, NotADirectoryError, ValueError):
                    failed = terminal = True
                except OSError as exc:
                    failed = True
                    terminal = exc.errno in (errno.ELOOP, errno.ENOTDIR, errno.ENOENT)
                except Exception:
                    failed = True

            with self._cond:
                self._inflight = None
                if failed:
                    self._had_write_error = True
                    if terminal or self._close_requested:
                        self._pending = None
                        self._coalesced = None
                        self._retry_due = float("-inf")
                        if self._close_requested:
                            return
                    else:
                        self._retry_due = time.monotonic() + self._retry_delay
                        self._retry_delay = min(self._retry_delay * 2, _MAX_RETRY_DELAY)
                        if self._pending is None:
                            self._pending = pending
                elif payload is not None:
                    self._last_written_source = pending
                    self._had_write_error = False
                    if should_write:
                        self._commit_local_seq(next_seq)
                        self._last_written_key = key
                        self._next_due = time.monotonic() + self._interval
                        self._retry_due = float("-inf")
                        self._retry_delay = _INITIAL_RETRY_DELAY
                if (
                    self._close_requested
                    and self._pending is None
                    and self._coalesced is None
                    and self._fast_slot is None
                ):
                    return

    def request_managed_close(self) -> None:
        """Signal close without blocking the caller when the writer is busy."""
        if os.getpid() != self._pid or _forked_child:
            return
        self._close_requested = True
        if self._lock.acquire(blocking=False):
            try:
                self._cond.notify_all()
            finally:
                self._lock.release()

    def close(self, *, timeout: float) -> bool:
        if os.getpid() != self._pid or _forked_child:
            return False
        deadline = time.monotonic() + timeout
        if not self._lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
            return False
        try:
            self._close_requested = True
            self._cond.notify_all()
            thread = self._thread
        finally:
            self._lock.release()
        if thread is not None:
            try:
                thread.join(timeout=max(0.0, deadline - time.monotonic()))
            except RuntimeError:
                return False
            if thread.is_alive():
                return False
        return (
            not self._had_write_error and self._pending is None and self._coalesced is None and self._fast_slot is None
        )

    def replaceable(self) -> bool:
        if self._starting:
            return False
        return self._close_requested if self._thread is None else not self._thread.is_alive()


_reporter: _Reporter | None = None
_reporter_lock = threading.Lock()
_forked_child = False


def _reset_after_fork() -> None:
    global _reporter, _reporter_lock, _forked_child, _seq_lock
    _forked_child = True
    _reporter = None
    _reporter_lock = threading.Lock()
    _seq_lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork)


def _get_reporter() -> _Reporter | None:
    global _reporter
    if _forked_child:
        return None
    raw_path = os.environ.get("QEXP_PROGRESS_PATH")
    if not raw_path or not _is_primary():
        return None
    desired = Path(raw_path)
    pid = os.getpid()
    cur = _reporter
    if cur is not None and (cur._pid != pid or not cur.replaceable()):
        return cur if cur._pid == pid and cur.path == desired else None
    if not _reporter_lock.acquire(blocking=False):
        return None
    try:
        cur = _reporter
        if cur is not None and (cur._pid != pid or not cur.replaceable()):
            return cur if cur._pid == pid and cur.path == desired else None
        _reporter = _Reporter(desired, interval_seconds=_env_interval(), detail=_detail_enabled())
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
    """Offer progress to the current qexp Attempt, or safely return ``False``."""
    try:
        if _forked_child:
            return False
        reporter = _get_reporter()
        if reporter is None or reporter._close_requested:
            return False
        return reporter.offer(
            stage=stage, current=current, total=total, unit=unit, message=message, metrics=metrics, overall=overall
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
    """Offer bounded primitive progress data for formatting on the writer thread."""
    try:
        if _forked_child:
            return False
        reporter = _get_reporter()
        if reporter is None or reporter._close_requested:
            return False
        return reporter.offer(
            stage=stage,
            current=current,
            total=total,
            unit=unit,
            message=None,
            metrics=metrics,
            overall=overall,
            metrics_source_count=_metrics_source_count,
            message_parts=message_parts,
            render_message=render_message,
            managed=True,
        )
    except Exception:
        return False


def flush(timeout: float = 2.0) -> bool:
    """Close and wait up to ``timeout`` seconds for the background writer to finish."""
    global _reporter
    if _forked_child:
        return False
    reporter = _reporter
    if reporter is None:
        return True
    if reporter._pid != os.getpid():
        return False
    try:
        budget = max(0.0, min(float(timeout), 30.0))
    except (TypeError, ValueError):
        budget = 2.0
    deadline = time.monotonic() + budget
    if not _reporter_lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
        return False
    try:
        reporter = _reporter
        if reporter is None:
            return True
        ok = reporter.close(timeout=max(0.0, deadline - time.monotonic()))
        if reporter.replaceable():
            _reporter = None
        return ok
    finally:
        _reporter_lock.release()


def _close_managed_progress() -> None:
    """Request automatic managed shutdown without waiting on a blocked writer."""
    reporter = _reporter
    if reporter is not None and reporter._managed:
        reporter.request_managed_close()


class tqdm:
    """Lightweight iterable and manual progress wrapper backed by :func:`update`."""

    def __init__(
        self,
        iterable: Iterable[Any] | None = None,
        desc: str | None = None,
        total: int | None = None,
        unit: str | None = "it",
        *,
        stage: str = "progress",
        metrics: Mapping[str, object] | None = None,
        overall: Counter | None = None,
        initial: int = 0,
        disable: bool = False,
        **_: Any,
    ) -> None:
        self._iterable = iterable
        self._desc = desc
        if total is None and iterable is not None:
            try:
                total = len(iterable)  # type: ignore[arg-type]
            except TypeError:
                total = None
        self.total = total if type(total) is int and total >= 0 else None
        self.n = initial if type(initial) is int and initial >= 0 else 0
        self._unit = unit
        self._stage = stage
        self._metrics: dict[str, object] | None = dict(metrics) if isinstance(metrics, Mapping) else None
        self._overall = overall
        self._disable = bool(disable)
        self._closed = False

    def _emit(self) -> bool:
        if self._disable or self._closed:
            return False
        current = self.n
        total = self.total
        if total is not None and current > total:
            current = total
        return update(
            stage=self._stage,
            current=current,
            total=total,
            unit=self._unit,
            message=self._desc,
            metrics=self._metrics,
            overall=self._overall,
        )

    def __iter__(self) -> Iterator[Any]:
        if self._iterable is None:
            raise TypeError("'NoneType' object is not iterable")
        try:
            for item in self._iterable:
                yield item
                self.update(1)
        finally:
            self.close()

    def __enter__(self) -> tqdm:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        del exc_type, exc, tb
        self.close()

    def update(self, n: int = 1) -> bool:
        """Advance progress by ``n`` steps and offer an update."""
        if self._disable or self._closed:
            return False
        if type(n) is int and n >= 0:
            self.n += n
        return self._emit()

    def set_description(self, desc: str | None = None, refresh: bool = True) -> None:
        """Update the current message/description."""
        self._desc = desc
        if refresh:
            self._emit()

    def set_postfix(
        self,
        ordered_dict: Mapping[str, object] | None = None,
        refresh: bool = True,
        **kwargs: object,
    ) -> None:
        """Update reported scalar metrics from ``ordered_dict`` and keyword arguments."""
        merged: dict[str, object] = dict(self._metrics) if self._metrics is not None else {}
        if isinstance(ordered_dict, Mapping):
            merged.update(ordered_dict)
        if kwargs:
            merged.update(kwargs)
        self._metrics = merged
        if refresh:
            self._emit()

    def close(self) -> None:
        """Emit final state and flush if not already closed."""
        if self._closed:
            return
        if not self._disable:
            self._emit()
            flush()
        self._closed = True


def _close_at_exit() -> None:
    if _forked_child:
        return
    reporter = _reporter
    if reporter is None:
        return
    if reporter._managed:
        reporter.request_managed_close()
    else:
        flush(timeout=0.5)


atexit.register(_close_at_exit)
