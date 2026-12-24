"""Bounded, symlink-safe on-demand log-tail progress parser (wire v3 Pull fallback)."""

from __future__ import annotations

import contextvars
import logging
import math
import os
import queue
import re
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, InvalidStateError, wait
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from datetime import time as dt_time
from pathlib import Path
from typing import Any, Final

from ...project.layout import ProjectLayout, read_confined_log_tail
from ...storage import IoBoundaryViolationError, ReadOnlyViolationError

MAX_METRICS: Final[int] = 32
DEFAULT_TAIL_MAX_BYTES: Final[int] = 65_536
DEFAULT_PULL_TIMEOUT_SECONDS: Final[float] = 0.30
DEFAULT_PULL_BATCH_TIMEOUT_SECONDS: Final[float] = 1.0
MAX_CONCURRENT_LOG_PULLS: Final[int] = 8

_GUARD_ERRORS = (ReadOnlyViolationError, IoBoundaryViolationError)
_ANSI_RE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])")
_RANK_RE = re.compile(r"(?:^|[\[\s(|])rank\s*[:=]?\s*(\d+)\b", re.IGNORECASE)
_ISO_TS_RE = re.compile(
    r"^\s*\[?(?P<ts>\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d{1,6})?(?:Z|[+-]\d{2}:?\d{2})?)\]?\s*"
)
_HMS_TS_RE = re.compile(r"^\s*\[(?P<hms>\d{2}:\d{2}:\d{2})\]\s*(?:(?:DEBUG|INFO|WARNING|WARN|ERROR|CRITICAL)\b\s*)?")
_RICH_LEVEL_RE = re.compile(r"^(?:DEBUG|INFO|WARNING|WARN|ERROR|CRITICAL)\b\s*")
_RICH_CONT_RE = re.compile(r"^\s{8,}(?!(?:DEBUG|INFO|WARNING|WARN|ERROR|CRITICAL)\b)\S")
_STAGE_MAP: Final[dict[str, str]] = {
    "train": "train",
    "training": "train",
    "val": "validation",
    "valid": "validation",
    "validation": "validation",
    "test": "test",
    "eval": "test",
    "evaluation": "test",
    "predict": "predict",
    "inference": "inference",
}
_QPIPE_RE = re.compile(
    r"\[(?P<stage>Train|Training|Val|Valid|Validation|Test|Eval|Evaluation|Predict|Inference)\]\s+"
    r"(?:Epoch\s+(?P<ep_c>\d+)(?:/(?P<ep_t>\d+))?\s+)?Batch\s+(?P<cur>\d+)/(?P<tot>\d+)"
    r"(?:\s+Step\s+(?P<st_c>\d+)/(?P<st_t>\d+))?(?P<tail>.*)$",
    re.IGNORECASE,
)
_QPIPE_EVAL_PROGRESS_RE = re.compile(
    r"\bEvaluation\s+progress(?:\s*\(\s*(?P<stage>val|test|validation)\s*\))?"
    r"\s*:\s*(?P<cur>\d+)\s+batches?\s+processed\b(?P<tail>.*)$",
    re.IGNORECASE,
)
_QPIPE_FINISHED_RE = re.compile(
    r"\bTraining\s+finished\s*:\s*(?P<tail>.*)$",
    re.IGNORECASE,
)
_QPIPE_FINISH_REASON_RE = re.compile(r"(?:^|[\s,;])reason=(?P<reason>[A-Za-z0-9_.-]+)", re.IGNORECASE)
_INT64_MAX: Final[int] = (1 << 63) - 1
_QPIPE_METRIC_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?P<key>[A-Za-z_][A-Za-z0-9_.-]{0,63})\s*[:=]\s*"
    r"(?P<val>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)(?![A-Za-z0-9_.-])"
)
_TQDM_DET_RE = re.compile(
    r"^(?P<pfx>.*?)(?:^|\s)(?P<pct>\d{1,3})%\|[^|\r\n]*\|\s*(?P<cur>\d+)/(?P<tot>\d+)\s*\[(?P<brk>[^\]\r\n]+)\]\s*$"
)
_TQDM_OPEN_RE = re.compile(
    r"^(?P<pfx>.*?)(?:^|\s)(?P<cur>\d+)(?P<unit>[A-Za-z_][A-Za-z0-9_]{0,15})\s*"
    r"\[(?P<el>(?:\d+:)?\d{1,2}:\d{2}),\s*(?P<rate>[\d.?]+)\s*(?P<ru>[A-Za-z]+/s|s/[A-Za-z]+)(?P<rest>[^\]\r\n]*)\]\s*$"
)
_TQDM_TIME_RE = re.compile(r"(?P<el>(?:\d+:)?\d{1,2}:\d{2})\s*<\s*(?P<rem>(?:\d+:)?\d{1,2}:\d{2}|\?)")
_TQDM_UNIT_RE = re.compile(
    r"(?:[\d.?]+\s*(?P<per_s>[A-Za-z_][A-Za-z0-9_]{0,31})/s|[\d.?]+\s*s/(?P<s_per>[A-Za-z_][A-Za-z0-9_]{0,31}))"
)
_TQDM_METRIC_RE = re.compile(
    r"(?:^|,)\s*(?P<key>[A-Za-z_][A-Za-z0-9_.-]{0,63})\s*=\s*"
    r"(?P<val>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)(?=\s*(?:,|$))"
)


@dataclass(frozen=True, slots=True)
class LogPullRequest:
    """Single task attempt log-tail pull descriptor for :func:`pull_progress_batch`."""

    task_id: str
    attempt_id: str
    attempt_number: int
    machine_name: str
    logs_root: Path
    relative_path: Path


def _extract_ts_and_body(line: str, fallback: datetime, last_ts: datetime | None) -> tuple[datetime | None, str]:
    if (match := _ISO_TS_RE.match(line)) is not None:
        raw = match.group("ts").replace(",", ".")
        raw = f"{raw[:-1]}+00:00" if raw.endswith("Z") else raw
        try:
            parsed = datetime.fromisoformat(raw)
        except ValueError:
            return None, line
        return (
            parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)
        ), line[match.end() :]
    if (hms := _HMS_TS_RE.match(line)) is not None:
        try:
            hh, mm, ss = (int(part) for part in hms.group("hms").split(":"))
            parsed_time = dt_time(hh, mm, ss)
        except ValueError:
            return None, line
        anchor = last_ts or fallback
        candidate = datetime.combine(anchor.date(), parsed_time, tzinfo=anchor.tzinfo or timezone.utc)
        if last_ts is not None and candidate < last_ts - timedelta(hours=12):
            candidate += timedelta(days=1)
        elif last_ts is None and candidate > fallback + timedelta(hours=12):
            candidate -= timedelta(days=1)
        return candidate.astimezone(timezone.utc), line[hms.end() :]
    if (blank := _RICH_LEVEL_RE.match(line)) is not None:
        return last_ts, line[blank.end() :]
    return None, line


def _parse_hms(text: str) -> float | None:
    if text == "?":
        return None
    try:
        nums = [int(part) for part in text.split(":")]
    except ValueError:
        return None
    if len(nums) == 2 and nums[0] >= 0 and 0 <= nums[1] < 60:
        return float(nums[0] * 60 + nums[1])
    if len(nums) == 3 and nums[0] >= 0 and 0 <= nums[1] < 60 and 0 <= nums[2] < 60:
        return float(nums[0] * 3600 + nums[1] * 60 + nums[2])
    return None


def _parse_metrics(text: str, pattern: re.Pattern[str]) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for match in pattern.finditer(text):
        if len(metrics) >= MAX_METRICS:
            break
        raw_key = match.group("key")
        with suppress(ValueError):
            value = float(match.group("val"))
            if math.isfinite(value):
                metrics["lr" if raw_key.lower() == "lr" else raw_key] = value
    return metrics


def _qpipeline_eta(samples: list[tuple[str, str, str, int, int, datetime | None]]) -> float | None:
    stage, scope, unit, latest_cur, total, latest_ts = samples[-1]
    if total <= 0 or latest_ts is None or latest_cur >= total:
        return 0.0 if total > 0 and latest_cur >= total else None
    earliest: tuple[int, datetime] | None = None
    prev_cur = latest_cur
    for s_stage, s_scope, s_unit, s_cur, s_tot, s_ts in reversed(samples[:-1]):
        if s_stage != stage:
            continue
        if s_scope != scope or s_unit != unit or s_tot != total:
            break
        if s_cur > prev_cur:
            break
        if s_cur == prev_cur:
            if s_cur < latest_cur and s_ts is not None:
                earliest = (s_cur, s_ts)
            continue
        prev_cur = s_cur
        if s_ts is not None:
            earliest = (s_cur, s_ts)
    if earliest is None:
        return None
    delta_work, delta_sec = latest_cur - earliest[0], (latest_ts - earliest[1]).total_seconds()
    return None if delta_work <= 0 or delta_sec <= 0 else (total - latest_cur) / (delta_work / delta_sec)


def _clean_stage(prefix: str) -> str:
    cleaned = re.sub(r"^(?:\s*\[[^\]]*\]\s*)+", "", prefix).strip().rstrip(":").strip()
    return "progress" if not cleaned else _STAGE_MAP.get(cleaned.lower(), cleaned[:64])


def _qpipeline_overall(
    *,
    stage: str,
    cur: int,
    tot: int,
    ep_c: str | None,
    ep_t: str | None,
    st_c: str | None,
    st_t: str | None,
) -> dict[str, Any] | None:
    if stage != "train":
        return None
    if st_c is not None and st_t is not None:
        step_cur, step_tot = int(st_c), int(st_t)
        if 0 < step_tot <= _INT64_MAX and 0 <= step_cur <= step_tot:
            return {"current": step_cur, "total": step_tot, "unit": "step", "label": "Training"}
    if ep_c is not None and ep_t is not None:
        epoch_cur, epoch_tot = int(ep_c), int(ep_t)
        if 0 < epoch_cur <= epoch_tot <= _INT64_MAX:
            est_tot = epoch_tot * tot
            if est_tot <= _INT64_MAX:
                est_cur = min((epoch_cur - 1) * tot + cur, est_tot)
                return {"current": est_cur, "total": est_tot, "unit": "batch", "label": "Training"}
            return {"current": min(epoch_cur - 1, epoch_tot), "total": epoch_tot, "unit": "epoch", "label": "Training"}
    return None


def _parse_qpipeline(lines: list[tuple[datetime | None, str]], fallback: datetime) -> dict[str, Any] | None:
    samples: list[tuple[str, str, str, int, int, datetime | None]] = []
    parsed: dict[str, Any] | None = None
    last_train_overall: dict[str, Any] | None = None
    explicit_eta: tuple[bool, float | None] = (False, None)
    for ts, body in lines:
        if (match := _QPIPE_RE.search(body)) is not None:
            cur, tot = int(match.group("cur")), int(match.group("tot"))
            if tot <= 0 or not 0 <= cur <= tot:
                continue
            stage = _STAGE_MAP.get(match.group("stage").lower(), match.group("stage").lower())
            ep_c, ep_t = match.group("ep_c"), match.group("ep_t")
            st_c, st_t = match.group("st_c"), match.group("st_t")
            msg = f"Epoch {ep_c}/{ep_t}" if ep_c and ep_t else (f"Epoch {ep_c}" if ep_c else None)
            overall = _qpipeline_overall(stage=stage, cur=cur, tot=tot, ep_c=ep_c, ep_t=ep_t, st_c=st_c, st_t=st_t)
            if overall is not None:
                last_train_overall = overall
            elif stage != "train" and last_train_overall is not None:
                overall = last_train_overall
            eta_overall = overall if stage == "train" else None
            eta_scope = "overall" if eta_overall is not None else (f"local:{ep_c}" if ep_c is not None else "local")
            eta_unit = eta_overall["unit"] if eta_overall is not None else "batch"
            eta_cur = eta_overall["current"] if eta_overall is not None else cur
            eta_tot = eta_overall["total"] if eta_overall is not None else tot
            samples.append((stage, eta_scope, eta_unit, eta_cur, eta_tot, ts))
            explicit_eta = (False, None)
            parsed = {
                "parser": "qpipeline",
                "stage": stage,
                "current": cur,
                "total": tot,
                "unit": "batch",
                "message": msg,
                "overall": overall,
                "timestamp": ts or fallback,
                "metrics": _parse_metrics(match.group("tail"), _QPIPE_METRIC_RE),
            }
            continue
        if (eval_match := _QPIPE_EVAL_PROGRESS_RE.search(body)) is not None:
            cur = int(eval_match.group("cur"))
            raw_stage = eval_match.group("stage")
            eval_stage = "validation" if not raw_stage else _STAGE_MAP.get(raw_stage.lower(), raw_stage.lower())
            explicit_eta = (True, None)
            parsed = {
                "parser": "qpipeline",
                "stage": eval_stage,
                "current": cur,
                "total": None,
                "unit": "batch",
                "message": None,
                "overall": last_train_overall,
                "timestamp": ts or fallback,
                "metrics": _parse_metrics(eval_match.group("tail"), _QPIPE_METRIC_RE),
            }
            continue
        if (fin_match := _QPIPE_FINISHED_RE.search(body)) is not None:
            fin_tail = fin_match.group("tail").strip()
            explicit_eta = (True, 0.0)
            prev_stage = parsed["stage"] if parsed is not None else "train"
            reason_match = _QPIPE_FINISH_REASON_RE.search(fin_tail)
            reason = reason_match.group("reason").lower() if reason_match is not None else None
            is_limit_finish = reason in {"max_steps", "max_epochs"}
            fin_stage = prev_stage if is_limit_finish else "train"
            if last_train_overall is not None:
                counter_src: dict[str, Any] | None = last_train_overall
            elif parsed is not None and (is_limit_finish or parsed["stage"] == "train"):
                counter_src = parsed
            else:
                counter_src = None
            fin_cur = (
                last_train_overall["total"]
                if is_limit_finish and last_train_overall is not None
                else (counter_src["current"] if counter_src is not None else None)
            )
            fin_tot = counter_src["total"] if counter_src is not None else None
            fin_unit = counter_src["unit"] if counter_src is not None else "step"
            fin_overall = (
                {**last_train_overall, "current": last_train_overall["total"]}
                if is_limit_finish and last_train_overall is not None
                else (dict(last_train_overall) if last_train_overall is not None else None)
            )
            fin_metrics = parsed["metrics"] if parsed is not None and parsed["stage"] == fin_stage else {}
            parsed = {
                "parser": "qpipeline",
                "stage": fin_stage,
                "current": fin_cur,
                "total": fin_tot,
                "unit": fin_unit,
                "message": fin_tail or "Training finished",
                "overall": fin_overall,
                "timestamp": ts or fallback,
                "metrics": fin_metrics,
            }
    if parsed is not None:
        parsed["eta_seconds"] = explicit_eta[1] if explicit_eta[0] else (_qpipeline_eta(samples) if samples else None)
    return parsed


def _parse_tqdm(lines: list[tuple[datetime | None, str]], fallback: datetime) -> dict[str, Any] | None:
    for ts, body in reversed(lines):
        if (det := _TQDM_DET_RE.match(body)) is not None:
            pct, cur, tot, brk = int(det.group("pct")), int(det.group("cur")), int(det.group("tot")), det.group("brk")
            if pct > 100 or tot <= 0 or not 0 <= cur <= tot or (tm := _TQDM_TIME_RE.search(brk)) is None:
                continue
            rate_m = _TQDM_UNIT_RE.search(brk)
            unit = (rate_m.group("per_s") or rate_m.group("s_per")) if rate_m else "it"
            return {
                "parser": "tqdm",
                "stage": _clean_stage(det.group("pfx")),
                "current": cur,
                "total": tot,
                "unit": unit[:32],
                "message": None,
                "metrics": _parse_metrics(brk, _TQDM_METRIC_RE),
                "timestamp": ts or fallback,
                "eta_seconds": 0.0 if cur == tot else _parse_hms(tm.group("rem")),
            }
        if (op := _TQDM_OPEN_RE.match(body)) is not None:
            return {
                "parser": "tqdm",
                "stage": _clean_stage(op.group("pfx")),
                "current": int(op.group("cur")),
                "total": None,
                "unit": op.group("unit")[:32],
                "message": None,
                "eta_seconds": None,
                "metrics": _parse_metrics(op.group("rest"), _TQDM_METRIC_RE),
                "timestamp": ts or fallback,
            }
    return None


def _unwrap_lines(text: str) -> list[str]:
    logical: list[str] = []
    for line in text.replace("\r\n", "\n").split("\n"):
        if "\r" in line:
            logical.extend(s for seg in line.split("\r") if (s := _ANSI_RE.sub("", seg).strip()))
            continue
        no_ansi = _ANSI_RE.sub("", line)
        if not (stripped := no_ansi.strip()):
            continue
        if logical and _RICH_CONT_RE.match(no_ansi):
            logical[-1] = f"{logical[-1]} {stripped}"
        else:
            logical.append(stripped)
    return logical


def parse_progress_from_log_text(
    text: str,
    *,
    task_id: str,
    attempt_id: str,
    attempt_number: int,
    machine_name: str,
    default_timestamp: datetime | None = None,
) -> dict[str, Any] | None:
    """Parse bounded log-tail text via ordered parsers: ``(1) qpipeline``, ``(2) tqdm``."""
    if not text:
        return None
    fallback = default_timestamp or datetime.now(timezone.utc)
    lines: list[tuple[datetime | None, str]] = []
    last_ts: datetime | None = None
    for cleaned in _unwrap_lines(text):
        if any(int(match.group(1)) != 0 for match in _RANK_RE.finditer(cleaned)):
            continue
        ts, body = _extract_ts_and_body(cleaned, fallback, last_ts)
        if ts is not None:
            last_ts = ts
        if body:
            lines.append((ts, body))
    parsed = _parse_qpipeline(lines, fallback) if lines else None
    if parsed is None and lines:
        parsed = _parse_tqdm(lines, fallback)
    if parsed is None:
        return None
    stamp = parsed["timestamp"]
    ts_utc = stamp.astimezone(timezone.utc) if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)
    ts_iso = ts_utc.isoformat()
    return {
        "status": "available",
        "observation_state": "available",
        "reason": None,
        "source": "log",
        "parser": parsed["parser"],
        "eta_seconds": parsed["eta_seconds"],
        "protocol_version": 3,
        "task_id": task_id,
        "attempt_id": attempt_id,
        "attempt_number": attempt_number,
        "machine_name": machine_name,
        "reported_at": ts_iso,
        "advanced_at": ts_iso,
        "progress": {
            "schema_version": 3,
            "activity": {k: parsed[k] for k in ("stage", "current", "total", "unit", "message")},
            "metrics": parsed["metrics"],
            "completeness": {"complete": True, "omitted_metrics": 0, "reasons": []},
            "overall": parsed.get("overall"),
        },
    }


def _pull_one(req: LogPullRequest, *, max_bytes: int, deadline: float) -> tuple[float, dict[str, Any] | None]:
    tail = read_confined_log_tail(req.logs_root, req.relative_path, max_bytes=max_bytes, deadline=deadline)
    if tail is None:
        return time.monotonic(), None
    obs = parse_progress_from_log_text(
        tail[0],
        task_id=req.task_id,
        attempt_id=req.attempt_id,
        attempt_number=req.attempt_number,
        machine_name=req.machine_name,
        default_timestamp=tail[1],
    )
    return time.monotonic(), obs


_LOGGER = logging.getLogger(__name__)
_LATE_GUARD_ERROR_HOOK: Callable[[BaseException], None] | None = None


def set_late_guard_error_hook(hook: Callable[[BaseException], None] | None) -> None:
    """Register or clear a module-level sink for late storage guard errors from timed-out pulls."""
    global _LATE_GUARD_ERROR_HOOK
    _LATE_GUARD_ERROR_HOOK = hook


def _report_late_guard_error(
    exc: BaseException,
    callback: Callable[[BaseException], None] | None,
) -> None:
    _LOGGER.error("Late storage guard violation in timed-out log pull worker: %s", type(exc).__name__)
    for sink in (callback, _LATE_GUARD_ERROR_HOOK):
        if sink is not None:
            with suppress(Exception):
                sink(exc)


def _attach_late_guard_callback(
    fut: Future[tuple[float, dict[str, Any] | None]],
    callback: Callable[[BaseException], None] | None,
) -> None:
    def _on_done(done_fut: Future[tuple[float, dict[str, Any] | None]]) -> None:
        if done_fut.cancelled():
            return
        exc = done_fut.exception()
        if exc is not None and isinstance(exc, _GUARD_ERRORS):
            _report_late_guard_error(exc, callback)

    fut.add_done_callback(_on_done)


def pull_progress_from_attempt_log(
    shared_root: Path | ProjectLayout,
    task_id: str,
    attempt_id: str,
    *,
    attempt_number: int,
    machine_name: str,
    relative_path: Path | None = None,
    max_bytes: int = DEFAULT_TAIL_MAX_BYTES,
    timeout_seconds: float = DEFAULT_PULL_TIMEOUT_SECONDS,
    on_late_guard_error: Callable[[BaseException], None] | None = None,
) -> dict[str, Any] | None:
    """Safely read at most ``<= 64 KiB`` from the tail of an attempt's shared log within deadline."""
    if max_bytes <= 0 or timeout_seconds <= 0:
        return None
    layout = shared_root if isinstance(shared_root, ProjectLayout) else ProjectLayout(shared_root)
    rel = Path(task_id) / f"{attempt_id}.log" if relative_path is None else relative_path
    req = LogPullRequest(task_id, attempt_id, attempt_number, machine_name, layout.logs_dir, rel)
    return pull_progress_batch(
        (req,),
        max_bytes=max_bytes,
        per_task_timeout_seconds=timeout_seconds,
        batch_timeout_seconds=timeout_seconds,
        max_workers=1,
        on_late_guard_error=on_late_guard_error,
    )[attempt_id]


_PoolItem = tuple[contextvars.Context, LogPullRequest, int, float, Future[tuple[float, dict[str, Any] | None]]]
_POOL_LOCK = threading.Lock()
_POOL_QUEUE: queue.Queue[_PoolItem] = queue.Queue()
_POOL_SLOTS = threading.BoundedSemaphore(MAX_CONCURRENT_LOG_PULLS)
_POOL_THREADS: list[threading.Thread] = []


def _pull_worker_loop() -> None:
    while True:
        ctx, req, max_bytes, deadline, fut = _POOL_QUEUE.get()
        try:
            if not fut.set_running_or_notify_cancel():
                continue
            if time.monotonic() >= deadline:
                with suppress(InvalidStateError):
                    fut.set_result((time.monotonic(), None))
                continue
            res = ctx.run(_pull_one, req, max_bytes=max_bytes, deadline=deadline)
            with suppress(InvalidStateError):
                fut.set_result(res)
        except BaseException as exc:
            with suppress(InvalidStateError):
                fut.set_exception(exc)
        finally:
            _POOL_SLOTS.release()


def _ensure_pull_pool() -> None:
    if _POOL_THREADS:
        return
    with _POOL_LOCK:
        if not _POOL_THREADS:
            for idx in range(MAX_CONCURRENT_LOG_PULLS):
                worker = threading.Thread(target=_pull_worker_loop, name=f"qexp-pull-{idx}", daemon=True)
                worker.start()
                _POOL_THREADS.append(worker)


def _complete_future(
    fut: Future[tuple[float, dict[str, Any] | None]],
    att_id: str,
    deadline: float,
    results: dict[str, dict[str, Any] | None],
) -> None:
    if (exc := fut.exception()) is not None:
        if isinstance(exc, _GUARD_ERRORS):
            raise exc
        return
    finished_at, obs = fut.result()
    if finished_at <= deadline:
        results[att_id] = obs


def _abandon_future(
    fut: Future[tuple[float, dict[str, Any] | None]],
    callback: Callable[[BaseException], None] | None,
) -> None:
    _attach_late_guard_callback(fut, callback)
    fut.cancel()


def pull_progress_batch(
    requests: Sequence[LogPullRequest],
    *,
    max_bytes: int = DEFAULT_TAIL_MAX_BYTES,
    per_task_timeout_seconds: float = DEFAULT_PULL_TIMEOUT_SECONDS,
    batch_timeout_seconds: float = DEFAULT_PULL_BATCH_TIMEOUT_SECONDS,
    max_workers: int = MAX_CONCURRENT_LOG_PULLS,
    on_late_guard_error: Callable[[BaseException], None] | None = None,
) -> dict[str, dict[str, Any] | None]:
    """Pull bounded log tails via a shared daemon pool with nearest-deadline waits and guard propagation."""
    results: dict[str, dict[str, Any] | None] = {req.attempt_id: None for req in requests}
    if not requests or max_bytes <= 0 or per_task_timeout_seconds <= 0 or batch_timeout_seconds <= 0:
        return results
    _ensure_pull_pool()
    eff_bytes = min(max_bytes, DEFAULT_TAIL_MAX_BYTES)
    eff_task_s = min(per_task_timeout_seconds, DEFAULT_PULL_TIMEOUT_SECONDS)
    batch_deadline = time.monotonic() + min(batch_timeout_seconds, DEFAULT_PULL_BATCH_TIMEOUT_SECONDS)
    limit = max(1, min(max_workers, MAX_CONCURRENT_LOG_PULLS, len(requests)))
    queued = list(requests)
    pending: dict[Future[tuple[float, dict[str, Any] | None]], tuple[str, float]] = {}
    try:
        while queued or pending:
            now = time.monotonic()
            if now >= batch_deadline:
                break
            while queued and len(pending) < limit and _POOL_SLOTS.acquire(blocking=False):
                req = queued.pop(0)
                deadline = min(batch_deadline, time.monotonic() + eff_task_s)
                fut: Future[tuple[float, dict[str, Any] | None]] = Future()
                pending[fut] = (req.attempt_id, deadline)
                _POOL_QUEUE.put((contextvars.copy_context(), req, eff_bytes, deadline, fut))
            if not pending:
                break
            next_dl = min(batch_deadline, *(dl for _, dl in pending.values()))
            done, _ = wait(pending, timeout=max(0.0, next_dl - time.monotonic()), return_when=FIRST_COMPLETED)
            for fut in done:
                att_id, task_dl = pending.pop(fut)
                _complete_future(fut, att_id, task_dl, results)
            now = time.monotonic()
            for fut, (att_id, task_dl) in list(pending.items()):
                if task_dl <= now:
                    pending.pop(fut)
                    if fut.done():
                        _complete_future(fut, att_id, task_dl, results)
                    else:
                        _abandon_future(fut, on_late_guard_error)
    finally:
        for fut in pending:
            _abandon_future(fut, on_late_guard_error)
    return results


__all__ = (
    "DEFAULT_PULL_BATCH_TIMEOUT_SECONDS",
    "DEFAULT_PULL_TIMEOUT_SECONDS",
    "DEFAULT_TAIL_MAX_BYTES",
    "MAX_CONCURRENT_LOG_PULLS",
    "MAX_METRICS",
    "LogPullRequest",
    "parse_progress_from_log_text",
    "pull_progress_batch",
    "pull_progress_from_attempt_log",
    "read_confined_log_tail",
    "set_late_guard_error_hook",
)
