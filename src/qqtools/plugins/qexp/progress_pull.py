"""Bounded, symlink-safe on-demand log-tail progress parser (Option D Pull fallback)."""

from __future__ import annotations

import math
import os
import re
import stat
import time
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from datetime import time as dt_time
from pathlib import Path
from typing import Any

from qqtools.qexp._progress_protocol_v2 import MAX_METRICS

from .runtime.paths import shared_paths
from .runtime.records import AttemptRecord, TaskRecord

DEFAULT_TAIL_MAX_BYTES = 65536
DEFAULT_PULL_TIMEOUT_SECONDS = 0.30
DEFAULT_PULL_BATCH_TIMEOUT_SECONDS = 1.0
MAX_CONCURRENT_LOG_PULLS = 8

_ANSI_ESCAPE_RE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])")
_RANK_MARKER_RE = re.compile(r"(?:^|[\[\s(|])rank\s*[:=]?\s*(\d+)\b", re.IGNORECASE)
_TIMESTAMP_PREFIX_RE = re.compile(
    r"^\s*\[?(?P<ts>\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d{1,6})?(?:Z|[+-]\d{2}:?\d{2})?)\]?\s*"
)
_HMS_TIMESTAMP_PREFIX_RE = re.compile(
    r"^\s*\[(?P<hms>\d{2}:\d{2}:\d{2})\]\s*(?:(?:DEBUG|INFO|WARNING|WARN|ERROR|CRITICAL)\b\s*)?"
)
_RICH_BLANK_LEVEL_RE = re.compile(r"^(?:DEBUG|INFO|WARNING|WARN|ERROR|CRITICAL)\b\s*")
_RICH_CONTINUATION_RE = re.compile(r"^\s{8,}(?!(?:DEBUG|INFO|WARNING|WARN|ERROR|CRITICAL)\b)\S")

# Ordered parser (1): qpipeline PlainProgress rank-0 non-TTY log lines.
_QPIPELINE_STAGE_MAP = {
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
_QPIPELINE_LINE_RE = re.compile(
    r"\[(?P<stage>Train|Training|Val|Valid|Validation|Test|Eval|Evaluation|Predict|Inference)\]\s+"
    r"(?:Epoch\s+(?P<epoch_cur>\d+)(?:/(?P<epoch_tot>\d+))?\s+)?"
    r"Batch\s+(?P<current>\d+)/(?P<total>\d+)(?P<tail>.*)$",
    re.IGNORECASE,
)
_QPIPELINE_METRIC_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?P<key>[A-Za-z_][A-Za-z0-9_.-]{0,63})\s*[:=]\s*"
    r"(?P<val>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)(?![A-Za-z0-9_.-])"
)

# Ordered parser (2): generic tqdm bars (determinate & open).
_TQDM_DETERMINATE_RE = re.compile(
    r"^(?P<prefix>.*?)(?:^|\s)(?P<pct>\d{1,3})%\|[^|\r\n]*\|\s*(?P<current>\d+)/(?P<total>\d+)\s*\[(?P<bracket>[^\]\r\n]+)\]\s*$"
)
_TQDM_OPEN_RE = re.compile(
    r"^(?P<prefix>.*?)(?:^|\s)(?P<current>\d+)(?P<unit>[A-Za-z_][A-Za-z0-9_]{0,15})\s*"
    r"\[(?P<elapsed>(?:\d+:)?\d{1,2}:\d{2}),\s*(?P<rate>[\d.?]+)\s*(?P<rate_unit>[A-Za-z_]+/s|s/[A-Za-z_]+)(?P<rest>[^\]\r\n]*)\]\s*$"
)
_TQDM_TIME_PAIR_RE = re.compile(r"(?P<elapsed>(?:\d+:)?\d{1,2}:\d{2})\s*<\s*(?P<rem>(?:\d+:)?\d{1,2}:\d{2}|\?)")
_TQDM_RATE_UNIT_RE = re.compile(
    r"(?:[\d.?]+\s*(?P<per_s>[A-Za-z_][A-Za-z0-9_]{0,31})/s|[\d.?]+\s*s/(?P<s_per>[A-Za-z_][A-Za-z0-9_]{0,31}))"
)
_TQDM_POSTFIX_METRIC_RE = re.compile(
    r"(?:^|,)\s*(?P<key>[A-Za-z_][A-Za-z0-9_.-]{0,63})\s*=\s*"
    r"(?P<val>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)(?=\s*(?:,|$))"
)


def _strip_ansi(text: str) -> str:
    return _ANSI_ESCAPE_RE.sub("", text)


def _has_nonzero_rank(line: str) -> bool:
    for match in _RANK_MARKER_RE.finditer(line):
        try:
            if int(match.group(1)) != 0:
                return True
        except ValueError:
            continue
    return False


def _extract_timestamp_and_body(
    line: str,
    *,
    fallback_ts: datetime,
    last_ts: datetime | None,
) -> tuple[datetime | None, str]:
    match = _TIMESTAMP_PREFIX_RE.match(line)
    if match is not None:
        raw_ts = match.group("ts").replace(",", ".")
        if raw_ts.endswith("Z"):
            raw_ts = f"{raw_ts[:-1]}+00:00"
        try:
            parsed = datetime.fromisoformat(raw_ts)
        except ValueError:
            return None, line
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        else:
            parsed = parsed.astimezone(timezone.utc)
        return parsed, line[match.end() :]

    hms_match = _HMS_TIMESTAMP_PREFIX_RE.match(line)
    if hms_match is not None:
        try:
            hh, mm, ss = (int(part) for part in hms_match.group("hms").split(":"))
            parsed_time = dt_time(hh, mm, ss)
        except ValueError:
            return None, line
        anchor = last_ts or fallback_ts
        anchor_tz = anchor.tzinfo or timezone.utc
        candidate = datetime.combine(anchor.date(), parsed_time, tzinfo=anchor_tz)
        if last_ts is not None and candidate < last_ts - timedelta(hours=12):
            candidate += timedelta(days=1)
        elif last_ts is None and candidate > fallback_ts + timedelta(hours=12):
            candidate -= timedelta(days=1)
        return candidate.astimezone(timezone.utc), line[hms_match.end() :]

    blank_match = _RICH_BLANK_LEVEL_RE.match(line)
    if blank_match is not None:
        return last_ts, line[blank_match.end() :]

    return None, line


def _parse_hms_seconds(text: str) -> float | None:
    if text == "?":
        return None
    parts = text.split(":")
    try:
        if len(parts) == 2:
            minutes, seconds = int(parts[0]), int(parts[1])
            if minutes < 0 or seconds < 0 or seconds >= 60:
                return None
            return float(minutes * 60 + seconds)
        if len(parts) == 3:
            hours, minutes, seconds = int(parts[0]), int(parts[1]), int(parts[2])
            if hours < 0 or minutes < 0 or minutes >= 60 or seconds < 0 or seconds >= 60:
                return None
            return float(hours * 3600 + minutes * 60 + seconds)
    except ValueError:
        return None
    return None


def _parse_scalar_metrics(text: str, *, pattern: re.Pattern[str]) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for match in pattern.finditer(text):
        if len(metrics) >= MAX_METRICS:
            break
        raw_key = match.group("key")
        key = "lr" if raw_key.lower() == "lr" else raw_key
        try:
            value = float(match.group("val"))
        except ValueError:
            continue
        if not math.isfinite(value):
            continue
        metrics[key] = value
    return metrics


def _build_pulled_observation(
    *,
    task_id: str,
    attempt_id: str,
    attempt_number: int,
    machine_name: str,
    stage: str,
    current: int | None,
    total: int | None,
    unit: str | None,
    message: str | None,
    metrics: dict[str, float],
    timestamp: datetime,
    eta_seconds: float | None,
    parser_name: str,
) -> dict[str, Any]:
    ts_utc = (
        timestamp.astimezone(timezone.utc) if timestamp.tzinfo is not None else timestamp.replace(tzinfo=timezone.utc)
    )
    ts_iso = ts_utc.isoformat()
    return {
        "status": "available",
        "observation_state": "available",
        "reason": None,
        "source": "log",
        "parser": parser_name,
        "eta_seconds": eta_seconds,
        "protocol_version": 3,
        "task_id": task_id,
        "attempt_id": attempt_id,
        "attempt_number": attempt_number,
        "machine_name": machine_name,
        "reported_at": ts_iso,
        "advanced_at": ts_iso,
        "progress": {
            "schema_version": 3,
            "activity": {
                "stage": stage,
                "current": current,
                "total": total,
                "unit": unit,
                "message": message,
            },
            "metrics": metrics,
            "completeness": {
                "complete": True,
                "omitted_metrics": 0,
                "reasons": [],
            },
            "overall": None,
        },
    }


def _compute_qpipeline_eta(
    samples: list[tuple[str, int, int, datetime | None]],
) -> float | None:
    stage, latest_current, total, latest_ts = samples[-1]
    if total <= 0:
        return None
    if latest_current >= total:
        return 0.0
    if latest_ts is None:
        return None
    earliest_current: int | None = None
    earliest_ts: datetime | None = None
    prev_current = latest_current
    for sample_stage, sample_current, sample_total, sample_ts in reversed(samples[:-1]):
        if sample_stage != stage or sample_total != total:
            continue
        if sample_current >= prev_current:
            # Stop at epoch / counter reset boundaries.
            break
        prev_current = sample_current
        if sample_ts is not None:
            earliest_current = sample_current
            earliest_ts = sample_ts
    if earliest_current is None or earliest_ts is None:
        return None
    delta_work = latest_current - earliest_current
    delta_seconds = (latest_ts - earliest_ts).total_seconds()
    if delta_work <= 0 or delta_seconds <= 0:
        return None
    return (total - latest_current) / (delta_work / delta_seconds)


def _parse_qpipeline_lines(
    lines: list[tuple[datetime | None, str]],
    *,
    task_id: str,
    attempt_id: str,
    attempt_number: int,
    machine_name: str,
    fallback_timestamp: datetime,
) -> dict[str, Any] | None:
    samples: list[tuple[str, int, int, datetime | None]] = []
    latest_payload: tuple[str, int, int, str | None, dict[str, float], datetime | None] | None = None
    for ts, body in lines:
        match = _QPIPELINE_LINE_RE.search(body)
        if match is None:
            continue
        current = int(match.group("current"))
        total = int(match.group("total"))
        if total <= 0 or current < 0 or current > total:
            continue
        stage_raw = match.group("stage").lower()
        stage = _QPIPELINE_STAGE_MAP.get(stage_raw, stage_raw)
        epoch_cur = match.group("epoch_cur")
        epoch_tot = match.group("epoch_tot")
        message = (
            f"Epoch {epoch_cur}/{epoch_tot}"
            if epoch_cur is not None and epoch_tot is not None
            else (f"Epoch {epoch_cur}" if epoch_cur is not None else None)
        )
        metrics = _parse_scalar_metrics(match.group("tail"), pattern=_QPIPELINE_METRIC_RE)
        samples.append((stage, current, total, ts))
        latest_payload = (stage, current, total, message, metrics, ts)
    if latest_payload is None:
        return None
    stage, current, total, message, metrics, ts = latest_payload
    eta_seconds = _compute_qpipeline_eta(samples)
    return _build_pulled_observation(
        task_id=task_id,
        attempt_id=attempt_id,
        attempt_number=attempt_number,
        machine_name=machine_name,
        stage=stage,
        current=current,
        total=total,
        unit="batch",
        message=message,
        metrics=metrics,
        timestamp=ts or fallback_timestamp,
        eta_seconds=eta_seconds,
        parser_name="qpipeline",
    )


def _clean_tqdm_stage(prefix: str) -> str:
    cleaned = re.sub(r"^(?:\s*\[[^\]]*\]\s*)+", "", prefix).strip().rstrip(":").strip()
    if not cleaned:
        return "progress"
    mapped = _QPIPELINE_STAGE_MAP.get(cleaned.lower())
    if mapped is not None:
        return mapped
    return cleaned[:64]


def _parse_tqdm_lines(
    lines: list[tuple[datetime | None, str]],
    *,
    task_id: str,
    attempt_id: str,
    attempt_number: int,
    machine_name: str,
    fallback_timestamp: datetime,
) -> dict[str, Any] | None:
    for ts, body in reversed(lines):
        det = _TQDM_DETERMINATE_RE.match(body)
        if det is not None:
            pct = int(det.group("pct"))
            current = int(det.group("current"))
            total = int(det.group("total"))
            if pct > 100 or total <= 0 or current < 0 or current > total:
                continue
            bracket = det.group("bracket")
            time_match = _TQDM_TIME_PAIR_RE.search(bracket)
            if time_match is None:
                continue
            eta_seconds = 0.0 if current == total else _parse_hms_seconds(time_match.group("rem"))
            rate_match = _TQDM_RATE_UNIT_RE.search(bracket)
            unit = (rate_match.group("per_s") or rate_match.group("s_per")) if rate_match is not None else "it"
            metrics = _parse_scalar_metrics(bracket, pattern=_TQDM_POSTFIX_METRIC_RE)
            return _build_pulled_observation(
                task_id=task_id,
                attempt_id=attempt_id,
                attempt_number=attempt_number,
                machine_name=machine_name,
                stage=_clean_tqdm_stage(det.group("prefix")),
                current=current,
                total=total,
                unit=unit[:32],
                message=None,
                metrics=metrics,
                timestamp=ts or fallback_timestamp,
                eta_seconds=eta_seconds,
                parser_name="tqdm",
            )

        open_bar = _TQDM_OPEN_RE.match(body)
        if open_bar is not None:
            current = int(open_bar.group("current"))
            unit = open_bar.group("unit")
            metrics = _parse_scalar_metrics(open_bar.group("rest"), pattern=_TQDM_POSTFIX_METRIC_RE)
            return _build_pulled_observation(
                task_id=task_id,
                attempt_id=attempt_id,
                attempt_number=attempt_number,
                machine_name=machine_name,
                stage=_clean_tqdm_stage(open_bar.group("prefix")),
                current=current,
                total=None,
                unit=unit[:32],
                message=None,
                metrics=metrics,
                timestamp=ts or fallback_timestamp,
                eta_seconds=None,
                parser_name="tqdm",
            )
    return None


def _unwrap_logical_lines(text: str) -> list[str]:
    logical: list[str] = []
    for line in text.replace("\r\n", "\n").split("\n"):
        if "\r" in line:
            for segment in line.split("\r"):
                stripped = _strip_ansi(segment).strip()
                if stripped:
                    logical.append(stripped)
            continue
        stripped_ansi = _strip_ansi(line)
        stripped = stripped_ansi.strip()
        if not stripped:
            continue
        if logical and _RICH_CONTINUATION_RE.match(stripped_ansi):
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
    """Parse bounded log-tail text via ordered parsers: (1) qpipeline, (2) tqdm."""
    if not text:
        return None
    fallback_ts = default_timestamp or datetime.now(timezone.utc)
    parsed_lines: list[tuple[datetime | None, str]] = []
    last_ts: datetime | None = None
    for cleaned in _unwrap_logical_lines(text):
        if _has_nonzero_rank(cleaned):
            continue
        ts, body = _extract_timestamp_and_body(cleaned, fallback_ts=fallback_ts, last_ts=last_ts)
        if ts is not None:
            last_ts = ts
        if body:
            parsed_lines.append((ts, body))
    if not parsed_lines:
        return None
    qpipeline_obs = _parse_qpipeline_lines(
        parsed_lines,
        task_id=task_id,
        attempt_id=attempt_id,
        attempt_number=attempt_number,
        machine_name=machine_name,
        fallback_timestamp=fallback_ts,
    )
    if qpipeline_obs is not None:
        return qpipeline_obs
    return _parse_tqdm_lines(
        parsed_lines,
        task_id=task_id,
        attempt_id=attempt_id,
        attempt_number=attempt_number,
        machine_name=machine_name,
        fallback_timestamp=fallback_ts,
    )


def _resolve_relative_log_path(cfg: Any, task: TaskRecord, attempt: AttemptRecord) -> tuple[Path, Path] | None:
    logs_root = shared_paths(cfg.shared_root)["logs"]
    process = attempt.process if isinstance(attempt.process, Mapping) else {}
    references = process.get("log_references")
    if references is None or references == []:
        candidate = logs_root / task.task_id / f"{attempt.attempt_id}.log"
    elif isinstance(references, (list, tuple)) and references and isinstance(references[0], str):
        ref = references[0]
        if not ref or "\x00" in ref:
            return None
        ref_path = Path(ref)
        candidate = ref_path if ref_path.is_absolute() else (logs_root / ref_path)
    else:
        return None
    try:
        relative = candidate.relative_to(logs_root)
    except ValueError:
        return None
    if not relative.parts or ".." in relative.parts:
        return None
    return logs_root, relative


def read_confined_log_tail(
    logs_root: Path,
    relative: Path,
    *,
    max_bytes: int,
    deadline: float | None = None,
) -> tuple[str, datetime] | None:
    """Read at most ``max_bytes`` from the tail of a regular log file under ``logs_root``."""
    if max_bytes <= 0 or (deadline is not None and time.monotonic() >= deadline):
        return None
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        dir_fd = os.open(logs_root, dir_flags)
    except OSError:
        return None
    file_fd = -1
    try:
        for part in relative.parts[:-1]:
            if deadline is not None and time.monotonic() >= deadline:
                return None
            next_fd = os.open(part, dir_flags, dir_fd=dir_fd)
            os.close(dir_fd)
            dir_fd = next_fd
        if deadline is not None and time.monotonic() >= deadline:
            return None
        file_fd = os.open(relative.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
        st = os.fstat(file_fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size <= 0:
            return None
        start_offset = max(0, st.st_size - max_bytes)
        if start_offset > 0:
            os.lseek(file_fd, start_offset, os.SEEK_SET)
        chunks: list[bytes] = []
        remaining = min(max_bytes, st.st_size - start_offset)
        while remaining > 0:
            if deadline is not None and time.monotonic() >= deadline:
                return None
            chunk = os.read(file_fd, remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        if not chunks:
            return None
        text = b"".join(chunks).decode("utf-8", errors="replace")
        if start_offset > 0:
            parts = re.split(r"[\r\n]+", text, maxsplit=1)
            if len(parts) == 2:
                text = parts[1]
        mtime = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc)
        return text, mtime
    except (OSError, ValueError):
        return None
    finally:
        if file_fd >= 0:
            try:
                os.close(file_fd)
            except OSError:
                pass
        try:
            os.close(dir_fd)
        except OSError:
            pass


def pull_progress_from_attempt_log(
    cfg: Any,
    task: TaskRecord,
    attempt: AttemptRecord,
    *,
    max_bytes: int = DEFAULT_TAIL_MAX_BYTES,
    timeout_seconds: float = DEFAULT_PULL_TIMEOUT_SECONDS,
) -> dict[str, Any] | None:
    """Safely read at most ``max_bytes`` from the tail of ``attempt``'s shared log."""
    if max_bytes <= 0 or timeout_seconds <= 0:
        return None
    resolved = _resolve_relative_log_path(cfg, task, attempt)
    if resolved is None:
        return None
    logs_root, relative = resolved
    deadline = time.monotonic() + timeout_seconds
    tail = read_confined_log_tail(logs_root, relative, max_bytes=max_bytes, deadline=deadline)
    if tail is None:
        return None
    text, mtime = tail
    return parse_progress_from_log_text(
        text,
        task_id=task.task_id,
        attempt_id=attempt.attempt_id,
        attempt_number=attempt.attempt_number,
        machine_name=attempt.machine_name,
        default_timestamp=mtime,
    )


__all__ = [
    "DEFAULT_PULL_BATCH_TIMEOUT_SECONDS",
    "DEFAULT_PULL_TIMEOUT_SECONDS",
    "DEFAULT_TAIL_MAX_BYTES",
    "MAX_CONCURRENT_LOG_PULLS",
    "parse_progress_from_log_text",
    "pull_progress_from_attempt_log",
    "read_confined_log_tail",
]
