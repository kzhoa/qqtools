"""Pure human presentation helpers for wire v3 progress observations."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Final

from ..formatting import format_duration

_UNAVAILABLE_EXPLANATIONS: Final[dict[str, str]] = {
    "not_started": "pending (not started)",
    "no_snapshot": "unavailable (no report yet)",
    "cleanup": "unavailable (cleanup in progress)",
    "read_failed": "unavailable (read failed)",
    "invalid_snapshot": "unavailable (invalid snapshot)",
    "identity_mismatch": "unavailable (identity mismatch)",
    "unknown": "unavailable (unknown)",
}


def _parse_timestamp(stamp: object) -> datetime | None:
    if not isinstance(stamp, str):
        return None
    try:
        parsed = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            return None
        return parsed
    except (TypeError, ValueError, OverflowError):
        return None


CLOCK_DIFFERENCE_LABEL: Final[str] = "unknown (clock difference)"


def _relative_age(stamp: datetime, now: datetime) -> str:
    try:
        seconds = (now - stamp).total_seconds()
    except (TypeError, ValueError, OverflowError):
        return "unknown"
    if seconds < 0:
        return CLOCK_DIFFERENCE_LABEL
    if seconds < 60:
        return f"{int(seconds)}s ago"
    if seconds < 3600:
        return f"{int(seconds // 60)}m ago"
    return f"{int(seconds // 3600)}h ago"


def format_progress_age(stamp: object, *, now: datetime | None = None, empty: str = "unknown") -> str:
    """Format elapsed age for a progress timestamp without clamping clock skew to ``0s``."""
    parsed = _parse_timestamp(stamp)
    if parsed is None:
        return empty
    captured_now = datetime.now(timezone.utc) if now is None else now
    if captured_now.utcoffset() is None:
        raise ValueError("now must be timezone-aware")
    try:
        seconds = (captured_now - parsed).total_seconds()
    except (TypeError, ValueError, OverflowError):
        return empty
    if seconds < 0:
        return CLOCK_DIFFERENCE_LABEL
    return format_duration(int(seconds))


def _timestamp_with_age(stamp: object, now: datetime) -> str:
    parsed = _parse_timestamp(stamp)
    if parsed is None:
        return "unknown"
    try:
        absolute = parsed.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    except (TypeError, ValueError, OverflowError):
        return "unknown"
    return f"{absolute} ({_relative_age(parsed, now)})"


def format_scoped_counter(counter: Mapping[str, object], *, label: bool = False) -> str:
    """Format a wire v3 counter with comma counts and a ``<100%`` rounding guard."""
    current = counter.get("current")
    total = counter.get("total")
    cur_val = current if type(current) is int else None
    tot_val = total if type(total) is int else None
    if cur_val is None and tot_val is None:
        parts: list[str] = []
        stage = counter.get("stage")
        if isinstance(stage, str) and stage:
            parts.append(stage)
        message = counter.get("message")
        if isinstance(message, str) and message:
            parts.append(message)
        if parts:
            text = ": ".join(parts)
            if label:
                scope = counter.get("label")
                if isinstance(scope, str) and scope:
                    text = f"{scope}: {text}"
            return text
    cur_text = "?" if cur_val is None else f"{cur_val:,}"
    count = cur_text if tot_val is None else f"{cur_text}/{tot_val:,}"
    unit = counter.get("unit")
    if isinstance(unit, str) and unit:
        count += f" {unit}"
    if cur_val is not None and tot_val is not None and tot_val > 0:
        pct = (100 * cur_val + tot_val // 2) // tot_val
        pct_text = "100%" if cur_val == tot_val else "<100%" if pct >= 100 else f"{pct}%"
        count = f"{pct_text} \u00b7 {count}"
    if label:
        scope = counter.get("label")
        if isinstance(scope, str) and scope:
            count = f"{scope}: {count}"
    return count


def format_progress_eta(seconds: float | None) -> str | None:
    """Format a non-negative finite ETA in compact human units."""
    if not isinstance(seconds, (int, float)) or isinstance(seconds, bool):
        return None
    if not math.isfinite(seconds) or seconds < 0:
        return None
    return format_duration(int(round(seconds)))


def _extract_eta_sample(
    observation: Mapping[str, object] | None,
) -> tuple[str | None, str | None, int, int, datetime] | None:
    if not isinstance(observation, Mapping) or observation.get("status") != "available":
        return None
    payload = observation.get("progress")
    if not isinstance(payload, Mapping):
        return None
    activity = payload.get("activity")
    if not isinstance(activity, Mapping):
        return None
    current, total = activity.get("current"), activity.get("total")
    if type(current) is not int or type(total) is not int or total <= 0:
        return None
    sample_ts = _parse_timestamp(observation.get("advanced_at")) or _parse_timestamp(observation.get("reported_at"))
    if sample_ts is None:
        return None
    stage = activity.get("stage")
    unit = activity.get("unit")
    return (
        stage if isinstance(stage, str) else None,
        unit if isinstance(unit, str) else None,
        current,
        total,
        sample_ts,
    )


def compute_progress_eta_seconds(
    observation: Mapping[str, object] | None,
    *,
    baseline_ts: datetime,
    baseline_current: int,
) -> float | None:
    """Estimate remaining seconds strictly from the first observed v3 progress sample."""
    sample = _extract_eta_sample(observation)
    if sample is None:
        return None
    _, _, current, total, sample_ts = sample
    if current >= total:
        return 0.0 if sample_ts >= baseline_ts else None
    delta_work = current - baseline_current
    delta_seconds = (sample_ts - baseline_ts).total_seconds()
    if delta_work <= 0 or delta_seconds <= 0:
        return None
    return (total - current) / (delta_work / delta_seconds)


class ProgressEtaTracker:
    """Observer-side ETA tracker anchored on the first seen sample of a stage and source."""

    def __init__(self) -> None:
        self._key: tuple[str | None, str | None, str | None, int, str | None] | None = None
        self._baseline_ts: datetime | None = None
        self._baseline_current: int | None = None
        self._last_current: int | None = None

    def update(
        self,
        observation: Mapping[str, object] | None,
        *,
        attempt_id: str | None = None,
        source: str | None = None,
    ) -> float | None:
        sample = _extract_eta_sample(observation)
        if sample is None:
            return None
        stage, unit, current, total, sample_ts = sample
        raw_source = (
            source if source is not None else (observation.get("source") if isinstance(observation, Mapping) else None)
        )
        obs_source = raw_source if isinstance(raw_source, str) else None
        key = (attempt_id, obs_source, stage, total, unit)
        if (
            self._key != key
            or self._baseline_ts is None
            or self._baseline_current is None
            or self._last_current is None
            or current < self._last_current
        ):
            self._key = key
            self._baseline_ts = sample_ts
            self._baseline_current = current
            self._last_current = current
            return 0.0 if current >= total else None
        self._last_current = current
        return compute_progress_eta_seconds(
            observation,
            baseline_ts=self._baseline_ts,
            baseline_current=self._baseline_current,
        )


def _unavailable_details(observation: Mapping[str, object]) -> tuple[tuple[str, object], ...]:
    state = observation.get("observation_state", "unavailable")
    reason = observation.get("reason")
    explanation = _UNAVAILABLE_EXPLANATIONS.get(reason) if isinstance(reason, str) else None
    return (
        ("Progress status", state),
        ("Progress", explanation or "unavailable"),
    )


def _completeness_reason_text(completeness: Mapping[str, object]) -> str:
    reasons = completeness.get("reasons")
    if isinstance(reasons, Sequence) and not isinstance(reasons, (str, bytes)):
        return ", ".join(item for item in reasons if isinstance(item, str))
    return ""


def _metric_summary(observation: Mapping[str, object]) -> str:
    payload = observation.get("progress")
    metrics = payload.get("metrics") if isinstance(payload, Mapping) else None
    if not isinstance(metrics, Mapping):
        return "unavailable"
    names = sorted(name for name in metrics if isinstance(name, str))
    summary = [
        f"{name}={metrics[name]:.4g}" if type(metrics[name]) is float else f"{name}={metrics[name]}"
        for name in names[:3]
    ]
    if not summary:
        summary.append("none reported")
    if (remaining := len(names) - 3) > 0:
        summary.append(f"+{remaining} more")
    completeness = payload.get("completeness") if isinstance(payload, Mapping) else None
    if isinstance(completeness, Mapping) and completeness.get("complete") is False:
        reason_text = _completeness_reason_text(completeness) or "unknown reason"
        omitted = completeness.get("omitted_metrics")
        omission_text = f", {omitted} omitted" if type(omitted) is int else ""
        summary.append(f"incomplete: {reason_text}{omission_text}")
    return ", ".join(summary)


def _metric_details(observation: Mapping[str, object]) -> tuple[tuple[str, object], ...]:
    payload = observation.get("progress")
    metrics = payload.get("metrics") if isinstance(payload, Mapping) else None
    if not isinstance(metrics, Mapping):
        return (("Metrics", "unavailable"),)
    fields: list[tuple[str, object]] = (
        [(f"Metric {name}", metrics[name]) for name in sorted(metrics) if isinstance(name, str)]
        if metrics
        else [("Metrics", "none reported")]
    )
    completeness = payload.get("completeness") if isinstance(payload, Mapping) else None
    if isinstance(completeness, Mapping):
        is_complete = completeness.get("complete")
        status = "complete" if is_complete is True else "incomplete" if is_complete is False else "unknown"
        omitted = completeness.get("omitted_metrics")
        fields.extend(
            (
                ("Metric completeness", status),
                ("Omitted metrics", omitted if type(omitted) is int else "unknown"),
                ("Completeness reasons", _completeness_reason_text(completeness) or "none"),
            )
        )
    else:
        fields.append(("Metric completeness", "unavailable"))
    return tuple(fields)


def _available_details(
    observation: Mapping[str, object],
    now: datetime,
    *,
    eta_seconds: float | None = None,
) -> tuple[tuple[str, object], ...]:
    payload = observation.get("progress")
    activity = payload.get("activity") if isinstance(payload, Mapping) else None
    if not isinstance(payload, Mapping) or not isinstance(activity, Mapping):
        return _unavailable_details(observation)
    fields: list[tuple[str, object]] = [("Progress status", "available"), ("Stage", activity.get("stage"))]
    if any(activity.get(key) is not None for key in ("current", "total")):
        fields.append(("Progress", format_scoped_counter(activity)))
    if (eta_text := format_progress_eta(eta_seconds)) is not None:
        fields.append(("ETA", eta_text))
    overall = payload.get("overall")
    fields.extend(
        (
            ("Message", activity.get("message")),
            ("Overall", format_scoped_counter(overall, label=True) if isinstance(overall, Mapping) else "not provided"),
            ("Progress reported", _timestamp_with_age(observation.get("reported_at"), now)),
            ("Progress advanced", _timestamp_with_age(observation.get("advanced_at"), now)),
        )
    )
    return tuple(fields)


def format_progress_details(
    observation: Mapping[str, object] | None,
    *,
    include_metrics: bool = False,
    now: datetime | None = None,
    eta_seconds: float | None = None,
) -> tuple[tuple[str, object], ...]:
    """Format one wire v3 progress observation without mutating qexp state."""
    if now is None:
        captured_now = datetime.now(timezone.utc)
    else:
        if now.utcoffset() is None:
            raise ValueError("now must be timezone-aware")
        captured_now = now
    if observation is None:
        fields: tuple[tuple[str, object], ...] = (("Progress status", "unavailable"), ("Progress", "unavailable"))
    elif observation.get("status") != "available":
        fields = _unavailable_details(observation)
    else:
        fields = _available_details(observation, captured_now, eta_seconds=eta_seconds)
    if include_metrics:
        fields += _metric_details(observation) if observation is not None else (("Metrics", "unavailable"),)
    return fields


def format_progress_compact(
    observation: Mapping[str, object] | None,
    *,
    now: datetime | None = None,
    eta_seconds: float | None = None,
) -> tuple[tuple[str, object], ...]:
    """Format a compact wire v3 progress summary including metric preview."""
    fields = format_progress_details(observation, now=now, eta_seconds=eta_seconds)
    if observation is None or observation.get("status") != "available":
        return fields + (("Metrics", "unavailable"),)
    return fields + (("Metrics", _metric_summary(observation)),)


__all__ = (
    "CLOCK_DIFFERENCE_LABEL",
    "ProgressEtaTracker",
    "compute_progress_eta_seconds",
    "format_progress_age",
    "format_progress_compact",
    "format_progress_details",
    "format_progress_eta",
    "format_scoped_counter",
)
