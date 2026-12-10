"""Pure human presentation for qexp progress observations."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING, Mapping, Sequence

if TYPE_CHECKING:
    from .runtime.progress_types import ProgressObservation

_UNAVAILABLE_EXPLANATIONS = {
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
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None
    try:
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            return None
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None
    return parsed


def _relative_age(stamp: datetime, now: datetime) -> str:
    try:
        seconds = (now - stamp).total_seconds()
    except (TypeError, ValueError, OverflowError):
        return "unknown"
    if seconds < 0:
        return "unknown (clock difference)"
    if seconds < 60:
        return f"{int(seconds)}s ago"
    if seconds < 3600:
        return f"{int(seconds // 60)}m ago"
    return f"{int(seconds // 3600)}h ago"


def _timestamp_with_age(stamp: object, now: datetime) -> str:
    parsed = _parse_timestamp(stamp)
    if parsed is None:
        return "unknown"
    try:
        absolute = parsed.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    except (AttributeError, TypeError, ValueError, OverflowError):
        return "unknown"
    return f"{absolute} ({_relative_age(parsed, now)})"


def select_progress_observation(
    progress: Mapping[str, object] | None,
    progress_extended: Mapping[str, object] | None,
    selected_progress_version: int | None,
) -> Mapping[str, object] | None:
    """Resolve the selected whole observation, retaining a v1 absence reason when nothing is valid."""
    if selected_progress_version == 1:
        return progress
    if selected_progress_version == 2:
        return progress_extended
    for candidate in (progress, progress_extended):
        if isinstance(candidate, Mapping) and candidate.get("status") != "available":
            return candidate
    return None


def _unavailable_details(observation: Mapping[str, object]) -> tuple[tuple[str, object], ...]:
    state = observation.get("observation_state", "unavailable")
    reason = observation.get("reason")
    explanation = _UNAVAILABLE_EXPLANATIONS.get(reason) if isinstance(reason, str) else None
    return (
        ("Progress status", state),
        ("Progress", explanation or "unavailable"),
    )


def _format_scoped_counter(counter: Mapping[str, object], *, label: bool = False) -> str:
    """Format a v3 counter with an explicit scope and percentage-first display."""
    current = counter.get("current")
    total = counter.get("total")
    current_value = current if type(current) is int else None
    total_value = total if type(total) is int else None
    current_text = "?" if current_value is None else f"{current_value:,}"
    count = current_text
    if total_value is not None:
        count = f"{current_text}/{total_value:,}"
    unit = counter.get("unit")
    if isinstance(unit, str) and unit:
        count += f" {unit}"
    if current_value is not None and total_value is not None and total_value > 0:
        percentage = (100 * current_value + total_value // 2) // total_value
        percentage_text = "100%" if current_value == total_value else "<100%" if percentage >= 100 else f"{percentage}%"
        count = f"{percentage_text} · {count}"
    if label:
        scope = counter.get("label")
        if isinstance(scope, str) and scope:
            count = f"{scope}: {count}"
    return count


def _available_details(
    observation: Mapping[str, object],
    now: datetime,
    *,
    progress_version: int | None,
    eta_seconds: float | None = None,
) -> tuple[tuple[str, object], ...]:
    payload = observation.get("progress")
    if not isinstance(payload, Mapping):
        return _unavailable_details(observation)
    is_scoped = progress_version == 3 or isinstance(payload.get("activity"), Mapping)
    activity = payload.get("activity") if is_scoped else payload
    if not isinstance(activity, Mapping):
        return _unavailable_details(observation)
    if is_scoped:
        count = _format_scoped_counter(activity)
    else:
        current, total = activity.get("current"), activity.get("total")
        current_value = current if type(current) is int else None
        total_value = total if type(total) is int else None
        count = "unknown" if current_value is None else str(current_value)
        if total_value is not None:
            count += f"/{total_value}"
        unit = activity.get("unit")
        if isinstance(unit, str) and unit:
            count += f" {unit}"
        if current_value is not None and total_value is not None and total_value > 0:
            count += f" ({100 * current_value / total_value:.1f}%)"
    fields: list[tuple[str, object]] = [("Progress status", "available"), ("Stage", activity["stage"])]
    has_activity_counter = any(activity.get(key) is not None for key in ("current", "total"))
    if not is_scoped or has_activity_counter:
        fields.append(("Progress", count))
    eta_text = format_progress_eta(eta_seconds)
    if eta_text is not None:
        fields.append(("ETA", eta_text))
    fields.append(("Message", activity.get("message")))
    if is_scoped:
        overall = payload.get("overall")
        fields.append(
            ("Overall", _format_scoped_counter(overall, label=True) if isinstance(overall, Mapping) else "not provided")
        )
    fields.extend(
        (
            ("Progress reported", _timestamp_with_age(observation["reported_at"], now)),
            ("Progress advanced", _timestamp_with_age(observation["advanced_at"], now)),
        )
    )
    return tuple(fields)


def _format_metric_value(value: object) -> object:
    if type(value) is float:
        return f"{value:.4g}"
    return value


def format_progress_eta(seconds: float | None) -> str | None:
    """Format a nonnegative finite ETA in compact human units."""
    if not isinstance(seconds, (int, float)) or isinstance(seconds, bool):
        return None
    if not (seconds >= 0) or seconds == float("inf"):
        return None
    total = int(round(seconds))
    if total < 60:
        return f"{total}s"
    if total < 3600:
        minutes, secs = divmod(total, 60)
        return f"{minutes}m {secs:02d}s"
    if total < 86400:
        hours, rem = divmod(total, 3600)
        return f"{hours}h {rem // 60:02d}m"
    days, rem = divmod(total, 86400)
    return f"{days}d {rem // 3600:02d}h"


def _extract_eta_sample(
    observation: Mapping[str, object] | None, *, progress_version: int | None = None
) -> tuple[str | None, int, int, datetime] | None:
    if not isinstance(observation, Mapping) or observation.get("status") != "available":
        return None
    payload = observation.get("progress")
    if not isinstance(payload, Mapping):
        return None
    is_scoped = progress_version == 3 or isinstance(payload.get("activity"), Mapping)
    activity = payload.get("activity") if is_scoped else payload
    if not isinstance(activity, Mapping):
        return None
    current = activity.get("current")
    total = activity.get("total")
    if type(current) is not int or type(total) is not int or total <= 0:
        return None
    sample_ts = _parse_timestamp(observation.get("advanced_at")) or _parse_timestamp(observation.get("reported_at"))
    if sample_ts is None:
        return None
    stage = activity.get("stage")
    return (stage if isinstance(stage, str) else None, current, total, sample_ts)


def compute_progress_eta_seconds(
    observation: Mapping[str, object] | None,
    *,
    baseline_ts: datetime,
    baseline_current: int,
    progress_version: int | None = None,
) -> float | None:
    """Estimate remaining seconds strictly from the first observed progress sample."""
    sample = _extract_eta_sample(observation, progress_version=progress_version)
    if sample is None:
        return None
    _, current, total, sample_ts = sample
    if current >= total:
        return 0.0 if sample_ts >= baseline_ts else None
    delta_work = current - baseline_current
    delta_seconds = (sample_ts - baseline_ts).total_seconds()
    if delta_work <= 0 or delta_seconds <= 0:
        return None
    rate = delta_work / delta_seconds
    return (total - current) / rate


class ProgressEtaTracker:
    """Observer-side ETA tracker anchored on the first seen sample of a stage."""

    def __init__(self) -> None:
        self._key: tuple[str | None, str | None, int] | None = None
        self._baseline_ts: datetime | None = None
        self._baseline_current: int | None = None

    def update(
        self,
        observation: Mapping[str, object] | None,
        *,
        progress_version: int | None = None,
        attempt_id: str | None = None,
    ) -> float | None:
        sample = _extract_eta_sample(observation, progress_version=progress_version)
        if sample is None:
            return None
        stage, current, total, sample_ts = sample
        key = (attempt_id, stage, total)
        if (
            self._key != key
            or self._baseline_ts is None
            or self._baseline_current is None
            or current < self._baseline_current
        ):
            self._key = key
            self._baseline_ts = sample_ts
            self._baseline_current = current
            return 0.0 if current >= total else None
        return compute_progress_eta_seconds(
            observation,
            baseline_ts=self._baseline_ts,
            baseline_current=self._baseline_current,
            progress_version=progress_version,
        )


def _metric_summary(observation: Mapping[str, object], progress_version: int | None) -> str:
    if progress_version not in {2, 3}:
        return "unavailable (v1 progress selected)" if progress_version == 1 else "unavailable"
    payload = observation.get("progress")
    if not isinstance(payload, Mapping):
        return "unavailable"
    metrics = payload.get("metrics")
    if not isinstance(metrics, Mapping):
        return "unavailable"

    names = sorted(name for name in metrics if isinstance(name, str))
    summary = [f"{name}={_format_metric_value(metrics[name])}" for name in names[:3]]
    if not summary:
        summary.append("none reported")
    remaining = len(names) - 3
    if remaining > 0:
        summary.append(f"+{remaining} more")

    completeness = payload.get("completeness")
    if isinstance(completeness, Mapping) and completeness.get("complete") is False:
        reasons = completeness.get("reasons")
        reason_text = (
            ", ".join(item for item in reasons if isinstance(item, str))
            if isinstance(reasons, Sequence) and not isinstance(reasons, (str, bytes))
            else ""
        )
        omitted = completeness.get("omitted_metrics")
        omission_text = f", {omitted} omitted" if type(omitted) is int else ""
        summary.append(f"incomplete: {reason_text or 'unknown reason'}{omission_text}")
    return ", ".join(summary)


def _metric_details(observation: Mapping[str, object], progress_version: int | None) -> tuple[tuple[str, object], ...]:
    if progress_version not in {2, 3}:
        detail = "unavailable (v1 progress selected)" if progress_version == 1 else "unavailable"
        return (("Metrics", detail),)
    payload = observation.get("progress")
    if not isinstance(payload, Mapping):
        return (("Metrics", "unavailable"),)
    metrics = payload.get("metrics")
    if not isinstance(metrics, Mapping):
        return (("Metrics", "unavailable"),)

    fields: list[tuple[str, object]] = []
    if metrics:
        fields.extend((f"Metric {name}", metrics[name]) for name in sorted(metrics) if isinstance(name, str))
    else:
        fields.append(("Metrics", "none reported"))
    completeness = payload.get("completeness")
    if isinstance(completeness, Mapping):
        is_complete = completeness.get("complete")
        complete_text = "complete" if is_complete is True else "incomplete" if is_complete is False else "unknown"
        omitted = completeness.get("omitted_metrics")
        reasons = completeness.get("reasons")
        reason_text = (
            ", ".join(item for item in reasons if isinstance(item, str))
            if isinstance(reasons, Sequence) and not isinstance(reasons, (str, bytes))
            else ""
        )
        fields.extend(
            (
                ("Metric completeness", complete_text),
                ("Omitted metrics", omitted if type(omitted) is int else "unknown"),
                ("Completeness reasons", reason_text or "none"),
            )
        )
    else:
        fields.append(("Metric completeness", "unavailable"))
    return tuple(fields)


def format_progress_details(
    observation: Mapping[str, object] | ProgressObservation | None,
    *,
    progress_version: int | None = None,
    include_metrics: bool = False,
    now: datetime | None = None,
    eta_seconds: float | None = None,
) -> tuple[tuple[str, object], ...]:
    """Format one progress observation without querying or mutating qexp state."""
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
        fields = _available_details(
            observation,
            captured_now,
            progress_version=progress_version,
            eta_seconds=eta_seconds,
        )
    if include_metrics:
        fields += (
            _metric_details(observation, progress_version) if observation is not None else (("Metrics", "unavailable"),)
        )
    return fields


def format_progress_compact(
    observation: Mapping[str, object] | ProgressObservation | None,
    *,
    progress_version: int | None = None,
    now: datetime | None = None,
    eta_seconds: float | None = None,
) -> tuple[tuple[str, object], ...]:
    """Format the finite compact progress summary without probing a terminal."""
    fields = format_progress_details(
        observation,
        progress_version=progress_version,
        now=now,
        eta_seconds=eta_seconds,
    )
    if observation is None or observation.get("status") != "available":
        return fields + (("Metrics", "unavailable"),)
    return fields + (("Metrics", _metric_summary(observation, progress_version)),)
