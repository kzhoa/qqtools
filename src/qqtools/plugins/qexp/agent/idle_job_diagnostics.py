"""Bounded observations of Idle Job demand and continuous idle proof."""

from __future__ import annotations

import math
import re
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..runtime.upgrade.contracts import PHASES
from ..runtime.upgrade.framework import UPGRADE_STATES
from .idle_guard_digest import GUARD_REASONS

DEMAND_DETAIL_MEMBER = "idle_job_demand_detail"
INTERVAL_DETAIL_MEMBER = "idle_job_interval_detail"
MAX_STATUS_BYTES = 65_536
_MAX_PROJECTS = 3
_MAX_LIVE_AGE_SECONDS = 60
_SAFE_TOKEN = re.compile(r"[A-Za-z0-9._-]{1,128}")
_UTC_TIMESTAMP = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?(?:Z|\+00:00)")
_CODES = frozenset(
    {
        "dispatch_cycle_incomplete",
        "enablement_unready",
        "bindings_unknown",
        "launch_handoff_pending",
        "upgrade_evidence_unknown",
        "upgrade_blocks_idle",
        "recovery_enrollment_pending",
        "maintenance_retry_pending",
        "partition_unknown",
        "recovery_unknown",
        "authority_unready",
        "demand_census_unknown",
        "executor_unready",
        "gpu_policy_unknown",
        "cpu_policy_unknown",
        "observation_failed",
    }
)
_DETAIL_FIELDS = frozenset({"code", "agent_instance_id", "observed_at", "since", "project_count", "projects"})
_PROJECT_FIELDS = frozenset({"project_id", "migration", "phase", "state", "last_progress_at", "detail_command"})
_INTERVAL_FIELDS = frozenset({"idle_elapsed_seconds", "last_reset", "last_stop"})
_RESET_FIELDS = frozenset({"check", "elapsed_seconds", "reset_at"})
_STOP_FIELDS = frozenset({"check", "instance_id", "stopped_at"})


def _safe_token(value: object) -> bool:
    return isinstance(value, str) and value not in {".", ".."} and _SAFE_TOKEN.fullmatch(value) is not None


def _bounded_text(value: object, limit: int) -> bool:
    return isinstance(value, str) and 0 < len(value) <= limit and value.isprintable()


def _utc_timestamp(value: object) -> datetime | None:
    if not isinstance(value, str) or len(value) > 32 or _UTC_TIMESTAMP.fullmatch(value) is None:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _nonnegative_finite(value: object) -> bool:
    if type(value) not in {int, float} or value < 0:
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def validate_interval_detail(value: object) -> dict[str, Any] | None:
    """Copy a bounded observation of the active interval and its most recent reset."""
    if not isinstance(value, dict) or set(value) != _INTERVAL_FIELDS:
        return None
    elapsed = value["idle_elapsed_seconds"]
    if not _nonnegative_finite(elapsed):
        return None
    reset = value["last_reset"]
    if reset is not None:
        if not isinstance(reset, dict) or set(reset) != _RESET_FIELDS:
            return None
        if not _safe_token(reset["check"]) or not _nonnegative_finite(reset["elapsed_seconds"]):
            return None
        if _utc_timestamp(reset["reset_at"]) is None:
            return None
        reset = dict(reset)
    stop = value["last_stop"]
    if stop is not None:
        if not isinstance(stop, dict) or set(stop) != _STOP_FIELDS:
            return None
        if not _safe_token(stop["check"]) or not _safe_token(stop["instance_id"]):
            return None
        if _utc_timestamp(stop["stopped_at"]) is None:
            return None
        stop = dict(stop)
    return {"idle_elapsed_seconds": elapsed, "last_reset": reset, "last_stop": stop}


def demand_check(value: object) -> str | None:
    """Recognize a staged decisive check independently of its sampled details."""
    return value if isinstance(value, str) and value in _CODES else None


def _validate_project(value: object) -> dict[str, Any] | None:
    if not isinstance(value, dict) or set(value) - {"blocker", "machines", "evidence_path"} != _PROJECT_FIELDS:
        return None
    if not _bounded_text(value["project_id"], 256):
        return None
    if any(value[key] is not None and not _safe_token(value[key]) for key in ("migration", "phase", "state")):
        return None
    if value["phase"] is not None and value["phase"] not in PHASES:
        return None
    if value["state"] is not None and value["state"] not in UPGRADE_STATES:
        return None
    if value["last_progress_at"] is not None and _utc_timestamp(value["last_progress_at"]) is None:
        return None
    if value["detail_command"] is not None and not _bounded_text(value["detail_command"], 8192):
        return None
    if "blocker" in value and not _safe_token(value["blocker"]):
        return None
    if "machines" in value and not (
        isinstance(value["machines"], list)
        and len(value["machines"]) <= 3
        and all(_safe_token(m) for m in value["machines"])
    ):
        return None
    if "evidence_path" in value:
        path = value["evidence_path"]
        if not _bounded_text(path, 512) or Path(path).is_absolute() or ".." in Path(path).parts:
            return None
    return dict(value)


def validate_demand_detail(value: object) -> dict[str, Any] | None:
    """Copy valid optional detail independently of the required status member."""
    if not isinstance(value, dict) or set(value) - {"reason"} != _DETAIL_FIELDS:
        return None
    if "reason" in value and (
        value["code"] != "demand_census_unknown"
        or not isinstance(value["reason"], str)
        or value["reason"] not in GUARD_REASONS
    ):
        return None
    if demand_check(value["code"]) is None:
        return None
    if not _safe_token(value["agent_instance_id"]) or _utc_timestamp(value["observed_at"]) is None:
        return None
    if value["since"] is not None and _utc_timestamp(value["since"]) is None:
        return None
    count, projects = value["project_count"], value["projects"]
    if count is not None and (type(count) is not int or count < 0):
        return None
    if not isinstance(projects, list) or len(projects) != min(count or 0, _MAX_PROJECTS):
        return None
    validated = []
    for project in projects:
        copied = _validate_project(project)
        if copied is None:
            return None
        validated.append(copied)
    if len({project["project_id"] for project in validated}) != len(validated):
        return None
    return {**value, "projects": validated}


def build_demand_observation(code: str) -> dict[str, Any]:
    """New observations are local. Old status files may still carry Projects."""
    return {"code": code, "project_count": None, "projects": []}


def _scope(detail: Mapping[str, Any]) -> frozenset[tuple]:
    return frozenset(
        (
            project["project_id"],
            project["migration"],
            project["phase"],
            project["state"],
            project.get("blocker"),
            tuple(project.get("machines", ())),
            project.get("evidence_path"),
        )
        for project in detail["projects"]
    )


def observe_demand_detail(
    detail: Mapping[str, Any],
    *,
    agent_instance_id: str,
    observed_at: float,
    previous: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Stamp an observation and continue a wait only for a complete matching scope."""
    timestamp = datetime.fromtimestamp(observed_at, timezone.utc).isoformat().replace("+00:00", "Z")
    observation = validate_demand_detail(
        {**detail, "agent_instance_id": agent_instance_id, "observed_at": timestamp, "since": None}
    )
    if observation is None or (observation["project_count"] or 0) > _MAX_PROJECTS:
        return observation
    if (
        previous is not None
        and previous["agent_instance_id"] == agent_instance_id
        and previous["code"] == observation["code"]
        and previous["project_count"] == observation["project_count"]
        and previous.get("reason") == observation.get("reason")
        and _scope(previous) == _scope(observation)
    ):
        observation["since"] = previous["since"]
    else:
        observation["since"] = timestamp
    return observation


def display_demand_detail(
    detail: object,
    *,
    agent_instance_id: str | None,
    now: float | None = None,
) -> dict[str, Any] | None:
    """Add display-only freshness and duration for an already verified agent identity."""
    value = validate_demand_detail(detail)
    if value is None:
        return None
    observed = datetime.fromisoformat(value["observed_at"]).timestamp()
    display_time = time.time() if now is None else now
    age = display_time - observed
    live = agent_instance_id == value["agent_instance_id"] and 0 <= age <= _MAX_LIVE_AGE_SECONDS
    elapsed = None
    if live and value["since"] is not None:
        since = datetime.fromisoformat(value["since"]).timestamp()
        if since <= observed:
            elapsed = display_time - since
    return {**value, "live": live, "elapsed_seconds": elapsed}
