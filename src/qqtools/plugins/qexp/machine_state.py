"""Shared advisory machine-observability snapshots."""

from __future__ import annotations

import math
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, ContextManager, Iterable, Mapping

from .config_types import RootConfig
from .layout import machine_state_path
from .runtime import store
from .runtime.locks import exclusive
from .runtime.paths import local_paths
from .runtime.project_format import RANKED_QUEUE_CAPABILITY
from .runtime.ready import READY_WRITER_CAPABILITY
from .runtime.ready.group_members import GROUP_READY_MEMBERS_CAPABILITY
from .runtime.records import utc_now
from .runtime.store import read_json


def _without_section_field(document: dict[str, Any], section: str, field: str) -> dict[str, Any]:
    body = document.get(section)
    if not isinstance(body, dict):
        return document
    return {**document, section: {key: val for key, val in body.items() if key != field}}


def _parse_iso_utc(value: object) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(timezone.utc)


def _should_write_advisory_snapshot(
    path: Path,
    value: dict[str, Any],
    *,
    section: str,
    timestamp_field: str,
    max_refresh_interval_seconds: float | None = None,
    force: bool = False,
) -> bool:
    if force:
        return True
    try:
        persisted = read_json(path)
    except (FileNotFoundError, OSError, ValueError):
        return True
    if persisted == value:
        return False
    if _without_section_field(persisted, section, timestamp_field) != _without_section_field(
        value, section, timestamp_field
    ):
        return True
    if max_refresh_interval_seconds is None:
        return False
    if not math.isfinite(max_refresh_interval_seconds) or max_refresh_interval_seconds <= 0:
        return True
    persisted_body = persisted.get(section)
    current_body = value.get(section)
    if not isinstance(persisted_body, dict) or not isinstance(current_body, dict):
        return True
    persisted_ts = _parse_iso_utc(persisted_body.get(timestamp_field))
    current_ts = _parse_iso_utc(current_body.get(timestamp_field))
    if persisted_ts is None or current_ts is None:
        return True
    elapsed = (current_ts - persisted_ts).total_seconds()
    return elapsed < 0 or elapsed >= max_refresh_interval_seconds


def _replace_advisory_snapshot_if_needed(
    path: Path,
    value: dict[str, Any],
    *,
    section: str,
    timestamp_field: str,
    max_refresh_interval_seconds: float | None = None,
    force: bool = False,
) -> bool:
    if not _should_write_advisory_snapshot(
        path,
        value,
        section=section,
        timestamp_field=timestamp_field,
        max_refresh_interval_seconds=max_refresh_interval_seconds,
        force=force,
    ):
        return False
    store.atomic_replace_advisory(path, value)
    return True


def publish_machine_snapshots(
    cfg: RootConfig,
    *,
    instance_id: str,
    pid: int | None,
    agent_mode: str,
    observed_state: str,
    active_attempt_ids: Iterable[str],
    visible_gpu_ids: Iterable[int],
    reserved_gpu_ids: Iterable[int],
    heartbeat_interval_seconds: float,
    started_at: str,
    idle_since_at: str | None,
    stop_reason: str | None = None,
    reservation_summaries: Iterable[dict[str, object]] | None = None,
    gpu_policy: Mapping[str, object] | None = None,
    observed_at: str | None = None,
    shared_write_guard: Callable[[], ContextManager[bool]] | None = None,
) -> bool | None:
    """Publish machine-owned advisory state without affecting scheduling authority."""
    with exclusive(local_paths(cfg.runtime_root)["locks"] / "machine-snapshot.lock"):
        published = _write_machine_snapshots(
            cfg,
            instance_id=instance_id,
            pid=pid,
            agent_mode=agent_mode,
            observed_state=observed_state,
            active_attempt_ids=active_attempt_ids,
            visible_gpu_ids=visible_gpu_ids,
            reserved_gpu_ids=reserved_gpu_ids,
            heartbeat_interval_seconds=heartbeat_interval_seconds,
            started_at=started_at,
            idle_since_at=idle_since_at,
            stop_reason=stop_reason,
            reservation_summaries=reservation_summaries,
            gpu_policy=gpu_policy,
            observed_at=observed_at,
            shared_write_guard=shared_write_guard,
        )
    return published if shared_write_guard is not None else None


def _write_machine_snapshots_locked(
    cfg: RootConfig,
    *,
    instance_id: str,
    pid: int | None,
    agent_mode: str,
    observed_state: str,
    active_attempt_ids: Iterable[str],
    visible_gpu_ids: Iterable[int],
    reserved_gpu_ids: Iterable[int],
    heartbeat_interval_seconds: float,
    started_at: str,
    idle_since_at: str | None,
    stop_reason: str | None = None,
    reservation_summaries: Iterable[dict[str, object]] | None = None,
    gpu_policy: Mapping[str, object] | None = None,
    observed_at: str | None = None,
    registration_generation: str | None = None,
) -> None:
    """Write advisory snapshots while the caller holds any required write guard."""
    now = observed_at or utc_now()
    attempts = sorted(set(active_attempt_ids))
    visible = sorted(set(visible_gpu_ids))
    reserved = sorted(set(reserved_gpu_ids))
    reservations = list(reservation_summaries or [])
    policy = dict(gpu_policy or {})
    agent = {
        "agent": {
            "machine_name": cfg.machine_name,
            "instance_id": instance_id,
            "pid": pid,
            "configured_mode": agent_mode,
            "observed_state": observed_state,
            "started_at": started_at,
            "heartbeat_at": now,
            "heartbeat_interval_seconds": heartbeat_interval_seconds,
            "writer_capability": READY_WRITER_CAPABILITY,
            "writer_capabilities": [
                READY_WRITER_CAPABILITY,
                GROUP_READY_MEMBERS_CAPABILITY,
                RANKED_QUEUE_CAPABILITY,
            ],
            "idle_since_at": idle_since_at,
            "active_attempt_ids": attempts,
            "stop_reason": stop_reason,
            "gpu_policy": policy,
            "warnings": list(policy.get("warnings", [])),
        }
    }
    gpu = {
        "gpu": {
            "machine_name": cfg.machine_name,
            "observed_at": now,
            "visible_gpu_ids": visible,
            "reserved_gpu_ids": reserved,
            "free_gpu_ids": [gpu_id for gpu_id in visible if gpu_id not in reserved],
            "active_attempt_ids": attempts,
            "gpu_policy": policy,
            "policy_revision": policy.get("revision"),
            "policy_mode": policy.get("mode"),
            "policy_source": policy.get("source"),
            "configured_gpu_ids": policy.get("configured_gpu_ids"),
            "discovered_gpu_ids": policy.get("discovered_gpu_ids"),
            "discovery_status": policy.get("discovery_status"),
            "visible_status": policy.get("visible_status"),
            "draining_gpu_ids": policy.get("draining_gpu_ids", []),
            "warnings": list(policy.get("warnings", [])),
            **({"external_vram": policy["external_vram"]} if isinstance(policy.get("external_vram"), Mapping) else {}),
        }
    }
    summary = {
        "summary": {
            "machine_name": cfg.machine_name,
            "observed_at": now,
            "agent_state": observed_state,
            "active_attempt_ids": attempts,
            "visible_gpu_count": len(visible),
            "reserved_gpu_ids": reserved,
            "free_gpu_ids": gpu["gpu"]["free_gpu_ids"],
            "machine_reservation_count": len(reservations),
            "machine_reservation_ids": sorted(
                item["reservation_id"] for item in reservations if isinstance(item.get("reservation_id"), str)
            ),
            "machine_reservations": [
                {
                    key: item.get(key)
                    for key in (
                        "reservation_id",
                        "project_id",
                        "group_name",
                        "machine_name",
                        "task_id",
                        "attempt_id",
                        "gpu_ids",
                        "state",
                        "admission",
                    )
                }
                for item in reservations
            ],
            "gpu_policy": policy,
            **({"external_vram": policy["external_vram"]} if isinstance(policy.get("external_vram"), Mapping) else {}),
            "warnings": list(policy.get("warnings", [])),
        }
    }
    if registration_generation is not None:
        agent["agent"]["registration_generation"] = registration_generation
        gpu["gpu"]["registration_generation"] = registration_generation
    # observer._machine_view marks an agent "stale" at elapsed > 3 * interval;
    # subtract 1.0 s to absorb utc_now() whole-second truncation so sub-second
    # or 1 s heartbeat intervals never skip past the staleness window.
    agent_refresh_seconds = (
        max(0.0, heartbeat_interval_seconds * 2.0 - 1.0)
        if isinstance(heartbeat_interval_seconds, (int, float))
        and not isinstance(heartbeat_interval_seconds, bool)
        and math.isfinite(heartbeat_interval_seconds)
        and heartbeat_interval_seconds > 0
        else 0.0
    )
    snapshot_specs = (
        ("agent.json", agent, "agent", "heartbeat_at", agent_refresh_seconds, False),
        ("gpu.json", gpu, "gpu", "observed_at", None, False),
        ("summary.json", summary, "summary", "observed_at", None, False),
    )
    for filename, value, section, ts_field, refresh_seconds, force_write in snapshot_specs:
        target = machine_state_path(cfg, filename)
        _replace_advisory_snapshot_if_needed(
            target,
            value,
            section=section,
            timestamp_field=ts_field,
            max_refresh_interval_seconds=refresh_seconds,
            force=force_write,
        )


def _write_machine_snapshots(
    cfg: RootConfig,
    *,
    shared_write_guard: Callable[[], ContextManager[bool]] | None = None,
    **snapshot: Any,
) -> bool:
    """Write snapshots under a single continuous shared_write_guard acquisition."""
    if shared_write_guard is None:
        _write_machine_snapshots_locked(cfg, **snapshot)
        return True
    with shared_write_guard() as can_write:
        if not can_write:
            return False
        _write_machine_snapshots_locked(cfg, **snapshot)
    return True


def publish_shared_machine_snapshots(
    cfg: RootConfig,
    *,
    shared_write_guard: Callable[[], ContextManager[bool]],
    **snapshot: Any,
) -> bool:
    """Publish captured advisory state without acquiring a MachineRuntime lock.

    The isolated executor owns one request per binding. The shared guard and
    mutation fence must recheck each publication; they never grant local capacity.
    """
    return _write_machine_snapshots(cfg, shared_write_guard=shared_write_guard, **snapshot)


def publish_shared_machine_stop_snapshot(
    cfg: RootConfig,
    *,
    shared_write_guard: Callable[[], ContextManager[bool]],
    instance_id: str,
    pid: int | None,
    agent_mode: str,
    visible_gpu_ids: Iterable[int],
    reserved_gpu_ids: Iterable[int],
    heartbeat_interval_seconds: float,
    started_at: str,
    idle_since_at: str | None,
    stop_reason: str,
    gpu_policy: Mapping[str, object] | None = None,
) -> bool:
    """Publish a fenced stop snapshot without a controller-side shared write."""
    path = machine_state_path(cfg, "agent.json")
    with shared_write_guard() as can_write:
        if not can_write:
            return False
        if path.exists():
            try:
                current_instance_id = read_json(path).get("agent", {}).get("instance_id")
            except (OSError, ValueError):
                return False
            if current_instance_id != instance_id:
                return False
        _write_machine_snapshots_locked(
            cfg,
            instance_id=instance_id,
            pid=pid,
            agent_mode=agent_mode,
            observed_state="stopped",
            active_attempt_ids=[],
            visible_gpu_ids=visible_gpu_ids,
            reserved_gpu_ids=reserved_gpu_ids,
            heartbeat_interval_seconds=heartbeat_interval_seconds,
            started_at=started_at,
            idle_since_at=idle_since_at,
            stop_reason=stop_reason,
            gpu_policy=gpu_policy,
        )
    return True


def publish_machine_stop_snapshot(
    cfg: RootConfig,
    *,
    instance_id: str,
    pid: int | None,
    agent_mode: str,
    visible_gpu_ids: Iterable[int],
    reserved_gpu_ids: Iterable[int],
    heartbeat_interval_seconds: float,
    started_at: str,
    idle_since_at: str | None,
    stop_reason: str,
    gpu_policy: Mapping[str, object] | None = None,
) -> bool:
    """Publish a stop snapshot only when this agent still owns the machine view."""
    with exclusive(local_paths(cfg.runtime_root)["locks"] / "machine-snapshot.lock"):
        path = machine_state_path(cfg, "agent.json")
        if path.exists():
            try:
                current_instance_id = read_json(path).get("agent", {}).get("instance_id")
            except (OSError, ValueError):
                return False
            if current_instance_id != instance_id:
                return False
        _write_machine_snapshots(
            cfg,
            instance_id=instance_id,
            pid=pid,
            agent_mode=agent_mode,
            observed_state="stopped",
            active_attempt_ids=[],
            visible_gpu_ids=visible_gpu_ids,
            reserved_gpu_ids=reserved_gpu_ids,
            heartbeat_interval_seconds=heartbeat_interval_seconds,
            started_at=started_at,
            idle_since_at=idle_since_at,
            stop_reason=stop_reason,
            gpu_policy=gpu_policy,
        )
    return True
