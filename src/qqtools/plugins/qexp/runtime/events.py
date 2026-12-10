"""Append-only event projection for runtime diagnostics."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from .paths import local_paths, shared_paths
from .records import new_id
from .store import atomic_replace


def write_event(
    cfg: Any, event_type: str, *, task_id: str | None = None, details: dict[str, Any] | None = None
) -> None:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    event = {
        "event_id": uuid.uuid4().hex,
        "event_type": event_type,
        "task_id": task_id,
        "machine_name": cfg.machine_name,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "details": details or {},
    }
    atomic_replace(shared_paths(cfg.shared_root)["events"] / now / f"{event['event_id']}.json", event)


def write_diagnostic_event(
    cfg: Any,
    event_type: str,
    *,
    task_id: str | None = None,
    attempt_id: str | None = None,
    details: dict[str, Any] | None = None,
) -> None:
    """Publish diagnostics or preserve them locally when shared storage is unavailable."""
    try:
        write_event(cfg, event_type, task_id=task_id, details=details)
        return
    except OSError:
        pass
    event_id = new_id()
    event = {
        "event_id": event_id,
        "event_type": event_type,
        "task_id": task_id,
        "attempt_id": attempt_id,
        "machine_name": cfg.machine_name,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "details": details or {},
    }
    directory = local_paths(cfg.runtime_root)["events"] / (attempt_id or "machine")
    atomic_replace(directory / f"{event_id}.json", event)
