"""Agent diagnostics for live Project I/O worker lock contention."""

from __future__ import annotations

from time import monotonic

from ...runtime.store import read_json
from .transport import _process_start_time_ticks
from .worker import _read_epoch, _read_process


def current_lock_waits(paths):
    """Return active isolated worker lock waits matching the live executor epoch."""
    result = []
    for path in (paths["project_io_epoch"].parent / "lock-waits").glob("*.json"):
        try:
            record = read_json(path)
            request_id = record["request_id"]
            if path.name != f"{request_id}-{record['pid']}.json":
                continue
            process = _read_process(paths, request_id)
            request = process.request
            epoch = _read_epoch(paths)
            if (
                process.pid == record["pid"]
                and process.start_time_ticks == record["start_time_ticks"]
                and _process_start_time_ticks(process.pid) == process.start_time_ticks
                and process.state == "running"
                and epoch.active
                and request.runtime_id == epoch.runtime_id
                and request.executor_epoch == record["epoch"] == epoch.executor_epoch
            ):
                result.append(
                    {
                        "operation": request.operation_kind,
                        "project_id": request.project_id,
                        "request_id": request_id,
                        "path": record["path"],
                        "elapsed_seconds": max(0, monotonic() - record["started"]),
                        "holder": "unknown",
                    }
                )
        except (OSError, ValueError, RuntimeError, TypeError, KeyError):
            continue
    return result
