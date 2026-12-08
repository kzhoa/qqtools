"""Machine-local observations of shared lock acquisition by an isolated worker."""

import errno
import fcntl
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from time import monotonic

from .store import atomic_replace, read_json

_worker = ContextVar("project_io_lock_observer", default=None)


@contextmanager
def observe_worker_locks(paths, request, process):
    token = _worker.set((paths, request, process))
    try:
        yield
    finally:
        _worker.reset(token)


def clear_worker_wait(paths, request_id, pid):
    with suppress(OSError):
        (paths["project_io_epoch"].parent / "lock-waits" / f"{request_id}-{pid}.json").unlink(missing_ok=True)


def acquire_observed_lock(path, fd, flags):
    """Record only a worker that has actually encountered lock contention."""
    worker = _worker.get()
    if (
        worker is None
        or flags & fcntl.LOCK_NB
        or path.name not in {"schema.lock", "upgrade.lock", "registrations.lock"}
    ):
        fcntl.flock(fd, flags)
        return
    paths, request, process = worker
    if str(path.parent) != request.canonical_shared_root + "/locks":
        fcntl.flock(fd, flags)
        return
    try:
        fcntl.flock(fd, flags | fcntl.LOCK_NB)
        return
    except OSError as exc:
        if exc.errno not in {errno.EACCES, errno.EAGAIN}:
            raise
    wait = paths["project_io_epoch"].parent / "lock-waits" / f"{request.request_id}-{process.pid}.json"
    try:
        atomic_replace(
            wait,
            {
                "request_id": request.request_id,
                "pid": process.pid,
                "start_time_ticks": process.start_time_ticks,
                "started": monotonic(),
                "path": str(path),
                "epoch": request.executor_epoch,
            },
        )
    except OSError:
        fcntl.flock(fd, flags)
        return
    try:
        fcntl.flock(fd, flags)
    finally:
        with suppress(OSError):
            wait.unlink(missing_ok=True)


def current_lock_waits(paths):
    from ..agent.project_io.transport import _process_start_time_ticks
    from ..agent.project_io.worker import _read_epoch, _read_process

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
