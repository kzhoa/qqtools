"""File-based event barriers with bounded on_timeout diagnostic snapshots."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any


class BarrierTimeoutError(TimeoutError):
    """Raised when a file barrier or condition times out, carrying diagnostic context."""


def _default_dir_snapshot(path: Path) -> dict[str, Any]:
    parent = path.parent
    entries: list[str] = []
    if parent.exists():
        entries = sorted(p.name for p in parent.iterdir())[:50]
    return {
        "target_path": str(path),
        "target_exists": path.exists(),
        "parent_entries": entries,
    }


def _safe_snapshot(on_timeout: Callable[[], Any] | None, fallback: Callable[[], Any]) -> Any:
    if on_timeout is None:
        return fallback()
    try:
        return on_timeout()
    except Exception as exc:
        return {"snapshot_error": f"{type(exc).__name__}: {exc}", "fallback": fallback()}


class FileEventBarrier:
    """Cross-process event barrier backed by an atomically replaced JSON file."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def signal(self, payload: Mapping[str, Any] | None = None) -> None:
        """Atomically publish the barrier file with an optional JSON payload."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
        data = dict(payload) if payload is not None else {"signaled": True, "pid": os.getpid()}
        tmp_path.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
        os.replace(tmp_path, self.path)

    def is_set(self) -> bool:
        """Return True once the barrier file exists."""
        return self.path.exists()

    def read_payload(self) -> dict[str, Any] | None:
        """Read the barrier JSON payload if the barrier file exists."""
        if not self.path.exists():
            return None
        return json.loads(self.path.read_text(encoding="utf-8"))

    def wait(
        self,
        *,
        timeout: float = 10.0,
        poll_interval: float = 0.01,
        on_timeout: Callable[[], Any] | None = None,
    ) -> dict[str, Any] | None:
        """Wait until the barrier is signaled or raise BarrierTimeoutError with diagnostics."""
        wait_for_condition(
            f"barrier:{self.path.name}",
            self.is_set,
            timeout=timeout,
            poll_interval=poll_interval,
            on_timeout=lambda: _safe_snapshot(on_timeout, lambda: _default_dir_snapshot(self.path)),
        )
        return self.read_payload()


def wait_for_condition(
    name: str,
    predicate: Callable[[], bool],
    *,
    timeout: float = 10.0,
    poll_interval: float = 0.01,
    on_timeout: Callable[[], Any] | None = None,
) -> None:
    """Wait until *predicate()* returns True, attaching bounded *on_timeout* diagnostics on failure."""
    if timeout <= 0:
        raise ValueError("timeout must be positive.")
    started = time.monotonic()
    deadline = started + timeout
    while True:
        if predicate():
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(poll_interval, remaining))
    elapsed = round(time.monotonic() - started, 4)
    snapshot = _safe_snapshot(on_timeout, lambda: None) if on_timeout is not None else None
    raise BarrierTimeoutError(
        f"Condition {name!r} timed out after {elapsed}s (timeout={timeout}s); snapshot={snapshot!r}"
    )


__all__ = [
    "BarrierTimeoutError",
    "FileEventBarrier",
    "wait_for_condition",
]
