"""Runtime-owned scoped hook context passed by upper-layer callers."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

from ..config_types import RootConfig
from .terminal_commit import TaskLifecycleEvent


@dataclass(frozen=True, slots=True)
class MaintenanceHooks:
    """Optional upper-layer callbacks injected into runtime maintenance loops."""

    on_lifecycle_event: Callable[[RootConfig, TaskLifecycleEvent], None] | None = None
    capture_roots_resolver: Callable[[RootConfig, Path | None], list[Path]] | None = None


_CURRENT_HOOKS: ContextVar[MaintenanceHooks] = ContextVar(
    "qexp_maintenance_hooks",
    default=MaintenanceHooks(),
)


def current_maintenance_hooks() -> MaintenanceHooks:
    """Return the active scoped maintenance hooks."""
    return _CURRENT_HOOKS.get()


@contextmanager
def maintenance_hooks(
    *,
    on_lifecycle_event: Callable[[RootConfig, TaskLifecycleEvent], None] | None = None,
    capture_roots_resolver: Callable[[RootConfig, Path | None], list[Path]] | None = None,
) -> Iterator[None]:
    """Bind upper-layer lifecycle and capture-root hooks for the current scope."""
    previous = _CURRENT_HOOKS.get()
    next_hooks = MaintenanceHooks(
        on_lifecycle_event=on_lifecycle_event if on_lifecycle_event is not None else previous.on_lifecycle_event,
        capture_roots_resolver=(
            capture_roots_resolver if capture_roots_resolver is not None else previous.capture_roots_resolver
        ),
    )
    token = _CURRENT_HOOKS.set(next_hooks)
    try:
        yield
    finally:
        _CURRENT_HOOKS.reset(token)
