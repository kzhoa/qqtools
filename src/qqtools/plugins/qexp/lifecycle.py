"""Shared terminal transition and lifecycle hook primitives for qexp."""

from __future__ import annotations

from .config_types import RootConfig
from .events import write_notification_diagnostic
from .runtime.terminal_commit import (
    TaskLifecycleEvent,
    TaskLifecycleHook,
    TerminalCommitResult,
    TerminalTransition,
    commit_terminal_transition_locked,
)

__all__ = [
    "TaskLifecycleEvent",
    "TaskLifecycleHook",
    "TerminalCommitResult",
    "TerminalTransition",
    "commit_terminal_transition_locked",
    "dispatch_task_lifecycle_hooks_noexcept",
]


def _hooks() -> list[TaskLifecycleHook]:
    try:
        from .notifications import NotificationHook

        return [NotificationHook()]
    except Exception:
        return []


def dispatch_task_lifecycle_hooks_noexcept(cfg: RootConfig, event: TaskLifecycleEvent) -> None:
    """Run static lifecycle hooks, isolating every failure from qexp state transitions."""
    for hook in _hooks():
        try:
            hook.handle(cfg, event)
        except Exception:
            try:
                write_notification_diagnostic(
                    cfg, "notification_failed", event, reason_code="hook_error", error_type="hook_error"
                )
            except Exception:
                pass
