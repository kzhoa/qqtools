"""Static qexp notification providers and lifecycle hook."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..agent.context import MachineRuntime
from ..config_types import RootConfig
from ..events import write_diagnostic_event, write_notification_diagnostic
from ..notification_credentials import _validate_webhook
from ..notification_resolver import NotificationResolutionError, resolve_delivery, resolve_policy
from ..runtime.paths import shared_paths
from ..runtime.records import validate_identifier
from ..runtime.store import CASConflict, atomic_replace, create_if_absent, read_json
from .base import Notifier, ProjectReadinessEvent
from .feishu import FeishuNotifier, NotificationTransportError

REGISTRY: dict[str, Notifier] = {"feishu": FeishuNotifier()}
_selected_runtime_root: ContextVar[Path | None] = ContextVar("qexp_notification_runtime_root", default=None)
_delivery_fence: ContextVar[Callable[[], None] | None] = ContextVar("qexp_notification_delivery_fence", default=None)


@dataclass(frozen=True, slots=True)
class _CapturedProjectScope:
    project_id: str


_captured_project_scope: ContextVar[_CapturedProjectScope | None] = ContextVar(
    "qexp_notification_captured_project", default=None
)


@contextmanager
def notification_runtime(
    runtime_root: Path,
    *,
    project_id: str | None = None,
) -> Iterator[None]:
    """Select private storage, optionally using a worker's captured Project identity."""
    scope = None
    if project_id is not None:
        validate_identifier(project_id, "project_id")
        scope = _CapturedProjectScope(project_id)
    token = _selected_runtime_root.set(runtime_root)
    scope_token = _captured_project_scope.set(scope)
    try:
        yield
    finally:
        _captured_project_scope.reset(scope_token)
        _selected_runtime_root.reset(token)


@contextmanager
def notification_delivery_fence(callback: Callable[[], None] | None = None) -> Iterator[None]:
    """Check the current executor authority immediately before provider delivery."""
    if callback is not None and not callable(callback):
        raise TypeError("notification delivery fence must be callable or None.")
    token = _delivery_fence.set(callback)
    try:
        yield
    finally:
        _delivery_fence.reset(token)


def notification_key(notifier: str, event: Any) -> str:
    fields = (
        [notifier, event.event_type, event.event_id]
        if isinstance(event, ProjectReadinessEvent)
        else [notifier, event.task_id, event.attempt_id, event.phase]
    )
    canonical = json.dumps(fields, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _record_path(cfg: RootConfig, key: str):
    return shared_paths(cfg.shared_root)["notifications"] / f"{key}.json"


def claim_notification(cfg: RootConfig, notifier: str, event: Any, key: str) -> bool:
    record = {
        "notification_key": key,
        "notifier": notifier,
        "state": "claimed",
    }
    if isinstance(event, ProjectReadinessEvent):
        record.update(
            project_event_id=event.event_id,
            event_type=event.event_type,
            project_id=event.project_id,
            machine_name=event.machine_name,
            registration_generation=event.registration_generation,
            claimed_at=event.timestamp,
        )
    else:
        record.update(
            task_id=event.task_id,
            attempt_id=event.attempt_id,
            phase=event.phase,
            claimed_at=event.finished_at,
        )
    try:
        create_if_absent(_record_path(cfg, key), record)
    except CASConflict:
        return False
    return True


def _finish_claim(cfg: RootConfig, key: str, state: str, reason_code: str, **extra: Any) -> None:
    path = _record_path(cfg, key)
    try:
        record = read_json(path)
        record.update(
            {
                "state": state,
                "reason_code": reason_code,
                "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                **extra,
            }
        )
        atomic_replace(path, record)
    except Exception:
        pass


@dataclass(slots=True)
class NotificationHook:
    """Read current machine configuration and dispatch each provider independently."""

    name: str = "notifications"
    registry: dict[str, Notifier] | None = None

    def handle(self, cfg: RootConfig, event: Any) -> None:
        registry = self.registry if self.registry is not None else REGISTRY
        key = notification_key("feishu", event)
        is_project_event = isinstance(event, ProjectReadinessEvent)
        if is_project_event and _record_path(cfg, key).exists():
            return
        try:
            scope = _captured_project_scope.get()
            if scope is None:
                runtime = MachineRuntime(_selected_runtime_root.get())
                runtime_root = runtime.root
                project_id = runtime.verified_execution_context(cfg.shared_root).binding.project_id
            else:
                runtime_root = _selected_runtime_root.get()
                if runtime_root is None:
                    raise ValueError("captured notification scope requires private runtime storage.")
                project_id = scope.project_id
            effective = resolve_policy(runtime_root, project_id)
        except Exception:
            _skip_notification(cfg, event, key, "invalid_config")
            return
        if not effective["enabled"]:
            if is_project_event:
                _skip_notification(cfg, event, key, "disabled")
            return
        try:
            snapshot = resolve_delivery(runtime_root, project_id)
            if is_project_event:
                _validate_webhook(snapshot["webhook"])
        except NotificationResolutionError as exc:
            _skip_notification(cfg, event, key, exc.code)
            return
        except (OSError, ValueError):
            _skip_notification(cfg, event, key, "invalid_config")
            return
        provider = registry.get("feishu")
        if provider is None:
            _skip_notification(cfg, event, key, "unknown_provider")
            return
        if not claim_notification(cfg, "feishu", event, key):
            _safe_diagnostic(cfg, "notification_skipped", event, key, "already_claimed", "skipped")
            return
        _safe_diagnostic(cfg, "notification_claimed", event, key, "send_claimed", "claimed")
        try:
            delivery_fence = _delivery_fence.get()
            if delivery_fence is not None:
                delivery_fence()
            result = provider.send(
                event,
                webhook=snapshot["webhook"],
                secret=snapshot["secret"],
                timeout_seconds=snapshot["timeout_seconds"],
            )
        except NotificationTransportError as exc:
            _finish_claim(cfg, key, "failed", exc.reason_code)
            _safe_diagnostic(
                cfg,
                "notification_failed",
                event,
                key,
                exc.reason_code,
                "failed",
                http_status=exc.http_status,
                business_code=exc.business_code,
                error_type=exc.error_type,
            )
            return
        except Exception:
            _finish_claim(cfg, key, "failed", "network_error")
            _safe_diagnostic(
                cfg, "notification_failed", event, key, "network_error", "failed", error_type="provider_error"
            )
            return
        _finish_claim(cfg, key, "sent", "delivered", **result)
        _safe_diagnostic(
            cfg,
            "notification_sent",
            event,
            key,
            "delivered",
            "sent",
            http_status=result.get("http_status"),
            business_code=result.get("business_code"),
        )


def _skip_notification(cfg: RootConfig, event: Any, key: str, reason_code: str) -> None:
    if isinstance(event, ProjectReadinessEvent):
        if not claim_notification(cfg, "feishu", event, key):
            return
        _finish_claim(cfg, key, "skipped", reason_code)
    _safe_diagnostic(cfg, "notification_skipped", event, key, reason_code, "skipped")


def _safe_diagnostic(
    cfg: RootConfig, event_type: str, event: Any, key: str, reason_code: str, outcome: str, **kwargs: Any
) -> None:
    try:
        if isinstance(event, ProjectReadinessEvent):
            write_diagnostic_event(
                cfg,
                event_type,
                details={
                    "project_event_id": event.event_id,
                    "registration_generation": event.registration_generation,
                    "notifier": "feishu",
                    "notification_key": key,
                    "outcome": outcome,
                    "reason_code": reason_code,
                    **{key: value for key, value in kwargs.items() if value is not None},
                },
            )
            return
        write_notification_diagnostic(
            cfg, event_type, event, notification_key=key, reason_code=reason_code, outcome=outcome, **kwargs
        )
    except Exception:
        pass


def deliver_project_readiness_event(
    cfg: RootConfig,
    runtime_root: Path,
    project_id: str,
    event: ProjectReadinessEvent,
    delivery_fence: Callable[[], None],
) -> None:
    """Deliver one Project readiness notification under the caller's fencing guard."""
    try:
        delivery_fence()
        notification_cfg = RootConfig.from_canonical_paths(
            cfg.shared_root, cfg.project_root, cfg.machine_name, runtime_root
        )
        with (
            notification_runtime(notification_cfg.runtime_root, project_id=project_id),
            notification_delivery_fence(delivery_fence),
        ):
            NotificationHook().handle(notification_cfg, event)
    except (OSError, RuntimeError, TypeError, ValueError, OverflowError):
        # The incident remains recorded even if the provider path is unavailable.
        pass


__all__ = [
    "NotificationHook",
    "Notifier",
    "REGISTRY",
    "claim_notification",
    "deliver_project_readiness_event",
    "notification_key",
]
