"""Static qexp notification providers and lifecycle hook."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from ..agent.context import MachineRuntime
from ..config_types import RootConfig
from ..events import write_diagnostic_event, write_notification_diagnostic
from ..models import TASK_PHASES, TERMINAL_PHASES
from ..notification_credentials import _validate_webhook
from ..notification_resolver import NotificationResolutionError, resolve_delivery, resolve_policy
from ..progress_pull import read_confined_log_tail
from ..runtime.attempt_logs import extract_traceback_or_tail
from ..runtime.group_namespace import read_group
from ..runtime.observation import read_dashboard_summary
from ..runtime.paths import shared_paths
from ..runtime.records import validate_identifier
from ..runtime.store import CASConflict, atomic_replace, create_if_absent, read_json
from ..runtime.tasks import load_task
from .base import GroupSettlementEvent, Notifier, ProjectReadinessEvent
from .feishu import FeishuNotifier, NotificationTransportError, feishu_delivery_context

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_MAX_FAILURE_TAIL_BYTES = 32 * 1024
_MAX_FAILURE_TAIL_LINES = 12
_MAX_FAILURE_TAIL_CHARS = 1200


def _derive_task_group_name(cfg: RootConfig, task_id: str) -> str | None:
    try:
        return load_task(cfg, task_id).group_name
    except Exception:
        return None


def _read_sanitized_failure_tail(cfg: RootConfig, task_id: str, attempt_id: str) -> str | None:
    """Read a bounded, ANSI-stripped failure traceback/tail outside all locks."""
    try:
        validate_identifier(task_id, "task_id")
        validate_identifier(attempt_id, "attempt_id")
        logs_root = shared_paths(cfg.shared_root)["logs"]
        tail = read_confined_log_tail(
            logs_root,
            Path(task_id) / f"{attempt_id}.log",
            max_bytes=_MAX_FAILURE_TAIL_BYTES,
            deadline=time.monotonic() + 0.1,
        )
    except (OSError, ValueError, TypeError):
        return None
    if tail is None:
        return None
    raw_text, _mtime = tail
    text = _ANSI_ESCAPE_RE.sub("", raw_text)
    lines = text.splitlines()
    selected, _is_tb = extract_traceback_or_tail(lines, _MAX_FAILURE_TAIL_LINES)
    if not selected:
        return None
    joined = "\n".join(selected).strip()
    if not joined:
        return None
    if len(joined) > _MAX_FAILURE_TAIL_CHARS:
        joined = "...\n" + joined[-(_MAX_FAILURE_TAIL_CHARS - 4) :]
    return joined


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


def _group_settlement_key(
    notifier: str,
    *,
    project_id: str | None,
    group_name: str,
    creation_operation_id: str | None,
    settlement_seq: int,
) -> str:
    canonical = json.dumps(
        [
            notifier,
            "group_settled",
            project_id or "",
            group_name,
            creation_operation_id or "",
            settlement_seq,
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def notification_key(notifier: str, event: Any) -> str:
    if isinstance(event, ProjectReadinessEvent):
        fields: list[Any] = [notifier, event.event_type, event.event_id]
    elif isinstance(event, GroupSettlementEvent):
        return _group_settlement_key(
            notifier,
            project_id=event.project_id,
            group_name=event.group_name,
            creation_operation_id=event.creation_operation_id,
            settlement_seq=event.settlement_seq,
        )
    else:
        fields = [notifier, event.task_id, event.attempt_id, event.phase]
    canonical = json.dumps(fields, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _group_duration_ms(created_at: object, finished_at: object) -> int | None:
    if not isinstance(created_at, str) or not isinstance(finished_at, str):
        return None
    try:
        start = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
        end = datetime.fromisoformat(finished_at.replace("Z", "+00:00"))
        if start.tzinfo is None or end.tzinfo is None:
            return None
        delta_ms = int((end - start).total_seconds() * 1000)
        return delta_ms if delta_ms >= 0 else None
    except (TypeError, ValueError, OverflowError):
        return None


def _maybe_build_group_settlement_event(
    cfg: RootConfig,
    event: Any,
    *,
    project_id: str | None,
    group_name: str,
) -> GroupSettlementEvent | None:
    """Build one settlement event when a Group cohort has no active or missing members."""
    try:
        record = read_group(cfg.shared_root, group_name)
    except Exception:
        return None
    group = record.get("group")
    meta = record.get("meta")
    if not isinstance(group, Mapping) or not isinstance(meta, Mapping):
        return None
    if group.get("pending_submission_commit") is not None:
        return None
    next_seq = group.get("next_membership_sequence")
    if type(next_seq) is not int or next_seq <= 1:
        return None
    expected_total = next_seq - 1
    creation_op_id = group.get("creation_operation_id")
    resolved_project_id = project_id if project_id is not None else getattr(event, "project_id", None)
    early_key = _group_settlement_key(
        "feishu",
        project_id=resolved_project_id,
        group_name=group_name,
        creation_operation_id=creation_op_id if isinstance(creation_op_id, str) else None,
        settlement_seq=next_seq,
    )
    if _record_path(cfg, early_key).exists():
        return None

    try:
        summary = read_dashboard_summary(
            cfg,
            total_limit=5,
            active_limit=0,
            recent_failed_limit=5,
            recent_terminal_limit=1,
            group=group_name,
        )
    except Exception:
        return None
    if not summary.get("counts_exact"):
        return None
    counts = summary.get("phase_counts")
    if not isinstance(counts, Mapping):
        return None
    active_count = sum(int(counts.get(phase, 0)) for phase in TASK_PHASES if phase not in TERMINAL_PHASES)
    succeeded_count = int(counts.get("succeeded", 0))
    failed_count = int(counts.get("failed", 0))
    cancelled_count = int(counts.get("cancelled", 0))
    terminal_count = succeeded_count + failed_count + cancelled_count
    if active_count != 0 or terminal_count != expected_total:
        return None

    try:
        reread = read_group(cfg.shared_root, group_name).get("group") or {}
        if reread.get("next_membership_sequence") != next_seq or reread.get("pending_submission_commit") is not None:
            return None
    except Exception:
        return None

    highlights: list[tuple[str, str | None]] = []
    for row in summary.get("recent_failed_samples", ())[:5]:
        if isinstance(row, Mapping) and isinstance(row.get("task_id"), str):
            raw_name = row.get("name")
            highlights.append((row["task_id"], raw_name if isinstance(raw_name, str) else None))

    return GroupSettlementEvent(
        event_type="group_settled",
        project_id=project_id if project_id is not None else getattr(event, "project_id", None),
        project=getattr(event, "project", "") or str(cfg.shared_root.expanduser().resolve()),
        group_name=group_name,
        creation_operation_id=creation_op_id if isinstance(creation_op_id, str) else None,
        settlement_seq=next_seq,
        total_tasks=expected_total,
        succeeded_count=succeeded_count,
        failed_count=failed_count,
        cancelled_count=cancelled_count,
        duration_ms=_group_duration_ms(meta.get("created_at"), getattr(event, "finished_at", None)),
        finished_at=str(getattr(event, "finished_at", "")),
        dispatching_machine_name=str(getattr(event, "dispatching_machine_name", cfg.machine_name)),
        failed_highlights=tuple(highlights),
    )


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
    elif isinstance(event, GroupSettlementEvent):
        record.update(
            event_type=event.event_type,
            project_id=event.project_id,
            group_name=event.group_name,
            creation_operation_id=event.creation_operation_id,
            settlement_seq=event.settlement_seq,
            claimed_at=event.finished_at,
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
        group_name: str | None = None
        failure_tail: str | None = None
        delivery_event: Any = event
        delivery_key = key
        if not is_project_event:
            event_scope = effective.get("events", "all")
            if event_scope == "failed" and getattr(event, "phase", None) != "failed":
                _skip_notification(cfg, event, key, "filtered_by_event_policy")
                return
            group_name = _derive_task_group_name(cfg, event.task_id)
            if event_scope == "group":
                _skip_notification(cfg, event, key, "filtered_by_event_policy")
                if group_name is None:
                    return
                settlement = _maybe_build_group_settlement_event(
                    cfg, event, project_id=project_id, group_name=group_name
                )
                if settlement is None:
                    return
                delivery_event = settlement
                delivery_key = notification_key("feishu", settlement)
                if _record_path(cfg, delivery_key).exists():
                    _safe_diagnostic(
                        cfg, "notification_skipped", settlement, delivery_key, "already_claimed", "skipped"
                    )
                    return
            elif effective.get("include_failure_tail") and getattr(event, "phase", None) == "failed":
                failure_tail = _read_sanitized_failure_tail(cfg, event.task_id, event.attempt_id)
        try:
            snapshot = resolve_delivery(runtime_root, project_id)
            if is_project_event:
                _validate_webhook(snapshot["webhook"])
        except NotificationResolutionError as exc:
            _skip_notification(cfg, delivery_event, delivery_key, exc.code)
            return
        except (OSError, ValueError):
            _skip_notification(cfg, delivery_event, delivery_key, "invalid_config")
            return
        provider = registry.get("feishu")
        if provider is None:
            _skip_notification(cfg, delivery_event, delivery_key, "unknown_provider")
            return
        if not claim_notification(cfg, "feishu", delivery_event, delivery_key):
            _safe_diagnostic(cfg, "notification_skipped", delivery_event, delivery_key, "already_claimed", "skipped")
            return
        _safe_diagnostic(cfg, "notification_claimed", delivery_event, delivery_key, "send_claimed", "claimed")
        try:
            delivery_fence = _delivery_fence.get()
            if delivery_fence is not None:
                delivery_fence()
            with feishu_delivery_context(
                group_name=None if isinstance(delivery_event, GroupSettlementEvent) else group_name,
                failure_tail=failure_tail,
            ):
                result = provider.send(
                    delivery_event,
                    webhook=snapshot["webhook"],
                    secret=snapshot["secret"],
                    timeout_seconds=snapshot["timeout_seconds"],
                )
        except NotificationTransportError as exc:
            _finish_claim(cfg, delivery_key, "failed", exc.reason_code)
            _safe_diagnostic(
                cfg,
                "notification_failed",
                delivery_event,
                delivery_key,
                exc.reason_code,
                "failed",
                http_status=exc.http_status,
                business_code=exc.business_code,
                error_type=exc.error_type,
            )
            return
        except Exception:
            _finish_claim(cfg, delivery_key, "failed", "network_error")
            _safe_diagnostic(
                cfg,
                "notification_failed",
                delivery_event,
                delivery_key,
                "network_error",
                "failed",
                error_type="provider_error",
            )
            return
        _finish_claim(cfg, delivery_key, "sent", "delivered", **result)
        _safe_diagnostic(
            cfg,
            "notification_sent",
            delivery_event,
            delivery_key,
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
        if isinstance(event, GroupSettlementEvent):
            write_diagnostic_event(
                cfg,
                event_type,
                details={
                    "group_name": event.group_name,
                    "settlement_seq": event.settlement_seq,
                    "total_tasks": event.total_tasks,
                    "failed_count": event.failed_count,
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
    "GroupSettlementEvent",
    "NotificationHook",
    "Notifier",
    "REGISTRY",
    "claim_notification",
    "deliver_project_readiness_event",
    "notification_key",
]
