"""Feishu Incoming Webhook notifier using Python stdlib ``urllib`` only.

Enforces ``assert_lock_stack_empty()`` before any network call, formats durations
via ``..formatting.format_duration``, and uses ``storage.codec`` for strict JSON.
Zero ``app/cli/`` imports.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from ...storage.codec import canonical_json_bytes, decode_strict_json_object
from ...storage.errors import RecordSizeError, StrictJsonError
from ...storage.locks import assert_lock_stack_empty
from ..formatting import format_duration
from .models import GroupSettlementEvent, NotificationTransportError, ProjectReadinessEvent

_MAX_RESPONSE_BYTES = 65_536
_feishu_delivery_context: ContextVar[Mapping[str, Any] | None] = ContextVar(
    "qexp_feishu_delivery_context",
    default=None,
)


@contextmanager
def feishu_delivery_context(
    *,
    group_name: str | None = None,
    failure_tail: str | None = None,
) -> Iterator[None]:
    """Attach transient card enrichment without altering immutable event payloads."""
    token = _feishu_delivery_context.set({"group_name": group_name, "failure_tail": failure_tail})
    try:
        yield
    finally:
        _feishu_delivery_context.reset(token)


class FeishuNotifier:
    """Feishu Interactive Card webhook sender with optional HMAC-SHA256 signing."""

    name = "feishu"

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.time,
        urlopen: Callable[..., Any] | None = None,
    ) -> None:
        self._clock = clock
        self._urlopen = urlopen or urllib.request.urlopen

    def send(
        self,
        event: Any,
        *,
        webhook: str,
        secret: str | None,
        timeout_seconds: float,
    ) -> dict[str, Any]:
        assert_lock_stack_empty()
        timestamp = str(int(self._clock()))
        payload: dict[str, Any] = {"msg_type": "interactive", "card": build_feishu_card(event)}
        if secret is not None:
            string_to_sign = f"{timestamp}\n{secret}"
            digest = hmac.new(string_to_sign.encode("utf-8"), b"", hashlib.sha256).digest()
            payload.update({"timestamp": timestamp, "sign": base64.b64encode(digest).decode("ascii")})
        body_bytes = canonical_json_bytes(payload, record_type="feishu_card_payload")
        request = urllib.request.Request(
            webhook,
            data=body_bytes,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            response = self._urlopen(request, timeout=timeout_seconds)
            try:
                status = getattr(response, "status", getattr(response, "code", None))
                raw_body = response.read(_MAX_RESPONSE_BYTES + 1)
            finally:
                close = getattr(response, "close", None)
                if callable(close):
                    close()
        except TimeoutError as exc:
            raise NotificationTransportError("timeout", error_type="timeout") from exc
        except urllib.error.HTTPError as exc:
            raise NotificationTransportError("http_error", http_status=exc.code, error_type="http_error") from exc
        except (urllib.error.URLError, OSError) as exc:
            raise NotificationTransportError("network_error", error_type="network_error") from exc
        if type(status) is not int or not 200 <= status < 300:
            raise NotificationTransportError(
                "http_error",
                http_status=status if type(status) is int else None,
                error_type="http_error",
            )
        try:
            result = decode_strict_json_object(
                raw_body,
                max_bytes=_MAX_RESPONSE_BYTES,
                record_type="feishu_response",
            )
        except (StrictJsonError, RecordSizeError) as exc:
            raise NotificationTransportError(
                "invalid_response",
                http_status=status,
                error_type="invalid_response",
            ) from exc
        present = [result[key] for key in ("code", "StatusCode") if key in result]
        if not present or any(type(val) is not int for val in present):
            raise NotificationTransportError("invalid_response", http_status=status, error_type="invalid_response")
        if len(present) == 2 and present[0] != present[1]:
            raise NotificationTransportError(
                "invalid_response",
                http_status=status,
                business_code=str(present[0]),
                error_type="invalid_response",
            )
        if any(val != 0 for val in present):
            raise NotificationTransportError(
                "business_error",
                http_status=status,
                business_code=str(present[0]),
                error_type="business_error",
            )
        return {"http_status": status, "business_code": "0"}


def build_feishu_card(event: Any) -> dict[str, Any]:
    """Build a sanitized Feishu Interactive Card dictionary for ``event``."""
    if isinstance(event, ProjectReadinessEvent):
        is_recovered = event.event_type == "project_scheduling_recovered"
        title = "qexp Project scheduling recovered" if is_recovered else "qexp Project scheduling blocked"
        template = "green" if is_recovered else "red"
        lines = (
            ("Project ID", event.project_id),
            ("Machine", event.machine_name),
            ("Reason", event.reason),
            ("Registration generation", event.registration_generation),
            ("Fault generation", event.fault_generation),
            ("Fault event", event.fault_event_id),
            ("Observed at", event.timestamp),
        )
        markdown = "\n".join(f"- **{label}**: `{_markdown_code(value)}`" for label, value in lines)
    elif isinstance(event, GroupSettlementEvent):
        if event.failed_count > 0:
            template, title = "red", "qexp group settled with failures"
        elif event.cancelled_count > 0:
            template, title = "orange", "qexp group settled with cancellations"
        else:
            template, title = "green", "qexp group settled"
        markdown = _group_settlement_markdown(event)
    else:
        title = f"qexp task {_phase_label(event.phase)}"
        template = _phase_template(event.phase)
        markdown = _task_card_markdown(event)
    return {
        "config": {"wide_screen_mode": True},
        "header": {"template": template, "title": {"tag": "plain_text", "content": title}},
        "elements": [{"tag": "markdown", "content": markdown}],
    }


def _group_settlement_markdown(event: GroupSettlementEvent) -> str:
    lines = [
        f"- **Project ID**: `{_markdown_code(event.project_id)}`",
        f"- **Project**: `{_markdown_project(event.project)}`",
        f"- **Group**: `{_markdown_code(event.group_name)}`",
        f"- **Total Tasks**: `{event.total_tasks}`",
        f"- **Succeeded**: `{event.succeeded_count}`",
        f"- **Failed**: `{event.failed_count}`",
        f"- **Cancelled**: `{event.cancelled_count}`",
        f"- **Group Duration**: `{_markdown_code(_duration_text(event.duration_ms))}`",
        f"- **Notification Machine**: `{_markdown_code(event.dispatching_machine_name)}`",
        f"- **Notification Machine Time**: `{_markdown_code(event.finished_at)}`",
    ]
    if event.failed_highlights:
        lines.append("- **Failed Tasks**:")
        for task_id, task_name in event.failed_highlights[:5]:
            if isinstance(task_name, str) and task_name.strip():
                lines.append(f"  - `{_markdown_code(task_id)}` (`{_markdown_code(task_name)}`)")
            else:
                lines.append(f"  - `{_markdown_code(task_id)}`")
    return "\n".join(lines)


def _phase_label(phase: Any) -> str:
    return {"succeeded": "succeeded", "failed": "failed", "cancelled": "cancelled"}.get(phase, str(phase))


def _phase_template(phase: Any) -> str:
    return {"succeeded": "green", "failed": "red", "cancelled": "orange"}.get(phase, "grey")


def _task_card_markdown(event: Any) -> str:
    ctx = _feishu_delivery_context.get() or {}
    group_name = ctx.get("group_name") if ctx.get("group_name") is not None else getattr(event, "group_name", None)
    failure_tail = ctx.get("failure_tail")
    lines = [
        f"- **Project ID**: `{_markdown_code(getattr(event, 'project_id', None))}`",
        f"- **Project**: `{_markdown_project(getattr(event, 'project', ''))}`",
    ]
    if isinstance(group_name, str) and group_name.strip():
        lines.append(f"- **Group**: `{_markdown_code(group_name)}`")
    lines.extend(
        (
            f"- **Task Name**: `{_markdown_code(getattr(event, 'task_name', None))}`",
            f"- **Task ID**: `{_markdown_code(event.task_id)}`",
            f"- **Attempt ID**: `{_markdown_code(event.attempt_id)}`",
            f"- **Reason**: `{_markdown_code(event.reason)}`",
            f"- **Exit Code**: `{_markdown_code(event.exit_code)}`",
            f"- **Execution Machine**: `{_markdown_code(getattr(event, 'execution_machine_name', None))}`",
            f"- **Notification Machine**: `{_markdown_code(getattr(event, 'dispatching_machine_name', None))}`",
            f"- **Start Time**: `{_markdown_code(getattr(event, 'execution_started_at', None))}`",
            f"- **Execution Duration**: `{_markdown_code(_duration_text(getattr(event, 'duration_ms', None)))}`",
            f"- **Notification Machine Time**: `{_markdown_code(event.finished_at)}`",
        )
    )
    if isinstance(failure_tail, str) and failure_tail.strip():
        lines.append(f"- **Failure Log**:\n```text\n{_markdown_code_block(failure_tail)}\n```")
    return "\n".join(lines)


def _markdown_code_block(value: str) -> str:
    cleaned = "".join(ch for ch in value if ch == "\n" or (ord(ch) >= 32 and ord(ch) != 127))
    return cleaned.replace("```", "` ` `").strip()


def _markdown_project(value: Any) -> str:
    text = _markdown_code(value)
    return text if len(text) <= 120 else "..." + text[-117:]


def _duration_text(duration_ms: Any) -> str | None:
    if type(duration_ms) is not int or duration_ms < 0:
        return None
    if duration_ms < 1000:
        return f"{duration_ms / 1000:.3f}s"
    return format_duration(duration_ms / 1000.0)


def _markdown_code(value: Any) -> str:
    if value is None:
        return "(not recorded)"
    text = str(value)
    if not text.strip():
        return "(not recorded)"
    return text.replace("\\", "\\\\").replace("`", "\\`").replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t")


__all__ = (
    "FeishuNotifier",
    "NotificationTransportError",
    "build_feishu_card",
    "feishu_delivery_context",
)
