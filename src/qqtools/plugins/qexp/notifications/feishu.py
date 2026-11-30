"""Feishu Incoming Webhook notifier implemented with Python standard library."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
import urllib.error
import urllib.request
from typing import Any, Callable

from .base import ProjectReadinessEvent


class NotificationTransportError(RuntimeError):
    def __init__(
        self,
        reason_code: str,
        *,
        http_status: int | None = None,
        business_code: str | None = None,
        error_type: str | None = None,
    ):
        super().__init__(reason_code)
        self.reason_code = reason_code
        self.http_status = http_status
        self.business_code = business_code
        self.error_type = error_type


class FeishuNotifier:
    name = "feishu"

    def __init__(self, *, clock: Callable[[], float] = time.time, urlopen: Callable[..., Any] | None = None):
        self._clock = clock
        self._urlopen = urlopen or urllib.request.urlopen

    def send(self, event: Any, *, webhook: str, secret: str | None, timeout_seconds: float) -> dict[str, Any]:
        timestamp = str(int(self._clock()))
        payload = {"msg_type": "interactive", "card": _card(event)}
        if secret is not None:
            string_to_sign = timestamp + "\n" + secret
            digest = hmac.new(string_to_sign.encode("utf-8"), b"", hashlib.sha256).digest()
            payload.update({"timestamp": timestamp, "sign": base64.b64encode(digest).decode("ascii")})
        request = urllib.request.Request(
            webhook,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            response = self._urlopen(request, timeout=timeout_seconds)
            try:
                status = getattr(response, "status", getattr(response, "code", None))
                body = response.read()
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
        if not isinstance(status, int) or not 200 <= status < 300:
            raise NotificationTransportError(
                "http_error", http_status=status if isinstance(status, int) else None, error_type="http_error"
            )
        try:
            result = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise NotificationTransportError(
                "invalid_response", http_status=status, error_type="invalid_response"
            ) from exc
        if not isinstance(result, dict):
            raise NotificationTransportError("invalid_response", http_status=status, error_type="invalid_response")
        present = [result[key] for key in ("code", "StatusCode") if key in result]
        if not present or any(isinstance(value, bool) or not isinstance(value, int) for value in present):
            raise NotificationTransportError("invalid_response", http_status=status, error_type="invalid_response")
        if len(present) == 2 and present[0] != present[1]:
            raise NotificationTransportError(
                "invalid_response", http_status=status, business_code=str(present[0]), error_type="invalid_response"
            )
        if any(value != 0 for value in present):
            raise NotificationTransportError(
                "business_error", http_status=status, business_code=str(present[0]), error_type="business_error"
            )
        return {"http_status": status, "business_code": "0"}


def _card(event: Any) -> dict[str, Any]:
    if isinstance(event, ProjectReadinessEvent):
        is_recovered = event.event_type == "project_scheduling_recovered"
        title = "qexp Project scheduling recovered" if is_recovered else "qexp Project scheduling blocked"
        template = "green" if is_recovered else "red"
        lines = [
            ("Project ID", event.project_id),
            ("Machine", event.machine_name),
            ("Reason", event.reason),
            ("Registration generation", event.registration_generation),
            ("Fault generation", event.fault_generation),
            ("Fault event", event.fault_event_id),
            ("Observed at", event.timestamp),
        ]
        markdown = "\n".join(f"- **{label}**: `{_markdown_code(value)}`" for label, value in lines)
    else:
        title = f"qexp task {_phase_label(event.phase)}"
        template = _phase_template(event.phase)
        markdown = _card_markdown(event)
    return {
        "config": {"wide_screen_mode": True},
        "header": {"template": template, "title": {"tag": "plain_text", "content": title}},
        "elements": [{"tag": "markdown", "content": markdown}],
    }


def _phase_label(phase: Any) -> str:
    return {"succeeded": "succeeded", "failed": "failed", "cancelled": "cancelled"}.get(phase, str(phase))


def _phase_template(phase: Any) -> str:
    return {"succeeded": "green", "failed": "red", "cancelled": "orange"}.get(phase, "grey")


def _card_markdown(event: Any) -> str:
    return "\n".join(
        (
            f"- **Project ID**: `{_markdown_code(getattr(event, 'project_id', None))}`",
            f"- **Project**: `{_markdown_project(getattr(event, 'project', ''))}`",
            f"- **Task Name**: `{_markdown_code(getattr(event, 'task_name', None))}`",
            f"- **Task ID**: `{_markdown_code(event.task_id)}`",
            f"- **Attempt ID**: `{_markdown_code(event.attempt_id)}`",
            f"- **Reason**: `{_markdown_code(event.reason)}`",
            f"- **Exit Code**: `{_markdown_code(event.exit_code)}`",
            f"- **Execution Machine**: `{_markdown_code(event.execution_machine_name)}`",
            f"- **Notification Machine**: `{_markdown_code(event.dispatching_machine_name)}`",
            f"- **Start Time**: `{_markdown_code(getattr(event, 'execution_started_at', None))}`",
            f"- **Execution Duration**: `{_markdown_code(_duration_text(getattr(event, 'duration_ms', None)))}`",
            f"- **Notification Machine Time**: `{_markdown_code(event.finished_at)}`",
        )
    )


def _markdown_project(value: Any) -> str:
    text = _markdown_code(value)
    if len(text) <= 120:
        return text
    return "..." + text[-117:]


def _duration_text(duration_ms: Any) -> str | None:
    if not isinstance(duration_ms, int):
        return None
    return f"{duration_ms / 1000:.3f}s"


def _markdown_code(value: Any) -> str:
    if value is None:
        return "(not recorded)"
    text = str(value)
    if not text.strip():
        return "(not recorded)"
    return text.replace("\\", "\\\\").replace("`", "\\`").replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t")
