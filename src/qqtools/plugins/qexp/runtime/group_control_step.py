"""Group-fenced admission and settlement of indexed control steps."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from .maintenance_outbox import activate_work, next_descriptor_retry, prepare_work, read_work, update_work
from .records import utc_now


def record_effect(operation: dict, *, request_service: bool = False) -> None:
    """Include this domain transition in the next atomic operation checkpoint."""
    meta = operation.setdefault("meta", {})
    meta["group_effect_revision"] = meta.get("group_effect_revision", 0) + 1
    meta["group_effect_at"] = utc_now()
    if request_service:
        meta["group_service_revision"] = meta["group_effect_revision"]


class GroupSettlementPending(RuntimeError):
    """Operation truth committed but its descriptor settlement was interrupted."""


@dataclass
class GroupControlStep:
    descriptor: dict[str, Any]
    due: bool
    runnable: bool = False

    @classmethod
    def admit(cls, cfg, operation: dict) -> GroupControlStep:
        operation_id = operation["group_control"]["operation_id"]
        key = dict(kind="group_cancel", target_id=operation_id, work_generation=operation_id)
        descriptor = read_work(cfg, **key)
        if descriptor is None:
            descriptor = prepare_work(cfg, **key, phase="operation", cursor={"operation_key": operation_id})
        if descriptor["state"] == "prepared":
            descriptor = activate_work(cfg, descriptor)
        if descriptor["state"] in {"completed", "intervention", "superseded"}:
            raise RuntimeError("terminal operation maintenance identity cannot be reopened.")
        return cls(descriptor, datetime.now(timezone.utc) >= datetime.fromisoformat(descriptor["due_at"]))

    def settle(self, cfg, operation: dict, *, retire_blocked: bool = False) -> None:
        try:
            self._settle(cfg, operation, retire_blocked=retire_blocked)
        except OSError as exc:
            raise GroupSettlementPending("Group control descriptor settlement requires replay") from exc

    def _settle(self, cfg, operation: dict, *, retire_blocked: bool) -> None:
        control = operation["group_control"]
        if control["state"] in {"completed", "superseded"}:
            return
        record = self.descriptor
        meta = operation.get("meta", {})
        revision = meta.get("group_effect_revision", 0)
        cursor = record["cursor"]
        accounted = cursor.get("group_effect_revision", 0)
        progress = revision > accounted
        runnable = self.runnable or meta.get("group_service_revision", 0) > accounted
        identity = record["identity"]
        key = {field: identity[field] for field in ("kind", "target_id", "work_generation")}
        if retire_blocked and control["state"] == "blocked" and not runnable:
            update_work(
                cfg,
                **key,
                state="intervention",
                expected_revision=record["progress_revision"],
                retirement_proof={"code": control.get("blocked_reason") or "group_control_blocked"},
                cursor={**cursor, "group_effect_revision": revision},
                meaningful_progress=True,
                publish_activation=False,
            )
            return
        if runnable:
            if not progress and record["state"] in {"running", "pending"}:
                return
            state, due_at, retry, failure = "running", utc_now(), 0, None
        else:
            if not progress and record["state"] == "waiting" and not self.due:
                return
            state = "waiting"
            reason = control.get("blocked_reason") or "group_control_no_progress"
            due_at, retry, failure = next_descriptor_retry({**record, "retry_count": 0} if progress else record, reason)
            if progress:
                retry, failure = 0, None
        update_work(
            cfg,
            **key,
            state=state,
            due_at=due_at,
            retry_count=retry,
            failure=failure,
            cursor={**cursor, "group_effect_revision": revision},
            meaningful_progress=progress,
            progress_at=meta.get("group_effect_at") if progress else None,
            expected_revision=record["progress_revision"],
            publish_activation=progress or runnable,
        )
