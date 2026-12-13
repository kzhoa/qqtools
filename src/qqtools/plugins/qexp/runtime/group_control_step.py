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


MAX_COVERAGE_WAIT_RETRIES = 20
_COVERAGE_STALL_REASONS = frozenset({"membership_coverage_pending", "membership_coverage_busy"})


@dataclass
class GroupControlStep:
    descriptor: dict[str, Any]
    due: bool
    runnable: bool = False
    coverage_prefix: int | None = None
    coverage_high_watermark: int | None = None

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

    def _next_coverage_wait_retries(self) -> int:
        failure = self.descriptor.get("failure")
        if not (isinstance(failure, dict) and failure.get("code") in _COVERAGE_STALL_REASONS):
            return 1
        cursor = self.descriptor["cursor"]
        prior = cursor.get("coverage_wait_retries")
        if type(prior) is int and prior >= 0:
            return prior + 1
        return 2

    def _coverage_stall_proof(self, reason: str, coverage_wait_retries: int) -> dict[str, Any]:
        proof: dict[str, Any] = {
            "code": "membership_coverage_stalled",
            "source_reason": reason,
            "retry_count": self.descriptor["retry_count"] + 1,
            "coverage_wait_retries": coverage_wait_retries,
        }
        if self.coverage_prefix is not None:
            proof["coverage_prefix"] = self.coverage_prefix
        if self.coverage_high_watermark is not None:
            proof["high_watermark"] = self.coverage_high_watermark
        return proof

    def is_coverage_stalled(self, operation: dict, *, retire_blocked: bool) -> bool:
        if not retire_blocked or self.runnable:
            return False
        control = operation["group_control"]
        if control.get("state") != "converging":
            return False
        reason = control.get("blocked_reason")
        if reason not in _COVERAGE_STALL_REASONS:
            return False
        record = self.descriptor
        if not self.due and record["state"] == "waiting":
            return False
        meta = operation.get("meta", {})
        revision = meta.get("group_effect_revision", 0)
        cursor = record["cursor"]
        accounted = cursor.get("group_effect_revision", 0)
        if revision > accounted or meta.get("group_service_revision", 0) > accounted:
            return False
        if self.coverage_prefix is not None:
            prior_prefix = cursor.get("coverage_prefix", 0)
            if type(prior_prefix) is int and self.coverage_prefix > prior_prefix:
                return False
        return self._next_coverage_wait_retries() >= MAX_COVERAGE_WAIT_RETRIES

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
            blocked_reason = control.get("blocked_reason") or "group_control_blocked"
            extra: dict[str, Any] = {}
            if blocked_reason == "membership_coverage_stalled":
                coverage_wait_retries = self._next_coverage_wait_retries()
                prior_failure = record.get("failure")
                source_reason = (
                    prior_failure.get("code")
                    if isinstance(prior_failure, dict) and prior_failure.get("code") in _COVERAGE_STALL_REASONS
                    else "membership_coverage_pending"
                )
                proof = self._coverage_stall_proof(source_reason, coverage_wait_retries)
                extra["retry_count"] = record["retry_count"] + 1
                extra["failure"] = {"code": blocked_reason, "phase": record["phase"], "type": "Intervention"}
            else:
                proof = {"code": blocked_reason}
            update_work(
                cfg,
                **key,
                state="intervention",
                expected_revision=record["progress_revision"],
                retirement_proof=proof,
                cursor={**cursor, "group_effect_revision": revision},
                meaningful_progress=blocked_reason != "membership_coverage_stalled",
                publish_activation=False,
                **extra,
            )
            return
        next_cursor = {**cursor, "group_effect_revision": revision}
        coverage_progressed = False
        if runnable:
            if not progress and record["state"] in {"running", "pending"}:
                return
            next_cursor.pop("coverage_prefix", None)
            next_cursor.pop("coverage_wait_retries", None)
            state, due_at, retry, failure = "running", utc_now(), 0, None
        else:
            if not progress and record["state"] == "waiting" and not self.due:
                return
            reason = control.get("blocked_reason") or "group_control_no_progress"
            if reason in _COVERAGE_STALL_REASONS and self.coverage_prefix is not None:
                prior_prefix = cursor.get("coverage_prefix", 0)
                if type(prior_prefix) is int and self.coverage_prefix > prior_prefix:
                    coverage_progressed = True
                    next_cursor["coverage_prefix"] = self.coverage_prefix
            else:
                next_cursor.pop("coverage_prefix", None)
            effective_progress = progress or coverage_progressed
            if reason in _COVERAGE_STALL_REASONS and not effective_progress:
                coverage_wait_retries = self._next_coverage_wait_retries()
                if (
                    retire_blocked
                    and control.get("state") == "converging"
                    and coverage_wait_retries >= MAX_COVERAGE_WAIT_RETRIES
                ):
                    proof = self._coverage_stall_proof(reason, coverage_wait_retries)
                    update_work(
                        cfg,
                        **key,
                        state="intervention",
                        retry_count=record["retry_count"] + 1,
                        failure={
                            "code": "membership_coverage_stalled",
                            "phase": record["phase"],
                            "type": "Intervention",
                        },
                        retirement_proof=proof,
                        cursor=next_cursor,
                        meaningful_progress=False,
                        expected_revision=record["progress_revision"],
                        publish_activation=False,
                    )
                    return
                if coverage_wait_retries >= 2:
                    next_cursor["coverage_wait_retries"] = coverage_wait_retries
                else:
                    next_cursor.pop("coverage_wait_retries", None)
            else:
                next_cursor.pop("coverage_wait_retries", None)
            state = "waiting"
            due_at, retry, failure = next_descriptor_retry(
                {**record, "retry_count": 0} if effective_progress else record, reason
            )
            if effective_progress:
                retry, failure = 0, None
        update_work(
            cfg,
            **key,
            state=state,
            due_at=due_at,
            retry_count=retry,
            failure=failure,
            cursor=next_cursor,
            meaningful_progress=progress or coverage_progressed,
            progress_at=meta.get("group_effect_at") if progress else None,
            expected_revision=record["progress_revision"],
            publish_activation=progress or runnable,
        )
