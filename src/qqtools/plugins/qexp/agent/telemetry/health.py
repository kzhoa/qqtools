"""Lane health classification and zero-lock, read-only ``TelemetryReader``.

Pure L0 leaf: imports only stdlib + ``kernel`` + ``storage``.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

from ...kernel import (
    BootId,
    InstanceId,
    ReasonRef,
    RuntimeId,
    ValidationError,
    require_finite_float,
    require_strict_int,
)
from ...storage.errors import InvalidFileTypeError, RecordSizeError, StrictJsonError
from ...storage.store import open_directory_nofollow, read_json_limited_at
from .faults import FAULTS_MAX_BYTES, AgentReasonCode, agent_reason
from .instance import INSTANCE_MAX_BYTES

TELEMETRY_SCHEMA_VERSION: Final[int] = 1
HEALTH_MAX_BYTES: Final[int] = 65_536

DIAGNOSTICS_DIR_NAME: Final[str] = "diagnostics"
INSTANCE_FILENAME: Final[str] = "instance.json"
TELEMETRY_FILENAME: Final[str] = "telemetry.json"
TELEMETRY_MAX_BYTES: Final[int] = HEALTH_MAX_BYTES + FAULTS_MAX_BYTES + 1024
CLOCK_DOMAIN_MONOTONIC: Final[str] = "CLOCK_MONOTONIC"

LaneHealthState = Literal["healthy", "retrying", "degraded", "stalled", "stopped", "unknown"]
SummaryHealthState = Literal["healthy", "retrying", "degraded", "stalled", "stopped", "incomplete", "unknown"]
TelemetryCoverage = Literal["complete", "partial", "unavailable"]

_LANE_STATES: frozenset[str] = frozenset({"healthy", "retrying", "degraded", "stalled", "stopped", "unknown"})
_REASON_BY_VALUE: dict[str, AgentReasonCode] = {code.value: code for code in AgentReasonCode}


def _optional_finite_float(value: object, name: str) -> float | None:
    if value is None:
        return None
    return require_finite_float(value, name)


def classify_lane_health(
    *,
    cycle_sequence: int,
    consecutive_failures: int,
    now_mono: float,
    stale_after_seconds: float,
    active_started_mono: float | None = None,
    last_completed_mono: float | None = None,
    last_success_mono: float | None = None,
    failure_started_mono: float | None = None,
    process_alive: bool | None = None,
) -> LaneHealthState:
    """Single source of truth classifying a telemetry lane's health state.

    Shared by writer-side health tracking and reader-side status views to
    prevent drift.
    """
    require_strict_int(cycle_sequence, "cycle_sequence", min_value=0)
    require_strict_int(consecutive_failures, "consecutive_failures", min_value=0)
    now_val = require_finite_float(now_mono, "now_mono")
    stale_val = require_finite_float(stale_after_seconds, "stale_after_seconds")
    if stale_val <= 0.0:
        raise ValidationError(
            "invalid_stale_after_seconds",
            f"stale_after_seconds must be > 0, got {stale_after_seconds!r}",
        )
    active_val = _optional_finite_float(active_started_mono, "active_started_mono")
    completed_val = _optional_finite_float(last_completed_mono, "last_completed_mono")
    success_val = _optional_finite_float(last_success_mono, "last_success_mono")
    failure_val = _optional_finite_float(failure_started_mono, "failure_started_mono")

    if process_alive is False:
        return "stopped"
    if process_alive is not None and type(process_alive) is not bool:
        raise ValidationError("invalid_process_alive", f"process_alive must be bool | None, got {process_alive!r}")

    if active_val is not None and (now_val - active_val) > stale_val:
        return "stalled"
    if completed_val is not None and (now_val - completed_val) > stale_val:
        return "stalled"

    if consecutive_failures > 0:
        if failure_val is not None and (now_val - failure_val) > stale_val:
            return "degraded"
        if success_val is not None and (now_val - success_val) > stale_val:
            return "degraded"
        return "retrying"

    if cycle_sequence == 0 or (completed_val is None and success_val is None):
        return "unknown"

    return "healthy"


@dataclass(frozen=True, slots=True)
class VerifiedProcessIdentity:
    """Caller-verified live process identity matched before assessing monotonic staleness."""

    boot_id: BootId
    pid: int
    start_ticks: int

    def __post_init__(self) -> None:
        if not isinstance(self.boot_id, BootId):
            raise ValidationError("invalid_boot_id", f"Expected BootId, got {type(self.boot_id).__name__}")
        require_strict_int(self.pid, "pid", min_value=1)
        require_strict_int(self.start_ticks, "start_ticks", min_value=0)


@dataclass(frozen=True, slots=True)
class TelemetrySnapshotView:
    """Read-only combined snapshot across the lifecycle record and atomic sample."""

    instance: Mapping[str, Any] | None
    health: Mapping[str, Any] | None
    faults: Mapping[str, Any] | None
    telemetry_coverage: TelemetryCoverage
    progress_evidence_stale: bool
    summary_health_state: SummaryHealthState
    reasons: tuple[ReasonRef, ...]
    sample_seq: int | None = None


def _is_finite_number(value: object) -> bool:
    if type(value) is bool:
        return False
    if type(value) not in (int, float):
        return False
    return math.isfinite(float(value))


def _effective_stale_after(health: Mapping[str, Any]) -> float | None:
    explicit = health.get("effective_stale_after_seconds")
    if _is_finite_number(explicit):
        val = float(explicit)  # type: ignore[arg-type]
        if val > 0.0:
            return val
    interval = health.get("interval_seconds")
    if _is_finite_number(interval):
        val = float(interval)  # type: ignore[arg-type]
        if val > 0.0:
            return 3.0 * val
    return None


def _matches_verified_process(
    health: Mapping[str, Any],
    verified_process: VerifiedProcessIdentity,
) -> bool:
    process = health.get("process")
    if not isinstance(process, Mapping):
        return False
    if process.get("boot_id") != verified_process.boot_id.value:
        return False
    pid = process.get("pid")
    start_ticks = process.get("start_ticks")
    if type(pid) is not int or pid != verified_process.pid:
        return False
    if type(start_ticks) is not int or start_ticks != verified_process.start_ticks:
        return False
    return process.get("clock_domain") == CLOCK_DOMAIN_MONOTONIC


def _health_section(value: Any, process: VerifiedProcessIdentity | None) -> dict[str, Any] | None:
    if not isinstance(value, dict) or type(value.get("state")) is not str or value["state"] not in _LANE_STATES:
        return None
    for key in ("heartbeat", "authority", "reactor"):
        lane = value.get(key)
        if not isinstance(lane, dict) or type(lane.get("state")) is not str or lane["state"] not in _LANE_STATES:
            return None
    if not _is_finite_number(value["reactor"].get("last_completed_mono")) or _effective_stale_after(value) is None:
        return None
    if process is not None and not _matches_verified_process(value, process):
        return None
    return value


def _fault_section(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict) or value.get("coverage") not in ("complete", "full_rescan_required"):
        return None
    if type(value.get("overflow_count")) is not int or value["overflow_count"] < 0:
        return None
    for key in ("active", "history_ring"):
        entries = value.get(key)
        if not isinstance(entries, list) or not all(isinstance(entry, dict) for entry in entries):
            return None
    return value


class TelemetryReader:
    """Zero-lock, zero-write, ``O_NOFOLLOW`` reader for ``diagnostics/*.json``."""

    def __init__(self, runtime_root: Path) -> None:
        self._runtime_root: Path = Path(runtime_root)
        self._diagnostics_dir: Path = self._runtime_root / DIAGNOSTICS_DIR_NAME

    def _read_file(
        self,
        dir_fd: int,
        filename: str,
        *,
        max_bytes: int,
        record_type: str,
    ) -> tuple[dict[str, Any] | None, bool]:
        """Return ``(payload_or_none, was_corrupt)``.

        Symlinks fail closed by propagating ``SymlinkRejectedError``.
        Missing files return ``(None, False)``.
        """
        try:
            payload = read_json_limited_at(
                dir_fd,
                filename,
                max_bytes=max_bytes,
                record_type=record_type,
            )
            return payload, False
        except FileNotFoundError:
            return None, False
        except (RecordSizeError, StrictJsonError, InvalidFileTypeError):
            return None, True

    def read_snapshot(
        self,
        *,
        verified_process: VerifiedProcessIdentity | None,
        expected_instance_id: InstanceId | None,
        expected_runtime_id: RuntimeId | None = None,
        now_mono: float | None = None,
    ) -> TelemetrySnapshotView:
        """Read lifecycle identity separately from the last published sample."""
        if now_mono is not None:
            observed_now = require_finite_float(now_mono, "now_mono")
        else:
            observed_now = time.monotonic()

        try:
            with open_directory_nofollow(self._diagnostics_dir) as dir_fd:
                instance, instance_corrupt = self._read_file(
                    dir_fd,
                    INSTANCE_FILENAME,
                    max_bytes=INSTANCE_MAX_BYTES,
                    record_type="agent_instance",
                )
                sample, _ = self._read_file(
                    dir_fd, TELEMETRY_FILENAME, max_bytes=TELEMETRY_MAX_BYTES, record_type="agent_telemetry"
                )
        except FileNotFoundError:
            return TelemetrySnapshotView(
                instance=None,
                health=None,
                faults=None,
                telemetry_coverage="unavailable",
                progress_evidence_stale=False,
                summary_health_state="unknown",
                reasons=(),
            )

        reasons: list[ReasonRef] = []
        health = faults = seq = None
        coverage: TelemetryCoverage = "partial" if instance is not None or sample is not None else "unavailable"
        progress_evidence_stale = False
        if sample is not None:
            iid, rid = sample.get("instance_id"), sample.get("runtime_id")
            if (
                sample.get("kind") != "agent_telemetry"
                or type(sample.get("schema_version")) is not int
                or sample["schema_version"] != TELEMETRY_SCHEMA_VERSION
                or type(sample.get("sample_seq")) is not int
                or sample["sample_seq"] < 1
                or not isinstance(iid, str)
                or not iid
                or not isinstance(rid, str)
                or not rid
            ):
                sample = None
            elif (
                (expected_instance_id is not None and iid != expected_instance_id.value)
                or (expected_runtime_id is not None and rid != expected_runtime_id.value)
                or (instance is not None and (instance.get("instance_id") != iid or instance.get("runtime_id") != rid))
            ):
                reasons.append(ReasonRef("agent", "telemetry_instance_mismatch"))
                sample = None

        if sample is not None:
            seq = sample["sample_seq"]
            health = _health_section(sample.get("health"), verified_process)
            faults = _fault_section(sample.get("faults"))
            if health is not None and faults is not None and not instance_corrupt:
                coverage = "complete"
            if health is not None and verified_process is not None:
                deadline = _effective_stale_after(health)
                if deadline is not None and observed_now - health["reactor"]["last_completed_mono"] > deadline:
                    progress_evidence_stale = True
                    reasons.append(agent_reason(AgentReasonCode.PROGRESS_EVIDENCE_STALE))

        active = faults["active"] if faults else ()
        seen_codes = {r.code for r in reasons}
        for entry in active:
            code = entry.get("code")
            if isinstance(code, str) and code not in seen_codes and code in _REASON_BY_VALUE:
                reasons.append(agent_reason(_REASON_BY_VALUE[code]))
                seen_codes.add(code)

        summary_state = self._compute_summary_state(
            health=health,
            telemetry_coverage=coverage,
            progress_evidence_stale=progress_evidence_stale,
            faults_incomplete=bool(faults and (faults["overflow_count"] or faults["coverage"] != "complete")),
            has_active_faults=bool(active),
        )

        return TelemetrySnapshotView(
            instance=instance,
            health=health,
            faults=faults,
            telemetry_coverage=coverage,
            progress_evidence_stale=progress_evidence_stale,
            summary_health_state=summary_state,
            reasons=tuple(reasons),
            sample_seq=seq,
        )

    @staticmethod
    def _compute_summary_state(
        *,
        health: Mapping[str, Any] | None,
        telemetry_coverage: TelemetryCoverage,
        progress_evidence_stale: bool,
        faults_incomplete: bool,
        has_active_faults: bool,
    ) -> SummaryHealthState:
        if telemetry_coverage == "unavailable":
            return "unknown"

        raw_state = health.get("state") if health is not None else None
        base_state: SummaryHealthState = (
            raw_state  # type: ignore[assignment]
            if type(raw_state) is str and raw_state in _LANE_STATES
            else "unknown"
        )

        if faults_incomplete:
            if base_state in ("healthy", "unknown"):
                return "incomplete"
            return base_state

        if progress_evidence_stale and base_state == "healthy":
            return "degraded"

        if has_active_faults and base_state == "healthy":
            return "degraded"

        if telemetry_coverage == "partial" and base_state == "healthy":
            return "incomplete"

        return base_state


__all__ = (
    "CLOCK_DOMAIN_MONOTONIC",
    "DIAGNOSTICS_DIR_NAME",
    "TELEMETRY_FILENAME",
    "TELEMETRY_MAX_BYTES",
    "HEALTH_MAX_BYTES",
    "TELEMETRY_SCHEMA_VERSION",
    "INSTANCE_FILENAME",
    "LaneHealthState",
    "SummaryHealthState",
    "TelemetryCoverage",
    "TelemetryReader",
    "TelemetrySnapshotView",
    "VerifiedProcessIdentity",
    "classify_lane_health",
)
