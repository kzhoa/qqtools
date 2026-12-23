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

from ...kernel import BootId, InstanceId, ReasonRef, ValidationError, require_finite_float, require_strict_int
from ...storage.errors import InvalidFileTypeError, RecordSizeError, StrictJsonError
from ...storage.store import open_directory_nofollow, read_json_limited_at
from .faults import FAULTS_MAX_BYTES, AgentReasonCode, agent_reason
from .instance import INSTANCE_MAX_BYTES

HEALTH_SCHEMA_VERSION: Final[int] = 2
HEALTH_MAX_BYTES: Final[int] = 65_536

DIAGNOSTICS_DIR_NAME: Final[str] = "diagnostics"
INSTANCE_FILENAME: Final[str] = "instance.json"
HEALTH_FILENAME: Final[str] = "control-plane-health.json"
FAULTS_FILENAME: Final[str] = "faults.json"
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
    """Read-only combined snapshot across the three atomic telemetry files."""

    instance: Mapping[str, Any] | None
    health: Mapping[str, Any] | None
    faults: Mapping[str, Any] | None
    telemetry_coverage: TelemetryCoverage
    progress_evidence_stale: bool
    summary_health_state: SummaryHealthState
    reasons: tuple[ReasonRef, ...]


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
    expected_instance_id: InstanceId | None,
) -> bool:
    if expected_instance_id is not None and health.get("instance_id") != expected_instance_id.value:
        return False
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
        now_mono: float | None = None,
    ) -> TelemetrySnapshotView:
        """Read and cross-check ``instance.json``, ``control-plane-health.json``, and ``faults.json``."""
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
                health, health_corrupt = self._read_file(
                    dir_fd,
                    HEALTH_FILENAME,
                    max_bytes=HEALTH_MAX_BYTES,
                    record_type="control_plane_health",
                )
                faults, faults_corrupt = self._read_file(
                    dir_fd,
                    FAULTS_FILENAME,
                    max_bytes=FAULTS_MAX_BYTES,
                    record_type="agent_faults",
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

        any_corrupt = instance_corrupt or health_corrupt or faults_corrupt
        coverage = self._compute_coverage(
            instance=instance,
            health=health,
            faults=faults,
            expected_instance_id=expected_instance_id,
            any_corrupt=any_corrupt,
        )

        reasons: list[ReasonRef] = []
        progress_evidence_stale = False
        if (
            verified_process is not None
            and health is not None
            and _matches_verified_process(health, verified_process, expected_instance_id)
        ):
            stale_after = _effective_stale_after(health)
            reactor = health.get("reactor")
            last_completed_mono = reactor.get("last_completed_mono") if isinstance(reactor, Mapping) else None
            if stale_after is not None and _is_finite_number(last_completed_mono):
                if (observed_now - float(last_completed_mono)) > stale_after:  # type: ignore[arg-type]
                    progress_evidence_stale = True
                    reasons.append(agent_reason(AgentReasonCode.PROGRESS_EVIDENCE_STALE))

        faults_overflow = False
        faults_incomplete = False
        has_active_faults = False
        if faults is not None:
            overflow_val = faults.get("overflow_count")
            faults_overflow = type(overflow_val) is int and overflow_val > 0
            faults_incomplete = faults.get("coverage") != "complete"
            active_list = faults.get("active")
            if isinstance(active_list, list) and active_list:
                has_active_faults = True
                seen_codes: set[str] = {r.code for r in reasons}
                for entry in active_list:
                    if not isinstance(entry, Mapping):
                        continue
                    raw_code = entry.get("code")
                    if raw_code is None:
                        identity = entry.get("identity")
                        if isinstance(identity, Mapping):
                            raw_code = identity.get("reason_code")
                    if type(raw_code) is str and raw_code not in seen_codes:
                        known = _REASON_BY_VALUE.get(raw_code)
                        if known is not None:
                            reasons.append(agent_reason(known))
                            seen_codes.add(raw_code)

        summary_state = self._compute_summary_state(
            health=health,
            telemetry_coverage=coverage,
            progress_evidence_stale=progress_evidence_stale,
            faults_overflow=faults_overflow,
            faults_incomplete=faults_incomplete,
            has_active_faults=has_active_faults,
        )

        return TelemetrySnapshotView(
            instance=instance,
            health=health,
            faults=faults,
            telemetry_coverage=coverage,
            progress_evidence_stale=progress_evidence_stale,
            summary_health_state=summary_state,
            reasons=tuple(reasons),
        )

    @staticmethod
    def _compute_coverage(
        *,
        instance: Mapping[str, Any] | None,
        health: Mapping[str, Any] | None,
        faults: Mapping[str, Any] | None,
        expected_instance_id: InstanceId | None,
        any_corrupt: bool,
    ) -> TelemetryCoverage:
        if health is None and faults is None:
            return "partial" if instance is not None else "unavailable"
        if health is None or faults is None or any_corrupt:
            return "partial"

        health_seq = health.get("sample_seq")
        faults_seq = faults.get("sample_seq")
        if type(health_seq) is not int or type(faults_seq) is not int or health_seq != faults_seq:
            return "partial"

        health_inst = health.get("instance_id")
        faults_inst = faults.get("instance_id")
        if type(health_inst) is not str or type(faults_inst) is not str or health_inst != faults_inst:
            return "partial"

        if expected_instance_id is not None and health_inst != expected_instance_id.value:
            return "partial"

        if instance is not None and instance.get("instance_id") != health_inst:
            return "partial"

        return "complete"

    @staticmethod
    def _compute_summary_state(
        *,
        health: Mapping[str, Any] | None,
        telemetry_coverage: TelemetryCoverage,
        progress_evidence_stale: bool,
        faults_overflow: bool,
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

        if faults_overflow or faults_incomplete:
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
    "FAULTS_FILENAME",
    "HEALTH_FILENAME",
    "HEALTH_MAX_BYTES",
    "HEALTH_SCHEMA_VERSION",
    "INSTANCE_FILENAME",
    "LaneHealthState",
    "SummaryHealthState",
    "TelemetryCoverage",
    "TelemetryReader",
    "TelemetrySnapshotView",
    "VerifiedProcessIdentity",
    "classify_lane_health",
)
