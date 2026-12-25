"""Three-state process and process-group probes delegating to ``storage.os_env``.

Pure runner leaf: imports only stdlib, L0 ``kernel/``, L0 ``storage/``, and
``.errors`` (zero ``machine/`` imports).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import StrEnum

from ..kernel import BootId, HostId, LaunchClaimant, ProcessIdentity, ReasonRef, ValidationError, require_strict_int
from ..storage.errors import OsProbeError, StorageConfigurationError
from ..storage.os_env import (
    ExactProcessStatus,
    current_process_scope,
    observe_exact_process,
    observe_exact_process_group,
    observe_process_group_presence,
    observe_process_identity,
)
from .errors import ExecutionError, ExecutionReasonCode

_GROUP_LIVE_WITHOUT_LEADER_REASON = "group_member_alive_without_leader"
_GROUP_ONLY_ZOMBIE_MEMBERS_REASON = "only_zombie_group_members"


class ProbeVerdict(StrEnum):
    """Fail-closed three-state verdict for process and process-group liveness."""

    ALIVE = "alive"
    ABSENT = "absent"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class ProcessProbeResult:
    """Mapped execution-domain outcome of an exact OS identity probe."""

    verdict: ProbeVerdict
    reason: ReasonRef | None
    exact_state: str
    detail: str = ""

    def __post_init__(self) -> None:
        if type(self.verdict) is not ProbeVerdict:
            raise ValidationError(
                "type_mismatch", f"verdict must be a ProbeVerdict, got {type(self.verdict).__name__}."
            )
        if self.verdict is ProbeVerdict.ALIVE:
            if self.reason is not None:
                raise ValidationError("invalid_probe_result", "ALIVE ProcessProbeResult must have reason=None.")
        elif type(self.reason) is not ReasonRef:
            raise ValidationError(
                "invalid_probe_result", f"{self.verdict.value} ProcessProbeResult requires ReasonRef."
            )
        if type(self.exact_state) is not str or not self.exact_state:
            raise ValidationError("invalid_probe_result", "exact_state must be a non-empty string.")
        if type(self.detail) is not str:
            raise ValidationError("invalid_probe_result", "detail must be a string.")


def _map_unknown_reason(detail: str) -> ReasonRef:
    if detail.startswith("host_id_probe_failed") or detail == "invalid_expected_host_id":
        return ExecutionReasonCode.HOST_UNREADABLE.to_ref()
    if detail.startswith("pid_ns_probe_failed") or detail == "invalid_expected_pid_ns_inode":
        return ExecutionReasonCode.PID_NS_UNREADABLE.to_ref()
    if detail.startswith("boot_id_probe_failed") or detail == "invalid_expected_boot_id":
        return ExecutionReasonCode.BOOT_ID_UNREADABLE.to_ref()
    if detail == "invalid_identity":
        return ExecutionReasonCode.IDENTITY_MISMATCH.to_ref()
    return ExecutionReasonCode.PROBE_UNKNOWN.to_ref()


def _map_scope_or_unknown(status: ExactProcessStatus) -> ProcessProbeResult | None:
    detail = status.reason or ""
    if status.state == "foreign_host":
        return ProcessProbeResult(
            verdict=ProbeVerdict.UNKNOWN,
            reason=ExecutionReasonCode.HOST_MISMATCH.to_ref(),
            exact_state=status.state,
            detail=detail,
        )
    if status.state == "foreign_namespace":
        return ProcessProbeResult(
            verdict=ProbeVerdict.UNKNOWN,
            reason=ExecutionReasonCode.PID_NS_MISMATCH.to_ref(),
            exact_state=status.state,
            detail=detail,
        )
    if status.state == "rebooted":
        return ProcessProbeResult(
            verdict=ProbeVerdict.ABSENT,
            reason=ExecutionReasonCode.REBOOTED_SAME_HOST.to_ref(),
            exact_state=status.state,
            detail=detail,
        )
    if status.state == "unknown":
        return ProcessProbeResult(
            verdict=ProbeVerdict.UNKNOWN,
            reason=_map_unknown_reason(detail),
            exact_state=status.state,
            detail=detail,
        )
    return None


def current_process_identity_parts() -> tuple[HostId, BootId, int, int, int]:
    """Return ``(host_id, boot_id, pid_ns, pid, start_ticks)`` for the current process."""
    try:
        scope = current_process_scope()
    except (OsProbeError, StorageConfigurationError) as exc:
        raise ExecutionError(
            ExecutionReasonCode.PROBE_UNKNOWN.value,
            f"failed to collect current process scope: {exc}",
            reason=ExecutionReasonCode.PROBE_UNKNOWN.to_ref(),
        ) from exc

    pid = os.getpid()
    observed = observe_process_identity(pid)
    if observed.state != "present" or observed.stat is None:
        raise ExecutionError(
            ExecutionReasonCode.PROBE_UNKNOWN.value,
            f"failed to observe current process identity for pid={pid}: {observed.state} ({observed.reason})",
            reason=ExecutionReasonCode.PROBE_UNKNOWN.to_ref(),
        )
    return (
        HostId(scope.host_id),
        BootId(scope.boot_id),
        scope.pid_ns_inode,
        pid,
        observed.stat.start_time_ticks,
    )


def probe_wrapper_process(
    *,
    host_id: HostId,
    boot_id: BootId,
    pid_ns: int,
    pid: int,
    start_ticks: int,
) -> ProcessProbeResult:
    """Probe a single wrapper/runner process by full host, boot, pid-ns, PID, and start ticks."""
    if type(host_id) is not HostId:
        raise ValidationError("type_mismatch", f"host_id must be a HostId, got {type(host_id).__name__}.")
    if type(boot_id) is not BootId:
        raise ValidationError("type_mismatch", f"boot_id must be a BootId, got {type(boot_id).__name__}.")
    require_strict_int(pid_ns, "pid_ns", min_value=1)
    require_strict_int(pid, "pid", min_value=1)
    require_strict_int(start_ticks, "start_ticks", min_value=0)

    status = observe_exact_process(
        pid,
        start_ticks,
        expected_boot_id=boot_id.value,
        expected_pid_ns_inode=pid_ns,
        expected_host_id=host_id.value,
    )
    mapped = _map_scope_or_unknown(status)
    if mapped is not None:
        return mapped

    detail = status.reason or ""
    if status.state == "alive":
        return ProcessProbeResult(verdict=ProbeVerdict.ALIVE, reason=None, exact_state=status.state, detail=detail)
    if status.state == "exited_absent":
        return ProcessProbeResult(
            verdict=ProbeVerdict.ABSENT,
            reason=ExecutionReasonCode.PROCESS_ABSENT.to_ref(),
            exact_state=status.state,
            detail=detail,
        )
    if status.state == "exited_zombie":
        return ProcessProbeResult(
            verdict=ProbeVerdict.ABSENT,
            reason=ExecutionReasonCode.PROCESS_ZOMBIE.to_ref(),
            exact_state=status.state,
            detail=detail,
        )
    if status.state == "exited_reused":
        return ProcessProbeResult(
            verdict=ProbeVerdict.ABSENT,
            reason=ExecutionReasonCode.PROCESS_REUSED.to_ref(),
            exact_state=status.state,
            detail=detail,
        )
    return ProcessProbeResult(
        verdict=ProbeVerdict.UNKNOWN,
        reason=ExecutionReasonCode.PROBE_UNKNOWN.to_ref(),
        exact_state=status.state,
        detail=detail,
    )


def probe_claimant_process(claimant: LaunchClaimant) -> ProcessProbeResult:
    """Probe the wrapper process identified by a 13-field ``LaunchClaimant``."""
    if type(claimant) is not LaunchClaimant:
        raise ValidationError(
            "type_mismatch",
            f"claimant must be a LaunchClaimant, got {type(claimant).__name__}.",
        )
    return probe_wrapper_process(
        host_id=claimant.host_id,
        boot_id=claimant.boot_id,
        pid_ns=claimant.pid_ns,
        pid=claimant.wrapper_pid,
        start_ticks=claimant.wrapper_start_ticks,
    )


def probe_process_group(identity: ProcessIdentity) -> ProcessProbeResult:
    """Probe a guardian process group fail-closed against reuse and reaped-leader orphans."""
    if type(identity) is not ProcessIdentity:
        raise ValidationError(
            "type_mismatch",
            f"identity must be a ProcessIdentity, got {type(identity).__name__}.",
        )

    status = observe_exact_process_group(
        identity.process_group_id,
        identity.process_group_start_ticks,
        expected_boot_id=identity.boot_id.value,
        expected_pid_ns_inode=identity.pid_ns,
        expected_host_id=identity.host_id.value,
    )
    mapped = _map_scope_or_unknown(status)
    if mapped is not None:
        return mapped

    detail = status.reason or ""
    if status.state == "alive":
        if detail == _GROUP_LIVE_WITHOUT_LEADER_REASON:
            return ProcessProbeResult(
                verdict=ProbeVerdict.UNKNOWN,
                reason=ExecutionReasonCode.LEADER_REAPED_MEMBERS_ALIVE.to_ref(),
                exact_state=status.state,
                detail=detail,
            )
        return ProcessProbeResult(verdict=ProbeVerdict.ALIVE, reason=None, exact_state=status.state, detail=detail)

    if status.state == "exited_absent":
        return ProcessProbeResult(
            verdict=ProbeVerdict.ABSENT,
            reason=ExecutionReasonCode.PROCESS_ABSENT.to_ref(),
            exact_state=status.state,
            detail=detail,
        )

    if status.state == "exited_reused":
        presence = observe_process_group_presence(identity.process_group_id)
        if presence.state == "absent":
            return ProcessProbeResult(
                verdict=ProbeVerdict.ABSENT,
                reason=ExecutionReasonCode.PROCESS_REUSED.to_ref(),
                exact_state=status.state,
                detail=detail,
            )
        if presence.state == "present":
            return ProcessProbeResult(
                verdict=ProbeVerdict.UNKNOWN,
                reason=ExecutionReasonCode.IDENTITY_MISMATCH.to_ref(),
                exact_state=status.state,
                detail="group_present_with_mismatched_leader_ticks",
            )
        return ProcessProbeResult(
            verdict=ProbeVerdict.UNKNOWN,
            reason=ExecutionReasonCode.PROBE_UNKNOWN.to_ref(),
            exact_state=status.state,
            detail=presence.reason or detail,
        )

    if status.state == "exited_zombie":
        # Reaped leader with zombie members still holding pgid stays fail-closed.
        if status.stat is None or detail == _GROUP_ONLY_ZOMBIE_MEMBERS_REASON:
            return ProcessProbeResult(
                verdict=ProbeVerdict.UNKNOWN,
                reason=ExecutionReasonCode.LEADER_REAPED_MEMBERS_ALIVE.to_ref(),
                exact_state=status.state,
                detail=detail,
            )
        return ProcessProbeResult(
            verdict=ProbeVerdict.ABSENT,
            reason=ExecutionReasonCode.PROCESS_ZOMBIE.to_ref(),
            exact_state=status.state,
            detail=detail,
        )

    return ProcessProbeResult(
        verdict=ProbeVerdict.UNKNOWN,
        reason=ExecutionReasonCode.PROBE_UNKNOWN.to_ref(),
        exact_state=status.state,
        detail=detail,
    )


def probe_termination_identity(identity: ProcessIdentity) -> ProcessProbeResult:
    """Verify both guardian process group and wrapper process identity before signaling."""
    if type(identity) is not ProcessIdentity:
        raise ValidationError(
            "type_mismatch",
            f"identity must be a ProcessIdentity, got {type(identity).__name__}.",
        )
    if identity.wrapper_pid is None or identity.wrapper_start_ticks is None:
        return ProcessProbeResult(
            verdict=ProbeVerdict.UNKNOWN,
            reason=ExecutionReasonCode.IDENTITY_MISMATCH.to_ref(),
            exact_state="wrapper_identity_missing",
            detail="wrapper_pid and wrapper_start_ticks are required before signaling",
        )
    group_probe = probe_process_group(identity)
    if group_probe.verdict is not ProbeVerdict.ALIVE:
        return group_probe
    wrapper_probe = probe_wrapper_process(
        host_id=identity.host_id,
        boot_id=identity.boot_id,
        pid_ns=identity.pid_ns,
        pid=identity.wrapper_pid,
        start_ticks=identity.wrapper_start_ticks,
    )
    if wrapper_probe.verdict is not ProbeVerdict.ALIVE:
        return ProcessProbeResult(
            verdict=ProbeVerdict.UNKNOWN,
            reason=wrapper_probe.reason or ExecutionReasonCode.IDENTITY_MISMATCH.to_ref(),
            exact_state=wrapper_probe.exact_state,
            detail=f"wrapper_{wrapper_probe.detail}" if wrapper_probe.detail else "wrapper_unverified",
        )
    return group_probe


__all__ = (
    "ProbeVerdict",
    "ProcessProbeResult",
    "current_process_identity_parts",
    "probe_claimant_process",
    "probe_process_group",
    "probe_termination_identity",
    "probe_wrapper_process",
)
