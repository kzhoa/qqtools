"""Strictly read-only Agent and Machine health queries (L4.3).

Invariants:
- ``inspect_machine_status`` reads LOCAL evidence only (never touches ``shared_root``)
  and consumes ``CapacityLedger.observe_preemptible_lease_readonly()`` structured
  ``ReasonRef`` plus ``machine.idle_config`` read-only projections.
- ``inspect_agent_status`` and ``inspect_diagnostics`` delegate single-point to
  ``agent.telemetry.TelemetryReader(runtime_root).read_snapshot(...)``.
- ``inspect_reservations`` uses ``CapacityLedger.observe_readonly()`` and
  non-creating ``CapacityLedger.read_census(blocking=False)``.
"""

from __future__ import annotations

import os
import shlex
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from ...kernel import BootId, InstanceId, ProofVerdict, ReasonRef, ValidationError, require_strict_int
from ...machine import (
    CPU_POLICY_MAX_BYTES,
    CapacityLedger,
    CpuLanePolicy,
    GpuPolicyError,
    GpuPolicyStore,
    GpuReservationContext,
    MachineConfigError,
    MachineConfigStore,
    MachineIdentity,
    MachineIdentityError,
    MachinePaths,
    MachineReasonCode,
    OccupancySnapshot,
    PreemptibleLeaseObservation,
    ProjectRegistry,
    RegistryError,
    assess_idle_job_capability,
    detect_legacy_idle_markers,
    load_idle_job_config_readonly,
    read_idle_job_status_readonly,
)
from ...machine.lifecycle import AgentLifecycleStore, LifecycleStateCorruptError
from ...machine.paths import DEFAULT_MACHINE_RUNTIME_ROOT
from ...machine.responsibilities import ResponsibilityTransitionError
from ...storage import (
    InvalidFileTypeError,
    IoBoundaryViolationError,
    LockOrderViolationError,
    MutationFenceError,
    OsProbeError,
    ReadOnlyViolationError,
    RecordSizeError,
    StrictJsonError,
    SymlinkRejectedError,
    os_env,
)
from .facade import QueryFacade
from .models import (
    AgentDiagnosticsView,
    AgentStatusView,
    CoverageEnvelope,
    CoverageState,
    HintAction,
    MachineStatusView,
    ObservationMeta,
    QueueIdleSummary,
    ReservationsView,
)

_LANE_KEYS: tuple[str, ...] = ("heartbeat", "authority", "reactor")
_GUARD_ERRORS = (ReadOnlyViolationError, IoBoundaryViolationError, LockOrderViolationError, MutationFenceError)
_LOCAL_READ_ERRORS = (InvalidFileTypeError, RecordSizeError, StrictJsonError, SymlinkRejectedError, OSError)
_DIAGNOSTIC_MODES: frozenset[str] = frozenset({"active", "history"})


def _read_lifecycle_and_identity(paths: MachinePaths, warnings: list[str]) -> tuple[Any, Any, Any, list[str]]:
    """Read local identity, config, and lifecycle records strictly read-only."""
    ident = config = lifecycle = None
    errors: list[str] = []
    for label, err_types, loader in (
        ("identity", (MachineIdentityError, *_LOCAL_READ_ERRORS), lambda: MachineIdentity(paths).load_readonly()),
        ("config", (MachineConfigError, *_LOCAL_READ_ERRORS), lambda: MachineConfigStore(paths).load_readonly()),
        (
            "lifecycle",
            (LifecycleStateCorruptError, *_LOCAL_READ_ERRORS),
            lambda: AgentLifecycleStore(paths).read_lifecycle_readonly(),
        ),
    ):
        try:
            value = loader()
            if label == "identity":
                ident = value
            elif label == "config":
                config = value
            else:
                lifecycle = value
        except _GUARD_ERRORS:
            raise
        except err_types as exc:
            errors.append(f"{label}_unreadable")
            warnings.append(f"{label}_unreadable: {exc}")
    return ident, config, lifecycle, errors


def _verify_live_owner(
    ident: Any,
    lifecycle: Any,
    verified_cls: type[Any],
    warnings: list[str],
) -> tuple[Any, bool | None, InstanceId | None]:
    """Verify ``lifecycle.owner`` liveness via ``os_env.observe_exact_process``."""
    owner = getattr(lifecycle, "owner", None) if lifecycle is not None else None
    if owner is None:
        return None, (False if lifecycle is not None else None), None
    expected_instance_id: InstanceId = owner.instance_id
    expected_host = ident.host_id.value if ident is not None else None
    try:
        status = os_env.observe_exact_process(
            owner.pid, owner.start_ticks, expected_boot_id=owner.boot_id.value, expected_host_id=expected_host
        )
    except _GUARD_ERRORS:
        raise
    except (OsProbeError, OSError, ValueError) as exc:
        warnings.append(f"process_probe_failed: {exc}")
        return None, None, expected_instance_id
    if status.state == "alive":
        return (
            verified_cls(boot_id=BootId(owner.boot_id.value), pid=owner.pid, start_ticks=owner.start_ticks),
            True,
            expected_instance_id,
        )
    return None, (None if status.state == "unknown" else False), expected_instance_id


def _load_telemetry_snapshot(
    facade: QueryFacade,
    paths: MachinePaths,
    *,
    verified_process: Any,
    expected_runtime_id: Any,
    expected_instance_id: InstanceId | None,
    now_mono: float | None,
    warnings: list[str],
) -> Any:
    """Single-point delegation to ``agent.telemetry.TelemetryReader.read_snapshot``."""
    try:
        return facade.telemetry_reader(paths.root).read_snapshot(
            verified_process=verified_process,
            expected_runtime_id=expected_runtime_id,
            expected_instance_id=expected_instance_id,
            now_mono=now_mono,
        )
    except _GUARD_ERRORS:
        raise
    except (*_LOCAL_READ_ERRORS, ValidationError) as exc:
        warnings.append(f"telemetry_unreadable: {exc}")
        return None


def _extract_fault_counters(snapshot: Any) -> tuple[int, int, bool]:
    """Extract ``(active_fault_count, overflow_count, full_rescan_required)``."""
    faults = snapshot.faults if snapshot is not None else None
    if not isinstance(faults, Mapping):
        return 0, 0, False
    active = faults.get("active")
    active_count = len(active) if isinstance(active, list) else 0
    raw_overflow = faults.get("overflow_count")
    overflow_count = raw_overflow if type(raw_overflow) is int and raw_overflow >= 0 else 0
    return active_count, overflow_count, (overflow_count > 0 or faults.get("coverage") == "full_rescan_required")


def _extract_lanes(snapshot: Any) -> dict[str, str]:
    """Extract persisted lane state strings from the health section without recomputing."""
    health = snapshot.health if snapshot is not None else None
    if not isinstance(health, Mapping):
        return {}
    out: dict[str, str] = {}
    for name in _LANE_KEYS:
        entry = health.get(name)
        if isinstance(entry, Mapping) and type(entry.get("state")) is str and entry["state"]:
            out[name] = entry["state"]
    return out


def _version_mismatch_hints(snapshot: Any) -> tuple[HintAction, ...]:
    inst = snapshot.instance if snapshot is not None else None
    if not isinstance(inst, Mapping):
        return ()
    raw_agent_ver = inst.get("agent_version") or inst.get("version")
    if type(raw_agent_ver) is not str or not raw_agent_ver.strip():
        return ()
    from qqtools.version import __version__ as cli_ver

    if raw_agent_ver.strip().lstrip("v") == cli_ver.strip().lstrip("v"):
        return ()
    return (
        HintAction(
            label=f"CLI is v{cli_ver.lstrip('v')} — run qexp agent restart to switch",
            command="qexp agent restart",
        ),
    )


def _snapshot_fields(snapshot: Any) -> tuple[str, str, bool, tuple[ReasonRef, ...]]:
    """Unpack common ``TelemetrySnapshotView`` fields without reinterpreting them."""
    if snapshot is None:
        return "unavailable", "unknown", False, ()
    return (
        snapshot.telemetry_coverage,
        snapshot.summary_health_state,
        bool(snapshot.progress_evidence_stale),
        tuple(snapshot.reasons),
    )


def _snapshot_instance_mismatch(snapshot: Any, lifecycle: Any) -> bool:
    """Return True when ``lifecycle.owner`` differs from any ``instance_id`` in ``snapshot``."""
    owner = getattr(lifecycle, "owner", None) if lifecycle is not None else None
    if owner is None or snapshot is None:
        return False
    if any(r.code == "telemetry_instance_mismatch" for r in snapshot.reasons):
        return True
    expected = owner.instance_id.value
    for section in (snapshot.instance, snapshot.health, snapshot.faults):
        if isinstance(section, Mapping):
            raw_id = section.get("instance_id")
            if type(raw_id) is str and raw_id and raw_id != expected:
                return True
    return False


def _extract_instance_metadata(snapshot: Any, lifecycle: Any) -> tuple[str | None, int | None, str | None, int | None]:
    instance = snapshot.instance if snapshot is not None else None
    owner = getattr(lifecycle, "owner", None) if lifecycle is not None else None
    instance_id = pid = boot_id = sample_seq = None
    if isinstance(instance, Mapping):
        raw_id = instance.get("instance_id")
        instance_id = raw_id if type(raw_id) is str and raw_id else None
        proc = instance.get("process")
        if isinstance(proc, Mapping):
            pid = proc["pid"] if type(proc.get("pid")) is int and proc["pid"] >= 1 else None
            boot_id = proc["boot_id"] if type(proc.get("boot_id")) is str and proc["boot_id"] else None
    sample_seq = snapshot.sample_seq if snapshot is not None else None
    if owner is not None:
        instance_id, pid, boot_id = owner.instance_id.value, owner.pid, owner.boot_id.value
    return instance_id, pid, boot_id, sample_seq


def _build_idle_summary(
    paths: MachinePaths,
    *,
    lease_obs: PreemptibleLeaseObservation,
    agent_live: bool,
    agent_mode: str | None,
    runtime_id: Any,
    instance_id: str | None,
    now: float | None,
    warnings: list[str],
) -> QueueIdleSummary:
    """Project Idle Job capability strictly from ``lease_obs`` and ``machine.idle_config``."""
    idle_cfg = None
    config_error: str | None = None
    try:
        idle_cfg = load_idle_job_config_readonly(paths)
    except _GUARD_ERRORS:
        raise
    except MachineConfigError as exc:
        config_error = exc.code
        warnings.append(f"idle_job_config_corrupt: {exc}")

    status_obs = read_idle_job_status_readonly(paths, agent_instance_id=instance_id, now=now)
    cap = assess_idle_job_capability(
        config=idle_cfg,
        lease_observation=lease_obs,
        status_observation=status_obs,
        agent_live=agent_live,
        config_error=config_error,
        legacy_markers=detect_legacy_idle_markers(paths),
        agent_mode=agent_mode,
        runtime_id=runtime_id,
        now=now,
    )
    blocking: list[ReasonRef] = [lease_obs.reason] if lease_obs.reason is not None else []
    if cap.status == "blocked" and cap.code:
        candidate = ReasonRef(namespace="machine", code=cap.code)
        if candidate not in blocking:
            blocking.append(candidate)
    slot = lease_obs.slot if lease_obs.present and lease_obs.valid else None
    lease = getattr(slot, "lease", None) if slot is not None else None
    return QueueIdleSummary(
        configured_enabled=idle_cfg.enabled if idle_cfg is not None else None,
        capability_status=cap.status,
        training_admission_impact=cap.training_admission_impact,
        lease_phase=str(lease.phase) if lease is not None else None,
        resolved_gpu_ids=tuple(cap.resolved_gpu_ids) if cap.resolved_gpu_ids is not None else (),
        blocking_reasons=tuple(blocking),
        advisory_state=status_obs.state.value if status_obs.valid and status_obs.state is not None else None,
        detail=cap.reason,
        reason=lease_obs.reason or (blocking[0] if blocking else None),
    )


def _read_gpu_policy_summary(
    paths: MachinePaths,
    *,
    reserved_gpu_ids: tuple[int, ...],
    discovery_context: GpuReservationContext | None,
    warnings: list[str],
) -> dict[str, Any]:
    store = GpuPolicyStore(paths)
    if discovery_context is not None:
        return store.show_readonly(discovery_context=discovery_context, reserved_gpu_ids=reserved_gpu_ids).to_dict()
    try:
        record = store.load_readonly()
    except _GUARD_ERRORS:
        raise
    except GpuPolicyError as exc:
        warnings.append(f"gpu_policy_unreadable: {exc}")
        return {"error": exc.code, "available": False}
    if not record.exists:
        return {"mode": record.mode, "source": "absent", "revision": None, "configured_gpu_ids": None}
    return record.to_dict()


def _read_cpu_policy_summary(facade: QueryFacade, paths: MachinePaths, warnings: list[str]) -> dict[str, Any]:
    try:
        raw = facade.store.read_json_limited(
            paths.cpu_policy_file, max_bytes=CPU_POLICY_MAX_BYTES, record_type="cpu_lane_policy"
        )
        policy = CpuLanePolicy.from_dict(raw)
    except _GUARD_ERRORS:
        raise
    except (FileNotFoundError, NotADirectoryError):
        return {"capacity": CpuLanePolicy().capacity, "revision": 1, "source": "default"}
    except (ResponsibilityTransitionError, ValidationError, *_LOCAL_READ_ERRORS) as exc:
        warnings.append(f"cpu_policy_unreadable: {exc}")
        return {"error": getattr(exc, "code", type(exc).__name__), "available": False}
    return {"capacity": policy.capacity, "revision": policy.revision.value, "source": "persisted"}


def _coverage_from_telemetry(
    facade: QueryFacade,
    snapshot: Any,
    *,
    overflow_count: int,
    full_rescan_required: bool,
    capacity_uncertain: bool = False,
    local_errors: list[str] | None = None,
) -> CoverageEnvelope:
    """Map ``TelemetrySnapshotView`` + local uncertainty into an honest ``CoverageEnvelope``."""
    kw = {"overflow_count": overflow_count, "full_rescan_required": full_rescan_required}
    if capacity_uncertain:
        return facade.unverified_coverage(MachineReasonCode.CAPACITY_UNCERTAIN.to_reason_ref(), **kw)
    if local_errors:
        return facade.unverified_coverage(ReasonRef("machine", local_errors[0]), **kw)
    if snapshot is None or snapshot.telemetry_coverage == "unavailable":
        return facade.unverified_coverage(ReasonRef("agent", "telemetry_unavailable"))
    if snapshot.telemetry_coverage == "partial":
        reason = snapshot.reasons[0] if snapshot.reasons else ReasonRef("agent", "telemetry_partial")
        return facade.incomplete_coverage(reason, state=CoverageState.PARTIAL, verdict=ProofVerdict.INCOMPLETE, **kw)
    if full_rescan_required or overflow_count > 0:
        reason = snapshot.reasons[0] if snapshot.reasons else ReasonRef("agent", "responsibility_census_overflow")
        return facade.incomplete_coverage(
            reason,
            state=CoverageState.INCOMPLETE,
            verdict=ProofVerdict.INCOMPLETE,
            overflow_count=overflow_count,
            full_rescan_required=True,
        )
    return facade.verified_coverage()


def _safe_observe_capacity(
    facade: QueryFacade,
    paths: MachinePaths,
    *,
    allow_volatile_for_test: bool,
    warnings: list[str],
) -> tuple[OccupancySnapshot | None, PreemptibleLeaseObservation]:
    try:
        return facade.capacity_observe_readonly(paths.root, allow_volatile_for_test=allow_volatile_for_test)
    except _GUARD_ERRORS:
        raise
    except (ResponsibilityTransitionError, *_LOCAL_READ_ERRORS) as exc:
        warnings.append(f"capacity_observe_failed: {exc}")
        return None, PreemptibleLeaseObservation(
            False, False, None, MachineReasonCode.CAPACITY_UNCERTAIN.to_reason_ref()
        )


def _build_local_context(
    facade: QueryFacade,
    runtime_root: Path | None,
    *,
    allow_volatile_for_test: bool,
    now_mono: float | None,
) -> tuple[MachinePaths, Any, Any, Any, Any, bool | None, InstanceId | None, list[str], list[str]]:
    from ...agent.telemetry import VerifiedProcessIdentity

    paths = facade.machine_paths(runtime_root, allow_volatile_for_test=allow_volatile_for_test)
    warnings: list[str] = []
    ident, config, lifecycle, local_errors = _read_lifecycle_and_identity(paths, warnings)
    verified_proc, agent_running, expected_instance_id = _verify_live_owner(
        ident, lifecycle, VerifiedProcessIdentity, warnings
    )
    snapshot = _load_telemetry_snapshot(
        facade,
        paths,
        verified_process=verified_proc,
        expected_runtime_id=ident.runtime_id if ident else None,
        expected_instance_id=expected_instance_id,
        now_mono=now_mono,
        warnings=warnings,
    )
    if (
        snapshot is not None
        and snapshot.progress_evidence_stale
        and not _snapshot_instance_mismatch(snapshot, lifecycle)
    ):
        warnings.append(
            "progress_evidence_stale: live agent process completed its last cycle beyond the stale window "
            "(advisory warning only; agent remains running)."
        )
    return paths, ident, config, lifecycle, snapshot, agent_running, expected_instance_id, local_errors, warnings


def _runtime_root_cli_prefix(runtime_root: str | Path | None) -> str:
    """Return `` --runtime-root <quoted>`` when ``runtime_root`` is non-empty and non-default."""
    if runtime_root is None:
        return ""
    raw = str(runtime_root).strip()
    if not raw:
        return ""
    resolved = os.path.normpath(os.path.expanduser(raw))
    default = os.path.normpath(os.path.expanduser(str(DEFAULT_MACHINE_RUNTIME_ROOT)))
    if resolved == default:
        return ""
    return f" --runtime-root {shlex.quote(raw)}"


def _assess_binding_name_mismatch(
    binding: Any,
    configured_machine_name: str | None,
    *,
    runtime_root: str | Path | None = None,
) -> dict[str, Any] | None:
    """Return structured mismatch info when a binding's frozen name differs from configured machine name."""
    if binding is None or not configured_machine_name:
        return None
    b_name = binding.machine_name.value if hasattr(binding.machine_name, "value") else str(binding.machine_name)
    if b_name == configured_machine_name:
        return None
    target = str(
        getattr(binding, "shared_root", None) or getattr(getattr(binding, "project_id", None), "value", "<project>")
    )
    q_target = shlex.quote(target)
    q_old = shlex.quote(b_name)
    effective_rt = runtime_root if runtime_root is not None else getattr(binding, "runtime_root", None)
    rt = _runtime_root_cli_prefix(effective_rt)
    return {
        "binding_machine_name": b_name,
        "configured_machine_name": configured_machine_name,
        "repair_options": (
            f"qexp{rt} agent name --set-to {q_old}",
            f"qexp{rt} project disable {q_target} && qexp{rt} project drain {q_target} && qexp{rt} project remove {q_target} && qexp{rt} project register {q_target}",
        ),
    }


def _read_local_roster(paths: MachinePaths, warnings: list[str]) -> tuple[bool, tuple[Any, ...]]:
    """Read local project registry strictly read-only, distinguishing unknown from empty."""
    try:
        reg = ProjectRegistry(paths).load_uncached()
    except _GUARD_ERRORS:
        raise
    except (RegistryError, *_LOCAL_READ_ERRORS) as exc:
        warnings.append(f"registry_unreadable: {exc}")
        return False, ()
    return True, tuple(reg.bindings)


def build_local_machine_assessment(
    *,
    local_errors: list[str],
    lifecycle_state: str | None,
    agent_running: bool | None,
    capacity_uncertain: bool,
    backpressure_active: bool,
    telemetry_coverage: str,
    summary_health: str,
    overflow_count: int,
    full_rescan: bool,
    roster_known: bool,
    bindings: tuple[Any, ...],
    idle_summary: QueueIdleSummary,
) -> dict[str, Any]:
    """Build the shared local-only intake, recovery, roster, issue, and capability assessment.

    ``capabilities.idle_job`` is reported strictly as separate read-only context and
    never affects ``intake``, ``requires_action``, ``issues``, or ``status --check``.
    """
    issues: list[dict[str, Any]] = []
    recovery_reasons: list[str] = []

    for err in local_errors:
        recovery_reasons.append(err)
        issues.append({"code": err, "severity": "blocked", "summary": f"Local {err.replace('_', ' ')}."})
    if not roster_known:
        recovery_reasons.append("registry_unreadable")
        issues.append(
            {
                "code": "registry_unreadable",
                "severity": "unknown",
                "summary": "Local project registry is unreadable.",
            }
        )
    if capacity_uncertain:
        recovery_reasons.append("capacity_uncertain")
        issues.append(
            {
                "code": "capacity_uncertain",
                "severity": "blocked",
                "summary": "Local capacity census is uncertain.",
            }
        )
    if overflow_count > 0 or full_rescan:
        recovery_reasons.append("fault_store_overflow")
        issues.append(
            {
                "code": "fault_store_overflow",
                "severity": "degraded",
                "summary": f"Agent fault store overflow ({overflow_count}); full rescan required.",
            }
        )
    if backpressure_active:
        recovery_reasons.append("backpressure_active")
        issues.append(
            {
                "code": "backpressure_active",
                "severity": "degraded",
                "summary": "Local write backpressure is active.",
            }
        )
    if lifecycle_state in {"EXITING", "DRAINING"}:
        recovery_reasons.append(f"lifecycle_{lifecycle_state.lower()}")
    if agent_running is False:
        issues.append(
            {
                "code": "agent_not_running",
                "severity": "blocked",
                "summary": "Local agent is not running.",
            }
        )
    if lifecycle_state is not None and lifecycle_state not in {"ACTIVE", "STARTING"}:
        issues.append(
            {
                "code": "agent_not_active",
                "severity": "blocked",
                "summary": f"Local agent lifecycle is {lifecycle_state}.",
            }
        )
    if summary_health not in {"healthy", "unknown"}:
        issues.append(
            {
                "code": "agent_unhealthy",
                "severity": "degraded",
                "summary": f"Agent telemetry health is {summary_health}.",
            }
        )
    if telemetry_coverage == "partial":
        issues.append(
            {
                "code": "telemetry_partial",
                "severity": "degraded",
                "summary": "Agent telemetry coverage is partial.",
            }
        )
    elif telemetry_coverage == "unavailable" and agent_running is True:
        issues.append(
            {
                "code": "telemetry_unavailable",
                "severity": "unknown",
                "summary": "Agent telemetry is unavailable.",
            }
        )

    if local_errors or not roster_known or capacity_uncertain or overflow_count > 0 or full_rescan:
        recovery = {"state": "required", "required": True, "reasons": recovery_reasons}
    elif backpressure_active or lifecycle_state in {"EXITING", "DRAINING"}:
        recovery = {"state": "pending", "required": False, "reasons": recovery_reasons}
    elif agent_running is None or telemetry_coverage == "unavailable":
        recovery = {"state": "unknown", "required": False, "reasons": recovery_reasons}
    else:
        recovery = {"state": "none", "required": False, "reasons": []}

    if roster_known:
        items = [
            {
                "project_id": b.project_id.value,
                "shared_root": b.shared_root,
                "machine_name": b.machine_name.value,
                "enabled": bool(b.enabled),
                "binding_generation": b.binding_generation.value,
            }
            for b in bindings
        ]
        enabled_count = sum(1 for b in bindings if b.enabled)
        projects: dict[str, Any] = {
            "total": len(bindings),
            "enabled": enabled_count,
            "disabled": len(bindings) - enabled_count,
            "items": items,
        }
    else:
        enabled_count = 0
        projects = {"total": None, "enabled": None, "disabled": None, "items": []}

    if (
        local_errors
        or capacity_uncertain
        or agent_running is False
        or (lifecycle_state is not None and lifecycle_state not in {"ACTIVE", "STARTING", "DRAINING"})
    ):
        intake = "blocked"
        requires_action = True
    elif not roster_known:
        intake = "unknown"
        requires_action = True
    elif lifecycle_state == "DRAINING":
        intake = "degraded"
        requires_action = True
    elif lifecycle_state == "STARTING":
        intake = "starting"
        requires_action = bool(recovery["required"])
    elif agent_running is None or telemetry_coverage == "unavailable" or summary_health == "unknown":
        intake = "unknown"
        requires_action = True
    elif (
        backpressure_active
        or overflow_count > 0
        or full_rescan
        or telemetry_coverage == "partial"
        or summary_health != "healthy"
    ):
        intake = "degraded"
        requires_action = True
    elif enabled_count == 0:
        intake = "inactive"
        requires_action = False
    else:
        intake = "ready"
        requires_action = False

    idle_payload = idle_summary.to_dict()
    capabilities: dict[str, Any] = {
        "idle_job": {
            "state": idle_summary.capability_status,
            **idle_payload,
        }
    }
    return {
        "intake": intake,
        "recovery": recovery,
        "requires_action": requires_action,
        "roster_known": roster_known,
        "projects": projects,
        "issues": tuple(issues),
        "capabilities": capabilities,
    }


def inspect_machine_status(
    facade: QueryFacade,
    *,
    runtime_root: Path | None = None,
    allow_volatile_for_test: bool = False,
    now_mono: float | None = None,
    now: float | None = None,
    discovery_context: GpuReservationContext | None = None,
) -> MachineStatusView:
    """Inspect strictly LOCAL machine status (``qexp status``); ignores ``shared_root``."""

    def _run() -> MachineStatusView:
        paths, ident, config, lifecycle, snapshot, agent_running, expected_id, local_errors, warnings = (
            _build_local_context(
                facade, runtime_root, allow_volatile_for_test=allow_volatile_for_test, now_mono=now_mono
            )
        )
        roster_known, bindings = _read_local_roster(paths, warnings)
        occupancy, lease_obs = _safe_observe_capacity(
            facade, paths, allow_volatile_for_test=allow_volatile_for_test, warnings=warnings
        )
        capacity_uncertain = occupancy is None or occupancy.capacity_uncertain
        held_gpu_ids = tuple(occupancy.held_gpu_ids) if occupancy is not None else ()
        held_cpu_slots = occupancy.held_cpu_slots if occupancy is not None else 0

        _, overflow_count, full_rescan = _extract_fault_counters(snapshot)
        telemetry_coverage, summary_health, progress_stale, reasons = _snapshot_fields(snapshot)
        idle_summary = _build_idle_summary(
            paths,
            lease_obs=lease_obs,
            agent_live=bool(agent_running),
            agent_mode=config.agent_mode if config is not None else None,
            runtime_id=ident.runtime_id if ident is not None else None,
            instance_id=expected_id.value if expected_id is not None else None,
            now=now,
            warnings=warnings,
        )
        coverage = _coverage_from_telemetry(
            facade,
            snapshot,
            overflow_count=overflow_count,
            full_rescan_required=full_rescan,
            capacity_uncertain=capacity_uncertain,
            local_errors=local_errors,
        )
        lifecycle_state = lifecycle.state if lifecycle is not None else None
        backpressure_active = occupancy is not None and occupancy.backpressure_active
        assessment = build_local_machine_assessment(
            local_errors=local_errors,
            lifecycle_state=lifecycle_state,
            agent_running=agent_running,
            capacity_uncertain=capacity_uncertain,
            backpressure_active=backpressure_active,
            telemetry_coverage=telemetry_coverage,
            summary_health=summary_health,
            overflow_count=overflow_count,
            full_rescan=full_rescan,
            roster_known=roster_known,
            bindings=bindings,
            idle_summary=idle_summary,
        )
        reason_codes = {r.code for r in reasons}
        if backpressure_active and "backpressure_active" not in reason_codes:
            reasons = (*reasons, ReasonRef("machine", "backpressure_active"))
        if lifecycle_state is not None and lifecycle_state != "ACTIVE" and "agent_not_active" not in reason_codes:
            reasons = (*reasons, ReasonRef("machine", "agent_not_active"))
        if not roster_known and "registry_unreadable" not in reason_codes:
            reasons = (*reasons, ReasonRef("machine", "registry_unreadable"))
        healthy = (
            not local_errors
            and roster_known
            and not capacity_uncertain
            and not backpressure_active
            and overflow_count == 0
            and not full_rescan
            and telemetry_coverage == "complete"
            and summary_health == "healthy"
            and lifecycle_state == "ACTIVE"
            and agent_running is True
        )
        hints = tuple(
            h
            for cond, h in (
                (
                    overflow_count > 0 or full_rescan,
                    HintAction("Inspect active faults", "qexp agent diagnostics active"),
                ),
                (progress_stale, HintAction("Check live agent status", "qexp agent status")),
            )
            if cond
        )
        machine_name = config.machine_name.value if config is not None else None
        return MachineStatusView(
            runtime_root=str(paths.root),
            healthy=healthy,
            machine_name=machine_name,
            runtime_id=ident.runtime_id.value if ident is not None else None,
            agent_mode=config.agent_mode if config is not None else None,
            agent_running=agent_running,
            lifecycle_state=lifecycle_state,
            summary_health_state=summary_health,
            telemetry_coverage=telemetry_coverage,
            progress_evidence_stale=progress_stale,
            idle_summary=idle_summary,
            reasons=reasons,
            gpu_policy=_read_gpu_policy_summary(
                paths, reserved_gpu_ids=held_gpu_ids, discovery_context=discovery_context, warnings=warnings
            ),
            cpu_policy=_read_cpu_policy_summary(facade, paths, warnings),
            held_gpu_ids=held_gpu_ids,
            held_cpu_slots=held_cpu_slots,
            intake=assessment["intake"],
            recovery=assessment["recovery"],
            requires_action=assessment["requires_action"],
            roster_known=assessment["roster_known"],
            projects=assessment["projects"],
            issues=assessment["issues"],
            capabilities=assessment["capabilities"],
            coverage=coverage,
            reason=coverage.reason,
            warnings=tuple(warnings),
            meta=ObservationMeta(
                runtime_root=str(paths.root), machine_name=machine_name, coverage=coverage, warnings=tuple(warnings)
            ),
            hints=hints,
        )

    return facade.run_read_only(_run)


def inspect_agent_status(
    facade: QueryFacade,
    *,
    runtime_root: Path | None = None,
    allow_volatile_for_test: bool = False,
    now_mono: float | None = None,
    now: float | None = None,
) -> AgentStatusView:
    """Inspect local agent status via single-point ``TelemetryReader.read_snapshot``."""

    def _run() -> AgentStatusView:
        paths, ident, config, lifecycle, snapshot, agent_running, _, local_errors, warnings = _build_local_context(
            facade, runtime_root, allow_volatile_for_test=allow_volatile_for_test, now_mono=now_mono
        )
        _, lease_obs = _safe_observe_capacity(
            facade, paths, allow_volatile_for_test=allow_volatile_for_test, warnings=warnings
        )
        telemetry_mismatch = _snapshot_instance_mismatch(snapshot, lifecycle)
        effective_snapshot = None if telemetry_mismatch else snapshot
        active_fault_count, overflow_count, full_rescan = _extract_fault_counters(effective_snapshot)
        instance_id, pid, boot_id, sample_seq = _extract_instance_metadata(effective_snapshot, lifecycle)
        health = effective_snapshot.health if effective_snapshot is not None else None
        gpu_probe = (
            dict(health["gpu_probe"])
            if isinstance(health, Mapping) and isinstance(health.get("gpu_probe"), Mapping)
            else None
        )
        idle_summary = _build_idle_summary(
            paths,
            lease_obs=lease_obs,
            agent_live=bool(agent_running),
            agent_mode=config.agent_mode if config is not None else None,
            runtime_id=ident.runtime_id if ident is not None else None,
            instance_id=instance_id,
            now=now,
            warnings=warnings,
        )
        if telemetry_mismatch:
            mismatch_reason = ReasonRef("agent", "telemetry_instance_mismatch")
            coverage = facade.unverified_coverage(mismatch_reason)
            warnings.append("telemetry_instance_mismatch: retained telemetry belongs to a different agent instance.")
        else:
            coverage = _coverage_from_telemetry(
                facade,
                effective_snapshot,
                overflow_count=overflow_count,
                full_rescan_required=full_rescan,
                local_errors=local_errors,
            )
        hints_list: list[HintAction] = list(_version_mismatch_hints(effective_snapshot))
        if active_fault_count > 0 or overflow_count > 0 or full_rescan:
            hints_list.append(HintAction(label="Inspect active faults", command="qexp agent diagnostics active"))
        hints = tuple(hints_list)
        telemetry_coverage, summary_health, progress_stale, reasons = _snapshot_fields(effective_snapshot)
        if telemetry_mismatch:
            reasons = (ReasonRef("agent", "telemetry_instance_mismatch"),)
        from qqtools.version import __version__ as _cli_ver

        inst_map = (
            effective_snapshot.instance
            if effective_snapshot is not None and isinstance(effective_snapshot.instance, Mapping)
            else {}
        )
        raw_agent_ver = inst_map.get("agent_version") or inst_map.get("version")
        agent_ver_str = raw_agent_ver.strip() if type(raw_agent_ver) is str and raw_agent_ver.strip() else None
        cli_ver_str = _cli_ver.strip()
        ver_mismatch = bool(agent_ver_str and agent_ver_str.lstrip("v") != cli_ver_str.lstrip("v"))
        proj_entries: list[dict[str, Any]] = []
        configured_name = config.machine_name.value if config is not None else None
        try:
            reg = ProjectRegistry(paths).load_uncached()
            for b in reg.bindings:
                mismatch = _assess_binding_name_mismatch(b, configured_name, runtime_root=paths.root)
                entry: dict[str, Any] = {
                    "project_id": b.project_id.value,
                    "shared_root": b.shared_root,
                    "machine_name": b.machine_name.value,
                    "enabled": b.enabled,
                    "binding_generation": b.binding_generation.value,
                }
                if mismatch is not None:
                    entry["status"] = "name_mismatch"
                    entry["name_mismatch"] = mismatch
                proj_entries.append(entry)
        except _GUARD_ERRORS:
            raise
        except (RegistryError, *_LOCAL_READ_ERRORS):
            pass
        return AgentStatusView(
            runtime_root=str(paths.root),
            lifecycle_state=lifecycle.state if lifecycle is not None else None,
            summary_health_state=summary_health,
            telemetry_coverage=telemetry_coverage,
            progress_evidence_stale=progress_stale,
            idle_summary=idle_summary,
            reasons=reasons,
            instance_id=instance_id,
            pid=pid,
            boot_id=boot_id,
            process_alive=agent_running,
            sample_seq=sample_seq,
            lanes=_extract_lanes(effective_snapshot),
            gpu_probe=gpu_probe,
            active_fault_count=active_fault_count,
            overflow_count=overflow_count,
            cli_version=cli_ver_str,
            agent_version=agent_ver_str,
            version_mismatch=ver_mismatch,
            projects=tuple(proj_entries),
            coverage=coverage,
            reason=coverage.reason,
            warnings=tuple(warnings),
            meta=ObservationMeta(
                runtime_root=str(paths.root),
                machine_name=config.machine_name.value if config is not None else None,
                coverage=coverage,
                warnings=tuple(warnings),
            ),
            hints=hints,
        )

    return facade.run_read_only(_run)


def _diag_project_id(item: Mapping[str, Any]) -> str | None:
    proj = _diag_detail_str(item, "project_id")
    if proj is not None:
        return proj
    subj = item.get("subject_key")
    if type(subj) is str and ":" in subj:
        prefix = subj.split(":", 1)[0]
        if prefix:
            return prefix
    return None


def _diag_detail_str(item: Mapping[str, Any], key: str) -> str | None:
    raw = item.get(key)
    if type(raw) is str and raw:
        return raw
    details = item.get("details")
    if isinstance(details, Mapping):
        det_val = details.get(key)
        if type(det_val) is str and det_val:
            return det_val
    return None


def _matches_diag_filter(
    item: Mapping[str, Any],
    *,
    project_id: str | None,
    reason: str | None,
    producer: str | None,
    scope: str | None,
) -> bool:
    if project_id is not None and _diag_project_id(item) != project_id:
        return False
    if reason is not None:
        details = item.get("details")
        nested_reason = details.get("reason") if isinstance(details, Mapping) else None
        if reason not in (item.get("code"), item.get("reason"), item.get("resolution_reason"), nested_reason):
            return False
    if producer is not None and _diag_detail_str(item, "producer") != producer:
        return False
    if scope is not None and _diag_detail_str(item, "scope") != scope:
        return False
    return True


def inspect_startup_faults(
    facade: QueryFacade, runtime_root: Path, instance_id: str
) -> tuple[dict[str, str], str | None]:
    """Return observed blockers and any reason why absence cannot establish eligibility."""

    def _run() -> tuple[dict[str, str], str | None]:
        _, ident, _, lifecycle, snapshot, live, owner, errors, _ = _build_local_context(
            facade, runtime_root, allow_volatile_for_test=False, now_mono=None
        )
        if (owner and owner.value != instance_id) or _snapshot_instance_mismatch(snapshot, lifecycle):
            return {}, "telemetry_instance_mismatch"
        if not live or not owner or not ident or errors or snapshot is None or snapshot.sample_seq is None:
            return {}, "telemetry_unobserved"
        blockers: dict[str, str] = {}
        for item in (snapshot.faults or {}).get("active", ()):
            if pid := _diag_project_id(item):
                blockers.setdefault(pid, str(item.get("code") or "active_fault"))
        if snapshot.telemetry_coverage != "complete":
            return blockers, "telemetry_partial"
        _, overflow, rescan = _extract_fault_counters(snapshot)
        if overflow or rescan or snapshot.progress_evidence_stale:
            return blockers, "diagnostics_incomplete"
        return blockers, None

    return facade.run_read_only(_run)


def inspect_diagnostics(
    facade: QueryFacade,
    *,
    mode: Literal["active", "history"] = "active",
    runtime_root: Path | None = None,
    allow_volatile_for_test: bool = False,
    limit: int = 128,
    cursor: str | None = None,
    now_mono: float | None = None,
    project_id: str | None = None,
    reason: str | None = None,
    producer: str | None = None,
    scope: str | None = None,
) -> AgentDiagnosticsView:
    """Inspect active or historical fault entries via ``TelemetryReader.read_snapshot``."""
    if mode not in _DIAGNOSTIC_MODES:
        raise ValidationError("invalid_diagnostics_mode", f"mode must be 'active' or 'history', got {mode!r}.")
    checked_limit = require_strict_int(limit, "limit", min_value=1)
    if cursor is not None and (type(cursor) is not str or not cursor.isdigit()):
        raise ValidationError("invalid_cursor", f"cursor must be a nonnegative integer string, got {cursor!r}.")
    offset = int(cursor) if cursor is not None else 0

    def _run() -> AgentDiagnosticsView:
        paths, _, _, _, snapshot, _, _, local_errors, warnings = _build_local_context(
            facade, runtime_root, allow_volatile_for_test=allow_volatile_for_test, now_mono=now_mono
        )
        _, overflow_count, full_rescan = _extract_fault_counters(snapshot)
        faults = snapshot.faults if snapshot is not None else None
        key = "active" if mode == "active" else "history_ring"
        raw_items = (
            [dict(item) for item in faults[key] if isinstance(item, Mapping)]
            if isinstance(faults, Mapping) and isinstance(faults.get(key), list)
            else []
        )
        if any(v is not None for v in (project_id, reason, producer, scope)):
            raw_items = [
                item
                for item in raw_items
                if _matches_diag_filter(item, project_id=project_id, reason=reason, producer=producer, scope=scope)
            ]
        page = raw_items[offset : offset + checked_limit]
        next_cursor = str(offset + checked_limit) if (offset + checked_limit) < len(raw_items) else None
        coverage = _coverage_from_telemetry(
            facade, snapshot, overflow_count=overflow_count, full_rescan_required=full_rescan, local_errors=local_errors
        )
        if overflow_count > 0 or full_rescan:
            warnings.append("fault_store_overflow: active fault history is incomplete; full rescan required.")
        telemetry_coverage, summary_health, _, reasons = _snapshot_fields(snapshot)
        return AgentDiagnosticsView(
            runtime_root=str(paths.root),
            mode=mode,
            telemetry_coverage=telemetry_coverage,
            summary_health_state=summary_health,
            overflow_count=overflow_count,
            full_rescan_required=full_rescan,
            items=tuple(page),
            next_cursor=next_cursor,
            reasons=reasons,
            coverage=coverage,
            reason=coverage.reason,
            warnings=tuple(warnings),
        )

    return facade.run_read_only(_run)


def _unver_reservations(facade: QueryFacade, root: str, reason: ReasonRef, warning: str) -> ReservationsView:
    return ReservationsView(
        root,
        capacity_uncertain=True,
        census_complete=False,
        coverage=facade.unverified_coverage(reason),
        reason=reason,
        warnings=(warning,),
    )


def inspect_reservations(
    facade: QueryFacade, *, runtime_root: Path | None = None, allow_volatile_for_test: bool = False
) -> ReservationsView:
    """Inspect local GPU/CPU reservations from a single non-creating ``read_census`` snapshot."""

    def _run() -> ReservationsView:
        paths = facade.machine_paths(runtime_root, allow_volatile_for_test=allow_volatile_for_test)
        root_str = str(paths.root)
        try:
            census = CapacityLedger(paths).read_census(blocking=False, require_lock=True)
        except _GUARD_ERRORS:
            raise
        except (ResponsibilityTransitionError, *_LOCAL_READ_ERRORS) as exc:
            return _unver_reservations(
                facade, root_str, MachineReasonCode.CAPACITY_UNCERTAIN.to_reason_ref(), f"census_read_failed: {exc}"
            )
        if not hasattr(census, "summary"):
            if census.lock_name == "local_admission_missing":
                return _unver_reservations(
                    facade, root_str, ReasonRef("projections", "fence_lock_missing"), "missing_local_admission_lock"
                )
            return _unver_reservations(
                facade, root_str, MachineReasonCode.BUSY_LOCK_YIELD.to_reason_ref(), "local_admission_lock_contended"
            )
        occ, summ = census.occupancy, census.summary
        corrupt = bool(summ.corrupt_files)
        warnings = (f"corrupt_responsibilities: {', '.join(summ.corrupt_files)}",) if corrupt else ()
        uncertain = occ.capacity_uncertain or summ.capacity_uncertain or corrupt
        bp = occ.backpressure_active or summ.backpressure_active
        cov = (
            facade.unverified_coverage(MachineReasonCode.CAPACITY_UNCERTAIN.to_reason_ref())
            if uncertain
            else (
                facade.incomplete_coverage(
                    MachineReasonCode.BACKPRESSURE_CAP_EXCEEDED.to_reason_ref(), full_rescan_required=True
                )
                if bp
                else facade.verified_coverage()
            )
        )
        return ReservationsView(
            root_str,
            tuple(occ.held_gpu_ids),
            occ.held_cpu_slots,
            summ.hot_count,
            occ.drain_shared_count,
            occ.cleanup_count,
            occ.total_record_count,
            bp,
            uncertain,
            not (uncertain or bp),
            {k.value: tuple(v) for k, v in sorted(occ.per_project_held_gpu_ids.items(), key=lambda kv: kv[0].value)},
            {k.value: v for k, v in sorted(occ.per_project_held_cpu_slots.items(), key=lambda kv: kv[0].value)},
            coverage=cov,
            reason=cov.reason,
            warnings=warnings,
        )

    return facade.run_read_only(_run)


__all__ = (
    "inspect_agent_status",
    "inspect_diagnostics",
    "inspect_startup_faults",
    "inspect_machine_status",
    "inspect_reservations",
)
