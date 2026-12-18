"""Machine-scoped qexp agent for fair dispatch across registered projects."""

from __future__ import annotations

import json
import os
import shlex
import signal
import socket
import sys
import threading
import time
import traceback
import uuid
from collections.abc import Sequence
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import qqtools

from ..gpu_policy import show_gpu_policy
from ..notification_cleanup import cleanup_credentials
from ..runtime.group_namespace import inspect_group_authority
from ..runtime.locks import exclusive
from ..runtime.records import utc_now
from ..runtime.store import atomic_replace, read_json
from . import idle_exit
from .config import load_agent_config
from .context import MachineRuntime
from .control_plane_health import read_control_plane_health
from .diagnostic_recovery import (
    maintain_scheduler_diagnostics,
    publish_scheduler_recovery_start_failure,
    read_scheduler_recovery,
)
from .diagnostics import (
    AgentLogService,
    bounded_exception_evidence,
    diagnostics_status,
    prepare_agent_diagnostics,
    read_machine_maintenance_blockers,
    update_diagnostic_evidence,
)
from .helpers import (
    _active_machine_identity,
    _consume_first_registered_binding,
    _machine_only_recovery_complete,
    _observe_unregistered_partitions,
    _pid_start_time_ticks,
    _publish_process_status,
    _read_pid,
    _strict_agent_pid,
    publication_matches_identity,
    validate_agent_version,
)
from .idle_job_observation import DemandObservation
from .intake_evidence import _strict_pid_start_time_ticks
from .inventory import BindingIndex, load_inventory, observe_live_bindings, reconcile_live_bindings_locked
from .machine_naming import NAME_MISMATCH, name_mismatch_details
from .project_io.executor import ProjectIOExecutor
from .recovery_admission import inspect_recovery_admission
from .scheduler_diagnostics import SchedulerDiagnosticStore, unavailable_summary

if TYPE_CHECKING:
    from ..executor import Executor
    from .bindings import ProjectBinding
    from .control_plane import _MachineControlPlane
    from .inventory import InventoryReconciliation


def _enablement_reconciliation_probe(
    runtime: MachineRuntime,
    reconciliation: InventoryReconciliation | None,
) -> dict[str, object]:
    """Translate one exact registry/inventory observation into derived evidence."""
    runtime_id = runtime.instance_id
    base_identity: dict[str, object] = {
        "producer": "enablement_reconciliation",
        "component": "scheduler",
        "stage": "reconciliation",
        "check": "enablement",
        "runtime_id": runtime_id,
    }
    if reconciliation is None:
        identity = {
            **base_identity,
            "reason_code": "registry_enablement_unknown",
            "scope_type": "machine",
        }
        return {
            "identity": identity,
            "outcome": "blocked",
            "coverage": "unknown",
            "source_revision": {},
            "details": {"progress": "blocked"},
            "findings": (
                {
                    "identity": identity,
                    "severity": "fault",
                    "source_revision": {},
                    "details": {"progress": "blocked"},
                },
            ),
            "covered_bindings": [],
        }

    source_revision = {
        "registry_revision": reconciliation.registry_revision,
        "inventory_revision": reconciliation.inventory_revision,
    }
    findings: list[dict[str, object]] = []
    mirror_incomplete = "inventory_mirror_incomplete" in reconciliation.blockers
    mirror_reason = "inventory_mirror_incomplete" if mirror_incomplete else "enablement_mirror_diverged"
    binding_index = BindingIndex(reconciliation.bindings)
    entries_by_exact_binding = {(entry.project_id, entry.shared_root): entry for entry in reconciliation.entries}
    for binding in reconciliation.bindings:
        entry = entries_by_exact_binding.get((binding.project_id, binding.shared_root))
        _exact_binding, conflict = binding_index.match(entry) if entry is not None else (None, True)
        if entry is not None and not conflict and entry.enabled == binding.enabled:
            continue
        identity = {
            **base_identity,
            "reason_code": mirror_reason,
            "scope_type": "project",
            "project_id": binding.project_id,
            "registry_revision": reconciliation.registry_revision,
        }
        if binding.registration_generation is not None:
            identity["registration_generation"] = binding.registration_generation
        findings.append(
            {
                "identity": identity,
                "severity": "fault",
                "source_revision": source_revision,
                "details": {
                    "progress": ("mirror_write_pending" if mirror_incomplete and entry is not None else "blocked")
                },
            }
        )
    if not reconciliation.converged and not findings:
        findings.append(
            {
                "identity": {
                    **base_identity,
                    "reason_code": mirror_reason,
                    "scope_type": "machine",
                    "registry_revision": reconciliation.registry_revision,
                },
                "severity": "fault",
                "source_revision": source_revision,
                "details": {"progress": "blocked"},
            }
        )
    decision_identity: dict[str, object] = {
        **base_identity,
        "reason_code": "enablement_converged" if reconciliation.converged else mirror_reason,
        "scope_type": "machine",
        "registry_revision": reconciliation.registry_revision,
    }
    return {
        "identity": decision_identity,
        "outcome": "converged" if reconciliation.converged else "blocked",
        "coverage_observed_at": datetime.now(timezone.utc).isoformat(),
        "coverage": "complete",
        "source_revision": source_revision,
        "details": {"progress": "converged" if reconciliation.converged else "blocked"},
        "findings": findings,
        "covered_bindings": [
            {
                "project_id": binding.project_id,
                "registration_generation": binding.registration_generation,
            }
            for binding in reconciliation.bindings
        ],
    }


class MachineAgentStartBlockedError(RuntimeError):
    """A declared local replacement transaction prevents agent startup."""


class MachineAgentStartError(RuntimeError):
    """The agent process could not be spawned or establish authority."""


class MachineAgentStopError(RuntimeError):
    """The running agent process could not be stopped within policy."""


def get_machine_agent_status(
    runtime: MachineRuntime | str | Path | None = None,
    *,
    probe_local_pid: bool = True,
    inspect_projects: bool = True,
    expected_instance_id: str | None = None,
) -> dict[str, Any]:
    """Return machine-agent process and project-registry status."""
    from .idle_job_status import observe_idle_job_status
    from .readiness import machine_project_readiness
    from .recovery_capture import inspect_recovery_capture
    from .upgrade_discovery import inspect_registered_upgrades

    display_fn = globals().get("display_demand_detail")
    if display_fn is None:
        from .idle_job_diagnostics import display_demand_detail as display_fn

    machine_runtime = runtime if isinstance(runtime, MachineRuntime) else MachineRuntime(runtime)
    machine_runtime.require_initialized()
    agent_config = load_agent_config(machine_runtime)
    runtime_id = machine_runtime.observe_instance_id()
    if not inspect_projects:
        from .diagnostic_recovery import _verified_agent

        process = _verified_agent(machine_runtime, runtime_id)
        return {"pid": process[0] if process else None, "is_running": process is not None}
    observation_errors = (OSError, RuntimeError, ValueError, KeyError, TypeError)
    try:
        envelope = read_json(machine_runtime.paths["agent"] / "status.json")
        process_status = envelope.get("machine_agent") if isinstance(envelope, dict) else None
    except (OSError, TypeError, ValueError, RecursionError):
        process_status = None
    if not isinstance(process_status, dict):
        process_status = {}
    try:
        identity = _active_machine_identity(machine_runtime)
    except (OSError, ValueError, RecursionError):
        identity = None
    except AttributeError as exc:
        # The status envelope may have been replaced between the two reads.
        if exc.name != "get" or isinstance(exc.obj, dict):
            raise
        identity = None
    attributed = publication_matches_identity(process_status, identity, runtime_id)
    if expected_instance_id is not None and (not attributed or process_status["instance_id"] != expected_instance_id):
        return {
            "agent_name": agent_config.name,
            "machine_runtime_root": str(machine_runtime.root),
            "configured_agent_mode": agent_config.agent_mode,
            "pid": None,
        }
    pid = identity[0] if identity is not None else _read_pid(machine_runtime)
    running = bool(identity or (pid and not probe_local_pid))
    if not attributed:
        stopped = not running and process_status.get("state") == "stopped"
        process_status = {"stop_reason": process_status.get("stop_reason")} if stopped else {}
    try:
        reconciliation = observe_live_bindings(machine_runtime, runtime_id=runtime_id)
    except observation_errors:
        reconciliation = None
    revision = reconciliation.registry_revision if reconciliation is not None else None
    bindings = reconciliation.bindings if reconciliation is not None else ()
    inventory_revision = reconciliation.inventory_revision if reconciliation is not None else None
    inventory_entries = reconciliation.entries if reconciliation is not None else ()
    inventory_converged = reconciliation is not None and reconciliation.converged
    blockers = reconciliation.blockers if reconciliation is not None else ("registry_enablement_unknown",)
    try:
        project_io_isolation = ProjectIOExecutor(machine_runtime).status_view()
    except Exception:
        project_io_isolation = ProjectIOExecutor._unknown_status()
    from .project_io.lock_wait_diagnostics import current_lock_waits

    lock_waits = current_lock_waits(machine_runtime.paths)
    if lock_waits:
        project_io_isolation["lock_waits"] = lock_waits
    waiting_projects = {item["project_id"] for item in lock_waits}
    inspectable = [binding for binding in bindings if binding.project_id not in waiting_projects]
    try:
        upgrade = inspect_registered_upgrades(machine_runtime, bindings=inspectable, runtime_id=runtime_id)
    except observation_errors:
        upgrade = inspect_registered_upgrades(machine_runtime, bindings=())
        upgrade.update(aggregate_state="inaccessible", all_roots_complete=False)
    if reconciliation is None or waiting_projects:
        upgrade.update(aggregate_state="inaccessible", all_roots_complete=False)
    try:
        diagnostics = diagnostics_status(
            machine_runtime,
            configured_log_max_bytes=agent_config.log_max_bytes,
            active_identity=identity,
            runtime_id=runtime_id,
        )
    except Exception:
        diagnostics = None
    waiting_for_first_registration = bool(process_status.get("waiting_for_first_registration")) if running else False
    inventory_by_binding = {(entry.project_id, entry.shared_root): entry for entry in inventory_entries}
    binding_index = BindingIndex(bindings)
    upgrades_by_project = {}
    for project in upgrade["projects"]:
        upgrades_by_project.setdefault(project.get("project_id"), project.get("upgrade", {}))
    projects = []
    for binding in bindings:
        inventory_entry = inventory_by_binding.get((binding.project_id, binding.shared_root))
        exact_binding, binding_conflict = (
            binding_index.match(inventory_entry) if inventory_entry is not None else (None, True)
        )
        binding_inventory_converged = (
            exact_binding == binding
            and not binding_conflict
            and inventory_entry is not None
            and inventory_entry.enabled == binding.enabled
        )
        waiting = binding.project_id in waiting_projects
        if waiting:
            state = "unavailable"
            eligibility = {"state": "unknown", "write_eligible": False}
            group_authority = {"state": "unavailable", "diagnostic_only": True}
            enrollment = {"state": "unavailable", "blockers": ["project_io_lock_wait"], "diagnostic_only": True}
        else:
            try:
                eligibility = machine_runtime.registration_status(binding, runtime_id=runtime_id)
            except observation_errors as exc:
                eligibility = {"state": "invalid", "write_eligible": False, "error": str(exc)}
            try:
                state = machine_runtime.binding_state(binding, runtime_id=runtime_id)
            except observation_errors:
                state = "unavailable"
            try:
                group_authority = inspect_group_authority(binding.root_config())
            except observation_errors as exc:
                group_authority = {"state": "unavailable", "detail": str(exc), "diagnostic_only": True}
            enrollment = inspect_recovery_admission(machine_runtime, binding, runtime_id=runtime_id)
        project = {
            **binding.to_dict(),
            "effective_enabled": binding.enabled,
            "inventory_enabled": inventory_entry.enabled if inventory_entry is not None else None,
            "inventory_converged": binding_inventory_converged,
            "registry_revision": revision,
            "inventory_revision": inventory_revision,
            "state": state,
            "eligibility": eligibility,
            "recovery_enrollment": enrollment,
            "recovery_capture": inspect_recovery_capture(machine_runtime, binding),
            "group_authority": group_authority,
            "write_eligible": eligibility.get("write_eligible", False),
            "upgrade": upgrades_by_project.get(binding.project_id, {}),
        }
        if waiting:
            project["reason"] = "project_io_lock_wait"
        if binding.machine_name != agent_config.name:
            mismatch = name_mismatch_details(
                machine_runtime.root, binding.shared_root, binding.machine_name, agent_config.name
            )
            project["status"] = NAME_MISMATCH
            project["name_mismatch"] = mismatch
            project["blocker"] = mismatch["message"]
            project["recovery_command"] = mismatch["repair_commands"][0]
            project["recovery_note"] = mismatch["repair_note"]
        elif eligibility.get("state") == "superseded":
            project["blocker"] = (
                f"registration generation {eligibility.get('generation')!r} superseded this environment; another "
                f"MachineRuntime now registers as {binding.machine_name!r} in this Project."
            )
            project["recovery_command"] = shlex.join(
                [
                    "qexp",
                    "--machine-runtime-root",
                    str(machine_runtime.root),
                    "project",
                    "remove",
                    str(binding.shared_root),
                ]
            )
            project["recovery_note"] = (
                "Two hosts cannot share one machine name. Remove this Project locally, or give this host a new "
                "machine name once no other Project bindings remain."
            )
        projects.append(project)
    bound_pairs = {(binding.project_id, binding.shared_root) for binding in bindings}
    for inventory_entry in inventory_entries:
        if (inventory_entry.project_id, inventory_entry.shared_root) in bound_pairs:
            continue
        _binding, conflict = binding_index.match(inventory_entry)
        try:
            mount_available = inventory_entry.shared_root.is_dir()
        except OSError:
            mount_available = False
        projects.append(
            {
                **inventory_entry.to_dict(),
                "state": "conflicting" if conflict else "inventory_only",
                "status": "conflicting" if conflict else "inventory_only",
                "mount_available": mount_available,
                "machine_name": agent_config.name,
                "registration_generation": None,
                "runtime_instance_id": None,
                "effective_enabled": None,
                "inventory_enabled": inventory_entry.enabled,
                "inventory_converged": not conflict,
                "registry_revision": revision,
                "inventory_revision": inventory_revision,
                "eligibility": {"state": "unregistered", "write_eligible": False},
                "write_eligible": False,
                "reason": "missing_mount" if not mount_available else "not_registered",
            }
        )
    try:
        gpu_policy = show_gpu_policy(machine_runtime, read_only=True)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        gpu_policy = {
            "mode": "auto",
            "source": "unavailable",
            "revision": 0,
            "configured_gpu_ids": None,
            "discovered_gpu_ids": None,
            "visible_gpu_ids": None,
            "undiscovered_configured_gpu_ids": None,
            "reserved_gpu_ids": [],
            "unreserved_gpu_ids": None,
            "draining_gpu_ids": [],
            "discovery_status": "unavailable",
            "visible_status": "unavailable",
            "warnings": [{"reason": "gpu_policy_unavailable", "message": "GPU policy status is unavailable."}],
            "agent_running": running,
        }
    idle_job = observe_idle_job_status(
        machine_runtime,
        runtime_id=runtime_id,
        agent_verified=identity is not None,
        agent_instance_id=identity[1] if running and identity is not None else None,
        display_fn=display_fn,
    )
    agent_version = validate_agent_version(process_status.get("agent_version")) if attributed else None
    ready = process_status.get("ready") is True and running and inventory_converged
    result = {
        "machine_runtime_root": str(machine_runtime.root),
        "runtime_id": runtime_id,
        "agent_name": agent_config.name,
        "agent_version": agent_version,
        "configured_agent_mode": agent_config.agent_mode,
        "observed_agent_mode": process_status.get("observed_agent_mode"),
        "requested_policy_revision": process_status.get("policy_revision_requested", agent_config.revision),
        "acknowledged_policy_revision": process_status.get("policy_revision_acknowledged"),
        "policy_revision_requested": process_status.get("policy_revision_requested", agent_config.revision),
        "policy_revision_acknowledged": process_status.get("policy_revision_acknowledged"),
        "readiness": ready,
        "ready": ready,
        "inventory_revision": inventory_revision,
        "inventory_converged": inventory_converged,
        "enablement_blockers": list(blockers),
        "project_readiness": machine_project_readiness(
            machine_runtime,
            reconciliation,
            identity,
            process_status,
            runtime_id=runtime_id,
            agent_mode=agent_config.agent_mode,
            policy_revision=agent_config.revision,
            ready=ready,
            projects=projects,
        ),
        "reconciled_project_ids": process_status.get("reconciled_project_ids", []),
        "agent_state": "active" if running else "stopped",
        "ready_scan_stalls": process_status.get("ready_scan_stalls", []) if running else [],
        "stop_reason": process_status.get("stop_reason"),
        "pid": pid,
        "is_running": running,
        "waiting_for_first_registration": waiting_for_first_registration if running else False,
        "registry_revision": revision,
        "projects": projects,
        "upgrade": upgrade,
        "gpu_policy": gpu_policy,
        "idle_job": idle_job,
        "project_io_isolation": project_io_isolation,
        "warnings": list(gpu_policy.get("warnings", [])),
    }
    if reconciliation is None:
        from .roster_issue import roster_issues

        result["roster_issues"] = roster_issues(machine_runtime)
    if diagnostics is not None:
        result["diagnostics"] = diagnostics
    result["control_plane_health"] = read_control_plane_health(
        machine_runtime.root,
        instance_id=identity[1] if identity is not None else None,
        thread_alive=None,
    )
    try:
        result["scheduler_diagnostics"] = SchedulerDiagnosticStore(machine_runtime).summary_view()
    except Exception:
        result["scheduler_diagnostics"] = unavailable_summary(machine_runtime.root, reason="summary_unavailable")
    result["diagnostic_recovery"] = read_scheduler_recovery(
        machine_runtime, instance_id=identity[1] if identity is not None else None
    )
    try:
        maintenance_blockers = read_machine_maintenance_blockers(machine_runtime, bindings)
    except Exception:
        maintenance_blockers = None
    if maintenance_blockers is not None:
        result["maintenance_blockers"] = maintenance_blockers
    return result


class _SchedulerWake:
    """Coalesce registry and signal hints without acquiring a lock in a handler."""

    def __init__(self) -> None:
        self.reader, self.writer = socket.socketpair()

    def set(self) -> None:
        try:
            self.writer.send(b"\0")
        except OSError:
            # A full buffer already carries a hint. Other failures leave the finite timer.
            pass

    def wait(self, seconds: float) -> None:
        self.reader.settimeout(max(0.0, seconds))
        try:
            if not self.reader.recv(65536):
                raise RuntimeError("scheduler wake socket closed")
        except (BlockingIOError, TimeoutError):
            pass


def _activation_generation(runtime: MachineRuntime) -> str:
    try:
        try:
            runtime.paths["replacement_transaction"].lstat()
        except FileNotFoundError:
            return runtime.observe_instance_id()
    except (OSError, RuntimeError, ValueError) as exc:
        raise MachineAgentStartBlockedError("machine agent activation cannot verify the runtime identity.") from exc
    raise MachineAgentStartBlockedError("machine agent activation is blocked by a pending machine replacement.")


def run_machine_agent_loop(
    runtime: MachineRuntime | str | Path | None = None,
    *,
    loop_interval: float = 5.0,
    available_gpus: list[int] | None = None,
    executor: Executor | None = None,
    instance_id: str | None = None,
    startup_sequence: int | None = None,
    log_path: str | Path | None = None,
    effective_log_max_bytes: int | None = None,
    capture_mode: str | None = None,
    initial_capture_health: str | None = None,
    initial_capture_error: str | None = None,
    initial_reconciliation_degraded: bool = False,
) -> None:
    """Run the persistent machine agent until SIGTERM, SIGINT, or SIGHUP."""
    if loop_interval <= 0:
        raise ValueError("loop_interval must be positive.")
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("machine agent loop must run in the process main thread.")
    startup_agent_version = validate_agent_version(qqtools.__version__)
    machine_runtime = runtime if isinstance(runtime, MachineRuntime) else MachineRuntime(runtime)
    machine_runtime.require_initialized()
    generation = _activation_generation(machine_runtime)
    machine_runtime.ensure_layout(create_identity=False)

    with machine_runtime.agent_lifecycle_guard(blocking=(startup_sequence is None)) as lifecycle_acquired:
        if _activation_generation(machine_runtime) != generation:
            raise MachineAgentStartBlockedError("machine runtime identity changed during activation.")
        with machine_runtime.config_guard():
            with machine_runtime.inventory_guard():
                with machine_runtime.registry_guard():
                    machine_runtime.load_registry_uncached()
                    machine_runtime.registration.rollback_pending_locked()
                    if lifecycle_acquired:
                        from .inventory_migration import migrate_v1_inventory_locked

                        outcome = migrate_v1_inventory_locked(machine_runtime)
                        if outcome.status == "failed":
                            raise MachineAgentStartError(outcome.error or "Local v1 inventory migration failed.")
    agent_config = load_agent_config(machine_runtime)
    instance_id = instance_id or uuid.uuid4().hex
    if effective_log_max_bytes is None:
        effective_log_max_bytes = agent_config.log_max_bytes
    prepared = None
    if startup_sequence is None:
        selected_capture_mode = capture_mode or "foreground_managed_only"
        prepared = prepare_agent_diagnostics(
            machine_runtime,
            instance_id=instance_id,
            capture_mode=selected_capture_mode,
            log_max_bytes=effective_log_max_bytes,
        )
        startup_sequence = prepared.startup_sequence
        log_path = log_path if log_path is not None else prepared.log_path
        capture_mode = capture_mode or prepared.capture_mode
        initial_capture_health = prepared.capture_health
        initial_capture_error = prepared.error
        initial_reconciliation_degraded = prepared.reconciliation_degraded
        prepared.close()
    else:
        capture_mode = capture_mode or "detached"
        initial_capture_health = initial_capture_health or ("healthy" if log_path is not None else "degraded")
        initial_capture_error = initial_capture_error or (
            "log_unavailable" if initial_capture_health != "healthy" else None
        )
    try:
        initial_inventory_revision, _initial_inventory = load_inventory(machine_runtime)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        initial_inventory_revision = None
    pid_path = machine_runtime.paths["pid"]
    current_identity = _active_machine_identity(machine_runtime)
    if current_identity is not None and current_identity[0] != os.getpid():
        raise MachineAgentStartError(f"machine agent is already running with pid {current_identity[0]}.")
    started_at = utc_now()
    started_monotonic = time.monotonic()
    has_reported_ready = False
    control_plane: _MachineControlPlane | None = None
    project_io_executor: ProjectIOExecutor | None = None
    idle_job_supervisor: IdleJobSupervisor | None = None
    scheduler_wakeup: _SchedulerWake | None = None
    diagnostic_recovery_stop = threading.Event()
    diagnostic_recovery_thread: threading.Thread | None = None
    # Empty until the first signal, guarded idle exit or exception closes the slot.
    decision: dict[str, tuple[int] | None] = {}
    has_consumed_binding = False
    policy_revision_requested = agent_config.revision
    policy_revision_acknowledged: int | None = None
    observed_agent_mode = agent_config.agent_mode
    observed_inventory_revision = initial_inventory_revision
    reconciled_project_ids: list[str] = []
    reconciled_inventory_revision: int | None = None
    reconciled_registry_revision: int | None = None
    reconciled_policy_revision: int | None = None
    enabled_project_ids: set[str] = set()
    enabled_projects_reconciled = False
    enablement_view_converged = False
    readiness_view_initialized = False
    cycle_completed = False
    idle_since: float | None = None
    recovery_enrollment = None
    emitted_gpu_warning_fingerprint: str | None = None
    idle_shutdown_guard = None
    agent_revision = 0
    agent_revision_lock = threading.Lock()
    cleanup_steps: dict[str, dict[str, Any]] = {}
    cleanup_failures: list[str] = []
    capture_health_state = {
        "health": initial_capture_health,
        "error": initial_capture_error,
    }

    def capture_health_callback(health: str, error: str | None) -> None:
        if initial_reconciliation_degraded:
            capture_health_state["health"] = "degraded"
            capture_health_state["error"] = (
                "reconciliation_unavailable" if health == "healthy" else "reconciliation_and_capture_degraded"
            )
        else:
            capture_health_state["health"] = health
            capture_health_state["error"] = error
        publish_agent_evidence(
            capture_health=capture_health_state["health"],
            capture_error=capture_health_state["error"],
        )

    log_service = (
        AgentLogService(
            log_path,
            max_bytes=effective_log_max_bytes,
            capture_mode=capture_mode,
            health_callback=capture_health_callback,
        )
        if log_path is not None
        else None
    )

    def publish_agent_evidence(**evidence: object) -> bool:
        nonlocal agent_revision
        with agent_revision_lock:
            agent_revision += 1
            revision = agent_revision
        try:
            return update_diagnostic_evidence(
                machine_runtime,
                instance_id=instance_id,
                startup_sequence=startup_sequence,
                writer="agent",
                revision=revision,
                evidence=evidence,
            )
        except Exception:
            return False

    def write_managed_log(message: str) -> None:
        if log_service is None:
            return
        try:
            log_service.write(message)
        except Exception:
            return

    observation_retry_log_at: dict[str, float] = {}

    def log_observation_failure(stage: str, exc: Exception) -> None:
        now = time.monotonic()
        if now >= observation_retry_log_at.get(stage, 0.0):
            observation_retry_log_at[stage] = now + 60
            write_managed_log(f"machine agent {stage} failed: {type(exc).__name__}\n")

    def interrupt_idle_job() -> None:
        if idle_job_supervisor is not None:
            try:
                idle_job_supervisor.tick(DemandObservation("unknown", "observation_failed"))
            except (AttributeError, OSError, RuntimeError, TypeError, ValueError, KeyError):
                pass

    def request_stop(signum: int, _frame: object) -> None:
        # A nested handler can run even before this handler reaches its first line.
        if decision.setdefault("stop", candidate := (signum,)) is candidate:
            scheduler_wakeup.set()

    @contextmanager
    def retain_idle_shutdown_guard():
        try:
            yield
        finally:
            if idle_shutdown_guard is not None:
                idle_shutdown_guard.__exit__(None, None, None)

    with (
        retain_idle_shutdown_guard(),
        machine_runtime.scheduler_authority(blocking=False) as acquired,
        ExitStack() as service_context,
    ):
        if not acquired:
            raise RuntimeError("machine scheduler authority is already held.")
        if _activation_generation(machine_runtime) != generation:
            raise MachineAgentStartBlockedError("machine runtime identity changed during activation.")
        from ..notifications import notification_runtime

        service_context.enter_context(notification_runtime(machine_runtime.root))
        start_ticks = _pid_start_time_ticks(os.getpid())
        if start_ticks is None:
            raise RuntimeError("could not determine machine agent process identity.")
        previous_handlers = {signal.SIGTERM: None, signal.SIGINT: None, signal.SIGHUP: None}
        is_pid_published = False
        is_status_published = False
        primary_exception: BaseException | None = None
        primary_traceback = None

        def safe_error_facts(exc: BaseException) -> dict[str, Any]:
            try:
                facts = bounded_exception_evidence(exc)
            except BaseException:
                return {"exception_type": type(exc).__name__}
            return facts if isinstance(facts, dict) else {"exception_type": type(exc).__name__}

        def record_cleanup_step(name: str, exc: BaseException | None = None) -> None:
            if exc is None:
                cleanup_steps[name] = {"outcome": "succeeded"}
                return
            error_facts = safe_error_facts(exc)
            cleanup_steps[name] = {
                "outcome": "failed",
                "error_type": error_facts.get("exception_type", type(exc).__name__),
            }
            cleanup_failures.append(name)

        def run_cleanup_step(name: str, action: Callable[[], Any]) -> None:
            try:
                action()
            except BaseException as exc:
                record_cleanup_step(name, exc)
            else:
                record_cleanup_step(name)

        def require_agent_diagnostic_write(**evidence: object) -> None:
            if not publish_agent_evidence(**evidence):
                raise RuntimeError("agent diagnostic publication was rejected")

        try:
            project_io_executor = ProjectIOExecutor(machine_runtime, runtime_id=generation)
            project_io_executor.begin_epoch()
            machine_runtime.project_io_executor = project_io_executor
            scheduler_wakeup = _SchedulerWake()
            scheduler_wakeup.writer.setblocking(False)
            for signum in previous_handlers:
                previous_handlers[signum] = signal.signal(signum, request_stop)
            pid_path.write_text(str(os.getpid()), encoding="utf-8")
            is_pid_published = True
            # A launcher can return as soon as active status is visible. Retain
            # identity first so an immediate crash remains diagnosable.
            publish_agent_evidence(
                phase="active",
                admitted=True,
                pid=os.getpid(),
                pid_start_time_ticks=start_ticks,
                capture_health=capture_health_state["health"],
                capture_error=capture_health_state["error"],
                log_path=str(log_path) if log_path is not None else None,
                effective_log_max_bytes=effective_log_max_bytes,
                capture_mode=capture_mode,
            )
            _publish_process_status(
                machine_runtime,
                instance_id=instance_id,
                pid=os.getpid(),
                start_ticks=start_ticks,
                waiting_for_first_registration=True,
                runtime_id=generation,
                agent_version=startup_agent_version,
                configured_agent_mode=agent_config.agent_mode,
                observed_agent_mode=observed_agent_mode,
                policy_revision_requested=policy_revision_requested,
                policy_revision_acknowledged=policy_revision_acknowledged,
                inventory_revision=observed_inventory_revision,
                reconciled_project_ids=reconciled_project_ids,
                ready=False,
                diagnostic_startup_sequence=startup_sequence,
                diagnostic_log_path=str(log_path) if log_path is not None else None,
                effective_log_max_bytes=effective_log_max_bytes,
                capture_mode=capture_mode,
            )
            is_status_published = True
            from . import dispatch_loop as _dispatch
            from .idle_job import IdleJobSupervisor
            from .idle_job_integration import advance_machine_idle_job
            from .project_io.controller import ProjectIOController
            from .recovery_enrollment import RecoveryEnrollment

            control_plane_cls = globals().get("_MachineControlPlane")
            if control_plane_cls is None:
                from .control_plane import _MachineControlPlane as control_plane_cls

            recovery_enrollment = RecoveryEnrollment(machine_runtime)
            machine_runtime.recovery_enrollment = recovery_enrollment
            # Establish the sole Project-I/O owner before any control-plane
            # thread starts.  The lifecycle must never expose a production
            # window where the legacy authority supervisor can claim a turn.
            _dispatch._project_io_controller(machine_runtime)
            idle_job_supervisor = IdleJobSupervisor(machine_runtime, runtime_id=generation)
            try:
                recovery_thread = threading.Thread(
                    target=maintain_scheduler_diagnostics,
                    kwargs={
                        "runtime": machine_runtime,
                        "identity": (os.getpid(), instance_id, start_ticks),
                        "runtime_id": generation,
                        "stop_event": diagnostic_recovery_stop,
                    },
                    name="qexp-scheduler-diagnostic-recovery",
                    daemon=True,
                )
                recovery_thread.start()
                diagnostic_recovery_thread = recovery_thread
            except (OSError, RuntimeError):
                publish_scheduler_recovery_start_failure(
                    machine_runtime, runtime_id=generation, instance_id=instance_id
                )
            if log_service is not None:
                try:
                    log_service.start()
                except Exception as exc:
                    capture_health_state.update(health="degraded", error="log_service_start_failed")
                    publish_agent_evidence(capture_health="degraded", capture_error="log_service_start_failed")
                    write_managed_log(f"machine agent log service startup failed: {type(exc).__name__}\n")
            control_plane = control_plane_cls(
                machine_runtime,
                instance_id=instance_id,
                loop_interval=loop_interval,
                started_at=started_at,
                available_gpus=available_gpus,
                scheduler_wakeup=scheduler_wakeup,
                private_log=write_managed_log,
                publish_instance_evidence=lambda evidence: publish_agent_evidence(**dict(evidence)),
            )
            control_plane.start()
            while not decision:
                try:
                    control_plane.monitor_health()
                except Exception as exc:
                    # Health persistence and scheduler diagnostics are advisory;
                    # their failure must not stop the advancing lifecycle loop.
                    log_observation_failure("control_plane_health", exc)
                try:
                    project_io_executor.poll()
                except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                    log_observation_failure("project_io_poll", exc)
                try:
                    agent_config = load_agent_config(machine_runtime)
                    policy_revision_requested = agent_config.revision
                    observed_agent_mode = agent_config.agent_mode
                except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                    # Keep the last valid policy observation while the durable
                    # config is being repaired or published by another actor.
                    log_observation_failure("agent_config", exc)
                cycle_completed = False
                try:
                    recovery_enrollment.poll()
                except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                    # Local registry failure is retried without occupying the
                    # independent authority and heartbeat control loops.
                    log_observation_failure("recovery_enrollment", exc)
                if time.monotonic() >= machine_runtime.notification_next_pass_at:
                    cleanup_credentials(machine_runtime.root, limit=8, blocking=False)
                    machine_runtime.notification_next_pass_at = time.monotonic() + 5.0
                try:
                    with machine_runtime.migration_read_guard() as is_migration_clear:
                        if is_migration_clear:
                            _dispatch.dispatch_machine_cycle_locked(
                                machine_runtime,
                                available_gpus=available_gpus,
                                executor=executor,
                                instance_id=instance_id,
                                heartbeat_interval_seconds=loop_interval,
                                started_at=started_at,
                                supervise=False,
                                publish_snapshots=False,
                                poll_dormant_checkpoints=observed_agent_mode == "daemon",
                            )
                            cycle_completed = True
                            if not has_consumed_binding:
                                if getattr(machine_runtime, "project_io_executor", None) is not None:
                                    has_consumed_binding = machine_runtime.last_cycle_consumed_binding
                                elif machine_runtime.last_cycle_consumed_binding or _consume_first_registered_binding(
                                    machine_runtime
                                ):
                                    has_consumed_binding = True
                except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                    # A transient shared-root failure must not stop supervision of other projects.
                    log_observation_failure("dispatch", exc)
                try:
                    gpu_status = show_gpu_policy(machine_runtime)
                    gpu_warnings = gpu_status.get("warnings", [])
                    if gpu_warnings:
                        fingerprint = json.dumps(
                            {
                                "revision": gpu_status.get("revision"),
                                "discovered": gpu_status.get("discovered_gpu_ids"),
                                "warnings": gpu_warnings,
                            },
                            sort_keys=True,
                        )
                        if fingerprint != emitted_gpu_warning_fingerprint:
                            message = gpu_warnings[0].get("message") if isinstance(gpu_warnings[0], dict) else None
                            if isinstance(message, str) and message:
                                print(f"Warning: {message}", file=sys.stderr, flush=True)
                                write_managed_log(f"Warning: {message}\n")
                            emitted_gpu_warning_fingerprint = fingerprint
                except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                    log_observation_failure("gpu_policy", exc)
                enablement_view_converged = False
                ready = False
                lifecycle_lock_missed = False
                idle_delivered = False
                partition_observation: str | None = None
                try:
                    reconciliation = None
                    with machine_runtime.agent_lifecycle_guard(blocking=False) as lifecycle_acquired:
                        if lifecycle_acquired:
                            with machine_runtime.inventory_guard():
                                with machine_runtime.registry_guard():
                                    reconciliation = reconcile_live_bindings_locked(machine_runtime)
                    if reconciliation is None:
                        lifecycle_lock_missed = True
                        raise RuntimeError("machine lifecycle is changing; readiness will be retried.")
                    observed_inventory_revision = reconciliation.inventory_revision
                    registry_revision = reconciliation.registry_revision
                    observed_entries = reconciliation.entries
                    observed_bindings = reconciliation.bindings
                    enablement_view_converged = reconciliation.converged
                    machine_runtime.last_enablement_reconciliation_probe = _enablement_reconciliation_probe(
                        machine_runtime, reconciliation
                    )
                    if cycle_completed:
                        view_changed = (
                            not readiness_view_initialized
                            or not enabled_projects_reconciled
                            or reconciled_inventory_revision != observed_inventory_revision
                            or reconciled_registry_revision != registry_revision
                            or reconciled_policy_revision != policy_revision_requested
                            or (
                                project_io_executor is not None
                                and not enabled_project_ids.issubset(
                                    getattr(machine_runtime, "last_cycle_validated_project_ids", frozenset())
                                )
                            )
                        )
                        if view_changed:
                            enabled_project_ids = {
                                binding.project_id for binding in observed_bindings if binding.enabled
                            }
                            observed_binding_index = BindingIndex(observed_bindings)
                            matched_project_ids = set()
                            for entry in observed_entries:
                                binding, _conflict = observed_binding_index.match(entry)
                                if binding is not None:
                                    matched_project_ids.add(binding.project_id)
                                elif entry.enabled:
                                    enabled_project_ids.add(entry.project_id)
                            project_io_controller = getattr(machine_runtime, "project_io_controller", None)
                            if project_io_executor is not None and isinstance(
                                project_io_controller, ProjectIOController
                            ):
                                reconciled_project_ids = [
                                    binding.project_id
                                    for binding in observed_bindings
                                    if binding.enabled
                                    and binding.project_id in matched_project_ids
                                    and project_io_controller.validated_config(binding, registry_revision) is not None
                                ]
                            else:
                                reconciled_project_ids = [
                                    binding.project_id
                                    for binding in observed_bindings
                                    if binding.enabled
                                    and binding.project_id in matched_project_ids
                                    and machine_runtime.registration_status(binding).get("write_eligible", False)
                                ]
                            enabled_projects_reconciled = enablement_view_converged and enabled_project_ids.issubset(
                                set(reconciled_project_ids)
                            )
                            reconciled_inventory_revision = observed_inventory_revision
                            reconciled_registry_revision = registry_revision
                            reconciled_policy_revision = policy_revision_requested
                            readiness_view_initialized = True
                        if (
                            reconciled_inventory_revision == observed_inventory_revision
                            and reconciled_registry_revision == registry_revision
                            and reconciled_policy_revision == policy_revision_requested
                        ):
                            # A completed cycle acknowledges only the durable view
                            # whose enabled projects have been reconciled.
                            policy_revision_acknowledged = policy_revision_requested
                    partition_observation = (
                        _observe_unregistered_partitions(
                            machine_runtime,
                            observed_bindings,
                            continuation_due=idle_job_supervisor is not None and idle_job_supervisor.has_local_instance,
                        )
                        if cycle_completed and enablement_view_converged
                        else "blocked"
                    )
                    if idle_job_supervisor is not None:
                        idle_delivered = True
                        can_deliver = cycle_completed and not decision
                        advance_machine_idle_job(
                            idle_job_supervisor,
                            training=machine_runtime.last_cycle_training if can_deliver else "unknown",
                            gpu_observation=machine_runtime.cycle_gpu_observation if can_deliver else None,
                            instance_id=instance_id,
                            enablement_converged=enablement_view_converged,
                            partition_observation=partition_observation,
                        )
                    machine_only_ready = bool(
                        not enabled_project_ids
                        and agent_config.agent_mode == "daemon"
                        and cycle_completed
                        and enablement_view_converged
                        and policy_revision_acknowledged == policy_revision_requested
                        and idle_job_supervisor is not None
                        and _machine_only_recovery_complete(
                            machine_runtime, observed_bindings, partition_observation=partition_observation
                        )
                    )
                    ready = machine_only_ready or bool(
                        cycle_completed
                        and enablement_view_converged
                        and enabled_project_ids
                        and policy_revision_acknowledged == policy_revision_requested
                        and enabled_projects_reconciled
                        and (
                            project_io_executor is None
                            or enabled_project_ids.issubset(
                                getattr(machine_runtime, "last_cycle_validated_project_ids", frozenset())
                            )
                        )
                    )
                    if ready:
                        has_reported_ready = True
                    for warning in project_io_executor.scan_stalls.take_warnings():
                        write_managed_log(
                            json.dumps({"event": "ready_scan_stalled", "level": "warning", **warning}) + "\n"
                        )
                    _publish_process_status(
                        machine_runtime,
                        ready_scan_stalls=project_io_executor.scan_stalls.active(),
                        instance_id=instance_id,
                        pid=os.getpid(),
                        start_ticks=start_ticks,
                        waiting_for_first_registration=(not has_consumed_binding and not machine_only_ready),
                        runtime_id=generation,
                        agent_version=startup_agent_version,
                        configured_agent_mode=agent_config.agent_mode,
                        observed_agent_mode=observed_agent_mode,
                        policy_revision_requested=policy_revision_requested,
                        policy_revision_acknowledged=policy_revision_acknowledged,
                        inventory_revision=observed_inventory_revision,
                        reconciled_project_ids=reconciled_project_ids,
                        dormant_project_ids=machine_runtime.working_set.dormant_enabled_project_ids(),
                        started_at=started_at,
                        ready=ready,
                        diagnostic_startup_sequence=startup_sequence,
                        diagnostic_log_path=str(log_path) if log_path is not None else None,
                        effective_log_max_bytes=effective_log_max_bytes,
                        capture_mode=capture_mode,
                    )
                except (OSError, RuntimeError, ValueError, KeyError, TypeError):
                    machine_runtime.last_enablement_reconciliation_probe = _enablement_reconciliation_probe(
                        machine_runtime, None
                    )
                    if not idle_delivered:
                        interrupt_idle_job()
                    try:
                        _publish_process_status(
                            machine_runtime,
                            instance_id=instance_id,
                            pid=os.getpid(),
                            start_ticks=start_ticks,
                            waiting_for_first_registration=not has_consumed_binding,
                            runtime_id=generation,
                            agent_version=startup_agent_version,
                            configured_agent_mode=agent_config.agent_mode,
                            observed_agent_mode=observed_agent_mode,
                            policy_revision_requested=policy_revision_requested,
                            policy_revision_acknowledged=policy_revision_acknowledged,
                            inventory_revision=observed_inventory_revision,
                            reconciled_project_ids=reconciled_project_ids,
                            dormant_project_ids=machine_runtime.working_set.dormant_enabled_project_ids(),
                            started_at=started_at,
                            ready=False,
                            diagnostic_startup_sequence=startup_sequence,
                            diagnostic_log_path=str(log_path) if log_path is not None else None,
                            effective_log_max_bytes=effective_log_max_bytes,
                            capture_mode=capture_mode,
                        )
                    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
                        pass
                try:
                    # Dispatch can take a full multi-project cycle. Consume the
                    # service's latest completion before deciding to stay alive.
                    recovery_enrollment.poll()
                    is_idle = idle_exit.can_exit_when_idle(machine_runtime, has_consumed_binding=has_consumed_binding)
                except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                    log_observation_failure("idle_exit", exc)
                    is_idle = False
                if is_idle:
                    if idle_since is None:
                        idle_since = time.monotonic()
                    elif time.monotonic() - idle_since >= loop_interval:
                        idle_shutdown_guard = idle_exit.confirm_idle_shutdown(
                            machine_runtime,
                            has_consumed_binding=has_consumed_binding,
                            available_gpus=available_gpus,
                            executor=executor,
                            instance_id=instance_id,
                            loop_interval=loop_interval,
                            started_at=started_at,
                        )
                        if idle_shutdown_guard is not None:
                            decision.setdefault("stop", None)
                            break
                        idle_since = None
                else:
                    idle_since = None
                pending_wait = getattr(machine_runtime, "pending_launch_wait_seconds", None)
                wait_seconds = pending_wait(loop_interval) if callable(pending_wait) else loop_interval
                if idle_job_supervisor is not None:
                    wait_seconds = idle_job_supervisor.pending_wait_seconds(wait_seconds)
                project_io_controller = getattr(machine_runtime, "project_io_controller", None)
                if isinstance(project_io_controller, ProjectIOController):
                    try:
                        wait_seconds = project_io_controller.pending_wait_seconds(wait_seconds)
                    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
                        pass
                if recovery_enrollment is not None and any(
                    not capture.is_parked for capture in recovery_enrollment._captures.values()
                ):
                    wait_seconds = min(wait_seconds, 0.1)
                if lifecycle_lock_missed or partition_observation == "pending":
                    wait_seconds = min(wait_seconds, 0.1)
                elif (
                    not has_reported_ready
                    and not ready
                    and idle_since is None
                    and (observed_agent_mode == "daemon" or bool(enabled_project_ids) or not enablement_view_converged)
                    and time.monotonic() - started_monotonic < min(loop_interval * 3.0, 15.0)
                ):
                    wait_seconds = min(wait_seconds, 0.2)
                scheduler_wakeup.wait(wait_seconds)
        except BaseException as exc:
            decision.setdefault("stop", None)
            primary_exception = exc
            primary_traceback = exc.__traceback__
            interrupt_idle_job()
            try:
                exception_text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            except BaseException:
                exception_text = f"{type(exc).__name__}\n"
            write_managed_log(exception_text)
        finally:
            diagnostic_recovery_stop.set()
            claim = decision["stop"]
            handled_signal = claim[0] if claim is not None else None
            frozen_stop_reason = (
                "unhandled_exception"
                if primary_exception is not None
                else "stopped_by_signal"
                if handled_signal is not None
                else "idle"
            )
            primary_exception_evidence = safe_error_facts(primary_exception) if primary_exception is not None else None

            # Fence Project I/O authority before any cleanup that may itself
            # block. Later shutdown performs the bounded signal/reap sequence.
            if project_io_executor is None:
                record_cleanup_step("project_io_executor_fence")
            else:
                run_cleanup_step("project_io_executor_fence", project_io_executor.fence_epoch)
            if diagnostic_recovery_thread is not None:
                diagnostic_recovery_thread.join(timeout=0.1)

            def publish_stopping_evidence() -> None:
                evidence: dict[str, object] = {
                    "phase": "stopping",
                    "admitted": False,
                    "pid": os.getpid(),
                    "pid_start_time_ticks": start_ticks,
                    "capture_health": capture_health_state["health"],
                    "capture_error": capture_health_state["error"],
                    "log_path": str(log_path) if log_path is not None else None,
                    "effective_log_max_bytes": effective_log_max_bytes,
                    "capture_mode": capture_mode,
                    "stop_reason": frozen_stop_reason,
                    "cleanup_outcome": "pending",
                }
                if handled_signal is not None:
                    evidence["handled_signal"] = handled_signal
                if primary_exception_evidence is not None:
                    evidence["primary_exception"] = primary_exception_evidence
                require_agent_diagnostic_write(**evidence)

            # Record the transition before stopping any long-lived service.
            run_cleanup_step("publish_stopping_evidence", publish_stopping_evidence)
            if recovery_enrollment is not None:
                run_cleanup_step("recovery_enrollment_stop", recovery_enrollment.stop)

            if control_plane is None:
                record_cleanup_step("control_plane_stop")
            else:
                run_cleanup_step("control_plane_stop", control_plane.stop)

            def close_attempt_supervision() -> None:
                coordinator = getattr(machine_runtime, "attempt_supervision_coordinator", None)
                if coordinator is not None:
                    coordinator.close()

            run_cleanup_step("attempt_supervision_coordinator_close", close_attempt_supervision)

            def close_progress_observation() -> None:
                controller = getattr(machine_runtime, "project_io_controller", None)
                if controller is not None and isinstance(controller, ProjectIOController):
                    controller.progress.close()

            run_cleanup_step("progress_observation_close", close_progress_observation)

            def close_machine_only_partition_scan() -> None:
                previous_scan = getattr(machine_runtime, "_machine_only_partition_scan", None)
                if previous_scan is None:
                    return
                previous_scan[1].close()
                machine_runtime._machine_only_partition_scan = None

            run_cleanup_step("machine_only_partition_scan_close", close_machine_only_partition_scan)

            def shutdown_idle_job() -> None:
                if idle_job_supervisor is not None and not idle_job_supervisor.shutdown():
                    raise RuntimeError("Idle Job supervisor shutdown failed.")

            run_cleanup_step("idle_job_supervisor_shutdown", shutdown_idle_job)

            if project_io_executor is None:
                record_cleanup_step("project_io_executor_shutdown")
            else:
                run_cleanup_step("project_io_executor_shutdown", project_io_executor.shutdown)

            def publish_project_stops() -> None:
                expected_identity = (os.getpid(), instance_id, start_ticks)
                if _active_machine_identity(machine_runtime) != expected_identity:
                    return
                if project_io_executor is None:
                    raise RuntimeError("Project stop publication requires the isolated executor.")
                from .project_io.supervision.lease_and_running import publish_project_stop_snapshots

                publish_project_stop_snapshots(
                    machine_runtime,
                    project_io_executor,
                    instance_id=instance_id,
                    available_gpus=available_gpus,
                    heartbeat_interval_seconds=loop_interval,
                    started_at=started_at,
                    stop_reason=frozen_stop_reason,
                )

            run_cleanup_step("project_stop_publications", publish_project_stops)

            expected_identity = (os.getpid(), instance_id, start_ticks)

            def publish_local_stopped_status() -> None:
                if not is_status_published or _active_machine_identity(machine_runtime) != expected_identity:
                    return
                atomic_replace(
                    machine_runtime.paths["agent"] / "status.json",
                    {
                        "machine_agent": {
                            "instance_id": instance_id,
                            "pid": None,
                            "pid_start_time_ticks": start_ticks,
                            "state": "stopped",
                            "waiting_for_first_registration": False,
                            "runtime_id": generation,
                            "configured_agent_mode": agent_config.agent_mode,
                            "observed_agent_mode": observed_agent_mode,
                            "policy_revision_requested": policy_revision_requested,
                            "policy_revision_acknowledged": policy_revision_acknowledged,
                            "inventory_revision": observed_inventory_revision,
                            "reconciled_project_ids": reconciled_project_ids,
                            "ready": False,
                            "stop_reason": frozen_stop_reason,
                            "diagnostic_startup_sequence": startup_sequence,
                            "diagnostic_log_path": str(log_path) if log_path is not None else None,
                            "effective_log_max_bytes": effective_log_max_bytes,
                            "capture_mode": capture_mode,
                        }
                    },
                )

            run_cleanup_step("local_stopped_status", publish_local_stopped_status)

            def remove_owned_pid() -> None:
                if not is_pid_published:
                    return
                try:
                    recorded_pid = int(pid_path.read_text(encoding="utf-8").strip())
                except (OSError, ValueError):
                    return
                if recorded_pid != os.getpid():
                    return
                if _active_machine_identity(machine_runtime) == expected_identity:
                    pid_path.unlink(missing_ok=True)
                    return
                try:
                    stopped_status = read_json(machine_runtime.paths["agent"] / "status.json").get("machine_agent", {})
                except (OSError, RuntimeError, ValueError, TypeError):
                    return
                if (
                    stopped_status.get("state") == "stopped"
                    and stopped_status.get("instance_id") == instance_id
                    and stopped_status.get("pid") is None
                    and stopped_status.get("pid_start_time_ticks") == start_ticks
                ):
                    pid_path.unlink(missing_ok=True)

            run_cleanup_step("identity_checked_pid_removal", remove_owned_pid)

            def release_idle_shutdown_guard() -> None:
                nonlocal idle_shutdown_guard
                if idle_shutdown_guard is not None:
                    guard = idle_shutdown_guard
                    idle_shutdown_guard = None
                    guard.__exit__(None, None, None)

            run_cleanup_step("idle_shutdown_guard_release", release_idle_shutdown_guard)

            for signum, previous in reversed(previous_handlers.items()):
                step = f"restore_{signum.name.lower()}_handler"
                if previous is None:
                    record_cleanup_step(step)
                else:
                    run_cleanup_step(step, lambda: signal.signal(signum, previous))

            if scheduler_wakeup is not None:
                run_cleanup_step("scheduler_wake_writer_close", scheduler_wakeup.writer.close)
                run_cleanup_step("scheduler_wake_reader_close", scheduler_wakeup.reader.close)

            if log_service is None:
                record_cleanup_step("log_service_final_check")
                record_cleanup_step("log_service_stop")
            else:

                def final_log_check() -> None:
                    try:
                        signal_detail = f" (signal={handled_signal})" if handled_signal is not None else ""
                        if not log_service.write(f"machine agent stopping: {frozen_stop_reason}{signal_detail}\n"):
                            raise OSError("final managed log write failed")
                    except BaseException:
                        capture_health_state.update(health="degraded", error="final_log_check_failed")
                        publish_agent_evidence(capture_health="degraded", capture_error="final_log_check_failed")
                        raise

                def stop_log_service() -> None:
                    try:
                        if not log_service.stop():
                            raise OSError("final managed log rotation or shutdown failed")
                    except BaseException:
                        capture_health_state.update(health="degraded", error="log_service_stop_failed")
                        publish_agent_evidence(capture_health="degraded", capture_error="log_service_stop_failed")
                        raise

                run_cleanup_step("log_service_final_check", final_log_check)
                run_cleanup_step("log_service_stop", stop_log_service)

            final_evidence: dict[str, object] = {
                "phase": "stopped",
                "admitted": False,
                "pid": None,
                "pid_start_time_ticks": start_ticks,
                "capture_health": capture_health_state["health"],
                "capture_error": capture_health_state["error"],
                "log_path": str(log_path) if log_path is not None else None,
                "effective_log_max_bytes": effective_log_max_bytes,
                "capture_mode": capture_mode,
                "stop_reason": frozen_stop_reason,
                "cleanup_outcome": "failed" if cleanup_failures else "succeeded",
                "cleanup_steps": dict(cleanup_steps),
                "finalized_at": utc_now(),
            }
            if handled_signal is not None:
                final_evidence["handled_signal"] = handled_signal
            if primary_exception_evidence is not None:
                final_evidence["primary_exception"] = primary_exception_evidence
            try:
                if not publish_agent_evidence(**final_evidence):
                    cleanup_failures.append("final_diagnostic_publication")
            except BaseException:
                cleanup_failures.append("final_diagnostic_publication")

        if primary_exception is not None:
            raise primary_exception.with_traceback(primary_traceback)
        if cleanup_failures:
            raise MachineAgentStopError("machine agent cleanup failed in step(s): " + ", ".join(cleanup_failures))


def _prepare_runtime_inventory_locked(machine_runtime: MachineRuntime) -> None:
    """Convert an eligible local v1 inventory before spawning the agent."""
    from .inventory_migration import migrate_v1_inventory_locked

    with machine_runtime.config_guard():
        with machine_runtime.inventory_guard():
            with machine_runtime.registry_guard():
                outcome = migrate_v1_inventory_locked(machine_runtime)
    if outcome.status == "failed":
        raise MachineAgentStartError(outcome.error or "Local v1 inventory migration failed.")


def _start_machine_agent_locked(
    machine_runtime: MachineRuntime,
    *,
    available_gpus: list[int] | None = None,
    loop_interval: float | None = None,
    stdin=None,
    stdout=None,
    stderr=None,
    inspect_projects: bool = True,
    sleep: Callable[[float], None] | None = None,
    on_status: Callable[[dict[str, Any]], None] | None = None,
):
    status_options = {} if inspect_projects else {"inspect_projects": False}
    status = get_machine_agent_status(machine_runtime, **status_options)
    if status["is_running"]:
        raise RuntimeError(f"machine agent is already running with pid {status['pid']}.")
    _prepare_runtime_inventory_locked(machine_runtime)
    from .process import spawn_machine_agent_process

    spawn_kwargs: dict[str, Any] = {
        "available_gpus": available_gpus,
        "loop_interval": loop_interval,
        "stdin": stdin,
        "stdout": stdout,
        "stderr": stderr,
    }
    if sleep is not None:
        spawn_kwargs["sleep"] = sleep
    if on_status is not None:
        spawn_kwargs["on_status"] = on_status
    return spawn_machine_agent_process(machine_runtime, **spawn_kwargs)


def start_machine_agent(
    runtime: MachineRuntime | str | Path | None = None,
    *,
    available_gpus: list[int] | None = None,
    loop_interval: float | None = None,
    stdin=None,
    stdout=None,
    stderr=None,
    sleep: Callable[[float], None] | None = None,
    on_status: Callable[[dict[str, Any]], None] | None = None,
):
    """Spawn the unique persistent machine agent."""
    machine_runtime = runtime if isinstance(runtime, MachineRuntime) else MachineRuntime(runtime)
    machine_runtime.require_initialized()
    if machine_runtime.paths["replacement_transaction"].exists():
        raise MachineAgentStartBlockedError("machine agent start is blocked by a pending machine replacement.")
    start_kwargs: dict[str, Any] = {
        "available_gpus": available_gpus,
        "loop_interval": loop_interval,
        "stdin": stdin,
        "stdout": stdout,
        "stderr": stderr,
    }
    if sleep is not None:
        start_kwargs["sleep"] = sleep
    if on_status is not None:
        start_kwargs["on_status"] = on_status
    with machine_runtime.agent_lifecycle_guard():
        return _start_machine_agent_locked(machine_runtime, **start_kwargs)


def ensure_machine_agent_started(
    runtime: MachineRuntime | str | Path | None = None,
    *,
    available_gpus: list[int] | None = None,
    loop_interval: float | None = None,
    stdin=None,
    stdout=None,
    stderr=None,
    inspect_projects: bool = True,
    verify_locked: Callable[[], object] | None = None,
    allow_start: bool = True,
    sleep: Callable[[float], None] | None = None,
    on_status: Callable[[dict[str, Any]], None] | None = None,
):
    """Return the running agent status, starting it atomically when absent."""
    machine_runtime = runtime if isinstance(runtime, MachineRuntime) else MachineRuntime(runtime)
    machine_runtime.require_initialized()
    if machine_runtime.paths["replacement_transaction"].exists():
        raise MachineAgentStartBlockedError("machine agent start is blocked by a pending machine replacement.")
    status_options = {} if inspect_projects else {"inspect_projects": False}
    with machine_runtime.agent_lifecycle_guard():
        if verify_locked is not None:
            verify_locked()
        machine_runtime.activation_wake.publish_locked()
        status = get_machine_agent_status(machine_runtime, **status_options)
        if status["is_running"]:
            return None, status
        if not allow_start:
            raise MachineAgentStartBlockedError(
                "The local agent is stopped; starting the machine agent requires explicit confirmation. Run qexp agent start to start it."
            )
        try:
            start_kwargs: dict[str, Any] = {
                "available_gpus": available_gpus,
                "loop_interval": loop_interval,
                "stdin": stdin,
                "stdout": stdout,
                "stderr": stderr,
                **status_options,
            }
            if sleep is not None:
                start_kwargs["sleep"] = sleep
            if on_status is not None:
                start_kwargs["on_status"] = on_status
            process = _start_machine_agent_locked(machine_runtime, **start_kwargs)
        except RuntimeError:
            status = get_machine_agent_status(machine_runtime, **status_options)
            if status["is_running"]:
                return None, status
            raise
        return process, {**get_machine_agent_status(machine_runtime, **status_options), "pid": process.pid}


def _require_stale_agent_pid(runtime: MachineRuntime) -> None:
    """Called under scheduler exclusion when no signal target could be verified."""
    pid = _strict_agent_pid(runtime)
    if pid is None:
        return
    ticks = _strict_pid_start_time_ticks(pid)
    if ticks is None:
        return
    record = read_json(runtime.paths["agent"] / "status.json")
    status = record.get("machine_agent") if isinstance(record, dict) else None
    if (
        isinstance(status, dict)
        and type(status.get("pid")) is int
        and status["pid"] == pid
        and type(status.get("pid_start_time_ticks")) is int
        and status["pid_start_time_ticks"] != ticks
    ):
        return
    raise MachineAgentStopError(f"recovery_blocked: cannot verify machine agent ownership of live pid {pid}.")


def _emit_lifecycle_status(
    on_status: Callable[[dict[str, Any]], None] | None,
    payload: dict[str, Any],
) -> None:
    if on_status is None:
        return
    try:
        on_status(payload)
    except Exception:
        return


def _stop_machine_agent_locked(
    machine_runtime: MachineRuntime,
    *,
    timeout: float,
    sleep: Callable[[float], None] | None = None,
    on_status: Callable[[dict[str, Any]], None] | None = None,
) -> bool:
    from ..runtime.resources.idle_job import read_idle_job_ownership
    from .idle_job import DEFAULT_SHUTDOWN_EXTRA_SECONDS, IdleJobSupervisor
    from .idle_job_config import load_idle_job_config

    try:
        has_idle_job = read_idle_job_ownership(machine_runtime.root) is not None
        idle_config = load_idle_job_config(machine_runtime)
        if has_idle_job or idle_config.enabled:
            timeout += idle_config.stop_timeout_seconds + DEFAULT_SHUTDOWN_EXTRA_SECONDS
    except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
        raise MachineAgentStopError("recovery_blocked: Idle Job ownership cannot be verified.") from exc

    identity = _active_machine_identity(machine_runtime)

    def reclaim_stopped_agent() -> None:
        try:
            with exclusive(machine_runtime.paths["scheduler_lock"], blocking=False) as stopped:
                if not stopped:
                    raise MachineAgentStopError("recovery_blocked: machine scheduler authority is held.")
                if identity is None:
                    _require_stale_agent_pid(machine_runtime)
                if read_idle_job_ownership(machine_runtime.root) is not None:
                    _emit_lifecycle_status(on_status, {"phase": "idle_job_cleanup"})
                    supervisor_kwargs = {"sleep": sleep} if sleep is not None else {}
                    if not IdleJobSupervisor(machine_runtime, **supervisor_kwargs).shutdown(timeout_seconds=timeout):
                        raise MachineAgentStopError("recovery_blocked: Idle Job cleanup could not be confirmed.")
                if identity is None:
                    machine_runtime.paths["pid"].unlink(missing_ok=True)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise MachineAgentStopError(
                "recovery_blocked: machine agent or Idle Job ownership cannot be verified."
            ) from exc

    if identity is None:
        reclaim_stopped_agent()
        return False
    pid, _instance_id, start_ticks = identity
    _emit_lifecycle_status(on_status, {"phase": "stopping", "pid": pid})
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        reclaim_stopped_agent()
        return True
    except OSError as exc:
        raise MachineAgentStopError(f"machine agent {pid} could not be signalled: {exc}") from exc

    def still_running() -> bool:
        ticks = _pid_start_time_ticks(pid)
        if ticks is None:
            try:
                ticks = _strict_pid_start_time_ticks(pid)
            except (OSError, ValueError) as exc:
                raise MachineAgentStopError(f"recovery_blocked: cannot confirm exit of machine agent {pid}.") from exc
        return ticks == start_ticks

    deadline = time.monotonic() + timeout
    while still_running() and time.monotonic() < deadline:
        (time.sleep if sleep is None else sleep)(0.05)
    if still_running():
        health = read_control_plane_health(
            machine_runtime.root,
            instance_id=identity[1],
            thread_alive=None,
        )
        heartbeat = health.get("heartbeat")
        heartbeat = heartbeat if isinstance(heartbeat, dict) else {}
        raise MachineAgentStopError(
            "recovery_blocked: "
            f"machine agent {pid} instance {identity[1]!r} did not stop within {timeout} seconds; "
            f"heartbeat_state={heartbeat.get('state', 'unknown')!r} "
            f"heartbeat_thread_alive={heartbeat.get('thread_alive')!r}."
        )
    reclaim_stopped_agent()
    return True


def stop_machine_agent(
    runtime: MachineRuntime | str | Path | None = None,
    *,
    timeout: float = 10.0,
    sleep: Callable[[float], None] | None = None,
    on_status: Callable[[dict[str, Any]], None] | None = None,
) -> bool:
    """Request a graceful machine-agent stop and wait for the process to exit."""
    machine_runtime = runtime if isinstance(runtime, MachineRuntime) else MachineRuntime(runtime)
    machine_runtime.require_initialized()
    stop_kwargs: dict[str, Any] = {"timeout": timeout}
    if sleep is not None:
        stop_kwargs["sleep"] = sleep
    if on_status is not None:
        stop_kwargs["on_status"] = on_status
    with machine_runtime.agent_lifecycle_guard():
        return _stop_machine_agent_locked(machine_runtime, **stop_kwargs)


_DRAIN_PROJECT_IO_OPERATIONS = frozenset(
    {
        "scheduler_claim",
        "scheduler_launch_authorize",
        "scheduler_reservation_reconcile",
        "authority_service",
        "authority_renewal",
        "authority_orphan_recovery",
        "authority_termination_commit",
        "authority_terminal_observe",
        "authority_terminal_publish",
        "authority_running_publish",
        "maintenance_flush_event",
    }
)


def inspect_local_project_io_drain(runtime: MachineRuntime, binding: ProjectBinding) -> list[str]:
    """Read durable in-flight work that can create or consume local Attempt evidence."""
    executor = ProjectIOExecutor(runtime, runtime_id=runtime.observe_instance_id())
    epoch = executor._load_epoch(missing_ok=True)
    requests, processes, results = executor._scan_records()
    if not requests:
        return []
    if epoch is None or executor._status_from_records(epoch, requests, processes, results)["envelope"] == "unknown":
        return ["project_io_unavailable"]
    blockers = []
    for request in requests.values():
        if request.project_id != binding.project_id:
            continue
        if (
            request.canonical_shared_root != str(binding.shared_root)
            or request.registration_generation != binding.generation
        ):
            blockers.append(f"project_io_ownership_unavailable:{request.request_id}")
        elif request.operation_kind in _DRAIN_PROJECT_IO_OPERATIONS:
            blockers.append(f"{request.operation_kind}:{request.request_id}")
    return blockers


def machine_drain_blockers(runtime: MachineRuntime, bindings, *, timeout: float = 10.0) -> list[str]:
    """Observe machine-wide reservations, queued I/O and recovery partitions."""
    from contextlib import closing

    from ..runtime.authority_scan import iter_evidence_files
    from .drain_inspection import inspect_local_drain

    executor = ProjectIOExecutor(runtime, runtime_id=runtime.observe_instance_id())
    epoch = executor._load_epoch(missing_ok=True)
    requests, processes, results = executor._scan_records()
    if requests and (
        epoch is None or executor._status_from_records(epoch, requests, processes, results)["envelope"] == "unknown"
    ):
        return ["project_io_unavailable"]
    registered = {item.project_id: item for item in bindings}
    for request in requests.values():
        owner = registered.get(request.project_id)
        if request.project_id == "@idle-decision" and request.operation_kind == "idle_decision_guard":
            continue
        if (
            owner is None
            or request.registration_generation != owner.generation
            or request.canonical_shared_root != str(owner.shared_root)
            or request.operation_kind in _DRAIN_PROJECT_IO_OPERATIONS
        ):
            return ["project_io_pending", f"{request.operation_kind}:{request.request_id}"]

    # The global lanes include reservations without any registered owner.
    for lane in ("active", "provisional", "cpu_active", "cpu_provisional"):
        with closing(iter_evidence_files(runtime.paths[lane], recursive=True)) as evidence:
            if (reservation := next(evidence, None)) is not None:
                return ["local_reservations_pending", f"{lane}:{reservation.stem}"]
    deadline = time.monotonic() + timeout
    state = _observe_unregistered_partitions(runtime, bindings)
    while state == "pending" and time.monotonic() < deadline:
        state = _observe_unregistered_partitions(runtime, bindings, continuation_due=True)
    if state != "clear":
        return ["unregistered_partition_unverified"]
    for item in bindings:
        inspection = inspect_local_drain(runtime, item.project_id, item.shared_root, item)
        blockers = runtime.binding_blockers(item, read_only=True)
        if inspection["state"] != "drained" or blockers:
            return ["project_drain_incomplete", str(item.shared_root.parent), *blockers]

    return []


def _retire_drained_terminal_observations(
    runtime: MachineRuntime,
    bindings: Sequence[ProjectBinding],
    *,
    runtime_id: str,
) -> None:
    """Retire read-only terminal observations emitted right before agent stop on drained Projects."""
    from .drain_inspection import inspect_local_drain

    executor = ProjectIOExecutor(runtime, runtime_id=runtime_id)
    epoch = executor._load_epoch(missing_ok=True)
    if epoch is None or epoch.active:
        return
    requests, _processes, _results = executor._scan_records()
    if not any(request.operation_kind == "authority_terminal_observe" for request in requests.values()):
        return
    registered = {item.project_id: item for item in bindings}
    drained_projects: dict[str, bool] = {}
    for request in requests.values():
        if request.operation_kind != "authority_terminal_observe":
            continue
        owner = registered.get(request.project_id)
        if (
            owner is None
            or owner.enabled
            or request.registration_generation != owner.generation
            or request.canonical_shared_root != str(owner.shared_root)
        ):
            continue
        is_drained = drained_projects.get(owner.project_id)
        if is_drained is None:
            inspection = inspect_local_drain(runtime, owner.project_id, owner.shared_root, owner)
            is_drained = inspection["state"] == "drained" and not runtime.binding_blockers(owner, read_only=True)
            drained_projects[owner.project_id] = is_drained
        if is_drained:
            executor.resolve_stale_authority_terminal_observe(request.request_id, request)


def _wait_for_active_writer_capture_completion(
    runtime: MachineRuntime,
    bindings: Sequence[ProjectBinding],
    *,
    timeout: float,
    sleep: Callable[[float], None] | None = None,
    on_status: Callable[[dict[str, Any]], None] | None = None,
) -> None:
    """Let a running daemon finish initial writer-capture enrollment before stopping it."""
    from ..runtime.authority_scan import is_path_present
    from ..runtime.responsibility_capture import GENERATION_FILE
    from ..runtime.responsibility_completion import read_capture_completion

    deadline = time.monotonic() + max(0.0, timeout)
    while True:
        if _active_machine_identity(runtime) is None:
            return
        pending = False
        for item in bindings:
            project_root = runtime.project_paths(item.project_id)["root"]
            try:
                if is_path_present(project_root / GENERATION_FILE) or read_capture_completion(project_root) is None:
                    pending = True
                    break
            except (OSError, RuntimeError, ValueError, KeyError, TypeError):
                return
        if not pending or time.monotonic() >= deadline:
            return
        _emit_lifecycle_status(on_status, {"phase": "writer_capture"})
        (time.sleep if sleep is None else sleep)(min(0.05, max(0.0, deadline - time.monotonic())))


def stop_drained_machine_agent(
    runtime: MachineRuntime,
    binding: ProjectBinding,
    *,
    expected_registry_revision: int,
    timeout: float = 10.0,
    sleep: Callable[[float], None] | None = None,
    on_status: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Stop only after a guarded census proves that every binding is disabled and drained."""
    from contextlib import closing

    from ..runtime.authority_scan import is_path_present, iter_evidence_files
    from .drain_inspection import inspect_local_drain

    def blocked(reason: str, blockers: list[str] | None = None) -> dict[str, Any]:
        return {"status": "blocked", "reason": reason, "blockers": blockers or []}

    def matches(roster) -> bool:
        return (
            roster.converged
            and roster.registry_revision == expected_registry_revision
            and binding in roster.bindings
            and not binding.enabled
        )

    try:
        runtime_id = runtime.observe_instance_id()
        roster = observe_live_bindings(runtime, runtime_id=runtime_id)
        if not matches(roster):
            return blocked("registry_changed")
        enabled = [str(item.shared_root.parent) for item in roster.bindings if item.enabled]
        if enabled:
            return blocked("other_projects_enabled", enabled)
        # Shared registration reads stay outside the machine lifecycle lock.
        eligible_project_ids: set[str] = set()
        for item in roster.bindings:
            authority = runtime.registration_status(item, runtime_id=runtime_id)
            if authority["state"] not in {"eligible", "expired"} or authority["generation"] != item.generation:
                return blocked("registration_unavailable", [str(item.shared_root.parent)])
            if authority["state"] == "eligible":
                eligible_project_ids.add(item.project_id)

        if _active_machine_identity(runtime) is not None and eligible_project_ids:
            capture_kwargs: dict[str, Any] = {"timeout": timeout}
            if sleep is not None:
                capture_kwargs["sleep"] = sleep
            if on_status is not None:
                capture_kwargs["on_status"] = on_status
            _wait_for_active_writer_capture_completion(
                runtime,
                [item for item in roster.bindings if item.project_id in eligible_project_ids],
                **capture_kwargs,
            )

        with runtime.agent_lifecycle_guard():
            if any(
                is_path_present(runtime.paths[key]) for key in ("replacement_transaction", "registration_transaction")
            ):
                return blocked("registration_transition_pending")
            current = observe_live_bindings(runtime, runtime_id=runtime_id)
            if not matches(current) or current.bindings != roster.bindings:
                return blocked("registry_changed")

            _emit_lifecycle_status(on_status, {"phase": "drain_blockers"})
            blockers = machine_drain_blockers(runtime, current.bindings, timeout=timeout)
            if blockers:
                return blocked(blockers[0], blockers[1:])

            if _active_machine_identity(runtime) is None:
                with exclusive(runtime.paths["scheduler_lock"], blocking=False) as scheduler_stopped:
                    if not scheduler_stopped:
                        return blocked("agent_ownership_unavailable")
            stop_kwargs: dict[str, Any] = {"timeout": timeout}
            if sleep is not None:
                stop_kwargs["sleep"] = sleep
            if on_status is not None:
                stop_kwargs["on_status"] = on_status
            stopped = _stop_machine_agent_locked(runtime, **stop_kwargs)
            _retire_drained_terminal_observations(runtime, current.bindings, runtime_id=runtime_id)
            post_stop_blockers = machine_drain_blockers(runtime, current.bindings, timeout=timeout)
            if post_stop_blockers:
                return blocked(post_stop_blockers[0], post_stop_blockers[1:])
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError, RecursionError) as exc:
        return blocked("agent_stop_unverified", [str(exc)])
    return {"status": "stopped" if stopped else "already_stopped", "reason": None, "blockers": []}


def restart_machine_agent(
    runtime: MachineRuntime | str | Path | None = None,
    *,
    available_gpus: list[int] | None = None,
    loop_interval: float | None = None,
    stdin=None,
    stdout=None,
    stderr=None,
    sleep: Callable[[float], None] | None = None,
    on_status: Callable[[dict[str, Any]], None] | None = None,
):
    """Replace a running machine agent without treating it as a cold start."""
    machine_runtime = runtime if isinstance(runtime, MachineRuntime) else MachineRuntime(runtime)
    machine_runtime.require_initialized()
    with machine_runtime.agent_lifecycle_guard():
        if machine_runtime.paths["replacement_transaction"].exists():
            raise MachineAgentStartBlockedError("machine agent restart is blocked by a pending machine replacement.")
        identity = _active_machine_identity(machine_runtime)
        previous_pid = identity[0] if identity is not None else None
        stop_kwargs: dict[str, Any] = {"timeout": 10.0}
        if sleep is not None:
            stop_kwargs["sleep"] = sleep
        if on_status is not None:
            stop_kwargs["on_status"] = on_status
        _stop_machine_agent_locked(machine_runtime, **stop_kwargs)
        _emit_lifecycle_status(on_status, {"phase": "starting"})
        start_kwargs: dict[str, Any] = {
            "available_gpus": available_gpus,
            "loop_interval": loop_interval,
            "stdin": stdin,
            "stdout": stdout,
            "stderr": stderr,
        }
        if sleep is not None:
            start_kwargs["sleep"] = sleep
        if on_status is not None:
            start_kwargs["on_status"] = on_status
        process = _start_machine_agent_locked(machine_runtime, **start_kwargs)
        process.previous_pid = previous_pid
        return process


# Public lifecycle entry point retained for internal test and CLI orchestration.
def dispatch_machine_cycle_locked(*args, **kwargs):
    from . import dispatch_loop

    return dispatch_loop.dispatch_machine_cycle_locked(*args, **kwargs)


def __getattr__(name: str) -> Any:
    if name == "display_demand_detail":
        from .idle_job_diagnostics import display_demand_detail

        return display_demand_detail
    if name == "_MachineControlPlane":
        from .control_plane import _MachineControlPlane

        return _MachineControlPlane
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
