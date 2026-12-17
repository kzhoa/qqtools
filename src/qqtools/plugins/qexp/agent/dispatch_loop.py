"""Machine scheduling and admission."""

from __future__ import annotations

import os
import time
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

from ..config_types import RootConfig
from ..executor import Executor
from ..gpu_policy import (
    GpuDiscovery,
    GpuReservationPolicy,
    parse_environment_gpu_ids,
    persist_gpu_policy_observation,
    resolve_gpu_policy,
)
from ..machine_dispatch_plan import order_dispatch_project_ids
from ..runtime.project_activation_consumers import ACTIVATION_CONSUMER_GENERATION_RETIRED
from ..runtime.records import utc_now
from ..runtime.resources.cpu_lane import cpu_reservation_snapshot
from ..runtime.resources.reservations import ReservationIdentity, reservation_snapshot
from ..runtime.store import atomic_replace
from ..runtime.work_budget import (
    DIAGNOSTIC_PUBLISH_INTERVAL_SECONDS,
    RuntimeDiagnostics,
    activate_diagnostics,
    diagnostic_increment,
    diagnostic_span,
)
from .context import MachineRuntime, ProjectBinding, TrainingSignal
from .control_plane_health import snapshot_batch_error_code
from .helpers import _read_pid
from .launch_handoff import _LaunchHandoffBatch
from .launch_handoff import _PendingLaunchHandoff as _PendingLaunchHandoff
from .project_io.controller import ProjectIOController
from .project_io.executor import ProjectIOExecutor
from .project_io.supervision.coordinator import AttemptSupervisionCoordinator
from .scheduler_diagnostics import SchedulerDiagnosticStore

_SCHEDULER_DIAGNOSTIC_PUBLISH_INTERVAL_NS = 5_000_000_000


def _termination_convergence_probe(
    runtime: MachineRuntime,
    coordinator: AttemptSupervisionCoordinator,
    bindings: Sequence[ProjectBinding],
    registry_revision: int,
) -> dict[str, object]:
    """Translate bounded termination convergence results into derived diagnostics."""
    source_revision = {"registry_revision": registry_revision}
    raw_findings = coordinator.read_termination_convergence_diagnostics(bindings, registry_revision)
    findings: list[dict[str, object]] = []
    for raw in raw_findings:
        identity = {
            "producer": "termination_convergence",
            "reason_code": raw["reason"],
            "component": "scheduler",
            "stage": "reconciliation",
            "check": "termination_convergence",
            "scope_type": "project_attempt",
            "runtime_id": runtime.instance_id,
            "project_id": raw["project_id"],
            "registration_generation": raw["registration_generation"],
            "attempt_id": raw["attempt_id"],
            "registry_revision": registry_revision,
        }
        findings.append(
            {
                "identity": identity,
                "severity": "fault" if raw["state"] == "invalid" else "wait",
                "source_revision": source_revision,
                "details": {
                    "diagnostic_code": raw["reason"],
                    "progress": raw["state"],
                },
            }
        )
    is_converged = not findings
    return {
        "identity": {
            "producer": "termination_convergence",
            "reason_code": ("termination_convergence_complete" if is_converged else "termination_convergence_pending"),
            "component": "scheduler",
            "stage": "reconciliation",
            "check": "termination_convergence",
            "scope_type": "machine",
            "runtime_id": runtime.instance_id,
            "registry_revision": registry_revision,
        },
        "outcome": "converged" if is_converged else "blocked",
        "coverage": "complete",
        "source_revision": source_revision,
        "details": {"progress": "converged" if is_converged else "blocked"},
        "findings": findings,
        "covered_bindings": [
            {
                "project_id": binding.project_id,
                "registration_generation": binding.registration_generation,
            }
            for binding in bindings
        ],
    }


def _observe_gpu_policy(
    runtime: MachineRuntime,
    *,
    available_gpus: list[int] | None,
    instance_id: str,
    reserved_gpu_ids: set[int] | frozenset[int] = frozenset(),
) -> tuple[GpuReservationPolicy, Any]:
    """Obtain one bounded raw observation and persist its effective policy view."""
    if available_gpus is not None:
        injected = tuple(sorted(set(available_gpus)))
        discovery = GpuDiscovery(injected, "empty" if not injected else "available", "injected")
    else:
        from .. import gpu_policy as gpu_policy_module

        discover_fn = gpu_policy_module.discover_gpu_inventory
        discovery_key = (discover_fn, os.environ.get("PATH"))
        now = time.monotonic()
        cached_discovery = getattr(runtime, "_gpu_discovery_cache_state", None)
        if (
            isinstance(cached_discovery, tuple)
            and len(cached_discovery) == 3
            and cached_discovery[0] == discovery_key
            and now < cached_discovery[1]
        ):
            discovery = cached_discovery[2]
        else:
            discovery = discover_fn()
            runtime._gpu_discovery_cache_state = (discovery_key, now + 2.0, discovery)
    environment_gpu_ids, environment_status = parse_environment_gpu_ids()
    reservation_policy = GpuReservationPolicy(discovery, environment_gpu_ids, environment_status)
    policy_view = resolve_gpu_policy(
        runtime.root,
        discovery=discovery,
        environment_gpu_ids=environment_gpu_ids,
        environment_status=environment_status,
    ).with_reservations(reserved_gpu_ids)
    try:
        persist_gpu_policy_observation(
            runtime,
            instance_id=instance_id,
            pid=_read_pid(runtime),
            view=policy_view,
            policy=reservation_policy,
        )
    except (OSError, RuntimeError, ValueError, TypeError):
        diagnostic_increment("gpu_policy.observation_unavailable")
    runtime.cycle_gpu_observation = (reservation_policy, policy_view)
    try:
        from .config import load_agent_config
        from .external_vram import observe_external_vram

        visible_key = tuple(policy_view.visible_gpu_ids or ())
        reserved_key = tuple(sorted(reserved_gpu_ids))
        agent_cfg = load_agent_config(runtime.root, require_initialized=False)
        cache_key = (
            visible_key,
            reserved_key,
            agent_cfg.revision,
            agent_cfg.external_vram_policy,
            agent_cfg.external_vram_threshold_mib,
        )
        now = time.monotonic()
        cached_state = getattr(runtime, "_external_vram_cache_state", None)
        if not (
            isinstance(cached_state, tuple)
            and len(cached_state) == 2
            and cached_state[0] == cache_key
            and now < cached_state[1]
            and runtime.cycle_external_vram_observation is not None
        ):
            runtime.cycle_external_vram_observation = observe_external_vram(
                runtime,
                visible_key,
                reserved_gpu_ids=reserved_gpu_ids,
                threshold_mib=agent_cfg.external_vram_threshold_mib,
                policy=agent_cfg.external_vram_policy,
            )
            runtime._external_vram_cache_state = (cache_key, now + 2.0)
    except (OSError, RuntimeError, ValueError, TypeError):
        runtime.cycle_external_vram_observation = None
    return reservation_policy, policy_view


def dispatch_machine_cycle_locked(
    runtime: MachineRuntime,
    *,
    available_gpus: list[int] | None = None,
    executor: Executor | None = None,
    instance_id: str = "machine-agent",
    heartbeat_interval_seconds: float = 5.0,
    started_at: str | None = None,
    supervisors: dict[str, Any] | None = None,
    supervise: bool = True,
    publish_snapshots: bool = True,
    poll_dormant_checkpoints: bool = False,
) -> list[dict[str, Any]]:
    """Supervise bindings and fill capacity in fair one-claim-per-project rounds."""
    runtime.last_cycle_training = "unknown"
    project_io_controller = _project_io_controller(runtime)
    diagnostics = RuntimeDiagnostics()
    with activate_diagnostics(diagnostics), diagnostic_span("dispatch_machine_cycle"):
        with project_io_controller.admission_turn():
            had_handoff = bool(runtime.pending_launch_handoffs)
            results, training = _dispatch_machine_cycle_locked(
                runtime,
                available_gpus=available_gpus,
                executor=executor,
                instance_id=instance_id,
                heartbeat_interval_seconds=heartbeat_interval_seconds,
                started_at=started_at,
                supervisors=supervisors,
                supervise=supervise,
                publish_snapshots=publish_snapshots,
                poll_dormant_checkpoints=poll_dormant_checkpoints,
            )
    if project_io_controller.has_pending_admission:
        runtime.last_cycle_had_demand = True
    now_ns = time.monotonic_ns()
    should_publish_scheduler_diagnostics = (
        runtime.last_scheduler_diagnostics_publish_ns is None
        or now_ns - runtime.last_scheduler_diagnostics_publish_ns >= _SCHEDULER_DIAGNOSTIC_PUBLISH_INTERVAL_NS
    )
    if should_publish_scheduler_diagnostics:
        try:
            store = SchedulerDiagnosticStore(runtime)
            store.recover()
            snapshot = diagnostics.snapshot()
            executor_transport = getattr(runtime, "project_io_executor", None)
            if isinstance(executor_transport, ProjectIOExecutor):
                # Startup metrics cover all turns since executor creation, including
                # launches between the sampled scheduler diagnostic publications.
                startup = executor_transport.start_diagnostics.snapshot()
                for key in ("counters", "timings"):
                    snapshot[key] = {**startup[key], **snapshot[key]}
            checkpoint = store.publish_cycle(
                counters=snapshot,
                timings=None,
                probes=runtime.last_scheduler_diagnostic_probes,
                working_set=runtime.working_set.snapshot(),
            )
            if checkpoint is not None:
                project_io_controller.record_scheduler_coverage(checkpoint, instance_id=instance_id)
            store.reconcile_cycle(runtime.last_scheduler_diagnostic_probes)
            runtime.last_scheduler_diagnostics_publish_ns = now_ns
        except (OSError, RuntimeError, TypeError, ValueError):
            pass
    publish_interval_ns = DIAGNOSTIC_PUBLISH_INTERVAL_SECONDS * 1_000_000_000
    should_publish_diagnostic = (
        runtime.last_diagnostic_publish_ns is None or now_ns - runtime.last_diagnostic_publish_ns >= publish_interval_ns
    )
    if should_publish_diagnostic:
        try:
            atomic_replace(
                runtime.paths["diagnostics"] / "scheduler-cycle.json",
                {
                    "scheduler_diagnostic": {
                        "recorded_at": utc_now(),
                        **diagnostics.snapshot(),
                    }
                },
            )
            runtime.last_diagnostic_publish_ns = now_ns
        except OSError:
            pass
    if had_handoff or project_io_controller.has_pending_claim_offers:
        training = "busy"
    runtime.last_cycle_training = training
    return results


def _project_io_controller(runtime: MachineRuntime) -> ProjectIOController:
    executor = getattr(runtime, "project_io_executor", None)
    if executor is None:
        raise RuntimeError("isolated dispatch requires runtime.project_io_executor (ProjectIOExecutor).")
    if not isinstance(executor, ProjectIOExecutor):
        raise TypeError("runtime.project_io_executor must be a ProjectIOExecutor.")
    controller = getattr(runtime, "project_io_controller", None)
    if controller is None:
        controller = ProjectIOController(runtime, executor)
        runtime.project_io_controller = controller
    elif not isinstance(controller, ProjectIOController):
        raise TypeError("runtime.project_io_controller must be a ProjectIOController.")
    elif controller.runtime is not runtime or controller.executor is not executor:
        raise RuntimeError("runtime.project_io_controller belongs to a different runtime or executor.")

    coordinator = getattr(runtime, "attempt_supervision_coordinator", None)
    if coordinator is None:
        runtime.attempt_supervision_coordinator = AttemptSupervisionCoordinator(runtime, controller)
    elif not isinstance(coordinator, AttemptSupervisionCoordinator):
        raise TypeError("runtime.attempt_supervision_coordinator must be an AttemptSupervisionCoordinator.")
    elif coordinator.runtime is not runtime or coordinator.controller is not controller:
        raise RuntimeError("runtime.attempt_supervision_coordinator has a different owner.")
    return controller


def _validated_enabled_project_ids(
    controller: ProjectIOController,
    registered_bindings: Sequence[ProjectBinding],
    validated_configs: Mapping[str, Any],
    registry_revision: int,
) -> frozenset[str]:
    """Retain current-generation validation for dormant enabled bindings."""
    validated = set(validated_configs)
    for binding in registered_bindings:
        if binding.enabled and controller.is_binding_validated(binding, registry_revision):
            validated.add(binding.project_id)
    return frozenset(validated)


def _advance_machine_snapshot_publications(
    runtime: MachineRuntime,
    controller: ProjectIOController,
    validated_project_ids: Collection[str],
    *,
    registry_snapshot: tuple[int, Sequence[ProjectBinding]] | None = None,
) -> None:
    """Advance one newest heartbeat snapshot intent on the dispatch thread."""
    try:
        parameters = {}
        if registry_snapshot is not None:
            revision, registered = registry_snapshot
            controller.prune_machine_snapshot_observations(registered)
            parameters["observed_registry_revision"] = revision
            # Heartbeat intents also cover validated dormant bindings. The
            # resident scheduler window may contain none of their Project IDs.
            intent = runtime.machine_snapshot_intent()
            if (
                intent is not None
                and intent.bindings
                and not any(controller.is_binding_validated(binding, revision) for binding in intent.bindings)
            ):
                prune_progress = getattr(controller, "prune_machine_snapshot_progress", None)
                if callable(prune_progress):
                    prune_progress(intent.bindings)
                return
        else:
            intent = runtime.machine_snapshot_intent(validated_project_ids=tuple(validated_project_ids))
        if intent is not None:
            controller.advance_machine_snapshot_publications(
                intent.bindings,
                intent.registry_revision,
                instance_id=intent.instance_id,
                pid=intent.pid,
                visible_gpu_ids=intent.visible_gpu_ids,
                reservations=intent.reservations,
                heartbeat_interval_seconds=intent.heartbeat_interval_seconds,
                started_at=intent.started_at,
                gpu_policy=intent.gpu_policy,
                **parameters,
            )
    except Exception as exc:
        runtime.snapshot_batch_error = snapshot_batch_error_code(exc)
    else:
        runtime.snapshot_batch_error = None


def _turn_unresolved_requests(controller: Any) -> tuple[Any, ...]:
    tracker = getattr(controller, "turn_tracker", None)
    if tracker is not None and tracker.active:
        return tracker.unresolved_requests()
    executor = getattr(controller, "executor", None)
    return executor.unresolved_requests() if executor is not None else ()


def _advance_registration_renewals(
    runtime: MachineRuntime,
    controller: ProjectIOController,
    registry_revision: int | None = None,
    registered_bindings: Sequence[ProjectBinding] | None = None,
) -> None:
    """Advance the newest heartbeat renewal intent on the dispatch thread."""
    intent = runtime.registration_renewal_intent()
    if intent is not None and registry_revision is not None and intent.registry_revision != registry_revision:
        runtime.complete_registration_renewal_intent(intent)
        intent = None
    current_bindings = (
        tuple(registered_bindings) if registered_bindings is not None else (() if intent is None else intent.bindings)
    )
    binding_by_owner = {
        (binding.project_id, binding.registration_generation): binding
        for binding in current_bindings
        if binding.enabled
    }
    service_bindings = list(intent.bindings) if intent is not None else []
    try:
        unresolved_before = _turn_unresolved_requests(controller)
    except (OSError, RuntimeError, ValueError):
        unresolved_before = ()
    renewal_requests = [request for request in unresolved_before if request.operation_kind == "registration_renew"]
    for request in unresolved_before:
        if request.operation_kind != "registration_renew" or (
            registry_revision is not None and request.registry_revision != registry_revision
        ):
            continue
        binding = binding_by_owner.get((request.project_id, request.registration_generation))
        if binding is not None and binding not in service_bindings:
            service_bindings.append(binding)
    if not service_bindings and not renewal_requests:
        return
    if intent is not None:
        renewal_horizon_seconds = intent.renewal_horizon_seconds
        service_revision = intent.registry_revision
    else:
        matching_requests = [
            request
            for request in renewal_requests
            if registry_revision is None or request.registry_revision == registry_revision
        ]
        horizon_requests = matching_requests or renewal_requests
        renewal_horizon_seconds = max(request.parameters["renewal_horizon_seconds"] for request in horizon_requests)
        service_revision = registry_revision if registry_revision is not None else horizon_requests[0].registry_revision
    try:
        completions = controller.advance_registration_renewals(
            tuple(service_bindings),
            service_revision,
            renewal_horizon_seconds=renewal_horizon_seconds,
        )
    except (OSError, RuntimeError, ValueError):
        # Retain the latest intent so a later dispatch cycle can retry it.
        return
    if intent is None:
        return
    accepted_project_ids = set(completions)
    try:
        unresolved_after = _turn_unresolved_requests(controller)
    except (OSError, RuntimeError, ValueError):
        unresolved_after = ()
    intent_owners = {(binding.project_id, binding.registration_generation) for binding in intent.bindings}
    unresolved_after_owners = {
        (request.project_id, request.registration_generation)
        for request in unresolved_after
        if request.operation_kind == "registration_renew"
    }
    occupied_after_owners = {
        (request.project_id, request.registration_generation)
        for request in unresolved_after
        if request.registry_revision == intent.registry_revision
    }
    accepted_project_ids.update(
        request.project_id
        for request in unresolved_after
        if request.operation_kind == "registration_renew"
        and request.registry_revision == intent.registry_revision
        and (request.project_id, request.registration_generation) in intent_owners
    )
    accepted_project_ids.update(
        request.project_id
        for request in unresolved_before
        if request.operation_kind == "registration_renew"
        and (request.project_id, request.registration_generation) in intent_owners
        and (request.project_id, request.registration_generation) not in unresolved_after_owners
    )
    # Executor serialization prevents a renewal from being prepared while the
    # same exact binding owns any other request. Retire that transient renewal
    # hint from this batch so one hung claim cannot pin the other 63 renewals;
    # the fair working-set cursor will offer the occupied owner again later.
    accepted_project_ids.update(
        project_id for project_id, generation in intent_owners if (project_id, generation) in occupied_after_owners
    )
    accepted, remaining = runtime.advance_registration_renewal_intent(intent, accepted_project_ids)
    if not accepted or remaining is not None:
        return
    if intent.bindings:
        next_bindings, next_horizon = runtime.working_set.select_registration_renewals(
            limit=64,
            heartbeat_interval_seconds=intent.heartbeat_interval_seconds,
        )
        if next_bindings:
            runtime.publish_registration_renewal_intent(
                bindings=next_bindings,
                registry_revision=intent.registry_revision,
                renewal_horizon_seconds=next_horizon,
                heartbeat_interval_seconds=intent.heartbeat_interval_seconds,
            )


def _advance_activation_working_set(
    runtime: MachineRuntime,
    controller: ProjectIOController,
    registry_revision: int,
    registered_bindings: Sequence[ProjectBinding],
) -> None:
    """Advance activation consumer state without coordinator-side Project I/O."""
    working_set = runtime.working_set
    current_by_owner = {
        (binding.project_id, binding.registration_generation): binding for binding in registered_bindings
    }
    try:
        unresolved = _turn_unresolved_requests(controller)
    except (OSError, RuntimeError, ValueError):
        unresolved = ()

    retirement_bindings: list[ProjectBinding] = []
    retirement_owners: set[tuple[str, str | None]] = set()
    retirement_projects: set[str] = set()
    for request in unresolved:
        if request.operation_kind != "activation_consumer_retire":
            continue
        binding = runtime.activation_consumer_retirements.select_exact(
            runtime_id=request.runtime_id,
            project_id=request.project_id,
            registration_generation=request.registration_generation,
            shared_root=Path(request.canonical_shared_root),
            machine_name=request.parameters["machine_name"],
            snapshot=registered_bindings,
        )
        if binding is None:
            continue
        owner = (binding.project_id, binding.registration_generation)
        if owner not in retirement_owners and binding.project_id not in retirement_projects:
            retirement_bindings.append(binding)
            retirement_owners.add(owner)
            retirement_projects.add(binding.project_id)
    for binding in runtime.activation_consumer_retirements.select_pending(
        registered_bindings,
        limit=max(1, 64 - len(retirement_bindings)),
    ):
        owner = (binding.project_id, binding.registration_generation)
        if (
            owner not in retirement_owners
            and binding.project_id not in retirement_projects
            and len(retirement_bindings) < 64
        ):
            retirement_bindings.append(binding)
            retirement_owners.add(owner)
            retirement_projects.add(binding.project_id)
    if retirement_bindings or any(request.operation_kind == "activation_consumer_retire" for request in unresolved):
        try:
            completions = controller.advance_activation_consumer_retirements(retirement_bindings, registry_revision)
        except (OSError, RuntimeError, ValueError):
            completions = {}
        runtime.activation_consumer_retirements.apply_completions(retirement_bindings, completions)

    registration_bindings: list[ProjectBinding] = []
    registration_owners: set[tuple[str, str | None]] = set()
    for request in unresolved:
        if request.operation_kind != "activation_consumer_register":
            continue
        binding = current_by_owner.get((request.project_id, request.registration_generation))
        if (
            binding is not None
            and working_set.activation_consumer_retired_at(binding) is None
            and (binding.project_id, binding.registration_generation) not in registration_owners
        ):
            registration_bindings.append(binding)
            registration_owners.add((binding.project_id, binding.registration_generation))
    for binding in working_set.select_activation_registrations(limit=64 - len(registration_bindings)):
        owner = (binding.project_id, binding.registration_generation)
        if owner not in registration_owners:
            registration_bindings.append(binding)
            registration_owners.add(owner)
    if registration_bindings or any(request.operation_kind == "activation_consumer_register" for request in unresolved):
        try:
            completions = controller.advance_activation_consumer_registrations(
                registration_bindings,
                registry_revision,
                process_fence=working_set.process_fence,
            )
        except (OSError, RuntimeError, ValueError):
            completions = {}
        working_set.apply_activation_registrations(registration_bindings, completions)

    observation_intents = []
    observation_owners: set[tuple[str, str | None]] = set()
    for request in unresolved:
        if request.operation_kind != "activation_observe":
            continue
        binding = current_by_owner.get((request.project_id, request.registration_generation))
        if binding is None or (binding.project_id, binding.registration_generation) in observation_owners:
            continue
        intent = working_set.retain_activation_observation_intent(
            binding,
            replay_epoch=request.parameters["replay_epoch"],
            replay_sequence=request.parameters["replay_sequence"],
        )
        if intent is not None:
            observation_intents.append(intent)
            observation_owners.add((binding.project_id, binding.registration_generation))
    for intent in working_set.select_activation_observations(limit=64 - len(observation_intents)):
        owner = (intent.binding.project_id, intent.binding.registration_generation)
        if owner not in observation_owners:
            observation_intents.append(intent)
            observation_owners.add(owner)
    observation_bindings = [intent.binding for intent in observation_intents]
    replay_cursors = {
        intent.binding.project_id: {"epoch": intent.replay_epoch, "sequence": intent.replay_sequence}
        for intent in observation_intents
    }
    if observation_intents or any(request.operation_kind == "activation_observe" for request in unresolved):
        try:
            completions = controller.advance_activation_observations(
                observation_bindings,
                registry_revision,
                replay_cursors,
            )
        except (OSError, RuntimeError, ValueError):
            completions = {}
        if changed := working_set.apply_activation_observations(observation_intents, completions):
            controller.reopen_maintenance(changed, registry_revision)

    acknowledgement_intents = []
    acknowledgement_owners: set[tuple[str, str | None]] = set()
    for request in unresolved:
        if request.operation_kind != "activation_consumer_ack":
            continue
        binding = current_by_owner.get((request.project_id, request.registration_generation))
        if binding is None or (binding.project_id, binding.registration_generation) in acknowledgement_owners:
            continue
        intent = working_set.retain_activation_acknowledgement_intent(
            binding,
            epoch=request.parameters["epoch"],
            sequence=request.parameters["sequence"],
            reconstructed_floor=request.parameters["reconstructed_floor"],
            require_current=request.parameters["require_current"],
        )
        if intent is not None:
            acknowledgement_intents.append(intent)
            acknowledgement_owners.add((binding.project_id, binding.registration_generation))
    for intent in working_set.select_activation_acknowledgements(limit=64 - len(acknowledgement_intents)):
        owner = (intent.binding.project_id, intent.binding.registration_generation)
        if owner not in acknowledgement_owners:
            acknowledgement_intents.append(intent)
            acknowledgement_owners.add(owner)
    acknowledgement_bindings = [intent.binding for intent in acknowledgement_intents]
    acknowledgements = {
        intent.binding.project_id: {
            "process_fence": working_set.process_fence,
            "epoch": intent.epoch,
            "sequence": intent.sequence,
            "reconstructed_floor": intent.reconstructed_floor,
            "require_current": intent.require_current,
        }
        for intent in acknowledgement_intents
    }
    if acknowledgement_intents or any(request.operation_kind == "activation_consumer_ack" for request in unresolved):
        try:
            completions = controller.advance_activation_consumer_acks(
                acknowledgement_bindings,
                registry_revision,
                acknowledgements,
            )
        except (OSError, RuntimeError, ValueError):
            completions = {}
        working_set.apply_activation_acknowledgements(acknowledgement_intents, completions)


def _isolated_claim_identity(reservation: ReservationIdentity) -> dict[str, Any] | None:
    """Build the exact launch ticket key from one active local reservation."""
    attempt_id = reservation.attempt_id
    prefix = f"{reservation.task_id}-attempt-"
    if (
        reservation.project_id is None
        or reservation.shared_root is None
        or not isinstance(attempt_id, str)
        or not attempt_id.startswith(prefix)
        or type(reservation.fencing_token) is not int
        or reservation.fencing_token < 1
        or not reservation.reservation_id
    ):
        return None
    suffix = attempt_id[len(prefix) :]
    if not suffix.isascii() or not suffix.isdigit() or suffix.startswith("0"):
        return None
    attempt_number = int(suffix)
    if attempt_id != f"{reservation.task_id}-attempt-{attempt_number}":
        return None
    return {
        "task_id": reservation.task_id,
        "attempt_id": attempt_id,
        "attempt_number": attempt_number,
        "fencing_token": reservation.fencing_token,
        "reservation_id": reservation.reservation_id,
    }


def _isolated_active_reservations(
    records: tuple[dict[str, Any], ...],
    bindings_by_project: dict[str, ProjectBinding],
    trusted: set[ReservationIdentity] | None,
    *,
    require_current_generation: bool,
) -> dict[str, tuple[ReservationIdentity, ProjectBinding, dict[str, Any]]]:
    """Convert exact binding-local active records, optionally requiring shared proof."""
    trusted_by_id = {item.reservation_id: item for item in trusted} if trusted is not None else None
    active: dict[str, tuple[ReservationIdentity, ProjectBinding, dict[str, Any]]] = {}
    for record in records:
        if not isinstance(record, dict) or record.get("state") != "active":
            continue
        try:
            identity = ReservationIdentity.from_record(record)
        except (TypeError, ValueError):
            continue
        binding = bindings_by_project.get(identity.project_id or "")
        if (
            binding is None
            or (
                require_current_generation
                and identity.registration_generation not in {None, binding.registration_generation}
            )
            or identity.shared_root != str(binding.shared_root)
            or record.get("machine_name") != binding.machine_name
            or _isolated_claim_identity(identity) is None
            or (trusted_by_id is not None and trusted_by_id.get(identity.reservation_id) != identity)
        ):
            continue
        active[identity.reservation_id] = (identity, binding, record)
    return active


def _dispatch_isolated_machine_cycle(
    runtime: MachineRuntime,
    *,
    controller: ProjectIOController,
    bindings: list[ProjectBinding],
    registered_bindings: Sequence[ProjectBinding],
    validated_configs: dict[str, RootConfig],
    registry_revision: int,
    launch_batch: _LaunchHandoffBatch,
    available_gpus: list[int] | None,
    instance_id: str,
    omitted_dormant_enabled: bool,
) -> tuple[list[dict[str, Any]], TrainingSignal]:
    """Advance one bounded asynchronous scheduler pass using local snapshots."""
    runtime.last_cycle_consumed_binding = bool(validated_configs)
    results = [
        {
            "project_id": binding.project_id,
            "launched": [],
            "status": (
                "binding_validation_pending"
                if binding.enabled and binding.project_id not in validated_configs
                else "pending"
                if not binding.enabled
                else "dispatched"
            ),
        }
        for binding in bindings
    ]
    result_by_project = {item["project_id"]: item for item in results}
    supervision_bindings = [binding for binding in bindings if binding.project_id in validated_configs]
    reconciliation_bindings = list(supervision_bindings)
    # A busy executor may hide validation for one turn. Keep exact active
    # reservations in the census so their pending launch can consume its own
    # result once validation returns. New reconciliation and launch still use
    # the validated binding sets below.
    resident_binding_by_project = {binding.project_id: binding for binding in bindings}
    coordinator = getattr(runtime, "attempt_supervision_coordinator", None)
    if not isinstance(coordinator, AttemptSupervisionCoordinator):
        raise RuntimeError("isolated dispatch requires the runtime-owned attempt supervision coordinator.")
    coordinator.advance_all(
        supervision_bindings,
        registry_revision,
        validated_registry=[
            binding for binding in registered_bindings if controller.is_binding_validated(binding, registry_revision)
        ],
    )
    ready_generations = getattr(runtime, "authority_ready_generations", None)
    if not isinstance(ready_generations, dict):
        ready_generations = {}
        runtime.authority_ready_generations = ready_generations
    current_generations = {binding.project_id: binding.registration_generation for binding in registered_bindings}
    for project_id, generation in tuple(ready_generations.items()):
        if current_generations.get(project_id) != generation:
            ready_generations.pop(project_id, None)
    for binding in supervision_bindings:
        if binding.enabled and coordinator.initially_reconciled(binding, registry_revision):
            previous = ready_generations.get(binding.project_id)
            ready_generations[binding.project_id] = binding.registration_generation
            if previous != binding.registration_generation:
                # A newly ready binding should wake admission immediately.
                runtime.last_cycle_had_demand = True
        else:
            ready_generations.pop(binding.project_id, None)
    enabled_bindings = [binding for binding in bindings if binding.enabled]
    validated_bindings = [binding for binding in enabled_bindings if binding.project_id in validated_configs]
    authority_ready = {
        binding.project_id
        for binding in validated_bindings
        if ready_generations.get(binding.project_id) == binding.registration_generation
    }
    for binding in validated_bindings:
        if binding.project_id not in authority_ready:
            item = result_by_project[binding.project_id]
            item["status"] = "authority_recovering"
            diagnostics = coordinator.read_termination_convergence_diagnostics(
                [binding],
                registry_revision,
                limit=1,
            )
            if diagnostics:
                diagnostic = diagnostics[0]
                item["termination_convergence"] = {
                    "state": diagnostic["state"],
                    "reason": diagnostic["reason"],
                    "attempt_id": diagnostic["attempt_id"],
                }
    validated_bindings = [binding for binding in validated_bindings if binding.project_id in authority_ready]
    binding_by_project = {binding.project_id: binding for binding in validated_bindings}
    blocked_projects = set(runtime.upgrade_admission_blocked_projects)
    if runtime.upgrade_discovery_unknown:
        blocked_projects.update(binding.project_id for binding in enabled_bindings)
    for project_id in blocked_projects:
        item = result_by_project.get(project_id)
        if item is not None and item["status"] not in {"binding_validation_pending", "authority_recovering"}:
            item["status"] = "upgrade_blocked"
            item["upgrade"] = {"admission_blocked": True, "state": "cached"}

    pending_build_projects: set[str] = set()
    try:
        unresolved = controller.executor.unresolved_requests()
        pending_build_projects = {
            request.project_id for request in unresolved if request.operation_kind == "scheduler_ready_index_build"
        }
        pending_readiness = [
            (request.runtime_id, request.project_id, request.registration_generation)
            for request in unresolved
            if request.operation_kind == "scheduling_readiness_publish"
        ]
        readiness_bindings = runtime.working_set.due_readiness_bindings(pending_readiness)
        readiness_eligible = {
            binding.project_id
            for binding in readiness_bindings
            if binding.enabled
            and binding.project_id not in blocked_projects
            and not runtime.upgrade_discovery_unknown
            and controller.is_binding_validated(binding, registry_revision)
            and coordinator.initially_reconciled(binding, registry_revision)
        }
        controller.advance_scheduling_readiness(readiness_bindings, registry_revision, readiness_eligible)
    except (OSError, RuntimeError, ValueError):
        diagnostic_increment("scheduler.isolated.scheduling_readiness_failed")
    retired_projects = {
        binding.project_id for binding in bindings if runtime.working_set.activation_consumer_retired_at(binding)
    }
    for project_id in retired_projects:
        result_by_project[project_id]["status"] = ACTIVATION_CONSUMER_GENERATION_RETIRED
    no_upgrade_blockers = not blocked_projects.intersection(binding_by_project)
    blocked_projects.update(retired_projects)

    cursor = runtime.load_cursor()
    ordered_project_ids = order_dispatch_project_ids(tuple(binding_by_project), cursor)
    ordered_bindings = [binding_by_project[project_id] for project_id in ordered_project_ids]
    primary_candidates: dict[str, Mapping[str, Any]] = {}
    primary_unknown = False
    training_busy = False
    training_unknown = False

    last_gpu_capacity_evidence: dict[str, Any] | None = None

    def local_capacity() -> tuple[list[int], int, int, int]:
        nonlocal last_gpu_capacity_evidence, training_unknown
        last_gpu_capacity_evidence = None
        snapshot = reservation_snapshot(runtime.root)
        _gpu_policy, policy_view = _observe_gpu_policy(
            runtime,
            available_gpus=available_gpus,
            instance_id=instance_id,
            reserved_gpu_ids=snapshot.reserved_gpu_ids,
        )
        visible = list(policy_view.visible_gpu_ids or ())
        raw_free_gpu_ids = [gpu_id for gpu_id in visible if gpu_id not in snapshot.reserved_gpu_ids]
        from .external_vram import summarize_external_vram_evidence

        external_vram_obs = getattr(runtime, "cycle_external_vram_observation", None)
        ext_free = summarize_external_vram_evidence(external_vram_obs, free_gpu_ids=raw_free_gpu_ids)
        ext_visible = summarize_external_vram_evidence(external_vram_obs, free_gpu_ids=visible)
        free_gpu_ids = list(ext_free.preferred_clean_gpu_ids)
        usable_visible_gpu_count = (
            max(len(free_gpu_ids), len(visible) - len(ext_visible.excluded_busy_gpu_ids))
            if ext_visible.disposition == "skip_busy_active"
            else len(visible)
        )
        visible_known = policy_view.visible_gpu_ids is not None and policy_view.visible_status not in {
            "pending",
            "unavailable",
            "invalid",
        }
        if not visible_known:
            training_unknown = True
        last_gpu_capacity_evidence = {
            "visible_gpus": visible,
            "draining_gpus": sorted(getattr(policy_view, "draining_gpu_ids", None) or ()),
            "external_busy_gpus": list(ext_visible.excluded_busy_gpu_ids),
            "reserved_gpus": sorted(snapshot.reserved_gpu_ids),
            "external_vram_policy": ext_visible.policy,
            "capacity_known": visible_known,
            "snapshot_generation": str(policy_view.revision) if policy_view.revision is not None else None,
        }
        # CPU occupancy can change while GPU policy is observed outside the lane locks.
        cpu_policy, cpu_reservations = cpu_reservation_snapshot(runtime.root)
        reserved_cpu_slots = 0
        cpu_valid = True
        for record in cpu_reservations:
            slots = record.get("cpu_slots") if isinstance(record, dict) else None
            if type(slots) is not int or slots < 0:
                training_unknown = True
                cpu_valid = False
                break
            reserved_cpu_slots += slots
        free_cpu_slots = max(0, cpu_policy.capacity - reserved_cpu_slots) if cpu_valid else 0
        return free_gpu_ids, free_cpu_slots, usable_visible_gpu_count, cpu_policy.capacity

    try:
        initial_free_gpu_ids, initial_free_cpu_slots, _visible_gpu_count, _cpu_capacity = local_capacity()
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError):
        training_unknown = True
        initial_free_gpu_ids, initial_free_cpu_slots = [], 0
        primary_unknown = bool(ordered_bindings)
    has_capacity = bool(initial_free_gpu_ids or initial_free_cpu_slots)
    if has_capacity or pending_build_projects:
        try:
            build_bindings = ordered_bindings
            omitted = pending_build_projects.difference(ordered_project_ids)
            if omitted:
                build_bindings = ordered_bindings + [
                    binding for binding in registered_bindings if binding.project_id in omitted
                ]
            ready_completions = controller.advance_scheduler_ready_index_builds(
                build_bindings,
                registry_revision,
                observed_only=True,
                admission_projects=frozenset(
                    project_id
                    for project_id in ordered_project_ids
                    if has_capacity and project_id not in blocked_projects
                ),
            )
            if any(
                evidence.get("state") == "building"
                for evidence in ready_completions.values()
                if isinstance(evidence, Mapping)
            ):
                runtime.last_cycle_had_demand = True
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError):
            runtime.last_cycle_had_demand = True

    for lane in ("gpu", "cpu"):
        observations: dict[str, Mapping[str, Any]] = {}
        borrow_admission = None
        try:
            free_gpu_ids, free_cpu_slots, visible_gpu_count, cpu_capacity = local_capacity()
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError):
            training_unknown = True
            free_gpu_ids, free_cpu_slots = [], 0
            visible_gpu_count, cpu_capacity = 0, 0
            diagnostic_increment(f"scheduler.isolated.{lane}.capacity_unavailable")
            if ordered_bindings:
                primary_unknown = True
        lane_free = len(free_gpu_ids) if lane == "gpu" else free_cpu_slots
        lane_has_capacity = lane_free > 0
        lane_cap_evidence = last_gpu_capacity_evidence if lane == "gpu" else {"capacity_known": True}
        try:
            observations = dict(
                controller.advance_scheduler_observations(
                    [
                        binding
                        for binding in ordered_bindings
                        if lane_has_capacity
                        and binding.project_id not in blocked_projects
                        and not controller.scheduler_is_quiescent(binding, registry_revision)
                    ],
                    registry_revision,
                    lane=lane,
                    admission_role="primary",
                    free_capacity=lane_free,
                    capacity_evidence=lane_cap_evidence,
                )
            )
            if any(
                evidence.get("outcome") == "candidate"
                for evidence in observations.values()
                if isinstance(evidence, Mapping)
            ):
                primary_candidates.update(
                    {
                        project_id: evidence
                        for project_id, evidence in observations.items()
                        if isinstance(evidence, Mapping) and evidence.get("outcome") == "candidate"
                    }
                )
            if lane_has_capacity and any(
                binding.project_id not in observations
                and not controller.scheduler_is_quiescent(binding, registry_revision)
                for binding in ordered_bindings
            ):
                primary_unknown = True
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError):
            training_unknown = True
            diagnostic_increment(f"scheduler.isolated.{lane}.observation_failed")
            primary_unknown = True

        all_current_validated = len(validated_bindings) == len(enabled_bindings)
        try:
            candidates = {
                project_id: evidence
                for project_id, evidence in observations.items()
                if project_id not in blocked_projects
                and isinstance(evidence, Mapping)
                and evidence.get("outcome") == "candidate"
            }
            training_busy |= bool(candidates)
            claim_completions = controller.advance_scheduler_claims(
                ordered_bindings,
                registry_revision,
                lane=lane,
                admission_role="primary",
                observations=candidates,
                available_gpu_ids=free_gpu_ids,
                available_cpu_slots=free_cpu_slots,
            )
            if any(evidence.get("outcome") == "claimed" for evidence in claim_completions.values()):
                training_busy = True
                runtime.last_cycle_had_demand = True

            borrow_observations = dict(
                controller.advance_scheduler_observations(
                    [
                        binding
                        for binding in ordered_bindings
                        if lane_has_capacity
                        and binding.project_id not in blocked_projects
                        and not controller.scheduler_is_quiescent(binding, registry_revision)
                    ],
                    registry_revision,
                    lane=lane,
                    admission_role="borrow",
                    free_capacity=lane_free,
                    capacity_evidence=lane_cap_evidence,
                )
            )
            borrow_candidates = {
                project_id: evidence
                for project_id, evidence in borrow_observations.items()
                if project_id not in blocked_projects
                and isinstance(evidence, Mapping)
                and evidence.get("outcome") == "candidate"
            }
            all_enabled_bindings = [binding for binding in registered_bindings if binding.enabled]
            dormant_enabled_bindings = [
                binding for binding in all_enabled_bindings if binding.project_id not in binding_by_project
            ]
            lane_visible = visible_gpu_count if lane == "gpu" else cpu_capacity
            lane_free = len(free_gpu_ids) if lane == "gpu" else free_cpu_slots
            dormant_proofs_valid = True
            if omitted_dormant_enabled and borrow_candidates and lane_has_capacity:
                dormant_proofs_valid, invalidated_dormant = controller.inspect_dormant_emptiness_proofs(
                    dormant_enabled_bindings,
                    registry_revision,
                    lane=lane,
                    visible_capacity=lane_visible,
                    free_capacity=lane_free,
                )
                for dormant_binding in invalidated_dormant:
                    runtime.working_set.activate(dormant_binding, "borrow_admission_proof_invalidated")
            elif omitted_dormant_enabled:
                dormant_proofs_valid = False
            if (
                borrow_candidates
                and lane_has_capacity
                and all_current_validated
                and dormant_proofs_valid
                and no_upgrade_blockers
            ):
                admission_bindings = all_enabled_bindings if omitted_dormant_enabled else ordered_bindings
                borrow_admission = controller.issue_borrow_admission(
                    admission_bindings,
                    registry_revision,
                    lane=lane,
                    visible_capacity=lane_visible,
                    free_capacity=lane_free,
                    capacity_evidence=lane_cap_evidence,
                )
            else:
                controller.invalidate_borrow_admission(lane)
            training_busy |= bool(borrow_candidates) and borrow_admission is not None
            borrow_completions = controller.advance_scheduler_claims(
                ordered_bindings,
                registry_revision,
                lane=lane,
                admission_role="borrow",
                observations=borrow_candidates,
                available_gpu_ids=free_gpu_ids,
                available_cpu_slots=free_cpu_slots,
                borrow_admission=borrow_admission,
            )
            training_busy |= any(
                evidence.get("outcome") == "retrying_admission" for evidence in borrow_completions.values()
            )
            if any(evidence.get("outcome") == "claimed" for evidence in borrow_completions.values()):
                training_busy = True
                runtime.last_cycle_had_demand = True
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError):
            training_unknown = True
            diagnostic_increment(f"scheduler.isolated.{lane}.advance_failed")
            if ordered_bindings:
                primary_unknown = True

    def observe_reservations():
        nonlocal training_busy, training_unknown
        try:
            snapshot = reservation_snapshot(runtime.root)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError):
            training_unknown = True
            raise
        if snapshot.active or snapshot.provisional:
            training_busy = True
        return snapshot

    try:
        final_snapshot = observe_reservations()
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError):
        final_snapshot = None

    try:
        executor_status = controller.executor.poll()
        unresolved = controller.executor.unresolved_requests()
        if unresolved or executor_status.get("envelope") == "unknown":
            runtime.last_cycle_had_demand = True
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError):
        runtime.last_cycle_had_demand = True

    reconciled_ok = False
    if final_snapshot is not None:
        if final_snapshot.active or final_snapshot.provisional:
            runtime.last_cycle_had_demand = True
        reconcilable_records = _isolated_active_reservations(
            final_snapshot.active,
            resident_binding_by_project,
            None,
            require_current_generation=False,
        )
        try:
            trusted = set(
                controller.advance_scheduler_reservation_reconciliations(
                    reconciliation_bindings,
                    registry_revision,
                    reservations=[item[0] for item in reconcilable_records.values()],
                )
            )
            reconciled_snapshot = observe_reservations()
            active_reservation_ids = {
                record["reservation_id"]
                for record in reconciled_snapshot.active
                if isinstance(record, Mapping) and isinstance(record.get("reservation_id"), str)
            }
            active_records = _isolated_active_reservations(
                reconciled_snapshot.active,
                binding_by_project,
                trusted,
                require_current_generation=True,
            )
            reservations = [item[0] for item in active_records.values()]
            reconciled_ok = True
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError):
            active_records = {}
            active_reservation_ids = set()
            reservations = []
            trusted = set()
            runtime.last_cycle_had_demand = True
    else:
        active_records = {}
        active_reservation_ids = set()
        reservations = []
        trusted = set()
        runtime.last_cycle_had_demand = True

    if reconciled_ok:
        try:
            completions = controller.advance_scheduler_launch_authorizations(
                [binding for binding in ordered_bindings if binding.project_id not in retired_projects],
                registry_revision,
                reservations=reservations,
                active_reservation_ids=active_reservation_ids,
            )
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError):
            completions = {}
            runtime.last_cycle_had_demand = True
    else:
        completions = {}

    if completions and final_snapshot is not None:
        try:
            latest_snapshot = observe_reservations()
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError):
            latest_snapshot = None
            runtime.last_cycle_had_demand = True
        latest_active = (
            _isolated_active_reservations(
                latest_snapshot.active,
                binding_by_project,
                trusted,
                require_current_generation=True,
            )
            if latest_snapshot is not None
            else {}
        )
        for reservation_id, evidence in completions.items():
            if not isinstance(evidence, Mapping) or evidence.get("outcome") != "authorized":
                continue
            original = active_records.get(reservation_id)
            current = latest_active.get(reservation_id)
            if original is None or current is None:
                continue
            identity, binding, _record = original
            current_identity, current_binding, current_record = current
            claim_identity = _isolated_claim_identity(identity)
            if (
                claim_identity is None
                or current_identity != identity
                or current_binding != binding
                or current_identity.reservation_id != reservation_id
                or current_record.get("state") != "active"
                or not identity.matches(current_record)
                or evidence.get("claim_identity") != claim_identity
            ):
                continue
            cfg = validated_configs.get(binding.project_id)
            if cfg is None:
                continue
            try:
                launch_batch.launch_authorized(cfg, evidence, binding.project_id)
            except (OSError, RuntimeError, ValueError, TypeError) as exc:
                if not launch_batch.has_pending(binding.project_id, identity.attempt_id or ""):
                    controller.retry_scheduler_launch_authorization(identity)
                result_by_project[binding.project_id]["status"] = "error"
                result_by_project[binding.project_id]["error"] = str(exc)
                runtime.last_cycle_had_demand = True
                continue
            training_busy = True
            result_by_project[binding.project_id]["launched"].append(identity.task_id)
            runtime.save_cursor(binding.project_id)
            runtime.last_cycle_had_demand = True

    try:
        descriptor_completions = controller.advance_maintenance_descriptor_work(
            [binding for binding in ordered_bindings if binding.project_id not in blocked_projects],
            registry_revision,
        )
        for project_id, evidence in descriptor_completions.items():
            state = evidence.get("maintenance_state") if isinstance(evidence, Mapping) else None
            if state not in {"idle", "waiting", "completed"}:
                result_by_project[project_id]["maintenance"] = dict(evidence)
            if state in {"pending", "running"}:
                runtime.last_cycle_had_demand = True
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError):
        runtime.last_cycle_had_demand = True

    try:
        maintenance_completions = controller.advance_maintenance_event_flushes(
            ordered_bindings,
            registry_revision,
        )
        if maintenance_completions:
            runtime.last_cycle_had_demand = True
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError):
        runtime.last_cycle_had_demand = True

    if final_snapshot is not None:
        occupied_projects = {
            record.get("project_id")
            for record in (*final_snapshot.active, *final_snapshot.provisional)
            if isinstance(record, dict)
        }
        occupied_projects.update(identity[0] for identity in runtime.pending_launch_identities())
        try:
            # Quiescence is a per-Project proof. A candidate retained for one
            # binding must not prevent every other binding from advancing its
            # scheduler lane. The controller already excludes identities with
            # retained candidate evidence, so offer closure independently for
            # every otherwise-unoccupied Project on every pass.
            controller.advance_scheduler_quiescence(
                [
                    binding
                    for binding in ordered_bindings
                    if binding.project_id not in blocked_projects and binding.project_id not in occupied_projects
                ],
                registry_revision,
                capacity_evidence=last_gpu_capacity_evidence,
            )
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError):
            runtime.last_cycle_had_demand = True
    if any(not controller.scheduler_is_quiescent(binding, registry_revision) for binding in ordered_bindings):
        runtime.last_cycle_had_demand = True

    launch_batch.poll(result_by_project, isolated=True)
    if any(binding.enabled and binding.project_id not in validated_configs for binding in bindings):
        runtime.last_cycle_had_demand = True
    if primary_candidates or (
        primary_unknown
        and any(not controller.scheduler_is_quiescent(binding, registry_revision) for binding in ordered_bindings)
    ):
        runtime.last_cycle_had_demand = True
    if getattr(runtime, "pending_launch_handoffs", {}):
        training_busy = True
        runtime.last_cycle_had_demand = True
    runtime.last_cycle_validated_project_ids = _validated_enabled_project_ids(
        controller, registered_bindings, validated_configs, registry_revision
    )
    diagnostic_probes: list[dict[str, object]] = []
    if runtime.last_enablement_reconciliation_probe is not None:
        diagnostic_probes.append(runtime.last_enablement_reconciliation_probe)
    diagnostic_probes.append(
        _termination_convergence_probe(
            runtime,
            coordinator,
            reconciliation_bindings,
            registry_revision,
        )
    )
    runtime.last_scheduler_diagnostic_probes = tuple(diagnostic_probes)
    if training_busy:
        return results, "busy"
    return results, "unknown" if training_unknown else "quiet"


def _dispatch_machine_cycle_locked(
    runtime: MachineRuntime,
    *,
    available_gpus: list[int] | None = None,
    executor: Executor | None = None,
    instance_id: str = "machine-agent",
    heartbeat_interval_seconds: float = 5.0,
    started_at: str | None = None,
    supervisors: dict[str, Any] | None = None,
    supervise: bool = True,
    publish_snapshots: bool = True,
    poll_dormant_checkpoints: bool = False,
) -> tuple[list[dict[str, Any]], TrainingSignal]:
    del heartbeat_interval_seconds, started_at, supervisors, supervise, publish_snapshots
    executor = executor or Executor()
    launch_batch = _LaunchHandoffBatch(executor, runtime)
    runtime.last_scheduler_diagnostic_probes = ()
    runtime.cycle_gpu_observation = None
    runtime.last_cycle_had_demand = False
    runtime.last_cycle_consumed_binding = False
    runtime.last_cycle_validated_project_ids = frozenset()
    project_io_controller = _project_io_controller(runtime)
    with diagnostic_span("machine.registry.load"):
        registry_revision, registered = runtime.load_registry_snapshot()
    registry_snapshot = (registry_revision, registered)
    runtime.working_set.reconcile(registered, revision=registry_revision)
    try:
        runtime.activation_wake.capture(registry_revision, registered)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        runtime.last_cycle_had_demand = True
    runtime.working_set.poll_dormant(limit=4, poll_checkpoints=poll_dormant_checkpoints)
    _activate_due_maintenance_retries(runtime, registered)
    resident_bindings = runtime.working_set.resident_bindings()
    validated_configs = project_io_controller.advance_binding_validation(resident_bindings, registry_revision)
    _advance_machine_snapshot_publications(
        runtime, project_io_controller, validated_configs, registry_snapshot=registry_snapshot
    )
    _advance_registration_renewals(runtime, project_io_controller, registry_revision, registered)
    _advance_activation_working_set(runtime, project_io_controller, registry_revision, registered)
    project_io_controller.advance_upgrade_work(registered, registry_revision, await_health_observation=True)
    resident_bindings = runtime.working_set.resident_bindings()
    project_io_controller.advance_submission_control(resident_bindings, registry_revision)
    project_io_controller.advance_observation_maintenance(resident_bindings, registry_revision)
    project_io_controller.advance_progress_work(registered, registry_revision)
    recovery_enrollment = getattr(runtime, "recovery_enrollment", None)
    if recovery_enrollment is not None:
        recovery_enrollment.advance(project_io_controller, registered, registry_revision)
    project_io_controller.advance_group_service_probes(resident_bindings, registry_revision)
    launch_batch.poll(isolated=True)
    if getattr(runtime, "pending_launch_handoffs", {}):
        runtime.last_cycle_had_demand = True
    runtime.last_cycle_validated_project_ids = _validated_enabled_project_ids(
        project_io_controller, registered, validated_configs, registry_revision
    )
    omitted_dormant_enabled = runtime.working_set.has_dormant_enabled_binding()
    return _dispatch_isolated_machine_cycle(
        runtime,
        controller=project_io_controller,
        bindings=list(resident_bindings),
        registered_bindings=registered,
        validated_configs=validated_configs,
        registry_revision=registry_revision,
        launch_batch=launch_batch,
        available_gpus=available_gpus,
        instance_id=instance_id,
        omitted_dormant_enabled=omitted_dormant_enabled,
    )


def _activate_due_maintenance_retries(
    runtime: MachineRuntime,
    registered: Sequence[ProjectBinding],
) -> None:
    """Wake backoff-delayed Projects when their durable retry becomes due."""
    now = time.monotonic()
    current_by_project = {binding.project_id: binding for binding in registered}
    for project_id, wait in tuple(runtime.maintenance_waits.items()):
        binding = wait.binding
        if current_by_project.get(project_id) != binding or not binding.enabled:
            del runtime.maintenance_waits[project_id]
        elif now >= wait.due_at:
            del runtime.maintenance_waits[project_id]
            if wait.idle_blocking or not runtime.working_set.has_current_activation(binding):
                try:
                    runtime.working_set.activate(binding, "maintenance_retry_due")
                except ValueError:
                    pass


def dispatch_machine_cycle(
    runtime: MachineRuntime,
    *,
    available_gpus: list[int] | None = None,
    executor: Executor | None = None,
) -> list[dict[str, Any]]:
    """Dispatch registered projects once in stable round-robin order."""
    with runtime.scheduler_authority(blocking=False) as acquired:
        if not acquired:
            return []
        with runtime.migration_read_guard() as is_migration_clear:
            if not is_migration_clear:
                return []
            return dispatch_machine_cycle_locked(runtime, available_gpus=available_gpus, executor=executor)
