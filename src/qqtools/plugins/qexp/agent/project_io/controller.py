"""Thin turn/epoch coordinator composing Project I/O domain drivers."""

from __future__ import annotations

import time
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from typing import Any

from ...config_types import RootConfig
from ...runtime.paths import machine_project_paths
from ...runtime.records import utc_now
from ...runtime.resources.reservations import ReservationIdentity
from ...scheduling.grants import BorrowAdmissionGrant
from ..bindings import ProjectBinding
from ..context import MachineRuntime
from ..machine_snapshot_publication_health import SNAPSHOT_HEALTH_ITEM_LIMIT
from ..registration_renewal_health import REGISTRATION_RENEWAL_HEALTH_ITEM_LIMIT
from ..scheduler_diagnostics import ProducerCoverageCheckpoint
from .admission import ProjectIOAdmission
from .drivers import (
    ActivationWorkingSetDriver,
    DriverServices,
    MachineHeartbeatRenewalDriver,
    MaintenanceAndUpgradeDriver,
    SchedulerDispatchDriver,
)
from .drivers.common import MAX_RETAINED_SCHEDULER_INTENTS, ServiceKey
from .executor import ProjectIOExecutor
from .ledger import FailureBackoff, OperationLedger
from .protocol import IDLE_DECISION_GUARD_PROJECT_ID, PROJECT_IO_OVERDUE_SECONDS, ProjectIORequest, ValidationIdentity
from .turn_tracker import WriteThroughTurnTracker

# Preserved module-level bound for test subprocess tuning (`test_agent_lifecycle_independence.py`).
_MAX_RETAINED_SCHEDULER_INTENTS = MAX_RETAINED_SCHEDULER_INTENTS
_FailureBackoff = FailureBackoff


def _admission_operation(method: Callable[..., Any]) -> Callable[..., Any]:
    """Run one controller operation inside the shared admission turn."""

    @wraps(method)
    def wrapped(self: ProjectIOController, *args: Any, **kwargs: Any) -> Any:
        with self.admission_turn():
            return method(self, *args, **kwargs)

    return wrapped


class ProjectIOController:
    """Thin turn and epoch coordinator composing Project I/O domain drivers."""

    def __init__(
        self,
        runtime: MachineRuntime,
        executor: ProjectIOExecutor,
        *,
        monotonic: Callable[[], float] = time.monotonic,
        utc_clock: Callable[[], str] = utc_now,
    ) -> None:
        self.runtime = runtime
        self.executor = executor
        self._monotonic = monotonic
        self._utc_clock = utc_clock
        dynamic_monotonic = lambda: self._monotonic()
        self._service_ledger: OperationLedger[ServiceKey, Any] = OperationLedger(monotonic=dynamic_monotonic)
        self.turn_tracker = WriteThroughTurnTracker(
            runtime,
            executor,
            monotonic=dynamic_monotonic,
            admission=ProjectIOAdmission(monotonic=dynamic_monotonic),
        )
        self._services = DriverServices(
            runtime=runtime,
            executor=executor,
            turn_tracker=self.turn_tracker,
            service_ledger=self._service_ledger,
            monotonic=dynamic_monotonic,
            utc_clock=utc_clock,
            max_retained_intents=_MAX_RETAINED_SCHEDULER_INTENTS,
        )
        self._scheduler_driver = SchedulerDispatchDriver(self._services)
        self._activation_driver = ActivationWorkingSetDriver(self._services)
        self._heartbeat_driver = MachineHeartbeatRenewalDriver(self._services)
        self._maintenance_driver = MaintenanceAndUpgradeDriver(self._services)

        self._services.offer_hook = lambda *args, **kwargs: self._offer_new_request(*args, **kwargs)
        self._services.observe_upgrade_idle_hook = self._observe_upgrade_idle
        self._services.mark_ready_index_needed_hook = self._mark_ready_index_needed
        self._services.on_activation_replay_advanced_hook = self._on_activation_replay_advanced
        self._services.scheduler_is_quiescent_hook = lambda binding, rev: self.scheduler_is_quiescent(binding, rev)
        self._services.advance_pending_idle_probes_hook = lambda unresolved, identities: (
            self._scheduler_driver.idle_job_demand.advance_pending_probes(self, unresolved, identities)
        )
        self._services.service_retry_is_due_hook = lambda key: self._service_retry_is_due(key)
        self.turn_tracker.set_callbacks(
            on_first_healthy_poll=self._on_first_healthy_poll,
            on_active_poll=self._on_active_poll,
            on_commit_boundary=self._scheduler_driver.service_idle_job_guard,
            on_turn_exit=self._on_turn_exit,
        )

    def _on_first_healthy_poll(
        self,
        status: dict[str, Any],
        unresolved: tuple[ProjectIORequest, ...],
        blocked: set[tuple[str, str, str]],
        free_slots: int,
    ) -> None:
        epoch = status["executor_epoch"]
        registry_revision, bindings = self.runtime.load_registry_snapshot()
        self._heartbeat_driver.reconcile_registration_renewal_health(epoch, registry_revision, bindings, blocked)
        retained_request_identities = {self._request_identity(request) for request in unresolved}
        # Only observed registry/epoch changes invalidate retry state. A busy
        # worker lock yields an unknown epoch, not evidence of a new epoch.
        # A producer's resident/admission subset is not the registry and must
        # never erase another lane's still-current backoff.
        self._service_ledger.prune(
            registry_revision=registry_revision,
            executor_epoch=epoch,
            envelope=status.get("envelope"),
            retained_request_identities=retained_request_identities,
        )
        owners = [
            (self.executor.runtime_id, binding.project_id, binding.registration_generation)
            for binding in bindings
            if isinstance(binding.registration_generation, str) and binding.registration_generation
        ]
        owners.extend(
            (request.runtime_id, request.project_id, request.registration_generation) for request in unresolved
        )
        idle_guard_request = self._scheduler_driver.idle_guard_request
        if idle_guard_request is not None and idle_guard_request[0] == registry_revision:
            owners.append((self.executor.runtime_id, IDLE_DECISION_GUARD_PROJECT_ID, self.executor.runtime_id))
        owners.extend(
            (self.executor.runtime_id, binding.project_id, binding.registration_generation)
            for binding in self.runtime.activation_consumer_retirements.select_pending(bindings, limit=64)
            if isinstance(binding.registration_generation, str) and binding.registration_generation
        )
        self.turn_tracker.admission.begin(owners, blocked=blocked, free_slots=free_slots)

    def _on_active_poll(self, epoch: str, blocked: set[tuple[str, str, str]]) -> None:
        self._heartbeat_driver.registration_renewal_health.reconcile(epoch, blocked)

    def _on_turn_exit(self, snapshot_admission_status: dict[str, Any] | None) -> None:
        self._heartbeat_driver.snapshots.finish_admission(snapshot_admission_status)
        self._scheduler_driver.on_turn_exit()

    def _on_activation_replay_advanced(
        self, identity: ValidationIdentity, project_id: str, descriptor_unresolved: bool
    ) -> None:
        self._maintenance_driver.on_activation_replay_advanced(identity, descriptor_unresolved=descriptor_unresolved)
        self.runtime.maintenance_retry_deadlines.pop(project_id, None)
        self.runtime.maintenance_retry_idle_blocked_projects.discard(project_id)

    # --- Shared internal accessors composed from tracker, ledger, and drivers ---

    @property
    def progress(self):
        return self._activation_driver.progress

    @property
    def _admission(self) -> ProjectIOAdmission:
        return self.turn_tracker.admission

    @property
    def _observed_executor_epoch(self) -> str | None:
        return self.turn_tracker.observed_executor_epoch

    @_observed_executor_epoch.setter
    def _observed_executor_epoch(self, value: str | None) -> None:
        self.turn_tracker.observed_executor_epoch = value

    @property
    def _started_requests(self) -> set[str]:
        return self.turn_tracker.started_requests

    @property
    def _validated(self) -> set[ValidationIdentity]:
        return self._services.validated

    @property
    def _service_backoff(self) -> dict[ServiceKey, FailureBackoff]:
        return self._service_ledger.backoffs

    @property
    def _backoff(self) -> dict[ValidationIdentity, FailureBackoff]:
        return self._activation_driver.backoff

    @property
    def _reservation_reconcile_backoff(self) -> dict[ServiceKey, FailureBackoff]:
        return self._scheduler_driver.reservation_reconcile_backoff

    @property
    def _observations(self) -> dict[ServiceKey, Mapping[str, Any]]:
        return self._scheduler_driver.observations

    @_observations.setter
    def _observations(self, value: dict[ServiceKey, Mapping[str, Any]]) -> None:
        self._scheduler_driver.observations = value

    @property
    def _empty_observations(self) -> dict[ServiceKey, Mapping[str, Any]]:
        return self._scheduler_driver.empty_observations

    @_empty_observations.setter
    def _empty_observations(self, value: dict[ServiceKey, Mapping[str, Any]]) -> None:
        self._scheduler_driver.empty_observations = value

    @property
    def _primary_rounds(self):
        return self._scheduler_driver.primary_rounds

    @property
    def _borrow_grants(self):
        return self._scheduler_driver.borrow_grants

    @property
    def _pending_claim_offers(self):
        return self._scheduler_driver.pending_claim_offers

    @property
    def _ready_index_build_policy(self):
        return self._scheduler_driver.ready_index_build_policy

    @property
    def _idle_job_guard(self):
        return self._scheduler_driver.idle_job_guard

    @property
    def _group_service(self):
        return self._activation_driver.group_service

    @property
    def _snapshots(self):
        return self._heartbeat_driver.snapshots

    @property
    def _registration_due(self):
        return self._heartbeat_driver.registration_due

    @property
    def _upgrade_status(self):
        return self._maintenance_driver.upgrade_status

    @property
    def _upgrade_due(self):
        return self._maintenance_driver.upgrade_due

    @property
    def _maintenance_descriptor_settled(self):
        return self._maintenance_driver.maintenance_descriptor_settled

    @property
    def _maintenance_descriptor_turns(self):
        return self._maintenance_driver.maintenance_descriptor_turns

    @property
    def _submission_due(self):
        return self._activation_driver.submission_due

    @property
    def _observation_due(self):
        return self._activation_driver.observation_due

    def _poll_admission_executor(
        self, *, force_poll: bool = False
    ) -> tuple[dict[str, Any], tuple[ProjectIORequest, ...]]:
        return self.turn_tracker.poll(force_poll=force_poll)

    def _offer_new_request(
        self,
        identity: ValidationIdentity,
        kind: str,
        action: Callable[[], None],
        *parts: str,
        deadline: float | None = None,
        is_settled_recheck: bool = False,
    ) -> None:
        self._services.enqueue_admission_intent(
            identity, kind, action, *parts, deadline=deadline, is_settled_recheck=is_settled_recheck
        )

    def _binding_identity(
        self, binding: ProjectBinding, registry_revision: int, executor_epoch: str | None
    ) -> ValidationIdentity | None:
        return self._services.binding_identity(binding, registry_revision, executor_epoch)

    def _request_identity(self, request: ProjectIORequest) -> ValidationIdentity:
        return self._services.request_identity(request)

    def _binding_identity_is_validated(self, identity: ValidationIdentity) -> bool:
        return identity in self._services.validated

    def _service_retry_is_due(self, key: ServiceKey) -> bool:
        return self._service_ledger.retry_is_due(key)

    def _record_service_failure(self, key: ServiceKey) -> None:
        self._services.record_service_failure(key)

    def _start_observation_request(self, request: ProjectIORequest, service_key: ServiceKey) -> None:
        self._services.start_request(request, service_key)

    def _scheduler_quiescence_is_current(self, identity: ValidationIdentity | None, *, blocking: bool = True) -> bool:
        return self._scheduler_driver.scheduler_quiescence_is_current(identity, blocking=blocking)

    def _observe_upgrade_idle(self, identity: ValidationIdentity, idle: bool | None) -> None:
        self._maintenance_driver.observe_upgrade_idle(identity, idle)

    def _mark_ready_index_needed(self, identity: ValidationIdentity) -> None:
        self._scheduler_driver.mark_ready_index_needed(identity)

    def _advance_prevalidation_requests(
        self,
        unresolved: Sequence[ProjectIORequest],
        current_binding_identities: set[ValidationIdentity],
        executor_epoch: str,
        unresolved_request_ids: set[str],
    ) -> None:
        self._activation_driver.advance_prevalidation_requests(
            unresolved, current_binding_identities, executor_epoch, unresolved_request_ids
        )

    @staticmethod
    def _snapshot_service_key(identity: ValidationIdentity) -> ServiceKey:
        return MachineHeartbeatRenewalDriver.snapshot_service_key(identity)

    @staticmethod
    def _maintenance_descriptor_service_key(identity: ValidationIdentity) -> ServiceKey:
        return MaintenanceAndUpgradeDriver.maintenance_descriptor_service_key(identity)

    @staticmethod
    def _activation_service_key(identity: ValidationIdentity, operation_kind: str) -> ServiceKey:
        return ActivationWorkingSetDriver.activation_service_key(identity, operation_kind)

    def _reservation_has_registered_process(self, binding: ProjectBinding, reservation: ReservationIdentity) -> bool:
        return self._scheduler_driver.reservation_has_registered_process(binding, reservation)

    def _root_config(self, binding: ProjectBinding) -> RootConfig:
        return self._services.root_config(binding)

    # --- Turn lifecycle & public controller API ---

    @property
    def has_pending_admission(self) -> bool:
        """Return whether discovery or result consumption needs another service turn."""
        return self.turn_tracker.has_pending_admission or bool(self._scheduler_driver.pending_claim_offers)

    def pending_wait_seconds(self, default: float) -> float:
        """Bound idle waits while admitted work or responsive workers need polling."""
        from ...runtime.project_readiness import READINESS_INTERVAL_SECONDS

        default = min(default, READINESS_INTERVAL_SECONDS)
        if self.turn_tracker.admission.pending_count or self._scheduler_driver.pending_claim_offers:
            return min(default, 0.1)
        if self.turn_tracker.admission.has_deferred_work or self.turn_tracker.needs_successor_turn:
            return min(default, 0.1)
        if self.executor.has_ready_result():
            return min(default, 0.1)
        status = self.executor.status_view()
        request = self._scheduler_driver.idle_guard_request
        epoch = status.get("executor_epoch")
        ready_guard = (
            request is not None
            and isinstance(epoch, str)
            and status.get("envelope") == "healthy"
            and self._scheduler_driver.idle_job_guard.ready(request[0], epoch)
        )
        responsive = (
            status["active_worker_count"] - status["overdue_worker_count"] - status["exit_unverified_worker_count"]
        )
        free_slots = status["free_slot_count"] + ready_guard
        if responsive > ready_guard or (free_slots < status["capacity"] and status["overdue_worker_count"] == 0):
            return min(default, 0.1)
        return min(default, PROJECT_IO_OVERDUE_SECONDS / 2) if ready_guard else default

    @contextmanager
    def admission_turn(self) -> Iterator[None]:
        """Collect one pass, initializing its executor snapshot after input validation."""
        with self.turn_tracker.admission_turn():
            yield

    def validated_config(self, binding: ProjectBinding, registry_revision: int) -> RootConfig | None:
        return self._activation_driver.validated_config(binding, registry_revision)

    def is_binding_validated(self, binding: ProjectBinding, registry_revision: int) -> bool:
        return self._activation_driver.is_binding_validated(binding, registry_revision)

    @_admission_operation
    def advance_binding_validation(
        self, bindings: Sequence[ProjectBinding], registry_revision: int
    ) -> dict[str, RootConfig]:
        return self._activation_driver.advance_binding_validation(bindings, registry_revision)

    @_admission_operation
    def advance_upgrade_work(
        self, bindings: Sequence[ProjectBinding], registry_revision: int, *, await_health_observation: bool = False
    ) -> None:
        self._maintenance_driver.advance_upgrade_work(
            bindings, registry_revision, await_health_observation=await_health_observation
        )

    def upgrade_wait_detail(self, binding: ProjectBinding, revision: int) -> dict[str, Any] | None:
        return self._maintenance_driver.upgrade_wait_detail(binding, revision)

    @_admission_operation
    def advance_scheduler_observations(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        *,
        lane: str,
        admission_role: str,
        free_capacity: int | None = None,
        group_gpu_usage: Mapping[str, Mapping[str, int]] | None = None,
    ) -> dict[str, Mapping[str, Any]]:
        return self._scheduler_driver.advance_scheduler_observations(
            bindings,
            registry_revision,
            lane=lane,
            admission_role=admission_role,
            free_capacity=free_capacity,
            group_gpu_usage=group_gpu_usage,
        )

    @_admission_operation
    def advance_scheduler_cursor_commits(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        *,
        lane: str,
        admission_role: str,
        observations: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Mapping[str, Any]]:
        return self._scheduler_driver.advance_scheduler_cursor_commits(
            bindings, registry_revision, lane=lane, admission_role=admission_role, observations=observations
        )

    def scheduler_is_quiescent(self, binding: ProjectBinding, registry_revision: int) -> bool:
        if not isinstance(binding, ProjectBinding):
            raise ValueError("binding must be a ProjectBinding value.")
        if type(registry_revision) is not int or registry_revision < 0:
            raise ValueError("registry_revision must be a nonnegative integer.")
        identity = self._binding_identity(binding, registry_revision, self._observed_executor_epoch)
        return self._scheduler_quiescence_is_current(identity)

    def group_service_is_quiescent(self, binding: ProjectBinding, registry_revision: int) -> bool:
        return self._activation_driver.group_service_is_quiescent(binding, registry_revision)

    @_admission_operation
    def advance_group_service_probes(self, bindings: Sequence[ProjectBinding], registry_revision: int) -> None:
        self._activation_driver.advance_group_service_probes(bindings, registry_revision)

    def observe_idle_job_demand(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        *,
        gpu_capacity: int,
        cpu_capacity: int,
        capacity_key: str,
        deadline: float,
    ) -> tuple[str, str | None]:
        return self._scheduler_driver.observe_idle_job_demand(
            self,
            bindings,
            registry_revision,
            gpu_capacity=gpu_capacity,
            cpu_capacity=cpu_capacity,
            capacity_key=capacity_key,
            deadline=deadline,
        )

    @contextmanager
    def idle_executor_guard(
        self,
        expected_epoch: str,
        *,
        deadline: float,
        registry_lock_path: Path,
        pre_executor_check: Callable[[], bool],
    ) -> Iterator[bool]:
        with self._scheduler_driver.idle_executor_guard(
            expected_epoch,
            deadline=deadline,
            registry_lock_path=registry_lock_path,
            pre_executor_check=pre_executor_check,
        ) as granted:
            yield granted

    def close_idle_job_observation(self) -> None:
        self._scheduler_driver.close_idle_job_observation()

    def service_queued_idle_job_demand(
        self, bindings: Sequence[ProjectBinding], registry_revision: int, *, capacity: tuple[int, int, str] | None
    ) -> None:
        self._scheduler_driver.service_queued_idle_job_demand(self, bindings, registry_revision, capacity=capacity)

    def advance_idle_job_demand(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        *,
        gpu_capacity: int,
        cpu_capacity: int,
        capacity_key: str,
    ) -> str:
        return self._scheduler_driver.advance_idle_job_demand(
            self,
            bindings,
            registry_revision,
            gpu_capacity=gpu_capacity,
            cpu_capacity=cpu_capacity,
            capacity_key=capacity_key,
        )

    def request_idle_job_guard(self, bindings: tuple[ProjectBinding, ...], registry_revision: int) -> None:
        self._scheduler_driver.request_idle_job_guard(bindings, registry_revision)

    def disarm_idle_job_guard(self, *, clear_census: bool = True) -> None:
        self._scheduler_driver.disarm_idle_job_guard(clear_census=clear_census)

    def register_idle_job_guard_service(
        self, bindings: tuple[ProjectBinding, ...], registry_revision: int, *, can_start: bool
    ) -> None:
        self._scheduler_driver.register_idle_job_guard_service(bindings, registry_revision, can_start=can_start)

    @contextmanager
    def authorize_idle_job_guard(
        self, revision: int, epoch: str, digest: str, project_count: int, deadline: float
    ) -> Iterator[bool]:
        with self._scheduler_driver.authorize_idle_job_guard(
            revision, epoch, digest, project_count, deadline
        ) as granted:
            yield granted

    @_admission_operation
    def advance_scheduler_quiescence(self, bindings: Sequence[ProjectBinding], registry_revision: int) -> None:
        self._scheduler_driver.advance_scheduler_quiescence(bindings, registry_revision)

    def inspect_dormant_emptiness_proofs(
        self,
        dormant_bindings: Sequence[ProjectBinding],
        registry_revision: int,
        *,
        lane: str,
        visible_capacity: int,
        free_capacity: int,
    ) -> tuple[bool, list[ProjectBinding]]:
        return self._scheduler_driver.inspect_dormant_emptiness_proofs(
            dormant_bindings,
            registry_revision,
            lane=lane,
            visible_capacity=visible_capacity,
            free_capacity=free_capacity,
        )

    def has_valid_dormant_emptiness_proofs(
        self,
        dormant_bindings: Sequence[ProjectBinding],
        registry_revision: int,
        *,
        lane: str,
        visible_capacity: int,
        free_capacity: int,
    ) -> bool:
        return self._scheduler_driver.has_valid_dormant_emptiness_proofs(
            dormant_bindings,
            registry_revision,
            lane=lane,
            visible_capacity=visible_capacity,
            free_capacity=free_capacity,
        )

    @_admission_operation
    def issue_borrow_admission(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        *,
        lane: str,
        visible_capacity: int,
        free_capacity: int,
    ) -> BorrowAdmissionGrant | None:
        return self._scheduler_driver.issue_borrow_admission(
            bindings, registry_revision, lane=lane, visible_capacity=visible_capacity, free_capacity=free_capacity
        )

    @_admission_operation
    def invalidate_borrow_admission(self, lane: str) -> None:
        self._scheduler_driver.invalidate_borrow_admission(lane)

    @_admission_operation
    def advance_scheduler_claims(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        *,
        lane: str,
        admission_role: str,
        observations: Mapping[str, Mapping[str, Any]],
        available_gpu_ids: Sequence[int],
        available_cpu_slots: int,
        borrow_admission: BorrowAdmissionGrant | None = None,
    ) -> dict[str, Mapping[str, Any]]:
        return self._scheduler_driver.advance_scheduler_claims(
            bindings,
            registry_revision,
            lane=lane,
            admission_role=admission_role,
            observations=observations,
            available_gpu_ids=available_gpu_ids,
            available_cpu_slots=available_cpu_slots,
            borrow_admission=borrow_admission,
        )

    @_admission_operation
    def advance_scheduler_reservation_reconciliations(
        self, bindings: Sequence[ProjectBinding], registry_revision: int, *, reservations: Sequence[ReservationIdentity]
    ) -> tuple[ReservationIdentity, ...]:
        return self._scheduler_driver.advance_scheduler_reservation_reconciliations(
            bindings, registry_revision, reservations=reservations
        )

    @_admission_operation
    def advance_scheduler_launch_authorizations(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        *,
        reservations: Sequence[ReservationIdentity],
        active_reservation_ids: Collection[str] | None = None,
    ) -> dict[str, Mapping[str, Any]]:
        return self._scheduler_driver.advance_scheduler_launch_authorizations(
            bindings,
            registry_revision,
            reservations=reservations,
            active_reservation_ids=active_reservation_ids,
        )

    def retry_scheduler_launch_authorization(self, reservation: ReservationIdentity) -> None:
        self._scheduler_driver.retry_scheduler_launch_authorization(reservation)

    @_admission_operation
    def advance_scheduler_due_offers(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        *,
        start_excluded_project_ids: Collection[str] = (),
    ) -> dict[str, Mapping[str, Any]]:
        return self._scheduler_driver.advance_scheduler_due_offers(
            bindings, registry_revision, start_excluded_project_ids=start_excluded_project_ids
        )

    @_admission_operation
    def advance_scheduler_ready_index_builds(
        self, bindings: Sequence[ProjectBinding], registry_revision: int, *, observed_only: bool = False
    ) -> dict[str, Mapping[str, Any]]:
        return self._scheduler_driver.advance_scheduler_ready_index_builds(
            bindings, registry_revision, observed_only=observed_only
        )

    @_admission_operation
    def advance_maintenance_descriptor_work(
        self, bindings: Sequence[ProjectBinding], registry_revision: int
    ) -> dict[str, Mapping[str, Any]]:
        return self._maintenance_driver.advance_maintenance_descriptor_work(bindings, registry_revision)

    @_admission_operation
    def advance_maintenance_event_flushes(
        self, bindings: Sequence[ProjectBinding], registry_revision: int
    ) -> dict[str, Mapping[str, Any]]:
        return self._maintenance_driver.advance_maintenance_event_flushes(bindings, registry_revision)

    @_admission_operation
    def advance_machine_snapshot_publications(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        *,
        instance_id: str,
        pid: int | None,
        visible_gpu_ids: Sequence[int],
        reservations: Sequence[Mapping[str, Any]],
        heartbeat_interval_seconds: int | float,
        started_at: str,
        gpu_policy: object,
        observed_registry_revision: int | None = None,
    ) -> dict[str, Mapping[str, Any]]:
        return self._heartbeat_driver.advance_machine_snapshot_publications(
            bindings,
            registry_revision,
            instance_id=instance_id,
            pid=pid,
            visible_gpu_ids=visible_gpu_ids,
            reservations=reservations,
            heartbeat_interval_seconds=heartbeat_interval_seconds,
            started_at=started_at,
            gpu_policy=gpu_policy,
            observed_registry_revision=observed_registry_revision,
        )

    def machine_snapshot_health_view(self, *, limit: int = SNAPSHOT_HEALTH_ITEM_LIMIT) -> dict[str, object]:
        return self._heartbeat_driver.machine_snapshot_health_view(limit=limit)

    def machine_snapshot_latest_success(
        self, *, runtime_id: str, agent_instance_id: str, project_id: str, registration_generation: str
    ) -> tuple[int, str] | None:
        return self._heartbeat_driver.machine_snapshot_latest_success(
            runtime_id=runtime_id,
            agent_instance_id=agent_instance_id,
            project_id=project_id,
            registration_generation=registration_generation,
        )

    def prune_machine_snapshot_observations(self, registered: Sequence[ProjectBinding]) -> None:
        self._heartbeat_driver.prune_machine_snapshot_observations(registered)

    def prune_machine_snapshot_progress(self, bindings: Sequence[ProjectBinding]) -> None:
        self._heartbeat_driver.prune_machine_snapshot_progress(bindings)

    def record_scheduler_coverage(self, checkpoint: ProducerCoverageCheckpoint, *, instance_id: str) -> None:
        self._heartbeat_driver.record_scheduler_coverage(checkpoint, instance_id=instance_id)

    def registration_renewal_health_view(
        self, *, limit: int = REGISTRATION_RENEWAL_HEALTH_ITEM_LIMIT
    ) -> dict[str, object]:
        return self._heartbeat_driver.registration_renewal_health_view(limit=limit)

    def advance_registration_renewals(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        *,
        renewal_horizon_seconds: int | float,
    ) -> dict[str, Mapping[str, Any]]:
        should_acknowledge_prepare_failure = not self.turn_tracker.scope_active
        with self.admission_turn():
            return self._heartbeat_driver.collect_registration_renewals(
                bindings,
                registry_revision,
                renewal_horizon_seconds,
                should_acknowledge_prepare_failure=should_acknowledge_prepare_failure,
            )

    @_admission_operation
    def advance_activation_observations(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        replay_cursors: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> dict[str, Mapping[str, Any]]:
        return self._activation_driver.advance_activation_observations(bindings, registry_revision, replay_cursors)

    @_admission_operation
    def advance_activation_consumer_registrations(
        self, bindings: Sequence[ProjectBinding], registry_revision: int, *, process_fence: str
    ) -> dict[str, Mapping[str, Any]]:
        return self._activation_driver.advance_activation_consumer_registrations(
            bindings, registry_revision, process_fence=process_fence
        )

    @_admission_operation
    def advance_activation_consumer_acks(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        acknowledgements: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Mapping[str, Any]]:
        return self._activation_driver.advance_activation_consumer_acks(bindings, registry_revision, acknowledgements)

    @_admission_operation
    def advance_activation_consumer_retirements(
        self, bindings: Sequence[ProjectBinding], registry_revision: int
    ) -> dict[str, Mapping[str, Any]]:
        return self._activation_driver.advance_activation_consumer_retirements(bindings, registry_revision)

    @_admission_operation
    def advance_scheduling_readiness(
        self, bindings: Sequence[ProjectBinding], registry_revision: int, eligible_projects: set[str]
    ) -> None:
        self._activation_driver.advance_scheduling_readiness(bindings, registry_revision, eligible_projects)

    @_admission_operation
    def advance_authority_services(
        self, bindings: Sequence[ProjectBinding], registry_revision: int, attempts: Mapping[str, Mapping[str, Any]]
    ) -> dict[str, Mapping[str, Any]]:
        return self._activation_driver.advance_authority_services(bindings, registry_revision, attempts)

    @_admission_operation
    def advance_authority_renewals(
        self, bindings: Sequence[ProjectBinding], registry_revision: int, observations: Mapping[str, Mapping[str, Any]]
    ) -> dict[str, Mapping[str, Any]]:
        return self._activation_driver.advance_authority_renewals(bindings, registry_revision, observations)

    @_admission_operation
    def advance_authority_orphan_recoveries(
        self, bindings: Sequence[ProjectBinding], registry_revision: int, attempts: Mapping[str, Mapping[str, Any]]
    ) -> dict[str, Mapping[str, Any]]:
        return self._activation_driver.advance_authority_orphan_recoveries(bindings, registry_revision, attempts)

    @_admission_operation
    def advance_authority_terminal_observations(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        attempts: Mapping[str, Mapping[str, Any]],
        *,
        settled_rechecks: frozenset[str] = frozenset(),
    ) -> dict[str, Mapping[str, Any]]:
        return self._activation_driver.advance_authority_terminal_observations(
            bindings, registry_revision, attempts, settled_rechecks=settled_rechecks
        )

    @_admission_operation
    def advance_authority_running_publications(
        self, bindings: Sequence[ProjectBinding], registry_revision: int, registrations: Mapping[str, Mapping[str, Any]]
    ) -> dict[str, Mapping[str, Any]]:
        return self._activation_driver.advance_authority_running_publications(
            bindings, registry_revision, registrations
        )

    @_admission_operation
    def advance_authority_termination_commits(
        self, bindings: Sequence[ProjectBinding], registry_revision: int, decisions: Mapping[str, Mapping[str, Any]]
    ) -> dict[str, Mapping[str, Any]]:
        return self._activation_driver.advance_authority_termination_commits(bindings, registry_revision, decisions)

    @_admission_operation
    def advance_authority_terminal_publications(
        self, bindings: Sequence[ProjectBinding], registry_revision: int, transitions: Mapping[str, Mapping[str, Any]]
    ) -> dict[str, Mapping[str, Any]]:
        return self._activation_driver.advance_authority_terminal_publications(bindings, registry_revision, transitions)

    @_admission_operation
    def advance_submission_control(self, bindings: Sequence[ProjectBinding], registry_revision: int) -> None:
        self._activation_driver.advance_submission_control(bindings, registry_revision)

    @_admission_operation
    def advance_observation_maintenance(self, bindings: Sequence[ProjectBinding], registry_revision: int) -> None:
        self._activation_driver.advance_observation_maintenance(bindings, registry_revision)

    @_admission_operation
    def advance_progress_projection(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        parameters_by_project: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Mapping[str, Any]]:
        return self._activation_driver.advance_activation_io(
            "progress_projection", bindings, registry_revision, parameters_by_project, require_validated=False
        )

    @_admission_operation
    def advance_recovery_admission(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        parameters_by_project: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Mapping[str, Any]]:
        return self._activation_driver.advance_activation_io(
            "recovery_admission", bindings, registry_revision, parameters_by_project, require_validated=False
        )

    @_admission_operation
    def advance_recovery_capture_transitions(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        parameters_by_project: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Mapping[str, Any]]:
        return self._activation_driver.advance_activation_io(
            "recovery_capture_transition", bindings, registry_revision, parameters_by_project, require_validated=False
        )

    @_admission_operation
    def advance_recovery_group_authority(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        parameters_by_project: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Mapping[str, Any]]:
        return self._activation_driver.advance_activation_io(
            "recovery_group_authority", bindings, registry_revision, parameters_by_project, require_validated=False
        )

    @_admission_operation
    def advance_recovery_source_releases(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        parameters_by_project: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Mapping[str, Any]]:
        return self._activation_driver.advance_activation_io(
            "recovery_source_release", bindings, registry_revision, parameters_by_project, require_validated=False
        )

    @_admission_operation
    def advance_recovery_source_holds(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        parameters_by_project: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Mapping[str, Any]]:
        return self._activation_driver.advance_activation_io(
            "recovery_source_hold", bindings, registry_revision, parameters_by_project, require_validated=False
        )

    @_admission_operation
    def advance_legacy_capture_scans(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        parameters_by_project: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Mapping[str, Any]]:
        return self._activation_driver.advance_activation_io(
            "legacy_capture_scan", bindings, registry_revision, parameters_by_project, require_validated=False
        )

    @_admission_operation
    def advance_legacy_capture_reads(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        parameters_by_project: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Mapping[str, Any]]:
        return self._activation_driver.advance_activation_io(
            "legacy_capture_read", bindings, registry_revision, parameters_by_project, require_validated=False
        )

    def advance_progress_work(self, bindings: Sequence[ProjectBinding], registry_revision: int) -> None:
        self._activation_driver.progress.advance(self, bindings, registry_revision)
