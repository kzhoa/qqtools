"""Machine snapshot publication and registration renewal driver."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from functools import partial
from typing import Any

from ...bindings import ProjectBinding
from ...machine_snapshot_publication import MachineSnapshotPublication, SnapshotInputs
from ...machine_snapshot_publication_health import SNAPSHOT_HEALTH_ITEM_LIMIT, SnapshotPublicationHealth
from ...registration_renewal_health import REGISTRATION_RENEWAL_HEALTH_ITEM_LIMIT, RegistrationRenewalHealth
from ...scheduler_diagnostics import ProducerCoverageCheckpoint
from ..executor import ProjectIOProtocolError
from ..ledger import OperationLedger
from ..protocol import ProjectIORequest, ValidationIdentity
from .common import MAX_BACKOFF_SECONDS, DriverServices, ServiceKey
from .request_decisions import RequestProgress, RequestProgressFacts, decide_request_progress


class MachineHeartbeatRenewalDriver:
    """Own machine snapshot publication and registration lease renewal orchestration."""

    def __init__(self, services: DriverServices) -> None:
        self._services = services
        self.snapshots = MachineSnapshotPublication(
            services.runtime,
            SnapshotPublicationHealth(
                monotonic=services.monotonic,
                utc_clock=services.utc_clock,
                max_retry_seconds=MAX_BACKOFF_SECONDS,
            ),
            services.monotonic,
        )
        self.registration_ledger: OperationLedger[ValidationIdentity, float] = OperationLedger(
            monotonic=services.monotonic
        )
        self.registration_deadlines: dict[ValidationIdentity, float] = {}
        self.registration_renewal_health = RegistrationRenewalHealth(
            monotonic=services.monotonic,
            utc_clock=services.utc_clock,
        )
        self._registration_health_registry: tuple[str, int, tuple[ProjectBinding, ...]] | None = None

    @property
    def registration_due(self) -> dict[ValidationIdentity, float]:
        return self.registration_ledger.due_at

    @staticmethod
    def snapshot_service_key(identity: ValidationIdentity) -> ServiceKey:
        return (identity, "machine_snapshot_publish", "snapshot", "machine")

    @staticmethod
    def registration_renew_service_key(identity: ValidationIdentity) -> ServiceKey:
        return (identity, "registration_renew", "renewal", "registration")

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
        """Advance one isolated advisory snapshot publication per validated binding."""
        if type(registry_revision) is not int or registry_revision < 0:
            raise ValueError("registry_revision must be a nonnegative integer.")
        inputs = SnapshotInputs.from_observation(
            instance_id=instance_id,
            pid=pid,
            visible_gpu_ids=visible_gpu_ids,
            reservations=reservations,
            heartbeat_interval_seconds=heartbeat_interval_seconds,
            started_at=started_at,
            gpu_policy=gpu_policy,
        )
        self.snapshots.health.reset_instance(instance_id)

        executor_status, unresolved = self._services.poll_admission()
        executor_epoch = executor_status.get("executor_epoch")
        if executor_status.get("envelope") == "unknown" or not isinstance(executor_epoch, str):
            self.snapshots.clear_unknown_admission()
            return {}
        self._services.observed_executor_epoch = executor_epoch
        current: dict[ValidationIdentity, ProjectBinding] = {}
        for binding in bindings:
            identity = self._services.binding_identity(binding, registry_revision, executor_epoch)
            if (
                identity is not None
                and binding.enabled is True
                and identity in self._services.validated
                and identity not in current
            ):
                current[identity] = binding
        self.snapshots.health.prune(current)

        self._services.started_requests.intersection_update(request.request_id for request in unresolved)
        completions: dict[str, Mapping[str, Any]] = {}
        processed_projects: set[str] = set()
        for request in unresolved:
            if request.operation_kind != "machine_snapshot_publish":
                continue
            identity = self._services.request_identity(request)
            binding = current.get(identity)
            if binding is None:
                if decide_request_progress(
                    RequestProgressFacts(has_unresolved_request=True, binding_is_current=False)
                ) == RequestProgress.RESOLVE_STALE and self._services.executor.resolve_stale_machine_snapshot(
                    request.request_id, request
                ):
                    self._services.started_requests.discard(request.request_id)
                continue
            processed_projects.add(binding.project_id)
            completion = self._advance_machine_snapshot_request(
                identity, request, instance_id, observed_registry_revision
            )
            if completion is not None:
                completions[binding.project_id] = completion

        can_start = self._services.can_start(executor_status)
        eligible = (
            identity
            for identity in current
            if identity.project_id not in processed_projects
            and (not can_start or self._services.service_retry_is_due(self.snapshot_service_key(identity)))
        )
        for identity, parameters, deadline in self.snapshots.due_offers(eligible, inputs, can_start=can_start):
            self._services.offer_new_request(
                identity,
                "machine_snapshot_publish",
                partial(
                    self._prepare_machine_snapshot_publish_request,
                    current[identity],
                    registry_revision,
                    parameters,
                    self.snapshot_service_key(identity),
                ),
                deadline=deadline,
            )
        return completions

    def _advance_machine_snapshot_request(
        self,
        identity: ValidationIdentity,
        request: ProjectIORequest,
        instance_id: str,
        observed_registry_revision: int | None,
    ) -> Mapping[str, Any] | None:
        service_key = self.snapshot_service_key(identity)
        retry_is_due = self._services.service_retry_is_due(service_key)
        self.snapshots.observe_pending(identity, request, instance_id, retry_is_due=retry_is_due)
        try:
            self._services.executor._load_process(request.request_id)
        except FileNotFoundError:
            self._services.started_requests.discard(request.request_id)
            process_running = False
            result = self._services.executor.load_result(request.request_id)
        else:
            process_running = True
            result = None
        if result is not None and result.request != request:
            raise ProjectIOProtocolError("machine snapshot result changed request identity.")
        if result is not None:
            self.snapshots.report_stage(
                identity, request, "result_ready", instance_id=instance_id, reason=result.reason_code
            )
        decision = decide_request_progress(
            RequestProgressFacts(
                has_unresolved_request=True,
                binding_is_current=True,
                request_matches=True,
                process_running=process_running,
                has_result=result is not None,
                result_status=result.status if result is not None else None,
                retry_is_due=retry_is_due,
                ambiguous_resets_for_retry=True,
            )
        )
        if decision == RequestProgress.DEFER:
            if process_running:
                self._services.started_requests.add(request.request_id)
                self.snapshots.report_stage(identity, request, "started", instance_id=instance_id)
            return None
        if decision == RequestProgress.START_EXISTING:
            self._start_machine_snapshot_request(request, service_key)
            return None
        if decision == RequestProgress.RETRY_EXACT:
            if self._services.executor.reset_ambiguous_machine_snapshot_for_retry(request.request_id, request):
                self._back_off_snapshot_request(service_key, request, instance_id, "outcome_unknown")
                if self._services.service_retry_is_due(service_key):
                    self._start_machine_snapshot_request(request, service_key)
            return None
        consumed = self._services.executor.consume(request.request_id, request)
        if consumed is None:
            return None
        self._services.started_requests.discard(request.request_id)
        disposition = self.snapshots.record_consumed_result(
            identity, consumed, instance_id=instance_id, observed_registry_revision=observed_registry_revision
        )
        if disposition.kind == "published":
            self._services.clear_service_failure(service_key)
        else:
            if disposition.kind == "stale":
                self._services.validated.discard(identity)
            self._back_off_snapshot_request(service_key, request, instance_id, disposition.failure_reason)
        return disposition.completion

    def machine_snapshot_health_view(self, *, limit: int = SNAPSHOT_HEALTH_ITEM_LIMIT) -> dict[str, object]:
        return self.snapshots.health.view(limit=limit)

    def machine_snapshot_latest_success(
        self, *, runtime_id: str, agent_instance_id: str, project_id: str, registration_generation: str
    ) -> tuple[int, str] | None:
        return self.snapshots.health.latest_success(
            runtime_id=runtime_id,
            agent_instance_id=agent_instance_id,
            project_id=project_id,
            registration_generation=registration_generation,
        )

    def prune_machine_snapshot_observations(self, registered: Sequence[ProjectBinding]) -> None:
        self.snapshots.prune_machine_snapshot_observations(registered)

    def prune_machine_snapshot_progress(self, bindings: Sequence[ProjectBinding]) -> None:
        self.snapshots.prune_machine_snapshot_progress(bindings)

    def record_scheduler_coverage(self, checkpoint: ProducerCoverageCheckpoint, *, instance_id: str) -> None:
        self.snapshots.record_scheduler_coverage(checkpoint, instance_id=instance_id)

    def _back_off_snapshot_request(
        self,
        service_key: ServiceKey,
        request: ProjectIORequest,
        instance_id: str,
        reason: str | None,
    ) -> None:
        self._services.record_service_failure(service_key)
        self.snapshots.report_failure(
            self._services.request_identity(request),
            request.parameters,
            instance_id,
            reason=reason,
            request_id=request.request_id,
            retry_at=self._services.service_ledger.backoffs[service_key].retry_at,
        )

    def _prepare_machine_snapshot_publish_request(
        self,
        binding: ProjectBinding,
        registry_revision: int,
        parameters: Mapping[str, Any],
        service_key: ServiceKey,
    ) -> None:
        instance_id = parameters["instance_id"]
        self.snapshots.record_grant(service_key[0], instance_id)
        identity = self._services.binding_identity(binding, registry_revision, self._services.observed_executor_epoch)
        if not self.snapshots.can_prepare(binding, identity, instance_id):
            return
        try:
            request = self._services.executor.prepare_machine_snapshot_publish(
                binding,
                registry_revision,
                **parameters,
            )
        except (OSError, RuntimeError, ValueError):
            self._services.record_service_failure(service_key)
            if identity is not None:
                self.snapshots.report_failure(
                    identity,
                    parameters,
                    instance_id,
                    reason="request_prepare_failed",
                    retry_at=self._services.service_ledger.backoffs[service_key].retry_at,
                )
            return
        identity = self._services.binding_identity(binding, registry_revision, request.executor_epoch)
        if identity is not None:
            self.snapshots.report_stage(identity, request, "queued", instance_id=instance_id)
        self._start_machine_snapshot_request(request, service_key)

    def _start_machine_snapshot_request(
        self,
        request: ProjectIORequest,
        service_key: ServiceKey,
    ) -> None:
        instance_id = request.parameters["instance_id"]
        try:
            process = self._services.executor.start(request.request_id)
        except (OSError, RuntimeError, ValueError):
            process = None
        if process is None:
            self._back_off_snapshot_request(service_key, request, instance_id, "worker_start_failed")
            return
        self._services.started_requests.add(request.request_id)
        self._services.clear_service_failure(service_key)
        self.snapshots.report_stage(
            self._services.request_identity(request), request, "started", instance_id=instance_id
        )

    def reconcile_registration_renewal_health(
        self,
        executor_epoch: str,
        registry_revision: int,
        bindings: tuple[ProjectBinding, ...],
        occupied_owners: set[tuple[str, str, str]],
    ) -> None:
        previous = self._registration_health_registry
        current = None
        if previous is None or previous[:2] != (executor_epoch, registry_revision) or previous[2] is not bindings:
            current = frozenset(
                identity
                for binding in bindings
                if binding.enabled is True
                and (identity := self._services.binding_identity(binding, registry_revision, executor_epoch))
                is not None
            )
            self._registration_health_registry = (executor_epoch, registry_revision, bindings)
        self.registration_renewal_health.reconcile(executor_epoch, occupied_owners, current)

    def registration_renewal_health_view(
        self, *, limit: int = REGISTRATION_RENEWAL_HEALTH_ITEM_LIMIT
    ) -> dict[str, object]:
        return self.registration_renewal_health.view(limit=limit)

    def collect_registration_renewals(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        renewal_horizon_seconds: int | float,
        *,
        should_acknowledge_prepare_failure: bool,
    ) -> dict[str, Mapping[str, Any]]:
        if type(registry_revision) is not int or registry_revision < 0:
            raise ValueError("registry_revision must be a nonnegative integer.")
        if (
            type(renewal_horizon_seconds) not in {int, float}
            or (type(renewal_horizon_seconds) is float and not math.isfinite(renewal_horizon_seconds))
            or renewal_horizon_seconds < 0
            or renewal_horizon_seconds > 86_400
        ):
            raise ValueError("renewal_horizon_seconds is invalid.")

        executor_status, unresolved = self._services.poll_admission()
        executor_epoch = executor_status.get("executor_epoch")
        if executor_status.get("envelope") == "unknown" or not isinstance(executor_epoch, str):
            return {}
        self._services.observed_executor_epoch = executor_epoch
        self.registration_ledger.prune(registry_revision=registry_revision, executor_epoch=executor_epoch)
        for identity in tuple(self.registration_deadlines):
            if identity.executor_epoch != executor_epoch or identity.registry_revision != registry_revision:
                self.registration_deadlines.pop(identity, None)

        current: dict[ValidationIdentity, ProjectBinding] = {}
        for binding in bindings:
            identity = self._services.binding_identity(binding, registry_revision, executor_epoch)
            if identity is not None and binding.enabled is True and identity not in current:
                current[identity] = binding

        unresolved_owners = {
            (request.runtime_id, request.project_id, request.registration_generation) for request in unresolved
        }
        self._services.started_requests.intersection_update(request.request_id for request in unresolved)
        completions: dict[str, Mapping[str, Any]] = {}
        processed_projects: set[str] = set()

        for request in unresolved:
            if request.operation_kind != "registration_renew":
                continue
            identity = self._services.request_identity(request)
            binding = current.get(identity)
            if binding is None:
                if (
                    decide_request_progress(RequestProgressFacts(has_unresolved_request=True, binding_is_current=False))
                    == RequestProgress.RESOLVE_STALE
                ):
                    try:
                        resolved = self._services.executor.resolve_stale_registration_renew(request.request_id, request)
                    except (OSError, RuntimeError, ValueError):
                        resolved = False
                    if resolved:
                        unresolved_owners.discard(identity.request_owner)
                        self._services.started_requests.discard(request.request_id)
                continue

            processed_projects.add(binding.project_id)
            service_key = self.registration_renew_service_key(identity)
            try:
                self._services.executor._load_process(request.request_id)
            except FileNotFoundError:
                self._services.started_requests.discard(request.request_id)
                process_running = False
                result = self._services.executor.load_result(request.request_id)
            else:
                process_running = True
                result = None
            if result is not None and result.request != request:
                raise ProjectIOProtocolError("registration renewal result changed request identity.")
            retry_is_due = (
                False if process_running or result is not None else self._services.service_retry_is_due(service_key)
            )
            can_start_worker = executor_status.get("overdue_worker_count", 0) < executor_status.get(
                "supported_hang_limit", 0
            )
            decision = decide_request_progress(
                RequestProgressFacts(
                    has_unresolved_request=True,
                    binding_is_current=True,
                    request_matches=True,
                    process_running=process_running,
                    has_result=result is not None,
                    result_status=result.status if result is not None else None,
                    can_start=can_start_worker,
                    retry_is_due=retry_is_due,
                    ambiguous_resets_for_retry=True,
                )
            )
            if decision == RequestProgress.DEFER:
                if process_running:
                    self._services.started_requests.add(request.request_id)
                    blocker = (
                        "worker_blocked"
                        if binding.project_id in executor_status.get("blocking_project_ids", ())
                        else None
                    )
                    self.registration_renewal_health.record(identity, blocking_reason=blocker)
                elif result is None and retry_is_due and not can_start_worker:
                    self.registration_renewal_health.record(identity, blocking_reason="executor_overdue")
                continue
            if decision == RequestProgress.START_EXISTING:
                self._start_registration_renew_request(request, service_key)
                continue
            if decision == RequestProgress.RETRY_EXACT:
                try:
                    reset_for_retry = self._services.executor.reset_ambiguous_registration_renew_for_retry(
                        request.request_id,
                        request,
                    )
                except (OSError, RuntimeError, ValueError):
                    reset_for_retry = False
                if reset_for_retry:
                    self._record_registration_renewal_failure(
                        service_key, outcome=result.status, blocking_reason="request_outcome_unknown"
                    )
                else:
                    self.registration_renewal_health.record(
                        identity, outcome=result.status, blocking_reason="request_outcome_unknown"
                    )
                continue

            consumed = self._services.executor.consume(request.request_id, request)
            if consumed is None:
                continue
            unresolved_owners.discard(identity.request_owner)
            self._services.started_requests.discard(request.request_id)
            if consumed.status == "completed":
                evidence = dict(consumed.evidence)
                completions[binding.project_id] = evidence
                if evidence.get("outcome") == "eligible":
                    if self._services.observe_upgrade_idle_hook is not None:
                        self._services.observe_upgrade_idle_hook(identity, evidence.get("upgrade_idle"))
                    expires_at = datetime.fromisoformat(evidence["eligibility_expires_at"].replace("Z", "+00:00"))
                    remaining = max(0.0, (expires_at - datetime.now(timezone.utc)).total_seconds())
                    self._services.clear_service_failure(service_key)
                    self.registration_ledger.schedule_delay(identity, evidence["renew_after_seconds"])
                    self.registration_deadlines[identity] = self._services.monotonic() + max(
                        0.0, remaining - min(2.0, remaining * 3 / 4)
                    )
                    outcome = "renewed" if evidence["renewed"] else "eligible"
                    self.registration_renewal_health.record(identity, outcome=outcome)
                else:
                    if self._services.observe_upgrade_idle_hook is not None:
                        self._services.observe_upgrade_idle_hook(identity, False)
                    self._services.validated.discard(identity)
                    self._record_registration_renewal_failure(
                        service_key, outcome="stale", blocking_reason="request_result_stale"
                    )
            else:
                if self._services.observe_upgrade_idle_hook is not None:
                    self._services.observe_upgrade_idle_hook(identity, False)
                if consumed.status == "fenced":
                    self._services.validated.discard(identity)
                self._record_registration_renewal_failure(
                    service_key,
                    outcome=consumed.status,
                    blocking_reason=consumed.reason_code,
                    cause=consumed.evidence.get("exception_type"),
                )

        can_start = self._services.can_start(executor_status)
        for identity, binding in current.items():
            if binding.project_id in processed_projects:
                continue
            service_key = self.registration_renew_service_key(identity)
            retry_is_due = self._services.service_retry_is_due(service_key)
            ledger_is_due = self.registration_ledger.is_due(identity) if (retry_is_due and can_start) else False
            offer_decision = decide_request_progress(
                RequestProgressFacts(
                    has_unresolved_request=False,
                    can_start=can_start,
                    retry_is_due=retry_is_due,
                    ledger_is_due=ledger_is_due,
                )
            )
            if offer_decision == RequestProgress.DEFER:
                if not retry_is_due:
                    completions[binding.project_id] = {"outcome": "backoff"}
                elif not can_start:
                    self.registration_renewal_health.record(identity, blocking_reason="executor_overdue")
                else:
                    completions[binding.project_id] = {"outcome": "not_due"}
                    self.registration_renewal_health.record(identity)
                continue
            self.registration_renewal_health.record(
                identity,
                blocking_reason="owner_occupied"
                if identity.request_owner in unresolved_owners
                else "awaiting_admission",
            )
            self._services.offer_new_request(
                identity,
                "registration_renew",
                partial(
                    self._prepare_registration_renew_request,
                    binding,
                    registry_revision,
                    renewal_horizon_seconds,
                    service_key,
                    immediate_completions=completions if should_acknowledge_prepare_failure else None,
                ),
                deadline=self.registration_deadlines.get(identity, self._services.monotonic()),
            )
        return completions

    def _prepare_registration_renew_request(
        self,
        binding: ProjectBinding,
        registry_revision: int,
        renewal_horizon_seconds: int | float,
        service_key: ServiceKey,
        *,
        immediate_completions: dict[str, Mapping[str, Any]] | None,
    ) -> None:
        try:
            request = self._services.executor.prepare_registration_renew(
                binding,
                registry_revision,
                renewal_horizon_seconds=renewal_horizon_seconds,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            self._record_registration_renewal_failure(
                service_key,
                outcome="request_prepare_failed",
                blocking_reason="request_prepare_failed",
                cause=type(exc).__name__,
            )
            if immediate_completions is not None:
                immediate_completions[binding.project_id] = {"outcome": "backoff"}
            return
        self._start_registration_renew_request(request, service_key)

    def _start_registration_renew_request(
        self,
        request: ProjectIORequest,
        service_key: ServiceKey,
    ) -> None:
        if request.executor_epoch != self._services.observed_executor_epoch:
            self._record_registration_renewal_failure(service_key, blocking_reason="request_epoch_changed")
            return
        try:
            process = self._services.executor.start(request.request_id)
        except (OSError, RuntimeError, ValueError) as exc:
            self._record_registration_renewal_failure(
                service_key, blocking_reason="request_start_failed", cause=type(exc).__name__
            )
            return
        if process is None:
            self._record_registration_renewal_failure(service_key, blocking_reason="request_start_failed")
            return
        self._services.started_requests.add(request.request_id)
        self._services.clear_service_failure(service_key)
        self.registration_renewal_health.record(service_key[0])

    def _record_registration_renewal_failure(
        self,
        service_key: ServiceKey,
        *,
        blocking_reason: str,
        outcome: str | None = None,
        cause: object = None,
    ) -> None:
        self._services.record_service_failure(service_key)
        self.registration_renewal_health.record(
            service_key[0],
            outcome=outcome,
            blocking_reason=blocking_reason,
            cause=cause,
            retry_at=self._services.service_ledger.backoffs[service_key].retry_at,
        )
