"""Shared driver context, constants, and request helpers for ProjectIOController."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from ....config_types import RootConfig
from ...bindings import ProjectBinding
from ...context import MachineRuntime
from ..admission import ServiceIntent
from ..executor import ACTIVATION_RESET_OPERATIONS, ProjectIOExecutor, ProjectIOProtocolError
from ..ledger import OperationLedger
from ..protocol import PROJECT_IO_OPERATIONS, ProjectIORequest, ProjectIOResult, ValidationIdentity
from ..turn_tracker import WriteThroughTurnTracker
from .request_decisions import ACTIVATION_OPERATIONS, LOSS_BACKOFF_OPERATIONS, SERVICE_OPERATIONS, RequestWait

ServiceKey = tuple[ValidationIdentity, str, str, str]

INITIAL_BACKOFF_SECONDS = 5.0
MAX_BACKOFF_SECONDS = 300.0
RECOVERY_WAIT_RETRY_SECONDS = 1.0
TERMINAL_CLEANUP_PROBE_SECONDS = 30.0
TERMINAL_CLEANUP_MAX_PROBE_SECONDS = 300.0
PRELAUNCH_RESERVATION_RECHECK_SECONDS = 15.0
MAX_RETAINED_SCHEDULER_INTENTS = 64
MAX_RETAINED_RESERVATION_RECONCILIATIONS = 256

AUTHORITY_OPERATION_KINDS = frozenset(
    {
        "authority_service",
        "authority_renewal",
        "authority_orphan_recovery",
        "authority_terminal_observe",
        "authority_termination_commit",
        "authority_terminal_publish",
        "authority_running_publish",
    }
)
AUTHORITY_MUTATION_OPERATION_KINDS = frozenset(
    {
        "authority_orphan_recovery",
        "authority_termination_commit",
        "authority_terminal_publish",
        "authority_running_publish",
    }
)
VALIDATION_OPERATION_KINDS = frozenset({"validate_binding"})
PREVALIDATION_RECONCILIATION_OPERATION_KINDS = frozenset(
    {
        "scheduler_launch_authorize",
        "scheduler_reservation_reconcile",
        "machine_snapshot_publish",
        "authority_terminal_observe",
        "authority_renewal",
        "authority_orphan_recovery",
        "authority_termination_commit",
        "authority_terminal_publish",
        "authority_running_publish",
    }
)
VALIDATION_INDEPENDENT_RECONCILIATION_OPERATION_KINDS = frozenset(
    {
        "upgrade_service",
        "submission_control_service",
        "observation_service",
        "group_service_probe",
        "group_service_advance",
        "progress_projection",
        "legacy_capture_read",
        "legacy_capture_scan",
        "recovery_source_hold",
        "recovery_admission",
        "recovery_source_release",
        "recovery_group_authority",
        "recovery_capture_transition",
        "scheduler_observe",
        "scheduler_primary_probe",
        "scheduler_verify_primary_emptiness",
        "scheduler_quiescence_probe",
        "idle_job_probe",
        "idle_decision_guard",
        "scheduler_claim",
        "scheduler_due_offer",  # QQTOOLS-COMPAT-0037: L1 v1.4.6-controller worker no-op
        "scheduler_ready_index_build",
        "maintenance_descriptor_advance",
        "maintenance_flush_event",
        "registration_renew",
        "activation_observe",
        "activation_consumer_register",
        "activation_consumer_ack",
        "activation_consumer_retire",
        "scheduling_readiness_publish",
        "authority_service",
    }
)
PREVALIDATION_RESOLVER_NAMES = {
    "scheduler_launch_authorize": "resolve_stale_scheduler_launch_authorize",
    "scheduler_reservation_reconcile": "resolve_stale_scheduler_reservation_reconcile",
    "machine_snapshot_publish": "resolve_stale_machine_snapshot",
    "authority_terminal_observe": "resolve_stale_authority_terminal_observe",
    "authority_renewal": "resolve_stale_authority_renewal",
    "authority_orphan_recovery": "resolve_stale_authority_orphan_recovery",
    "authority_termination_commit": "resolve_stale_authority_termination_commit",
    "authority_terminal_publish": "resolve_stale_authority_terminal_publish",
    "authority_running_publish": "resolve_stale_authority_running_publish",
}


def validate_prevalidation_operation_partition(
    validation: Iterable[str],
    prevalidation: Iterable[str],
    validation_independent: Iterable[str],
) -> None:
    """Require an exhaustive, disjoint classification of Project I/O operations."""
    partitions = tuple(frozenset(partition) for partition in (validation, prevalidation, validation_independent))
    overlaps = [partitions[index] & partitions[other] for index in range(3) for other in range(index + 1, 3)]
    overlap = frozenset().union(*overlaps)
    if overlap:
        raise RuntimeError(f"Project I/O operation partition contains overlap: {sorted(overlap)!r}.")
    union = frozenset().union(*partitions)
    if union != PROJECT_IO_OPERATIONS:
        missing = PROJECT_IO_OPERATIONS - union
        extra = union - PROJECT_IO_OPERATIONS
        raise RuntimeError(
            f"Project I/O operation partition is incomplete: missing={sorted(missing)!r}, extra={sorted(extra)!r}."
        )


validate_prevalidation_operation_partition(
    VALIDATION_OPERATION_KINDS,
    PREVALIDATION_RECONCILIATION_OPERATION_KINDS,
    VALIDATION_INDEPENDENT_RECONCILIATION_OPERATION_KINDS,
)
if frozenset(PREVALIDATION_RESOLVER_NAMES) != PREVALIDATION_RECONCILIATION_OPERATION_KINDS:
    raise RuntimeError("Project I/O prevalidation resolver mapping does not cover its operation classification.")

SERVICE_CLASS_BY_OPERATION_KIND = {
    "upgrade_service": "background",
    "submission_control_service": "background",
    "observation_service": "background",
    "group_service_probe": "background",
    "group_service_advance": "background",
    "progress_projection": "background",
    "legacy_capture_read": "background",
    "legacy_capture_scan": "background",
    "recovery_source_hold": "background",
    "recovery_admission": "background",
    "recovery_source_release": "background",
    "recovery_group_authority": "background",
    "recovery_capture_transition": "background",
    "validate_binding": "authority",
    "registration_renew": "authority",
    "authority_service": "authority",
    "authority_renewal": "authority",
    "authority_orphan_recovery": "authority",
    "authority_terminal_observe": "authority",
    "authority_termination_commit": "authority",
    "authority_terminal_publish": "authority",
    "authority_running_publish": "authority",
    "scheduler_observe": "primary",
    "scheduler_primary_probe": "primary",
    "scheduler_verify_primary_emptiness": "primary",
    "scheduler_claim": "primary",
    "scheduler_launch_authorize": "primary",
    "scheduler_reservation_reconcile": "primary",
    "scheduler_due_offer": "background",  # QQTOOLS-COMPAT-0037
    "scheduler_quiescence_probe": "primary",
    "scheduler_ready_index_build": "background",
    "maintenance_descriptor_advance": "background",
    "maintenance_flush_event": "background",
    "machine_snapshot_publish": "background",
    "activation_observe": "background",
    "activation_consumer_register": "background",
    "activation_consumer_ack": "background",
    "activation_consumer_retire": "background",
    "scheduling_readiness_publish": "background",
}


@dataclass(slots=True)
class DriverServices:
    """Shared coordinator services injected into each domain driver."""

    runtime: MachineRuntime
    executor: ProjectIOExecutor
    turn_tracker: WriteThroughTurnTracker
    service_ledger: OperationLedger[ServiceKey, Any]
    monotonic: Callable[[], float]
    utc_clock: Callable[[], str]
    validated: set[ValidationIdentity] = field(default_factory=set)
    max_retained_intents: int = MAX_RETAINED_SCHEDULER_INTENTS
    offer_hook: Callable[..., None] | None = None
    observe_upgrade_idle_hook: Callable[[ValidationIdentity, bool | None], None] | None = None
    mark_ready_index_needed_hook: Callable[[ValidationIdentity], None] | None = None
    scheduler_is_quiescent_hook: Callable[[ProjectBinding, int], bool] | None = None

    @property
    def observed_executor_epoch(self) -> str | None:
        return self.turn_tracker.observed_executor_epoch

    @observed_executor_epoch.setter
    def observed_executor_epoch(self, value: str | None) -> None:
        self.turn_tracker.observed_executor_epoch = value

    @property
    def started_requests(self) -> set[str]:
        return self.turn_tracker.started_requests

    def poll_admission(self, *, force_poll: bool = False) -> tuple[dict[str, Any], tuple[ProjectIORequest, ...]]:
        return self.turn_tracker.poll(force_poll=force_poll)

    @staticmethod
    def can_start(executor_status: dict[str, Any]) -> bool:
        return executor_status.get("envelope") != "unknown" and executor_status.get(
            "overdue_worker_count", 0
        ) <= executor_status.get("supported_hang_limit", 0)

    def offer_new_request(
        self,
        identity: ValidationIdentity,
        kind: str,
        action: Callable[[], None],
        *parts: str,
        deadline: float | None = None,
        is_settled_recheck: bool = False,
    ) -> None:
        if self.offer_hook is not None:
            kwargs: dict[str, Any] = {}
            if deadline is not None:
                kwargs["deadline"] = deadline
            if is_settled_recheck:
                kwargs["is_settled_recheck"] = is_settled_recheck
            self.offer_hook(identity, kind, action, *parts, **kwargs)
            return
        self.enqueue_admission_intent(
            identity,
            kind,
            action,
            *parts,
            deadline=deadline,
            is_settled_recheck=is_settled_recheck,
        )

    def enqueue_admission_intent(
        self,
        identity: ValidationIdentity,
        kind: str,
        action: Callable[[], None],
        *parts: str,
        deadline: float | None = None,
        is_settled_recheck: bool = False,
    ) -> None:
        service_class = SERVICE_CLASS_BY_OPERATION_KIND.get(kind)
        if service_class is None:
            raise ValueError(f"operation kind {kind!r} has no Project I/O admission class.")
        self.turn_tracker.admission.offer(
            ServiceIntent(
                owner=identity.request_owner,
                service_class="background" if is_settled_recheck else service_class,
                operation_kind=kind,
                deadline=deadline,
                work_family=(
                    f"{parts[0]}_{parts[1]}"
                    if kind in {"scheduler_observe", "scheduler_primary_probe", "scheduler_claim"}
                    else "default"
                ),
                work_key=(
                    identity.executor_epoch,
                    identity.shared_root,
                    identity.machine_name,
                    identity.runtime_root,
                    str(identity.registry_revision),
                    *parts,
                ),
            ),
            action,
        )

    def binding_identity(
        self,
        binding: ProjectBinding,
        registry_revision: int,
        executor_epoch: str | None,
    ) -> ValidationIdentity | None:
        if not binding.registration_generation or not executor_epoch:
            return None
        if binding.runtime_instance_id != self.executor.runtime_id or binding.runtime_root != str(self.runtime.root):
            return None
        return ValidationIdentity(
            self.executor.runtime_id,
            executor_epoch,
            binding.project_id,
            str(binding.shared_root),
            binding.machine_name,
            binding.registration_generation,
            str(self.runtime.root),
            registry_revision,
        )

    def request_identity(self, request: ProjectIORequest) -> ValidationIdentity:
        if request.operation_kind == "idle_decision_guard":
            machine_name = request.project_id
        elif request.operation_kind == "scheduler_verify_primary_emptiness":
            machine_name = request.parameters["targets"][0]["machine_name"]
        else:
            machine_name = request.parameters["machine_name"]
        return ValidationIdentity(
            request.runtime_id,
            request.executor_epoch,
            request.project_id,
            request.canonical_shared_root,
            machine_name,
            request.registration_generation,
            str(self.runtime.root),
            request.registry_revision,
        )

    def root_config(self, binding: ProjectBinding) -> RootConfig:
        return RootConfig.from_canonical_paths(
            binding.shared_root,
            binding.shared_root.parent,
            binding.machine_name,
            self.runtime.project_paths(binding.project_id)["root"],
        )

    def service_retry_is_due(self, key: ServiceKey) -> bool:
        return self.service_ledger.retry_is_due(key)

    def record_service_failure(self, key: ServiceKey) -> None:
        self.service_ledger.record_failure(key)

    def clear_service_failure(self, key: ServiceKey) -> None:
        self.service_ledger.clear_failure(key)

    def observe_request(self, request: ProjectIORequest, *, mismatch_message: str) -> RequestWait | ProjectIOResult:
        """Check process presence before looking for a result with the exact request identity."""
        request_id = request.request_id
        try:
            self.executor._load_process(request_id)
        except FileNotFoundError:
            pass
        else:
            self.started_requests.add(request_id)
            return RequestWait.PROCESS_PRESENT

        had_start_hint = request_id in self.started_requests
        self.started_requests.discard(request_id)
        result = self.executor.load_result(request_id)
        if result is None:
            return RequestWait.START_DISAPPEARED if had_start_hint else RequestWait.NO_START_HINT
        if result.request != request:
            raise ProjectIOProtocolError(mismatch_message)
        return result

    def result_for_consumption(
        self, request: ProjectIORequest, key: ServiceKey, *, mismatch_message: str
    ) -> ProjectIOResult | None:
        """Advance a current service request up to its domain-specific consume gate."""
        kind = key[1]
        if kind not in SERVICE_OPERATIONS or kind != request.operation_kind or key[0] != self.request_identity(request):
            raise ValueError("service key must select the exact current request.")

        result = self.observe_request(request, mismatch_message=mismatch_message)
        if result is RequestWait.PROCESS_PRESENT:
            return None
        if isinstance(result, RequestWait):
            if kind in LOSS_BACKOFF_OPERATIONS and (
                result is RequestWait.START_DISAPPEARED or key not in self.service_ledger.backoffs
            ):
                self.record_service_failure(key)
        elif result.status != "outcome_unknown":
            return result
        elif kind in {"scheduling_readiness_publish", "authority_renewal"}:
            if self.executor.resolve_stale_request(request.request_id, request):
                self.record_service_failure(key)
            return None
        elif kind in ACTIVATION_OPERATIONS and kind not in ACTIVATION_RESET_OPERATIONS:
            # Only the executor may decide whether this ambiguous observation is consumable.
            return result
        else:
            if kind in {"maintenance_flush_event", "maintenance_descriptor_advance"}:
                reset = self.executor.reset_ambiguous_service_for_retry(request.request_id, request, expected_kind=kind)
            else:
                try:
                    if kind == "scheduler_ready_index_build":
                        reset = self.executor.reset_ambiguous_scheduler_work(request)
                    else:
                        reset = self.executor.reset_ambiguous_service_for_retry(
                            request.request_id, request, expected_kind=kind
                        )
                except (OSError, RuntimeError, ValueError):
                    return None
            if not reset:
                return None
            self.record_service_failure(key)
            if kind in ACTIVATION_OPERATIONS:
                return None

        if self.service_retry_is_due(key):
            self.start_request(request, key, require_current_epoch=kind != "maintenance_flush_event")
        return None

    def resume_if_due(self, request: ProjectIORequest, key: ServiceKey) -> None:
        """Retry a consume-first request only if no pending start suppresses it."""
        if request.request_id not in self.started_requests and self.service_retry_is_due(key):
            self.start_request(request, key)

    def start_request(
        self,
        request: ProjectIORequest,
        service_key: ServiceKey,
        *,
        require_current_epoch: bool = False,
    ) -> bool:
        if require_current_epoch and request.executor_epoch != self.observed_executor_epoch:
            self.record_service_failure(service_key)
            return False
        try:
            process = self.executor.start(request.request_id)
        except (OSError, RuntimeError, ValueError):
            self.record_service_failure(service_key)
            return False
        if process is None:
            self.record_service_failure(service_key)
            return False
        self.started_requests.add(request.request_id)
        self.clear_service_failure(service_key)
        return True
