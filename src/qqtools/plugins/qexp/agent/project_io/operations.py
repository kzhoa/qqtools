"""Declarative OperationSpec registry for all isolated Project I/O operations."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from .fence import MutationFence
from .handlers import activation_ops, authority_ops, machine_ops, maintenance_ops, scheduler_ops, upgrade_ops
from .protocol import PROJECT_IO_OPERATIONS, ProjectIORequest


def _dispatch(module: Any, name: str) -> Callable[..., Any]:
    def _call(*args: Any, **kwargs: Any) -> Any:
        return getattr(module, name)(*args, **kwargs)

    return _call


EpochFencePolicy = Literal["default", "reconcile_completed_claim"]


@dataclass(frozen=True, slots=True)
class OperationSpec:
    """Declarative execution, fencing, and recovery policy for one operation kind."""

    operation_kind: str
    handler: Callable[..., dict[str, Any]] | None
    mutating: bool
    validate_binding: bool = True
    validate_registration: bool = True
    needs_binding_evidence: bool = False
    retryable_error_reason: str = "project_io_binding_validation_failed"
    outcome_unknown_reason: str = "project_io_outcome_unknown"
    error_status: Literal["retryable_error", "outcome_unknown"] | None = None
    epoch_fence_policy: EpochFencePolicy = "default"
    reconcile_flag: str | None = None
    replay_reconciler: Callable[..., Any] | None = None
    supersedes_outcome_unknown: bool = False
    is_idle_decision_guard: bool = False
    idle_guard_runner: Callable[..., int] | None = None

    def invoke(
        self,
        request: ProjectIORequest,
        runtime_root: Path,
        paths: dict[str, Path],
        fence: MutationFence,
        *,
        binding_evidence: dict[str, Any],
        replay_active: bool,
        active_executor_epoch: str,
    ) -> dict[str, Any]:
        if replay_active and self.replay_reconciler is not None:
            return self.replay_reconciler(
                request,
                runtime_root,
                paths,
                fence,
                replay_only=True,
                active_executor_epoch=active_executor_epoch,
            )
        if self.handler is None:
            raise RuntimeError(f"Operation {self.operation_kind!r} has no direct handler.")
        if self.needs_binding_evidence:
            return self.handler(request, runtime_root, paths, fence, binding_evidence)
        return self.handler(request, runtime_root, paths, fence)


def _spec_map() -> dict[str, OperationSpec]:
    specs = (
        OperationSpec(
            "validate_binding",
            _dispatch(machine_ops, "_validate_binding_op"),
            mutating=False,
            needs_binding_evidence=True,
            retryable_error_reason="project_io_binding_validation_failed",
        ),
        OperationSpec(
            "upgrade_service",
            _dispatch(upgrade_ops, "_upgrade_service"),
            mutating=True,
            retryable_error_reason="project_io_upgrade_service_failed",
        ),
        OperationSpec(
            "submission_control_service",
            _dispatch(upgrade_ops, "_submission_control_service"),
            mutating=True,
            retryable_error_reason="project_io_submission_control_service_failed",
        ),
        OperationSpec(
            "observation_service",
            _dispatch(upgrade_ops, "_observation_service"),
            mutating=True,
            retryable_error_reason="project_io_observation_service_failed",
        ),
        OperationSpec(
            "group_service_probe",
            _dispatch(upgrade_ops, "_group_service_request"),
            mutating=False,
            retryable_error_reason="project_io_binding_validation_failed",
        ),
        OperationSpec(
            "group_service_advance",
            _dispatch(upgrade_ops, "_group_service_request"),
            mutating=True,
            retryable_error_reason="project_io_binding_validation_failed",
        ),
        OperationSpec(
            "progress_projection",
            _dispatch(upgrade_ops, "_progress_projection"),
            mutating=True,
            retryable_error_reason="project_io_progress_projection_failed",
        ),
        OperationSpec(
            "legacy_capture_read",
            _dispatch(upgrade_ops, "_legacy_capture_read"),
            mutating=False,
            retryable_error_reason="project_io_legacy_capture_read_failed",
        ),
        OperationSpec(
            "legacy_capture_scan",
            _dispatch(upgrade_ops, "_legacy_capture_read"),
            mutating=False,
            retryable_error_reason="project_io_legacy_capture_scan_failed",
        ),
        OperationSpec(
            "recovery_source_hold",
            _dispatch(upgrade_ops, "_recovery_request"),
            mutating=True,
            retryable_error_reason="project_io_recovery_source_hold_failed",
        ),
        OperationSpec(
            "recovery_admission",
            _dispatch(upgrade_ops, "_recovery_request"),
            mutating=True,
            validate_registration=False,
            retryable_error_reason="project_io_recovery_admission_failed",
        ),
        OperationSpec(
            "recovery_source_release",
            _dispatch(upgrade_ops, "_recovery_request"),
            mutating=True,
            retryable_error_reason="project_io_recovery_source_release_failed",
        ),
        OperationSpec(
            "recovery_group_authority",
            _dispatch(upgrade_ops, "_recovery_request"),
            mutating=True,
            retryable_error_reason="project_io_recovery_group_authority_failed",
        ),
        OperationSpec(
            "recovery_capture_transition",
            _dispatch(upgrade_ops, "_recovery_request"),
            mutating=True,
            retryable_error_reason="project_io_recovery_capture_transition_failed",
        ),
        OperationSpec(
            "scheduler_observe",
            _dispatch(scheduler_ops, "_scheduler_observe_op"),
            mutating=False,
            retryable_error_reason="project_io_scheduler_observation_failed",
        ),
        OperationSpec(
            "scheduler_primary_probe",
            _dispatch(scheduler_ops, "_scheduler_primary_probe_op"),
            mutating=False,
            retryable_error_reason="project_io_scheduler_observation_failed",
        ),
        OperationSpec(
            "scheduler_verify_primary_emptiness",
            _dispatch(scheduler_ops, "_scheduler_verify_primary_emptiness_op"),
            mutating=False,
            retryable_error_reason="project_io_scheduler_observation_failed",
        ),
        OperationSpec(
            "scheduler_quiescence_probe",
            _dispatch(scheduler_ops, "_scheduler_quiescence_probe_op"),
            mutating=False,
            retryable_error_reason="project_io_scheduler_observation_failed",
        ),
        OperationSpec(
            "idle_job_probe",
            _dispatch(scheduler_ops, "_scheduler_quiescence_probe_op"),
            mutating=False,
            retryable_error_reason="project_io_idle_job_probe_failed",
        ),
        OperationSpec(
            "idle_decision_guard",
            None,
            mutating=False,
            validate_binding=False,
            retryable_error_reason="project_io_idle_decision_guard_unavailable",
            is_idle_decision_guard=True,
            idle_guard_runner=_dispatch(scheduler_ops, "run_idle_decision_guard"),
        ),
        OperationSpec(
            "scheduler_claim",
            _dispatch(scheduler_ops, "_scheduler_claim_op"),
            mutating=True,
            error_status="outcome_unknown",
            epoch_fence_policy="reconcile_completed_claim",
            reconcile_flag="reconcile_fenced_claim",
            replay_reconciler=_dispatch(scheduler_ops, "reconcile_fenced_claim"),
        ),
        OperationSpec(
            "scheduler_cursor_commit",
            _dispatch(scheduler_ops, "_scheduler_cursor_commit"),
            mutating=True,
            retryable_error_reason="project_io_scheduler_cursor_commit_failed",
            outcome_unknown_reason="project_io_scheduler_cursor_commit_failed",
        ),
        OperationSpec(
            "scheduler_launch_authorize",
            _dispatch(scheduler_ops, "_scheduler_launch_authorize"),
            mutating=True,
            retryable_error_reason="project_io_scheduler_launch_authorize_failed",
        ),
        OperationSpec(
            "scheduler_reservation_reconcile",
            _dispatch(scheduler_ops, "_scheduler_reservation_reconcile"),
            mutating=True,
            retryable_error_reason="project_io_scheduler_reservation_reconcile_failed",
        ),
        OperationSpec(
            "scheduler_due_offer",
            _dispatch(scheduler_ops, "_run_scheduler_work"),
            mutating=True,
            retryable_error_reason="project_io_scheduler_due_offer_failed",
        ),
        OperationSpec(
            "scheduler_ready_index_build",
            _dispatch(scheduler_ops, "_run_scheduler_work"),
            mutating=True,
            retryable_error_reason="project_io_scheduler_ready_index_build_failed",
        ),
        OperationSpec(
            "maintenance_descriptor_advance",
            _dispatch(maintenance_ops, "_maintenance_descriptor_advance"),
            mutating=True,
            retryable_error_reason="project_io_maintenance_descriptor_advance_failed",
        ),
        OperationSpec(
            "maintenance_flush_event",
            _dispatch(maintenance_ops, "_maintenance_flush_event"),
            mutating=True,
            retryable_error_reason="project_io_maintenance_flush_event_failed",
        ),
        OperationSpec(
            "machine_snapshot_publish",
            _dispatch(machine_ops, "_machine_snapshot_publish"),
            mutating=True,
            retryable_error_reason="project_io_machine_snapshot_publish_failed",
        ),
        OperationSpec(
            "registration_renew",
            _dispatch(machine_ops, "run_registration_renew"),
            mutating=True,
            validate_registration=False,
            needs_binding_evidence=True,
            retryable_error_reason="project_io_registration_renew_failed",
        ),
        OperationSpec(
            "activation_observe",
            _dispatch(activation_ops, "_activation_checkpoint_observe"),
            mutating=False,
            retryable_error_reason="project_io_activation_observe_failed",
        ),
        OperationSpec(
            "activation_consumer_register",
            _dispatch(activation_ops, "_activation_consumer_mutation"),
            mutating=True,
            validate_registration=False,
            retryable_error_reason="project_io_activation_consumer_register_failed",
        ),
        OperationSpec(
            "activation_consumer_ack",
            _dispatch(activation_ops, "_activation_consumer_mutation"),
            mutating=True,
            validate_registration=False,
            retryable_error_reason="project_io_activation_consumer_ack_failed",
        ),
        OperationSpec(
            "activation_consumer_retire",
            _dispatch(activation_ops, "_activation_consumer_retirement"),
            mutating=True,
            validate_registration=False,
            retryable_error_reason="project_io_activation_consumer_retire_failed",
        ),
        OperationSpec(
            "scheduling_readiness_publish",
            _dispatch(activation_ops, "_scheduling_readiness_publish"),
            mutating=True,
            validate_binding=False,
            retryable_error_reason="project_io_scheduling_readiness_publish_failed",
        ),
        OperationSpec(
            "authority_service",
            _dispatch(authority_ops, "_authority_service_observe"),
            mutating=False,
            retryable_error_reason="project_io_authority_service_failed",
        ),
        OperationSpec(
            "authority_renewal",
            _dispatch(authority_ops, "_authority_renewal"),
            mutating=False,
            retryable_error_reason="project_io_authority_renewal_failed",
        ),
        OperationSpec(
            "authority_orphan_recovery",
            _dispatch(authority_ops, "_authority_orphan_recovery"),
            mutating=True,
            retryable_error_reason="project_io_authority_orphan_recovery_failed",
            reconcile_flag="reconcile_authority_orphan_recovery",
            replay_reconciler=_dispatch(authority_ops, "_authority_orphan_recovery"),
            supersedes_outcome_unknown=True,
        ),
        OperationSpec(
            "authority_termination_commit",
            _dispatch(authority_ops, "_authority_termination_commit"),
            mutating=True,
            retryable_error_reason="project_io_authority_termination_commit_failed",
            reconcile_flag="reconcile_authority_termination_commit",
            replay_reconciler=_dispatch(authority_ops, "_authority_termination_commit"),
            supersedes_outcome_unknown=True,
        ),
        OperationSpec(
            "authority_terminal_observe",
            _dispatch(authority_ops, "_authority_terminal_observe"),
            mutating=False,
            retryable_error_reason="project_io_authority_terminal_observe_failed",
        ),
        OperationSpec(
            "authority_terminal_publish",
            _dispatch(authority_ops, "_authority_terminal_publish"),
            mutating=True,
            retryable_error_reason="project_io_authority_terminal_publish_failed",
            reconcile_flag="reconcile_authority_terminal_publish",
            replay_reconciler=_dispatch(authority_ops, "_authority_terminal_publish"),
            supersedes_outcome_unknown=True,
        ),
        OperationSpec(
            "authority_running_publish",
            _dispatch(authority_ops, "_authority_running_publish"),
            mutating=True,
            retryable_error_reason="project_io_authority_running_publish_failed",
        ),
    )
    mapping = {spec.operation_kind: spec for spec in specs}
    if len(mapping) != len(specs) or frozenset(mapping) != PROJECT_IO_OPERATIONS:
        raise RuntimeError("OPERATION_SPECS must exactly partition PROJECT_IO_OPERATIONS.")
    return mapping


OPERATION_SPECS: dict[str, OperationSpec] = _spec_map()
