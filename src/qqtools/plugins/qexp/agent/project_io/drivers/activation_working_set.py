"""Activation, binding validation, authority, submission, observation, and recovery driver."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial
from typing import Any

from ....config_types import RootConfig
from ....runtime.records import validate_identifier
from ....runtime.submission_control_continuation import submission_control_continuation
from ...bindings import ProjectBinding
from ...group_service_coordinator import GroupServiceCoordinator, GroupServiceOffer
from ...progress_coordinator import ProgressObservationCoordinator
from ...working_set import BindingTurn
from ..executor import ProjectIOProtocolError
from ..ledger import OperationLedger
from ..protocol import ProjectIORequest, ValidationIdentity, copy_json_data
from .common import (
    AUTHORITY_MUTATION_OPERATION_KINDS,
    AUTHORITY_OPERATION_KINDS,
    PREVALIDATION_RECONCILIATION_OPERATION_KINDS,
    PREVALIDATION_RESOLVER_NAMES,
    RECOVERY_WAIT_RETRY_SECONDS,
    DriverServices,
    ServiceKey,
)
from .request_decisions import RequestProgress, RequestProgressFacts, decide_request_progress

_ACTIVATION_STALE_RESOLVERS = {
    "activation_observe": "resolve_stale_activation_observe",
    "submission_control_service": "resolve_stale_submission_control_service",
    "observation_service": "resolve_stale_observation_service",
    "progress_projection": "resolve_stale_progress_projection",
    "legacy_capture_read": "resolve_stale_legacy_capture_read",
    "legacy_capture_scan": "resolve_stale_legacy_capture_scan",
    "recovery_source_hold": "resolve_stale_recovery_source_hold",
    "recovery_admission": "resolve_stale_recovery_admission",
    "recovery_source_release": "resolve_stale_recovery_source_release",
    "recovery_group_authority": "resolve_stale_recovery_group_authority",
    "recovery_capture_transition": "resolve_stale_recovery_capture_transition",
    "activation_consumer_register": "resolve_stale_activation_consumer_register",
    "activation_consumer_retire": "resolve_stale_activation_consumer_retire",
    "scheduling_readiness_publish": "resolve_stale_request",
    "authority_service": "resolve_stale_authority_service",
    "authority_renewal": "resolve_stale_authority_renewal",
    "authority_orphan_recovery": "resolve_stale_authority_orphan_recovery",
    "authority_terminal_observe": "resolve_stale_authority_terminal_observe",
    "authority_termination_commit": "resolve_stale_authority_termination_commit",
    "authority_terminal_publish": "resolve_stale_authority_terminal_publish",
    "authority_running_publish": "resolve_stale_authority_running_publish",
    "activation_consumer_ack": "resolve_stale_activation_consumer_ack",
}

_ACTIVATION_AMBIGUOUS_RESETS = {
    "activation_consumer_register": "reset_ambiguous_activation_consumer_register_for_retry",
    "submission_control_service": "reset_ambiguous_submission_control_service_for_retry",
    "observation_service": "reset_ambiguous_observation_service_for_retry",
    "progress_projection": "reset_ambiguous_progress_projection_for_retry",
    "legacy_capture_read": "reset_ambiguous_legacy_capture_read_for_retry",
    "legacy_capture_scan": "reset_ambiguous_legacy_capture_scan_for_retry",
    "recovery_source_hold": "reset_ambiguous_recovery_source_hold_for_retry",
    "recovery_admission": "reset_ambiguous_recovery_admission_for_retry",
    "recovery_source_release": "reset_ambiguous_recovery_source_release_for_retry",
    "recovery_group_authority": "reset_ambiguous_recovery_group_authority_for_retry",
    "recovery_capture_transition": "reset_ambiguous_recovery_capture_transition_for_retry",
    "activation_consumer_ack": "reset_ambiguous_activation_consumer_ack_for_retry",
    "activation_consumer_retire": "reset_ambiguous_activation_consumer_retire_for_retry",
    "authority_orphan_recovery": "reset_ambiguous_authority_orphan_recovery_for_retry",
    "authority_termination_commit": "reset_ambiguous_authority_termination_commit_for_retry",
    "authority_running_publish": "reset_ambiguous_authority_running_publish_for_retry",
    "authority_terminal_publish": "reset_ambiguous_authority_terminal_publish_for_retry",
}

_ALLOWS_DISABLED_BINDING_KINDS = frozenset(
    {
        *AUTHORITY_OPERATION_KINDS,
        "activation_consumer_retire",
        "scheduling_readiness_publish",
        "progress_projection",
        "legacy_capture_read",
        "legacy_capture_scan",
        "recovery_source_hold",
        "recovery_admission",
        "recovery_source_release",
        "recovery_group_authority",
        "recovery_capture_transition",
    }
)


class ActivationWorkingSetDriver:
    """Own binding validation, activation working-set I/O, group service, submission, observation, and authority."""

    def __init__(self, services: DriverServices) -> None:
        self._services = services
        self.validation_backoff: OperationLedger[ValidationIdentity, Any] = OperationLedger(
            monotonic=services.monotonic
        )
        self.group_service = GroupServiceCoordinator(monotonic=services.monotonic)
        self.submission_ledger: OperationLedger[ValidationIdentity, Mapping[str, Any]] = OperationLedger(
            monotonic=services.monotonic
        )
        self.submission_turns: dict[ValidationIdentity, BindingTurn] = {}
        self.observation_ledger: OperationLedger[ValidationIdentity, Any] = OperationLedger(
            monotonic=services.monotonic
        )
        self.observation_turns: dict[ValidationIdentity, BindingTurn] = {}
        self.activation_offsets: dict[str, int] = {}
        self.progress = ProgressObservationCoordinator(services.runtime, clock=services.monotonic)

    @property
    def validated(self) -> set[ValidationIdentity]:
        return self._services.validated

    @property
    def backoff(self) -> dict[ValidationIdentity, Any]:
        return self.validation_backoff.backoffs

    @property
    def submission_cursors(self) -> dict[ValidationIdentity, Mapping[str, Any]]:
        return self.submission_ledger.entries

    @property
    def submission_due(self) -> dict[ValidationIdentity, float]:
        return self.submission_ledger.due_at

    @property
    def observation_due(self) -> dict[ValidationIdentity, float]:
        return self.observation_ledger.due_at

    @staticmethod
    def activation_service_key(identity: ValidationIdentity, operation_kind: str) -> ServiceKey:
        return (identity, operation_kind, "activation", "consumer")

    @staticmethod
    def authority_service_key(identity: ValidationIdentity, operation_kind: str = "authority_service") -> ServiceKey:
        return (identity, operation_kind, "authority", "attempt")

    def validated_config(self, binding: ProjectBinding, registry_revision: int) -> RootConfig | None:
        return self._services.root_config(binding) if self.is_binding_validated(binding, registry_revision) else None

    def is_binding_validated(self, binding: ProjectBinding, registry_revision: int) -> bool:
        if type(registry_revision) is not int or registry_revision < 0:
            return False
        identity = self._services.binding_identity(binding, registry_revision, self._services.observed_executor_epoch)
        return identity is not None and identity in self._services.validated

    def advance_binding_validation(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
    ) -> dict[str, RootConfig]:
        """Consume current validation results, then start eligible validation requests."""
        if type(registry_revision) is not int or registry_revision < 0:
            raise ValueError("registry_revision must be a nonnegative integer.")

        executor_status, unresolved = self._services.poll_admission()
        executor_epoch = executor_status["executor_epoch"]
        if executor_status["envelope"] == "unknown" or not isinstance(executor_epoch, str):
            self._services.observed_executor_epoch = None
            return {}
        self._services.observed_executor_epoch = executor_epoch

        current_bindings: dict[ValidationIdentity, ProjectBinding] = {}
        ordered_bindings: list[tuple[ValidationIdentity, ProjectBinding]] = []
        for binding in bindings:
            identity = self._services.binding_identity(binding, registry_revision, executor_epoch)
            if identity is None or identity in current_bindings:
                continue
            current_bindings[identity] = binding
            ordered_bindings.append((identity, binding))

        self._services.validated.intersection_update(
            identity
            for identity in tuple(self._services.validated)
            if identity.registry_revision == registry_revision and identity.executor_epoch == executor_epoch
        )
        if self._services.advance_pending_idle_probes_hook is not None:
            unresolved = self._services.advance_pending_idle_probes_hook(
                unresolved, self._services.validated | current_bindings.keys()
            )
        unresolved_request_ids = {request.request_id for request in unresolved}
        self._services.started_requests.intersection_update(unresolved_request_ids)
        self.advance_prevalidation_requests(
            unresolved,
            set(current_bindings),
            executor_epoch,
            unresolved_request_ids,
        )
        retry_start_permitted = self._services.can_start(executor_status)
        for request in unresolved:
            if request.operation_kind != "validate_binding":
                continue
            result = self._services.executor.consume(request.request_id, request)
            if result is None:
                identity = self._services.request_identity(request)
                if (
                    retry_start_permitted
                    and identity in current_bindings
                    and self._start_retry_is_due(identity, request.request_id)
                ):
                    self._start_existing_validation(request, identity)
                continue
            unresolved_request_ids.discard(request.request_id)
            self._services.started_requests.discard(request.request_id)
            if result.request != request:
                raise ProjectIOProtocolError("consumed result does not repeat its exact request identity.")

            identity = self._services.request_identity(request)
            if identity not in current_bindings:
                continue
            if result.status == "completed":
                if self._services.observe_upgrade_idle_hook is not None:
                    self._services.observe_upgrade_idle_hook(identity, result.evidence.get("upgrade_idle"))
                self._services.validated.add(identity)
                self.validation_backoff.clear_failure(identity)
            else:
                if self._services.observe_upgrade_idle_hook is not None:
                    self._services.observe_upgrade_idle_hook(identity, False)
                self.validation_backoff.record_failure(identity)

        current_identities = set(current_bindings)
        for identity in tuple(self.validation_backoff.backoffs):
            if identity not in current_identities:
                self.validation_backoff.clear_failure(identity)

        can_start = self._services.can_start(executor_status)
        if can_start:
            for identity, binding in ordered_bindings:
                if identity in self._services.validated:
                    continue
                if not self.validation_backoff.retry_is_due(identity):
                    continue
                self._services.offer_new_request(
                    identity,
                    "validate_binding",
                    partial(self._prepare_binding_validation_request, identity, binding, registry_revision),
                )

        return {
            binding.project_id: self._services.root_config(binding)
            for identity, binding in ordered_bindings
            if identity in self._services.validated
        }

    def _prepare_binding_validation_request(
        self,
        identity: ValidationIdentity,
        binding: ProjectBinding,
        registry_revision: int,
    ) -> None:
        try:
            request = self._services.executor.prepare_validate_binding(binding, registry_revision)
        except (OSError, RuntimeError, ValueError):
            self.validation_backoff.record_failure(identity)
            return
        try:
            process = self._services.executor.start(request.request_id)
        except (OSError, RuntimeError, ValueError):
            self.validation_backoff.record_failure(identity)
            return
        if process is None:
            self.validation_backoff.record_failure(identity)
        else:
            self._services.started_requests.add(request.request_id)
            self.validation_backoff.clear_failure(identity)

    def _start_retry_is_due(self, identity: ValidationIdentity, request_id: str) -> bool:
        if request_id in self._services.started_requests:
            return False
        return self.validation_backoff.retry_is_due(identity)

    def _start_existing_validation(self, request: ProjectIORequest, identity: ValidationIdentity) -> None:
        try:
            process = self._services.executor.start(request.request_id)
        except (OSError, RuntimeError, ValueError):
            self.validation_backoff.record_failure(identity)
            return
        if process is None:
            self.validation_backoff.record_failure(identity)
            return
        self._services.started_requests.add(request.request_id)
        self.validation_backoff.clear_failure(identity)

    def advance_prevalidation_requests(
        self,
        unresolved: Sequence[ProjectIORequest],
        current_binding_identities: set[ValidationIdentity],
        executor_epoch: str,
        unresolved_request_ids: set[str],
    ) -> None:
        """Reconcile retained validation-gated requests before their owner validates."""
        for request in unresolved:
            operation_kind = request.operation_kind
            if operation_kind not in PREVALIDATION_RECONCILIATION_OPERATION_KINDS:
                continue
            identity = self._services.request_identity(request)
            if identity in self._services.validated:
                if identity in current_binding_identities:
                    continue
                if operation_kind == "machine_snapshot_publish":
                    intent = self._services.runtime.machine_snapshot_intent()
                    if (
                        intent is not None
                        and intent.registry_revision == request.registry_revision
                        and any(
                            self._services.binding_identity(binding, intent.registry_revision, executor_epoch)
                            == identity
                            for binding in intent.bindings
                        )
                    ):
                        continue
            if operation_kind == "authority_running_publish" and request.executor_epoch != executor_epoch:
                continue
            resolver_name = PREVALIDATION_RESOLVER_NAMES.get(operation_kind)
            if resolver_name is None:  # pragma: no cover
                raise RuntimeError(f"prevalidation resolver is missing for {operation_kind!r}.")
            try:
                resolved = getattr(self._services.executor, resolver_name)(request.request_id, request)
            except ProjectIOProtocolError:
                raise
            except (OSError, RuntimeError, ValueError):
                continue
            if resolved:
                unresolved_request_ids.discard(request.request_id)
                self._services.started_requests.discard(request.request_id)

    def group_service_is_quiescent(self, binding: ProjectBinding, registry_revision: int) -> bool:
        if not isinstance(binding, ProjectBinding):
            raise ValueError("binding must be a ProjectBinding value.")
        if type(registry_revision) is not int or registry_revision < 0:
            raise ValueError("registry_revision must be a nonnegative integer.")
        epoch = self._services.observed_executor_epoch
        identity = None if epoch is None else self._services.binding_identity(binding, registry_revision, epoch)
        return self.group_service.is_quiescent(identity, self._services.runtime.working_set)

    def advance_group_service_probes(self, bindings: Sequence[ProjectBinding], registry_revision: int) -> None:
        """Advance closed censuses and exact bounded Group transactions."""
        status, unresolved = self._services.poll_admission()
        epoch = status.get("executor_epoch")
        if not isinstance(epoch, str) or status.get("envelope") == "unknown":
            return
        self._services.observed_executor_epoch = epoch
        current = {
            identity: binding
            for binding in bindings
            if binding.enabled
            and (identity := self._services.binding_identity(binding, registry_revision, epoch)) is not None
            and identity in self._services.validated
        }

        unresolved_ids = {request.request_id for request in unresolved}
        working_set = self._services.runtime.working_set
        self.group_service.reconcile(current, unresolved_ids, working_set)
        for request in unresolved:
            if request.operation_kind not in {"group_service_probe", "group_service_advance"}:
                continue
            identity = self._services.request_identity(request)
            key = (
                identity,
                request.operation_kind,
                "group",
                "census" if request.operation_kind.endswith("probe") else "advance",
            )
            if identity not in current:
                if self._services.executor.resolve_stale_request(request.request_id, request):
                    self._services.started_requests.discard(request.request_id)
                    self.group_service.discard_request(request.request_id)
                continue
            pending_result = self._services.executor.load_result(request.request_id)
            if (
                request.operation_kind == "group_service_advance"
                and pending_result is not None
                and pending_result.status == "outcome_unknown"
            ):
                try:
                    reset = self._services.executor.reset_ambiguous_replayable_request_for_retry(
                        request.request_id,
                        request,
                    )
                except (OSError, RuntimeError, ValueError):
                    reset = False
                if reset:
                    self._services.started_requests.discard(request.request_id)
                    self._services.record_service_failure(key)
                    if self._services.service_retry_is_due(key):
                        self._services.start_request(request, key)
                continue
            result = self._services.executor.consume(request.request_id, request)
            if result is None:
                if request.request_id not in self._services.started_requests and self._services.service_retry_is_due(
                    key
                ):
                    self._services.start_request(request, key)
                continue
            self._services.started_requests.discard(request.request_id)
            if result.request != request:
                raise ProjectIOProtocolError("Group-service probe result differs from its exact request.")
            if result.status != "completed":
                if self.group_service.apply_failure(
                    identity, request.request_id, current[identity], request.operation_kind, working_set
                ):
                    self._services.record_service_failure(key)
                continue
            if self.group_service.apply_result(
                identity,
                request.request_id,
                current[identity],
                request.operation_kind,
                result.evidence,
                working_set,
            ):
                self._services.clear_service_failure(key)
        for identity, binding in current.items():
            offer = self.group_service.next_offer(identity, binding, working_set)
            if offer is None:
                continue
            operation_kind = offer.operation_kind
            key = (identity, operation_kind, "group", "advance" if operation_kind.endswith("advance") else "census")
            if not self._services.service_retry_is_due(key):
                continue
            self._services.offer_new_request(
                identity,
                operation_kind,
                partial(self._prepare_group_service_request, offer, binding, registry_revision, key),
            )

    def _prepare_group_service_request(
        self,
        offer: GroupServiceOffer,
        binding: ProjectBinding,
        registry_revision: int,
        key: ServiceKey,
    ) -> None:
        try:
            request = self.group_service.prepare_request(
                offer,
                binding,
                registry_revision,
                self._services.executor,
                self._services.runtime.working_set,
            )
        except (OSError, RuntimeError, ValueError):
            self._services.record_service_failure(key)
            return
        if request is None:
            return
        self._services.start_request(request, key)

    def advance_activation_observations(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        replay_cursors: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> dict[str, Mapping[str, Any]]:
        if replay_cursors is not None and not isinstance(replay_cursors, Mapping):
            raise ValueError("replay_cursors must be a mapping by project_id.")
        parameters: dict[str, dict[str, Any]] = {}
        for binding in bindings:
            cursor = None if replay_cursors is None else replay_cursors.get(binding.project_id)
            if cursor is None:
                parameters[binding.project_id] = {"replay_epoch": None, "replay_sequence": 0}
                continue
            if not isinstance(cursor, Mapping) or set(cursor) != {"epoch", "sequence"}:
                raise ValueError("activation replay cursor fields are invalid.")
            parameters[binding.project_id] = {
                "replay_epoch": cursor["epoch"],
                "replay_sequence": cursor["sequence"],
            }
        return self.advance_activation_io(
            "activation_observe",
            bindings,
            registry_revision,
            parameters,
            require_validated=False,
        )

    def advance_activation_consumer_registrations(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        *,
        process_fence: str,
    ) -> dict[str, Mapping[str, Any]]:
        try:
            validate_identifier(process_fence, "process_fence")
        except ValueError as exc:
            raise ValueError("process_fence is invalid.") from exc
        parameters = {binding.project_id: {"process_fence": process_fence} for binding in bindings}
        return self.advance_activation_io(
            "activation_consumer_register",
            bindings,
            registry_revision,
            parameters,
            require_validated=False,
        )

    def advance_activation_consumer_acks(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        acknowledgements: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Mapping[str, Any]]:
        if not isinstance(acknowledgements, Mapping):
            raise ValueError("acknowledgements must be a mapping by project_id.")
        parameters: dict[str, dict[str, Any]] = {}
        for project_id, value in acknowledgements.items():
            validate_identifier(project_id, "project_id")
            if not isinstance(value, Mapping) or set(value) != {
                "process_fence",
                "epoch",
                "sequence",
                "reconstructed_floor",
                "require_current",
            }:
                raise ValueError("activation acknowledgement fields are invalid.")
            parameters[project_id] = dict(value)
        return self.advance_activation_io(
            "activation_consumer_ack",
            bindings,
            registry_revision,
            parameters,
            require_validated=False,
        )

    def advance_activation_consumer_retirements(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
    ) -> dict[str, Mapping[str, Any]]:
        project_ids = [binding.project_id for binding in bindings]
        if len(project_ids) != len(set(project_ids)):
            raise ValueError("activation consumer retirement accepts at most one generation per Project.")
        return self.advance_activation_io(
            "activation_consumer_retire",
            bindings,
            registry_revision,
            {binding.project_id: {} for binding in bindings},
            require_validated=False,
        )

    def advance_scheduling_readiness(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        eligible_projects: set[str],
    ) -> None:
        from ....runtime.project_readiness import READINESS_INTERVAL_SECONDS
        from ...project_recovery import recovery_stage

        working_set = self._services.runtime.working_set
        due_bindings = []
        parameters = {}
        recovery_reasons = {
            "awaiting_precheck": "recovery_waiting_precheck",
            "precheck_failed": "recovery_precheck_failed",
            "awaiting_confirmation": "recovery_waiting_enable",
            "enabled_verifying": "recovery_verifying",
        }
        for binding in bindings:
            stage = None
            if binding.recovery_operation_id is not None:
                try:
                    stage = recovery_stage(self._services.runtime, binding)
                except (OSError, RuntimeError, ValueError):
                    continue
            due_bindings.append(binding)
            activation = (
                working_set.scheduling_readiness_activation(binding)
                if binding.project_id in eligible_projects
                else None
            )
            parameters[binding.project_id] = {
                "process_fence": working_set.process_fence,
                "activation": activation,
                "probe_state": working_set.scheduling_readiness_cursor(binding, activation),
                "retired_at": working_set.activation_consumer_retired_at(binding),
                "recovery_reason": recovery_reasons.get(stage),
            }
        completions = self.advance_activation_io(
            "scheduling_readiness_publish", due_bindings, registry_revision, parameters, require_validated=False
        )
        for binding in due_bindings:
            evidence = completions.get(binding.project_id)
            if evidence is not None and "retired_at" in evidence:
                working_set.apply_scheduling_readiness_check(
                    binding,
                    retired_at=evidence["retired_at"],
                    interval_seconds=READINESS_INTERVAL_SECONDS,
                    activation=parameters[binding.project_id]["activation"],
                    probe_state=copy_json_data(evidence["probe_state"]),
                )

    def advance_authority_services(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        attempts: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Mapping[str, Any]]:
        if not isinstance(attempts, Mapping):
            raise ValueError("attempts must be a mapping by project_id.")
        parameters: dict[str, dict[str, Any]] = {}
        expected = {"task_id", "attempt_id", "attempt_number", "fencing_token", "reservation_id", "process_identity"}
        for project_id, value in attempts.items():
            validate_identifier(project_id, "project_id")
            if not isinstance(value, Mapping) or set(value) != expected:
                raise ValueError("authority service Attempt fields are invalid.")
            parameters[project_id] = {"service_action": "observe_current_attempt", **dict(value)}
        return self.advance_activation_io(
            "authority_service",
            bindings,
            registry_revision,
            parameters,
            require_validated=True,
        )

    def advance_authority_renewals(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        observations: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Mapping[str, Any]]:
        if not isinstance(observations, Mapping):
            raise ValueError("observations must be a mapping by project_id.")
        bindings_by_project = {binding.project_id: binding for binding in bindings}
        parameters: dict[str, dict[str, Any]] = {}
        for project_id, evidence in observations.items():
            validate_identifier(project_id, "project_id")
            if not isinstance(evidence, Mapping) or evidence.get("outcome") != "observed_current":
                raise ValueError("authority renewal requires observed_current evidence.")
            binding = bindings_by_project.get(project_id)
            if binding is None:
                raise ValueError("authority renewal observation has no current binding.")
            expected_provenance = {
                "runtime_id": self._services.executor.runtime_id,
                "executor_epoch": self._services.observed_executor_epoch,
                "project_id": project_id,
                "canonical_shared_root": str(binding.shared_root),
                "registration_generation": binding.registration_generation,
                "registry_revision": registry_revision,
                "machine_name": binding.machine_name,
                "service_action": "observe_current_attempt",
                "authority_granted": False,
                "attempt_phase": "running",
                "reason": None,
            }
            for field, expected in expected_provenance.items():
                if evidence.get(field) != expected:
                    raise ValueError(f"authority renewal observation provenance {field} is inconsistent.")
            local_effects = evidence.get("local_effects")
            if not isinstance(local_effects, (list, tuple)) or local_effects:
                raise ValueError("authority renewal observation provenance local_effects is inconsistent.")
            revisions = evidence.get("source_revisions")
            if (
                not isinstance(revisions, Mapping)
                or set(revisions) != {"task", "attempt_digest"}
                or type(revisions.get("task")) is not int
                or not isinstance(revisions.get("attempt_digest"), str)
            ):
                raise ValueError("authority renewal requires exact source revisions.")
            parameters[project_id] = {
                "task_id": evidence.get("task_id"),
                "attempt_id": evidence.get("attempt_id"),
                "attempt_number": evidence.get("attempt_number"),
                "fencing_token": evidence.get("fencing_token"),
                "reservation_id": evidence.get("reservation_id"),
                "process_identity": copy_json_data(evidence.get("process_identity")),
                "source_revisions": dict(revisions),
            }
        return self.advance_activation_io(
            "authority_renewal",
            bindings,
            registry_revision,
            parameters,
            require_validated=True,
        )

    def advance_authority_orphan_recoveries(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        attempts: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Mapping[str, Any]]:
        if not isinstance(attempts, Mapping):
            raise ValueError("attempts must be a mapping by project_id.")
        parameters: dict[str, dict[str, Any]] = {}
        expected = {
            "task_id",
            "attempt_id",
            "attempt_number",
            "fencing_token",
            "reservation_id",
            "process_identity",
            "binding_signature",
            "source_revisions",
            "replay_only",
        }
        for project_id, value in attempts.items():
            validate_identifier(project_id, "project_id")
            if isinstance(value, Mapping):
                value = {"replay_only": False, **value}
            if not isinstance(value, Mapping) or set(value) != expected:
                raise ValueError("authority orphan recovery Attempt fields are invalid.")
            parameters[project_id] = dict(value)
        return self.advance_activation_io(
            "authority_orphan_recovery",
            bindings,
            registry_revision,
            parameters,
            require_validated=True,
        )

    def advance_authority_terminal_observations(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        attempts: Mapping[str, Mapping[str, Any]],
        *,
        settled_rechecks: frozenset[str] = frozenset(),
    ) -> dict[str, Mapping[str, Any]]:
        if not isinstance(attempts, Mapping):
            raise ValueError("attempts must be a mapping by project_id.")
        parameters: dict[str, dict[str, Any]] = {}
        expected = {
            "task_id",
            "attempt_id",
            "attempt_number",
            "fencing_token",
            "reservation_id",
            "process_identity",
            "mode",
        }
        for project_id, value in attempts.items():
            validate_identifier(project_id, "project_id")
            if not isinstance(value, Mapping) or set(value) != expected:
                raise ValueError("authority terminal observation Attempt fields are invalid.")
            parameters[project_id] = dict(value)
        return self.advance_activation_io(
            "authority_terminal_observe",
            bindings,
            registry_revision,
            parameters,
            require_validated=True,
            settled_rechecks=settled_rechecks,
        )

    def advance_authority_running_publications(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        registrations: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Mapping[str, Any]]:
        if not isinstance(registrations, Mapping):
            raise ValueError("registrations must be a mapping by project_id.")
        parameters: dict[str, dict[str, Any]] = {}
        expected = {
            "task_id",
            "attempt_id",
            "attempt_number",
            "fencing_token",
            "reservation_id",
            "process_identity",
            "process_created_at",
        }
        for project_id, value in registrations.items():
            validate_identifier(project_id, "project_id")
            if not isinstance(value, Mapping) or set(value) != expected:
                raise ValueError("authority running publication registration fields are invalid.")
            parameters[project_id] = {**dict(value), "source_revisions": {}}
        return self.advance_activation_io(
            "authority_running_publish",
            bindings,
            registry_revision,
            parameters,
            require_validated=True,
        )

    def advance_authority_termination_commits(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        decisions: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Mapping[str, Any]]:
        if not isinstance(decisions, Mapping):
            raise ValueError("decisions must be a mapping by project_id.")
        parameters: dict[str, dict[str, Any]] = {}
        expected = {
            "task_id",
            "attempt_id",
            "attempt_number",
            "fencing_token",
            "reservation_id",
            "decision_id",
            "decision_token",
            "authority_outcome",
            "reason",
            "process_identity",
            "source_revisions",
        }
        for project_id, value in decisions.items():
            validate_identifier(project_id, "project_id")
            if not isinstance(value, Mapping) or set(value) != expected:
                raise ValueError("authority termination decision fields are invalid.")
            parameters[project_id] = dict(value)
        return self.advance_activation_io(
            "authority_termination_commit",
            bindings,
            registry_revision,
            parameters,
            require_validated=True,
        )

    def advance_authority_terminal_publications(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        transitions: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Mapping[str, Any]]:
        if not isinstance(transitions, Mapping):
            raise ValueError("transitions must be a mapping by project_id.")
        parameters: dict[str, dict[str, Any]] = {}
        expected = {
            "task_id",
            "attempt_id",
            "attempt_number",
            "fencing_token",
            "reservation_id",
            "process_identity",
            "mode",
            "phase",
            "reason",
            "exit_code",
            "termination_result",
            "source_revisions",
            "transition_digest",
        }
        for project_id, value in transitions.items():
            validate_identifier(project_id, "project_id")
            if not isinstance(value, Mapping) or set(value) != expected:
                raise ValueError("authority terminal transition fields are invalid.")
            parameters[project_id] = dict(value)
        return self.advance_activation_io(
            "authority_terminal_publish",
            bindings,
            registry_revision,
            parameters,
            require_validated=True,
        )

    def advance_submission_control(self, bindings: Sequence[ProjectBinding], registry_revision: int) -> None:
        """Apply shared proof progress and fenced local service acknowledgements."""
        status, _ = self._services.poll_admission()
        epoch = status.get("executor_epoch")
        if status.get("envelope") == "unknown" or not isinstance(epoch, str):
            return
        current = {
            identity: binding
            for binding in bindings
            if (identity := self._services.binding_identity(binding, registry_revision, epoch)) is not None
        }
        self.submission_ledger.prune_entries(current)
        self.submission_turns = {
            identity: turn for identity, turn in self.submission_turns.items() if identity in current
        }
        working_set = self._services.runtime.working_set
        parameters = {}
        for identity, binding in current.items():
            if working_set.is_lane_quiescent(binding, "submission"):
                continue
            if not binding.enabled:
                turn = working_set.begin_turn(binding, "submission")
                working_set.acknowledge(turn, quiescent=True)
            elif (
                identity in self._services.validated
                and binding.project_id not in self._services.runtime.upgrade_admission_blocked_projects
                and self.submission_ledger.is_due(identity)
            ):
                parameters[binding.project_id] = {
                    "continuation": self.submission_ledger.get(identity, submission_control_continuation()),
                }
        results = self.advance_activation_io(
            "submission_control_service",
            bindings,
            registry_revision,
            parameters,
            require_validated=True,
        )
        by_project = {identity.project_id: identity for identity in current}
        for project_id, evidence in results.items():
            identity = by_project[project_id]
            turn = self.submission_turns.pop(identity, None)
            if "continuation" not in evidence:
                if turn is not None:
                    working_set.acknowledge(turn, quiescent=False)
                continue
            self.submission_ledger.set(identity, dict(evidence["continuation"]))
            quiescent = evidence["quiescent"]
            if turn is not None:
                working_set.acknowledge(turn, quiescent=quiescent)
            if quiescent or evidence["reason_code"] == "blocked":
                self.submission_ledger.schedule_delay(identity, 1.0)
            else:
                self.submission_ledger.clear_due(identity)

    def advance_observation_maintenance(self, bindings: Sequence[ProjectBinding], registry_revision: int) -> None:
        """Apply projection maintenance completion to a captured local observation turn."""
        status, _ = self._services.poll_admission()
        epoch = status.get("executor_epoch")
        if status.get("envelope") == "unknown" or not isinstance(epoch, str):
            return
        current = {
            identity: binding
            for binding in bindings
            if (identity := self._services.binding_identity(binding, registry_revision, epoch)) is not None
        }
        self.observation_ledger.prune_entries(current)
        self.observation_turns = {
            identity: turn for identity, turn in self.observation_turns.items() if identity in current
        }
        working_set = self._services.runtime.working_set
        parameters = {}
        for identity, binding in current.items():
            if working_set.is_lane_quiescent(binding, "observation"):
                continue
            if not binding.enabled:
                turn = working_set.begin_turn(binding, "observation")
                working_set.acknowledge(turn, quiescent=True)
            elif (
                identity in self._services.validated
                and binding.project_id not in self._services.runtime.upgrade_admission_blocked_projects
                and self.observation_ledger.is_due(identity)
            ):
                parameters[binding.project_id] = {}
        results = self.advance_activation_io(
            "observation_service",
            bindings,
            registry_revision,
            parameters,
            require_validated=True,
        )
        by_project = {identity.project_id: identity for identity in current}
        for project_id, evidence in results.items():
            identity = by_project[project_id]
            turn = self.observation_turns.pop(identity, None)
            quiescent = evidence.get("quiescent") is True
            if turn is not None:
                working_set.acknowledge(turn, quiescent=quiescent)
            if quiescent or evidence.get("reason_code") == "blocked":
                self.observation_ledger.schedule_delay(identity, 1.0)
            else:
                self.observation_ledger.clear_due(identity)

    def advance_activation_io(
        self,
        operation_kind: str,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        parameters_by_project: Mapping[str, Mapping[str, Any]],
        *,
        require_validated: bool,
        settled_rechecks: frozenset[str] = frozenset(),
    ) -> dict[str, Mapping[str, Any]]:
        if type(registry_revision) is not int or registry_revision < 0:
            raise ValueError("registry_revision must be a nonnegative integer.")
        executor_status, unresolved = self._services.poll_admission()
        executor_epoch = executor_status.get("executor_epoch")
        if executor_status.get("envelope") == "unknown" or not isinstance(executor_epoch, str):
            return {}
        self._services.observed_executor_epoch = executor_epoch

        current: dict[ValidationIdentity, ProjectBinding] = {}
        parameters_for_identity: dict[ValidationIdentity, dict[str, Any]] = {}
        allows_disabled_binding = operation_kind in _ALLOWS_DISABLED_BINDING_KINDS
        for binding in bindings:
            if binding.enabled is not True and not allows_disabled_binding:
                continue
            raw_parameters = parameters_by_project.get(binding.project_id)
            if raw_parameters is None:
                continue
            identity = self._services.binding_identity(binding, registry_revision, executor_epoch)
            if (
                identity is None
                or (require_validated and identity not in self._services.validated)
                or identity in current
            ):
                continue
            current[identity] = binding
            parameters_for_identity[identity] = {
                "machine_name": binding.machine_name,
                **(dict(raw_parameters) if raw_parameters is not None else {}),
            }

        maintenance_descriptor_unresolved = {
            self._services.request_identity(request)
            for request in unresolved
            if request.operation_kind == "maintenance_descriptor_advance"
        }
        self._services.started_requests.intersection_update(request.request_id for request in unresolved)
        completions: dict[str, Mapping[str, Any]] = {}
        processed_projects: set[str] = set()

        for request in unresolved:
            if request.operation_kind != operation_kind:
                continue
            if operation_kind == "authority_terminal_publish" and request.project_id not in parameters_by_project:
                continue
            identity = self._services.request_identity(request)
            binding = current.get(identity)
            expected_parameters = parameters_for_identity.get(identity)
            request_matches = dict(request.parameters) == expected_parameters
            if operation_kind in {"progress_projection", "legacy_capture_scan", "scheduling_readiness_publish"}:
                request_matches = copy_json_data(request.parameters) == expected_parameters
            if expected_parameters is not None and (
                operation_kind == "authority_renewal" or operation_kind in AUTHORITY_MUTATION_OPERATION_KINDS
            ):
                observed_parameters = (
                    copy_json_data(request.parameters)
                    if operation_kind == "authority_termination_commit"
                    else dict(request.parameters)
                )
                request_matches = observed_parameters == {
                    key: value for key, value in expected_parameters.items() if key != "source_revisions"
                } and dict(request.source_revisions) == expected_parameters.get("source_revisions")
            if binding is None or not request_matches:
                stale_service_key = (
                    self.authority_service_key(identity, operation_kind)
                    if operation_kind in AUTHORITY_OPERATION_KINDS
                    else self.activation_service_key(identity, operation_kind)
                )
                stale_result = self._services.executor.load_result(request.request_id)
                defer_retryable_stale = False
                if (
                    operation_kind in AUTHORITY_MUTATION_OPERATION_KINDS
                    and stale_result is not None
                    and stale_result.status == "retryable_error"
                ):
                    if stale_service_key not in self._services.service_ledger.backoffs:
                        self._services.record_service_failure(stale_service_key)
                        defer_retryable_stale = True
                    elif not self._services.service_retry_is_due(stale_service_key):
                        defer_retryable_stale = True
                stale_decision = decide_request_progress(
                    RequestProgressFacts(
                        has_unresolved_request=True,
                        binding_is_current=binding is not None,
                        request_matches=request_matches,
                        defer_retryable_stale=defer_retryable_stale,
                    )
                )
                if stale_decision == RequestProgress.DEFER:
                    continue
                resolver_name = _ACTIVATION_STALE_RESOLVERS[operation_kind]
                try:
                    resolved = getattr(self._services.executor, resolver_name)(request.request_id, request)
                except (OSError, RuntimeError, ValueError):
                    resolved = False
                if resolved:
                    self._services.started_requests.discard(request.request_id)
                    self._services.clear_service_failure(stale_service_key)
                elif (
                    operation_kind in AUTHORITY_MUTATION_OPERATION_KINDS
                    and stale_result is not None
                    and stale_result.status == "retryable_error"
                ):
                    self._services.record_service_failure(stale_service_key)
                continue

            processed_projects.add(binding.project_id)
            service_key = (
                self.authority_service_key(identity, operation_kind)
                if operation_kind in AUTHORITY_OPERATION_KINDS
                else self.activation_service_key(identity, operation_kind)
            )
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
                raise ProjectIOProtocolError("activation I/O result changed request identity.")
            retry_is_due = (
                False if process_running or result is not None else self._services.service_retry_is_due(service_key)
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
                    ambiguous_resolves_as_stale=operation_kind in {"scheduling_readiness_publish", "authority_renewal"},
                    ambiguous_resets_for_retry=operation_kind in _ACTIVATION_AMBIGUOUS_RESETS,
                    ambiguous_consumes=True,
                )
            )
            if decision == RequestProgress.DEFER:
                if process_running:
                    self._services.started_requests.add(request.request_id)
                continue
            if decision == RequestProgress.START_EXISTING:
                self._services.start_request(request, service_key, require_current_epoch=True)
                continue
            if decision == RequestProgress.RESOLVE_STALE:
                if self._services.executor.resolve_stale_request(request.request_id, request):
                    self._services.record_service_failure(service_key)
                continue
            if decision == RequestProgress.RETRY_EXACT:
                reset_name = _ACTIVATION_AMBIGUOUS_RESETS[operation_kind]
                try:
                    reset = getattr(self._services.executor, reset_name)(request.request_id, request)
                except (OSError, RuntimeError, ValueError):
                    reset = False
                if reset:
                    self._services.record_service_failure(service_key)
                continue

            consumed = self._services.executor.consume(request.request_id, request)
            if consumed is None:
                continue
            self._services.started_requests.discard(request.request_id)
            if consumed.status == "completed":
                evidence = dict(consumed.evidence)
                if evidence.get("retired_at") is not None:
                    current_revision, current_bindings = self._services.runtime.registration.load_registry_snapshot()
                    if current_revision != registry_revision or binding not in current_bindings:
                        continue
                if operation_kind in {
                    "progress_projection",
                    "legacy_capture_read",
                    "legacy_capture_scan",
                    "recovery_source_hold",
                    "authority_termination_commit",
                }:
                    evidence = copy_json_data(consumed.evidence)
                completions[binding.project_id] = evidence
                if operation_kind == "activation_observe":
                    replay = evidence.get("replay")
                    if (
                        isinstance(replay, Mapping)
                        and type(replay.get("sequence")) is int
                        and replay["sequence"] > request.parameters["replay_sequence"]
                    ):
                        if self._services.on_activation_replay_advanced_hook is not None:
                            self._services.on_activation_replay_advanced_hook(
                                identity,
                                binding.project_id,
                                identity in maintenance_descriptor_unresolved,
                            )
                if evidence.get("outcome") in {"stale", "observed_stale"}:
                    if operation_kind in AUTHORITY_OPERATION_KINDS:
                        self._services.clear_service_failure(service_key)
                    else:
                        self._services.validated.discard(identity)
                        self._services.record_service_failure(service_key)
                elif (
                    operation_kind in {"recovery_admission", "recovery_group_authority"}
                    and evidence.get("state") == "waiting"
                ):
                    self._services.service_ledger.set_backoff(
                        service_key,
                        self._services.monotonic() + RECOVERY_WAIT_RETRY_SECONDS,
                        consecutive_failures=0,
                    )
                else:
                    self._services.clear_service_failure(service_key)
            else:
                if consumed.status == "fenced":
                    self._services.validated.discard(identity)
                self._services.record_service_failure(service_key)
                completions[binding.project_id] = {
                    "outcome": "unavailable",
                    "reason": consumed.reason_code,
                }

        if not self._services.can_start(executor_status):
            return completions
        working_set = self._services.runtime.working_set
        ordered = list(current.items())
        if ordered:
            offset = self.activation_offsets.get(operation_kind, 0) % len(ordered)
            ordered = ordered[offset:] + ordered[:offset]
            self.activation_offsets[operation_kind] = (offset + min(64, len(ordered))) % len(ordered)
        else:
            self.activation_offsets.pop(operation_kind, None)
        for identity, binding in ordered[:64]:
            already_processed = binding.project_id in processed_projects
            service_key = (
                self.authority_service_key(identity, operation_kind)
                if operation_kind in AUTHORITY_OPERATION_KINDS
                else self.activation_service_key(identity, operation_kind)
            )
            retry_is_due = False if already_processed else self._services.service_retry_is_due(service_key)
            offer_decision = decide_request_progress(
                RequestProgressFacts(
                    has_unresolved_request=False,
                    already_processed=already_processed,
                    can_start=True,
                    retry_is_due=retry_is_due,
                )
            )
            if offer_decision != RequestProgress.OFFER_NEW:
                continue
            parameters = parameters_for_identity[identity]
            parts: tuple[str, ...] = ()
            if operation_kind == "progress_projection":
                parts = (
                    "progress",
                    parameters["context"]["attempt_id"],
                    "publish" if parameters.get("projection") is not None else "observe",
                )
            elif operation_kind == "authority_running_publish":
                parts = ("attempt", parameters["attempt_id"])
            elif operation_kind == "authority_termination_commit":
                parts = ("decision", parameters["decision_id"])
            elif operation_kind == "authority_terminal_publish":
                parts = ("terminal", parameters["attempt_id"])
            self._services.offer_new_request(
                identity,
                operation_kind,
                partial(
                    self._prepare_activation_io_request,
                    operation_kind,
                    identity,
                    binding,
                    registry_revision,
                    parameters,
                    service_key,
                ),
                *parts,
                is_settled_recheck=binding.project_id in settled_rechecks,
                deadline=(
                    working_set.scheduling_readiness_deadline(binding)
                    if operation_kind == "scheduling_readiness_publish"
                    else None
                ),
            )
        return completions

    def _prepare_activation_io_request(
        self,
        operation_kind: str,
        identity: ValidationIdentity,
        binding: ProjectBinding,
        registry_revision: int,
        parameters: Mapping[str, Any],
        service_key: ServiceKey,
    ) -> None:
        working_set = self._services.runtime.working_set
        if (
            operation_kind in {"activation_consumer_register", "activation_consumer_ack"}
            and working_set.activation_consumer_retired_at(binding) is not None
        ):
            return
        if operation_kind == "activation_observe" and not working_set.is_activation_observation_due(
            binding,
            replay_epoch=parameters["replay_epoch"],
            replay_sequence=parameters["replay_sequence"],
        ):
            return
        executor = self._services.executor
        try:
            if operation_kind == "activation_observe":
                request = executor.prepare_activation_observe(
                    binding,
                    registry_revision,
                    replay_epoch=parameters["replay_epoch"],
                    replay_sequence=parameters["replay_sequence"],
                )
            elif operation_kind == "submission_control_service":
                request = executor.prepare_submission_control_service(
                    binding,
                    registry_revision,
                    continuation=parameters["continuation"],
                )
                self.submission_turns[identity] = working_set.begin_turn(binding, "submission")
            elif operation_kind == "observation_service":
                request = executor.prepare_observation_service(binding, registry_revision)
                self.observation_turns[identity] = working_set.begin_turn(binding, "observation")
            elif operation_kind == "progress_projection":
                request = executor.prepare_progress_projection(
                    binding, registry_revision, context=parameters["context"], projection=parameters["projection"]
                )
            elif operation_kind == "recovery_admission":
                request = executor.prepare_recovery_admission(binding, registry_revision)
            elif operation_kind == "recovery_source_release":
                request = executor.prepare_recovery_source_release(
                    binding, registry_revision, completion_digest=parameters["completion_digest"]
                )
            elif operation_kind == "recovery_group_authority":
                request = executor.prepare_recovery_group_authority(
                    binding, registry_revision, completion_digest=parameters["completion_digest"]
                )
            elif operation_kind == "recovery_capture_transition":
                request = executor.prepare_recovery_capture_transition(
                    binding,
                    registry_revision,
                    completion_digest=parameters["completion_digest"],
                    phase=parameters["phase"],
                )
            elif operation_kind == "recovery_source_hold":
                request = executor.prepare_recovery_source_hold(
                    binding, registry_revision, capture_id=parameters["capture_id"]
                )
            elif operation_kind in {"legacy_capture_read", "legacy_capture_scan"}:
                prepare = (
                    executor.prepare_legacy_capture_read
                    if operation_kind == "legacy_capture_read"
                    else executor.prepare_legacy_capture_scan
                )
                request = prepare(
                    binding,
                    registry_revision,
                    **{key: value for key, value in parameters.items() if key != "machine_name"},
                )
            elif operation_kind in AUTHORITY_OPERATION_KINDS:
                prepare_name = {
                    "authority_service": "prepare_authority_service",
                    "authority_renewal": "prepare_authority_renewal",
                    "authority_orphan_recovery": "prepare_authority_orphan_recovery",
                    "authority_terminal_observe": "prepare_authority_terminal_observe",
                    "authority_termination_commit": "prepare_authority_termination_commit",
                    "authority_terminal_publish": "prepare_authority_terminal_publish",
                    "authority_running_publish": "prepare_authority_running_publish",
                }[operation_kind]
                excluded = (
                    {"machine_name", "service_action"} if operation_kind == "authority_service" else {"machine_name"}
                )
                if operation_kind == "authority_running_publish":
                    excluded = {"machine_name", "source_revisions"}
                kwargs = {key: value for key, value in parameters.items() if key not in excluded}
                request = getattr(executor, prepare_name)(binding, registry_revision, **kwargs)
            elif operation_kind == "activation_consumer_register":
                request = executor.prepare_activation_consumer_register(
                    binding,
                    registry_revision,
                    process_fence=parameters["process_fence"],
                )
            elif operation_kind == "activation_consumer_retire":
                request = executor.prepare_activation_consumer_retire(binding, registry_revision)
            elif operation_kind == "scheduling_readiness_publish":
                request = executor.prepare_scheduling_readiness_publish(binding, registry_revision, parameters)
            else:
                request = executor.prepare_activation_consumer_ack(
                    binding,
                    registry_revision,
                    process_fence=parameters["process_fence"],
                    epoch=parameters["epoch"],
                    sequence=parameters["sequence"],
                    reconstructed_floor=parameters["reconstructed_floor"],
                    require_current=parameters["require_current"],
                )
        except (OSError, RuntimeError, ValueError):
            self._services.record_service_failure(service_key)
            return
        self._services.start_request(request, service_key, require_current_epoch=True)
