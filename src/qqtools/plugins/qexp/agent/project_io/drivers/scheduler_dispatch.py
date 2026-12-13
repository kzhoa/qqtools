"""Scheduler observation, cursor commit, quiescence, borrow admission, idle guard, and claim driver."""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from bisect import bisect_right
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any, Iterator
from weakref import finalize

from ....runtime.authority_scan import validate_evidence_path
from ....runtime.paths import machine_project_paths
from ....runtime.resources.cpu_lane import reserve_cpu, retag_cpu_if_matches
from ....runtime.resources.reservations import (
    ReservationIdentity,
    attach_executor_offer,
    classify_exact_reservation,
    classify_executor_offer,
    release_executor_offer,
    release_if_matches,
    reservation_snapshot,
    reserve,
    reserve_admitted,
    retag_if_matches,
    snapshot_with_cpu_policy,
)
from ....runtime.store import read_json_limited
from ....scheduling.grants import BorrowAdmissionGrant, PrimaryEmptinessProof
from ...bindings import ProjectBinding
from ...dispatch_probe import PrimaryProbeSession
from ...idle_executor_observation import IdleExecutorObservation
from ...idle_guard_client import IdleGuardClient
from ...idle_job_config import load_idle_job_config
from ...idle_job_demand import IdleJobCensus, IdleJobDemandCoordinator
from ...primary_probe_transport import encode_probe_session
from ...process_reservation_recovery import registration_reservation
from ...ready_cursor_validation import validate_ready_cursor_transition
from ..executor import ProjectIOProtocolError
from ..ledger import OperationLedger
from ..protocol import (
    IDLE_DECISION_GUARD_PROJECT_ID,
    RESERVATION_RECONCILE_RELEASE_REASONS,
    ProjectIORequest,
    ValidationIdentity,
    copy_json_data,
)
from ..scheduling.due_offers import DueOfferPolicy
from ..scheduling.quiescence import SchedulerQuiescenceRound, SchedulerQuiescenceRounds
from ..scheduling.ready_index import ReadyIndexBuildPolicy
from .common import (
    MAX_RETAINED_RESERVATION_RECONCILIATIONS,
    PRELAUNCH_RESERVATION_RECHECK_SECONDS,
    DriverServices,
    ServiceKey,
)


@dataclass(slots=True)
class ClaimBatchBudget:
    remaining_cpu_slots: int


@dataclass(slots=True)
class PrimaryProbeRound:
    round_id: str
    identities: frozenset[ValidationIdentity]
    capacity_digest: str
    states: dict[ValidationIdentity, Mapping[str, Any]]
    scanned: set[ValidationIdentity]
    verified: set[ValidationIdentity]
    phase: str = "scan"


@dataclass(frozen=True, slots=True)
class PendingClaimOffer:
    identity: ValidationIdentity
    binding: ProjectBinding
    candidate: Mapping[str, Any]
    cursor: Mapping[str, Any] | None
    evidence: Mapping[str, Any]
    offer: Mapping[str, Any]
    service_key: ServiceKey


class SchedulerDispatchDriver:
    """Own scheduler observations, cursor commits, quiescence, borrow probes, idle guard, claims, and launch gates."""

    def __init__(self, services: DriverServices) -> None:
        self._services = services
        self.observations: dict[ServiceKey, Mapping[str, Any]] = {}
        self.empty_observations: dict[ServiceKey, Mapping[str, Any]] = {}
        self.repair_needed_observations: dict[ServiceKey, Mapping[str, Any]] = {}
        self._ranked_continuations: dict[tuple[Any, str, str], dict[str, Any]] = {}
        self.observation_offsets: dict[tuple[str, str], int] = {}
        self.due_offer_policy = DueOfferPolicy(services.max_retained_intents)
        self.ready_index_build_policy = ReadyIndexBuildPolicy(services.max_retained_intents)
        self.primary_rounds: dict[str, PrimaryProbeRound] = {}
        self.primary_emptiness_proofs: dict[tuple[ValidationIdentity, str], PrimaryEmptinessProof] = {}
        self.primary_verify_round_ids: dict[str, tuple[str, frozenset[ValidationIdentity], str]] = {}
        self.borrow_grants: dict[str, BorrowAdmissionGrant] = {}
        self.scheduler_quiescence = SchedulerQuiescenceRounds()
        self.idle_job_demand = IdleJobDemandCoordinator(monotonic=services.monotonic)
        self.idle_job_guard = IdleGuardClient(services.executor)
        self.idle_guard_request: tuple[int, tuple[ProjectBinding, ...]] | None = None
        self.idle_guard_dispatch: tuple[int, tuple[ProjectBinding, ...], bool] | None = None
        self.idle_job_census_input: IdleJobCensus | None = None
        self.idle_executor_observation: IdleExecutorObservation | None = None
        self.pending_claim_offers: dict[str, PendingClaimOffer] = {}
        self.offer_recovery_cursor: str | None = None
        self.authorized_reservations: set[ReservationIdentity] = set()
        self.trusted_reservations: dict[ReservationIdentity, float | None] = {}
        self.reservation_reconcile_binding_cursor: tuple[str, str] | None = None
        self.reservation_reconcile_cursors: dict[tuple[str, str], str] = {}
        self.reservation_reconcile_ledger: OperationLedger[ServiceKey, Any] = OperationLedger(
            monotonic=services.monotonic
        )

    @property
    def reservation_reconcile_backoff(self) -> dict[ServiceKey, Any]:
        return self.reservation_reconcile_ledger.backoffs

    def on_turn_exit(self) -> None:
        for lane in self.borrow_grants:
            round_state = self.primary_rounds.get(lane)
            if round_state is not None:
                round_state.verified.clear()
        self.borrow_grants.clear()
        self.idle_guard_dispatch = None

    def mark_ready_index_needed(self, identity: ValidationIdentity) -> None:
        self.ready_index_build_policy.mark_needed(
            identity,
            lambda retained: (
                (retained, self.ready_index_build_policy.kind, self.ready_index_build_policy.service, "advance")
                in self._services.service_ledger.backoffs
            ),
        )

    def mark_ready_index_compaction_needed(self, identity: ValidationIdentity) -> None:
        self.ready_index_build_policy.mark_compaction_needed(
            identity,
            lambda retained: (
                (retained, self.ready_index_build_policy.kind, self.ready_index_build_policy.service, "advance")
                in self._services.service_ledger.backoffs
            ),
        )

    @staticmethod
    def observation_service_key(identity: ValidationIdentity, lane: str, admission_role: str) -> ServiceKey:
        return (identity, "scheduler_observe", lane, admission_role)

    @staticmethod
    def cursor_commit_service_key(identity: ValidationIdentity, lane: str, admission_role: str) -> ServiceKey:
        return (identity, "scheduler_cursor_commit", lane, admission_role)

    @staticmethod
    def cursor_namespace_service(
        project_id: str,
        namespace: object,
        lane: str,
        admission_role: str,
    ) -> tuple[str, str] | None:
        if namespace != f"scheduler-{project_id}-{admission_role}-{lane}":
            return None
        return (lane, admission_role)

    @staticmethod
    def claim_service_key(identity: ValidationIdentity, lane: str, admission_role: str) -> ServiceKey:
        return (identity, "scheduler_claim", lane, admission_role)

    @staticmethod
    def launch_service_key(identity: ValidationIdentity) -> ServiceKey:
        return (identity, "scheduler_launch_authorize", "launch", "active")

    @staticmethod
    def reservation_reconcile_service_key(identity: ValidationIdentity, reservation_id: str) -> ServiceKey:
        return (identity, "scheduler_reservation_reconcile", "reservation", reservation_id)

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
        """Consume matching observations once and start bounded current requests."""
        if lane not in {"gpu", "cpu"}:
            raise ValueError("lane must be 'gpu' or 'cpu'.")
        if admission_role not in {"primary", "borrow"}:
            raise ValueError("admission_role must be 'primary' or 'borrow'.")
        if type(registry_revision) is not int or registry_revision < 0:
            raise ValueError("registry_revision must be a nonnegative integer.")

        executor_status, unresolved = self._services.poll_admission()
        executor_epoch = executor_status["executor_epoch"]
        if executor_status["envelope"] == "unknown" or not isinstance(executor_epoch, str):
            self._services.observed_executor_epoch = None
            return {}
        self._services.observed_executor_epoch = executor_epoch

        working_set = self._services.runtime.working_set
        current_bindings: dict[ValidationIdentity, ProjectBinding] = {}
        for binding in bindings:
            if binding.enabled is not True or not working_set.has_current_activation(binding):
                continue
            identity = self._services.binding_identity(binding, registry_revision, executor_epoch)
            if identity is None or identity not in self._services.validated or identity in current_bindings:
                continue
            current_bindings[identity] = binding

        current_identities = set(current_bindings)
        selected_service = ("scheduler_observe", lane, admission_role)
        self.observations = {
            key: evidence
            for key, evidence in self.observations.items()
            if key[1:] != selected_service or key[0] in current_identities
        }
        valid_scheduler_services = {
            ("scheduler_observe", service_lane, service_role)
            for service_lane in ("gpu", "cpu")
            for service_role in ("primary", "borrow")
        }
        self.empty_observations = {
            key: evidence
            for key, evidence in self.empty_observations.items()
            if key[1:] in valid_scheduler_services and (key[1:] != selected_service or key[0] in current_identities)
        }
        self.repair_needed_observations = {
            key: evidence
            for key, evidence in self.repair_needed_observations.items()
            if key[1:] in valid_scheduler_services and (key[1:] != selected_service or key[0] in current_identities)
        }

        self._services.started_requests.intersection_update(request.request_id for request in unresolved)
        observations: dict[str, Mapping[str, Any]] = {
            binding.project_id: copy_json_data(self.observations[service_key])
            for identity, binding in current_bindings.items()
            if (service_key := self.observation_service_key(identity, lane, admission_role)) in self.observations
        }

        def retained_candidate_count() -> int:
            return sum(key[1:] == ("scheduler_observe", lane, admission_role) for key in self.observations)

        def primary_priority(identity: ValidationIdentity) -> int:
            priority = self._services.turn_tracker.admission.candidate_priority(identity.request_owner, "primary")
            return priority if priority is not None else len(current_bindings) * 3 + 1

        def worst_retained_candidate() -> ServiceKey:
            return max(
                (
                    retained_key
                    for retained_key in self.observations
                    if retained_key[1:] == ("scheduler_observe", lane, admission_role)
                ),
                key=lambda retained_key: primary_priority(retained_key[0]),
            )

        max_retained = self._services.max_retained_intents
        for request in unresolved:
            if request.operation_kind != "scheduler_observe":
                continue
            if request.parameters["lane"] != lane or request.parameters["admission_role"] != admission_role:
                continue

            identity = self._services.request_identity(request)
            binding = current_bindings.get(identity)
            expected_service_namespace = f"scheduler-{request.project_id}-{admission_role}-{lane}"
            if request.parameters["cursor_namespace"] != expected_service_namespace:
                continue

            result = self._services.executor.consume(request.request_id, request)
            if result is None:
                service_key = self.observation_service_key(identity, lane, admission_role)
                if (
                    identity in current_bindings
                    and request.request_id not in self._services.started_requests
                    and self._services.service_retry_is_due(service_key)
                ):
                    self._services.start_request(request, service_key)
                continue
            self._services.started_requests.discard(request.request_id)
            if result.request != request:
                raise ProjectIOProtocolError("consumed result does not repeat its exact request identity.")
            if binding is None:
                continue

            service_key = self.observation_service_key(identity, lane, admission_role)
            if result.status != "completed":
                self.observations.pop(service_key, None)
                self._services.record_service_failure(service_key)
                continue
            self._services.clear_service_failure(service_key)
            evidence = dict(result.evidence)
            ready_index_inactive = evidence.get("reason") in {"ready_index_inactive", "ready_v3_dirty"}
            witness = evidence.get("witness")
            compaction_needed = bool(isinstance(witness, Mapping) and witness.get("compaction_needed") is True)
            if ready_index_inactive:
                self.mark_ready_index_needed(identity)
                self.ready_index_build_policy.clear_compaction_need(identity)
                self.observations = {
                    retained_key: retained
                    for retained_key, retained in self.observations.items()
                    if retained_key[0] != identity
                }
                self.empty_observations = {
                    retained_key: retained
                    for retained_key, retained in self.empty_observations.items()
                    if retained_key[0] != identity
                }
                self._ranked_continuations = {
                    cont_key: cont_val
                    for cont_key, cont_val in self._ranked_continuations.items()
                    if cont_key[0] != identity
                }
            else:
                self.ready_index_build_policy.clear_need(identity)
                self.repair_needed_observations.pop(service_key, None)
                if compaction_needed:
                    self.mark_ready_index_compaction_needed(identity)
            if evidence["outcome"] == "candidate":
                self.scheduler_quiescence.candidate_discovered(identity, binding, working_set)
                self.empty_observations.pop(service_key, None)
                self.repair_needed_observations.pop(service_key, None)
                self._ranked_continuations.pop((identity, lane, admission_role), None)
                if service_key not in self.observations and retained_candidate_count() >= max_retained:
                    evicted_key = worst_retained_candidate()
                    self.observations.pop(evicted_key)
                    evicted_binding = current_bindings.get(evicted_key[0])
                    if evicted_binding is not None:
                        observations.pop(evicted_binding.project_id, None)
                self.observations[service_key] = copy_json_data(evidence)
                observations[binding.project_id] = copy_json_data(evidence)
            else:
                self.observations.pop(service_key, None)
                if ready_index_inactive:
                    if (
                        service_key not in self.repair_needed_observations
                        and len(self.repair_needed_observations) >= max_retained
                    ):
                        evicted_key = next(iter(self.repair_needed_observations))
                        self.repair_needed_observations.pop(evicted_key)
                        evicted_binding = current_bindings.get(evicted_key[0])
                        if evicted_binding is not None:
                            observations.pop(evicted_binding.project_id, None)
                    self.repair_needed_observations[service_key] = copy_json_data(evidence)
                else:
                    if service_key not in self.empty_observations and len(self.empty_observations) >= max_retained:
                        evicted_key = next(iter(self.empty_observations))
                        self.empty_observations.pop(evicted_key)
                        evicted_binding = current_bindings.get(evicted_key[0])
                        if evicted_binding is not None:
                            observations.pop(evicted_binding.project_id, None)
                    self.empty_observations[service_key] = copy_json_data(evidence)
                if (
                    observations.get(binding.project_id, {}).get("outcome") != "none"
                    and sum(1 for item in observations.values() if item.get("outcome") == "none") >= max_retained
                ):
                    oldest_empty_pid = next(pid for pid, item in observations.items() if item.get("outcome") == "none")
                    observations.pop(oldest_empty_pid, None)
                observations[binding.project_id] = copy_json_data(evidence)

        can_start = self._services.can_start(executor_status)
        ordered_bindings = list(current_bindings.items())
        offset_key = (lane, admission_role)
        offset = self.observation_offsets.get(offset_key, 0)
        if ordered_bindings:
            offset %= len(ordered_bindings)
            ordered_bindings = ordered_bindings[offset:] + ordered_bindings[:offset]
            self.observation_offsets[offset_key] = (offset + 1) % len(ordered_bindings)
        resolved_group_usage: Mapping[str, Mapping[str, int]] = group_gpu_usage or {}
        if group_gpu_usage is None and lane == "gpu" and can_start and ordered_bindings:
            try:
                _, resolved_group_usage = self.primary_capacity_snapshot()
            except (OSError, RuntimeError, ValueError, KeyError, TypeError):
                resolved_group_usage = {}
        retained_candidates = retained_candidate_count()
        rotated_full_window = False
        for identity, binding in ordered_bindings:
            if not can_start:
                break
            if identity in self.ready_index_build_policy.needed:
                continue
            if binding.project_id in observations:
                continue
            service_key = self.observation_service_key(identity, lane, admission_role)
            if service_key in self.observations or service_key in self.empty_observations:
                continue
            if not self._services.service_retry_is_due(service_key):
                continue
            if retained_candidates >= max_retained:
                evicted_key = worst_retained_candidate()
                self.observations.pop(evicted_key)
                evicted_binding = current_bindings.get(evicted_key[0])
                if evicted_binding is not None:
                    observations.pop(evicted_binding.project_id, None)
                retained_candidates -= 1
                rotated_full_window = True
            cursor_namespace = f"scheduler-{binding.project_id}-{admission_role}-{lane}"
            project_group_usage = resolved_group_usage.get(binding.project_id) if lane == "gpu" else None
            self._services.offer_new_request(
                identity,
                "scheduler_observe",
                partial(
                    self._prepare_scheduler_observation_request,
                    identity,
                    binding,
                    registry_revision,
                    lane,
                    admission_role,
                    cursor_namespace,
                    service_key,
                    free_capacity,
                    project_group_usage,
                ),
                lane,
                admission_role,
            )
            if rotated_full_window:
                break

        return observations

    def _prepare_scheduler_observation_request(
        self,
        identity: ValidationIdentity,
        binding: ProjectBinding,
        registry_revision: int,
        lane: str,
        admission_role: str,
        cursor_namespace: str,
        service_key: ServiceKey,
        free_capacity: int | None = None,
        group_gpu_usage: Mapping[str, int] | None = None,
    ) -> None:
        if self.scheduler_is_quiescent(binding, registry_revision):
            return
        ranked_continuations = getattr(self, "_ranked_continuations", None)
        cont_key = (
            (identity, lane, admission_role)
            if (
                identity := self._services.binding_identity(
                    binding, registry_revision, self._services.observed_executor_epoch
                )
            )
            is not None
            else None
        )
        ranked_cont = (
            ranked_continuations.get(cont_key)
            if cont_key is not None and isinstance(ranked_continuations, dict)
            else None
        )
        if isinstance(ranked_cont, dict):
            from ....runtime.ready_v3 import compute_group_usage_digest

            prev_free = ranked_cont.get("free_capacity")
            prev_udig = ranked_cont.get("group_usage_digest")
            cur_udig = compute_group_usage_digest(group_gpu_usage)
            if (
                (ranked_cont.get("binding_generation") not in {None, binding.registration_generation})
                or (prev_free is not None and free_capacity is not None and free_capacity > int(prev_free))
                or (prev_udig is not None and prev_udig != cur_udig)
            ):
                ranked_continuations.pop(cont_key, None)
                ranked_cont = None
        try:
            request = self._services.executor.prepare_scheduler_observe(
                binding,
                registry_revision,
                lane=lane,
                admission_role=admission_role,
                cursor_namespace=cursor_namespace,
                free_capacity=free_capacity,
                group_gpu_usage=group_gpu_usage,
                ranked_continuation=ranked_cont,
            )
        except (OSError, RuntimeError, ValueError):
            self._services.record_service_failure(service_key)
            return
        self._services.start_request(request, service_key)

    def advance_scheduler_cursor_commits(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        *,
        lane: str,
        admission_role: str,
        observations: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Mapping[str, Any]]:
        """Commit controller-produced empty-scan cursors through the typed executor."""
        if not isinstance(bindings, Sequence) or isinstance(bindings, str | bytes):
            raise ValueError("bindings must be a sequence.")
        if any(not isinstance(binding, ProjectBinding) for binding in bindings):
            raise ValueError("bindings must contain ProjectBinding values.")
        if type(registry_revision) is not int or registry_revision < 0:
            raise ValueError("registry_revision must be a nonnegative integer.")
        if not isinstance(lane, str) or lane not in {"gpu", "cpu"}:
            raise ValueError("lane must be 'gpu' or 'cpu'.")
        if not isinstance(admission_role, str) or admission_role not in {"primary", "borrow"}:
            raise ValueError("admission_role must be 'primary' or 'borrow'.")
        if not isinstance(observations, Mapping):
            raise ValueError("observations must be a mapping.")
        if len(observations) > self._services.max_retained_intents:
            raise ValueError("observations exceed the per-pass scheduler intent limit.")
        for project_id, evidence in observations.items():
            self.validate_empty_observation(project_id, evidence, lane, admission_role)

        executor_status, unresolved = self._services.poll_admission()
        executor_epoch = executor_status["executor_epoch"]
        if executor_status["envelope"] == "unknown" or not isinstance(executor_epoch, str):
            self._services.observed_executor_epoch = None
            return {}
        self._services.observed_executor_epoch = executor_epoch

        current_bindings: dict[ValidationIdentity, ProjectBinding] = {}
        bindings_by_project: dict[str, tuple[ValidationIdentity, ProjectBinding]] = {}
        for binding in bindings:
            identity = self._services.binding_identity(binding, registry_revision, executor_epoch)
            if (
                identity is None
                or binding.enabled is not True
                or identity not in self._services.validated
                or identity in current_bindings
            ):
                continue
            current_bindings[identity] = binding
            bindings_by_project[binding.project_id] = (identity, binding)
        current_identities = set(current_bindings)
        valid_scheduler_services = {
            ("scheduler_observe", service_lane, service_role)
            for service_lane in ("gpu", "cpu")
            for service_role in ("primary", "borrow")
        }
        self.empty_observations = {
            key: evidence
            for key, evidence in self.empty_observations.items()
            if key[0] in current_identities and key[1:] in valid_scheduler_services
        }
        self.repair_needed_observations = {
            key: evidence
            for key, evidence in self.repair_needed_observations.items()
            if key[0] in current_identities and key[1:] in valid_scheduler_services
        }

        repair_reasons = {"ready_index_inactive", "ready_v3_dirty"}
        consumed_repair_keys: list[tuple[ValidationIdentity, ServiceKey]] = []
        for project_id, evidence in observations.items():
            current = bindings_by_project.get(project_id)
            if current is None:
                raise ValueError("cursor observation does not belong to a current validated binding.")
            identity, _binding = current
            observation_key = self.observation_service_key(identity, lane, admission_role)
            if evidence.get("reason") in repair_reasons:
                provenance = self.repair_needed_observations.get(observation_key)
                if provenance is None:
                    provenance = self.empty_observations.get(observation_key)
                if provenance is None or dict(provenance) != dict(evidence):
                    raise ValueError("cursor observation was not produced for this binding and scheduler service.")
                consumed_repair_keys.append((identity, observation_key))
            else:
                provenance = self.empty_observations.get(observation_key)
                if provenance is None or dict(provenance) != dict(evidence):
                    raise ValueError("cursor observation was not produced for this binding and scheduler service.")

        for identity, observation_key in consumed_repair_keys:
            self.repair_needed_observations.pop(observation_key, None)
            self.empty_observations.pop(observation_key, None)
            self._ranked_continuations.pop((identity, lane, admission_role), None)

        # Partition ranked_queue_v1 vs cursor_v1 empty observations per-project so
        # mixed-Project machines work seamlessly and ranked empty observations clear
        # self.empty_observations without entering legacy ready/cursors/ commits.
        self._ranked_continuations = {
            key: value for key, value in self._ranked_continuations.items() if key[0] in current_identities
        }
        for identity, binding in current_bindings.items():
            observation_key = self.observation_service_key(identity, lane, admission_role)
            ev = self.empty_observations.get(observation_key)
            if isinstance(ev, Mapping) and ev.get("scheduling_model") == "ranked_queue_v1":
                cont_key = (identity, lane, admission_role)
                if ev.get("reason") == "slice_exhausted" and isinstance(ev.get("continuation"), Mapping):
                    self._ranked_continuations[cont_key] = dict(ev["continuation"])
                else:
                    self._ranked_continuations.pop(cont_key, None)
                self.empty_observations.pop(observation_key, None)

        pending_observations = {
            binding.project_id: evidence
            for identity, binding in current_bindings.items()
            if (evidence := self.empty_observations.get(self.observation_service_key(identity, lane, admission_role)))
            is not None
        }

        unresolved_by_id = {request.request_id: request for request in unresolved}
        self._services.started_requests.intersection_update(unresolved_by_id)
        completions: dict[str, Mapping[str, Any]] = {}

        for request in unresolved:
            if request.operation_kind != "scheduler_cursor_commit":
                continue
            identity = self._services.request_identity(request)
            binding = current_bindings.get(identity)
            service = self.cursor_namespace_service(
                request.project_id,
                request.parameters["cursor"]["namespace"],
                lane,
                admission_role,
            )
            if service is None:
                continue
            service_key = self.cursor_commit_service_key(identity, lane, admission_role)
            if binding is None:
                try:
                    resolved = self._services.executor.resolve_stale_cursor_commit(request.request_id, request)
                except (OSError, RuntimeError, ValueError):
                    resolved = False
                if resolved:
                    unresolved_by_id.pop(request.request_id, None)
                    self._services.started_requests.discard(request.request_id)
                continue
            retry_due = self._services.service_retry_is_due(service_key)
            try:
                reset_for_retry = self._services.executor.reset_ambiguous_cursor_commit_for_retry(
                    request.request_id,
                    request,
                )
            except (OSError, RuntimeError, ValueError):
                reset_for_retry = False
            if reset_for_retry:
                if service_key not in self._services.service_ledger.backoffs:
                    self._services.record_service_failure(service_key)
                elif retry_due:
                    self._services.start_request(request, service_key, require_current_epoch=True)
                continue
            try:
                self._services.executor._load_process(request.request_id)
            except FileNotFoundError:
                self._services.started_requests.discard(request.request_id)
                result = self._services.executor.load_result(request.request_id)
            else:
                self._services.started_requests.add(request.request_id)
                continue

            if result is None or result.status == "outcome_unknown":
                continue
            if result.request != request:
                raise ProjectIOProtocolError("cursor commit result does not repeat its exact request identity.")
            if result.status == "completed":
                self.validate_cursor_commit_result(result.evidence)
                consumed = self._services.executor.consume(request.request_id, request)
                if consumed is None:
                    continue
                if consumed.request != request or consumed.status != "completed":
                    raise ProjectIOProtocolError("consumed cursor result differs from its reconciled result.")
                completions[request.project_id] = dict(consumed.evidence)
                unresolved_by_id.pop(request.request_id, None)
                self._services.started_requests.discard(request.request_id)
                self._services.clear_service_failure(service_key)
                continue
            consumed = self._services.executor.consume(request.request_id, request)
            if consumed is not None:
                unresolved_by_id.pop(request.request_id, None)
                self._services.started_requests.discard(request.request_id)
            self._services.record_service_failure(service_key)

        if self._services.can_start(executor_status):
            for project_id, evidence in pending_observations.items():
                identity, binding = bindings_by_project[project_id]
                service_key = self.cursor_commit_service_key(identity, lane, admission_role)
                if not self._services.service_retry_is_due(service_key):
                    continue
                observation_key = self.observation_service_key(identity, lane, admission_role)
                self._services.offer_new_request(
                    identity,
                    "scheduler_cursor_commit",
                    partial(
                        self._prepare_scheduler_cursor_commit_request,
                        binding,
                        registry_revision,
                        evidence["cursor"],
                        evidence["source_revisions"],
                        observation_key,
                        service_key,
                    ),
                    lane,
                    admission_role,
                )

        return completions

    def _prepare_scheduler_cursor_commit_request(
        self,
        binding: ProjectBinding,
        registry_revision: int,
        cursor: Mapping[str, Any],
        source_revisions: Mapping[str, object],
        observation_key: ServiceKey,
        service_key: ServiceKey,
    ) -> None:
        try:
            request = self._services.executor.prepare_scheduler_cursor_commit(
                binding,
                registry_revision,
                cursor=cursor,
                source_revisions=source_revisions,
            )
        except (OSError, RuntimeError, ValueError):
            self._services.record_service_failure(service_key)
            return
        self.empty_observations.pop(observation_key, None)
        self._services.start_request(request, service_key, require_current_epoch=True)

    def scheduler_is_quiescent(self, binding: ProjectBinding, registry_revision: int) -> bool:
        if self._services.scheduler_is_quiescent_hook is not None:
            return self._services.scheduler_is_quiescent_hook(binding, registry_revision)
        if not isinstance(binding, ProjectBinding):
            raise ValueError("binding must be a ProjectBinding value.")
        if type(registry_revision) is not int or registry_revision < 0:
            raise ValueError("registry_revision must be a nonnegative integer.")
        identity = self._services.binding_identity(binding, registry_revision, self._services.observed_executor_epoch)
        return self.scheduler_quiescence_is_current(identity)

    def scheduler_quiescence_is_current(self, identity: ValidationIdentity | None, *, blocking: bool = True) -> bool:
        return self.scheduler_quiescence.is_quiescent(identity, self._services.runtime.working_set, blocking=blocking)

    def observe_idle_job_demand(
        self,
        controller: Any,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        *,
        gpu_capacity: int,
        cpu_capacity: int,
        capacity_key: str,
        deadline: float,
    ) -> tuple[str, str | None]:
        self.idle_job_demand.validate_inputs(
            bindings, registry_revision, gpu_capacity=gpu_capacity, cpu_capacity=cpu_capacity, capacity_key=capacity_key
        )
        census = IdleJobCensus(tuple(bindings), registry_revision, gpu_capacity, cpu_capacity, capacity_key)
        self.idle_job_census_input = census
        if time.monotonic() >= deadline:
            return "unknown", None
        observer = self.idle_executor_observation
        if observer is None:
            observer = IdleExecutorObservation()
            self.idle_executor_observation = observer
            finalize(controller, observer.close)
        evidence = observer.observe(self._services.executor, deadline=deadline)
        if evidence is None or self._services.observed_executor_epoch not in {None, evidence.epoch}:
            return "unknown", None
        demand = self.idle_job_demand.cached_demand(controller, census, evidence.epoch, evidence.unresolved)
        if time.monotonic() >= deadline:
            return "unknown", None
        if demand == "busy":
            return demand, None
        if evidence.envelope != "healthy":
            return "unknown", None
        return demand, evidence.epoch

    @contextmanager
    def idle_executor_guard(
        self,
        expected_epoch: str,
        *,
        deadline: float,
        registry_lock_path: Path,
        pre_executor_check: Callable[[], bool],
    ) -> Iterator[bool]:
        observer = self.idle_executor_observation
        if observer is None:
            yield False
            return
        with observer.guard(
            self._services.executor,
            deadline=deadline,
            registry_lock_path=registry_lock_path,
            pre_executor_check=pre_executor_check,
        ) as evidence:
            yield evidence is not None and evidence.epoch == expected_epoch and evidence.envelope == "healthy"

    def close_idle_job_observation(self) -> None:
        self.disarm_idle_job_guard()
        if self.idle_executor_observation is not None:
            self.idle_executor_observation.close()

    def service_queued_idle_job_demand(
        self,
        controller: Any,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        *,
        capacity: tuple[int, int, str] | None,
    ) -> None:
        census = self.idle_job_census_input
        self.idle_job_census_input = None
        epoch = self._services.observed_executor_epoch
        if (
            census is None
            or not census.bindings
            or epoch is None
            or census.registry_revision != registry_revision
            or capacity != (census.gpu_capacity, census.cpu_capacity, census.capacity_key)
            or frozenset(census.bindings) != frozenset(binding for binding in bindings if binding.enabled)
            or not self.idle_job_demand.needs_probe_service(controller, census, epoch)
        ):
            return
        self.advance_idle_job_demand(
            controller,
            census.bindings,
            census.registry_revision,
            gpu_capacity=census.gpu_capacity,
            cpu_capacity=census.cpu_capacity,
            capacity_key=census.capacity_key,
        )

    def advance_idle_job_demand(
        self,
        controller: Any,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        *,
        gpu_capacity: int,
        cpu_capacity: int,
        capacity_key: str,
    ) -> str:
        with self._services.turn_tracker.admission_turn():
            demand = self.idle_job_demand.advance(
                controller,
                bindings,
                registry_revision,
                gpu_capacity=gpu_capacity,
                cpu_capacity=cpu_capacity,
                capacity_key=capacity_key,
            )
            demand_epoch = self._services.observed_executor_epoch

        if demand == "idle" and (
            demand_epoch is None or demand_epoch != self._services.turn_tracker.final_healthy_executor_epoch
        ):
            return "unknown"
        return demand

    def request_idle_job_guard(self, bindings: tuple[ProjectBinding, ...], registry_revision: int) -> None:
        self.idle_guard_request = (registry_revision, bindings) if bindings else None

    def disarm_idle_job_guard(self, *, clear_census: bool = True) -> None:
        self.idle_guard_request = None
        if clear_census:
            self.idle_job_census_input = None
        self.idle_job_guard.close()

    def register_idle_job_guard_service(
        self, bindings: tuple[ProjectBinding, ...], registry_revision: int, *, can_start: bool
    ) -> None:
        self.idle_guard_dispatch = (registry_revision, bindings, can_start)

    def service_idle_job_guard(self, status: Mapping[str, Any], unresolved: tuple[ProjectIORequest, ...]) -> None:
        dispatch = self.idle_guard_dispatch
        if dispatch is None:
            return
        revision, bindings, can_start = dispatch
        request = self.idle_guard_request
        try:
            enabled = (
                can_start
                and request is not None
                and request == (revision, tuple(binding for binding in bindings if binding.enabled))
                and load_idle_job_config(self._services.runtime).enabled
            )
        except (OSError, RuntimeError, TypeError, ValueError, KeyError):
            enabled = False
        epoch = status.get("executor_epoch")
        guard = self.idle_job_guard
        if guard.checkpoint_mismatch_revision is not None:
            if guard.checkpoint_mismatch_revision == revision:
                self._services.runtime.working_set.request_activation_observations(bindings)
            guard.checkpoint_mismatch_revision = None
        occupied = isinstance(epoch, str) and guard.live(revision, epoch)
        has_capacity = self._services.turn_tracker.admission.has_idle_guard_capacity(already_occupied=occupied)
        if not enabled or not has_capacity:
            guard.close()
        try:
            guard.service(revision, epoch, unresolved)
        except (OSError, RuntimeError, TypeError, ValueError, KeyError):
            guard.close()
            return
        if not enabled or not has_capacity or status.get("envelope") != "healthy" or not guard.needs_start:
            return
        if not isinstance(epoch, str):
            return
        owner = self._services.executor.runtime_id
        root = str(self._services.runtime.root)
        self._services.offer_new_request(
            ValidationIdentity(
                owner,
                epoch,
                IDLE_DECISION_GUARD_PROJECT_ID,
                root,
                IDLE_DECISION_GUARD_PROJECT_ID,
                owner,
                root,
                revision,
            ),
            "idle_decision_guard",
            partial(self._start_idle_job_guard, request, revision),
        )

    def _start_idle_job_guard(self, request: tuple[int, tuple[ProjectBinding, ...]] | None, revision: int) -> None:
        try:
            if (
                request is not None
                and request == self.idle_guard_request
                and load_idle_job_config(self._services.runtime).enabled
            ):
                self.idle_job_guard.start(revision)
        except (OSError, RuntimeError, TypeError, ValueError, KeyError):
            self.idle_job_guard.close()

    @contextmanager
    def authorize_idle_job_guard(
        self, revision: int, epoch: str, digest: str, project_count: int, deadline: float
    ) -> Iterator[bool]:
        if project_count == 0:
            yield True
            return
        with self.idle_job_guard.authorize(
            revision, epoch, digest, project_count, deadline, report_rejection=True
        ) as granted:
            yield granted

    def advance_scheduler_quiescence(self, bindings: Sequence[ProjectBinding], registry_revision: int) -> None:
        if not isinstance(bindings, Sequence) or isinstance(bindings, str | bytes):
            raise ValueError("bindings must be a sequence.")
        if any(not isinstance(binding, ProjectBinding) for binding in bindings):
            raise ValueError("bindings must contain ProjectBinding values.")
        if type(registry_revision) is not int or registry_revision < 0:
            raise ValueError("registry_revision must be a nonnegative integer.")
        status, unresolved = self._services.poll_admission()
        epoch = status.get("executor_epoch")
        if not isinstance(epoch, str) or status.get("envelope") == "unknown":
            return
        self._services.observed_executor_epoch = epoch
        census_dependencies = set(self.ready_index_build_policy.needed) | {
            key[0] for key, evidence in self.observations.items() if evidence.get("outcome") == "candidate"
        }
        working_set = self._services.runtime.working_set
        current = {
            identity: binding
            for binding in bindings
            if binding.enabled
            and working_set.has_current_activation(binding)
            and (identity := self._services.binding_identity(binding, registry_revision, epoch)) is not None
            and identity in self._services.validated
            and identity not in census_dependencies
        }
        rounds = self.scheduler_quiescence
        rounds.reconcile(current, self._services.validated, {request.request_id for request in unresolved}, working_set)
        for request in unresolved:
            if request.operation_kind != "scheduler_quiescence_probe":
                continue
            identity = self._services.request_identity(request)
            key = (identity, "scheduler_quiescence_probe", "scheduler", "quiescence")
            if identity not in current:
                if self._services.executor.resolve_stale_scheduler_quiescence_probe(request.request_id, request):
                    self._services.started_requests.discard(request.request_id)
                    rounds.take_request(identity, request.request_id)
                continue
            result = self._services.executor.consume(request.request_id, request)
            if result is None:
                if request.request_id not in self._services.started_requests and self._services.service_retry_is_due(
                    key
                ):
                    self._services.start_request(request, key)
                continue
            self._services.started_requests.discard(request.request_id)
            round_state = rounds.take_request(identity, request.request_id)
            if result.request != request:
                raise ProjectIOProtocolError("scheduler quiescence result differs from its exact request.")
            if round_state is None:
                continue
            if result.status != "completed":
                self._services.record_service_failure(key)
                continue
            self._services.clear_service_failure(key)
            round_state.apply_evidence(result.evidence, request, working_set, self._services.monotonic)
        for identity, binding in current.items():
            round_state = rounds.round_for(identity)
            key = (identity, "scheduler_quiescence_probe", "scheduler", "quiescence")
            if round_state is not None and (
                round_state.is_quiescent or round_state.retry_at > self._services.monotonic()
            ):
                continue
            if not self._services.service_retry_is_due(key):
                continue
            self._services.offer_new_request(
                identity,
                "scheduler_quiescence_probe",
                partial(
                    self._prepare_scheduler_quiescence_probe, identity, binding, registry_revision, round_state, key
                ),
            )

    def _prepare_scheduler_quiescence_probe(
        self,
        identity: ValidationIdentity,
        binding: ProjectBinding,
        registry_revision: int,
        round_state: SchedulerQuiescenceRound | None,
        key: ServiceKey,
    ) -> None:
        if self.scheduler_quiescence.round_for(identity) is not round_state:
            return
        state = (
            encode_probe_session(PrimaryProbeSession(), binding.project_id, "gpu")
            if round_state is None
            else round_state.probe_state
        )
        try:
            request = self._services.executor.prepare_scheduler_quiescence_probe(
                binding, registry_revision, probe_state=state
            )
        except (OSError, RuntimeError, ValueError):
            self._services.record_service_failure(key)
            return
        self.scheduler_quiescence.track_request(
            request, identity, round_state, binding, self._services.runtime.working_set
        )
        self._services.start_request(request, key)

    def _utc_now_dt(self) -> datetime:
        raw = self._services.utc_clock()
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)

    @staticmethod
    def _proof_from_witness(lane: str, witness: Mapping[str, Any]) -> PrimaryEmptinessProof | None:
        raw_usage = witness.get("limit_blocked_group_usage") or {}
        if not isinstance(raw_usage, Mapping):
            return None
        usage_items = tuple(sorted((str(k), int(v)) for k, v in raw_usage.items()))
        if witness.get("scheduling_model") == "ranked_queue_v1":
            idx_rev = witness.get("index_revision")
            reb_gen = witness.get("rebuild_generation")
            own_rev = witness.get("owners_revision")
            own_dig = witness.get("owners_digest")
            grp_dig = witness.get("groups_digest")
            if (
                type(idx_rev) is not int
                or idx_rev < 0
                or type(reb_gen) is not int
                or reb_gen < 0
                or type(own_rev) is not int
                or own_rev < 0
                or not isinstance(own_dig, str)
                or not isinstance(grp_dig, str)
            ):
                return None
            return PrimaryEmptinessProof(
                lane=lane,
                activation_epoch=witness.get("activation_epoch"),
                activation_sequence=witness.get("activation_sequence"),
                shared_revision=0,
                home_revision=0,
                min_aggregation_needed=witness.get("min_aggregation_needed"),
                min_exceeded_visible_needed=witness.get("min_exceeded_visible_needed"),
                limit_blocked_group_usage=usage_items,
                earliest_offer_deadline_utc=witness.get("earliest_offer_deadline_utc"),
                scheduling_model="ranked_queue_v1",
                ranked_witness=(
                    ("index_revision", idx_rev),
                    ("rebuild_generation", reb_gen),
                    ("owners_revision", own_rev),
                    ("owners_digest", own_dig),
                    ("groups_digest", grp_dig),
                ),
            )
        revisions = witness.get("primary_lane_revisions")
        if not isinstance(revisions, Mapping):
            return None
        shared_rev = revisions.get("shared")
        home_rev = revisions.get("home")
        if type(shared_rev) is not int or shared_rev < 0 or type(home_rev) is not int or home_rev < 0:
            return None
        return PrimaryEmptinessProof(
            lane=lane,
            activation_epoch=witness.get("activation_epoch"),
            activation_sequence=witness.get("activation_sequence"),
            shared_revision=shared_rev,
            home_revision=home_rev,
            min_aggregation_needed=witness.get("min_aggregation_needed"),
            min_exceeded_visible_needed=witness.get("min_exceeded_visible_needed"),
            limit_blocked_group_usage=usage_items,
            earliest_offer_deadline_utc=witness.get("earliest_offer_deadline_utc"),
        )

    def inspect_dormant_emptiness_proofs(
        self,
        dormant_bindings: Sequence[ProjectBinding],
        registry_revision: int,
        *,
        lane: str,
        visible_capacity: int,
        free_capacity: int,
    ) -> tuple[bool, list[ProjectBinding]]:
        if not dormant_bindings:
            return True, []
        status = self._services.executor.status_view()
        executor_epoch = status.get("executor_epoch")
        if status.get("envelope") == "unknown" or not isinstance(executor_epoch, str):
            return False, []
        _, usage = self.primary_capacity_snapshot()
        now_utc = self._utc_now_dt()
        invalidated: list[ProjectBinding] = []
        for binding in dormant_bindings:
            identity = self._services.binding_identity(binding, registry_revision, executor_epoch)
            if identity is None:
                invalidated.append(binding)
                continue
            proof = self.primary_emptiness_proofs.get((identity, lane))
            if proof is None or not proof.is_locally_valid(
                visible_capacity=visible_capacity,
                free_capacity=free_capacity,
                group_gpu_usage=usage.get(binding.project_id, {}),
                now_utc=now_utc,
            ):
                self.primary_emptiness_proofs.pop((identity, lane), None)
                invalidated.append(binding)
        return not invalidated, invalidated

    def has_valid_dormant_emptiness_proofs(
        self,
        dormant_bindings: Sequence[ProjectBinding],
        registry_revision: int,
        *,
        lane: str,
        visible_capacity: int,
        free_capacity: int,
    ) -> bool:
        all_valid, _ = self.inspect_dormant_emptiness_proofs(
            dormant_bindings,
            registry_revision,
            lane=lane,
            visible_capacity=visible_capacity,
            free_capacity=free_capacity,
        )
        return all_valid

    def _prepare_primary_emptiness_verify(
        self,
        anchor_binding: ProjectBinding,
        revision: int,
        lane: str,
        round_id: str,
        targets: list[dict[str, Any]],
        service_key: ServiceKey,
    ) -> None:
        current_verify = self.primary_verify_round_ids.get(lane)
        if current_verify is None or current_verify[0] != round_id:
            return
        try:
            request = self._services.executor.prepare_scheduler_verify_primary_emptiness(
                anchor_binding,
                revision,
                lane=lane,
                round_id=round_id,
                targets=targets,
            )
        except (OSError, RuntimeError, ValueError):
            self._services.record_service_failure(service_key)
            return
        self._services.start_request(request, service_key)

    def issue_borrow_admission(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        *,
        lane: str,
        visible_capacity: int,
        free_capacity: int,
    ) -> BorrowAdmissionGrant | None:
        if lane not in {"gpu", "cpu"}:
            raise ValueError("lane must be 'gpu' or 'cpu'.")
        if type(registry_revision) is not int or registry_revision < 0:
            raise ValueError("registry_revision must be a nonnegative integer.")
        if (
            type(visible_capacity) is not int
            or type(free_capacity) is not int
            or not 0 <= free_capacity <= visible_capacity <= 4096
        ):
            raise ValueError("primary probe capacities are invalid.")
        status, unresolved = self._services.poll_admission()
        executor_epoch = status.get("executor_epoch")
        if status.get("envelope") == "unknown" or not isinstance(executor_epoch, str):
            self.invalidate_borrow_admission(lane)
            return None
        current_revision, registry_bindings = self._services.runtime.load_registry_snapshot()
        if current_revision != registry_revision:
            self.invalidate_borrow_admission(lane)
            return None
        enabled = [binding for binding in registry_bindings if binding.enabled]
        supplied = list(bindings)
        if len(supplied) != len(enabled) or set(supplied) != set(enabled):
            self.invalidate_borrow_admission(lane)
            return None
        local_digest, usage = self.primary_capacity_snapshot()
        now_utc = self._utc_now_dt()
        current: dict[ValidationIdentity, ProjectBinding] = {}
        valid_proofs: dict[ValidationIdentity, PrimaryEmptinessProof] = {}
        for binding in supplied:
            identity = self._services.binding_identity(binding, registry_revision, executor_epoch)
            if identity is None:
                self.invalidate_borrow_admission(lane)
                return None
            proof = self.primary_emptiness_proofs.get((identity, lane))
            if proof is not None and proof.is_locally_valid(
                visible_capacity=visible_capacity,
                free_capacity=free_capacity,
                group_gpu_usage=usage.get(binding.project_id, {}),
                now_utc=now_utc,
            ):
                valid_proofs[identity] = proof
            else:
                self.primary_emptiness_proofs.pop((identity, lane), None)
            if identity not in self._services.validated and identity not in valid_proofs:
                self.invalidate_borrow_admission(lane)
                return None
            current[identity] = binding
        identities = frozenset(current)
        if not identities:
            self.invalidate_borrow_admission(lane)
            return None
        digest = hashlib.sha256(f"{local_digest}:{visible_capacity}:{free_capacity}".encode()).hexdigest()

        if len(valid_proofs) == len(identities):
            verify_entry = self.primary_verify_round_ids.get(lane)
            if verify_entry is None or verify_entry[1] != identities or verify_entry[2] != digest:
                verify_round_id = uuid.uuid4().hex
                self.primary_verify_round_ids[lane] = (verify_round_id, identities, digest)
            else:
                verify_round_id = verify_entry[0]
            anchor_identity, anchor_binding = sorted(current.items(), key=lambda item: item[1].project_id)[0]
            verify_key = (anchor_identity, "scheduler_verify_primary_emptiness", lane, "primary")
            verify_in_flight = False
            for request in unresolved:
                if request.operation_kind == "scheduler_primary_probe" and request.parameters["lane"] == lane:
                    if self._services.executor.resolve_stale_primary_probe(request.request_id, request):
                        self._services.started_requests.discard(request.request_id)
                    continue
                if request.operation_kind != "scheduler_verify_primary_emptiness" or request.parameters["lane"] != lane:
                    continue
                result = self._services.executor.consume(request.request_id, request)
                if result is None:
                    if request.parameters["round_id"] == verify_round_id:
                        verify_in_flight = True
                        if (
                            request.request_id not in self._services.started_requests
                            and self._services.service_retry_is_due(verify_key)
                        ):
                            self._services.start_request(request, verify_key)
                    else:
                        if self._services.executor.resolve_stale_primary_emptiness_verify(request.request_id, request):
                            self._services.started_requests.discard(request.request_id)
                        else:
                            verify_in_flight = True
                    continue
                self._services.started_requests.discard(request.request_id)
                if result.request != request:
                    raise ProjectIOProtocolError("primary emptiness verify result differs from its exact request.")
                if request.parameters["round_id"] != verify_round_id:
                    continue
                if result.status != "completed":
                    self._services.record_service_failure(verify_key)
                    continue
                self._services.clear_service_failure(verify_key)
                stale_ids = set(result.evidence["stale_project_ids"])
                verified_ids = set(result.evidence["verified_project_ids"])
                expected_ids = {binding.project_id for binding in current.values()}
                if stale_ids or verified_ids != expected_ids:
                    for identity_item, binding_item in current.items():
                        if binding_item.project_id in stale_ids or binding_item.project_id not in verified_ids:
                            self.primary_emptiness_proofs.pop((identity_item, lane), None)
                    self.primary_verify_round_ids.pop(lane, None)
                    return None
                if self.primary_capacity_snapshot()[0] != local_digest:
                    self.primary_verify_round_ids.pop(lane, None)
                    return None
                self.primary_verify_round_ids.pop(lane, None)
                grant = BorrowAdmissionGrant(
                    runtime_id=self._services.executor.runtime_id,
                    executor_epoch=executor_epoch,
                    registry_revision=registry_revision,
                    lane=lane,
                    identities=identities,
                    capacity_digest=local_digest,
                )
                self.borrow_grants[lane] = grant
                return grant
            if not verify_in_flight and self._services.service_retry_is_due(verify_key):
                targets = []
                for identity, binding in sorted(current.items(), key=lambda item: item[1].project_id):
                    proof = valid_proofs[identity]
                    if proof.scheduling_model == "ranked_queue_v1" and proof.ranked_witness is not None:
                        rw = dict(proof.ranked_witness)
                        targets.append(
                            {
                                "scheduling_model": "ranked_queue_v1",
                                "project_id": binding.project_id,
                                "shared_root": str(binding.shared_root),
                                "machine_name": binding.machine_name,
                                "index_revision": rw["index_revision"],
                                "rebuild_generation": rw["rebuild_generation"],
                                "owners_revision": rw["owners_revision"],
                                "owners_digest": rw["owners_digest"],
                                "groups_digest": rw["groups_digest"],
                                "activation_epoch": proof.activation_epoch,
                                "activation_sequence": proof.activation_sequence,
                            }
                        )
                    else:
                        targets.append(
                            {
                                "project_id": binding.project_id,
                                "shared_root": str(binding.shared_root),
                                "machine_name": binding.machine_name,
                                "activation_epoch": proof.activation_epoch,
                                "activation_sequence": proof.activation_sequence,
                                "shared_revision": proof.shared_revision,
                                "home_revision": proof.home_revision,
                            }
                        )
                self._services.offer_new_request(
                    anchor_identity,
                    "scheduler_verify_primary_emptiness",
                    partial(
                        self._prepare_primary_emptiness_verify,
                        anchor_binding,
                        registry_revision,
                        lane,
                        verify_round_id,
                        targets,
                        verify_key,
                    ),
                    lane,
                    "primary",
                )
            return None

        self.primary_verify_round_ids.pop(lane, None)
        for request in unresolved:
            if request.operation_kind == "scheduler_verify_primary_emptiness" and request.parameters["lane"] == lane:
                if self._services.executor.resolve_stale_primary_emptiness_verify(request.request_id, request):
                    self._services.started_requests.discard(request.request_id)
        round_state = self.primary_rounds.get(lane)
        if round_state is None or round_state.identities != identities or round_state.capacity_digest != digest:
            round_state = PrimaryProbeRound(uuid.uuid4().hex, identities, digest, {}, set(), set())
            self.primary_rounds[lane] = round_state

        for request in unresolved:
            if request.operation_kind != "scheduler_primary_probe" or request.parameters["lane"] != lane:
                continue
            result = self._services.executor.consume(request.request_id, request)
            identity = self._services.request_identity(request)
            key = (identity, "scheduler_primary_probe", lane, "primary")
            if result is None:
                if request.request_id not in self._services.started_requests and self._services.service_retry_is_due(
                    key
                ):
                    self._services.start_request(request, key)
                continue
            self._services.started_requests.discard(request.request_id)
            if result.request != request:
                raise ProjectIOProtocolError("primary probe result differs from its exact request.")
            if (
                identity not in current
                or request.parameters["round_id"] != round_state.round_id
                or request.parameters["capacity_digest"] != digest
                or request.parameters["phase"] != round_state.phase
            ):
                continue
            if result.status != "completed":
                self._services.record_service_failure(key)
                continue
            self._services.clear_service_failure(key)
            round_state.states[identity] = copy_json_data(result.evidence["probe_state"])
            if result.evidence["demand"] == "no_primary_demand":
                witness = result.evidence.get("emptiness_witness")
                if round_state.phase == "verify" and isinstance(witness, Mapping):
                    parsed_proof = self._proof_from_witness(lane, witness)
                    if parsed_proof is not None:
                        self.primary_emptiness_proofs[(identity, lane)] = parsed_proof
                target = round_state.scanned if round_state.phase == "scan" else round_state.verified
                target.add(identity)
            else:
                self.primary_emptiness_proofs.pop((identity, lane), None)
                round_state.scanned.discard(identity)
                round_state.verified.discard(identity)
                if round_state.phase == "verify":
                    round_state.phase = "scan"
                    round_state.verified.clear()
        if round_state.scanned == identities and round_state.phase == "scan":
            round_state.phase = "verify"
        if round_state.verified != identities:
            completed = round_state.scanned if round_state.phase == "scan" else round_state.verified
            for identity, binding in current.items():
                key = (identity, "scheduler_primary_probe", lane, "primary")
                if identity in completed or not self._services.service_retry_is_due(key):
                    continue
                state = round_state.states.get(
                    identity, encode_probe_session(PrimaryProbeSession(), binding.project_id, lane)
                )
                self._services.offer_new_request(
                    identity,
                    "scheduler_primary_probe",
                    partial(
                        self._prepare_primary_probe,
                        binding,
                        registry_revision,
                        lane,
                        round_state,
                        visible_capacity,
                        free_capacity,
                        usage.get(binding.project_id, {}),
                        state,
                        key,
                    ),
                    lane,
                    "primary",
                )
            return None
        if self.primary_capacity_snapshot()[0] != local_digest:
            self.primary_rounds.pop(lane, None)
            return None
        grant = BorrowAdmissionGrant(
            runtime_id=self._services.executor.runtime_id,
            executor_epoch=executor_epoch,
            registry_revision=registry_revision,
            lane=lane,
            identities=identities,
            capacity_digest=local_digest,
        )
        self.borrow_grants[lane] = grant
        self.primary_rounds.pop(lane, None)
        return grant

    def primary_capacity_snapshot(self) -> tuple[str, dict[str, dict[str, int]]]:
        snapshot, policy = snapshot_with_cpu_policy(self._services.runtime.root)
        records = sorted(snapshot.reservations, key=lambda record: record["reservation_id"])
        encoded = json.dumps(
            {"reservations": records, "cpu_capacity": policy.capacity}, sort_keys=True, separators=(",", ":")
        )
        usage: dict[str, dict[str, int]] = {}
        for record in records:
            project, group = record.get("project_id"), record.get("group_name")
            if isinstance(project, str) and isinstance(group, str):
                groups = usage.setdefault(project, {})
                groups[group] = groups.get(group, 0) + len(record.get("gpu_ids") or [])
        return hashlib.sha256(encoded.encode()).hexdigest(), usage

    def invalidate_borrow_admission(self, lane: str) -> None:
        if lane not in {"gpu", "cpu"}:
            raise ValueError("lane must be 'gpu' or 'cpu'.")
        self.primary_rounds.pop(lane, None)
        self.primary_verify_round_ids.pop(lane, None)
        self.borrow_grants.pop(lane, None)
        _, unresolved = self._services.poll_admission()
        for request in unresolved:
            if request.operation_kind == "scheduler_primary_probe" and request.parameters["lane"] == lane:
                if self._services.executor.resolve_stale_primary_probe(request.request_id, request):
                    self._services.started_requests.discard(request.request_id)
            elif request.operation_kind == "scheduler_verify_primary_emptiness" and request.parameters["lane"] == lane:
                if self._services.executor.resolve_stale_primary_emptiness_verify(request.request_id, request):
                    self._services.started_requests.discard(request.request_id)

    def _prepare_primary_probe(
        self,
        binding: ProjectBinding,
        revision: int,
        lane: str,
        round_state: PrimaryProbeRound,
        visible: int,
        free: int,
        usage: Mapping[str, int],
        state: Mapping[str, Any],
        service_key: ServiceKey,
    ) -> None:
        if self.primary_rounds.get(lane) is not round_state:
            return
        try:
            request = self._services.executor.prepare_scheduler_primary_probe(
                binding,
                revision,
                lane=lane,
                round_id=round_state.round_id,
                phase=round_state.phase,
                capacity_digest=round_state.capacity_digest,
                visible_capacity=visible,
                free_capacity=free,
                group_gpu_usage=usage,
                probe_state=state,
            )
        except (OSError, RuntimeError, ValueError):
            self._services.record_service_failure(service_key)
            return
        self._services.start_request(request, service_key)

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
        """Reconcile durable claims before reserving offers for current observations."""
        if not isinstance(bindings, Sequence) or isinstance(bindings, str | bytes):
            raise ValueError("bindings must be a sequence.")
        if any(not isinstance(binding, ProjectBinding) for binding in bindings):
            raise ValueError("bindings must contain ProjectBinding values.")
        if type(registry_revision) is not int or registry_revision < 0:
            raise ValueError("registry_revision must be a nonnegative integer.")
        if not isinstance(lane, str) or lane not in {"gpu", "cpu"}:
            raise ValueError("lane must be 'gpu' or 'cpu'.")
        if not isinstance(admission_role, str) or admission_role not in {"primary", "borrow"}:
            raise ValueError("admission_role must be 'primary' or 'borrow'.")
        if not isinstance(observations, Mapping):
            raise ValueError("observations must be a mapping.")
        if not isinstance(available_gpu_ids, Sequence) or isinstance(available_gpu_ids, str | bytes):
            raise ValueError("available_gpu_ids must be a sequence of unique nonnegative integers.")
        gpu_ids = list(available_gpu_ids)
        if any(type(gpu_id) is not int or gpu_id < 0 for gpu_id in gpu_ids) or len(set(gpu_ids)) != len(gpu_ids):
            raise ValueError("available_gpu_ids must be a sequence of unique nonnegative integers.")
        if type(available_cpu_slots) is not int or available_cpu_slots < 0:
            raise ValueError("available_cpu_slots must be a nonnegative integer.")

        candidate_intent_count = 0
        for project_id, evidence in observations.items():
            if not isinstance(project_id, str) or not project_id or not isinstance(evidence, Mapping):
                raise ValueError("observations must map project IDs to evidence objects.")
            is_ranked_obs = evidence.get("scheduling_model") == "ranked_queue_v1"
            if is_ranked_obs:
                ranked_obs_keys = {
                    "scheduling_model",
                    "outcome",
                    "reason",
                    "source_revisions",
                    "candidate",
                    "cursor",
                    "continuation",
                    "witness",
                }
                if set(evidence) != ranked_obs_keys:
                    raise ValueError("ranked scheduler observation evidence has missing or unknown fields.")
                if not isinstance(evidence["reason"], str) or evidence["reason"] not in {
                    "candidate_ready",
                    "no_candidate",
                    "ready_v3_dirty",
                    "ready_index_inactive",
                    "no_free_capacity",
                    "candidate_unresolved",
                    "slice_exhausted",
                }:
                    raise ValueError("scheduler observation reason is invalid.")
                if not isinstance(evidence["source_revisions"], Mapping):
                    raise ValueError("scheduler observation source_revisions must be a mapping.")
                if evidence["cursor"] is not None:
                    raise ValueError("ranked scheduler observation cursor must be null.")
            else:
                if set(evidence) != {"outcome", "reason", "source_revisions", "candidate", "cursor"}:
                    raise ValueError("scheduler observation evidence has missing or unknown fields.")
                if not isinstance(evidence["reason"], str) or evidence["reason"] not in {
                    "candidate_ready",
                    "no_candidate",
                    "ready_index_inactive",
                    "candidate_unresolved",
                    "dependency_not_ready",
                    "placement_rejected",
                    "admission_role_mismatch",
                    "borrow_admission_unavailable",
                    "slice_exhausted",
                }:
                    raise ValueError("scheduler observation reason is invalid.")
                if not isinstance(evidence["source_revisions"], Mapping):
                    raise ValueError("scheduler observation source_revisions must be a mapping.")
                cursor = evidence["cursor"]
                if not isinstance(cursor, Mapping) or cursor.get("namespace") != (
                    f"scheduler-{project_id}-{admission_role}-{lane}"
                ):
                    raise ValueError("scheduler observation cursor does not match its project, role, and lane.")
                if set(cursor) != {"namespace", "routes"} or not isinstance(cursor["routes"], Mapping):
                    raise ValueError("scheduler observation cursor is malformed.")
                if set(cursor["routes"]) != {"home", "shared"}:
                    raise ValueError("scheduler observation cursor routes are malformed.")
                for scope, route in cursor["routes"].items():
                    if not isinstance(route, Mapping) or set(route) != {"observed", "next"}:
                        raise ValueError("scheduler observation cursor route is malformed.")
                    validate_ready_cursor_transition(route["observed"], route["next"], f"cursor.routes.{scope}")
            if not isinstance(evidence["outcome"], str) or evidence["outcome"] not in {"candidate", "none"}:
                raise ValueError("scheduler observation outcome is invalid.")
            candidate = evidence["candidate"]
            if evidence["outcome"] == "candidate":
                candidate_intent_count += 1
                if candidate_intent_count > self._services.max_retained_intents:
                    raise ValueError("observations exceed the per-pass candidate limit.")
                if not isinstance(candidate, Mapping):
                    raise ValueError("candidate observation must contain a candidate object.")
                if is_ranked_obs:
                    if candidate.get("scheduling_model") != "ranked_queue_v1":
                        raise ValueError(
                            "ranked observation candidate must declare scheduling_model='ranked_queue_v1'."
                        )
                else:
                    candidate_fields = {
                        "task_id",
                        "task_revision",
                        "ready_identity",
                        "ready_generation",
                        "ready_scope",
                        "ready_revision",
                        "catalog_revision",
                        "catalog_page",
                        "partition",
                        "marker_name",
                        "home_machine",
                        "attempt_number",
                        "attempt_id",
                        "fencing_token",
                        "lane",
                        "requested_gpus",
                        "requested_cpus",
                        "admission_role",
                        "group_name",
                        "group_revision",
                        "group_dispatch_epoch",
                        "group_worker_set_epoch",
                        "worker_state_epoch",
                        "worker_scheduling_role",
                        "gpu_limit_gpus",
                    }
                    if set(candidate) != candidate_fields:
                        raise ValueError("scheduler candidate has missing or unknown fields.")
                if candidate.get("lane") != lane or candidate.get("admission_role") != admission_role:
                    raise ValueError("candidate lane and admission role must match the claim request.")
                if type(candidate.get("requested_gpus")) is not int or type(candidate.get("requested_cpus")) is not int:
                    raise ValueError("candidate resource counts must be integers.")
                if candidate["requested_gpus"] < 0 or candidate["requested_cpus"] < 0:
                    raise ValueError("candidate resource counts must be nonnegative.")
                if (lane == "gpu" and candidate["requested_cpus"] != 0) or (
                    lane == "cpu" and candidate["requested_gpus"] != 0
                ):
                    raise ValueError("candidate resource counts do not match its lane.")
                if not isinstance(candidate.get("task_id"), str) or not isinstance(candidate.get("attempt_id"), str):
                    raise ValueError("candidate task identity is invalid.")
                if type(candidate.get("attempt_number")) is not int or candidate["attempt_number"] < 1:
                    raise ValueError("candidate attempt_number must be positive.")
                if type(candidate.get("fencing_token")) is not int or candidate["fencing_token"] < 1:
                    raise ValueError("candidate fencing_token must be positive.")
                if not is_ranked_obs:
                    ready_scope = candidate.get("ready_scope")
                    if not isinstance(ready_scope, str) or ready_scope not in {"home", "shared"}:
                        raise ValueError("candidate ready_scope is invalid.")
                    route = cursor["routes"].get(ready_scope)
                    if not isinstance(route, Mapping):
                        raise ValueError("candidate ready_scope is invalid.")
                    next_position = route["next"]
                    if (
                        next_position["catalog_page"] != candidate.get("catalog_page")
                        or next_position["partition"] != candidate.get("partition")
                        or next_position["after_name"] != candidate.get("marker_name")
                        or next_position["revision"] <= route["observed"]["revision"]
                    ):
                        raise ValueError("candidate does not match the observed cursor advance.")
                if evidence["reason"] != "candidate_ready":
                    raise ValueError("candidate observation must use candidate_ready reason.")
            elif candidate is not None:
                raise ValueError("empty scheduler observation cannot contain a candidate.")
            elif evidence["reason"] == "candidate_ready":
                raise ValueError("empty scheduler observation cannot use candidate_ready reason.")

        executor_status, unresolved = self._services.poll_admission()
        executor_epoch = executor_status["executor_epoch"]
        if executor_status["envelope"] == "unknown" or not isinstance(executor_epoch, str):
            self._services.observed_executor_epoch = None
            return {}
        self._services.observed_executor_epoch = executor_epoch

        current_bindings: dict[ValidationIdentity, ProjectBinding] = {}
        for binding in bindings:
            identity = self._services.binding_identity(binding, registry_revision, executor_epoch)
            if identity is None or identity in current_bindings:
                continue
            if binding.enabled is not True or identity not in self._services.validated:
                continue
            current_bindings[identity] = binding
        current_identities = set(current_bindings)
        self._recover_unprepared_claim_offers()
        borrow_admission_valid = admission_role != "borrow"
        if admission_role == "borrow" and isinstance(borrow_admission, BorrowAdmissionGrant):
            current_revision, registry_bindings = self._services.runtime.load_registry_snapshot()
            enabled = {binding for binding in registry_bindings if binding.enabled}
            enabled_identities_raw = [
                self._services.binding_identity(binding, registry_revision, executor_epoch) for binding in enabled
            ]
            enabled_identities = (
                frozenset(identity for identity in enabled_identities_raw if identity is not None)
                if all(identity is not None for identity in enabled_identities_raw)
                else frozenset()
            )
            borrow_admission_valid = (
                self.borrow_grants.get(lane) is borrow_admission
                and borrow_admission.runtime_id == self._services.executor.runtime_id
                and borrow_admission.executor_epoch == executor_epoch
                and borrow_admission.registry_revision == registry_revision == current_revision
                and borrow_admission.lane == lane
                and bool(enabled_identities)
                and borrow_admission.identities == enabled_identities
                and current_identities <= borrow_admission.identities
                and set(bindings) <= enabled
            )

        self._services.started_requests.intersection_update(request.request_id for request in unresolved)
        processed_projects: set[str] = set()
        completions: dict[str, Mapping[str, Any]] = {}

        for request in unresolved:
            if request.operation_kind != "scheduler_claim":
                continue
            parameters = request.parameters
            if parameters["lane"] != lane or parameters["admission_role"] != admission_role:
                continue
            identity = self._services.request_identity(request)
            binding = current_bindings.get(identity)
            expected_namespace = f"scheduler-{request.project_id}-{admission_role}-{lane}"
            candidate = parameters["candidate"]
            is_ranked_candidate = candidate.get("scheduling_model") == "ranked_queue_v1"
            cursor_matches = (
                parameters["cursor"] is None
                if is_ranked_candidate
                else (
                    isinstance(parameters["cursor"], Mapping)
                    and parameters["cursor"].get("namespace") == expected_namespace
                )
            )
            if not cursor_matches or candidate["lane"] != lane or candidate["admission_role"] != admission_role:
                continue
            processed_projects.add(request.project_id)
            service_key = self.claim_service_key(identity, lane, admission_role)
            retry_due = self._services.service_retry_is_due(service_key)
            try:
                reset_for_retry = self._services.executor.reset_ambiguous_claim_for_retry(request.request_id, request)
            except (OSError, RuntimeError, ValueError):
                reset_for_retry = False
            if reset_for_retry:
                if service_key not in self._services.service_ledger.backoffs:
                    self._services.record_service_failure(service_key)
                elif retry_due:
                    self._start_claim_request(request, service_key, reconcile_only=binding is None)
                continue
            try:
                self._services.executor._load_process(request.request_id)
            except FileNotFoundError:
                was_started = request.request_id in self._services.started_requests
                self._services.started_requests.discard(request.request_id)
                result = self._services.executor.load_result(request.request_id)
                if result is None:
                    if was_started or service_key not in self._services.service_ledger.backoffs:
                        self._services.record_service_failure(service_key)
                    if self._services.can_start(executor_status) and self._services.service_retry_is_due(service_key):
                        self._start_claim_request(request, service_key, reconcile_only=binding is None)
                    continue
            else:
                self._services.started_requests.add(request.request_id)
                continue

            if result.request != request:
                raise ProjectIOProtocolError("consumed result does not repeat its exact request identity.")
            if result.status == "fenced":
                try:
                    offer_identity = self.offer_identity(request)
                    release_executor_offer(self._services.runtime.root, offer_identity, "claim_fenced_before_mutation")
                    if classify_executor_offer(self._services.runtime.root, offer_identity) != "matching_released":
                        continue
                except (OSError, RuntimeError, ValueError):
                    continue
                consumed = self._services.executor.consume(request.request_id, request)
                if consumed is None:
                    continue
                self._services.started_requests.discard(request.request_id)
                self._services.record_service_failure(service_key)
                continue
            if result.status != "completed":
                continue

            try:
                offer_identity = self.offer_identity(request)
                outcome = result.evidence["outcome"]
                if outcome == "claimed":
                    attempt_id = result.evidence["attempt_id"]
                    fencing_token = result.evidence["fencing_token"]
                    attach_executor_offer(self._services.runtime.root, offer_identity, attempt_id, fencing_token)
                    if classify_executor_offer(self._services.runtime.root, offer_identity) != "matching_active":
                        continue
                    self._trust_reservation(offer_identity)
                elif outcome == "no_claim":
                    release_executor_offer(self._services.runtime.root, offer_identity)
                    if classify_executor_offer(self._services.runtime.root, offer_identity) != "matching_released":
                        continue
                else:
                    continue
            except (OSError, RuntimeError, ValueError):
                continue

            consumed = self._services.executor.consume(request.request_id, request)
            if consumed is None:
                continue
            if consumed.request != request or consumed.status != "completed":
                raise ProjectIOProtocolError("consumed result differs from the reconciled claim result.")
            self._services.started_requests.discard(request.request_id)
            if consumed.status == "completed":
                self._services.clear_service_failure(service_key)
            else:
                self._services.record_service_failure(service_key)
            if binding is not None:
                completions[binding.project_id] = dict(consumed.evidence)

        if not self._services.can_start(executor_status):
            return completions

        pending_projects = self._advance_pending_claim_offers(current_bindings, lane, admission_role)
        batch_budget = ClaimBatchBudget(available_cpu_slots)
        for identity, binding in current_bindings.items():
            if (
                binding.project_id in processed_projects
                or binding.project_id in completions
                or binding.project_id in pending_projects
            ):
                continue
            evidence = observations.get(binding.project_id)
            if not isinstance(evidence, Mapping) or evidence["outcome"] != "candidate":
                continue
            observation_key = self.observation_service_key(identity, lane, admission_role)
            if self.observations.get(observation_key) != evidence:
                continue
            if admission_role == "borrow" and not borrow_admission_valid:
                continue
            candidate = evidence["candidate"]
            cursor = evidence["cursor"]
            if candidate["lane"] != lane or candidate["admission_role"] != admission_role:
                continue
            requested_gpus = candidate["requested_gpus"]
            requested_cpus = candidate["requested_cpus"]
            if lane == "gpu":
                if requested_gpus < 1 or len(gpu_ids) < requested_gpus:
                    self.observations.pop(observation_key, None)
                    continue
            else:
                if requested_cpus < 1 or available_cpu_slots < requested_cpus:
                    self.observations.pop(observation_key, None)
                    continue

            service_key = self.claim_service_key(identity, lane, admission_role)
            if not self._services.service_retry_is_due(service_key):
                continue
            if admission_role == "borrow":
                self._prepare_scheduler_claim_request(
                    identity,
                    binding,
                    candidate,
                    cursor,
                    evidence,
                    lane,
                    admission_role,
                    list(gpu_ids),
                    batch_budget,
                    registry_revision,
                    observation_key,
                    service_key,
                    borrow_admission,
                    defer_request=True,
                )
                continue
            self._services.offer_new_request(
                identity,
                "scheduler_claim",
                partial(
                    self._prepare_scheduler_claim_request,
                    identity,
                    binding,
                    candidate,
                    cursor,
                    evidence,
                    lane,
                    admission_role,
                    list(gpu_ids),
                    batch_budget,
                    registry_revision,
                    observation_key,
                    service_key,
                    borrow_admission,
                ),
                lane,
                admission_role,
                candidate["attempt_id"],
            )

        return completions

    def _prepare_scheduler_claim_request(
        self,
        identity: ValidationIdentity,
        binding: ProjectBinding,
        candidate: Mapping[str, Any],
        cursor: Mapping[str, Any] | None,
        evidence: Mapping[str, Any],
        lane: str,
        admission_role: str,
        allowed_gpu_ids: list[int],
        batch_budget: ClaimBatchBudget,
        registry_revision: int,
        observation_key: ServiceKey,
        service_key: ServiceKey,
        borrow_admission: BorrowAdmissionGrant | None,
        *,
        defer_request: bool = False,
    ) -> None:
        if defer_request and (
            len(self.pending_claim_offers) >= 4
            or any(
                pending.identity.request_owner == identity.request_owner
                for pending in self.pending_claim_offers.values()
            )
        ):
            return
        if admission_role == "borrow":
            current_revision, current_bindings = self._services.runtime.load_registry_snapshot()
            if (
                borrow_admission is None
                or self.borrow_grants.get(lane) is not borrow_admission
                or self.primary_capacity_snapshot()[0] != borrow_admission.capacity_digest
                or current_revision != borrow_admission.registry_revision
                or frozenset(
                    self._services.binding_identity(item, current_revision, borrow_admission.executor_epoch)
                    for item in current_bindings
                    if item.enabled
                )
                != borrow_admission.identities
            ):
                return
            self.borrow_grants.pop(lane, None)
            self.primary_rounds.pop(lane, None)
        requested_gpus = candidate["requested_gpus"]
        requested_cpus = candidate["requested_cpus"]
        if lane == "gpu":
            try:
                reserved_gpu_ids = reservation_snapshot(self._services.runtime.root).reserved_gpu_ids
            except (OSError, RuntimeError, ValueError):
                self._services.record_service_failure(service_key)
                return
            selected_gpu_ids = [gpu_id for gpu_id in allowed_gpu_ids if gpu_id not in reserved_gpu_ids][:requested_gpus]
            if requested_gpus < 1 or len(selected_gpu_ids) < requested_gpus:
                return
            cpu_slots = 0
        else:
            if requested_cpus < 1 or batch_budget.remaining_cpu_slots < requested_cpus:
                return
            selected_gpu_ids = []
            cpu_slots = requested_cpus

        request_id = uuid.uuid4().hex
        reservation: dict[str, Any] | None = None
        try:
            with self._services.runtime.binding_commit_guard(binding, blocking=False) as acquired:
                if not acquired:
                    return
                current_revision, current_bindings = self._services.runtime.registration.load_registry_snapshot()
                if current_revision != registry_revision or binding not in current_bindings:
                    return
                reservation = self._reserve_claim_offer(
                    binding,
                    identity,
                    candidate,
                    selected_gpu_ids,
                    cpu_slots,
                    request_id,
                )
            batch_budget.remaining_cpu_slots -= cpu_slots
            reservation_record = reservation["reservation"]
            offer = {
                "offer_id": reservation_record["reservation_id"],
                "acquisition_id": reservation_record["acquisition_id"],
                "reservation_id": reservation_record["reservation_id"],
                "executor_epoch": identity.executor_epoch,
                "request_id": request_id,
                "project_id": binding.project_id,
                "shared_root": identity.shared_root,
                "registration_generation": binding.registration_generation,
                "task_id": candidate["task_id"],
                "attempt_id": candidate["attempt_id"],
                "attempt_number": candidate["attempt_number"],
                "fencing_token": candidate["fencing_token"],
                "lane": lane,
                "gpu_ids": selected_gpu_ids,
                "cpu_slots": cpu_slots,
                "group_name": candidate["group_name"],
                "group_dispatch_epoch": candidate.get("group_dispatch_epoch"),
                "group_worker_set_epoch": candidate.get("group_worker_set_epoch"),
                "worker_state_epoch": candidate.get("worker_state_epoch"),
                "worker_scheduling_role": candidate.get("worker_scheduling_role"),
                "gpu_limit_gpus": candidate.get("gpu_limit_gpus"),
                "admitted_as_borrow": reservation_record.get("admission", {}).get("admitted_as_borrow", False),
            }
            if defer_request:
                pending = PendingClaimOffer(
                    identity,
                    binding,
                    copy_json_data(candidate),
                    copy_json_data(cursor),
                    copy_json_data(evidence),
                    offer,
                    service_key,
                )
                self.pending_claim_offers[request_id] = pending
                self.observations.pop(observation_key, None)
                self._offer_pending_claim(pending)
                return
            request = self._services.executor.prepare_scheduler_claim(
                binding,
                registry_revision,
                lane=lane,
                admission_role=admission_role,
                candidate=candidate,
                offer=offer,
                cursor=cursor,
                request_id=request_id,
                source_revisions=evidence["source_revisions"],
            )
        except (OSError, RuntimeError, ValueError):
            if reservation is not None:
                try:
                    unresolved_ids = {item.request_id for item in self._services.executor.unresolved_requests()}
                    if request_id not in unresolved_ids:
                        offer_identity = ReservationIdentity.from_record(reservation["reservation"])
                        release_executor_offer(self._services.runtime.root, offer_identity)
                        if classify_executor_offer(self._services.runtime.root, offer_identity) == "matching_released":
                            batch_budget.remaining_cpu_slots += cpu_slots
                except (OSError, RuntimeError, ValueError, KeyError, TypeError, ProjectIOProtocolError):
                    pass
            self._services.record_service_failure(service_key)
            return

        self.observations.pop(observation_key, None)
        self._start_claim_request(request, service_key)

    def _recover_unprepared_claim_offers(self) -> None:
        identities = sorted(
            (
                identity
                for record in reservation_snapshot(self._services.runtime.root).provisional
                if (identity := ReservationIdentity.from_record(record)).executor_request_id is not None
                and identity.executor_request_id not in self.pending_claim_offers
            ),
            key=lambda identity: identity.reservation_id,
        )
        start = (
            bisect_right([identity.reservation_id for identity in identities], self.offer_recovery_cursor)
            if self.offer_recovery_cursor is not None
            else 0
        )
        for identity in (identities[start:] + identities[:start])[:4]:
            self.offer_recovery_cursor = identity.reservation_id
            self._services.executor.release_unprepared_offer(identity)

    def _advance_pending_claim_offers(
        self,
        bindings: Mapping[ValidationIdentity, ProjectBinding],
        lane: str,
        role: str,
    ) -> set[str]:
        current_revision, current_bindings = self._services.runtime.load_registry_snapshot()
        registered = {binding.project_id: binding for binding in current_bindings if binding.enabled}
        pending_projects: set[str] = set()
        for request_id, pending in tuple(self.pending_claim_offers.items()):
            if pending.candidate["lane"] != lane or pending.candidate["admission_role"] != role:
                continue
            identity = pending.identity
            binding = registered.get(identity.project_id)
            if (
                binding is None
                or self._services.binding_identity(binding, current_revision, self._services.observed_executor_epoch)
                != identity
            ):
                if self._services.executor.release_unprepared_offer(self._pending_offer_identity(pending)):
                    self.pending_claim_offers.pop(request_id, None)
                continue
            pending_projects.add(identity.project_id)
            if identity in bindings and self._services.service_retry_is_due(pending.service_key):
                self._offer_pending_claim(pending)
        return pending_projects

    def _offer_pending_claim(self, pending: PendingClaimOffer) -> None:
        self._services.offer_new_request(
            pending.identity,
            "scheduler_claim",
            partial(self._prepare_pending_claim, pending),
            pending.candidate["lane"],
            pending.candidate["admission_role"],
            pending.candidate["attempt_id"],
        )

    @staticmethod
    def _pending_offer_identity(pending: PendingClaimOffer) -> ReservationIdentity:
        offer = pending.offer
        return ReservationIdentity.from_record(
            {
                "reservation_id": offer["reservation_id"],
                "acquisition_id": offer["acquisition_id"],
                "project_id": offer["project_id"],
                "shared_root": offer["shared_root"],
                "task_id": offer["task_id"],
                "attempt_id": offer["attempt_id"],
                "fencing_token": offer["fencing_token"],
                "gpu_ids": list(offer["gpu_ids"]) if offer["lane"] == "gpu" else None,
                "cpu_slots": offer["cpu_slots"] if offer["lane"] == "cpu" else None,
                "executor_owner": {
                    "executor_epoch": offer["executor_epoch"],
                    "request_id": offer["request_id"],
                    "registration_generation": offer["registration_generation"],
                },
            }
        )

    def _prepare_pending_claim(self, pending: PendingClaimOffer) -> None:
        request_id = pending.offer["request_id"]
        if self.pending_claim_offers.get(request_id) is not pending:
            return
        try:
            current_revision, bindings = self._services.runtime.load_registry_snapshot()
            if (
                current_revision != pending.identity.registry_revision
                or pending.binding not in bindings
                or pending.identity.executor_epoch != self._services.observed_executor_epoch
            ):
                if self._services.executor.release_unprepared_offer(self._pending_offer_identity(pending)):
                    self.pending_claim_offers.pop(request_id, None)
                return
            request = self._services.executor.prepare_scheduler_claim(
                pending.binding,
                current_revision,
                lane=pending.candidate["lane"],
                admission_role=pending.candidate["admission_role"],
                candidate=pending.candidate,
                offer=pending.offer,
                cursor=pending.cursor,
                request_id=request_id,
                source_revisions=pending.evidence["source_revisions"],
            )
        except (OSError, RuntimeError, ValueError):
            if any(request.request_id == request_id for request in self._services.executor.unresolved_requests()):
                self.pending_claim_offers.pop(request_id, None)
            self._services.record_service_failure(pending.service_key)
            return
        self.pending_claim_offers.pop(request_id, None)
        self._start_claim_request(request, pending.service_key)

    def _start_claim_request(
        self,
        request: ProjectIORequest,
        service_key: ServiceKey,
        *,
        reconcile_only: bool = False,
    ) -> None:
        try:
            process = self._services.executor.start(
                request.request_id,
                reconcile_fenced_claim=(
                    reconcile_only or request.executor_epoch != self._services.observed_executor_epoch
                ),
            )
        except (OSError, RuntimeError, ValueError):
            self._services.record_service_failure(service_key)
            return
        if process is None:
            self._services.record_service_failure(service_key)
            return
        self._services.started_requests.add(request.request_id)
        self._services.clear_service_failure(service_key)

    @staticmethod
    def offer_identity(request: ProjectIORequest) -> ReservationIdentity:
        offer = request.parameters["offer"]
        reservation = {
            "reservation_id": offer["reservation_id"],
            "acquisition_id": offer["acquisition_id"],
            "project_id": offer["project_id"],
            "shared_root": offer["shared_root"],
            "task_id": offer["task_id"],
            "attempt_id": offer["attempt_id"],
            "fencing_token": offer["fencing_token"],
            "gpu_ids": list(offer["gpu_ids"]) if offer["lane"] == "gpu" else None,
            "cpu_slots": offer["cpu_slots"] if offer["lane"] == "cpu" else None,
            "executor_owner": {
                "executor_epoch": request.executor_epoch,
                "request_id": request.request_id,
                "registration_generation": request.registration_generation,
            },
        }
        return ReservationIdentity.from_record(reservation)

    def _reserve_claim_offer(
        self,
        binding: ProjectBinding,
        identity: ValidationIdentity,
        candidate: Mapping[str, Any],
        gpu_ids: list[int],
        cpu_slots: int,
        request_id: str,
    ) -> dict[str, Any]:
        owner = {
            "executor_epoch": identity.executor_epoch,
            "executor_request_id": request_id,
            "registration_generation": binding.registration_generation,
        }
        root = self._services.runtime.root
        if candidate["lane"] == "cpu":
            return reserve_cpu(
                root,
                candidate["task_id"],
                cpu_slots,
                attempt_id=candidate["attempt_id"],
                fencing_token=candidate["fencing_token"],
                project_id=binding.project_id,
                shared_root=identity.shared_root,
                machine_name=binding.machine_name,
                group_name=candidate["group_name"],
                admitted_as_borrow=candidate["admission_role"] == "borrow",
                worker_scheduling_role=candidate.get("worker_scheduling_role"),
                group_worker_set_epoch=candidate.get("group_worker_set_epoch"),
                worker_state_epoch=candidate.get("worker_state_epoch"),
                **owner,
            )
        if candidate["group_name"] is not None:
            return reserve_admitted(
                root,
                candidate["task_id"],
                gpu_ids,
                project_id=binding.project_id,
                group_name=candidate["group_name"],
                machine_name=binding.machine_name,
                gpu_limit_gpus=candidate["gpu_limit_gpus"],
                worker_scheduling_role=candidate["worker_scheduling_role"],
                group_worker_set_epoch=candidate["group_worker_set_epoch"],
                worker_state_epoch=candidate["worker_state_epoch"],
                attempt_id=candidate["attempt_id"],
                fencing_token=candidate["fencing_token"],
                shared_root=identity.shared_root,
                admitted_as_borrow=candidate["admission_role"] == "borrow",
                **owner,
            )
        return reserve(
            root,
            candidate["task_id"],
            gpu_ids,
            attempt_id=candidate["attempt_id"],
            fencing_token=candidate["fencing_token"],
            project_id=binding.project_id,
            shared_root=identity.shared_root,
            machine_name=binding.machine_name,
            **owner,
        )

    def advance_scheduler_reservation_reconciliations(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        *,
        reservations: Sequence[ReservationIdentity],
    ) -> tuple[ReservationIdentity, ...]:
        if not isinstance(bindings, Sequence) or isinstance(bindings, str | bytes):
            raise ValueError("bindings must be a sequence.")
        if any(not isinstance(binding, ProjectBinding) for binding in bindings):
            raise ValueError("bindings must contain ProjectBinding values.")
        if type(registry_revision) is not int or registry_revision < 0:
            raise ValueError("registry_revision must be a nonnegative integer.")
        if not isinstance(reservations, Sequence) or isinstance(reservations, str | bytes):
            raise ValueError("reservations must be a sequence.")
        if any(not isinstance(item, ReservationIdentity) for item in reservations):
            raise ValueError("reservations must contain ReservationIdentity values.")
        reservation_by_id = {item.reservation_id: item for item in reservations}
        if len(reservation_by_id) != len(reservations):
            raise ValueError("reservations must have unique reservation IDs.")
        current_reservations = set(reservations)
        self.trusted_reservations = {
            item: recheck_at for item, recheck_at in self.trusted_reservations.items() if item in current_reservations
        }

        executor_status, unresolved = self._services.poll_admission()
        executor_epoch = executor_status["executor_epoch"]
        if executor_status["envelope"] == "unknown" or not isinstance(executor_epoch, str):
            return tuple(sorted(self.trusted_reservations, key=lambda item: item.reservation_id))
        self._services.observed_executor_epoch = executor_epoch

        current_bindings: dict[ValidationIdentity, ProjectBinding] = {}
        bindings_by_project: dict[str, tuple[ValidationIdentity, ProjectBinding]] = {}
        for binding in bindings:
            identity = self._services.binding_identity(binding, registry_revision, executor_epoch)
            if identity is None or identity not in self._services.validated:
                continue
            current_bindings[identity] = binding
            bindings_by_project[binding.project_id] = (identity, binding)

        retained_reconcile_identities = set(current_bindings) | {
            self._services.request_identity(request)
            for request in unresolved
            if request.operation_kind == "scheduler_reservation_reconcile"
        }
        for key in tuple(self.reservation_reconcile_ledger.backoffs):
            if key[0] not in retained_reconcile_identities:
                self.reservation_reconcile_ledger.clear_failure(key)
        self._services.started_requests.intersection_update(request.request_id for request in unresolved)
        can_start = executor_status["overdue_worker_count"] <= executor_status["supported_hang_limit"]
        processed_reservations: set[str] = set()
        root = self._services.runtime.root
        for request in unresolved:
            if request.operation_kind != "scheduler_reservation_reconcile":
                continue
            requested = self.reservation_identity_from_request(request)
            processed_reservations.add(requested.reservation_id)
            identity = self._services.request_identity(request)
            binding = current_bindings.get(identity)
            current = reservation_by_id.get(requested.reservation_id)
            service_key = self.reservation_reconcile_service_key(identity, requested.reservation_id)
            try:
                self._services.executor._load_process(request.request_id)
            except FileNotFoundError:
                was_started = request.request_id in self._services.started_requests
                self._services.started_requests.discard(request.request_id)
            else:
                self._services.started_requests.add(request.request_id)
                continue
            result = self._services.executor.load_result(request.request_id)
            if result is not None and result.request != request:
                raise ProjectIOProtocolError("reservation reconciliation result changed request identity.")
            if result is not None and result.status == "outcome_unknown":
                if binding is None or current != requested:
                    if self._services.executor.resolve_stale_scheduler_reservation_reconcile(
                        request.request_id, request
                    ):
                        self.trusted_reservations.pop(requested, None)
                elif self._services.executor.reset_ambiguous_scheduler_reservation_reconcile_for_retry(
                    request.request_id, request
                ):
                    self.trusted_reservations.pop(requested, None)
                    self.reservation_reconcile_ledger.record_failure(service_key)
                continue
            if result is None:
                if binding is not None and current == requested:
                    if was_started or service_key not in self.reservation_reconcile_ledger.backoffs:
                        self.reservation_reconcile_ledger.record_failure(service_key)
                    if can_start and self.reservation_reconcile_ledger.retry_is_due(service_key):
                        self._start_reservation_reconcile_request(request, service_key)
                elif self._services.executor.resolve_stale_scheduler_reservation_reconcile(request.request_id, request):
                    self.trusted_reservations.pop(requested, None)
                continue
            applied = True
            trusted: ReservationIdentity | None = None
            should_recheck = True
            if result.status == "completed" and binding is not None:
                outcome = result.evidence.get("outcome")
                try:
                    reason = result.evidence.get("reason") if outcome == "release" else None
                    local_state = classify_exact_reservation(
                        root,
                        requested,
                        release_pair_reasons=frozenset({reason}) if isinstance(reason, str) else None,
                    )
                    if outcome in {"retained", "prelaunch_retained"}:
                        if local_state == "matching_active" and current == requested:
                            trusted = requested
                            should_recheck = outcome == "prelaunch_retained"
                    elif outcome == "retag":
                        token = result.evidence.get("target_fencing_token")
                        attempt_id = result.evidence.get("target_attempt_id")
                        if type(token) is not int or not isinstance(attempt_id, str):
                            applied = False
                        else:
                            target = replace(requested, attempt_id=attempt_id, fencing_token=token)
                            target_state = classify_exact_reservation(root, target)
                            if target_state != "matching_active" and local_state == "matching_active":
                                retagged = (
                                    retag_cpu_if_matches(root, requested, attempt_id, token)
                                    if requested.cpu_slots is not None
                                    else retag_if_matches(root, requested, attempt_id, token)
                                )
                                if retagged:
                                    target_state = classify_exact_reservation(root, target)
                            if target_state == "matching_active":
                                trusted = target
                    elif outcome == "release":
                        if not isinstance(reason, str):
                            applied = False
                        elif local_state in {"matching_active", "matching_release_pair"}:
                            released = release_if_matches(root, requested, reason)
                            if not released and classify_exact_reservation(root, requested) not in {
                                "matching_released",
                                "absent",
                                "conflict",
                            }:
                                applied = False
                    elif outcome not in {"isolated", "recovered"}:
                        applied = False
                except (OSError, RuntimeError, ValueError, KeyError, TypeError):
                    applied = False
            if not applied:
                self.reservation_reconcile_ledger.record_failure(service_key)
                continue
            consumed = self._services.executor.consume(request.request_id, request)
            if consumed is None:
                continue
            self._services.started_requests.discard(request.request_id)
            if consumed.status == "completed" and consumed.evidence.get("outcome") != "isolated":
                self.reservation_reconcile_ledger.clear_failure(service_key)
            else:
                self.reservation_reconcile_ledger.record_failure(service_key)
            self.trusted_reservations.pop(requested, None)
            self.reservation_reconcile_cursors[(request.project_id, request.registration_generation)] = (
                requested.reservation_id
            )
            if trusted is not None:
                self._trust_reservation(trusted, should_recheck=should_recheck)

        current_cursor_owners = {
            (identity.project_id, identity.registration_generation) for identity in current_bindings
        }
        self.reservation_reconcile_cursors = {
            owner: cursor
            for owner, cursor in self.reservation_reconcile_cursors.items()
            if owner in current_cursor_owners
        }
        reservations_by_project: dict[str, list[ReservationIdentity]] = {}
        now = self._services.monotonic()
        for reservation in reservations:
            if reservation.project_id is None or reservation.reservation_id in processed_reservations:
                continue
            if reservation in self.trusted_reservations:
                recheck_at = self.trusted_reservations[reservation]
                if reservation in self.authorized_reservations or recheck_at is None or recheck_at > now:
                    continue
            reservations_by_project.setdefault(reservation.project_id, []).append(reservation)
        for owned in reservations_by_project.values():
            owned.sort(key=lambda item: item.reservation_id)

        ordered_owners = sorted(
            (identity.project_id, identity.registration_generation) for identity in current_bindings
        )
        if ordered_owners:
            start = 0
            if self.reservation_reconcile_binding_cursor is not None:
                start = bisect_right(ordered_owners, self.reservation_reconcile_binding_cursor)
                if start == len(ordered_owners):
                    start = 0
            selected_owners = (ordered_owners[start:] + ordered_owners[:start])[: self._services.max_retained_intents]
            self.reservation_reconcile_binding_cursor = selected_owners[-1]
        else:
            selected_owners = []
            self.reservation_reconcile_binding_cursor = None

        if can_start:
            for owner in selected_owners:
                current = bindings_by_project.get(owner[0])
                if current is None or current[0].registration_generation != owner[1]:
                    continue
                identity, binding = current
                owned = reservations_by_project.get(identity.project_id, [])
                if not owned:
                    continue
                cursor = self.reservation_reconcile_cursors.get(owner)
                reservation_ids = [item.reservation_id for item in owned]
                candidate_index = bisect_right(reservation_ids, cursor) if cursor is not None else 0
                if candidate_index == len(owned):
                    candidate_index = 0
                reservation = owned[candidate_index]
                self.reservation_reconcile_cursors[owner] = reservation.reservation_id
                service_key = self.reservation_reconcile_service_key(identity, reservation.reservation_id)
                if not self.reservation_reconcile_ledger.retry_is_due(service_key):
                    continue
                self._services.offer_new_request(
                    identity,
                    "scheduler_reservation_reconcile",
                    partial(
                        self._prepare_scheduler_reservation_reconcile_request,
                        binding,
                        registry_revision,
                        reservation,
                        service_key,
                    ),
                    reservation.attempt_id or reservation.reservation_id,
                )
        self._trim_trusted_reservations()
        return tuple(sorted(self.trusted_reservations, key=lambda item: item.reservation_id))

    @staticmethod
    def reservation_identity_from_request(request: ProjectIORequest) -> ReservationIdentity:
        value = request.parameters["reservation_identity"]
        return ReservationIdentity(
            reservation_id=value["reservation_id"],
            acquisition_id=value["acquisition_id"],
            project_id=value["project_id"],
            task_id=value["task_id"],
            attempt_id=value["attempt_id"],
            fencing_token=value["fencing_token"],
            gpu_ids=tuple(value["gpu_ids"] or ()),
            cpu_slots=value["cpu_slots"],
            shared_root=value["shared_root"],
            registration_generation=value["registration_generation"],
            executor_epoch=value["executor_epoch"],
            executor_request_id=value["executor_request_id"],
        )

    def _prepare_scheduler_reservation_reconcile_request(
        self,
        binding: ProjectBinding,
        registry_revision: int,
        reservation: ReservationIdentity,
        service_key: ServiceKey,
    ) -> None:
        self.reservation_reconcile_cursors[(binding.project_id, binding.registration_generation)] = (
            reservation.reservation_id
        )
        try:
            if classify_exact_reservation(
                self._services.runtime.root, reservation, release_pair_reasons=RESERVATION_RECONCILE_RELEASE_REASONS
            ) not in {
                "matching_active",
                "matching_release_pair",
            }:
                return
            request = self._services.executor.prepare_scheduler_reservation_reconcile(
                binding,
                registry_revision,
                reservation_identity=reservation,
            )
        except (OSError, RuntimeError, ValueError):
            self.reservation_reconcile_ledger.record_failure(service_key)
            return
        self._start_reservation_reconcile_request(request, service_key)

    def _start_reservation_reconcile_request(
        self,
        request: ProjectIORequest,
        service_key: ServiceKey,
    ) -> None:
        if request.executor_epoch != self._services.observed_executor_epoch:
            self.reservation_reconcile_ledger.record_failure(service_key)
            return
        try:
            process = self._services.executor.start(request.request_id)
        except (OSError, RuntimeError, ValueError):
            self.reservation_reconcile_ledger.record_failure(service_key)
            return
        if process is None:
            self.reservation_reconcile_ledger.record_failure(service_key)
            return
        self._services.started_requests.add(request.request_id)
        self.reservation_reconcile_ledger.clear_failure(service_key)

    def _trust_reservation(self, reservation: ReservationIdentity, *, should_recheck: bool = True) -> None:
        self.trusted_reservations.pop(reservation, None)
        self.trusted_reservations[reservation] = (
            self._services.monotonic() + PRELAUNCH_RESERVATION_RECHECK_SECONDS if should_recheck else None
        )
        self._trim_trusted_reservations()

    def _trim_trusted_reservations(self) -> None:
        while len(self.trusted_reservations) > MAX_RETAINED_RESERVATION_RECONCILIATIONS:
            self.trusted_reservations.pop(next(iter(self.trusted_reservations)))

    def advance_scheduler_launch_authorizations(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        *,
        reservations: Sequence[ReservationIdentity],
        active_reservation_ids: Collection[str] | None = None,
    ) -> dict[str, Mapping[str, Any]]:
        if not isinstance(bindings, Sequence) or isinstance(bindings, str | bytes):
            raise ValueError("bindings must be a sequence.")
        if any(not isinstance(binding, ProjectBinding) for binding in bindings):
            raise ValueError("bindings must contain ProjectBinding values.")
        if type(registry_revision) is not int or registry_revision < 0:
            raise ValueError("registry_revision must be a nonnegative integer.")
        if not isinstance(reservations, Sequence) or isinstance(reservations, str | bytes):
            raise ValueError("reservations must be a sequence.")
        if any(not isinstance(item, ReservationIdentity) for item in reservations):
            raise ValueError("reservations must contain ReservationIdentity values.")
        reservation_by_id = {item.reservation_id: item for item in reservations}
        if len(reservation_by_id) != len(reservations):
            raise ValueError("reservations must have unique reservation IDs.")

        executor_status, unresolved = self._services.poll_admission()
        executor_epoch = executor_status["executor_epoch"]
        if executor_status["envelope"] == "unknown" or not isinstance(executor_epoch, str):
            self._services.observed_executor_epoch = None
            return {}
        self._services.observed_executor_epoch = executor_epoch

        current_bindings: dict[ValidationIdentity, ProjectBinding] = {}
        bindings_by_project: dict[str, tuple[ValidationIdentity, ProjectBinding]] = {}
        for binding in bindings:
            identity = self._services.binding_identity(binding, registry_revision, executor_epoch)
            if (
                identity is None
                or binding.enabled is not True
                or identity not in self._services.validated
                or identity in current_bindings
            ):
                continue
            current_bindings[identity] = binding
            bindings_by_project[binding.project_id] = (identity, binding)

        # Retain authorized reservations while they remain active on disk
        # (even if temporarily awaiting binding validation or reconciliation
        # recheck) so transient cache expiry never triggers a duplicate launch
        # authorization for an already-launched attempt.
        if active_reservation_ids is not None:
            active_id_set = frozenset(active_reservation_ids)
            self.authorized_reservations = {
                item for item in self.authorized_reservations if item.reservation_id in active_id_set
            }
        else:
            all_binding_project_ids = {binding.project_id for binding in bindings}
            reservation_set = set(reservations)
            self.authorized_reservations = {
                item
                for item in self.authorized_reservations
                if item in reservation_set
                or (item.project_id in all_binding_project_ids and item.project_id not in bindings_by_project)
            }

        self._services.started_requests.intersection_update(request.request_id for request in unresolved)
        completions: dict[str, Mapping[str, Any]] = {}
        processed_reservations: set[str] = set()

        for request in unresolved:
            if request.operation_kind != "scheduler_launch_authorize":
                continue
            reservation_id = request.provisional_offer_id
            if not isinstance(reservation_id, str):
                continue
            processed_reservations.add(reservation_id)
            identity = self._services.request_identity(request)
            binding = current_bindings.get(identity)
            reservation = reservation_by_id.get(reservation_id)
            if binding is None:
                continue
            if reservation is None or not self._launch_request_matches_reservation(request, reservation):
                reservation_absent = (
                    reservation is not None or active_reservation_ids is None or reservation_id not in active_id_set
                )
                if reservation_absent:
                    try:
                        if self._services.executor.resolve_stale_request(request.request_id, request):
                            self._services.started_requests.discard(request.request_id)
                    except (OSError, RuntimeError, ValueError):
                        pass
                continue
            service_key = self.launch_service_key(identity)
            try:
                self._services.executor._load_process(request.request_id)
            except FileNotFoundError:
                was_started = request.request_id in self._services.started_requests
                self._services.started_requests.discard(request.request_id)
            else:
                self._services.started_requests.add(request.request_id)
                continue
            result = self._services.executor.load_result(request.request_id)
            if result is None:
                if was_started or service_key not in self._services.service_ledger.backoffs:
                    self._services.record_service_failure(service_key)
                if self._services.service_retry_is_due(service_key):
                    self._services.start_request(request, service_key, require_current_epoch=True)
                continue
            if result.request != request:
                raise ProjectIOProtocolError("launch result does not repeat its exact request identity.")
            if result.status == "outcome_unknown":
                try:
                    reset = self._services.executor.reset_ambiguous_scheduler_launch_authorize_for_retry(
                        request.request_id,
                        request,
                    )
                except (OSError, RuntimeError, ValueError):
                    reset = False
                if reset:
                    self._services.record_service_failure(service_key)
                    if self._services.service_retry_is_due(service_key):
                        self._services.start_request(request, service_key, require_current_epoch=True)
                continue
            if result.status == "completed" and result.evidence.get("outcome") == "authorized":
                try:
                    if classify_exact_reservation(self._services.runtime.root, reservation) != "matching_active":
                        continue
                except (OSError, RuntimeError, ValueError):
                    continue
            consumed = self._services.executor.consume(request.request_id, request)
            if consumed is None:
                continue
            self._services.started_requests.discard(request.request_id)
            if consumed.status == "completed":
                completions[reservation_id] = copy_json_data(consumed.evidence)
                if consumed.evidence.get("outcome") == "authorized":
                    self.authorized_reservations.add(reservation)
                self._services.clear_service_failure(service_key)
            else:
                self._services.record_service_failure(service_key)

        if not self._services.can_start(executor_status):
            return completions
        for reservation in reservations:
            if reservation.reservation_id in processed_reservations:
                continue
            if reservation in self.authorized_reservations:
                continue
            current = bindings_by_project.get(reservation.project_id or "")
            if current is None:
                continue
            identity, binding = current
            claim_identity = self._claim_identity_for_reservation(reservation, identity)
            if claim_identity is None:
                continue
            service_key = self.launch_service_key(identity)
            if self.reservation_has_registered_process(binding, reservation):
                continue
            if not self._services.service_retry_is_due(service_key):
                continue
            try:
                if classify_exact_reservation(self._services.runtime.root, reservation) != "matching_active":
                    continue
            except (OSError, RuntimeError, ValueError):
                self._services.record_service_failure(service_key)
                continue
            self._services.offer_new_request(
                identity,
                "scheduler_launch_authorize",
                partial(
                    self._prepare_scheduler_launch_authorization_request,
                    binding,
                    registry_revision,
                    claim_identity,
                    reservation,
                    service_key,
                ),
                reservation.attempt_id or reservation.reservation_id,
            )
        return completions

    def reservation_has_registered_process(self, binding: ProjectBinding, reservation: ReservationIdentity) -> bool:
        if reservation.attempt_id is None:
            return False
        paths = machine_project_paths(self._services.runtime.root, binding.project_id)
        path = paths["registrations"] / f"{reservation.attempt_id}.json"
        try:
            if not validate_evidence_path(path, paths["root"]):
                return False
            record = read_json_limited(path, max_bytes=65_536, record_type="registration").get("process_registration")
            return (
                isinstance(record, dict)
                and type(record.get("protocol_version")) is int
                and record["protocol_version"] == 1
                and record.get("task_id") == reservation.task_id
                and record.get("attempt_id") == reservation.attempt_id
                and type(record.get("fencing_token")) is int
                and record["fencing_token"] == reservation.fencing_token
                and record.get("machine_name") == binding.machine_name
                and registration_reservation(record, paths["root"]) == reservation.reservation_id
            )
        except (OSError, RuntimeError, ValueError, TypeError, KeyError):
            return False

    def _prepare_scheduler_launch_authorization_request(
        self,
        binding: ProjectBinding,
        registry_revision: int,
        claim_identity: dict[str, Any],
        reservation: ReservationIdentity,
        service_key: ServiceKey,
    ) -> None:
        try:
            if classify_exact_reservation(self._services.runtime.root, reservation) != "matching_active":
                return
            request = self._services.executor.prepare_scheduler_launch_authorize(
                binding,
                registry_revision,
                claim_identity=claim_identity,
                reservation_identity=reservation,
            )
        except (OSError, RuntimeError, ValueError):
            self._services.record_service_failure(service_key)
            return
        self._services.start_request(request, service_key, require_current_epoch=True)

    def retry_scheduler_launch_authorization(self, reservation: ReservationIdentity) -> None:
        if not isinstance(reservation, ReservationIdentity):
            raise ValueError("launch authorization retry requires a ReservationIdentity.")
        self.authorized_reservations.discard(reservation)

    def advance_scheduler_due_offers(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        *,
        start_excluded_project_ids: Collection[str] = (),
    ) -> dict[str, Mapping[str, Any]]:
        excluded_project_ids = frozenset(start_excluded_project_ids)
        if any(type(project_id) is not str or not project_id for project_id in excluded_project_ids):
            raise ValueError("start_excluded_project_ids must contain nonempty project IDs.")
        turn = self._scheduler_turn(bindings, registry_revision)
        if turn is None:
            return {}
        current, unresolved, can_start = turn
        return self._advance_scheduler_work(
            self.due_offer_policy,
            current,
            unresolved,
            self.due_offer_policy.candidates(current, can_start=can_start, excluded_projects=excluded_project_ids),
            registry_revision,
        )

    def advance_scheduler_ready_index_builds(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        *,
        observed_only: bool = False,
    ) -> dict[str, Mapping[str, Any]]:
        if type(observed_only) is not bool:
            raise ValueError("observed_only must be a boolean.")
        turn = self._scheduler_turn(bindings, registry_revision)
        if turn is None:
            return {}
        eligible, unresolved, can_start = turn
        current = self.ready_index_build_policy.refresh_bindings(eligible, observed_only)
        return self._advance_scheduler_work(
            self.ready_index_build_policy,
            current,
            unresolved,
            self.ready_index_build_policy.candidates(current, can_start=can_start),
            registry_revision,
        )

    def _scheduler_turn(
        self, bindings: Sequence[ProjectBinding], registry_revision: int
    ) -> tuple[dict[ValidationIdentity, ProjectBinding], tuple[ProjectIORequest, ...], bool] | None:
        executor_status, unresolved = self._services.poll_admission()
        executor_epoch = executor_status.get("executor_epoch")
        if executor_status.get("envelope") == "unknown" or not isinstance(executor_epoch, str):
            return None
        self._services.observed_executor_epoch = executor_epoch
        current: dict[ValidationIdentity, ProjectBinding] = {}
        for binding in bindings:
            identity = self._services.binding_identity(binding, registry_revision, executor_epoch)
            if identity is not None and binding.enabled and identity in self._services.validated:
                current[identity] = binding

        can_start = self._services.can_start(executor_status)
        return current, unresolved, can_start

    def _advance_scheduler_work(
        self,
        policy: DueOfferPolicy | ReadyIndexBuildPolicy,
        current: Mapping[ValidationIdentity, ProjectBinding],
        unresolved: tuple[ProjectIORequest, ...],
        candidates: Iterable[ValidationIdentity],
        registry_revision: int,
    ) -> dict[str, Mapping[str, Any]]:
        self._services.started_requests.intersection_update(request.request_id for request in unresolved)
        completions: dict[str, Mapping[str, Any]] = {}
        processed: set[str] = set()
        for request in unresolved:
            if request.operation_kind != policy.kind:
                continue
            identity = self._services.request_identity(request)
            binding = current.get(identity)
            if binding is None:
                if self._services.executor.resolve_stale_scheduler_work(request):
                    self._services.started_requests.discard(request.request_id)
                continue
            processed.add(binding.project_id)
            key = (identity, policy.kind, policy.service, "advance")
            try:
                self._services.executor._load_process(request.request_id)
            except FileNotFoundError:
                was_started = request.request_id in self._services.started_requests
                self._services.started_requests.discard(request.request_id)
            else:
                self._services.started_requests.add(request.request_id)
                continue
            result = self._services.executor.load_result(request.request_id)
            if result is None:
                if was_started or key not in self._services.service_ledger.backoffs:
                    self._services.record_service_failure(key)
                if self._services.service_retry_is_due(key):
                    self._services.start_request(request, key, require_current_epoch=True)
                continue
            if result.request != request:
                raise ProjectIOProtocolError(f"{policy.kind} result changed request identity.")
            if result.status == "outcome_unknown":
                try:
                    reset = self._services.executor.reset_ambiguous_scheduler_work(request)
                except (OSError, RuntimeError, ValueError):
                    reset = False
                if reset:
                    self._services.record_service_failure(key)
                    if self._services.service_retry_is_due(key):
                        self._services.start_request(request, key, require_current_epoch=True)
                continue
            consumed = self._services.executor.consume(request.request_id, request)
            if consumed is None:
                continue
            self._services.started_requests.discard(request.request_id)
            if consumed.status == "completed":
                completions[binding.project_id] = dict(consumed.evidence)
                delay = policy.on_completion(identity, consumed.evidence)
                if delay is None:
                    self._services.clear_service_failure(key)
                else:
                    self._services.service_ledger.set_backoff(
                        key, self._services.monotonic() + delay, consecutive_failures=0
                    )
            else:
                self._services.record_service_failure(key)

        for identity in candidates:
            if identity.project_id in processed:
                continue
            key = (identity, policy.kind, policy.service, "advance")
            if self._services.service_retry_is_due(key):
                self._services.offer_new_request(
                    identity,
                    policy.kind,
                    partial(self._prepare_scheduler_work, policy, current[identity], registry_revision, key),
                    policy.service,
                )
                break
        return completions

    def _prepare_scheduler_work(
        self,
        policy: DueOfferPolicy | ReadyIndexBuildPolicy,
        binding: ProjectBinding,
        registry_revision: int,
        key: ServiceKey,
    ) -> None:
        try:
            request = policy.prepare(self._services.executor, binding, registry_revision)
        except (OSError, RuntimeError, ValueError):
            self._services.record_service_failure(key)
            return
        self._services.start_request(request, key, require_current_epoch=True)

    @staticmethod
    def _claim_identity_for_reservation(
        reservation: ReservationIdentity,
        identity: ValidationIdentity,
    ) -> dict[str, Any] | None:
        prefix = f"{reservation.task_id}-attempt-"
        attempt_id = reservation.attempt_id
        if (
            reservation.project_id != identity.project_id
            or reservation.shared_root != identity.shared_root
            or reservation.registration_generation not in {None, identity.registration_generation}
            or not isinstance(attempt_id, str)
            or not attempt_id.startswith(prefix)
            or type(reservation.fencing_token) is not int
            or reservation.fencing_token < 1
        ):
            return None
        suffix = attempt_id[len(prefix) :]
        if not suffix.isascii() or not suffix.isdigit() or suffix.startswith("0"):
            return None
        attempt_number = int(suffix)
        if attempt_number < 1:
            return None
        return {
            "task_id": reservation.task_id,
            "attempt_id": attempt_id,
            "attempt_number": attempt_number,
            "fencing_token": reservation.fencing_token,
            "reservation_id": reservation.reservation_id,
        }

    @staticmethod
    def _launch_request_matches_reservation(
        request: ProjectIORequest,
        reservation: ReservationIdentity,
    ) -> bool:
        value = request.parameters.get("claim_identity")
        attempt_id = reservation.attempt_id
        prefix = f"{reservation.task_id}-attempt-"
        if not isinstance(value, Mapping) or not isinstance(attempt_id, str) or not attempt_id.startswith(prefix):
            return False
        suffix = attempt_id[len(prefix) :]
        if not suffix.isascii() or not suffix.isdigit() or suffix.startswith("0"):
            return False
        return (
            request.project_id == reservation.project_id
            and request.canonical_shared_root == reservation.shared_root
            and reservation.registration_generation in {None, request.registration_generation}
            and dict(value)
            == {
                "task_id": reservation.task_id,
                "attempt_id": attempt_id,
                "attempt_number": int(suffix),
                "fencing_token": reservation.fencing_token,
                "reservation_id": reservation.reservation_id,
            }
        )

    @staticmethod
    def validate_empty_observation(
        project_id: object,
        evidence: object,
        lane: str,
        admission_role: str,
    ) -> None:
        if not isinstance(project_id, str) or not project_id or not isinstance(evidence, Mapping):
            raise ValueError("empty scheduler observations must map nonempty project IDs to evidence objects.")
        if evidence.get("scheduling_model") == "ranked_queue_v1":
            ranked_keys = {
                "scheduling_model",
                "outcome",
                "reason",
                "source_revisions",
                "candidate",
                "cursor",
                "continuation",
                "witness",
            }
            if set(evidence) != ranked_keys:
                raise ValueError("ranked empty scheduler observation has missing or unknown fields.")
            if evidence["outcome"] != "none" or evidence["candidate"] is not None:
                raise ValueError("cursor commits require an empty scheduler observation.")
            if evidence["reason"] not in {
                "no_candidate",
                "ready_v3_dirty",
                "ready_index_inactive",
                "no_free_capacity",
                "candidate_unresolved",
                "slice_exhausted",
            }:
                raise ValueError("ranked empty scheduler observation reason is invalid.")
            source_revisions = evidence["source_revisions"]
            if (
                not isinstance(source_revisions, Mapping)
                or set(source_revisions) != {"ready_v3_index"}
                or type(source_revisions["ready_v3_index"]) is not int
                or source_revisions["ready_v3_index"] < 0
            ):
                raise ValueError("ranked empty scheduler observation ready_v3_index revision is invalid.")
            if evidence["cursor"] is not None:
                raise ValueError("ranked empty scheduler observation cursor must be null.")
            return
        if set(evidence) != {"outcome", "reason", "source_revisions", "candidate", "cursor"}:
            raise ValueError("empty scheduler observation has missing or unknown fields.")
        if evidence["outcome"] != "none" or evidence["candidate"] is not None:
            raise ValueError("cursor commits require an empty scheduler observation.")
        reasons = {
            "no_candidate",
            "ready_index_inactive",
            "candidate_unresolved",
            "dependency_not_ready",
            "placement_rejected",
            "admission_role_mismatch",
            "borrow_admission_unavailable",
            "slice_exhausted",
        }
        if evidence["reason"] not in reasons:
            raise ValueError("empty scheduler observation reason is invalid.")

        source_revisions = evidence["source_revisions"]
        if (
            not isinstance(source_revisions, Mapping)
            or set(source_revisions) != {"ready_index"}
            or type(source_revisions["ready_index"]) is not int
            or source_revisions["ready_index"] < 0
        ):
            raise ValueError("empty scheduler observation ready-index revision is invalid.")

        cursor = evidence["cursor"]
        expected_namespace = f"scheduler-{project_id}-{admission_role}-{lane}"
        if (
            not isinstance(cursor, Mapping)
            or set(cursor) != {"namespace", "routes"}
            or cursor["namespace"] != expected_namespace
            or not isinstance(cursor["routes"], Mapping)
            or set(cursor["routes"]) != {"home", "shared"}
        ):
            raise ValueError("empty scheduler observation cursor namespace or routes are invalid.")

        for scope in ("home", "shared"):
            route = cursor["routes"][scope]
            if not isinstance(route, Mapping) or set(route) != {"observed", "next"}:
                raise ValueError("empty scheduler observation cursor route is malformed.")
            validate_ready_cursor_transition(route["observed"], route["next"], f"cursor.routes.{scope}")

    @staticmethod
    def validate_cursor_commit_result(evidence: object) -> None:
        if not isinstance(evidence, Mapping) or set(evidence) != {"routes"}:
            raise ProjectIOProtocolError("cursor commit result evidence is malformed.")
        routes = evidence["routes"]
        if not isinstance(routes, Mapping) or set(routes) != {"home", "shared"}:
            raise ProjectIOProtocolError("cursor commit result routes are malformed.")
        if any(routes[scope] not in {"committed", "already_applied", "stale"} for scope in ("home", "shared")):
            raise ProjectIOProtocolError("cursor commit result route outcome is invalid.")
