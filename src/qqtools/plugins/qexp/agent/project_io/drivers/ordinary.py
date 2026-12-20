"""One synchronous visit to the outstanding and admissible work of an ordinary service."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from functools import partial
from types import MappingProxyType
from typing import Any

from ...bindings import ProjectBinding
from ...working_set import BindingTurn
from ..protocol import ProjectIORequest, ProjectIOResult, ValidationIdentity, copy_json_data
from ..scheduling.ready_index import ReadyIndexBuildPolicy
from .common import (
    AUTHORITY_MUTATION_OPERATION_KINDS,
    AUTHORITY_OPERATION_KINDS,
    PREVALIDATION_RESOLVER_NAMES,
    DriverServices,
    ServiceKey,
)
from .request_decisions import (
    ACTIVATION_OPERATIONS,
    BACKGROUND_ACTIVATION,
    BACKGROUND_FIELDS,
    PREVALIDATION_ACTIVATION,
    SERVICE_OPERATIONS,
)

Capture = Callable[[ProjectIORequest, ValidationIdentity, ProjectBinding], None]

BACKGROUND_INPUTS = MappingProxyType(dict(BACKGROUND_FIELDS))

_BINDING_KEYS = MappingProxyType(
    {
        "maintenance_descriptor_advance": ("descriptor", "advance"),
        "maintenance_flush_event": ("events", "flush"),
        ReadyIndexBuildPolicy.kind: (ReadyIndexBuildPolicy.service, "advance"),
    }
)
# Each ordinary operation must have exactly one retry scope. Launch has its own proof order.
_ORDINARY = SERVICE_OPERATIONS - {"scheduler_launch_authorize"}
_registered = (*(kind for kind, _ in BACKGROUND_FIELDS), *AUTHORITY_OPERATION_KINDS, *_BINDING_KEYS)
if set(_registered) != _ORDINARY or len(_registered) != len(_ORDINARY):
    raise RuntimeError("Incomplete or duplicate ordinary service registration")


def service_key(identity: ValidationIdentity, kind: str) -> ServiceKey:
    if kind in AUTHORITY_OPERATION_KINDS:
        return identity, kind, "authority", "attempt"
    if kind in BACKGROUND_ACTIVATION:
        return identity, kind, "activation", "consumer"
    return identity, kind, *_BINDING_KEYS[kind]


def _matches(request: ProjectIORequest, expected: Mapping[str, Any]) -> bool:
    kind = request.operation_kind
    if kind in BACKGROUND_ACTIVATION:
        return copy_json_data(request.parameters) == copy_json_data(expected)
    if kind == "authority_renewal" or kind in AUTHORITY_MUTATION_OPERATION_KINDS:
        observed = (
            copy_json_data(request.parameters) if kind == "authority_termination_commit" else dict(request.parameters)
        )
        return observed == {k: v for k, v in expected.items() if k != "source_revisions"} and dict(
            request.source_revisions
        ) == expected.get("source_revisions")
    return dict(request.parameters) == expected


class OrdinaryPass:
    """Visit a producer snapshot once, settling each yield before observing the next request.

    Only the selected arguments survive in the admission callback. The pass and
    its per-visit processed set never become retained scheduler state.
    """

    def __init__(self, services: DriverServices, kind: str, current: Mapping[ValidationIdentity, ProjectBinding]):
        if kind not in _ORDINARY:
            raise ValueError("not an ordinary service")
        self.services = services
        self.kind = kind
        self.current = current
        self.processed: set[str] = set()

    def due(self, identity: ValidationIdentity) -> bool:
        return identity.project_id not in self.processed and self.services.service_retry_is_due(
            service_key(identity, self.kind)
        )

    def completed(
        self,
        unresolved: tuple[ProjectIORequest, ...],
        mismatch: str,
        *,
        inputs: Mapping[ValidationIdentity, Mapping[str, Any]] | None = None,
        terminal_projects: Mapping[str, Any] | None = None,
        turns: dict[str, BindingTurn] | None = None,
        retry_identities: frozenset[ValidationIdentity] | None = None,
        deferred_requests: frozenset[str] = frozenset(),
    ) -> Iterator[tuple[ServiceKey, ProjectBinding, ProjectIORequest, ProjectIOResult]]:
        if (self.kind in ACTIVATION_OPERATIONS) != (inputs is not None):
            raise ValueError("missing or unexpected service inputs")
        services = self.services
        services.started_requests.intersection_update(request.request_id for request in unresolved)
        for request in unresolved:
            if request.operation_kind != self.kind:
                continue
            if self.kind == "authority_terminal_publish" and (
                terminal_projects is None or request.project_id not in terminal_projects
            ):
                continue
            identity = services.request_identity(request)
            key = service_key(identity, self.kind)
            binding = self.current.get(identity)
            if request.request_id in deferred_requests:
                continue
            if binding is None or (inputs is not None and not _matches(request, inputs[identity])):
                if self._resolve(request, key):
                    services.started_requests.discard(request.request_id)
                    if self.kind in ACTIVATION_OPERATIONS:
                        services.clear_service_failure(key)
                    if turns is not None:
                        turns.pop(request.request_id, None)
                continue
            self.processed.add(binding.project_id)
            result = services.result_for_consumption(
                request,
                key,
                mismatch_message=mismatch,
                allow_retry=retry_identities is None or identity in retry_identities,
            )
            if result is None:
                continue
            consumed = services.executor.consume(request.request_id, request)
            if consumed is not None:
                yield key, binding, request, consumed

    def _resolve(self, request: ProjectIORequest, key: ServiceKey) -> bool:
        services = self.services
        executor = services.executor
        if self.kind == ReadyIndexBuildPolicy.kind:
            return executor.resolve_stale_scheduler_work(request)
        if self.kind not in ACTIVATION_OPERATIONS:
            return executor.resolve_stale_request(request.request_id, request)
        result = executor.load_result(request.request_id)
        retry = (
            self.kind in AUTHORITY_MUTATION_OPERATION_KINDS
            and result is not None
            and result.status == "retryable_error"
        )
        if retry:
            if key not in services.service_ledger.backoffs:
                services.record_service_failure(key)
                return False
            if not services.service_retry_is_due(key):
                return False
        name = (
            PREVALIDATION_RESOLVER_NAMES[self.kind]
            if self.kind in PREVALIDATION_ACTIVATION
            else "resolve_stale_request"
        )
        try:
            resolved = getattr(executor, name)(request.request_id, request)
        except (OSError, RuntimeError, ValueError):
            resolved = False
        if not resolved and retry:
            services.record_service_failure(key)
        return resolved

    def offer(
        self,
        identity: ValidationIdentity,
        revision: int,
        *parts: str,
        parameters: Mapping[str, Any] | None = None,
        capture: Capture | None = None,
        deadline: float | None = None,
        is_settled_recheck: bool = False,
    ) -> None:
        self.services.enqueue_admission_intent(
            identity,
            self.kind,
            partial(
                _grant,
                self.services,
                service_key(identity, self.kind),
                self.current[identity],
                revision,
                parameters or {},
                capture,
            ),
            *parts,
            deadline=deadline,
            is_settled_recheck=is_settled_recheck,
        )


def _grant(
    services: DriverServices,
    key: ServiceKey,
    binding: ProjectBinding,
    registry_revision: int,
    parameters: Mapping[str, Any],
    capture: Capture | None,
) -> None:
    identity, operation_kind, _, _ = key
    if (
        operation_kind in {"activation_consumer_register", "activation_consumer_ack"}
        and services.runtime.working_set.activation_consumer_retired_at(binding) is not None
    ):
        return
    if operation_kind == "activation_observe" and not services.runtime.working_set.is_activation_observation_due(
        binding,
        replay_epoch=parameters["replay_epoch"],
        replay_sequence=parameters["replay_sequence"],
    ):
        return
    executor = services.executor
    try:
        prepare = getattr(executor, f"prepare_{operation_kind}")
        if operation_kind == "scheduling_readiness_publish":
            request = prepare(binding, registry_revision, parameters)
        else:
            fields = BACKGROUND_INPUTS.get(operation_kind)
            excluded = {"machine_name"}
            if operation_kind == "authority_service":
                excluded.add("service_action")
            elif operation_kind == "authority_running_publish":
                excluded.add("source_revisions")
            kwargs = (
                {k: v for k, v in parameters.items() if k not in excluded}
                if fields is None
                else {k: parameters[k] for k in fields}
            )
            request = prepare(binding, registry_revision, **kwargs)
        if capture is not None and operation_kind in ACTIVATION_OPERATIONS:
            capture(request, identity, binding)
    except (OSError, RuntimeError, ValueError):
        services.record_service_failure(key)
        return
    if capture is not None and operation_kind not in ACTIVATION_OPERATIONS:
        capture(request, identity, binding)
    services.start_service(request, key)
