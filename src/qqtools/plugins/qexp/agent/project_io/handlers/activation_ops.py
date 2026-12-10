"""Activation observation, consumer mutation, retirement, and readiness handlers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ....layout import load_root_config
from ....runtime.project_activation import read_project_activation
from ....runtime.project_activation_consumers import (
    ACTIVATION_CONSUMER_GENERATION_RETIRED,
    ActivationConsumerGenerationRetired,
    ActivationConsumerProcessFenced,
    ack_consumer,
    read_consumer_progress,
    register_consumer,
)
from ....runtime.records import utc_now
from ....runtime.registration_authority import RegistrationIdentity
from ...bindings import ProjectBinding
from ...dispatch_probe import PrimaryProbeSession
from ...primary_probe_transport import encode_probe_session
from ..fence import (
    BindingAuthorityChanged,
    MutationFence,
    claim_binding_is_current,
    current_registry_binding,
    read_worker_registry,
    validate_binding,
)
from ..protocol import ProjectIORequest
from .machine_ops import request_registration_guard
from .scheduler_ops import _scheduler_quiescence_probe


def _activation_checkpoint_observe(
    request: ProjectIORequest,
    _runtime_root: Path,
    _paths: dict[str, Path],
    _fence: MutationFence,
) -> dict[str, Any]:
    from ....runtime.project_activation import observe_project_activation

    return observe_project_activation(
        Path(request.canonical_shared_root),
        replay_epoch=request.parameters["replay_epoch"],
        replay_sequence=request.parameters["replay_sequence"],
    )


def _activation_consumer_mutation(
    request: ProjectIORequest,
    runtime_root: Path,
    _paths: dict[str, Path],
    fence: MutationFence,
) -> dict[str, Any]:
    """Commit one fenced consumer mutation for the exact current machine binding."""
    parameters = request.parameters
    root = Path(request.canonical_shared_root)
    cfg = load_root_config(root, parameters["machine_name"])
    if cfg.shared_root != root:
        raise ValueError("Project shared root was redirected before activation consumer mutation.")

    def rejection(outcome: str, reason: str) -> dict[str, Any]:
        evidence = {"outcome": outcome, "acknowledgement": None, "reason": reason}
        if outcome == "retired":
            evidence["retired_at"] = utc_now()
        return evidence

    def require_current() -> ProjectBinding | None:
        fence.check_epoch()
        return current_registry_binding(request, runtime_root)

    identity = {
        "runtime_id": request.runtime_id,
        "project_id": request.project_id,
        "registration_generation": request.registration_generation,
    }

    with request_registration_guard(request, runtime_root, cfg, fence) as registration:
        if registration is None:
            if require_current() is not None:
                record = read_consumer_progress(cfg.shared_root, **identity)
                if record is not None and record["project_activation_consumer"]["state"] == "retired":
                    if require_current() is None:
                        return rejection("stale", "binding_fence")
                    if (
                        request.operation_kind == "activation_consumer_ack"
                        and record["project_activation_consumer"]["process_fence"] != parameters["process_fence"]
                    ):
                        return rejection("stale", "process_fence")
                    return rejection("retired", ACTIVATION_CONSUMER_GENERATION_RETIRED)
            if fence.write_possible:
                raise BindingAuthorityChanged
            return rejection("stale", "binding_fence")

        fence.binding_checker = lambda: (
            require_current() is not None and claim_binding_is_current(request, runtime_root, cfg)
        )

        try:
            if request.operation_kind == "activation_consumer_register":
                record = register_consumer(
                    cfg.shared_root,
                    **identity,
                    process_fence=parameters["process_fence"],
                    before_shared_write=fence.before_write,
                )
                return {"outcome": "registered", "acknowledgement": record["project_activation_consumer"]["ack"]}
            record = ack_consumer(
                cfg.shared_root,
                **identity,
                process_fence=parameters["process_fence"],
                epoch=parameters["epoch"],
                sequence=parameters["sequence"],
                reconstructed_floor=parameters["reconstructed_floor"],
                require_current=parameters["require_current"],
                before_shared_write=fence.before_write,
            )
            return {"outcome": "acknowledged", "acknowledgement": record["project_activation_consumer"]["ack"]}
        except ActivationConsumerGenerationRetired:
            if require_current() is None:
                return rejection("stale", "binding_fence")
            return rejection("retired", ACTIVATION_CONSUMER_GENERATION_RETIRED)
        except ActivationConsumerProcessFenced:
            if require_current() is None:
                return rejection("stale", "binding_fence")
            return rejection("stale", "process_fence")


def _verify_scheduling_path(request: ProjectIORequest, runtime_root: Path) -> tuple[bool, dict[str, Any] | None]:
    from ....runtime.attempt_logs import log_admission_status

    validate_binding(request, runtime_root)
    root = Path(request.canonical_shared_root)
    if log_admission_status(root)["state"] != "ready":
        return False, None
    expected = request.parameters["activation"]["checkpoint"]

    def is_activation_current() -> bool:
        value = read_project_activation(root)
        if value is None:
            return expected is None
        current = value["project_activation"]
        return expected == {"epoch": current["epoch"], "sequence": current["sequence"]}

    if not is_activation_current():
        return False, None
    from ....runtime.upgrade.framework import project_upgrade_status

    upgrade = project_upgrade_status(load_root_config(root, request.parameters["machine_name"]))
    if upgrade.get("admission_blocked") or upgrade.get("state") in {"repair_required", "inaccessible"}:
        return False, None
    probe_state = request.parameters["probe_state"] or encode_probe_session(
        PrimaryProbeSession(), request.project_id, "gpu"
    )
    scan = _scheduler_quiescence_probe(request, runtime_root, probe_state=probe_state)
    if not is_activation_current():
        return False, None
    if scan["state"] == "pending":
        return False, scan["probe_state"]
    return scan["state"] in {"quiescent", "active"}, None


def _scheduling_readiness_publish(
    request: ProjectIORequest,
    runtime_root: Path,
    _paths: dict[str, Path],
    fence: MutationFence,
) -> dict[str, Any]:
    """Recheck independent intake evidence without attempting to consume or acknowledge an event."""
    from ....notifications import deliver_project_readiness_event
    from ....runtime.project_readiness import publish_project_readiness

    root = Path(request.canonical_shared_root)
    parameters = request.parameters
    cfg = load_root_config(root, parameters["machine_name"])
    if cfg.shared_root != root:
        raise ValueError("Project shared root was redirected before scheduling readiness publication.")

    def current_binding() -> ProjectBinding:
        fence.check_epoch()
        current = current_registry_binding(request, runtime_root)
        if current is None:
            raise BindingAuthorityChanged
        return current

    fence.binding_checker = lambda: current_registry_binding(request, runtime_root) is not None
    binding = current_binding()
    identity = RegistrationIdentity(
        request.project_id, request.registration_generation, request.runtime_id, str(runtime_root)
    )
    continuation = None
    retired_at = None
    status, reason, confirmed_at = "unknown", "scheduling_verification_pending", None
    try:
        progress = read_consumer_progress(
            root,
            runtime_id=request.runtime_id,
            project_id=request.project_id,
            registration_generation=request.registration_generation,
        )
        consumer = progress["project_activation_consumer"] if progress is not None else None
        if consumer is not None and consumer["state"] == "retired":
            status, reason = "blocked", ACTIVATION_CONSUMER_GENERATION_RETIRED
            confirmed_at = utc_now()
            first_detected = parameters["retired_at"]
            retired_at = min(first_detected, confirmed_at) if first_detected is not None else confirmed_at
        elif parameters["retired_at"] is None:
            if binding.enabled and parameters["activation"] is not None and consumer is not None:
                if consumer["process_fence"] == parameters["process_fence"]:
                    verified, continuation = _verify_scheduling_path(request, runtime_root)
                    if verified:
                        status, reason = "ready", "scheduling_path_verified"
            if status != "ready" and parameters["recovery_reason"] is not None:
                status, reason = "recovering", parameters["recovery_reason"]
            elif not binding.enabled:
                reason = "scheduling_binding_disabled"
            confirmed_at = utc_now()
    except (OSError, RuntimeError, ValueError):
        # Keep the last verified statement on a transient read failure. Its
        # confirmation time still ages out independently of this publication.
        confirmed_at = None

    with fence.scope(cfg.shared_root):
        publish_project_readiness(
            cfg,
            identity,
            expected_activation=parameters["activation"] if status == "ready" else None,
            status=status,
            reason=reason,
            confirmed_at=confirmed_at,
            first_detected_at=retired_at,
            process_fence=parameters["process_fence"],
            before_write=fence.before_write,
            deliver_event=deliver_project_readiness_event,
        )
    fence.require_current()
    return {"retired_at": retired_at, "probe_state": continuation}


def _activation_consumer_retirement(
    request: ProjectIORequest,
    runtime_root: Path,
    _paths: dict[str, Path],
    fence: MutationFence,
) -> dict[str, Any]:
    """Retire one exact generation after proving its durable local removal."""
    from ....runtime.project_activation_consumers import retire_consumer_after_registration_removal

    def binding_is_exact(binding: ProjectBinding) -> bool:
        return (
            binding.runtime_instance_id == request.runtime_id
            and binding.project_id == request.project_id
            and binding.registration_generation == request.registration_generation
            and str(binding.shared_root) == request.canonical_shared_root
            and binding.machine_name == request.parameters["machine_name"]
            and binding.runtime_root == str(runtime_root)
        )

    def require_absent() -> bool:
        fence.check_epoch()
        revision, bindings = read_worker_registry(runtime_root)
        if revision < request.registry_revision:
            raise RuntimeError("machine registry revision moved backwards during consumer retirement")
        return not any(binding_is_exact(binding) for binding in bindings)

    if not require_absent():
        return {"outcome": "stale", "consumer_existed": False}

    shared_root = Path(request.canonical_shared_root)
    fence.binding_checker = require_absent
    with fence.scope(shared_root):
        record = retire_consumer_after_registration_removal(
            shared_root,
            runtime_id=request.runtime_id,
            project_id=request.project_id,
            registration_generation=request.registration_generation,
            before_shared_write=fence.before_write,
        )
    fence.check_epoch()
    return {"outcome": "retired", "consumer_existed": record is not None}
