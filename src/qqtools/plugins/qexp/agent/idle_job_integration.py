"""Connect machine dispatch evidence to the machine-local Idle Job supervisor."""

from __future__ import annotations

import time
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack, closing, contextmanager
from functools import partial
from typing import Any

from ..runtime.resources.cpu_lane import cpu_reservation_snapshot
from ..runtime.resources.reservations import reservation_snapshot
from . import dispatch_loop as _dispatch
from .context import MachineRuntime, ProjectBinding
from .helpers import _observe_unregistered_partitions
from .idle_guard_digest import IDLE_DECISION_SECONDS, idle_guard_digest
from .idle_job import IdleDecisionEvidence, IdleJobSupervisor
from .idle_job_config import load_idle_job_config
from .idle_job_demand import idle_job_capacity_key
from .idle_job_diagnostics import build_demand_observation
from .launch_handoff_state import LaunchHandoffState
from .project_io.controller import ProjectIOController
from .project_io.executor import ProjectIOExecutor

_ORDINARY_ERRORS = (AttributeError, OSError, RuntimeError, TypeError, ValueError, KeyError)
_DEMANDS = frozenset({"idle", "busy", "unknown"})


def _policy_value(policy: object, key: str, default: Any = None) -> Any:
    if isinstance(policy, Mapping):
        return policy.get(key, default)
    return getattr(policy, key, default)


def _safe_tick(
    supervisor: IdleJobSupervisor,
    demand: str,
    *,
    gpu_policy: object = None,
    launch_allowed: bool = True,
    demand_detail: Mapping[str, Any] | None = None,
    agent_instance_id: str | None = None,
    expected_handoff_revision: int | None = None,
    decision_evidence: IdleDecisionEvidence | None = None,
    decision_guard: AbstractContextManager[bool] | None = None,
    decision_deadline: float | None = None,
) -> dict[str, Any]:
    """Tick the supervisor while keeping ordinary integration failures fail-closed."""

    def observe(selected_demand: str, detail: Mapping[str, Any] | None) -> None:
        try:
            setter = getattr(supervisor, "set_demand_observation", None)
            if callable(setter):
                setter(selected_demand, detail, agent_instance_id=agent_instance_id)
        except _ORDINARY_ERRORS:
            pass

    observe(demand, demand_detail)
    try:
        tick = supervisor.tick
        if expected_handoff_revision is not None:
            tick = partial(tick, expected_handoff_revision=expected_handoff_revision)
        if decision_evidence is not None:
            tick = partial(
                tick,
                decision_evidence=decision_evidence,
                decision_guard=decision_guard,
                decision_deadline=decision_deadline,
            )
        status = tick(demand=demand, gpu_policy=gpu_policy, launch_allowed=launch_allowed)
        return dict(status) if isinstance(status, Mapping) else {}
    except _ORDINARY_ERRORS:
        if demand != "unknown":
            observe("unknown", build_demand_observation("observation_failed"))
            try:
                status = supervisor.tick(demand="unknown")
                return dict(status) if isinstance(status, Mapping) else {}
            except _ORDINARY_ERRORS:
                pass
        observe("unknown", None)
        return {}


def _tick_with_unknown_demand(
    supervisor: IdleJobSupervisor,
    code: str | None = None,
    *,
    agent_instance_id: str | None = None,
    runtime: MachineRuntime | None = None,
    registry_revision: int | None = None,
    project_ids: Collection[str] | None = None,
    bindings: Sequence[ProjectBinding] = (),
) -> dict[str, Any]:
    detail = None
    if code is not None:
        try:
            upgrade_bindings = upgrade_projects = None
            if (
                code == "upgrade_blocks_idle"
                and registry_revision is not None
                and getattr(runtime, "upgrade_registry_revision", None) == registry_revision
                and not getattr(runtime, "upgrade_discovery_unknown", False)
                and not isinstance(getattr(runtime, "project_io_controller", None), ProjectIOController)
            ):
                # Isolated upgrade results contain flags, so their presence supersedes the legacy cache.
                upgrade_bindings = getattr(runtime, "upgrade_binding_by_id", None)
                upgrade_projects = getattr(runtime, "upgrade_discovery_projects", None)
            controller = getattr(runtime, "project_io_controller", None)
            if code == "upgrade_blocks_idle" and isinstance(controller, ProjectIOController):
                from itertools import islice

                sample = set(islice(project_ids or (), 3))
                upgrade_bindings = {b.project_id: b for b in bindings if b.project_id in sample}
                upgrade_projects = {
                    pid: controller.upgrade_wait_detail(b, registry_revision) for pid, b in upgrade_bindings.items()
                }
            partition = getattr(runtime, "_partition_evidence", None) if code == "partition_unknown" else None
            if partition:
                project_ids = (partition[0],)
            detail = build_demand_observation(
                code,
                project_ids=project_ids,
                bindings=bindings,
                runtime_root=runtime.root if runtime is not None else None,
                upgrade_bindings=upgrade_bindings if isinstance(upgrade_bindings, Mapping) else None,
                upgrade_projects=upgrade_projects if isinstance(upgrade_projects, Mapping) else None,
            )
            if partition and partition[1].isprintable() and len(partition[1]) <= 512:
                detail["projects"][0]["evidence_path"] = partition[1]
        except _ORDINARY_ERRORS:
            detail = build_demand_observation(code)
    return _safe_tick(supervisor, "unknown", demand_detail=detail, agent_instance_id=agent_instance_id)


def _binding_recovery_is_clear(runtime: MachineRuntime, bindings: Sequence[ProjectBinding]) -> bool:
    """Check bounded recovery evidence without reading shared task state synchronously."""
    for binding in bindings:
        if binding.enabled:
            continue
        try:
            with closing(runtime.iter_recovery_blockers(binding, should_use_capture=True)) as blockers:
                if next(blockers, None) is not None:
                    return False
        except _ORDINARY_ERRORS:
            return False
    return True


def _disabled_writers_clear(runtime, bindings, revision):
    """Page through local writers once for each continuously disabled native roster."""
    from ..config_types import RootConfig
    from ..runtime.responsibility_process_capture import observe_runner_processes

    key = (revision, tuple(bindings))
    previous = getattr(runtime, "_disabled_writer_census", None)
    if previous is None or previous[0] != key:
        if previous is not None and previous[1] is not None:
            previous[1].close()

        def observations():
            for binding in bindings:
                cfg = RootConfig.from_canonical_paths(
                    binding.shared_root,
                    binding.shared_root.parent,
                    binding.machine_name,
                    runtime.project_paths(binding.project_id)["root"],
                )
                yield from observe_runner_processes(cfg)

        previous = (key, observations())
        runtime._disabled_writer_census = previous
    scan = previous[1]
    if scan is None:
        return True
    try:
        for _ in range(64):
            if next(scan):
                scan.close()
                runtime._disabled_writer_census = None
                return False
    except StopIteration:
        runtime._disabled_writer_census = (key, None)
        return True
    except _ORDINARY_ERRORS:
        scan.close()
        runtime._disabled_writer_census = None
        return False
    return False


def _first_unready_authority(runtime: MachineRuntime, bindings: Sequence[ProjectBinding]) -> ProjectBinding | None:
    ready_generations = getattr(runtime, "authority_ready_generations", None)
    for binding in bindings:
        if binding.enabled and (
            not isinstance(ready_generations, Mapping)
            or ready_generations.get(binding.project_id) != binding.registration_generation
        ):
            return binding
    return None


def _gpu_policy_observation(
    runtime: MachineRuntime,
    *,
    available_gpus: list[int] | None,
    instance_id: str,
) -> tuple[object, object, tuple[int, ...]] | None:
    """Observe GPU visibility before acquiring either machine reservation lock."""
    _reservation_policy, policy_view = _dispatch._observe_gpu_policy(
        runtime,
        available_gpus=available_gpus,
        instance_id=instance_id,
        reserved_gpu_ids=frozenset(),
    )
    return _validated_gpu_observation(_reservation_policy, policy_view)


def _validated_gpu_observation(
    reservation_policy: object, policy_view: object
) -> tuple[object, object, tuple[int, ...]] | None:
    visible_status = _policy_value(policy_view, "visible_status")
    visible = _policy_value(policy_view, "visible_gpu_ids")
    if visible is None or visible_status in {"pending", "unavailable", "invalid"}:
        return None
    if not isinstance(visible, (tuple, list)):
        return None
    if any(type(gpu_id) is not int or gpu_id < 0 for gpu_id in visible):
        return None
    actual = tuple(sorted(set(visible)))
    if len(actual) != len(visible):
        return None
    return reservation_policy, policy_view, actual


@contextmanager
def _authorize_idle_decision(
    runtime: MachineRuntime,
    controller: ProjectIOController,
    evidence: IdleDecisionEvidence,
    project_count: int,
    deadline: float,
) -> Iterator[bool]:
    """Acquire shared proof before taking the machine-local decision fences."""

    def registry_matches() -> bool:
        revision, bindings = runtime.load_registry_uncached()
        return (revision, tuple(bindings)) == (evidence.registry_revision, evidence.bindings)

    with ExitStack() as stack:
        if not stack.enter_context(
            controller.authorize_idle_job_guard(
                evidence.registry_revision, evidence.executor_epoch, evidence.checkpoint_digest, project_count, deadline
            )
        ):
            yield False
            return
        if time.monotonic() >= deadline or not stack.enter_context(
            controller.idle_executor_guard(
                evidence.executor_epoch,
                deadline=deadline,
                registry_lock_path=runtime.paths["registry_lock"],
                pre_executor_check=registry_matches,
            )
        ):
            yield False
            return
        enabled = tuple(binding for binding in evidence.bindings if binding.enabled)
        if enabled and runtime.working_set.idle_guard_checkpoint_digest(enabled) != evidence.checkpoint_digest:
            yield False
            return
        yield time.monotonic() < deadline


def advance_machine_idle_job(
    runtime: MachineRuntime,
    supervisor: IdleJobSupervisor,
    *,
    available_gpus: list[int] | None,
    instance_id: str,
    cycle_completed: bool,
    bindings: Sequence[ProjectBinding],
    registry_revision: int,
    enablement_converged: bool,
    partition_observation: str | None = None,
    use_dispatch_gpu_observation: bool = False,
) -> dict[str, Any]:
    """Advance one fail-closed Idle Job observation after a dispatch cycle.

    The function performs only machine-local evidence checks and delegates all
    Project-root demand observation to the typed ``ProjectIOController``.
    """
    decision_deadline = time.monotonic() + IDLE_DECISION_SECONDS
    controller = getattr(runtime, "project_io_controller", None)
    executor = getattr(runtime, "project_io_executor", None)
    has_guard = isinstance(controller, ProjectIOController) and isinstance(executor, ProjectIOExecutor)

    def tick_with_unknown_demand(code: str | None = None, **detail: Any) -> dict[str, Any]:
        if has_guard:
            controller.disarm_idle_job_guard()
        return _tick_with_unknown_demand(
            supervisor,
            code,
            agent_instance_id=instance_id,
            runtime=runtime,
            registry_revision=registry_revision,
            **detail,
        )

    try:
        config = load_idle_job_config(runtime)
        if not config.enabled:
            return tick_with_unknown_demand()

        # Hardware discovery is deliberately outside the reservation lock. A
        # reservation already held by training is busy evidence for both
        # lanes, even when a concurrent GPU discovery is unavailable.
        try:
            if use_dispatch_gpu_observation:
                current = runtime.cycle_gpu_observation if cycle_completed else None
                policy_observation = _validated_gpu_observation(*current) if current else None
            else:
                policy_observation = _gpu_policy_observation(
                    runtime,
                    available_gpus=available_gpus,
                    instance_id=instance_id,
                )
        except _ORDINARY_ERRORS:
            policy_observation = None
        snapshot = (
            reservation_snapshot(runtime.root, blocking=False) if has_guard else reservation_snapshot(runtime.root)
        )
        if snapshot.active or snapshot.provisional:
            if has_guard:
                controller.disarm_idle_job_guard()
            reservation_policy = policy_observation[0] if policy_observation is not None else None
            return _safe_tick(supervisor, "busy", gpu_policy=reservation_policy, agent_instance_id=instance_id)

        if not cycle_completed:
            return tick_with_unknown_demand("dispatch_cycle_incomplete")
        if not enablement_converged:
            return tick_with_unknown_demand("enablement_unready")
        if not isinstance(bindings, Sequence) or isinstance(bindings, (str, bytes, bytearray)):
            return tick_with_unknown_demand("bindings_unknown")
        observed_bindings = tuple(bindings)
        if any(not isinstance(binding, ProjectBinding) for binding in observed_bindings):
            return tick_with_unknown_demand("bindings_unknown")

        handoffs = getattr(runtime, "pending_launch_handoffs", {})
        handoff_revision, has_pending_handoffs = (
            handoffs.snapshot() if isinstance(handoffs, LaunchHandoffState) else (None, bool(handoffs))
        )
        if has_pending_handoffs:
            return tick_with_unknown_demand("launch_handoff_pending")
        if getattr(runtime, "upgrade_discovery_unknown", False):
            return tick_with_unknown_demand("upgrade_evidence_unknown")
        if upgrade_blockers := runtime.upgrade_census_blocked_projects:
            return tick_with_unknown_demand(
                "upgrade_blocks_idle", project_ids=upgrade_blockers, bindings=observed_bindings
            )
        # A disabled native binding can be awaiting its first remote enrollment
        # observation without owning any local execution. The full local
        # recovery census below still fences its writers and responsibilities.
        pending = getattr(runtime, "recovery_enrollment_pending_projects", set())
        if pending:
            from ..runtime.authority_scan import is_path_present

            native_disabled = tuple(
                binding
                for binding in observed_bindings
                if not binding.enabled
                and binding.project_id in pending
                and not is_path_present(runtime.migration_path(binding.project_id))
            )
            if native_disabled and _disabled_writers_clear(runtime, native_disabled, registry_revision):
                pending = pending.difference(binding.project_id for binding in native_disabled)
        if enrollment_blockers := pending:
            return tick_with_unknown_demand("recovery_enrollment_pending", project_ids=enrollment_blockers)
        if retry_blockers := getattr(runtime, "maintenance_retry_idle_blocked_projects", set()):
            return tick_with_unknown_demand("maintenance_retry_pending", project_ids=retry_blockers)
        if partition_observation is None:
            partition_observation = _observe_unregistered_partitions(runtime, observed_bindings)
        if partition_observation not in {"clear", "pending"}:
            return tick_with_unknown_demand("partition_unknown")
        if not _binding_recovery_is_clear(runtime, observed_bindings):
            return tick_with_unknown_demand("recovery_unknown")
        unready = _first_unready_authority(runtime, observed_bindings)
        if unready is not None:
            return tick_with_unknown_demand("authority_unready", project_ids=(unready.project_id,))

        if not isinstance(controller, ProjectIOController):
            return tick_with_unknown_demand("demand_census_unknown")
        if executor is None or controller.executor is not executor:
            return tick_with_unknown_demand("executor_unready")

        if policy_observation is None:
            return tick_with_unknown_demand("gpu_policy_unknown")
        reservation_policy, policy_view, allowed_gpu_ids = policy_observation

        cpu_policy, _cpu_reservations = (
            cpu_reservation_snapshot(runtime.root, blocking=False)
            if has_guard
            else cpu_reservation_snapshot(runtime.root)
        )
        if type(cpu_policy.revision) is not int or cpu_policy.revision < 0:
            return tick_with_unknown_demand("cpu_policy_unknown")
        if type(cpu_policy.capacity) is not int or cpu_policy.capacity < 0:
            return tick_with_unknown_demand("cpu_policy_unknown")

        enabled_bindings = tuple(binding for binding in observed_bindings if binding.enabled)
        if has_guard:
            controller.request_idle_job_guard(enabled_bindings, registry_revision)
        digest = idle_guard_digest(())
        if enabled_bindings and has_guard:
            digest = runtime.working_set.idle_guard_checkpoint_digest(enabled_bindings)
        gpu_revision = _policy_value(policy_view, "revision")
        demand, demand_executor_epoch = controller.observe_idle_job_demand(
            enabled_bindings,
            registry_revision,
            gpu_capacity=len(allowed_gpu_ids),
            cpu_capacity=cpu_policy.capacity,
            capacity_key=idle_job_capacity_key(
                gpu_revision,
                allowed_gpu_ids,
                cpu_revision=cpu_policy.revision,
                cpu_capacity=cpu_policy.capacity,
            ),
            deadline=decision_deadline,
        )
        if demand not in _DEMANDS:
            demand = "unknown"
        evidence = decision_guard = None
        unknown_code = "executor_unready" if demand_executor_epoch is None else "demand_census_unknown"
        if demand == "busy" and has_guard:
            controller.disarm_idle_job_guard(clear_census=False)
        if demand == "idle" and isinstance(supervisor, IdleJobSupervisor):
            if not has_guard or not demand_executor_epoch or type(gpu_revision) is not int or digest is None:
                demand = "unknown"
            else:
                evidence = IdleDecisionEvidence(
                    registry_revision,
                    observed_bindings,
                    gpu_revision,
                    allowed_gpu_ids,
                    cpu_policy.revision,
                    cpu_policy.capacity,
                    demand_executor_epoch,
                    digest,
                )
                decision_guard = _authorize_idle_decision(
                    runtime, controller, evidence, len(enabled_bindings), decision_deadline
                )
        return _safe_tick(
            supervisor,
            demand,
            gpu_policy=reservation_policy,
            launch_allowed=partition_observation == "clear",
            demand_detail=build_demand_observation(unknown_code) if demand == "unknown" else None,
            agent_instance_id=instance_id,
            expected_handoff_revision=handoff_revision if demand == "idle" else None,
            decision_evidence=evidence,
            decision_guard=decision_guard,
            decision_deadline=decision_deadline,
        )
    except _ORDINARY_ERRORS:
        return tick_with_unknown_demand("observation_failed")


__all__ = ["advance_machine_idle_job"]
