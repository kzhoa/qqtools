"""In-memory ownership for machine primary-probe route state."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from types import MappingProxyType
from typing import TYPE_CHECKING, TypeAlias

from ..machine_dispatch_plan import (
    PrimaryProbeRouteDecision,
    PrimaryProbeRouteState,
    begin_primary_probe_route,
    finish_primary_probe_route,
)
from .inventory import BindingIndex

if TYPE_CHECKING:
    from ..runtime.ready import ReadyCursor
    from .context import MachineRuntime, ProjectBinding
    from .inventory import InventoryReconciliation
    from .primary_demand import PrimaryDemandProbe
    from .project_io.supervision.coordinator import AttemptSupervisionCoordinator

RouteKey: TypeAlias = tuple[str, str, str]

_PRIMARY_PROBE_FAULT_REASONS = frozenset(
    {
        "registry_unreadable",
        "project_not_probeable",
        "ready_index_unreadable",
        "ready_index_unresolved",
        "group_ready_members_unresolved",
        "index_unreadable",
        "marker_unreadable",
        "task_truth_unreadable",
        "group_unreadable",
        "task_invalid",
        "route_mismatch",
        "marker_invalid",
        "marker_identity_invalid",
        "submission_identity_missing",
        "submission_missing",
        "submission_invalid",
        "submission_state_invalid",
        "group_missing",
        "group_invalid",
        "dependency_invalid",
    }
)


@dataclass(frozen=True, slots=True)
class DependencyRecheck:
    """Temporary progress for a dependency-only primary candidate recheck."""

    cursor: ReadyCursor | None
    is_active: bool = False
    started_at_route_start: bool = False


@dataclass(frozen=True, slots=True)
class PrimaryProbeRoute:
    """Immutable baseline and dependency-recheck state for one route."""

    cursor: ReadyCursor | None
    revision: int | None
    is_complete: bool
    recheck: DependencyRecheck | None = None
    min_exceeded_visible_needed: int | None = None
    limit_blocked_group_usage: tuple[tuple[str, int], ...] = ()
    min_aggregation_needed: int | None = None

    def __post_init__(self) -> None:
        if self.revision is not None and (not isinstance(self.revision, int) or self.revision < 0):
            raise ValueError("ready route revision must not be negative.")


@dataclass(slots=True)
class _LaneState:
    route_keys: tuple[RouteKey, ...] = ()
    pending: set[RouteKey] | None = None
    next_recheck_key: RouteKey | None = None

    def __post_init__(self) -> None:
        if self.pending is None:
            self.pending = set()


class PrimaryProbeSession:
    """Own process-local primary-probe route transitions for every dispatch lane."""

    def __init__(self) -> None:
        self._routes: dict[RouteKey, PrimaryProbeRoute] = {}
        self._lanes: dict[str, _LaneState] = {}

    def begin_round(self, lane: str, route_keys: Iterable[RouteKey]) -> tuple[RouteKey, ...]:
        """Reconcile one lane's participating routes and return its pending routes."""
        participating = tuple(dict.fromkeys(route_keys))
        state = self._lanes.setdefault(lane, _LaneState())
        state.route_keys = participating
        state.pending.intersection_update(participating)
        state.pending.update(key for key in participating if not self.route(key).is_complete)
        state.pending.update(
            key for key in participating if self.route(key).recheck is not None and self.route(key).recheck.is_active
        )
        if not state.pending:
            state.pending.update(participating)
        return tuple(key for key in participating if key in state.pending)

    def next_recheck(self, lane: str) -> RouteKey | None:
        """Fairly select and activate one dependency recheck once baselines complete."""
        state = self._lanes.get(lane)
        if state is None or not state.route_keys:
            return None
        if any(not self.route(key).is_complete for key in state.route_keys):
            return None
        active = [
            key for key in state.route_keys if self.route(key).recheck is not None and self.route(key).recheck.is_active
        ]
        if active:
            return active[0]
        candidates = [key for key in state.route_keys if self.route(key).recheck is not None]
        if not candidates:
            return None

        start_index = 0
        if state.next_recheck_key in state.route_keys:
            start_index = state.route_keys.index(state.next_recheck_key)
        for offset in range(len(state.route_keys)):
            index = (start_index + offset) % len(state.route_keys)
            key = state.route_keys[index]
            route = self.route(key)
            if route.recheck is None:
                continue
            next_index = (index + 1) % len(state.route_keys)
            state.next_recheck_key = state.route_keys[next_index]
            state.pending.discard(key)
            self._routes[key] = PrimaryProbeRoute(
                route.cursor,
                route.revision,
                route.is_complete,
                DependencyRecheck(
                    route.recheck.cursor,
                    is_active=True,
                    started_at_route_start=route.recheck.cursor is None,
                ),
                route.min_exceeded_visible_needed,
                route.limit_blocked_group_usage,
                route.min_aggregation_needed,
            )
            return key
        return None

    def route(self, key: RouteKey) -> PrimaryProbeRoute:
        """Return an immutable route record, defaulting to an uninitialized route."""
        return self._routes.get(key, PrimaryProbeRoute(None, None, False))

    def begin_route(self, key: RouteKey, observed_revision: int | None) -> PrimaryProbeRouteDecision:
        """Apply the pure before-scan revision reduction and replace route state."""
        current = self.route(key)
        decision = begin_primary_probe_route(
            PrimaryProbeRouteState(current.cursor, current.revision, current.is_complete),
            observed_revision,
        )
        if decision.has_index_changed:
            recheck = None
            min_exceeded = None
            limit_usage: tuple[tuple[str, int], ...] = ()
            min_agg = None
        else:
            recheck = current.recheck
            min_exceeded = current.min_exceeded_visible_needed
            limit_usage = current.limit_blocked_group_usage
            min_agg = current.min_aggregation_needed
        self._routes[key] = PrimaryProbeRoute(
            decision.state.cursor,
            decision.state.revision,
            decision.state.is_complete,
            recheck,
            min_exceeded,
            limit_usage,
            min_agg,
        )
        state = self._lane_for_key(key)
        if decision.should_scan:
            state.pending.add(key)
        else:
            state.pending.discard(key)
        return decision

    def record_progress(self, key: RouteKey, cursor: ReadyCursor | None) -> None:
        """Record baseline or active-recheck progress without crossing their state boundary."""
        current = self.route(key)
        if current.recheck is not None and current.recheck.is_active:
            self._routes[key] = PrimaryProbeRoute(
                current.cursor,
                current.revision,
                current.is_complete,
                DependencyRecheck(
                    cursor,
                    is_active=True,
                    started_at_route_start=current.recheck.started_at_route_start,
                ),
                current.min_exceeded_visible_needed,
                current.limit_blocked_group_usage,
                current.min_aggregation_needed,
            )
            return
        self._routes[key] = PrimaryProbeRoute(
            cursor,
            current.revision,
            False,
            current.recheck,
            current.min_exceeded_visible_needed,
            current.limit_blocked_group_usage,
            current.min_aggregation_needed,
        )
        self._lane_for_key(key).pending.add(key)

    def record_route_witness(
        self,
        key: RouteKey,
        *,
        exceeded_visible: int | None = None,
        limit_blocked_group: tuple[str, int] | None = None,
        aggregation_needed: int | None = None,
    ) -> None:
        """Accumulate witness minima for skipped primary candidates on one route."""
        current = self.route(key)
        min_exceeded = current.min_exceeded_visible_needed
        if exceeded_visible is not None and (min_exceeded is None or exceeded_visible < min_exceeded):
            min_exceeded = exceeded_visible
        min_agg = current.min_aggregation_needed
        if aggregation_needed is not None and (min_agg is None or aggregation_needed < min_agg):
            min_agg = aggregation_needed
        usage = dict(current.limit_blocked_group_usage)
        if limit_blocked_group is not None:
            group_name, used_gpus = limit_blocked_group
            prev = usage.get(group_name)
            if prev is None or used_gpus < prev:
                usage[group_name] = used_gpus
        self._routes[key] = PrimaryProbeRoute(
            current.cursor,
            current.revision,
            current.is_complete,
            current.recheck,
            min_exceeded,
            tuple(sorted(usage.items())),
            min_agg,
        )

    def aggregated_witness(self, keys: Iterable[RouteKey]) -> dict[str, object]:
        """Aggregate persisted route-level emptiness witnesses across participating routes."""
        min_exceeded: int | None = None
        min_agg: int | None = None
        limit_usage: dict[str, int] = {}
        for key in keys:
            route = self.route(key)
            if route.min_exceeded_visible_needed is not None and (
                min_exceeded is None or route.min_exceeded_visible_needed < min_exceeded
            ):
                min_exceeded = route.min_exceeded_visible_needed
            if route.min_aggregation_needed is not None and (min_agg is None or route.min_aggregation_needed < min_agg):
                min_agg = route.min_aggregation_needed
            for group_name, used_gpus in route.limit_blocked_group_usage:
                prev = limit_usage.get(group_name)
                if prev is None or used_gpus < prev:
                    limit_usage[group_name] = used_gpus
        return {
            "min_aggregation_needed": min_agg,
            "min_exceeded_visible_needed": min_exceeded,
            "limit_blocked_group_usage": limit_usage,
        }

    def hold_candidate(self, key: RouteKey, cursor: ReadyCursor | None) -> None:
        """Retain a real primary-demand candidate at its resume position."""
        current = self.route(key)
        self._routes[key] = PrimaryProbeRoute(
            cursor,
            current.revision,
            False,
            None,
            current.min_exceeded_visible_needed,
            current.limit_blocked_group_usage,
            current.min_aggregation_needed,
        )
        self._lane_for_key(key).pending.add(key)

    def record_dependency_wait(self, key: RouteKey, cursor: ReadyCursor | None) -> None:
        """Retain or advance dependency-only recheck progress."""
        current = self.route(key)
        if current.recheck is not None and current.recheck.is_active:
            recheck = DependencyRecheck(
                cursor,
                is_active=True,
                started_at_route_start=current.recheck.started_at_route_start,
            )
        elif current.recheck is None:
            recheck = DependencyRecheck(cursor)
        else:
            recheck = current.recheck
        self._routes[key] = PrimaryProbeRoute(
            current.cursor,
            current.revision,
            current.is_complete,
            recheck,
            current.min_exceeded_visible_needed,
            current.limit_blocked_group_usage,
            current.min_aggregation_needed,
        )

    def finish_route(self, key: RouteKey, observed_revision: int) -> PrimaryProbeRouteDecision:
        """Finalize a baseline scan and reconcile its revision atomically."""
        current = self.route(key)
        decision = finish_primary_probe_route(
            PrimaryProbeRouteState(current.cursor, current.revision, True),
            observed_revision,
        )
        recheck = None if decision.has_index_changed else current.recheck
        min_exceeded = None if decision.has_index_changed else current.min_exceeded_visible_needed
        limit_usage = () if decision.has_index_changed else current.limit_blocked_group_usage
        min_agg = None if decision.has_index_changed else current.min_aggregation_needed
        self._routes[key] = PrimaryProbeRoute(
            decision.state.cursor,
            decision.state.revision,
            decision.state.is_complete,
            recheck,
            min_exceeded,
            limit_usage,
            min_agg,
        )
        state = self._lane_for_key(key)
        if decision.state.is_complete:
            state.pending.discard(key)
        else:
            state.pending.add(key)
        return decision

    def finish_recheck(self, key: RouteKey, *, has_waiting_candidate: bool) -> None:
        """Finish active dependency progress while preserving the completed baseline."""
        current = self.route(key)
        if current.recheck is None or not current.recheck.is_active:
            raise ValueError("route does not have an active dependency recheck")
        if has_waiting_candidate:
            recheck = DependencyRecheck(current.recheck.cursor)
        elif current.recheck.started_at_route_start:
            recheck = None
        else:
            recheck = DependencyRecheck(None)
        self._routes[key] = PrimaryProbeRoute(
            current.cursor,
            current.revision,
            current.is_complete,
            recheck,
            current.min_exceeded_visible_needed,
            current.limit_blocked_group_usage,
            current.min_aggregation_needed,
        )
        self._lane_for_key(key).pending.discard(key)

    def completed_revisions(
        self,
        lane: str,
        route_keys: Iterable[RouteKey],
    ) -> Mapping[RouteKey, int] | None:
        """Return an immutable revision snapshot when every required route is complete."""
        state = self._lanes.get(lane)
        if state is None:
            return None
        required = tuple(dict.fromkeys(route_keys))
        snapshot: dict[RouteKey, int] = {}
        for key in required:
            route = self.route(key)
            if not route.is_complete or not isinstance(route.revision, int):
                return None
            snapshot[key] = route.revision
        return MappingProxyType(snapshot)

    def invalidate_routes(self, route_keys: Iterable[RouteKey]) -> None:
        """Reset exactly the specified routes and make them pending in their lanes."""
        for key in dict.fromkeys(route_keys):
            self._routes[key] = PrimaryProbeRoute(None, None, False)
            self._lane_for_key(key).pending.add(key)

    def snapshot_lane(
        self, lane: str
    ) -> tuple[Mapping[RouteKey, PrimaryProbeRoute], tuple[RouteKey, ...], RouteKey | None]:
        """Expose detached typed state for a bounded worker continuation."""
        state = self._lanes.get(lane, _LaneState())
        routes = {key: route for key, route in self._routes.items() if key[2] == lane}
        pending = tuple(key for key in state.route_keys if key in state.pending)
        return MappingProxyType(routes), pending, state.next_recheck_key

    def restore_lane(
        self,
        lane: str,
        routes: Mapping[RouteKey, PrimaryProbeRoute],
        pending: Iterable[RouteKey],
        next_recheck_key: RouteKey | None,
    ) -> None:
        """Replace one lane from a validated typed continuation."""
        keys = tuple(routes)
        pending_keys = set(pending)
        if any(key[2] != lane for key in keys) or not pending_keys.issubset(keys):
            raise ValueError("probe continuation routes do not match the lane.")
        if next_recheck_key is not None and next_recheck_key not in routes:
            raise ValueError("probe continuation recheck route is unknown.")
        self._routes = {key: route for key, route in self._routes.items() if key[2] != lane}
        self._routes.update(routes)
        self._lanes[lane] = _LaneState(keys, pending_keys, next_recheck_key)

    def _lane_for_key(self, key: RouteKey) -> _LaneState:
        return self._lanes.setdefault(key[2], _LaneState())


def _enablement_reconciliation_probe(
    runtime: MachineRuntime,
    reconciliation: InventoryReconciliation | None,
) -> dict[str, object]:
    """Translate one exact registry/inventory observation into derived evidence."""
    runtime_id = runtime.instance_id
    base_identity: dict[str, object] = {
        "producer": "enablement_reconciliation",
        "component": "scheduler",
        "stage": "reconciliation",
        "check": "enablement",
        "runtime_id": runtime_id,
    }
    if reconciliation is None:
        identity = {
            **base_identity,
            "reason_code": "registry_enablement_unknown",
            "scope_type": "machine",
        }
        return {
            "identity": identity,
            "outcome": "blocked",
            "coverage": "unknown",
            "source_revision": {},
            "details": {"progress": "blocked"},
            "findings": (
                {
                    "identity": identity,
                    "severity": "fault",
                    "source_revision": {},
                    "details": {"progress": "blocked"},
                },
            ),
            "covered_bindings": [],
        }

    source_revision = {
        "registry_revision": reconciliation.registry_revision,
        "inventory_revision": reconciliation.inventory_revision,
    }
    findings: list[dict[str, object]] = []
    mirror_incomplete = "inventory_mirror_incomplete" in reconciliation.blockers
    mirror_reason = "inventory_mirror_incomplete" if mirror_incomplete else "enablement_mirror_diverged"
    binding_index = BindingIndex(reconciliation.bindings)
    entries_by_exact_binding = {(entry.project_id, entry.shared_root): entry for entry in reconciliation.entries}
    for binding in reconciliation.bindings:
        entry = entries_by_exact_binding.get((binding.project_id, binding.shared_root))
        _exact_binding, conflict = binding_index.match(entry) if entry is not None else (None, True)
        if entry is not None and not conflict and entry.enabled == binding.enabled:
            continue
        identity: dict[str, object] = {
            **base_identity,
            "reason_code": mirror_reason,
            "scope_type": "project",
            "project_id": binding.project_id,
            "registry_revision": reconciliation.registry_revision,
        }
        if binding.registration_generation is not None:
            identity["registration_generation"] = binding.registration_generation
        findings.append(
            {
                "identity": identity,
                "severity": "fault",
                "source_revision": source_revision,
                "details": {
                    "progress": ("mirror_write_pending" if mirror_incomplete and entry is not None else "blocked")
                },
            }
        )
    if not reconciliation.converged and not findings:
        findings.append(
            {
                "identity": {
                    **base_identity,
                    "reason_code": mirror_reason,
                    "scope_type": "machine",
                    "registry_revision": reconciliation.registry_revision,
                },
                "severity": "fault",
                "source_revision": source_revision,
                "details": {"progress": "blocked"},
            }
        )
    decision_identity: dict[str, object] = {
        **base_identity,
        "reason_code": "enablement_converged" if reconciliation.converged else mirror_reason,
        "scope_type": "machine",
        "registry_revision": reconciliation.registry_revision,
    }
    return {
        "identity": decision_identity,
        "outcome": "converged" if reconciliation.converged else "blocked",
        "coverage_observed_at": datetime.now(timezone.utc).isoformat(),
        "coverage": "complete",
        "source_revision": source_revision,
        "details": {"progress": "converged" if reconciliation.converged else "blocked"},
        "findings": findings,
        "covered_bindings": [
            {
                "project_id": binding.project_id,
                "registration_generation": binding.registration_generation,
            }
            for binding in reconciliation.bindings
        ],
    }


def _scheduler_diagnostic_probe(
    runtime: MachineRuntime,
    *,
    lane: str,
    probe: PrimaryDemandProbe,
    registry_revision: int,
    bindings: dict[str, ProjectBinding],
    covered_project_ids: set[str],
    available_capacity: int,
    borrow_denied: bool = False,
) -> dict[str, object]:
    """Translate a completed primary probe without carrying rendered errors."""
    runtime_id = runtime.instance_id
    source_revision = {"registry_revision": registry_revision}
    findings: list[dict[str, object]] = []
    blockers: list[dict[str, object]] = []
    for diagnostic in probe.diagnostics:
        reason = diagnostic.get("reason")
        if not isinstance(reason, str) or reason not in _PRIMARY_PROBE_FAULT_REASONS:
            continue
        project_id = diagnostic.get("project_id")
        binding = bindings.get(project_id) if isinstance(project_id, str) else None
        identity: dict[str, object] = {
            "producer": "primary_probe",
            "reason_code": reason,
            "component": "scheduler",
            "stage": "admission",
            "check": "primary_demand",
            "scope_type": "project_route" if project_id is not None else "machine_lane",
            "runtime_id": runtime_id,
            "resource_lane": lane,
        }
        if isinstance(project_id, str):
            identity["project_id"] = project_id
        if binding is not None and binding.registration_generation is not None:
            identity["registration_generation"] = binding.registration_generation
        task_id = diagnostic.get("task_id")
        if isinstance(task_id, str):
            identity["task_id"] = task_id
        task_generation = diagnostic.get("task_generation")
        if type(task_generation) is int:
            identity["task_generation"] = task_generation
        route_scope = diagnostic.get("route_scope")
        if isinstance(route_scope, str):
            identity["route_scope"] = route_scope
        details: dict[str, object] = {}
        exception_type = diagnostic.get("exception_type")
        if isinstance(exception_type, str):
            details["exception_type"] = exception_type
        findings.append(
            {
                "identity": identity,
                "severity": "fault",
                "source_revision": source_revision,
                "details": details,
            }
        )
        blockers.append(identity)
    decision_identity: dict[str, object] = {
        "producer": "primary_probe",
        "reason_code": "borrow_blocked_unresolved_primary" if borrow_denied else "primary_demand",
        "component": "scheduler",
        "stage": "admission",
        "check": "primary_demand",
        "scope_type": "machine_lane",
        "runtime_id": runtime_id,
        "resource_lane": lane,
    }
    decision_project_id = next(
        (
            item.get("project_id")
            for item in probe.diagnostics
            if isinstance(item.get("project_id"), str) and item.get("project_id") in bindings
        ),
        None,
    )
    if borrow_denied and decision_project_id is None:
        decision_project_id = next(
            (project_id for project_id, binding in sorted(bindings.items()) if binding.enabled),
            None,
        )
    if isinstance(decision_project_id, str):
        binding = bindings[decision_project_id]
        decision_identity["scope_type"] = "project_route"
        decision_identity["project_id"] = decision_project_id
        if binding.registration_generation is not None:
            decision_identity["registration_generation"] = binding.registration_generation
        route_scope = next(
            (
                item.get("route_scope")
                for item in probe.diagnostics
                if item.get("project_id") == decision_project_id and isinstance(item.get("route_scope"), str)
            ),
            None,
        )
        if route_scope in {"home", "shared"}:
            route = runtime.primary_probe.route((decision_project_id, route_scope, lane))
        else:
            route = next(
                (
                    runtime.primary_probe.route((decision_project_id, scope, lane))
                    for scope in ("shared", "home")
                    if runtime.primary_probe.route((decision_project_id, scope, lane)).revision is not None
                ),
                None,
            )
        if route is not None and route.revision is not None:
            decision_identity["ready_revision"] = route.revision
            source_revision["ready_revision"] = route.revision
    if borrow_denied:
        decision_identity["registry_revision"] = registry_revision
    return {
        "identity": decision_identity,
        "outcome": "blocked" if borrow_denied else probe.state,
        "coverage": "complete" if probe.state == "no_primary_demand" else "incomplete",
        "capacity_context": {"available": available_capacity},
        "blocker_identities": blockers,
        "source_revision": source_revision,
        "details": {"probe_state": probe.state},
        "findings": findings,
        "covered_bindings": [
            {
                "project_id": project_id,
                "registration_generation": bindings[project_id].registration_generation,
            }
            for project_id in sorted(covered_project_ids)
            if project_id in bindings
        ],
    }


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


__all__ = [
    "DependencyRecheck",
    "PrimaryProbeRoute",
    "PrimaryProbeSession",
    "RouteKey",
    "_PRIMARY_PROBE_FAULT_REASONS",
    "_enablement_reconciliation_probe",
    "_scheduler_diagnostic_probe",
    "_termination_convergence_probe",
]
