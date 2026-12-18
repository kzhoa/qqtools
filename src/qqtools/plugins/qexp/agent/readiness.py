"""Bounded machine-agent readiness snapshots."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from stat import S_ISREG
from typing import Any, Callable

from ..layout import validate_root_contract
from ..models import AGENT_MODE_DAEMON
from ..runtime.store import read_json
from .config import load_agent_config
from .context import MachineRuntime
from .helpers import _active_machine_identity, publication_matches_identity
from .intake_evidence import DEFAULT_START_TIMEOUT_SECONDS, _dormant_snapshot_floor, _observe_snapshot_receipt
from .inventory import BindingIndex, InventoryReconciliation, ProjectInventoryEntry, reconcile_live_bindings_locked

_PROJECT_STATUS_SAMPLE = 8


def _snapshot_observation_reason(
    path: Path,
    *,
    runtime_id: str,
    instance_id: str,
    generation: str,
    now: datetime,
    dormant_floor: datetime | None = None,
) -> str | None:
    return _observe_snapshot_receipt(
        path,
        runtime_id=runtime_id,
        instance_id=instance_id,
        generation=generation,
        now=now,
        dormant_floor=dormant_floor,
    )[0]


def machine_project_readiness(
    runtime: MachineRuntime,
    reconciliation: InventoryReconciliation | None,
    identity: tuple[int, str, int] | None,
    process_status: dict[str, Any],
    *,
    runtime_id: str,
    agent_mode: str,
    policy_revision: int,
    ready: bool,
    projects: list[dict[str, Any]],
) -> dict[str, Any]:
    """Sample current receipt evidence from only the observed machine-local roster."""
    view: dict[str, Any] = {
        "state": "inventory_unknown",
        "enabled_count": None,
        "fresh_count": None,
        "checked_count": 0,
        "affected_projects": [],
        "reason": "project_roster_unavailable",
    }
    if reconciliation is None:
        return view
    if not reconciliation.converged:
        view["reason"] = next(iter(reconciliation.blockers), "inventory_mirror_incomplete")
        return view

    bound = {(binding.project_id, binding.shared_root): binding for binding in reconciliation.bindings}
    enabled = {pair: binding for pair, binding in bound.items() if binding.enabled}
    for entry in reconciliation.entries:
        pair = (entry.project_id, entry.shared_root)
        if entry.enabled and pair not in bound:
            enabled[pair] = None
    view["enabled_count"] = len(enabled)
    if identity is None or not publication_matches_identity(process_status, identity, runtime_id):
        view.update(state="inactive", reason="agent_identity_unverified")
        return view

    inventory_revision = process_status.get("inventory_revision")
    startup_ready = (
        ready
        and process_status.get("ready") is True
        and type(inventory_revision) is int
        and inventory_revision == reconciliation.inventory_revision
        and process_status.get("observed_agent_mode") == agent_mode
        and type(process_status.get("policy_revision_requested")) is int
        and type(process_status.get("policy_revision_acknowledged")) is int
        and process_status.get("policy_revision_requested") == policy_revision
        and process_status.get("policy_revision_acknowledged") == policy_revision
    )
    view.update(state="pending", fresh_count=0, reason="startup_readiness_unverified")
    if not enabled:
        if startup_ready and agent_mode == AGENT_MODE_DAEMON:
            view.update(state="machine_only", reason=None)
        return view

    project_reports = {(report.get("project_id"), report.get("shared_root")): report for report in projects}
    now = datetime.now(timezone.utc)
    roster = sorted(enabled)
    sample = roster[:_PROJECT_STATUS_SAMPLE]
    fresh = 0
    affected = []
    for project_id, shared_root in sample:
        binding = enabled[project_id, shared_root]
        if binding is None:
            reason = "not_registered"
        else:
            reason = _snapshot_observation_reason(
                runtime.project_paths(project_id)["root"] / "snapshot-observation.json",
                runtime_id=runtime_id,
                instance_id=identity[1],
                generation=binding.registration_generation,
                now=now,
                dormant_floor=_dormant_snapshot_floor(process_status, project_id, now=now),
            )
            if reason is None:
                fresh += 1
            report = project_reports.get((project_id, str(shared_root)), {})
            eligibility = report.get("eligibility", {})
            if report.get("state") == "superseded":
                reason = "superseded"
            elif isinstance(eligibility, dict) and eligibility.get("state") in {"unregistered", "invalid", "expired"}:
                reason = eligibility["state"]
        if reason is not None:
            project_path = shared_root.parent if shared_root.name == ".qexp" else shared_root
            affected.append({"path": str(project_path), "reason": reason})
    view.update(fresh_count=fresh, checked_count=len(sample), affected_projects=affected)
    reconciled = process_status.get("reconciled_project_ids")
    reconciled_ids = {item for item in reconciled if isinstance(item, str)} if isinstance(reconciled, list) else set()
    if (
        startup_ready
        and fresh == len(enabled)
        and not affected
        and all(project_id in reconciled_ids for project_id, _root in enabled)
    ):
        view.update(state="observed", reason=None)
    elif len(enabled) > len(sample):
        next_root = roster[len(sample)][1]
        view["first_unchecked_project"] = str(next_root.parent if next_root.name == ".qexp" else next_root)
        view["reason"] = "project_sample_limited"
    elif affected:
        view["reason"] = "project_observations_incomplete"
    return view


def _reconcile_readiness(runtime: MachineRuntime) -> InventoryReconciliation:
    from .inventory_migration import migrate_v1_inventory_locked

    with runtime.agent_lifecycle_guard(), runtime.config_guard(), runtime.inventory_guard(), runtime.registry_guard():
        # Repair may initialize absent records, which cannot prove an empty roster.
        for name in ("inventory", "registry"):
            path = runtime.paths[name]
            if not S_ISREG(path.lstat().st_mode):
                raise RuntimeError(f"MachineRuntime roster record is not a regular file: {path}")
        migration = migrate_v1_inventory_locked(runtime)
        if migration.status == "failed":
            raise RuntimeError(migration.error or "Local v1 inventory migration failed.")
        return reconcile_live_bindings_locked(runtime)


def capture_readiness_snapshot(
    runtime: MachineRuntime | str | Path | None, *, project_ids: list[str] | None = None
) -> dict[str, Any]:
    """Freeze effective enabled bindings selected by one start request."""
    machine_runtime = runtime if isinstance(runtime, MachineRuntime) else MachineRuntime(runtime)
    machine_runtime.require_initialized()
    scope = {"project_scoped": True} if project_ids else {}
    try:
        reconciliation = _reconcile_readiness(machine_runtime)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        return {
            "inventory_revision": None,
            "registry_revision": None,
            "project_ids": project_ids or [],
            "entries": [],
            "reconciliation_blockers": ["registry_enablement_unknown"],
            "inventory_converged": False,
            **scope,
        }
    bindings = reconciliation.bindings
    binding_index = BindingIndex(bindings)
    enabled_ids = {binding.project_id for binding in bindings if binding.enabled}
    for entry in reconciliation.entries:
        binding, conflict = binding_index.match(entry)
        if conflict and entry.enabled:
            enabled_ids.add(entry.project_id)
        elif binding is None and entry.enabled:
            enabled_ids.add(entry.project_id)
    return {
        "inventory_revision": reconciliation.inventory_revision,
        "registry_revision": reconciliation.registry_revision,
        "project_ids": sorted(set(project_ids) if project_ids else enabled_ids),
        "entries": [entry.to_dict() for entry in reconciliation.entries],
        "reconciliation_blockers": list(reconciliation.blockers),
        "inventory_converged": reconciliation.converged,
        **scope,
    }


def _status(runtime: MachineRuntime) -> dict[str, Any]:
    try:
        value = read_json(runtime.paths["agent"] / "status.json")
    except (OSError, ValueError, TypeError, RecursionError):
        return {}
    state = value.get("machine_agent") if isinstance(value, dict) else None
    return state if isinstance(state, dict) else {}


def _captured_entries(snapshot: dict[str, Any]) -> list[ProjectInventoryEntry]:
    values = snapshot.get("entries", [])
    if not isinstance(values, list):
        return []
    parsed: list[ProjectInventoryEntry] = []
    for value in values:
        try:
            parsed.append(ProjectInventoryEntry.from_dict(value))
        except (TypeError, ValueError):
            continue
    return parsed


def allows_machine_only_start(runtime: MachineRuntime | str | Path | None, snapshot: dict[str, Any]) -> bool:
    """Return whether a verified empty roster may start a resident daemon."""
    if not isinstance(snapshot, dict):
        return False
    try:
        machine_runtime = runtime if isinstance(runtime, MachineRuntime) else MachineRuntime(runtime)
        config = load_agent_config(machine_runtime)
        inventory_revision = snapshot.get("inventory_revision")
        registry_revision = snapshot.get("registry_revision")
        return bool(
            config.agent_mode == AGENT_MODE_DAEMON
            and isinstance(snapshot.get("project_ids"), list)
            and not snapshot["project_ids"]
            and snapshot.get("inventory_converged") is True
            and isinstance(snapshot.get("reconciliation_blockers"), list)
            and not snapshot["reconciliation_blockers"]
            and type(inventory_revision) is int
            and inventory_revision >= 0
            and type(registry_revision) is int
            and registry_revision >= 0
        )
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        return False


def evaluate_readiness(runtime: MachineRuntime | str | Path | None, snapshot: dict[str, Any]) -> dict[str, Any]:
    """Evaluate current process, policy acknowledgement, authority and reconciliation."""
    machine_runtime = runtime if isinstance(runtime, MachineRuntime) else MachineRuntime(runtime)
    try:
        config = load_agent_config(machine_runtime)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        return {
            "machine_runtime_root": str(machine_runtime.root),
            "ready": False,
            "reason": "agent_config_unavailable",
            "error": str(exc),
            "projects": [],
            "inventory_revision": None,
            "registry_revision": None,
            "inventory_converged": False,
            "captured_inventory_revision": snapshot.get("inventory_revision"),
        }
    try:
        reconciliation = _reconcile_readiness(machine_runtime)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        from .roster_issue import roster_issues

        return {
            "machine_runtime_root": str(machine_runtime.root),
            "ready": False,
            "roster_issues": roster_issues(machine_runtime),
            "reason": "registry_enablement_unknown",
            "reasons": ["registry_enablement_unknown"],
            "runtime_id": machine_runtime.instance_id,
            "inventory_revision": None,
            "registry_revision": None,
            "captured_inventory_revision": snapshot.get("inventory_revision"),
            "captured_registry_revision": snapshot.get("registry_revision"),
            "inventory_converged": False,
            "projects": [],
        }
    revision, entries = reconciliation.inventory_revision, list(reconciliation.entries)
    captured_revision = snapshot.get("inventory_revision")
    captured_registry_revision = snapshot.get("registry_revision")
    entry_map = {entry.project_id: entry for entry in entries}
    status = _status(machine_runtime)
    identity = _active_machine_identity(machine_runtime)
    projects: list[dict[str, Any]] = []
    reasons: list[str] = []
    if not snapshot.get("project_ids") and not allows_machine_only_start(machine_runtime, snapshot):
        reasons.append("no_enabled_projects")
    if type(captured_revision) is not int or revision != captured_revision:
        reasons.append("concurrent_inventory_change")
    if type(captured_registry_revision) is not int or reconciliation.registry_revision != captured_registry_revision:
        reasons.append("concurrent_registry_change")
    if not reconciliation.converged:
        reasons.extend(reconciliation.blockers or ("inventory_mirror_incomplete",))
    if snapshot.get("reconciliation_blockers"):
        reasons.append("captured_enablement_reconciliation_incomplete")
    # Only the initial empty roster can justify a legacy omitted revision and state.
    if (
        "inventory_revision" not in status
        and not reasons
        and identity is not None
        and revision == reconciliation.registry_revision == 0
        and snapshot.get("entries") == []
        and snapshot.get("project_ids") == []
        and not snapshot.get("project_scoped")
        and not entries
        and not reconciliation.bindings
        and status.get("reconciled_project_ids") == []
    ):
        status = {"state": "active", **status, "inventory_revision": 0}
    runtime_id = machine_runtime.instance_id
    if not publication_matches_identity(status, identity, runtime_id):
        reasons.append("agent_not_ready" if identity is None else "stale_agent_identity")
        if status.get("runtime_id") != runtime_id:
            reasons.append("stale_runtime_generation")
        status = {}
    requested = status.get("policy_revision_requested")
    acknowledged = status.get("policy_revision_acknowledged")
    if type(requested) is not int or requested != config.revision:
        reasons.append("policy_request_not_observed")
    if type(acknowledged) is not int or acknowledged != config.revision:
        reasons.append("policy_revision_not_acknowledged")
    reconciled = status.get("reconciled_project_ids")
    if not isinstance(reconciled, list):
        reconciled = []
    reconciled_ids = set(item for item in reconciled if isinstance(item, str))
    bindings = reconciliation.bindings
    binding_index = BindingIndex(bindings)
    bindings_by_project = {binding.project_id: binding for binding in bindings}
    selected_ids = snapshot.get("project_ids", [])
    scoped = snapshot.get("project_scoped") is True and bool(selected_ids)
    if type(status.get("inventory_revision")) is not int or status["inventory_revision"] != captured_revision:
        reasons.append("agent_inventory_revision_pending")
    observed_at = datetime.now(timezone.utc)
    for project_id in selected_ids:
        entry = entry_map.get(project_id)
        binding = bindings_by_project.get(project_id)
        project: dict[str, Any] = {"project_id": project_id, "status": "unknown", "reason": None}
        if entry is None:
            project.update(status="conflicting", reason="inventory_entry_removed")
        elif binding is None:
            _binding, conflict = binding_index.match(entry)
            project.update(
                status="conflicting" if conflict else "inventory_only",
                reason="identity_path_conflict" if conflict else "not_registered",
            )
        else:
            exact_binding, conflict = binding_index.match(entry)
            if conflict or exact_binding != binding:
                project.update(status="conflicting", reason="identity_path_conflict")
                projects.append(project)
                reasons.append(f"{project_id}:{project['reason']}")
                continue
            if (
                scoped
                and snapshot.get("expected_binding") is not None
                and snapshot["expected_binding"] != binding.to_dict()
            ):
                project.update(status="conflicting", reason="confirmed_binding_changed")
                projects.append(project)
                reasons.append(f"{project_id}:{project['reason']}")
                continue
            if not binding.enabled:
                project.update(status="disabled", reason="registry_disabled_after_capture")
                projects.append(project)
                reasons.append(f"{project_id}:{project['reason']}")
                continue
            if entry.enabled != binding.enabled:
                project.update(status="registered", reason="inventory_mirror_incomplete")
                projects.append(project)
                reasons.append(f"{project_id}:{project['reason']}")
                continue
            try:
                validate_root_contract(binding.root_config())
                authority = machine_runtime.registration_status(binding)
            except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                authority = {"state": "invalid", "error": str(exc), "write_eligible": False}
            if authority is None:
                pass
            elif not authority.get("write_eligible"):
                project.update(status="conflicting", reason=authority.get("state", "authority_unavailable"))
                if authority.get("error"):
                    project["error"] = authority["error"]
            elif project_id not in reconciled_ids:
                project.update(status="registered", reason="initial_reconciliation_pending")
            elif scoped and identity is not None:
                reason = _snapshot_observation_reason(
                    machine_runtime.project_paths(project_id)["root"] / "snapshot-observation.json",
                    runtime_id=machine_runtime.instance_id,
                    instance_id=identity[1],
                    generation=binding.registration_generation,
                    now=observed_at,
                    dormant_floor=_dormant_snapshot_floor(status, project_id, now=observed_at),
                )
                project.update(status="registered", reason=reason)
            else:
                project.update(status="registered", reason=None)
            project["machine_name"] = binding.machine_name
            project["registration_generation"] = binding.registration_generation
        projects.append(project)
        if project["reason"] is not None:
            reasons.append(f"{project_id}:{project['reason']}")
    if not scoped and status.get("ready") is not True:
        reasons.append("agent_not_ready")
    affected_projects = []
    if scoped:
        for entry in entries:
            if entry.project_id in selected_ids:
                continue
            sibling, conflict = binding_index.match(entry)
            if sibling is None and entry.enabled:
                reason = "identity_path_conflict" if conflict else "not_registered"
            elif sibling is not None and sibling.enabled and entry.project_id not in reconciled_ids:
                reason = "initial_reconciliation_pending"
            else:
                continue
            affected_projects.append({"path": str(entry.shared_root.parent), "reason": reason})
            if len(affected_projects) == _PROJECT_STATUS_SAMPLE:
                break
    # Preserve first-seen order while avoiding repeated generic diagnostics.
    unique_reasons = list(dict.fromkeys(reasons))
    return {
        "machine_runtime_root": str(machine_runtime.root),
        "ready": not unique_reasons,
        "reason": None if not unique_reasons else unique_reasons[0],
        "reasons": unique_reasons,
        "runtime_id": machine_runtime.instance_id,
        "agent_state": "active" if identity is not None else "stopped",
        "pid": identity[0] if identity is not None else None,
        "configured_agent_mode": config.agent_mode,
        "requested_policy_revision": config.revision,
        "observed_policy_revision": acknowledged if type(acknowledged) is int else None,
        "inventory_revision": revision,
        "registry_revision": reconciliation.registry_revision,
        "captured_inventory_revision": captured_revision,
        "captured_registry_revision": captured_registry_revision,
        "inventory_converged": reconciliation.converged,
        "enablement_blockers": list(reconciliation.blockers),
        "projects": projects,
        **({"affected_projects": affected_projects} if scoped else {}),
    }


def wait_for_readiness(
    runtime: MachineRuntime | str | Path | None,
    snapshot: dict[str, Any],
    *,
    timeout_seconds: float = DEFAULT_START_TIMEOUT_SECONDS,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    on_status: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Wait until readiness or a monotonic deadline without stopping anything."""
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise ValueError("agent start timeout must be a positive number of seconds.")
    machine_runtime = runtime if isinstance(runtime, MachineRuntime) else MachineRuntime(runtime)
    deadline = clock() + float(timeout_seconds)

    def _emit(report: dict[str, Any]) -> None:
        if on_status is None:
            return
        rows = report.get("projects") or ()
        ready_count = sum(1 for row in rows if isinstance(row, dict) and row.get("ready") is True)
        try:
            on_status(
                {
                    "phase": "readiness",
                    "ready_count": ready_count,
                    "total_count": len(rows),
                    "agent_state": report.get("agent_state"),
                }
            )
        except Exception:
            return

    latest = evaluate_readiness(machine_runtime, snapshot)
    _emit(latest)
    while not latest["ready"] and clock() < deadline:
        sleep(min(0.05, max(0.0, deadline - clock())))
        latest = evaluate_readiness(machine_runtime, snapshot)
        _emit(latest)
    if not latest["ready"]:
        latest["timed_out"] = True
    else:
        latest["timed_out"] = False
    latest["timeout_seconds"] = float(timeout_seconds)
    return latest


__all__ = [
    "DEFAULT_START_TIMEOUT_SECONDS",
    "allows_machine_only_start",
    "capture_readiness_snapshot",
    "evaluate_readiness",
    "machine_project_readiness",
    "wait_for_readiness",
]
