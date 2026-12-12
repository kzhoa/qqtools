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
from ..runtime.store import read_json, read_json_limited
from .config import load_agent_config
from .context import MachineRuntime
from .helpers import _active_machine_identity
from .inventory import BindingIndex, InventoryReconciliation, ProjectInventoryEntry, reconcile_live_bindings_locked
from .machine_snapshot_publication_health import observation_freshness, observation_timestamp

DEFAULT_START_TIMEOUT_SECONDS = 30.0
_PROJECT_STATUS_SAMPLE = 8
_SNAPSHOT_RECEIPT_BYTES = 4096


def _snapshot_observation_reason(
    path: Path, *, runtime_id: str, instance_id: str, generation: str, now: datetime
) -> str | None:
    try:
        if path.parent.is_symlink() or path.parent.parent.is_symlink() or not S_ISREG(path.lstat().st_mode):
            return "snapshot_observation_unavailable"
        receipt = read_json_limited(path, max_bytes=_SNAPSHOT_RECEIPT_BYTES, record_type="snapshot_observation").get(
            "snapshot_observation"
        )
    except (OSError, ValueError, RecursionError):
        return "snapshot_observation_unavailable"
    if not isinstance(receipt, dict):
        return "snapshot_observation_unavailable"
    if (
        receipt.get("runtime_id") != runtime_id
        or receipt.get("agent_instance_id") != instance_id
        or receipt.get("registration_generation") != generation
    ):
        return "snapshot_observation_identity_mismatch"
    freshness = observation_freshness(
        receipt.get("snapshot_at"), receipt.get("heartbeat_interval_seconds"), now=now, intervals=3
    )
    return {"unknown": "snapshot_observation_invalid", "stale": "snapshot_observation_expired"}.get(freshness)


def _snapshot_observation_age_seconds(path: Path, *, now: datetime) -> int | None:
    """Return non-negative age in seconds for a local snapshot observation receipt, or None."""
    try:
        if path.parent.is_symlink() or path.parent.parent.is_symlink() or not S_ISREG(path.lstat().st_mode):
            return None
        receipt = read_json_limited(path, max_bytes=_SNAPSHOT_RECEIPT_BYTES, record_type="snapshot_observation").get(
            "snapshot_observation"
        )
        if not isinstance(receipt, dict):
            return None
        stamp = observation_timestamp(receipt.get("snapshot_at"))
        if stamp is None or stamp > now:
            return None
        return max(0, int((now - stamp).total_seconds()))
    except (OSError, ValueError, RecursionError, TypeError, OverflowError):
        return None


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
    if (
        identity is None
        or process_status.get("state") != "active"
        or not identity[1]
        or type(process_status.get("pid")) is not int
        or type(process_status.get("pid_start_time_ticks")) is not int
        or (process_status["pid"], process_status.get("instance_id"), process_status["pid_start_time_ticks"])
        != identity
        or process_status.get("runtime_id") != runtime_id
    ):
        view.update(state="inactive", reason="agent_identity_unverified")
        return view

    inventory_revision = process_status.get("inventory_revision")
    startup_ready = (
        ready
        and process_status.get("ready") is True
        and type(inventory_revision) is int
        and inventory_revision == reconciliation.inventory_revision
        and process_status.get("observed_agent_mode") == agent_mode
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


def capture_readiness_snapshot(
    runtime: MachineRuntime | str | Path | None, *, project_ids: list[str] | None = None
) -> dict[str, Any]:
    """Freeze effective enabled bindings selected by one start request."""
    machine_runtime = runtime if isinstance(runtime, MachineRuntime) else MachineRuntime(runtime)
    machine_runtime.require_initialized()
    scope = {"project_scoped": True} if project_ids else {}
    try:
        with machine_runtime.agent_lifecycle_guard():
            with machine_runtime.inventory_guard():
                with machine_runtime.registry_guard():
                    reconciliation = reconcile_live_bindings_locked(machine_runtime)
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
    except (FileNotFoundError, OSError, ValueError, TypeError):
        return {}
    state = value.get("machine_agent")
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
        with machine_runtime.agent_lifecycle_guard():
            with machine_runtime.inventory_guard():
                with machine_runtime.registry_guard():
                    reconciliation = reconcile_live_bindings_locked(machine_runtime)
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
    if revision != captured_revision:
        reasons.append("concurrent_inventory_change")
    if reconciliation.registry_revision != captured_registry_revision:
        reasons.append("concurrent_registry_change")
    if not reconciliation.converged:
        reasons.extend(reconciliation.blockers or ("inventory_mirror_incomplete",))
    if snapshot.get("reconciliation_blockers"):
        reasons.append("captured_enablement_reconciliation_incomplete")
    if identity is None:
        reasons.append("agent_not_ready")
    elif (
        status.get("instance_id") != identity[1]
        or status.get("pid") != identity[0]
        or status.get("pid_start_time_ticks") != identity[2]
    ):
        reasons.append("stale_agent_identity")
    if status.get("runtime_id") != machine_runtime.instance_id:
        reasons.append("stale_runtime_generation")
    if status.get("policy_revision_requested") != config.revision:
        reasons.append("policy_request_not_observed")
    if status.get("policy_revision_acknowledged") != config.revision:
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
    if scoped and status.get("inventory_revision") != captured_revision:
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
                )
                project.update(status="registered", reason=reason)
            else:
                project.update(status="registered", reason=None)
            project["machine_name"] = binding.machine_name
            project["registration_generation"] = binding.registration_generation
        projects.append(project)
        if project["reason"] is not None:
            reasons.append(f"{project_id}:{project['reason']}")
    if not scoped and not status.get("ready"):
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
        "agent_state": "active" if identity is not None else status.get("state", "stopped"),
        "pid": identity[0] if identity is not None else status.get("pid"),
        "configured_agent_mode": config.agent_mode,
        "requested_policy_revision": config.revision,
        "observed_policy_revision": status.get("policy_revision_acknowledged"),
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
    latest = evaluate_readiness(machine_runtime, snapshot)
    while not latest["ready"] and clock() < deadline:
        sleep(min(0.05, max(0.0, deadline - clock())))
        latest = evaluate_readiness(machine_runtime, snapshot)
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
