"""Read-only intake assessment. Never resolve or probe a registered Project path."""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..runtime.store import read_regular_json_limited
from .capabilities import assess_machine_capabilities
from .config import AgentConfig, load_agent_config
from .context import MachineRuntime
from .control_plane_health import read_control_plane_health
from .intake_evidence import (
    _REASON_CODE,
    DEFAULT_START_TIMEOUT_SECONDS,
    _dormant_snapshot_floor,
    _observe_snapshot_receipt,
    _verify_live_agent_status,
    read_scheduler_recovery,
)
from .inventory import BindingIndex, InventoryReconciliation, observe_live_bindings
from .machine_snapshot_publication_health import observation_freshness, observation_timestamp
from .roster_issue import ROSTER_LIMIT, roster_issues
from .scheduler_diagnostics import SchedulerDiagnosticStore

_ERRORS = (OSError, RuntimeError, ValueError, TypeError, KeyError, AttributeError, OverflowError)


def match_project(projects: list[dict], selector: str | None, cwd: Path | None) -> dict | None:
    """Select only for observation. Never use a prefix match to authorize writes."""
    if selector is not None and not selector.strip():
        return None
    path = Path(selector or ".")
    if not path.is_absolute():
        if cwd is None:
            return None
        path = cwd / path
    path = Path(os.path.normpath(path))
    matches = [p for p in projects if path.is_relative_to(p["path"])]
    if not matches:
        return None
    depth = max(len(Path(p["path"]).parts) for p in matches)
    deepest = [p for p in matches if len(Path(p["path"]).parts) == depth]
    return deepest[0] if len(deepest) == 1 else None


def _verdict(intake: str, reason: str, recovery: str = "none") -> dict[str, Any]:
    return dict(intake=intake, reason=reason, recovery=recovery, requires_action=recovery == "action_required")


def aggregate(projects: list[dict]) -> dict:
    enabled = [p for p in projects if p["enabled"]]
    count = sum(p["intake"] == "ready" for p in enabled)
    action = any(p["requires_action"] for p in projects)
    if not enabled:
        state, reason = "inactive", "No enabled projects" if projects else "No projects registered"
    elif count == len(enabled):
        state, reason = "ready", "Ready to accept tasks"
    elif all(p["intake"] == "starting" for p in enabled):
        state, reason = "starting", "Starting up"
    elif count:
        state, reason = "degraded", f"{count} of {len(enabled)} projects ready"
    elif all(p["intake"] == "blocked" for p in enabled):
        state, reason = "blocked", "Cannot accept new tasks"
    else:
        state, reason = "unknown", "Task intake not verified"
    pending = [p["recovery"] for p in enabled if p["intake"] != "ready"]
    recovery = (
        "action_required"
        if action
        else "waiting"
        if state == "starting"
        else ("retrying" if "retrying" in pending else "waiting")
        if pending and all(r in {"waiting", "retrying"} for r in pending)
        else "unknown"
        if state in {"unknown", "degraded"}
        else "none"
    )
    return _verdict(state, reason, recovery)


def _process(runtime: MachineRuntime, runtime_id: str) -> tuple[str, dict]:
    try:
        data = read_regular_json_limited(runtime.paths["agent"] / "status.json", max_bytes=ROSTER_LIMIT)[
            "machine_agent"
        ]
    except FileNotFoundError:
        if not runtime.paths["pid"].exists():
            return "stopped", {}
        return "unknown", {}
    except _ERRORS:
        return "unknown", {}
    if not isinstance(data, dict):
        return "unknown", {}
    if data.get("state") == "stopped" and not runtime.paths["pid"].exists():
        return "stopped", {}
    if _verify_live_agent_status(runtime.paths["pid"], data, runtime_id) is not None:
        return "running", data
    return "unknown", {}


def _gpu_observation(runtime: MachineRuntime, process: dict) -> dict | None:
    """No live GPU discovery or reservation locks on the overview path."""
    try:
        observed = read_regular_json_limited(runtime.paths["gpu_policy_observation"], max_bytes=65536)[
            "gpu_policy_observation"
        ]
        if observed["instance_id"] != process["instance_id"] or observed["pid"] != process["pid"]:
            return None
        stamp = observation_timestamp(observed["observed_at"])
        if not stamp or stamp > datetime.now(timezone.utc):
            return None
        return observed
    except _ERRORS:
        return None


def _cached_gpus(observed: dict | None) -> dict | None:
    """Extract the visible GPU count and timestamp from a cached GPU observation."""
    if observed is None:
        return None
    try:
        view = observed["view"]
        visible = view["visible_gpu_ids"]
        if not isinstance(visible, list) or not all(type(i) is int and i >= 0 for i in visible):
            return None
        return {"visible": len(set(visible)), "observed_at": observed["observed_at"]}
    except _ERRORS:
        return None


def _format_age(seconds: int) -> str:
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m"
    if seconds < 86400:
        return f"{seconds // 3600}h"
    return f"{seconds // 86400}d"


def _gpu_fault_issue(observed: dict | None) -> dict[str, Any] | None:
    if observed is None:
        return None
    discovery = observed.get("discovery")
    if not isinstance(discovery, dict) or discovery.get("status") != "unavailable":
        return None
    raw_reason = discovery.get("reason")
    reason = (
        raw_reason.replace("_", " ")
        if isinstance(raw_reason, str) and _REASON_CODE.fullmatch(raw_reason) is not None
        else ""
    )
    message = f"GPU discovery failed ({reason})." if reason else "GPU discovery failed."
    return dict(
        code="gpu_unavailable",
        message=message,
        guidance="Check GPU driver access and inspect local GPU policy.",
    )


def _relevant_fault_identities(
    identities: list[dict[str, Any]] | None, runtime_id: str, instance: str
) -> list[dict[str, Any]]:
    matched: list[dict[str, Any]] = []
    for identity in identities or ():
        if identity.get("runtime_id", runtime_id) != runtime_id:
            continue
        if identity.get("producer") == "control_plane_health" and identity.get("target_id", instance) != instance:
            continue
        matched.append(identity)
    return matched


def _independent_roster_failure_faults(runtime: MachineRuntime, runtime_id: str, process: dict) -> list[dict[str, Any]]:
    """Surface independent faults without repeating direct consequences of roster decode failures."""
    extra: list[dict[str, Any]] = []
    if not process:
        return extra
    observed_gpu = _gpu_observation(runtime, process)
    if gpu_issue := _gpu_fault_issue(observed_gpu):
        extra.append(gpu_issue)
    try:
        instance = process["instance_id"]
        store = SchedulerDiagnosticStore(runtime)
        summary, identities = store.summary_and_intake_faults()
        for identity in _relevant_fault_identities(identities, runtime_id, instance):
            if identity.get("producer") == "enablement_reconciliation" and identity.get("reason_code") in {
                "registry_enablement_unknown",
                "project_roster_unavailable",
            }:
                continue
            extra.append(
                dict(
                    code="machine_fault",
                    message="An independent scheduling fault also needs investigation.",
                    guidance="Inspect active agent diagnostics.",
                )
            )
            break
    except _ERRORS:
        pass
    return extra


def _projects(
    runtime: MachineRuntime,
    roster: InventoryReconciliation,
    config: AgentConfig,
    report: dict,
    process: dict,
    faults: set[str | None],
    *,
    awaiting_recovery: bool = False,
):
    index = BindingIndex(roster.bindings)
    now = datetime.now(timezone.utc)
    verified = (
        process.get("inventory_revision") == roster.inventory_revision
        and process.get("observed_agent_mode") == config.agent_mode
        and process.get("policy_revision_requested") == config.revision == process.get("policy_revision_acknowledged")
    )
    reconciled = process.get("reconciled_project_ids", [])
    ids = {v for v in reconciled if isinstance(v, str)} if isinstance(reconciled, list) else set()
    lanes = report["details"]["control_plane"]
    heartbeat = lanes.get("heartbeat", {})
    beat = heartbeat.get("last_success_at")
    fresh = observation_freshness(beat, heartbeat.get("effective_stale_after_seconds"), now=now) == "fresh"
    if fresh:
        report["heartbeat_age_seconds"] = max(0, int((now - observation_timestamp(beat)).total_seconds()))
    # The process-wide ready bit can be false solely because a sibling is not reconciled.
    sibling_pending = any(b.enabled and b.project_id not in ids for b in roster.bindings)
    current_cycle = process.get("ready") is True or (process.get("ready") is False and sibling_pending)
    starting = False
    if process and process.get("ready") is False:
        try:
            age = time.time() - runtime.paths["pid"].lstat().st_mtime
            starting = 0 <= age < DEFAULT_START_TIMEOUT_SECONDS
        except OSError:
            starting = False
    for entry in roster.entries:
        binding, conflict = index.match(entry)
        pid = entry.project_id
        row = {"path": str(entry.shared_root.parent), "project_id": pid, "enabled": entry.enabled}
        if not entry.enabled:
            if conflict or not binding or binding.machine_name != config.name:
                verdict = _verdict(
                    "inactive", "Disabled on this machine (local registration mismatch).", "action_required"
                )
            elif pid in faults:
                verdict = _verdict(
                    "inactive", "Disabled on this machine (fault needs investigation).", "action_required"
                )
            else:
                verdict = _verdict("inactive", "Disabled on this machine")
        elif conflict or not binding or binding.machine_name != config.name:
            verdict = _verdict("blocked", "Local registration does not match this machine.", "action_required")
        elif report["agent"] == "stopped":
            verdict = _verdict("blocked", "The agent is stopped.", "action_required")
        elif not process:
            verdict = _verdict("unknown", "Could not verify the agent process.", "unknown")
        elif None in faults or pid in faults:
            verdict = _verdict("unknown", "A scheduling fault needs investigation.", "action_required")
        else:
            receipt_path = runtime.project_paths(pid)["root"] / "snapshot-observation.json"
            reason, age_seconds = _observe_snapshot_receipt(
                receipt_path,
                runtime_id=report["runtime_id"],
                instance_id=process["instance_id"],
                generation=binding.registration_generation,
                now=now,
                dormant_floor=_dormant_snapshot_floor(process, pid, now=now),
            )
            row["observation_error"] = reason
            project_verified = verified and pid in ids and reason is None and current_cycle and fresh
            if project_verified and not report.get("evidence_incomplete"):
                verdict = _verdict("ready", "Ready to accept tasks")
            elif project_verified and awaiting_recovery:
                recovery_state = (
                    "retrying" if report["details"]["recovery"].get("state") == "progressing" else "waiting"
                )
                verdict = _verdict(
                    "unknown", "Waiting for fresh scheduling observations after diagnostic recovery.", recovery_state
                )
            elif starting and reason not in {"snapshot_observation_expired", "snapshot_observation_invalid"}:
                verdict = _verdict("starting", "Checking project readiness.", "waiting")
            else:
                if reason == "snapshot_observation_expired":
                    if age_seconds is not None:
                        row["observation_age_seconds"] = age_seconds
                        expired_msg = f"The last project observation expired ({_format_age(age_seconds)} ago)."
                    else:
                        expired_msg = "The last project observation expired."
                    verdict = _verdict("unknown", expired_msg, "unknown")
                else:
                    verdict = _verdict("unknown", "Current project readiness could not be verified.", "unknown")
        yield {**row, **verdict}


def _with_capabilities(
    runtime: MachineRuntime,
    report: dict[str, Any],
    *,
    runtime_id: str | None,
    process: dict[str, Any] | None,
    identity_available: bool,
) -> dict[str, Any]:
    report["capabilities"] = assess_machine_capabilities(
        runtime,
        runtime_id=runtime_id,
        agent_state=report["agent"],
        process=process,
        identity_available=identity_available,
    )
    return report


def _assess_machine_with_roster(runtime: MachineRuntime) -> tuple[dict[str, Any], InventoryReconciliation | None]:
    """Collect local evidence independently of Project selection or agent activation."""
    issues = []
    report = {
        "machine": None,
        "machine_runtime_root": str(runtime.root),
        "agent": "unknown",
        "roster_known": False,
        "projects": [],
        "issues": issues,
        "details": {},
    }
    try:
        runtime_id = runtime.observe_instance_id()
        config = load_agent_config(runtime)
    except _ERRORS:
        if not runtime.paths["identity"].exists() and not any(
            runtime.paths[k].exists() for k in ("inventory", "registry")
        ):
            issues.append(
                dict(
                    code="uninitialized",
                    message="No local machine identity.",
                    guidance="Choose a machine name with qexp agent init --machine NAME.",
                )
            )
        else:
            issues.append(
                dict(
                    code="identity_unavailable",
                    message="Cannot verify machine identity or configuration.",
                    guidance="Check access to the local machine runtime.",
                )
            )
        return (
            _with_capabilities(
                runtime,
                {**report, **_verdict("unknown", "Machine setup not verified", "action_required")},
                runtime_id=None,
                process=None,
                identity_available=False,
            ),
            None,
        )
    report.update(machine=config.name, runtime_id=runtime_id)
    report["agent"], process = _process(runtime, runtime_id)
    try:
        if any(runtime.paths[key].lstat().st_size > ROSTER_LIMIT for key in ("inventory", "registry")):
            raise ValueError("Roster exceeds the observation budget.")
        roster = observe_live_bindings(runtime, runtime_id=runtime_id)
        if not roster.converged or len({b.project_id for b in roster.bindings}) != len(roster.bindings):
            raise ValueError("Inconsistent roster")
    except _ERRORS:
        issues.extend(roster_issues(runtime))
        if not issues:
            issues.append(
                dict(
                    code="roster_inconsistent",
                    message="The registration records changed or disagree.",
                    guidance="Verify local enrollment before changing registrations.",
                )
            )
        issues.extend(_independent_roster_failure_faults(runtime, runtime_id, process))
        blocked = report["agent"] == "stopped" or any(
            i.get("record") == "registry"
            and i["code"] in {"invalid_json", "unsupported_version", "malformed_record", "duplicate_identity"}
            for i in issues
        )
        return (
            _with_capabilities(
                runtime,
                {
                    **report,
                    **(
                        _verdict("blocked", "Cannot accept new tasks", "action_required")
                        if blocked
                        else _verdict("unknown", "Task intake not verified", "action_required")
                    ),
                },
                runtime_id=runtime_id,
                process=process,
                identity_available=True,
            ),
            None,
        )
    try:
        summary, recovery, lanes = {}, {}, {}
        faults = set()
        hard_incomplete = False
        awaiting_recovery = False
        if process:
            instance = process["instance_id"]
            observed_gpu = _gpu_observation(runtime, process)
            report["gpus"] = _cached_gpus(observed_gpu)
            if gpu_issue := _gpu_fault_issue(observed_gpu):
                issues.append(gpu_issue)
            store = SchedulerDiagnosticStore(runtime)
            summary, identities = store.summary_and_intake_faults()
            generations = {b.project_id: b.registration_generation for b in roster.bindings}
            for identity in _relevant_fault_identities(identities, runtime_id, instance):
                project_id = identity.get("project_id")
                generation = identity.get("registration_generation")
                if generation and generation != generations.get(project_id):
                    continue
                faults.add(project_id)
            recovery = read_scheduler_recovery(runtime, instance_id=instance, runtime_id=runtime_id)
            lanes = read_control_plane_health(runtime.root, instance_id=instance)
            # Superseding an old finding leaves recovery_pending until the next
            # publication. That is not an unresolved write or a new intake proof.
            has_enabled = any(b.enabled for b in roster.bindings)
            recovery_pending = summary.get("reason") == "recovery_pending" and has_enabled
            hard_incomplete = (
                identities is None
                or (summary.get("reason") == "active_overflow" and has_enabled)
                or (recovery_pending and recovery.get("state") == "blocked")
                or any(
                    lanes.get(lane, {}).get("state") in {"stalled", "stopped"} for lane in ("heartbeat", "authority")
                )
            )
            awaiting_recovery = recovery_pending and not hard_incomplete
            report["evidence_incomplete"] = hard_incomplete or awaiting_recovery

        report["details"].update(
            inventory_revision=roster.inventory_revision,
            registry_revision=roster.registry_revision,
            scheduler=summary,
            control_plane=lanes,
            recovery=recovery,
        )
        projects = list(
            _projects(runtime, roster, config, report, process, faults, awaiting_recovery=awaiting_recovery)
        )
        report.update(projects=projects, roster_known=True)
        if None in faults:
            issues.append(
                dict(
                    code="machine_fault",
                    message="A machine scheduling fault needs investigation.",
                    guidance="Inspect active agent diagnostics.",
                )
            )
        if recovery.get("state") == "blocked":
            issues.append(
                dict(
                    code="recovery_blocked",
                    message="Scheduler records need attention.",
                    guidance="Inspect the local diagnostic repair preview.",
                )
            )
        if any(runtime.paths[key].exists() for key in ("registration_transaction", "replacement_transaction")):
            issues.append(
                dict(
                    code="pending_transaction",
                    message="A local registration or machine change is unfinished.",
                    guidance="Resolve the interrupted change before modifying registrations.",
                )
            )
        if hard_incomplete and not any(p["intake"] == "starting" for p in projects):
            issues.append(
                dict(
                    code="diagnostics_incomplete",
                    message="Not all scheduling findings could be checked.",
                    guidance="Inspect agent diagnostics before relying on this machine.",
                )
            )
        if issues:
            for project in projects:
                project.update(requires_action=True, recovery="action_required")
        report.update(aggregate(projects))
        if issues:
            report.update(requires_action=True, recovery="action_required")
        elif recovery.get("state") == "progressing" and not report["requires_action"]:
            report.update(recovery="retrying")
        return (
            _with_capabilities(
                runtime,
                report,
                runtime_id=runtime_id,
                process=process,
                identity_available=True,
            ),
            roster,
        )
    except _ERRORS:
        issues.append(
            dict(
                code="observation_failed",
                message="Could not read current local observations.",
                guidance="Inspect the agent and local runtime.",
            )
        )
        return (
            _with_capabilities(
                runtime,
                {**report, **_verdict("unknown", "Task intake not verified", "unknown")},
                runtime_id=runtime_id,
                process=process,
                identity_available=True,
            ),
            roster,
        )


def assess_machine(runtime: MachineRuntime) -> dict[str, Any]:
    """Collect local evidence independently of Project selection or agent activation."""
    return _assess_machine_with_roster(runtime)[0]
