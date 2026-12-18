"""Diagnose local machine or selected Project state and offer guarded lifecycle repairs."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ....version import __version__
from ..agent.bindings import ProjectBinding
from ..agent.context import MachineRuntime
from ..agent.diagnostic_recovery import repair_scheduler_diagnostics
from ..agent.drain_inspection import inspect_local_drain
from ..agent.identity import load_identity_record
from ..agent.intake import _assess_machine_with_evidence, _assess_machine_with_roster, assess_machine, match_project
from ..agent.intake_evidence import LocalAgentEvidence, local_agent_presentation

_DEFAULT_ASSESS_MACHINE_WITH_ROSTER = _assess_machine_with_roster
from ..agent.inventory import BindingIndex, InventoryReconciliation, ProjectInventoryEntry, observe_live_bindings
from ..agent.inventory_migration import inspect_v1_inventory_migration, migrate_v1_inventory_locked
from ..agent.project_recovery import RecoveryMutationBlocked, RecoveryOperationalError, assert_binding_mutation_allowed
from ..agent.readiness import DEFAULT_START_TIMEOUT_SECONDS
from ..agent.setup import _load_project_identity
from ..layout import load_root_config
from ..runtime.ownership_observation import inspect_unsupervised_running_tasks
from ..runtime.project_format import PROJECT_FORMAT_VERSION
from .activity import ActivityIndicator, format_agent_lifecycle_status
from .command_format import lifecycle_command as command
from .errors import CliOperationalError, CliUsageError
from .intake import machine_issue_command, next_action, populate_capability_actions, promote_capability_next_action
from .interaction import ask_yes_no, is_interactive_session, read_prompt
from .lifecycle_doctor_evidence import (
    EVIDENCE_ERRORS,
    journal_evidence,
    observe_schema_lock,
    operation_evidence,
    schema_version,
)
from .lifecycle_porcelain import UpPlan, _adoption_required, _project_root, _up_command, apply_up_plan, inspect_up_plan
from .project_presentation import encode_display_text

if TYPE_CHECKING:
    from .outcome import CommandOutcome

_UNSET: Any = object()
_TRANSIENT_POST_REPAIR_INTAKE_STATES = frozenset({"starting", "unknown"})
_POST_REPAIR_POLL_INTERVAL_SECONDS = 0.05


def _has_blocking_machine_issues(machine: dict[str, Any]) -> bool:
    return any(issue.get("code") != "uninitialized" for issue in machine.get("issues", ()))


def _target_project_entry(machine: dict[str, Any], project_id: str | None) -> dict[str, Any] | None:
    return next((p for p in machine["projects"] if p["project_id"] == project_id), None)


def _await_post_repair_intake(
    runtime: MachineRuntime,
    report: dict[str, Any],
    *,
    deadline: float,
    sleep: Callable[[float], None] | None = None,
) -> dict[str, Any]:
    """Poll assess_machine boundedly while a freshly repaired agent settles transient intake."""
    machine = assess_machine(runtime)
    while not report["findings"] and time.monotonic() < deadline:
        if machine.get("agent") == "stopped" or _has_blocking_machine_issues(machine):
            break
        local_project = _target_project_entry(machine, report["project_id"])
        if (
            local_project is None
            or not local_project["enabled"]
            or local_project.get("requires_action")
            or local_project["intake"] not in _TRANSIENT_POST_REPAIR_INTAKE_STATES
        ):
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        (time.sleep if sleep is None else sleep)(min(_POST_REPAIR_POLL_INTERVAL_SECONDS, remaining))
        machine = assess_machine(runtime)
    return machine


def _is_interactive_repair(args: argparse.Namespace) -> bool:
    interactive = argparse.Namespace(**vars(args))
    interactive.yes = False
    return is_interactive_session(interactive)


def _finding(
    code: str, message: str, disposition: str, next_action: str | None = None, **details: Any
) -> dict[str, Any]:
    return {"code": code, "message": message, "disposition": disposition, "command": next_action, **details}


def _observe_roster(runtime: MachineRuntime) -> tuple[InventoryReconciliation | None, str | None]:
    try:
        if load_identity_record(runtime.paths["identity"]) is None:
            return None, None
        return observe_live_bindings(runtime, runtime_id=runtime.observe_instance_id()), None
    except EVIDENCE_ERRORS as exc:
        return None, str(exc)


def _siblings(
    runtime: MachineRuntime,
    bindings: tuple[ProjectBinding, ...],
    root: Path,
    *,
    inspect_drains: bool,
    on_progress: Callable[[int, int], None] | None = None,
) -> list[dict[str, Any]]:
    outcomes = []
    eligible = [binding for binding in bindings if binding.shared_root != root]
    total = len(eligible)
    for idx, binding in enumerate(eligible, start=1):
        if on_progress is not None:
            try:
                on_progress(idx, total)
            except Exception:
                pass
        try:
            with observe_schema_lock(binding.shared_root) as lock:
                if lock["state"] in {"unavailable", "busy"}:
                    raise RuntimeError(f"Schema lock {lock['state']} at {lock['path']}")
                load_root_config(binding.shared_root, binding.machine_name, require_initialized=True)
                registration = runtime.registration_status(binding, runtime_id=binding.runtime_instance_id)
                if inspect_drains and not binding.enabled:
                    from .lifecycle_down import inspect_project_drain

                    drain = inspect_project_drain(runtime, binding)
                    if drain["state"] != "drained":
                        raise RuntimeError(f"Local drain is {drain['state']}.")
                if registration["state"] not in {"eligible", "expired"}:
                    raise RuntimeError(
                        registration.get("error") or f"The local registration is {registration['state']}."
                    )
        except EVIDENCE_ERRORS as exc:
            outcomes.append(
                {
                    "project": str(binding.shared_root.parent),
                    "project_id": binding.project_id,
                    "status": "unavailable",
                    "reason": str(exc),
                }
            )
    return outcomes


def _record_shared_findings(
    runtime: MachineRuntime,
    root: Path,
    project_id: str,
    version: int,
    findings: list[dict[str, Any]],
    *,
    registered: bool,
    expect_machine: str | None = None,
) -> dict[str, Any]:
    upgrade, pending = journal_evidence(root, project_id)
    upgrade_command = (
        command(runtime, "admin", "upgrade", "status", "--project", project_id, expect_machine=expect_machine)
        if registered
        else None
    )
    for entry in pending:
        findings.append(
            _finding(
                "upgrade_pending",
                f"Upgrade {entry['migration']} is {entry['state']} in phase {entry['phase']}.",
                f"Preserve the upgrade journal at {upgrade['path']} and inspect it with the appropriate release.",
                upgrade_command,
                path=upgrade["path"],
                **entry,
            )
        )
    if upgrade["state"] == "unknown" and upgrade["reason"] != "journal_missing":
        findings.append(
            _finding(
                "upgrade_journal_unavailable",
                f"The upgrade journal could not be verified ({upgrade['reason']}).",
                "Preserve the journal for diagnosis.",
                upgrade_command,
                path=upgrade["path"],
            )
        )

    removals, attempts, errors = operation_evidence(root, version)
    for row in removals:
        findings.append(
            _finding(
                "worker_removal_blocked",
                f"Group {row['group']} worker removal {row['operation_id']} is blocked ({row['reason']}).",
                f"Inspect the preserved removal record at {row['path']} and verify membership before taking further action.",
                **row,
            )
        )
    for row in attempts:
        findings.append(
            _finding(
                "superseded_starting_attempt",
                f"Superseded Attempt {row['attempt_id']} still has a recorded starting phase.",
                (
                    f"Preserve the Attempt at {row['path']}, its supersession receipt, and local execution evidence. "
                    "Verify remaining process and reservation ownership on the original machine."
                ),
                **row,
            )
        )
    for reason in errors:
        findings.append(
            _finding("shared_evidence_unavailable", reason, "Preserve the unreadable evidence for investigation.")
        )
    return upgrade


def _record_drain_findings(
    runtime: MachineRuntime,
    project: str,
    drain: dict[str, Any],
    version: int,
    findings: list[dict[str, Any]],
    *,
    expect_machine: str | None = None,
) -> None:
    if drain["state"] == "draining" or (version == 6 and (drain["enabled"] or any(drain["counts"].values()))):
        if version == 6:
            disposition = (
                "Use the released bridge on this machine to disable new work and drain retained reservations "
                "and recovery responsibilities before running the migration dry run."
            )
            next_action = command(runtime, "agent", "reservations", expect_machine=expect_machine)
        else:
            disposition = "Keep this Project disabled while the local agent drains its retained work."
            next_action = command(runtime, "down", project, "--wait", expect_machine=expect_machine)
        findings.append(
            _finding(
                "project_draining", "Local work and recovery evidence are still draining.", disposition, next_action
            )
        )
    if not drain["inspection_complete"]:
        findings.append(
            _finding(
                "local_drain_unavailable",
                "Local drain evidence could not be verified.",
                "Preserve the local evidence and inspect the machine before taking further action.",
                command(runtime, "agent", "status", "--details", expect_machine=expect_machine),
            )
        )


def _inspect(
    runtime: MachineRuntime,
    root: Path,
    entry: ProjectInventoryEntry | None,
    roster: InventoryReconciliation | None,
    *,
    expect_machine: str | None = None,
    on_stage: Callable[[int, str], None] | None = None,
) -> tuple[dict[str, Any], UpPlan | None, ProjectBinding | None]:
    findings: list[dict[str, Any]] = []
    project = str(root.parent)
    bindings = roster.bindings if roster is not None else ()
    enabled_count = sum(binding.enabled for binding in bindings) if roster is not None else None
    report = {
        "action": "doctor",
        "project": project,
        "project_id": None,
        "machine_name": None,
        "machine_runtime_root": str(runtime.root),
        "schema_version": None,
        "schema_lock": None,
        "registration_state": None,
        "enabled": None,
        "enabled_project_count": enabled_count,
        "agent_state": "unknown",
        "maintenance": False,
        "drain": None,
        "upgrade": None,
        "findings": findings,
        "affected_projects": [],
        "remediation": [],
        "optional_actions": [],
        "repair": {"status": "not_requested"},
    }

    with observe_schema_lock(root) as lock:
        report["schema_lock"] = lock
        if lock["state"] in {"busy", "unavailable"}:
            holder = f" held by {lock['holder']}" if lock["holder"] else ""
            findings.append(
                _finding(
                    "schema_lock_busy" if lock["state"] == "busy" else "schema_lock_unavailable",
                    f"The Project schema lock at {lock['path']} is {lock['state']}{holder}.",
                    (
                        "Coordinate release with the lock holder on the holding node, then rerun doctor."
                        if lock["state"] == "busy"
                        else "Check storage access to this lock before rerunning doctor."
                    ),
                    path=lock["path"],
                    holder=lock["holder"],
                )
            )
            return report, None, None

        try:
            version = schema_version(root)
            report["schema_version"] = version
            project_id = _load_project_identity(root)
            report["project_id"] = project_id
        except EVIDENCE_ERRORS as exc:
            findings.append(
                _finding(
                    "project_unavailable",
                    f"The selected Project could not be verified at {root} ({exc}).",
                    "Check the Project path, mount, and permissions.",
                    path=str(root),
                )
            )
            return report, None, None
        exact_entry = entry or ProjectInventoryEntry(project_id, root, _canonical_paths=True)
        binding, conflict = BindingIndex(bindings).match(exact_entry)
        if conflict or exact_entry.project_id != project_id or (binding is not None and entry is None):
            findings.append(
                _finding(
                    "project_identity_conflict",
                    "The local registry or inventory conflicts with the selected Project.",
                    "Inspect the local binding and preserve both records.",
                    command(runtime, "admin", "binding", project, expect_machine=expect_machine),
                )
            )
            return report, None, None

        if roster is not None:
            from ..agent.lifecycle import get_machine_agent_status

            try:
                report["agent_state"] = (
                    "running" if get_machine_agent_status(runtime, inspect_projects=False)["is_running"] else "stopped"
                )
            except EVIDENCE_ERRORS as exc:
                findings.append(
                    _finding(
                        "agent_unavailable",
                        f"The local agent state could not be verified ({exc}).",
                        "Inspect the local agent.",
                        command(runtime, "agent", "status", "--details", expect_machine=expect_machine),
                    )
                )
        if binding is not None:
            report.update(machine_name=binding.machine_name, enabled=binding.enabled)
        if version == PROJECT_FORMAT_VERSION and binding is not None:
            from .lifecycle_down import inspect_project_drain

            drain = inspect_project_drain(runtime, binding)
        else:
            drain = inspect_local_drain(runtime, project_id, root, binding)
        report["drain"] = drain
        _record_drain_findings(runtime, project, drain, version, findings, expect_machine=expect_machine)
        report["upgrade"] = _record_shared_findings(
            runtime, root, project_id, version, findings, registered=binding is not None, expect_machine=expect_machine
        )

        if version != PROJECT_FORMAT_VERSION:
            if version == 6:
                findings.append(
                    _finding(
                        "schema_upgrade_required",
                        f"The Project uses schema {version} and requires the offline migration.",
                        "After verifying all bound machines are drained, check the offline migration blockers.",
                        command(runtime, "admin", "migrate", project, "--dry-run", expect_machine=expect_machine),
                    )
                )
            else:
                findings.append(
                    _finding(
                        "schema_unsupported",
                        f"The Project uses unsupported schema {version}.",
                        "Preserve the Project and verify the qqtools release required for its schema.",
                    )
                )
            return report, None, None

        if on_stage is not None:
            try:
                on_stage(2, "Checking registration and running tasks…")
            except Exception:
                pass
        try:
            plan = inspect_up_plan(runtime, root, cwd=root.parent)
        except (CliOperationalError, CliUsageError) as exc:
            action = None if not exc.remediation else exc.remediation[0].command
            findings.append(
                _finding(
                    exc.code,
                    f"{exc} {getattr(exc, 'cause', None) or ''}".strip(),
                    "Inspect the affected local state.",
                    action,
                )
            )
            return report, None, None
        report.update(machine_name=plan.machine_name, registration_state=plan.registration_state)
        if plan.foreign_owner is not None:
            exc = _adoption_required(plan, expect_machine=expect_machine)
            action = None if not exc.remediation else exc.remediation[0].command
            findings.append(_finding(exc.code, str(exc), "Verify ownership before explicitly activating.", action))
        elif binding is None:
            findings.append(
                _finding(
                    "project_not_registered",
                    "This Project has no exact local binding.",
                    "Review the explicit activation plan if you intend to enroll this machine.",
                    _up_command(plan, expect_machine=expect_machine),
                )
            )
        elif binding != plan.binding:
            findings.append(
                _finding("binding_changed", "The local binding changed during inspection.", "Rerun doctor.")
            )
        elif plan.registration_state == "expired":
            findings.append(
                _finding(
                    "registration_expired",
                    f"The exact local registration for {binding.machine_name} has expired.",
                    "Renew its current registration as part of explicit Project activation.",
                    _up_command(plan, expect_machine=expect_machine),
                    generation=binding.generation,
                )
            )
        if binding and binding.enabled and report["agent_state"] == "stopped" and not findings:
            findings.append(
                _finding(
                    "agent_stopped",
                    "The local agent is stopped while this Project is enabled.",
                    "Bring the Project up to resume local work.",
                    _up_command(plan, expect_machine=expect_machine),
                )
            )
        unsupervised, verified = inspect_unsupervised_running_tasks(
            load_root_config(root, plan.machine_name), limit=256
        )
        if not verified:
            findings.append(
                _finding(
                    "diagnostics_incomplete",
                    "Active running claim ownership could not be fully verified (observation index unavailable or scan incomplete).",
                    "Inspect the Project observation index or rerun doctor after index recovery.",
                    command(runtime, "ps", "-p", project, expect_machine=expect_machine),
                )
            )
        for item in unsupervised:
            m_name, tid, att_id = item["machine_name"], item["task_id"], item.get("attempt_id")
            action = (
                command(
                    runtime, "cancel", tid, "--supersede-attempt", att_id, "-p", project, expect_machine=expect_machine
                )
                if isinstance(att_id, str) and att_id
                else None
            )
            findings.append(
                _finding(
                    "unsupervised_running_attempt",
                    f"Task {tid} ({att_id or 'unknown attempt'}) is running without active supervision on {m_name} ({item['status'].replace('_', ' ')}).",
                    f"Verify the process on {m_name} is stopped, then abandon qexp ownership of this Attempt.",
                    action,
                    task_id=tid,
                    attempt_id=att_id,
                    machine_name=m_name,
                    ownership_status=item["status"],
                )
            )
        return report, plan, binding


_INDEPENDENT_MACHINE_DIAGNOSTIC_CODES = frozenset(
    {"recovery_blocked", "diagnostics_incomplete", "machine_fault", "gpu_unavailable", "unsupervised_running_attempt"}
)


def _project_repair_findings(findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [item for item in findings if item["code"] not in _INDEPENDENT_MACHINE_DIAGNOSTIC_CODES]


def _project_repair_codes(findings: list[dict[str, Any]]) -> set[str]:
    return {item["code"] for item in _project_repair_findings(findings)}


def _repair_action(
    findings: list[dict[str, Any]],
    plan: UpPlan | None,
    binding: ProjectBinding | None,
    roster: InventoryReconciliation | None,
) -> str | None:
    if plan is None or binding is None or roster is None or plan.binding != binding:
        return None
    codes = _project_repair_codes(findings)
    if codes == {"registration_expired"}:
        return "Renew and activate"
    if codes == {"project_draining"} and not binding.enabled:
        return "Continue draining"
    return None


def _repair(
    args: argparse.Namespace,
    runtime: MachineRuntime,
    report: dict[str, Any],
    plan: UpPlan | None,
    binding: ProjectBinding | None,
    roster: InventoryReconciliation | None,
    *,
    project_findings: list[dict[str, Any]] | None = None,
) -> None:
    report["repair"] = {"status": "unavailable"}
    codes = _project_repair_codes(report["findings"])
    if not codes:
        report["repair"] = {"status": "not_needed"}
        return
    action = _repair_action(report["findings"], plan, binding, roster)
    if action is None:
        return

    if not _is_interactive_repair(args):
        report["repair"] = {"status": "confirmation_required", "reason": "interactive_terminal_required"}
        return
    target = encode_display_text(report["project"])
    machine = encode_display_text(binding.machine_name)
    explicit = args.project is not None or args.path is not None
    starts_agent = codes == {"registration_expired"} and report["agent_state"] != "running"
    if starts_agent:
        affected_count = max(1, sum(b.enabled for b in roster.bindings) + (0 if binding.enabled else 1))
        print(
            f"MACHINE-WIDE EFFECT: starts the local agent on {machine}\n"
            f"Repair target: Project {target} on {machine} · {encode_display_text(str(runtime.root))}\n"
            f"Scope: machine-wide (starts local agent; affects {affected_count} enabled {'project' if affected_count == 1 else 'projects'})\n"
            f"Operation: {action}",
            file=sys.stderr,
        )
    else:
        print(
            f"Repair target: Project {target} on {machine} · {encode_display_text(str(runtime.root))}\n"
            f"Scope: project (1 project: {target})\n"
            f"Operation: {action}",
            file=sys.stderr,
        )
    allow_yes = explicit and args.yes and not starts_agent
    prompt = (
        f"Confirm machine-wide agent start and {action.lower()} {target} on {machine}? [y/N] "
        if starts_agent
        else f"{action} {target} on {machine}? [y/N] "
    )
    if not allow_yes and not ask_yes_no(prompt, default_yes=False):
        report["repair"] = {"status": "declined"}
        return

    expected_findings = report["findings"] if project_findings is None else project_findings
    try:
        current_roster, error = _observe_roster(runtime)
        if error or current_roster != roster:
            raise RuntimeError("The local roster changed during confirmation. Rerun doctor.")
        root = binding.shared_root
        entry = next((item for item in roster.entries if item.shared_root == root), None)
        before, current_plan, current_binding = _inspect(
            runtime, root, entry, current_roster, expect_machine=args.expect_machine
        )
        if (
            current_binding != binding
            or current_plan != plan
            or _project_repair_findings(before["findings"]) != _project_repair_findings(expected_findings)
            or (codes == {"registration_expired"} and before["agent_state"] != report["agent_state"])
        ):
            raise RuntimeError("Project findings changed during confirmation. Rerun doctor.")
        if codes == {"registration_expired"}:
            with ActivityIndicator("Applying repair…", args=args) as indicator:
                if indicator.enabled:
                    result = apply_up_plan(
                        plan,
                        allow_agent_start=starts_agent,
                        sleep=indicator.sleep,
                        on_status=indicator.status_callback(format_agent_lifecycle_status),
                    )
                else:
                    result = apply_up_plan(plan, allow_agent_start=starts_agent)
            report["repair"] = {
                "status": "applied" if result["status"] == "ready" else result["status"],
                "result": result,
            }
        else:
            from .lifecycle_down import _assert_registration, _assert_still_disabled, _wait_for_drain

            revision = roster.registry_revision
            _assert_still_disabled(runtime, binding, registry_revision=revision)
            _assert_registration(runtime, binding, runtime_id=binding.runtime_instance_id)
            with ActivityIndicator("Waiting for local drain…", args=args) as indicator:
                if indicator.enabled:
                    drain, timed_out = _wait_for_drain(
                        runtime,
                        binding,
                        revision=revision,
                        initial=report["drain"],
                        sleep=indicator.sleep,
                        on_status=indicator.status_callback(format_agent_lifecycle_status),
                    )
                else:
                    drain, timed_out = _wait_for_drain(runtime, binding, revision=revision, initial=report["drain"])
            _assert_still_disabled(runtime, binding, registry_revision=revision)
            report["drain"] = drain
            report["repair"] = {"status": "timeout" if timed_out else "applied"}
        if report["repair"]["status"] == "applied":
            refreshed, error = _observe_roster(runtime)
            if error or refreshed is None:
                raise RuntimeError("The current Project roster could not be verified after repair.")
            repair = report["repair"]
            fresh, _, _ = _inspect(runtime, root, entry, refreshed, expect_machine=args.expect_machine)
            report.update(fresh, repair=repair)
    except (CliOperationalError, *EVIDENCE_ERRORS) as exc:
        report["repair"] = {"status": "failed", "reason": str(exc), "cause": getattr(exc, "cause", None)}


def _machine_preview(runtime: MachineRuntime, report: dict) -> dict | None:
    if not report["roster_known"]:
        # QQTOOLS-COMPAT-0035: Offer guarded interactive recovery only when v1
        # inventory is blocked solely by enablement mirror divergence.
        if any(i.get("record") == "inventory" and i.get("code") == "unsupported_version" for i in report["issues"]):
            plan = inspect_v1_inventory_migration(runtime)
            if plan.status == "enablement_mismatch" and plan.repairable_enablement_mismatch:
                return {
                    "kind": "inventory_v1_to_v2_enablement_repair",
                    "machine": plan.agent_name,
                    "runtime_root": str(runtime.root),
                    "runtime_id": plan.runtime_id,
                    "source_version": 1,
                    "target_version": 2,
                    "source_revision": plan.source_revision,
                    "target_revision": plan.target_revision,
                    "source_sha256": plan.source_sha256,
                    "backup_path": str(plan.backup_path),
                    "affected_entries": [dict(item) for item in plan.enablement_mismatches],
                    "total_entries": len(plan.source_entries),
                }
        return None
    if report["agent"] != "running" or any(i["code"] == "pending_transaction" for i in report["issues"]):
        return None
    summary = report["details"]["scheduler"]
    if not summary.get("active_count") or type(summary.get("snapshot_revision")) is not int:
        return None
    preview = repair_scheduler_diagnostics(runtime, apply=False)
    if preview["state"] == "blocked" or not preview["eligible"] or preview["pending_transition"]:
        return None
    return preview


def _machine_repair(args: argparse.Namespace, runtime: MachineRuntime, report: dict, preview: dict) -> dict:
    if not _is_interactive_repair(args):
        return {"status": "confirmation_required"}
    if preview.get("kind") == "inventory_v1_to_v2_enablement_repair":
        target = encode_display_text(f"{preview['machine']} · {runtime.root}")
        entries = preview["affected_entries"]
        affected_lines = [
            f"  - {encode_display_text(item['project_id'])}: "
            f"inventory enabled={item['inventory_enabled']} -> registry enabled={item['effective_enabled']}"
            for item in entries[:5]
        ]
        if len(entries) > 5:
            affected_lines.append(f"  - and {len(entries) - 5} more entries")
        print(
            f"MACHINE-WIDE REPAIR\n"
            f"Repair target: Machine {target}\n"
            f"Scope: machine-wide (all {preview['total_entries']} inventory entries; {len(entries)} enablement mirror(s) updated)\n"
            f"Operation: Migrate v1 inventory to v2 (revision {preview['source_revision']} -> {preview['target_revision']}) "
            f"using authoritative registry enablement.\n"
            f"Backup: {encode_display_text(preview['backup_path'])}\n" + "\n".join(affected_lines),
            file=sys.stderr,
        )
        if not ask_yes_no("Confirm machine-wide inventory v1 -> v2 enablement repair? [y/N] ", default_yes=False):
            return {"status": "declined"}
        with runtime.agent_lifecycle_guard():
            with runtime.config_guard():
                with runtime.inventory_guard():
                    with runtime.registry_guard():
                        current_plan = inspect_v1_inventory_migration(runtime)
                        if (
                            current_plan.status != "enablement_mismatch"
                            or current_plan.source_sha256 != preview["source_sha256"]
                            or current_plan.runtime_id != preview["runtime_id"]
                            or current_plan.agent_name != preview["machine"]
                            or [dict(item) for item in current_plan.enablement_mismatches]
                            != preview["affected_entries"]
                        ):
                            return {"status": "failed", "reason": "The repair plan changed. No repair attempted."}
                        outcome = migrate_v1_inventory_locked(
                            runtime,
                            repair_enablement_mismatch=True,
                            expected_source_sha256=preview["source_sha256"],
                        )
        report.update(assess_machine(runtime))
        if outcome.status == "migrated":
            return {
                "status": "applied",
                "inventory_converted": True,
                "intake_verified": report["intake"] == "ready",
                "inventory_revision": outcome.inventory_revision,
                "backup_path": str(outcome.backup_path),
            }
        return {
            "status": "failed",
            "inventory_converted": False,
            "intake_verified": False,
            "reason": outcome.error or "Inventory migration repair failed.",
        }
    target = encode_display_text(f"{report['machine']} · {runtime.root}")
    affected_paths = [encode_display_text(p["path"]) for p in report["projects"][:5]]
    extra = len(report["projects"]) - len(affected_paths)
    affected_summary = ", ".join(affected_paths) + (f", and {extra} more" if extra > 0 else "")
    affected_detail = f": {affected_summary}" if affected_summary else ""
    print(
        f"MACHINE-WIDE REPAIR\n"
        f"Repair target: Machine {target}\n"
        f"Scope: machine-wide (all {len(report['projects'])} projects{affected_detail})\n"
        f"Operation: Archive {preview['eligible']} superseded scheduler findings.",
        file=sys.stderr,
    )
    if not ask_yes_no("Confirm machine-wide repair? [y/N] ", default_yes=False):
        return {"status": "declined"}
    current = assess_machine(runtime)
    if (
        any(current.get(key) != report.get(key) for key in ("runtime_id", "machine", "projects"))
        or repair_scheduler_diagnostics(runtime, apply=False) != preview
    ):
        return {"status": "failed", "reason": "The repair plan changed. No repair attempted."}
    result = repair_scheduler_diagnostics(
        runtime,
        apply=True,
        expected_owner=(report["runtime_id"], report["details"]["recovery"]["agent_instance_id"]),
        expected_revision=report["details"]["scheduler"]["snapshot_revision"],
    )
    report.update(assess_machine(runtime))
    return {
        "status": "applied" if result["state"] != "blocked" and not result["apply_needed"] else "failed",
        "result": result,
    }


def _machine_doctor(
    args: argparse.Namespace,
    runtime: MachineRuntime,
    report: dict,
    *,
    preview: dict | None = _UNSET,
    evidence: LocalAgentEvidence | None = None,
) -> CommandOutcome:
    from .outcome import CommandOutcome
    from .output import CliOutput, OutputKind

    report.update(kind="machine_doctor", scope="machine")
    populate_capability_actions(runtime, report, args.expect_machine)
    resolved_preview = _machine_preview(runtime, report) if preview is _UNSET else preview
    report["repair_available"] = bool(resolved_preview and not args.fix)
    report["repair"] = (
        _machine_repair(args, runtime, report, resolved_preview)
        if args.fix and resolved_preview
        else {"status": "unavailable" if args.fix else "not_requested"}
    )
    if report["repair"].get("status") == "applied":
        populate_capability_actions(runtime, report, args.expect_machine)
    for issue in report["issues"]:
        if issue.get("record") == "inventory":
            if issue.get("migration_status") == "eligible":
                issue["impact"] = (
                    "Local inventory is v1; intake verification is blocked until converted to v2. "
                    "Restarting or starting the agent will automatically migrate it."
                )
            elif issue.get("migration_status") == "repairable":
                issue["impact"] = (
                    "Local inventory is v1 with enablement divergence against the registry; "
                    "intake verification is blocked until repaired with doctor --fix."
                )
            elif issue.get("migration_status") == "blocked":
                issue["impact"] = (
                    "Local inventory cannot be migrated automatically; intake verification is blocked "
                    "and restarting will not convert it."
                )
            else:
                issue["impact"] = (
                    "Cannot verify enabled projects or safely change registrations. Dispatch from existing bindings may continue."
                )
        elif issue.get("record") == "registry":
            issue["impact"] = "New tasks may remain queued and completion reports may be delayed. Do not resubmit."
    blocked = (
        report["requires_action"]
        or report["intake"] in {"blocked", "degraded", "unknown"}
        or report["repair"]["status"] in {"declined", "failed", "confirmation_required"}
    )
    report["status"] = "blocked" if blocked else "maintenance" if report["intake"] == "inactive" else "healthy"
    report["next_action"] = promote_capability_next_action(report, next_action(runtime, report, args.expect_machine))
    presentation: dict[str, object] = {"details": args.details}
    if evidence is not None and not (args.fix and resolved_preview):
        presentation["local_agent"] = local_agent_presentation(evidence, cli_version=__version__)
    return CommandOutcome(int(blocked), CliOutput(OutputKind.MACHINE_DOCTOR, report, presentation))


def _append_machine_issues(
    runtime: MachineRuntime,
    report: dict[str, Any],
    machine: dict[str, Any],
    *,
    expect_machine: str | None,
    repair_available: bool,
) -> None:
    existing = {item["code"] for item in report["findings"]}
    for issue in machine["issues"]:
        if issue["code"] == "uninitialized" or issue["code"] in existing:
            continue
        report["findings"].append(
            _finding(
                issue["code"],
                issue["message"],
                issue["guidance"],
                machine_issue_command(
                    runtime,
                    issue["code"],
                    expect_machine,
                    repair_available=repair_available,
                    issue=issue,
                    agent_state=machine.get("agent"),
                ),
                path=issue.get("path"),
            )
        )
        existing.add(issue["code"])


def _record_disabled_removal_guidance(
    runtime: MachineRuntime,
    entry: ProjectInventoryEntry,
    local: ProjectBinding,
    report: dict[str, Any],
    *,
    expect_machine: str | None,
) -> None:
    """Attach optional drain/remove guidance or removal blockers for an already-disabled Project."""
    from .lifecycle_down import inspect_project_drain

    abs_path = str(entry.shared_root.parent)
    report.update(project_id=entry.project_id, machine_name=local.machine_name, enabled=False)
    drain = report["drain"]
    if drain is None:
        drain = inspect_project_drain(runtime, local)
        report["drain"] = drain
    if any(runtime.paths[key].exists() for key in ("registration_transaction", "replacement_transaction")):
        if not any(item["code"] == "pending_transaction" for item in report["findings"]):
            report["findings"].append(
                _finding(
                    "pending_transaction",
                    "Local removal is blocked by an unfinished local registration or machine change.",
                    "Resolve the interrupted local transaction before removing this project.",
                    command(runtime, "admin", "binding", abs_path, expect_machine=expect_machine),
                )
            )
        return
    try:
        assert_binding_mutation_allowed(runtime.root, local.project_id, local)
    except RecoveryMutationBlocked as exc:
        next_cmd = (
            exc.next_actions[0]
            if exc.next_actions
            else command(runtime, "admin", "binding", abs_path, expect_machine=expect_machine)
        )
        report["findings"].append(
            _finding(
                "project_remove_blocked",
                f"Local removal is blocked by pending recovery ({exc}).",
                "Complete or confirm the pending recovery before removing this project.",
                next_cmd,
            )
        )
        return
    except RecoveryOperationalError as exc:
        report["findings"].append(
            _finding(
                "project_remove_blocked",
                f"Local removal is blocked ({exc}).",
                "Inspect the local binding before removing this project.",
                command(runtime, "admin", "binding", abs_path, expect_machine=expect_machine),
            )
        )
        return

    if not drain["inspection_complete"] or drain["state"] == "unavailable":
        if not any(item["code"] == "local_drain_unavailable" for item in report["findings"]):
            detail = "; ".join(drain["errors"][:2]) if drain["errors"] else "local drain evidence is incomplete"
            report["findings"].append(
                _finding(
                    "local_drain_unavailable",
                    f"Local removal is blocked because drain evidence could not be verified ({detail}).",
                    "Preserve the local evidence and inspect the machine before removing this project.",
                    command(runtime, "agent", "status", "--details", expect_machine=expect_machine),
                )
            )
        return

    if drain["state"] == "draining" or drain["blockers"] or any(drain["counts"].values()):
        report["optional_actions"].append(
            {
                "code": "optional_drain",
                "label": "Optional local removal (drain first)",
                "summary": "Wait for local drain before removing this project locally.",
                "command": command(runtime, "project", "drain", abs_path, "--wait", expect_machine=expect_machine),
            }
        )
        return

    report["optional_actions"].append(
        {
            "code": "optional_remove",
            "label": "Optional local removal (shared data is preserved)",
            "summary": "Remove only the local registration; shared project data is preserved.",
            "command": command(runtime, "project", "remove", abs_path, expect_machine=expect_machine),
        }
    )


def _check_expected_project_machine(expected_machine: str | None, actual_machine: str | None) -> None:
    if expected_machine and actual_machine is not None and actual_machine != expected_machine:
        raise CliUsageError(f"Expected this Project's machine to be {expected_machine!r}, found {actual_machine!r}.")


def dispatch_doctor(args: argparse.Namespace, *, invocation_cwd: Path | None) -> CommandOutcome:
    from .outcome import CommandOutcome
    from .output import CliOutput, OutputKind

    if getattr(args, "runtime_root", None) is not None:
        raise CliUsageError("qexp doctor uses --machine-runtime-root to select the local machine.")
    if args.path is not None and args.project is not None:
        raise CliUsageError("Pass a positional Project or --project, whichever is convenient.")
    try:
        runtime = MachineRuntime(args.machine_runtime_root)
        with ActivityIndicator("Checking local machine and agent…", args=args, background=True) as indicator:
            if _assess_machine_with_roster is _DEFAULT_ASSESS_MACHINE_WITH_ROSTER:
                machine, roster, evidence = _assess_machine_with_evidence(runtime)
            else:
                machine, roster = _assess_machine_with_roster(runtime)
                evidence = None
            if args.expect_machine and args.expect_machine != machine["machine"]:
                raise CliUsageError("The local machine does not match --expect-machine.")
            selector = args.path if args.path is not None else args.project
            if selector is None:
                current = match_project(machine["projects"], None, invocation_cwd)
                if current is None:
                    is_machine_only = True
                else:
                    is_machine_only = False
                    selector = current["path"]
            else:
                is_machine_only = False
            if not is_machine_only:
                if not selector or (invocation_cwd is None and not Path(selector).is_absolute()):
                    raise CliUsageError("Use an absolute registered Project path.")
                roster_error = None
                if roster is None:
                    roster, roster_error = _observe_roster(runtime)
                root, entry = _project_root(
                    selector,
                    entries=roster.entries if roster else (),
                    cwd=invocation_cwd or Path("/"),
                    validate_contract=False,
                )
        if is_machine_only:
            return _machine_doctor(args, runtime, machine, evidence=evidence)
    except EVIDENCE_ERRORS as exc:
        raise CliOperationalError(
            "The selected Project could not be located.", code="project_unavailable", cause=str(exc)
        ) from exc

    with ActivityIndicator("Checking project storage and drain…", args=args, background=True) as indicator:
        indicator.publish("Checking project storage and drain…", step=1, total=4)
        inspect_kwargs: dict[str, Any] = {"expect_machine": args.expect_machine}
        if indicator.enabled:
            inspect_kwargs["on_stage"] = lambda step, msg: indicator.publish(msg, step=step, total=4)
        report, plan, binding = _inspect(runtime, root, entry, roster, **inspect_kwargs)
    project_findings = list(report["findings"])
    _check_expected_project_machine(args.expect_machine, report["machine_name"])
    if roster_error and not machine["issues"]:
        report["findings"].append(
            _finding(
                "machine_roster_unavailable",
                "The local roster could not be verified.",
                "Inspect the local machine identity and inventory.",
            )
        )
    machine_preview = _machine_preview(runtime, machine) if args.project is None and args.path is None else None
    _append_machine_issues(
        runtime,
        report,
        machine,
        expect_machine=args.expect_machine,
        repair_available=bool(machine_preview and not args.fix),
    )
    if args.fix and machine_preview:
        project_action = _repair_action(report["findings"], plan, binding, roster)
        if project_action is None:
            return _machine_doctor(args, runtime, machine, preview=machine_preview)
        if not _is_interactive_repair(args):
            report["repair"] = {"status": "confirmation_required", "reason": "interactive_terminal_required"}
        else:
            print(
                "Independent safe repairs available:\n"
                f"  1) Project repair: {project_action} ({encode_display_text(report['project'])} on {encode_display_text(binding.machine_name)})\n"
                f"  2) MACHINE-WIDE repair: Archive {machine_preview['eligible']} superseded scheduler findings "
                f"({encode_display_text(str(machine['machine']))} · all {len(machine['projects'])} projects)",
                file=sys.stderr,
            )
            choice = read_prompt("Choose repair 1, 2, or press Enter to cancel: ", prompt_fn=None, stderr=None).strip()
            if choice == "2":
                return _machine_doctor(args, runtime, machine, preview=machine_preview)
            if choice != "1":
                report["repair"] = {"status": "declined"}
    if roster and roster.converged and entry:
        local, conflict = BindingIndex(roster.bindings).match(entry)
        if local and not conflict:
            _check_expected_project_machine(args.expect_machine, local.machine_name)
            if (
                entry.enabled
                and local.enabled
                and any(f["code"] in {"project_unavailable", "schema_lock_unavailable"} for f in report["findings"])
            ):
                report.update(project_id=entry.project_id, machine_name=local.machine_name, enabled=True)
                report["findings"].append(
                    _finding(
                        "optional_disable",
                        "Still using this project? Restore the mount or check directory access.",
                        "Only if retired here: disable new work locally. Running tasks will not be cancelled.",
                        command(
                            runtime,
                            "project",
                            "disable",
                            str(entry.shared_root.parent),
                            expect_machine=args.expect_machine,
                        ),
                    )
                )
            elif not entry.enabled and not local.enabled:
                _record_disabled_removal_guidance(runtime, entry, local, report, expect_machine=args.expect_machine)
    if args.fix and report["repair"]["status"] not in {"declined", "confirmation_required"}:
        _repair(args, runtime, report, plan, binding, roster, project_findings=project_findings)
    if report["repair"]["status"] == "applied":
        with ActivityIndicator("Verifying post-repair readiness…", args=args) as indicator:
            if indicator.enabled:
                machine = _await_post_repair_intake(
                    runtime,
                    report,
                    deadline=time.monotonic() + float(DEFAULT_START_TIMEOUT_SECONDS),
                    sleep=indicator.sleep,
                )
            else:
                machine = _await_post_repair_intake(
                    runtime,
                    report,
                    deadline=time.monotonic() + float(DEFAULT_START_TIMEOUT_SECONDS),
                )
        refreshed_preview = _machine_preview(runtime, machine) if args.project is None and args.path is None else None
        _append_machine_issues(
            runtime,
            report,
            machine,
            expect_machine=args.expect_machine,
            repair_available=bool(refreshed_preview),
        )
    local_project = _target_project_entry(machine, report["project_id"])
    unverified_states = (
        {"unknown", "blocked", "starting"} if report["repair"]["status"] == "applied" else {"unknown", "blocked"}
    )
    if (
        not report["findings"]
        and local_project
        and local_project["enabled"]
        and local_project["intake"] in unverified_states
    ):
        report["findings"].append(
            _finding(
                "intake_unverified",
                local_project["reason"],
                "Inspect current scheduling evidence.",
                command(runtime, "agent", "status", "--details", expect_machine=args.expect_machine),
            )
        )

    if roster is not None and (report["schema_lock"] or {}).get("state") not in {"unavailable", "busy"}:
        with ActivityIndicator("Checking sibling projects…", args=args, background=True) as indicator:
            indicator.publish("Checking sibling projects…", step=3, total=4)
            sibling_kwargs: dict[str, Any] = {"inspect_drains": report["enabled_project_count"] == 0}
            if indicator.enabled:
                sibling_kwargs["on_progress"] = lambda idx, total: indicator.publish(
                    f"Checking sibling projects ({idx}/{total})…",
                    step=3,
                    total=4,
                )
            report["affected_projects"] = _siblings(runtime, roster.bindings, root, **sibling_kwargs)
    report["maintenance"] = (
        roster is not None
        and roster.converged
        and not report["affected_projects"]
        and not report["findings"]
        and report["enabled"] is False
        and report["enabled_project_count"] == 0
        and report["agent_state"] == "stopped"
        and report["drain"] is not None
        and report["drain"]["state"] == "drained"
    )
    if report["maintenance"]:
        from ..agent.lifecycle import machine_drain_blockers
        from ..runtime.locks import shared

        try:
            blockers = machine_drain_blockers(runtime, roster.bindings)
            scheduler_lock = runtime.paths["scheduler_lock"]
            if scheduler_lock.exists():
                with shared(scheduler_lock, blocking=False, create=False) as observed_stopped:
                    if not observed_stopped:
                        blockers.append("scheduler_ownership_unverified")
        except EVIDENCE_ERRORS as error:
            blockers = [str(error)]
        if blockers:
            report["maintenance"] = False
            report["findings"].append(
                _finding(
                    "machine_drain_incomplete",
                    f"Machine maintenance is blocked ({', '.join(blockers)}).",
                    "Inspect the local agent and outstanding work.",
                    command(runtime, "agent", "status", "--details", expect_machine=args.expect_machine),
                )
            )
    report["remediation"] = [
        {"summary": item["disposition"], "command": item["command"]}
        for item in report["findings"]
        if item["command"] is not None and item["code"] != "optional_disable"
    ]
    report["next_action"] = next((step["command"] for step in report["remediation"]), None)
    report["status"] = (
        "blocked"
        if report["findings"]
        else "repaired"
        if report["repair"]["status"] == "applied"
        else "maintenance"
        if report["maintenance"]
        else "healthy"
    )
    report.update(kind="project_doctor", scope="project")
    populate_capability_actions(runtime, machine, args.expect_machine)
    report["capabilities"] = machine["capabilities"]
    return CommandOutcome(
        int(report["status"] == "blocked"), CliOutput(OutputKind.PROJECT_DOCTOR, report, {"details": args.details})
    )
