"""Diagnose one selected Project and offer guarded local lifecycle repairs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..agent.bindings import ProjectBinding
from ..agent.context import MachineRuntime
from ..agent.drain_inspection import inspect_local_drain
from ..agent.identity import load_identity_record
from ..agent.inventory import BindingIndex, InventoryReconciliation, ProjectInventoryEntry, observe_live_bindings
from ..agent.setup import _load_project_identity
from ..layout import load_root_config
from ..runtime.project_format import PROJECT_FORMAT_VERSION
from .errors import CliOperationalError, CliUsageError
from .interaction import ask_yes_no, is_interactive_session
from .lifecycle_doctor_evidence import (
    EVIDENCE_ERRORS,
    journal_evidence,
    observe_schema_lock,
    operation_evidence,
    schema_version,
)
from .lifecycle_porcelain import UpPlan, _adoption_required, _project_root, _up_command, apply_up_plan, inspect_up_plan
from .lifecycle_porcelain import lifecycle_command as command
from .project_presentation import encode_display_text

if TYPE_CHECKING:
    from .outcome import CommandOutcome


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
    runtime: MachineRuntime, bindings: tuple[ProjectBinding, ...], root: Path, *, inspect_drains: bool
) -> list[dict[str, Any]]:
    outcomes = []
    for binding in bindings:
        if binding.shared_root == root:
            continue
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
) -> dict[str, Any]:
    upgrade, pending = journal_evidence(root, project_id)
    upgrade_command = command(runtime, "admin", "upgrade", "status", "--project", project_id) if registered else None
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
    runtime: MachineRuntime, project: str, drain: dict[str, Any], version: int, findings: list[dict[str, Any]]
) -> None:
    if drain["state"] == "draining" or (version == 6 and (drain["enabled"] or any(drain["counts"].values()))):
        if version == 6:
            disposition = (
                "Use the released bridge on this machine to disable new work and drain retained reservations "
                "and recovery responsibilities before running the migration dry run."
            )
            next_action = command(runtime, "agent", "reservations")
        else:
            disposition = "Keep this Project disabled while the local agent drains its retained work."
            next_action = command(runtime, "down", project, "--wait")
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
                command(runtime, "agent", "status", "--details"),
            )
        )


def _inspect(
    runtime: MachineRuntime, root: Path, entry: ProjectInventoryEntry | None, roster: InventoryReconciliation | None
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
                    command(runtime, "project", "binding", project),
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
                        command(runtime, "agent", "status", "--details"),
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
        _record_drain_findings(runtime, project, drain, version, findings)
        report["upgrade"] = _record_shared_findings(
            runtime, root, project_id, version, findings, registered=binding is not None
        )

        if version != PROJECT_FORMAT_VERSION:
            if version == 6:
                findings.append(
                    _finding(
                        "schema_upgrade_required",
                        f"The Project uses schema {version} and requires the offline migration.",
                        "After verifying all bound machines are drained, check the offline migration blockers.",
                        command(runtime, "admin", "migrate", project, "--dry-run"),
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
            exc = _adoption_required(plan)
            action = None if not exc.remediation else exc.remediation[0].command
            findings.append(_finding(exc.code, str(exc), "Verify ownership before explicitly activating.", action))
        elif binding is None:
            findings.append(
                _finding(
                    "project_not_registered",
                    "This Project has no exact local binding.",
                    "Review the explicit activation plan if you intend to enroll this machine.",
                    _up_command(plan),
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
                    _up_command(plan),
                    generation=binding.generation,
                )
            )
        if binding and binding.enabled and report["agent_state"] == "stopped" and not findings:
            findings.append(
                _finding(
                    "agent_stopped",
                    "The local agent is stopped while this Project is enabled.",
                    "Bring the Project up to resume local work.",
                    _up_command(plan),
                )
            )
        return report, plan, binding


def _repair(
    args: argparse.Namespace,
    runtime: MachineRuntime,
    report: dict[str, Any],
    plan: UpPlan | None,
    binding: ProjectBinding | None,
    roster: InventoryReconciliation | None,
) -> None:
    report["repair"] = {"status": "unavailable"}
    codes = {item["code"] for item in report["findings"]}
    if not codes:
        report["repair"] = {"status": "not_needed"}
        return
    if plan is None or binding is None or roster is None or plan.binding != binding:
        return
    if codes == {"registration_expired"}:
        action = "Renew and activate"
    elif codes == {"project_draining"} and not binding.enabled:
        action = "Continue draining"
    else:
        return

    interactive_args = argparse.Namespace(**vars(args))
    interactive_args.yes = False
    if not is_interactive_session(interactive_args):
        report["repair"] = {"status": "confirmation_required", "reason": "interactive_terminal_required"}
        return
    target = encode_display_text(report["project"])
    machine = encode_display_text(binding.machine_name)
    if not args.yes and not ask_yes_no(f"{action} {target} on {machine}? [y/N] ", default_yes=False):
        report["repair"] = {"status": "declined"}
        return

    try:
        current_roster, error = _observe_roster(runtime)
        if error or current_roster != roster:
            raise RuntimeError("The local roster changed during confirmation. Rerun doctor.")
        root = binding.shared_root
        entry = next((item for item in roster.entries if item.shared_root == root), None)
        before, current_plan, current_binding = _inspect(runtime, root, entry, current_roster)
        if current_binding != binding or current_plan != plan or before["findings"] != report["findings"]:
            raise RuntimeError("Project findings changed during confirmation. Rerun doctor.")
        if codes == {"registration_expired"}:
            result = apply_up_plan(plan)
            report["repair"] = {
                "status": "applied" if result["status"] == "ready" else result["status"],
                "result": result,
            }
        else:
            from .lifecycle_down import _assert_registration, _assert_still_disabled, _wait_for_drain

            revision = roster.registry_revision
            _assert_still_disabled(runtime, binding, registry_revision=revision)
            _assert_registration(runtime, binding, runtime_id=binding.runtime_instance_id)
            drain, timed_out = _wait_for_drain(runtime, binding, revision=revision, initial=report["drain"])
            _assert_still_disabled(runtime, binding, registry_revision=revision)
            report["drain"] = drain
            report["repair"] = {"status": "timeout" if timed_out else "applied"}
        if report["repair"]["status"] == "applied":
            refreshed, error = _observe_roster(runtime)
            if error or refreshed is None:
                raise RuntimeError("The current Project roster could not be verified after repair.")
            repair = report["repair"]
            fresh, _, _ = _inspect(runtime, root, entry, refreshed)
            report.update(fresh, repair=repair)
    except (CliOperationalError, *EVIDENCE_ERRORS) as exc:
        report["repair"] = {"status": "failed", "reason": str(exc), "cause": getattr(exc, "cause", None)}


def dispatch_doctor(args: argparse.Namespace, *, invocation_cwd: Path) -> CommandOutcome:
    from .outcome import CommandOutcome
    from .output import CliOutput, OutputKind

    if getattr(args, "runtime_root", None) is not None:
        raise CliUsageError("qexp doctor uses --machine-runtime-root to select the local machine.")
    if args.path is not None and args.project is not None:
        raise CliUsageError("Pass a positional Project or --project, whichever is convenient.")
    try:
        runtime = MachineRuntime(args.machine_runtime_root)
        roster, roster_error = _observe_roster(runtime)
        selector = args.path if args.path is not None else args.project
        root, entry = _project_root(
            selector, entries=roster.entries if roster else (), cwd=invocation_cwd, validate_contract=False
        )
    except EVIDENCE_ERRORS as exc:
        raise CliOperationalError(
            "The selected Project could not be located.", code="project_unavailable", cause=str(exc)
        ) from exc

    report, plan, binding = _inspect(runtime, root, entry, roster)
    if args.expect_machine and report["machine_name"] != args.expect_machine:
        raise CliUsageError(
            f"Expected this Project's machine to be {args.expect_machine!r}, found {report['machine_name']!r}."
        )
    if roster_error:
        report["findings"].append(
            _finding(
                "machine_roster_unavailable",
                f"The local roster could not be verified ({roster_error}).",
                "Inspect the local machine identity and inventory.",
                command(runtime, "admin", "check", "--identity"),
            )
        )
    if args.fix:
        _repair(args, runtime, report, plan, binding, roster)

    if roster is not None and (report["schema_lock"] or {}).get("state") not in {"unavailable", "busy"}:
        report["affected_projects"] = _siblings(
            runtime, roster.bindings, root, inspect_drains=report["enabled_project_count"] == 0
        )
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
                    command(runtime, "agent", "status", "--details"),
                )
            )
    report["remediation"] = [
        {"summary": item["disposition"], "command": item["command"]}
        for item in report["findings"]
        if item["command"] is not None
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
    return CommandOutcome(int(report["status"] == "blocked"), CliOutput(OutputKind.PROJECT_DOCTOR, report))
