"""Disable a local Project binding and observe its drain."""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..agent.bindings import ProjectBinding
from ..agent.context import MachineRuntime
from ..agent.drain_inspection import inspect_local_drain
from ..agent.inventory import BindingIndex, InventoryReconciliation, observe_live_bindings
from ..agent.lifecycle import ensure_machine_agent_started, inspect_local_project_io_drain, stop_drained_machine_agent
from ..agent.setup import set_project_enablement
from ..runtime.authority_scan import is_path_present
from ..runtime.records import validate_identifier
from ..runtime.tasks import load_task
from .activity import ActivityIndicator, format_agent_lifecycle_status, safe_emit_status
from .errors import CliOperationalError, CliUsageError, RemediationStep
from .interaction import ask_yes_no, is_interactive_session
from .lifecycle_porcelain import _OBSERVATION_ERRORS, _project_root, lifecycle_command
from .project_presentation import encode_display_text

if TYPE_CHECKING:
    from .outcome import CommandOutcome

DRAIN_TIMEOUT_SECONDS = 30.0
DRAIN_POLL_SECONDS = 0.15


def _roster(runtime: MachineRuntime, *, runtime_id: str) -> InventoryReconciliation:
    if any(is_path_present(runtime.paths[key]) for key in ("replacement_transaction", "registration_transaction")):
        raise RuntimeError("A local machine replacement or registration transaction is pending.")
    return observe_live_bindings(runtime, runtime_id=runtime_id)


def _assert_registration(runtime: MachineRuntime, binding: ProjectBinding, *, runtime_id: str) -> None:
    authority = runtime.registration_status(binding, runtime_id=runtime_id)
    if authority["state"] not in {"eligible", "expired"} or authority["generation"] != binding.generation:
        raise RuntimeError(authority.get("error") or f"The local registration is {authority['state']}.")


def _select_binding(
    runtime: MachineRuntime, selector: str | None, *, cwd: Path
) -> tuple[ProjectBinding, InventoryReconciliation]:
    runtime_id = runtime.observe_instance_id()
    roster = _roster(runtime, runtime_id=runtime_id)
    root, entry = _project_root(selector, entries=roster.entries, cwd=cwd)
    binding, conflict = BindingIndex(roster.bindings).match(entry) if entry else (None, False)
    if conflict or binding is None or binding.runtime_instance_id != runtime_id:
        raise CliOperationalError(
            "This Project requires an exact local registration.",
            code="project_not_registered",
            cause="The Project inventory and registry conflict."
            if conflict
            else "No matching local binding was found.",
            remediation=(
                RemediationStep(
                    "Inspect the selected local binding.",
                    lifecycle_command(runtime, "admin", "binding", str(root.parent)),
                ),
            ),
        )
    _assert_registration(runtime, binding, runtime_id=runtime_id)
    return binding, roster


def inspect_project_drain(runtime: MachineRuntime, binding: ProjectBinding) -> dict[str, Any]:
    """Inspect local Project evidence without repairing state or consuming records."""
    inspection = inspect_local_drain(runtime, binding.project_id, binding.shared_root, binding)
    blockers = []
    try:
        # Read in-flight requests first so a request that retires while producing
        # a reservation or process record still appears in one of the two views.
        blockers.extend(inspect_local_project_io_drain(runtime, binding))
        blockers.extend(runtime.binding_blockers(binding, read_only=True))
    except _OBSERVATION_ERRORS as exc:
        inspection["errors"].append(str(exc))
        inspection["error_count"] += 1
        blockers.append("local_drain_unavailable")
    if any("unavailable" in item.replace(":", "_").split("_") for item in blockers):
        inspection["error_count"] = max(inspection["error_count"], 1)
    inspection["blockers"] = sorted(set(blockers))
    if inspection["error_count"]:
        inspection.update(inspection_complete=False, state="unavailable")
    elif blockers and inspection["state"] == "drained":
        inspection["state"] = "draining"
    return inspection


def _label_drain_tasks(binding: ProjectBinding, drain: dict[str, Any]) -> None:
    examples = [
        item
        for items in drain["examples"].values()
        for item in items
        if isinstance(item, dict) and isinstance(item.get("task_id"), str)
    ]
    if not examples:
        return
    try:
        cfg = binding.root_config()
    except _OBSERVATION_ERRORS:
        return
    for task_id in {item["task_id"] for item in examples}:
        try:
            task = load_task(cfg, validate_identifier(task_id, "task_id"))
        except _OBSERVATION_ERRORS:
            continue
        if task.task_id == task_id and task.name:
            for item in examples:
                if item["task_id"] == task_id:
                    item["task_name"] = task.name


def _assert_still_disabled(
    runtime: MachineRuntime, binding: ProjectBinding, *, registry_revision: int
) -> InventoryReconciliation:
    runtime_id = runtime.observe_instance_id()
    roster = _roster(runtime, runtime_id=runtime_id)
    # A revision change cannot prove this binding stayed disabled continuously.
    if roster.registry_revision != registry_revision or binding not in roster.bindings:
        raise CliOperationalError(
            "The local registry changed after disabling this Project.",
            code="down_binding_changed",
            remediation=(
                RemediationStep(
                    "Inspect the current Project binding.",
                    lifecycle_command(runtime, "admin", "binding", str(binding.shared_root.parent)),
                ),
            ),
        )
    return roster


def _enabled_count(roster: InventoryReconciliation) -> int:
    return sum(binding.enabled for binding in roster.bindings)


def dispatch_down(args: argparse.Namespace, *, invocation_cwd: Path) -> CommandOutcome:
    from .outcome import CommandOutcome
    from .output import CliOutput, OutputKind

    if getattr(args, "runtime_root", None) is not None:
        raise CliUsageError("qexp down uses --machine-runtime-root to select the local machine.")
    if args.path is not None and args.project is not None:
        raise CliUsageError("Pass a positional Project or --project, whichever is convenient.")
    runtime = MachineRuntime(args.machine_runtime_root)
    selector = args.path if args.path is not None else args.project
    try:
        binding, roster = _select_binding(runtime, selector, cwd=invocation_cwd)
    except _OBSERVATION_ERRORS as exc:
        raise CliOperationalError(
            "The local Project registration could not be verified.",
            code="registration_unavailable",
            cause=str(exc),
        ) from exc
    if args.expect_machine and args.expect_machine != binding.machine_name:
        raise CliUsageError(
            f"Expected this Project's machine to be {args.expect_machine!r}, found {binding.machine_name!r}."
        )

    project = str(binding.shared_root.parent)
    retry = lifecycle_command(runtime, "down", project, "--wait", *(["--stop-agent"] if args.stop_agent else []))
    try:
        if binding.enabled or not roster.converged:
            result = set_project_enablement(
                runtime,
                binding.project_id,
                False,
                expected_binding=binding,
                expected_registry_revision=roster.registry_revision,
            )
            if result["status"] != "committed" or result["effective_enabled"] is not False:
                raise RuntimeError(f"{result['status']}: {result['reason'] or 'disable could not be verified'}")
            revision = result["registry_revision"]
            binding = replace(binding, enabled=False, _canonical_paths=True)
        else:
            revision = roster.registry_revision
        roster = _assert_still_disabled(runtime, binding, registry_revision=revision)
        drain = inspect_project_drain(runtime, binding)
    except _OBSERVATION_ERRORS as exc:
        raise CliOperationalError(
            "Project admission could not be verified as disabled.",
            code="project_disable_failed",
            cause=str(exc),
            remediation=(RemediationStep("Retry the Project drain.", retry),),
        ) from exc

    interactive = is_interactive_session(args)
    wait = args.wait
    if drain["state"] in {"draining", "unavailable"} and interactive and not wait:
        from .output.lifecycle import _drain_evidence_lines

        _label_drain_tasks(binding, drain)
        label = encode_display_text(project)
        details = "\n".join(_drain_evidence_lines(drain))
        message = f"New work is disabled for {label}.\n"
        if details:
            message += f"{details}\n"
        wait = ask_yes_no(f"{message}Wait for the local drain? [y/N] ", default_yes=False)
    status = {"drained": "disabled"}.get(drain["state"], drain["state"])
    reason = None
    if wait and status in {"draining", "unavailable"}:
        try:
            with ActivityIndicator("Waiting for local drain…", args=args) as indicator:
                if indicator.enabled:
                    drain, timed_out = _wait_for_drain(
                        runtime,
                        binding,
                        revision=revision,
                        initial=drain,
                        sleep=indicator.sleep,
                        on_status=indicator.status_callback(format_agent_lifecycle_status),
                    )
                else:
                    drain, timed_out = _wait_for_drain(runtime, binding, revision=revision, initial=drain)
            status = "timeout" if timed_out else "disabled"
        except _OBSERVATION_ERRORS as exc:
            status = "unavailable"
            reason = str(exc)

    try:
        roster = _assert_still_disabled(runtime, binding, registry_revision=revision)
        _assert_registration(runtime, binding, runtime_id=binding.runtime_instance_id)
    except _OBSERVATION_ERRORS as exc:
        raise CliOperationalError(
            "The Project registration could not be confirmed after the drain check.",
            code="down_binding_changed",
            cause=str(exc),
            remediation=(RemediationStep("Retry the Project drain.", retry),),
        ) from exc
    enabled_count = _enabled_count(roster)
    all_disabled = enabled_count == 0 and status == "disabled"
    stop_agent = args.stop_agent
    if interactive and all_disabled and not stop_agent:
        stop_agent = ask_yes_no(
            "No Projects are enabled. Stop the local agent if it is fully drained? [y/N] ", default_yes=False
        )
    agent_stop = {"status": "not_requested", "reason": None, "blockers": []}
    if stop_agent:
        if status != "disabled":
            agent_stop = {"status": "blocked", "reason": "project_drain_incomplete", "blockers": drain["blockers"]}
        else:
            with ActivityIndicator("Stopping local agent…", args=args) as indicator:
                if indicator.enabled:
                    agent_stop = stop_drained_machine_agent(
                        runtime,
                        binding,
                        expected_registry_revision=revision,
                        sleep=indicator.sleep,
                        on_status=indicator.status_callback(format_agent_lifecycle_status),
                    )
                else:
                    agent_stop = stop_drained_machine_agent(runtime, binding, expected_registry_revision=revision)
    _label_drain_tasks(binding, drain)
    next_action = (
        lifecycle_command(runtime, "up", project, "--yes")
        if status == "disabled" and agent_stop["status"] != "blocked"
        else retry
        if status != "disabled"
        else lifecycle_command(runtime, "agent", "status", "--details")
    )
    payload = {
        "action": "down",
        "status": status,
        "project": project,
        "project_id": binding.project_id,
        "machine_name": binding.machine_name,
        "enabled": False,
        "drain": drain,
        "reason": reason,
        "enabled_project_count": enabled_count,
        "maintenance": all_disabled and agent_stop["status"] in {"stopped", "already_stopped"},
        "agent_stop": agent_stop,
        "next_action": next_action,
    }
    exit_code = int(status in {"timeout", "unavailable"} or agent_stop["status"] == "blocked")
    return CommandOutcome(exit_code, CliOutput(OutputKind.PROJECT_DOWN, payload))


def _service_terminal_cleanup(
    runtime_root: Path, binding: ProjectBinding, revision: int, deadline: float, stop_event
) -> None:
    """Service terminal receipts while the daemon owns reservation accounting."""
    from ..agent.helpers import _binding_config
    from ..authority import AuthoritySupervisor

    runtime = MachineRuntime(runtime_root)
    supervisor = AuthoritySupervisor(_binding_config(runtime, binding), reservation_runtime_root=runtime.root)
    try:
        while not stop_event.is_set() and time.monotonic() < deadline:
            _assert_still_disabled(runtime, binding, registry_revision=revision)
            with runtime.binding_write_guard(binding) as eligible:
                if eligible:
                    _assert_still_disabled(runtime, binding, registry_revision=revision)
                    supervisor.reconcile_terminal_cleanup(reconcile_accounting=False)
            stop_event.wait(DRAIN_POLL_SECONDS)
    finally:
        supervisor.close()


def _wait_for_drain(
    runtime: MachineRuntime,
    binding: ProjectBinding,
    *,
    revision: int,
    initial: dict[str, Any],
    sleep: Callable[[float], None] | None = None,
    on_status: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[dict[str, Any], bool]:
    deadline = time.monotonic() + DRAIN_TIMEOUT_SECONDS
    drain = initial
    start_kwargs: dict[str, Any] = {
        "inspect_projects": False,
        "verify_locked": lambda: _assert_still_disabled(runtime, binding, registry_revision=revision),
    }
    if sleep is not None:
        start_kwargs["sleep"] = sleep
    if on_status is not None:
        start_kwargs["on_status"] = on_status
    ensure_machine_agent_started(runtime, **start_kwargs)
    import multiprocessing

    from ..runtime.responsibility import responsibility_root

    ledger_root = responsibility_root(runtime.project_paths(binding.project_id)["root"])
    cleaner = None
    stop_event = None
    try:
        while time.monotonic() < deadline:
            _assert_still_disabled(runtime, binding, registry_revision=revision)
            drain = inspect_project_drain(runtime, binding)
            _assert_still_disabled(runtime, binding, registry_revision=revision)
            if drain["state"] == "drained":
                return drain, False
            active_count = sum(int(v) for v in (drain.get("counts") or {}).values() if isinstance(v, int) and v > 0)
            safe_emit_status(on_status, {"phase": "draining", "active_count": active_count})
            if cleaner is None and (
                drain["counts"].get("recovery_responsibilities")
                or (not drain["inspection_complete"] and is_path_present(ledger_root))
            ):
                # Shared cleanup proof can wait on storage. Keep that wait out of
                # the caller's deadline and leave durable receipts for a retry.
                context = multiprocessing.get_context("spawn")
                stop_event = context.Event()
                cleaner = context.Process(
                    target=_service_terminal_cleanup,
                    args=(runtime.root, binding, revision, deadline, stop_event),
                    daemon=True,
                )
                cleaner.start()
            (time.sleep if sleep is None else sleep)(max(0.0, min(DRAIN_POLL_SECONDS, deadline - time.monotonic())))
        return drain, True
    finally:
        if cleaner is not None and cleaner.pid is not None:
            stop_event.set()
            cleaner.join(timeout=0.25)
            if cleaner.is_alive():
                cleaner.kill()
                cleaner.join(timeout=1)
