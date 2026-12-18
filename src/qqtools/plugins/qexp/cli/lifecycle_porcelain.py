"""Read-only planning and guarded activation for qexp up."""

from __future__ import annotations

import argparse
import shlex
import socket
import sys
import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..agent.bindings import ProjectBinding
from ..agent.config import load_agent_config, validate_agent_name
from ..agent.context import MachineRuntime
from ..agent.identity import load_identity_record, require_fresh_runtime
from ..agent.inventory import (
    BindingIndex,
    ProjectInventoryEntry,
    find_inventory_entries,
    inventory_selection_error,
    observe_live_bindings,
)
from ..agent.lifecycle import get_machine_agent_status
from ..agent.project_recovery import assert_binding_mutation_allowed
from ..agent.setup import (
    _load_project_identity,
    initialize_machine,
    initialize_project,
    register_projects,
    renew_local_registration,
    set_project_enablement,
)
from ..commands.context import ProjectSelectionError, resolve_project
from ..layout import load_machine_registration, load_root_config
from ..runtime.ownership_observation import inspect_machine_active_claims
from ..runtime.registration_authority import RegistrationIdentity, registration_state
from ..runtime.registration_protocol import assert_name_unreserved
from ..saved_context import normalize_project_path
from .activity import ActivityIndicator, format_agent_lifecycle_status, safe_emit_status
from .bootstrap import _has_legacy_project_markers
from .command_format import lifecycle_command
from .errors import CliOperationalError, CliUsageError, RemediationStep
from .interaction import ask_yes_no, is_interactive_session
from .output.components import format_path_prompt_block
from .output.primitives import is_ascii_mode
from .output.setup import format_adopted_claims_summary
from .output.style import should_use_color
from .project_presentation import encode_display_text

_OBSERVATION_ERRORS = (OSError, RuntimeError, ValueError, KeyError, TypeError, RecursionError)

if TYPE_CHECKING:
    from .outcome import CommandOutcome


@dataclass(frozen=True, slots=True)
class UpPlan:
    runtime: MachineRuntime
    runtime_id: str | None
    project_id: str
    shared_root: Path
    machine_name: str
    requested_machine: str | None
    binding: ProjectBinding | None
    entry: ProjectInventoryEntry | None
    registration_state: str
    foreign_owner: RegistrationIdentity | None = None
    needs_init: bool = False

    @property
    def foreign_generation(self) -> str | None:
        return self.foreign_owner.generation if self.foreign_owner is not None else None

    @property
    def project_directory(self) -> Path:
        return self.shared_root.parent

    @property
    def steps(self) -> tuple[str, ...]:
        steps = []
        if self.runtime_id is None:
            steps.append(f"Initialize this machine as {self.machine_name}")
        if self.needs_init:
            steps.append(f"Initialize new Project at {self.project_directory}")
        if self.binding is None:
            action = "Adopt the inactive registration" if self.foreign_generation else "Register this Project"
            steps.append(f"{action} as {self.machine_name}")
        elif self.registration_state == "expired":
            steps.append(f"Reactivate the existing registration as {self.machine_name}")
        if (self.binding is not None and not self.binding.enabled) or (
            self.binding is None and self.entry is not None and not self.entry.enabled
        ):
            steps.append("Enable this Project")
        steps.append("Ensure the local agent is running and wait for this Project")
        return tuple(steps)


def _machine_args(machine_name: str | None) -> list[str]:
    if machine_name is None:
        return []
    return [f"--machine={machine_name}"] if machine_name.startswith("-") else ["--machine", machine_name]


def _up_command(
    plan: UpPlan,
    *,
    machine_name: str | None = None,
    adopt: bool = False,
    expect_machine: str | None = None,
) -> str:
    name = machine_name or plan.requested_machine
    if plan.runtime_id is None or adopt:
        name = name or plan.machine_name
    init_flag = ["--init"] if plan.needs_init else []
    adoption = ["--adopt-existing"] if adopt else []
    return lifecycle_command(
        plan.runtime,
        "up",
        str(plan.project_directory),
        *init_flag,
        "--yes",
        *_machine_args(name),
        *adoption,
        expect_machine=expect_machine,
    )


def _init_target_shared_root(
    selector: str | Path | None,
    *,
    entries: tuple[ProjectInventoryEntry, ...],
    cwd: Path,
) -> Path | None:
    """Return a missing shared_root to initialize when `qexp up --init` is requested."""
    if selector is not None:
        if find_inventory_entries(entries, selector, cwd=cwd):
            return None
        candidate = normalize_project_path(cwd / Path(selector).expanduser())
        if candidate.exists() or candidate.is_symlink():
            return None
        if _has_legacy_project_markers(candidate.parent):
            raise CliOperationalError(
                f"Existing legacy metadata in {candidate.parent} cannot be initialized automatically.",
                code="damaged_or_legacy_project",
                next_action=shlex.join(["qexp", "admin", "check", "--project", str(candidate.parent)]),
            )
        return candidate
    try:
        selection = resolve_project(invocation_cwd=cwd, validate_contract=True)
    except ProjectSelectionError as exc:
        if not str(exc).startswith("Project is required;"):
            return None
    else:
        if selection.source != "saved":
            return None
    candidate = normalize_project_path(cwd)
    if candidate.exists() or candidate.is_symlink():
        return None
    if _has_legacy_project_markers(candidate.parent):
        raise CliOperationalError(
            f"Existing legacy metadata in {candidate.parent} cannot be initialized automatically.",
            code="damaged_or_legacy_project",
            next_action=shlex.join(["qexp", "admin", "check", "--project", str(candidate.parent)]),
        )
    return candidate


def _project_root(
    selector: str | Path | None,
    *,
    entries: tuple[ProjectInventoryEntry, ...],
    cwd: Path,
    validate_contract: bool = True,
) -> tuple[Path, ProjectInventoryEntry | None]:
    if selector is None:
        root = resolve_project(invocation_cwd=cwd, validate_contract=validate_contract).shared_root
        matches = find_inventory_entries(entries, root, cwd=cwd, path_only=True)
    else:
        matches = find_inventory_entries(entries, selector, cwd=cwd)
        root = matches[0].shared_root if matches else normalize_project_path(cwd / Path(selector).expanduser())
    if len(matches) > 1:
        raise CliUsageError(inventory_selection_error(selector or root, matches, entries))
    return root, matches[0] if matches else None


def _read_project(
    runtime: MachineRuntime, selector: str | Path | None, *, entries: tuple[ProjectInventoryEntry, ...], cwd: Path
) -> tuple[Path, str, ProjectInventoryEntry | None]:
    try:
        root, entry = _project_root(selector, entries=entries, cwd=cwd)
        stable_id = _load_project_identity(root)
        load_root_config(root, "unbound", require_initialized=True)
    except _OBSERVATION_ERRORS as exc:
        remediation = ()
        if "root" in locals():
            remediation = (
                RemediationStep(
                    "Inspect the shared Project.", lifecycle_command(runtime, "admin", "check", "-p", str(root.parent))
                ),
            )
        raise CliOperationalError(
            "An existing, accessible qexp Project is required.",
            code="project_unavailable",
            cause=(
                "Pass a Project path to qexp up or select it with qexp use."
                if isinstance(exc, ProjectSelectionError) and str(exc).startswith("Project is required;")
                else str(exc)
            ),
            remediation=remediation,
        ) from exc
    if entry is not None and entry.project_id != stable_id:
        raise CliOperationalError(
            "The selected Project does not match its local inventory identity.", code="project_identity_conflict"
        )
    return root, stable_id, entry


def _proposed_name(
    explicit: str | None,
    binding: ProjectBinding | None,
    *,
    initialized: bool,
    default: str,
) -> str:
    try:
        explicit = validate_agent_name(explicit) if explicit is not None else None
        if binding is not None:
            if explicit is not None and explicit != binding.machine_name:
                raise CliUsageError(
                    f"This Project is already registered locally as {binding.machine_name!r}. "
                    "A MachineRuntime uses one machine name for every Project."
                )
            return binding.machine_name
        if initialized:
            if explicit is not None and explicit != default:
                raise CliUsageError(
                    f"This MachineRuntime is already initialized as {default!r}. "
                    "Every Project uses this machine name; omit --machine."
                )
            return validate_agent_name(default)
        return validate_agent_name(explicit or default)
    except ValueError as exc:
        raise CliUsageError(str(exc)) from exc


def inspect_up_plan(
    runtime: MachineRuntime,
    selector: str | Path | None,
    *,
    cwd: Path,
    machine_name: str | None = None,
    allow_init: bool = False,
) -> UpPlan:
    """Inspect one existing Project (or planned `--init` target) and local identity without writing state."""
    runtime_id = None
    entries = ()
    bindings = ()
    try:
        identity = load_identity_record(runtime.paths["identity"])
        if identity is None:
            require_fresh_runtime(runtime.root)
            default_name = socket.gethostname().split(".", 1)[0] or "local"
        else:
            runtime_id = runtime.observe_instance_id()
            default_name = load_agent_config(runtime).name
            try:
                runtime.paths["replacement_transaction"].lstat()
            except FileNotFoundError:
                pass
            else:
                raise RuntimeError("A local machine identity replacement is pending.")
            roster = observe_live_bindings(runtime, runtime_id=runtime_id)
            entries = roster.entries
            bindings = roster.bindings
    except _OBSERVATION_ERRORS as exc:
        raise CliOperationalError(
            "The local qexp machine could not be inspected.",
            code="machine_unavailable",
            cause=str(exc),
            remediation=(
                RemediationStep(
                    "Inspect the local machine identity.", lifecycle_command(runtime, "admin", "check", "--identity")
                ),
            ),
        ) from exc

    if allow_init:
        init_root = _init_target_shared_root(selector, entries=entries, cwd=cwd)
        if init_root is not None:
            chosen_name = _proposed_name(machine_name, None, initialized=runtime_id is not None, default=default_name)
            return UpPlan(
                runtime,
                runtime_id,
                "",
                init_root,
                chosen_name,
                machine_name,
                None,
                None,
                "unregistered",
                needs_init=True,
            )

    root, stable_id, entry = _read_project(runtime, selector, entries=entries, cwd=cwd)
    exact_entry = entry or ProjectInventoryEntry(stable_id, root, _canonical_paths=True)
    _known, inventory_conflict = BindingIndex(entries).match(exact_entry)
    binding, conflict = BindingIndex(bindings).match(exact_entry)
    if conflict or inventory_conflict or (binding is not None and entry is None):
        raise CliOperationalError(
            "The local registry or inventory conflicts with the selected Project.",
            code="project_identity_conflict",
        )
    chosen_name = _proposed_name(machine_name, binding, initialized=runtime_id is not None, default=default_name)
    try:
        if runtime_id is not None:
            assert_binding_mutation_allowed(runtime.root, stable_id, binding, read_only=True)
        if binding is not None:
            authority = runtime.registration_status(binding, runtime_id=runtime_id)
            state = authority["state"]
            if state not in {"eligible", "expired"}:
                raise RuntimeError(authority.get("error") or f"Exact local registration is {state}.")
            return UpPlan(runtime, runtime_id, stable_id, root, chosen_name, machine_name, binding, entry, state)

        cfg = load_root_config(root, chosen_name, require_initialized=True)
        assert_name_unreserved(cfg)
        document = load_machine_registration(cfg)
        if document is None:
            return UpPlan(runtime, runtime_id, stable_id, root, chosen_name, machine_name, None, entry, "unregistered")
        record = document["registration"]
        state = registration_state(record)
        same_owner = record["runtime_instance_id"] == runtime_id and record["runtime_root"] == str(runtime.root)
        owner = (
            None
            if same_owner
            else RegistrationIdentity(
                stable_id, record["generation"], record["runtime_instance_id"], record["runtime_root"]
            )
        )
        return UpPlan(runtime, runtime_id, stable_id, root, chosen_name, machine_name, None, entry, state, owner)
    except _OBSERVATION_ERRORS as exc:
        raise CliOperationalError(
            "The Project registration could not be verified.",
            code="registration_unavailable",
            cause=str(exc),
            remediation=(
                RemediationStep(
                    "Inspect the Project binding.", lifecycle_command(runtime, "admin", "binding", str(root.parent))
                ),
            ),
        ) from exc


def _available_machine_name(plan: UpPlan) -> str | None:
    """Check a bounded set of concrete alternatives on the selected Project."""
    try:
        for suffix in (2, 3, 4, 5, uuid.uuid4().hex[:10]):
            name = f"{plan.machine_name}-{suffix}"
            cfg = load_root_config(plan.shared_root, name, require_initialized=True)
            if load_machine_registration(cfg) is not None:
                continue
            try:
                assert_name_unreserved(cfg)
            except RuntimeError:
                continue
            return name
    except _OBSERVATION_ERRORS:
        return None
    return None


def _adoption_required(plan: UpPlan, *, expect_machine: str | None = None) -> CliOperationalError:
    active = plan.registration_state == "eligible"
    remediation = []
    if not active:
        remediation.append(
            RemediationStep(
                "Explicitly adopt the inactive registration.",
                _up_command(plan, adopt=True, expect_machine=expect_machine),
            )
        )
    alternative = _available_machine_name(plan)
    if alternative is not None and (expect_machine is None or alternative == expect_machine):
        remediation.append(
            RemediationStep(
                f"Register this machine as {alternative}.",
                _up_command(plan, machine_name=alternative, expect_machine=expect_machine),
            )
        )
    detail = "still has active write eligibility" if active else "requires explicit adoption"
    cause = f"The existing registration {detail}."
    if alternative is not None and expect_machine is not None and alternative != expect_machine:
        cause += f" Choose another machine name without --expect-machine {expect_machine!r} to register a different identity."
    return CliOperationalError(
        f"Another machine owns the registration as {plan.machine_name!r}.",
        code="active_registration_conflict" if active else "adoption_required",
        cause=cause,
        remediation=tuple(remediation),
    )


def _verify_confirmed_plan(plan: UpPlan) -> UpPlan:
    current = inspect_up_plan(
        plan.runtime,
        plan.shared_root,
        cwd=plan.project_directory,
        machine_name=plan.requested_machine,
        allow_init=plan.needs_init,
    )
    if (
        current.runtime_id != plan.runtime_id
        or current.needs_init != plan.needs_init
        or current.project_id != plan.project_id
        or current.machine_name != plan.machine_name
        or current.binding != plan.binding
        or current.entry != plan.entry
        or current.foreign_owner != plan.foreign_owner
        or (
            current.registration_state != plan.registration_state
            and (plan.registration_state, current.registration_state) != ("expired", "eligible")
        )
    ):
        raise CliOperationalError(
            "The local machine or Project registration changed. Run qexp up again.", code="up_plan_changed"
        )
    if current.foreign_generation and current.registration_state == "eligible":
        raise _adoption_required(current)
    return current


def _apply_registration(plan: UpPlan, runtime_id: str) -> ProjectBinding:
    runtime = plan.runtime
    binding = plan.binding
    if binding is None:
        result = register_projects(
            runtime,
            (plan.shared_root,),
            adopt_existing=plan.foreign_generation is not None,
            expected_adoption=plan.foreign_owner,
            expected_runtime_id=runtime_id,
            expected_machine_name=plan.machine_name,
            expected_project_id=plan.project_id,
        )
        row = next((item for item in result["projects"] if item.get("project_id") == plan.project_id), None)
        if row is None or row["status"] not in {"registered", "disabled"}:
            reason = next((item.get("reason") for item in result["projects"] if item.get("reason")), None)
            raise RuntimeError(reason or "The Project could not be registered.")
        binding, conflict = BindingIndex(runtime.load_registry_uncached()[1]).match(
            ProjectInventoryEntry(plan.project_id, plan.shared_root, _canonical_paths=True)
        )
        if (
            conflict
            or binding is None
            or binding.generation != row.get("registration_generation")
            or binding.enabled != row["enabled"]
            or binding.machine_name != plan.machine_name
            or binding.runtime_instance_id != runtime_id
            or binding.runtime_root not in (None, str(runtime.root))
        ):
            raise RuntimeError("The new Project registration changed before it could be enabled.")
    elif plan.registration_state == "expired":
        renew_local_registration(runtime, binding)
    if not binding.enabled:
        result = set_project_enablement(runtime, plan.project_id, True, expected_binding=binding)
        if result["status"] != "committed":
            raise RuntimeError(result.get("reason") or "The Project could not be enabled.")
    return replace(binding, enabled=True)


def apply_up_plan(
    plan: UpPlan,
    *,
    adopt_existing: bool = False,
    allow_agent_start: bool = True,
    sleep: Callable[[float], None] | None = None,
    on_status: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Apply an authorized plan, then wait for the exact selected Project."""
    from ..agent.lifecycle import ensure_machine_agent_started
    from ..agent.readiness import capture_readiness_snapshot, wait_for_readiness

    if plan.foreign_generation and (not adopt_existing or plan.registration_state == "eligible"):
        raise _adoption_required(plan)
    plan = _verify_confirmed_plan(plan)
    runtime = plan.runtime
    safe_emit_status(on_status, {"phase": "preparing"})
    try:
        if plan.needs_init:
            initialize_project(plan.shared_root)
            stable_id = _load_project_identity(plan.shared_root)
            load_root_config(plan.shared_root, "unbound", require_initialized=True)
            plan = replace(plan, project_id=stable_id, needs_init=False)
        if plan.runtime_id is None:
            # A plan can authorize first initialization only.
            initialize_machine(runtime, plan.machine_name, confirmed=False)
            runtime.require_initialized()
        runtime_id = plan.runtime_id or runtime.observe_instance_id()
        prepared = _apply_registration(plan, runtime_id)
    except _OBSERVATION_ERRORS as exc:
        raise CliOperationalError(
            "The Project could not be prepared for this machine.",
            code="project_activation_failed",
            cause=str(exc),
            remediation=(RemediationStep("Retry this Project activation.", _up_command(plan, adopt=adopt_existing)),),
        ) from exc

    agent_status = lifecycle_command(runtime, "agent", "status", "--details")
    process = None
    try:
        snapshot = capture_readiness_snapshot(runtime, project_ids=[plan.project_id])
        if not snapshot["inventory_converged"]:
            raise RuntimeError("Local Project registrations could not be reconciled.")

        if not runtime.registration_status(prepared, runtime_id=runtime_id)["write_eligible"]:
            raise RuntimeError("The confirmed Project registration is no longer eligible.")

        def verify_prepared():
            if runtime.observe_instance_id() != runtime_id or prepared not in runtime.load_registry_uncached()[1]:
                raise RuntimeError("The confirmed Project binding changed before startup.")

        snapshot["expected_binding"] = prepared.to_dict()
        safe_emit_status(on_status, {"phase": "starting"})
        start_kwargs: dict[str, Any] = {
            "inspect_projects": False,
            "verify_locked": verify_prepared,
            "allow_start": allow_agent_start,
        }
        if sleep is not None:
            start_kwargs["sleep"] = sleep
        if on_status is not None:
            start_kwargs["on_status"] = on_status
        process, _status = ensure_machine_agent_started(runtime, **start_kwargs)
        readiness_kwargs: dict[str, Any] = {}
        if sleep is not None:
            readiness_kwargs["sleep"] = sleep
        if on_status is not None:
            readiness_kwargs["on_status"] = on_status
        readiness = wait_for_readiness(runtime, snapshot, **readiness_kwargs)
    except _OBSERVATION_ERRORS as exc:
        raise CliOperationalError(
            (
                "The local agent was started. Project readiness could not be verified."
                if process is not None
                else "The Project is enabled, but agent readiness could not be verified."
            ),
            code="agent_readiness_failed",
            cause=str(exc),
            remediation=(RemediationStep("Inspect the local agent.", agent_status),),
        ) from exc
    ready = readiness["ready"]
    adopted_extra: dict[str, Any] = {}
    if adopt_existing and plan.foreign_generation is not None:
        claims, verified = inspect_machine_active_claims(
            load_root_config(plan.shared_root, plan.machine_name),
            plan.machine_name,
            limit=256,
            exclude_generation=prepared.generation,
        )
        if claims or not verified:
            adopted_extra = {"adopted_active_claims": claims, "adopted_active_claims_verified": verified}
    return {
        "action": "up",
        "status": "ready" if ready else "timeout",
        "project_id": plan.project_id,
        "project": str(plan.project_directory),
        "machine_name": plan.machine_name,
        "agent_started": process is not None,
        "steps": list(plan.steps),
        "reason": readiness.get("reason"),
        "projects": readiness.get("projects", []),
        "affected_projects": readiness.get("affected_projects", []),
        **adopted_extra,
        "next_action": (lifecycle_command(runtime, "ps", "-p", str(plan.project_directory)) if ready else agent_status),
    }


def dispatch_up(args: argparse.Namespace, *, invocation_cwd: Path) -> CommandOutcome:
    from .outcome import CommandOutcome
    from .output import CliOutput, OutputKind

    if getattr(args, "runtime_root", None) is not None:
        raise CliUsageError("qexp up uses --machine-runtime-root to select the local machine.")
    if args.path is not None and args.project is not None:
        raise CliUsageError("Pass a positional Project or --project, whichever is convenient.")
    try:
        runtime = MachineRuntime(args.machine_runtime_root)
    except _OBSERVATION_ERRORS as exc:
        raise CliOperationalError(
            "The local machine path is invalid.", code="machine_unavailable", cause=str(exc)
        ) from exc
    selector = args.path if args.path is not None else args.project
    plan = inspect_up_plan(
        runtime,
        selector,
        cwd=invocation_cwd,
        machine_name=args.up_machine,
        allow_init=bool(getattr(args, "init", False)),
    )
    if args.expect_machine and args.expect_machine != plan.machine_name:
        raise CliUsageError(
            f"Expected this Project's machine to be {args.expect_machine!r}, found {plan.machine_name!r}."
        )
    interactive = is_interactive_session(args)
    adopt = args.adopt_existing
    if plan.foreign_generation and (plan.registration_state == "eligible" or not (adopt or interactive)):
        raise _adoption_required(plan)
    agent_running = False
    if (
        not plan.needs_init
        and plan.runtime_id is not None
        and plan.binding is not None
        and plan.binding.enabled
        and plan.registration_state == "eligible"
        and plan.foreign_generation is None
    ):
        try:
            agent_running = bool(get_machine_agent_status(runtime, inspect_projects=False).get("is_running"))
        except _OBSERVATION_ERRORS:
            agent_running = False
    if not args.yes and not agent_running:
        if not interactive:
            raise CliOperationalError(
                "Confirmation is required to bring this Project up.",
                code="confirmation_required",
                remediation=(RemediationStep("Confirm the activation plan.", _up_command(plan, adopt=adopt)),),
            )
        project = encode_display_text(str(plan.project_directory))
        preview_steps = list(plan.steps)
        if plan.foreign_generation is not None:
            active_claims, verified = inspect_machine_active_claims(
                load_root_config(plan.shared_root, plan.machine_name), plan.machine_name, limit=256
            )
            if active_claims:
                preview_steps.append(
                    f"Warning: {format_adopted_claims_summary(active_claims, plan.machine_name)} will become unsupervised."
                )
            if not verified:
                preview_steps.append(
                    f"Warning: active claims on prior {plan.machine_name} registration could not be verified."
                )
        steps = "\n".join(f"  {encode_display_text(step)}" for step in preview_steps)
        default_yes = plan.foreign_generation is None
        choice = "[Y/n]" if default_yes else "[y/N]"
        color = should_use_color(stream=sys.stderr, output_format="human")
        ascii_mode = is_ascii_mode({"color": color} if color else {}, stream=sys.stderr)
        prompt_block = format_path_prompt_block(
            "Bring Project up?",
            [(None, project)],
            f"Proceed {choice} ",
            color=color,
            ascii_mode=ascii_mode,
        )
        if steps:
            heading_line, _, rest = prompt_block.partition("\n")
            prompt_block = f"{heading_line}\n{steps}\n{rest}"
        if not ask_yes_no(prompt_block, default_yes=default_yes):
            raise CliUsageError("Project activation cancelled.")
        adopt = plan.foreign_generation is not None
    with ActivityIndicator("Bringing project up…", args=args) as indicator:
        if indicator.enabled:
            result = apply_up_plan(
                plan,
                adopt_existing=adopt,
                sleep=indicator.sleep,
                on_status=indicator.status_callback(format_agent_lifecycle_status),
            )
        else:
            result = apply_up_plan(plan, adopt_existing=adopt)
    return CommandOutcome(0 if result["status"] == "ready" else 1, CliOutput(OutputKind.PROJECT_UP, result))
