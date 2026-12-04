"""Fail-closed interactive TTY bootstrap for daily Porcelain commands."""

from __future__ import annotations

import os
import shlex
import socket
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TextIO

from ..agent.config import load_agent_config
from ..agent.context import MachineRuntime, _effective_runtime_id
from ..agent.identity import MachineRuntimeIdentityError, load_identity_record
from ..agent.inventory import load_inventory
from ..agent.setup import (
    SetupOperationalError,
    SetupUsageError,
    initialize_machine,
    initialize_project,
    register_projects,
)
from ..commands import context as context_commands
from ..layout import load_root_config, project_id, validate_root_contract
from .errors import CliOperationalError, CliUsageError

_PROJECT_MARKER = ".qexp"
_LEGACY_PROJECT_MARKERS = (".qexp-legacy", ".qexp_v1", ".qqexp", "qexp.db")


def _read_prompt(
    prompt: str,
    *,
    prompt_fn: Callable[[str], str] | None,
    stderr: TextIO | None,
) -> str:
    if prompt_fn is not None:
        return prompt_fn(prompt)
    stream = sys.stderr if stderr is None else stderr
    stream.write(prompt)
    stream.flush()
    raw = sys.stdin.readline()
    if raw == "":
        raise CliUsageError("Confirmation cancelled on EOF.")
    return raw


def _ask_yes_no(
    prompt: str,
    *,
    default_yes: bool = True,
    prompt_fn: Callable[[str], str] | None = None,
    stderr: TextIO | None = None,
) -> bool:
    raw = _read_prompt(prompt, prompt_fn=prompt_fn, stderr=stderr)
    answer = raw.strip().lower()
    if not answer:
        return default_yes
    if answer in {"y", "yes"}:
        return True
    if answer in {"n", "no"}:
        return False
    raise CliUsageError(f"invalid confirmation response {raw.strip()!r}; expected yes or no.")


def _ask_machine_name(
    *,
    prompt_fn: Callable[[str], str] | None = None,
    stderr: TextIO | None = None,
) -> str:
    suggestion = socket.gethostname().split(".", 1)[0] or "local"
    prompt = f"Machine name [{suggestion}]: "
    raw = _read_prompt(prompt, prompt_fn=prompt_fn, stderr=stderr)
    chosen = raw.strip() or suggestion
    return chosen


def _has_runtime_residue(runtime: MachineRuntime) -> bool:
    root = runtime.root
    if not root.exists():
        return False
    try:
        return any(root.iterdir())
    except OSError:
        return True


def _ensure_machine_initialized(
    runtime: MachineRuntime,
    *,
    interactive: bool,
    prompt_fn: Callable[[str], str] | None = None,
    stderr: TextIO | None = None,
) -> str:
    identity_path = runtime.paths["identity"]
    if identity_path.exists() or identity_path.is_symlink():
        try:
            record = load_identity_record(identity_path)
            if record is None:
                raise MachineRuntimeIdentityError("machine runtime identity is missing.")
            _effective_runtime_id(record["instance_id"], record.get("runtime_id"))
            cfg = load_agent_config(runtime, require_initialized=True)
            return cfg.name
        except (OSError, RuntimeError, TypeError, ValueError, KeyError, MachineRuntimeIdentityError) as exc:
            raise CliOperationalError(
                f"MachineRuntime identity at {runtime.root} is damaged or incomplete: {exc}",
                code="damaged_machine_runtime",
                next_action="qexp admin check --identity",
            ) from exc

    if _has_runtime_residue(runtime):
        raise CliOperationalError(
            f"MachineRuntime directory {runtime.root} contains residual or legacy data; refusing automatic initialization.",
            code="residual_machine_runtime",
            next_action="qexp admin check --identity",
        )

    if not interactive:
        raise CliUsageError("MachineRuntime is not initialized yet; run 'qexp init --machine NAME' first.")

    confirmed = _ask_yes_no(
        "This machine is not initialized for qexp yet. Initialize it now? [Y/n] ",
        default_yes=True,
        prompt_fn=prompt_fn,
        stderr=stderr,
    )
    if not confirmed:
        raise CliUsageError("Aborted. Run 'qexp init --machine NAME' when ready.")
    name = _ask_machine_name(prompt_fn=prompt_fn, stderr=stderr)
    try:
        initialize_machine(runtime, name, agent_mode="on_demand")
    except (SetupUsageError, ValueError) as exc:
        raise CliUsageError(str(exc)) from exc
    except SetupOperationalError as exc:
        raise CliOperationalError(str(exc), code="init_failed") from exc
    return load_agent_config(runtime, require_initialized=True).name


def _has_legacy_project_markers(project_dir: Path) -> bool:
    return any(
        (project_dir / marker).exists() or (project_dir / marker).is_symlink() for marker in _LEGACY_PROJECT_MARKERS
    )


def require_project_log_readiness(
    shared_root: Path, runtime_root: Path, *, allow_current_log_incident: bool = False
) -> None:
    from ..runtime.attempt_logs import log_admission_status

    readiness = log_admission_status(shared_root)
    if readiness.get("reason") == "current_attempt_log_unavailable":
        if allow_current_log_incident:
            return
        command = shlex.join(
            [
                "qexp",
                "admin",
                "check",
                "--project",
                str(shared_root.parent),
                "--machine-runtime-root",
                str(runtime_root),
            ]
        )
        raise CliUsageError(
            f"A current Attempt log is unavailable. Run {command} to identify the Attempt and restore its canonical log. "
            "Verify the inventory with the released 1.3.35 bridge before admitting new work."
        )
    if readiness["state"] != "ready":
        command = shlex.join(
            [
                "qexp",
                "admin",
                "upgrade",
                "status",
                "--project",
                str(shared_root.parent),
                "--machine-runtime-root",
                str(runtime_root),
            ]
        )
        raise CliUsageError(
            f"Project Attempt log readiness is unverified ({readiness['reason']}). Run {command}. "
            "For bridge-only historical logs, complete the migration with the released qqtools 1.3.35 bridge."
        )


def maybe_bootstrap_for_porcelain(
    *,
    explicit_project: str | None,
    runtime_root: Path | None,
    invocation_cwd: Path,
    interactive: bool,
    requires_project: bool = True,
    prompt_fn: Callable[[str], str] | None = None,
    stderr: TextIO | None = None,
) -> bool:
    """Guide fresh interactive setup without starting the agent or touching damaged state."""
    runtime = MachineRuntime(runtime_root)
    machine_name = _ensure_machine_initialized(
        runtime,
        interactive=interactive,
        prompt_fn=prompt_fn,
        stderr=stderr,
    )
    if not requires_project:
        return True

    # If user explicitly supplied --project, never auto-create; validate existing root or let normal selection fail.
    if explicit_project is not None:
        return True

    try:
        selection = context_commands.resolve_project(None, invocation_cwd=invocation_cwd)
    except context_commands.ProjectSelectionError as exc:
        msg = str(exc)
        if not msg.startswith("Project is required;"):
            raise CliUsageError(msg) from exc
        marker = invocation_cwd / _PROJECT_MARKER
        if marker.exists() or marker.is_symlink() or _has_legacy_project_markers(invocation_cwd):
            raise CliOperationalError(
                f"Existing qexp or legacy metadata in {invocation_cwd} cannot be opened automatically.",
                code="damaged_or_legacy_project",
                next_action=f"qexp admin check --project {invocation_cwd}",
            ) from exc
        if not interactive:
            raise CliUsageError(msg) from exc
        confirmed = _ask_yes_no(
            f"No qexp project found in {invocation_cwd}. Initialize and register it on {machine_name}? [Y/n] ",
            default_yes=True,
            prompt_fn=prompt_fn,
            stderr=stderr,
        )
        if not confirmed:
            raise CliUsageError(f"Aborted. Initialize with 'qexp project init {invocation_cwd}'.") from exc
        try:
            initialize_project(invocation_cwd)
            register_projects(runtime, [invocation_cwd])
        except SetupUsageError as setup_exc:
            raise CliUsageError(str(setup_exc)) from setup_exc
        except SetupOperationalError as setup_exc:
            raise CliOperationalError(str(setup_exc), code="bootstrap_failed") from setup_exc
        return True

    # Existing valid shared root found; check if local runtime already knows about it.
    shared_root = selection.shared_root
    try:
        cfg = load_root_config(shared_root, machine_name=machine_name, runtime_root=runtime.root)
        validate_root_contract(cfg)
    except (OSError, ValueError, RuntimeError) as exc:
        raise CliOperationalError(
            f"Project at {shared_root.parent} has damaged or legacy metadata: {exc}",
            code="damaged_project",
            next_action=shlex.join(
                (
                    "qexp",
                    "--machine-runtime-root",
                    str(runtime.root),
                    "admin",
                    "check",
                    "--project",
                    str(shared_root.parent),
                )
            ),
        ) from exc

    if runtime.paths["replacement_transaction"].exists() or runtime.paths["registration_transaction"].exists():
        # Preserve pending replacement/registration recovery without interfering.
        return True

    pid = project_id(shared_root)
    _, bindings = runtime.load_registry_snapshot()
    _, inventory = load_inventory(runtime)
    matched_binding = next(
        (item for item in bindings if item.project_id == pid or item.shared_root == shared_root), None
    )
    matched_inventory = next(
        (item for item in inventory if item.project_id == pid or item.shared_root == shared_root),
        None,
    )
    if matched_binding is not None or matched_inventory is not None:
        # Already enrolled (enabled, disabled, or mismatch) — preserve normal runtime validation/errors.
        return True

    if not interactive:
        return True
    if not os.access(shared_root.parent, os.W_OK):
        raise CliOperationalError(
            f"Project directory {shared_root.parent} is not writable.",
            code="project_not_writable",
        )
    require_project_log_readiness(shared_root, runtime.root)
    confirmed = _ask_yes_no(
        f"Project at {shared_root.parent} is not registered on {machine_name}. Register it now? [Y/n] ",
        default_yes=True,
        prompt_fn=prompt_fn,
        stderr=stderr,
    )
    if confirmed:
        try:
            register_projects(runtime, [shared_root.parent])
        except SetupUsageError as setup_exc:
            raise CliUsageError(str(setup_exc)) from setup_exc
        except SetupOperationalError as setup_exc:
            raise CliOperationalError(str(setup_exc), code="bootstrap_failed") from setup_exc
    return True


__all__ = ["maybe_bootstrap_for_porcelain"]
