"""Context-aware ``Next:`` hint builder and shell-safe command formatter."""

from __future__ import annotations

import os
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

from .components import StyleContext
from .registry import OutputKind

_VALUE_FLAGS: Final[frozenset[str]] = frozenset(
    {
        "--project",
        "--tail",
        "--machine-runtime-root",
        "--attempt",
        "--view",
        "--format",
        "--worker",
        "--group",
        "--phase",
        "--page-size",
        "--supersede-attempt",
        "--machine",
        "--limit",
        "--cursor",
    }
)
_FLAG_ALIASES: Final[Mapping[str, str]] = {
    "-p": "--project",
    "-n": "--tail",
    "-f": "--follow",
    "-w": "--watch",
    "-q": "--quiet",
}


@dataclass(frozen=True, slots=True)
class HintSpec:
    """One labeled copyable command hint."""

    command: str
    label: str = "Next"


def render_next_hints(
    hints: Sequence[HintSpec | str],
    *,
    style: StyleContext,
    max_hints: int = 2,
) -> list[str]:
    """Render up to ``min(max_hints, 2)`` copyable ``Next:`` lines using dim styling."""
    effective_max = min(max_hints, 2)
    if effective_max <= 0:
        return []
    lines: list[str] = []
    for item in hints:
        spec = item if isinstance(item, HintSpec) else HintSpec(command=item)
        if not spec.command:
            continue
        lines.append(style.dim(f"{spec.label}: {spec.command}"))
        if len(lines) >= effective_max:
            break
    return lines


def _quote_arg(value: str) -> str:
    if not value or value.isprintable():
        return shlex.quote(value)
    encoded = "".join(f"\\0{byte:03o}" for byte in os.fsencode(value))
    fmt = "%b/." if value.endswith("\n") else "%b"
    return f'"$(printf {fmt} {shlex.quote(encoded)})"'


def format_command_hint(
    subcommand: str,
    *args: str,
    project_path: str | None = None,
    omit_project: bool = False,
    require_explicit_project: bool = False,
) -> str:
    """Format a copyable, shell-quoted ``qexp`` command preserving full Task IDs.

    Omits ``--project <path>`` only when ``omit_project=True`` and
    ``not require_explicit_project``.
    """
    sub_tokens = [tok for tok in shlex.split(subcommand) if tok]
    if sub_tokens and sub_tokens[0] == "qexp":
        sub_tokens = sub_tokens[1:]
    argv: list[str] = ["qexp", *sub_tokens, *args]
    if project_path and (require_explicit_project or not omit_project):
        insert_at = argv.index("--") if "--" in argv else len(argv)
        argv[insert_at:insert_at] = ["--project", project_path]
    return " ".join(_quote_arg(token) for token in argv)


def _normalize_project_locator(path: str) -> str:
    return path.rstrip("/").removesuffix("/.qexp").rstrip("/") or "/"


def _command_identity(
    command: str,
    *,
    implicit_project: str | None = None,
) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...]]:
    try:
        tokens = shlex.split(command)
    except ValueError:
        tokens = command.split()
    if tokens and tokens[0] == "qexp":
        tokens = tokens[1:]
    norm_implicit = _normalize_project_locator(implicit_project) if implicit_project else None
    operands: list[str] = []
    options: list[tuple[str, str]] = []
    it = iter(tokens)
    for token in it:
        if token == "--":
            operands.extend(it)
            break
        if not token.startswith("-") or token == "-":
            operands.append(token)
            continue
        flag, sep, value = token.partition("=")
        canonical = _FLAG_ALIASES.get(flag, flag)
        if not sep and canonical in _VALUE_FLAGS:
            value = next(it, "")
        if canonical == "--project" and value:
            value = _normalize_project_locator(value)
            if norm_implicit is not None and value == norm_implicit:
                continue
        options.append((canonical, value))
    return tuple(operands), tuple(sorted(options))


def _task_args(task_id: str, *flags: str) -> tuple[str, ...]:
    if task_id.startswith("-"):
        return (*flags, "--", task_id)
    return (task_id, *flags)


def _hint(
    subcommand: str,
    *args: str,
    project_path: str | None = None,
    omit_project: bool = False,
    require_explicit_project: bool = False,
) -> str:
    return format_command_hint(
        subcommand,
        *args,
        project_path=project_path,
        omit_project=omit_project,
        require_explicit_project=require_explicit_project,
    )


def _unsupervised_cancel_hint(
    state: Mapping[str, Any],
    *,
    project_path: str | None,
    omit_project: bool,
) -> str | None:
    if state.get("supersede_eligible") is False:
        return None
    task_id = state.get("task_id")
    attempt_id = state.get("unsupervised_attempt_id")
    unsupervised = bool(state.get("unsupervised_claim") or state.get("unsupervised_active_claim"))
    if not unsupervised or not isinstance(task_id, str) or not task_id.strip():
        return None
    if not isinstance(attempt_id, str) or not attempt_id.strip():
        return None
    aid_flags: tuple[str, ...] = (
        (f"--supersede-attempt={attempt_id}",) if attempt_id.startswith("-") else ("--supersede-attempt", attempt_id)
    )
    return _hint(
        "cancel",
        *_task_args(task_id, *aid_flags),
        project_path=project_path,
        omit_project=omit_project,
    )


def _candidates_for_state(
    view_kind: OutputKind,
    state: Mapping[str, Any],
    *,
    project_path: str | None,
    omit_project: bool,
) -> list[str]:
    candidates: list[str] = []
    task_id = state.get("task_id") if isinstance(state.get("task_id"), str) and state.get("task_id") else None
    phase = str(state.get("phase") or state.get("state") or "").strip().lower()
    agent_running = state.get("agent_running")
    agent_state = str(state.get("agent_state") or "").strip().lower()
    stop_hint = agent_running is False or agent_state in {"stopped", "inactive"}
    has_unsupervised = _unsupervised_cancel_hint(state, project_path=project_path, omit_project=omit_project)
    raw_group = state.get("group") or state.get("group_name")
    group_name = raw_group if isinstance(raw_group, str) and raw_group else None
    worker = state.get("worker") if isinstance(state.get("worker"), str) and state.get("worker") else None

    if view_kind is OutputKind.SUMMARY:
        if stop_hint:
            candidates.append(_hint("agent start"))
        if task_id and phase in {"failed", "error"} and not state.get("suppress_failure_hints"):
            candidates.append(_hint("why", *_task_args(task_id), project_path=project_path, omit_project=omit_project))
            candidates.append(
                _hint("retry", *_task_args(task_id), project_path=project_path, omit_project=omit_project)
            )
        elif task_id and phase in {"queued", "blocked"}:
            candidates.append(_hint("why", *_task_args(task_id), project_path=project_path, omit_project=omit_project))
        elif task_id and phase in {"running", "starting"}:
            candidates.append(
                _hint("logs", *_task_args(task_id, "-f"), project_path=project_path, omit_project=omit_project)
            )
        if state.get("has_history") or state.get("active_count") == 0:
            candidates.append(_hint("history", project_path=project_path, omit_project=omit_project))
        candidates.append(_hint("queue", project_path=project_path, omit_project=omit_project))

    elif view_kind is OutputKind.HISTORY:
        if state.get("next_cursor") and isinstance(state.get("next_cursor"), str):
            history_args: list[str] = ["--cursor", state["next_cursor"]]
            phase_filter = state.get("phase")
            if isinstance(phase_filter, str) and phase_filter:
                history_args.extend(("--phase", phase_filter))
            if group_name:
                history_args.extend(("--group", group_name))
            page_size = state.get("page_size")
            if isinstance(page_size, int) and not isinstance(page_size, bool) and page_size > 0:
                history_args.extend(("--page-size", str(page_size)))
            candidates.append(_hint("history", *history_args, project_path=project_path, omit_project=omit_project))
        candidates.append(_hint("ps", project_path=project_path, omit_project=omit_project))

    elif view_kind is OutputKind.QUEUE:
        if stop_hint:
            candidates.append(_hint("agent start"))
        if task_id:
            candidates.append(_hint("why", *_task_args(task_id), project_path=project_path, omit_project=omit_project))
        candidates.append(_hint("ps", project_path=project_path, omit_project=omit_project))

    elif view_kind in {OutputKind.TASK_SHOW, OutputKind.TASK_WATCH}:
        if has_unsupervised:
            candidates.append(has_unsupervised)
        if task_id:
            if phase in {"running", "starting"}:
                candidates.append(
                    _hint("logs", *_task_args(task_id, "-f"), project_path=project_path, omit_project=omit_project)
                )
            elif phase in {"failed", "error"}:
                candidates.append(
                    _hint("why", *_task_args(task_id), project_path=project_path, omit_project=omit_project)
                )
                candidates.append(
                    _hint("retry", *_task_args(task_id), project_path=project_path, omit_project=omit_project)
                )
            elif phase == "cancelled":
                candidates.append(
                    _hint("clone", *_task_args(task_id), project_path=project_path, omit_project=omit_project)
                )
            elif phase in {"queued", "blocked"}:
                candidates.append(
                    _hint("why", *_task_args(task_id), project_path=project_path, omit_project=omit_project)
                )
            candidates.append(
                _hint("show", *_task_args(task_id, "--details"), project_path=project_path, omit_project=omit_project)
            )
        candidates.append(_hint("ps", project_path=project_path, omit_project=omit_project))

    elif view_kind is OutputKind.TASK_WHY:
        if has_unsupervised:
            candidates.append(has_unsupervised)
        if task_id:
            if phase in {"failed", "error"}:
                if state.get("has_log", True):
                    candidates.append(
                        _hint(
                            "logs",
                            *_task_args(task_id, "--tail", "100"),
                            project_path=project_path,
                            omit_project=omit_project,
                        )
                    )
                else:
                    candidates.append(
                        _hint(
                            "show",
                            *_task_args(task_id, "--details"),
                            project_path=project_path,
                            omit_project=omit_project,
                        )
                    )
                candidates.append(
                    _hint("retry", *_task_args(task_id), project_path=project_path, omit_project=omit_project)
                )
            elif phase in {"queued", "blocked"}:
                raw_dep = state.get("blocking_dependency")
                blocking_dep = raw_dep if isinstance(raw_dep, str) and raw_dep else None
                if blocking_dep:
                    candidates.append(
                        _hint("why", *_task_args(blocking_dep), project_path=project_path, omit_project=omit_project)
                    )
                if stop_hint or (state.get("capacity_blocked") and not blocking_dep):
                    candidates.append(_hint("project status", project_path=project_path, omit_project=omit_project))
                candidates.append(
                    _hint(
                        "show", *_task_args(task_id, "--details"), project_path=project_path, omit_project=omit_project
                    )
                )
            elif phase == "cancelled":
                candidates.append(
                    _hint("clone", *_task_args(task_id), project_path=project_path, omit_project=omit_project)
                )
        candidates.append(_hint("ps", project_path=project_path, omit_project=omit_project))

    elif view_kind is OutputKind.SUBMISSION:
        if stop_hint:
            candidates.append(_hint("agent start"))
        if task_id:
            candidates.append(_hint("show", *_task_args(task_id), project_path=project_path, omit_project=omit_project))
            candidates.append(_hint("ps", project_path=project_path, omit_project=omit_project))
            candidates.append(
                _hint("logs", *_task_args(task_id, "-f"), project_path=project_path, omit_project=omit_project)
            )
        else:
            candidates.append(_hint("ps", project_path=project_path, omit_project=omit_project))

    elif view_kind is OutputKind.BATCH_MUTATION:
        if has_unsupervised:
            candidates.append(has_unsupervised)
        action = str(state.get("action") or "").strip().lower()
        applied_count = int(state.get("applied_count", 0) or 0)
        conflict_count = int(state.get("conflict_count", 0) or 0)
        skipped_count = int(state.get("skipped_count", 0) or 0)
        failed_count = int(state.get("failed_count", 0) or 0)
        if action == "retry" and task_id and applied_count > 0:
            candidates.append(
                _hint("logs", *_task_args(task_id, "-f"), project_path=project_path, omit_project=omit_project)
            )
        elif action == "retry" and task_id and (conflict_count or skipped_count or failed_count):
            candidates.append(_hint("show", *_task_args(task_id), project_path=project_path, omit_project=omit_project))
            if conflict_count:
                candidates.append(
                    _hint("clone", *_task_args(task_id), project_path=project_path, omit_project=omit_project)
                )
        elif skipped_count and task_id:
            candidates.append(_hint("show", *_task_args(task_id), project_path=project_path, omit_project=omit_project))
        candidates.append(_hint("ps", project_path=project_path, omit_project=omit_project))

    elif view_kind in {OutputKind.TASK_WAIT, OutputKind.MULTI_WAIT}:
        if task_id and phase in {"failed", "error"}:
            candidates.append(_hint("why", *_task_args(task_id), project_path=project_path, omit_project=omit_project))
        if task_id:
            candidates.append(_hint("show", *_task_args(task_id), project_path=project_path, omit_project=omit_project))
        candidates.append(_hint("ps", project_path=project_path, omit_project=omit_project))

    elif view_kind is OutputKind.TASK_QUEUE_CONTROL:
        if state.get("action") == "gather" and worker:
            candidates.append(_hint("queue", "--worker", worker, project_path=project_path, omit_project=omit_project))
        if task_id:
            candidates.append(_hint("show", *_task_args(task_id), project_path=project_path, omit_project=omit_project))
        candidates.append(_hint("queue", project_path=project_path, omit_project=omit_project))

    elif view_kind in {OutputKind.STATUS, OutputKind.PROJECT_DOCTOR}:
        if has_unsupervised:
            candidates.append(has_unsupervised)
        if stop_hint:
            candidates.append(_hint("agent start"))
        elif state.get("snapshot_overdue") or state.get("requires_action"):
            candidates.append(_hint("agent status", "--details"))
        if project_path and state.get("disabled"):
            candidates.append(_hint("project drain", project_path, require_explicit_project=False))
        candidates.append(_hint("ps", project_path=project_path, omit_project=omit_project))

    elif view_kind in {OutputKind.MACHINE_STATUS, OutputKind.MACHINE_DOCTOR}:
        if stop_hint:
            candidates.append(_hint("agent start"))
        if state.get("needs_init"):
            candidates.append(_hint("agent init", "--machine", state.get("machine_name") or "HOST"))
        if state.get("requires_action") or state.get("issues_count"):
            candidates.append(_hint("doctor"))
            candidates.append(_hint("agent status", "--details"))
        else:
            candidates.append(_hint("ps", project_path=project_path, omit_project=omit_project))

    elif view_kind is OutputKind.AGENT_STATUS:
        if stop_hint:
            candidates.append(_hint("agent start"))
        elif state.get("version_mismatch"):
            candidates.append(_hint("agent restart"))
        elif state.get("requires_action"):
            candidates.append(_hint("agent status", "--details"))
        candidates.append(_hint("project list"))

    elif view_kind is OutputKind.MACHINE_INIT:
        target = project_path or "."
        candidates.append(_hint("project init", target))
        candidates.append(_hint("project register", target))

    elif view_kind in {OutputKind.PROJECT_REGISTER, OutputKind.PROJECT_UP}:
        candidates.append(_hint("ps", project_path=project_path, omit_project=omit_project))
        if project_path:
            candidates.append(_hint("use", project_path))

    elif view_kind is OutputKind.PROJECT_DOWN:
        candidates.append(_hint("ps", project_path=project_path, omit_project=omit_project))
        if state.get("draining"):
            candidates.append(_hint("down", "--wait", project_path=project_path, omit_project=omit_project))

    elif view_kind is OutputKind.PROJECT_OPERATION:
        action = str(state.get("action") or "").strip().lower()
        target = project_path or str(state.get("project_target") or ".")
        if action == "init":
            candidates.append(_hint("project register", target))
        elif action == "rebind":
            phase = str(state.get("phase") or "").strip().lower()
            rebind_step = str(state.get("rebind_step") or "").strip().lower()
            op_id = str(state.get("operation_id") or "").strip()
            succ_gen = str(state.get("successor_generation") or "").strip()
            expected_digest = str(state.get("expected_digest") or "").strip()
            rt_root = str(state.get("runtime_root") or "").strip()
            rt_prefix = ("--runtime-root", rt_root) if rt_root else ()
            if phase == "busy" and op_id:
                if rebind_step == "prepare":
                    extra = ("--expected", expected_digest) if expected_digest else ()
                    candidates.append(
                        _hint(
                            *rt_prefix, "admin", "rebind", target, "--operation-id", op_id, "--authorize-rebind", *extra
                        )
                    )
                elif rebind_step == "confirm" and succ_gen:
                    candidates.append(
                        _hint(
                            *rt_prefix,
                            "admin",
                            "rebind",
                            target,
                            "--operation-id",
                            op_id,
                            "--confirm-generation",
                            succ_gen,
                        )
                    )
                else:
                    candidates.append(_hint(*rt_prefix, "admin", "rebind", target, "--operation-id", op_id))
            elif phase in {"prepared", "awaiting_precheck"} and op_id:
                candidates.append(_hint(*rt_prefix, "admin", "rebind", target, "--operation-id", op_id))
            elif phase == "awaiting_confirmation" and op_id and succ_gen:
                candidates.append(
                    _hint(
                        *rt_prefix,
                        "admin",
                        "rebind",
                        target,
                        "--operation-id",
                        op_id,
                        "--confirm-generation",
                        succ_gen,
                    )
                )
            elif phase == "awaiting_confirmation" and op_id:
                candidates.append(_hint(*rt_prefix, "admin", "rebind", target, "--operation-id", op_id))
            elif phase == "confirmed":
                candidates.append(_hint("ps", project_path=project_path, omit_project=omit_project))
            else:
                candidates.append(_hint("project list"))
        elif action in {"disable", "enable"}:
            durability = str(state.get("durability_status") or "").strip().lower()
            if durability and durability != "committed":
                if durability == "outcome_unknown":
                    candidates.append(_hint("project list"))
                    candidates.append(_hint("project", action, target))
                else:
                    candidates.append(_hint("project", action, target))
                    candidates.append(_hint("project list"))
            elif action == "disable":
                candidates.append(_hint("project enable", target))
                candidates.append(_hint("project list"))
            else:
                candidates.append(_hint("ps", project_path=project_path, omit_project=omit_project))
        else:
            candidates.append(_hint("project list"))

    elif view_kind is OutputKind.PROJECT_LIST:
        if state.get("empty"):
            candidates.append(_hint("project register", "."))
        else:
            candidates.append(_hint("ps", project_path=project_path, omit_project=omit_project))

    elif view_kind is OutputKind.GROUP_LIST:
        if group_name:
            candidates.append(_hint("group show", group_name, project_path=project_path, omit_project=omit_project))
        candidates.append(_hint("ps", project_path=project_path, omit_project=omit_project))

    elif view_kind is OutputKind.GROUP_SHOW and group_name:
        candidates.append(_hint("group worker list", group_name, project_path=project_path, omit_project=omit_project))
        candidates.append(_hint("ps", project_path=project_path, omit_project=omit_project))

    elif view_kind is OutputKind.CONTEXT:
        candidates.append(_hint("ps", project_path=project_path, omit_project=omit_project))

    elif view_kind is OutputKind.DOCTOR_VERIFY:
        if state.get("issues_count"):
            candidates.append(
                _hint("admin repair", project_path=project_path, require_explicit_project=bool(project_path))
            )
        candidates.append(_hint("doctor"))

    elif view_kind is OutputKind.MOUNT_QUALIFICATION:
        candidates.append(_hint("admin check", project_path=project_path, require_explicit_project=bool(project_path)))

    return candidates


def build_next_hints(
    view_kind: OutputKind,
    state: Mapping[str, Any],
    *,
    current_command: str = "",
    project_path: str | None = None,
    omit_project: bool = False,
) -> tuple[str, ...]:
    """Select at most two non-equivalent copyable ``qexp`` follow-up commands."""
    candidates = _candidates_for_state(
        view_kind,
        state,
        project_path=project_path,
        omit_project=omit_project,
    )
    implicit_project = project_path if omit_project else None
    seen: set[tuple[tuple[str, ...], tuple[tuple[str, str], ...]]] = set()
    if current_command.strip():
        seen.add(_command_identity(current_command, implicit_project=implicit_project))
    selected: list[str] = []
    for candidate in candidates:
        identity = _command_identity(candidate, implicit_project=implicit_project)
        if identity in seen:
            continue
        seen.add(identity)
        selected.append(candidate)
        if len(selected) == 2:
            break
    return tuple(selected)


__all__ = (
    "HintSpec",
    "build_next_hints",
    "format_command_hint",
    "render_next_hints",
)
