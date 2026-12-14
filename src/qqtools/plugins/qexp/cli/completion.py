"""Zero-dependency shell tab-completion generator and runtime candidate provider."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import stat
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..infrastructure.cache_path import iter_cache_db_candidates

_HANDLE_DESCRIPTIONS: tuple[tuple[str, str], ...] = (
    ("@last", "Most recently submitted Task"),
    ("@running", "Currently running Tasks"),
    ("@queued", "Currently queued Tasks"),
    ("@blocked", "Currently blocked Tasks"),
    ("@failed", "Failed Tasks"),
    ("@all", "All matching Tasks"),
)

_TASK_HANDLE_SETS: dict[str, tuple[str, ...]] = {
    "porcelain_clone": ("@last",),
    "porcelain_logs": ("@last",),
    "porcelain_show": ("@last",),
    "porcelain_why": ("@last",),
    "porcelain_cancel": ("@last", "@running", "@queued", "@blocked", "@all"),
    "porcelain_wait": ("@last", "@running", "@queued", "@blocked", "@all"),
    "porcelain_retry": ("@last", "@failed", "@all"),
    "task_move": ("@last", "@queued"),
    "task_pause": ("@last", "@queued"),
    "task_resume": ("@last", "@queued"),
    "task_placement_set": ("@last", "@queued"),
    "task_gather": ("@last",),
    "task_ungather": ("@last",),
}

_TASK_TARGET_HANDLERS = frozenset(
    {
        "porcelain_clone",
        "porcelain_logs",
        "porcelain_show",
        "porcelain_why",
        "porcelain_cancel",
        "porcelain_retry",
        "porcelain_wait",
        "task_move",
        "task_pause",
        "task_resume",
        "task_placement_set",
        "task_gather",
        "task_ungather",
        "task_dependencies_show",
        "task_dependencies_replace",
        "task_dependencies_add",
        "task_dependencies_remove",
        "task_attempts",
        "task_log_read",
        "task_recover_prelaunch",
    }
)

_PROJECT_TARGET_HANDLERS = frozenset(
    {
        "use",
        "porcelain_up",
        "porcelain_down",
        "porcelain_status",
        "porcelain_doctor",
        "project_register",
        "project_enable",
        "project_disable",
        "project_drain",
        "project_remove",
        "project_recover",
        "project_machine_retire",
        "status",
    }
)


def render_completion_script(shell: str) -> str:
    """Render a zero-dependency completion script for bash, zsh, or fish."""
    if shell == "bash":
        return (
            "_qexp_completions() {\n"
            "    local line\n"
            "    COMPREPLY=()\n"
            "    while IFS= read -r line; do\n"
            '        [[ -n "${line}" ]] && COMPREPLY+=("${line}")\n'
            '    done < <(command qexp __complete --shell bash --cword "${COMP_CWORD}" -- "${COMP_WORDS[@]}" 2>/dev/null)\n'
            "}\n"
            "complete -o default -F _qexp_completions qexp\n"
        )
    if shell == "zsh":
        return (
            "#compdef qexp\n"
            "_qexp() {\n"
            "    local -a raw_lines completions\n"
            "    local line value desc\n"
            '    raw_lines=("${(@f)$(command qexp __complete --shell zsh --cword "$((CURRENT - 1))" -- "${words[@]}" 2>/dev/null)}")\n'
            '    for line in "${raw_lines[@]}"; do\n'
            '        [[ -z "${line}" ]] && continue\n'
            "        if [[ \"${line}\" == *$'\\t'* ]]; then\n"
            "            value=\"${line%%$'\\t'*}\"\n"
            "            desc=\"${line#*$'\\t'}\"\n"
            '            completions+=("${value//:/\\\\:}:${desc}")\n'
            "        else\n"
            '            completions+=("${line//:/\\\\:}")\n'
            "        fi\n"
            "    done\n"
            "    if (( ${#completions[@]} )); then\n"
            "        _describe -t qexp-candidates 'qexp' completions\n"
            "    fi\n"
            "}\n"
            "compdef _qexp qexp\n"
        )
    if shell == "fish":
        return (
            "complete -c qexp -f -a "
            "'(command qexp __complete --shell fish --cword (count (commandline -opc)) "
            "-- (commandline -opc) (commandline -ct) 2>/dev/null)'\n"
        )
    raise ValueError(f"Unsupported completion shell: {shell!r}")


def _resolve_machine_runtime_root(explicit_runtime: str | None) -> Path:
    if explicit_runtime:
        return Path(explicit_runtime).expanduser().resolve()
    env_root = os.environ.get("QEXP_MACHINE_RUNTIME_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return (Path.home() / ".qqtools" / "qexp-machine").resolve()


def _read_inventory_projects(runtime_root: Path) -> list[tuple[str, Path, str]]:
    """Return bounded (project_id, project_root, label) triples without loading runtime."""
    inventory_path = runtime_root / "inventory.json"
    if not inventory_path.is_file():
        return []
    try:
        data = json.loads(inventory_path.read_text(encoding="utf-8"))
        entries = (data.get("inventory") or {}).get("entries")
        if not isinstance(entries, list):
            return []
        items: list[tuple[str, Path, str]] = []
        for entry in entries[:40]:
            if not isinstance(entry, dict):
                continue
            pid = entry.get("project_id")
            raw_root = entry.get("shared_root")
            if isinstance(pid, str) and pid and isinstance(raw_root, str) and raw_root:
                shared = Path(raw_root).expanduser().resolve()
                proj_dir = shared.parent if shared.name == ".qexp" else shared
                name = proj_dir.name or str(proj_dir)
                items.append((pid, shared, name))
        return items
    except (OSError, ValueError, TypeError, AttributeError):
        return []


def _resolve_shared_root(explicit_project: str | None, runtime_root: Path) -> Path | None:
    if explicit_project:
        candidate = Path(explicit_project).expanduser()
        for probe in (candidate / ".qexp", candidate):
            if (probe / "project" / "identity.json").is_file():
                return probe.resolve()
        for pid, shared, name in _read_inventory_projects(runtime_root):
            if explicit_project in {pid, name, str(shared), str(shared.parent)}:
                return shared
        return None
    env_shared = os.environ.get("QEXP_SHARED_ROOT")
    if env_shared:
        probe = Path(env_shared).expanduser()
        if (probe / "project" / "identity.json").is_file():
            return probe.resolve()
    cwd = Path.cwd().resolve()
    for directory in (cwd, *list(cwd.parents)[:3]):
        probe = directory / ".qexp"
        if (probe / "project" / "identity.json").is_file():
            return probe
    from ..saved_context import load_context

    context = load_context()
    if context and isinstance(context.get("shared_root"), str):
        probe = Path(context["shared_root"]).expanduser()
        if (probe / "project" / "identity.json").is_file():
            return probe.resolve()
    return None


def _project_candidates(runtime_root: Path) -> list[tuple[str, str]]:
    items = _read_inventory_projects(runtime_root)
    name_counts: dict[str, int] = {}
    for _, _, name in items:
        name_counts[name] = name_counts.get(name, 0) + 1
    candidates: list[tuple[str, str]] = []
    seen: set[str] = set()
    for pid, shared, name in items:
        proj_dir = str(shared.parent if shared.name == ".qexp" else shared)
        if name_counts.get(name, 0) == 1 and name not in seen:
            seen.add(name)
            candidates.append((name, proj_dir))
        if proj_dir not in seen:
            seen.add(proj_dir)
            candidates.append((proj_dir, pid))
    return candidates


def _read_group_candidates(shared_root: Path | None, *, deadline: float) -> list[tuple[str, str]]:
    if shared_root is None or time.monotonic() >= deadline:
        return []
    groups_dir = shared_root / "groups-v2"
    if not groups_dir.is_dir():
        return []
    results: list[tuple[str, str]] = []
    try:
        with os.scandir(groups_dir) as it:
            for entry in it:
                if time.monotonic() >= deadline or len(results) >= 40:
                    break
                if entry.name.endswith(".json") and entry.is_file(follow_symlinks=False):
                    results.append((entry.name[:-5], "Group"))
    except OSError:
        return []
    results.sort(key=lambda pair: pair[0])
    return results


def _read_machine_candidates(shared_root: Path | None, *, deadline: float) -> list[tuple[str, str]]:
    if shared_root is None or time.monotonic() >= deadline:
        return []
    machines_dir = shared_root / "machines"
    if not machines_dir.is_dir():
        return []
    results: list[tuple[str, str]] = []
    try:
        with os.scandir(machines_dir) as it:
            for entry in it:
                if time.monotonic() >= deadline or len(results) >= 40:
                    break
                if entry.is_dir(follow_symlinks=False) and not entry.name.startswith("."):
                    results.append((entry.name, "Machine"))
    except OSError:
        return []
    results.sort(key=lambda pair: pair[0])
    return results


def _read_recent_tasks(
    shared_root: Path | None,
    *,
    deadline: float,
    machine_runtime_root: Path | None = None,
) -> list[tuple[str, str]]:
    if shared_root is None or time.monotonic() >= deadline:
        return []
    # Fast path: query the local read-only SQLite observation cache when available.
    try:
        identity = json.loads((shared_root / "project" / "identity.json").read_text(encoding="utf-8"))
        pid = (identity.get("project") or {}).get("project_id")
        if isinstance(pid, str) and pid:
            project_runtime_root = machine_runtime_root / "projects" / pid if machine_runtime_root is not None else None
            for db_path in iter_cache_db_candidates(
                project_id_value=pid,
                runtime_root=project_runtime_root,
                read_only=True,
            ):
                if time.monotonic() >= deadline:
                    break
                try:
                    st = db_path.lstat()
                    if not stat.S_ISREG(st.st_mode):
                        continue
                    conn = sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True, timeout=0.02)
                    try:
                        rows = conn.execute(
                            "SELECT task_id, COALESCE(name, ''), COALESCE(phase, '') "
                            "FROM task_obs WHERE deleted = 0 "
                            "ORDER BY CASE WHEN phase IN ('running','starting','claimed','queued','blocked') "
                            "THEN 0 ELSE 1 END, phase_changed_at DESC, created_at DESC LIMIT 20"
                        ).fetchall()
                    finally:
                        conn.close()
                    if rows:
                        return [
                            (task_id, f"{name} · {phase}" if name and phase else name or phase)
                            for task_id, name, phase in rows
                            if isinstance(task_id, str)
                        ]
                except (OSError, ValueError, TypeError, sqlite3.Error):
                    continue
    except (OSError, ValueError, TypeError, sqlite3.Error):
        pass

    # Bounded fallback when cache has not been populated yet.
    tasks_dir = shared_root / "tasks"
    if not tasks_dir.is_dir() or time.monotonic() >= deadline:
        return []
    sampled: list[tuple[str, str, str, str]] = []
    try:
        with os.scandir(tasks_dir) as it:
            for entry in it:
                if time.monotonic() >= deadline or len(sampled) >= 25:
                    break
                if not entry.name.endswith(".json") or not entry.is_file(follow_symlinks=False):
                    continue
                try:
                    payload = json.loads(Path(entry.path).read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                task_obj = payload.get("task") if isinstance(payload.get("task"), dict) else payload
                meta_obj = payload.get("meta") if isinstance(payload.get("meta"), dict) else payload
                task_id = task_obj.get("task_id")
                state = task_obj.get("state")
                if not isinstance(task_id, str):
                    continue
                phase = str(state.get("projection") or "") if isinstance(state, dict) else ""
                name = str(task_obj.get("name") or "")
                stamp = str(meta_obj.get("created_at") or "")
                sampled.append((stamp, task_id, name, phase))
    except OSError:
        return []
    sampled.sort(key=lambda row: row[0], reverse=True)
    return [
        (task_id, f"{name} · {phase}" if name and phase else name or phase) for _, task_id, name, phase in sampled[:20]
    ]


def _task_selector_candidates(
    handler: str,
    shared_root: Path | None,
    *,
    include_handles: bool,
    deadline: float,
    machine_runtime_root: Path | None = None,
) -> list[tuple[str, str]]:
    candidates: list[tuple[str, str]] = []
    if include_handles:
        allowed_handles = _TASK_HANDLE_SETS.get(handler, ("@last",))
        handle_desc = dict(_HANDLE_DESCRIPTIONS)
        candidates.extend((handle, handle_desc.get(handle, "Task selector")) for handle in allowed_handles)
    candidates.extend(
        _read_recent_tasks(
            shared_root,
            deadline=deadline,
            machine_runtime_root=machine_runtime_root,
        )
    )
    return candidates


def _option_actions(parser: argparse.ArgumentParser) -> dict[str, argparse.Action]:
    return dict(parser._option_string_actions)


def _subparser_action(parser: argparse.ArgumentParser) -> argparse._SubParsersAction | None:
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return action
    return None


def _positional_actions(parser: argparse.ArgumentParser) -> list[argparse.Action]:
    return [
        action
        for action in parser._actions
        if not action.option_strings and not isinstance(action, argparse._SubParsersAction)
    ]


def _parse_context(
    before: Sequence[str],
    *,
    build_parser_fn: Any,
) -> tuple[argparse.ArgumentParser, argparse.Action | None, str | None, str | None, str | None, int]:
    """Walk tokens before cursor to locate active subparser, pending option, project/runtime overrides, and pos idx."""
    explicit_project: str | None = None
    explicit_runtime: str | None = None
    first_cmd: str | None = None
    for tok in before:
        if not tok.startswith("-"):
            first_cmd = tok
            break
    root_parser = build_parser_fn(first_cmd) if first_cmd else build_parser_fn()
    # If first_cmd wasn't a valid command, fall back to full parser so root options/commands still resolve.
    sub = _subparser_action(root_parser)
    if first_cmd and (sub is None or first_cmd not in sub.choices):
        root_parser = build_parser_fn()

    current = root_parser
    pending_option: argparse.Action | None = None
    pending_opt_name: str | None = None
    positional_count = 0
    index = 0
    while index < len(before):
        tok = before[index]
        if pending_option is not None:
            if pending_opt_name in {"-p", "--project"}:
                explicit_project = tok
            elif pending_opt_name == "--machine-runtime-root":
                explicit_runtime = tok
            pending_option = None
            pending_opt_name = None
            index += 1
            continue
        if tok == "--":
            break
        if tok.startswith("-"):
            opt_name, has_eq, opt_val = tok.partition("=")
            actions = _option_actions(current)
            action = actions.get(opt_name)
            if action is None and current is not root_parser:
                action = _option_actions(root_parser).get(opt_name)
            if action is not None and action.nargs != 0:
                if has_eq:
                    if opt_name in {"-p", "--project"}:
                        explicit_project = opt_val
                    elif opt_name == "--machine-runtime-root":
                        explicit_runtime = opt_val
                else:
                    pending_option = action
                    pending_opt_name = opt_name
            index += 1
            continue
        sub = _subparser_action(current)
        if sub is not None and tok in sub.choices:
            current = sub.choices[tok]
            positional_count = 0
            index += 1
            continue
        positional_count += 1
        index += 1

    return current, pending_option, pending_opt_name, explicit_project, explicit_runtime, positional_count


def _format_candidates(candidates: Sequence[tuple[str, str]], *, prefix: str, shell: str) -> list[str]:
    seen: set[str] = set()
    lines: list[str] = []
    for value, desc in candidates:
        if not value.startswith(prefix) or value in seen:
            continue
        seen.add(value)
        if shell in {"zsh", "fish"} and desc:
            lines.append(f"{value}\t{desc}")
        else:
            lines.append(value)
    return lines


def complete_command_line(
    raw_words: Sequence[str],
    *,
    cword: int = -1,
    shell: str = "bash",
    deadline_seconds: float = 0.06,
) -> list[str]:
    """Return formatted completion candidate lines without raising."""
    from .parser import build_parser

    deadline = time.monotonic() + max(0.01, deadline_seconds)
    words = list(raw_words)
    if words and words[0] == "--":
        words = words[1:]
    if not words:
        before: list[str] = []
        prefix = ""
    else:
        if words[0] == "qexp" or Path(words[0]).name == "qexp":
            idx = len(words) - 1 if cword < 0 else cword
            idx = max(1, min(idx, len(words)))
            before = words[1:idx]
            prefix = words[idx] if idx < len(words) else ""
        else:
            idx = len(words) - 1 if cword < 0 else cword
            idx = max(0, min(idx, len(words)))
            before = words[:idx]
            prefix = words[idx] if idx < len(words) else ""

    current, pending_action, pending_opt, explicit_project, explicit_runtime, pos_idx = _parse_context(
        before, build_parser_fn=build_parser
    )
    runtime_root = _resolve_machine_runtime_root(explicit_runtime)
    shared_root = _resolve_shared_root(explicit_project, runtime_root)

    # Support --opt=value inline value completion.
    eq_prefix = ""
    if pending_action is None and prefix.startswith("-") and "=" in prefix:
        opt_name, _, val_prefix = prefix.partition("=")
        action = _option_actions(current).get(opt_name)
        if action is not None and action.nargs != 0:
            pending_action = action
            pending_opt = opt_name
            eq_prefix = f"{opt_name}="
            prefix = val_prefix

    if pending_action is not None:
        raw_candidates: list[tuple[str, str]] = []
        if pending_action.choices:
            raw_candidates = [(str(c), "") for c in pending_action.choices]
        elif pending_opt in {"-p", "--project"}:
            raw_candidates = _project_candidates(runtime_root)
        elif pending_opt == "--group":
            raw_candidates = _read_group_candidates(shared_root, deadline=deadline)
        elif pending_opt == "--worker":
            raw_candidates = _read_machine_candidates(shared_root, deadline=deadline)
        elif pending_opt == "--depends-on":
            raw_candidates = _task_selector_candidates(
                "porcelain_run",
                shared_root,
                include_handles=True,
                deadline=deadline,
                machine_runtime_root=runtime_root,
            )
        if eq_prefix:
            raw_candidates = [(f"{eq_prefix}{val}", desc) for val, desc in raw_candidates]
            prefix = f"{eq_prefix}{prefix}"
        return _format_candidates(raw_candidates, prefix=prefix, shell=shell)

    if prefix.startswith("-"):
        flags: list[tuple[str, str]] = []
        for opt, action in _option_actions(current).items():
            if action.help is argparse.SUPPRESS:
                continue
            flags.append((opt, str(action.help or "")))
        return _format_candidates(flags, prefix=prefix, shell=shell)

    sub = _subparser_action(current)
    if sub is not None:
        choices_help = {choice.dest: str(choice.help or "") for choice in sub._choices_actions}
        sub_candidates = [(name, choices_help.get(name, "")) for name in sub.choices if name != "__complete"]
        return _format_candidates(sub_candidates, prefix=prefix, shell=shell)

    # Leaf command positional arguments.
    spec = current.get_default("command_spec")
    handler = spec.handler if spec is not None else ""
    pos_actions = _positional_actions(current)
    active_pos = pos_actions[pos_idx] if pos_idx < len(pos_actions) else (pos_actions[-1] if pos_actions else None)
    candidates: list[tuple[str, str]] = []
    if active_pos is not None and active_pos.choices:
        candidates = [(str(c), "") for c in active_pos.choices]
    elif handler in _TASK_TARGET_HANDLERS and pos_idx == 0:
        include_handles = not handler.startswith("task_dependencies_")
        candidates = _task_selector_candidates(
            handler,
            shared_root,
            include_handles=include_handles,
            deadline=deadline,
            machine_runtime_root=runtime_root,
        )
    elif handler.startswith("group_") and pos_idx == 0:
        candidates = _read_group_candidates(shared_root, deadline=deadline)
    elif handler in _PROJECT_TARGET_HANDLERS and pos_idx == 0:
        candidates = _project_candidates(runtime_root)

    return _format_candidates(candidates, prefix=prefix, shell=shell)


def run_completion(shell: str) -> int:
    print(render_completion_script(shell), end="")
    return 0


def run_complete_helper(args: argparse.Namespace) -> int:
    try:
        lines = complete_command_line(
            getattr(args, "words", ()),
            cword=int(getattr(args, "cword", -1)),
            shell=str(getattr(args, "shell", "bash")),
        )
        for line in lines:
            print(line)
    except Exception:
        pass
    return 0
