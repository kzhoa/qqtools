"""Pure-stdlib shell completion script generator and token completer."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from .spec import EXPERT_GLOBAL_DESTS, CommandAudience, get_command_spec

ShellName = Literal["bash", "zsh", "fish"]

_TASK_HANDLE_SETS: dict[str, tuple[str, ...]] = {
    "porcelain_clone": ("@last",),
    "porcelain_logs": ("@last",),
    "porcelain_show": ("@last",),
    "porcelain_why": ("@last",),
    "porcelain_cancel": ("@last", "@running", "@queued", "@blocked"),
    "porcelain_wait": ("@last", "@running", "@queued", "@blocked"),
    "porcelain_retry": ("@last", "@failed"),
    "task_move": ("@last", "@queued"),
    "task_pause": ("@last", "@queued"),
    "task_resume": ("@last", "@queued"),
    "task_expedite": ("@last",),
    "task_placement_set": ("@last", "@queued"),
    "task_gather": ("@last",),
    "task_ungather": ("@last",),
}


def render_completion_script(shell: ShellName, prog: str = "qexp") -> str:
    """Render a zero-dependency completion script invoking ``<prog> __complete``."""
    if shell == "bash":
        func_name = f"_{prog.replace('-', '_')}_completions"
        return (
            f"{func_name}() {{\n"
            "    local line\n"
            "    COMPREPLY=()\n"
            "    while IFS= read -r line; do\n"
            '        [[ -n "${line}" ]] && COMPREPLY+=("${line}")\n'
            f'    done < <(command {prog} __complete --shell bash --cword "${{COMP_CWORD}}" '
            '-- "${COMP_WORDS[@]}" 2>/dev/null)\n'
            "}\n"
            f"complete -o default -F {func_name} {prog}\n"
        )
    if shell == "zsh":
        func_name = f"_{prog.replace('-', '_')}"
        return (
            f"#compdef {prog}\n"
            f"{func_name}() {{\n"
            "    local -a raw_lines completions\n"
            "    local line value desc\n"
            f'    raw_lines=("${{(@f)$(command {prog} __complete --shell zsh --cword "$((CURRENT - 1))" '
            '-- "${words[@]}" 2>/dev/null)}")\n'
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
            f"        _describe -t {prog}-candidates '{prog}' completions\n"
            "    fi\n"
            "}\n"
            f"compdef {func_name} {prog}\n"
        )
    if shell == "fish":
        return (
            f"complete -c {prog} -f -a "
            f"'(command {prog} __complete --shell fish --cword (count (commandline -opc)) "
            "-- (commandline -opc) (commandline -ct) 2>/dev/null)'\n"
        )
    raise ValueError(f"Unsupported completion shell: {shell!r}")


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


def _is_debug_parser(parser: argparse.ArgumentParser) -> bool:
    spec = get_command_spec(parser)
    return spec is not None and spec.audience is CommandAudience.DEBUG


def _walk_context(
    before: Sequence[str],
    root_parser: argparse.ArgumentParser,
) -> tuple[argparse.ArgumentParser, argparse.Action | None, int]:
    current = root_parser
    pending_option: argparse.Action | None = None
    positional_count = 0

    for tok in before:
        if pending_option is not None:
            pending_option = None
            continue
        if tok == "--":
            break
        if tok.startswith("-"):
            opt_name, has_eq, _ = tok.partition("=")
            action = current._option_string_actions.get(opt_name)
            if action is None and current is not root_parser:
                action = root_parser._option_string_actions.get(opt_name)
            if action is not None and action.nargs != 0 and not has_eq:
                pending_option = action
            continue
        sub = _subparser_action(current)
        if sub is not None and tok in sub.choices:
            current = sub.choices[tok]
            positional_count = 0
            continue
        positional_count += 1

    return current, pending_option, positional_count


def _filter_dedupe(candidates: Sequence[str], prefix: str) -> tuple[str, ...]:
    seen: set[str] = set()
    matched: list[str] = []
    for item in candidates:
        if item.startswith(prefix) and item not in seen:
            seen.add(item)
            matched.append(item)
    return tuple(matched)


def complete_tokens(
    words: Sequence[str],
    *,
    cword: int | None = None,
    parser: argparse.ArgumentParser | None = None,
) -> tuple[str, ...]:
    """Return completion candidates for subcommands, visible options, and choices.

    Commands marked ``CommandAudience.DEBUG`` (such as ``__complete`` and
    ``agent run``) and suppressed expert global options are omitted from normal
    suggestions.
    """
    if parser is None:
        from .parser import build_parser

        parser = build_parser()

    items = list(words)
    if items and items[0] == "--":
        items = items[1:]

    if not items:
        before: list[str] = []
        prefix = ""
    elif items[0] == parser.prog or Path(items[0]).name == parser.prog:
        idx = len(items) - 1 if cword is None or cword < 0 else cword
        idx = max(1, min(idx, len(items)))
        before = items[1:idx]
        prefix = items[idx] if idx < len(items) else ""
    else:
        idx = len(items) - 1 if cword is None or cword < 0 else cword
        idx = max(0, min(idx, len(items)))
        before = items[:idx]
        prefix = items[idx] if idx < len(items) else ""

    current, pending_action, pos_idx = _walk_context(before, parser)

    eq_prefix = ""
    if pending_action is None and prefix.startswith("-") and "=" in prefix:
        opt_name, _, val_prefix = prefix.partition("=")
        action = current._option_string_actions.get(opt_name)
        if action is None and current is not parser:
            action = parser._option_string_actions.get(opt_name)
        if action is not None and action.nargs != 0:
            pending_action = action
            eq_prefix = f"{opt_name}="
            prefix = val_prefix

    if pending_action is not None:
        if eq_prefix:
            raw_candidates: tuple[str, ...] = (
                tuple(f"{eq_prefix}{choice}" for choice in map(str, pending_action.choices))
                if pending_action.choices
                else (f"{eq_prefix}@last",)
                if pending_action.option_strings and "--depends-on" in pending_action.option_strings
                else ()
            )
            return _filter_dedupe(raw_candidates, f"{eq_prefix}{prefix}")
        if pending_action.choices:
            return _filter_dedupe([str(choice) for choice in pending_action.choices], prefix)
        if pending_action.option_strings and "--depends-on" in pending_action.option_strings:
            return _filter_dedupe(("@last",), prefix)
        return ()

    if prefix.startswith("-"):
        visible_flags = [
            opt
            for opt, action in current._option_string_actions.items()
            if action.help is not argparse.SUPPRESS and action.dest not in EXPERT_GLOBAL_DESTS
        ]
        return _filter_dedupe(visible_flags, prefix)

    sub = _subparser_action(current)
    if sub is not None:
        visible_subs = [name for name, child in sub.choices.items() if not _is_debug_parser(child)]
        return _filter_dedupe(visible_subs, prefix)

    pos_actions = _positional_actions(current)
    active_pos = pos_actions[pos_idx] if pos_idx < len(pos_actions) else (pos_actions[-1] if pos_actions else None)
    if active_pos is not None and active_pos.choices:
        return _filter_dedupe([str(choice) for choice in active_pos.choices], prefix)
    spec = get_command_spec(current)
    handler = spec.handler if spec is not None else ""
    handles = _TASK_HANDLE_SETS.get(handler, ())
    if handles and active_pos is not None and (pos_idx == 0 or active_pos.nargs in {"*", "+"}):
        return _filter_dedupe(handles, prefix)
    return ()


__all__ = [
    "ShellName",
    "complete_tokens",
    "render_completion_script",
]
