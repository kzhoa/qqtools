"""Interactive confirmation shared by the qexp CLI."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from typing import TextIO

from .activity import suspend_active_activity
from .errors import CliUsageError


def is_interactive_session(args: argparse.Namespace) -> bool:
    """Return whether the command may ask a question on this terminal."""
    return (
        sys.stdin.isatty()
        and sys.stderr.isatty()
        and not getattr(args, "no_input", False)
        and not getattr(args, "yes", False)
        and getattr(args, "format", "human") == "human"
    )


def read_prompt(
    prompt: str,
    *,
    prompt_fn: Callable[[str], str] | None,
    stderr: TextIO | None,
) -> str:
    if prompt_fn is not None:
        with suspend_active_activity():
            return prompt_fn(prompt)
    stream = sys.stderr if stderr is None else stderr
    with suspend_active_activity():
        stream.write(prompt)
        stream.flush()
        raw = sys.stdin.readline()
    if raw == "":
        raise CliUsageError("Confirmation cancelled on EOF.")
    return raw


def ask_yes_no(
    prompt: str,
    *,
    default_yes: bool = True,
    prompt_fn: Callable[[str], str] | None = None,
    stderr: TextIO | None = None,
) -> bool:
    raw = read_prompt(prompt, prompt_fn=prompt_fn, stderr=stderr)
    answer = raw.strip().lower()
    if not answer:
        return default_yes
    if answer in {"y", "yes"}:
        return True
    if answer in {"n", "no"}:
        return False
    raise CliUsageError(f"invalid confirmation response {raw.strip()!r}; expected yes or no.")
