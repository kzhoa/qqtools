"""Human/JSON error formatting, exit-code mapping, and interactive TTY prompts."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Mapping
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, TextIO

from ...kernel.errors import FailClosedError, QexpError
from ...storage.codec import canonical_json_bytes, thaw_json_value
from ..commands.models import AmbiguousTargetError, CommandError, RemediationStep, TimeoutCommandError, UsageError
from ..formatting import encode_display_text

if TYPE_CHECKING:
    from .activity import ActivityIndicator


def stream_is_tty(stream: TextIO | None) -> bool:
    """Return True when ``stream`` is connected to a live TTY."""
    if stream is None:
        return False
    isatty = getattr(stream, "isatty", None)
    if not callable(isatty):
        return False
    try:
        return bool(isatty())
    except (OSError, ValueError):
        return False


def stream_prefers_unicode(stream: TextIO | None, env: Mapping[str, str] | None = None) -> bool:
    """Return True when ``stream`` (or locale env fallback) indicates UTF-8/Unicode output."""
    encoding = getattr(stream, "encoding", None) if stream is not None else None
    if isinstance(encoding, str) and encoding:
        return "utf" in encoding.lower()
    env_map = os.environ if env is None else env
    locale_hint = env_map.get("LC_ALL") or env_map.get("LC_CTYPE") or env_map.get("LANG") or ""
    if locale_hint:
        return "utf" in locale_hint.lower()
    return True


def _single_line(text: str) -> str:
    collapsed = " ".join(str(text).splitlines()).strip()
    return encode_display_text(collapsed)


def is_output_tty(stdout: TextIO | None = None) -> bool:
    """Return True when the output stream is connected to a TTY (independent of stdin)."""
    out_stream = sys.stdout if stdout is None else stdout
    return stream_is_tty(out_stream)


def is_interactive_tty(stdin: TextIO | None = None, stdout: TextIO | None = None) -> bool:
    """Return True only when both input and output streams are connected to a TTY."""
    in_stream = sys.stdin if stdin is None else stdin
    out_stream = sys.stdout if stdout is None else stdout
    return stream_is_tty(in_stream) and stream_is_tty(out_stream)


def map_exception_to_exit_code(exc: BaseException) -> int:
    """Map CLI and domain exceptions to canonical qexp process exit codes."""
    if isinstance(exc, KeyboardInterrupt):
        return 130
    if isinstance(exc, SystemExit):
        code = exc.code
        if code is None:
            return 0
        if isinstance(code, bool):
            return 1
        if isinstance(code, int):
            return code
        return 1
    if isinstance(exc, argparse.ArgumentError):
        return 2
    if isinstance(exc, (TimeoutCommandError, TimeoutError)):
        return 124
    if isinstance(exc, (AmbiguousTargetError, UsageError)):
        return int(exc.exit_code)
    if isinstance(exc, CommandError):
        return int(exc.exit_code)
    if isinstance(exc, (FailClosedError, QexpError)):
        return 1
    return 1


def _candidate_id_str(task_id: object) -> str:
    value = getattr(task_id, "value", None)
    return value if isinstance(value, str) else str(task_id)


def _extract_cause(err: BaseException) -> str | None:
    if isinstance(err, AmbiguousTargetError) and err.candidates:
        ids = ", ".join(_candidate_id_str(item.task_id) for item in err.candidates)
        suffix = " (truncated)" if err.truncated else ""
        return f"matches {ids}{suffix}"
    if isinstance(err, CommandError):
        raw_cause = err.details.get("cause")
        if isinstance(raw_cause, str) and raw_cause.strip():
            return raw_cause.strip()
    if err.__cause__ is not None:
        text = str(err.__cause__).strip()
        if text:
            return text
    if isinstance(err, OSError) and err.strerror:
        if err.strerror not in str(err):
            return err.strerror
    return None


def _extract_next_action(err: BaseException) -> str:
    if isinstance(err, CommandError) and err.remediation:
        first = err.remediation[0]
        if first.command and first.command.strip():
            return first.command.strip()
        if first.label and first.label.strip():
            return first.label.strip()
    if isinstance(err, AmbiguousTargetError):
        return "Re-run with one of the full Task IDs listed above."
    if isinstance(err, (UsageError, argparse.ArgumentError)):
        return "Re-run with --help to check valid arguments."
    if isinstance(err, (TimeoutCommandError, TimeoutError)):
        return "Re-run with a larger --timeout or inspect current status with qexp ps."
    if isinstance(err, FailClosedError):
        return "Inspect project and machine health with qexp doctor."
    return "Inspect health with qexp doctor, or re-run with --json for full error details."


def format_human_error(err: BaseException, *, details: bool = False, color: bool = False) -> str:
    """Format an exception using the qexp §6.3 three-line human error contract.

    Line 1: ``Error: <summary>``
    Line 2 (optional): ``Cause: <cause>``
    Line 3: ``Next: <action>``

    When ``details=True``, appends structured Tier-3 evidence lines (``Code:``,
    ``Reason:``, and ``Details:``).
    """
    summary = _single_line(str(err).strip() or type(err).__name__)
    err_label = "\x1b[31mError:\x1b[0m" if color else "Error:"
    lines = [f"{err_label} {summary}"]

    cause = _extract_cause(err)
    if cause:
        lines.append(f"Cause: {_single_line(cause)}")

    next_label = "\x1b[2mNext:\x1b[0m" if color else "Next:"
    lines.append(f"{next_label} {_single_line(_extract_next_action(err))}")

    if details:
        if isinstance(err, CommandError):
            lines.append(f"Code: {err.code}")
            if err.reason is not None:
                lines.append(f"Reason: {err.reason.qualified}")
            if err.details:
                encoded = canonical_json_bytes(thaw_json_value(err.details, field_name="details")).decode("utf-8")
                lines.append(f"Details: {encoded}")
        elif isinstance(err, QexpError):
            lines.append(f"Code: {err.code}")
            if err.reason is not None:
                lines.append(f"Reason: {err.reason.qualified}")
            if err.details:
                try:
                    encoded = canonical_json_bytes(dict(err.details)).decode("utf-8")
                except Exception:
                    encoded = repr(dict(err.details))
                lines.append(f"Details: {encoded}")
        else:
            lines.append(f"Code: {type(err).__name__}")
            if isinstance(err, argparse.ArgumentError):
                lines.append("Details: argument_error")

    return "\n".join(lines)


def format_json_error(err: BaseException) -> dict[str, Any]:
    """Serialize an exception into the structured ``--format json`` error envelope."""
    cause = _extract_cause(err)
    if isinstance(err, CommandError):
        payload = err.to_dict()
        payload["cause"] = cause
        return {"ok": False, "error": payload}

    exit_code = map_exception_to_exit_code(err)
    reason_dict: dict[str, str] | None = None
    details_dict: dict[str, Any] = {}
    if isinstance(err, QexpError):
        code = err.code
        message = err.message
        if err.reason is not None:
            reason_dict = {"namespace": err.reason.namespace, "code": err.reason.code}
        if err.details:
            try:
                details_dict = thaw_json_value(err.details, field_name="details")
            except Exception:
                details_dict = {k: str(v) for k, v in err.details.items()}
    elif isinstance(err, (TimeoutCommandError, TimeoutError)):
        code = "command_timeout"
        message = str(err) or "Command timed out."
    elif isinstance(err, argparse.ArgumentError):
        code = "usage_error"
        message = str(err) or "Invalid CLI arguments."
    elif isinstance(err, KeyboardInterrupt):
        code = "interrupted"
        message = "Interrupted."
    else:
        code = "internal_error"
        message = str(err) or type(err).__name__

    return {
        "ok": False,
        "error": {
            "code": code,
            "message": message,
            "exit_code": exit_code,
            "reason": reason_dict,
            "cause": cause,
            "remediation": [],
            "details": details_dict,
        },
    }


def ask_yes_no(
    prompt: str,
    *,
    default: bool = False,
    yes: bool = False,
    no_input: bool = False,
    stdin: TextIO | None = None,
    stderr: TextIO | None = None,
    activity: ActivityIndicator | None = None,
) -> bool:
    """Prompt for yes/no confirmation on an interactive TTY or fail deterministically."""
    if yes:
        return True
    in_stream = sys.stdin if stdin is None else stdin
    err_stream = sys.stderr if stderr is None else stderr
    if no_input or not is_interactive_tty(stdin=in_stream, stdout=err_stream):
        raise UsageError(
            "Interactive confirmation required; pass --yes or run in an interactive TTY.",
            code="confirmation_required",
            remediation=(RemediationStep(label="Confirm non-interactively", command="Re-run with --yes"),),
        )
    hint = "[Y/n]" if default else "[y/N]"
    rendered_prompt = prompt if ("[y/" in prompt or "[Y/" in prompt) else f"{prompt.rstrip()} {hint} "
    from .activity import suspend_active_activity

    act_ctx = activity.suspend() if activity is not None else nullcontext()
    with suspend_active_activity(), act_ctx:
        err_stream.write(rendered_prompt)
        err_stream.flush()
        raw = in_stream.readline()
    if raw == "":
        raise UsageError("Confirmation cancelled on EOF.", code="confirmation_eof")
    answer = raw.strip().lower()
    if not answer:
        return bool(default)
    if answer in {"y", "yes"}:
        return True
    if answer in {"n", "no"}:
        return False
    raise UsageError(
        f"Invalid confirmation response {answer!r}; expected yes or no.",
        code="invalid_confirmation",
    )


def pick_ambiguous_target(
    err: AmbiguousTargetError,
    *,
    no_input: bool = False,
    stdin: TextIO | None = None,
    stderr: TextIO | None = None,
    activity: ActivityIndicator | None = None,
) -> str:
    """Interactively choose one full task ID from ``err.candidates`` or raise deterministically."""
    candidates = err.candidates
    if not candidates:
        raise err
    in_stream = sys.stdin if stdin is None else stdin
    err_stream = sys.stderr if stderr is None else stderr
    if no_input or not is_interactive_tty(stdin=in_stream, stdout=err_stream):
        raise err

    lines = [f"Multiple tasks matched {err.selector!r}:"]
    for idx, candidate in enumerate(candidates, start=1):
        cid = _candidate_id_str(candidate.task_id)
        meta_parts = [part for part in (candidate.name, candidate.phase, candidate.group_name) if part]
        meta = f"  ({' · '.join(_single_line(p) for p in meta_parts)})" if meta_parts else ""
        lines.append(f"  {idx}. {cid}{meta}")
    if err.truncated:
        lines.append("  ... additional matches omitted; refine your selector if not listed.")
    prompt = "\n".join(lines) + f"\nSelect task [1-{len(candidates)}]: "

    from .activity import suspend_active_activity

    act_ctx = activity.suspend() if activity is not None else nullcontext()
    with suspend_active_activity(), act_ctx:
        err_stream.write(prompt)
        err_stream.flush()
        raw = in_stream.readline()
    if raw == "":
        raise UsageError("Target selection cancelled on EOF.", code="selection_eof")
    choice_text = raw.strip()
    if not choice_text.isdigit():
        raise UsageError(
            f"Invalid selection {choice_text!r}; expected a number between 1 and {len(candidates)}.",
            code="invalid_selection",
        )
    index = int(choice_text)
    if index < 1 or index > len(candidates):
        raise UsageError(
            f"Selection {index} out of range; expected a number between 1 and {len(candidates)}.",
            code="invalid_selection",
        )
    return _candidate_id_str(candidates[index - 1].task_id)


__all__ = (
    "ask_yes_no",
    "format_human_error",
    "format_json_error",
    "is_interactive_tty",
    "is_output_tty",
    "map_exception_to_exit_code",
    "pick_ambiguous_target",
    "stream_is_tty",
    "stream_prefers_unicode",
)
