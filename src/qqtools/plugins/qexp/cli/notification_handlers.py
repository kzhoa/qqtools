"""CLI argument helpers for notification webhook input."""

from __future__ import annotations

import getpass
import sys
from typing import Any

from .errors import CliUsageError
from .interaction import is_interactive_session


def _read_webhook_stdin() -> str:
    webhook = sys.stdin.readline().rstrip("\r\n")
    if not webhook:
        raise CliUsageError("--webhook-stdin requires a non-empty first input line")
    return webhook


def _webhook_input(args: Any) -> str | None:
    if args.webhook is not None or args.webhook_env is not None:
        return args.webhook
    if args.webhook_stdin:
        return _read_webhook_stdin()
    if not is_interactive_session(args):
        raise CliUsageError("Webhook input is required outside an interactive terminal; use --webhook-stdin.")
    webhook = getpass.getpass("Feishu webhook: ")
    if not webhook:
        raise CliUsageError("Feishu webhook cannot be empty.")
    return webhook
