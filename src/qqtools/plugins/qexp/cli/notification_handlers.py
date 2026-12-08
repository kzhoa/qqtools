"""CLI argument mapping for the canonical notification command service."""

from __future__ import annotations

import getpass
import sys
from typing import Any

from ..agent.context import MachineRuntime
from ..commands import notifications as notification_commands
from ..config_types import RootConfig
from .errors import CliOperationalError, CliUsageError
from .interaction import is_interactive_session
from .outcome import CommandOutcome
from .output import CliOutput, OutputKind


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


def dispatch_notifications(
    args: Any, *, cfg: RootConfig | None = None, runtime: MachineRuntime | None = None
) -> CommandOutcome:
    """Map convenience arguments into one scope-aware notification service."""
    selected_runtime = runtime or MachineRuntime(getattr(args, "machine_runtime_root", None))
    try:
        selected_runtime.require_initialized()
    except (OSError, RuntimeError, ValueError) as exc:
        raise CliOperationalError(str(exc)) from exc
    if args.scope == "project" and cfg is None:
        raise CliUsageError("Project notification scope requires an entrypoint-resolved Project.")
    action = args.command_spec.handler.removeprefix("notifications_")
    try:
        if action == "setup":
            result = notification_commands.setup_notifications(
                selected_runtime,
                args.scope,
                cfg=cfg,
                webhook=_webhook_input(args),
                webhook_env=args.webhook_env,
                secret_env=args.secret_env,
                unsigned=args.unsigned,
            )
        elif action == "show":
            result = notification_commands.show_notifications(selected_runtime, args.scope, cfg=cfg)
        elif action == "test":
            result = notification_commands.test_notifications(selected_runtime, args.scope, cfg=cfg)
        elif action == "set":
            result = notification_commands.set_notifications(
                selected_runtime,
                args.scope,
                cfg=cfg,
                enabled=True if args.enabled else False if args.disabled else None,
                webhook=_read_webhook_stdin() if args.webhook_stdin else None,
                webhook_env=args.webhook_env,
                secret_env=args.secret_env,
                unsigned=args.unsigned,
                timeout_seconds=args.timeout_seconds,
            )
        elif action == "reset":
            result = notification_commands.reset_notifications(selected_runtime, args.scope, cfg=cfg)
        else:
            raise CliUsageError("Unknown notification operation.")
    except ValueError as exc:
        raise CliUsageError(str(exc)) from exc
    return CommandOutcome(0, CliOutput(OutputKind.CONFIG, result))
