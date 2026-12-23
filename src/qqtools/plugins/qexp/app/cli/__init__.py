"""PEP 562 lazy public facade for ``qexp.app.cli``.

Submodules load only on explicit attribute access via static in-function
relative imports (zero ``importlib`` and zero eager heavy imports).
"""

from __future__ import annotations

_EXPORTS: dict[str, tuple[str, str]] = {
    # activity
    "ActivityIndicator": ("activity", "ActivityIndicator"),
    "DEFAULT_DELAY_SECONDS": ("activity", "DEFAULT_DELAY_SECONDS"),
    "activity_enabled": ("activity", "activity_enabled"),
    "suspend_active_activity": ("activity", "suspend_active_activity"),
    # completion
    "complete_tokens": ("completion", "complete_tokens"),
    "render_completion_script": ("completion", "render_completion_script"),
    # dispatch
    "CliRuntimeContext": ("dispatch", "CliRuntimeContext"),
    "HANDLER_REGISTRY": ("dispatch", "HANDLER_REGISTRY"),
    "dispatch_cli": ("dispatch", "dispatch_cli"),
    # io_ux
    "ask_yes_no": ("io_ux", "ask_yes_no"),
    "format_human_error": ("io_ux", "format_human_error"),
    "format_json_error": ("io_ux", "format_json_error"),
    "is_interactive_tty": ("io_ux", "is_interactive_tty"),
    "map_exception_to_exit_code": ("io_ux", "map_exception_to_exit_code"),
    "pick_ambiguous_target": ("io_ux", "pick_ambiguous_target"),
    # parser
    "build_fast_parser": ("parser", "build_fast_parser"),
    "build_parser": ("parser", "build_parser"),
    "preprocess_argv": ("parser", "preprocess_argv"),
    # spec
    "CORE_COMMAND_FAMILIES": ("spec", "CORE_COMMAND_FAMILIES"),
    "CommandAudience": ("spec", "CommandAudience"),
    "CommandSpec": ("spec", "CommandSpec"),
    "ContextKind": ("spec", "ContextKind"),
    "OutputMode": ("spec", "OutputMode"),
    # watch
    "AnsiCanvas": ("watch", "AnsiCanvas"),
    "WatchFrame": ("watch", "WatchFrame"),
    "WatchLoop": ("watch", "WatchLoop"),
    "can_use_ansi_canvas": ("watch", "can_use_ansi_canvas"),
    "canonical_payload_signature": ("watch", "canonical_payload_signature"),
}

__all__: tuple[str, ...] = tuple(sorted(_EXPORTS))


def _load_submodule(mod_name: str) -> object:
    if mod_name == "activity":
        from . import activity

        return activity
    if mod_name == "completion":
        from . import completion

        return completion
    if mod_name == "dispatch":
        from . import dispatch

        return dispatch
    if mod_name == "io_ux":
        from . import io_ux

        return io_ux
    if mod_name == "parser":
        from . import parser

        return parser
    if mod_name == "spec":
        from . import spec

        return spec
    if mod_name == "watch":
        from . import watch

        return watch
    raise AttributeError(f"Unknown cli submodule {mod_name!r}")


def __getattr__(name: str) -> object:
    spec = _EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    value = getattr(_load_submodule(mod_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
