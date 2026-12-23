"""PEP 562 lazy package root for ``qexp``.

Subpackages and public API symbols are imported only on explicit attribute
access so lightweight entrypoints never pull unrelated subsystems into
``sys.modules``.
"""

from __future__ import annotations

from importlib import import_module

from ._pkg import PACKAGE_ROOT

_LAZY_SUBPACKAGES: frozenset[str] = frozenset(
    {
        "kernel",
        "storage",
        "project",
        "machine",
        "isolation",
        "projections",
        "execution",
        "agent",
        "app",
        "entry",
    }
)

_LAZY_API_MODULES: frozenset[str] = frozenset({"app.commands", "app.commands.models", "app.queries"})

_LAZY_API_ATTRS: dict[str, tuple[str, str]] = {
    "submit": ("app.commands", "submit_tasks"),
    "batch_submit": ("app.commands", "submit_tasks"),
    "cancel": ("app.commands", "cancel_tasks"),
    "retry": ("app.commands", "retry_tasks"),
    "clean": ("app.commands", "clean_project"),
    "inspect_task": ("app.queries", "inspect_task"),
    "list_tasks": ("app.queries", "list_tasks"),
    "list_groups": ("app.queries", "list_groups"),
    "list_machines": ("app.queries", "list_machines"),
    "read_logs": ("app.queries", "read_task_log_range"),
    "QueryFacade": ("app.queries", "QueryFacade"),
    "ProjectStore": ("project", "ProjectStore"),
    "SubmissionRequest": ("project", "SubmissionRequest"),
    "SubmissionResult": ("project", "SubmissionResult"),
    "MachinePaths": ("machine", "MachinePaths"),
    "ProjectLayout": ("project", "ProjectLayout"),
    "AgentConfig": ("machine", "AgentConfig"),
    "RootConfig": ("app.commands.models", "RootConfig"),
}


def __getattr__(name: str) -> object:
    if name in _LAZY_SUBPACKAGES or name in _LAZY_API_MODULES:
        target = f"{PACKAGE_ROOT}.{name}"
        try:
            module = import_module(target)
        except ModuleNotFoundError as exc:
            if exc.name == target:
                raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
            raise
        if name in _LAZY_SUBPACKAGES:
            globals()[name] = module
        return module

    api_spec = _LAZY_API_ATTRS.get(name)
    if api_spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_rel, attr_name = api_spec
    module = __getattr__(mod_rel)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | _LAZY_SUBPACKAGES | set(_LAZY_API_ATTRS))


__all__ = ("PACKAGE_ROOT",)
