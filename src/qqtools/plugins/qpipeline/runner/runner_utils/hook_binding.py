"""Initialization-time binding for evolvable qTask hooks."""

import functools
import inspect
import types
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol, cast

from ...types import Stage


@dataclass(frozen=True)
class HookCallContract:
    hook_name: str
    core_parameters: tuple[str, ...]
    injectable_parameters: tuple[str, ...]

    def __post_init__(self) -> None:
        parameter_names = (*self.core_parameters, *self.injectable_parameters)
        if not self.hook_name:
            raise ValueError("HookCallContract hook_name must be non-empty.")
        if any(not parameter_name for parameter_name in parameter_names):
            raise ValueError("HookCallContract parameter names must be non-empty.")
        if len(parameter_names) != len(set(parameter_names)):
            raise ValueError("HookCallContract parameter names must be unique.")

    @property
    def parameter_names(self) -> frozenset[str]:
        return frozenset((*self.core_parameters, *self.injectable_parameters))


POST_METRICS_TO_VALUE_CONTRACT = HookCallContract(
    hook_name="post_metrics_to_value",
    core_parameters=("result",),
    injectable_parameters=("stage",),
)


class PostMetricsValueResolver(Protocol):
    def __call__(self, *, result: Mapping[str, Any], stage: Stage) -> float | None: ...


def _signature_error(contract: HookCallContract, signature: inspect.Signature, reason: str) -> ValueError:
    allowed_names = ", ".join((*contract.core_parameters, *contract.injectable_parameters))
    return ValueError(
        f"Unsupported qTask hook signature for '{contract.hook_name}{signature}': {reason}. "
        f"Allowed named parameters: {allowed_names}."
    )


def bind_task_hook(task: Any, contract: HookCallContract) -> Callable[..., Any]:
    """Validate one qTask hook once and return its named-argument resolver."""
    method = getattr(task, contract.hook_name, None)
    if not callable(method):
        raise ValueError(f"qTask hook '{contract.hook_name}' must be callable.")

    try:
        signature = inspect.signature(method)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Unable to inspect qTask hook '{contract.hook_name}': {error}") from error

    parameters = tuple(signature.parameters.values())
    declared_names = []
    for parameter in parameters:
        if parameter.kind is inspect.Parameter.POSITIONAL_ONLY:
            raise _signature_error(contract, signature, f"positional-only parameter '{parameter.name}' is unsupported")
        if parameter.kind is inspect.Parameter.VAR_POSITIONAL:
            raise _signature_error(contract, signature, "*args is unsupported")
        if parameter.kind is inspect.Parameter.VAR_KEYWORD:
            raise _signature_error(contract, signature, "**kwargs is unsupported")
        if parameter.name not in contract.parameter_names:
            raise _signature_error(contract, signature, f"unknown parameter '{parameter.name}'")
        declared_names.append(parameter.name)

    missing_core_parameters = set(contract.core_parameters).difference(declared_names)
    if missing_core_parameters:
        missing_names = ", ".join(sorted(missing_core_parameters))
        raise _signature_error(contract, signature, f"missing required parameter(s): {missing_names}")

    def resolver(**provided_values: Any) -> Any:
        return method(**{name: provided_values[name] for name in declared_names})

    return resolver


def bind_post_metrics_to_value(task: Any) -> PostMetricsValueResolver:
    """Bind qTask.post_metrics_to_value to qpipeline's metric contract."""
    return cast(PostMetricsValueResolver, bind_task_hook(task, POST_METRICS_TO_VALUE_CONTRACT))


def _has_prebound_ctx(method: Any) -> bool:
    current = method
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        actual_type = type(current)
        if issubclass(actual_type, functools.partial):
            if "ctx" in (current.keywords or {}):
                return True
            current = current.func
        elif issubclass(actual_type, (staticmethod, classmethod, types.MethodType)):
            current = current.__func__
        else:
            try:
                current = object.__getattribute__(current, "__wrapped__")
            except AttributeError:
                return False
    return False


def _resolve_optional_ctx_hook(task: Any, *, hook_name: str, core_parameters: tuple[str, ...]) -> bool:
    """Inspect a qTask hook and return whether it explicitly opts into ``ctx``."""
    core_arity = len(core_parameters)
    core_hint = "(" + ", ".join(core_parameters) + ")"
    method = getattr(task, hook_name, None)
    if not callable(method):
        raise ValueError(f"qTask hook '{hook_name}' must be callable.")
    if _has_prebound_ctx(method):
        raise ValueError(
            f"Unsupported qTask hook signature for '{hook_name}': parameter 'ctx' is already pre-bound via functools.partial."
        )

    try:
        signature = inspect.signature(method)
    except (TypeError, ValueError):
        return False

    parameters = signature.parameters
    ctx_param = parameters.get("ctx")
    accepts_ctx = False
    if ctx_param is not None:
        if ctx_param.kind is inspect.Parameter.POSITIONAL_ONLY:
            if list(parameters).index("ctx") >= core_arity:
                raise ValueError(
                    f"Unsupported qTask hook signature for '{hook_name}{signature}': "
                    "positional-only parameter 'ctx' cannot receive keyword injection."
                )
        elif ctx_param.kind in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            accepts_ctx = True

    kwargs = {"ctx": None} if accepts_ctx else {}
    try:
        signature.bind(*([None] * core_arity), **kwargs)
    except TypeError as error:
        raise ValueError(
            f"Unsupported qTask hook signature for '{hook_name}{signature}': {error}. "
            f"Expected {core_arity} positional arguments {core_hint} plus optional keyword 'ctx'."
        ) from error
    return accepts_ctx


def resolve_batch_forward_accepts_ctx(task: Any) -> bool:
    """Inspect task.batch_forward and return whether it explicitly opts into ``ctx``."""
    return _resolve_optional_ctx_hook(task, hook_name="batch_forward", core_parameters=("model", "batch_data"))


def resolve_batch_loss_accepts_ctx(task: Any) -> bool:
    """Inspect task.batch_loss and return whether it explicitly opts into ``ctx``."""
    return _resolve_optional_ctx_hook(task, hook_name="batch_loss", core_parameters=("out", "batch_data", "loss_fn"))


@dataclass(frozen=True, slots=True)
class BatchContextUsage:
    """Cached per-run opt-in flags for BatchContext injection."""

    forward: bool
    loss: bool


def resolve_batch_context_usage(task: Any, *, include_loss: bool = True) -> BatchContextUsage:
    """Resolve BatchContext opt-in flags for task.batch_forward and optionally task.batch_loss."""
    return BatchContextUsage(
        forward=resolve_batch_forward_accepts_ctx(task),
        loss=resolve_batch_loss_accepts_ctx(task) if include_loss else False,
    )
