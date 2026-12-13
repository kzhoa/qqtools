"""Core typed output contracts and the closed qexp renderer registry."""

from __future__ import annotations

import importlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Generic, TypeVar


class OutputKind(str, Enum):
    """Finite set of structured qexp CLI output families."""

    TASK_LIST = "task-list"
    TASK_PAGE = "task-page"
    TASK_SHOW = "task-show"
    TASK_WATCH = "task-watch"
    TASK_RECOVER_PRELAUNCH = "task-recover-prelaunch"
    DEPENDENCIES = "dependencies"
    AVAILABILITY = "availability"
    TASK_QUEUE_CONTROL = "task-queue-control"
    GROUP_LIST = "group-list"
    GROUP_SHOW = "group-show"
    GROUP_STATE_CHANGE = "group-state-change"
    GROUP_RETRY = "group-retry"
    GROUP_CANCEL = "group-cancel"
    GROUP_WORKER_CHANGE = "group-worker-change"
    GROUP_MACHINES = "group-machines"
    GROUP_PROGRESS_POLICY = "group-progress-policy"
    MACHINES = "machines"
    AGENT_OPERATION = "agent-operation"
    AGENT_STATUS = "agent-status"
    AGENT_CONFIG = "agent-config"
    AGENT_READINESS = "agent-readiness"
    IDLE_JOB = "idle-job"
    SCHEDULER_DIAGNOSTICS = "scheduler-diagnostics"
    MACHINE_INIT = "machine-init"
    PROJECT_OPERATION = "project-operation"
    PROJECT_REGISTER = "project-register"
    PROJECT_LIST = "project-list"
    CPU_LANE = "cpu-lane"
    GPU_POLICY = "gpu-policy"
    UPGRADE_REGISTRY_STATUS = "upgrade-registry-status"
    UPGRADE_ADVANCE = "upgrade-advance"
    UPGRADE_PROJECT = "upgrade-project"
    UPGRADE_REPAIR = "upgrade-repair"
    OFFLINE_MIGRATION = "offline-migration"
    SUBMISSION = "submission"
    CONTEXT = "context"
    DOCTOR_VERIFY = "doctor-verify"
    DOCTOR_REPAIR = "doctor-repair"
    MACHINE_IDENTITY_DIAGNOSIS = "machine-identity-diagnosis"
    CLEAN = "clean"
    CONFIG = "config"
    TASK_WAIT = "task-wait"
    STATUS = "status"
    MACHINE_SHOW = "machine-show"
    OPERATION = "operation"
    TASK_ATTEMPTS = "task-attempts"
    TASK_ATTEMPT_SHOW = "task-attempt-show"
    TASK_LOG_READ = "task-log-read"
    AGENT_RESERVATIONS = "agent-reservations"
    READY_INSPECT = "ready-inspect"
    PROJECT_BINDING = "project-binding"
    PROJECT_UP = "project-up"
    PROJECT_DOWN = "project-down"
    MACHINE_STATUS = "machine-status"
    MACHINE_DOCTOR = "machine-doctor"
    PROJECT_DOCTOR = "project-doctor"
    SUMMARY = "summary"
    HISTORY = "history"
    TASK_WHY = "task-why"
    BATCH_MUTATION = "batch-mutation"
    MULTI_WAIT = "multi-wait"
    QUEUE = "queue"


T = TypeVar("T")
Validator = Callable[[Any], None]
Renderer = Callable[[Any, Mapping[str, object]], str]


@dataclass(frozen=True, slots=True)
class CliOutput(Generic[T]):
    """Canonical CLI payload plus optional non-JSON presentation context."""

    kind: OutputKind
    payload: T
    presentation: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class OutputContract:
    """Validator and human projection for one canonical output family."""

    validator: Validator
    renderer: Renderer
    payload_type: type[Any] | None = None


def _json_default(value: Any) -> Any:
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _build_registry(*contract_maps: Mapping[OutputKind, OutputContract]) -> dict[OutputKind, OutputContract]:
    """Combine family contracts and enforce the closed OutputKind registry."""
    registry: dict[OutputKind, OutputContract] = {}
    for contract_map in contract_maps:
        for kind, contract in contract_map.items():
            if kind in registry:
                raise RuntimeError(f"CLI output renderer registered more than once for {kind.value!r}")
            registry[kind] = contract
    expected = set(OutputKind)
    actual = set(registry)
    missing = expected - actual
    extra = actual - expected
    if missing or extra:
        missing_text = ", ".join(sorted(kind.value for kind in missing)) or "none"
        extra_text = ", ".join(sorted(getattr(kind, "value", str(kind)) for kind in extra)) or "none"
        raise RuntimeError(f"CLI output renderer registry is incomplete (missing: {missing_text}; extra: {extra_text})")
    return registry


_OUTPUT_MODULES: tuple[str, ...] = (
    "task",
    "group",
    "machine",
    "setup",
    "agent",
    "config",
    "admin",
    "submission",
    "plumbing",
    "porcelain",
    "queue",
    "intake",
    "lifecycle",
)

_KIND_TO_MODULE: dict[OutputKind, str] = {
    OutputKind.TASK_LIST: "task",
    OutputKind.TASK_PAGE: "task",
    OutputKind.TASK_SHOW: "task",
    OutputKind.TASK_WATCH: "task",
    OutputKind.TASK_RECOVER_PRELAUNCH: "task",
    OutputKind.DEPENDENCIES: "task",
    OutputKind.AVAILABILITY: "task",
    OutputKind.TASK_QUEUE_CONTROL: "task",
    OutputKind.TASK_WAIT: "task",
    OutputKind.GROUP_LIST: "group",
    OutputKind.GROUP_SHOW: "group",
    OutputKind.GROUP_STATE_CHANGE: "group",
    OutputKind.GROUP_RETRY: "group",
    OutputKind.GROUP_CANCEL: "group",
    OutputKind.GROUP_WORKER_CHANGE: "group",
    OutputKind.GROUP_MACHINES: "group",
    OutputKind.GROUP_PROGRESS_POLICY: "group",
    OutputKind.MACHINES: "machine",
    OutputKind.STATUS: "machine",
    OutputKind.MACHINE_SHOW: "machine",
    OutputKind.MACHINE_IDENTITY_DIAGNOSIS: "machine",
    OutputKind.MACHINE_INIT: "setup",
    OutputKind.PROJECT_OPERATION: "setup",
    OutputKind.PROJECT_REGISTER: "setup",
    OutputKind.PROJECT_LIST: "setup",
    OutputKind.CONTEXT: "setup",
    OutputKind.AGENT_OPERATION: "agent",
    OutputKind.AGENT_STATUS: "agent",
    OutputKind.AGENT_CONFIG: "agent",
    OutputKind.AGENT_READINESS: "agent",
    OutputKind.SCHEDULER_DIAGNOSTICS: "agent",
    OutputKind.CPU_LANE: "agent",
    OutputKind.IDLE_JOB: "agent",
    OutputKind.GPU_POLICY: "agent",
    OutputKind.CONFIG: "config",
    OutputKind.UPGRADE_REGISTRY_STATUS: "admin",
    OutputKind.UPGRADE_ADVANCE: "admin",
    OutputKind.UPGRADE_PROJECT: "admin",
    OutputKind.UPGRADE_REPAIR: "admin",
    OutputKind.OFFLINE_MIGRATION: "admin",
    OutputKind.DOCTOR_VERIFY: "admin",
    OutputKind.DOCTOR_REPAIR: "admin",
    OutputKind.CLEAN: "admin",
    OutputKind.OPERATION: "admin",
    OutputKind.SUBMISSION: "submission",
    OutputKind.TASK_ATTEMPTS: "plumbing",
    OutputKind.TASK_ATTEMPT_SHOW: "plumbing",
    OutputKind.TASK_LOG_READ: "plumbing",
    OutputKind.AGENT_RESERVATIONS: "plumbing",
    OutputKind.READY_INSPECT: "plumbing",
    OutputKind.PROJECT_BINDING: "plumbing",
    OutputKind.PROJECT_UP: "lifecycle",
    OutputKind.PROJECT_DOWN: "lifecycle",
    OutputKind.MACHINE_STATUS: "intake",
    OutputKind.MACHINE_DOCTOR: "intake",
    OutputKind.PROJECT_DOCTOR: "lifecycle",
    OutputKind.SUMMARY: "porcelain",
    OutputKind.HISTORY: "porcelain",
    OutputKind.TASK_WHY: "porcelain",
    OutputKind.BATCH_MUTATION: "porcelain",
    OutputKind.MULTI_WAIT: "porcelain",
    OutputKind.QUEUE: "queue",
}

_LOADED_CONTRACTS: dict[OutputKind, OutputContract] = {}
_FULL_REGISTRY: dict[OutputKind, OutputContract] | None = None


def _load_full_registry() -> dict[OutputKind, OutputContract]:
    global _FULL_REGISTRY
    if _FULL_REGISTRY is None:
        modules = [importlib.import_module(f".{name}", __package__) for name in _OUTPUT_MODULES]
        _FULL_REGISTRY = _build_registry(*(module.CONTRACTS for module in modules))
        _LOADED_CONTRACTS.update(_FULL_REGISTRY)
    return _FULL_REGISTRY


def __getattr__(name: str) -> Any:
    if name == "_REGISTRY":
        return _load_full_registry()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def render(output: CliOutput[Any], output_format: str) -> str:
    """Render one validated finite output without changing its canonical payload."""
    if not isinstance(output, CliOutput):
        raise TypeError(f"render expects CliOutput, got {type(output).__name__}")
    contract = _contract_for(output.kind)
    contract.validator(output.payload)
    if output_format == "json":
        return json.dumps(output.payload, default=_json_default)
    if output_format != "human":
        raise ValueError(f"unsupported output format {output_format!r}")
    if not isinstance(output.presentation, Mapping):
        raise TypeError("CLI output presentation must be a mapping")
    return contract.renderer(output.payload, output.presentation)


def _contract_for(kind: Any) -> OutputContract:
    if not isinstance(kind, OutputKind):
        raise TypeError(f"unknown CLI output kind {kind!r}")
    contract = _LOADED_CONTRACTS.get(kind)
    if contract is not None:
        return contract
    module_name = _KIND_TO_MODULE.get(kind)
    if module_name is None:
        raise ValueError(f"no renderer registered for CLI output kind {kind.value!r}")
    module = importlib.import_module(f".{module_name}", __package__)
    _LOADED_CONTRACTS.update(module.CONTRACTS)
    try:
        return _LOADED_CONTRACTS[kind]
    except KeyError as exc:
        raise ValueError(f"no renderer registered for CLI output kind {kind.value!r}") from exc


__all__ = ["CliOutput", "OutputContract", "OutputKind", "render"]
