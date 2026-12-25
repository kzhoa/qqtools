"""Closed 61-kind output registry, strict JSON serialization, and ReasonRef display copy."""

from __future__ import annotations

import os
import posixpath
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum, StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal

from ....kernel.errors import ReasonRef
from ....projections.coverage.vector import CoverageEnvelope
from ....storage.codec import StrictJsonCodec

ViewModuleName = Literal["views_task", "views_queue", "views_health", "views_lifecycle", "views_admin"]
Renderer = Callable[[Any, "RenderContext"], str]

_JSON_CODEC: Final[StrictJsonCodec] = StrictJsonCodec(max_depth=64)
_EM_DASH: Final[str] = "\u2014"


class OutputKind(StrEnum):
    """Closed set of 61 structured ``qexp`` CLI output kinds."""

    TASK_LIST = "task-list"
    TASK_PAGE = "task-page"
    TASK_SHOW = "task-show"
    TASK_WATCH = "task-watch"
    TASK_RECOVER_PRELAUNCH = "task-recover-prelaunch"
    DEPENDENCIES = "dependencies"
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
    MOUNT_QUALIFICATION = "mount-qualification"


@dataclass(frozen=True, slots=True)
class RenderContext:
    """Rendering options passed to CLI output renderers."""

    format: Literal["human", "json"] = "human"
    details: bool = False
    color: bool = False
    unicode: bool = True
    terminal_width: int = 120
    is_tty: bool = False
    cwd: Path | None = None
    project_context_implicit: bool = False
    current_command: str = ""
    quiet: bool = False
    project_path: str | None = None
    project_source: str | None = None
    saved_context_path: str | None = None
    local_agent_running: bool | None = None
    local_machine_name: str | None = None


@dataclass(frozen=True, slots=True)
class CliOutput:
    """Canonical finite CLI output envelope independent of rendering mode."""

    kind: OutputKind
    payload: Any
    exit_code: int = 0
    stderr_lines: tuple[str, ...] = ()
    project_header: str | None = None
    project_source: str | None = None
    quiet_lines: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class OutputContract:
    """Binding from one ``OutputKind`` to its lazy view module and renderer function."""

    view_module: ViewModuleName
    renderer_name: str


def _contract(kind: OutputKind, view_module: ViewModuleName) -> OutputContract:
    return OutputContract(
        view_module=view_module,
        renderer_name=f"render_{kind.value.replace('-', '_')}",
    )


def _build_output_contracts() -> Mapping[OutputKind, OutputContract]:
    module_map: dict[OutputKind, ViewModuleName] = {
        OutputKind.TASK_LIST: "views_task",
        OutputKind.TASK_PAGE: "views_task",
        OutputKind.TASK_SHOW: "views_task",
        OutputKind.TASK_WATCH: "views_task",
        OutputKind.TASK_RECOVER_PRELAUNCH: "views_task",
        OutputKind.DEPENDENCIES: "views_task",
        OutputKind.TASK_QUEUE_CONTROL: "views_task",
        OutputKind.SUBMISSION: "views_task",
        OutputKind.TASK_WAIT: "views_task",
        OutputKind.SUMMARY: "views_task",
        OutputKind.HISTORY: "views_task",
        OutputKind.TASK_WHY: "views_task",
        OutputKind.BATCH_MUTATION: "views_task",
        OutputKind.MULTI_WAIT: "views_task",
        OutputKind.QUEUE: "views_queue",
        OutputKind.GROUP_LIST: "views_queue",
        OutputKind.GROUP_SHOW: "views_queue",
        OutputKind.GROUP_STATE_CHANGE: "views_queue",
        OutputKind.GROUP_RETRY: "views_queue",
        OutputKind.GROUP_CANCEL: "views_queue",
        OutputKind.GROUP_WORKER_CHANGE: "views_queue",
        OutputKind.GROUP_MACHINES: "views_queue",
        OutputKind.GROUP_PROGRESS_POLICY: "views_queue",
        OutputKind.MACHINES: "views_health",
        OutputKind.AGENT_OPERATION: "views_health",
        OutputKind.AGENT_STATUS: "views_health",
        OutputKind.AGENT_CONFIG: "views_health",
        OutputKind.AGENT_READINESS: "views_health",
        OutputKind.IDLE_JOB: "views_health",
        OutputKind.SCHEDULER_DIAGNOSTICS: "views_health",
        OutputKind.CPU_LANE: "views_health",
        OutputKind.GPU_POLICY: "views_health",
        OutputKind.MACHINE_IDENTITY_DIAGNOSIS: "views_health",
        OutputKind.STATUS: "views_health",
        OutputKind.MACHINE_SHOW: "views_health",
        OutputKind.AGENT_RESERVATIONS: "views_health",
        OutputKind.MACHINE_STATUS: "views_health",
        OutputKind.MACHINE_DOCTOR: "views_health",
        OutputKind.PROJECT_DOCTOR: "views_health",
        OutputKind.MACHINE_INIT: "views_lifecycle",
        OutputKind.PROJECT_OPERATION: "views_lifecycle",
        OutputKind.PROJECT_REGISTER: "views_lifecycle",
        OutputKind.PROJECT_LIST: "views_lifecycle",
        OutputKind.CONTEXT: "views_lifecycle",
        OutputKind.CONFIG: "views_lifecycle",
        OutputKind.PROJECT_UP: "views_lifecycle",
        OutputKind.PROJECT_DOWN: "views_lifecycle",
        OutputKind.UPGRADE_REGISTRY_STATUS: "views_admin",
        OutputKind.UPGRADE_ADVANCE: "views_admin",
        OutputKind.UPGRADE_PROJECT: "views_admin",
        OutputKind.UPGRADE_REPAIR: "views_admin",
        OutputKind.DOCTOR_VERIFY: "views_admin",
        OutputKind.DOCTOR_REPAIR: "views_admin",
        OutputKind.CLEAN: "views_admin",
        OutputKind.OPERATION: "views_admin",
        OutputKind.TASK_ATTEMPTS: "views_admin",
        OutputKind.TASK_ATTEMPT_SHOW: "views_admin",
        OutputKind.TASK_LOG_READ: "views_admin",
        OutputKind.READY_INSPECT: "views_admin",
        OutputKind.PROJECT_BINDING: "views_admin",
        OutputKind.MOUNT_QUALIFICATION: "views_admin",
    }
    expected = set(OutputKind)
    actual = set(module_map)
    if expected != actual:
        missing = sorted(kind.value for kind in (expected - actual))
        extra = sorted(kind.value for kind in (actual - expected))
        raise RuntimeError(f"OutputKind contract table mismatch (missing={missing}, extra={extra})")
    return MappingProxyType({kind: _contract(kind, mod) for kind, mod in module_map.items()})


OUTPUT_CONTRACTS: Final[Mapping[OutputKind, OutputContract]] = _build_output_contracts()

_CUSTOM_RENDERERS: dict[OutputKind, Renderer] = {}
_LOADED_VIEW_MODULES: dict[str, Any] = {}

_REASON_PHRASES: Final[Mapping[tuple[str, str], str]] = MappingProxyType(
    {
        ("storage", "missing_lock_file"): "Lock file is not initialized yet",
        ("storage", "invalid_utf8"): "Stored record contains invalid UTF-8",
        ("storage", "non_finite_number"): "Stored record contains a non-finite number",
        ("storage", "duplicate_key"): "Stored record contains duplicate keys",
        ("storage", "symlink_rejected"): "Symlink path rejected for safety",
        ("storage", "read_only_violation"): "Write attempted during read-only inspection",
        ("project", "project_root_mismatch"): "Project root does not match the registered path",
        ("project", "unsupported_project_format"): "Unsupported project format (expected format 7)",
        ("project", "schema_version_mismatch"): "Project schema version does not match format 7",
        ("project", "mount_unqualified"): "Shared filesystem mount is not qualified for scheduling",
        ("project", "uncanonical_shared_root"): "Project path is not canonical",
        ("project", "cas_conflict"): "Concurrent project update conflict",
        ("project", "dependency_cycle"): "Task dependency cycle detected",
        ("project", "task_not_found"): "Task not found",
        ("project", "task_cleaned"): "Task records have already been cleaned",
        ("project", "lock_contended"): "Project lock is busy",
        ("projections", "fence_lock_missing"): "Observation fence lock is missing",
        ("projections", "pending_writes"): "Observation index has pending updates",
        ("projections", "vector_changed"): "Project state changed during observation",
        ("projections", "digest_mismatch"): "Observation digest mismatch",
        ("projections", "index_not_ready"): "Observation index is not ready yet",
        ("projections", "index_unavailable"): "Observation index is unavailable",
        ("projections", "cursor_expired"): "Pagination cursor expired",
        ("projections", "budget_exhausted"): "Inspection budget exhausted before completion",
        ("projections", "task_has_live_dependents"): "Task still has active dependent tasks",
        ("machine", "binding_not_found"): "Project is not registered on this machine",
        ("machine", "binding_still_enabled"): "Project is still enabled on this machine",
        ("machine", "gpu_limit_exceeded"): "Requested GPUs exceed this machine's limit",
        ("machine", "gpu_not_visible"): "Requested GPU is not visible on this machine",
        ("machine", "gpu_occupied"): "Requested GPU is currently occupied",
        ("machine", "cpu_capacity_exceeded"): "Requested CPU slots exceed this machine's capacity",
        ("machine", "capacity_uncertain"): "Local capacity could not be verified",
        ("machine", "backpressure_active"): "Local admission backpressure is active",
        ("machine", "census_incomplete"): "Local process census is incomplete",
        ("machine", "census_unavailable"): "Local process census is unavailable",
        ("machine", "identity_corrupt"): "Local machine identity record is corrupt",
        ("machine", "registry_corrupt"): "Local project registry record is corrupt",
        ("machine", "evidence_corrupt"): "Local execution evidence is corrupt",
        ("machine", "evidence_inconsistent"): "Local execution evidence is inconsistent",
        ("machine", "local_not_quiescent"): "Local work is still draining",
        ("machine", "responsibility_active"): "Active local execution record still exists",
        ("machine", "runtime_id_mismatch"): "Machine runtime identity mismatch",
        ("machine", "name_mismatch"): "Machine name does not match local identity",
        ("machine", "duplicate_shared_root"): "Project path is already registered under another entry",
        ("machine", "legacy_idle_layout_detected"): "Unsupported legacy idle job layout detected",
        ("machine", "waiting_for_idle_exit"): "Waiting for idle job to exit",
        ("execution", "host_mismatch"): "Attempt belongs to a different host",
        ("execution", "rebooted_same_host"): "Host rebooted since attempt started",
        ("execution", "process_absent"): "Task process is no longer running",
        ("execution", "process_zombie"): "Task process is a zombie awaiting reap",
        ("execution", "process_reused"): "Process ID was reused by another process",
        ("execution", "probe_unknown"): "Process state could not be verified",
        ("execution", "launch_aborted"): "Task launch aborted before start",
        ("execution", "evidence_corrupt"): "Attempt evidence record is corrupt",
        ("execution", "fail_closed_guardian"): "Task launch stopped by guardian safety check",
        ("agent", "telemetry_partial"): "Agent telemetry is partial",
        ("agent", "telemetry_unavailable"): "Agent telemetry is unavailable",
        ("agent", "progress_evidence_stale"): "Agent progress evidence is stale",
        ("agent", "project_snapshot_overdue"): "Project snapshot update is overdue",
        ("agent", "heartbeat_repeated_failure"): "Agent heartbeat failed repeatedly",
        ("agent", "heartbeat_diagnostic_coverage_loss"): "Agent diagnostic coverage lost",
        ("agent", "responsibility_census_overflow"): "Local responsibility census overflowed",
        ("agent", "idle_lease_unverified"): "Idle job lease could not be verified",
        ("agent", "idle_read_error"): "Could not read idle job state",
        ("agent", "idle_read_timeout"): "Timed out reading idle job state",
        ("agent", "progress_seq_overflow"): "Progress sequence exceeded safe limit",
        ("isolation", "timeout"): "Isolated operation timed out",
        ("isolation", "oneshot_timeout"): "Isolated command timed out",
        ("isolation", "unverified_observation"): "Isolated observation could not be verified",
        ("isolation", "capability_denied"): "Operation capability denied",
        ("isolation", "pool_saturated"): "Worker pool is temporarily full",
        ("isolation", "worker_exited_without_response"): "Worker exited before returning a response",
        ("query", "identity_unreadable"): "Machine identity could not be read",
        ("query", "machine_lock_unavailable"): "Machine lock is unavailable for inspection",
        ("query", "machine_registration_unreadable"): "Machine registration record could not be read",
        ("query", "machines_unreadable"): "Shared machine records could not be read",
        ("query", "schema_unreadable"): "Project schema record could not be read",
        ("query", "concurrent_transition"): "Task changed while reading; retry inspection",
        ("activation", "activation_error"): "Local agent activation failed",
        ("notification", "delivery_failed"): "Notification delivery failed",
        ("notification", "invalid_webhook"): "Notification webhook URL is invalid",
        ("notification", "disabled"): "Notifications are disabled",
        ("cli", "usage_error"): "Invalid command usage",
        ("cli", "no_input"): "Interactive confirmation required but input is disabled",
        ("cli", "ambiguous_target"): "Target matches multiple tasks",
        ("task", "not_found"): "Task not found",
        ("task", "already_terminal"): "Task has already finished",
        ("task", "concurrent_state_drift"): "Task changed concurrently during operation",
        ("gather", "machine_not_eligible"): "Target machine is not eligible for gather",
        ("gather", "slot_occupied"): "Gather slot is already occupied",
        ("submission", "commit_unknown"): "Submission commit outcome could not be confirmed",
        ("submission", "disclosure_interrupted"): "Submission interrupted before confirmation",
    }
)

_NAMESPACE_LABELS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "storage": "Storage",
        "project": "Project",
        "projections": "Observation",
        "machine": "Machine",
        "execution": "Execution",
        "agent": "Agent",
        "isolation": "Isolation",
        "query": "Query",
        "activation": "Activation",
        "notification": "Notification",
        "cli": "CLI",
        "task": "Task",
        "gather": "Gather",
        "submission": "Submission",
    }
)


def format_reason_ref(reason: ReasonRef | None) -> str:
    """Map a namespaced ``ReasonRef`` to concise Tier-1/2 human text."""
    if reason is None:
        return _EM_DASH
    phrase = _REASON_PHRASES.get((reason.namespace, reason.code))
    if phrase is not None:
        return phrase
    label = _NAMESPACE_LABELS.get(reason.namespace, reason.namespace.capitalize())
    human_code = reason.code.replace("_", " ").strip()
    return f"{label}: {human_code}" if human_code else label


def _to_json_value(value: Any, *, seen: set[int]) -> Any:
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, ReasonRef):
        return {"namespace": value.namespace, "code": value.code}
    if isinstance(value, CoverageEnvelope):
        return {
            "state": value.state.value,
            "verdict": value.verdict.value,
            "reason": None
            if value.reason is None
            else {"namespace": value.reason.namespace, "code": value.reason.code},
            "dirty_scope_ids": [scope.value for scope in value.dirty_scope_ids],
            "omitted_count": value.omitted_count,
            "overflow_count": value.overflow_count,
            "full_rescan_required": value.full_rescan_required,
        }
    if isinstance(value, Enum):
        return _to_json_value(value.value, seen=seen)
    if isinstance(value, Mapping):
        obj_id = id(value)
        if obj_id in seen:
            raise ValueError("cyclic reference encountered during JSON serialization")
        seen.add(obj_id)
        try:
            return {str(key): _to_json_value(item, seen=seen) for key, item in value.items()}
        finally:
            seen.discard(obj_id)
    if isinstance(value, (list, tuple)):
        obj_id = id(value)
        if obj_id in seen:
            raise ValueError("cyclic reference encountered during JSON serialization")
        seen.add(obj_id)
        try:
            return [_to_json_value(item, seen=seen) for item in value]
        finally:
            seen.discard(obj_id)
    if isinstance(value, (set, frozenset)):
        items = [_to_json_value(item, seen=seen) for item in value]
        return sorted(items, key=lambda item: _JSON_CODEC.encode_canonical_bytes(item).decode("utf-8"))
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        obj_id = id(value)
        if obj_id in seen:
            raise ValueError("cyclic reference encountered during JSON serialization")
        seen.add(obj_id)
        try:
            return _to_json_value(to_dict(), seen=seen)
        finally:
            seen.discard(obj_id)
    if is_dataclass(value) and not isinstance(value, type):
        obj_id = id(value)
        if obj_id in seen:
            raise ValueError("cyclic reference encountered during JSON serialization")
        seen.add(obj_id)
        try:
            return {
                field_info.name: _to_json_value(getattr(value, field_info.name), seen=seen)
                for field_info in fields(value)
            }
        finally:
            seen.discard(obj_id)
    if hasattr(value, "value") and type(value).__module__.startswith("qqtools."):
        return _to_json_value(value.value, seen=seen)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def serialize_json(payload: Any, *, indent: int | None = 2) -> str:
    """Serialize ``payload`` deterministically using ``storage.codec.StrictJsonCodec``."""
    normalized = _to_json_value(payload, seen=set())
    if indent is None or indent <= 0:
        return _JSON_CODEC.encode_canonical_bytes(normalized, record_type="cli_output").decode("utf-8")
    return _JSON_CODEC.encode_pretty_bytes(normalized, record_type="cli_output").decode("utf-8").rstrip("\n")


def register_renderer(kind: OutputKind, fn: Renderer) -> None:
    """Register or override a renderer for ``kind``."""
    if not isinstance(kind, OutputKind):
        raise TypeError(f"kind must be an OutputKind, got {type(kind).__name__}")
    if not callable(fn):
        raise TypeError(f"renderer for {kind.value!r} must be callable")
    _CUSTOM_RENDERERS[kind] = fn


def _import_view_module(module_name: ViewModuleName) -> Any:
    """Lazily resolve a view module using static relative imports."""
    if module_name == "views_task":
        from . import views_task

        return views_task
    if module_name == "views_queue":
        from . import views_queue

        return views_queue
    if module_name == "views_health":
        from . import views_health

        return views_health
    if module_name == "views_lifecycle":
        from . import views_lifecycle

        return views_lifecycle
    if module_name == "views_admin":
        from . import views_admin

        return views_admin
    raise LookupError(f"Unknown view module {module_name!r}.")


def _load_view_renderer(kind: OutputKind) -> Renderer:
    custom = _CUSTOM_RENDERERS.get(kind)
    if custom is not None:
        return custom
    contract = OUTPUT_CONTRACTS[kind]
    module_name = contract.view_module
    module = _LOADED_VIEW_MODULES.get(module_name)
    if module is None:
        module = _import_view_module(module_name)
        _LOADED_VIEW_MODULES[module_name] = module
    renderer_map = getattr(module, "RENDERERS", None)
    if isinstance(renderer_map, Mapping) and kind in renderer_map:
        renderer = renderer_map[kind]
        if callable(renderer):
            return renderer
    renderer = getattr(module, contract.renderer_name, None)
    if callable(renderer):
        return renderer
    raise RuntimeError(
        f"View module {module_name!r} does not expose renderer {contract.renderer_name!r} for {kind.value!r}"
    )


def _abbreviate_home_path(raw_path: str | Path) -> str:
    text = os.fspath(raw_path)
    norm = os.path.normpath(os.path.expanduser(text))
    home = os.path.normpath(os.path.expanduser("~"))
    if norm == home:
        return "~"
    prefix = home + os.sep
    if norm.startswith(prefix):
        return "~/" + norm[len(prefix) :]
    return norm


def format_project_source_suffix(
    source: str | None,
    *,
    project_root: str | Path | None = None,
    cwd: Path | None = None,
    saved_context_path: str | Path | None = None,
) -> str | None:
    """Format a human-readable provenance suffix for ``Project: <path>`` notices."""
    if not source:
        return None
    if source == "cwd_ancestor":
        if project_root is not None and cwd is not None:
            proj_norm = posixpath.normpath(os.fspath(project_root))
            if proj_norm.endswith("/.qexp"):
                proj_norm = proj_norm[:-6] or "/"
            cwd_norm = posixpath.normpath(os.fspath(cwd))
            if cwd_norm == proj_norm or cwd_norm == posixpath.join(proj_norm, ".qexp"):
                return None
        return "from parent directory"
    if source == "manifest_ancestor":
        return "from manifest directory"
    if source == "environment":
        return "from $QEXP_SHARED_ROOT"
    if source == "saved":
        raw_path = (
            os.fspath(saved_context_path)
            if saved_context_path is not None
            else "~/.qqtools/qexp-machine/cli/saved-context.json"
        )
        return _abbreviate_home_path(raw_path)
    return source


def _serialize_submission_json(payload: Any) -> dict[str, Any]:
    if isinstance(payload, Mapping):
        return dict(payload)
    proj = getattr(payload, "project", None)
    if proj is None:
        project_obj = None
    else:
        raw_root = (
            proj.get("project_root", proj.get("path", ""))
            if isinstance(proj, Mapping)
            else getattr(proj, "project_root", "")
        )
        project_root_str = os.fspath(raw_root) if raw_root else ""
        project_source = proj.get("source") if isinstance(proj, Mapping) else getattr(proj, "source", None)
        project_obj = {
            "path": project_root_str,
            "project_root": project_root_str,
            "source": project_source,
        }
    outcome = getattr(payload, "outcome", None)
    group_name = getattr(payload, "group_name", None)
    group_source = getattr(payload, "group_source", None)
    if group_source is None:
        group_source = "none" if group_name is None else None
    group_obj = {
        "name": group_name,
        "source": group_source,
        "disposition": getattr(payload, "group_disposition", None) if outcome == "committed" else None,
    }
    op_id = getattr(payload, "operation_id", None)
    op_state = getattr(payload, "operation_state", None)
    if op_id is not None and op_state is None:
        if outcome == "committed":
            op_state = "COMMITTED"
        elif outcome == "rejected":
            op_state = "ABORTED"
    op_obj = None if op_id is None else {"id": op_id, "state": op_state}
    return {
        "schema_version": 1,
        "mode": getattr(payload, "mode", None),
        "outcome": outcome,
        "project": project_obj,
        "group": group_obj,
        "operation": op_obj,
        "idempotency_key": getattr(payload, "idempotency_key", None),
        "task_ids": list(getattr(payload, "task_ids", ())) if outcome == "committed" else [],
        "preview": getattr(payload, "preview", None) if outcome == "preview" else None,
        "error": getattr(payload, "error", None),
    }


def render(output: CliOutput, ctx: RenderContext) -> str:
    """Render one ``CliOutput`` according to ``ctx`` (JSON ignores ``ctx.details``)."""
    if not isinstance(output, CliOutput):
        raise TypeError(f"output must be CliOutput, got {type(output).__name__}")
    if not isinstance(output.kind, OutputKind):
        raise TypeError(f"output.kind must be OutputKind, got {type(output.kind).__name__}")
    if not isinstance(ctx, RenderContext):
        raise TypeError(f"ctx must be RenderContext, got {type(ctx).__name__}")
    if ctx.format == "json":
        payload = _serialize_submission_json(output.payload) if output.kind is OutputKind.SUBMISSION else output.payload
        return serialize_json(payload)
    if ctx.format != "human":
        raise ValueError(f"unsupported output format {ctx.format!r}")
    if ctx.quiet:
        return "\n".join(output.quiet_lines)
    renderer = _load_view_renderer(output.kind)
    return renderer(output.payload, ctx)


__all__ = (
    "OUTPUT_CONTRACTS",
    "CliOutput",
    "OutputContract",
    "OutputKind",
    "RenderContext",
    "ViewModuleName",
    "format_project_source_suffix",
    "format_reason_ref",
    "register_renderer",
    "render",
    "serialize_json",
)
