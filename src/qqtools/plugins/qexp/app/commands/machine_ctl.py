"""Machine policy, project configuration, and notification control commands."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final, Literal

from ...kernel import (
    ClockProviderKind,
    ConflictError,
    ExpectedRevision,
    ExternalVramPolicy,
    FailClosedError,
    LeasePolicy,
    MachineName,
    PrincipalKind,
    Revision,
    ValidationError,
    VerifiedActor,
    format_utc_seconds,
)
from ...machine import (
    AgentConfig,
    AgentMode,
    BusyLockYield,
    CapacityLedger,
    CpuLanePolicy,
    GpuPolicyError,
    GpuPolicyStore,
    GpuPolicyView,
    IdleJobConfig,
    MachineConfigError,
    MachineConfigStore,
    MachineError,
    MachinePaths,
    ProjectRegistry,
    load_idle_job_config_readonly,
)
from ...project import LaunchHandoffPolicy, ProjectStore
from ...storage import DurableStore, StorageError
from ..notifications import delivery as notif_delivery
from ..notifications import store as notif_store
from ..progress import policy as progress_policy
from .models import UNSET, ConfigUpdateResult, OperationalError, UsageError

ProjectConfigSection = Literal["launch_handoff", "lease", "progress"]
_PROJECT_CONFIG_SECTIONS: Final[frozenset[str]] = frozenset({"launch_handoff", "lease", "progress"})
_NOTIFY_SCOPES: Final[frozenset[str]] = frozenset({"global", "project"})
_IDLE_JOB_USAGE_ERROR_CODES: Final[frozenset[str]] = frozenset(
    {
        "cuda_visible_devices_override",
        "duplicate_gpu_ids",
        "empty_gpu_ids",
        "empty_idle_command",
        "env_split_string_forbidden",
        "idle_command_too_long",
        "invalid_gpu_ids",
        "invalid_idle_command",
        "invalid_idle_command_quoting",
        "invalid_idle_delay_seconds",
        "invalid_idle_job_enabled",
        "invalid_stop_timeout_seconds",
        "invalid_working_directory",
        "multiline_idle_command",
        "shell_env_prefix_forbidden",
        "shell_operator_forbidden",
        "too_many_gpu_ids",
    }
)
_LEASE_FIELDS: Final[tuple[str, ...]] = (
    "ttl_seconds",
    "renew_interval_seconds",
    "max_clock_skew_seconds",
    "clock_observation_max_age_seconds",
    "clock_provider_margin_seconds",
    "renewal_commit_margin_seconds",
    "retry_initial_seconds",
    "retry_max_seconds",
    "retry_jitter_ratio",
    "lease_loss_action",
)


def _utc_now() -> str:
    return format_utc_seconds(datetime.now(timezone.utc))


def _resolve_paths(
    runtime_root: Path | str, *, env: Mapping[str, str] | None = None, allow_volatile_for_test: bool = False
) -> MachinePaths:
    try:
        return MachinePaths.resolve(runtime_root, env=env, allow_volatile_for_test=allow_volatile_for_test)
    except (MachineError, ValidationError) as exc:
        raise OperationalError(f"Invalid machine runtime root: {exc}", code="invalid_runtime_root") from exc


def _unwrap_busy(result: Any, operation: str) -> Any:
    if isinstance(result, BusyLockYield):
        raise OperationalError(
            f"Local lock {result.lock_name!r} is busy during {operation}; retry shortly.",
            code="local_lock_busy",
            reason=result.reason,
        )
    return result


def _expected_rev(value: ExpectedRevision | int | None) -> ExpectedRevision | None:
    if value is None or type(value) is ExpectedRevision:
        return value
    if type(value) is int and value >= 0:
        return ExpectedRevision(Revision(value))
    raise UsageError(f"expected_revision must be a nonnegative int or ExpectedRevision, got {value!r}.")


def _cli_actor(machine_name: MachineName | str | None) -> VerifiedActor:
    resolved = machine_name if type(machine_name) is MachineName else MachineName(machine_name or "local")
    return VerifiedActor.for_principal(PrincipalKind.CLI, machine_name=resolved)


def _lease_dict(policy: LeasePolicy) -> dict[str, Any]:
    out: dict[str, Any] = {name: getattr(policy, name) for name in _LEASE_FIELDS}
    out["clock_provider_priority"] = [provider.value for provider in policy.clock_provider_priority]
    return out


def set_gpu_policy(
    runtime_root: Path | str,
    gpu_ids: Sequence[int] | None,
    *,
    mode: Literal["auto", "explicit"] | None = None,
    expected_revision: ExpectedRevision | int | None = None,
    allow_volatile_for_test: bool = False,
    env: Mapping[str, str] | None = None,
) -> ConfigUpdateResult:
    """Persist machine-local ``gpu-policy.json`` via ``CapacityLedger.set_gpu_policy``."""
    paths = _resolve_paths(runtime_root, env=env, allow_volatile_for_test=allow_volatile_for_test)
    resolved_mode: Literal["auto", "explicit"] = (
        mode if mode is not None else ("auto" if gpu_ids is None else "explicit")
    )
    if (resolved_mode == "auto") != (gpu_ids is None):
        raise UsageError("gpu_ids must be None iff mode='auto'.", code="invalid_gpu_policy")
    try:
        previous, updated = _unwrap_busy(
            CapacityLedger(paths).set_gpu_policy(
                gpu_ids, mode=resolved_mode, expected_revision=_expected_rev(expected_revision)
            ),
            "set_gpu_policy",
        )
    except (GpuPolicyError, ValidationError, StorageError) as exc:
        raise OperationalError(
            f"Failed to update GPU policy: {exc}", code=getattr(exc, "code", "gpu_policy_error")
        ) from exc
    changed = (
        (not previous.exists)
        or previous.mode != updated.mode
        or previous.configured_gpu_ids != updated.configured_gpu_ids
    )
    return ConfigUpdateResult(
        "machine",
        "gpus",
        previous.to_dict() if previous.exists else None,
        updated.to_dict(),
        changed,
        str(paths.gpu_policy_file),
    )


def show_gpu_policy(
    runtime_root: Path | str,
    *,
    allow_volatile_for_test: bool = False,
    env: Mapping[str, str] | None = None,
    discover_fn: Any = None,
) -> GpuPolicyView:
    """Discover inventory and resolve effective read-only GPU policy."""
    paths = _resolve_paths(runtime_root, env=env, allow_volatile_for_test=allow_volatile_for_test)
    reserved = CapacityLedger(paths).observe_readonly().held_gpu_ids
    _, view = GpuPolicyStore(paths, discover_fn=discover_fn, env=env).discover_and_resolve(reserved_gpu_ids=reserved)
    return view


def set_cpu_lane(
    runtime_root: Path | str,
    capacity: int,
    *,
    allow_volatile_for_test: bool = False,
    env: Mapping[str, str] | None = None,
) -> ConfigUpdateResult:
    """Update local CPU lane capacity via ``CapacityLedger.set_cpu_lane_capacity``."""
    paths = _resolve_paths(runtime_root, env=env, allow_volatile_for_test=allow_volatile_for_test)
    ledger = CapacityLedger(paths)
    try:
        previous = ledger.load_cpu_lane_policy()
        updated = _unwrap_busy(ledger.set_cpu_lane_capacity(capacity), "set_cpu_lane")
    except (MachineError, ValidationError) as exc:
        raise OperationalError(f"Failed to set CPU lane capacity: {exc}", code="cpu_policy_error") from exc
    return ConfigUpdateResult(
        "machine",
        "cpus",
        previous.to_dict(),
        updated.to_dict(),
        previous.capacity != updated.capacity,
        str(paths.cpu_policy_file),
    )


def show_cpu_lane(
    runtime_root: Path | str, *, allow_volatile_for_test: bool = False, env: Mapping[str, str] | None = None
) -> CpuLanePolicy:
    """Read local CPU lane capacity policy without writes."""
    return CapacityLedger(
        _resolve_paths(runtime_root, env=env, allow_volatile_for_test=allow_volatile_for_test)
    ).load_cpu_lane_policy()


def set_agent_name(
    runtime_root: Path | str,
    machine_name: MachineName | str,
    *,
    expected_revision: ExpectedRevision | int | None = None,
    allow_volatile_for_test: bool = False,
    env: Mapping[str, str] | None = None,
) -> ConfigUpdateResult:
    """Rename the local machine under ``CONFIG(20) -> REGISTRY(30)``."""
    paths = _resolve_paths(runtime_root, env=env, allow_volatile_for_test=allow_volatile_for_test)
    target = machine_name if type(machine_name) is MachineName else MachineName(machine_name)
    cfg_store = MachineConfigStore(paths)
    previous = cfg_store.load_readonly()
    try:
        updated = _unwrap_busy(
            cfg_store.rename_machine(
                target, registry=ProjectRegistry(paths), expected_revision=_expected_rev(expected_revision)
            ),
            "rename_machine",
        )
    except MachineConfigError as exc:
        raise OperationalError(f"Failed to rename machine: {exc}", code=exc.code, reason=exc.reason) from exc
    return ConfigUpdateResult(
        "machine",
        "agent.machine_name",
        None if previous is None else previous.machine_name.value,
        updated.machine_name.value,
        previous is None or previous.machine_name != updated.machine_name,
        str(paths.config_file),
    )


def set_agent_config(
    runtime_root: Path | str,
    *,
    machine_name: MachineName | str | None = None,
    agent_mode: AgentMode | None = None,
    loop_interval_s: float | None = None,
    external_vram_policy: ExternalVramPolicy | str | None = None,
    external_vram_threshold_mib: int | None = None,
    log_max_bytes: int | None = None,
    expected_revision: ExpectedRevision | int | None = None,
    allow_volatile_for_test: bool = False,
    env: Mapping[str, str] | None = None,
) -> ConfigUpdateResult:
    """Update ``machine_name``, ``agent_mode``, ``loop_interval_s``, external VRAM, or ``log_max_bytes`` atomically."""
    paths = _resolve_paths(runtime_root, env=env, allow_volatile_for_test=allow_volatile_for_test)
    cfg_store = MachineConfigStore(paths)
    current = cfg_store.load_readonly()
    if current is None:
        raise OperationalError(f"Machine runtime at {paths.root} is not initialized.", code="runtime_not_initialized")
    target_name = (
        current.machine_name
        if machine_name is None
        else (machine_name if type(machine_name) is MachineName else MachineName(machine_name))
    )
    eff_policy = (
        current.external_vram_policy
        if external_vram_policy is None
        else (
            external_vram_policy.value if isinstance(external_vram_policy, ExternalVramPolicy) else external_vram_policy
        )
    )
    eff_threshold = (
        current.external_vram_threshold_mib if external_vram_threshold_mib is None else external_vram_threshold_mib
    )
    eff_log_max_bytes = current.log_max_bytes if log_max_bytes is None else log_max_bytes
    eff_expected = ExpectedRevision(current.revision) if expected_revision is None else _expected_rev(expected_revision)
    try:
        candidate = AgentConfig(
            2,
            current.revision,
            target_name,
            current.agent_mode if agent_mode is None else agent_mode,
            current.loop_interval_s if loop_interval_s is None else float(loop_interval_s),
            _utc_now(),
            external_vram_policy=eff_policy,  # type: ignore[arg-type]
            external_vram_threshold_mib=eff_threshold,
            log_max_bytes=eff_log_max_bytes,
        )
        registry = ProjectRegistry(paths) if machine_name is not None else None
        updated = _unwrap_busy(
            cfg_store.save_config(candidate, registry=registry, expected_revision=eff_expected),
            "set_agent_config",
        )
    except MachineConfigError as exc:
        raise OperationalError(f"Failed to update agent config: {exc}", code=exc.code, reason=exc.reason) from exc
    changed = (
        current.machine_name != updated.machine_name
        or current.agent_mode != updated.agent_mode
        or current.loop_interval_s != updated.loop_interval_s
        or current.external_vram_policy != updated.external_vram_policy
        or current.external_vram_threshold_mib != updated.external_vram_threshold_mib
        or current.log_max_bytes != updated.log_max_bytes
    )
    return ConfigUpdateResult(
        "machine", "agent.config", current.to_dict(), updated.to_dict(), changed, str(paths.config_file)
    )


def show_agent_config(
    runtime_root: Path | str, *, allow_volatile_for_test: bool = False, env: Mapping[str, str] | None = None
) -> AgentConfig | None:
    """Read persisted ``config.json`` without writes or lock creation."""
    return MachineConfigStore(
        _resolve_paths(runtime_root, env=env, allow_volatile_for_test=allow_volatile_for_test)
    ).load_readonly()


def set_idle_job_config(
    runtime_root: Path | str,
    *,
    enabled: bool | None = None,
    command: str | None = None,
    gpu_ids: Sequence[int] | None = None,
    idle_delay_seconds: int | float | None = None,
    stop_timeout_seconds: int | float | None = None,
    working_directory: str | None | object = UNSET,
    expected_revision: ExpectedRevision | int | None = None,
    allow_volatile_for_test: bool = False,
    env: Mapping[str, str] | None = None,
) -> ConfigUpdateResult:
    """Persist ``idle-job/config.json`` under Rank 20 with ``on_demand`` mutual exclusion."""
    paths = _resolve_paths(runtime_root, env=env, allow_volatile_for_test=allow_volatile_for_test)
    previous = load_idle_job_config_readonly(paths)
    kwargs: dict[str, Any] = {
        "enabled": enabled,
        "command": command,
        "gpu_ids": gpu_ids,
        "idle_delay_seconds": idle_delay_seconds,
        "stop_timeout_seconds": stop_timeout_seconds,
        "expected_revision": _expected_rev(expected_revision),
    }
    if working_directory is not UNSET:
        kwargs["working_directory"] = working_directory
    try:
        updated = _unwrap_busy(MachineConfigStore(paths).set_idle_job_config(**kwargs), "set_idle_job_config")
    except MachineConfigError as exc:
        if exc.code in _IDLE_JOB_USAGE_ERROR_CODES:
            raise UsageError(str(exc), code=exc.code, reason=exc.reason) from exc
        raise OperationalError(f"Failed to update idle-job config: {exc}", code=exc.code, reason=exc.reason) from exc
    return ConfigUpdateResult(
        "machine",
        "agent.idle_job",
        None if previous is None else previous.to_dict(),
        updated.to_dict(),
        previous is None or previous.to_dict() != updated.to_dict(),
        str(paths.idle_job_config_file),
    )


def show_idle_job_config(
    runtime_root: Path | str, *, allow_volatile_for_test: bool = False, env: Mapping[str, str] | None = None
) -> IdleJobConfig | None:
    """Read persisted ``idle-job/config.json`` without writes or lock creation."""
    return load_idle_job_config_readonly(
        _resolve_paths(runtime_root, env=env, allow_volatile_for_test=allow_volatile_for_test)
    )


def _check_section(section: str) -> ProjectConfigSection:
    if section not in _PROJECT_CONFIG_SECTIONS:
        raise UsageError(
            f"Unknown project config section {section!r}; expected one of {sorted(_PROJECT_CONFIG_SECTIONS)}.",
            code="invalid_config_section",
        )
    return section  # type: ignore[return-value]


def set_project_config(
    shared_root: Path | str,
    section: ProjectConfigSection,
    values: Mapping[str, Any],
    *,
    machine_name: MachineName | str | None = None,
    storage: DurableStore | None = None,
) -> ConfigUpdateResult:
    """Update Format-7 project ``launch_handoff``, ``lease``, or ``progress`` policy under Rank 69."""
    sec = _check_section(section)
    if not isinstance(values, Mapping):
        raise UsageError("values must be a mapping.", code="invalid_config_values")
    store = storage if storage is not None else DurableStore()
    pstore, actor = ProjectStore(shared_root, storage=store), _cli_actor(machine_name)
    try:
        if sec == "launch_handoff":
            cur, saved = pstore.update_launch_handoff_policy(
                lambda cur: LaunchHandoffPolicy(
                    handoff_timeout_seconds=values.get("handoff_timeout_seconds", cur.handoff_timeout_seconds),
                    max_handoff_timeout_seconds=values.get(
                        "max_handoff_timeout_seconds", cur.max_handoff_timeout_seconds
                    ),
                    updated_at=_utc_now(),
                ),
                actor=actor,
            )
            return ConfigUpdateResult(
                "project",
                sec,
                cur.to_dict(),
                saved.to_dict(),
                cur.to_dict() != saved.to_dict(),
                str(pstore.layout.launch_handoff_policy_file),
            )
        if sec == "lease":

            def _merge_lease(cur_lease: LeasePolicy) -> LeasePolicy:
                raw_prio = values.get("clock_provider_priority", cur_lease.clock_provider_priority)
                prio = tuple(p if type(p) is ClockProviderKind else ClockProviderKind(p) for p in raw_prio)
                kwargs = {name: values.get(name, getattr(cur_lease, name)) for name in _LEASE_FIELDS}
                return LeasePolicy(**kwargs, clock_provider_priority=prio)

            cur_lease, saved_lease = pstore.update_lease_policy(_merge_lease, actor=actor)
            return ConfigUpdateResult(
                "project",
                sec,
                _lease_dict(cur_lease),
                _lease_dict(saved_lease),
                cur_lease != saved_lease,
                str(pstore.layout.lease_policy_file),
            )
        cur_prog = progress_policy.show_progress_policy(pstore.layout, store=store)
        saved_prog = progress_policy.set_progress_policy(
            pstore.layout,
            store=store,
            enabled=values.get("enabled"),
            sample_interval_seconds=values.get("sample_interval_seconds"),
            max_payload_bytes=values.get("max_payload_bytes"),
            live_progress_mode=values.get("live_progress_mode"),
        )
        return ConfigUpdateResult(
            "project",
            sec,
            cur_prog.to_dict(),
            saved_prog.to_dict(),
            cur_prog.to_dict() != saved_prog.to_dict(),
            str(pstore.layout.progress_policy_file),
        )
    except (ConflictError, FailClosedError) as exc:
        raise OperationalError(f"Failed to update project {sec} config: {exc}", code=exc.code) from exc
    except ValidationError as exc:
        raise UsageError(str(exc), code=exc.code or "invalid_argument") from exc
    except ValueError as exc:
        raise UsageError(str(exc), code="invalid_argument") from exc
    except StorageError as exc:
        raise OperationalError(f"Failed to update project {sec} config: {exc}", code="project_config_error") from exc


def reset_project_config(
    shared_root: Path | str,
    section: ProjectConfigSection,
    *,
    machine_name: MachineName | str | None = None,
    storage: DurableStore | None = None,
) -> ConfigUpdateResult:
    """Reset one Format-7 project policy section back to defaults under Rank 69."""
    sec = _check_section(section)
    store = storage if storage is not None else DurableStore()
    pstore, actor = ProjectStore(shared_root, storage=store), _cli_actor(machine_name)
    if sec == "launch_handoff":
        cur, saved = pstore.update_launch_handoff_policy(
            lambda _cur: LaunchHandoffPolicy(updated_at=_utc_now()),
            actor=actor,
        )
        return ConfigUpdateResult(
            "project", sec, cur.to_dict(), saved.to_dict(), True, str(pstore.layout.launch_handoff_policy_file)
        )
    if sec == "lease":
        try:
            cur_lease, saved_lease = pstore.update_lease_policy(lambda _cur: LeasePolicy(), actor=actor)
        except (ConflictError, FailClosedError) as exc:
            raise OperationalError(f"Failed to reset project {sec} config: {exc}", code=exc.code) from exc
        except (ValidationError, ValueError, StorageError) as exc:
            raise OperationalError(f"Failed to reset project {sec} config: {exc}", code="project_config_error") from exc
        return ConfigUpdateResult(
            "project",
            sec,
            _lease_dict(cur_lease),
            _lease_dict(saved_lease),
            cur_lease != saved_lease,
            str(pstore.layout.lease_policy_file),
        )
    cur_prog = progress_policy.show_progress_policy(pstore.layout, store=store)
    saved_prog = progress_policy.reset_progress_policy(pstore.layout, store=store)
    return ConfigUpdateResult(
        "project", sec, cur_prog.to_dict(), saved_prog.to_dict(), True, str(pstore.layout.progress_policy_file)
    )


def _check_notify_scope(scope: str, project_id: str | None) -> None:
    if scope not in _NOTIFY_SCOPES:
        raise UsageError(f"Notification scope must be 'global' or 'project', got {scope!r}.", code="invalid_scope")
    if (scope == "project") != (project_id is not None and bool(project_id)):
        raise UsageError("project_id is required iff scope='project'.", code="invalid_project_id")


def _build_feishu_dest(cred_id: str | None, webhook_env: str | None, signing_env: str | None) -> dict[str, Any]:
    signing: str | dict[str, str] = "unsigned" if signing_env is None else {"env": signing_env}
    if cred_id is not None:
        return {"provider": "feishu", "source": "private_file", "credential_id": cred_id, "signing": signing}
    return {"provider": "feishu", "source": "env", "webhook_env": webhook_env, "signing": signing}


def _apply_notify_update(
    runtime_root: Path | str,
    scope: str,
    project_id: str | None,
    mutator: Callable[[dict[str, Any] | None], dict[str, Any] | None],
    *,
    expected_revision: int | None,
    env: Mapping[str, str] | None = None,
    allow_volatile_for_test: bool,
    storage: DurableStore | None,
    error_code: str,
) -> ConfigUpdateResult:
    _check_notify_scope(scope, project_id)
    if expected_revision is not None and (type(expected_revision) is not int or expected_revision < 0):
        raise UsageError(
            f"expected_revision must be a nonnegative int, got {expected_revision!r}.",
            code="invalid_argument",
        )
    paths = _resolve_paths(runtime_root, env=env, allow_volatile_for_test=allow_volatile_for_test)
    try:
        with notif_store.policy_guard(paths.root, store=storage):
            previous = notif_store.load_policy_unlocked(paths.root, scope, project_id, store=storage)
            rev = previous["revision"] if expected_revision is None else expected_revision
            next_override = mutator(None if previous["override"] is None else dict(previous["override"]))
            if next_override is not None:
                try:
                    notif_store.validate_override(next_override)
                except ValueError as exc:
                    raise UsageError(str(exc), code="invalid_argument") from exc
            updated = notif_store.replace_policy_unlocked(
                paths.root, scope, rev, next_override, project_id, store=storage
            )
    except (ValueError, StorageError, notif_store.NotificationPolicyBusyError) as exc:
        raise OperationalError(f"Notification policy update failed: {exc}", code=error_code) from exc
    return ConfigUpdateResult(
        scope,
        "notify",
        previous,
        updated,
        previous["override"] != updated["override"],
        str(notif_store.policy_path(paths.root, scope, project_id)),
    )


def notify_setup(
    runtime_root: Path | str,
    *,
    webhook: str,
    scope: str = "global",
    project_id: str | None = None,
    enabled: bool = True,
    events: str = "all",
    timeout_seconds: float = 5.0,
    include_failure_tail: bool = False,
    signing_env: str | None = None,
    expected_revision: int | None = None,
    env: Mapping[str, str] | None = None,
    allow_volatile_for_test: bool = False,
    storage: DurableStore | None = None,
) -> ConfigUpdateResult:
    """Stage a ``0o600`` private webhook credential and configure the notification policy."""
    _check_notify_scope(scope, project_id)
    try:
        notif_store.validate_webhook(webhook)
    except ValueError as exc:
        raise UsageError(str(exc), code="invalid_webhook_url") from exc
    paths = _resolve_paths(runtime_root, env=env, allow_volatile_for_test=allow_volatile_for_test)
    try:
        cred_id = notif_store.stage_webhook(paths.root, webhook, store=storage)
    except (ValueError, StorageError) as exc:
        raise OperationalError(f"Notification setup failed: {exc}", code="notify_setup_failed") from exc
    override = {
        "enabled": enabled,
        "events": events,
        "timeout_seconds": timeout_seconds,
        "include_failure_tail": include_failure_tail,
        "destination": _build_feishu_dest(cred_id, None, signing_env),
    }
    return _apply_notify_update(
        paths.root,
        scope,
        project_id,
        lambda _cur: override,
        expected_revision=expected_revision,
        env=env,
        allow_volatile_for_test=allow_volatile_for_test,
        storage=storage,
        error_code="notify_setup_failed",
    )


def notify_show(
    runtime_root: Path | str,
    *,
    project_id: str | None = None,
    env: Mapping[str, str] | None = None,
    allow_volatile_for_test: bool = False,
    storage: DurableStore | None = None,
) -> dict[str, Any]:
    """Return resolved notification policy metadata without exposing webhook secrets."""
    paths = _resolve_paths(runtime_root, env=env, allow_volatile_for_test=allow_volatile_for_test)
    return notif_store.resolve_policy(paths.root, project_id, store=storage)


def notify_set(
    runtime_root: Path | str,
    *,
    scope: str = "global",
    project_id: str | None = None,
    enabled: bool | None = None,
    events: str | None = None,
    timeout_seconds: float | None = None,
    include_failure_tail: bool | None = None,
    webhook: str | None = None,
    webhook_env: str | None = None,
    signing_env: str | None = None,
    unsigned: bool = False,
    expected_revision: int | None = None,
    env: Mapping[str, str] | None = None,
    allow_volatile_for_test: bool = False,
    storage: DurableStore | None = None,
) -> ConfigUpdateResult:
    """Update sparse notification override fields under ``LOCAL:70`` CAS protection."""
    _check_notify_scope(scope, project_id)
    if webhook is not None and webhook_env is not None:
        raise UsageError("Specify either webhook or webhook_env, not both.", code="conflicting_webhook_source")
    if signing_env is not None and unsigned:
        raise UsageError("Specify either signing_env or unsigned, not both.", code="conflicting_signing_source")
    paths = _resolve_paths(runtime_root, env=env, allow_volatile_for_test=allow_volatile_for_test)
    cred_id: str | None = None
    if webhook is not None:
        try:
            notif_store.validate_webhook(webhook)
        except ValueError as exc:
            raise UsageError(str(exc), code="invalid_webhook_url") from exc
        try:
            cred_id = notif_store.stage_webhook(paths.root, webhook, store=storage)
        except (ValueError, StorageError) as exc:
            raise OperationalError(f"Notification update failed: {exc}", code="notify_update_failed") from exc

    def _mutate(cur: dict[str, Any] | None) -> dict[str, Any]:
        nxt = {} if cur is None else dict(cur)
        for key, value in (
            ("enabled", enabled),
            ("events", events),
            ("timeout_seconds", timeout_seconds),
            ("include_failure_tail", include_failure_tail),
        ):
            if value is not None:
                nxt[key] = value
        if cred_id is not None or webhook_env is not None:
            nxt["destination"] = _build_feishu_dest(cred_id, webhook_env, None if unsigned else signing_env)
        elif signing_env is not None or unsigned:
            existing_dest = nxt.get("destination")
            if not isinstance(existing_dest, Mapping):
                raise UsageError(
                    "Cannot update signing without an existing destination; configure a webhook first.",
                    code="missing_webhook",
                )
            updated_dest = dict(existing_dest)
            updated_dest["signing"] = "unsigned" if unsigned else {"env": signing_env}
            nxt["destination"] = updated_dest
        return nxt

    return _apply_notify_update(
        paths.root,
        scope,
        project_id,
        _mutate,
        expected_revision=expected_revision,
        env=env,
        allow_volatile_for_test=allow_volatile_for_test,
        storage=storage,
        error_code="notify_update_failed",
    )


def notify_reset(
    runtime_root: Path | str,
    *,
    scope: str = "global",
    project_id: str | None = None,
    expected_revision: int | None = None,
    env: Mapping[str, str] | None = None,
    allow_volatile_for_test: bool = False,
    storage: DurableStore | None = None,
) -> ConfigUpdateResult:
    """Clear a global or project notification override back to defaults."""
    return _apply_notify_update(
        runtime_root,
        scope,
        project_id,
        lambda _cur: None,
        expected_revision=expected_revision,
        env=env,
        allow_volatile_for_test=allow_volatile_for_test,
        storage=storage,
        error_code="notify_update_failed",
    )


def notify_enable(
    runtime_root: Path | str,
    *,
    scope: str = "global",
    project_id: str | None = None,
    expected_revision: int | None = None,
    env: Mapping[str, str] | None = None,
    allow_volatile_for_test: bool = False,
    storage: DurableStore | None = None,
) -> ConfigUpdateResult:
    """Enable notifications for the requested scope."""
    return notify_set(
        runtime_root,
        scope=scope,
        project_id=project_id,
        enabled=True,
        expected_revision=expected_revision,
        env=env,
        allow_volatile_for_test=allow_volatile_for_test,
        storage=storage,
    )


def notify_disable(
    runtime_root: Path | str,
    *,
    scope: str = "global",
    project_id: str | None = None,
    expected_revision: int | None = None,
    env: Mapping[str, str] | None = None,
    allow_volatile_for_test: bool = False,
    storage: DurableStore | None = None,
) -> ConfigUpdateResult:
    """Disable notifications for the requested scope."""
    return notify_set(
        runtime_root,
        scope=scope,
        project_id=project_id,
        enabled=False,
        expected_revision=expected_revision,
        env=env,
        allow_volatile_for_test=allow_volatile_for_test,
        storage=storage,
    )


def notify_test(
    runtime_root: Path | str,
    *,
    project_id: str | None = None,
    shared_root: Path | None = None,
    machine_name: str = "local",
    registry: Mapping[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
    allow_volatile_for_test: bool = False,
    storage: DurableStore | None = None,
) -> dict[str, Any]:
    """Send an explicit test notification without creating automatic dedup claims."""
    paths = _resolve_paths(runtime_root, env=environ, allow_volatile_for_test=allow_volatile_for_test)
    try:
        return notif_delivery.test_send(
            paths.root,
            project_id=project_id,
            shared_root=shared_root,
            machine_name=machine_name,
            registry=registry,
            environ=environ,
            store=storage,
        )
    except Exception as exc:
        raise OperationalError(f"Notification test send failed: {exc}", code="notify_test_failed") from exc


__all__ = (
    "ProjectConfigSection",
    "notify_disable",
    "notify_enable",
    "notify_reset",
    "notify_set",
    "notify_setup",
    "notify_show",
    "notify_test",
    "reset_project_config",
    "set_agent_config",
    "set_agent_name",
    "set_cpu_lane",
    "set_gpu_policy",
    "set_idle_job_config",
    "set_project_config",
    "show_agent_config",
    "show_cpu_lane",
    "show_gpu_policy",
    "show_idle_job_config",
)
