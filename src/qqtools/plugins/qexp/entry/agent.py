"""Isolated Agent daemon process entrypoint.

Installs ``storage.forbid_root_io_guard(..., process_wide=True)`` using a dynamic
lexical predicate over ``ProjectRegistry`` ``shared_root`` paths plus ``.qexp``
components (zero ``lstat``/``stat`` calls on shared roots), wires
``AttemptSupervisor``, sync/responsibility sinks, ``IdleController`` factory, and
credential cleanup under ``ExitStack`` ownership, and forwards ``--available-gpus``.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import posixpath
import secrets
import sys
import threading
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Final

from .. import kernel, machine
from .._pkg import module_path
from ..agent import (
    AgentDaemon,
    AgentDaemonConfig,
    AgentExecutionSyncSink,
    AgentResponsibilitySink,
    BindingContext,
    IdleController,
    LocalCommitLane,
)
from ..app.notifications.cleanup import make_credential_cleanup_hook
from ..execution import AttemptSupervisor, DetachedRunnerLauncher
from ..isolation import BindingKey, PooledWorkerPort
from ..storage import DurableStore, LockHierarchy, StorageError, forbid_root_io_guard, os_env

GUARD_REASON: Final[str] = "agent_forbid_shared_root_io"
_VALID_CAPTURE_MODES: Final[tuple[str, str]] = ("detached", "foreground_managed_only")
_DEFAULT_LOOP_INTERVAL_S: Final[float] = 5.0
_SUPERVISOR_CAPS: Final[kernel.PrincipalCapabilities] = kernel.effective_capabilities(kernel.PrincipalKind.LIVE_AGENT)


def _agent_module_path() -> str:
    if __package__:
        return f"{__package__}.agent"
    if __spec__ is not None and __spec__.name and __spec__.name != "__main__":
        return __spec__.name
    raise RuntimeError("entry/agent.py must be imported or executed as a package module.")


def _normalize_lexical_abs(raw: str | Path) -> str:
    text = os.fspath(raw)
    if not text or "\x00" in text:
        raise kernel.ValidationError("invalid_path", f"Path must be non-empty and NUL-free: {raw!r}.")
    expanded = os.path.expanduser(text)
    if not expanded or "\x00" in expanded:
        raise kernel.ValidationError("invalid_path", f"Expanded path is invalid: {raw!r}.")
    joined = expanded if posixpath.isabs(expanded) else posixpath.join(os.getcwd(), expanded)
    norm = posixpath.normpath(joined)
    return norm[1:] if norm.startswith("//") and not norm.startswith("///") else norm


def _parse_available_gpus(raw: str | None) -> tuple[int, ...] | None:
    if raw is None:
        return None
    stripped = raw.strip()
    return () if not stripped or stripped.lower() == "none" else kernel.parse_gpu_id_list(raw)


def _build_runner_argv(
    *,
    shared_root: Path | str,
    runtime_root: Path | str,
    runtime_id: str,
    project_id: str,
    binding_gen: str,
    acquisition_id: str,
    task_id: str,
    attempt_id: str,
    attempt_number: int,
    fencing_token: int,
    launch_id: str,
    machine_name: str | None = None,
    working_directory: Path | str | None = None,
    python_executable: str | None = None,
    src_root: Path | str | None = None,
) -> tuple[str, ...]:
    pairs: list[tuple[str, str]] = [
        ("--shared-root", os.fspath(shared_root)),
        ("--runtime-root", os.fspath(runtime_root)),
        ("--runtime-id", runtime_id),
        ("--project-id", project_id),
        ("--binding-gen", binding_gen),
        ("--acquisition-id", acquisition_id),
        ("--task-id", task_id),
        ("--attempt-id", attempt_id),
        ("--attempt-number", str(attempt_number)),
        ("--fencing-token", str(fencing_token)),
        ("--launch-id", launch_id),
    ]
    if machine_name is not None:
        pairs.append(("--machine-name", machine_name))
    if working_directory is not None:
        pairs.append(("--working-directory", os.fspath(working_directory)))
    forwarded = [t for k, v in pairs for t in (k, v)]
    exe = sys.executable if python_executable is None else python_executable
    root = Path(__file__).parents[4] if src_root is None else Path(src_root)
    bootstrap = (
        f"import sys; sys.path.insert(0, {os.fspath(root)!r}); "
        f"from {module_path('entry.runner')} import main; raise SystemExit(main())"
    )
    return (exe, "-I", "-c", bootstrap, *forwarded)


def _extract_shared_roots(registry: machine.ProjectRegistry) -> tuple[str, ...]:
    return tuple(_normalize_lexical_abs(b.shared_root) for b in registry.load_snapshot().bindings)


def build_agent_argv(
    runtime_root: str | Path,
    *,
    instance_id: kernel.InstanceId | str | None = None,
    log_path: str | Path | None = None,
    log_max_bytes: int | None = None,
    available_gpus: Sequence[int] | None = None,
    loop_interval_s: float = _DEFAULT_LOOP_INTERVAL_S,
    capture_mode: str = "detached",
    python_executable: str | None = None,
) -> tuple[str, ...]:
    """Build canonical argv invoking this agent entrypoint as ``python -m <pkg>.entry.agent``."""
    interval = kernel.require_finite_float(loop_interval_s, "loop_interval_s", min_value=0.0)
    if interval <= 0.0:
        raise kernel.ValidationError("invalid_loop_interval_s", f"loop_interval_s must be > 0, got {interval!r}.")
    if capture_mode not in _VALID_CAPTURE_MODES:
        raise kernel.ValidationError("invalid_capture_mode", f"Invalid capture_mode: {capture_mode!r}.")
    argv: list[str] = [
        python_executable or sys.executable,
        "-m",
        _agent_module_path(),
        "--machine-runtime-root",
        _normalize_lexical_abs(runtime_root),
        "--loop-interval",
        str(interval),
        "--capture-mode",
        capture_mode,
    ]
    if instance_id is not None:
        validated_id = instance_id if type(instance_id) is kernel.InstanceId else kernel.InstanceId(instance_id)
        argv.extend(("--instance-id", validated_id.value))
    if log_path is not None:
        log_text = os.fspath(log_path)
        if not log_text or "\x00" in log_text:
            raise kernel.ValidationError("invalid_log_path", "log_path must be non-empty and NUL-free.")
        argv.extend(("--log-path", log_text))
    if log_max_bytes is not None:
        kernel.require_strict_int(log_max_bytes, "log_max_bytes", min_value=1)
        argv.extend(("--log-max-bytes", str(log_max_bytes)))
    if available_gpus is not None:
        gpu_ids = kernel.canonical_gpu_ids(available_gpus, allow_empty=True)
        argv.extend(("--available-gpus", ",".join(str(gid) for gid in gpu_ids) if gpu_ids else "none"))
    return tuple(argv)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=_agent_module_path(), description="Run isolated qexp Agent daemon.")
    for flags, kwargs in (
        (("--machine-runtime-root", "--runtime-root"), {"dest": "machine_runtime_root", "default": None}),
        (("--instance-id",), {"default": None}),
        (("--log-path",), {"default": None}),
        (("--log-max-bytes",), {"type": int, "default": None}),
        (("--available-gpus",), {"default": None}),
        (("--loop-interval",), {"type": float, "default": _DEFAULT_LOOP_INTERVAL_S}),
        (("--capture-mode",), {"choices": _VALID_CAPTURE_MODES, "default": "detached"}),
    ):
        parser.add_argument(*flags, **kwargs)
    return parser


def parse_agent_args(argv: Sequence[str] | None = None) -> AgentDaemonConfig:
    """Parse CLI arguments into a validated ``AgentDaemonConfig`` without disk I/O."""
    ns = _build_parser().parse_args(argv)
    raw_root = ns.machine_runtime_root
    if raw_root is None:
        env_root = os.environ.get(machine.MACHINE_RUNTIME_ROOT_ENV)
        raw_root = env_root if isinstance(env_root, str) and env_root.strip() else None
    if raw_root is None:
        raise kernel.ValidationError(
            "missing_runtime_root", f"--machine-runtime-root (or {machine.MACHINE_RUNTIME_ROOT_ENV}) required."
        )
    resolved_root = Path(_normalize_lexical_abs(raw_root))
    resolved_log_path = ns.log_path if ns.log_path is not None else os.fspath(resolved_root / "logs" / "agent.log")
    return AgentDaemonConfig(
        runtime_root=resolved_root,
        loop_interval_s=ns.loop_interval,
        available_gpus=_parse_available_gpus(ns.available_gpus),
        instance_id=None if ns.instance_id is None else kernel.InstanceId(ns.instance_id),
        log_path=resolved_log_path,
        log_max_bytes=ns.log_max_bytes,
        capture_mode=ns.capture_mode,
    )


def build_shared_root_guard_predicate(registry: machine.ProjectRegistry) -> Callable[[Path], bool]:
    """Build a zero-shared-``lstat`` lexical predicate blocking ``.qexp`` and registered shared roots."""
    state_lock, tls = threading.Lock(), threading.local()
    cached_roots = _extract_shared_roots(registry)
    registry_file_norm = _normalize_lexical_abs(registry.paths.projects_registry_file)

    def _current_roots(candidate_norm: str) -> tuple[str, ...]:
        nonlocal cached_roots
        if getattr(tls, "active", False) or candidate_norm == registry_file_norm:
            return cached_roots
        with state_lock:
            if getattr(tls, "active", False):
                return cached_roots
            tls.active = True
            try:
                cached_roots = _extract_shared_roots(registry)
            finally:
                tls.active = False
            return cached_roots

    def _is_forbidden(candidate: Path) -> bool:
        if ".qexp" in candidate.parts:
            return True
        norm = _normalize_lexical_abs(candidate)
        if norm.endswith("/.qexp") or "/.qexp/" in norm:
            return True
        return any(norm == root or norm.startswith(f"{root}/") for root in _current_roots(norm))

    return _is_forbidden


def _assemble_into_stack(
    config: AgentDaemonConfig,
    stack: contextlib.ExitStack,
    *,
    paths: machine.MachinePaths | None = None,
    registry: machine.ProjectRegistry | None = None,
) -> AgentDaemon:
    if type(config) is not AgentDaemonConfig:
        raise kernel.ValidationError("invalid_daemon_config", "config must be AgentDaemonConfig.")
    machine_paths = machine.MachinePaths(config.runtime_root) if paths is None else paths
    identity = machine.MachineIdentity(machine_paths)
    identity_record = identity.load_readonly()
    if identity_record is None:
        raise machine.MachineIdentityError(
            "machine_identity_missing", f"Machine identity file is missing: {machine_paths.identity_file}"
        )
    config_store = machine.MachineConfigStore(machine_paths)
    project_registry = machine.ProjectRegistry(machine_paths) if registry is None else registry
    capacity = machine.CapacityLedger(machine_paths)
    instance_id = config.instance_id or kernel.InstanceId(secrets.token_hex(16))
    effective_config = replace(
        config,
        instance_id=instance_id,
        periodic_hooks=(*config.periodic_hooks, make_credential_cleanup_hook(machine_paths.root)),
    )
    launcher = DetachedRunnerLauncher()
    stack.callback(launcher.close)
    port = PooledWorkerPort(
        runtime_root=machine_paths.root, runtime_id=identity_record.runtime_id, owner_instance_id=instance_id
    )
    stack.callback(port.close)
    commit_lane = LocalCommitLane(capacity, slow_threshold_s=config.local_commit_slow_threshold_s)
    stack.callback(commit_lane.stop, join_timeout_s=config.local_commit_stop_timeout_s)

    def _resolve_binding_ctx(project_id: kernel.ProjectId) -> BindingContext:
        snap = project_registry.load_snapshot()
        for binding in snap.bindings:
            if binding.project_id == project_id:
                key = BindingKey(identity_record.runtime_id, binding.project_id, binding.binding_generation)
                return BindingContext(key, binding.shared_root, snap.revision, binding.enabled)
        raise machine.RegistryError("project_not_found", f"No binding for {project_id.value!r}.")

    def _resolve_binding_key(project_id: kernel.ProjectId) -> BindingKey | None:
        for binding in project_registry.load_snapshot().bindings:
            if binding.project_id == project_id:
                return BindingKey(identity_record.runtime_id, binding.project_id, binding.binding_generation)
        return None

    sync_sink = AgentExecutionSyncSink(port, binding_resolver=_resolve_binding_ctx)
    resp_sink = AgentResponsibilitySink(
        capacity,
        commit_lane,
        owner_instance_id=instance_id,
        executor_epoch=port.current_epoch or kernel.Epoch(1),
        registry_revision=project_registry.load_snapshot().revision,
        binding_resolver=_resolve_binding_key,
    )
    supervisor = AttemptSupervisor(
        machine_root=machine_paths.root,
        instance_id=instance_id,
        capabilities=_SUPERVISOR_CAPS,
        responsibilities=resp_sink,
        sync_sink=sync_sink,
        launcher=launcher,
        locks=LockHierarchy(),
        storage=DurableStore(),
        release_offer_fn=lambda acq, rev, expected: capacity.release_unprepared_offer(
            acq, rev, capabilities=_SUPERVISOR_CAPS, expected=expected, blocking=False
        ),
    )

    def _idle_controller_factory(startup_seq: int, lane: LocalCommitLane) -> IdleController:
        # Run under held Rank 10 (10 -> 40) so CapacityLedger.read_census() reports census_complete=True.
        capacity.run_cold_start_census(blocking=True)
        scope = os_env.current_process_scope()
        proc_obs = os_env.observe_process_identity(os.getpid())
        if proc_obs.state != "present" or proc_obs.stat is None:
            raise kernel.ValidationError("process_identity_unavailable", str(proc_obs.reason))
        agent_cfg = config_store.load_readonly()
        return IdleController(
            machine_paths,
            capacity,
            lane,
            runtime_id=identity_record.runtime_id,
            instance_id=instance_id,
            executor_epoch=port.current_epoch or kernel.Epoch(1),
            registry_revision=project_registry.load_snapshot().revision,
            host_id=kernel.HostId(scope.host_id),
            boot_id=kernel.BootId(scope.boot_id),
            pid_ns=scope.pid_ns_inode,
            pid=proc_obs.stat.pid,
            start_ticks=proc_obs.stat.start_time_ticks,
            startup_sequence=startup_seq,
            handoff_check=launcher.handoff_membership_snapshot,
            agent_mode=agent_cfg.agent_mode if agent_cfg is not None else "on_demand",
            agent_config_revision=agent_cfg.revision if agent_cfg is not None else kernel.Revision(0),
            capabilities=kernel.PrincipalCapabilities.MUTATE_CAPACITY,
        )

    from ..agent.progress_mailbox import LiveAttemptRef

    def _load_live_attempts() -> tuple[LiveAttemptRef, ...]:
        return tuple(
            LiveAttemptRef(project_id=pid, task_id=tid, attempt_id=aid, fencing_token=ftok)
            for pid, tid, aid, ftok in supervisor.live_attempt_identities()
        )

    return AgentDaemon(
        effective_config,
        paths=machine_paths,
        identity=identity,
        config_store=config_store,
        registry=project_registry,
        lifecycle_store=machine.AgentLifecycleStore(machine_paths),
        capacity=capacity,
        gpu_policy_store=machine.GpuPolicyStore(machine_paths),
        external_vram=machine.ExternalVramObserver(machine_paths, config_store, capacity),
        port=port,
        supervisor=supervisor,
        launcher=launcher,
        commit_lane=commit_lane,
        execution_sync_sink=sync_sink,
        responsibility_sink=resp_sink,
        idle_controller_factory=_idle_controller_factory,
        live_attempts_loader=_load_live_attempts,
        runner_argv_builder=_build_runner_argv,
    )


@contextlib.contextmanager
def managed_agent_daemon(
    config: AgentDaemonConfig,
    *,
    paths: machine.MachinePaths | None = None,
    registry: machine.ProjectRegistry | None = None,
) -> Iterator[AgentDaemon]:
    """Assemble ``AgentDaemon`` with ``ExitStack``-owned launcher, worker pool, and commit lane."""
    with contextlib.ExitStack() as stack:
        yield _assemble_into_stack(config, stack, paths=paths, registry=registry)


def main(argv: Sequence[str] | None = None) -> int:
    """Install ``forbid_root_io_guard(process_wide=True)``, run ``AgentDaemon``, and clean up."""
    try:
        config = parse_agent_args(argv)
    except kernel.ValidationError as exc:
        sys.stderr.write(f"qexp-agent error: {exc.message}\n")
        return 2
    except SystemExit as exc:
        return exc.code if type(exc.code) is int else 2
    try:
        paths = machine.MachinePaths(config.runtime_root)
        registry = machine.ProjectRegistry(paths)
        with forbid_root_io_guard(build_shared_root_guard_predicate(registry), reason=GUARD_REASON, process_wide=True):
            with managed_agent_daemon(config, paths=paths, registry=registry) as daemon:
                result = daemon.run_forever()
    except (kernel.ValidationError, machine.MachineError, StorageError, OSError) as exc:
        sys.stderr.write(f"qexp-agent error: {exc}\n")
        return 1
    if result.admitted and result.primary_exception is None:
        return 0
    sys.stderr.write(f"qexp-agent failed: {result.primary_exception or result.stop_reason or 'agent_failed'}\n")
    return 1


__all__ = (
    "GUARD_REASON",
    "build_agent_argv",
    "build_shared_root_guard_predicate",
    "main",
    "managed_agent_daemon",
    "parse_agent_args",
)


if __name__ == "__main__":
    raise SystemExit(main())
