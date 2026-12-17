"""Shared machine agent helpers."""

from __future__ import annotations

import os
import stat
import time
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, ContextManager, Mapping

from ..config_types import MAX_AGENT_VERSION_LENGTH, RootConfig, validate_agent_version
from ..gpu_policy import GpuPolicyView
from ..layout import machine_state_path
from ..machine_config import load_machine_policy
from ..machine_state import publish_machine_snapshots
from ..runtime.authority_scan import iter_evidence_entries
from ..runtime.paths import local_paths, shared_paths
from ..runtime.queue_contracts import working_directory_reason
from ..runtime.records import TaskSpec, utc_now
from ..runtime.resources.reservations import (
    ReservationIdentity,
    ReservationSnapshot,
    reconcile_snapshot,
    reservation_snapshot,
)
from ..runtime.store import atomic_replace, iter_json, read_json, read_json_limited, replace_snapshot_if_changed
from ..runtime.work_budget import diagnostic_increment, diagnostic_span
from .config import load_agent_config
from .context import MachineRuntime, ProjectBinding
from .intake_evidence import _pid_start_time_ticks

if TYPE_CHECKING:
    from ..executor import Executor


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _read_pid(runtime: MachineRuntime) -> int | None:
    path = runtime.paths["pid"]
    try:
        return int(path.read_text(encoding="utf-8").strip()) if path.exists() else None
    except (OSError, ValueError):
        return None


def _unregistered_partition_evidence(runtime: MachineRuntime, registered: frozenset[str]):
    """Yield bounded discovery steps; an orphan JSON record needs reconciliation."""
    directory = runtime.paths["projects"]
    try:
        entries = os.scandir(directory)
    except FileNotFoundError:
        return
    with entries:
        for entry in entries:
            if entry.is_symlink() or not entry.is_dir(follow_symlinks=False):
                raise OSError("machine project partition is not a real directory")
            yield False
            if entry.name not in registered:
                with closing(iter_evidence_entries(Path(entry.path), recursive=True)) as evidence:
                    for path in evidence:
                        yield path


def _observe_unregistered_partitions(runtime: MachineRuntime, bindings, *, continuation_due: bool = False) -> str:
    runtime._partition_evidence = None
    registered = frozenset(binding.project_id for binding in bindings)
    previous = getattr(runtime, "_machine_only_partition_scan", None)
    try:
        metadata = runtime.paths["projects"].stat(follow_symlinks=False)
        if not stat.S_ISDIR(metadata.st_mode):
            raise OSError("machine projects root is not a real directory")
        identity = (metadata.st_dev, metadata.st_ino, metadata.st_mtime_ns)
    except FileNotFoundError:
        identity = None
    except OSError:
        if previous is not None:
            previous[1].close()
        runtime._machine_only_partition_scan = None
        return "blocked"
    key = (registered, identity)
    previous_key = getattr(runtime, "_machine_partition_identity", key)
    runtime._machine_partition_identity = key
    if previous is None or previous[0] != key:
        if previous is not None:
            previous[1].close()
        previous = (key, _unregistered_partition_evidence(runtime, registered))
        runtime._machine_only_partition_scan = previous
    if previous_key != key:
        return "blocked"
    scan = previous[1]
    try:
        # A required continuation needs a complete sweep. Spend spare local
        # inspection time on short, healthy sweeps, before acquiring Project locks.
        finish_by = time.monotonic() + 0.005 if continuation_due else None
        for entry in range(4096 if continuation_due else 64):
            if entry >= 64 and time.monotonic() >= finish_by:
                break
            if path := next(scan):
                relative = path.relative_to(runtime.paths["projects"])
                runtime._partition_evidence = (relative.parts[0], str(Path(*relative.parts[1:])))

                scan.close()
                runtime._machine_only_partition_scan = None
                return "blocked"
    except StopIteration:
        runtime._machine_only_partition_scan = None
        return "clear"
    except OSError:
        scan.close()
        runtime._machine_only_partition_scan = None
        return "blocked"
    return "pending"


def _unregistered_partitions_settled(runtime: MachineRuntime, bindings) -> bool:
    return _observe_unregistered_partitions(runtime, bindings) == "clear"


def _machine_only_recovery_complete(
    runtime: MachineRuntime,
    bindings: list[ProjectBinding] | tuple[ProjectBinding, ...],
    *,
    partition_observation: str | None = None,
) -> bool:
    """Prove local ownership settlement without requiring daemon service lanes to retire."""
    if any(binding.enabled for binding in bindings):
        return False
    if (
        runtime.pending_launch_handoffs
        or runtime.upgrade_discovery_unknown
        or runtime.upgrade_idle_blocked_projects
        or runtime.recovery_enrollment_pending_projects
        or runtime.maintenance_blocks_idle
    ):
        return False
    try:
        executor = getattr(runtime, "project_io_executor", None)
        if executor is not None and executor.status_view().get("envelope") != "healthy":
            return False
        snapshot = reservation_snapshot(runtime.root)
        if snapshot.active or snapshot.provisional:
            return False
        if partition_observation is None:
            partition_observation = _observe_unregistered_partitions(runtime, bindings)
        if partition_observation != "clear":
            return False
        for binding in bindings:
            with closing(runtime.iter_recovery_blockers(binding, should_use_capture=True)) as blockers:
                if next(blockers, None) is not None:
                    return False
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        return False
    return True


def _strict_agent_pid(runtime: MachineRuntime) -> int | None:
    path = runtime.paths["pid"]
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode) or info.st_size >= 32:
        raise ValueError("invalid machine agent PID file")
    value = path.read_bytes().strip()
    if not value.isdigit() or int(value) <= 0:
        raise ValueError("invalid machine agent PID")
    return int(value)


def publication_matches_identity(
    status: Mapping[str, Any], identity: tuple[int, str, int] | None, runtime_id: str | None
) -> bool:
    """Attribute one publication to an independently verified active Agent."""
    return (
        identity is not None
        and isinstance(runtime_id, str)
        and bool(runtime_id)
        and status.get("runtime_id") == runtime_id
        and status.get("state") == "active"
        and isinstance(identity[1], str)
        and bool(identity[1])
        and type(status.get("pid")) is int
        and type(status.get("pid_start_time_ticks")) is int
        and (status["pid"], status.get("instance_id"), status["pid_start_time_ticks"]) == identity
    )


def _active_machine_identity(runtime: MachineRuntime) -> tuple[int, str, int] | None:
    """Return a verified machine-agent identity, never trusting a bare PID file."""
    status_path = runtime.paths["agent"] / "status.json"
    try:
        pid = _strict_agent_pid(runtime)
        if pid is None:
            return None
        status = read_json(status_path).get("machine_agent", {})
        if not isinstance(status, dict):
            return None
        if "runtime_id" in status and status["runtime_id"] != runtime.observe_instance_id():
            return None
    except (AttributeError, OSError, RuntimeError, ValueError):
        return None
    instance_id = status.get("instance_id")
    start_ticks = status.get("pid_start_time_ticks")
    if (
        status.get("state") != "active"
        or type(status.get("pid")) is not int
        or status.get("pid") != pid
        or not isinstance(instance_id, str)
        or not instance_id
        or type(start_ticks) is not int
        or _pid_start_time_ticks(pid) != start_ticks
    ):
        return None
    return pid, instance_id, start_ticks


_MAX_REPAIR_STATUS_BYTES = 64 * 1024
_REPAIR_IDENTITY_FILE = "status-identity.json"


def _status_file_witness(info: os.stat_result) -> list[int]:
    return [info.st_dev, info.st_ino, info.st_ctime_ns, info.st_size]


def _publish_process_status(
    runtime: MachineRuntime,
    *,
    instance_id: str,
    pid: int,
    start_ticks: int,
    waiting_for_first_registration: bool,
    ready_scan_stalls: list[dict[str, Any]] | None = None,
    state: str = "active",
    runtime_id: str | None = None,
    agent_version: str | None = None,
    configured_agent_mode: str | None = None,
    observed_agent_mode: str | None = None,
    policy_revision_requested: int | None = None,
    policy_revision_acknowledged: int | None = None,
    inventory_revision: int | None = None,
    reconciled_project_ids: list[str] | None = None,
    dormant_project_ids: list[str] | None = None,
    started_at: str | None = None,
    ready: bool | None = None,
    stop_reason: str | None = None,
    diagnostic_startup_sequence: int | None = None,
    diagnostic_log_path: str | None = None,
    effective_log_max_bytes: int | None = None,
    capture_mode: str | None = None,
) -> None:
    """Publish live process identity and its process-local registration wait state."""
    validated_agent_version = validate_agent_version(agent_version) if state == "active" else None
    machine_agent: dict[str, Any] = {
        "supports_project_recovery": True,
        "instance_id": instance_id,
        "pid": pid if state == "active" else None,
        "pid_start_time_ticks": start_ticks,
        "state": state,
        "waiting_for_first_registration": waiting_for_first_registration if state == "active" else False,
    }
    optional = {
        "ready_scan_stalls": ready_scan_stalls or None,
        "runtime_id": runtime_id,
        "agent_version": validated_agent_version,
        "configured_agent_mode": configured_agent_mode,
        "observed_agent_mode": observed_agent_mode,
        "policy_revision_requested": policy_revision_requested,
        "policy_revision_acknowledged": policy_revision_acknowledged,
        "inventory_revision": inventory_revision,
        "reconciled_project_ids": reconciled_project_ids,
        "dormant_project_ids": dormant_project_ids or None,
        "started_at": started_at,
        "ready": ready,
        "stop_reason": stop_reason,
        "diagnostic_startup_sequence": diagnostic_startup_sequence,
        "diagnostic_log_path": diagnostic_log_path,
        "effective_log_max_bytes": effective_log_max_bytes,
        "capture_mode": capture_mode,
    }
    machine_agent.update({key: value for key, value in optional.items() if value is not None})
    status_path = runtime.paths["agent"] / "status.json"
    replace_snapshot_if_changed(status_path, {"machine_agent": machine_agent})
    # Large rosters still need a bounded ownership check. Bind the projection
    # to this exact atomic status file so a stopped or replaced agent invalidates it.
    try:
        info = status_path.stat()
        if info.st_size > _MAX_REPAIR_STATUS_BYTES:
            identity = {
                key: machine_agent.get(key)
                for key in ("state", "runtime_id", "instance_id", "pid", "pid_start_time_ticks")
            }
            projection = {"machine_agent": identity, "status_witness": _status_file_witness(info)}
            path = status_path.with_name(_REPAIR_IDENTITY_FILE)
            try:
                if stat.S_ISREG(path.lstat().st_mode) and read_json_limited(path, max_bytes=4096) == projection:
                    return
            except (FileNotFoundError, ValueError):
                pass
            atomic_replace(path, projection)
    except (OSError, ValueError):
        # A later publication retries the advisory projection.
        pass


def _binding_config(runtime: MachineRuntime, binding: ProjectBinding) -> RootConfig:
    """Build the binding's isolated local runtime configuration."""
    cfg = binding.root_config()
    return replace(cfg, runtime_root=runtime.project_paths(binding.project_id)["root"])


def _consume_first_registered_binding(runtime: MachineRuntime) -> bool:
    """Validate one current binding so the process can leave its first-registration wait."""
    try:
        _revision, bindings = runtime.load_registry()
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        return False
    for binding in bindings:
        try:
            if not runtime.binding_write_eligible(binding, renew=True):
                continue
            _binding_config(runtime, binding)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError):
            continue
        return True
    return False


def _record_bad_task_spec(runtime: MachineRuntime, binding: ProjectBinding, task_id: str, spec: TaskSpec) -> None:
    reason = working_directory_reason(spec)
    if reason is None:
        return
    atomic_replace(
        runtime.paths["diagnostics"] / f"bad-task-spec-{binding.project_id}-{task_id}.json",
        {
            "machine_diagnostic": {
                "kind": "bad_task_spec_working_directory",
                "project_id": binding.project_id,
                "task_id": task_id,
                "path": spec.working_directory,
                "reason": reason,
            }
        },
    )


def _publish_project_snapshots(
    readable: dict[str, RootConfig],
    *,
    instance_id: str,
    pid: int | None,
    visible: list[int],
    reservations: list[dict[str, Any]],
    heartbeat_interval_seconds: float = 5.0,
    started_at: str | None = None,
    write_guard: Callable[[str], ContextManager[bool]] | None = None,
    gpu_policy: GpuPolicyView | Mapping[str, object] | None = None,
) -> None:
    """Publish each readable project's view of the shared machine reservation state."""
    reserved = sorted({gpu_id for item in reservations for gpu_id in item.get("gpu_ids", [])})
    started_at = started_at or utc_now()
    for project_id, cfg in readable.items():
        if write_guard is None:
            _publish_project_snapshot(
                cfg,
                instance_id=instance_id,
                pid=pid,
                visible=visible,
                reserved=reserved,
                reservations=reservations,
                project_id=project_id,
                heartbeat_interval_seconds=heartbeat_interval_seconds,
                started_at=started_at,
                gpu_policy=gpu_policy,
            )
            continue
        with write_guard(project_id) as is_eligible:
            if is_eligible:
                _publish_project_snapshot(
                    cfg,
                    instance_id=instance_id,
                    pid=pid,
                    visible=visible,
                    reserved=reserved,
                    reservations=reservations,
                    project_id=project_id,
                    heartbeat_interval_seconds=heartbeat_interval_seconds,
                    started_at=started_at,
                    gpu_policy=gpu_policy,
                )


def _publish_project_snapshot(
    cfg: RootConfig,
    *,
    instance_id: str,
    pid: int | None,
    visible: list[int],
    reserved: list[int],
    reservations: list[dict[str, Any]],
    project_id: str,
    heartbeat_interval_seconds: float,
    started_at: str,
    gpu_policy: GpuPolicyView | Mapping[str, object] | None = None,
) -> None:
    """Publish one project snapshot while the caller holds any required write fence."""
    attempts = [item.get("attempt_id") for item in reservations if item.get("project_id") == project_id]
    project_reservations = [item for item in reservations if item.get("project_id") == project_id]
    agent_path = machine_state_path(cfg, "agent.json")
    idle_since_at = None
    if not reserved:
        idle_since_at = utc_now()
        if agent_path.exists():
            try:
                previous = read_json(agent_path).get("agent", {})
                if previous.get("instance_id") == instance_id and previous.get("observed_state") == "idle":
                    previous_idle_since = previous.get("idle_since_at")
                    if isinstance(previous_idle_since, str):
                        idle_since_at = previous_idle_since
            except (OSError, ValueError):
                pass
    try:
        policy_value = (
            gpu_policy.with_reservations(reserved).to_dict()
            if isinstance(gpu_policy, GpuPolicyView)
            else dict(gpu_policy or {})
        )
        if "external_vram" not in policy_value:
            from .external_vram import load_cached_external_vram, snapshot_external_vram_summary

            machine_root = (
                cfg.runtime_root.parent.parent if cfg.runtime_root.parent.name == "projects" else cfg.runtime_root
            )
            ext_summary = snapshot_external_vram_summary(load_cached_external_vram(machine_root))
            if ext_summary is not None:
                policy_value["external_vram"] = ext_summary
        publish_machine_snapshots(
            cfg,
            instance_id=instance_id,
            pid=pid,
            agent_mode=load_machine_policy(cfg).agent_mode,
            observed_state="active" if reserved else "idle",
            active_attempt_ids=[item for item in attempts if isinstance(item, str)],
            visible_gpu_ids=visible,
            reserved_gpu_ids=reserved,
            reservation_summaries=project_reservations,
            heartbeat_interval_seconds=heartbeat_interval_seconds,
            started_at=started_at,
            idle_since_at=idle_since_at,
            gpu_policy=policy_value,
        )
    except OSError:
        return


def _reconcile_machine_reservations(
    runtime: MachineRuntime,
    readable: dict[str, RootConfig],
) -> ReservationSnapshot:
    """Reconcile a machine-wide snapshot without holding its lock during shared I/O."""
    with diagnostic_span("recovery.reservation_reconciliation"):
        snapshot = reconcile_snapshot(runtime.root)
        diagnostic_increment("recovery.reservations.snapshotted", len(snapshot.active))
        if not snapshot.active:
            return snapshot
        from ..project_maintenance import reconcile_reservation

        revision, bindings = runtime.load_registry_snapshot()
        binding_by_project = {binding.project_id: binding for binding in bindings}
        runtime_id = runtime.observe_instance_id()
        for reservation in snapshot.active:
            project_id = reservation.get("project_id")
            cfg = readable.get(project_id) if isinstance(project_id, str) else None
            binding = binding_by_project.get(project_id) if isinstance(project_id, str) else None
            if cfg is None or binding is None or cfg.shared_root != binding.shared_root:
                diagnostic_increment("recovery.reservations.isolated")
                continue

            def require_current_binding() -> None:
                current_revision, current_bindings = runtime.load_registry_snapshot()
                if (
                    current_revision != revision
                    or binding not in current_bindings
                    or runtime.observe_instance_id() != runtime_id
                    or not runtime.registration_status(binding, runtime_id=runtime_id)["write_eligible"]
                ):
                    raise RuntimeError("reservation reconciliation lost its current binding.")

            try:
                action = reconcile_reservation(
                    cfg,
                    reservation,
                    reservation_runtime_root=runtime.root,
                    runtime_id=runtime_id,
                    before_mutation=require_current_binding,
                )
            except (KeyError, OSError, RuntimeError, ValueError):
                diagnostic_increment("recovery.reservations.errors")
                diagnostic_increment("recovery.reservations.isolated")
                continue
            diagnostic_increment(f"recovery.reservations.{action}")
        trusted = reconcile_snapshot(runtime.root)
        diagnostic_increment("recovery.reservations.trusted", len(trusted.active))
        return trusted


def _recover_starting_reservations(
    runtime: MachineRuntime,
    readable: dict[str, RootConfig],
    reservations: tuple[dict[str, Any], ...],
    executor: Executor,
    *,
    excluded_pending: set[tuple[str, str]] | frozenset[tuple[str, str]] = frozenset(),
    launch_recovered: Callable[[RootConfig, str, Any, str], None] | None = None,
) -> dict[str, list[str]]:
    """Recover starting Attempts from exact active-reservation identities."""
    from ..executor import append_launch_failure_diagnostic, launch_failure_handle, launch_failure_reason
    from ..scheduling.offline_authority import fail_attempt

    resume_fn = globals().get("resume_starting_attempt")
    if resume_fn is None:
        from ..scheduling.offline_authority import resume_starting_attempt as resume_fn

    launched: dict[str, list[str]] = {}
    with diagnostic_span("recovery.starting_attempts"):
        for reservation in reservations:
            try:
                identity = ReservationIdentity.from_record(reservation)
            except ValueError:
                diagnostic_increment("recovery.starting.invalid_reservation")
                continue
            cfg = readable.get(identity.project_id or "")
            if cfg is None or identity.attempt_id is None or identity.fencing_token is None:
                diagnostic_increment("recovery.starting.ineligible_reservation")
                continue
            if (identity.project_id, identity.attempt_id) in excluded_pending:
                diagnostic_increment("recovery.starting.pending_handoff")
                continue
            diagnostic_increment("recovery.starting.checked")
            try:
                attempt = resume_fn(
                    cfg,
                    identity.task_id,
                    reservation_runtime_root=runtime.root,
                    expected_reservation=identity,
                )
            except (KeyError, OSError, RuntimeError, ValueError):
                diagnostic_increment("recovery.starting.errors")
                continue
            if attempt is None:
                continue
            try:
                if launch_recovered is None:
                    executor.launch_attempt(cfg, identity.task_id, attempt)
                else:
                    launch_recovered(cfg, identity.task_id, attempt, identity.project_id or "")
                launched.setdefault(identity.project_id or "", []).append(identity.task_id)
                diagnostic_increment("recovery.starting.launched")
            except Exception as exc:
                diagnostic_increment("recovery.starting.launch_failed")
                append_launch_failure_diagnostic(cfg, identity.task_id, attempt.attempt_id, exc)
                try:
                    did_fail = fail_attempt(
                        cfg,
                        identity.task_id,
                        attempt.attempt_id,
                        attempt.current_fencing_token,
                        launch_failure_reason(exc),
                        should_require_unstarted=True,
                        reservation_runtime_root=runtime.root,
                    )
                except (KeyError, OSError, RuntimeError, ValueError) as compensation_error:
                    diagnostic_increment("recovery.starting.compensation_errors")
                    append_launch_failure_diagnostic(
                        cfg,
                        identity.task_id,
                        attempt.attempt_id,
                        compensation_error,
                    )
                else:
                    handle = launch_failure_handle(exc)
                    if did_fail and handle is not None:
                        try:
                            executor.cleanup_launch(handle)
                        except Exception as cleanup_error:
                            append_launch_failure_diagnostic(
                                cfg,
                                identity.task_id,
                                attempt.attempt_id,
                                cleanup_error,
                            )
    return launched


def __getattr__(name: str) -> Any:
    if name == "resume_starting_attempt":
        from ..scheduling.offline_authority import resume_starting_attempt

        return resume_starting_attempt
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
