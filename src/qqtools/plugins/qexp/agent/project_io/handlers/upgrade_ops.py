"""Upgrade, submission-control, observation, group-service, progress, and recovery handlers."""

from __future__ import annotations

import re
import time
from collections.abc import Mapping
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ....config_types import RootConfig
from ....infrastructure.clock import parse_utc
from ....layout import load_root_config
from ....runtime.admission_factories import PeersMissingCapabilityError, authorize_admin_recovery_context
from ....runtime.paths import machine_project_paths
from ....runtime.store import atomic_replace, authorized_migration_json_io
from ....runtime.upgrade.contracts import PHASES
from ....runtime.upgrade.framework import UPGRADE_STATES
from ...context import MachineRuntime
from ..fence import (
    BindingAuthorityChanged,
    ExecutorEpochFenced,
    MutationFence,
    claim_binding_is_current,
    current_registry_binding,
    registry_binding_is_current,
)
from ..protocol import ProjectIORequest

_UPGRADE_WINDOW_SECONDS = 2.0
_UPGRADE_WINDOW_MAX_CALLS = 8


def _safe_token(value: object) -> bool:
    return (
        isinstance(value, str)
        and value not in {".", ".."}
        and re.fullmatch(r"[A-Za-z0-9._-]{1,128}", value) is not None
    )


def _select_migration(status: Mapping[str, Any]) -> dict[str, Any] | None:
    migrations = status.get("migrations")
    if not isinstance(migrations, list):
        return None
    active = None
    for item in migrations:
        if not isinstance(item, dict) or not all(_safe_token(item.get(key)) for key in ("name", "phase", "state")):
            continue
        if item["phase"] not in PHASES or item["state"] not in UPGRADE_STATES:
            continue
        if item["state"] == "repair_required":
            return item
        if active is None and item["state"] not in {"completed", "idle"}:
            active = item
    return active


def upgrade_blocker_detail(status: Mapping[str, Any]) -> dict[str, Any]:
    migration = _select_migration(status)
    if migration is None or not _safe_token(migration.get("blocker")):
        return {}
    result = {key: migration[key] for key in ("name", "phase", "state", "blocker")}
    detail = migration.get("detail")
    if isinstance(detail, Mapping):
        names = detail.get("blocking_machines", detail.get("machines"))
        if isinstance(names, list):
            result["machines"] = [name for name in names[:3] if _safe_token(name)]
        elif _safe_token(machine := detail.get("machine", detail.get("machine_name"))):
            result["machines"] = [machine]
    return result


def _active_upgrade_migration(status: dict[str, Any]) -> dict[str, Any] | None:
    return next(
        (item for item in status.get("migrations", []) if item.get("state") not in {"completed", "idle"}),
        None,
    )


def _upgrade_deadline_is_due(value: object) -> bool:
    if not isinstance(value, str):
        return value is None
    try:
        return parse_utc(value) <= datetime.now(timezone.utc)
    except (TypeError, ValueError):
        return False


def _can_continue_upgrade(status: dict[str, Any], identity: tuple[str, str]) -> bool:
    invocation = status.get("invocation", {})
    active = _active_upgrade_migration(status)
    return (
        invocation.get("slice_committed") is True
        and invocation.get("contended_lock") is None
        and (invocation.get("meaningful_progress") is True or invocation.get("delta") is not None)
        and (invocation.get("migration"), invocation.get("phase")) == identity
        and status["state"] == "runnable"
        and status.get("pending") is True
        and status.get("can_run") is True
        and active is not None
        and (active.get("name"), active.get("phase")) == identity
        and _upgrade_deadline_is_due(active.get("next_retry_at"))
        and _upgrade_deadline_is_due(active.get("next_probe_at"))
        and _upgrade_deadline_is_due(invocation.get("next_probe_at"))
    )


def _upgrade_next_probe(status: dict[str, Any]) -> str | None:
    """Preserve the latest applicable deadline in the closed worker summary."""
    active = _active_upgrade_migration(status) or {}
    deadlines = (
        status.get("next_probe_at"),
        status.get("invocation", {}).get("next_probe_at"),
        active.get("next_retry_at"),
        active.get("next_probe_at"),
    )
    valid = []
    for value in deadlines:
        if isinstance(value, str):
            try:
                valid.append((parse_utc(value), value))
            except (TypeError, ValueError):
                continue
    return max(valid)[1] if valid else None


def _upgrade_service(
    request: ProjectIORequest,
    runtime_root: Path,
    _paths: dict[str, Path],
    fence: MutationFence,
) -> dict[str, Any]:
    """Use the shared upgrade journal as the sole recovery authority."""
    from ....migration_inspection import RECORD_ERRORS
    from ....project_drain import DRAIN_DIAGNOSTIC, cleanup_pass
    from ....runtime.project_format import UnsupportedFormatError
    from ....runtime.upgrade.framework import (
        DeterministicUpgradeError,
        UpgradeCoordinator,
        pending_upgrade_requires_completion,
        upgrade_blocks_idle_census,
    )
    from ....runtime.upgrade.ranked_queue_activation import activate_ranked_queue

    shared_root = Path(request.canonical_shared_root)
    machine_name = request.parameters["machine_name"]
    try:
        cfg = load_root_config(shared_root, machine_name)
    except UnsupportedFormatError:

        def _bind_recovery_fence(recovery_cfg: Any) -> MutationFence:
            fence.authorize_io = authorized_migration_json_io
            fence.binding_checker = lambda: claim_binding_is_current(request, runtime_root, recovery_cfg)
            return fence

        try:
            recovery_ctx = authorize_admin_recovery_context(
                shared_root=shared_root,
                project_root=shared_root.parent,
                machine_name=machine_name,
                runtime_root=machine_project_paths(runtime_root, request.project_id)["root"],
                expected_project_id=request.project_id,
                fence_builder=_bind_recovery_fence,
                canonical_paths=True,
                check_peer_capabilities=True,
            )
        except PeersMissingCapabilityError as exc:
            return {
                "state": "waiting",
                "pending": True,
                "can_run": False,
                "admission_blocked": True,
                "idle_blocking": True,
                "next_probe_at": None,
                "migration": {
                    "name": "ranked_queue_activation",
                    "phase": "activation",
                    "state": "waiting",
                    "blocker": "peers_missing_ranked_queue_v1",
                    "machines": list(exc.missing_peers[:3]),
                },
            }
        with fence.scope(recovery_ctx.config.shared_root):
            try:
                activate_ranked_queue(recovery_ctx)
            except (RuntimeError, ValueError) as exc:
                if not recovery_ctx.resume_only and "registered peers lack" in str(exc):
                    return {
                        "state": "waiting",
                        "pending": True,
                        "can_run": False,
                        "admission_blocked": True,
                        "idle_blocking": True,
                        "next_probe_at": None,
                        "migration": {
                            "name": "ranked_queue_activation",
                            "phase": "activation",
                            "state": "waiting",
                            "blocker": "peers_missing_ranked_queue_v1",
                        },
                    }
                raise
        cfg = load_root_config(shared_root, machine_name)
    # Authority reads are worker fencing, not migration-owned record I/O.
    fence.authorize_io = authorized_migration_json_io
    fence.binding_checker = lambda: claim_binding_is_current(request, runtime_root, cfg)

    def check_epoch() -> None:
        with authorized_migration_json_io():
            fence.check_epoch()

    binding = current_registry_binding(request, runtime_root)
    if binding is not None:
        runtime = MachineRuntime(runtime_root)
        try:
            cleanup = cleanup_pass(
                runtime,
                binding,
                before_mutation=check_epoch,
                allow_enabled=True,
                registry_revision=request.registry_revision,
            )
        except (ExecutorEpochFenced, BindingAuthorityChanged):
            raise
        except RECORD_ERRORS as exc:
            cleanup = {"errors": [str(exc)]}
        errors = cleanup["errors"]
        warning = errors[0] if errors else cleanup.get("warning")
        retired = cleanup.get("retired", 0)
        if warning or retired:
            diagnostic = runtime.project_paths(binding.project_id)["root"] / DRAIN_DIAGNOSTIC
            check_epoch()
            # A diagnostic write failure must leave upgrade servicing available.
            with suppress(OSError):
                observation = {"request_id": request.request_id, "retired": retired}
                if warning:
                    observation["warning"] = warning[:1024]
                atomic_replace(diagnostic, observation)
    with fence.scope(cfg.shared_root):
        coordinator = UpgradeCoordinator(cfg)
        started_at = time.monotonic()
        try:
            status = coordinator.discover()
        except DeterministicUpgradeError:
            status = coordinator.status()
            if status["state"] != "repair_required":
                raise
        invocation = status.get("invocation", {})
        if (
            status.get("pending")
            and status.get("can_run")
            and invocation.get("contended_lock") is None
            and _upgrade_deadline_is_due(invocation.get("next_probe_at"))
        ):
            status = coordinator.advance()
            invocation = status.get("invocation", {})
            name, phase = invocation.get("migration"), invocation.get("phase")
            identity = (name, phase) if isinstance(name, str) and isinstance(phase, str) else None
            for _ in range(1, _UPGRADE_WINDOW_MAX_CALLS):
                if (
                    identity is None
                    or not _can_continue_upgrade(status, identity)
                    or time.monotonic() - started_at >= _UPGRADE_WINDOW_SECONDS
                ):
                    break
                status = coordinator.advance(continuation=identity)
    exit_blocking = pending_upgrade_requires_completion(status)
    summary = {
        "state": status["state"],
        "pending": bool(status.get("pending")),
        "can_run": bool(status.get("can_run")),
        "admission_blocked": bool(status.get("admission_blocked")) or status["state"] == "inaccessible",
        "idle_blocking": exit_blocking,
        "next_probe_at": _upgrade_next_probe(status),
    }
    census_blocking = upgrade_blocks_idle_census(status)
    if census_blocking != exit_blocking:
        summary["census_blocking"] = census_blocking
    if migration := upgrade_blocker_detail(status):
        summary["migration"] = migration
    return summary


def _submission_control_service(
    request: ProjectIORequest,
    runtime_root: Path,
    _paths: dict[str, Path],
    fence: MutationFence,
) -> dict[str, Any]:
    """Advance one journal-backed proof slice, with no machine-local effects."""
    from ....runtime import submission_control
    from ....runtime.submission_control_maintenance import SubmissionControlMaintenance

    cfg = load_root_config(Path(request.canonical_shared_root), request.parameters["machine_name"])
    fence.binding_checker = lambda: claim_binding_is_current(request, runtime_root, cfg)

    owner = SubmissionControlMaintenance(cfg, continuation=request.parameters["continuation"])
    try:
        with fence.scope(cfg.shared_root):
            result = owner.advance()
            state = submission_control.read_control_state(cfg)
        quiescent = result.get("reason") == "pending_idle" and state is not None and state["state"] == "active"
        progress = result["state"] in {"active", "building"} or result.get("reason") in {
            "pending_scan_complete",
            "pending_entry_skipped",
            "pending_directory_changed",
            "source_checkpointed",
        }
        progress = progress or dict(request.parameters["continuation"]) != owner.continuation
        return {
            "state": result["state"],
            "quiescent": quiescent,
            "reason_code": "idle" if quiescent else "progress" if progress else "blocked",
            "continuation": owner.continuation,
        }
    finally:
        owner.close()


def _observation_service(
    request: ProjectIORequest,
    runtime_root: Path,
    _paths: dict[str, Path],
    fence: MutationFence,
) -> dict[str, Any]:
    """Advance one shared observation slice with all handles closed before return."""
    from ....runtime.observation.maintenance import ObservationMaintenance

    cfg = load_root_config(Path(request.canonical_shared_root), request.parameters["machine_name"])
    fence.binding_checker = lambda: claim_binding_is_current(request, runtime_root, cfg)

    owner = ObservationMaintenance(cfg)
    try:
        with fence.scope(cfg.shared_root):
            result = owner.advance()
        quiescent = result["state"] == "active" and result.get("reason") == "idle"
        has_progress = result["state"] == "building" or result.get("reason") in {
            "garbage_collecting",
            "reclaiming_observation_generation",
        }
        return {
            "state": result["state"],
            "quiescent": quiescent,
            "reason_code": "idle" if quiescent else "progress" if has_progress else "blocked",
        }
    finally:
        owner.close()


def _group_service_request(
    request: ProjectIORequest,
    runtime_root: Path,
    _paths: dict[str, Path],
    fence: MutationFence,
) -> dict[str, Any]:
    from ...group_service_worker import handle_group_service_request

    def before_shared_mutation(cfg: RootConfig) -> None:
        fence.binding_checker = lambda: claim_binding_is_current(request, runtime_root, cfg)
        fence.before_write()

    return handle_group_service_request(
        request,
        runtime_root,
        before_shared_mutation if request.operation_kind == "group_service_advance" else None,
    )


def _progress_projection(
    request: ProjectIORequest,
    runtime_root: Path,
    _paths: dict[str, Path],
    fence: MutationFence,
) -> dict[str, Any]:
    """Resolve shared identity or publish one exact projection; local state is read-only."""
    from qqtools.qexp._progress_protocol import read_advisory_snapshot

    from ....runtime.progress import resolve_progress_binding
    from ....runtime.progress_projection import observe_progress_snapshot, publish_progress_snapshot

    parameters = request.to_dict()["project_io_request"]["parameters"]
    context = dict(parameters["context"])
    cfg = load_root_config(Path(request.canonical_shared_root), parameters["machine_name"])
    project_root = machine_project_paths(runtime_root, request.project_id)["root"]
    directory = (
        "progress-contexts" if context["protocol_version"] == 1 else f"progress-v{context['protocol_version']}-contexts"
    )
    context_path = project_root / directory / f"{context['attempt_id']}.json"

    def context_alive() -> bool:
        try:
            return read_advisory_snapshot(context_path) == context
        except (OSError, ValueError, TypeError, RecursionError):
            return False

    fence.binding_checker = lambda: claim_binding_is_current(request, runtime_root, cfg)
    fence.require_current()
    if not context_alive():
        return {"state": "retired", "binding": None, "snapshot": None}
    projection = parameters["projection"]
    if projection is None:
        result = observe_progress_snapshot(cfg, context, request.registration_generation)
        fence.require_current()
        if not context_alive():
            return {"state": "retired", "binding": None, "snapshot": None}
        return result
    captured_binding = {
        **context,
        "registration_generation": request.registration_generation,
        "fencing_token": projection["fencing_token"],
    }

    def check_progress_binding() -> None:
        if not context_alive():
            raise BindingAuthorityChanged
        current = resolve_progress_binding(cfg, context)
        if current is None or current["fencing_token"] != projection["fencing_token"]:
            raise BindingAuthorityChanged

    fence.before_mark_write = check_progress_binding
    with fence.scope(cfg.shared_root):
        result = publish_progress_snapshot(
            cfg,
            context,
            captured_binding,
            dict(projection),
            context_alive=context_alive,
            before_replace=fence.before_write,
        )
    fence.require_current()
    return result


def _legacy_capture_read(
    request: ProjectIORequest,
    runtime_root: Path,
    _paths: dict[str, Path],
    fence: MutationFence,
) -> dict[str, Any]:
    """Read/discover retained source evidence without any target mutation."""
    from ....runtime.responsibility_source_read import (
        SourceCaptureStale,
        load_source_read_context,
        read_retained_source_locator,
    )
    from ....runtime.responsibility_source_scan import (
        initial_source_scan_cursor,
        scan_retained_source,
        source_scan_cursor,
    )
    from ...recovery_transport import encode_capture_locator

    parameters = dict(request.parameters)
    cfg = load_root_config(Path(request.canonical_shared_root), parameters.pop("machine_name"))
    is_scan = request.operation_kind == "legacy_capture_scan"
    cursor = source_scan_cursor(parameters.pop("cursor")) if is_scan else None
    if is_scan:
        parameters["relative"] = None
    project_root = machine_project_paths(runtime_root, request.project_id)["root"]
    owner = {
        "project_id": request.project_id,
        "shared_root": request.canonical_shared_root,
        "machine_name": request.parameters["machine_name"],
        "owner_root": str(runtime_root),
        "owner_instance": request.runtime_id,
        "registration_generation": request.registration_generation,
    }

    fence.binding_checker = lambda: claim_binding_is_current(request, runtime_root, cfg)
    fence.require_current()
    try:
        context = load_source_read_context(project_root, owner, **parameters)
        if is_scan:
            if context.backfill.get("source_cursor", initial_source_scan_cursor()) != cursor:
                raise SourceCaptureStale("source discovery cursor differs from its local checkpoint")
            scan = scan_retained_source(context, parameters["lane"], cursor)
        else:
            captured = read_retained_source_locator(context, parameters["lane"], parameters["relative"])
        fence.require_current()
        if load_source_read_context(project_root, owner, **parameters) != context:
            raise SourceCaptureStale("retained source context changed during the read")
    except SourceCaptureStale:
        return {"state": "stale", "scan" if is_scan else "locator": None}
    if is_scan:
        return {"state": "observed", "scan": scan}
    return {"state": "observed", "locator": encode_capture_locator(captured)}


def _recovery_request(
    request: ProjectIORequest,
    runtime_root: Path,
    _paths: dict[str, Path],
    fence: MutationFence,
) -> dict[str, Any]:
    from ...recovery_worker import RecoveryWorkerIdentity, handle_recovery_request

    def is_epoch_current() -> bool:
        try:
            fence.check_epoch()
            return True
        except ExecutorEpochFenced:
            return False

    worker_identity = RecoveryWorkerIdentity(
        is_epoch_current=is_epoch_current,
        is_registry_binding_current=lambda: registry_binding_is_current(request, runtime_root),
        is_claim_binding_current=lambda cfg: claim_binding_is_current(request, runtime_root, cfg),
    )
    return handle_recovery_request(request, runtime_root, worker_identity, fence)
