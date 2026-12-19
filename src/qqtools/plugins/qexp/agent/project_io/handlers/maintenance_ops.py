"""Project maintenance descriptor and event flush handlers."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from ....events import flush_local_event
from ....layout import load_root_config
from ....runtime.paths import machine_project_paths
from ....runtime.project_activation import recover_pending_activation
from ..fence import MutationFence, claim_binding_is_current
from ..protocol import ProjectIORequest


def _maintenance_descriptor_advance(
    request: ProjectIORequest,
    runtime_root: Path,
    _paths: dict[str, Path],
    fence: MutationFence,
) -> dict[str, Any]:
    """Advance one Project maintenance descriptor through the isolated worker."""
    from ....lifecycle import dispatch_task_lifecycle_hooks_noexcept
    from ....runtime.maintenance import advance_maintenance_work
    from ....runtime.maintenance_hooks import maintenance_hooks
    from ...context import cleanup_capture_roots

    parameters = request.parameters
    cfg = load_root_config(Path(request.canonical_shared_root), parameters["machine_name"])
    cfg = replace(cfg, runtime_root=machine_project_paths(runtime_root, request.project_id)["root"])

    local_identity = {
        "runtime_id": request.runtime_id,
        "registration_generation": request.registration_generation,
    }
    fence.binding_checker = lambda: claim_binding_is_current(request, runtime_root, cfg)
    fence.require_current()
    with (
        fence.scope(cfg.shared_root),
        maintenance_hooks(
            on_lifecycle_event=dispatch_task_lifecycle_hooks_noexcept,
            capture_roots_resolver=cleanup_capture_roots,
        ),
    ):
        recover_pending_activation(cfg.shared_root, request.project_id, require_current=fence.require_current)
        progress = advance_maintenance_work(
            cfg,
            reservation_runtime_root=runtime_root,
            max_scan=1,
            local_identity=local_identity,
        )
    if not progress.get("skip_local_partition_writes") and cfg.runtime_root.is_dir():
        from ....runtime.responsibility_capture import CaptureBusy, cleanup_runtime_guard
        from ...diagnostics import (
            publish_project_maintenance_blockers,
            publish_project_maintenance_blockers_unavailable,
        )

        try:
            with cleanup_runtime_guard(cfg.runtime_root):
                if cfg.runtime_root.is_dir():
                    try:
                        publish_project_maintenance_blockers(
                            runtime_root,
                            request.project_id,
                            cfg.shared_root,
                            progress=progress,
                            local_identity={"machine_name": cfg.machine_name, **local_identity},
                        )
                    except Exception as exc:
                        if cfg.runtime_root.is_dir():
                            try:
                                publish_project_maintenance_blockers_unavailable(
                                    runtime_root,
                                    request.project_id,
                                    error_type=type(exc).__name__,
                                )
                            except Exception:
                                pass
        except (CaptureBusy, FileNotFoundError):
            pass
    maintenance_state = progress.get("maintenance_state")
    if maintenance_state not in {"idle", "waiting", "pending", "running", "completed", "intervention"}:
        raise ValueError("maintenance descriptor returned an invalid state.")
    next_due_at = progress.get("next_due_at") if maintenance_state == "waiting" else None
    more = progress.get("more")
    if more is None:
        # A terminal descriptor may have a due successor in the same Project
        # outbox. Require one bounded confirmation slice before settling the
        # Project instead of treating a missing hint as proof of global idle.
        more = maintenance_state in {"pending", "running", "completed", "intervention"}
    if type(more) is not bool:
        raise ValueError("maintenance descriptor returned an invalid more hint.")
    idle_blocking = progress.get("idle_blocking", maintenance_state == "waiting")
    if type(idle_blocking) is not bool or (idle_blocking and maintenance_state != "waiting"):
        raise ValueError("maintenance descriptor returned an invalid idle blocker.")
    if progress.get("needs_confirmation") and maintenance_state in {"waiting", "idle"}:
        return {"maintenance_state": "pending", "next_due_at": None, "more": True, "idle_blocking": False}
    return {
        "maintenance_state": maintenance_state,
        "next_due_at": next_due_at,
        "more": more,
        "idle_blocking": idle_blocking,
    }


def _maintenance_flush_event(
    request: ProjectIORequest,
    runtime_root: Path,
    _paths: dict[str, Path],
    fence: MutationFence,
) -> dict[str, Any]:
    parameters = request.parameters
    machine_name = parameters["machine_name"]
    cfg = load_root_config(Path(request.canonical_shared_root), machine_name)
    project_runtime_root = machine_project_paths(runtime_root, request.project_id)["root"]
    cfg = replace(cfg, runtime_root=project_runtime_root)

    fence.binding_checker = lambda: claim_binding_is_current(request, runtime_root, cfg)

    def before_shared_write() -> bool:
        fence.check_epoch()
        if not claim_binding_is_current(request, runtime_root, cfg):
            return False
        fence.before_write()
        return True

    with fence.scope(cfg.shared_root):
        return flush_local_event(
            cfg,
            bucket=parameters["bucket"],
            filename=parameters["filename"],
            event_id=parameters["event_id"],
            sha256=parameters["sha256"],
            machine_name=machine_name,
            before_shared_write=before_shared_write,
        )
