"""Schema-5 shared and machine-local paths."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path


def shared_paths(root: Path) -> dict[str, Path]:
    return _shared_paths(root).copy()


@lru_cache(maxsize=64)
def _shared_paths(root: Path) -> dict[str, Path]:
    return {
        "schema": root / "schema",
        "project": root / "project",
        "lease_policy": root / "project" / "lease-policy.json",
        "writer_capabilities": root / "project" / "writer-capabilities.json",
        "clock_observations": root / "clock-observations",
        "groups": root / "groups-v2",
        "tasks": root / "tasks",
        "attempts": root / "attempts",
        "submissions": root / "operations" / "submissions",
        "availability": root / "operations" / "availability",
        "availability_active": root / "operations" / "availability" / "active",
        "group_control": root / "operations" / "group-control",
        "group_control_active": root / "operations" / "group-control" / "active",
        "cleanup": root / "operations" / "cleanup",
        "cleanup_active": root / "operations" / "cleanup" / "active",
        "upgrade": root / "operations" / "upgrades",
        "upgrade_journal": root / "operations" / "upgrades" / "journal.json",
        "upgrade_pause_intent": root / "operations" / "upgrades" / "pause-intent.json",
        "upgrade_repairs": root / "operations" / "upgrades" / "repairs",
        "ranked_queue_activation": root / "operations" / "upgrades" / "ranked-queue-activation.json",
        "scheduling": root / "scheduling",
        "gathers": root / "scheduling" / "gathers",
        "rank_authority": root / "scheduling" / "rank-authority.json",
        "ready_v3": root / "ready_v3",
        "ready_v3_state": root / "ready_v3" / "state.json",
        "ready_v3_owners": root / "ready_v3" / "owners.json",
        "ready_v3_dirty": root / "ready_v3" / "dirty",
        "ready_v3_owners_dir": root / "ready_v3" / "owners",
        "idempotency": root / "idempotency" / "submissions",
        "claim_archive": root / "claims" / "archive",
        "claim_pending": root / "claims" / "pending",
        "machines": root / "machines",
        "locks": root / "locks",
        "events": root / "events",
        "indexes": root / "indexes",
        "task_dependencies": root / "indexes" / "task-dependencies",
        "task_dependencies_state": root / "indexes" / "task-dependencies" / "state.json",
        "task_dependencies_generations": root / "indexes" / "task-dependencies" / "generations",
        "offer_deadlines": root / "indexes" / "offer-deadlines",
        "offer_deadlines_active": root / "indexes" / "offer-deadlines" / "active",
        "offer_deadline_cursors": root / "indexes" / "offer-deadlines" / "cursors",
        "offer_deadlines_migration": root / "indexes" / "offer-deadlines" / "layout-v1.json",
        "ready": root / "indexes" / "ready",
        "ready_home": root / "indexes" / "ready" / "home",
        "ready_shared": root / "indexes" / "ready" / "shared",
        "ready_catalogs": root / "indexes" / "ready" / "catalogs",
        "ready_reservations": root / "indexes" / "ready" / "reservations",
        "ready_cursors": root / "indexes" / "ready" / "cursors",
        "ready_builds": root / "indexes" / "ready" / "builds",
        "ready_primary": root / "indexes" / "ready" / "primary",
        "ready_group_members": root / "indexes" / "ready" / "group-members",
        "ready_group_member_groups": root / "indexes" / "ready" / "group-members" / "groups",
        "ready_locks": root / "indexes" / "ready" / "locks",
        "logs": root / "logs",
        "notifications": root / "notifications",
    }


def local_paths(root: Path) -> dict[str, Path]:
    return _local_paths(root).copy()


@lru_cache(maxsize=64)
def _local_paths(root: Path) -> dict[str, Path]:
    return {
        "agent": root / "agent",
        "provisional": root / "reservations" / "provisional",
        "active": root / "reservations" / "active",
        "released": root / "reservations" / "released",
        "cpu_policy": root / "cpu-lane" / "policy.json",
        "cpu_provisional": root / "cpu-reservations" / "provisional",
        "cpu_active": root / "cpu-reservations" / "active",
        "cpu_released": root / "cpu-reservations" / "released",
        "processes": root / "processes",
        "registrations": root / "process-registrations",
        "observations": root / "process-observations",
        "launch_intents": root / "launch-intents",
        "wrappers": root / "wrappers",
        "authority_diagnostics": root / "authority-diagnostics",
        "events": root / "events",
        "clock_health": root / "agent" / "clock-health.json",
        "lease_policy_cache": root / "agent" / "lease-policy.json",
        "gpu_policy_observation": root / "agent" / "gpu-policy-observation.json",
        "gpu_policy_warnings": root / "agent" / "gpu-policy-warnings.json",
        "termination_decisions": root / "termination-decisions",
        "maintenance_cursors": root / "maintenance-cursors",
        "locks": root / "locks",
    }


def task_path(root: Path, task_id: str) -> Path:
    return shared_paths(root)["tasks"] / f"{task_id}.json"


def group_path(root: Path, name: str) -> Path:
    from .group_namespace import group_directory

    return group_directory(root) / f"{name}.json"


def attempt_path(root: Path, task_id: str, number: int) -> Path:
    return shared_paths(root)["attempts"] / task_id / f"{number}.json"


def submission_path(root: Path, operation_id: str) -> Path:
    return shared_paths(root)["submissions"] / f"{operation_id}.json"


def ready_state_path(root: Path) -> Path:
    return shared_paths(root)["ready"] / "state.json"


def task_dependency_state_path(root: Path) -> Path:
    """Return the durable reverse-dependency projection state path."""
    return shared_paths(root)["task_dependencies_state"]


def task_dependency_generation_path(root: Path, generation: str) -> Path:
    """Return one generation directory for the reverse-dependency projection."""
    return shared_paths(root)["task_dependencies_generations"] / generation


def task_dependency_record_path(root: Path, generation: str, task_id: str) -> Path:
    """Return the generation-scoped record for one prerequisite Task ID."""
    return task_dependency_generation_path(root, generation) / "records" / f"{task_id}.json"


def idempotency_path(root: Path, digest: str) -> Path:
    return shared_paths(root)["idempotency"] / f"{digest}.json"


def machine_path(root: Path, machine: str) -> Path:
    return shared_paths(root)["machines"] / machine / "machine.json"


def machine_registration_path(root: Path, machine: str) -> Path:
    """Return the project-owned logical-machine registration record path."""
    return shared_paths(root)["machines"] / machine / "registration.json"


def gather_slot_path(root: Path, machine: str) -> Path:
    """Return the derived per-Machine Gather slot lookup path."""
    return shared_paths(root)["gathers"] / f"{machine}.json"


def gather_generation_path(root: Path, machine: str) -> Path:
    """Return the monotonic per-Machine Gather slot generation counter path."""
    return shared_paths(root)["gathers"] / "generations" / f"{machine}.json"


def lock_path(root: Path, kind: str, identifier: str | None = None) -> Path:
    base = shared_paths(root)["locks"]
    if kind == "schema":
        return base / "schema.lock"
    if kind == "dependency":
        if identifier is not None:
            raise ValueError("dependency lock does not accept an identifier.")
        return base / "dependency.lock"
    if kind == "rank_authority":
        if identifier is not None:
            raise ValueError("rank_authority lock does not accept an identifier.")
        return base / "rank_authority.lock"
    if kind == "ready_v3_catalog":
        if identifier is not None:
            raise ValueError("ready_v3_catalog lock does not accept an identifier.")
        return base / "ready_v3_catalog.lock"
    if kind in {"ready_v3_owner", "ready_v3_bucket"}:
        if identifier is None:
            raise ValueError(f"{kind} lock requires an identifier.")
        subdir = "ready_v3_owners" if kind == "ready_v3_owner" else "ready_v3_buckets"
        return base / subdir / f"{identifier}.lock"
    if kind not in {"groups", "tasks", "machines", "gathers", "idempotency"} or identifier is None:
        raise ValueError(
            "kind must be schema, dependency, groups, tasks, machines, gathers, or idempotency with an identifier."
        )
    return base / kind / f"{identifier}.lock"


def attempt_control_lock_path(root: Path, attempt_id: str) -> Path:
    return local_paths(root)["locks"] / "attempt-control" / f"{attempt_id}.lock"


def machine_runtime_paths(root: Path) -> dict[str, Path]:
    root = Path(root).expanduser().resolve()
    return _machine_runtime_paths(root).copy()


@lru_cache(maxsize=64)
def _machine_runtime_paths(root: Path) -> dict[str, Path]:
    project_io_root = root / "project-io-executor-v1"
    return {
        "root": root,
        "locks": root / "locks",
        # Machine lifecycle/configuration records are deliberately separate from
        # the effective binding registry.  The aliases keep callers that use
        # the descriptive names (global_config/current_generation) and the
        # short names (config/generation) on the same durable paths.
        "lifecycle_lock": root / "locks" / "activation.lock",
        "config_lock": root / "locks" / "config.lock",
        "inventory_lock": root / "locks" / "inventory.lock",
        "replacement_lock": root / "locks" / "replacement.lock",
        "scheduler_lock": root / "locks" / "scheduler.lock",
        "registry_lock": root / "locks" / "registry.lock",
        "reservation_lock": root / "locks" / "gpu-reservations.lock",
        "cpu_lane_lock": root / "locks" / "cpu-lane.lock",
        "registry": root / "registry.json",
        "registration_transaction": root / "registration-transaction.json",
        "identity": root / "identity.json",
        "global_config": root / "config.json",
        "config": root / "config.json",
        "inventory": root / "inventory.json",
        "replacement_transaction": root / "replacement-transaction.json",
        "archives": root / "archives",
        "archive": root / "archives",
        "current_generation": root / "current-generation.json",
        "generation_evidence": root / "generations",
        "generations": root / "generations",
        "scheduler": root / "scheduler",
        "cursor": root / "scheduler" / "cursor.json",
        "upgrade_cursor": root / "scheduler" / "upgrade-cursor.json",
        "agent": root / "agent",
        "pid": root / "agent" / "machine-agent.pid",
        "provisional": root / "reservations" / "provisional",
        "active": root / "reservations" / "active",
        "released": root / "reservations" / "released",
        "cpu_policy": root / "cpu-lane" / "policy.json",
        "cpu_provisional": root / "cpu-reservations" / "provisional",
        "cpu_active": root / "cpu-reservations" / "active",
        "cpu_released": root / "cpu-reservations" / "released",
        "projects": root / "projects",
        "upgrades": root / "upgrades",
        "diagnostics": root / "diagnostics",
        "scheduler_diagnostics": root / "diagnostics" / "scheduler-v1",
        "scheduler_diagnostics_metadata": root / "diagnostics" / "scheduler-v1" / "metadata.json",
        "scheduler_diagnostics_summary": root / "diagnostics" / "scheduler-v1" / "summary.json",
        "scheduler_diagnostics_active": root / "diagnostics" / "scheduler-v1" / "active",
        "scheduler_diagnostics_decisions": root / "diagnostics" / "scheduler-v1" / "decisions",
        "scheduler_diagnostics_history": root / "diagnostics" / "scheduler-v1" / "history",
        "scheduler_diagnostics_history_index": (root / "diagnostics" / "scheduler-v1" / "history" / "index.json"),
        "scheduler_diagnostics_history_segments": (root / "diagnostics" / "scheduler-v1" / "history" / "segments"),
        "scheduler_diagnostics_pending": root / "diagnostics" / "scheduler-v1" / "pending",
        "scheduler_diagnostics_lock": root / "locks" / "scheduler-diagnostics.lock",
        "diagnostic_lock": root / "locks" / "agent-diagnostics.lock",
        "diagnostic_instances": root / "diagnostics" / "instances",
        "diagnostic_metadata": root / "diagnostics" / "metadata.json",
        "diagnostic_last_exit": root / "diagnostics" / "last-exit.json",
        "gpu_policy": root / "gpu-policy.json",
        "gpu_policy_observation": root / "agent" / "gpu-policy-observation.json",
        "gpu_policy_warnings": root / "agent" / "gpu-policy-warnings.json",
        "project_io_root": project_io_root,
        "project_io_epoch": project_io_root / "epoch.json",
        "project_io_requests": project_io_root / "requests",
        "project_io_results": project_io_root / "results",
        "project_io_processes": project_io_root / "processes",
        "project_io_resolved": project_io_root / "resolved",
        "project_io_lock": project_io_root / "locks" / "executor.lock",
    }


def machine_project_paths(root: Path, project_id: str) -> dict[str, Path]:
    if not project_id or "/" in project_id or "\\" in project_id or ".." in project_id:
        raise ValueError("project_id is invalid.")
    project_root = machine_runtime_paths(root)["projects"] / project_id
    return {"root": project_root, **local_paths(project_root)}


def shared_log_path(root: Path, task_id: str, attempt_id: str) -> Path:
    return shared_paths(root)["logs"] / task_id / f"{attempt_id}.log"
