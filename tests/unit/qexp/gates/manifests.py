"""Self-contained architecture and lock-rank manifests for qexp_v2 static gates.

This module intentionally holds authoritative test data directly so static gates
never read Git-ignored planning documents.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

# ---------------------------------------------------------------------------
# Global 5-layer, 9-subsystem (+ entry) strict DAG
# ---------------------------------------------------------------------------

SUBSYSTEM_LAYERS: dict[str, int] = {
    "kernel": 0,
    "storage": 0,
    "project": 1,
    "machine": 1,
    "isolation": 1,
    "projections": 2,
    "execution": 2,
    "agent": 3,
    "app": 4,
    "entry": 4,
}

GLOBAL_LAYER_PERMITTED_IMPORTS: dict[str, frozenset[str]] = {
    "kernel": frozenset({"kernel"}),
    "storage": frozenset({"storage"}),
    "project": frozenset({"project", "kernel", "storage"}),
    "machine": frozenset({"machine", "kernel", "storage"}),
    "isolation": frozenset({"isolation", "kernel", "storage"}),
    "projections": frozenset({"projections", "kernel", "storage", "project"}),
    "execution": frozenset({"execution", "kernel", "storage", "machine"}),
    "agent": frozenset({"agent", "kernel", "storage", "machine", "isolation", "execution"}),
    "app": frozenset(
        {"app", "kernel", "storage", "project", "machine", "isolation", "projections", "execution", "agent"}
    ),
    "entry": frozenset(
        {"entry", "kernel", "storage", "project", "machine", "isolation", "projections", "execution", "agent", "app"}
    ),
}

# ---------------------------------------------------------------------------
# L0 kernel/ internal 6-layer DAG and purity rules
# ---------------------------------------------------------------------------

KERNEL_INTERNAL_LAYERS: dict[str, int] = {
    "errors": 0,
    "ids": 1,
    "algebra": 2,
    "capabilities": 2,
    "clock": 2,
    "budget": 3,
    "models": 3,
    "policies": 4,
    "__init__": 5,
}

KERNEL_INTERNAL_PERMITTED_IMPORTS: dict[str, frozenset[str]] = {
    "errors": frozenset(),
    "ids": frozenset({"errors"}),
    "algebra": frozenset({"errors", "ids"}),
    "capabilities": frozenset({"errors", "ids"}),
    "clock": frozenset({"errors", "ids"}),
    "budget": frozenset({"errors", "ids", "algebra"}),
    "models": frozenset({"errors", "ids", "algebra", "clock"}),
    "policies": frozenset({"errors", "ids", "models"}),
    "__init__": frozenset({"errors", "ids", "algebra", "capabilities", "clock", "budget", "models", "policies"}),
}

KERNEL_STDLIB_WHITELIST: frozenset[str] = frozenset(
    {
        "collections.abc",
        "contextlib",
        "dataclasses",
        "datetime",
        "enum",
        "hashlib",
        "math",
        "re",
        "types",
        "typing",
        "unicodedata",
        "uuid",
    }
)

KERNEL_FORBIDDEN_IMPORTS: frozenset[str] = frozenset(
    {
        "os",
        "sys",
        "io",
        "json",
        "pathlib",
        "time",
        "random",
        "secrets",
        "subprocess",
        "socket",
        "ctypes",
        "threading",
        "multiprocessing",
        "fcntl",
        "select",
        "signal",
        "shutil",
        "tempfile",
        "logging",
        "contextvars",
        "copy",
    }
)

KERNEL_FORBIDDEN_CALLS: frozenset[str] = frozenset(
    {
        "datetime.now",
        "datetime.utcnow",
        "datetime.today",
        "uuid.uuid1",
        "uuid.uuid2",
        "uuid.uuid3",
        "uuid.uuid4",
        "uuid.uuid5",
        "uuid.uuid6",
        "uuid.uuid7",
        "uuid.uuid8",
        "open",
        "print",
    }
)

KERNEL_REJECTED_SYMBOLS: frozenset[str] = frozenset(
    {
        "StableReasonCode",
        "OBSERVATION_SHARD_COUNT",
        "would_create_cycle",
        "route_resolution",
        "classify_lane_health",
        "evaluate_idle_go",
        "CoverageProof",
        "QuiescenceProof",
    }
)

# ---------------------------------------------------------------------------
# L0 storage/ internal 6-layer DAG and forbidden patterns
# ---------------------------------------------------------------------------

STORAGE_INTERNAL_LAYERS: dict[str, int] = {
    "errors": 0,
    "codec": 1,
    "store": 2,
    "blobs": 3,
    "locks": 3,
    "os_env": 4,
    "cas_cell": 4,
    "journal": 4,
    "mount_qual": 5,
    "__init__": 6,
}

STORAGE_INTERNAL_PERMITTED_IMPORTS: dict[str, frozenset[str]] = {
    "errors": frozenset(),
    "codec": frozenset({"errors"}),
    "store": frozenset({"errors", "codec"}),
    "blobs": frozenset({"errors", "codec", "store"}),
    "locks": frozenset({"errors", "store"}),
    "os_env": frozenset({"errors", "store", "locks"}),
    "cas_cell": frozenset({"errors", "codec", "store", "locks"}),
    "journal": frozenset({"errors", "codec", "store", "locks", "blobs"}),
    "mount_qual": frozenset({"errors", "codec", "store", "locks", "cas_cell", "os_env"}),
    "__init__": frozenset(
        {"errors", "codec", "store", "blobs", "locks", "os_env", "cas_cell", "journal", "mount_qual"}
    ),
}

STORAGE_FORBIDDEN_PATTERNS: frozenset[str] = frozenset(
    {
        "ctypes._Dirent",
        "seekdir",
        "telldir",
    }
)

# ---------------------------------------------------------------------------
# Incremental landing registries (updated as cards land)
# ---------------------------------------------------------------------------

LANDED_SUBSYSTEMS: frozenset[str] = frozenset(
    {"kernel", "storage", "project", "isolation", "machine", "projections", "execution", "agent", "app", "entry"}
)
LANDED_FILES: frozenset[str] = frozenset(
    {
        "__init__.py",
        "_pkg.py",
        "agent/__init__.py",
        "agent/daemon.py",
        "agent/dispatch.py",
        "agent/idle_controller.py",
        "agent/local_lanes.py",
        "agent/local_probes.py",
        "agent/progress_mailbox.py",
        "agent/reactor.py",
        "agent/state.py",
        "agent/sync_adapter.py",
        "agent/telemetry/__init__.py",
        "agent/telemetry/faults.py",
        "agent/telemetry/health.py",
        "agent/telemetry/instance.py",
        "agent/working_set.py",
        "app/__init__.py",
        "app/cli/__init__.py",
        "app/cli/activity.py",
        "app/cli/completion.py",
        "app/cli/dispatch.py",
        "app/cli/handlers_everyday.py",
        "app/cli/handlers_mgmt_admin.py",
        "app/cli/io_ux.py",
        "app/cli/output/__init__.py",
        "app/cli/output/components.py",
        "app/cli/output/hints.py",
        "app/cli/output/registry.py",
        "app/cli/output/views_admin.py",
        "app/cli/output/views_health.py",
        "app/cli/output/views_lifecycle.py",
        "app/cli/output/views_queue.py",
        "app/cli/output/views_task.py",
        "app/cli/parser.py",
        "app/cli/spec.py",
        "app/cli/watch.py",
        "app/commands/__init__.py",
        "app/commands/activation.py",
        "app/commands/admin_ops.py",
        "app/commands/context.py",
        "app/commands/group_ops.py",
        "app/commands/machine_ctl.py",
        "app/commands/manifest.py",
        "app/commands/models.py",
        "app/commands/setup_lifecycle.py",
        "app/commands/submission.py",
        "app/commands/task_ops.py",
        "app/commands/wait_logs.py",
        "app/formatting.py",
        "app/notifications/__init__.py",
        "app/notifications/cleanup.py",
        "app/notifications/delivery.py",
        "app/notifications/feishu.py",
        "app/notifications/models.py",
        "app/notifications/store.py",
        "app/progress/__init__.py",
        "app/progress/format.py",
        "app/progress/policy.py",
        "app/progress/projector.py",
        "app/progress/pull_log.py",
        "app/progress/reader.py",
        "app/project_path.py",
        "app/queries/__init__.py",
        "app/queries/_task_io.py",
        "app/queries/agent_health.py",
        "app/queries/doctor.py",
        "app/queries/facade.py",
        "app/queries/groups.py",
        "app/queries/models.py",
        "app/queries/queue.py",
        "app/queries/summary.py",
        "app/queries/tasks.py",
        "entry/__init__.py",
        "entry/agent.py",
        "entry/cli.py",
        "entry/runner.py",
        "entry/worker.py",
        "execution/__init__.py",
        "execution/cleanup.py",
        "execution/env.py",
        "execution/errors.py",
        "execution/evidence.py",
        "execution/guardian.py",
        "execution/idle_guardian.py",
        "execution/launch_gate.py",
        "execution/launcher.py",
        "execution/ports.py",
        "execution/process_probe.py",
        "execution/proofs.py",
        "execution/reconciliation.py",
        "execution/runner.py",
        "execution/runner_port.py",
        "execution/supervisor.py",
        "execution/termination.py",
        "isolation/__init__.py",
        "isolation/_epoch_io.py",
        "isolation/arbiter.py",
        "isolation/codec.py",
        "isolation/contracts.py",
        "isolation/oneshot.py",
        "isolation/pool.py",
        "isolation/sandbox.py",
        "isolation/send_gate.py",
        "isolation/worker.py",
        "kernel/__init__.py",
        "kernel/algebra.py",
        "kernel/budget.py",
        "kernel/capabilities.py",
        "kernel/clock.py",
        "kernel/errors.py",
        "kernel/ids.py",
        "kernel/models.py",
        "kernel/policies.py",
        "machine/__init__.py",
        "machine/capacity.py",
        "machine/config.py",
        "machine/errors.py",
        "machine/external_vram.py",
        "machine/gpu_policy.py",
        "machine/identity.py",
        "machine/idle_config.py",
        "machine/lifecycle.py",
        "machine/paths.py",
        "machine/recovery.py",
        "machine/registry.py",
        "machine/replacement.py",
        "machine/responsibilities.py",
        "project/__init__.py",
        "project/_common.py",
        "project/_group_control_cancel.py",
        "project/_group_control_scan.py",
        "project/_group_control_tx.py",
        "project/_group_control_types.py",
        "project/_group_control_worker_removal.py",
        "project/blobs.py",
        "project/cleanup.py",
        "project/config.py",
        "project/dependency_graph.py",
        "project/events.py",
        "project/execution_claim.py",
        "project/execution_lifecycle.py",
        "project/format.py",
        "project/gather.py",
        "project/group_cell.py",
        "project/group_control.py",
        "project/layout.py",
        "project/lease.py",
        "project/locks.py",
        "project/machine_snapshot.py",
        "project/obligations.py",
        "project/queue_controls.py",
        "project/rank_authority.py",
        "project/reconcile.py",
        "project/registration.py",
        "project/scope_fence.py",
        "project/store.py",
        "project/submission.py",
        "project/submission_pages.py",
        "project/task_cell.py",
        "project/task_env.py",
        "project/task_naming.py",
        "project/tx.py",
        "projections/__init__.py",
        "projections/coverage/__init__.py",
        "projections/coverage/cow_pages.py",
        "projections/coverage/locks.py",
        "projections/coverage/publisher.py",
        "projections/coverage/vector.py",
        "projections/dependencies/__init__.py",
        "projections/dependencies/index.py",
        "projections/observation/__init__.py",
        "projections/observation/index.py",
        "projections/observation/layout.py",
        "projections/observation/query_store.py",
        "projections/ready/__init__.py",
        "projections/ready/index.py",
        "projections/ready/inspect.py",
        "projections/ready/layout.py",
        "projections/ready/selector.py",
        "projections/runner/__init__.py",
        "projections/runner/audit.py",
        "projections/runner/contracts.py",
        "projections/runner/engine.py",
        "projections/runner/handlers_lifecycle.py",
        "projections/runner/handlers_workloads.py",
        "projections/runner/local_eligibility.py",
        "projections/runner/scope_compaction.py",
        "projections/sink.py",
        "storage/__init__.py",
        "storage/blobs.py",
        "storage/cas_cell.py",
        "storage/codec.py",
        "storage/errors.py",
        "storage/journal.py",
        "storage/locks.py",
        "storage/mount_qual.py",
        "storage/os_env.py",
        "storage/store.py",
    }
)
LANDED_LOCK_RANK_OWNERS: frozenset[str] = frozenset(
    {
        "agent/daemon.py",
        "app/notifications/store.py",
        "app/progress/projector.py",
        "project/format.py",
        "project/submission_pages.py",
        "project/dependency_graph.py",
        "project/group_cell.py",
        "project/task_cell.py",
        "project/gather.py",
        "project/rank_authority.py",
        "project/registration.py",
        "project/config.py",
        "project/obligations.py",
        "project/scope_fence.py",
        "machine/lifecycle.py",
        "machine/config.py",
        "machine/registry.py",
        "machine/capacity.py",
        "execution/launch_gate.py",
        "execution/termination.py",
        "projections/coverage/locks.py",
        "projections/runner/local_eligibility.py",
        "projections/runner/scope_compaction.py",
    }
)

LAZY_INITIALIZER_RELPATHS: frozenset[str] = frozenset(
    {
        "__init__.py",
        "isolation/__init__.py",
        "execution/__init__.py",
        "agent/__init__.py",
        "app/cli/__init__.py",
        "app/notifications/__init__.py",
        "app/progress/__init__.py",
    }
)

PHYSICAL_PATH_RESOLVERS: dict[str, str] = {
    "app/project_path.py": "resolve_project_path",
    "storage/os_env.py": "classify_filesystem_mount",
}

RUNNER_NO_MACHINE_RELPATHS: frozenset[str] = frozenset(
    {
        "execution/errors.py",
        "execution/process_probe.py",
        "execution/evidence.py",
        "execution/env.py",
        "execution/launch_gate.py",
        "execution/guardian.py",
        "execution/idle_guardian.py",
        "execution/runner.py",
        "execution/runner_port.py",
    }
)

# ---------------------------------------------------------------------------
# Authoritative dual-domain lock-rank tables (15 shared + 11 local = 26)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LockRankSpec:
    """Authoritative declaration for one lock rank slot."""

    domain: Literal["shared", "local"]
    rank: int
    name: str
    owner_relpath: str
    declaring_relpath: str
    lock_path_pattern: str


EXPECTED_SHARED_LOCK_RANKS: tuple[LockRankSpec, ...] = (
    LockRankSpec("shared", 10, "SCHEMA", "project/format.py", "project/format.py", "locks/schema.lock"),
    LockRankSpec(
        "shared",
        20,
        "IDEMPOTENCY",
        "project/submission_pages.py",
        "project/submission_pages.py",
        "locks/idempotency/<key_digest>.lock",
    ),
    LockRankSpec(
        "shared",
        30,
        "DEPENDENCY_GRAPH",
        "project/dependency_graph.py",
        "project/dependency_graph.py",
        "locks/dependency-graph.lock",
    ),
    LockRankSpec(
        "shared",
        40,
        "GROUP",
        "project/group_cell.py",
        "project/group_cell.py",
        "locks/groups/<group_name>.lock",
    ),
    LockRankSpec(
        "shared",
        50,
        "TASK",
        "project/task_cell.py",
        "project/task_cell.py",
        "locks/tasks/<task_id>.lock",
    ),
    LockRankSpec(
        "shared",
        60,
        "GATHER",
        "project/gather.py",
        "project/gather.py",
        "locks/gathers/<machine>.lock",
    ),
    LockRankSpec(
        "shared",
        65,
        "RANK_AUTHORITY",
        "project/rank_authority.py",
        "project/rank_authority.py",
        "locks/rank-authority.lock",
    ),
    LockRankSpec(
        "shared",
        66,
        "REGISTRATIONS",
        "project/registration.py",
        "project/registration.py",
        "locks/registrations.lock",
    ),
    LockRankSpec(
        "shared",
        67,
        "MACHINE",
        "project/registration.py",
        "project/registration.py",
        "locks/machines/<machine>.lock",
    ),
    LockRankSpec(
        "shared",
        69,
        "PROJECT_CONFIG",
        "project/config.py",
        "project/config.py",
        "locks/project-config.lock",
    ),
    LockRankSpec(
        "shared",
        70,
        "OBLIGATIONS",
        "project/obligations.py",
        "project/obligations.py",
        "locks/obligations.lock",
    ),
    LockRankSpec(
        "shared",
        75,
        "PROGRESS_PROJECTION",
        "app/progress/projector.py",
        "app/progress/projector.py",
        "locks/progress/<task_id>.lock",
    ),
    LockRankSpec(
        "shared",
        80,
        "SCOPE_ROOT",
        "project/scope_fence.py",
        "project/scope_fence.py",
        "locks/scopes/{dependency/graph,ready/catalog}.lock",
    ),
    LockRankSpec(
        "shared",
        81,
        "SCOPE_SHARD",
        "project/scope_fence.py",
        "project/scope_fence.py",
        "locks/scopes/{dependency/<00..0f>,observation/<00..0f>,ready/{gather.<machine>,<owner_key>}}.lock",
    ),
    LockRankSpec(
        "shared",
        90,
        "PROJECTION_LEAF",
        "projections/coverage/",
        "projections/coverage/locks.py",
        "locks/projections/{dependency/<00..0f>,observation/<00..0f>,ready/<owner_key>}.lock",
    ),
)

EXPECTED_LOCAL_LOCK_RANKS: tuple[LockRankSpec, ...] = (
    LockRankSpec(
        "local",
        10,
        "SCHEDULER_AUTHORITY",
        "agent/daemon.py",
        "agent/daemon.py",
        "locks/scheduler.lock",
    ),
    LockRankSpec(
        "local",
        15,
        "AGENT_LIFECYCLE",
        "machine/lifecycle.py",
        "machine/lifecycle.py",
        "locks/agent_lifecycle.lock",
    ),
    LockRankSpec("local", 20, "CONFIG", "machine/config.py", "machine/config.py", "locks/config.lock"),
    LockRankSpec("local", 25, "INVENTORY", "machine/registry.py", "machine/registry.py", "projects-inventory.lock"),
    LockRankSpec("local", 30, "REGISTRY", "machine/registry.py", "machine/registry.py", "locks/registry.lock"),
    LockRankSpec(
        "local",
        40,
        "LOCAL_ADMISSION",
        "machine/capacity.py",
        "machine/capacity.py",
        "locks/local_admission.lock",
    ),
    LockRankSpec(
        "local",
        50,
        "LAUNCH_GATE",
        "execution/launch_gate.py",
        "execution/launch_gate.py",
        "locks/launch-<project_id>-<attempt_id>.lock",
    ),
    LockRankSpec(
        "local",
        60,
        "ATTEMPT_CONTROL",
        "execution/termination.py",
        "execution/termination.py",
        "locks/attempt-control-<project_id>-<attempt_id>.lock",
    ),
    LockRankSpec(
        "local",
        70,
        "NOTIFICATION_POLICY",
        "app/notifications/store.py",
        "app/notifications/store.py",
        "notifications/policy.lock",
    ),
    LockRankSpec(
        "local",
        80,
        "MAINTENANCE_LOCAL_ELIGIBILITY",
        "projections/runner/local_eligibility.py",
        "projections/runner/local_eligibility.py",
        "locks/maintenance-local-eligibility.lock",
    ),
    LockRankSpec(
        "local",
        81,
        "MAINTENANCE_SCOPE_COMPACTION",
        "projections/runner/scope_compaction.py",
        "projections/runner/scope_compaction.py",
        "locks/maintenance-scope-compaction.lock",
    ),
)

__all__ = (
    "EXPECTED_LOCAL_LOCK_RANKS",
    "EXPECTED_SHARED_LOCK_RANKS",
    "GLOBAL_LAYER_PERMITTED_IMPORTS",
    "KERNEL_FORBIDDEN_CALLS",
    "KERNEL_FORBIDDEN_IMPORTS",
    "KERNEL_INTERNAL_LAYERS",
    "KERNEL_INTERNAL_PERMITTED_IMPORTS",
    "KERNEL_REJECTED_SYMBOLS",
    "KERNEL_STDLIB_WHITELIST",
    "LANDED_FILES",
    "LANDED_LOCK_RANK_OWNERS",
    "LANDED_SUBSYSTEMS",
    "LAZY_INITIALIZER_RELPATHS",
    "LockRankSpec",
    "PHYSICAL_PATH_RESOLVERS",
    "RUNNER_NO_MACHINE_RELPATHS",
    "STORAGE_FORBIDDEN_PATTERNS",
    "STORAGE_INTERNAL_LAYERS",
    "STORAGE_INTERNAL_PERMITTED_IMPORTS",
    "SUBSYSTEM_LAYERS",
)
