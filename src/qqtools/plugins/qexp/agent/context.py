"""Machine-local runtime ownership for qexp multi-project scheduling."""

from __future__ import annotations

import errno
import math
import os
import shlex
import shutil
import tempfile
import time
import uuid
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import closing, contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from threading import Lock, RLock
from typing import Any, Iterator

from ..config_types import RootConfig
from ..infrastructure.host import host_instance_id as _host_instance_id
from ..layout import load_machine_record, load_machine_registration, load_root_config
from ..runtime.authority_scan import EvidenceScan, is_path_present, iter_evidence_files, validate_evidence_path
from ..runtime.group_discovery.session_owner import GroupSourceOwner
from ..runtime.locks import exclusive, shared
from ..runtime.paths import local_paths, machine_project_paths, machine_runtime_paths, shared_paths
from ..runtime.records import utc_now
from ..runtime.store import atomic_replace, iter_json, read_json
from ..runtime.work_budget import AdaptiveBatchSizer
from .activation_consumer_retirement import ActivationConsumerRetirements
from .activation_wake import ActivationWakeFence
from .bindings import ProjectBinding
from .dispatch_probe import PrimaryProbeSession
from .identity import MachineRuntimeUninitializedError, load_identity_record, require_fresh_runtime
from .launch_handoff_state import LaunchHandoffState
from .registration import (
    RECOVERY_REGISTRATION_PROTOCOL,
    RECOVERY_REGISTRATION_VERSION,
    REGISTRATION_VERSION,
    REGISTRY_VERSION,
    MachineRegistration,
)
from .working_set import BindingWorkingSet

MACHINE_RUNTIME_ENV = "QEXP_MACHINE_RUNTIME_ROOT"
LEGACY_AGENT_EVIDENCE = (
    "processes",
    "termination_decisions",
    "wrappers",
    "authority_diagnostics",
)
LEGACY_RUNNER_INBOX = ("registrations", "observations", "launch_intents", "events")


class ProjectBindingRequiredError(ValueError):
    """The selected Project has no local machine binding."""


def resolve_machine_runtime_root(value: str | Path | None = None) -> Path:
    """Resolve the machine-local authority root without creating it."""
    configured = value if value is not None else os.environ.get(MACHINE_RUNTIME_ENV)
    root = Path(configured).expanduser().resolve() if configured else Path.home() / ".qqtools" / "qexp-machine"
    if root.name == ".qexp" or (root / "schema" / "version.json").exists():
        raise ValueError("QEXP_MACHINE_RUNTIME_ROOT must not point to a project .qexp root.")
    if root.exists() and not root.is_dir():
        raise ValueError("QEXP_MACHINE_RUNTIME_ROOT must be a directory.")
    return root


def default_machine_runtime_root() -> Path:
    """Return the canonical runtime root without consulting environment overrides."""
    return (Path.home() / ".qqtools" / "qexp-machine").resolve()


def _effective_runtime_id(seed: str, effective_id: object) -> str:
    # Compatibility imports preserve an already-effective ID. New identities
    # retain the random seed and derive the public value on the current host.
    if (
        isinstance(effective_id, str)
        and len(effective_id) == 64
        and all(char in "0123456789abcdef" for char in effective_id)
    ):
        return effective_id
    return sha256(f"{seed}\0{_host_instance_id()}".encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class ExecutionContext:
    """Private pairing of project authority and its local resource backend."""

    cfg: RootConfig
    machine_runtime: "MachineRuntime"
    binding: ProjectBinding | None = None

    @property
    def project_id(self) -> str | None:
        return self.binding.project_id if self.binding else None

    @property
    def local_root(self) -> Path:
        if self.binding:
            return self.machine_runtime.project_paths(self.binding.project_id)["root"]
        return self.cfg.runtime_root

    @property
    def local_cfg(self) -> RootConfig:
        """Return the project configuration with its authoritative local runtime."""
        if self.binding is None:
            return self.cfg
        return replace(self.cfg, runtime_root=self.local_root)

    @property
    def is_machine_managed(self) -> bool:
        return self.binding is not None

    @property
    def reservation_root(self) -> Path:
        return self.machine_runtime.root if self.binding else self.cfg.runtime_root


@dataclass(frozen=True, slots=True)
class MachineSnapshotIntent:
    """One replaceable, machine-local snapshot publication input set."""

    bindings: tuple[ProjectBinding, ...]
    registry_revision: int
    instance_id: str
    pid: int | None
    visible_gpu_ids: tuple[int, ...]
    reservations: tuple[dict[str, Any], ...]
    heartbeat_interval_seconds: float
    started_at: str
    gpu_policy: dict[str, Any]


@dataclass(frozen=True, slots=True)
class RegistrationRenewalIntent:
    """One replaceable, machine-local dormant-registration renewal request."""

    bindings: tuple[ProjectBinding, ...]
    registry_revision: int
    renewal_horizon_seconds: int | float
    heartbeat_interval_seconds: int | float


def resolve_execution_context(cfg: RootConfig, machine_runtime_root: str | Path | None = None) -> ExecutionContext:
    """Resolve the registered machine reservation backend for a project operation."""
    return MachineRuntime(machine_runtime_root).execution_context(cfg)


class MachineRuntime:
    """Disposable local resource state shared by one qexp machine."""

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = resolve_machine_runtime_root(root)
        self._machine_snapshot_intent_lock = Lock()
        self._recovery_snapshots: dict[tuple[str, str], datetime] = {}
        self._pending_machine_snapshot_intent: MachineSnapshotIntent | None = None
        self._registration_renewal_intent_lock = Lock()
        self._pending_registration_renewal_intent: RegistrationRenewalIntent | None = None
        self._scheduler_authority_gate = RLock()
        self._scheduler_authority_pid: int | None = None
        self._registry_guard_depth: ContextVar[int] = ContextVar(f"registry_guard_depth_{id(self)}", default=0)
        self._inventory_lock_depth = 0
        self._inventory_cache_lock = RLock()
        self._inventory_cache_witness: tuple[int, int, int, int, int] | None = None
        self._inventory_cache_revision: int | None = None
        self._inventory_cache_entries: tuple[Any, ...] | None = None
        self._config_lock_depth = 0
        self.paths = machine_runtime_paths(self.root)
        self.last_diagnostic_publish_ns: int | None = None
        self.last_scheduler_diagnostics_publish_ns: int | None = None
        self.last_scheduler_diagnostic_probes: tuple[dict[str, object], ...] = ()
        self.last_enablement_reconciliation_probe: dict[str, object] | None = None
        self.ready_batch_sizers: dict[str, AdaptiveBatchSizer] = {}
        self.primary_probe = PrimaryProbeSession()
        # Set by the most recent bounded dispatch cycle for on-demand idle exit.
        self.cycle_gpu_observation = None
        self.last_cycle_had_demand = True
        # Set when the current process validates and consumes a current binding.
        self.last_cycle_consumed_binding = False
        # Upgrade discovery is metadata-only when no project has pending work.  These fields are
        # intentionally process-local; the project journal remains the source of truth.
        self.upgrade_registry_revision: int | None = None
        self.upgrade_discovery_lock = RLock()
        self.upgrade_discovery_unknown = False
        self.upgrade_discovery_complete = False
        self.upgrade_pending_projects: set[str] = set()
        # Pending Group service activation is resumable maintenance and must
        # not by itself retain an otherwise idle on-demand agent.  Discovery
        # classifies pending upgrades that still carry an idle-exit obligation
        # into this separate set.
        self.upgrade_idle_blocked_projects: set[str] = set()
        self.recovery_enrollment_pending_projects: set[str] = set()
        self.upgrade_runnable_projects: set[str] = set()
        self.upgrade_probe_deadlines: dict[str, float] = {}
        self.upgrade_probe_budget = 4
        self.upgrade_next_pass_at = 0.0
        self.notification_next_pass_at = 0.0
        self.maintenance_retry_deadlines: dict[str, tuple[ProjectBinding, float]] = {}
        self.maintenance_retry_idle_blocked_projects: set[str] = set()
        self.upgrade_admission_blocked_projects: set[str] = set()
        self.supervisor_generations: dict[str, str | None] = {}
        self.authority_process_scans: dict[tuple[str, ...], EvidenceScan] = {}
        self.authority_process_offset = 0
        self.authority_process_intents: dict[str, dict[str, Any]] = {}
        self.authority_process_observations: dict[str, dict[str, Any]] = {}
        self.authority_process_next_due: dict[tuple[str, ...], float] = {}
        # A direct runner may need more than one scheduler cycle to publish its
        # durable launch intent.  Keep those handoffs in process memory while
        # the machine reservation remains authoritative.  The dispatch layer
        # owns the record shape; this map deliberately stores opaque values so
        # context.py does not depend on the executor implementation.
        self.pending_launch_handoffs = LaunchHandoffState()
        self.group_source_owner = GroupSourceOwner()
        self.activation_consumer_retirements = ActivationConsumerRetirements(self.root)
        self.registration = MachineRegistration(
            self.root,
            ensure_layout=self.ensure_layout,
            current_instance_id=lambda: self.instance_id,
            recover_removed_consumer=self._recover_removed_consumer_locked,
        )
        self.working_set = BindingWorkingSet(self)
        self.activation_wake = ActivationWakeFence(self)

    def request_recovery_snapshots(self, progress_at: str) -> None:
        """Request one post-retirement coverage receipt per current enabled generation."""
        after = datetime.fromisoformat(progress_at)
        _, registered = self.registration.load_registry_snapshot()
        with self._machine_snapshot_intent_lock:
            self._recovery_snapshots = {
                (binding.project_id, binding.registration_generation): after
                for binding in registered
                if binding.enabled and binding.registration_generation
            }

    def complete_recovery_snapshot(self, project_id: str, generation: str, snapshot_at: str) -> None:
        with self._machine_snapshot_intent_lock:
            key = (project_id, generation)
            after = self._recovery_snapshots.get(key)
            intent = self._pending_machine_snapshot_intent
            if after is not None and intent is not None:
                snapshot = datetime.fromisoformat(snapshot_at)
                age = (datetime.now(timezone.utc) - snapshot).total_seconds()
                if snapshot > after and 0 <= age <= 3 * intent.heartbeat_interval_seconds:
                    del self._recovery_snapshots[key]

    def publish_machine_snapshot_intent(
        self,
        *,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        instance_id: str,
        pid: int | None,
        visible_gpu_ids: Sequence[int],
        reservations: Sequence[Mapping[str, Any]],
        heartbeat_interval_seconds: float,
        started_at: str,
        gpu_policy: Mapping[str, Any],
    ) -> None:
        """Replace the pending snapshot intent with copied current-cycle inputs."""
        intent = MachineSnapshotIntent(
            bindings=tuple(bindings),
            registry_revision=registry_revision,
            instance_id=instance_id,
            pid=pid,
            visible_gpu_ids=tuple(visible_gpu_ids),
            reservations=tuple(deepcopy(dict(item)) for item in reservations),
            heartbeat_interval_seconds=heartbeat_interval_seconds,
            started_at=started_at,
            gpu_policy=deepcopy(dict(gpu_policy)),
        )
        with self._machine_snapshot_intent_lock:
            if self._recovery_snapshots:
                renewal = self.registration_renewal_intent()
                if renewal is not None and renewal.registry_revision == registry_revision:
                    pending = (
                        binding
                        for binding in renewal.bindings
                        if (binding.project_id, binding.registration_generation) in self._recovery_snapshots
                    )
                    intent = replace(intent, bindings=tuple(dict.fromkeys((*intent.bindings, *pending))))
            self._pending_machine_snapshot_intent = intent

    def machine_snapshot_intent(
        self,
        *,
        validated_project_ids: Sequence[str] | None = None,
    ) -> MachineSnapshotIntent | None:
        """Read the newest intent once at least one captured binding is validated."""
        with self._machine_snapshot_intent_lock:
            intent = self._pending_machine_snapshot_intent
            if intent is not None and validated_project_ids is not None:
                validated = frozenset(validated_project_ids)
                if not any(binding.project_id in validated for binding in intent.bindings):
                    return None
            return intent

    def publish_registration_renewal_intent(
        self,
        *,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        renewal_horizon_seconds: int | float,
        heartbeat_interval_seconds: int | float,
    ) -> None:
        """Replace the newest renewal input with copied, validated local data."""
        if type(registry_revision) is not int or registry_revision < 0:
            raise ValueError("registry_revision must be a nonnegative integer.")
        if (
            type(renewal_horizon_seconds) not in {int, float}
            or renewal_horizon_seconds <= 0
            or renewal_horizon_seconds > 86_400
            or not math.isfinite(renewal_horizon_seconds)
        ):
            raise ValueError("renewal_horizon_seconds must be finite and in (0, 86400].")
        if (
            type(heartbeat_interval_seconds) not in {int, float}
            or heartbeat_interval_seconds <= 0
            or heartbeat_interval_seconds > 86_400
            or not math.isfinite(heartbeat_interval_seconds)
        ):
            raise ValueError("heartbeat_interval_seconds must be finite and in (0, 86400].")
        if not isinstance(bindings, Sequence) or isinstance(bindings, str | bytes) or len(bindings) > 64:
            raise ValueError("bindings must be a sequence of at most 64 ProjectBinding values.")
        copied_bindings = tuple(bindings)
        if any(not isinstance(binding, ProjectBinding) for binding in copied_bindings):
            raise ValueError("bindings must contain only ProjectBinding values.")
        intent = RegistrationRenewalIntent(
            bindings=copied_bindings,
            registry_revision=registry_revision,
            renewal_horizon_seconds=renewal_horizon_seconds,
            heartbeat_interval_seconds=heartbeat_interval_seconds,
        )
        with self._registration_renewal_intent_lock:
            self._pending_registration_renewal_intent = intent

    def registration_renewal_intent(self) -> RegistrationRenewalIntent | None:
        """Return the newest renewal input without consuming it."""
        with self._registration_renewal_intent_lock:
            return self._pending_registration_renewal_intent

    def complete_registration_renewal_intent(self, intent: RegistrationRenewalIntent) -> bool:
        """Clear one exact completed batch without erasing a newer replacement."""
        with self._registration_renewal_intent_lock:
            if self._pending_registration_renewal_intent is not intent:
                return False
            self._pending_registration_renewal_intent = None
            return True

    def advance_registration_renewal_intent(
        self,
        intent: RegistrationRenewalIntent,
        completed_project_ids: Collection[str],
    ) -> tuple[bool, RegistrationRenewalIntent | None]:
        """Remove exact completed members while retaining the rest of the batch."""
        completed = frozenset(completed_project_ids)
        if any(not isinstance(project_id, str) or not project_id for project_id in completed):
            raise ValueError("completed_project_ids must contain nonempty strings.")
        with self._registration_renewal_intent_lock:
            if self._pending_registration_renewal_intent is not intent:
                return False, self._pending_registration_renewal_intent
            remaining = tuple(binding for binding in intent.bindings if binding.project_id not in completed)
            if len(remaining) == len(intent.bindings):
                return True, intent
            if remaining:
                retained = RegistrationRenewalIntent(
                    bindings=remaining,
                    registry_revision=intent.registry_revision,
                    renewal_horizon_seconds=intent.renewal_horizon_seconds,
                    heartbeat_interval_seconds=intent.heartbeat_interval_seconds,
                )
                self._pending_registration_renewal_intent = retained
                return True, retained
            self._pending_registration_renewal_intent = None
            return True, None

    @property
    def instance_id(self) -> str:
        """Return identity bound to this runtime and the current host."""
        self.ensure_layout()
        try:
            value = read_json(self.paths["identity"]).get("machine_runtime", {})
            instance_id = value.get("instance_id")
            effective_id = value.get("runtime_id")
        except (OSError, TypeError, ValueError):
            instance_id = None
            effective_id = None
        if not isinstance(instance_id, str) or not instance_id:
            instance_id = uuid.uuid4().hex
            atomic_replace(self.paths["identity"], {"machine_runtime": {"instance_id": instance_id}})
            effective_id = None
        return _effective_runtime_id(instance_id, effective_id)

    def observe_instance_id(self) -> str:
        """Read the current host-bound runtime identity without creating it."""
        record = load_identity_record(self.paths["identity"])
        if record is None:
            self.require_identity()
            # Initialization may have completed between the two reads.
            raise RuntimeError(f"machine runtime identity changed while observing {self.root}; retry.")
        return _effective_runtime_id(record["instance_id"], record.get("runtime_id"))

    @property
    def has_identity(self) -> bool:
        """Return whether a durable identity exists without creating runtime state."""
        try:
            value = read_json(self.paths["identity"]).get("machine_runtime", {})
        except (FileNotFoundError, OSError, TypeError, ValueError):
            return False
        instance_id = value.get("instance_id") if isinstance(value, dict) else None
        return isinstance(instance_id, str) and bool(instance_id)

    def require_identity(self) -> None:
        """Distinguish fresh runtimes from missing, unreadable or corrupt identity."""
        if load_identity_record(self.paths["identity"]) is None:
            require_fresh_runtime(self.root)
            raise MachineRuntimeUninitializedError(
                f"qexp machine runtime is uninitialized at {self.root}; run 'qexp init --machine NAME'."
            )

    def require_initialized(self) -> None:
        """Reject operational use unless identity and global configuration are valid."""
        self.require_identity()
        from .config import load_agent_config

        load_agent_config(self, require_initialized=True)

    def ensure_layout(self, *, create_identity: bool = True) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        if not os.access(self.root, os.W_OK | os.X_OK):
            raise RuntimeError(f"machine runtime root is not writable: {self.root}")
        for name in (
            "locks",
            "agent",
            "provisional",
            "active",
            "released",
            "cpu_provisional",
            "cpu_active",
            "cpu_released",
            "projects",
            "upgrades",
            "diagnostics",
            "diagnostic_instances",
            "archives",
            "generations",
        ):
            self.paths[name].mkdir(parents=True, exist_ok=True)
        self.paths["cpu_policy"].parent.mkdir(parents=True, exist_ok=True)
        self.paths["cursor"].parent.mkdir(parents=True, exist_ok=True)
        self.paths["gpu_policy_observation"].parent.mkdir(parents=True, exist_ok=True)
        self.paths["gpu_policy_warnings"].parent.mkdir(parents=True, exist_ok=True)
        for name in (
            "project_io_root",
            "project_io_requests",
            "project_io_results",
            "project_io_processes",
            "project_io_resolved",
        ):
            self.paths[name].mkdir(parents=True, exist_ok=True)
        self.paths["project_io_lock"].parent.mkdir(parents=True, exist_ok=True)
        if create_identity and not self.paths["identity"].exists():
            atomic_replace(self.paths["identity"], {"machine_runtime": {"instance_id": uuid.uuid4().hex}})

    def project_paths(self, project_id: str) -> dict[str, Path]:
        return machine_project_paths(self.root, project_id)

    def migration_path(self, project_id: str) -> Path:
        return self.project_paths(project_id)["root"] / "migration.json"

    @contextmanager
    def scheduler_authority(self, *, blocking: bool = False) -> Iterator[bool]:
        self.ensure_layout()
        user_id = os.getuid() if hasattr(os, "getuid") else 0
        global_lock = Path(tempfile.gettempdir()) / f"qqtools-qexp-machine-{user_id}" / "agent-authority.lock"
        global_lock.parent.mkdir(parents=True, exist_ok=True)
        with exclusive(global_lock, blocking=blocking) as has_machine_authority:
            if not has_machine_authority:
                yield False
                return
            with exclusive(self.paths["scheduler_lock"], blocking=blocking) as acquired:
                if not acquired:
                    yield False
                    return
                self._scheduler_authority_pid = os.getpid()
                try:
                    yield True
                finally:
                    with self._scheduler_authority_gate:
                        self._scheduler_authority_pid = None

    @contextmanager
    def migration_guard(self, *, blocking: bool = True) -> Iterator[bool]:
        """Serialize migration against dispatch and machine reservation changes."""
        self.ensure_layout()
        with exclusive(self.paths["locks"] / "migration.lock", blocking=blocking) as acquired:
            yield acquired

    @contextmanager
    def migration_read_guard(self, *, blocking: bool = True) -> Iterator[bool]:
        """Exclude migration/removal while allowing dispatch and enrollment together.

        Scheduler authority still serializes dispatch. Registry and registration
        guards serialize binding mutations; this guard only protects migration
        ownership and reservation import, not ordinary project activity.
        """
        self.ensure_layout()
        with shared(self.paths["locks"] / "migration.lock", blocking=blocking) as acquired:
            yield acquired

    @contextmanager
    def agent_lifecycle_guard(self, *, blocking: bool = True) -> Iterator[bool]:
        """Serialize machine-agent start, stop, restart, and readiness checks."""
        # Read-only lifecycle ownership must not implicitly create a machine
        # identity.  ``qexp init`` relies on this distinction to tell an empty
        # runtime from a replacement, while initialized callers still have
        # their durable layout in place.
        self.ensure_layout(create_identity=False)
        with exclusive(self.paths["locks"] / "activation.lock", blocking=blocking) as acquired:
            yield acquired

    @contextmanager
    def inventory_guard(self, *, blocking: bool = True) -> Iterator[bool]:
        """Serialize inventory publication independently from the registry."""
        self.ensure_layout(create_identity=False)
        self._inventory_lock_depth += 1
        try:
            with exclusive(self.paths["inventory_lock"], blocking=blocking) as acquired:
                yield acquired
        finally:
            self._inventory_lock_depth -= 1

    @contextmanager
    def config_guard(self, *, blocking: bool = True) -> Iterator[bool]:
        """Serialize global configuration revisions."""
        self.ensure_layout(create_identity=False)
        self._config_lock_depth += 1
        try:
            with exclusive(self.paths["config_lock"], blocking=blocking) as acquired:
                yield acquired
        finally:
            self._config_lock_depth -= 1

    @contextmanager
    def registry_guard(self, *, blocking: bool = True) -> Iterator[bool]:
        with self.registration.registry_guard(blocking=blocking) as acquired:
            if not acquired:
                yield False
                return
            token = self._registry_guard_depth.set(self._registry_guard_depth.get() + 1)
            try:
                yield True
            finally:
                self._registry_guard_depth.reset(token)

    def load_registry(self) -> tuple[int, list[ProjectBinding]]:
        revision, snapshot = self.load_registry_snapshot()
        return revision, list(snapshot)

    def load_registry_uncached(self) -> tuple[int, list[ProjectBinding]]:
        """Read the physical registry for outcome classification under its guard."""
        return self.registration.load_registry_uncached()

    def load_registry_snapshot(self) -> tuple[int, tuple[ProjectBinding, ...]]:
        """Return the cached immutable registry view and recover retirement intents."""
        revision, bindings = self.registration.load_registry_snapshot()
        if self._registry_guard_depth.get() == 0:
            self.activation_consumer_retirements.recover(bindings, self.registration)
        return revision, bindings

    def load_inventory_snapshot(self) -> tuple[int, tuple[Any, ...]]:
        """Return an immutable inventory view without reparsing an unchanged file."""
        from .inventory import load_inventory

        path = self.paths["inventory"]
        while True:
            try:
                metadata = path.lstat()
            except FileNotFoundError:
                witness = None
            else:
                witness = (
                    metadata.st_dev,
                    metadata.st_ino,
                    metadata.st_size,
                    metadata.st_mtime_ns,
                    metadata.st_ctime_ns,
                )
            with self._inventory_cache_lock:
                if (
                    witness is not None
                    and self._inventory_cache_witness == witness
                    and self._inventory_cache_revision is not None
                    and self._inventory_cache_entries is not None
                ):
                    return self._inventory_cache_revision, self._inventory_cache_entries
            revision, entries = load_inventory(self)
            after = path.lstat()
            after_witness = (
                after.st_dev,
                after.st_ino,
                after.st_size,
                after.st_mtime_ns,
                after.st_ctime_ns,
            )
            if witness is not None and after_witness != witness:
                continue
            snapshot = tuple(entries)
            with self._inventory_cache_lock:
                self._inventory_cache_witness = after_witness
                self._inventory_cache_revision = revision
                self._inventory_cache_entries = snapshot
            return revision, snapshot

    def invalidate_inventory_cache(self) -> None:
        """Discard an inventory snapshot after a local inventory publication."""
        with self._inventory_cache_lock:
            self._inventory_cache_witness = None
            self._inventory_cache_revision = None
            self._inventory_cache_entries = None

    def _save_registry(self, revision: int, bindings: list[ProjectBinding]) -> os.stat_result | None:
        return self.registration.save_registry_locked(revision, bindings)

    def _save_registration_transaction(
        self,
        *,
        revision: int,
        bindings: list[ProjectBinding],
        registrations: list[tuple[RootConfig, dict[str, Any] | None]],
        machine_records: list[tuple[RootConfig, dict[str, Any] | None]],
    ) -> None:
        self.registration._save_registration_transaction(
            revision=revision,
            bindings=bindings,
            registrations=registrations,
            machine_records=machine_records,
        )

    def _rollback_registration_transaction(self) -> None:
        self.registration.rollback_pending_locked()

    def ensure_binding(
        self,
        shared_root: str | Path,
        machine_name: str,
        *,
        enabled: bool = True,
        adopt_existing: bool = False,
        is_legacy_import: bool = False,
    ) -> tuple[ProjectBinding, bool]:
        return self.registration.ensure_binding(
            shared_root,
            machine_name,
            enabled=enabled,
            adopt_existing=adopt_existing,
            is_legacy_import=is_legacy_import,
        )

    def _recover_removed_consumer_locked(
        self,
        cfg: RootConfig,
        project_id: str,
        runtime_instance_id: str,
        bindings: list[ProjectBinding],
    ) -> bool:
        """Report an exact durable retirement before registration may reuse it."""
        raw = load_machine_registration(cfg)
        record = raw.get("registration") if isinstance(raw, dict) else None
        if not isinstance(record, dict):
            return False
        generation = record.get("generation")
        if (
            record.get("runtime_instance_id") != runtime_instance_id
            or record.get("runtime_root") != str(self.root)
            or not isinstance(generation, str)
        ):
            return False
        return self.activation_consumer_retirements.recover_exact_locked(
            runtime_id=runtime_instance_id,
            project_id=project_id,
            registration_generation=generation,
            shared_root=cfg.shared_root,
            machine_name=cfg.machine_name,
            snapshot=bindings,
        )

    def _acquire_registration(
        self,
        cfg: RootConfig,
        project_id: str,
        runtime_instance_id: str,
        current: ProjectBinding | None,
        *,
        adopt_existing: bool,
    ) -> dict[str, str]:
        return self.registration._acquire_registration(
            cfg,
            project_id,
            runtime_instance_id,
            current,
            adopt_existing=adopt_existing,
        )

    def _acquire_registration_locked(
        self,
        cfg: RootConfig,
        project_id: str,
        runtime_instance_id: str,
        current: ProjectBinding | None,
        *,
        adopt_existing: bool,
    ) -> dict[str, str]:
        return self.registration._acquire_registration_locked(
            cfg,
            project_id,
            runtime_instance_id,
            current,
            adopt_existing=adopt_existing,
        )

    def _replace_registration(
        self,
        cfg: RootConfig,
        project_id: str,
        runtime_instance_id: str,
        old: ProjectBinding,
        *,
        adopt_existing: bool,
    ) -> dict[str, str]:
        return self.registration._replace_registration(
            cfg,
            project_id,
            runtime_instance_id,
            old,
            adopt_existing=adopt_existing,
        )

    @contextmanager
    def _registration_guard(self, cfg: RootConfig) -> Iterator[None]:
        with self.registration._registration_guard(cfg):
            yield

    @contextmanager
    def _registration_guards(self, *configs: RootConfig) -> Iterator[None]:
        with self.registration._registration_guards(*configs):
            yield

    def _supersede_registration(self, binding: ProjectBinding, replacement_generation: str) -> None:
        self.registration._supersede_registration(binding, replacement_generation)

    @staticmethod
    def _supersede_registration_locked(
        binding: ProjectBinding,
        cfg: RootConfig,
        replacement_generation: str,
    ) -> None:
        MachineRegistration._supersede_registration_locked(binding, cfg, replacement_generation)

    @staticmethod
    def _validate_registration_record(record: dict[str, Any], project_id: str, cfg: RootConfig) -> None:
        MachineRegistration.validate_registration_record(record, project_id, cfg)

    def prepare_recovery_registration(self, binding: ProjectBinding, *, blocking: bool = False) -> bool:
        """Fence old agent admission for a current machine-owned binding.

        This is only enrollment preparation, not process-capture completion or
        permission to use sole-index discovery. The lifecycle owner calls it
        while holding scheduler authority; ordinary registration stays version 1.
        Busy local lifecycle locks defer it unless a background caller opts into
        waiting. Unfinished legacy migration always defers preparation.
        """
        if self._scheduler_authority_pid != os.getpid():
            raise RuntimeError("recovery registration preparation requires machine scheduler authority.")
        with self._scheduler_authority_gate:
            if self._scheduler_authority_pid != os.getpid():
                raise RuntimeError("recovery registration preparation requires machine scheduler authority.")
            return self._prepare_recovery_registration(binding, blocking=blocking)

    def _prepare_recovery_registration(self, binding: ProjectBinding, *, blocking: bool) -> bool:
        with self.migration_read_guard(blocking=blocking) as acquired:
            if not acquired:
                return False
            with self.registry_guard(blocking=blocking) as registered:
                if not registered:
                    return False
                if not is_path_present(self.paths["registration_transaction"]):
                    return self.registration.publish_recovery_registration_locked(binding)
        # Rollback may restore several bindings and version-1 snapshots. Release
        # the shared fence before taking the exclusive one; never upgrade a lock.
        with self.migration_guard(blocking=blocking) as acquired:
            if not acquired:
                return False
            with self.registry_guard(blocking=blocking) as registered:
                if not registered:
                    return False
                self.registration.rollback_pending_locked()
                return self.registration.publish_recovery_registration_locked(binding)

    def _publish_recovery_registration_locked(self, binding: ProjectBinding) -> bool:
        return self.registration.publish_recovery_registration_locked(binding)

    @staticmethod
    def _registration_state(record: dict[str, Any]) -> str:
        return MachineRegistration.registration_state(record)

    def registration_status(self, binding: ProjectBinding, *, runtime_id: str | None = None) -> dict[str, Any]:
        return self.registration.registration_status(binding, runtime_id=runtime_id)

    def refresh_binding_eligibility(
        self,
        binding: ProjectBinding,
        *,
        renewal_horizon_seconds: float = 0.0,
    ) -> bool:
        return self.registration.refresh_binding_eligibility(
            binding,
            renewal_horizon_seconds=renewal_horizon_seconds,
        )

    def reactivate_binding(self, binding: ProjectBinding) -> bool:
        return self.registration.reactivate_binding(binding)

    @contextmanager
    def binding_write_guard(
        self,
        binding: ProjectBinding,
        *,
        renewal_horizon_seconds: float = 0.0,
        before_shared_write: Callable[[], None] | None = None,
    ) -> Iterator[bool]:
        with self.registration.binding_write_guard(
            binding,
            renewal_horizon_seconds=renewal_horizon_seconds,
            before_shared_write=before_shared_write,
        ) as eligible:
            yield eligible

    @contextmanager
    def binding_commit_guard(self, binding: ProjectBinding, *, blocking: bool = True) -> Iterator[bool]:
        with self.registration.binding_commit_guard(binding, blocking=blocking) as acquired:
            yield acquired

    def binding_write_eligible(
        self,
        binding: ProjectBinding,
        *,
        renew: bool = False,
        renewal_horizon_seconds: float = 0.0,
    ) -> bool:
        return self.registration.binding_write_eligible(
            binding,
            renew=renew,
            renewal_horizon_seconds=renewal_horizon_seconds,
        )

    def add_binding(
        self,
        shared_root: str | Path,
        machine_name: str,
        *,
        enabled: bool = True,
        adopt_existing: bool = False,
        is_legacy_import: bool = False,
    ) -> ProjectBinding:
        binding, is_added = self.ensure_binding(
            shared_root,
            machine_name,
            enabled=enabled,
            adopt_existing=adopt_existing,
            is_legacy_import=is_legacy_import,
        )
        if not is_added:
            raise ValueError(f"project {binding.project_id!r} is already registered.")
        return binding

    def _legacy_evidence_roots(self, binding: ProjectBinding) -> tuple[dict[str, Path], dict[str, Path]] | None:
        migration_path = self.migration_path(binding.project_id)
        if not is_path_present(migration_path):
            return None
        migration = read_json(migration_path).get("migration", {})
        source_value = migration.get("legacy_runtime_root")
        if not isinstance(source_value, str) or not source_value:
            return None
        source_root = Path(source_value)
        if not source_root.is_absolute():
            raise RuntimeError("migration legacy source must be an absolute runtime path")
        source_root = source_root.resolve()
        return {"root": source_root, **local_paths(source_root)}, self.project_paths(binding.project_id)

    def _move_legacy_evidence(
        self,
        binding: ProjectBinding,
        names: tuple[str, ...],
        *,
        is_destination_authoritative: bool,
    ) -> None:
        roots = self._legacy_evidence_roots(binding)
        if roots is None:
            return
        source_paths, destination_paths = roots
        from ..runtime.responsibility_capture import CaptureBusy, capture_cleanup_guard
        from ..runtime.responsibility_import import RECORD_KEYS, move_legacy_record
        from ..runtime.responsibility_store import DurableIO

        with capture_cleanup_guard(source_paths["root"], destination_paths["root"]) as can_cleanup:
            if not can_cleanup:
                raise CaptureBusy("legacy evidence import is blocked by writer capture")
            for name in names:
                source_root = source_paths[name]
                for path in sorted(iter_evidence_files(source_root, recursive=True)):
                    destination = destination_paths[name] / path.relative_to(source_root)
                    validate_evidence_path(destination, self.root)
                    if name in RECORD_KEYS:
                        move_legacy_record(
                            destination_paths["root"],
                            source_paths["root"],
                            name,
                            path,
                            destination,
                            is_destination_authoritative=is_destination_authoritative,
                        )
                        continue
                    if not validate_evidence_path(path, source_paths["root"]):
                        continue
                    source_value = read_json(path)
                    if validate_evidence_path(destination, self.root):
                        if not is_destination_authoritative and read_json(destination) != source_value:
                            raise RuntimeError(f"legacy evidence conflicts during migration: {destination}")
                    else:
                        atomic_replace(destination, source_value)
                    for directory in destination.resolve().parents:
                        DurableIO().sync_directory(directory, "legacy_event_destination")
                    DurableIO().delete(path)

    def import_legacy_evidence(self, binding: ProjectBinding) -> None:
        """Move evidence whose only writer was the stopped legacy agent."""
        self._move_legacy_evidence(
            binding,
            LEGACY_AGENT_EVIDENCE + LEGACY_RUNNER_INBOX,
            is_destination_authoritative=True,
        )

    def drain_legacy_runner_evidence(self, binding: ProjectBinding) -> None:
        """Move late immutable records written by a runner launched before migration."""
        from .recovery_discovery import read_binding_capture

        proof = read_binding_capture(self, binding)
        names = LEGACY_RUNNER_INBOX
        if proof is not None:
            # Captured Attempt inboxes are refreshed by direct membership paths.
            # Events have their own pending outbox and are not capture members.
            if proof["legacy_source"] is None:
                return
            names = ("events",)
            events = local_paths(Path(proof["legacy_source"]))["events"]
            with closing(iter_evidence_files(events, recursive=True)) as pending:
                if next(pending, None) is None:
                    return
        self._move_legacy_evidence(
            binding,
            names,
            is_destination_authoritative=False,
        )

    def _find_binding(self, bindings: list[ProjectBinding], identifier: str | Path) -> ProjectBinding:
        candidate = str(identifier)
        canonical = Path(candidate).expanduser().resolve() if candidate.endswith(".qexp") or "/" in candidate else None
        for binding in bindings:
            if binding.project_id == candidate or (canonical is not None and binding.shared_root == canonical):
                return binding
        raise ValueError(f"machine registry has no project {candidate!r}.")

    def set_enabled(self, identifier: str | Path, enabled: bool) -> ProjectBinding:
        return self.registration.set_enabled(identifier, enabled)

    def assert_no_pending_project_registration(self) -> None:
        """Reject machine mutations while a Project registration replacement is active."""
        self.registration._assert_no_pending_project_registration()

    def remove_binding(self, identifier: str | Path) -> ProjectBinding:
        """Remove a disabled partition, allowing an active capture to finish first."""
        from ..runtime.responsibility_capture import CaptureBusy

        deadline = time.monotonic() + 30.0
        while True:
            try:
                return self._remove_binding_once(identifier)
            except CaptureBusy:
                # Never keep lifecycle locks while the background worker needs
                # them to finish its bounded census and publish completion.
                if self._scheduler_authority_pid == os.getpid() or time.monotonic() >= deadline:
                    raise
                with exclusive(self.paths["scheduler_lock"], blocking=False) as is_stopped:
                    if is_stopped:
                        raise
                time.sleep(0.05)

    def _remove_binding_once(
        self,
        identifier: str | Path,
        *,
        before_retire: Callable[[], None] | None = None,
        replacement_fence: bool = False,
    ) -> ProjectBinding:
        from ..runtime.responsibility_capture import CaptureBusy, capture_cleanup_guard
        from ..runtime.responsibility_completion import COMPLETION_FILE, release_completed_source
        from .project_recovery import assert_binding_mutation_allowed

        with self.migration_guard():
            with self.registry_guard():
                if not replacement_fence:
                    self.registration._assert_no_pending_project_registration()
                revision, bindings = self.load_registry()
                binding = self._find_binding(bindings, identifier)
                assert_binding_mutation_allowed(self.root, binding.project_id, binding)
                if binding.enabled:
                    raise ValueError("disable a project before removing it from the machine registry.")
                project_root = self.project_paths(binding.project_id)["root"]
                has_migration = is_path_present(self.migration_path(binding.project_id))
                try:
                    roots = self._legacy_evidence_roots(binding) if has_migration else None
                except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError) as exc:
                    raise RuntimeError(
                        "cannot remove project with active local evidence: legacy_migration_unavailable"
                    ) from exc
                capture_roots = [project_root] if roots is None else [project_root, roots[0]["root"]]
                initialization_lock = project_root / "locks" / "responsibility-initialize.lock"
                # A background worker may have passed its binding check before
                # disable. Let its bounded Ledger initialization finish before
                # checking blockers or walking the project tree. The registry
                # guard prevents a later worker from becoming eligible.
                if is_path_present(project_root / COMPLETION_FILE):
                    try:
                        release_completed_source(project_root)
                    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                        raise RuntimeError("cannot remove project with unavailable capture completion") from exc
                with capture_cleanup_guard(*capture_roots, should_remove_roots=True) as can_cleanup:
                    if not can_cleanup:
                        blockers = self.binding_blockers(binding)
                        active = [
                            item
                            for item in blockers
                            if item not in {"writer_capture_pending", "legacy:writer_capture_pending"}
                        ]
                        if active:
                            raise RuntimeError(
                                "cannot remove project while writer capture is pending; active local evidence: "
                                + ", ".join(active)
                            )
                        raise CaptureBusy("cannot remove project while writer capture is pending")
                    with exclusive(initialization_lock):
                        blockers = self.binding_blockers(binding)
                        if blockers:
                            raise RuntimeError(
                                "cannot remove project with active local evidence: " + ", ".join(blockers)
                            )
                        if before_retire is not None:
                            before_retire()
                        self.activation_consumer_retirements.prepare(binding)
                        if is_path_present(project_root):
                            try:
                                shutil.rmtree(project_root)
                            except OSError as exc:
                                if exc.errno != errno.ENOTEMPTY:
                                    raise
                                # A worker that passed its binding check before
                                # disable may finish one bounded staging write.
                                # Release lifecycle locks and retry after that
                                # writer observes the registry.
                                raise CaptureBusy("project runtime removal is busy") from exc
                self.registration.save_registry_locked(revision + 1, [item for item in bindings if item != binding])
                self.activation_consumer_retirements.complete(binding)
        return binding

    def binding_blockers(self, binding: ProjectBinding, *, read_only: bool = False) -> list[str]:
        blockers: list[str] = []
        for name in ("provisional", "active", "cpu_provisional", "cpu_active"):
            for path in iter_evidence_files(self.paths[name], recursive=True):
                reservation = read_json(path).get("reservation")
                if (
                    path.parent != self.paths[name]
                    or not isinstance(reservation, dict)
                    or reservation.get("reservation_id") != path.stem
                    or not isinstance(reservation.get("project_id"), str)
                    or not reservation["project_id"]
                ):
                    blockers.append(f"reservation_unavailable:{path.stem}")
                elif reservation["project_id"] == binding.project_id:
                    blockers.append(f"reservation:{reservation.get('reservation_id', path.stem)}")
        blockers.extend(sorted(self.iter_recovery_blockers(binding, read_only=read_only)))
        return blockers

    def iter_recovery_blockers(
        self, binding: ProjectBinding, *, should_use_capture: bool = False, read_only: bool = False
    ) -> Iterator[str]:
        """Retain local, imported and incomplete-migration recovery obligations."""
        from ..runtime.responsibility import responsibility_root
        from ..runtime.responsibility_capture import has_pending_writer_capture
        from ..runtime.responsibility_cleanup import FLAT_EVIDENCE
        from ..runtime.responsibility_completion import is_source_released
        from ..runtime.responsibility_store import Ledger
        from .recovery_discovery import read_binding_capture

        paths = self.project_paths(binding.project_id)
        is_qualified = False
        proof = None
        if should_use_capture:
            try:
                proof = read_binding_capture(self, binding)
                is_qualified = proof is not None
            except (OSError, RuntimeError, ValueError, KeyError, TypeError):
                yield "recovery_capture_unavailable"
                return
        evidence_names = () if is_qualified else (*FLAT_EVIDENCE, "termination_decisions")
        sources = [("", paths, (*evidence_names, "events"))]
        migration_path = self.migration_path(binding.project_id)
        if is_path_present(migration_path):
            try:
                migration = read_json(migration_path).get("migration")
                if not isinstance(migration, dict):
                    raise ValueError("invalid migration record")
                source = migration.get("legacy_runtime_root")
                if not isinstance(source, str) or not Path(source).is_absolute():
                    raise ValueError("migration has no absolute legacy source")
                if migration.get("state") != "active":
                    yield "legacy_migration_incomplete"
                roots = self._legacy_evidence_roots(binding)
                if roots is None:
                    raise ValueError("migration has no legacy source")
                sources.append(
                    (
                        "legacy:",
                        roots[0],
                        (
                            *evidence_names,
                            "events",
                            "active",
                            "provisional",
                            "cpu_active",
                            "cpu_provisional",
                        ),
                    )
                )
            except (OSError, RuntimeError, ValueError, KeyError, TypeError):
                yield "legacy_migration_unavailable"
        for prefix, source_paths, directories in sources:
            try:
                # Qualified target completion already rules out pending capture
                # without a directory sync. An unreleased source hold still
                # requires its owning enrollment worker to finish release.
                if is_qualified:
                    is_pending = bool(prefix) and not is_source_released(paths["root"], proof)
                else:
                    is_pending = has_pending_writer_capture(source_paths["root"])
                if is_pending:
                    yield f"{prefix}writer_capture_pending"
            except (OSError, RuntimeError, ValueError, KeyError, TypeError):
                yield f"{prefix}writer_capture_unavailable"
            for directory in directories:
                root = source_paths[directory]
                try:
                    with closing(iter_evidence_files(root, recursive=True)) as evidence:
                        for path in evidence:
                            yield f"{prefix}{directory}:{path.stem}"
                except OSError:
                    yield f"{prefix}{directory}:unavailable"
        membership = responsibility_root(paths["root"])
        if is_path_present(membership):
            try:
                if Ledger(membership, is_observation=read_only).has_members(read_only=read_only):
                    yield "recovery_responsibilities"
            except (OSError, RuntimeError, ValueError, KeyError, TypeError):
                yield "recovery_responsibilities_unavailable"

    def binding_state(self, binding: ProjectBinding, *, runtime_id: str | None = None) -> str:
        registration = (
            self.registration_status(binding)
            if runtime_id is None
            else self.registration_status(binding, runtime_id=runtime_id)
        )
        registration_state = registration["state"]
        if registration_state == "superseded":
            return "superseded"
        if binding.enabled:
            return "enabled"
        return "draining" if self.binding_blockers(binding, read_only=runtime_id is not None) else "disabled"

    def load_cursor(self) -> str | None:
        if not self.paths["cursor"].exists():
            return None
        cursor = read_json(self.paths["cursor"]).get("cursor", {})
        value = cursor.get("next_project_id")
        return value if isinstance(value, str) else None

    def save_cursor(self, project_id: str | None) -> None:
        try:
            value = read_json(self.paths["cursor"])
            cursor = value.get("cursor", {}) if isinstance(value, dict) else {}
        except (FileNotFoundError, OSError, TypeError, ValueError):
            cursor = {}
        if not isinstance(cursor, dict):
            cursor = {}
        cursor.update({"next_project_id": project_id, "updated_at": utc_now()})
        atomic_replace(self.paths["cursor"], {"cursor": cursor})

    def load_maintenance_cursor(self) -> str | None:
        try:
            value = read_json(self.paths["cursor"]).get("cursor", {})
        except (FileNotFoundError, OSError, TypeError, ValueError):
            return None
        cursor = value.get("maintenance_next_project_id") if isinstance(value, dict) else None
        return cursor if isinstance(cursor, str) else None

    def save_maintenance_cursor(self, project_id: str | None) -> None:
        try:
            value = read_json(self.paths["cursor"])
            cursor = value.get("cursor", {}) if isinstance(value, dict) else {}
        except (FileNotFoundError, OSError, TypeError, ValueError):
            cursor = {}
        if not isinstance(cursor, dict):
            cursor = {}
        cursor.update({"maintenance_next_project_id": project_id, "updated_at": utc_now()})
        atomic_replace(self.paths["cursor"], {"cursor": cursor})

    def pending_launch_identities(self) -> set[tuple[str, str]]:
        """Return pending ``(project_id, attempt_id)`` handoff identities."""
        return set(self.pending_launch_handoffs)

    def pending_launch_wait_seconds(self, maximum: float) -> float:
        """Bound an agent sleep by the earliest in-process handoff deadline."""
        if maximum < 0:
            raise ValueError("maximum wait must not be negative")
        project_io_executor = getattr(self, "project_io_executor", None)
        if project_io_executor is not None:
            try:
                isolation = project_io_executor.status_view()
                if (
                    isolation["active_worker_count"] > isolation["overdue_worker_count"]
                    or project_io_executor.has_ready_result()
                ):
                    maximum = min(maximum, 0.05)
            except (OSError, RuntimeError, ValueError, KeyError, TypeError):
                pass
        if not self.pending_launch_handoffs:
            return maximum
        now = time.monotonic()
        earliest: float | None = None
        for pending in self.pending_launch_handoffs.values():
            handoff = getattr(pending, "handoff", pending)
            deadline = getattr(pending, "deadline", None)
            if deadline is None:
                deadline = getattr(handoff, "deadline", None)
            if isinstance(deadline, (int, float)):
                retry_not_before = getattr(pending, "retry_not_before", 0.0)
                wake_at = max(deadline, retry_not_before) if isinstance(retry_not_before, (int, float)) else deadline
                earliest = wake_at if earliest is None else min(earliest, wake_at)
        if earliest is None:
            return maximum
        return min(maximum, max(0.0, earliest - now))

    def execution_context(self, cfg: RootConfig) -> ExecutionContext:
        """Pair project operations with the shared machine reservation backend when registered."""
        return ExecutionContext(cfg, self, self.matching_binding(cfg))

    def resolve_project_binding(self, shared_root: str | Path) -> ProjectBinding:
        """Resolve and validate the unique local binding for a shared project root."""
        root = Path(shared_root).expanduser().resolve()
        identity_path = shared_paths(root)["project"] / "identity.json"
        if not identity_path.exists():
            raise ValueError(f"qexp project identity is missing: {identity_path}")
        identity = read_json(identity_path).get("project")
        if not isinstance(identity, dict):
            raise ValueError(f"qexp project identity is malformed: {identity_path}")
        stable_id = identity.get("project_id")
        identity_root = identity.get("shared_root")
        if not isinstance(stable_id, str) or not stable_id:
            raise ValueError(f"qexp project identity has no stable project ID: {identity_path}")
        if not isinstance(identity_root, str) or Path(identity_root).expanduser().resolve() != root:
            raise ValueError("project identity shared_root does not match the canonical shared root.")

        _, bindings = self.load_registry()
        project_matches = [binding for binding in bindings if binding.project_id == stable_id]
        root_matches = [binding for binding in bindings if binding.shared_root == root]
        matches = [binding for binding in project_matches if binding.shared_root == root]
        if len(project_matches) > 1 or len(root_matches) > 1:
            candidates = project_matches or root_matches
            machines = ", ".join(sorted(binding.machine_name for binding in candidates))
            raise RuntimeError(f"local project binding is ambiguous for {root}: {machines}.")
        if project_matches and root_matches and project_matches[0] != root_matches[0]:
            raise RuntimeError(f"machine registry binding does not match Project truth for {root}.")
        if not matches:
            for record_path in sorted(shared_paths(root)["machines"].glob("*/machine.json")):
                try:
                    record = read_json(record_path)
                    machine = record.get("machine") if isinstance(record, dict) else None
                except (OSError, TypeError, ValueError):
                    raise ValueError(f"qexp machine record is malformed: {record_path}") from None
                if not isinstance(machine, dict) or machine.get("agent_runtime") != "machine":
                    command = shlex.join(
                        [
                            "qexp",
                            "admin",
                            "migrate",
                            "agent",
                            "--project",
                            str(root),
                            "--machine",
                            record_path.parent.name,
                        ]
                    )
                    raise ValueError(f"legacy project metadata detected; run '{command}'.")
            raise ProjectBindingRequiredError(
                f"no local project binding exists for {root}; run 'qexp project register {root}'."
            )
        if len(matches) > 1:
            machines = ", ".join(sorted(binding.machine_name for binding in matches))
            raise RuntimeError(f"local project binding is ambiguous for {root}: {machines}.")

        binding = matches[0]
        cfg = load_root_config(root, binding.machine_name, require_initialized=True)
        record = load_machine_record(cfg)
        machine = record.get("machine", {}) if isinstance(record, dict) else {}
        if not isinstance(machine, dict):
            raise ValueError(f"machine record for {binding.machine_name!r} is malformed in {root}.")
        if (
            machine.get("machine_name") != binding.machine_name
            or machine.get("project_id") != binding.project_id
            or machine.get("shared_root") != str(root)
        ):
            raise ValueError(f"local binding for machine {binding.machine_name!r} does not match Project truth.")
        if machine.get("agent_runtime") != "machine":
            command = shlex.join(
                [
                    "qexp",
                    "admin",
                    "migrate",
                    "agent",
                    "--project",
                    str(root),
                    "--machine",
                    binding.machine_name,
                ]
            )
            raise ValueError(f"legacy project metadata detected; run '{command}'.")
        return binding

    def verified_execution_context(self, shared_root: str | Path) -> ExecutionContext:
        """Build an operational context from the binding-owned local runtime partition."""
        binding = self.resolve_project_binding(shared_root)
        local_root = self.project_paths(binding.project_id)["root"]
        cfg = load_root_config(
            binding.shared_root,
            binding.machine_name,
            local_root,
            require_initialized=True,
        )
        return ExecutionContext(cfg, self, binding)

    def claim_permitted(self, binding: ProjectBinding) -> bool:
        """Revalidate that an unchanged binding remains enabled for a new claim."""
        with self.registry_guard():
            _, bindings = self.load_registry()
        return any(item == binding and item.enabled and self.binding_write_eligible(item) for item in bindings)

    @contextmanager
    def enabled_claim_guard(self, binding: ProjectBinding) -> Iterator[bool]:
        """Fence a claim to an enabled binding's current registration generation."""
        with self.registry_guard():
            _, bindings = self.load_registry()
            if not any(item == binding and item.enabled for item in bindings):
                yield False
                return
            with self.binding_write_guard(binding) as is_eligible:
                yield is_eligible

    def matching_binding(self, cfg: RootConfig) -> ProjectBinding | None:
        _, bindings = self.load_registry()
        identity_path = shared_paths(cfg.shared_root)["project"] / "identity.json"
        if not identity_path.exists():
            return None
        project_id = read_json(identity_path).get("project", {}).get("project_id")
        for binding in bindings:
            if (
                binding.project_id == project_id
                and binding.shared_root == cfg.shared_root
                and binding.machine_name == cfg.machine_name
            ):
                return binding
        return None
