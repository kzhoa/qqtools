"""Machine configuration store and ``config.lock`` (Rank 20) owner for ``qexp.machine``."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import IntEnum
from typing import Any, Final, Literal

from ..kernel import (
    ExpectedRevision,
    ExternalVramPolicy,
    MachineName,
    Revision,
    RuntimeId,
    ValidationError,
    format_utc_seconds,
    is_valid_utc_timestamp,
    require_finite_float,
    require_strict_bool,
    require_strict_int,
)
from ..storage import (
    InvalidFileTypeError,
    LockHierarchy,
    LockKey,
    RecordSizeError,
    StrictJsonError,
    SymlinkRejectedError,
    atomic_replace_json,
    ensure_directory,
    fsync_directory,
    read_json_limited,
)
from .errors import BusyLockYield, MachineConfigError, MachineIdentityError, MachineReasonCode
from .identity import _validate_record_exact_keys, require_archived_replacement_transaction
from .idle_config import (
    DEFAULT_IDLE_DELAY_SECONDS,
    DEFAULT_STOP_TIMEOUT_SECONDS,
    IDLE_CONFIG_MAX_BYTES,
    IdleJobConfig,
    validate_idle_job_config,
)
from .idle_config import load_idle_job_config_readonly as _load_idle_job_config_readonly
from .paths import MACHINE_SCHEMA_VERSION, MachinePaths
from .registry import LocalRegistryLockRank, ProjectRegistry

CONFIG_MAX_BYTES: Final[int] = 16_384
_UNSET: Final[Any] = object()


class LocalConfigLockRank(IntEnum):
    """Local lock rank owned exclusively by ``machine/config.py``."""

    CONFIG = 20


AgentMode = Literal["daemon", "on_demand"]
ExternalVramPolicyValue = Literal["prefer-clean", "skip-busy", "ignore"]
DEFAULT_EXTERNAL_VRAM_POLICY: Final[ExternalVramPolicyValue] = "prefer-clean"
DEFAULT_EXTERNAL_VRAM_THRESHOLD_MIB: Final[int] = 1024
MIN_LOG_MAX_BYTES: Final[int] = 64 * 1024
DEFAULT_LOG_MAX_BYTES: Final[int] = 10 * 1024 * 1024
MAX_LOG_MAX_BYTES: Final[int] = 1024 * 1024 * 1024
_VALID_AGENT_MODES: Final[frozenset[str]] = frozenset({"daemon", "on_demand"})
_VALID_EXTERNAL_VRAM_POLICIES: Final[frozenset[str]] = frozenset(p.value for p in ExternalVramPolicy)
_CONFIG_KEYS: Final[frozenset[str]] = frozenset(
    {"schema_version", "revision", "machine_name", "agent_mode", "loop_interval_s", "updated_at"}
)
_OPTIONAL_CONFIG_KEYS: Final[frozenset[str]] = frozenset(
    {"external_vram_policy", "external_vram_threshold_mib", "log_max_bytes"}
)


def _validate_exact_keys(data: object, expected: frozenset[str], record_name: str) -> Mapping[str, object]:
    return _validate_record_exact_keys(data, expected, record_name, error_cls=MachineConfigError, code_prefix="config")


def _resolve_timestamp(now_iso: str | None) -> str:
    timestamp = format_utc_seconds(datetime.now(timezone.utc)) if now_iso is None else now_iso
    if type(timestamp) is not str or not is_valid_utc_timestamp(timestamp):
        raise MachineConfigError(
            "invalid_config_timestamp",
            f"updated_at must be a strict ISO-8601 UTC timestamp, got {timestamp!r}.",
        )
    return timestamp


@dataclass(frozen=True, slots=True)
class AgentConfig:
    """Authoritative machine agent configuration persisted in ``config.json``."""

    schema_version: Literal[2]
    revision: Revision
    machine_name: MachineName
    agent_mode: AgentMode
    loop_interval_s: float = 5.0
    updated_at: str = ""
    external_vram_policy: ExternalVramPolicyValue = DEFAULT_EXTERNAL_VRAM_POLICY
    external_vram_threshold_mib: int = DEFAULT_EXTERNAL_VRAM_THRESHOLD_MIB
    log_max_bytes: int = DEFAULT_LOG_MAX_BYTES

    def __post_init__(self) -> None:
        try:
            version = require_strict_int(self.schema_version, "config.schema_version", min_value=1)
        except ValidationError as exc:
            raise MachineConfigError("invalid_config_schema_version", exc.message) from exc
        if version != MACHINE_SCHEMA_VERSION:
            raise MachineConfigError(
                "invalid_config_schema_version",
                f"config.schema_version must be {MACHINE_SCHEMA_VERSION}, got {version}.",
            )
        if type(self.revision) is not Revision:
            raise MachineConfigError(
                "invalid_config_revision",
                f"config.revision must be Revision, got {type(self.revision).__name__}.",
            )
        if type(self.machine_name) is not MachineName:
            raise MachineConfigError(
                "invalid_machine_name",
                f"config.machine_name must be MachineName, got {type(self.machine_name).__name__}.",
            )
        if type(self.agent_mode) is not str or self.agent_mode not in _VALID_AGENT_MODES:
            raise MachineConfigError(
                "invalid_agent_mode",
                f"config.agent_mode must be one of {sorted(_VALID_AGENT_MODES)}, got {self.agent_mode!r}.",
            )
        try:
            interval = require_finite_float(self.loop_interval_s, "config.loop_interval_s")
        except ValidationError as exc:
            raise MachineConfigError("invalid_loop_interval", exc.message) from exc
        if interval <= 0.0:
            raise MachineConfigError(
                "invalid_loop_interval",
                f"config.loop_interval_s must be strictly positive, got {interval!r}.",
            )
        if type(self.updated_at) is not str:
            raise MachineConfigError(
                "invalid_config_timestamp",
                f"config.updated_at must be a str, got {type(self.updated_at).__name__}.",
            )
        if self.updated_at != "" and not is_valid_utc_timestamp(self.updated_at):
            raise MachineConfigError(
                "invalid_config_timestamp",
                f"config.updated_at must be empty or a strict ISO-8601 UTC timestamp, got {self.updated_at!r}.",
            )
        if type(self.external_vram_policy) is not str or self.external_vram_policy not in _VALID_EXTERNAL_VRAM_POLICIES:
            raise MachineConfigError(
                "invalid_external_vram_policy",
                (
                    f"config.external_vram_policy must be one of {sorted(_VALID_EXTERNAL_VRAM_POLICIES)}, "
                    f"got {self.external_vram_policy!r}."
                ),
            )
        try:
            require_strict_int(self.external_vram_threshold_mib, "config.external_vram_threshold_mib", min_value=1)
        except ValidationError as exc:
            raise MachineConfigError("invalid_external_vram_threshold_mib", exc.message) from exc
        try:
            require_strict_int(
                self.log_max_bytes,
                "config.log_max_bytes",
                min_value=MIN_LOG_MAX_BYTES,
                max_value=MAX_LOG_MAX_BYTES,
            )
        except ValidationError as exc:
            raise MachineConfigError("invalid_log_max_bytes", exc.message) from exc

    def to_dict(self) -> dict[str, object]:
        """Serialize to canonical JSON-compatible dictionary."""
        return {
            "schema_version": self.schema_version,
            "revision": self.revision.value,
            "machine_name": self.machine_name.value,
            "agent_mode": self.agent_mode,
            "loop_interval_s": self.loop_interval_s,
            "updated_at": self.updated_at,
            "external_vram_policy": self.external_vram_policy,
            "external_vram_threshold_mib": self.external_vram_threshold_mib,
            "log_max_bytes": self.log_max_bytes,
        }

    @classmethod
    def from_dict(cls, data: object) -> AgentConfig:
        """Strictly validate and parse a ``config.json`` dictionary."""
        if not isinstance(data, Mapping):
            raise MachineConfigError("invalid_config_record", f"config must be a mapping, got {type(data).__name__}.")
        present = set(data.keys())
        missing = sorted(_CONFIG_KEYS - present)
        extra = sorted(present - (_CONFIG_KEYS | _OPTIONAL_CONFIG_KEYS))
        if missing or extra:
            raise MachineConfigError(
                "invalid_config_keys",
                f"config keys mismatch (missing={missing}, extra={extra}).",
            )
        mapping = data
        try:
            version = require_strict_int(mapping["schema_version"], "config.schema_version", min_value=1)
            rev_int = require_strict_int(mapping["revision"], "config.revision", min_value=0)
            machine_name = MachineName(mapping["machine_name"])  # type: ignore[arg-type]
            loop_interval_s = require_finite_float(mapping["loop_interval_s"], "config.loop_interval_s")
        except ValidationError as exc:
            raise MachineConfigError("invalid_config_field", exc.message) from exc
        if version != MACHINE_SCHEMA_VERSION:
            raise MachineConfigError(
                "invalid_config_schema_version",
                f"config.schema_version must be {MACHINE_SCHEMA_VERSION}, got {version}.",
            )
        agent_mode = mapping["agent_mode"]
        if type(agent_mode) is not str or agent_mode not in _VALID_AGENT_MODES:
            raise MachineConfigError(
                "invalid_agent_mode",
                f"config.agent_mode must be one of {sorted(_VALID_AGENT_MODES)}, got {agent_mode!r}.",
            )
        updated_at = mapping["updated_at"]
        if type(updated_at) is not str:
            raise MachineConfigError(
                "invalid_config_timestamp",
                f"config.updated_at must be a str, got {type(updated_at).__name__}.",
            )
        ext_policy = mapping.get("external_vram_policy", DEFAULT_EXTERNAL_VRAM_POLICY)
        ext_threshold = mapping.get("external_vram_threshold_mib", DEFAULT_EXTERNAL_VRAM_THRESHOLD_MIB)
        log_max_bytes = mapping.get("log_max_bytes", DEFAULT_LOG_MAX_BYTES)
        return cls(
            schema_version=2,
            revision=Revision(rev_int),
            machine_name=machine_name,
            agent_mode=agent_mode,  # type: ignore[arg-type]
            loop_interval_s=loop_interval_s,
            updated_at=updated_at,
            external_vram_policy=ext_policy,  # type: ignore[arg-type]
            external_vram_threshold_mib=ext_threshold,  # type: ignore[arg-type]
            log_max_bytes=log_max_bytes,  # type: ignore[arg-type]
        )


class MachineConfigStore:
    """Single owner of ``locks/config.lock`` (Rank 20) coordinating ``config.json`` and idle-job mutual exclusion."""

    def __init__(self, paths: MachinePaths) -> None:
        self._paths = paths
        self._lock_hierarchy = LockHierarchy()

    @property
    def paths(self) -> MachinePaths:
        return self._paths

    def _lock_key(self) -> LockKey:
        return LockKey("local", int(LocalConfigLockRank.CONFIG), self._paths.config_lock)

    def _is_idle_job_enabled_readonly(self) -> bool:
        idle_config = _load_idle_job_config_readonly(self._paths)
        return False if idle_config is None else idle_config.enabled

    def load_idle_job_config_readonly(self) -> IdleJobConfig | None:
        """Read and validate ``idle-job/config.json`` without writes or lock creation."""
        return _load_idle_job_config_readonly(self._paths)

    def _check_expected_revision(self, actual: Revision, expected: ExpectedRevision | None) -> None:
        if expected is None:
            return
        if type(expected) is not ExpectedRevision:
            raise MachineConfigError(
                "invalid_expected_revision",
                f"Expected ExpectedRevision or None, got {type(expected).__name__}.",
            )
        if not expected.matches(actual):
            raise MachineConfigError(
                MachineReasonCode.CAS_CONFLICT.value,
                f"Config revision conflict: expected {expected.value.value}, actual {actual.value}.",
                reason=MachineReasonCode.CAS_CONFLICT.to_reason_ref(),
                details={"expected_revision": expected.value.value, "actual_revision": actual.value},
            )

    def _write_config(self, config: AgentConfig) -> None:
        ensure_directory(self._paths.root, mode=0o755)
        atomic_replace_json(
            self._paths.config_file,
            config.to_dict(),
            max_bytes=CONFIG_MAX_BYTES,
            mode=0o644,
        )
        fsync_directory(self._paths.root)

    def _write_idle_job_config(self, idle_config: IdleJobConfig) -> None:
        dir_existed = self._paths.idle_job_dir.exists()
        ensure_directory(self._paths.idle_job_dir, mode=0o755)
        atomic_replace_json(
            self._paths.idle_job_config_file,
            idle_config.to_dict(),
            max_bytes=IDLE_CONFIG_MAX_BYTES,
            mode=0o644,
        )
        fsync_directory(self._paths.idle_job_dir)
        if not dir_existed:
            fsync_directory(self._paths.root)

    def load_readonly(self) -> AgentConfig | None:
        """Read and validate ``config.json`` without writes or lock creation."""
        try:
            raw = read_json_limited(
                self._paths.config_file,
                max_bytes=CONFIG_MAX_BYTES,
                record_type="agent_config",
            )
        except (FileNotFoundError, NotADirectoryError):
            return None
        except (SymlinkRejectedError, InvalidFileTypeError, RecordSizeError, StrictJsonError, OSError) as exc:
            raise MachineConfigError(
                "config_corrupt",
                f"Failed to read {self._paths.config_file}: {exc}",
            ) from exc
        return AgentConfig.from_dict(raw)

    def _require_matching_registry(self, registry: ProjectRegistry) -> None:
        if type(registry) is not ProjectRegistry:
            raise MachineConfigError(
                "invalid_registry",
                f"Expected ProjectRegistry, got {type(registry).__name__}.",
            )
        if registry.paths.root != self._paths.root:
            raise MachineConfigError(
                "registry_runtime_root_mismatch",
                (
                    f"Registry runtime root does not match config runtime root: "
                    f"config={self._paths.root}, registry={registry.paths.root}."
                ),
                details={
                    "config_runtime_root": os.fspath(self._paths.root),
                    "registry_runtime_root": os.fspath(registry.paths.root),
                },
            )

    def _check_machine_name_conflicts(self, registry: ProjectRegistry, new_name: MachineName) -> None:
        snapshot = registry.load_uncached()
        conflicts = [binding.project_id.value for binding in snapshot.bindings if binding.machine_name != new_name]
        if conflicts:
            raise MachineConfigError(
                MachineReasonCode.NAME_MISMATCH.value,
                (
                    f"Cannot rename machine to {new_name.value!r}: "
                    f"existing bindings use a different machine name ({', '.join(conflicts)})."
                ),
                reason=MachineReasonCode.NAME_MISMATCH.to_reason_ref(),
                details={"conflicting_projects": tuple(conflicts)},
            )

    def save_config(
        self,
        config: AgentConfig,
        *,
        expected_revision: ExpectedRevision | None = None,
        registry: ProjectRegistry | None = None,
        blocking: bool = True,
    ) -> AgentConfig | BusyLockYield:
        """Persist ``config.json`` under Rank 20 (and Rank 30 when changing ``machine_name``)."""
        if type(config) is not AgentConfig:
            raise MachineConfigError("invalid_config_record", f"Expected AgentConfig, got {type(config).__name__}.")
        if registry is not None:
            self._require_matching_registry(registry)
        with self._lock_hierarchy.exclusive(self._lock_key(), blocking=blocking, create=True) as acq:
            if not acq.acquired:
                return BusyLockYield(lock_name="config")
            current = self.load_readonly()
            actual_revision = Revision(0) if current is None else current.revision
            self._check_expected_revision(actual_revision, expected_revision)
            if config.agent_mode == "on_demand" and self._is_idle_job_enabled_readonly():
                raise MachineConfigError(
                    "idle_job_conflict",
                    "Cannot set agent_mode='on_demand' while idle-job/config.json has enabled=True.",
                )
            next_revision = config.revision if current is None else current.revision.next()
            persisted = AgentConfig(
                schema_version=2,
                revision=next_revision,
                machine_name=config.machine_name,
                agent_mode=config.agent_mode,
                loop_interval_s=config.loop_interval_s,
                updated_at=config.updated_at,
                external_vram_policy=config.external_vram_policy,
                external_vram_threshold_mib=config.external_vram_threshold_mib,
                log_max_bytes=config.log_max_bytes,
            )
            if current is not None and config.machine_name != current.machine_name:
                if registry is None:
                    raise MachineConfigError(
                        "machine_name_change_requires_rename_machine",
                        (
                            f"Cannot change machine_name from {current.machine_name.value!r} to "
                            f"{config.machine_name.value!r} via save_config() without registry; "
                            "use rename_machine() or pass registry."
                        ),
                    )
                registry_key = LockKey("local", int(LocalRegistryLockRank.REGISTRY), self._paths.registry_lock)
                with self._lock_hierarchy.exclusive(registry_key, blocking=blocking, create=True) as reg_acq:
                    if not reg_acq.acquired:
                        return BusyLockYield(lock_name="registry")
                    self._check_machine_name_conflicts(registry, config.machine_name)
                    self._write_config(persisted)
                    return persisted
            self._write_config(persisted)
            return persisted

    def set_agent_mode(
        self,
        mode: AgentMode,
        *,
        expected_revision: ExpectedRevision | None = None,
        now_iso: str | None = None,
        blocking: bool = True,
    ) -> AgentConfig | BusyLockYield:
        """Update ``agent_mode`` under Rank 20 while rejecting ``on_demand`` when idle job is enabled."""
        if type(mode) is not str or mode not in _VALID_AGENT_MODES:
            raise MachineConfigError(
                "invalid_agent_mode",
                f"agent_mode must be one of {sorted(_VALID_AGENT_MODES)}, got {mode!r}.",
            )
        timestamp = _resolve_timestamp(now_iso)
        with self._lock_hierarchy.exclusive(self._lock_key(), blocking=blocking, create=True) as acq:
            if not acq.acquired:
                return BusyLockYield(lock_name="config")
            current = self.load_readonly()
            if current is None:
                raise MachineConfigError(
                    "config_missing",
                    "Cannot update agent_mode before config.json is initialized.",
                )
            self._check_expected_revision(current.revision, expected_revision)
            if mode == "on_demand" and self._is_idle_job_enabled_readonly():
                raise MachineConfigError(
                    "idle_job_conflict",
                    "Cannot set agent_mode='on_demand' while idle-job/config.json has enabled=True.",
                )
            updated = AgentConfig(
                schema_version=2,
                revision=current.revision.next(),
                machine_name=current.machine_name,
                agent_mode=mode,  # type: ignore[arg-type]
                loop_interval_s=current.loop_interval_s,
                updated_at=timestamp,
                external_vram_policy=current.external_vram_policy,
                external_vram_threshold_mib=current.external_vram_threshold_mib,
                log_max_bytes=current.log_max_bytes,
            )
            self._write_config(updated)
            return updated

    def rename_machine(
        self,
        new_name: MachineName,
        *,
        registry: ProjectRegistry,
        expected_revision: ExpectedRevision | None = None,
        now_iso: str | None = None,
        blocking: bool = True,
    ) -> AgentConfig | BusyLockYield:
        """Rename the machine acquiring locks strictly in ascending order ``CONFIG(20) -> REGISTRY(30)``."""
        if type(new_name) is not MachineName:
            raise MachineConfigError(
                "invalid_machine_name",
                f"Expected MachineName, got {type(new_name).__name__}.",
            )
        self._require_matching_registry(registry)
        timestamp = _resolve_timestamp(now_iso)
        config_key = self._lock_key()
        registry_key = LockKey("local", int(LocalRegistryLockRank.REGISTRY), self._paths.registry_lock)
        with self._lock_hierarchy.exclusive(config_key, blocking=blocking, create=True) as cfg_acq:
            if not cfg_acq.acquired:
                return BusyLockYield(lock_name="config")
            current = self.load_readonly()
            if current is None:
                raise MachineConfigError(
                    "config_missing",
                    "Cannot rename machine before config.json is initialized.",
                )
            self._check_expected_revision(current.revision, expected_revision)
            with self._lock_hierarchy.exclusive(registry_key, blocking=blocking, create=True) as reg_acq:
                if not reg_acq.acquired:
                    return BusyLockYield(lock_name="registry")
                if current.machine_name != new_name:
                    self._check_machine_name_conflicts(registry, new_name)
                updated = AgentConfig(
                    schema_version=2,
                    revision=current.revision.next(),
                    machine_name=new_name,
                    agent_mode=current.agent_mode,
                    loop_interval_s=current.loop_interval_s,
                    updated_at=timestamp,
                    external_vram_policy=current.external_vram_policy,
                    external_vram_threshold_mib=current.external_vram_threshold_mib,
                    log_max_bytes=current.log_max_bytes,
                )
                self._write_config(updated)
                return updated

    def set_idle_job_config(
        self,
        config: IdleJobConfig | None = None,
        *,
        enabled: bool | None = None,
        command: str | None = None,
        gpu_ids: Sequence[int] | None = None,
        idle_delay_seconds: int | float | None = None,
        stop_timeout_seconds: int | float | None = None,
        working_directory: str | None | object = _UNSET,
        expected_revision: ExpectedRevision | None = None,
        now_iso: str | None = None,
        blocking: bool = True,
    ) -> IdleJobConfig | BusyLockYield:
        """Persist ``idle-job/config.json`` under Rank 20 with bidirectional ``on_demand`` mutual exclusion.

        When updating via keyword arguments (e.g. ``enabled=False``), omitted fields preserve
        existing persisted values and ``revision`` increments monotonically. Does not modify
        ``preemptible-lease.json``.
        """
        has_field_overrides = any(
            value is not None for value in (enabled, command, gpu_ids, idle_delay_seconds, stop_timeout_seconds)
        ) or (working_directory is not _UNSET)
        if config is not None:
            if type(config) is not IdleJobConfig:
                raise MachineConfigError(
                    "invalid_idle_job_config",
                    f"Expected IdleJobConfig or None, got {type(config).__name__}.",
                )
            if has_field_overrides:
                raise MachineConfigError(
                    "invalid_idle_job_config",
                    "Pass either an IdleJobConfig object or individual field overrides, not both.",
                )
        elif gpu_ids is not None and (
            isinstance(gpu_ids, (str, bytes, bytearray, Mapping)) or not isinstance(gpu_ids, Sequence)
        ):
            raise MachineConfigError(
                "invalid_gpu_ids",
                f"gpu_ids must be a sequence of ints, got {type(gpu_ids).__name__}.",
            )
        _resolve_timestamp(now_iso)
        with self._lock_hierarchy.exclusive(self._lock_key(), blocking=blocking, create=True) as acq:
            if not acq.acquired:
                return BusyLockYield(lock_name="config")
            current_idle = _load_idle_job_config_readonly(self._paths)
            actual_revision = Revision(0) if current_idle is None else current_idle.revision
            self._check_expected_revision(actual_revision, expected_revision)
            current_agent = self.load_readonly()
            agent_mode = None if current_agent is None else current_agent.agent_mode
            if config is not None:
                next_revision = config.revision if current_idle is None else current_idle.revision.next()
                candidate = IdleJobConfig(
                    schema_version=2,
                    revision=next_revision,
                    enabled=config.enabled,
                    command=config.command,
                    gpu_ids=config.gpu_ids,
                    idle_delay_seconds=config.idle_delay_seconds,
                    stop_timeout_seconds=config.stop_timeout_seconds,
                    working_directory=config.working_directory,
                )
            else:
                next_revision = Revision(1) if current_idle is None else current_idle.revision.next()
                next_enabled = (False if current_idle is None else current_idle.enabled) if enabled is None else enabled
                next_command = ("" if current_idle is None else current_idle.command) if command is None else command
                next_gpu_ids = (
                    ((-1,) if current_idle is None else current_idle.gpu_ids) if gpu_ids is None else tuple(gpu_ids)
                )
                next_idle_delay = (
                    (DEFAULT_IDLE_DELAY_SECONDS if current_idle is None else current_idle.idle_delay_seconds)
                    if idle_delay_seconds is None
                    else idle_delay_seconds
                )
                next_stop_timeout = (
                    (DEFAULT_STOP_TIMEOUT_SECONDS if current_idle is None else current_idle.stop_timeout_seconds)
                    if stop_timeout_seconds is None
                    else stop_timeout_seconds
                )
                next_working_dir = (
                    (None if current_idle is None else current_idle.working_directory)
                    if working_directory is _UNSET
                    else working_directory
                )
                candidate = IdleJobConfig(
                    schema_version=2,
                    revision=next_revision,
                    enabled=next_enabled,
                    command=next_command,
                    gpu_ids=next_gpu_ids,
                    idle_delay_seconds=next_idle_delay,
                    stop_timeout_seconds=next_stop_timeout,
                    working_directory=next_working_dir,  # type: ignore[arg-type]
                )
            validated = validate_idle_job_config(candidate, agent_mode=agent_mode)
            self._write_idle_job_config(validated)
            return validated

    def set_idle_job_enabled_guard(
        self,
        enabled: bool,
        *,
        blocking: bool = True,
    ) -> None | BusyLockYield:
        """Guard enabling idle-job under Rank 20 against ``agent_mode == 'on_demand'``."""
        try:
            require_strict_bool(enabled, "enabled")
        except ValidationError as exc:
            raise MachineConfigError("invalid_idle_job_enabled", exc.message) from exc
        with self._lock_hierarchy.exclusive(self._lock_key(), blocking=blocking, create=True) as acq:
            if not acq.acquired:
                return BusyLockYield(lock_name="config")
            current = self.load_readonly()
            if enabled and current is not None and current.agent_mode == "on_demand":
                raise MachineConfigError(
                    "idle_job_conflict",
                    "Cannot enable idle job while agent_mode='on_demand'.",
                )
            return None

    def write_replacement_config_locked(self, config: AgentConfig, *, runtime_id: RuntimeId) -> AgentConfig:
        """Persist replacement ``config.json`` under caller-held Rank 20 (``CONFIG``)."""
        self._lock_hierarchy.assert_held(self._lock_key(), min_mode="exclusive")
        try:
            require_archived_replacement_transaction(self._paths, runtime_id)
        except MachineIdentityError as exc:
            raise MachineConfigError(exc.code, exc.message) from exc
        if type(config) is not AgentConfig:
            raise MachineConfigError("invalid_config_record", f"Expected AgentConfig, got {type(config).__name__}.")
        if config.agent_mode == "on_demand" and self._is_idle_job_enabled_readonly():
            raise MachineConfigError(
                "idle_job_conflict",
                "Cannot set agent_mode='on_demand' while idle-job/config.json has enabled=True.",
            )
        self._write_config(config)
        return config


__all__ = (
    "CONFIG_MAX_BYTES",
    "DEFAULT_LOG_MAX_BYTES",
    "IDLE_CONFIG_MAX_BYTES",
    "MAX_LOG_MAX_BYTES",
    "MIN_LOG_MAX_BYTES",
    "AgentConfig",
    "AgentMode",
    "LocalConfigLockRank",
    "MachineConfigStore",
)
