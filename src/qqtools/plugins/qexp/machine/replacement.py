"""Staged host-bound identity replacement and read-only diagnosis for ``qexp.machine``."""

from __future__ import annotations

import os
import secrets
import stat
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass, fields, replace
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal

from .. import kernel, storage
from . import capacity, config, errors, identity, idle_config, lifecycle, paths, registry

REPLACEMENT_TRANSACTION_MAX_BYTES: Final[int] = 4_096
REPLACEMENT_ARCHIVE_MANIFEST_MAX_BYTES: Final[int] = 16_384
_SCHEDULER_LOCK_RANK: Final[int] = 10
_ARCHIVE_ENTRIES: Final[tuple[str, ...]] = tuple(
    "identity.json current-generation.json config.json gpu-policy.json cpu-policy.json "
    "projects-registry.json preemptible-lease.json agent responsibilities project-recovery "
    "idle-job evidence diagnostics observation-cache".split()
)
_ISOLATION_EPOCH_ENTRY: Final[str] = "isolation/epoch.json"
_ARCHIVE_ENTRY_SET = frozenset((*_ARCHIVE_ENTRIES, _ISOLATION_EPOCH_ENTRY))
_WORKER_SLOT_COUNT: Final[int] = 4
_TX_KEYS = frozenset(
    "schema_version transaction_id stage old_runtime_id new_runtime_id new_seed "
    "host_id machine_name agent_mode loop_interval_s archive_dir_name started_at updated_at".split()
)
_TX_OPTIONAL_KEYS = frozenset(("external_vram_policy", "external_vram_threshold_mib", "log_max_bytes"))
_MANIFEST_KEYS = frozenset(
    "schema_version transaction_id old_runtime_id new_runtime_id archived_entries archived_at".split()
)
_AGENT_MODES = frozenset(("daemon", "on_demand"))
_STAGES = frozenset(("staged", "archived", "published"))
_IO_ERRORS = (
    storage.SymlinkRejectedError,
    storage.InvalidFileTypeError,
    storage.RecordSizeError,
    storage.StrictJsonError,
    OSError,
)
IdentityStatus = Literal["fresh", "healthy", "host_mismatch", "corrupt", "incomplete_replacement", "legacy_or_conflict"]
ReplacementStage = Literal["staged", "archived", "published"]
_IdentityError = errors.MachineIdentityError
_Reasons = errors.MachineReasonCode


def _encode(record: object) -> dict[str, object]:
    payload: dict[str, object] = {}
    for field_info in fields(record):  # type: ignore[arg-type]
        value = getattr(record, field_info.name)
        payload[field_info.name] = (
            list(value)
            if type(value) is tuple
            else (value if value is None or type(value) in (str, int) else value.value)
        )
    return payload


def _require_str(value: object, name: str, max_bytes: int, code: str) -> str:
    try:
        return kernel.require_bounded_utf8(value, name, max_bytes=max_bytes, allow_empty=False, reject_control=True)
    except kernel.ValidationError as exc:
        raise _IdentityError(code, exc.message) from exc


def _require_utc(value: object, name: str) -> None:
    if type(value) is not str or not kernel.is_valid_utc_timestamp(value):
        raise _IdentityError("invalid_replacement_timestamp", f"{name} must be strict ISO-8601 UTC.")


def _validate_common_record(version: object, tx_id: object, old_rid: object, new_rid: object, code: str) -> None:
    if type(version) is not int or version != paths.MACHINE_SCHEMA_VERSION:
        raise _IdentityError("invalid_schema_version", f"schema_version must be {paths.MACHINE_SCHEMA_VERSION}.")
    if type(tx_id) is not kernel.OperationId:
        raise _IdentityError(code, "transaction_id must be OperationId.")
    if old_rid is not None and type(old_rid) is not kernel.RuntimeId:
        raise _IdentityError(code, "old_runtime_id must be RuntimeId or None.")
    if type(new_rid) is not kernel.RuntimeId:
        raise _IdentityError(code, "new_runtime_id must be RuntimeId.")


def _parse_common_mapping(
    data: object,
    keys: frozenset[str],
    name: str,
    code: str,
    *,
    optional: frozenset[str] = frozenset(),
) -> tuple[Mapping[str, object], kernel.OperationId, kernel.RuntimeId | None, kernel.RuntimeId]:
    if not isinstance(data, Mapping) or not storage.inspect_mapping_keys(data, keys, optional=optional).is_exact:
        raise _IdentityError(code, f"{name} keys mismatch.")
    version = data["schema_version"]
    if type(version) is not int or version != paths.MACHINE_SCHEMA_VERSION:
        raise _IdentityError("invalid_schema_version", f"{name}.schema_version must be 2.")
    try:
        old_raw = data["old_runtime_id"]
        old_rid = None if old_raw is None else kernel.RuntimeId(old_raw)  # type: ignore[arg-type]
        return data, kernel.OperationId(data["transaction_id"]), old_rid, kernel.RuntimeId(data["new_runtime_id"])  # type: ignore[arg-type]
    except kernel.ValidationError as exc:
        raise _IdentityError(code, exc.message) from exc


def _read_optional_json(target: Path, max_bytes: int, record_type: str, code: str) -> object | None:
    try:
        return storage.read_json_limited(target, max_bytes=max_bytes, record_type=record_type)
    except (FileNotFoundError, NotADirectoryError):
        return None
    except _IO_ERRORS as exc:
        raise _IdentityError(code, f"Failed to read {target}: {exc}") from exc


def _entry_exists(target: Path) -> bool:
    try:
        os.lstat(target)
        return True
    except FileNotFoundError:
        return False
    except OSError:
        return True


def _current_host_id() -> kernel.HostId:
    try:
        return kernel.HostId(storage.read_host_machine_id())
    except (storage.OsProbeError, kernel.ValidationError) as exc:
        raise _IdentityError("host_id_unavailable", f"Failed to read host machine-id: {exc}") from exc


def _owner_alive(owner: lifecycle.LifecycleOwner) -> bool:
    try:
        status = storage.observe_exact_process(
            owner.pid,
            owner.start_ticks,
            expected_boot_id=owner.boot_id.value,
            expected_pid_ns_inode=storage.read_pid_namespace_inode(),
            expected_host_id=storage.read_host_machine_id(),
        )
    except (storage.OsProbeError, OSError, ValueError):
        return True
    return status.state in {"alive", "unknown"}


def _now_utc() -> str:
    return kernel.format_utc_seconds(datetime.now(timezone.utc))


@dataclass(frozen=True, slots=True)
class IdentityDiagnosis:
    """Read-only diagnosis of machine identity, host continuity, and replacement blockers."""

    status: IdentityStatus
    runtime_root: str
    current_host_id: kernel.HostId
    identity: identity.MachineIdentityRecord | None
    generation: identity.CurrentGenerationRecord | None
    replacement_in_progress: bool
    replacement_stage: str | None
    scheduler_held: bool
    blockers: tuple[kernel.ReasonRef, ...]
    issues: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ReplacementTransaction:
    """Persisted 3-stage replacement state stored at ``replacement-transaction.json``."""

    schema_version: Literal[2]
    transaction_id: kernel.OperationId
    stage: ReplacementStage
    old_runtime_id: kernel.RuntimeId | None
    new_runtime_id: kernel.RuntimeId
    new_seed: str
    host_id: kernel.HostId
    machine_name: kernel.MachineName
    agent_mode: config.AgentMode
    loop_interval_s: float
    archive_dir_name: str
    started_at: str
    updated_at: str
    external_vram_policy: config.ExternalVramPolicyValue = config.DEFAULT_EXTERNAL_VRAM_POLICY
    external_vram_threshold_mib: int = config.DEFAULT_EXTERNAL_VRAM_THRESHOLD_MIB
    log_max_bytes: int | None = None

    def __post_init__(self) -> None:
        _validate_common_record(
            self.schema_version,
            self.transaction_id,
            self.old_runtime_id,
            self.new_runtime_id,
            "invalid_replacement_record",
        )
        if type(self.stage) is not str or self.stage not in _STAGES:
            raise _IdentityError("invalid_replacement_record", f"Invalid stage: {self.stage!r}.")
        if type(self.host_id) is not kernel.HostId or type(self.machine_name) is not kernel.MachineName:
            raise _IdentityError("invalid_replacement_record", "Invalid host_id or machine_name.")
        if type(self.agent_mode) is not str or self.agent_mode not in _AGENT_MODES:
            raise _IdentityError("invalid_replacement_record", f"Invalid agent_mode: {self.agent_mode!r}.")
        try:
            interval = kernel.require_finite_float(self.loop_interval_s, "loop_interval_s")
        except kernel.ValidationError as exc:
            raise _IdentityError("invalid_replacement_record", exc.message) from exc
        if interval <= 0.0:
            raise _IdentityError("invalid_replacement_record", f"loop_interval_s must be > 0, got {interval!r}.")
        object.__setattr__(self, "loop_interval_s", float(interval))
        _require_str(self.new_seed, "seed", 256, "invalid_identity_seed")
        archive_name = _require_str(self.archive_dir_name, "archive_dir_name", 128, "invalid_archive_dir_name")
        if "/" in archive_name or "\\" in archive_name or archive_name in {".", ".."}:
            raise _IdentityError("invalid_archive_dir_name", f"Invalid archive_dir_name: {archive_name!r}.")
        _require_utc(self.started_at, "started_at")
        _require_utc(self.updated_at, "updated_at")
        if self.new_runtime_id != identity.compute_runtime_id(self.new_seed, self.host_id):
            raise _IdentityError("runtime_id_mismatch", "new_runtime_id does not match new_seed and host_id.")
        if self.old_runtime_id is not None and self.new_runtime_id == self.old_runtime_id:
            raise _IdentityError("unchanged_runtime_id", "new_runtime_id must differ from old_runtime_id.")
        try:
            config.AgentConfig(
                2,
                kernel.Revision(1),
                self.machine_name,
                self.agent_mode,
                interval,
                self.started_at,
                external_vram_policy=self.external_vram_policy,
                external_vram_threshold_mib=self.external_vram_threshold_mib,
                log_max_bytes=(config.DEFAULT_LOG_MAX_BYTES if self.log_max_bytes is None else self.log_max_bytes),
            )
        except errors.MachineConfigError as exc:
            raise _IdentityError("invalid_replacement_record", exc.message) from exc

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {}
        for field_info in fields(self):
            value = getattr(self, field_info.name)
            if field_info.name == "log_max_bytes" and value is None:
                continue
            payload[field_info.name] = value if value is None or type(value) in (str, int, float) else value.value
        return payload

    @classmethod
    def from_dict(cls, data: object) -> ReplacementTransaction:
        raw, tx_id, old_rid, new_rid = _parse_common_mapping(
            data, _TX_KEYS, "replacement_transaction", "invalid_replacement_record", optional=_TX_OPTIONAL_KEYS
        )
        try:
            ext_policy = raw.get("external_vram_policy", config.DEFAULT_EXTERNAL_VRAM_POLICY)
            ext_thresh = raw.get("external_vram_threshold_mib", config.DEFAULT_EXTERNAL_VRAM_THRESHOLD_MIB)
            log_max_bytes = raw.get("log_max_bytes")
            return cls(
                2,
                tx_id,
                raw["stage"],
                old_rid,
                new_rid,
                raw["new_seed"],
                kernel.HostId(raw["host_id"]),
                kernel.MachineName(raw["machine_name"]),
                raw["agent_mode"],
                raw["loop_interval_s"],
                raw["archive_dir_name"],
                raw["started_at"],
                raw["updated_at"],
                ext_policy,
                ext_thresh,
                log_max_bytes,
            )  # type: ignore[arg-type]
        except kernel.ValidationError as exc:
            raise _IdentityError("invalid_replacement_record", exc.message) from exc


@dataclass(frozen=True, slots=True)
class ReplacementArchiveManifest:
    """Immutable manifest written to ``archives/<archive_dir_name>/manifest.json``."""

    schema_version: Literal[2]
    transaction_id: kernel.OperationId
    old_runtime_id: kernel.RuntimeId | None
    new_runtime_id: kernel.RuntimeId
    archived_entries: tuple[str, ...]
    archived_at: str

    def __post_init__(self) -> None:
        _validate_common_record(
            self.schema_version,
            self.transaction_id,
            self.old_runtime_id,
            self.new_runtime_id,
            "invalid_archive_manifest",
        )
        entries = self.archived_entries
        if (
            type(entries) is not tuple
            or len(set(entries)) != len(entries)
            or any(e not in _ARCHIVE_ENTRY_SET for e in entries)
        ):
            raise _IdentityError("invalid_archive_manifest", "archived_entries must be unique valid entries.")
        _require_utc(self.archived_at, "archived_at")

    def to_dict(self) -> dict[str, object]:
        return _encode(self)

    @classmethod
    def from_dict(cls, data: object) -> ReplacementArchiveManifest:
        raw, tx_id, old_rid, new_rid = _parse_common_mapping(
            data, _MANIFEST_KEYS, "archive_manifest", "invalid_archive_manifest"
        )
        entries = raw["archived_entries"]
        if type(entries) is not list or any(type(entry) is not str for entry in entries):
            raise _IdentityError("invalid_archive_manifest", "archived_entries must be a list of strings.")
        return cls(2, tx_id, old_rid, new_rid, tuple(entries), raw["archived_at"])  # type: ignore[arg-type]


@dataclass(frozen=True, slots=True)
class ReplacementOutcome:
    """Result returned after a completed or resumed identity replacement."""

    transaction_id: kernel.OperationId
    old_runtime_id: kernel.RuntimeId | None
    new_runtime_id: kernel.RuntimeId
    identity: identity.MachineIdentityRecord
    generation: identity.CurrentGenerationRecord
    archive_dir: Path | None
    resumed: bool


def _read_identity(
    runtime_paths: paths.MachinePaths, host_id: kernel.HostId
) -> tuple[identity.MachineIdentityRecord | None, bool, str | None]:
    try:
        raw = _read_optional_json(
            runtime_paths.identity_file, identity.IDENTITY_MAX_BYTES, "machine_identity", "identity_corrupt"
        )
        record = None if raw is None else identity.MachineIdentityRecord.from_dict(raw)
    except _IdentityError as exc:
        return None, False, exc.code
    if record is None:
        return None, False, None
    if record.host_id != host_id:
        return record, True, "host_id_mismatch"
    valid = record.runtime_id == identity.compute_runtime_id(record.seed, host_id)
    return record, False, None if valid else "runtime_id_mismatch"


def _check_worker_slots(
    runtime_paths: paths.MachinePaths,
    flag: Callable[..., None],
) -> None:
    iso_dir = runtime_paths.isolation_dir
    try:
        dir_stat = os.lstat(iso_dir)
    except FileNotFoundError:
        return
    except OSError:
        flag("worker_slot_corrupt", "isolation_dir_corrupt", bad=True)
        return
    if stat.S_ISLNK(dir_stat.st_mode) or not stat.S_ISDIR(dir_stat.st_mode):
        flag("worker_slot_corrupt", "isolation_dir_corrupt", bad=True)
        return
    slot_names: set[str] = {f"worker-slot-{idx}.lock" for idx in range(_WORKER_SLOT_COUNT)}
    try:
        with os.scandir(iso_dir) as entries:
            for entry in entries:
                if entry.name.startswith("worker-slot-") and entry.name.endswith(".lock"):
                    slot_names.add(entry.name)
    except OSError:
        flag("worker_slot_corrupt", "isolation_dir_unreadable", bad=True)
        return
    expected_uid = os.geteuid()
    for name in sorted(slot_names):
        slot_path = iso_dir / name
        try:
            slot_stat = os.lstat(slot_path)
        except FileNotFoundError:
            continue
        except OSError:
            flag("worker_slot_corrupt", f"worker_slot_corrupt:{name}", bad=True)
            continue
        if (
            stat.S_ISLNK(slot_stat.st_mode)
            or not stat.S_ISREG(slot_stat.st_mode)
            or slot_stat.st_nlink != 1
            or slot_stat.st_uid != expected_uid
        ):
            flag("worker_slot_corrupt", f"worker_slot_corrupt:{name}", bad=True)
            continue
        try:
            state = storage.probe_lock_held(slot_path)
        except _IO_ERRORS:
            flag("worker_slot_corrupt", f"worker_slot_corrupt:{name}", bad=True)
        else:
            if state == "held":
                flag("worker_slot_active", f"worker_slot_held:{name}")


def _inspect_state(
    runtime_paths: paths.MachinePaths,
    host_id: kernel.HostId,
    *,
    ledger: capacity.CapacityLedger,
    registry_store: registry.ProjectRegistry,
    lifecycle_store: lifecycle.AgentLifecycleStore,
    full: bool,
    allow_archived: bool = False,
) -> tuple[IdentityDiagnosis, list[kernel.ReasonRef], list[str], kernel.RuntimeId | None]:
    blockers: list[kernel.ReasonRef] = []
    issues: list[str] = []
    surviving_rids: list[tuple[str, kernel.RuntimeId]] = []
    corrupt = False
    conflict = False
    tx_active = False
    sched_held = False
    host_mismatch = False
    has_data = False
    tx: ReplacementTransaction | None = None
    generation: identity.CurrentGenerationRecord | None = None

    def flag(code: str, issue: str, *, bad: bool = False, clash: bool = False) -> None:
        nonlocal corrupt, conflict
        corrupt = corrupt or bad
        conflict = conflict or clash
        blockers.append(kernel.ReasonRef(errors.MACHINE_REASON_NAMESPACE, code))
        issues.append(issue)

    if full:
        try:
            sched_held = storage.probe_lock_held(runtime_paths.scheduler_lock) == "held"
        except _IO_ERRORS:
            flag("scheduler_lock_corrupt", "scheduler_lock_corrupt", bad=True)
        if sched_held:
            flag("scheduler_running", "scheduler_lock_held")
        try:
            raw_tx = _read_optional_json(
                runtime_paths.replacement_transaction_file,
                REPLACEMENT_TRANSACTION_MAX_BYTES,
                "replacement_transaction",
                "tx_corrupt",
            )
            tx = None if raw_tx is None else ReplacementTransaction.from_dict(raw_tx)
        except _IdentityError as exc:
            tx_active = True
            flag("replacement_transaction_corrupt", f"replacement_transaction_error:{exc.code}", bad=True)
        if tx is not None:
            tx_active = True
            allow_archived = True
            flag("replacement_in_progress", f"replacement_in_progress:{tx.stage}")
    record, host_mismatch, id_err = _read_identity(runtime_paths, host_id)
    if record is not None:
        surviving_rids.append(("identity.json", record.runtime_id))
    if full and id_err is not None:
        issues.append(id_err)
        corrupt = corrupt or not host_mismatch
    try:
        generation = identity.MachineIdentity(runtime_paths).load_current_generation_readonly()
    except _IdentityError as exc:
        flag("current_generation_corrupt", exc.code, bad=True)
    else:
        if generation is not None:
            surviving_rids.append(("current-generation.json", generation.runtime_id))
    if full:
        if record is not None and generation is None:
            corrupt = True
            issues.append("current_generation_missing")
        has_data = identity.has_authoritative_runtime_data(runtime_paths, include_identity_files=True)
        if record is None and has_data and tx is None:
            corrupt = True
            issues.append("identity_missing_with_data")
    _check_worker_slots(runtime_paths, flag)
    legacy = identity.detect_legacy_idle_markers(runtime_paths)
    if legacy:
        flag("legacy_idle_layout_detected", f"legacy_marker:{legacy[0]}", clash=True)
        issues.extend(f"legacy_marker:{marker}" for marker in legacy[1:])
    occupancy = ledger.observe_readonly()
    if occupancy.capacity_uncertain:
        flag(_Reasons.CAPACITY_UNCERTAIN.value, "responsibilities_corrupt", bad=True)
    elif occupancy.total_record_count > 0:
        flag("responsibility_active", f"responsibilities_present:{occupancy.total_record_count}")
    lease_obs = ledger.observe_preemptible_lease_readonly()
    if lease_obs.present and not lease_obs.valid:
        flag(_Reasons.CAPACITY_UNCERTAIN.value, "preemptible_lease_corrupt", bad=True)
    elif lease_obs.present and lease_obs.valid and lease_obs.slot is not None:
        surviving_rids.append(("preemptible-lease.json", lease_obs.slot.runtime_id))
        if lease_obs.slot.lease is not None:
            flag("preemptible_lease_active", f"preemptible_lease_active:{lease_obs.slot.lease.phase}")
    status_obs = idle_config.read_idle_job_status_readonly(runtime_paths)
    if status_obs.present and not status_obs.valid:
        flag("idle_status_corrupt", f"idle_status_corrupt:{status_obs.error_code or 'malformed'}", bad=True)
    try:
        if registry_store.load_uncached().active_recoveries:
            flag(_Reasons.RECOVERY_ACTIVE.value, "active_recoveries_present")
    except errors.RegistryError as exc:
        flag("registry_corrupt", f"registry_error:{exc.code}", bad=True)
    try:
        life = lifecycle_store.read_lifecycle_readonly()
    except errors.LifecycleStateCorruptError as exc:
        if not ((allow_archived or record is None) and exc.code == "lifecycle_missing"):
            flag(_Reasons.LIFECYCLE_STATE_CORRUPT.value, f"lifecycle_error:{exc.code}", bad=True)
    else:
        if life is not None:
            surviving_rids.append(("agent/lifecycle.json", life.runtime_id))
            if life.owner is not None and not life.owner_exited and _owner_alive(life.owner):
                flag("agent_owner_alive", "lifecycle_owner_alive")
    unique_rids = {rid for _, rid in surviving_rids}
    surviving_rid: kernel.RuntimeId | None = None
    if len(unique_rids) > 1:
        detail = ", ".join(f"{src}={rid.value[:12]}" for src, rid in surviving_rids)
        flag("conflicting_runtime_identity", f"conflicting_runtime_identity:{detail}", clash=True)
    elif len(unique_rids) == 1:
        surviving_rid = next(iter(unique_rids))
    status: IdentityStatus = (
        "incomplete_replacement"
        if tx is not None
        else "corrupt"
        if corrupt
        else "host_mismatch"
        if host_mismatch
        else "legacy_or_conflict"
        if conflict
        else "fresh"
        if record is None and generation is None and not has_data
        else "healthy"
    )
    return (
        IdentityDiagnosis(
            status,
            os.fspath(runtime_paths.root),
            host_id,
            record,
            generation,
            tx_active,
            None if tx is None else tx.stage,
            sched_held,
            tuple(dict.fromkeys(blockers)),
            tuple(dict.fromkeys(issues)),
        ),
        blockers,
        issues,
        surviving_rid,
    )


def diagnose_machine_identity(paths: paths.MachinePaths) -> IdentityDiagnosis:
    """Inspect machine identity and replacement readiness strictly read-only."""
    diag, _, _, _ = _inspect_state(
        paths,
        _current_host_id(),
        ledger=capacity.CapacityLedger(paths),
        registry_store=registry.ProjectRegistry(paths),
        lifecycle_store=lifecycle.AgentLifecycleStore(paths),
        full=True,
    )
    return diag


class IdentityReplacementStore:
    """Staged replacement controller acquiring ``10(NB)->15->20->30->40`` with crash-resume."""

    def __init__(
        self,
        paths: paths.MachinePaths,
        *,
        identity: identity.MachineIdentity | None = None,
        lifecycle: lifecycle.AgentLifecycleStore | None = None,
        config: config.MachineConfigStore | None = None,
        registry: registry.ProjectRegistry | None = None,
        ledger: capacity.CapacityLedger | None = None,
    ) -> None:
        self._paths = paths
        for label, injected in (
            ("identity", identity),
            ("lifecycle", lifecycle),
            ("config", config),
            ("registry", registry),
            ("ledger", ledger),
        ):
            if injected is not None and injected.paths.root != paths.root:
                raise _IdentityError(
                    "runtime_root_mismatch",
                    f"Injected {label} store root {injected.paths.root} does not match {paths.root}.",
                )
        self._identity = identity if identity is not None else _machine_identity_store(paths)
        self._lifecycle = lifecycle if lifecycle is not None else _lifecycle_store(paths)
        self._config = config if config is not None else _config_store(paths)
        self._registry = registry if registry is not None else _registry_store(paths)
        self._ledger = ledger if ledger is not None else _ledger_store(paths)
        self._locks = storage.LockHierarchy()

    @property
    def paths(self) -> paths.MachinePaths:
        return self._paths

    def _write_tx(self, tx: ReplacementTransaction) -> None:
        storage.ensure_directory(self._paths.root, mode=0o755)
        storage.atomic_replace_json(
            self._paths.replacement_transaction_file,
            tx.to_dict(),
            max_bytes=REPLACEMENT_TRANSACTION_MAX_BYTES,
            mode=0o644,
        )
        storage.fsync_directory(self._paths.root)

    def _unlink_tx(self) -> None:
        tx_path = self._paths.replacement_transaction_file
        try:
            st = os.lstat(tx_path)
        except FileNotFoundError:
            return
        if (
            stat.S_ISLNK(st.st_mode)
            or not stat.S_ISREG(st.st_mode)
            or not storage.unlink_if_same_inode(tx_path, st.st_dev, st.st_ino, sync_parent=True)
        ):
            raise _IdentityError("replacement_transaction_conflict", f"Failed to unlink {tx_path}.")
        storage.fsync_directory(self._paths.root)

    def _ensure_unblocked(self, host_id: kernel.HostId, *, allow_archived: bool) -> kernel.RuntimeId | None:
        _diag, blockers, issues, surviving_rid = _inspect_state(
            self._paths,
            host_id,
            ledger=self._ledger,
            registry_store=self._registry,
            lifecycle_store=self._lifecycle,
            full=False,
            allow_archived=allow_archived,
        )
        if blockers:
            first = blockers[0]
            exc_cls = (
                errors.RecoveryMutationBlocked if first == _Reasons.RECOVERY_ACTIVE.to_reason_ref() else _IdentityError
            )
            raise exc_cls(first.code, f"Cannot replace identity ({', '.join(dict.fromkeys(issues))}).", reason=first)
        return surviving_rid

    def _archive_entries(self, tx: ReplacementTransaction) -> Path:
        storage.ensure_directory(self._paths.archives_dir, mode=0o755)
        archive_dir = self._paths.archives_dir / tx.archive_dir_name
        try:
            st = os.lstat(archive_dir)
        except FileNotFoundError:
            pass
        except OSError as exc:
            raise _IdentityError("archive_dir_corrupt", f"Failed to inspect {archive_dir}: {exc}") from exc
        else:
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
                raise _IdentityError("archive_dir_corrupt", f"Archive path is not a directory: {archive_dir}")
        storage.ensure_directory(archive_dir, mode=0o755)
        archived: list[str] = []
        moved = False
        for entry in _ARCHIVE_ENTRIES:
            src, dst = self._paths.root / entry, archive_dir / entry
            src_exists, dst_exists = _entry_exists(src), _entry_exists(dst)
            if src_exists and dst_exists:
                raise _IdentityError("archive_entry_conflict", f"Entry {entry!r} exists in root and archive.")
            if src_exists:
                os.rename(src, dst)
                moved = True
            if src_exists or dst_exists:
                archived.append(entry)
        if moved:
            for directory in (archive_dir, self._paths.root, self._paths.archives_dir):
                storage.fsync_directory(directory)
        epoch_src = self._paths.isolation_epoch_file
        epoch_dst = archive_dir / "isolation" / "epoch.json"
        epoch_src_exists = _entry_exists(epoch_src)
        epoch_dst_exists = _entry_exists(epoch_dst)
        if epoch_src_exists and epoch_dst_exists:
            raise _IdentityError(
                "archive_entry_conflict", f"Entry {_ISOLATION_EPOCH_ENTRY!r} exists in root and archive."
            )
        if epoch_src_exists:
            arch_iso_dir = archive_dir / "isolation"
            storage.ensure_directory(arch_iso_dir, mode=0o755)
            os.rename(epoch_src, epoch_dst)
            for directory in (arch_iso_dir, self._paths.isolation_dir, archive_dir):
                storage.fsync_directory(directory)
        if epoch_src_exists or epoch_dst_exists:
            archived.append(_ISOLATION_EPOCH_ENTRY)
        manifest_path = archive_dir / "manifest.json"
        raw = _read_optional_json(
            manifest_path, REPLACEMENT_ARCHIVE_MANIFEST_MAX_BYTES, "archive_manifest", "archive_manifest_invalid"
        )
        if raw is not None:
            existing = ReplacementArchiveManifest.from_dict(raw)
            if existing.transaction_id != tx.transaction_id or existing.new_runtime_id != tx.new_runtime_id:
                raise _IdentityError("archive_manifest_conflict", "Archive manifest conflicts with transaction.")
        else:
            manifest = ReplacementArchiveManifest(
                2, tx.transaction_id, tx.old_runtime_id, tx.new_runtime_id, tuple(archived), _now_utc()
            )
            try:
                storage.create_if_absent_json(
                    manifest_path, manifest.to_dict(), max_bytes=REPLACEMENT_ARCHIVE_MANIFEST_MAX_BYTES, mode=0o644
                )
            except storage.AlreadyExistsError as exc:
                raise _IdentityError("archive_manifest_conflict", "Manifest appeared concurrently.") from exc
            storage.fsync_directory(archive_dir)
            storage.fsync_directory(self._paths.archives_dir)
        return archive_dir

    def _effective_log_max_bytes(self, tx: ReplacementTransaction) -> int:
        if tx.log_max_bytes is not None:
            return tx.log_max_bytes
        archived_cfg_path = self._paths.archives_dir / tx.archive_dir_name / "config.json"
        raw_cfg = _read_optional_json(
            archived_cfg_path,
            config.CONFIG_MAX_BYTES,
            "archived_config",
            "archived_config_invalid",
        )
        if raw_cfg is not None:
            try:
                return config.AgentConfig.from_dict(raw_cfg).log_max_bytes
            except errors.MachineConfigError:
                pass
        return config.DEFAULT_LOG_MAX_BYTES

    def _publish_locked(
        self, tx: ReplacementTransaction
    ) -> tuple[identity.MachineIdentityRecord, identity.CurrentGenerationRecord]:
        rev1 = kernel.Revision(1)
        effective_log_max_bytes = self._effective_log_max_bytes(tx)
        record, generation = self._identity.publish_replacement_identity_locked(
            seed=tx.new_seed,
            host_id=tx.host_id,
            runtime_id=tx.new_runtime_id,
            previous_runtime_id=tx.old_runtime_id,
            published_at=tx.started_at,
        )
        self._config.write_replacement_config_locked(
            config.AgentConfig(
                2,
                rev1,
                tx.machine_name,
                tx.agent_mode,
                tx.loop_interval_s,
                tx.started_at,
                external_vram_policy=tx.external_vram_policy,
                external_vram_threshold_mib=tx.external_vram_threshold_mib,
                log_max_bytes=effective_log_max_bytes,
            ),
            runtime_id=tx.new_runtime_id,
        )
        snapshot = self._registry.write_replacement_snapshot_locked(
            registry.RegistrySnapshot(rev1, (), MappingProxyType({})), runtime_id=tx.new_runtime_id
        )
        self._lifecycle.initialize_for_replacement_locked(
            runtime_id=tx.new_runtime_id, registry_revision=snapshot.revision, now_iso=tx.started_at
        )
        capacity.CapacityLedger(
            self._paths, runtime_id=tx.new_runtime_id, runtime_generation=1
        ).initialize_preemptible_lease_slot_locked(
            runtime_generation=1, capabilities=kernel.PrincipalCapabilities.MUTATE_CAPACITY
        )
        return record, generation

    def _verify_published(
        self, tx: ReplacementTransaction
    ) -> tuple[identity.MachineIdentityRecord, identity.CurrentGenerationRecord]:
        record, generation = self._identity.load_readonly(), self._identity.load_current_generation_readonly()
        cfg, life = self._config.load_readonly(), self._lifecycle.read_lifecycle_readonly()
        expected_log_max_bytes = self._effective_log_max_bytes(tx)
        obs = capacity.CapacityLedger(
            self._paths, runtime_id=tx.new_runtime_id, runtime_generation=1
        ).observe_preemptible_lease_readonly()
        for ok, code in (
            (
                record is not None and record.runtime_id == tx.new_runtime_id and record.host_id == tx.host_id,
                "published_identity_missing",
            ),
            (generation is not None and generation.runtime_id == tx.new_runtime_id, "published_generation_missing"),
            (not identity.detect_legacy_idle_markers(self._paths), "legacy_idle_layout_detected"),
            (
                cfg is not None
                and cfg.machine_name == tx.machine_name
                and cfg.agent_mode == tx.agent_mode
                and float(cfg.loop_interval_s) == float(tx.loop_interval_s)
                and cfg.external_vram_policy == tx.external_vram_policy
                and cfg.external_vram_threshold_mib == tx.external_vram_threshold_mib
                and cfg.log_max_bytes == expected_log_max_bytes,
                "published_config_mismatch",
            ),
            (life is not None and life.runtime_id == tx.new_runtime_id, "published_lifecycle_missing"),
            (
                obs.present and obs.valid and obs.slot is not None and obs.slot.runtime_id == tx.new_runtime_id,
                "published_lease_slot_missing",
            ),
        ):
            if not ok:
                raise _IdentityError(code, f"Post-publish verification failed: {code}.")
        if self._registry.load_uncached().active_recoveries:
            raise errors.RecoveryMutationBlocked(
                _Reasons.RECOVERY_ACTIVE.value,
                "Active recoveries present.",
                reason=_Reasons.RECOVERY_ACTIVE.to_reason_ref(),
            )
        assert record is not None and generation is not None
        return record, generation

    def _resolve_tx(
        self,
        host_id: kernel.HostId,
        machine_name: kernel.MachineName | None,
        agent_mode: config.AgentMode | None,
        loop_interval_s: float | None,
        seed: str | None,
        tx_id: kernel.OperationId | None,
        external_vram_policy: config.ExternalVramPolicyValue | None = None,
        external_vram_threshold_mib: int | None = None,
    ) -> tuple[ReplacementTransaction, bool]:
        raw_tx = _read_optional_json(
            self._paths.replacement_transaction_file,
            REPLACEMENT_TRANSACTION_MAX_BYTES,
            "replacement_transaction",
            "replacement_transaction_invalid",
        )
        if raw_tx is not None:
            tx = ReplacementTransaction.from_dict(raw_tx)
            if tx.host_id != host_id:
                raise _IdentityError("host_id_mismatch", "Transaction belongs to a different host_id.")
            if (
                (seed is not None and seed != tx.new_seed)
                or (tx_id is not None and tx_id != tx.transaction_id)
                or (machine_name is not None and machine_name != tx.machine_name)
                or (agent_mode is not None and agent_mode != tx.agent_mode)
                or (loop_interval_s is not None and float(loop_interval_s) != float(tx.loop_interval_s))
                or (external_vram_policy is not None and external_vram_policy != tx.external_vram_policy)
                or (
                    external_vram_threshold_mib is not None
                    and external_vram_threshold_mib != tx.external_vram_threshold_mib
                )
            ):
                raise _IdentityError(
                    "replacement_argument_conflict",
                    "Provided replacement arguments conflict with the in-progress transaction.",
                )
            return tx, True
        old_rid = self._ensure_unblocked(host_id, allow_archived=False)
        self._registry.reconcile_inventory_from_registry(blocking=True)
        existing_cfg: config.AgentConfig | None = None
        if machine_name is not None:
            if type(machine_name) is not kernel.MachineName:
                raise _IdentityError("invalid_machine_name", "machine_name must be MachineName.")
            resolved_name = machine_name
            try:
                existing_cfg = self._config.load_readonly()
            except errors.MachineConfigError:
                existing_cfg = None
        else:
            try:
                existing_cfg = self._config.load_readonly()
            except errors.MachineConfigError as exc:
                raise _IdentityError("machine_name_required", f"Cannot read config.json: {exc.message}") from exc
            if existing_cfg is None:
                raise _IdentityError("machine_name_required", "machine_name is required when config.json is absent.")
            resolved_name = existing_cfg.machine_name
        resolved_mode: config.AgentMode = (
            agent_mode
            if agent_mode is not None
            else (existing_cfg.agent_mode if existing_cfg is not None else "daemon")
        )
        resolved_interval = (
            float(loop_interval_s)
            if loop_interval_s is not None
            else (float(existing_cfg.loop_interval_s) if existing_cfg is not None else 2.0)
        )
        resolved_ext_policy: config.ExternalVramPolicyValue = (
            external_vram_policy
            if external_vram_policy is not None
            else (
                existing_cfg.external_vram_policy if existing_cfg is not None else config.DEFAULT_EXTERNAL_VRAM_POLICY
            )
        )
        resolved_ext_threshold: int = (
            external_vram_threshold_mib
            if external_vram_threshold_mib is not None
            else (
                existing_cfg.external_vram_threshold_mib
                if existing_cfg is not None
                else config.DEFAULT_EXTERNAL_VRAM_THRESHOLD_MIB
            )
        )
        resolved_log_max_bytes: int = (
            existing_cfg.log_max_bytes if existing_cfg is not None else config.DEFAULT_LOG_MAX_BYTES
        )
        chosen_seed = secrets.token_hex(32) if seed is None else seed
        chosen_tx_id = kernel.OperationId(f"replace-{secrets.token_hex(12)}") if tx_id is None else tx_id
        new_rid = identity.compute_runtime_id(chosen_seed, host_id)
        if old_rid is not None and new_rid == old_rid:
            raise _IdentityError(
                "unchanged_runtime_id",
                "Replacement seed produces the already-installed runtime_id.",
            )
        base = f"{'none' if old_rid is None else old_rid.value[:12]}-{new_rid.value[:12]}"
        archive_name = (
            base if not _entry_exists(self._paths.archives_dir / base) else f"{base}-{chosen_tx_id.value[:12]}"
        )
        now = _now_utc()
        tx = ReplacementTransaction(
            2,
            chosen_tx_id,
            "staged",
            old_rid,
            new_rid,
            chosen_seed,
            host_id,
            resolved_name,
            resolved_mode,
            resolved_interval,
            archive_name,
            now,
            now,
            resolved_ext_policy,
            resolved_ext_threshold,
            resolved_log_max_bytes,
        )
        self._write_tx(tx)
        return tx, False

    def replace_identity(
        self,
        *,
        machine_name: kernel.MachineName | None = None,
        agent_mode: config.AgentMode | None = None,
        loop_interval_s: float | None = None,
        seed: str | None = None,
        transaction_id: kernel.OperationId | None = None,
        external_vram_policy: config.ExternalVramPolicyValue | None = None,
        external_vram_threshold_mib: int | None = None,
        on_phase: Callable[[str], None] | None = None,
    ) -> ReplacementOutcome:
        """Replace machine identity under ``10(NB)->15->20->30->40`` with 3-stage crash-resume."""
        if agent_mode is not None and (type(agent_mode) is not str or agent_mode not in _AGENT_MODES):
            raise errors.MachineConfigError("invalid_agent_mode", f"Invalid agent_mode: {agent_mode!r}.")
        interval: float | None = None
        if loop_interval_s is not None:
            try:
                checked_interval = kernel.require_finite_float(loop_interval_s, "loop_interval_s")
            except kernel.ValidationError as exc:
                raise errors.MachineConfigError("invalid_loop_interval", exc.message) from exc
            if checked_interval <= 0.0:
                raise errors.MachineConfigError(
                    "invalid_loop_interval", f"loop_interval_s must be > 0, got {checked_interval!r}."
                )
            interval = float(checked_interval)
        if seed is not None:
            _require_str(seed, "seed", 256, "invalid_identity_seed")
        if external_vram_policy is not None or external_vram_threshold_mib is not None:
            config.AgentConfig(
                2,
                kernel.Revision(1),
                machine_name if machine_name is not None else kernel.MachineName("placeholder"),
                agent_mode if agent_mode is not None else "daemon",
                interval if interval is not None else 1.0,
                external_vram_policy=(
                    config.DEFAULT_EXTERNAL_VRAM_POLICY if external_vram_policy is None else external_vram_policy
                ),
                external_vram_threshold_mib=(
                    config.DEFAULT_EXTERNAL_VRAM_THRESHOLD_MIB
                    if external_vram_threshold_mib is None
                    else external_vram_threshold_mib
                ),
            )
        if transaction_id is not None and type(transaction_id) is not kernel.OperationId:
            raise _IdentityError("invalid_transaction_id", "transaction_id must be OperationId.")
        host_id = _current_host_id()
        storage.ensure_directory(self._paths.root, mode=0o755)
        storage.ensure_directory(self._paths.locks_dir, mode=0o755)
        k10 = storage.LockKey("local", _SCHEDULER_LOCK_RANK, self._paths.scheduler_lock)
        ordered = (
            (lifecycle.LocalLifecycleLockRank.AGENT_LIFECYCLE, self._paths.agent_lifecycle_lock),
            (config.LocalConfigLockRank.CONFIG, self._paths.config_lock),
            (registry.LocalRegistryLockRank.INVENTORY, self._paths.root / "projects-inventory.lock"),
            (registry.LocalRegistryLockRank.REGISTRY, self._paths.registry_lock),
            (capacity.LocalAdmissionLockRank.LOCAL_ADMISSION, self._paths.local_admission_lock),
        )
        with self._locks.exclusive(k10, blocking=False, create=True) as acq10:
            if not acq10.acquired:
                raise _IdentityError(
                    "scheduler_running",
                    "Live agent holds scheduler.lock.",
                    reason=kernel.ReasonRef(errors.MACHINE_REASON_NAMESPACE, "scheduler_running"),
                )
            with ExitStack() as stack:
                for rank, lock_path in ordered:
                    stack.enter_context(
                        self._locks.exclusive(
                            storage.LockKey("local", int(rank), lock_path), blocking=True, create=True
                        )
                    )
                tx, resumed = self._resolve_tx(
                    host_id,
                    machine_name,
                    agent_mode,
                    interval,
                    seed,
                    transaction_id,
                    external_vram_policy=external_vram_policy,
                    external_vram_threshold_mib=external_vram_threshold_mib,
                )
                if not resumed and on_phase is not None:
                    on_phase("staged")
                archive_dir = self._paths.archives_dir / tx.archive_dir_name
                if tx.stage == "staged":
                    if resumed:
                        self._ensure_unblocked(host_id, allow_archived=True)
                    archive_dir = self._archive_entries(tx)
                    tx = replace(tx, stage="archived", updated_at=_now_utc())
                    self._write_tx(tx)
                    if on_phase is not None:
                        on_phase("archived")
                if tx.stage == "archived":
                    if resumed:
                        self._ensure_unblocked(host_id, allow_archived=True)
                    record, generation = self._publish_locked(tx)
                    tx = replace(tx, stage="published", updated_at=_now_utc())
                    self._write_tx(tx)
                    if on_phase is not None:
                        on_phase("published")
                else:
                    record, generation = self._verify_published(tx)
                self._unlink_tx()
                return ReplacementOutcome(
                    tx.transaction_id,
                    tx.old_runtime_id,
                    tx.new_runtime_id,
                    record,
                    generation,
                    archive_dir if archive_dir.exists() else None,
                    resumed,
                )


_machine_identity_store = identity.MachineIdentity
_lifecycle_store = lifecycle.AgentLifecycleStore
_config_store = config.MachineConfigStore
_registry_store = registry.ProjectRegistry
_ledger_store = capacity.CapacityLedger

__all__ = (
    "REPLACEMENT_ARCHIVE_MANIFEST_MAX_BYTES",
    "REPLACEMENT_TRANSACTION_MAX_BYTES",
    "IdentityDiagnosis",
    "IdentityReplacementStore",
    "IdentityStatus",
    "ReplacementArchiveManifest",
    "ReplacementOutcome",
    "ReplacementStage",
    "ReplacementTransaction",
    "diagnose_machine_identity",
)
