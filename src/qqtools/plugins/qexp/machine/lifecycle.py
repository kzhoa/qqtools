"""Authoritative ``agent/lifecycle.json`` store and lock-rank owner for ``qexp.machine``."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import IntEnum
from typing import Final, Literal

from ..kernel import (
    BootId,
    InstanceId,
    RequestId,
    Revision,
    RuntimeId,
    ValidationError,
    format_utc_seconds,
    is_valid_utc_timestamp,
    require_bounded_utf8,
    require_strict_bool,
    require_strict_int,
)
from ..storage import (
    AlreadyExistsError,
    InvalidFileTypeError,
    LockHierarchy,
    LockKey,
    RecordSizeError,
    StrictJsonError,
    SymlinkRejectedError,
    atomic_replace_json,
    create_if_absent_json,
    ensure_directory,
    fsync_directory,
    read_json_limited,
    unlink_if_same_inode,
)
from .errors import BusyLockYield, LifecycleStateCorruptError, MachineIdentityError
from .identity import (
    PREEMPTIBLE_LEASE_BOOTSTRAP_MAX_BYTES,
    MachineIdentity,
    _validate_record_exact_keys,
    detect_legacy_idle_markers,
    has_authoritative_runtime_data,
    lifecycle_bootstrap_marker_path,
    preemptible_lease_bootstrap_marker_path,
    require_archived_replacement_transaction,
)
from .paths import MACHINE_SCHEMA_VERSION, MachinePaths

LIFECYCLE_MAX_BYTES: Final[int] = 16_384
_MAX_PRINCIPAL_BYTES: Final[int] = 256


class LocalLifecycleLockRank(IntEnum):
    """Local lock rank owned exclusively by ``machine/lifecycle.py``."""

    AGENT_LIFECYCLE = 15


LifecycleState = Literal["STOPPED", "STARTING", "ACTIVE", "EXITING"]
_VALID_STATES: Final[frozenset[str]] = frozenset({"STOPPED", "STARTING", "ACTIVE", "EXITING"})

_OWNER_KEYS: Final[frozenset[str]] = frozenset({"instance_id", "boot_id", "pid", "start_ticks"})
_HANDOVER_KEYS: Final[frozenset[str]] = frozenset(
    {
        "activator_principal",
        "activation_request_id",
        "activator_boot_id",
        "activator_pid",
        "activator_start_ticks",
        "claimed_at",
    }
)
_RECORD_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "state",
        "runtime_id",
        "startup_sequence",
        "registry_revision",
        "exiting_from_wake_turn",
        "local_wake_turn",
        "owner",
        "owner_exited",
        "handover",
        "updated_at",
    }
)


def _validate_exact_keys(data: object, expected: frozenset[str], record_name: str) -> Mapping[str, object]:
    return _validate_record_exact_keys(
        data, expected, record_name, error_cls=LifecycleStateCorruptError, code_prefix="lifecycle"
    )


def _validate_strict_int(value: object, field_name: str, *, min_value: int) -> int:
    try:
        return require_strict_int(value, field_name, min_value=min_value)
    except ValidationError as exc:
        raise LifecycleStateCorruptError("invalid_lifecycle_field", exc.message) from exc


def _validate_timestamp(value: object, field_name: str) -> str:
    if type(value) is not str or not is_valid_utc_timestamp(value):
        raise LifecycleStateCorruptError(
            "invalid_lifecycle_timestamp",
            f"{field_name} must be a strict ISO-8601 UTC timestamp, got {value!r}.",
        )
    return value


def _entry_exists(path: os.PathLike[str]) -> bool:
    try:
        os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise LifecycleStateCorruptError(
            "lifecycle_probe_failed",
            f"Failed to probe runtime entry {path}: {exc}",
        ) from exc
    return True


@dataclass(frozen=True, slots=True)
class LifecycleOwner:
    """Running Agent Daemon identity recorded in ``agent/lifecycle.json``."""

    instance_id: InstanceId
    boot_id: BootId
    pid: int
    start_ticks: int

    def __post_init__(self) -> None:
        if type(self.instance_id) is not InstanceId:
            raise LifecycleStateCorruptError(
                "invalid_lifecycle_owner",
                f"owner.instance_id must be InstanceId, got {type(self.instance_id).__name__}.",
            )
        if type(self.boot_id) is not BootId:
            raise LifecycleStateCorruptError(
                "invalid_lifecycle_owner",
                f"owner.boot_id must be BootId, got {type(self.boot_id).__name__}.",
            )
        _validate_strict_int(self.pid, "owner.pid", min_value=1)
        _validate_strict_int(self.start_ticks, "owner.start_ticks", min_value=0)

    def to_dict(self) -> dict[str, object]:
        """Serialize to canonical JSON-compatible dictionary."""
        return {
            "instance_id": self.instance_id.value,
            "boot_id": self.boot_id.value,
            "pid": self.pid,
            "start_ticks": self.start_ticks,
        }

    @classmethod
    def from_dict(cls, data: object) -> LifecycleOwner:
        """Strictly validate and parse a lifecycle owner mapping."""
        mapping = _validate_exact_keys(data, _OWNER_KEYS, "lifecycle.owner")
        try:
            instance_id = InstanceId(mapping["instance_id"])  # type: ignore[arg-type]
            boot_id = BootId(mapping["boot_id"])  # type: ignore[arg-type]
        except ValidationError as exc:
            raise LifecycleStateCorruptError("invalid_lifecycle_owner", exc.message) from exc
        pid = _validate_strict_int(mapping["pid"], "owner.pid", min_value=1)
        start_ticks = _validate_strict_int(mapping["start_ticks"], "owner.start_ticks", min_value=0)
        return cls(instance_id=instance_id, boot_id=boot_id, pid=pid, start_ticks=start_ticks)


@dataclass(frozen=True, slots=True)
class LifecycleHandover:
    """Activator handover claim persisted during ``EXITING -> STOPPED/STARTING`` handoff."""

    activator_principal: str
    activation_request_id: RequestId
    activator_boot_id: BootId
    activator_pid: int
    activator_start_ticks: int
    claimed_at: str

    def __post_init__(self) -> None:
        try:
            require_bounded_utf8(
                self.activator_principal,
                "handover.activator_principal",
                max_bytes=_MAX_PRINCIPAL_BYTES,
                allow_empty=False,
                reject_control=True,
            )
        except ValidationError as exc:
            raise LifecycleStateCorruptError("invalid_lifecycle_handover", exc.message) from exc
        if type(self.activation_request_id) is not RequestId:
            raise LifecycleStateCorruptError(
                "invalid_lifecycle_handover",
                (f"handover.activation_request_id must be RequestId, got {type(self.activation_request_id).__name__}."),
            )
        if type(self.activator_boot_id) is not BootId:
            raise LifecycleStateCorruptError(
                "invalid_lifecycle_handover",
                f"handover.activator_boot_id must be BootId, got {type(self.activator_boot_id).__name__}.",
            )
        _validate_strict_int(self.activator_pid, "handover.activator_pid", min_value=1)
        _validate_strict_int(self.activator_start_ticks, "handover.activator_start_ticks", min_value=0)
        _validate_timestamp(self.claimed_at, "handover.claimed_at")

    def to_dict(self) -> dict[str, object]:
        """Serialize to canonical JSON-compatible dictionary."""
        return {
            "activator_principal": self.activator_principal,
            "activation_request_id": self.activation_request_id.value,
            "activator_boot_id": self.activator_boot_id.value,
            "activator_pid": self.activator_pid,
            "activator_start_ticks": self.activator_start_ticks,
            "claimed_at": self.claimed_at,
        }

    @classmethod
    def from_dict(cls, data: object) -> LifecycleHandover:
        """Strictly validate and parse a lifecycle handover mapping."""
        mapping = _validate_exact_keys(data, _HANDOVER_KEYS, "lifecycle.handover")
        try:
            principal = require_bounded_utf8(
                mapping["activator_principal"],
                "handover.activator_principal",
                max_bytes=_MAX_PRINCIPAL_BYTES,
                allow_empty=False,
                reject_control=True,
            )
            request_id = RequestId(mapping["activation_request_id"])  # type: ignore[arg-type]
            boot_id = BootId(mapping["activator_boot_id"])  # type: ignore[arg-type]
        except ValidationError as exc:
            raise LifecycleStateCorruptError("invalid_lifecycle_handover", exc.message) from exc
        pid = _validate_strict_int(mapping["activator_pid"], "handover.activator_pid", min_value=1)
        start_ticks = _validate_strict_int(
            mapping["activator_start_ticks"],
            "handover.activator_start_ticks",
            min_value=0,
        )
        claimed_at = _validate_timestamp(mapping["claimed_at"], "handover.claimed_at")
        return cls(
            activator_principal=principal,
            activation_request_id=request_id,
            activator_boot_id=boot_id,
            activator_pid=pid,
            activator_start_ticks=start_ticks,
            claimed_at=claimed_at,
        )


@dataclass(frozen=True, slots=True)
class LifecycleHandoffRecord:
    """Authoritative 4-state Agent lifecycle record in ``agent/lifecycle.json``."""

    schema_version: Literal[2]
    state: LifecycleState
    runtime_id: RuntimeId
    startup_sequence: int
    registry_revision: Revision
    exiting_from_wake_turn: int | None
    owner: LifecycleOwner | None
    owner_exited: bool
    handover: LifecycleHandover | None
    updated_at: str
    local_wake_turn: int = 0

    def __post_init__(self) -> None:
        version = _validate_strict_int(self.schema_version, "lifecycle.schema_version", min_value=1)
        if version != MACHINE_SCHEMA_VERSION:
            raise LifecycleStateCorruptError(
                "invalid_lifecycle_schema_version",
                f"lifecycle.schema_version must be {MACHINE_SCHEMA_VERSION}, got {version}.",
            )
        if type(self.state) is not str or self.state not in _VALID_STATES:
            raise LifecycleStateCorruptError(
                "invalid_lifecycle_state",
                f"lifecycle.state must be one of {sorted(_VALID_STATES)}, got {self.state!r}.",
            )
        if type(self.runtime_id) is not RuntimeId:
            raise LifecycleStateCorruptError(
                "invalid_lifecycle_runtime_id",
                f"lifecycle.runtime_id must be RuntimeId, got {type(self.runtime_id).__name__}.",
            )
        _validate_strict_int(self.startup_sequence, "lifecycle.startup_sequence", min_value=1)
        if type(self.registry_revision) is not Revision:
            raise LifecycleStateCorruptError(
                "invalid_lifecycle_revision",
                f"lifecycle.registry_revision must be Revision, got {type(self.registry_revision).__name__}.",
            )
        if self.exiting_from_wake_turn is not None:
            _validate_strict_int(self.exiting_from_wake_turn, "lifecycle.exiting_from_wake_turn", min_value=0)
        _validate_strict_int(self.local_wake_turn, "lifecycle.local_wake_turn", min_value=0)
        if self.owner is not None and type(self.owner) is not LifecycleOwner:
            raise LifecycleStateCorruptError(
                "invalid_lifecycle_owner",
                f"lifecycle.owner must be LifecycleOwner or None, got {type(self.owner).__name__}.",
            )
        try:
            require_strict_bool(self.owner_exited, "lifecycle.owner_exited")
        except ValidationError as exc:
            raise LifecycleStateCorruptError("invalid_lifecycle_field", exc.message) from exc
        if self.handover is not None and type(self.handover) is not LifecycleHandover:
            raise LifecycleStateCorruptError(
                "invalid_lifecycle_handover",
                f"lifecycle.handover must be LifecycleHandover or None, got {type(self.handover).__name__}.",
            )
        _validate_timestamp(self.updated_at, "lifecycle.updated_at")

        if self.state == "EXITING" and self.exiting_from_wake_turn is None:
            raise LifecycleStateCorruptError(
                "invalid_lifecycle_state_invariant",
                "lifecycle.state == 'EXITING' requires non-null exiting_from_wake_turn.",
            )
        if self.state != "EXITING" and self.exiting_from_wake_turn is not None:
            raise LifecycleStateCorruptError(
                "invalid_lifecycle_state_invariant",
                f"lifecycle.state == {self.state!r} must have exiting_from_wake_turn == None.",
            )
        if self.state == "ACTIVE" and self.owner is None:
            raise LifecycleStateCorruptError(
                "invalid_lifecycle_state_invariant",
                "lifecycle.state == 'ACTIVE' requires a non-null owner.",
            )

    def to_dict(self) -> dict[str, object]:
        """Serialize to canonical JSON-compatible dictionary."""
        return {
            "schema_version": self.schema_version,
            "state": self.state,
            "runtime_id": self.runtime_id.value,
            "startup_sequence": self.startup_sequence,
            "registry_revision": self.registry_revision.value,
            "exiting_from_wake_turn": self.exiting_from_wake_turn,
            "local_wake_turn": self.local_wake_turn,
            "owner": None if self.owner is None else self.owner.to_dict(),
            "owner_exited": self.owner_exited,
            "handover": None if self.handover is None else self.handover.to_dict(),
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: object) -> LifecycleHandoffRecord:
        """Strictly validate and parse an ``agent/lifecycle.json`` mapping."""
        mapping = _validate_exact_keys(data, _RECORD_KEYS, "lifecycle")
        schema_version = _validate_strict_int(mapping["schema_version"], "lifecycle.schema_version", min_value=1)
        if schema_version != MACHINE_SCHEMA_VERSION:
            raise LifecycleStateCorruptError(
                "invalid_lifecycle_schema_version",
                f"lifecycle.schema_version must be {MACHINE_SCHEMA_VERSION}, got {schema_version}.",
            )
        raw_state = mapping["state"]
        if type(raw_state) is not str or raw_state not in _VALID_STATES:
            raise LifecycleStateCorruptError(
                "invalid_lifecycle_state",
                f"lifecycle.state must be one of {sorted(_VALID_STATES)}, got {raw_state!r}.",
            )
        try:
            runtime_id = RuntimeId(mapping["runtime_id"])  # type: ignore[arg-type]
            rev_int = require_strict_int(mapping["registry_revision"], "lifecycle.registry_revision", min_value=0)
            registry_revision = Revision(rev_int)
            owner_exited = require_strict_bool(mapping["owner_exited"], "lifecycle.owner_exited")
        except ValidationError as exc:
            raise LifecycleStateCorruptError("invalid_lifecycle_field", exc.message) from exc
        startup_sequence = _validate_strict_int(
            mapping["startup_sequence"],
            "lifecycle.startup_sequence",
            min_value=1,
        )
        raw_wake = mapping["exiting_from_wake_turn"]
        exiting_from_wake_turn = (
            None
            if raw_wake is None
            else _validate_strict_int(raw_wake, "lifecycle.exiting_from_wake_turn", min_value=0)
        )
        local_wake_turn = _validate_strict_int(mapping["local_wake_turn"], "lifecycle.local_wake_turn", min_value=0)
        raw_owner = mapping["owner"]
        owner = None if raw_owner is None else LifecycleOwner.from_dict(raw_owner)
        raw_handover = mapping["handover"]
        handover = None if raw_handover is None else LifecycleHandover.from_dict(raw_handover)
        updated_at = _validate_timestamp(mapping["updated_at"], "lifecycle.updated_at")
        return cls(
            schema_version=2,
            state=raw_state,  # type: ignore[arg-type]
            runtime_id=runtime_id,
            startup_sequence=startup_sequence,
            registry_revision=registry_revision,
            exiting_from_wake_turn=exiting_from_wake_turn,
            owner=owner,
            owner_exited=owner_exited,
            handover=handover,
            updated_at=updated_at,
            local_wake_turn=local_wake_turn,
        )


def _resolve_timestamp(now_iso: str | None) -> str:
    timestamp = format_utc_seconds(datetime.now(timezone.utc)) if now_iso is None else now_iso
    return _validate_timestamp(timestamp, "now_iso")


class AgentLifecycleStore:
    """Single authoritative store for ``agent/lifecycle.json`` (Rank 15)."""

    def __init__(self, paths: MachinePaths) -> None:
        self._paths = paths
        self._lock_hierarchy = LockHierarchy()

    @property
    def paths(self) -> MachinePaths:
        return self._paths

    def _lock_key(self) -> LockKey:
        return LockKey("local", int(LocalLifecycleLockRank.AGENT_LIFECYCLE), self._paths.agent_lifecycle_lock)

    def _is_fresh_runtime(self) -> bool:
        return not has_authoritative_runtime_data(
            self._paths,
            include_identity_files=True,
            include_bootstrap_marker=True,
        )

    def _read_bootstrap_marker(self) -> tuple[RuntimeId, int, int] | None:
        try:
            return MachineIdentity(self._paths).read_lifecycle_bootstrap_readonly()
        except MachineIdentityError as exc:
            raise LifecycleStateCorruptError(
                "lifecycle_bootstrap_invalid",
                f"Lifecycle bootstrap marker is invalid: {exc}",
            ) from exc

    def _unlink_bootstrap_marker(self, expected_dev: int, expected_ino: int) -> None:
        marker_path = lifecycle_bootstrap_marker_path(self._paths)
        unlinked = unlink_if_same_inode(marker_path, expected_dev, expected_ino, sync_parent=True)
        if not unlinked:
            raise LifecycleStateCorruptError(
                "lifecycle_bootstrap_unlink_conflict",
                f"Failed to consume lifecycle bootstrap marker {marker_path}: inode changed or disappeared.",
            )

    def _consume_bootstrap_marker_if_present(self, *, expected_runtime_id: RuntimeId) -> None:
        marker = self._read_bootstrap_marker()
        if marker is None:
            return
        marker_runtime_id, marker_dev, marker_ino = marker
        if marker_runtime_id != expected_runtime_id:
            raise LifecycleStateCorruptError(
                "runtime_id_mismatch",
                (
                    f"Lifecycle bootstrap marker runtime_id does not match existing lifecycle record: "
                    f"lifecycle={expected_runtime_id.value}, marker={marker_runtime_id.value}."
                ),
            )
        self._unlink_bootstrap_marker(marker_dev, marker_ino)

    def _verify_existing_identity_continuity_readonly(self, expected_runtime_id: RuntimeId) -> None:
        identity_exists = _entry_exists(self._paths.identity_file)
        generation_exists = _entry_exists(self._paths.current_generation_file)
        if not identity_exists and not generation_exists:
            return
        if not identity_exists:
            raise LifecycleStateCorruptError(
                "lifecycle_identity_invalid",
                (
                    f"Cannot advance lifecycle: {self._paths.identity_file} is missing while "
                    f"{self._paths.current_generation_file} exists."
                ),
            )
        if not generation_exists:
            raise LifecycleStateCorruptError(
                "lifecycle_identity_invalid",
                (
                    f"Cannot advance lifecycle: {self._paths.current_generation_file} is missing for "
                    f"established identity {self._paths.identity_file}."
                ),
            )
        identity_store = MachineIdentity(self._paths)
        try:
            identity = identity_store.load_readonly()
        except MachineIdentityError as exc:
            raise LifecycleStateCorruptError(
                "lifecycle_identity_invalid",
                f"Cannot advance lifecycle with invalid machine identity: {exc}",
            ) from exc
        if identity is None:
            raise LifecycleStateCorruptError(
                "lifecycle_identity_invalid",
                f"Cannot advance lifecycle: failed to load {self._paths.identity_file}.",
            )
        try:
            current_gen = identity_store.load_current_generation_readonly()
        except MachineIdentityError as exc:
            raise LifecycleStateCorruptError(
                "lifecycle_identity_invalid",
                f"Cannot advance lifecycle with invalid current-generation record: {exc}",
            ) from exc
        if current_gen is None:
            raise LifecycleStateCorruptError(
                "lifecycle_identity_invalid",
                f"Cannot advance lifecycle: failed to load {self._paths.current_generation_file}.",
            )
        if identity.runtime_id != expected_runtime_id:
            raise LifecycleStateCorruptError(
                "lifecycle_identity_invalid",
                (
                    f"identity.json runtime_id does not match existing lifecycle record: "
                    f"identity={identity.runtime_id.value}, lifecycle={expected_runtime_id.value}."
                ),
            )
        if current_gen.runtime_id != expected_runtime_id:
            raise LifecycleStateCorruptError(
                "lifecycle_identity_invalid",
                (
                    f"current-generation.json runtime_id does not match existing lifecycle record: "
                    f"generation={current_gen.runtime_id.value}, lifecycle={expected_runtime_id.value}."
                ),
            )

    def _require_fresh_for_install(self, runtime_id: RuntimeId) -> tuple[int, int] | None:
        if has_authoritative_runtime_data(
            self._paths,
            include_identity_files=False,
            include_bootstrap_marker=False,
            include_preemptible_lease_bootstrap_marker=False,
        ):
            raise LifecycleStateCorruptError(
                "lifecycle_runtime_not_fresh",
                f"Cannot initialize lifecycle: runtime {self._paths.root} already contains authoritative data.",
            )
        identity_store = MachineIdentity(self._paths)
        try:
            identity = identity_store.load_readonly()
        except MachineIdentityError as exc:
            raise LifecycleStateCorruptError(
                "lifecycle_identity_invalid",
                f"Cannot initialize lifecycle with invalid machine identity: {exc}",
            ) from exc
        if identity is not None:
            if identity.runtime_id != runtime_id:
                raise LifecycleStateCorruptError(
                    "runtime_id_mismatch",
                    (
                        f"Lifecycle runtime_id does not match identity.json: "
                        f"identity={identity.runtime_id.value}, requested={runtime_id.value}."
                    ),
                )
            try:
                current_gen = identity_store.load_current_generation_readonly()
            except MachineIdentityError as exc:
                raise LifecycleStateCorruptError(
                    "lifecycle_identity_invalid",
                    f"Cannot initialize lifecycle with invalid current-generation record: {exc}",
                ) from exc
            if current_gen is None:
                raise LifecycleStateCorruptError(
                    "lifecycle_identity_invalid",
                    (
                        f"Cannot initialize lifecycle: {self._paths.current_generation_file} "
                        f"is missing for established identity {self._paths.identity_file}."
                    ),
                )
            if current_gen.runtime_id != identity.runtime_id:
                raise LifecycleStateCorruptError(
                    "runtime_id_mismatch",
                    (
                        f"current-generation.json runtime_id does not match identity.json: "
                        f"generation={current_gen.runtime_id.value}, identity={identity.runtime_id.value}."
                    ),
                )
            marker = self._read_bootstrap_marker()
            if marker is None:
                raise LifecycleStateCorruptError(
                    "lifecycle_bootstrap_missing",
                    (
                        f"Cannot initialize lifecycle for established identity {self._paths.identity_file}: "
                        f"one-shot bootstrap marker {lifecycle_bootstrap_marker_path(self._paths)} is absent."
                    ),
                )
            marker_runtime_id, marker_dev, marker_ino = marker
            if marker_runtime_id != runtime_id:
                raise LifecycleStateCorruptError(
                    "runtime_id_mismatch",
                    (
                        f"Lifecycle bootstrap marker runtime_id does not match requested runtime_id: "
                        f"marker={marker_runtime_id.value}, requested={runtime_id.value}."
                    ),
                )
            return (marker_dev, marker_ino)
        if _entry_exists(self._paths.current_generation_file):
            raise LifecycleStateCorruptError(
                "lifecycle_runtime_not_fresh",
                f"Cannot initialize lifecycle: {self._paths.current_generation_file} exists without identity.json.",
            )
        if _entry_exists(lifecycle_bootstrap_marker_path(self._paths)):
            raise LifecycleStateCorruptError(
                "lifecycle_runtime_not_fresh",
                (
                    f"Cannot initialize lifecycle: {lifecycle_bootstrap_marker_path(self._paths)} "
                    "exists without identity.json."
                ),
            )
        return None

    def _read_existing_or_none(self) -> LifecycleHandoffRecord | None:
        try:
            raw = read_json_limited(
                self._paths.agent_lifecycle_file,
                max_bytes=LIFECYCLE_MAX_BYTES,
                record_type="agent_lifecycle",
            )
        except FileNotFoundError:
            return None
        except (
            NotADirectoryError,
            SymlinkRejectedError,
            InvalidFileTypeError,
            RecordSizeError,
            StrictJsonError,
            OSError,
        ) as exc:
            raise LifecycleStateCorruptError(
                "lifecycle_corrupt",
                f"Failed to read lifecycle file {self._paths.agent_lifecycle_file}: {exc}",
            ) from exc
        return LifecycleHandoffRecord.from_dict(raw)

    def _read_current(self) -> LifecycleHandoffRecord | None:
        existing = self._read_existing_or_none()
        if existing is not None:
            return existing
        if self._is_fresh_runtime():
            return None
        raise LifecycleStateCorruptError(
            "lifecycle_missing",
            f"Non-fresh runtime is missing authoritative lifecycle file: {self._paths.agent_lifecycle_file}",
        )

    def _ensure_preemptible_lease_bootstrap_marker(
        self,
        *,
        runtime_id: RuntimeId,
        runtime_generation: int,
    ) -> None:
        identity_store = MachineIdentity(self._paths)
        marker_path = preemptible_lease_bootstrap_marker_path(self._paths)
        try:
            existing = identity_store.read_preemptible_lease_bootstrap_readonly()
        except MachineIdentityError as exc:
            raise LifecycleStateCorruptError(
                "preemptible_lease_bootstrap_invalid",
                f"Preemptible-lease bootstrap marker is invalid: {exc}",
            ) from exc
        if existing is not None:
            marker_rid, marker_gen, _dev, _ino = existing
            if marker_rid != runtime_id or marker_gen != runtime_generation:
                raise LifecycleStateCorruptError(
                    "preemptible_lease_bootstrap_mismatch",
                    (
                        "Existing preemptible-lease bootstrap marker does not match "
                        f"runtime ({runtime_id.value}, gen={runtime_generation}): "
                        f"found ({marker_rid.value}, gen={marker_gen})."
                    ),
                )
            return

        ensure_directory(self._paths.agent_dir, mode=0o755)
        payload = {
            "schema_version": 1,
            "runtime_id": runtime_id.value,
            "runtime_generation": runtime_generation,
        }
        try:
            create_if_absent_json(
                marker_path,
                payload,
                max_bytes=PREEMPTIBLE_LEASE_BOOTSTRAP_MAX_BYTES,
                mode=0o644,
            )
        except AlreadyExistsError as exc:
            try:
                concurrent = identity_store.read_preemptible_lease_bootstrap_readonly()
            except MachineIdentityError as read_exc:
                raise LifecycleStateCorruptError(
                    "preemptible_lease_bootstrap_invalid",
                    f"Preemptible-lease bootstrap marker is invalid: {read_exc}",
                ) from read_exc
            if concurrent is None or concurrent[0] != runtime_id or concurrent[1] != runtime_generation:
                raise LifecycleStateCorruptError(
                    "preemptible_lease_bootstrap_conflict",
                    "Concurrent preemptible-lease bootstrap marker conflicts with runtime installation.",
                ) from exc

    def _write_record(self, record: LifecycleHandoffRecord) -> None:
        ensure_directory(self._paths.agent_dir, mode=0o755)
        atomic_replace_json(
            self._paths.agent_lifecycle_file,
            record.to_dict(),
            max_bytes=LIFECYCLE_MAX_BYTES,
            mode=0o644,
        )
        fsync_directory(self._paths.agent_dir)

    def read_lifecycle_readonly(self) -> LifecycleHandoffRecord | None:
        """Read and validate ``agent/lifecycle.json`` without writes or lock creation."""
        return self._read_current()

    def _install_initial_lifecycle_record_locked(
        self,
        *,
        runtime_id: RuntimeId,
        registry_revision: Revision,
        timestamp: str,
    ) -> LifecycleHandoffRecord:
        runtime_generation = 1
        record = LifecycleHandoffRecord(
            schema_version=2,
            state="STOPPED",
            runtime_id=runtime_id,
            startup_sequence=1,
            registry_revision=registry_revision,
            exiting_from_wake_turn=None,
            owner=None,
            owner_exited=False,
            handover=None,
            updated_at=timestamp,
        )
        self._ensure_preemptible_lease_bootstrap_marker(
            runtime_id=runtime_id,
            runtime_generation=runtime_generation,
        )
        self._write_record(record)
        return record

    def initialize_fresh(
        self,
        *,
        runtime_id: RuntimeId,
        registry_revision: Revision,
        now_iso: str | None = None,
        blocking: bool = True,
    ) -> LifecycleHandoffRecord | BusyLockYield:
        """Initialize ``agent/lifecycle.json`` on a fresh runtime with ``startup_sequence = 1``."""
        if type(runtime_id) is not RuntimeId:
            raise LifecycleStateCorruptError(
                "invalid_lifecycle_runtime_id",
                f"Expected RuntimeId, got {type(runtime_id).__name__}.",
            )
        if type(registry_revision) is not Revision:
            raise LifecycleStateCorruptError(
                "invalid_lifecycle_revision",
                f"Expected Revision, got {type(registry_revision).__name__}.",
            )
        timestamp = _resolve_timestamp(now_iso)
        with self._lock_hierarchy.exclusive(self._lock_key(), blocking=blocking, create=True) as acq:
            if not acq.acquired:
                return BusyLockYield(lock_name="agent_lifecycle")
            if _entry_exists(self._paths.agent_lifecycle_file):
                raise LifecycleStateCorruptError(
                    "lifecycle_already_exists",
                    f"Cannot initialize fresh lifecycle: {self._paths.agent_lifecycle_file} already exists.",
                )
            bootstrap_stat = self._require_fresh_for_install(runtime_id)
            current_gen = MachineIdentity(self._paths).load_current_generation_readonly()
            if current_gen is not None and current_gen.runtime_id != runtime_id:
                raise LifecycleStateCorruptError(
                    "runtime_id_mismatch",
                    (
                        f"current-generation.json runtime_id does not match requested runtime_id: "
                        f"generation={current_gen.runtime_id.value}, requested={runtime_id.value}."
                    ),
                )
            record = self._install_initial_lifecycle_record_locked(
                runtime_id=runtime_id,
                registry_revision=registry_revision,
                timestamp=timestamp,
            )
            if bootstrap_stat is not None:
                self._unlink_bootstrap_marker(bootstrap_stat[0], bootstrap_stat[1])
            return record

    def initialize_for_replacement_locked(
        self,
        *,
        runtime_id: RuntimeId,
        registry_revision: Revision,
        now_iso: str | None = None,
    ) -> LifecycleHandoffRecord:
        """Initialize (or idempotently resume) ``agent/lifecycle.json`` for a replacement under Rank 15 EX."""
        self._lock_hierarchy.assert_held(self._lock_key(), min_mode="exclusive")
        if type(runtime_id) is not RuntimeId:
            raise LifecycleStateCorruptError(
                "invalid_lifecycle_runtime_id",
                f"Expected RuntimeId, got {type(runtime_id).__name__}.",
            )
        if type(registry_revision) is not Revision:
            raise LifecycleStateCorruptError(
                "invalid_lifecycle_revision",
                f"Expected Revision, got {type(registry_revision).__name__}.",
            )
        try:
            require_archived_replacement_transaction(self._paths, runtime_id)
        except MachineIdentityError as exc:
            raise LifecycleStateCorruptError(exc.code, exc.message) from exc
        if _entry_exists(lifecycle_bootstrap_marker_path(self._paths)):
            raise LifecycleStateCorruptError(
                "stale_bootstrap_marker_present",
                "Stale .bootstrap-pending marker must not exist during replacement lifecycle initialization.",
            )
        legacy_markers = detect_legacy_idle_markers(self._paths)
        if legacy_markers:
            raise LifecycleStateCorruptError(
                "legacy_idle_layout_detected",
                f"Legacy idle-job layout detected in runtime {self._paths.root}: {', '.join(legacy_markers)}",
            )
        if _entry_exists(self._paths.preemptible_lease_file):
            try:
                raw_lease = read_json_limited(
                    self._paths.preemptible_lease_file,
                    max_bytes=16_384,
                    record_type="preemptible_lease",
                )
            except (
                NotADirectoryError,
                SymlinkRejectedError,
                InvalidFileTypeError,
                RecordSizeError,
                StrictJsonError,
                OSError,
            ) as exc:
                raise LifecycleStateCorruptError(
                    "unarchived_previous_generation_present",
                    f"Existing preemptible-lease.json is unreadable during replacement: {exc}",
                ) from exc
            if not isinstance(raw_lease, Mapping) or raw_lease.get("runtime_id") != runtime_id.value:
                raise LifecycleStateCorruptError(
                    "unarchived_previous_generation_present",
                    "Existing preemptible-lease.json belongs to a different runtime_id and must be archived first.",
                )
        identity_store = MachineIdentity(self._paths)
        try:
            identity = identity_store.load_readonly()
            current_gen = identity_store.load_current_generation_readonly()
        except MachineIdentityError as exc:
            raise LifecycleStateCorruptError(
                "lifecycle_identity_invalid",
                f"Cannot initialize replacement lifecycle with invalid machine identity: {exc}",
            ) from exc
        if identity is None or current_gen is None:
            raise LifecycleStateCorruptError(
                "lifecycle_identity_invalid",
                "Replacement identity.json and current-generation.json must exist before initializing lifecycle.",
            )
        if identity.runtime_id != runtime_id or current_gen.runtime_id != runtime_id:
            raise LifecycleStateCorruptError(
                "runtime_id_mismatch",
                "Replacement identity/current-generation runtime_id does not match requested runtime_id.",
            )
        if _entry_exists(self._paths.agent_lifecycle_file):
            existing = self._read_existing_or_none()
            if (
                existing is not None
                and existing.schema_version == 2
                and existing.state == "STOPPED"
                and existing.runtime_id == runtime_id
                and existing.startup_sequence == 1
                and existing.registry_revision == registry_revision
                and existing.exiting_from_wake_turn is None
                and existing.owner is None
                and existing.owner_exited is False
                and existing.handover is None
            ):
                if not _entry_exists(self._paths.preemptible_lease_file):
                    try:
                        marker = identity_store.read_preemptible_lease_bootstrap_readonly()
                    except MachineIdentityError as exc:
                        raise LifecycleStateCorruptError(
                            "preemptible_lease_bootstrap_invalid",
                            f"Preemptible-lease bootstrap marker is invalid: {exc}",
                        ) from exc
                    if marker is None:
                        raise LifecycleStateCorruptError(
                            "preemptible_lease_slot_lost",
                            (
                                "Replacement lifecycle.json exists while preemptible-lease.json and its "
                                "bootstrap marker are both absent; refusing to re-mint bootstrap marker."
                            ),
                        )
                    marker_rid, marker_gen, _dev, _ino = marker
                    if marker_rid != runtime_id or marker_gen != 1:
                        raise LifecycleStateCorruptError(
                            "preemptible_lease_bootstrap_mismatch",
                            (
                                "Existing preemptible-lease bootstrap marker does not match "
                                f"runtime ({runtime_id.value}, gen=1): found ({marker_rid.value}, gen={marker_gen})."
                            ),
                        )
                return existing
            raise LifecycleStateCorruptError(
                "lifecycle_already_exists",
                f"Cannot initialize replacement lifecycle: {self._paths.agent_lifecycle_file} already exists with non-initial state.",
            )
        timestamp = _resolve_timestamp(now_iso)
        return self._install_initial_lifecycle_record_locked(
            runtime_id=runtime_id,
            registry_revision=registry_revision,
            timestamp=timestamp,
        )

    def enter_starting(
        self,
        *,
        runtime_id: RuntimeId,
        owner: LifecycleOwner,
        registry_revision: Revision,
        now_iso: str | None = None,
        blocking: bool = True,
    ) -> LifecycleHandoffRecord | BusyLockYield:
        """Transition into ``STARTING`` under Rank 15 and strictly increment ``startup_sequence``."""
        if type(runtime_id) is not RuntimeId:
            raise LifecycleStateCorruptError(
                "invalid_lifecycle_runtime_id",
                f"Expected RuntimeId, got {type(runtime_id).__name__}.",
            )
        if type(owner) is not LifecycleOwner:
            raise LifecycleStateCorruptError(
                "invalid_lifecycle_owner",
                f"Expected LifecycleOwner, got {type(owner).__name__}.",
            )
        if type(registry_revision) is not Revision:
            raise LifecycleStateCorruptError(
                "invalid_lifecycle_revision",
                f"Expected Revision, got {type(registry_revision).__name__}.",
            )
        timestamp = _resolve_timestamp(now_iso)
        with self._lock_hierarchy.exclusive(self._lock_key(), blocking=blocking, create=True) as acq:
            if not acq.acquired:
                return BusyLockYield(lock_name="agent_lifecycle")
            previous = self._read_existing_or_none()
            if previous is None:
                if has_authoritative_runtime_data(
                    self._paths,
                    include_identity_files=True,
                    include_bootstrap_marker=True,
                    include_preemptible_lease_bootstrap_marker=False,
                ):
                    raise LifecycleStateCorruptError(
                        "lifecycle_runtime_not_fresh",
                        (
                            f"Cannot create missing lifecycle during enter_starting on non-fresh runtime: "
                            f"{self._paths.agent_lifecycle_file}"
                        ),
                    )
                self._ensure_preemptible_lease_bootstrap_marker(
                    runtime_id=runtime_id,
                    runtime_generation=1,
                )
                next_seq = 1
                next_wake = 0
            else:
                if previous.runtime_id != runtime_id:
                    raise LifecycleStateCorruptError(
                        "runtime_id_mismatch",
                        (
                            f"enter_starting runtime_id does not match existing lifecycle record: "
                            f"current={previous.runtime_id.value}, requested={runtime_id.value}."
                        ),
                    )
                self._verify_existing_identity_continuity_readonly(previous.runtime_id)
                self._consume_bootstrap_marker_if_present(expected_runtime_id=previous.runtime_id)
                next_seq = previous.startup_sequence + 1
                next_wake = previous.local_wake_turn
            record = LifecycleHandoffRecord(
                schema_version=2,
                state="STARTING",
                runtime_id=runtime_id,
                startup_sequence=next_seq,
                registry_revision=registry_revision,
                exiting_from_wake_turn=None,
                owner=owner,
                owner_exited=False,
                handover=None,
                updated_at=timestamp,
                local_wake_turn=next_wake,
            )
            self._write_record(record)
            return record

    def locked_update(
        self,
        mutator: Callable[[LifecycleHandoffRecord | None], LifecycleHandoffRecord | None],
        *,
        blocking: bool = True,
        extra_shared_locks: Sequence[LockKey] = (),
    ) -> LifecycleHandoffRecord | None | BusyLockYield:
        """Apply ``mutator`` under Rank 15 (and optional higher-rank shared locks) atomically."""
        with self._lock_hierarchy.exclusive(self._lock_key(), blocking=blocking, create=True) as acq:
            if not acq.acquired:
                return BusyLockYield(lock_name="agent_lifecycle")
            with contextlib.ExitStack() as stack:
                for extra_lock in extra_shared_locks:
                    extra_acq = stack.enter_context(
                        self._lock_hierarchy.shared(extra_lock, blocking=blocking, create=True)
                    )
                    if not extra_acq.acquired:
                        return BusyLockYield(lock_name=extra_lock.path.stem)
                current = self._read_existing_or_none()
                if current is None:
                    if has_authoritative_runtime_data(
                        self._paths,
                        include_identity_files=True,
                        include_bootstrap_marker=True,
                        include_preemptible_lease_bootstrap_marker=False,
                    ):
                        raise LifecycleStateCorruptError(
                            "lifecycle_missing",
                            f"Non-fresh runtime is missing authoritative lifecycle file: {self._paths.agent_lifecycle_file}",
                        )
                else:
                    self._verify_existing_identity_continuity_readonly(current.runtime_id)
                next_record = mutator(current)
                if next_record is None:
                    if current is None and not self._is_fresh_runtime():
                        raise LifecycleStateCorruptError(
                            "lifecycle_missing",
                            f"Non-fresh runtime is missing authoritative lifecycle file: {self._paths.agent_lifecycle_file}",
                        )
                    return None
                if type(next_record) is not LifecycleHandoffRecord:
                    raise LifecycleStateCorruptError(
                        "invalid_lifecycle_record",
                        f"mutator must return LifecycleHandoffRecord or None, got {type(next_record).__name__}.",
                    )
                if current is None:
                    if next_record.startup_sequence != 1:
                        raise LifecycleStateCorruptError(
                            "invalid_startup_sequence_transition",
                            (
                                "Initial lifecycle record must start at startup_sequence=1, "
                                f"got {next_record.startup_sequence}."
                            ),
                        )
                    self._ensure_preemptible_lease_bootstrap_marker(
                        runtime_id=next_record.runtime_id,
                        runtime_generation=1,
                    )
                else:
                    if next_record.runtime_id != current.runtime_id:
                        raise LifecycleStateCorruptError(
                            "runtime_id_mismatch",
                            (
                                f"lifecycle.runtime_id cannot change across transitions: "
                                f"current={current.runtime_id.value}, next={next_record.runtime_id.value}."
                            ),
                        )
                    if next_record.startup_sequence < current.startup_sequence:
                        raise LifecycleStateCorruptError(
                            "startup_sequence_regressed",
                            (
                                f"startup_sequence must be monotonically non-decreasing: "
                                f"current={current.startup_sequence}, next={next_record.startup_sequence}."
                            ),
                        )
                    entering_starting = next_record.state == "STARTING" and (
                        current.state != "STARTING" or next_record.owner != current.owner
                    )
                    if entering_starting:
                        expected_seq = current.startup_sequence + 1
                        if next_record.startup_sequence != expected_seq:
                            raise LifecycleStateCorruptError(
                                "invalid_startup_sequence_transition",
                                (
                                    f"Entering STARTING must advance startup_sequence by exactly 1: "
                                    f"current={current.startup_sequence}, expected={expected_seq}, "
                                    f"next={next_record.startup_sequence}."
                                ),
                            )
                    elif next_record.startup_sequence != current.startup_sequence:
                        raise LifecycleStateCorruptError(
                            "invalid_startup_sequence_transition",
                            (
                                f"Transition {current.state} -> {next_record.state} must preserve "
                                f"startup_sequence={current.startup_sequence}, got {next_record.startup_sequence}."
                            ),
                        )
                    if next_record.local_wake_turn < current.local_wake_turn:
                        raise LifecycleStateCorruptError(
                            "wake_turn_regressed",
                            (
                                f"local_wake_turn must be monotonically non-decreasing: "
                                f"current={current.local_wake_turn}, next={next_record.local_wake_turn}."
                            ),
                        )
                    self._consume_bootstrap_marker_if_present(expected_runtime_id=current.runtime_id)
                self._write_record(next_record)
                return next_record

    def bump_wake_turn(
        self,
        *,
        now_iso: str | None = None,
        blocking: bool = True,
    ) -> LifecycleHandoffRecord | BusyLockYield:
        """Atomically increment ``local_wake_turn`` by 1 under Rank 15 (CLI activation wake)."""
        timestamp = _resolve_timestamp(now_iso)

        def _mutator(current: LifecycleHandoffRecord | None) -> LifecycleHandoffRecord:
            if current is None:
                raise LifecycleStateCorruptError(
                    "lifecycle_missing",
                    f"Cannot bump wake turn before lifecycle record exists: {self._paths.agent_lifecycle_file}",
                )
            return LifecycleHandoffRecord(
                schema_version=2,
                state=current.state,
                runtime_id=current.runtime_id,
                startup_sequence=current.startup_sequence,
                registry_revision=current.registry_revision,
                exiting_from_wake_turn=current.exiting_from_wake_turn,
                owner=current.owner,
                owner_exited=current.owner_exited,
                handover=current.handover,
                updated_at=timestamp,
                local_wake_turn=current.local_wake_turn + 1,
            )

        updated = self.locked_update(_mutator, blocking=blocking)
        if isinstance(updated, BusyLockYield):
            return updated
        assert updated is not None
        return updated


__all__ = (
    "LIFECYCLE_MAX_BYTES",
    "AgentLifecycleStore",
    "LifecycleHandover",
    "LifecycleHandoffRecord",
    "LifecycleOwner",
    "LifecycleState",
    "LocalLifecycleLockRank",
)
