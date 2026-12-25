"""Format-7 Gather slot authority, 3-phase crash-safe replacement, and recovery.

Owns ``SharedGatherLockRank.GATHER = 60`` exclusively. Delegates all pure
Gather capacity and competitor-blocking rules to ``kernel.evaluate_gather_policy``
and ``kernel.evaluate_gather_competitor_admission``.
"""

from __future__ import annotations

import secrets
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import IntEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal, NoReturn, Protocol

from .. import kernel
from .. import storage as storage_mod
from ._common import ACTOR_KEYS as _ACTOR_KEYS
from ._common import CAS_ENVELOPE_OVERHEAD_BYTES as _CAS_ENVELOPE_OVERHEAD_BYTES
from ._common import MAX_PLAN_RETRIES as _MAX_PLAN_RETRIES
from ._common import fail_closed as _fail
from ._common import normalize_utc as _normalize_utc
from ._common import require_type as _req_type
from .events import DomainEvent, GatherSlotUpdatedEvent, ProjectReasonCode, TaskUpsertedEvent, project_reason
from .format import FORMAT_VERSION
from .group_cell import GroupAggregate, GroupCellStore
from .layout import GATHER_SLOT_MAX_BYTES, ProjectLayout, observation_shard_scope_key, ready_owner_scope_key
from .locks import LockSpec, ProjectLockManager
from .registration import RegistrationRecord, RegistrationStore
from .scope_fence import ScopeFenceStore, ScopeTouch
from .task_cell import TaskActor, TaskAggregate, TaskCellStore, TxDecisionRecord
from .tx import ProjectTx, TxCommitResult

GatherSlotPhase = Literal["IDLE", "ARMING", "ACTIVE"]
GatherFailpoint = Literal["after_arming", "after_clear_old", "after_set_new"]
GatherOutcomeStatus = Literal[
    "armed",
    "ungathered",
    "cleared",
    "noop",
    "rejected",
    "conflict",
    "not_found",
    "unknown",
]
GatherReconcileAction = Literal[
    "noop_already_idle",
    "noop_generation_mismatch",
    "noop_still_active",
    "completed_to_active",
    "rolled_back_to_idle",
    "released_to_idle",
    "conflict",
    "unknown",
]

GATHER_SCHEMA_FORMAT: Final[int] = FORMAT_VERSION
GATHER_PAYLOAD_KIND: Final[str] = "gather_slot"

_VALID_PHASES: Final[frozenset[str]] = frozenset({"IDLE", "ARMING", "ACTIVE"})
_VALID_OUTCOMES: Final[frozenset[str]] = frozenset(
    {"armed", "ungathered", "cleared", "noop", "rejected", "conflict", "not_found", "unknown"}
)
_VALID_RECONCILE_ACTIONS: Final[frozenset[str]] = frozenset(
    {
        "noop_already_idle",
        "noop_generation_mismatch",
        "noop_still_active",
        "completed_to_active",
        "rolled_back_to_idle",
        "released_to_idle",
        "conflict",
        "unknown",
    }
)
_TARGET_KEYS: Final[frozenset[str]] = frozenset({"task_id", "group_name", "gather_id", "generation", "owner_scope_key"})
_PAYLOAD_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_format",
        "kind",
        "machine_name",
        "phase",
        "generation",
        "op_id",
        "gather_id",
        "active_target",
        "arming_old_target",
        "arming_new_target",
        "registration_generation",
        "requested_gpus",
        "created_at",
        "created_by_machine",
        "updated_at",
        "actor",
    }
)
_NON_BLOCKING_POLICY_STATES: Final[frozenset[kernel.GatherPolicyState]] = frozenset(
    {kernel.GatherPolicyState.PERMANENTLY_INFEASIBLE, kernel.GatherPolicyState.UNRESOLVED}
)


class SharedGatherLockRank(IntEnum):
    """Shared lock rank owned exclusively by ``project/gather.py``."""

    GATHER = 60


class _PlanChanged(Exception):
    """Raised inside a locked action when pre-planned lock/scope sets became stale."""


class _GatherCasLost(Exception):
    """Raised when a CAS publish inside a multi-step gather transaction loses."""

    def __init__(self, winner_rev: int, winner_tx_id: str) -> None:
        super().__init__(f"CAS lost to rev={winner_rev} tx={winner_tx_id}")
        self.winner_rev = winner_rev
        self.winner_tx_id = winner_tx_id


class _GatherCasUnknown(Exception):
    """Raised when a CAS publish inside a multi-step gather transaction is indeterminate."""

    def __init__(self, reason: str, reason_ref: kernel.ReasonRef) -> None:
        super().__init__(reason)
        self.reason = reason
        self.reason_ref = reason_ref


def _coerce_machine_name(value: kernel.MachineName | str) -> kernel.MachineName:
    if type(value) is kernel.MachineName:
        return value
    if type(value) is str:
        return kernel.MachineName(value)
    raise kernel.ValidationError("invalid_machine_name", f"Expected MachineName or str, got {type(value).__name__}.")


def _req_utc_datetime(value: object, name: str = "now_utc") -> str:
    if type(value) is not datetime or value.tzinfo is not timezone.utc:
        raise kernel.ValidationError(f"invalid_{name}", f"{name} must be a UTC-aware datetime.")
    return kernel.format_utc_seconds(value)


def _actor_payload(actor: kernel.VerifiedActor | Mapping[str, Any] | None) -> MappingProxyType[str, Any] | None:
    if actor is None:
        return None
    if type(actor) is kernel.VerifiedActor:
        rid = None if actor.runtime_id is None else actor.runtime_id.value
        return MappingProxyType(
            {"principal": actor.principal.value, "machine_name": actor.machine_name.value, "runtime_id": rid}
        )
    if isinstance(actor, Mapping):
        try:
            checked = storage_mod.require_mapping_exact_keys(actor, _ACTOR_KEYS, record_type="gather_slot.actor")
        except storage_mod.StrictJsonError as exc:
            _fail("corrupt_gather_slot", str(exc))
        principal = kernel.PrincipalKind(checked["principal"])
        machine = kernel.MachineName(checked["machine_name"])
        rid_raw = checked["runtime_id"]
        rid = None if rid_raw is None else kernel.RuntimeId(rid_raw).value
        return MappingProxyType({"principal": principal.value, "machine_name": machine.value, "runtime_id": rid})
    raise kernel.ValidationError("invalid_actor", f"Expected VerifiedActor or Mapping, got {type(actor).__name__}.")


def _new_tx_id(prefix: str) -> kernel.TxId:
    return kernel.TxId(f"{prefix}-{secrets.token_hex(8)}")


def _new_op_id() -> kernel.OperationId:
    return kernel.OperationId(f"gthop-{secrets.token_hex(8)}")


def _new_gather_id() -> kernel.GatherId:
    return kernel.GatherId(f"gth-{secrets.token_hex(8)}")


def _validate_owner_scope(
    group_name: kernel.GroupName | None,
    owner_scope_key: kernel.ScopeKey | None,
) -> None:
    if owner_scope_key is None:
        return
    value = owner_scope_key.value
    if not value.startswith("ready:") or value == "ready:catalog" or value.startswith("ready:gather."):
        raise kernel.ValidationError("invalid_owner_scope_key", f"Invalid owner ScopeKey: {value!r}.")
    if group_name is not None and value != f"ready:group.{group_name.value}":
        raise kernel.ValidationError(
            "owner_scope_group_mismatch",
            f"owner_scope_key {value!r} disagrees with group {group_name.value!r}.",
        )


def _owner_scope_from_ref(ref: GatherTargetRef | None) -> kernel.ScopeKey | None:
    if ref is None:
        return None
    if ref.owner_scope_key is not None:
        return ref.owner_scope_key
    if ref.group_name is not None:
        return kernel.ScopeKey(f"ready:group.{ref.group_name.value}")
    return None


def _owner_scope_from_task(task: TaskAggregate | None) -> kernel.ScopeKey | None:
    if task is None:
        return None
    return ready_owner_scope_key(task.placement, group_name=task.group_name)


def _matches_binding(
    task: TaskAggregate,
    machine_name: kernel.MachineName,
    ref: GatherTargetRef,
) -> bool:
    binding = task.scheduling.gather
    return (
        binding is not None
        and binding.target_machine == machine_name
        and binding.gather_id == ref.gather_id
        and binding.generation == ref.generation
    )


@dataclass(frozen=True, slots=True)
class GatherTargetRef:
    """Complete Gather owner locator persisted in ``ARMING`` and ``ACTIVE`` slot cells."""

    task_id: kernel.TaskId
    group_name: kernel.GroupName | None
    gather_id: kernel.GatherId
    generation: kernel.Generation
    owner_scope_key: kernel.ScopeKey | None = None

    def __post_init__(self) -> None:
        _req_type("task_id", self.task_id, kernel.TaskId)
        _req_type("group_name", self.group_name, kernel.GroupName, optional=True)
        _req_type("gather_id", self.gather_id, kernel.GatherId)
        _req_type("generation", self.generation, kernel.Generation)
        _req_type("owner_scope_key", self.owner_scope_key, kernel.ScopeKey, optional=True)
        _validate_owner_scope(self.group_name, self.owner_scope_key)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id.value,
            "group_name": None if self.group_name is None else self.group_name.value,
            "gather_id": self.gather_id.value,
            "generation": self.generation.value,
            "owner_scope_key": None if self.owner_scope_key is None else self.owner_scope_key.value,
        }

    @classmethod
    def from_dict(cls, data: object) -> GatherTargetRef:
        try:
            mapping = storage_mod.require_mapping_exact_keys(data, _TARGET_KEYS, record_type="gather_target_ref")
            return cls(
                task_id=kernel.TaskId(mapping["task_id"]),
                group_name=None if mapping["group_name"] is None else kernel.GroupName(mapping["group_name"]),
                gather_id=kernel.GatherId(mapping["gather_id"]),
                generation=kernel.Generation(mapping["generation"]),
                owner_scope_key=(
                    None if mapping["owner_scope_key"] is None else kernel.ScopeKey(mapping["owner_scope_key"])
                ),
            )
        except (storage_mod.StrictJsonError, kernel.ValidationError, TypeError) as exc:
            _fail("corrupt_gather_slot", str(exc))


@dataclass(frozen=True, slots=True)
class GatherSlotSnapshot:
    """Validated Format-7 Gather slot cell at ``scheduling/gathers/<machine>/`` (``<= 8 KiB``)."""

    machine_name: kernel.MachineName
    phase: GatherSlotPhase
    generation: int
    op_id: kernel.OperationId | None = None
    gather_id: kernel.GatherId | None = None
    active_target: GatherTargetRef | None = None
    arming_old_target: GatherTargetRef | None = None
    arming_new_target: GatherTargetRef | None = None
    registration_generation: kernel.Incarnation | None = None
    requested_gpus: int | None = None
    created_at: str | None = None
    created_by_machine: kernel.MachineName | None = None
    updated_at: str | None = None
    actor: Mapping[str, Any] | None = None
    rev: kernel.Revision | None = None
    cell_incarnation: kernel.Incarnation | None = None
    schema_format: int = GATHER_SCHEMA_FORMAT

    def __post_init__(self) -> None:
        _req_type("machine_name", self.machine_name, kernel.MachineName)
        if type(self.phase) is not str or self.phase not in _VALID_PHASES:
            raise kernel.ValidationError("invalid_gather_phase", f"Invalid phase: {self.phase!r}.")
        if kernel.require_strict_int(self.schema_format, "schema_format") != GATHER_SCHEMA_FORMAT:
            raise kernel.ValidationError("unsupported_project_format", f"Expected Format-{GATHER_SCHEMA_FORMAT}.")
        kernel.require_strict_int(self.generation, "generation", min_value=0)
        _req_type("op_id", self.op_id, kernel.OperationId, optional=True)
        _req_type("gather_id", self.gather_id, kernel.GatherId, optional=True)
        _req_type("active_target", self.active_target, GatherTargetRef, optional=True)
        _req_type("arming_old_target", self.arming_old_target, GatherTargetRef, optional=True)
        _req_type("arming_new_target", self.arming_new_target, GatherTargetRef, optional=True)
        _req_type("registration_generation", self.registration_generation, kernel.Incarnation, optional=True)
        if self.requested_gpus is not None:
            kernel.require_strict_int(self.requested_gpus, "requested_gpus", min_value=1)
        for ts_name in ("created_at", "updated_at"):
            ts_val = getattr(self, ts_name)
            if ts_val is not None and not kernel.is_valid_utc_timestamp(ts_val):
                raise kernel.ValidationError(f"invalid_{ts_name}", f"Invalid UTC timestamp for {ts_name}: {ts_val!r}.")
        _req_type("created_by_machine", self.created_by_machine, kernel.MachineName, optional=True)
        _req_type("rev", self.rev, kernel.Revision, optional=True)
        _req_type("cell_incarnation", self.cell_incarnation, kernel.Incarnation, optional=True)
        object.__setattr__(self, "actor", _actor_payload(self.actor))

        if self.phase == "IDLE":
            if any(x is not None for x in (self.active_target, self.arming_old_target, self.arming_new_target)):
                raise kernel.ValidationError("invalid_idle_gather_slot", "IDLE gather slot forbids target locators.")
            if self.rev is not None and self.rev.value >= 1 and self.generation < 1:
                raise kernel.ValidationError("invalid_gather_generation", "Persisted gather slot requires gen >= 1.")
        elif self.phase == "ARMING":
            if self.generation < 1 or self.op_id is None or self.gather_id is None or self.arming_new_target is None:
                raise kernel.ValidationError(
                    "invalid_arming_gather_slot", "ARMING requires generation>=1, op_id, gather_id, arming_new_target."
                )
            if self.active_target is not None:
                raise kernel.ValidationError("invalid_arming_gather_slot", "ARMING forbids active_target.")
            if (
                self.arming_new_target.gather_id != self.gather_id
                or self.arming_new_target.generation.value != self.generation
            ):
                raise kernel.ValidationError(
                    "invalid_arming_gather_slot", "arming_new_target must match slot gather_id and generation."
                )
            if self.arming_old_target is not None and self.arming_old_target.generation.value >= self.generation:
                raise kernel.ValidationError(
                    "invalid_arming_gather_slot", "arming_old_target generation must precede slot generation."
                )
        else:
            if self.generation < 1 or self.op_id is None or self.gather_id is None or self.active_target is None:
                raise kernel.ValidationError(
                    "invalid_active_gather_slot", "ACTIVE requires generation>=1, op_id, gather_id, active_target."
                )
            if self.arming_old_target is not None or self.arming_new_target is not None:
                raise kernel.ValidationError("invalid_active_gather_slot", "ACTIVE forbids arming target locators.")
            if self.active_target.gather_id != self.gather_id or self.active_target.generation.value != self.generation:
                raise kernel.ValidationError(
                    "invalid_active_gather_slot", "active_target must match slot gather_id and generation."
                )

    @property
    def old_task_id(self) -> kernel.TaskId | None:
        return None if self.arming_old_target is None else self.arming_old_target.task_id

    @property
    def old_group(self) -> kernel.GroupName | None:
        return None if self.arming_old_target is None else self.arming_old_target.group_name

    @property
    def old_gen(self) -> kernel.Generation | None:
        return None if self.arming_old_target is None else self.arming_old_target.generation

    @property
    def new_task_id(self) -> kernel.TaskId | None:
        target = self.arming_new_target if self.phase == "ARMING" else self.active_target
        return None if target is None else target.task_id

    @property
    def new_group(self) -> kernel.GroupName | None:
        target = self.arming_new_target if self.phase == "ARMING" else self.active_target
        return None if target is None else target.group_name

    @property
    def new_gen(self) -> kernel.Generation | None:
        target = self.arming_new_target if self.phase == "ARMING" else self.active_target
        return None if target is None else target.generation

    @classmethod
    def synthetic_idle(cls, machine_name: kernel.MachineName) -> GatherSlotSnapshot:
        """Return an unpersisted synthetic ``IDLE`` snapshot (``rev=0, generation=0``)."""
        return cls(machine_name=machine_name, phase="IDLE", generation=0, rev=kernel.Revision(0))

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_format": self.schema_format,
            "kind": GATHER_PAYLOAD_KIND,
            "machine_name": self.machine_name.value,
            "phase": self.phase,
            "generation": self.generation,
            "op_id": None if self.op_id is None else self.op_id.value,
            "gather_id": None if self.gather_id is None else self.gather_id.value,
            "active_target": None if self.active_target is None else self.active_target.to_dict(),
            "arming_old_target": None if self.arming_old_target is None else self.arming_old_target.to_dict(),
            "arming_new_target": None if self.arming_new_target is None else self.arming_new_target.to_dict(),
            "registration_generation": (
                None if self.registration_generation is None else self.registration_generation.value
            ),
            "requested_gpus": self.requested_gpus,
            "created_at": self.created_at,
            "created_by_machine": None if self.created_by_machine is None else self.created_by_machine.value,
            "updated_at": self.updated_at,
            "actor": None if self.actor is None else dict(self.actor),
        }
        size = len(storage_mod.canonical_json_bytes(payload, record_type="gather_slot"))
        if size > GATHER_SLOT_MAX_BYTES - _CAS_ENVELOPE_OVERHEAD_BYTES:
            raise storage_mod.RecordSizeError("gather_slot", size + _CAS_ENVELOPE_OVERHEAD_BYTES, GATHER_SLOT_MAX_BYTES)
        return payload

    @classmethod
    def from_cell_snapshot(cls, snapshot: storage_mod.CellSnapshot) -> GatherSlotSnapshot:
        try:
            mapping = storage_mod.require_mapping_exact_keys(
                snapshot.payload, _PAYLOAD_KEYS, record_type="gather_slot.payload"
            )
        except storage_mod.StrictJsonError as exc:
            _fail("corrupt_gather_slot", str(exc))
        if mapping["schema_format"] != GATHER_SCHEMA_FORMAT or mapping["kind"] != GATHER_PAYLOAD_KIND:
            _fail(
                "corrupt_gather_slot",
                f"Expected Format-{GATHER_SCHEMA_FORMAT} kind={GATHER_PAYLOAD_KIND!r}.",
                ProjectReasonCode.SCHEMA_VERSION_MISMATCH,
            )
        try:
            return cls(
                schema_format=mapping["schema_format"],
                machine_name=kernel.MachineName(mapping["machine_name"]),
                phase=mapping["phase"],
                generation=mapping["generation"],
                op_id=None if mapping["op_id"] is None else kernel.OperationId(mapping["op_id"]),
                gather_id=None if mapping["gather_id"] is None else kernel.GatherId(mapping["gather_id"]),
                active_target=None
                if mapping["active_target"] is None
                else GatherTargetRef.from_dict(mapping["active_target"]),
                arming_old_target=(
                    None
                    if mapping["arming_old_target"] is None
                    else GatherTargetRef.from_dict(mapping["arming_old_target"])
                ),
                arming_new_target=(
                    None
                    if mapping["arming_new_target"] is None
                    else GatherTargetRef.from_dict(mapping["arming_new_target"])
                ),
                registration_generation=(
                    None
                    if mapping["registration_generation"] is None
                    else kernel.Incarnation(mapping["registration_generation"])
                ),
                requested_gpus=mapping["requested_gpus"],
                created_at=mapping["created_at"],
                created_by_machine=(
                    None if mapping["created_by_machine"] is None else kernel.MachineName(mapping["created_by_machine"])
                ),
                updated_at=mapping["updated_at"],
                actor=mapping["actor"],
                rev=kernel.Revision(snapshot.rev),
                cell_incarnation=kernel.Incarnation(snapshot.cell_incarnation),
            )
        except kernel.FailClosedError:
            raise
        except (kernel.ValidationError, storage_mod.RecordSizeError, TypeError) as exc:
            _fail("corrupt_gather_slot", str(exc))


@dataclass(frozen=True, slots=True)
class ArmGatherRequest:
    """Request to arm or crash-safely replace a machine's Gather slot."""

    machine_name: kernel.MachineName
    task_id: kernel.TaskId
    op_id: kernel.OperationId | None = None
    gather_id: kernel.GatherId | None = None
    replace_existing: bool = False
    machine_view: kernel.MachineView | None = None
    group_gpu_usage: int = 0
    group_gpu_limit: int | None = None
    target_structurally_infeasible: bool = False
    authority_known: bool = True
    expected_rev: kernel.ExpectedRevision | int | None = None

    def __post_init__(self) -> None:
        _req_type("machine_name", self.machine_name, kernel.MachineName)
        _req_type("task_id", self.task_id, kernel.TaskId)
        _req_type("op_id", self.op_id, kernel.OperationId, optional=True)
        _req_type("gather_id", self.gather_id, kernel.GatherId, optional=True)
        kernel.require_strict_bool(self.replace_existing, "replace_existing")
        _req_type("machine_view", self.machine_view, kernel.MachineView, optional=True)
        kernel.require_strict_int(self.group_gpu_usage, "group_gpu_usage", min_value=0)
        if self.group_gpu_limit is not None:
            kernel.require_strict_int(self.group_gpu_limit, "group_gpu_limit", min_value=0)
        kernel.require_strict_bool(self.target_structurally_infeasible, "target_structurally_infeasible")
        kernel.require_strict_bool(self.authority_known, "authority_known")


@dataclass(frozen=True, slots=True)
class GatherOutcome:
    """Result returned by ``arm_gather``, ``ungather``, and ``clear_overlay_on_claim``."""

    status: GatherOutcomeStatus
    machine_name: kernel.MachineName | None
    task_id: kernel.TaskId
    slot: GatherSlotSnapshot | None
    task: TaskAggregate | None = None
    policy_decision: kernel.GatherPolicyDecision | None = None
    reason: kernel.ReasonRef | None = None
    events: tuple[DomainEvent, ...] = ()

    def __post_init__(self) -> None:
        if type(self.status) is not str or self.status not in _VALID_OUTCOMES:
            raise kernel.ValidationError("invalid_gather_outcome", f"Invalid status: {self.status!r}.")
        _req_type("machine_name", self.machine_name, kernel.MachineName, optional=True)
        _req_type("task_id", self.task_id, kernel.TaskId)
        _req_type("slot", self.slot, GatherSlotSnapshot, optional=True)
        _req_type("task", self.task, TaskAggregate, optional=True)
        _req_type("policy_decision", self.policy_decision, kernel.GatherPolicyDecision, optional=True)
        _req_type("reason", self.reason, kernel.ReasonRef, optional=True)
        object.__setattr__(self, "events", tuple(self.events))


@dataclass(frozen=True, slots=True)
class GatherReconcileOutcome:
    """Result returned by ``reconcile_gather_slot``."""

    action: GatherReconcileAction
    machine_name: kernel.MachineName
    slot: GatherSlotSnapshot
    cleared_task_ids: tuple[kernel.TaskId, ...] = ()
    policy_decision: kernel.GatherPolicyDecision | None = None
    reason: kernel.ReasonRef | None = None
    events: tuple[DomainEvent, ...] = ()

    def __post_init__(self) -> None:
        if type(self.action) is not str or self.action not in _VALID_RECONCILE_ACTIONS:
            raise kernel.ValidationError("invalid_gather_reconcile_action", f"Invalid action: {self.action!r}.")
        _req_type("machine_name", self.machine_name, kernel.MachineName)
        _req_type("slot", self.slot, GatherSlotSnapshot)
        if type(self.cleared_task_ids) is not tuple or any(
            type(tid) is not kernel.TaskId for tid in self.cleared_task_ids
        ):
            raise kernel.ValidationError("invalid_cleared_task_ids", "cleared_task_ids must be tuple[TaskId, ...].")
        _req_type("policy_decision", self.policy_decision, kernel.GatherPolicyDecision, optional=True)
        _req_type("reason", self.reason, kernel.ReasonRef, optional=True)
        object.__setattr__(self, "events", tuple(self.events))


def _evaluate_policy_for_target(
    machine_view: kernel.MachineView,
    *,
    requested_gpus: int,
    target_task_id: kernel.TaskId,
    target_group_name: kernel.GroupName | None,
    group_gpu_usage: int,
    group_gpu_limit: int | None,
    target_structurally_infeasible: bool,
    authority_known: bool,
) -> kernel.GatherPolicyDecision:
    return kernel.evaluate_gather_policy(
        machine_view,
        requested_gpus=requested_gpus,
        group_gpu_usage=group_gpu_usage,
        group_gpu_limit=group_gpu_limit,
        target_task_id=target_task_id,
        target_group_name=target_group_name,
        target_structurally_infeasible=target_structurally_infeasible,
        authority_known=authority_known,
    )


def _evaluate_optional_policy(
    machine_name: kernel.MachineName,
    machine_view: kernel.MachineView | None,
    *,
    requested_gpus: int,
    target_task_id: kernel.TaskId,
    target_group_name: kernel.GroupName | None,
    group_gpu_usage: int,
    group_gpu_limit: int | None,
    target_structurally_infeasible: bool,
    authority_known: bool,
) -> kernel.GatherPolicyDecision | None:
    if machine_view is not None:
        return _evaluate_policy_for_target(
            machine_view,
            requested_gpus=requested_gpus,
            target_task_id=target_task_id,
            target_group_name=target_group_name,
            group_gpu_usage=group_gpu_usage,
            group_gpu_limit=group_gpu_limit,
            target_structurally_infeasible=target_structurally_infeasible,
            authority_known=authority_known,
        )
    if target_structurally_infeasible:
        return _evaluate_policy_for_target(
            kernel.MachineView(machine_name=machine_name),
            requested_gpus=requested_gpus,
            target_task_id=target_task_id,
            target_group_name=target_group_name,
            group_gpu_usage=group_gpu_usage,
            group_gpu_limit=group_gpu_limit,
            target_structurally_infeasible=True,
            authority_known=authority_known,
        )
    return None


def check_gather_eligibility(
    task: TaskAggregate | None,
    *,
    has_tombstone: bool = False,
    machine_name: kernel.MachineName,
    group: GroupAggregate | None = None,
    allow_existing_target: GatherTargetRef | None = None,
    require_existing_target: bool = False,
) -> tuple[bool, kernel.ReasonRef | None]:
    """Public read-only wrapper exposing L1 Gather eligibility rules for previews and claim validation."""
    return _check_task_eligibility(
        task,
        has_tombstone=has_tombstone,
        machine_name=machine_name,
        group=group,
        allow_existing_target=allow_existing_target,
        require_existing_target=require_existing_target,
    )


def _check_task_eligibility(
    task: TaskAggregate | None,
    *,
    has_tombstone: bool,
    machine_name: kernel.MachineName,
    group: GroupAggregate | None,
    allow_existing_target: GatherTargetRef | None = None,
    require_existing_target: bool = False,
) -> tuple[bool, kernel.ReasonRef | None]:
    if has_tombstone:
        return False, project_reason(ProjectReasonCode.TASK_CLEANED)
    if task is None:
        return False, project_reason(ProjectReasonCode.TASK_NOT_FOUND)
    if task.phase != "queued":
        return False, project_reason(ProjectReasonCode.VALIDATION_FAILED)
    if task.active_claim is not None or task.current_attempt is not None:
        return False, project_reason(ProjectReasonCode.VALIDATION_FAILED)
    if task.control.cleanup_pending or task.control.cleanup_op_id is not None:
        return False, project_reason(ProjectReasonCode.VALIDATION_FAILED)
    if task.control.cancellation_requested_at is not None or task.control.cancellation_op_id is not None:
        return False, project_reason(ProjectReasonCode.VALIDATION_FAILED)
    if task.scheduling.paused:
        return False, project_reason(ProjectReasonCode.VALIDATION_FAILED)
    if task.spec_ref.lane is not kernel.Lane.GPU or task.spec_ref.requested_gpus < 1:
        return False, project_reason(ProjectReasonCode.VALIDATION_FAILED)
    if task.placement.mode is kernel.PlacementMode.MACHINES and machine_name not in task.placement.machines:
        return False, project_reason(ProjectReasonCode.VALIDATION_FAILED)
    if task.group_name is not None:
        if group is None or group.name != task.group_name or group.dispatch_state != "active":
            return False, project_reason(ProjectReasonCode.VALIDATION_FAILED)
        worker = group.worker_set.get(machine_name.value)
        if worker is None or worker.state != "active" or worker.scheduling_role != "primary":
            return False, project_reason(ProjectReasonCode.VALIDATION_FAILED)
        if not kernel.fits_worker_gpu_limit(task.spec_ref.requested_gpus, worker.gpu_limit_gpus):
            return False, project_reason(ProjectReasonCode.VALIDATION_FAILED)
    elif task.placement.mode is kernel.PlacementMode.GROUP:
        return False, project_reason(ProjectReasonCode.VALIDATION_FAILED)

    binding = task.scheduling.gather
    if require_existing_target:
        if allow_existing_target is None or not _matches_binding(task, machine_name, allow_existing_target):
            return False, project_reason(ProjectReasonCode.CAS_CONFLICT)
    elif binding is not None:
        if allow_existing_target is None or not _matches_binding(task, machine_name, allow_existing_target):
            return False, project_reason(ProjectReasonCode.CAS_CONFLICT)
    return True, None


def _build_idle_slot(
    current: GatherSlotSnapshot, *, updated_at: str, actor: kernel.VerifiedActor
) -> GatherSlotSnapshot:
    next_gen = current.generation if current.generation >= 1 else 1
    return GatherSlotSnapshot(
        machine_name=current.machine_name,
        phase="IDLE",
        generation=next_gen,
        updated_at=updated_at,
        actor=_actor_payload(actor),
    )


def _build_lock_specs(
    locks: ProjectLockManager,
    *,
    machine_name: kernel.MachineName,
    groups: set[kernel.GroupName],
    tasks: set[kernel.TaskId],
    include_machine_lock: bool,
) -> tuple[LockSpec, ...]:
    specs: list[LockSpec] = [
        LockSpec(locks.schema_key(), mode="shared", create=False),
        *(LockSpec(locks.group_key(g), mode="exclusive") for g in sorted(groups)),
        *(LockSpec(locks.task_key(t), mode="exclusive") for t in sorted(tasks)),
        LockSpec(locks.gather_key(machine_name), mode="exclusive"),
    ]
    if include_machine_lock:
        specs.append(LockSpec(locks.machine_key(machine_name), mode="shared", create=False))
    return tuple(specs)


class _MarkScopesFn(Protocol):
    def __call__(
        self,
        live_slot: GatherSlotSnapshot,
        mutated_tasks: Sequence[TaskAggregate | None] = (),
        *,
        mark_slot: bool = True,
    ) -> None: ...


def _build_scope_touches(
    *,
    machine_name: kernel.MachineName,
    next_gather_rev: int,
    op_kind: str,
    task_entries: Sequence[tuple[kernel.TaskId, kernel.ScopeKey | None, int]],
    include_slot: bool = True,
) -> tuple[ScopeTouch, ...]:
    """Build coalesced pre-write touches for ``ready:gather.<machine>`` and all owner/obs scopes."""
    by_scope: dict[kernel.ScopeKey, list[tuple[kernel.TaskId, int]]] = {}
    for task_id, owner_scope, min_rev in task_entries:
        if owner_scope is not None:
            by_scope.setdefault(owner_scope, []).append((task_id, min_rev))
        by_scope.setdefault(observation_shard_scope_key(task_id), []).append((task_id, min_rev))

    touches: list[ScopeTouch] = []
    if include_slot:
        touches.append(
            ScopeTouch(
                scope_key=kernel.ScopeKey(f"ready:gather.{machine_name.value}"),
                entity_kind="gather",
                subject_kind=None,
                subject_id=machine_name.value,
                min_source_rev=next_gather_rev,
                op_kind=op_kind,
                domain_meta_updates={"gather_rev": next_gather_rev},
            )
        )
    for scope_key in sorted(by_scope):
        entries = by_scope[scope_key]
        unique_tasks = {tid for tid, _ in entries}
        if len(unique_tasks) == 1:
            tid = next(iter(unique_tasks))
            min_rev = max(rev for _, rev in entries)
            touches.append(
                ScopeTouch(
                    scope_key=scope_key,
                    entity_kind="task",
                    subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
                    subject_id=tid.value,
                    min_source_rev=min_rev,
                    op_kind=op_kind,
                )
            )
        else:
            touches.append(
                ScopeTouch(
                    scope_key=scope_key,
                    entity_kind="gather",
                    subject_kind=None,
                    subject_id=machine_name.value,
                    min_source_rev=next_gather_rev,
                    op_kind=op_kind,
                )
            )
    return tuple(touches)


def _gather_event(
    slot: GatherSlotSnapshot,
    tx_id: kernel.TxId,
    affected_task_ids: Sequence[kernel.TaskId],
) -> GatherSlotUpdatedEvent:
    assert slot.rev is not None
    unique_sorted = tuple(sorted(set(affected_task_ids)))
    return GatherSlotUpdatedEvent(
        machine_name=slot.machine_name,
        gather_rev=slot.rev,
        tx_id=tx_id,
        phase=slot.phase,
        affected_task_ids=unique_sorted,
    )


def _task_event(task: TaskAggregate, tx_id: kernel.TxId) -> TaskUpsertedEvent:
    assert task.rev is not None
    owner = ready_owner_scope_key(task.placement, group_name=task.group_name)
    return TaskUpsertedEvent(
        task_id=task.task_id,
        task_rev=task.rev,
        tx_id=tx_id,
        previous_ready_owner=owner,
        current_ready_owner=owner,
        entered_terminal=False,
        snapshot=task,
    )


class GatherStore:
    """Format-7 Gather slot store enforcing lock order ``10 -> 40 -> 50 -> 60 -> 67 -> 81``."""

    def __init__(
        self,
        layout: ProjectLayout | Path,
        *,
        project_id: kernel.ProjectId | str,
        storage: storage_mod.DurableStore,
        locks: ProjectLockManager | None = None,
        task_store: TaskCellStore | None = None,
        group_store: GroupCellStore | None = None,
        registration_store: RegistrationStore | None = None,
        scope_fences: ScopeFenceStore | None = None,
        project_tx: ProjectTx | None = None,
        staging: storage_mod.StagingArea | None = None,
    ) -> None:
        self._layout = layout if type(layout) is ProjectLayout else ProjectLayout(layout)
        self._project_id = project_id if type(project_id) is kernel.ProjectId else kernel.ProjectId(project_id)
        self._storage = storage
        self._locks = locks if locks is not None else ProjectLockManager(self._layout)
        self._staging = (
            staging if staging is not None else storage_mod.StagingArea(self._layout.tmp_dir, "project", "gather")
        )
        self._tasks = (
            task_store
            if task_store is not None
            else TaskCellStore(self._layout, storage=self._storage, locks=self._locks, staging=self._staging)
        )
        self._groups = (
            group_store
            if group_store is not None
            else GroupCellStore(self._layout, storage=self._storage, locks=self._locks, staging=self._staging)
        )
        self._registrations = (
            registration_store
            if registration_store is not None
            else RegistrationStore(self._layout, storage=self._storage, locks=self._locks, staging=self._staging)
        )
        self._scope_fences = (
            scope_fences
            if scope_fences is not None
            else ScopeFenceStore(self._layout, project_id=self._project_id, storage=self._storage, locks=self._locks)
        )
        self._tx = (
            project_tx
            if project_tx is not None
            else ProjectTx(
                self._layout,
                project_id=self._project_id,
                storage=self._storage,
                locks=self._locks,
                scope_fences=self._scope_fences,
            )
        )

    def cell(self, machine_name: kernel.MachineName | str) -> storage_mod.VersionedCasCell:
        """Return the ``VersionedCasCell`` backing ``scheduling/gathers/<machine>/``."""
        machine = _coerce_machine_name(machine_name)
        return storage_mod.VersionedCasCell(
            self._layout.gather_dir(machine),
            self._staging,
            max_bytes=GATHER_SLOT_MAX_BYTES,
            lock_key=self._locks.gather_key(machine),
        )

    def _is_shared_lock_held(self, canonical_path: str) -> bool:
        return any(
            held_key.domain == "shared" and held_key.canonical_path == canonical_path
            for held_key, _ in self._locks.held_locks()
        )

    def _read_slot_unlocked(self, machine: kernel.MachineName, *, ensure_durable: bool) -> GatherSlotSnapshot:
        result = self.cell(machine).read_latest(ensure_durable=ensure_durable)
        if isinstance(result, storage_mod.CellReadEmpty):
            return GatherSlotSnapshot.synthetic_idle(machine)
        if isinstance(result, storage_mod.CellReadIndeterminate):
            _fail("gather_slot_indeterminate", result.reason, ProjectReasonCode.DURABILITY_UNKNOWN)
        snapshot = GatherSlotSnapshot.from_cell_snapshot(result.snapshot)
        if snapshot.machine_name != machine:
            _fail("corrupt_gather_slot", f"Gather slot {machine.value!r} holds {snapshot.machine_name.value!r}.")
        return snapshot

    def read_gather_slot(
        self,
        machine_name: kernel.MachineName | str,
        *,
        ensure_durable: bool = False,
    ) -> GatherSlotSnapshot:
        """Read a machine's Gather slot safely under ``storage.read_only_guard()``."""
        machine = _coerce_machine_name(machine_name)
        kernel.require_strict_bool(ensure_durable, "ensure_durable")
        schema_key = self._locks.schema_key()
        if self._is_shared_lock_held(schema_key.canonical_path):
            return self._read_slot_unlocked(machine, ensure_durable=ensure_durable)
        with self._locks.shared(schema_key, create=False) as acq:
            if acq.is_missing:
                return GatherSlotSnapshot.synthetic_idle(machine)
            if not acq.acquired:
                _fail("schema_lock_unavailable", acq.reason, ProjectReasonCode.LOCK_CONTENDED)
            return self._read_slot_unlocked(machine, ensure_durable=ensure_durable)

    def evaluate_competitor_admission(
        self,
        machine_name: kernel.MachineName | str,
        *,
        machine_view: kernel.MachineView,
        competitor_gpus: int,
        same_group: bool,
        group_gpu_usage: int = 0,
        group_gpu_limit: int | None = None,
        competitor_task_id: kernel.TaskId | None = None,
        target_structurally_infeasible: bool = False,
        authority_known: bool = True,
    ) -> tuple[GatherSlotSnapshot, kernel.GatherPolicyDecision | None, kernel.GatherCompetitorDecision]:
        """Delegate competitor admission checking strictly to ``kernel`` Gather policies."""
        slot = self.read_gather_slot(machine_name, ensure_durable=False)
        if slot.phase == "IDLE":
            return slot, None, kernel.GatherCompetitorDecision(allowed=True)
        if slot.phase == "ARMING":
            assert slot.arming_new_target is not None
            decision = _evaluate_policy_for_target(
                machine_view,
                requested_gpus=slot.requested_gpus or 1,
                target_task_id=slot.arming_new_target.task_id,
                target_group_name=slot.arming_new_target.group_name,
                group_gpu_usage=group_gpu_usage,
                group_gpu_limit=group_gpu_limit,
                target_structurally_infeasible=False,
                authority_known=False,
            )
        else:
            assert slot.active_target is not None
            decision = _evaluate_policy_for_target(
                machine_view,
                requested_gpus=slot.requested_gpus or 1,
                target_task_id=slot.active_target.task_id,
                target_group_name=slot.active_target.group_name,
                group_gpu_usage=group_gpu_usage,
                group_gpu_limit=group_gpu_limit,
                target_structurally_infeasible=target_structurally_infeasible,
                authority_known=authority_known,
            )
        comp = kernel.evaluate_gather_competitor_admission(
            decision,
            competitor_gpus=competitor_gpus,
            same_group=same_group,
            machine_view=machine_view,
            competitor_task_id=competitor_task_id,
        )
        return slot, decision, comp

    def _read_registration_under_lock(
        self,
        machine_name: kernel.MachineName,
        *,
        machine_lock_held: bool,
    ) -> RegistrationRecord | None:
        lock_path = self._layout.machine_lock_file(machine_name)
        if machine_lock_held:
            return self._registrations.read_machine_registration(machine_name, ensure_durable=True)
        if lock_path.exists():
            raise _PlanChanged()
        return None

    def _read_task_under_lock(self, task_id: kernel.TaskId) -> tuple[TaskAggregate | None, bool]:
        if self._tasks.has_tombstone(task_id):
            return None, True
        return self._tasks.read_task(task_id, ensure_durable=True), False

    def _read_group_under_lock(self, group_name: kernel.GroupName | None) -> GroupAggregate | None:
        if group_name is None:
            return None
        return self._groups.read_group(group_name, ensure_durable=True)

    def _cas_slot(
        self,
        current: GatherSlotSnapshot,
        next_slot: GatherSlotSnapshot,
        *,
        tx_id: kernel.TxId,
    ) -> GatherSlotSnapshot:
        cell = self.cell(current.machine_name)
        expected_rev = 0 if current.rev is None else current.rev.value
        expected_inc = None if current.cell_incarnation is None else current.cell_incarnation.value
        target_rev = expected_rev + 1
        nonce = secrets.token_hex(16)
        outcome = cell.cas_publish(
            expected_rev,
            next_slot.to_payload(),
            tx_id=tx_id.value,
            commit_nonce=nonce,
            causal_chain_verifier=lambda hr, _tx, n: cell.verify_hash_chain_membership(hr, target_rev, n),
            expected_incarnation=expected_inc,
        )
        if isinstance(outcome, storage_mod.Lost):
            raise _GatherCasLost(outcome.winner_rev, outcome.winner_tx_id)
        if isinstance(outcome, storage_mod.Unknown):
            raise _GatherCasUnknown(outcome.reason, project_reason(ProjectReasonCode.TX_INDETERMINATE))
        readback = cell.read_version(outcome.proof.rev, ensure_durable=False)
        if isinstance(readback, storage_mod.CellReadPresent):
            return GatherSlotSnapshot.from_cell_snapshot(readback.snapshot)
        return replace(
            next_slot,
            rev=kernel.Revision(outcome.proof.rev),
            cell_incarnation=kernel.Incarnation(outcome.proof.cell_incarnation),
        )

    def _cas_task_gather_overlay(
        self,
        current: TaskAggregate,
        new_binding: kernel.GatherBinding | None,
        *,
        tx_id: kernel.TxId,
        actor: kernel.VerifiedActor,
        updated_at: str,
        op_id: kernel.OperationId | None,
    ) -> TaskAggregate:
        assert current.rev is not None and current.cell_incarnation is not None
        nonce = secrets.token_hex(16)
        target_rev = current.rev.value + 1
        summary: dict[str, Any] = {
            "action": "set_gather" if new_binding is not None else "clear_gather",
            "op_id": None if op_id is None else op_id.value,
            "gather_id": None if new_binding is None else new_binding.gather_id.value,
            "target_machine": None if new_binding is None else new_binding.target_machine.value,
            "generation": None if new_binding is None else new_binding.generation.value,
        }
        digest = kernel.Digest(
            storage_mod.canonical_json_digest({"task_id": current.task_id.value, "tx_id": tx_id.value, **summary})
        )
        decision = TxDecisionRecord(
            tx_id=tx_id,
            subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
            op_kind="gather_overlay",
            outcome="committed",
            commit_nonce=nonce,
            input_digest=digest,
            rev=target_rev,
            summary=summary,
        )
        new_scheduling = replace(
            current.scheduling,
            ready_generation=current.scheduling.ready_generation + 1,
            gather=new_binding,
        )
        bounded, pre_commit = self._tasks.prepare_overflows(
            current,
            tx_id=tx_id,
            add_decisions=(decision,),
            scheduling=new_scheduling,
            updated_at=updated_at,
            actor=TaskActor.from_verified(actor),
        )
        pre_commit()
        cell = self._tasks.cell(current.task_id)
        outcome = cell.cas_publish(
            current.rev.value,
            bounded.to_payload(),
            tx_id=tx_id.value,
            commit_nonce=nonce,
            causal_chain_verifier=self._tasks.build_causal_chain_verifier(current.task_id),
            expected_incarnation=current.cell_incarnation.value,
        )
        if isinstance(outcome, storage_mod.Lost):
            raise _GatherCasLost(outcome.winner_rev, outcome.winner_tx_id)
        if isinstance(outcome, storage_mod.Unknown):
            raise _GatherCasUnknown(outcome.reason, project_reason(ProjectReasonCode.TX_INDETERMINATE))
        readback = cell.read_version(outcome.proof.rev, ensure_durable=False)
        if isinstance(readback, storage_mod.CellReadPresent):
            return TaskAggregate.from_cell_snapshot(readback.snapshot)
        return replace(
            bounded,
            rev=kernel.Revision(outcome.proof.rev),
            cell_incarnation=kernel.Incarnation(outcome.proof.cell_incarnation),
        )

    def _collect_plan(
        self,
        machine_name: kernel.MachineName,
        *,
        extra_tasks: Sequence[kernel.TaskId] = (),
        include_machine_check: bool = True,
    ) -> tuple[
        GatherSlotSnapshot,
        set[kernel.GroupName],
        set[kernel.TaskId],
        dict[kernel.TaskId, tuple[kernel.ScopeKey | None, int]],
        bool,
    ]:
        slot = self.read_gather_slot(machine_name, ensure_durable=False)
        tasks: set[kernel.TaskId] = set(extra_tasks)
        groups: set[kernel.GroupName] = set()
        scope_map: dict[kernel.TaskId, tuple[kernel.ScopeKey | None, int]] = {}

        for ref in (slot.active_target, slot.arming_old_target, slot.arming_new_target):
            if ref is None:
                continue
            tasks.add(ref.task_id)
            if ref.group_name is not None:
                groups.add(ref.group_name)
            owner = _owner_scope_from_ref(ref)
            if owner is not None:
                scope_map[ref.task_id] = (owner, 0)

        for tid in tuple(tasks):
            if self._tasks.has_tombstone(tid):
                continue
            agg = self._tasks.read_task(tid, ensure_durable=False)
            if agg is None:
                continue
            if agg.group_name is not None:
                groups.add(agg.group_name)
            owner = _owner_scope_from_task(agg)
            min_rev = 1 if agg.rev is None else agg.rev.value + 1
            scope_map[tid] = (owner, min_rev)

        include_machine_lock = include_machine_check and self._layout.machine_lock_file(machine_name).exists()
        return slot, groups, tasks, scope_map, include_machine_lock

    def _assert_locks_cover_task(
        self,
        task: TaskAggregate | None,
        groups: set[kernel.GroupName],
        tasks: set[kernel.TaskId],
    ) -> None:
        if task is None:
            return
        if task.task_id not in tasks:
            raise _PlanChanged()
        if task.group_name is not None and task.group_name not in groups:
            raise _PlanChanged()

    def _assert_locks_cover_slot(
        self,
        slot: GatherSlotSnapshot,
        groups: set[kernel.GroupName],
        tasks: set[kernel.TaskId],
        planned_scopes: set[kernel.ScopeKey],
    ) -> None:
        for ref in (slot.active_target, slot.arming_old_target, slot.arming_new_target):
            if ref is None:
                continue
            if ref.task_id not in tasks:
                raise _PlanChanged()
            if ref.group_name is not None and ref.group_name not in groups:
                raise _PlanChanged()
            owner = _owner_scope_from_ref(ref)
            if owner is not None and owner not in planned_scopes:
                raise _PlanChanged()
            if observation_shard_scope_key(ref.task_id) not in planned_scopes:
                raise _PlanChanged()

    def _assert_business_locks_cover_slot(
        self,
        slot: GatherSlotSnapshot,
        groups: set[kernel.GroupName],
        tasks: set[kernel.TaskId],
    ) -> None:
        for ref in (slot.active_target, slot.arming_old_target, slot.arming_new_target):
            if ref is None:
                continue
            if ref.task_id not in tasks:
                raise _PlanChanged()
            if ref.group_name is not None and ref.group_name not in groups:
                raise _PlanChanged()

    def _ensure_acquisitions(self, acquisitions: tuple[Any, ...]) -> None:
        failed = next((item for item in acquisitions if not item.acquired), None)
        if failed is None:
            return
        contended = failed.reason == "contended"
        code = "lock_contended" if contended else "lock_unavailable"
        reason = ProjectReasonCode.LOCK_CONTENDED if contended else ProjectReasonCode.TX_INDETERMINATE
        raise kernel.FailClosedError(
            code, f"Lock {failed.reason}: {failed.key.canonical_path}", reason=project_reason(reason)
        )

    def _enter_scopes_and_mark(
        self,
        stack: ExitStack,
        *,
        machine_name: kernel.MachineName,
        slot: GatherSlotSnapshot,
        loaded_tasks: Sequence[TaskAggregate | None],
        mutated_tasks: Sequence[TaskAggregate | None],
        mark_slot: bool,
        op_kind: str,
        tx_id: kernel.TxId,
        actor: kernel.VerifiedActor,
        updated_at: str,
    ) -> None:
        """Acquire ``PROJECT_CONFIG(69, SH)`` (if Class A) + ``sorted 81(EX)`` and mark only mutated scopes dirty."""
        next_gather_rev = 1 if slot.rev is None else slot.rev.value + 1
        lock_task_entries: list[tuple[kernel.TaskId, kernel.ScopeKey | None, int]] = []
        for ref in (slot.active_target, slot.arming_old_target, slot.arming_new_target):
            if ref is not None:
                lock_task_entries.append((ref.task_id, _owner_scope_from_ref(ref), 0))
        for task in loaded_tasks:
            if task is not None:
                min_rev = 1 if task.rev is None else task.rev.value + 1
                lock_task_entries.append((task.task_id, _owner_scope_from_task(task), min_rev))
        lock_touches = _build_scope_touches(
            machine_name=machine_name,
            next_gather_rev=next_gather_rev,
            op_kind=op_kind,
            task_entries=lock_task_entries,
            include_slot=True,
        )
        mark_task_entries: list[tuple[kernel.TaskId, kernel.ScopeKey | None, int]] = []
        for task in mutated_tasks:
            if task is not None:
                min_rev = 1 if task.rev is None else task.rev.value + 1
                mark_task_entries.append((task.task_id, _owner_scope_from_task(task), min_rev))
        mark_touches = _build_scope_touches(
            machine_name=machine_name,
            next_gather_rev=next_gather_rev,
            op_kind=op_kind,
            task_entries=mark_task_entries,
            include_slot=mark_slot,
        )
        post_specs: list[LockSpec] = []
        if self._tx.require_class_a_for_multiwriter:
            post_specs.append(LockSpec(self._locks.project_config_key(), mode="shared", create=False))
        post_specs.extend(LockSpec(self._locks.scope_key(touch.scope_key), mode="exclusive") for touch in lock_touches)
        acquisitions = stack.enter_context(self._locks.acquire_specs(post_specs))
        self._ensure_acquisitions(acquisitions)
        if self._tx.require_class_a_for_multiwriter:
            self._tx.config_store.require_multiwriter_qualified()
        for touch in mark_touches:
            self._scope_fences.mark_pending_pre_write(
                touch,
                tx_id=tx_id,
                updated_at=updated_at,
                actor=actor,
                bump_on_existing=True,
            )

    def _run_gather_step(
        self,
        *,
        machine_name: kernel.MachineName,
        groups: set[kernel.GroupName],
        tasks: set[kernel.TaskId],
        scope_map: Mapping[kernel.TaskId, tuple[kernel.ScopeKey | None, int]],
        include_machine_lock: bool,
        next_gather_rev: int,
        op_kind: str,
        tx_id: kernel.TxId,
        actor: kernel.VerifiedActor,
        updated_at: str,
        mutation_fence: storage_mod.MutationFence | None,
        action: Callable[
            [set[kernel.ScopeKey], _MarkScopesFn],
            tuple[Any, Sequence[DomainEvent]],
        ],
        extra_task_entries: Sequence[tuple[kernel.TaskId, kernel.ScopeKey | None, int]] = (),
    ) -> TxCommitResult[Any]:
        lock_specs = _build_lock_specs(
            self._locks,
            machine_name=machine_name,
            groups=groups,
            tasks=tasks,
            include_machine_lock=include_machine_lock,
        )
        touches = _build_scope_touches(
            machine_name=machine_name,
            next_gather_rev=next_gather_rev,
            op_kind=op_kind,
            task_entries=[
                *((tid, scope_map[tid][0], scope_map[tid][1]) for tid in sorted(scope_map)),
                *extra_task_entries,
            ],
        )
        planned_scopes = {touch.scope_key for touch in touches}
        seen_paths = {spec.key.canonical_path for spec in lock_specs}
        scope_locks: list[LockSpec] = []
        for touch in touches:
            sk_lock = LockSpec(self._locks.scope_key(touch.scope_key), mode="exclusive")
            if sk_lock.key.canonical_path not in seen_paths:
                seen_paths.add(sk_lock.key.canonical_path)
                scope_locks.append(sk_lock)
        marked = False

        def _mark_scopes(
            live_slot: GatherSlotSnapshot,
            mutated_tasks: Sequence[TaskAggregate | None] = (),
            *,
            mark_slot: bool = True,
        ) -> None:
            nonlocal marked
            if marked:
                return
            live_gather_rev = 1 if live_slot.rev is None else live_slot.rev.value + 1
            live_task_entries: list[tuple[kernel.TaskId, kernel.ScopeKey | None, int]] = []
            for task in mutated_tasks:
                if task is not None:
                    live_task_entries.append(
                        (task.task_id, _owner_scope_from_task(task), 1 if task.rev is None else task.rev.value + 1)
                    )
            fresh_touches = _build_scope_touches(
                machine_name=machine_name,
                next_gather_rev=live_gather_rev,
                op_kind=op_kind,
                task_entries=live_task_entries,
                include_slot=mark_slot,
            )
            if not {touch.scope_key for touch in fresh_touches}.issubset(planned_scopes):
                raise _PlanChanged()
            for touch in fresh_touches:
                self._scope_fences.mark_pending_pre_write(
                    touch,
                    tx_id=tx_id,
                    updated_at=updated_at,
                    actor=actor,
                    bump_on_existing=True,
                )
            marked = True

        return self._tx.run_locked_tx(
            locks=(*lock_specs, *scope_locks),
            scope_touches=(),
            tx_id=tx_id,
            actor=actor,
            updated_at=updated_at,
            mutation_fence=mutation_fence,
            action=lambda: action(planned_scopes, _mark_scopes),
        )

    @staticmethod
    def _rollback_mutated_tasks(
        slot: GatherSlotSnapshot,
        *,
        new_task: TaskAggregate | None,
        old_task: TaskAggregate | None,
    ) -> tuple[TaskAggregate, ...]:
        mutated: list[TaskAggregate] = []
        if (
            slot.arming_old_target is not None
            and old_task is not None
            and _matches_binding(old_task, slot.machine_name, slot.arming_old_target)
        ):
            mutated.append(old_task)
        if (
            slot.arming_new_target is not None
            and new_task is not None
            and _matches_binding(new_task, slot.machine_name, slot.arming_new_target)
            and all(t.task_id != new_task.task_id for t in mutated)
        ):
            mutated.append(new_task)
        return tuple(mutated)

    def _rollback_arming_in_lock(
        self,
        slot: GatherSlotSnapshot,
        *,
        new_task: TaskAggregate | None,
        old_task: TaskAggregate | None,
        tx_id: kernel.TxId,
        actor: kernel.VerifiedActor,
        updated_at: str,
    ) -> tuple[GatherSlotSnapshot, tuple[kernel.TaskId, ...], list[DomainEvent]]:
        events: list[DomainEvent] = []
        cleared: list[kernel.TaskId] = []
        if (
            slot.arming_old_target is not None
            and old_task is not None
            and _matches_binding(old_task, slot.machine_name, slot.arming_old_target)
        ):
            updated_old = self._cas_task_gather_overlay(
                old_task, None, tx_id=tx_id, actor=actor, updated_at=updated_at, op_id=slot.op_id
            )
            cleared.append(old_task.task_id)
            events.append(_task_event(updated_old, tx_id))
        if slot.arming_new_target is not None and new_task is not None:
            same_task = old_task is not None and new_task.task_id == old_task.task_id and bool(cleared)
            target_task = self._tasks.read_task(new_task.task_id, ensure_durable=True) if same_task else new_task
            if target_task is not None and _matches_binding(target_task, slot.machine_name, slot.arming_new_target):
                new_tx = _new_tx_id("gth-rnew") if same_task else tx_id
                updated_new = self._cas_task_gather_overlay(
                    target_task, None, tx_id=new_tx, actor=actor, updated_at=updated_at, op_id=slot.op_id
                )
                cleared.append(target_task.task_id)
                events.append(_task_event(updated_new, new_tx))
        idle_slot = self._cas_slot(slot, _build_idle_slot(slot, updated_at=updated_at, actor=actor), tx_id=tx_id)
        events.append(_gather_event(idle_slot, tx_id, cleared))
        return idle_slot, tuple(cleared), events

    def _run_arm_phase1(
        self,
        req: ArmGatherRequest,
        *,
        op_id: kernel.OperationId,
        gather_id: kernel.GatherId,
        actor: kernel.VerifiedActor,
        updated_at: str,
        mutation_fence: storage_mod.MutationFence | None,
    ) -> tuple[
        str,
        GatherSlotSnapshot | None,
        TaskAggregate | None,
        kernel.GatherPolicyDecision | None,
        kernel.ReasonRef | None,
        tuple[DomainEvent, ...],
    ]:
        for _ in range(_MAX_PLAN_RETRIES):
            plan_slot, groups, tasks, scope_map, include_machine = self._collect_plan(
                req.machine_name, extra_tasks=(req.task_id,), include_machine_check=True
            )
            next_rev = 1 if plan_slot.rev is None else plan_slot.rev.value + 1
            tx_id = _new_tx_id("gth-arm")
            try:

                def _phase1(
                    planned_scopes: set[kernel.ScopeKey],
                    mark_scopes: _MarkScopesFn,
                ) -> tuple[Any, Sequence[DomainEvent]]:
                    slot = self._read_slot_unlocked(req.machine_name, ensure_durable=True)
                    self._assert_locks_cover_slot(slot, groups, tasks, planned_scopes)
                    reg = self._read_registration_under_lock(req.machine_name, machine_lock_held=include_machine)
                    new_task, new_tomb = self._read_task_under_lock(req.task_id)
                    self._assert_locks_cover_task(new_task, groups, tasks)
                    if req.expected_rev is not None:
                        want_rev = (
                            req.expected_rev.value.value
                            if type(req.expected_rev) is kernel.ExpectedRevision
                            else kernel.require_strict_int(req.expected_rev, "expected_rev", min_value=0)
                        )
                        actual_rev = None if new_task is None or new_task.rev is None else new_task.rev.value
                        if actual_rev != want_rev:
                            return (
                                "conflict",
                                slot,
                                new_task,
                                None,
                                project_reason(ProjectReasonCode.CAS_CONFLICT),
                            ), ()
                    if new_task is not None:
                        new_owner = _owner_scope_from_task(new_task)
                        if (new_owner is not None and new_owner not in planned_scopes) or (
                            observation_shard_scope_key(new_task.task_id) not in planned_scopes
                        ):
                            raise _PlanChanged()
                    if reg is None or reg.status != "eligible":
                        return (
                            "rejected",
                            slot,
                            new_task,
                            None,
                            project_reason(ProjectReasonCode.VALIDATION_FAILED),
                        ), ()
                    if slot.phase == "ARMING":
                        return ("conflict", slot, new_task, None, project_reason(ProjectReasonCode.CAS_CONFLICT)), ()
                    if slot.phase == "ACTIVE":
                        assert slot.active_target is not None
                        if slot.active_target.task_id == req.task_id and not req.replace_existing:
                            return ("noop", slot, new_task, None, None), ()
                        if not req.replace_existing:
                            return (
                                "conflict",
                                slot,
                                new_task,
                                None,
                                project_reason(ProjectReasonCode.CAS_CONFLICT),
                            ), ()
                        old_target: GatherTargetRef | None = slot.active_target
                    else:
                        old_target = None

                    group = None if new_task is None else self._read_group_under_lock(new_task.group_name)
                    eligible, reason = _check_task_eligibility(
                        new_task, has_tombstone=new_tomb, machine_name=req.machine_name, group=group
                    )
                    if not eligible:
                        return ("rejected", slot, new_task, None, reason), ()
                    assert new_task is not None

                    decision = _evaluate_optional_policy(
                        req.machine_name,
                        req.machine_view,
                        requested_gpus=new_task.spec_ref.requested_gpus,
                        target_task_id=new_task.task_id,
                        target_group_name=new_task.group_name,
                        group_gpu_usage=req.group_gpu_usage,
                        group_gpu_limit=req.group_gpu_limit,
                        target_structurally_infeasible=req.target_structurally_infeasible,
                        authority_known=req.authority_known,
                    )
                    if decision is not None and decision.state in _NON_BLOCKING_POLICY_STATES:
                        return ("rejected", slot, new_task, decision, decision.reason), ()

                    next_gen = slot.generation + 1
                    new_target = GatherTargetRef(
                        task_id=new_task.task_id,
                        group_name=new_task.group_name,
                        gather_id=gather_id,
                        generation=kernel.Generation(next_gen),
                        owner_scope_key=_owner_scope_from_task(new_task),
                    )
                    arming = GatherSlotSnapshot(
                        machine_name=req.machine_name,
                        phase="ARMING",
                        generation=next_gen,
                        op_id=op_id,
                        gather_id=gather_id,
                        arming_old_target=old_target,
                        arming_new_target=new_target,
                        registration_generation=reg.registration_generation,
                        requested_gpus=new_task.spec_ref.requested_gpus,
                        created_at=updated_at,
                        created_by_machine=actor.machine_name,
                        updated_at=updated_at,
                        actor=_actor_payload(actor),
                    )
                    mark_scopes(slot, (), mark_slot=True)
                    committed = self._cas_slot(slot, arming, tx_id=tx_id)
                    affected = [new_target.task_id] + ([] if old_target is None else [old_target.task_id])
                    return ("armed", committed, new_task, decision, None), (_gather_event(committed, tx_id, affected),)

                res = self._run_gather_step(
                    machine_name=req.machine_name,
                    groups=groups,
                    tasks=tasks,
                    scope_map=scope_map,
                    include_machine_lock=include_machine,
                    next_gather_rev=next_rev,
                    op_kind="gather_arm",
                    tx_id=tx_id,
                    actor=actor,
                    updated_at=updated_at,
                    mutation_fence=mutation_fence,
                    action=_phase1,
                )
            except _PlanChanged:
                continue
            except _GatherCasLost:
                return "conflict", None, None, None, project_reason(ProjectReasonCode.CAS_CONFLICT), ()
            except _GatherCasUnknown as exc:
                return "unknown", None, None, None, exc.reason_ref, ()
            status, slot_out, task_out, decision_out, reason_out = res.value
            return status, slot_out, task_out, decision_out, reason_out, res.events
        return "conflict", None, None, None, project_reason(ProjectReasonCode.CAS_CONFLICT), ()

    def _run_arm_clear_old(
        self,
        machine_name: kernel.MachineName,
        op_id: kernel.OperationId,
        armed_gen: int,
        old_target: GatherTargetRef,
        *,
        actor: kernel.VerifiedActor,
        updated_at: str,
        mutation_fence: storage_mod.MutationFence | None,
    ) -> tuple[str, GatherSlotSnapshot | None, kernel.ReasonRef | None, tuple[DomainEvent, ...]]:
        for _ in range(_MAX_PLAN_RETRIES):
            plan_slot, groups, tasks, scope_map, include_machine = self._collect_plan(
                machine_name, extra_tasks=(old_target.task_id,), include_machine_check=False
            )
            next_rev = 1 if plan_slot.rev is None else plan_slot.rev.value + 1
            tx_id = _new_tx_id("gth-clr")
            try:

                def _phase2a(
                    planned_scopes: set[kernel.ScopeKey],
                    mark_scopes: _MarkScopesFn,
                ) -> tuple[Any, Sequence[DomainEvent]]:
                    slot = self._read_slot_unlocked(machine_name, ensure_durable=True)
                    self._assert_locks_cover_slot(slot, groups, tasks, planned_scopes)
                    if slot.phase != "ARMING" or slot.op_id != op_id or slot.generation != armed_gen:
                        return ("conflict", slot, project_reason(ProjectReasonCode.CAS_CONFLICT)), ()
                    old_task, old_tomb = self._read_task_under_lock(old_target.task_id)
                    self._assert_locks_cover_task(old_task, groups, tasks)
                    if not old_tomb and old_task is not None and _matches_binding(old_task, machine_name, old_target):
                        mark_scopes(slot, (old_task,), mark_slot=False)
                        updated = self._cas_task_gather_overlay(
                            old_task, None, tx_id=tx_id, actor=actor, updated_at=updated_at, op_id=op_id
                        )
                        return ("ok", slot, None), (_task_event(updated, tx_id),)
                    return ("ok", slot, None), ()

                res = self._run_gather_step(
                    machine_name=machine_name,
                    groups=groups,
                    tasks=tasks,
                    scope_map=scope_map,
                    include_machine_lock=include_machine,
                    next_gather_rev=next_rev,
                    op_kind="gather_arm_clear_old",
                    tx_id=tx_id,
                    actor=actor,
                    updated_at=updated_at,
                    mutation_fence=mutation_fence,
                    action=_phase2a,
                )
            except _PlanChanged:
                continue
            except _GatherCasLost:
                return "conflict", None, project_reason(ProjectReasonCode.CAS_CONFLICT), ()
            except _GatherCasUnknown as exc:
                return "unknown", None, exc.reason_ref, ()
            status, slot_out, reason_out = res.value
            return status, slot_out, reason_out, res.events
        return "conflict", None, project_reason(ProjectReasonCode.CAS_CONFLICT), ()

    def _run_arm_set_new(
        self,
        machine_name: kernel.MachineName,
        op_id: kernel.OperationId,
        armed_gen: int,
        new_target: GatherTargetRef,
        *,
        expected_rev: kernel.Revision | None = None,
        actor: kernel.VerifiedActor,
        updated_at: str,
        mutation_fence: storage_mod.MutationFence | None,
    ) -> tuple[str, GatherSlotSnapshot | None, TaskAggregate | None, kernel.ReasonRef | None, tuple[DomainEvent, ...]]:
        for _ in range(_MAX_PLAN_RETRIES):
            plan_slot, groups, tasks, scope_map, include_machine = self._collect_plan(
                machine_name, extra_tasks=(new_target.task_id,), include_machine_check=True
            )
            next_rev = 1 if plan_slot.rev is None else plan_slot.rev.value + 1
            tx_id = _new_tx_id("gth-set")
            try:

                def _phase2b(
                    planned_scopes: set[kernel.ScopeKey],
                    mark_scopes: _MarkScopesFn,
                ) -> tuple[Any, Sequence[DomainEvent]]:
                    slot = self._read_slot_unlocked(machine_name, ensure_durable=True)
                    self._assert_locks_cover_slot(slot, groups, tasks, planned_scopes)
                    if slot.phase != "ARMING" or slot.op_id != op_id or slot.generation != armed_gen:
                        return ("conflict", slot, None, project_reason(ProjectReasonCode.CAS_CONFLICT)), ()
                    reg = self._read_registration_under_lock(machine_name, machine_lock_held=include_machine)
                    new_task, new_tomb = self._read_task_under_lock(new_target.task_id)
                    self._assert_locks_cover_task(new_task, groups, tasks)
                    old_task = (
                        None
                        if slot.arming_old_target is None
                        else self._read_task_under_lock(slot.arming_old_target.task_id)[0]
                    )
                    if expected_rev is not None and (new_task is None or new_task.rev != expected_rev):
                        if not (new_task is not None and _matches_binding(new_task, machine_name, new_target)):
                            mark_scopes(
                                slot,
                                self._rollback_mutated_tasks(slot, new_task=new_task, old_task=old_task),
                                mark_slot=True,
                            )
                            idle_slot, _cleared, events = self._rollback_arming_in_lock(
                                slot,
                                new_task=new_task,
                                old_task=old_task,
                                tx_id=tx_id,
                                actor=actor,
                                updated_at=updated_at,
                            )
                            return (
                                "conflict",
                                idle_slot,
                                new_task,
                                project_reason(ProjectReasonCode.CAS_CONFLICT),
                            ), events
                    group = None if new_task is None else self._read_group_under_lock(new_task.group_name)
                    reg_ok = (
                        reg is not None
                        and reg.status == "eligible"
                        and (
                            slot.registration_generation is None
                            or reg.registration_generation == slot.registration_generation
                        )
                    )
                    eligible, reason = _check_task_eligibility(
                        new_task,
                        has_tombstone=new_tomb,
                        machine_name=machine_name,
                        group=group,
                        allow_existing_target=new_target,
                    )
                    if not reg_ok or not eligible:
                        mark_scopes(
                            slot,
                            self._rollback_mutated_tasks(slot, new_task=new_task, old_task=old_task),
                            mark_slot=True,
                        )
                        idle_slot, _cleared, events = self._rollback_arming_in_lock(
                            slot,
                            new_task=new_task,
                            old_task=old_task,
                            tx_id=tx_id,
                            actor=actor,
                            updated_at=updated_at,
                        )
                        fail_reason = reason if not eligible else project_reason(ProjectReasonCode.VALIDATION_FAILED)
                        return ("rejected", idle_slot, new_task, fail_reason), events
                    assert new_task is not None
                    if _matches_binding(new_task, machine_name, new_target):
                        return ("ok", slot, new_task, None), ()
                    binding = kernel.GatherBinding(
                        gather_id=new_target.gather_id,
                        target_machine=machine_name,
                        generation=new_target.generation,
                    )
                    mark_scopes(slot, (new_task,), mark_slot=False)
                    updated = self._cas_task_gather_overlay(
                        new_task, binding, tx_id=tx_id, actor=actor, updated_at=updated_at, op_id=op_id
                    )
                    return ("ok", slot, updated, None), (_task_event(updated, tx_id),)

                res = self._run_gather_step(
                    machine_name=machine_name,
                    groups=groups,
                    tasks=tasks,
                    scope_map=scope_map,
                    include_machine_lock=include_machine,
                    next_gather_rev=next_rev,
                    op_kind="gather_arm_set_new",
                    tx_id=tx_id,
                    actor=actor,
                    updated_at=updated_at,
                    mutation_fence=mutation_fence,
                    action=_phase2b,
                )
            except _PlanChanged:
                continue
            except _GatherCasLost:
                return "conflict", None, None, project_reason(ProjectReasonCode.CAS_CONFLICT), ()
            except _GatherCasUnknown as exc:
                return "unknown", None, None, exc.reason_ref, ()
            status, slot_out, task_out, reason_out = res.value
            return status, slot_out, task_out, reason_out, res.events
        return "conflict", None, None, project_reason(ProjectReasonCode.CAS_CONFLICT), ()

    def _run_arm_activate(
        self,
        machine_name: kernel.MachineName,
        op_id: kernel.OperationId,
        armed_gen: int,
        new_target: GatherTargetRef,
        *,
        actor: kernel.VerifiedActor,
        updated_at: str,
        mutation_fence: storage_mod.MutationFence | None,
    ) -> tuple[str, GatherSlotSnapshot | None, TaskAggregate | None, kernel.ReasonRef | None, tuple[DomainEvent, ...]]:
        for _ in range(_MAX_PLAN_RETRIES):
            plan_slot, groups, tasks, scope_map, include_machine = self._collect_plan(
                machine_name, extra_tasks=(new_target.task_id,), include_machine_check=True
            )
            next_rev = 1 if plan_slot.rev is None else plan_slot.rev.value + 1
            tx_id = _new_tx_id("gth-act")
            try:

                def _phase3(
                    planned_scopes: set[kernel.ScopeKey],
                    mark_scopes: _MarkScopesFn,
                ) -> tuple[Any, Sequence[DomainEvent]]:
                    slot = self._read_slot_unlocked(machine_name, ensure_durable=True)
                    self._assert_locks_cover_slot(slot, groups, tasks, planned_scopes)
                    if slot.phase != "ARMING" or slot.op_id != op_id or slot.generation != armed_gen:
                        return ("conflict", slot, None, project_reason(ProjectReasonCode.CAS_CONFLICT)), ()
                    reg = self._read_registration_under_lock(machine_name, machine_lock_held=include_machine)
                    new_task, new_tomb = self._read_task_under_lock(new_target.task_id)
                    self._assert_locks_cover_task(new_task, groups, tasks)
                    old_task = (
                        None
                        if slot.arming_old_target is None
                        else self._read_task_under_lock(slot.arming_old_target.task_id)[0]
                    )
                    group = None if new_task is None else self._read_group_under_lock(new_task.group_name)
                    reg_ok = (
                        reg is not None
                        and reg.status == "eligible"
                        and (
                            slot.registration_generation is None
                            or reg.registration_generation == slot.registration_generation
                        )
                    )
                    eligible, reason = _check_task_eligibility(
                        new_task,
                        has_tombstone=new_tomb,
                        machine_name=machine_name,
                        group=group,
                        allow_existing_target=new_target,
                        require_existing_target=True,
                    )
                    overlay_ok = new_task is not None and _matches_binding(new_task, machine_name, new_target)
                    if not reg_ok or not eligible or not overlay_ok:
                        mark_scopes(
                            slot,
                            self._rollback_mutated_tasks(slot, new_task=new_task, old_task=old_task),
                            mark_slot=True,
                        )
                        idle_slot, _cleared, events = self._rollback_arming_in_lock(
                            slot,
                            new_task=new_task,
                            old_task=old_task,
                            tx_id=tx_id,
                            actor=actor,
                            updated_at=updated_at,
                        )
                        fail_reason = reason if not eligible else project_reason(ProjectReasonCode.VALIDATION_FAILED)
                        return ("rejected", idle_slot, new_task, fail_reason), events
                    mark_scopes(slot, (), mark_slot=True)
                    active_slot = self._cas_slot(
                        slot,
                        GatherSlotSnapshot(
                            machine_name=machine_name,
                            phase="ACTIVE",
                            generation=slot.generation,
                            op_id=slot.op_id,
                            gather_id=slot.gather_id,
                            active_target=new_target,
                            registration_generation=slot.registration_generation,
                            requested_gpus=slot.requested_gpus,
                            created_at=slot.created_at,
                            created_by_machine=slot.created_by_machine,
                            updated_at=updated_at,
                            actor=_actor_payload(actor),
                        ),
                        tx_id=tx_id,
                    )
                    return ("armed", active_slot, new_task, None), (
                        _gather_event(active_slot, tx_id, (new_target.task_id,)),
                    )

                res = self._run_gather_step(
                    machine_name=machine_name,
                    groups=groups,
                    tasks=tasks,
                    scope_map=scope_map,
                    include_machine_lock=include_machine,
                    next_gather_rev=next_rev,
                    op_kind="gather_arm_activate",
                    tx_id=tx_id,
                    actor=actor,
                    updated_at=updated_at,
                    mutation_fence=mutation_fence,
                    action=_phase3,
                )
            except _PlanChanged:
                continue
            except _GatherCasLost:
                return "conflict", None, None, project_reason(ProjectReasonCode.CAS_CONFLICT), ()
            except _GatherCasUnknown as exc:
                return "unknown", None, None, exc.reason_ref, ()
            status, slot_out, task_out, reason_out = res.value
            return status, slot_out, task_out, reason_out, res.events
        return "conflict", None, None, project_reason(ProjectReasonCode.CAS_CONFLICT), ()

    def arm_gather(
        self,
        req: ArmGatherRequest,
        *,
        actor: kernel.VerifiedActor,
        updated_at: datetime | str | None = None,
        mutation_fence: storage_mod.MutationFence | None = None,
        failpoint: Callable[[GatherFailpoint], None] | None = None,
    ) -> GatherOutcome:
        """Execute 3-phase crash-safe Gather arming (``IDLE|ACTIVE -> ARMING -> ACTIVE``)."""
        _req_type("req", req, ArmGatherRequest)
        _req_type("actor", actor, kernel.VerifiedActor)
        _req_type("mutation_fence", mutation_fence, storage_mod.MutationFence, optional=True)
        if failpoint is not None and not callable(failpoint):
            raise kernel.ValidationError("invalid_failpoint", "failpoint must be callable or None.")
        actor.require(kernel.PrincipalCapabilities.MUTATE_QUEUE_CONTROL, operation="arm_gather")
        ts = _normalize_utc(updated_at)
        op_id = req.op_id if req.op_id is not None else _new_op_id()
        gather_id = req.gather_id if req.gather_id is not None else _new_gather_id()
        all_events: list[DomainEvent] = []

        status, armed_slot, task_out, decision, reason, ev1 = self._run_arm_phase1(
            req, op_id=op_id, gather_id=gather_id, actor=actor, updated_at=ts, mutation_fence=mutation_fence
        )
        all_events.extend(ev1)
        if status != "armed" or armed_slot is None:
            return GatherOutcome(
                status=status,  # type: ignore[arg-type]
                machine_name=req.machine_name,
                task_id=req.task_id,
                slot=armed_slot,
                task=task_out,
                policy_decision=decision,
                reason=reason,
                events=tuple(all_events),
            )
        if failpoint is not None:
            failpoint("after_arming")

        assert armed_slot.arming_new_target is not None
        if armed_slot.arming_old_target is not None:
            st2a, slot2a, r2a, ev2a = self._run_arm_clear_old(
                req.machine_name,
                op_id,
                armed_slot.generation,
                armed_slot.arming_old_target,
                actor=actor,
                updated_at=ts,
                mutation_fence=mutation_fence,
            )
            all_events.extend(ev2a)
            if st2a != "ok":
                return GatherOutcome(
                    status=st2a,  # type: ignore[arg-type]
                    machine_name=req.machine_name,
                    task_id=req.task_id,
                    slot=slot2a,
                    policy_decision=decision,
                    reason=r2a,
                    events=tuple(all_events),
                )
        if failpoint is not None:
            failpoint("after_clear_old")

        st2b, slot2b, task2b, r2b, ev2b = self._run_arm_set_new(
            req.machine_name,
            op_id,
            armed_slot.generation,
            armed_slot.arming_new_target,
            expected_rev=None if task_out is None else task_out.rev,
            actor=actor,
            updated_at=ts,
            mutation_fence=mutation_fence,
        )
        all_events.extend(ev2b)
        if st2b != "ok":
            return GatherOutcome(
                status=st2b,  # type: ignore[arg-type]
                machine_name=req.machine_name,
                task_id=req.task_id,
                slot=slot2b,
                task=task2b,
                policy_decision=decision,
                reason=r2b,
                events=tuple(all_events),
            )
        if failpoint is not None:
            failpoint("after_set_new")

        st3, slot3, task3, r3, ev3 = self._run_arm_activate(
            req.machine_name,
            op_id,
            armed_slot.generation,
            armed_slot.arming_new_target,
            actor=actor,
            updated_at=ts,
            mutation_fence=mutation_fence,
        )
        all_events.extend(ev3)
        return GatherOutcome(
            status=st3,  # type: ignore[arg-type]
            machine_name=req.machine_name,
            task_id=req.task_id,
            slot=slot3,
            task=task3,
            policy_decision=decision,
            reason=r3,
            events=tuple(all_events),
        )

    def _clear_task_and_maybe_slot(
        self,
        task_id: kernel.TaskId,
        *,
        operation: str,
        success_status: Literal["ungathered", "cleared"],
        actor: kernel.VerifiedActor,
        updated_at: datetime | str | None,
        mutation_fence: storage_mod.MutationFence | None,
        expected_rev: kernel.ExpectedRevision | int | None = None,
        machine_name_hint: kernel.MachineName | None = None,
        expected_gather_id: kernel.GatherId | None = None,
        expected_gather_generation: kernel.Generation | None = None,
    ) -> GatherOutcome:
        ts = _normalize_utc(updated_at)
        for _ in range(_MAX_PLAN_RETRIES):
            tomb = self._tasks.has_tombstone(task_id)
            pre_task = None if tomb else self._tasks.read_task(task_id, ensure_durable=False)
            if tomb or pre_task is None:
                return GatherOutcome(
                    status="not_found",
                    machine_name=machine_name_hint,
                    task_id=task_id,
                    slot=None,
                    reason=project_reason(ProjectReasonCode.TASK_CLEANED if tomb else ProjectReasonCode.TASK_NOT_FOUND),
                )
            if expected_rev is not None:
                want_rev = (
                    expected_rev.value.value
                    if type(expected_rev) is kernel.ExpectedRevision
                    else kernel.require_strict_int(expected_rev, "expected_rev", min_value=0)
                )
                actual_rev = None if pre_task.rev is None else pre_task.rev.value
                if actual_rev != want_rev:
                    return GatherOutcome(
                        status="conflict",
                        machine_name=machine_name_hint,
                        task_id=task_id,
                        slot=None,
                        task=pre_task,
                        reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
                    )
            binding = pre_task.scheduling.gather
            if binding is not None:
                if (expected_gather_id is not None and binding.gather_id != expected_gather_id) or (
                    expected_gather_generation is not None and binding.generation != expected_gather_generation
                ):
                    return GatherOutcome(
                        status="conflict",
                        machine_name=binding.target_machine,
                        task_id=task_id,
                        slot=self.read_gather_slot(binding.target_machine, ensure_durable=False),
                        task=pre_task,
                        reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
                    )
                target_machine = binding.target_machine
            elif machine_name_hint is not None:
                target_machine = machine_name_hint
            else:
                return GatherOutcome(status="noop", machine_name=None, task_id=task_id, slot=None, task=pre_task)

            plan_slot, groups, tasks, scope_map, _ = self._collect_plan(
                target_machine, extra_tasks=(task_id,), include_machine_check=False
            )
            if binding is None:
                active_match = (
                    plan_slot.phase == "ACTIVE"
                    and plan_slot.active_target is not None
                    and plan_slot.active_target.task_id == task_id
                    and (expected_gather_id is None or plan_slot.active_target.gather_id == expected_gather_id)
                    and (
                        expected_gather_generation is None
                        or plan_slot.active_target.generation == expected_gather_generation
                    )
                )
                arming_match = plan_slot.phase == "ARMING" and any(
                    ref is not None
                    and ref.task_id == task_id
                    and (expected_gather_id is None or ref.gather_id == expected_gather_id)
                    and (expected_gather_generation is None or ref.generation == expected_gather_generation)
                    for ref in (plan_slot.arming_new_target, plan_slot.arming_old_target)
                )
                if not active_match and not arming_match:
                    return GatherOutcome(
                        status="noop", machine_name=target_machine, task_id=task_id, slot=plan_slot, task=pre_task
                    )

            next_rev = 1 if plan_slot.rev is None else plan_slot.rev.value + 1
            tx_id = _new_tx_id("gth-unl")
            try:

                def _action(
                    planned_scopes: set[kernel.ScopeKey],
                    mark_scopes: _MarkScopesFn,
                ) -> tuple[Any, Sequence[DomainEvent]]:
                    slot = self._read_slot_unlocked(target_machine, ensure_durable=True)
                    self._assert_locks_cover_slot(slot, groups, tasks, planned_scopes)
                    task, is_tomb = self._read_task_under_lock(task_id)
                    self._assert_locks_cover_task(task, groups, tasks)
                    if is_tomb or task is None:
                        return ("not_found", slot, None, project_reason(ProjectReasonCode.TASK_NOT_FOUND)), ()
                    if expected_rev is not None:
                        want_rev = (
                            expected_rev.value.value
                            if type(expected_rev) is kernel.ExpectedRevision
                            else kernel.require_strict_int(expected_rev, "expected_rev", min_value=0)
                        )
                        actual_rev = None if task.rev is None else task.rev.value
                        if actual_rev != want_rev:
                            return ("conflict", slot, task, project_reason(ProjectReasonCode.CAS_CONFLICT)), ()
                    cur_binding = task.scheduling.gather
                    if cur_binding != binding:
                        raise _PlanChanged()

                    def _target_matches(ref: GatherTargetRef | None) -> bool:
                        if ref is None or ref.task_id != task_id:
                            return False
                        if cur_binding is not None:
                            return ref.gather_id == cur_binding.gather_id and ref.generation == cur_binding.generation
                        if expected_gather_id is not None and ref.gather_id != expected_gather_id:
                            return False
                        if expected_gather_generation is not None and ref.generation != expected_gather_generation:
                            return False
                        return True

                    if slot.phase == "ARMING" and (
                        _target_matches(slot.arming_new_target) or _target_matches(slot.arming_old_target)
                    ):
                        old_task = (
                            None
                            if slot.arming_old_target is None
                            else (
                                task
                                if slot.arming_old_target.task_id == task_id
                                else self._read_task_under_lock(slot.arming_old_target.task_id)[0]
                            )
                        )
                        new_task = (
                            None
                            if slot.arming_new_target is None
                            else (
                                task
                                if slot.arming_new_target.task_id == task_id
                                else self._read_task_under_lock(slot.arming_new_target.task_id)[0]
                            )
                        )
                        self._assert_locks_cover_task(old_task, groups, tasks)
                        self._assert_locks_cover_task(new_task, groups, tasks)
                        mark_scopes(
                            slot,
                            self._rollback_mutated_tasks(slot, new_task=new_task, old_task=old_task),
                            mark_slot=True,
                        )
                        idle_slot, _cleared, rb_events = self._rollback_arming_in_lock(
                            slot,
                            new_task=new_task,
                            old_task=old_task,
                            tx_id=tx_id,
                            actor=actor,
                            updated_at=ts,
                        )
                        final_task = self._read_task_under_lock(task_id)[0] if task_id in _cleared else task
                        return (success_status, idle_slot, final_task, None), rb_events

                    will_clear_task = cur_binding is not None
                    will_cas_slot = slot.phase == "ACTIVE" and _target_matches(slot.active_target)
                    if not will_clear_task and not will_cas_slot:
                        return ("noop", slot, task, None), ()
                    mark_scopes(
                        slot,
                        (task,) if will_clear_task else (),
                        mark_slot=will_cas_slot,
                    )
                    events: list[DomainEvent] = []
                    updated_task = task
                    if will_clear_task:
                        updated_task = self._cas_task_gather_overlay(
                            task, None, tx_id=tx_id, actor=actor, updated_at=ts, op_id=slot.op_id
                        )
                        events.append(_task_event(updated_task, tx_id))

                    updated_slot = slot
                    if will_cas_slot:
                        updated_slot = self._cas_slot(
                            slot, _build_idle_slot(slot, updated_at=ts, actor=actor), tx_id=tx_id
                        )
                        events.append(_gather_event(updated_slot, tx_id, (task_id,)))
                    return (success_status, updated_slot, updated_task, None), events

                res = self._run_gather_step(
                    machine_name=target_machine,
                    groups=groups,
                    tasks=tasks,
                    scope_map=scope_map,
                    include_machine_lock=False,
                    next_gather_rev=next_rev,
                    op_kind=operation,
                    tx_id=tx_id,
                    actor=actor,
                    updated_at=ts,
                    mutation_fence=mutation_fence,
                    action=_action,
                    extra_task_entries=[
                        (ref.task_id, _owner_scope_from_ref(ref), 0)
                        for ref in (plan_slot.active_target, plan_slot.arming_old_target, plan_slot.arming_new_target)
                        if ref is not None
                    ],
                )
            except _PlanChanged:
                continue
            except _GatherCasLost:
                return GatherOutcome(
                    status="conflict",
                    machine_name=target_machine,
                    task_id=task_id,
                    slot=None,
                    reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
                )
            except _GatherCasUnknown as exc:
                return GatherOutcome(
                    status="unknown",
                    machine_name=target_machine,
                    task_id=task_id,
                    slot=None,
                    reason=exc.reason_ref,
                )
            st, slot_out, task_out, reason_out = res.value
            return GatherOutcome(
                status=st,
                machine_name=target_machine,
                task_id=task_id,
                slot=slot_out,
                task=task_out,
                reason=reason_out,
                events=res.events,
            )
        return GatherOutcome(
            status="conflict",
            machine_name=machine_name_hint,
            task_id=task_id,
            slot=None,
            reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
        )

    def ungather(
        self,
        task_id: kernel.TaskId,
        *,
        actor: kernel.VerifiedActor,
        expected_rev: kernel.ExpectedRevision | int | None = None,
        updated_at: datetime | str | None = None,
        mutation_fence: storage_mod.MutationFence | None = None,
    ) -> GatherOutcome:
        """Clear a task's Gather overlay and return the machine's slot to ``IDLE`` if matched."""
        _req_type("task_id", task_id, kernel.TaskId)
        _req_type("actor", actor, kernel.VerifiedActor)
        _req_type("mutation_fence", mutation_fence, storage_mod.MutationFence, optional=True)
        actor.require(kernel.PrincipalCapabilities.MUTATE_QUEUE_CONTROL, operation="ungather")
        return self._clear_task_and_maybe_slot(
            task_id,
            operation="gather_ungather",
            success_status="ungathered",
            actor=actor,
            expected_rev=expected_rev,
            updated_at=updated_at,
            mutation_fence=mutation_fence,
        )

    def clear_overlay_on_claim(
        self,
        task_id: kernel.TaskId,
        *,
        machine_name: kernel.MachineName | None = None,
        expected_gather_id: kernel.GatherId | None = None,
        expected_gather_generation: kernel.Generation | None = None,
        actor: kernel.VerifiedActor,
        updated_at: datetime | str | None = None,
        mutation_fence: storage_mod.MutationFence | None = None,
    ) -> GatherOutcome:
        """Clear a claimed task's Gather overlay and converge the matching slot to ``IDLE``."""
        _req_type("task_id", task_id, kernel.TaskId)
        _req_type("machine_name", machine_name, kernel.MachineName, optional=True)
        _req_type("expected_gather_id", expected_gather_id, kernel.GatherId, optional=True)
        _req_type("expected_gather_generation", expected_gather_generation, kernel.Generation, optional=True)
        _req_type("actor", actor, kernel.VerifiedActor)
        _req_type("mutation_fence", mutation_fence, storage_mod.MutationFence, optional=True)
        actor.require(kernel.PrincipalCapabilities.CLAIM_AND_RENEW, operation="clear_overlay_on_claim")
        return self._clear_task_and_maybe_slot(
            task_id,
            operation="gather_clear_on_claim",
            success_status="cleared",
            actor=actor,
            updated_at=updated_at,
            mutation_fence=mutation_fence,
            machine_name_hint=machine_name,
            expected_gather_id=expected_gather_id,
            expected_gather_generation=expected_gather_generation,
        )

    def release_task_gather_binding(
        self,
        task_id: kernel.TaskId,
        binding: kernel.GatherBinding,
        *,
        actor: kernel.VerifiedActor,
        updated_at: datetime | str | None = None,
        mutation_fence: storage_mod.MutationFence | None = None,
    ) -> GatherOutcome:
        """Release a previously captured ``kernel.GatherBinding`` after task mutation."""
        _req_type("task_id", task_id, kernel.TaskId)
        _req_type("binding", binding, kernel.GatherBinding)
        _req_type("actor", actor, kernel.VerifiedActor)
        _req_type("mutation_fence", mutation_fence, storage_mod.MutationFence, optional=True)
        actor.require(kernel.PrincipalCapabilities.MUTATE_QUEUE_CONTROL, operation="release_task_gather_binding")
        return self._clear_task_and_maybe_slot(
            task_id,
            operation="gather_auto_release",
            success_status="cleared",
            actor=actor,
            updated_at=updated_at,
            mutation_fence=mutation_fence,
            machine_name_hint=binding.target_machine,
            expected_gather_id=binding.gather_id,
            expected_gather_generation=binding.generation,
        )

    def _is_target_still_eligible(
        self,
        slot: GatherSlotSnapshot,
        target: GatherTargetRef,
        *,
        reg: RegistrationRecord | None,
        task: TaskAggregate | None,
        is_tombstone: bool,
        group: GroupAggregate | None,
        machine_view: kernel.MachineView | None,
        group_gpu_usage: int,
        group_gpu_limit: int | None,
        target_structurally_infeasible: bool,
        authority_known: bool,
    ) -> tuple[bool, kernel.GatherPolicyDecision | None, kernel.ReasonRef | None]:
        if reg is None or reg.status != "eligible":
            return False, None, project_reason(ProjectReasonCode.VALIDATION_FAILED)
        if slot.registration_generation is not None and reg.registration_generation != slot.registration_generation:
            return False, None, project_reason(ProjectReasonCode.VALIDATION_FAILED)
        eligible, reason = _check_task_eligibility(
            task,
            has_tombstone=is_tombstone,
            machine_name=slot.machine_name,
            group=group,
            allow_existing_target=target,
            require_existing_target=True,
        )
        if not eligible:
            return False, None, reason
        assert task is not None
        decision = _evaluate_optional_policy(
            slot.machine_name,
            machine_view,
            requested_gpus=task.spec_ref.requested_gpus,
            target_task_id=task.task_id,
            target_group_name=task.group_name,
            group_gpu_usage=group_gpu_usage,
            group_gpu_limit=group_gpu_limit,
            target_structurally_infeasible=target_structurally_infeasible,
            authority_known=authority_known,
        )
        if decision is not None and decision.state is kernel.GatherPolicyState.PERMANENTLY_INFEASIBLE:
            return False, decision, decision.reason
        return True, decision, None

    def reconcile_gather_slot(
        self,
        machine_name: kernel.MachineName,
        *,
        now_utc: datetime,
        expected_gather_generation: kernel.Generation | None = None,
        actor: kernel.VerifiedActor,
        fence: storage_mod.MutationFence | None = None,
        machine_view: kernel.MachineView | None = None,
        group_gpu_usage: int = 0,
        group_gpu_limit: int | None = None,
        target_structurally_infeasible: bool = False,
        authority_known: bool = True,
    ) -> GatherReconcileOutcome:
        """Recover all 3 ``ARMING`` crash points and release ineligible ``ACTIVE`` slots.

        Enforces the Phase-2 ``expected_gather_generation`` guard before any writes.
        """
        _req_type("machine_name", machine_name, kernel.MachineName)
        ts = _req_utc_datetime(now_utc, "now_utc")
        _req_type("expected_gather_generation", expected_gather_generation, kernel.Generation, optional=True)
        _req_type("actor", actor, kernel.VerifiedActor)
        _req_type("fence", fence, storage_mod.MutationFence, optional=True)
        _req_type("machine_view", machine_view, kernel.MachineView, optional=True)
        kernel.require_strict_int(group_gpu_usage, "group_gpu_usage", min_value=0)
        if group_gpu_limit is not None:
            kernel.require_strict_int(group_gpu_limit, "group_gpu_limit", min_value=0)
        kernel.require_strict_bool(target_structurally_infeasible, "target_structurally_infeasible")
        kernel.require_strict_bool(authority_known, "authority_known")
        actor.require(kernel.PrincipalCapabilities.ADVANCE_OBLIGATION, operation="reconcile_gather_slot")

        for _ in range(_MAX_PLAN_RETRIES):
            plan_slot, groups, tasks, _scope_map, include_machine = self._collect_plan(
                machine_name, include_machine_check=True
            )
            if expected_gather_generation is not None and plan_slot.generation != expected_gather_generation.value:
                return GatherReconcileOutcome(
                    action="noop_generation_mismatch",
                    machine_name=machine_name,
                    slot=plan_slot,
                )
            if plan_slot.phase == "IDLE":
                return GatherReconcileOutcome(
                    action="noop_already_idle",
                    machine_name=machine_name,
                    slot=plan_slot,
                )
            if plan_slot.phase == "ACTIVE":
                assert plan_slot.active_target is not None
                pre_reg = (
                    self._registrations.read_machine_registration(machine_name, ensure_durable=False)
                    if include_machine
                    else None
                )
                pre_tomb = self._tasks.has_tombstone(plan_slot.active_target.task_id)
                pre_task = None if pre_tomb else self._tasks.read_task(plan_slot.active_target.task_id)
                pre_group = (
                    None
                    if pre_task is None
                    else self._groups.read_group(pre_task.group_name)
                    if pre_task.group_name is not None
                    else None
                )
                still_ok, pre_decision, _ = self._is_target_still_eligible(
                    plan_slot,
                    plan_slot.active_target,
                    reg=pre_reg,
                    task=pre_task,
                    is_tombstone=pre_tomb,
                    group=pre_group,
                    machine_view=machine_view,
                    group_gpu_usage=group_gpu_usage,
                    group_gpu_limit=group_gpu_limit,
                    target_structurally_infeasible=target_structurally_infeasible,
                    authority_known=authority_known,
                )
                if (
                    still_ok
                    and pre_task is not None
                    and _matches_binding(pre_task, machine_name, plan_slot.active_target)
                ):
                    return GatherReconcileOutcome(
                        action="noop_still_active",
                        machine_name=machine_name,
                        slot=plan_slot,
                        policy_decision=pre_decision,
                    )

            self._locks.assert_stack_empty()
            tx_id = _new_tx_id("gth-rec")
            business_specs = _build_lock_specs(
                self._locks,
                machine_name=machine_name,
                groups=groups,
                tasks=tasks,
                include_machine_lock=include_machine,
            )
            outcome_tuple: tuple[Any, tuple[DomainEvent, ...]] | None = None
            try:
                with ExitStack() as stack:
                    stack.enter_context(storage_mod.fenced_mutations(fence))
                    acquisitions = stack.enter_context(self._locks.acquire_specs(business_specs))
                    self._ensure_acquisitions(acquisitions)

                    slot = self._read_slot_unlocked(machine_name, ensure_durable=True)
                    # Guard: verify generation and phase under business locks before any ScopeFence lock/write.
                    if expected_gather_generation is not None and slot.generation != expected_gather_generation.value:
                        return GatherReconcileOutcome(
                            action="noop_generation_mismatch",
                            machine_name=machine_name,
                            slot=slot,
                        )
                    if slot.phase == "IDLE":
                        return GatherReconcileOutcome(
                            action="noop_already_idle",
                            machine_name=machine_name,
                            slot=slot,
                        )
                    self._assert_business_locks_cover_slot(slot, groups, tasks)
                    reg = self._read_registration_under_lock(machine_name, machine_lock_held=include_machine)

                    if slot.phase == "ACTIVE":
                        assert slot.active_target is not None
                        target = slot.active_target
                        act_task, act_tomb = self._read_task_under_lock(target.task_id)
                        self._assert_locks_cover_task(act_task, groups, tasks)
                        act_group = None if act_task is None else self._read_group_under_lock(act_task.group_name)
                        still_ok, decision, reason = self._is_target_still_eligible(
                            slot,
                            target,
                            reg=reg,
                            task=act_task,
                            is_tombstone=act_tomb,
                            group=act_group,
                            machine_view=machine_view,
                            group_gpu_usage=group_gpu_usage,
                            group_gpu_limit=group_gpu_limit,
                            target_structurally_infeasible=target_structurally_infeasible,
                            authority_known=authority_known,
                        )
                        overlay_matches = act_task is not None and _matches_binding(act_task, machine_name, target)
                        if still_ok and overlay_matches:
                            return GatherReconcileOutcome(
                                action="noop_still_active",
                                machine_name=machine_name,
                                slot=slot,
                                policy_decision=decision,
                            )
                        will_clear_act = overlay_matches and act_task is not None
                        self._enter_scopes_and_mark(
                            stack,
                            machine_name=machine_name,
                            slot=slot,
                            loaded_tasks=(act_task,),
                            mutated_tasks=(act_task,) if will_clear_act else (),
                            mark_slot=True,
                            op_kind="gather_reconcile",
                            tx_id=tx_id,
                            actor=actor,
                            updated_at=ts,
                        )
                        events: list[DomainEvent] = []
                        cleared: list[kernel.TaskId] = []
                        if will_clear_act:
                            assert act_task is not None
                            updated_act = self._cas_task_gather_overlay(
                                act_task, None, tx_id=tx_id, actor=actor, updated_at=ts, op_id=slot.op_id
                            )
                            cleared.append(target.task_id)
                            events.append(_task_event(updated_act, tx_id))
                        idle_slot = self._cas_slot(
                            slot, _build_idle_slot(slot, updated_at=ts, actor=actor), tx_id=tx_id
                        )
                        events.append(_gather_event(idle_slot, tx_id, cleared))
                        outcome_tuple = (
                            ("released_to_idle", idle_slot, tuple(cleared), decision, reason),
                            tuple(events),
                        )
                    else:
                        # ARMING crash recovery using ONLY persisted ARMING locators.
                        assert slot.arming_new_target is not None
                        old_target = slot.arming_old_target
                        new_target = slot.arming_new_target
                        old_task: TaskAggregate | None = None
                        old_tomb = False
                        if old_target is not None:
                            old_task, old_tomb = self._read_task_under_lock(old_target.task_id)
                            self._assert_locks_cover_task(old_task, groups, tasks)
                        new_task, new_tomb = self._read_task_under_lock(new_target.task_id)
                        self._assert_locks_cover_task(new_task, groups, tasks)
                        new_group = None if new_task is None else self._read_group_under_lock(new_task.group_name)

                        will_clear_old = (
                            old_target is not None
                            and not old_tomb
                            and old_task is not None
                            and _matches_binding(old_task, machine_name, old_target)
                        )
                        new_has_overlay = (
                            not new_tomb
                            and new_task is not None
                            and _matches_binding(new_task, machine_name, new_target)
                        )
                        new_ok = False
                        decision: kernel.GatherPolicyDecision | None = None
                        reason: kernel.ReasonRef | None = None
                        if new_has_overlay:
                            assert new_task is not None
                            new_ok, decision, reason = self._is_target_still_eligible(
                                slot,
                                new_target,
                                reg=reg,
                                task=new_task,
                                is_tombstone=new_tomb,
                                group=new_group,
                                machine_view=machine_view,
                                group_gpu_usage=group_gpu_usage,
                                group_gpu_limit=group_gpu_limit,
                                target_structurally_infeasible=target_structurally_infeasible,
                                authority_known=authority_known,
                            )
                        mutated_rec: list[TaskAggregate] = []
                        if will_clear_old:
                            assert old_task is not None
                            mutated_rec.append(old_task)
                        if new_has_overlay and not new_ok:
                            assert new_task is not None
                            if all(t.task_id != new_task.task_id for t in mutated_rec):
                                mutated_rec.append(new_task)

                        self._enter_scopes_and_mark(
                            stack,
                            machine_name=machine_name,
                            slot=slot,
                            loaded_tasks=(old_task, new_task),
                            mutated_tasks=tuple(mutated_rec),
                            mark_slot=True,
                            op_kind="gather_reconcile",
                            tx_id=tx_id,
                            actor=actor,
                            updated_at=ts,
                        )
                        events = []
                        cleared = []
                        if will_clear_old:
                            assert old_target is not None and old_task is not None
                            old_tx = _new_tx_id("gth-rcl") if old_target.task_id == new_target.task_id else tx_id
                            updated_old = self._cas_task_gather_overlay(
                                old_task, None, tx_id=old_tx, actor=actor, updated_at=ts, op_id=slot.op_id
                            )
                            cleared.append(old_target.task_id)
                            events.append(_task_event(updated_old, old_tx))
                            if old_target.task_id == new_target.task_id:
                                new_task, new_tomb = self._read_task_under_lock(new_target.task_id)

                        new_has_overlay = (
                            not new_tomb
                            and new_task is not None
                            and _matches_binding(new_task, machine_name, new_target)
                        )
                        if not new_has_overlay:
                            # Crash 3A or Crash 3B: roll back cleanly to IDLE.
                            idle_slot = self._cas_slot(
                                slot, _build_idle_slot(slot, updated_at=ts, actor=actor), tx_id=tx_id
                            )
                            events.append(_gather_event(idle_slot, tx_id, cleared))
                            outcome_tuple = (
                                ("rolled_back_to_idle", idle_slot, tuple(cleared), None, None),
                                tuple(events),
                            )
                        else:
                            # Crash 3C: old is clear and new holds matching overlay.
                            assert new_task is not None
                            if new_ok:
                                active_slot = self._cas_slot(
                                    slot,
                                    GatherSlotSnapshot(
                                        machine_name=machine_name,
                                        phase="ACTIVE",
                                        generation=slot.generation,
                                        op_id=slot.op_id,
                                        gather_id=slot.gather_id,
                                        active_target=new_target,
                                        registration_generation=slot.registration_generation,
                                        requested_gpus=slot.requested_gpus,
                                        created_at=slot.created_at,
                                        created_by_machine=slot.created_by_machine,
                                        updated_at=ts,
                                        actor=_actor_payload(actor),
                                    ),
                                    tx_id=tx_id,
                                )
                                events.append(_gather_event(active_slot, tx_id, (*cleared, new_target.task_id)))
                                outcome_tuple = (
                                    ("completed_to_active", active_slot, tuple(cleared), decision, None),
                                    tuple(events),
                                )
                            else:
                                updated_new = self._cas_task_gather_overlay(
                                    new_task, None, tx_id=tx_id, actor=actor, updated_at=ts, op_id=slot.op_id
                                )
                                cleared.append(new_target.task_id)
                                events.append(_task_event(updated_new, tx_id))
                                idle_slot = self._cas_slot(
                                    slot, _build_idle_slot(slot, updated_at=ts, actor=actor), tx_id=tx_id
                                )
                                events.append(_gather_event(idle_slot, tx_id, cleared))
                                outcome_tuple = (
                                    ("rolled_back_to_idle", idle_slot, tuple(cleared), decision, reason),
                                    tuple(events),
                                )
            except _PlanChanged:
                continue
            except _GatherCasLost:
                return GatherReconcileOutcome(
                    action="conflict",
                    machine_name=machine_name,
                    slot=self.read_gather_slot(machine_name, ensure_durable=False),
                    reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
                )
            except _GatherCasUnknown as exc:
                return GatherReconcileOutcome(
                    action="unknown",
                    machine_name=machine_name,
                    slot=self.read_gather_slot(machine_name, ensure_durable=False),
                    reason=exc.reason_ref,
                )
            assert outcome_tuple is not None
            (action_name, slot_out, cleared_ids, decision_out, reason_out), committed_events = outcome_tuple
            self._tx.dispatch_committed_events(committed_events, tx_id=tx_id, updated_at=ts, emit_hint_on_empty=False)
            return GatherReconcileOutcome(
                action=action_name,
                machine_name=machine_name,
                slot=slot_out,
                cleared_task_ids=cleared_ids,
                policy_decision=decision_out,
                reason=reason_out,
                events=committed_events,
            )
        return GatherReconcileOutcome(
            action="conflict",
            machine_name=machine_name,
            slot=self.read_gather_slot(machine_name, ensure_durable=False),
            reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
        )


__all__ = (
    "GATHER_PAYLOAD_KIND",
    "GATHER_SCHEMA_FORMAT",
    "GATHER_SLOT_MAX_BYTES",
    "ArmGatherRequest",
    "GatherFailpoint",
    "GatherOutcome",
    "GatherOutcomeStatus",
    "GatherReconcileAction",
    "GatherReconcileOutcome",
    "GatherSlotPhase",
    "GatherSlotSnapshot",
    "GatherStore",
    "GatherTargetRef",
    "SharedGatherLockRank",
)
