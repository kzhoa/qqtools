"""Two-step Format-7 submission workflow, group pending recovery, and finalize step.

Implements preview, ``SCHEMA(10, SH)``-protected prepare, Rank-65-leaf-safe
continue with deterministic breakpoints, CAS abort, ``Group.pending_submission``
reconciliation, and bounded ``submission_finalize`` obligation execution.
"""

from __future__ import annotations

import hashlib
import os
import secrets
import shutil
import stat
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal, NoReturn

from ..kernel import (
    EVIDENCE_MAX_BYTES,
    ConflictError,
    Digest,
    ExpectedRevision,
    FailClosedError,
    GroupName,
    GroupPriority,
    Lane,
    MachineName,
    Nonce,
    OperationId,
    PlacementMode,
    PrincipalCapabilities,
    ProgressScope,
    ProjectId,
    ReasonRef,
    Revision,
    ScopeKey,
    TaskEnvSpec,
    TaskId,
    TaskPlacement,
    TxId,
    TxSubjectKind,
    ValidationError,
    VerifiedActor,
    WaitScope,
    WorkBudget,
    estimate_launch_intent_max_bytes,
    format_utc_seconds,
    is_valid_utc_timestamp,
    require_bounded_utf8,
    require_strict_bool,
    require_strict_int,
)
from ..storage import (
    AlreadyExistsError,
    DurableStore,
    Lost,
    MutationFence,
    PageBudget,
    StagingArea,
    Unknown,
    canonical_json_bytes,
    canonical_json_digest,
    check_io_boundary,
    check_mutation_fence,
    fenced_mutations,
    open_directory_nofollow,
    pack_pages,
)
from ._common import empty_mapping as _empty_mapping
from ._common import fail_closed as _fail
from ._common import freeze_json as _freeze_json
from ._common import normalize_utc as _normalize_utc
from ._common import require_type as _require_type
from ._common import thaw_json as _thaw_json
from .blobs import ProjectBlobStore
from .dependency_graph import DependencyGraphStore
from .events import (
    NULL_PROJECTION_SINK,
    DomainEvent,
    GroupUpdatedEvent,
    ProjectionSink,
    ProjectReasonCode,
    ScopeCatalogChangedEvent,
    SubmissionCommittedEvent,
    TaskUpsertedEvent,
    project_reason,
)
from .format import FORMAT_VERSION
from .group_cell import (
    GroupAggregate,
    GroupCellStore,
    GroupMemberInterval,
    GroupWorkerEntry,
    PendingSubmissionRef,
    compute_group_epoch_digest,
)
from .layout import ProjectLayout, dependency_shard_index, observation_shard_scope_key, ready_owner_scope_key
from .locks import LockSpec, ProjectLockManager
from .obligations import ObligationBusinessStepResult, ObligationStore
from .rank_authority import RankAuthorityStore, RankRange
from .registration import RegistrationStore
from .scope_fence import ScopeFenceStore, ScopeTouch
from .submission_pages import (
    MAX_SUBMISSION_PAGE_BYTES,
    MAX_SUBMISSION_PAGE_ITEMS,
    SubmissionManifest,
    SubmissionPagesStore,
    SubmissionPositionIntent,
    SubmissionTaskPlanItem,
    compute_idempotency_key_digest,
    compute_submission_semantic_digest,
    plan_item_spills,
)
from .task_cell import TaskActor, TaskAggregate, TaskCellStore, TaskSchedulingState, TxDecisionRecord
from .task_env import TaskEnvCapture, encode_task_env_payload, normalize_task_env_spec
from .task_naming import derive_task_name
from .tx import ProjectTx, TxCommitResult

_VALID_POSITION_INTENTS: Final[frozenset[str]] = frozenset({"back", "front"})
_VALID_WORKER_ROLES: Final[frozenset[str]] = frozenset({"primary", "borrow"})
_VALID_WORKER_STATES: Final[frozenset[str]] = frozenset({"active", "draining", "removing"})
_ALLOWED_DELTA_KEYS: Final[frozenset[str]] = frozenset({"role", "scheduling_role", "gpu_limit_gpus", "state"})
_PREVIEW_CAPS: Final[PrincipalCapabilities] = PrincipalCapabilities.SUBMIT_WORK | PrincipalCapabilities.OBSERVE
_ABORT_CAPS: Final[PrincipalCapabilities] = (
    PrincipalCapabilities.SUBMIT_WORK
    | PrincipalCapabilities.MUTATE_QUEUE_CONTROL
    | PrincipalCapabilities.ADVANCE_OBLIGATION
)
_RECONCILE_CAPS: Final[PrincipalCapabilities] = _ABORT_CAPS
_READY_CATALOG_SCOPE: Final[ScopeKey] = ScopeKey("ready:catalog")
_DEP_GRAPH_SCOPE: Final[ScopeKey] = ScopeKey("dep:graph")
_MAX_GROUP_CAS_RETRIES: Final[int] = 4

SubmissionFailpoint = Literal["after_group_pending", "before_manifest_commit", "after_manifest_commit"]
SubmissionAbortStatus = Literal["aborted", "already_committed"]
ReconcilePendingOutcome = Literal["none", "materialized_committed", "aborted_prepared", "cleared_aborted"]


def _empty_worker_delta() -> Mapping[str, Mapping[str, Any]]:
    return MappingProxyType({})


def _require_actor(actor: object) -> VerifiedActor:
    if type(actor) is not VerifiedActor:
        raise ValidationError("invalid_actor", f"Expected VerifiedActor, got {type(actor).__name__}.")
    return actor


def _require_any_cap(
    actor: VerifiedActor,
    allowed: PrincipalCapabilities,
    *,
    fallback_required: PrincipalCapabilities,
    operation: str,
) -> VerifiedActor:
    checked = _require_actor(actor)
    if (checked.capabilities.value & allowed.value) == 0:
        checked.require(fallback_required, operation=operation)
    return checked


_RAW_WORKER_SELECTORS: Final[frozenset[str]] = frozenset({"@all", "current"})


def _validate_worker_delta_entry(
    machine: str,
    entry: Mapping[str, Any],
    *,
    allow_raw_selectors: bool = False,
) -> Mapping[str, Any]:
    if not (allow_raw_selectors and machine in _RAW_WORKER_SELECTORS):
        MachineName(machine)
    unknown = set(entry) - _ALLOWED_DELTA_KEYS
    if unknown:
        raise ValidationError(
            "invalid_worker_delta", f"Unsupported worker_delta keys for {machine!r}: {sorted(unknown)}."
        )
    if "role" in entry and "scheduling_role" in entry and entry["role"] != entry["scheduling_role"]:
        raise ValidationError("invalid_worker_delta", f"Conflicting role/scheduling_role for {machine!r}.")
    role = entry.get("scheduling_role", entry.get("role", "primary"))
    if type(role) is not str or role not in _VALID_WORKER_ROLES:
        raise ValidationError("invalid_worker_delta", f"Invalid worker role for {machine!r}: {role!r}.")
    state = entry.get("state", "active")
    if type(state) is not str or state not in _VALID_WORKER_STATES:
        raise ValidationError("invalid_worker_delta", f"Invalid worker state for {machine!r}: {state!r}.")
    gpu_limit = entry.get("gpu_limit_gpus")
    if gpu_limit is not None:
        require_strict_int(gpu_limit, f"worker_delta.{machine}.gpu_limit_gpus", min_value=1)
    frozen = _freeze_json(entry, f"worker_delta.{machine}")
    canonical_json_bytes(_thaw_json(frozen), record_type="worker_delta")
    return frozen


def _freeze_worker_delta(
    value: object,
    *,
    allow_raw_selectors: bool = False,
) -> Mapping[str, Mapping[str, Any]]:
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise ValidationError("invalid_worker_delta", "worker_delta must be a Mapping.")
    result: dict[str, Mapping[str, Any]] = {}
    for machine, entry in sorted(value.items()):
        if type(machine) is not str:
            raise ValidationError(
                "invalid_worker_delta", f"worker_delta keys must be str, got {type(machine).__name__}."
            )
        if not isinstance(entry, Mapping):
            raise ValidationError("invalid_worker_delta", f"worker_delta[{machine!r}] must be a Mapping.")
        result[machine] = _validate_worker_delta_entry(machine, entry, allow_raw_selectors=allow_raw_selectors)
    return MappingProxyType(result)


def _apply_worker_delta(
    current_workers: Mapping[str, GroupWorkerEntry],
    worker_delta: Mapping[str, Mapping[str, Any]],
    *,
    allow_non_active_existing: bool = False,
) -> tuple[dict[str, GroupWorkerEntry], bool]:
    updated = dict(current_workers)
    changed = False
    for machine, spec in sorted(worker_delta.items()):
        _validate_worker_delta_entry(machine, spec)
        role = spec.get("scheduling_role", spec.get("role", "primary"))
        gpu_limit = spec.get("gpu_limit_gpus")
        state = spec.get("state", "active")
        existing = updated.get(machine)
        if existing is None:
            updated[machine] = GroupWorkerEntry(
                state=state,  # type: ignore[arg-type]
                scheduling_role=role,  # type: ignore[arg-type]
                gpu_limit_gpus=gpu_limit,
                state_epoch=0,
                removal_obligation_id=None,
            )
            changed = True
            continue
        if existing.state in ("draining", "removing"):
            if allow_non_active_existing:
                continue
            raise ConflictError(
                "worker_not_active",
                f"Worker {machine!r} is {existing.state!r} and cannot be added via submission.",
            )
        # Never overwrite existing active worker policy (scheduling_role / gpu_limit_gpus).
    return updated, changed


def _group_ineligible_reason(
    group: GroupAggregate | None,
    manifest: SubmissionManifest,
    items: Sequence[SubmissionTaskPlanItem],
) -> str | None:
    if group is None:
        if not manifest.create_group and manifest.target_group is not None:
            return f"Target group {manifest.target_group.value!r} is missing."
        return None
    pending_matches = group.pending_submission is not None and group.pending_submission.op_id == manifest.operation_id
    pending_delta = (
        group.pending_submission.worker_delta
        if pending_matches and group.pending_submission is not None
        else manifest.worker_delta
    )
    is_new_group_pending = (
        pending_matches and group.pending_submission is not None and group.pending_submission.created_group
    )
    active_set = {m for m, w in group.worker_set.items() if w.state == "active"}
    effective_active = active_set | {m for m in pending_delta if m not in group.worker_set}
    if manifest.expected_active_workers is not None:
        comparable_active = effective_active if is_new_group_pending else active_set
        if comparable_active != set(manifest.expected_active_workers):
            return (
                f"Group {group.name.value!r} active worker set {sorted(comparable_active)} "
                f"does not match expected {sorted(manifest.expected_active_workers)}."
            )
    for m in sorted(manifest.worker_delta):
        existing_w = group.worker_set.get(m)
        if existing_w is not None and existing_w.state in ("draining", "removing"):
            return f"Worker {m!r} is {existing_w.state!r}."
        if (
            pending_matches
            and not is_new_group_pending
            and m not in pending_delta
            and (existing_w is None or existing_w.state != "active")
        ):
            return f"Worker {m!r} is no longer active in group {group.name.value!r}."
    for item in items:
        if item.placement.mode is PlacementMode.GROUP:
            if not effective_active:
                return f"Group {group.name.value!r} has no active claimable workers."
        else:
            for m in item.placement.machines:
                if m.value not in effective_active:
                    return f"Machine {m.value!r} is not an active worker of group {group.name.value!r}."
    return None


def _hash_tx_id(prefix: str, *parts: str) -> TxId:
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:24]
    return TxId(f"{prefix}-{digest}")


def _hash_obligation_id(op_id: OperationId) -> OperationId:
    digest = hashlib.sha256(f"submission_finalize\x1f{op_id.value}".encode("utf-8")).hexdigest()[:24]
    return OperationId(f"obl-subfin-{digest}")


def _derive_task_id(seed_text: str, used: set[TaskId]) -> TaskId:
    counter = 0
    while True:
        raw = f"{seed_text}:{counter}" if counter else seed_text
        candidate = TaskId.from_entropy(hashlib.sha256(raw.encode("utf-8")).digest()[:8])
        if candidate not in used:
            return candidate
        counter += 1


def _ensure_all_acquired(acquisitions: tuple[Any, ...]) -> None:
    failed = next((item for item in acquisitions if not item.acquired), None)
    if failed is None:
        return
    contended = failed.reason == "contended"
    code = "lock_contended" if contended else "lock_unavailable"
    reason = ProjectReasonCode.LOCK_CONTENDED if contended else ProjectReasonCode.TX_INDETERMINATE
    raise FailClosedError(code, f"Lock {failed.reason}: {failed.key.canonical_path}", reason=project_reason(reason))


def _page_header_overhead_bytes(op_id: OperationId) -> int:
    stub = {
        "schema_format": FORMAT_VERSION,
        "kind": "submission_page",
        "op_id": op_id.value,
        "page_index": 999_999,
        "items": [],
    }
    return len(canonical_json_bytes(stub, record_type="submission_page_header"))


def _reason_text(reason: ReasonRef) -> str:
    return f"{reason.namespace}:{reason.code}"[:256]


def _task_item_input_digest(
    op_id: OperationId, item: SubmissionTaskPlanItem, queue_rank: int, group_seq: int | None
) -> Digest:
    payload: dict[str, Any] = {
        "op_id": op_id.value,
        "task_id": item.task_id.value,
        "name": item.name,
        "queue_rank": queue_rank,
        "group_seq": group_seq,
        "spec_digest": item.spec_ref.spec_digest.value,
        "depends_on_task_ids": [tid.value for tid in item.depends_on_task_ids],
        "depends_on_blob_ref": item.depends_on_blob_ref,
    }
    if item.expedited:
        payload["expedited"] = True
    return Digest(canonical_json_digest(payload))


def _format_owner_keys_digest(owner_scopes: Sequence[ScopeKey]) -> Digest:
    return Digest(canonical_json_digest(sorted({scope.value for scope in owner_scopes})))


def _task_scope_touches(
    item: SubmissionTaskPlanItem,
    *,
    target_group: GroupName | None,
    min_source_rev: int,
    op_kind: str,
    permanent_delete: bool = False,
    submission_op_id: OperationId | None = None,
) -> tuple[ScopeTouch, ...]:
    owner_scope = ready_owner_scope_key(item.placement, group_name=target_group)
    obs_scope = observation_shard_scope_key(item.task_id)
    if submission_op_id is not None:
        entity_kind = "submission"
        subject_kind: TxSubjectKind | None = None
        subject_id = submission_op_id.value
        effective_min_rev = 1
    else:
        entity_kind = "task"
        subject_kind = TxSubjectKind.TASK_WORKLOAD_MUTATION
        subject_id = item.task_id.value
        effective_min_rev = min_source_rev
    return (
        ScopeTouch(
            scope_key=_READY_CATALOG_SCOPE,
            entity_kind=entity_kind,
            subject_kind=subject_kind,
            subject_id=subject_id,
            min_source_rev=effective_min_rev,
            op_kind=op_kind,
            permanent_delete=permanent_delete,
        ),
        ScopeTouch(
            scope_key=owner_scope,
            entity_kind=entity_kind,
            subject_kind=subject_kind,
            subject_id=subject_id,
            min_source_rev=effective_min_rev,
            op_kind=op_kind,
            permanent_delete=permanent_delete,
        ),
        ScopeTouch(
            scope_key=obs_scope,
            entity_kind=entity_kind,
            subject_kind=subject_kind,
            subject_id=subject_id,
            min_source_rev=effective_min_rev,
            op_kind=op_kind,
            permanent_delete=permanent_delete,
        ),
    )


@dataclass(frozen=True, slots=True)
class SubmissionItemInput:
    """Caller-supplied description of one Task inside a ``SubmissionRequest``."""

    command: tuple[str, ...]
    working_directory: str
    lane: Lane = Lane.GPU
    requested_gpus: int | None = None
    requested_cpus: int | None = None
    name: str | None = None
    task_id: TaskId | None = None
    env: Mapping[str, str] | TaskEnvSpec | None = None
    inherit_mode: Literal["auto", "none", "local"] = "auto"
    placement: TaskPlacement | None = None
    depends_on_task_ids: tuple[TaskId, ...] = ()
    live_progress: bool | None = None
    extra_spec: Mapping[str, Any] = field(default_factory=_empty_mapping)
    manifest_key: str | None = None
    depends_on_keys: tuple[str, ...] = ()
    explicit_depends_on_task_ids: tuple[TaskId, ...] | None = None
    expedited: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.command, (str, bytes, bytearray)) or not isinstance(self.command, Sequence):
            raise ValidationError("invalid_command", "command must be a non-empty sequence of strings.")
        cmd = tuple(self.command)
        if not cmd:
            raise ValidationError("invalid_command", "command must not be empty.")
        for idx, token in enumerate(cmd):
            require_bounded_utf8(token, f"command[{idx}]", max_bytes=4096, allow_empty=False, reject_control=False)
        object.__setattr__(self, "command", cmd)

        workdir = require_bounded_utf8(
            self.working_directory,
            "working_directory",
            max_bytes=4096,
            allow_empty=False,
            reject_control=False,
        )
        if not workdir.startswith("/"):
            raise ValidationError("invalid_working_directory", "working_directory must start with '/'.")
        _require_type("lane", self.lane, Lane)

        if self.lane is Lane.GPU:
            gpus = (
                1
                if self.requested_gpus is None
                else require_strict_int(self.requested_gpus, "requested_gpus", min_value=1)
            )
            if self.requested_cpus is not None:
                raise ValidationError("invalid_requested_cpus", "GPU lane requires requested_cpus=None.")
            cpus: int | None = None
        else:
            gpus = (
                0
                if self.requested_gpus is None
                else require_strict_int(self.requested_gpus, "requested_gpus", min_value=0)
            )
            if gpus != 0:
                raise ValidationError("invalid_requested_gpus", "CPU lane requires requested_gpus=0.")
            cpus = (
                1
                if self.requested_cpus is None
                else require_strict_int(self.requested_cpus, "requested_cpus", min_value=1)
            )
        object.__setattr__(self, "requested_gpus", gpus)
        object.__setattr__(self, "requested_cpus", cpus)

        if self.name is not None:
            require_bounded_utf8(self.name, "name", max_bytes=4096, allow_empty=False, reject_control=False)
        _require_type("task_id", self.task_id, TaskId, optional=True)
        if self.env is not None and type(self.env) is not TaskEnvSpec and not isinstance(self.env, Mapping):
            raise ValidationError("invalid_task_env", "env must be a Mapping, TaskEnvSpec, or None.")
        if type(self.inherit_mode) is not str or self.inherit_mode not in {"auto", "none", "local"}:
            raise ValidationError("invalid_inherit_mode", f"Invalid inherit_mode: {self.inherit_mode!r}.")
        _require_type("placement", self.placement, TaskPlacement, optional=True)

        if isinstance(self.depends_on_task_ids, (str, bytes, bytearray)) or not isinstance(
            self.depends_on_task_ids, Sequence
        ):
            raise ValidationError("invalid_depends_on", "depends_on_task_ids must be a sequence of TaskId.")
        deps = tuple(self.depends_on_task_ids)
        if any(type(dep) is not TaskId for dep in deps):
            raise ValidationError("invalid_depends_on", "depends_on_task_ids entries must be TaskId.")
        object.__setattr__(self, "depends_on_task_ids", deps)

        if self.live_progress is not None:
            require_strict_bool(self.live_progress, "live_progress")
        require_strict_bool(self.expedited, "expedited")

        if not isinstance(self.extra_spec, Mapping):
            raise ValidationError("invalid_extra_spec", "extra_spec must be a Mapping.")
        overlap = {"command", "env", "live_progress"} & set(self.extra_spec)
        if overlap:
            raise ValidationError(
                "invalid_extra_spec", f"extra_spec must not override reserved keys: {sorted(overlap)}."
            )
        object.__setattr__(self, "extra_spec", _freeze_json(self.extra_spec, "extra_spec"))


@dataclass(frozen=True, slots=True)
class SubmissionRequest:
    """Normalized-input batch submission request targeting standalone or grouped execution."""

    items: tuple[SubmissionItemInput, ...]
    target_group: GroupName | None = None
    create_group: bool = False
    worker_delta: Mapping[str, Mapping[str, Any]] = field(default_factory=_empty_worker_delta)
    position_intent: SubmissionPositionIntent = "back"
    idempotency_key: str | None = None
    operation_id: OperationId | None = None
    env_capture: TaskEnvCapture | None = None
    default_live_progress: bool = False
    expected_active_workers: tuple[str, ...] | None = None
    raw_placement_intents: tuple[Any, ...] | None = None
    raw_worker_delta: Mapping[str, Mapping[str, Any]] | None = None
    raw_expected_active_workers: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.items, (str, bytes, bytearray)) or not isinstance(self.items, Sequence):
            raise ValidationError("invalid_submission_items", "items must be a non-empty sequence.")
        items_tuple = tuple(self.items)
        if not items_tuple:
            raise ValidationError("empty_submission", "SubmissionRequest.items must not be empty.")
        if any(type(item) is not SubmissionItemInput for item in items_tuple):
            raise ValidationError("invalid_submission_items", "items entries must be SubmissionItemInput.")
        object.__setattr__(self, "items", items_tuple)
        _require_type("target_group", self.target_group, GroupName, optional=True)
        require_strict_bool(self.create_group, "create_group")
        frozen_delta = _freeze_worker_delta(self.worker_delta)
        object.__setattr__(self, "worker_delta", frozen_delta)
        if self.target_group is None and self.create_group:
            raise ValidationError("create_group_without_target", "create_group=True requires target_group.")
        if self.target_group is None and frozen_delta:
            raise ValidationError("worker_delta_without_group", "worker_delta requires target_group.")
        if self.expected_active_workers is not None:
            if isinstance(self.expected_active_workers, (str, bytes, bytearray)) or not isinstance(
                self.expected_active_workers, Sequence
            ):
                raise ValidationError("invalid_workers", "expected_active_workers must be a sequence of machine names.")
            if self.target_group is None:
                raise ValidationError("worker_delta_without_group", "expected_active_workers requires target_group.")
            norm_expected = tuple(sorted({MachineName(str(m)).value for m in self.expected_active_workers}))
            if not norm_expected:
                raise ValidationError("invalid_workers", "expected_active_workers must not be empty.")
            object.__setattr__(self, "expected_active_workers", norm_expected)
        if self.raw_placement_intents is not None:
            if isinstance(self.raw_placement_intents, (str, bytes, bytearray)) or not isinstance(
                self.raw_placement_intents, Sequence
            ):
                raise ValidationError("invalid_placement", "raw_placement_intents must be a sequence.")
            intents_tuple = tuple(_freeze_json(entry, "raw_placement_intents") for entry in self.raw_placement_intents)
            if len(intents_tuple) != len(items_tuple):
                raise ValidationError(
                    "invalid_placement", "raw_placement_intents length must match SubmissionRequest.items."
                )
            object.__setattr__(self, "raw_placement_intents", intents_tuple)
        if self.raw_worker_delta is not None:
            object.__setattr__(
                self,
                "raw_worker_delta",
                _freeze_worker_delta(self.raw_worker_delta, allow_raw_selectors=True),
            )
        if self.raw_expected_active_workers is not None:
            if isinstance(self.raw_expected_active_workers, (str, bytes, bytearray)) or not isinstance(
                self.raw_expected_active_workers, Sequence
            ):
                raise ValidationError(
                    "invalid_workers", "raw_expected_active_workers must be a sequence of worker tokens."
                )
            raw_tokens: list[str] = []
            for token in self.raw_expected_active_workers:
                if type(token) is not str or not token:
                    raise ValidationError(
                        "invalid_workers", "raw_expected_active_workers entries must be non-empty strings."
                    )
                raw_tokens.append(token)
            if not raw_tokens:
                raise ValidationError("invalid_workers", "raw_expected_active_workers must not be empty.")
            object.__setattr__(self, "raw_expected_active_workers", tuple(sorted(set(raw_tokens))))
        if type(self.position_intent) is not str or self.position_intent not in _VALID_POSITION_INTENTS:
            raise ValidationError("invalid_position_intent", f"Invalid position_intent: {self.position_intent!r}.")
        if self.idempotency_key is not None:
            require_bounded_utf8(self.idempotency_key, "idempotency_key", max_bytes=512, allow_empty=False)
        _require_type("operation_id", self.operation_id, OperationId, optional=True)
        _require_type("env_capture", self.env_capture, TaskEnvCapture, optional=True)
        require_strict_bool(self.default_live_progress, "default_live_progress")


@dataclass(frozen=True, slots=True)
class SubmissionPreview:
    """Read-only feasibility preview returned by ``SubmissionService.preview_submission``."""

    target_group: GroupName | None
    create_group: bool
    worker_delta: Mapping[str, Mapping[str, Any]]
    position_intent: SubmissionPositionIntent
    items: tuple[SubmissionTaskPlanItem, ...]
    semantic_digest: Digest
    raw_request_digest: Digest
    estimated_page_count: int
    blob_spill_count: int
    tombstoned_task_ids: tuple[TaskId, ...]
    existing_task_ids: tuple[TaskId, ...]
    has_dependency_cycle: bool
    ready_owner_scopes: tuple[ScopeKey, ...]


@dataclass(frozen=True, slots=True)
class PreparedSubmission:
    """Durable ``PREPARED`` submission manifest handle returned before disclosure."""

    operation_id: OperationId
    prepared_rev: Revision
    idempotency_key: str
    idempotency_key_digest: Digest | None
    semantic_digest: Digest
    raw_request_digest: Digest
    manifest: SubmissionManifest
    reused_existing: bool = False


@dataclass(frozen=True, slots=True)
class SubmissionResult:
    """Outcome returned by ``SubmissionService.continue_submission`` after commit."""

    status: Literal["committed"]
    operation_id: OperationId
    manifest: SubmissionManifest
    task_ids: tuple[TaskId, ...]
    group_name: GroupName | None
    allocated_rank_range: Mapping[str, int] | None
    group_seq_range: Mapping[str, int] | None
    dependency_graph_rev: int | None
    replayed: bool = False
    events: tuple[DomainEvent, ...] = ()


@dataclass(frozen=True, slots=True)
class SubmissionAbortResult:
    """Outcome returned by ``SubmissionService.abort_submission``."""

    status: SubmissionAbortStatus
    operation_id: OperationId
    manifest: SubmissionManifest
    cleared_group_pending: bool = False
    obligation_id: OperationId | None = None


@dataclass(frozen=True, slots=True)
class FinalizeSubmissionStepRequest:
    """Phase-2 request advancing a ``submission_finalize`` obligation."""

    operation_id: OperationId
    obligation_id: OperationId | None = None
    cursor: Mapping[str, Any] = field(default_factory=_empty_mapping)
    updated_at: datetime | str | None = None
    tx_id: TxId | None = None

    def __post_init__(self) -> None:
        _require_type("operation_id", self.operation_id, OperationId)
        _require_type("obligation_id", self.obligation_id, OperationId, optional=True)
        if not isinstance(self.cursor, Mapping):
            raise ValidationError("invalid_cursor", "cursor must be a Mapping.")
        object.__setattr__(self, "cursor", _freeze_json(self.cursor, "cursor"))
        if self.updated_at is not None:
            object.__setattr__(self, "updated_at", _normalize_utc(self.updated_at))
        _require_type("tx_id", self.tx_id, TxId, optional=True)


@dataclass(frozen=True, slots=True)
class ReconciledPendingSubmission:
    """Outcome returned by ``SubmissionService.reconcile_group_pending_submission``."""

    high_watermark: int
    outcome: ReconcilePendingOutcome
    group: GroupAggregate | None
    obligation_id: OperationId | None = None


@dataclass(frozen=True, slots=True)
class _NormalizedSubmission:
    raw_request_digest: Digest
    semantic_digest: Digest
    plan_items: tuple[SubmissionTaskPlanItem, ...]
    store_items: tuple[dict[str, Any], ...]
    raw_depends_by_task: Mapping[str, tuple[TaskId, ...]]
    estimated_page_count: int
    blob_spill_count: int
    ready_owner_scopes: tuple[ScopeKey, ...]


def _normalize_request(
    req: SubmissionRequest,
    *,
    mode: Literal["preview", "prepare"],
    preview_op_id: OperationId | None = None,
) -> _NormalizedSubmission:
    raw_entries: list[dict[str, Any]] = []
    for idx, item in enumerate(req.items):
        norm_name_raw = derive_task_name(item.command, explicit_name=item.name)
        norm_env_intent = normalize_task_env_spec(item.env, inherit_mode=item.inherit_mode)
        env_raw: Any = {
            "inherit_mode": norm_env_intent.spec.inherit_mode,
            "explicit_env": dict(norm_env_intent.spec.explicit_env),
        }
        if req.raw_placement_intents is not None:
            raw_place = _thaw_json(req.raw_placement_intents[idx])
        else:
            raw_place = (
                None
                if item.placement is None
                else {"mode": item.placement.mode.value, "machines": [m.value for m in item.placement.machines]}
            )
        raw_entry: dict[str, Any] = {
            "command": list(item.command),
            "working_directory": item.working_directory,
            "lane": item.lane.value,
            "requested_gpus": item.requested_gpus,
            "requested_cpus": item.requested_cpus,
            "name": norm_name_raw,
            "task_id": None if item.task_id is None else item.task_id.value,
            "env": env_raw,
            "live_progress": item.live_progress,
            "placement": raw_place,
            "depends_on_task_ids": sorted({dep.value for dep in item.depends_on_task_ids}),
            "extra_spec": _thaw_json(item.extra_spec),
        }
        if item.expedited:
            raw_entry["expedited"] = True
        raw_entries.append(raw_entry)
    raw_digest_payload: dict[str, Any] = {
        "target_group": None if req.target_group is None else req.target_group.value,
        "create_group": req.create_group,
        "worker_delta": _thaw_json(req.raw_worker_delta if req.raw_worker_delta is not None else req.worker_delta),
        "position_intent": req.position_intent,
        "items": raw_entries,
    }
    expected_workers_for_digest = (
        req.raw_expected_active_workers if req.raw_expected_active_workers is not None else req.expected_active_workers
    )
    if expected_workers_for_digest is not None:
        raw_digest_payload["expected_active_workers"] = list(expected_workers_for_digest)
    raw_request_digest = Digest(canonical_json_digest(raw_digest_payload))

    header_overhead = _page_header_overhead_bytes(preview_op_id or OperationId("sub_000000000000000000000000"))
    max_single_item_bytes = MAX_SUBMISSION_PAGE_BYTES - header_overhead

    used_task_ids: set[TaskId] = set()
    plan_items: list[SubmissionTaskPlanItem] = []
    store_items: list[dict[str, Any]] = []
    raw_depends_by_task: dict[str, tuple[TaskId, ...]] = {}
    owner_scopes: set[ScopeKey] = set()
    blob_spill_count = 0

    for idx, item in enumerate(req.items):
        estimated_intent_bytes = estimate_launch_intent_max_bytes(
            item.command,
            item.working_directory,
            requested_gpus=item.requested_gpus or 0,
        )
        if estimated_intent_bytes > EVIDENCE_MAX_BYTES:
            raise ValidationError(
                "command_exceeds_launch_evidence_budget",
                f"Task item {idx} command/working_directory worst-case encoded launch intent "
                f"size ({estimated_intent_bytes} bytes) exceeds EVIDENCE_MAX_BYTES ({EVIDENCE_MAX_BYTES} bytes).",
            )
        norm_name = derive_task_name(item.command, explicit_name=item.name)
        norm_env = normalize_task_env_spec(item.env, inherit_mode=item.inherit_mode, capture=req.env_capture)
        if item.task_id is not None:
            tid = item.task_id
            if tid in used_task_ids:
                raise ValidationError("duplicate_task_id", f"Duplicate task_id in submission: {tid.value!r}.")
        elif req.idempotency_key is not None:
            tid = _derive_task_id(f"sub-tid:{req.idempotency_key}:{idx}", used_task_ids)
        elif mode == "preview":
            tid = _derive_task_id(f"sub-preview:{idx}:{raw_request_digest.value}", used_task_ids)
        else:
            tid = TaskId.from_entropy(secrets.token_bytes(8))
            while tid in used_task_ids:
                tid = TaskId.from_entropy(secrets.token_bytes(8))
        used_task_ids.add(tid)

        if item.placement is not None:
            if req.target_group is None and item.placement.mode is PlacementMode.GROUP:
                raise ValidationError("groupless_group_placement", "PlacementMode.GROUP requires target_group.")
            placement = item.placement
        elif req.target_group is not None:
            placement = TaskPlacement(mode=PlacementMode.GROUP, machines=())
        else:
            raise ValidationError("placement_required", "Standalone submissions require explicit item.placement.")

        for dep in item.depends_on_task_ids:
            if dep == tid:
                raise ValidationError("self_dependency", f"Task {tid.value!r} cannot depend on itself.")
        sorted_deps = tuple(sorted(set(item.depends_on_task_ids)))
        raw_depends_by_task[tid.value] = sorted_deps

        resolved_live_progress: bool | None = (
            item.live_progress
            if item.live_progress is not None
            else (None if req.target_group is not None else req.default_live_progress)
        )
        inline_spec: dict[str, Any] = {
            "command": list(item.command),
            "env": encode_task_env_payload(norm_env),
            "live_progress": resolved_live_progress,
            **_thaw_json(item.extra_spec),
        }
        spec_digest = Digest(canonical_json_digest(inline_spec))
        raw_spec_input: dict[str, Any] = {
            "lane": item.lane,
            "requested_gpus": item.requested_gpus,
            "requested_cpus": item.requested_cpus,
            "working_directory": item.working_directory,
            "inline_spec": inline_spec,
            "spec_digest": spec_digest,
        }
        spill_plan = plan_item_spills(
            task_id=tid,
            name=norm_name,
            group_seq_offset=idx if req.target_group is not None else None,
            placement=placement,
            spec_ref=raw_spec_input,
            depends_on_task_ids=sorted_deps,
            rank_offset=idx,
            expedited=item.expedited,
            max_single_item_bytes=max_single_item_bytes,
        )
        blob_spill_count += spill_plan.spill_count
        plan_items.append(spill_plan.plan_item)
        store_entry: dict[str, Any] = {
            "task_id": tid,
            "name": norm_name,
            "group_seq_offset": idx if req.target_group is not None else None,
            "placement": placement,
            "spec_ref": raw_spec_input,
            "depends_on_task_ids": list(sorted_deps),
            "rank_offset": idx,
        }
        if item.expedited:
            store_entry["expedited"] = True
        store_items.append(store_entry)
        owner_scopes.add(ready_owner_scope_key(placement, group_name=req.target_group))

    plan_tuple = tuple(plan_items)
    semantic_digest = compute_submission_semantic_digest(
        target_group=req.target_group,
        create_group=req.create_group,
        worker_delta=req.worker_delta,
        position_intent=req.position_intent,
        items=plan_tuple,
    )
    budget = PageBudget(max_items=MAX_SUBMISSION_PAGE_ITEMS, max_bytes=MAX_SUBMISSION_PAGE_BYTES)
    slices = pack_pages(
        [item.to_dict() for item in plan_tuple],
        budget=budget,
        header_overhead_bytes=header_overhead,
    )
    return _NormalizedSubmission(
        raw_request_digest=raw_request_digest,
        semantic_digest=semantic_digest,
        plan_items=plan_tuple,
        store_items=tuple(store_items),
        raw_depends_by_task=MappingProxyType(raw_depends_by_task),
        estimated_page_count=len(slices),
        blob_spill_count=blob_spill_count,
        ready_owner_scopes=tuple(sorted(owner_scopes, key=lambda scope: scope.value)),
    )


class SubmissionService:
    """Authoritative Format-7 submission workflow orchestrator (Tier 3C)."""

    def __init__(
        self,
        layout: ProjectLayout | Path,
        *,
        project_id: ProjectId | str,
        storage: DurableStore,
        locks: ProjectLockManager | None = None,
        scope_fences: ScopeFenceStore | None = None,
        blob_store: ProjectBlobStore | None = None,
        rank_authority: RankAuthorityStore | None = None,
        task_store: TaskCellStore | None = None,
        group_store: GroupCellStore | None = None,
        obligation_store: ObligationStore | None = None,
        pages_store: SubmissionPagesStore | None = None,
        dependency_graph: DependencyGraphStore | None = None,
        project_tx: ProjectTx | None = None,
        projection_sink: ProjectionSink = NULL_PROJECTION_SINK,
    ) -> None:
        self._layout = layout if type(layout) is ProjectLayout else ProjectLayout(layout)
        self._project_id = project_id if type(project_id) is ProjectId else ProjectId(project_id)
        if not isinstance(storage, DurableStore):
            raise ValidationError("invalid_storage", f"storage must be DurableStore, got {type(storage).__name__}.")
        self._storage = storage
        self._locks = locks if locks is not None else ProjectLockManager(self._layout)
        self._scope_fences = (
            scope_fences
            if scope_fences is not None
            else ScopeFenceStore(self._layout, project_id=self._project_id, storage=self._storage, locks=self._locks)
        )
        self._blobs = (
            blob_store
            if blob_store is not None
            else ProjectBlobStore(self._layout, storage=self._storage, locks=self._locks)
        )
        self._ranks = (
            rank_authority
            if rank_authority is not None
            else RankAuthorityStore(self._layout, storage=self._storage, locks=self._locks)
        )
        self._tasks = (
            task_store
            if task_store is not None
            else TaskCellStore(self._layout, storage=self._storage, locks=self._locks, blob_store=self._blobs)
        )
        self._groups = (
            group_store
            if group_store is not None
            else GroupCellStore(self._layout, storage=self._storage, locks=self._locks)
        )
        self._registrations = RegistrationStore(self._layout, storage=self._storage, locks=self._locks)
        self._obligations = (
            obligation_store
            if obligation_store is not None
            else ObligationStore(self._layout, storage=self._storage, locks=self._locks)
        )
        self._pages = (
            pages_store
            if pages_store is not None
            else SubmissionPagesStore(
                self._layout,
                storage=self._storage,
                locks=self._locks,
                staging=StagingArea(self._layout.tmp_dir, "project", "submission-pages"),
                blob_store=self._blobs,
            )
        )
        self._project_tx = (
            project_tx
            if project_tx is not None
            else ProjectTx(
                self._layout,
                project_id=self._project_id,
                storage=self._storage,
                locks=self._locks,
                scope_fences=self._scope_fences,
                projection_sink=projection_sink,
            )
        )
        self._projection_sink = self._project_tx.projection_sink
        self._dep_graph = (
            dependency_graph
            if dependency_graph is not None
            else DependencyGraphStore(
                self._layout,
                project_id=self._project_id,
                storage_store=self._storage,
                locks=self._locks,
                task_store=self._tasks,
                project_tx=self._project_tx,
            )
        )

    def _validate_manifest_and_group_locked(
        self,
        op_id: OperationId,
        target_group: GroupName | None,
        *,
        ensure_group_pending: bool,
        require_prepared: bool = False,
    ) -> SubmissionManifest:
        latest_manifest = self._pages.read_manifest(op_id, ensure_durable=True)
        if latest_manifest is None:
            _fail("submission_manifest_not_found", f"Manifest missing for {op_id.value!r}.")
        if latest_manifest.state == "ABORTED":
            raise ConflictError("submission_aborted", f"Submission {op_id.value!r} has been aborted.")
        if require_prepared and latest_manifest.state != "PREPARED":
            if latest_manifest.state == "COMMITTED":
                raise ConflictError(
                    "submission_already_committed",
                    f"Submission {op_id.value!r} is already COMMITTED.",
                )
            raise ConflictError(
                "submission_not_prepared",
                f"Submission {op_id.value!r} is in state {latest_manifest.state!r}, expected 'PREPARED'.",
            )
        if latest_manifest.state == "PREPARED" and ensure_group_pending and target_group is not None:
            current_group = self._groups.read_group(target_group, ensure_durable=True)
            if (
                current_group is None
                or current_group.pending_submission is None
                or current_group.pending_submission.op_id != op_id
            ):
                raise ConflictError(
                    "group_pending_submission_lost",
                    f"Group {target_group.value!r} no longer holds pending_submission for {op_id.value!r}.",
                )
        return latest_manifest

    def _resolve_item_depends_ids(self, item: SubmissionTaskPlanItem) -> tuple[TaskId, ...]:
        if item.depends_on_blob_ref is None:
            return item.depends_on_task_ids
        payload = self._blobs.read_json(item.depends_on_blob_ref)
        raw_deps = payload.get("depends_on_task_ids")
        if type(raw_deps) is not list:
            _fail("corrupt_depends_blob", f"Invalid depends_on_task_ids in {item.depends_on_blob_ref}.")
        return tuple(sorted({TaskId(dep) for dep in raw_deps}))

    def _enqueue_finalize_obligation(
        self,
        op_id: OperationId,
        *,
        manifest_state: str,
        actor: VerifiedActor,
        updated_at: str,
        mutation_fence: MutationFence | None,
    ) -> OperationId | None:
        if PrincipalCapabilities.ADVANCE_OBLIGATION not in actor.capabilities:
            return None
        self._locks.assert_stack_empty()
        obl_id = _hash_obligation_id(op_id)
        outcome = self._obligations.enqueue_obligation(
            obligation_id=obl_id,
            obligation_kind="submission_finalize",
            target_id=op_id.value,
            tx_id=_hash_tx_id("sub-obl", op_id.value, manifest_state),
            actor=actor,
            phase="finalize",
            cursor={"offset": 0, "manifest_state": manifest_state},
            payload={"operation_id": op_id.value, "manifest_state": manifest_state},
            due_at=updated_at,
            dedup_active_target=False,
            created_at=updated_at,
            mutation_fence=mutation_fence,
        )
        if outcome.status in {"committed", "already_terminal"}:
            return obl_id
        if outcome.record is not None:
            return outcome.record.obligation_id
        raise FailClosedError(
            "submission_finalize_enqueue_failed",
            f"Failed to enqueue submission_finalize for {op_id.value!r}: {outcome.status}",
            reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
        )

    def _mark_group_scope_fences(
        self,
        touches: Sequence[ScopeTouch],
        *,
        tx_id: TxId,
        target_rev: int,
        updated_at: str,
        actor: VerifiedActor,
    ) -> None:
        for touch in touches:
            self._scope_fences.mark_pending_pre_write(
                ScopeTouch(
                    scope_key=touch.scope_key,
                    entity_kind=touch.entity_kind,
                    subject_kind=touch.subject_kind,
                    subject_id=touch.subject_id,
                    min_source_rev=target_rev,
                    op_kind=touch.op_kind,
                    domain_meta_updates=touch.domain_meta_updates,
                ),
                tx_id=tx_id,
                updated_at=updated_at,
                actor=actor,
                bump_on_existing=True,
            )

    def _record_group_pending(
        self,
        manifest: SubmissionManifest,
        *,
        actor: VerifiedActor,
        updated_at: str,
        mutation_fence: MutationFence | None,
    ) -> tuple[int, int, bool, bool] | None:
        """Record ``Group.pending_submission``; return ``(seq_start, seq_end, resolved_live_progress, already_committed)``."""
        assert manifest.target_group is not None
        group_name = manifest.target_group
        op_id = manifest.operation_id
        group_scope = ScopeKey(f"ready:group.{group_name.value}")

        for attempt in range(_MAX_GROUP_CAS_RETRIES):
            pre_group = self._groups.read_group(group_name, ensure_durable=False)
            if pre_group is None and not manifest.create_group:
                raise ConflictError("group_not_found", f"Target group {group_name.value!r} does not exist.")
            if pre_group is not None and pre_group.pending_submission is not None:
                if pre_group.pending_submission.op_id != op_id:
                    return None
                return (
                    pre_group.pending_submission.seq_start,
                    pre_group.pending_submission.seq_end,
                    pre_group.pending_submission.resolved_group_live_progress,
                    False,
                )

            min_group_rev = 1 if pre_group is None else (pre_group.rev.value + 1)
            planned_digest = (
                pre_group.group_epoch_digest
                if pre_group is not None
                else compute_group_epoch_digest(
                    group_name=group_name,
                    dispatch_state="active",
                    dispatch_epoch=0,
                    worker_set_epoch=0,
                    worker_set={},
                    cancellation_barriers=(),
                )
            )
            tx_id = _hash_tx_id("sub-pend", op_id.value, str(attempt))
            if pre_group is None:
                scope_touches = (
                    ScopeTouch(
                        scope_key=_READY_CATALOG_SCOPE,
                        entity_kind="submission",
                        subject_kind=None,
                        subject_id=op_id.value,
                        min_source_rev=1,
                        op_kind="submission_pending",
                    ),
                    ScopeTouch(
                        scope_key=group_scope,
                        entity_kind="submission",
                        subject_kind=None,
                        subject_id=op_id.value,
                        min_source_rev=1,
                        op_kind="submission_pending",
                        domain_meta_updates={"group_epoch_digest": planned_digest.value},
                    ),
                )
            else:
                scope_touches = (
                    ScopeTouch(
                        scope_key=_READY_CATALOG_SCOPE,
                        entity_kind="group",
                        subject_kind=TxSubjectKind.TASK_WORKLOAD_MUTATION,
                        subject_id=group_name.value,
                        min_source_rev=min_group_rev,
                        op_kind="submission_pending",
                    ),
                    ScopeTouch(
                        scope_key=group_scope,
                        entity_kind="group",
                        subject_kind=TxSubjectKind.TASK_WORKLOAD_MUTATION,
                        subject_id=group_name.value,
                        min_source_rev=min_group_rev,
                        op_kind="submission_pending",
                        domain_meta_updates={"group_epoch_digest": planned_digest.value},
                    ),
                )
            retry_needed = False
            recorded_range: list[tuple[int, int, bool]] = []
            already_committed: list[bool] = [False]

            def _action(
                _tx_id: TxId = tx_id,
                _min_rev: int = min_group_rev,
            ) -> tuple[GroupAggregate | None, list[DomainEvent]] | TxCommitResult[GroupAggregate | None]:
                nonlocal retry_needed
                latest_manifest = self._pages.read_manifest(op_id, ensure_durable=True)
                if latest_manifest is None:
                    _fail("submission_manifest_not_found", f"Manifest missing for {op_id.value!r}.")
                if latest_manifest.state == "ABORTED":
                    raise ConflictError("submission_aborted", f"Submission {op_id.value!r} has been aborted.")
                if latest_manifest.state == "COMMITTED":
                    already_committed[0] = True
                    return TxCommitResult(outcome="lost", value=None)

                current = self._groups.read_group(group_name, ensure_durable=True)
                if current is None and not manifest.create_group:
                    raise ConflictError("group_not_found", f"Target group {group_name.value!r} does not exist.")
                if current is not None and current.pending_submission is not None:
                    if current.pending_submission.op_id == op_id:
                        recorded_range.append(
                            (
                                current.pending_submission.seq_start,
                                current.pending_submission.seq_end,
                                current.pending_submission.resolved_group_live_progress,
                            )
                        )
                        return current, []
                    retry_needed = True
                    return TxCommitResult(outcome="lost", value=None)
                if (1 if current is None else current.rev.value + 1) != _min_rev:
                    retry_needed = True
                    return TxCommitResult(outcome="lost", value=None)

                if current is not None and manifest.expected_active_workers is not None:
                    active_set = {m for m, w in current.worker_set.items() if w.state == "active"}
                    if active_set != set(manifest.expected_active_workers):
                        raise ConflictError(
                            "worker_set_mismatch",
                            f"Group {group_name.value!r} active worker set {sorted(active_set)} "
                            f"does not match --workers {sorted(manifest.expected_active_workers)}.",
                        )

                seq_start = 1 if current is None else current.next_seq
                seq_end = seq_start + manifest.total_tasks - 1
                resolved_group_lp = False if current is None else current.observation_policy.effective_live_progress
                if current is None and not manifest.worker_delta:
                    if manifest.expected_active_workers is not None:
                        pending_worker_delta: Mapping[str, Mapping[str, Any]] = {
                            m: {"scheduling_role": "primary", "gpu_limit_gpus": None}
                            for m in manifest.expected_active_workers
                        }
                    else:
                        orig_machine = (
                            str(manifest.actor["machine_name"])
                            if isinstance(manifest.actor, Mapping) and manifest.actor.get("machine_name")
                            else actor.machine_name.value
                        )
                        pending_worker_delta = {orig_machine: {"scheduling_role": "primary", "gpu_limit_gpus": None}}
                else:
                    if current is not None and manifest.worker_delta:
                        _apply_worker_delta(current.worker_set, manifest.worker_delta)
                        pending_worker_delta = {
                            m: spec for m, spec in manifest.worker_delta.items() if m not in current.worker_set
                        }
                    else:
                        pending_worker_delta = manifest.worker_delta

                active_set = (
                    set() if current is None else {m for m, w in current.worker_set.items() if w.state == "active"}
                )
                if current is None and not manifest.worker_delta:
                    effective_active = set(pending_worker_delta)
                else:
                    effective_active = active_set | {
                        m for m in manifest.worker_delta if current is None or m not in current.worker_set
                    }
                for item in self._pages.iter_plan_items(manifest, ensure_durable=True):
                    if item.placement.mode is PlacementMode.GROUP:
                        if not effective_active:
                            raise ConflictError(
                                "no_claimable_group_workers",
                                f"Group {group_name.value!r} has no active claimable workers.",
                            )
                    else:
                        for m in item.placement.machines:
                            if m.value not in effective_active:
                                raise ConflictError(
                                    "placement_machine_not_in_group",
                                    f"Machine {m.value!r} is not an active worker of group {group_name.value!r}.",
                                )
                pending_ref = PendingSubmissionRef(
                    op_id=op_id,
                    seq_start=seq_start,
                    seq_end=seq_end,
                    plan_root_digest=manifest.plan_root_digest,
                    worker_delta=pending_worker_delta,
                    created_group=current is None,
                    resolved_group_live_progress=resolved_group_lp,
                )
                payload = self._groups.prepare_group_write(
                    group_name=group_name,
                    tx_id=_tx_id,
                    dispatch_state="active" if current is None else current.dispatch_state,
                    dispatch_epoch=0 if current is None else current.dispatch_epoch,
                    worker_set_epoch=0 if current is None else current.worker_set_epoch,
                    next_seq=seq_end + 1,
                    pending_submission=pending_ref,
                    member_intervals_hot=() if current is None else current.member_intervals_hot,
                    intervals_root=None if current is None else current.intervals_root,
                    worker_set={} if current is None else current.worker_set,
                    cancellation_barriers=() if current is None else current.cancellation_barriers,
                    completed_high_watermark=0 if current is None else current.completed_high_watermark,
                    observation_policy=None if current is None else current.observation_policy,
                    priority=GroupPriority.NORMAL if current is None else current.priority,
                    updated_at=updated_at,
                    actor=actor,
                    mutation_fence=mutation_fence,
                )
                cell = self._groups.cell(group_name)
                expected_rev = 0 if current is None else current.rev.value
                target_rev = expected_rev + 1
                self._mark_group_scope_fences(
                    scope_touches,
                    tx_id=_tx_id,
                    target_rev=target_rev,
                    updated_at=updated_at,
                    actor=actor,
                )
                outcome = cell.cas_publish(
                    expected_rev,
                    payload,
                    tx_id=_tx_id.value,
                    commit_nonce=secrets.token_hex(16),
                    causal_chain_verifier=lambda head_rev, _tx, nonce: cell.verify_hash_chain_membership(
                        head_rev, target_rev, nonce
                    ),
                    expected_incarnation=None if current is None else current.cell_incarnation.value,
                )
                if isinstance(outcome, Lost):
                    retry_needed = True
                    return TxCommitResult(outcome="lost", value=None)
                if isinstance(outcome, Unknown):
                    _fail(
                        "group_pending_cas_unknown", f"Group CAS unknown: {outcome}", ProjectReasonCode.TX_INDETERMINATE
                    )
                saved = self._groups.read_group(group_name, ensure_durable=True)
                assert saved is not None
                recorded_range.append((seq_start, seq_end, resolved_group_lp))
                return saved, [
                    GroupUpdatedEvent(
                        group_name=saved.name,
                        group_rev=saved.rev,
                        group_epoch_digest=saved.group_epoch_digest,
                        tx_id=_tx_id,
                    )
                ]

            self._project_tx.run_locked_tx(
                locks=(
                    LockSpec(self._locks.group_key(group_name), mode="exclusive"),
                    LockSpec(self._locks.scope_key(_READY_CATALOG_SCOPE), mode="exclusive"),
                    LockSpec(self._locks.scope_key(group_scope), mode="exclusive"),
                ),
                scope_touches=(),
                tx_id=tx_id,
                action=_action,
                actor=actor,
                updated_at=updated_at,
                mutation_fence=mutation_fence,
            )
            if already_committed[0]:
                return (0, 0, False, True)
            if not retry_needed and recorded_range:
                seq_start, seq_end, resolved_group_lp = recorded_range[0]
                return (seq_start, seq_end, resolved_group_lp, False)
            if retry_needed:
                recheck = self._groups.read_group(group_name, ensure_durable=True)
                if recheck is not None and recheck.pending_submission is not None:
                    if recheck.pending_submission.op_id != op_id:
                        return None
                    return (
                        recheck.pending_submission.seq_start,
                        recheck.pending_submission.seq_end,
                        recheck.pending_submission.resolved_group_live_progress,
                        False,
                    )

        raise ConflictError(
            "group_pending_cas_conflict", f"Exceeded retries recording pending_submission on {group_name.value!r}."
        )

    def _materialize_committed_group(
        self,
        manifest: SubmissionManifest,
        *,
        actor: VerifiedActor,
        updated_at: str,
        mutation_fence: MutationFence | None,
    ) -> tuple[GroupAggregate | None, tuple[DomainEvent, ...]]:
        """Idempotently materialize a ``COMMITTED`` submission into ``Group.member_intervals``."""
        if manifest.target_group is None:
            return None, ()
        group_name = manifest.target_group
        op_id = manifest.operation_id
        group_scope = ScopeKey(f"ready:group.{group_name.value}")

        for attempt in range(_MAX_GROUP_CAS_RETRIES):
            pre_group = self._groups.read_group(group_name, ensure_durable=True)
            if pre_group is None:
                if not manifest.create_group or manifest.group_seq_range is None:
                    _fail(
                        "group_missing_after_commit", f"Committed submission {op_id.value!r} references missing group."
                    )
                pending_matches = True
                seq_start = manifest.group_seq_range["seq_start"]
                seq_end = manifest.group_seq_range["seq_end"]
                base_workers: Mapping[str, GroupWorkerEntry] = {}
                base_worker_epoch = 0
                base_dispatch_state = "active"
                base_dispatch_epoch = 0
                base_barriers: tuple[Any, ...] = ()
                base_priority = GroupPriority.NORMAL
                min_group_rev = 1
            else:
                pending_ref = pre_group.pending_submission
                pending_matches = pending_ref is not None and pending_ref.op_id == op_id
                if not pending_matches:
                    return pre_group, ()
                assert pending_ref is not None
                seq_start = pending_ref.seq_start
                seq_end = pending_ref.seq_end
                base_workers = pre_group.worker_set
                base_worker_epoch = pre_group.worker_set_epoch
                base_dispatch_state = pre_group.dispatch_state
                base_dispatch_epoch = pre_group.dispatch_epoch
                base_barriers = pre_group.cancellation_barriers
                base_priority = pre_group.priority
                min_group_rev = pre_group.rev.value + 1

            eff_mat_delta = (
                pending_ref.worker_delta
                if pre_group is not None and pre_group.pending_submission is not None
                else manifest.worker_delta
            )
            projected_workers, workers_changed = _apply_worker_delta(
                base_workers, eff_mat_delta, allow_non_active_existing=True
            )
            projected_worker_epoch = base_worker_epoch + (1 if workers_changed else 0)
            projected_digest = compute_group_epoch_digest(
                group_name=group_name,
                dispatch_state=base_dispatch_state,  # type: ignore[arg-type]
                dispatch_epoch=base_dispatch_epoch,
                worker_set_epoch=projected_worker_epoch,
                worker_set=projected_workers,
                cancellation_barriers=base_barriers,
                priority=base_priority,
            )
            tx_id = _hash_tx_id("sub-mat", op_id.value, str(attempt))
            scope_touches = (
                ScopeTouch(
                    scope_key=_READY_CATALOG_SCOPE,
                    entity_kind="group",
                    subject_kind=TxSubjectKind.TASK_WORKLOAD_MUTATION,
                    subject_id=group_name.value,
                    min_source_rev=min_group_rev,
                    op_kind="submission_materialize",
                ),
                ScopeTouch(
                    scope_key=group_scope,
                    entity_kind="group",
                    subject_kind=TxSubjectKind.TASK_WORKLOAD_MUTATION,
                    subject_id=group_name.value,
                    min_source_rev=min_group_rev,
                    op_kind="submission_materialize",
                    domain_meta_updates={"group_epoch_digest": projected_digest.value},
                ),
            )
            retry_needed = False

            def _action(
                _tx_id: TxId = tx_id,
                _min_rev: int = min_group_rev,
                _expected_digest: Digest = projected_digest,
            ) -> tuple[GroupAggregate, list[DomainEvent]] | TxCommitResult[GroupAggregate]:
                nonlocal retry_needed
                current = self._groups.read_group(group_name, ensure_durable=True)
                if current is not None and (
                    current.pending_submission is None or current.pending_submission.op_id != op_id
                ):
                    return current, []
                if (1 if current is None else current.rev.value + 1) != _min_rev:
                    retry_needed = True
                    return TxCommitResult(outcome="lost", value=None)
                if current is None and not manifest.create_group:
                    _fail(
                        "group_missing_after_commit", f"Committed submission {op_id.value!r} references missing group."
                    )

                eff_seq_start = (
                    current.pending_submission.seq_start
                    if current is not None and current.pending_submission is not None
                    else seq_start
                )
                eff_seq_end = (
                    current.pending_submission.seq_end
                    if current is not None and current.pending_submission is not None
                    else seq_end
                )
                eff_delta = (
                    current.pending_submission.worker_delta
                    if current is not None and current.pending_submission is not None
                    else manifest.worker_delta
                )
                next_workers, changed = _apply_worker_delta(
                    {} if current is None else current.worker_set,
                    eff_delta,
                    allow_non_active_existing=True,
                )
                next_worker_epoch = (0 if current is None else current.worker_set_epoch) + (1 if changed else 0)
                cand_digest = compute_group_epoch_digest(
                    group_name=group_name,
                    dispatch_state="active" if current is None else current.dispatch_state,
                    dispatch_epoch=0 if current is None else current.dispatch_epoch,
                    worker_set_epoch=next_worker_epoch,
                    worker_set=next_workers,
                    cancellation_barriers=() if current is None else current.cancellation_barriers,
                    priority=GroupPriority.NORMAL if current is None else current.priority,
                )
                if cand_digest != _expected_digest:
                    retry_needed = True
                    return TxCommitResult(outcome="lost", value=None)

                interval = GroupMemberInterval(
                    seq_start=eff_seq_start,
                    seq_end=eff_seq_end,
                    op_id=op_id,
                    page_count=max(1, manifest.page_count),
                    plan_root_digest=manifest.plan_root_digest,
                )
                existing_intervals = (
                    self._groups.iter_member_intervals(current, ensure_durable=True) if current is not None else ()
                )
                already_has_interval = any(iv.op_id == op_id for iv in existing_intervals)
                hot_intervals = () if current is None else current.member_intervals_hot
                if not already_has_interval:
                    hot_intervals = (*hot_intervals, interval)
                next_seq = max(1 if current is None else current.next_seq, eff_seq_end + 1)

                payload = self._groups.prepare_group_write(
                    group_name=group_name,
                    tx_id=_tx_id,
                    dispatch_state="active" if current is None else current.dispatch_state,
                    dispatch_epoch=0 if current is None else current.dispatch_epoch,
                    worker_set_epoch=next_worker_epoch,
                    next_seq=next_seq,
                    pending_submission=None,
                    member_intervals_hot=hot_intervals,
                    intervals_root=None if current is None else current.intervals_root,
                    worker_set=next_workers,
                    cancellation_barriers=() if current is None else current.cancellation_barriers,
                    completed_high_watermark=0 if current is None else current.completed_high_watermark,
                    observation_policy=None if current is None else current.observation_policy,
                    priority=GroupPriority.NORMAL if current is None else current.priority,
                    updated_at=updated_at,
                    actor=actor,
                    mutation_fence=mutation_fence,
                )
                cell = self._groups.cell(group_name)
                expected_rev = 0 if current is None else current.rev.value
                target_rev = expected_rev + 1
                self._mark_group_scope_fences(
                    scope_touches,
                    tx_id=_tx_id,
                    target_rev=target_rev,
                    updated_at=updated_at,
                    actor=actor,
                )
                outcome = cell.cas_publish(
                    expected_rev,
                    payload,
                    tx_id=_tx_id.value,
                    commit_nonce=secrets.token_hex(16),
                    causal_chain_verifier=lambda head_rev, _tx, nonce: cell.verify_hash_chain_membership(
                        head_rev, target_rev, nonce
                    ),
                    expected_incarnation=None if current is None else current.cell_incarnation.value,
                )
                if isinstance(outcome, Lost):
                    retry_needed = True
                    return TxCommitResult(outcome="lost", value=None)
                if isinstance(outcome, Unknown):
                    _fail(
                        "group_materialize_cas_unknown",
                        f"Group CAS unknown: {outcome}",
                        ProjectReasonCode.TX_INDETERMINATE,
                    )
                saved = self._groups.read_group(group_name, ensure_durable=True)
                assert saved is not None
                event = GroupUpdatedEvent(
                    group_name=saved.name,
                    group_rev=saved.rev,
                    group_epoch_digest=saved.group_epoch_digest,
                    tx_id=_tx_id,
                )
                return saved, [event]

            res = self._project_tx.run_locked_tx(
                locks=(
                    LockSpec(self._locks.group_key(group_name), mode="exclusive"),
                    LockSpec(self._locks.scope_key(_READY_CATALOG_SCOPE), mode="exclusive"),
                    LockSpec(self._locks.scope_key(group_scope), mode="exclusive"),
                ),
                scope_touches=(),
                tx_id=tx_id,
                action=_action,
                actor=actor,
                updated_at=updated_at,
                mutation_fence=mutation_fence,
            )
            if not retry_needed:
                return res.value, res.events

        raise ConflictError("group_materialize_cas_conflict", f"Exceeded retries materializing {op_id.value!r}.")

    def _clear_group_pending_if_matching(
        self,
        group_name: GroupName,
        op_id: OperationId,
        *,
        actor: VerifiedActor,
        updated_at: str,
        mutation_fence: MutationFence | None,
    ) -> tuple[bool, GroupAggregate | None]:
        for attempt in range(_MAX_GROUP_CAS_RETRIES):
            pre_group = self._groups.read_group(group_name, ensure_durable=True)
            if pre_group is None:
                return False, None
            if pre_group.pending_submission is None or pre_group.pending_submission.op_id != op_id:
                return False, pre_group

            tx_id = _hash_tx_id("sub-clr", op_id.value, str(attempt))
            min_group_rev = pre_group.rev.value + 1
            scope_touches = (
                ScopeTouch(
                    scope_key=_READY_CATALOG_SCOPE,
                    entity_kind="group",
                    subject_kind=TxSubjectKind.TASK_WORKLOAD_MUTATION,
                    subject_id=group_name.value,
                    min_source_rev=min_group_rev,
                    op_kind="submission_abort_clear",
                ),
                ScopeTouch(
                    scope_key=ScopeKey(f"ready:group.{group_name.value}"),
                    entity_kind="group",
                    subject_kind=TxSubjectKind.TASK_WORKLOAD_MUTATION,
                    subject_id=group_name.value,
                    min_source_rev=min_group_rev,
                    op_kind="submission_abort_clear",
                    domain_meta_updates={"group_epoch_digest": pre_group.group_epoch_digest.value},
                ),
            )
            retry_needed = False
            cleared_flag: list[bool] = [False]

            def _action(
                _tx_id: TxId = tx_id,
                _min_rev: int = min_group_rev,
            ) -> tuple[GroupAggregate, list[DomainEvent]] | TxCommitResult[GroupAggregate]:
                nonlocal retry_needed
                current = self._groups.read_group(group_name, ensure_durable=True)
                if current is None:
                    return TxCommitResult(outcome="lost", value=None)
                if current.pending_submission is None or current.pending_submission.op_id != op_id:
                    return current, []
                if (current.rev.value + 1) != _min_rev:
                    retry_needed = True
                    return TxCommitResult(outcome="lost", value=None)
                pending_ref = current.pending_submission
                target_rev = current.rev.value + 1
                is_provisional_delete = (
                    pending_ref.created_group
                    and current.rev == Revision(1)
                    and current.cell_incarnation == pre_group.cell_incarnation
                    and not current.worker_set
                    and not current.member_intervals_hot
                    and current.intervals_root is None
                    and pending_ref.seq_start == 1
                    and current.next_seq == pending_ref.seq_end + 1
                    and current.completed_high_watermark == 0
                    and not current.cancellation_barriers
                    and current.worker_set_epoch == 0
                    and current.dispatch_epoch == 0
                )
                if is_provisional_delete:
                    effective_touches = (
                        ScopeTouch(
                            scope_key=_READY_CATALOG_SCOPE,
                            entity_kind="submission",
                            subject_kind=None,
                            subject_id=op_id.value,
                            min_source_rev=1,
                            op_kind="submission_abort_clear",
                        ),
                        ScopeTouch(
                            scope_key=ScopeKey(f"ready:group.{group_name.value}"),
                            entity_kind="submission",
                            subject_kind=None,
                            subject_id=op_id.value,
                            min_source_rev=1,
                            op_kind="submission_abort_clear",
                            domain_meta_updates={"group_epoch_digest": current.group_epoch_digest.value},
                        ),
                    )
                    self._mark_group_scope_fences(
                        effective_touches,
                        tx_id=_tx_id,
                        target_rev=1,
                        updated_at=updated_at,
                        actor=actor,
                    )
                else:
                    self._mark_group_scope_fences(
                        scope_touches,
                        tx_id=_tx_id,
                        target_rev=target_rev,
                        updated_at=updated_at,
                        actor=actor,
                    )
                cell = self._groups.cell(group_name)
                if is_provisional_delete:
                    group_dir = self._layout.group_dir(group_name)
                    ver_name = f"v{current.rev.value:010d}.json"
                    try:
                        with fenced_mutations(mutation_fence):
                            with open_directory_nofollow(group_dir) as dir_fd:
                                try:
                                    ver_stat = os.lstat(ver_name, dir_fd=dir_fd)
                                except FileNotFoundError:
                                    ver_stat = None
                                if ver_stat is not None:
                                    if not stat.S_ISREG(ver_stat.st_mode):
                                        _fail(
                                            "group_provisional_file_not_regular",
                                            f"Provisional group version entry {ver_name!r} is not a regular file.",
                                        )
                                    check_mutation_fence(group_dir / ver_name)
                                    os.unlink(ver_name, dir_fd=dir_fd)
                                    os.fsync(dir_fd)
                            try:
                                check_mutation_fence(group_dir)
                                os.rmdir(group_dir)
                            except OSError:
                                pass
                    except FileNotFoundError:
                        pass
                    cleared_flag[0] = True
                    return None, []
                restored_next_seq = (
                    pending_ref.seq_start if current.next_seq == pending_ref.seq_end + 1 else current.next_seq
                )
                payload = self._groups.prepare_group_write(
                    group_name=group_name,
                    tx_id=_tx_id,
                    dispatch_state=current.dispatch_state,
                    dispatch_epoch=current.dispatch_epoch,
                    worker_set_epoch=current.worker_set_epoch,
                    next_seq=restored_next_seq,
                    pending_submission=None,
                    member_intervals_hot=current.member_intervals_hot,
                    intervals_root=current.intervals_root,
                    worker_set=current.worker_set,
                    cancellation_barriers=current.cancellation_barriers,
                    completed_high_watermark=current.completed_high_watermark,
                    observation_policy=current.observation_policy,
                    priority=current.priority,
                    updated_at=updated_at,
                    actor=actor,
                    mutation_fence=mutation_fence,
                )
                outcome = cell.cas_publish(
                    current.rev.value,
                    payload,
                    tx_id=_tx_id.value,
                    commit_nonce=secrets.token_hex(16),
                    causal_chain_verifier=lambda head_rev, _tx, nonce: cell.verify_hash_chain_membership(
                        head_rev, target_rev, nonce
                    ),
                    expected_incarnation=current.cell_incarnation.value,
                )
                if isinstance(outcome, Lost):
                    retry_needed = True
                    return TxCommitResult(outcome="lost", value=None)
                if isinstance(outcome, Unknown):
                    _fail(
                        "group_clear_pending_cas_unknown",
                        f"Group CAS unknown: {outcome}",
                        ProjectReasonCode.TX_INDETERMINATE,
                    )
                saved = self._groups.read_group(group_name, ensure_durable=True)
                assert saved is not None
                cleared_flag[0] = True
                return saved, [
                    GroupUpdatedEvent(
                        group_name=saved.name,
                        group_rev=saved.rev,
                        group_epoch_digest=saved.group_epoch_digest,
                        tx_id=_tx_id,
                    )
                ]

            res = self._project_tx.run_locked_tx(
                locks=(
                    LockSpec(self._locks.group_key(group_name), mode="exclusive"),
                    LockSpec(self._locks.scope_key(_READY_CATALOG_SCOPE), mode="exclusive"),
                    LockSpec(self._locks.scope_key(ScopeKey(f"ready:group.{group_name.value}")), mode="exclusive"),
                ),
                scope_touches=(),
                tx_id=tx_id,
                action=_action,
                actor=actor,
                updated_at=updated_at,
                mutation_fence=mutation_fence,
            )
            if not retry_needed:
                return cleared_flag[0], res.value

        raise ConflictError(
            "group_clear_pending_cas_conflict", f"Exceeded retries clearing pending_submission on {group_name.value!r}."
        )

    def _create_draft_task(
        self,
        manifest: SubmissionManifest,
        item: SubmissionTaskPlanItem,
        *,
        queue_rank: int,
        group_seq: int | None,
        resolved_group_live_progress: bool | None = None,
        actor: VerifiedActor,
        updated_at: str,
        mutation_fence: MutationFence | None,
    ) -> TaskAggregate:
        op_id = manifest.operation_id
        tx_id = _hash_tx_id("sub-task", op_id.value, item.task_id.value)
        commit_nonce = secrets.token_hex(16)
        input_digest = _task_item_input_digest(op_id, item, queue_rank, group_seq)
        decision = TxDecisionRecord(
            tx_id=tx_id,
            subject_kind=TxSubjectKind.TASK_WORKLOAD_MUTATION,
            op_kind="submission_create",
            outcome="committed",
            commit_nonce=commit_nonce,
            input_digest=input_digest,
            rev=1,
            summary={"submission_op_id": op_id.value},
        )
        scope_touches = _task_scope_touches(
            item,
            target_group=manifest.target_group,
            min_source_rev=1,
            op_kind="submission_create",
            submission_op_id=op_id,
        )
        extra_locks: tuple[LockSpec, ...] = (
            (LockSpec(self._locks.group_key(manifest.target_group), mode="exclusive"),)
            if manifest.target_group is not None
            else ()
        )

        def _build(current: TaskAggregate | None) -> tuple[TaskAggregate, Callable[[], None], Sequence[DomainEvent]]:
            # Revalidate authoritative manifest (and Group.pending_submission if PREPARED) under 10(SH)->[40(EX)]->50(EX).
            self._validate_manifest_and_group_locked(
                op_id,
                manifest.target_group,
                ensure_group_pending=True,
            )
            if self._tasks.has_tombstone(item.task_id):
                raise ConflictError("task_id_tombstoned", f"Task ID {item.task_id.value!r} was permanently cleaned.")
            if current is not None:
                if current.submission_op_id == op_id:
                    raise ConflictError("draft_task_already_exists", f"Draft task {item.task_id.value!r} exists.")
                raise ConflictError("task_already_exists", f"Task {item.task_id.value!r} already exists.")
            spec_payload = (
                self._blobs.read_json(item.spec_ref.blob_ref)
                if item.spec_ref.blob_ref is not None
                else item.spec_ref.inline_spec
            )
            raw_lp = spec_payload.get("live_progress", False) if isinstance(spec_payload, Mapping) else False
            if raw_lp is None:
                if resolved_group_live_progress is not None:
                    frozen_live_progress = require_strict_bool(
                        resolved_group_live_progress, "resolved_group_live_progress"
                    )
                elif manifest.resolved_group_live_progress is not None:
                    frozen_live_progress = require_strict_bool(
                        manifest.resolved_group_live_progress, "manifest.resolved_group_live_progress"
                    )
                elif manifest.target_group is not None:
                    current_group = self._groups.read_group(manifest.target_group, ensure_durable=True)
                    if (
                        current_group is not None
                        and current_group.pending_submission is not None
                        and current_group.pending_submission.op_id == op_id
                    ):
                        frozen_live_progress = current_group.pending_submission.resolved_group_live_progress
                    elif current_group is not None:
                        frozen_live_progress = current_group.observation_policy.effective_live_progress
                    else:
                        frozen_live_progress = False
                else:
                    frozen_live_progress = False
            else:
                frozen_live_progress = require_strict_bool(raw_lp, "spec.live_progress")
            base = TaskAggregate(
                task_id=item.task_id,
                name=item.name,
                created_at=updated_at,
                updated_at=updated_at,
                phase="queued",
                phase_changed_at=updated_at,
                spec_ref=item.spec_ref,
                placement=item.placement,
                scheduling=TaskSchedulingState(queue_rank=queue_rank, expedited=item.expedited),
                actor=TaskActor.from_verified(actor),
                submission_op_id=op_id,
                group_name=manifest.target_group,
                group_seq=group_seq,
                depends_on_task_ids=item.depends_on_task_ids,
                depends_on_blob_ref=item.depends_on_blob_ref,
                dependency_graph_rev=0,
                live_progress=frozen_live_progress,
            )
            bounded, pre_commit = self._tasks.prepare_overflows(
                base,
                tx_id=tx_id,
                add_decisions=(decision,),
                updated_at=updated_at,
            )
            return bounded, pre_commit, ()

        try:
            pub = self._tasks.publish_task_via_tx(
                self._project_tx,
                item.task_id,
                expected_rev=ExpectedRevision(Revision(0)),
                tx_id=tx_id,
                build_update=_build,
                scope_touches=scope_touches,
                extra_locks=extra_locks,
                actor=actor,
                updated_at=updated_at,
                commit_nonce=Nonce(commit_nonce),
                mutation_fence=mutation_fence,
                expected_subject_kind=TxSubjectKind.TASK_WORKLOAD_MUTATION,
                expected_input_digest=input_digest,
            )
        except ConflictError as exc:
            if exc.code == "draft_task_already_exists":
                self._validate_manifest_and_group_locked(
                    op_id,
                    manifest.target_group,
                    ensure_group_pending=True,
                )
                existing = self._tasks.read_task(item.task_id, ensure_durable=True)
                if existing is not None and existing.submission_op_id == op_id:
                    return existing
            raise

        if pub.outcome in {"won", "replayed"} and pub.task is not None:
            if pub.outcome == "replayed":
                self._validate_manifest_and_group_locked(
                    op_id,
                    manifest.target_group,
                    ensure_group_pending=True,
                )
            return pub.task
        if pub.outcome == "lost":
            self._validate_manifest_and_group_locked(
                op_id,
                manifest.target_group,
                ensure_group_pending=True,
            )
            existing = self._tasks.read_task(item.task_id, ensure_durable=True)
            if existing is not None and existing.submission_op_id == op_id:
                return existing
            raise ConflictError("task_already_exists", f"Task {item.task_id.value!r} already exists.")
        _fail(
            "submission_task_cas_unknown",
            f"Draft task CAS unknown for {item.task_id.value!r}: {pub.unknown_reason}",
            ProjectReasonCode.TX_INDETERMINATE,
        )

    def _mark_delete_scope_fences(
        self,
        touches: Sequence[ScopeTouch],
        *,
        tx_id: TxId,
        updated_at: str,
        actor: VerifiedActor,
    ) -> None:
        for touch in touches:
            self._scope_fences.mark_pending_pre_write(
                touch,
                tx_id=tx_id,
                updated_at=updated_at,
                actor=actor,
                bump_on_existing=True,
            )

    def _delete_draft_task(
        self,
        op_id: OperationId,
        item: SubmissionTaskPlanItem,
        *,
        target_group: GroupName | None,
        actor: VerifiedActor,
        updated_at: str,
        mutation_fence: MutationFence | None,
    ) -> bool:
        if self._tasks.has_tombstone(item.task_id):
            return False
        target_shard = f"{dependency_shard_index(item.task_id):02x}"
        has_planned_deps = bool(item.depends_on_task_ids or item.depends_on_blob_ref is not None)

        for _attempt in range(3):
            tx_id = _hash_tx_id("sub-del", op_id.value, item.task_id.value, str(_attempt))
            pre_task = self._tasks.read_task(item.task_id, ensure_durable=True)
            pre_graph = self._dep_graph.read_dependency_graph(ensure_durable=False)
            pre_old_deps: tuple[TaskId, ...] = ()
            if target_shard in pre_graph.edge_shards:
                pre_old_deps = self._dep_graph.read_shard_edges(
                    pre_graph.edge_shards[target_shard], ensure_durable=False
                ).get(item.task_id.value, ())
            include_dep_lock = has_planned_deps or bool(pre_old_deps)

            locks_list: list[LockSpec] = []
            if include_dep_lock:
                locks_list.append(LockSpec(self._locks.dependency_graph_key(), mode="exclusive"))
            if target_group is not None:
                locks_list.append(LockSpec(self._locks.group_key(target_group), mode="exclusive"))
            locks_list.append(LockSpec(self._locks.task_key(item.task_id), mode="exclusive"))
            locks = tuple(locks_list)

            owns_pre_task = pre_task is not None and pre_task.submission_op_id == op_id
            scope_list: list[ScopeTouch] = []
            pre_covered_deps: frozenset[TaskId] = frozenset(pre_old_deps)
            planned_dep_scope_keys: tuple[ScopeKey, ...] = ()
            has_dep_scopes = False
            if owns_pre_task:
                min_rev = 1 if pre_task.rev is None else pre_task.rev.value
                scope_list.extend(
                    _task_scope_touches(
                        item,
                        target_group=target_group,
                        min_source_rev=min_rev,
                        op_kind="submission_abort_cleanup",
                        permanent_delete=True,
                        submission_op_id=op_id,
                    )
                )
                if include_dep_lock and pre_old_deps:
                    has_dep_scopes = True
                    affected_shards = sorted(
                        {target_shard, *(f"{dependency_shard_index(dep):02x}" for dep in pre_old_deps)}
                    )
                    planned_dep_scope_keys = (
                        _DEP_GRAPH_SCOPE,
                        *(ScopeKey(f"dep:{shard}") for shard in affected_shards),
                    )
            planned_dep_scope_set = frozenset(planned_dep_scope_keys)
            scope_touches = tuple(scope_list)
            deleted_flag: list[bool] = [False]
            replan_needed: list[bool] = [False]
            scopes_marked: list[bool] = [False]

            def _remove_action(
                _owns_pre_task: bool = owns_pre_task,
                _include_dep_lock: bool = include_dep_lock,
                _has_dep_scopes: bool = has_dep_scopes,
                _pre_covered_deps: frozenset[TaskId] = pre_covered_deps,
                _planned_dep_scope_set: frozenset[ScopeKey] = planned_dep_scope_set,
            ) -> tuple[bool, list[DomainEvent]] | TxCommitResult[bool]:
                if self._tasks.has_tombstone(item.task_id):
                    return False, []
                # Verify Task ownership under ordered 10(SH)->[30(EX)]->[40(EX)]->50(EX) BEFORE touching edges or dirs.
                current = self._tasks.read_task(item.task_id, ensure_durable=True)
                if current is None or current.submission_op_id != op_id:
                    return False, []
                if not _owns_pre_task:
                    replan_needed[0] = True
                    return TxCommitResult(outcome="lost", value=None)
                if (
                    current.active_claim is not None
                    or current.current_attempt is not None
                    or current.detached_live_attempts.total_live_count > 0
                ):
                    _fail(
                        "draft_task_has_execution_state",
                        f"Refusing to delete aborted draft task {item.task_id.value!r} with live execution state.",
                    )

                events: list[DomainEvent] = []
                if _include_dep_lock:
                    graph = self._dep_graph.read_dependency_graph(ensure_durable=True)
                    current_deps: tuple[TaskId, ...] = ()
                    if target_shard in graph.edge_shards:
                        current_deps = self._dep_graph.read_shard_edges(
                            graph.edge_shards[target_shard], ensure_durable=True
                        ).get(item.task_id.value, ())
                    if current_deps:
                        if not _has_dep_scopes or not set(current_deps).issubset(_pre_covered_deps):
                            replan_needed[0] = True
                            return TxCommitResult(outcome="lost", value=None)
                        dep_tx_id = _hash_tx_id("sub-rmdep", op_id.value, item.task_id.value)

                        def _mark_dep_before_write(
                            new_graph_rev: int,
                            live_shards: tuple[str, ...],
                            _dep_tx_id: TxId = dep_tx_id,
                            _planned_set: frozenset[ScopeKey] = _planned_dep_scope_set,
                        ) -> None:
                            dep_touches = (
                                ScopeTouch(
                                    scope_key=_DEP_GRAPH_SCOPE,
                                    entity_kind="dependency",
                                    subject_id="dependency-graph",
                                    min_source_rev=new_graph_rev,
                                    expected_graph_rev=new_graph_rev,
                                    op_kind="submission_abort_remove_edges",
                                ),
                                *(
                                    ScopeTouch(
                                        scope_key=ScopeKey(f"dep:{shard}"),
                                        entity_kind="dependency",
                                        subject_id=f"dep:{shard}",
                                        min_source_rev=new_graph_rev,
                                        expected_graph_rev=new_graph_rev,
                                        op_kind="submission_abort_remove_edges",
                                    )
                                    for shard in live_shards
                                ),
                            )
                            if not all(touch.scope_key in _planned_set for touch in dep_touches):
                                raise ConflictError(
                                    "dependency_graph_cas_conflict",
                                    f"Concurrent dependency-graph shard change while removing edges for {item.task_id.value!r}.",
                                )
                            self._mark_delete_scope_fences(
                                dep_touches,
                                tx_id=_dep_tx_id,
                                updated_at=updated_at,
                                actor=actor,
                            )

                        _snap, dep_event = self._dep_graph.remove_task_edges_locked(
                            item.task_id,
                            tx_id=dep_tx_id,
                            op_kind="submission_abort_remove_edges",
                            updated_at=updated_at,
                            mutation_fence=mutation_fence,
                            _before_write=_mark_dep_before_write,
                        )
                        if dep_event is not None:
                            events.append(dep_event)
                else:
                    graph_check = self._dep_graph.read_dependency_graph(ensure_durable=True)
                    if target_shard in graph_check.edge_shards and (
                        item.task_id.value
                        in self._dep_graph.read_shard_edges(graph_check.edge_shards[target_shard], ensure_durable=True)
                    ):
                        replan_needed[0] = True
                        return TxCommitResult(outcome="lost", value=None)

                task_dir = self._layout.task_dir(item.task_id)
                if task_dir.parent != self._layout.tasks_dir:
                    _fail("unsafe_task_dir", f"Task dir escapes tasks/: {task_dir}")
                check_io_boundary(task_dir)
                check_mutation_fence(task_dir)
                try:
                    st = os.lstat(task_dir)
                except FileNotFoundError:
                    return False, events
                if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
                    _fail("unsafe_task_dir", f"Task path is not a regular directory: {task_dir}")
                if not scopes_marked[0]:
                    self._mark_delete_scope_fences(scope_touches, tx_id=tx_id, updated_at=updated_at, actor=actor)
                    scopes_marked[0] = True
                shutil.rmtree(task_dir)
                self._storage.fsync_directory(self._layout.tasks_dir)
                deleted_flag[0] = True
                return True, events

            seen_delete_paths = {spec.key.canonical_path for spec in locks}
            delete_scope_locks: list[LockSpec] = []
            for scope_key in (*(touch.scope_key for touch in scope_touches), *planned_dep_scope_keys):
                sk_lock = LockSpec(self._locks.scope_key(scope_key), mode="exclusive")
                if sk_lock.key.canonical_path not in seen_delete_paths:
                    seen_delete_paths.add(sk_lock.key.canonical_path)
                    delete_scope_locks.append(sk_lock)
            self._project_tx.run_locked_tx(
                locks=(*locks, *delete_scope_locks),
                scope_touches=(),
                tx_id=tx_id,
                action=_remove_action,
                actor=actor,
                updated_at=updated_at,
                mutation_fence=mutation_fence,
            )
            if not replan_needed[0]:
                return deleted_flag[0]
        return False

    def _ensure_committed_tasks(
        self,
        manifest: SubmissionManifest,
        *,
        actor: VerifiedActor,
        updated_at: str,
        mutation_fence: MutationFence | None,
    ) -> tuple[TaskAggregate, ...]:
        items = tuple(self._pages.iter_plan_items(manifest, ensure_durable=True))
        if not items:
            return ()
        tasks_out: list[TaskAggregate] = []
        for item in items:
            if self._tasks.has_tombstone(item.task_id):
                continue
            existing = self._tasks.read_task(item.task_id, ensure_durable=True)
            if existing is not None:
                if existing.submission_op_id == manifest.operation_id:
                    tasks_out.append(existing)
                    continue
                raise ConflictError("task_already_exists", f"Task {item.task_id.value!r} owned by another submission.")
            if manifest.allocated_rank_range is None:
                _fail(
                    "missing_allocated_rank_range",
                    f"Committed manifest {manifest.operation_id.value!r} lacks allocated_rank_range for task creation.",
                )
            queue_rank = manifest.allocated_rank_range["start"] + item.rank_offset
            group_seq: int | None = None
            if manifest.target_group is not None:
                if manifest.group_seq_range is None or item.group_seq_offset is None:
                    _fail(
                        "missing_group_seq_range",
                        f"Committed grouped manifest {manifest.operation_id.value!r} lacks group_seq_range.",
                    )
                group_seq = manifest.group_seq_range["seq_start"] + item.group_seq_offset
            tasks_out.append(
                self._create_draft_task(
                    manifest,
                    item,
                    queue_rank=queue_rank,
                    group_seq=group_seq,
                    actor=actor,
                    updated_at=updated_at,
                    mutation_fence=mutation_fence,
                )
            )
        return tuple(tasks_out)

    def _build_commit_events(
        self,
        manifest: SubmissionManifest,
        items: Sequence[SubmissionTaskPlanItem],
        created_tasks: Sequence[TaskAggregate],
        group_events: Sequence[DomainEvent],
        *,
        commit_tx_id: TxId,
    ) -> tuple[DomainEvent, ...]:
        task_ids = tuple(item.task_id for item in items)
        owner_scopes = sorted(
            {ready_owner_scope_key(item.placement, group_name=manifest.target_group) for item in items},
            key=lambda scope: scope.value,
        )
        task_events = [
            TaskUpsertedEvent(
                task_id=task.task_id,
                task_rev=task.rev if task.rev is not None else Revision(1),
                tx_id=commit_tx_id,
                previous_ready_owner=None,
                current_ready_owner=ready_owner_scope_key(task.placement, group_name=task.group_name),
                entered_terminal=False,
                snapshot=task,
            )
            for task in created_tasks
        ]
        catalog_snap = self._scope_fences.read_scope_fence(_READY_CATALOG_SCOPE, ensure_durable=False)
        catalog_rev = Revision(1) if catalog_snap is None else catalog_snap.rev
        extra_events: list[DomainEvent] = [
            *task_events,
            SubmissionCommittedEvent(
                operation_id=manifest.operation_id,
                group_name=manifest.target_group,
                task_ids=task_ids,
                tx_id=commit_tx_id,
            ),
            ScopeCatalogChangedEvent(
                catalog_rev=catalog_rev,
                owner_keys_digest=_format_owner_keys_digest(owner_scopes),
                tx_id=commit_tx_id,
            ),
        ]
        return (*group_events, *extra_events)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def _validate_external_prerequisites(
        self,
        edges_by_task: Mapping[TaskId | str, Sequence[TaskId]],
        *,
        same_submission_task_ids: Collection[TaskId],
        ensure_durable: bool,
    ) -> None:
        exempt = {tid.value for tid in same_submission_task_ids}
        checked: set[TaskId] = set()
        stack: list[TaskId] = []
        for deps in edges_by_task.values():
            for dep in deps:
                if dep.value not in exempt and dep not in checked:
                    stack.append(dep)
        if not stack:
            return
        edge_cache = self._dep_graph.new_shard_edge_cache(ensure_durable=ensure_durable)
        while stack:
            dep = stack.pop()
            if dep.value in exempt or dep in checked:
                continue
            checked.add(dep)
            if self._tasks.has_tombstone(dep):
                raise ConflictError(
                    "task_cleaned",
                    f"Prerequisite task {dep.value!r} has been cleaned.",
                    reason=project_reason(ProjectReasonCode.TASK_CLEANED),
                )
            prereq = self._tasks.read_task(dep, ensure_durable=ensure_durable)
            if prereq is None:
                raise ValidationError(
                    "prereq_not_found",
                    f"Prerequisite task {dep.value!r} does not exist in this project.",
                )
            if prereq.control.cleanup_pending or prereq.control.cleanup_op_id is not None:
                raise ConflictError(
                    "task_cleanup_pending",
                    f"Prerequisite task {dep.value!r} is pending cleanup.",
                )
            if prereq.submission_op_id is not None:
                manifest = self._pages.read_manifest(prereq.submission_op_id, ensure_durable=ensure_durable)
                if manifest is None or manifest.state != "COMMITTED":
                    raise ConflictError(
                        "prereq_uncommitted",
                        f"Prerequisite task {dep.value!r} is not committed.",
                    )
            for next_dep in edge_cache.get_edges(dep.value):
                if next_dep.value not in exempt and next_dep not in checked:
                    stack.append(next_dep)

    def validate_submission_prerequisites(self, req: SubmissionRequest, *, actor: VerifiedActor) -> None:
        """Validate external prerequisites for ``req`` without mutating project state."""
        _require_any_cap(
            actor,
            _PREVIEW_CAPS,
            fallback_required=PrincipalCapabilities.SUBMIT_WORK,
            operation="validate_submission_prerequisites",
        )
        _require_type("req", req, SubmissionRequest)
        if not any(item.depends_on_task_ids for item in req.items):
            return
        normalized = _normalize_request(req, mode="preview")
        self._validate_external_prerequisites(
            normalized.raw_depends_by_task,
            same_submission_task_ids=tuple(item.task_id for item in normalized.plan_items),
            ensure_durable=False,
        )

    def _resolve_existing_binding(
        self,
        req: SubmissionRequest,
        *,
        normalized: _NormalizedSubmission,
        key_digest: Digest,
        existing_binding: Any = None,
        strict_raw_idempotency: bool = False,
    ) -> PreparedSubmission | None:
        if existing_binding is None:
            existing_binding = self._pages.read_idempotency_binding(key_digest, ensure_durable=True)
        if existing_binding is None:
            return None
        if strict_raw_idempotency:
            if existing_binding.raw_request_digest != normalized.raw_request_digest:
                raise ConflictError(
                    "idempotency_key_conflict",
                    f"Idempotency key {req.idempotency_key!r} is already bound to a different request.",
                    reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
                )
        elif (
            existing_binding.semantic_digest != normalized.semantic_digest
            and existing_binding.raw_request_digest != normalized.raw_request_digest
        ):
            raise ConflictError(
                "idempotency_key_conflict",
                f"Idempotency key {req.idempotency_key!r} is already bound to a different semantic_digest.",
                reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
            )
        existing_manifest = self._pages.read_manifest(existing_binding.operation_id, ensure_durable=True)
        if existing_manifest is None:
            _fail(
                "submission_manifest_missing",
                f"Idempotency binding points to missing manifest {existing_binding.operation_id.value!r}.",
                ProjectReasonCode.TX_INDETERMINATE,
            )
        return PreparedSubmission(
            operation_id=existing_manifest.operation_id,
            prepared_rev=Revision(existing_manifest.prepared_rev),
            idempotency_key=existing_manifest.idempotency_key,
            idempotency_key_digest=key_digest,
            semantic_digest=existing_manifest.semantic_digest,
            raw_request_digest=existing_manifest.raw_request_digest,
            manifest=existing_manifest,
            reused_existing=True,
        )

    def lookup_existing_submission(
        self,
        req: SubmissionRequest,
        *,
        actor: VerifiedActor,
        strict_raw_idempotency: bool = False,
    ) -> PreparedSubmission | None:
        """Preliminary read-only idempotency lookup before machine-relative validation."""
        checked_actor = _require_actor(actor)
        checked_actor.require(PrincipalCapabilities.SUBMIT_WORK, operation="lookup_existing_submission")
        _require_type("req", req, SubmissionRequest)
        if req.idempotency_key is None:
            return None
        key_digest = compute_idempotency_key_digest(req.idempotency_key)
        existing_binding = self._pages.read_idempotency_binding(key_digest, ensure_durable=True)
        if existing_binding is None:
            return None
        normalized = _normalize_request(req, mode="prepare", preview_op_id=req.operation_id)
        return self._resolve_existing_binding(
            req,
            normalized=normalized,
            key_digest=key_digest,
            existing_binding=existing_binding,
            strict_raw_idempotency=strict_raw_idempotency,
        )

    def preview_submission(self, req: SubmissionRequest, *, actor: VerifiedActor) -> SubmissionPreview:
        """Read-only submission preview under ``SUBMIT_WORK | OBSERVE`` (zero disk writes)."""
        _require_any_cap(
            actor,
            _PREVIEW_CAPS,
            fallback_required=PrincipalCapabilities.SUBMIT_WORK,
            operation="preview_submission",
        )
        _require_type("req", req, SubmissionRequest)
        normalized = _normalize_request(req, mode="preview")
        self._validate_external_prerequisites(
            normalized.raw_depends_by_task,
            same_submission_task_ids=tuple(item.task_id for item in normalized.plan_items),
            ensure_durable=False,
        )

        tombstoned: list[TaskId] = []
        existing: list[TaskId] = []
        candidate_overlay: dict[str, tuple[str, ...]] = {}
        for item in normalized.plan_items:
            if self._tasks.has_tombstone(item.task_id):
                tombstoned.append(item.task_id)
            elif self._tasks.read_task(item.task_id, ensure_durable=False) is not None:
                existing.append(item.task_id)
            raw_deps = normalized.raw_depends_by_task.get(item.task_id.value, ())
            candidate_overlay[item.task_id.value] = tuple(dep.value for dep in raw_deps)

        has_cycle = False
        if any(candidate_overlay.values()):
            has_cycle = self._dep_graph.batch_would_create_cycle_reachable(
                candidate_overlay,
                ensure_durable=False,
            )

        return SubmissionPreview(
            target_group=req.target_group,
            create_group=req.create_group,
            worker_delta=req.worker_delta,
            position_intent=req.position_intent,
            items=normalized.plan_items,
            semantic_digest=normalized.semantic_digest,
            raw_request_digest=normalized.raw_request_digest,
            estimated_page_count=normalized.estimated_page_count,
            blob_spill_count=normalized.blob_spill_count,
            tombstoned_task_ids=tuple(tombstoned),
            existing_task_ids=tuple(existing),
            has_dependency_cycle=has_cycle,
            ready_owner_scopes=normalized.ready_owner_scopes,
        )

    def prepare_submission(
        self,
        req: SubmissionRequest,
        *,
        actor: VerifiedActor,
        updated_at: datetime | str | None = None,
        mutation_fence: MutationFence | None = None,
        strict_raw_idempotency: bool = False,
    ) -> PreparedSubmission:
        """Persist immutable submission pages and ``PREPARED`` manifest under ``SCHEMA(10, SH)``."""
        checked_actor = _require_actor(actor)
        checked_actor.require(PrincipalCapabilities.SUBMIT_WORK, operation="prepare_submission")
        _require_type("req", req, SubmissionRequest)
        _require_type("mutation_fence", mutation_fence, MutationFence, optional=True)
        resolved_updated_at = _normalize_utc(updated_at)
        normalized = _normalize_request(req, mode="prepare", preview_op_id=req.operation_id)
        key_digest = compute_idempotency_key_digest(req.idempotency_key) if req.idempotency_key is not None else None

        lock_specs: list[LockSpec] = [LockSpec(self._locks.schema_key(), mode="shared", create=False)]
        if key_digest is not None:
            lock_specs.append(LockSpec(self._locks.idempotency_key(key_digest), mode="exclusive", create=True))

        with fenced_mutations(mutation_fence), self._locks.acquire_specs(lock_specs) as acquisitions:
            _ensure_all_acquired(acquisitions)

            if key_digest is not None:
                existing_prepared = self._resolve_existing_binding(
                    req,
                    normalized=normalized,
                    key_digest=key_digest,
                    strict_raw_idempotency=strict_raw_idempotency,
                )
                if existing_prepared is not None:
                    return existing_prepared

            for item in normalized.plan_items:
                if self._tasks.has_tombstone(item.task_id):
                    raise ConflictError(
                        "task_id_tombstoned",
                        f"Requested task_id {item.task_id.value!r} was permanently cleaned.",
                        reason=project_reason(ProjectReasonCode.TASK_CLEANED),
                    )

            op_id = req.operation_id if req.operation_id is not None else OperationId(f"sub_{secrets.token_hex(12)}")
            manifest_idem_key = req.idempotency_key if req.idempotency_key is not None else f"auto:{op_id.value}"
            manifest = self._pages.prepare_pages_and_manifest(
                operation_id=op_id,
                idempotency_key=manifest_idem_key,
                raw_request_digest=normalized.raw_request_digest,
                items=normalized.store_items,
                target_group=req.target_group,
                create_group=req.create_group,
                worker_delta=req.worker_delta,
                expected_active_workers=req.expected_active_workers,
                position_intent=req.position_intent,
                actor=checked_actor,
                updated_at=resolved_updated_at,
                mutation_fence=mutation_fence,
                ensure_durable=True,
            )
            if manifest.semantic_digest != normalized.semantic_digest:
                _fail(
                    "submission_semantic_digest_mismatch",
                    f"Prepared manifest semantic_digest disagrees with normalized plan for {op_id.value!r}.",
                )
            if key_digest is not None:
                self._pages.bind_idempotency_key(
                    key_digest,
                    operation_id=op_id,
                    semantic_digest=manifest.semantic_digest,
                    raw_request_digest=normalized.raw_request_digest,
                    created_at=resolved_updated_at,
                    mutation_fence=mutation_fence,
                )

            return PreparedSubmission(
                operation_id=op_id,
                prepared_rev=manifest.rev if manifest.rev is not None else Revision(manifest.prepared_rev),
                idempotency_key=manifest_idem_key,
                idempotency_key_digest=key_digest,
                semantic_digest=manifest.semantic_digest,
                raw_request_digest=manifest.raw_request_digest,
                manifest=manifest,
                reused_existing=False,
            )

    def _load_rank_reservation(
        self,
        op_id: OperationId,
        *,
        position_intent: str,
        count: int,
    ) -> RankRange | None:
        reservation_path = self._layout.submission_dir(op_id) / "rank-reservation.json"
        try:
            payload = self._storage.read_json_limited(
                reservation_path,
                max_bytes=4096,
                record_type="submission_rank_reservation",
            )
        except FileNotFoundError:
            return None
        if (
            payload.get("schema_format") != FORMAT_VERSION
            or payload.get("kind") != "submission_rank_reservation"
            or payload.get("op_id") != op_id.value
            or payload.get("position_intent") != position_intent
            or payload.get("count") != count
        ):
            _fail(
                "rank_reservation_mismatch",
                f"Persisted rank reservation for {op_id.value!r} does not match submission plan.",
            )
        start = require_strict_int(payload.get("start"), "start")
        end = require_strict_int(payload.get("end"), "end")
        rev = require_strict_int(payload.get("rev"), "rev", min_value=1)
        self._storage.ensure_file_and_parent_durable(reservation_path, max_bytes=4096)
        return RankRange(start=start, end=end, count=count, rev=Revision(rev))

    def _reserve_or_load_rank_range(
        self,
        manifest: SubmissionManifest,
        *,
        item_count: int,
        actor: VerifiedActor,
        mutation_fence: MutationFence | None,
    ) -> RankRange:
        op_id = manifest.operation_id
        existing = self._load_rank_reservation(
            op_id,
            position_intent=manifest.position_intent,
            count=item_count,
        )
        if existing is not None:
            return existing
        self._locks.assert_stack_empty()
        rank_tx_id = _hash_tx_id("sub-rank", op_id.value)
        rank_range = (
            self._ranks.allocate_back(
                item_count,
                tx_id=rank_tx_id,
                actor=actor,
                mutation_fence=mutation_fence,
            )
            if manifest.position_intent == "back"
            else self._ranks.allocate_front(
                item_count,
                tx_id=rank_tx_id,
                actor=actor,
                mutation_fence=mutation_fence,
            )
        )
        self._locks.assert_stack_empty()
        reservation_path = self._layout.submission_dir(op_id) / "rank-reservation.json"
        record: dict[str, Any] = {
            "schema_format": FORMAT_VERSION,
            "kind": "submission_rank_reservation",
            "op_id": op_id.value,
            "position_intent": manifest.position_intent,
            "start": rank_range.start,
            "end": rank_range.end,
            "count": rank_range.count,
            "rev": rank_range.rev.value,
        }
        try:
            with fenced_mutations(mutation_fence):
                self._storage.create_if_absent_json(
                    reservation_path,
                    record,
                    max_bytes=4096,
                    staging_dir=self._layout.tmp_dir,
                )
            return rank_range
        except (AlreadyExistsError, FileExistsError):
            winner = self._load_rank_reservation(
                op_id,
                position_intent=manifest.position_intent,
                count=item_count,
            )
            if winner is None:
                _fail(
                    "rank_reservation_missing",
                    f"Rank reservation for {op_id.value!r} disappeared after conflict.",
                )
            return winner

    def continue_submission(
        self,
        op_id: OperationId,
        prepared_rev: ExpectedRevision,
        *,
        actor: VerifiedActor,
        require_registered_actor: bool = False,
        updated_at: datetime | str | None = None,
        mutation_fence: MutationFence | None = None,
        failpoint: Callable[[SubmissionFailpoint], None] | None = None,
    ) -> SubmissionResult:
        """Advance a ``PREPARED`` submission through Rank 65, Group pending, Tasks, deps, and commit."""
        checked_actor = _require_actor(actor)
        checked_actor.require(PrincipalCapabilities.SUBMIT_WORK, operation="continue_submission")
        require_strict_bool(require_registered_actor, "require_registered_actor")
        _require_type("op_id", op_id, OperationId)
        _require_type("prepared_rev", prepared_rev, ExpectedRevision)
        _require_type("mutation_fence", mutation_fence, MutationFence, optional=True)
        if failpoint is not None and not callable(failpoint):
            raise ValidationError("invalid_failpoint", "failpoint must be callable or None.")
        resolved_updated_at = _normalize_utc(updated_at)

        manifest = self._pages.read_manifest(op_id, ensure_durable=True)
        if manifest is None:
            raise ConflictError("submission_manifest_not_found", f"Submission manifest not found: {op_id.value!r}.")
        if manifest.state == "ABORTED":
            raise ConflictError("submission_aborted", f"Submission {op_id.value!r} has been aborted.")
        if manifest.state == "COMMITTED":
            items = tuple(self._pages.iter_plan_items(manifest, ensure_durable=True))
            if manifest.target_group is not None:
                self._materialize_committed_group(
                    manifest,
                    actor=checked_actor,
                    updated_at=resolved_updated_at,
                    mutation_fence=mutation_fence,
                )
            return SubmissionResult(
                status="committed",
                operation_id=op_id,
                manifest=manifest,
                task_ids=tuple(item.task_id for item in items),
                group_name=manifest.target_group,
                allocated_rank_range=manifest.allocated_rank_range,
                group_seq_range=manifest.group_seq_range,
                dependency_graph_rev=manifest.dependency_graph_rev,
                replayed=True,
                events=(),
            )

        manifest_rev = manifest.rev if manifest.rev is not None else Revision(manifest.prepared_rev)
        if not prepared_rev.matches(manifest_rev):
            raise ConflictError(
                "submission_manifest_stale_rev",
                f"Submission {op_id.value!r} is at rev {manifest_rev.value}, expected {prepared_rev.value.value}.",
                reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
            )

        items = tuple(self._pages.iter_plan_items(manifest, ensure_durable=True))
        for item in items:
            if self._tasks.has_tombstone(item.task_id):
                raise ConflictError(
                    "task_id_tombstoned",
                    f"Task ID {item.task_id.value!r} was permanently cleaned.",
                    reason=project_reason(ProjectReasonCode.TASK_CLEANED),
                )

        # Leaf-lock rule: allocate (or reuse durable reservation for) ranks under 10(SH) -> 65(EX)
        # and release 65 completely BEFORE 30/40/50/70/80/81.
        rank_range = self._reserve_or_load_rank_range(
            manifest,
            item_count=len(items),
            actor=checked_actor,
            mutation_fence=mutation_fence,
        )
        allocated_rank_range = {"start": rank_range.start, "end": rank_range.end}

        # Grouped path: reconcile any prior pending_submission, then record ours.
        seq_start: int | None = None
        seq_end: int | None = None
        resolved_group_live_progress: bool | None = None
        group_seq_range: dict[str, int] | None = None
        if manifest.target_group is not None:
            while True:
                existing_group = self._groups.read_group(manifest.target_group, ensure_durable=True)
                if (
                    existing_group is not None
                    and existing_group.pending_submission is not None
                    and existing_group.pending_submission.op_id != op_id
                ):
                    self.reconcile_group_pending_submission(
                        manifest.target_group,
                        actor=checked_actor,
                        abort_if_prepared=False,
                        updated_at=resolved_updated_at,
                        mutation_fence=mutation_fence,
                    )
                    continue
                pending_res = self._record_group_pending(
                    manifest,
                    actor=checked_actor,
                    updated_at=resolved_updated_at,
                    mutation_fence=mutation_fence,
                )
                if pending_res is None:
                    continue
                seq_start, seq_end, resolved_group_live_progress, already_committed = pending_res
                if already_committed:
                    committed = self._pages.read_manifest(op_id, ensure_durable=True)
                    assert committed is not None
                    self._materialize_committed_group(
                        committed,
                        actor=checked_actor,
                        updated_at=resolved_updated_at,
                        mutation_fence=mutation_fence,
                    )
                    return SubmissionResult(
                        status="committed",
                        operation_id=op_id,
                        manifest=committed,
                        task_ids=tuple(item.task_id for item in items),
                        group_name=committed.target_group,
                        allocated_rank_range=committed.allocated_rank_range,
                        group_seq_range=committed.group_seq_range,
                        dependency_graph_rev=committed.dependency_graph_rev,
                        replayed=True,
                        events=(),
                    )
                group_seq_range = {"seq_start": seq_start, "seq_end": seq_end}
                break
            if failpoint is not None:
                failpoint("after_group_pending")

        # Write draft Task cells (invisible until manifest reaches COMMITTED).
        created_tasks: list[TaskAggregate] = []
        for item in items:
            task_rank = rank_range.start + item.rank_offset
            group_seq = (
                seq_start + item.group_seq_offset
                if seq_start is not None and item.group_seq_offset is not None
                else None
            )
            created_tasks.append(
                self._create_draft_task(
                    manifest,
                    item,
                    queue_rank=task_rank,
                    group_seq=group_seq,
                    resolved_group_live_progress=resolved_group_live_progress,
                    actor=checked_actor,
                    updated_at=resolved_updated_at,
                    mutation_fence=mutation_fence,
                )
            )

        # Register dependency edges BEFORE flipping manifest to COMMITTED (zero 70/80/81 locks held).
        edges_batch: dict[TaskId, tuple[TaskId, ...]] = {}
        for item in items:
            deps = self._resolve_item_depends_ids(item)
            if deps:
                edges_batch[item.task_id] = deps
        dep_graph_rev: int | None = None
        if edges_batch:
            self._locks.assert_stack_empty()
            extra_locks: tuple[LockSpec, ...] = (
                (LockSpec(self._locks.group_key(manifest.target_group), mode="exclusive"),)
                if manifest.target_group is not None
                else ()
            )
            op_id_for_check = manifest.operation_id
            target_group_for_check = manifest.target_group
            same_submission_ids = tuple(item.task_id for item in items)

            def _before_dep_publish_locked() -> None:
                self._validate_manifest_and_group_locked(
                    op_id_for_check,
                    target_group_for_check,
                    ensure_group_pending=True,
                    require_prepared=True,
                )
                self._validate_external_prerequisites(
                    edges_batch,
                    same_submission_task_ids=same_submission_ids,
                    ensure_durable=True,
                )

            try:
                dep_snap = self._dep_graph.register_submission_edges(
                    edges_batch,
                    tx_id=_hash_tx_id("sub-dep", op_id_for_check.value, "0"),
                    actor=checked_actor,
                    op_kind="submission_edges",
                    updated_at=resolved_updated_at,
                    mutation_fence=mutation_fence,
                    extra_locks=extra_locks,
                    before_publish_locked=_before_dep_publish_locked,
                    tx_id_factory=lambda attempt: _hash_tx_id("sub-dep", op_id_for_check.value, str(attempt)),
                    candidate_task_ids=same_submission_ids,
                )
                dep_graph_rev = dep_snap.graph_rev
            except ConflictError as exc:
                if exc.code != "submission_already_committed":
                    raise
                committed_replay = self._pages.read_manifest(op_id_for_check, ensure_durable=True)
                if committed_replay is None or committed_replay.state != "COMMITTED":
                    raise
                replay_group_events: tuple[DomainEvent, ...] = ()
                if committed_replay.target_group is not None:
                    _group, replay_group_events = self._materialize_committed_group(
                        committed_replay,
                        actor=checked_actor,
                        updated_at=resolved_updated_at,
                        mutation_fence=mutation_fence,
                    )
                return SubmissionResult(
                    status="committed",
                    operation_id=op_id_for_check,
                    manifest=committed_replay,
                    task_ids=tuple(item.task_id for item in items),
                    group_name=committed_replay.target_group,
                    allocated_rank_range=committed_replay.allocated_rank_range,
                    group_seq_range=committed_replay.group_seq_range,
                    dependency_graph_rev=committed_replay.dependency_graph_rev,
                    replayed=True,
                    events=replay_group_events,
                )

        if failpoint is not None:
            failpoint("before_manifest_commit")

        # Single commit point: CAS manifest PREPARED -> COMMITTED.
        # For group submissions, hold SCHEMA(10, SH) -> GROUP(40, EX) across final
        # worker/placement eligibility validation and manifest state transition so
        # concurrent worker drain/removal cannot race into a committed deadlock.
        # For explicit machine-targeted submissions, also hold sorted MACHINE(67, SH)
        # locks and revalidate each target machine's registration is still eligible.
        commit_tx_id = _hash_tx_id("sub-commit", op_id.value)
        replayed = False
        ineligible_reason: str | None = None
        abort_code = "worker_not_active"
        should_clear_pending = False
        origin_machine_name = (
            MachineName(str(manifest.actor["machine_name"]))
            if isinstance(manifest.actor, Mapping) and manifest.actor.get("machine_name")
            else checked_actor.machine_name
        )
        # A replay from another machine cannot change the original submitter’s self-target exception.
        exempt_target = origin_machine_name
        if require_registered_actor and checked_actor.machine_name == origin_machine_name:
            exempt_target = None
        explicit_target_machines = tuple(
            sorted(
                {m for item in items if item.placement.mode is PlacementMode.MACHINES for m in item.placement.machines},
                key=lambda m: self._locks.machine_key(m).canonical_path,
            )
        )

        def _commit_manifest() -> SubmissionManifest:
            return self._pages.transition_manifest_state(
                op_id,
                expected_rev=manifest_rev.value,
                target_state="COMMITTED",
                tx_id=commit_tx_id,
                committed_at=resolved_updated_at,
                allocated_rank_range=allocated_rank_range,
                group_seq_range=group_seq_range,
                resolved_group_live_progress=resolved_group_live_progress,
                dependency_graph_rev=dep_graph_rev,
                actor=checked_actor,
                updated_at=resolved_updated_at,
                mutation_fence=mutation_fence,
                ensure_durable=True,
            )

        base_lock_specs: list[LockSpec] = []
        if manifest.target_group is not None or explicit_target_machines:
            base_lock_specs.append(LockSpec(self._locks.schema_key(), mode="shared", create=False))
        if manifest.target_group is not None:
            base_lock_specs.append(LockSpec(self._locks.group_key(manifest.target_group), mode="exclusive"))

        try:
            if base_lock_specs:
                with ExitStack() as commit_stack:
                    base_acqs = commit_stack.enter_context(self._locks.acquire_specs(base_lock_specs))
                    if any(not a.acquired for a in base_acqs):
                        _fail(
                            "submission_commit_lock_unavailable",
                            f"Failed to acquire commit locks for submission {op_id.value!r}.",
                            ProjectReasonCode.LOCK_CONTENDED,
                        )
                    missing_target: MachineName | None = None
                    locked_targets: list[MachineName] = []
                    if explicit_target_machines:
                        for target_machine in explicit_target_machines:
                            m_acqs = commit_stack.enter_context(
                                self._locks.acquire_specs(
                                    (LockSpec(self._locks.machine_key(target_machine), mode="shared", create=False),)
                                )
                            )
                            m_acq = m_acqs[0]
                            if not m_acq.acquired:
                                if m_acq.is_missing:
                                    if target_machine != exempt_target:
                                        missing_target = target_machine
                                        break
                                    continue
                                _fail(
                                    "submission_commit_lock_unavailable",
                                    f"Failed to acquire target machine registration lock for {target_machine.value!r}.",
                                    ProjectReasonCode.LOCK_CONTENDED,
                                )
                            locked_targets.append(target_machine)
                    pre_commit_group = None
                    if manifest.target_group is not None:
                        pre_commit_group = self._groups.read_group(manifest.target_group, ensure_durable=True)
                        ineligible_reason = _group_ineligible_reason(pre_commit_group, manifest, items)
                        if ineligible_reason is not None:
                            abort_code = "worker_not_active"
                    if ineligible_reason is None and explicit_target_machines:
                        if missing_target is not None:
                            ineligible_reason = f"Target machine {missing_target.value!r} is not registered."
                            abort_code = "unregistered_target_machine"
                        else:
                            for target_machine in locked_targets:
                                reg = self._registrations.read_machine_registration(target_machine, ensure_durable=True)
                                if reg is None and target_machine == exempt_target:
                                    continue
                                if reg is None or reg.status != "eligible":
                                    status_label = "missing" if reg is None else reg.status
                                    ineligible_reason = (
                                        f"Target machine {target_machine.value!r} registration is {status_label}."
                                    )
                                    abort_code = "unregistered_target_machine"
                                    break
                    if ineligible_reason is not None:
                        should_clear_pending = (
                            pre_commit_group is not None
                            and pre_commit_group.pending_submission is not None
                            and pre_commit_group.pending_submission.op_id == op_id
                        )
                        try:
                            self._pages.transition_manifest_state(
                                op_id,
                                expected_rev=manifest_rev.value,
                                target_state="ABORTED",
                                tx_id=_hash_tx_id("sub-abort", op_id.value),
                                aborted_reason=abort_code,
                                actor=checked_actor,
                                updated_at=resolved_updated_at,
                                mutation_fence=mutation_fence,
                                ensure_durable=True,
                            )
                        except ConflictError:
                            latest_on_abort = self._pages.read_manifest(op_id, ensure_durable=True)
                            if latest_on_abort is not None and latest_on_abort.state == "COMMITTED":
                                committed_manifest = latest_on_abort
                                replayed = True
                                ineligible_reason = None
                            elif latest_on_abort is not None and latest_on_abort.state == "ABORTED":
                                if latest_on_abort.aborted_reason:
                                    abort_code = latest_on_abort.aborted_reason
                            else:
                                raise
                    else:
                        committed_manifest = _commit_manifest()
            else:
                committed_manifest = _commit_manifest()
        except ConflictError:
            latest = self._pages.read_manifest(op_id, ensure_durable=True)
            if latest is not None and latest.state == "ABORTED":
                self._enqueue_finalize_obligation(
                    op_id,
                    manifest_state="ABORTED",
                    actor=checked_actor,
                    updated_at=resolved_updated_at,
                    mutation_fence=mutation_fence,
                )
                raise ConflictError("submission_aborted", f"Submission {op_id.value!r} was aborted before commit.")
            if latest is not None and latest.state == "COMMITTED":
                committed_manifest = latest
                replayed = True
            else:
                raise

        if ineligible_reason is not None:
            obl_id = self._enqueue_finalize_obligation(
                op_id,
                manifest_state="ABORTED",
                actor=checked_actor,
                updated_at=resolved_updated_at,
                mutation_fence=mutation_fence,
            )
            if obl_id is not None and should_clear_pending and manifest.target_group is not None:
                self._clear_group_pending_if_matching(
                    manifest.target_group,
                    op_id,
                    actor=checked_actor,
                    updated_at=resolved_updated_at,
                    mutation_fence=mutation_fence,
                )
            raise ConflictError(abort_code, ineligible_reason)

        if failpoint is not None:
            failpoint("after_manifest_commit")

        # Materialize group interval and apply worker_delta post-commit.
        group_events: tuple[DomainEvent, ...] = ()
        if committed_manifest.target_group is not None:
            _group, group_events = self._materialize_committed_group(
                committed_manifest,
                actor=checked_actor,
                updated_at=resolved_updated_at,
                mutation_fence=mutation_fence,
            )

        if replayed:
            return SubmissionResult(
                status="committed",
                operation_id=op_id,
                manifest=committed_manifest,
                task_ids=tuple(item.task_id for item in items),
                group_name=committed_manifest.target_group,
                allocated_rank_range=committed_manifest.allocated_rank_range,
                group_seq_range=committed_manifest.group_seq_range,
                dependency_graph_rev=committed_manifest.dependency_graph_rev,
                replayed=True,
                events=group_events,
            )

        all_events = self._build_commit_events(
            committed_manifest,
            items,
            created_tasks,
            group_events,
            commit_tx_id=commit_tx_id,
        )
        # GroupUpdatedEvent was already dispatched by ProjectTx inside _materialize_committed_group.
        extra_events = all_events[len(group_events) :]
        self._project_tx.dispatch_committed_events(
            extra_events, tx_id=commit_tx_id, updated_at=resolved_updated_at, emit_hint_on_empty=False
        )

        return SubmissionResult(
            status="committed",
            operation_id=op_id,
            manifest=committed_manifest,
            task_ids=tuple(item.task_id for item in items),
            group_name=committed_manifest.target_group,
            allocated_rank_range=committed_manifest.allocated_rank_range,
            group_seq_range=committed_manifest.group_seq_range,
            dependency_graph_rev=committed_manifest.dependency_graph_rev,
            replayed=False,
            events=all_events,
        )

    def abort_submission(
        self,
        op_id: OperationId,
        prepared_rev: ExpectedRevision,
        *,
        reason: ReasonRef,
        actor: VerifiedActor,
        updated_at: datetime | str | None = None,
        mutation_fence: MutationFence | None = None,
    ) -> SubmissionAbortResult:
        """CAS-transition ``PREPARED -> ABORTED`` and schedule cleanup if drafts/pending exist."""
        checked_actor = _require_any_cap(
            actor,
            _ABORT_CAPS,
            fallback_required=PrincipalCapabilities.SUBMIT_WORK,
            operation="abort_submission",
        )
        _require_type("op_id", op_id, OperationId)
        _require_type("prepared_rev", prepared_rev, ExpectedRevision)
        _require_type("reason", reason, ReasonRef)
        _require_type("mutation_fence", mutation_fence, MutationFence, optional=True)
        resolved_updated_at = _normalize_utc(updated_at)

        manifest = self._pages.read_manifest(op_id, ensure_durable=True)
        if manifest is None:
            raise ConflictError("submission_manifest_not_found", f"Submission manifest not found: {op_id.value!r}.")
        if manifest.state == "COMMITTED":
            return SubmissionAbortResult(status="already_committed", operation_id=op_id, manifest=manifest)

        if manifest.state == "PREPARED":
            try:
                manifest = self._pages.transition_manifest_state(
                    op_id,
                    expected_rev=prepared_rev.value.value,
                    target_state="ABORTED",
                    tx_id=_hash_tx_id("sub-abort", op_id.value),
                    aborted_reason=_reason_text(reason),
                    actor=checked_actor,
                    updated_at=resolved_updated_at,
                    mutation_fence=mutation_fence,
                    ensure_durable=True,
                )
            except ConflictError:
                latest = self._pages.read_manifest(op_id, ensure_durable=True)
                if latest is not None and latest.state == "COMMITTED":
                    return SubmissionAbortResult(status="already_committed", operation_id=op_id, manifest=latest)
                if latest is not None and latest.state == "ABORTED":
                    manifest = latest
                else:
                    raise

        cleared_pending = False
        obl_id: OperationId | None = None
        if manifest.target_group is not None:
            group = self._groups.read_group(manifest.target_group, ensure_durable=True)
            if group is not None and group.pending_submission is not None and group.pending_submission.op_id == op_id:
                obl_id = self._enqueue_finalize_obligation(
                    op_id,
                    manifest_state="ABORTED",
                    actor=checked_actor,
                    updated_at=resolved_updated_at,
                    mutation_fence=mutation_fence,
                )
                if obl_id is not None:
                    cleared_pending, _group = self._clear_group_pending_if_matching(
                        manifest.target_group,
                        op_id,
                        actor=checked_actor,
                        updated_at=resolved_updated_at,
                        mutation_fence=mutation_fence,
                    )
        else:
            obl_id = self._enqueue_finalize_obligation(
                op_id,
                manifest_state="ABORTED",
                actor=checked_actor,
                updated_at=resolved_updated_at,
                mutation_fence=mutation_fence,
            )

        return SubmissionAbortResult(
            status="aborted",
            operation_id=op_id,
            manifest=manifest,
            cleared_group_pending=cleared_pending,
            obligation_id=obl_id,
        )

    def reconcile_group_pending_submission(
        self,
        group_name: GroupName,
        *,
        actor: VerifiedActor,
        abort_if_prepared: bool = False,
        reason: ReasonRef | None = None,
        updated_at: datetime | str | None = None,
        mutation_fence: MutationFence | None = None,
    ) -> ReconciledPendingSubmission:
        """Reconcile ``Group.pending_submission`` against the authoritative manifest cell."""
        checked_actor = _require_any_cap(
            actor,
            _RECONCILE_CAPS,
            fallback_required=PrincipalCapabilities.MUTATE_QUEUE_CONTROL,
            operation="reconcile_group_pending_submission",
        )
        _require_type("group_name", group_name, GroupName)
        require_strict_bool(abort_if_prepared, "abort_if_prepared")
        _require_type("reason", reason, ReasonRef, optional=True)
        _require_type("mutation_fence", mutation_fence, MutationFence, optional=True)
        resolved_updated_at = _normalize_utc(updated_at)

        group = self._groups.read_group(group_name, ensure_durable=True)
        if group is None:
            raise ConflictError("group_not_found", f"Group {group_name.value!r} does not exist.")
        if group.pending_submission is None:
            return ReconciledPendingSubmission(high_watermark=group.next_seq - 1, outcome="none", group=group)

        pending = group.pending_submission
        manifest = self._pages.read_manifest(pending.op_id, ensure_durable=True)
        if manifest is None:
            _fail(
                "pending_submission_manifest_missing",
                f"Manifest missing for Group {group_name.value!r} pending submission {pending.op_id.value!r}.",
                ProjectReasonCode.TX_INDETERMINATE,
            )

        if manifest.state == "COMMITTED":
            self._ensure_committed_tasks(
                manifest,
                actor=checked_actor,
                updated_at=resolved_updated_at,
                mutation_fence=mutation_fence,
            )
            updated_group, _events = self._materialize_committed_group(
                manifest,
                actor=checked_actor,
                updated_at=resolved_updated_at,
                mutation_fence=mutation_fence,
            )
            assert updated_group is not None
            return ReconciledPendingSubmission(
                high_watermark=pending.seq_end,
                outcome="materialized_committed",
                group=updated_group,
            )

        if manifest.state == "ABORTED":
            checked_actor.require(
                PrincipalCapabilities.ADVANCE_OBLIGATION,
                operation="reconcile_group_pending_submission",
            )
            obl_id = self._enqueue_finalize_obligation(
                pending.op_id,
                manifest_state="ABORTED",
                actor=checked_actor,
                updated_at=resolved_updated_at,
                mutation_fence=mutation_fence,
            )
            _cleared, updated_group = self._clear_group_pending_if_matching(
                group_name,
                pending.op_id,
                actor=checked_actor,
                updated_at=resolved_updated_at,
                mutation_fence=mutation_fence,
            )
            return ReconciledPendingSubmission(
                high_watermark=pending.seq_start - 1,
                outcome="cleared_aborted",
                group=updated_group,
                obligation_id=obl_id,
            )

        # manifest.state == "PREPARED"
        if not abort_if_prepared:
            raise ConflictError(
                "group_pending_submission_prepared",
                f"Group {group_name.value!r} has unresolved PREPARED submission {pending.op_id.value!r}.",
                reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
            )
        checked_actor.require(
            PrincipalCapabilities.ADVANCE_OBLIGATION,
            operation="reconcile_group_pending_submission",
        )

        effective_reason = reason if reason is not None else project_reason(ProjectReasonCode.CAS_CONFLICT)
        manifest_rev = manifest.rev if manifest.rev is not None else Revision(manifest.prepared_rev)
        try:
            self._pages.transition_manifest_state(
                pending.op_id,
                expected_rev=manifest_rev.value,
                target_state="ABORTED",
                tx_id=_hash_tx_id("sub-recabort", pending.op_id.value),
                aborted_reason=_reason_text(effective_reason),
                actor=checked_actor,
                updated_at=resolved_updated_at,
                mutation_fence=mutation_fence,
                ensure_durable=True,
            )
        except ConflictError:
            latest = self._pages.read_manifest(pending.op_id, ensure_durable=True)
            if latest is None:
                _fail("pending_submission_manifest_missing", f"Manifest vanished for {pending.op_id.value!r}.")
            if latest.state == "COMMITTED":
                self._ensure_committed_tasks(
                    latest,
                    actor=checked_actor,
                    updated_at=resolved_updated_at,
                    mutation_fence=mutation_fence,
                )
                updated_group, _events = self._materialize_committed_group(
                    latest,
                    actor=checked_actor,
                    updated_at=resolved_updated_at,
                    mutation_fence=mutation_fence,
                )
                assert updated_group is not None
                return ReconciledPendingSubmission(
                    high_watermark=pending.seq_end,
                    outcome="materialized_committed",
                    group=updated_group,
                )
            if latest.state == "ABORTED":
                obl_id = self._enqueue_finalize_obligation(
                    pending.op_id,
                    manifest_state="ABORTED",
                    actor=checked_actor,
                    updated_at=resolved_updated_at,
                    mutation_fence=mutation_fence,
                )
                _cleared, updated_group = self._clear_group_pending_if_matching(
                    group_name,
                    pending.op_id,
                    actor=checked_actor,
                    updated_at=resolved_updated_at,
                    mutation_fence=mutation_fence,
                )
                return ReconciledPendingSubmission(
                    high_watermark=pending.seq_start - 1,
                    outcome="cleared_aborted",
                    group=updated_group,
                    obligation_id=obl_id,
                )
            raise

        obl_id = self._enqueue_finalize_obligation(
            pending.op_id,
            manifest_state="ABORTED",
            actor=checked_actor,
            updated_at=resolved_updated_at,
            mutation_fence=mutation_fence,
        )
        _cleared, updated_group = self._clear_group_pending_if_matching(
            group_name,
            pending.op_id,
            actor=checked_actor,
            updated_at=resolved_updated_at,
            mutation_fence=mutation_fence,
        )
        return ReconciledPendingSubmission(
            high_watermark=pending.seq_start - 1,
            outcome="aborted_prepared",
            group=updated_group,
            obligation_id=obl_id,
        )

    def finalize_submission_step(
        self,
        req: FinalizeSubmissionStepRequest,
        *,
        budget: WorkBudget,
        actor: VerifiedActor,
        fence: MutationFence | None = None,
    ) -> ObligationBusinessStepResult:
        """Advance ``submission_finalize`` strictly for ``COMMITTED`` or ``ABORTED`` manifests."""
        checked_actor = _require_actor(actor)
        checked_actor.require(PrincipalCapabilities.ADVANCE_OBLIGATION, operation="finalize_submission_step")
        _require_type("req", req, FinalizeSubmissionStepRequest)
        _require_type("budget", budget, WorkBudget)
        _require_type("fence", fence, MutationFence, optional=True)
        resolved_updated_at = _normalize_utc(req.updated_at)

        manifest = self._pages.read_manifest(req.operation_id, ensure_durable=True)
        if manifest is None:
            return ObligationBusinessStepResult(
                status="noop_stale",
                next_phase="done",
                next_cursor={"offset": 0, "manifest_state": "MISSING", "progress_scope": ProgressScope.NONE.value},
                reason=project_reason(ProjectReasonCode.TASK_NOT_FOUND),
            )

        raw_offset = req.cursor.get("offset", 0)
        start_offset = require_strict_int(raw_offset, "cursor.offset", min_value=0)

        # CRITICAL: Never auto-commit or auto-abort an undisclosed PREPARED manifest.
        if manifest.state == "PREPARED":
            return ObligationBusinessStepResult(
                status="waiting",
                next_phase="await_disclosure",
                next_cursor={
                    "offset": start_offset,
                    "manifest_state": "PREPARED",
                    "progress_scope": ProgressScope.NONE.value,
                },
                wait_scope=WaitScope.SHARED,
                idle_blocking=True,
                reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
            )

        items = tuple(self._pages.iter_plan_items(manifest, ensure_durable=True))
        processed = 0
        mutated = 0
        idx = start_offset

        if manifest.state == "ABORTED":
            while idx < len(items):
                reservation = budget.reserve(max_operations=1, allow_first_overrun=(processed == 0))
                if reservation is None:
                    return ObligationBusinessStepResult(
                        status="progressed" if processed > 0 else "waiting",
                        next_phase="cleanup_drafts",
                        next_cursor={
                            "offset": idx,
                            "manifest_state": "ABORTED",
                            "progress_scope": (
                                ProgressScope.SHARED.value if processed > 0 else ProgressScope.NONE.value
                            ),
                        },
                        wait_scope=None if processed > 0 else WaitScope.BUDGET_EXHAUSTED,
                        idle_blocking=True,
                    )
                try:
                    removed = self._delete_draft_task(
                        req.operation_id,
                        items[idx],
                        target_group=manifest.target_group,
                        actor=checked_actor,
                        updated_at=resolved_updated_at,
                        mutation_fence=fence,
                    )
                finally:
                    reservation.commit(actual_operations=1)
                budget.consume_item()
                mutated += int(removed)
                processed += 1
                idx += 1

            if manifest.target_group is not None:
                self._clear_group_pending_if_matching(
                    manifest.target_group,
                    req.operation_id,
                    actor=checked_actor,
                    updated_at=resolved_updated_at,
                    mutation_fence=fence,
                )
            return ObligationBusinessStepResult(
                status="completed",
                next_phase="done",
                next_cursor={
                    "offset": len(items),
                    "manifest_state": "ABORTED",
                    "progress_scope": ProgressScope.OBLIGATION_COMPLETE.value,
                },
                retirement_proof={
                    "operation_id": req.operation_id.value,
                    "manifest_state": "ABORTED",
                    "cleaned_draft_tasks": mutated,
                },
            )

        # manifest.state == "COMMITTED"
        while idx < len(items):
            item = items[idx]
            reservation = budget.reserve(max_operations=1, allow_first_overrun=(processed == 0))
            if reservation is None:
                return ObligationBusinessStepResult(
                    status="progressed" if processed > 0 else "waiting",
                    next_phase="materialize_committed",
                    next_cursor={
                        "offset": idx,
                        "manifest_state": "COMMITTED",
                        "progress_scope": (ProgressScope.SHARED.value if processed > 0 else ProgressScope.NONE.value),
                    },
                    wait_scope=None if processed > 0 else WaitScope.BUDGET_EXHAUSTED,
                    idle_blocking=True,
                )
            try:
                if not self._tasks.has_tombstone(item.task_id):
                    existing = self._tasks.read_task(item.task_id, ensure_durable=True)
                    if existing is None:
                        if manifest.allocated_rank_range is None:
                            _fail(
                                "missing_allocated_rank_range",
                                f"Committed manifest {manifest.operation_id.value!r} lacks allocated_rank_range.",
                            )
                        queue_rank = manifest.allocated_rank_range["start"] + item.rank_offset
                        group_seq: int | None = None
                        if manifest.target_group is not None:
                            if manifest.group_seq_range is None or item.group_seq_offset is None:
                                _fail(
                                    "missing_group_seq_range",
                                    f"Committed manifest {manifest.operation_id.value!r} lacks group_seq_range.",
                                )
                            group_seq = manifest.group_seq_range["seq_start"] + item.group_seq_offset
                        self._create_draft_task(
                            manifest,
                            item,
                            queue_rank=queue_rank,
                            group_seq=group_seq,
                            resolved_group_live_progress=manifest.resolved_group_live_progress,
                            actor=checked_actor,
                            updated_at=resolved_updated_at,
                            mutation_fence=fence,
                        )
                        mutated += 1
                    elif existing.submission_op_id != manifest.operation_id:
                        raise ConflictError(
                            "task_already_exists",
                            f"Task {item.task_id.value!r} belongs to another submission.",
                        )
            finally:
                reservation.commit(actual_operations=1)
            budget.consume_item()
            processed += 1
            idx += 1

        if manifest.target_group is not None:
            self._materialize_committed_group(
                manifest,
                actor=checked_actor,
                updated_at=resolved_updated_at,
                mutation_fence=fence,
            )
        return ObligationBusinessStepResult(
            status="completed",
            next_phase="done",
            next_cursor={
                "offset": len(items),
                "manifest_state": "COMMITTED",
                "progress_scope": ProgressScope.OBLIGATION_COMPLETE.value,
            },
            retirement_proof={
                "operation_id": req.operation_id.value,
                "manifest_state": "COMMITTED",
                "created_tasks": mutated,
            },
        )


__all__ = (
    "FinalizeSubmissionStepRequest",
    "PreparedSubmission",
    "ReconciledPendingSubmission",
    "SubmissionAbortResult",
    "SubmissionItemInput",
    "SubmissionPreview",
    "SubmissionRequest",
    "SubmissionResult",
    "SubmissionService",
)
