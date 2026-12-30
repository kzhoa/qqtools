"""Unified public facades for the L1 ``project`` subsystem (Format-7).

Exposes:
- :class:`ProjectTruthReader`: pure read-only view across all Format-7 shared
  truth surfaces. Every method operates under ``storage.read_only_guard()``
  with zero writes and zero lock-file creation.
- :class:`ProjectStore`: sole public write facade wiring all 26 sibling
  stores/services around one shared :class:`ProjectLayout`,
  :class:`DurableStore`, :class:`ProjectLockManager`, :class:`StagingArea`,
  :class:`ScopeFenceStore`, :class:`ProjectTx`, and :class:`ProjectionSink`.
"""

from __future__ import annotations

import os
import secrets
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from ..kernel import (
    AttemptId,
    BudgetExhaustedError,
    CapabilityDeniedError,
    ClockObservation,
    Digest,
    ExpectedRevision,
    FailClosedError,
    FencingToken,
    Generation,
    GroupName,
    GroupPriority,
    LaunchClaimant,
    LeasePolicy,
    MachineName,
    MachineView,
    ObligationKey,
    OperationId,
    PrincipalCapabilities,
    ProjectId,
    ReasonRef,
    Revision,
    RuntimeId,
    ScopeKey,
    TaskEnvSpec,
    TaskId,
    TaskPlacement,
    TxId,
    ValidationError,
    VerifiedActor,
    WorkBudget,
)
from ..storage import DirectoryStamp, DurableStore, MutationFence, StagingArea, canonical_json_digest
from .blobs import ClosedAuditProof, ProjectBlobStore
from .cleanup import (
    CleanupAckOutcome,
    CleanupAckRequest,
    CleanupPrepared,
    CleanupPrepareRequest,
    CleanupService,
    CompactCellKind,
    CompactionOutcome,
    FinalizeTaskCleanupStepRequest,
)
from .config import LaunchHandoffPolicy, MountQualificationRecord, ProgressPolicy, ProjectConfigStore
from .dependency_graph import (
    DependencyEdgePage,
    DependencyEdgeTx,
    DependencyEditRequest,
    DependencyGraphDecision,
    DependencyGraphSnapshot,
    DependencyGraphStore,
)
from .events import NULL_PROJECTION_SINK, ProjectionSink, ProjectReasonCode, project_reason
from .execution_claim import (
    AuthorizeLaunchOutcome,
    AuthorizeLaunchRequest,
    CloseLaunchOutcome,
    CloseUnconsumedLaunchRequest,
    CommitClaimOutcome,
    CommitClaimRequest,
    ConsumeLaunchOutcome,
    ExecutionClaimService,
    RenewLeaseOutcome,
    RenewLeaseRequest,
)
from .execution_lifecycle import (
    AckReleaseOutcome,
    CommitHistoricalTerminalRequest,
    CommitTerminalOutcome,
    CommitTerminalRequest,
    CommitTerminationOutcome,
    CommitTerminationRequest,
    ExecutionLifecycleService,
    ExpireClaimOutcome,
    ExpirePrelaunchRequest,
    SupersedeOutcome,
    SupersedeRequest,
    SyncRunningOutcome,
    SyncRunningRequest,
)
from .format import (
    ProjectIdentity,
    ProjectSchema,
    initialize_shared_root,
    read_project_identity,
    validate_project_schema,
)
from .gather import ArmGatherRequest, GatherOutcome, GatherReconcileOutcome, GatherSlotSnapshot, GatherStore
from .group_cell import GroupAggregate, GroupCellStore, GroupIntervalPage
from .group_control import (
    GroupCancelStarted,
    GroupCancelStepRequest,
    GroupControlService,
    GroupWorkerUpdateRequest,
    WorkerRemovalStarted,
    WorkerRemovalStepRequest,
)
from .layout import MachineStateSection, ProjectLayout, lexical_absolute_path
from .lease import LeasePolicyStore, TaskLeaseRecord, read_task_lease
from .locks import ProjectLockManager
from .obligations import (
    CommitObligationStepRequest,
    ObligationBusinessStepResult,
    ObligationOutboxPage,
    ObligationOutboxSnapshot,
    ObligationRecord,
    ObligationSelection,
    ObligationStepOutcome,
    ObligationStore,
    OutboxScanCursor,
    OutboxTailProof,
    _BudgetExhaustedError,
)
from .queue_controls import QueueControlEnvelope, QueueControlService
from .rank_authority import RankAuthorityStore, RankBounds
from .reconcile import ReconcileService, ReconcileTxRequest, Resolution
from .registration import (
    MachineDeclaration,
    MachineSnapshotRequest,
    RegisterMachineRequest,
    RegistrationOutcome,
    RegistrationRecord,
    RegistrationRenewRequest,
    RegistrationStore,
    RetireMachineRequest,
    RetirementEvidenceReport,
    SnapshotPublishOutcome,
    SuccessorPrecheckRequest,
    SuccessorPrecheckResult,
)
from .scope_fence import (
    BumpScopeFencesRequest,
    ClearScopeTxRequest,
    CommitScopeRebuildRequest,
    ScopeFenceSnapshot,
    ScopeFenceStore,
    ScopeVectorSnapshot,
)
from .submission import (
    FinalizeSubmissionStepRequest,
    PreparedSubmission,
    SubmissionAbortResult,
    SubmissionPreview,
    SubmissionRequest,
    SubmissionResult,
    SubmissionService,
)
from .submission_pages import SubmissionManifest, SubmissionPage, SubmissionPagesStore
from .task_cell import (
    DetachedAttemptsPage,
    ReleaseDueRecord,
    TaskAggregate,
    TaskCellStore,
    TaskTombstone,
    TxDecisionRecord,
)
from .task_env import PersistedTaskEnv, decode_task_env_record
from .tx import ProjectTx

__all__ = (
    "ProjectStore",
    "ProjectTruthReader",
)

_READY_CATALOG_SCOPE_KEY = ScopeKey("ready:catalog")
_DEP_GRAPH_SCOPE_KEY = ScopeKey("dep:graph")

_INITIALIZE_ANY_CAPABILITIES = (
    PrincipalCapabilities.MUTATE_REGISTRATION
    | PrincipalCapabilities.SUBMIT_WORK
    | PrincipalCapabilities.MUTATE_QUEUE_CONTROL
)
_REPAIR_RANK_ANY_CAPABILITIES = PrincipalCapabilities.ADVANCE_OBLIGATION | PrincipalCapabilities.MUTATE_QUEUE_CONTROL


def _require_actor(actor: VerifiedActor) -> VerifiedActor:
    if not isinstance(actor, VerifiedActor):
        raise ValidationError(
            "invalid_actor",
            f"actor must be a VerifiedActor, got {type(actor).__name__}.",
        )
    return actor


def _require_any_capability(
    actor: VerifiedActor,
    allowed: PrincipalCapabilities,
    *,
    fallback_required: PrincipalCapabilities,
    operation: str,
) -> VerifiedActor:
    checked = _require_actor(actor)
    if (checked.capabilities & allowed) == PrincipalCapabilities(0):
        raise CapabilityDeniedError(
            principal=checked.principal,
            delegator=checked.delegator,
            required=fallback_required,
            granted=checked.capabilities,
            operation=operation,
        )
    return checked


def _decode_task_env_spec(raw: Any) -> TaskEnvSpec:
    return decode_task_env_record(raw).spec


@dataclass(frozen=True, slots=True)
class _ProjectServices:
    """Bundle of ``project_id``-scoped services wired around shared primitives."""

    project_id: ProjectId
    scope_fences: ScopeFenceStore
    project_tx: ProjectTx
    dependency_graph: DependencyGraphStore
    gather_store: GatherStore
    submission_service: SubmissionService
    execution_claim_service: ExecutionClaimService
    execution_lifecycle_service: ExecutionLifecycleService
    reconcile_service: ReconcileService
    queue_control_service: QueueControlService
    cleanup_service: CleanupService
    group_control_service: GroupControlService


class ProjectTruthReader:
    """Pure read-only facade over all Format-7 ``.qexp`` shared truth surfaces.

    Every method executes safely under ``storage.read_only_guard()`` with zero
    writes and zero lock-file creation.
    """

    def __init__(
        self,
        layout: ProjectLayout | Path,
        *,
        storage: DurableStore,
        locks: ProjectLockManager | None = None,
        staging: StagingArea | None = None,
        config_store: ProjectConfigStore | None = None,
        lease_policy_store: LeasePolicyStore | None = None,
        blob_store: ProjectBlobStore | None = None,
        rank_authority: RankAuthorityStore | None = None,
        task_store: TaskCellStore | None = None,
        group_store: GroupCellStore | None = None,
        registration_store: RegistrationStore | None = None,
        obligation_store: ObligationStore | None = None,
        submission_pages: SubmissionPagesStore | None = None,
        project_id_resolver: Callable[[], ProjectId] | None = None,
        scope_fences_resolver: Callable[[bool], ScopeFenceStore] | None = None,
        dependency_graph_resolver: Callable[[], DependencyGraphStore] | None = None,
        gather_store_resolver: Callable[[], GatherStore] | None = None,
    ) -> None:
        self._layout = layout if isinstance(layout, ProjectLayout) else ProjectLayout(lexical_absolute_path(layout))
        self._storage = storage
        self._locks = locks if locks is not None else ProjectLockManager(self._layout)
        self._staging = staging if staging is not None else StagingArea(self._layout.tmp_dir, "project", "reader")
        self._config_store = (
            config_store
            if config_store is not None
            else ProjectConfigStore(self._layout, storage=self._storage, locks=self._locks)
        )
        self._lease_policy_store = (
            lease_policy_store
            if lease_policy_store is not None
            else LeasePolicyStore(self._layout, storage=self._storage, locks=self._locks)
        )
        self._blob_store = (
            blob_store
            if blob_store is not None
            else ProjectBlobStore(self._layout, storage=self._storage, locks=self._locks)
        )
        self._rank_authority = (
            rank_authority
            if rank_authority is not None
            else RankAuthorityStore(self._layout, storage=self._storage, locks=self._locks, staging=self._staging)
        )
        self._task_store = (
            task_store
            if task_store is not None
            else TaskCellStore(
                self._layout,
                storage=self._storage,
                locks=self._locks,
                blob_store=self._blob_store,
                staging=self._staging,
            )
        )
        self._group_store = (
            group_store
            if group_store is not None
            else GroupCellStore(self._layout, storage=self._storage, locks=self._locks, staging=self._staging)
        )
        self._registration_store = (
            registration_store
            if registration_store is not None
            else RegistrationStore(self._layout, storage=self._storage, locks=self._locks, staging=self._staging)
        )
        self._obligation_store = (
            obligation_store
            if obligation_store is not None
            else ObligationStore(self._layout, storage=self._storage, locks=self._locks, staging=self._staging)
        )
        self._submission_pages = (
            submission_pages
            if submission_pages is not None
            else SubmissionPagesStore(
                self._layout,
                storage=self._storage,
                locks=self._locks,
                staging=self._staging,
                blob_store=self._blob_store,
            )
        )
        self._project_id_resolver = project_id_resolver
        self._scope_fences_resolver = scope_fences_resolver
        self._dependency_graph_resolver = dependency_graph_resolver
        self._gather_store_resolver = gather_store_resolver
        self._init_lock = threading.RLock()
        self._cached_project_id: ProjectId | None = None
        self._cached_scope_fences: ScopeFenceStore | None = None
        self._cached_dependency_graph: DependencyGraphStore | None = None
        self._cached_gather_store: GatherStore | None = None

    @property
    def layout(self) -> ProjectLayout:
        return self._layout

    @property
    def shared_root(self) -> Path:
        return self._layout.shared_root

    @property
    def cached_project_id(self) -> ProjectId | None:
        return self._cached_project_id

    def _resolve_project_id(self, *, blocking: bool = True) -> ProjectId:
        if self._cached_project_id is not None:
            return self._cached_project_id
        if blocking and self._project_id_resolver is not None:
            pid = self._project_id_resolver()
            self._cached_project_id = pid
            return pid
        return self.read_project_identity(blocking=blocking).project_id

    def _scope_fences(self, *, blocking: bool = True) -> ScopeFenceStore:
        if self._scope_fences_resolver is not None:
            return self._scope_fences_resolver(blocking)
        if self._cached_scope_fences is not None:
            return self._cached_scope_fences
        if not self._init_lock.acquire(blocking=blocking):
            raise FailClosedError(
                "schema_lock_unavailable",
                "Scope fence initialization lock contended.",
                reason=project_reason(ProjectReasonCode.LOCK_CONTENDED),
            )
        try:
            if self._cached_scope_fences is None:
                self._cached_scope_fences = ScopeFenceStore(
                    self._layout,
                    project_id=self._resolve_project_id(blocking=blocking),
                    storage=self._storage,
                    locks=self._locks,
                    staging=self._staging,
                )
            return self._cached_scope_fences
        finally:
            self._init_lock.release()

    def _dependency_graph(self) -> DependencyGraphStore:
        if self._dependency_graph_resolver is not None:
            return self._dependency_graph_resolver()
        with self._init_lock:
            if self._cached_dependency_graph is None:
                self._cached_dependency_graph = DependencyGraphStore(
                    self._layout,
                    project_id=self._resolve_project_id(),
                    storage_store=self._storage,
                    locks=self._locks,
                    task_store=self._task_store,
                    staging=self._staging,
                )
            return self._cached_dependency_graph

    def _gather_store(self) -> GatherStore:
        if self._gather_store_resolver is not None:
            return self._gather_store_resolver()
        with self._init_lock:
            if self._cached_gather_store is None:
                self._cached_gather_store = GatherStore(
                    self._layout,
                    project_id=self._resolve_project_id(),
                    storage=self._storage,
                    locks=self._locks,
                    task_store=self._task_store,
                    group_store=self._group_store,
                    registration_store=self._registration_store,
                    scope_fences=self._scope_fences(),
                    staging=self._staging,
                )
            return self._cached_gather_store

    # --- Format, identity & policy ---

    def read_project_schema(self) -> ProjectSchema:
        return validate_project_schema(
            self._layout.shared_root,
            storage=self._storage,
            locks=self._locks.hierarchy,
        )

    def read_project_identity(self, *, blocking: bool = True) -> ProjectIdentity:
        identity = read_project_identity(
            self._layout.shared_root,
            storage=self._storage,
            locks=self._locks.hierarchy,
            blocking=blocking,
        )
        self._cached_project_id = identity.project_id
        return identity

    def read_mount_qualification(self) -> MountQualificationRecord | None:
        return self._config_store.read_mount_qualification()

    def read_lease_policy(self) -> LeasePolicy:
        return self._lease_policy_store.read_lease_policy()

    def read_launch_handoff_policy(self) -> LaunchHandoffPolicy:
        return self._config_store.read_launch_handoff_policy()

    def read_progress_policy(self) -> ProgressPolicy:
        return self._config_store.read_progress_policy()

    # --- Scope fences ---

    def read_scope_catalog(self, *, ensure_durable: bool = False) -> ScopeFenceSnapshot:
        snapshot = self._scope_fences().read_scope_fence(
            _READY_CATALOG_SCOPE_KEY,
            ensure_durable=ensure_durable,
        )
        if snapshot is None:
            raise FailClosedError(
                "scope_catalog_missing",
                f"Missing authoritative ready:catalog ScopeFence under {self._layout.shared_root}.",
                reason=project_reason(ProjectReasonCode.INVARIANT_VIOLATION),
            )
        return snapshot

    def read_scope_fence(
        self,
        scope_key: ScopeKey,
        *,
        ensure_durable: bool = False,
        admit_attempt: Callable[[int], Callable[[int], None] | None] | None = None,
        admit_meta_batch: Callable[[], bool] | None = None,
        blocking: bool = True,
    ) -> ScopeFenceSnapshot | None:
        return self._scope_fences(blocking=blocking).read_scope_fence(
            scope_key,
            ensure_durable=ensure_durable,
            admit_attempt=admit_attempt,
            admit_meta_batch=admit_meta_batch,
            blocking=blocking,
        )

    def read_scope_vector(
        self,
        scope_keys: Sequence[ScopeKey],
        *,
        ensure_durable: bool = False,
        admit_attempt: Callable[[int], Callable[[int], None] | None] | None = None,
        admit_meta_batch: Callable[[], bool] | None = None,
        blocking: bool = True,
    ) -> ScopeVectorSnapshot:
        return self._scope_fences(blocking=blocking).read_scope_vector(
            scope_keys,
            ensure_durable=ensure_durable,
            admit_attempt=admit_attempt,
            admit_meta_batch=admit_meta_batch,
            blocking=blocking,
        )

    # --- Tasks, leases, decisions, detached attempts, releases & tombstones ---

    def read_task(
        self,
        task_id: TaskId,
        *,
        ensure_durable: bool = False,
    ) -> TaskAggregate | None:
        return self._task_store.read_task(task_id, ensure_durable=ensure_durable)

    def read_task_tombstone(
        self,
        task_id: TaskId,
        *,
        ensure_durable: bool = False,
    ) -> TaskTombstone | None:
        return self._task_store.read_tombstone(task_id, ensure_durable=ensure_durable)

    def read_task_lease(
        self,
        task_id: TaskId,
        fencing_token: FencingToken,
        *,
        ensure_durable: bool = False,
    ) -> TaskLeaseRecord | None:
        del ensure_durable
        return read_task_lease(
            self._layout,
            storage=self._storage,
            task_id=task_id,
            fencing_token=fencing_token,
        )

    def read_task_env_record(
        self,
        task_id: TaskId,
        *,
        ensure_durable: bool = False,
    ) -> PersistedTaskEnv | None:
        task = self._task_store.read_task(task_id, ensure_durable=ensure_durable)
        if task is None:
            return None
        spec_payload = self._task_store.resolve_spec_payload(task)
        if spec_payload is None:
            return None
        if "env_ref" in spec_payload and spec_payload["env_ref"] is not None:
            env_ref = spec_payload["env_ref"]
            if not isinstance(env_ref, str):
                raise ValidationError("invalid_env_ref", "spec.env_ref must be a string blob reference.")
            return decode_task_env_record(self._blob_store.read_json(env_ref))
        if "env" in spec_payload and spec_payload["env"] is not None:
            raw_env = spec_payload["env"]
            if isinstance(raw_env, str):
                return decode_task_env_record(self._blob_store.read_json(raw_env))
            return decode_task_env_record(raw_env)
        return None

    def read_task_env(
        self,
        task_id: TaskId,
        *,
        ensure_durable: bool = False,
    ) -> TaskEnvSpec | None:
        record = self.read_task_env_record(task_id, ensure_durable=ensure_durable)
        return None if record is None else record.spec

    def read_task_decision(
        self,
        task_id: TaskId,
        tx_id: TxId,
        *,
        ensure_durable: bool = False,
    ) -> TxDecisionRecord | None:
        return self._task_store.lookup_tx_decision(task_id, tx_id, ensure_durable=ensure_durable)

    def iter_verified_cold_tx_decisions(
        self,
        task_id: TaskId,
        *,
        snapshot: TaskAggregate | None = None,
        ensure_durable: bool = False,
        max_records: int = 256,
    ) -> tuple[tuple[TxDecisionRecord, ...], bool]:
        """Read verified cold ``tx_decisions`` up to ``max_records``; returns ``(records, truncated)``."""
        head = snapshot if snapshot is not None else self._task_store.read_task(task_id, ensure_durable=ensure_durable)
        if head is None:
            return (), False
        root = head.tx_decisions.cold_index_root
        if head.tx_decisions.cold_count == 0 or root is None or head.cell_incarnation is None or head.rev is None:
            return (), False
        entries = self._task_store.collect_verified_cold_index_entries(task_id, root, ensure_durable=ensure_durable)
        truncated = len(entries) > max_records
        out: list[TxDecisionRecord] = []
        for entry_tx, expected_sha256 in entries[:max_records]:
            out.append(
                self._task_store.read_verified_cold_decision(
                    head, entry_tx, expected_sha256=expected_sha256, ensure_durable=ensure_durable
                )
            )
        return tuple(out), truncated

    def find_historical_terminal_decision(
        self,
        task_id: TaskId,
        attempt_id: AttemptId,
        *,
        ensure_durable: bool = True,
    ) -> TxDecisionRecord | None:
        return self._task_store.find_historical_terminal_decision(task_id, attempt_id, ensure_durable=ensure_durable)

    def find_terminal_decision_for_attempt(
        self,
        task_id: TaskId,
        attempt_id: AttemptId,
        *,
        snapshot: TaskAggregate | None = None,
        ensure_durable: bool = True,
    ) -> TxDecisionRecord | None:
        return self._task_store.find_terminal_decision_for_attempt(
            task_id, attempt_id, snapshot=snapshot, ensure_durable=ensure_durable
        )

    def read_detached_attempts_page(
        self,
        task_id: TaskId,
        page_ref: str,
        *,
        expected_digest: Digest | None = None,
        ensure_durable: bool = False,
    ) -> DetachedAttemptsPage:
        return self._task_store.read_detached_attempts_page(
            task_id,
            page_ref,
            expected_digest=expected_digest,
            ensure_durable=ensure_durable,
        )

    def read_release_due(
        self,
        task_id: TaskId,
        effect_id: str,
        *,
        ensure_durable: bool = False,
    ) -> ReleaseDueRecord | None:
        return self._task_store.read_release_due(task_id, effect_id, ensure_durable=ensure_durable)

    # --- Groups ---

    def read_group(
        self,
        group_name: GroupName,
        *,
        ensure_durable: bool = False,
    ) -> GroupAggregate | None:
        return self._group_store.read_group(group_name, ensure_durable=ensure_durable)

    def read_group_interval_page(
        self,
        group_name: GroupName,
        page_ref: str,
        *,
        expected_digest: Digest | None = None,
        ensure_durable: bool = False,
    ) -> GroupIntervalPage:
        return self._group_store.read_interval_page(
            group_name,
            page_ref,
            expected_digest=expected_digest,
            ensure_durable=ensure_durable,
        )

    # --- Submissions ---

    def read_submission_manifest(
        self,
        op_id: OperationId,
        *,
        ensure_durable: bool = False,
    ) -> SubmissionManifest | None:
        return self._submission_pages.read_manifest(op_id, ensure_durable=ensure_durable)

    def read_submission_page(
        self,
        op_id: OperationId,
        page_index: int,
        *,
        ensure_durable: bool = False,
    ) -> SubmissionPage:
        return self._submission_pages.read_page(op_id, page_index, ensure_durable=ensure_durable)

    # --- Dependency graph ---

    def read_dependency_graph(self, *, ensure_durable: bool = False) -> DependencyGraphSnapshot:
        return self._dependency_graph().read_dependency_graph(ensure_durable=ensure_durable)

    def read_dependency_tx(
        self,
        tx_ref: str,
        *,
        expected_digest: Digest | None = None,
        ensure_durable: bool = False,
    ) -> DependencyEdgeTx:
        return self._dependency_graph().read_dependency_tx(
            tx_ref,
            expected_digest=expected_digest,
            ensure_durable=ensure_durable,
        )

    def read_dependency_edge_page(
        self,
        page_ref: str,
        *,
        expected_digest: Digest | None = None,
        ensure_durable: bool = False,
    ) -> DependencyEdgePage:
        return self._dependency_graph().read_dependency_edge_page(
            page_ref,
            expected_digest=expected_digest,
            ensure_durable=ensure_durable,
        )

    # --- Gather & rank authority ---

    def read_gather_slot(
        self,
        machine_name: MachineName,
        *,
        ensure_durable: bool = False,
    ) -> GatherSlotSnapshot:
        return self._gather_store().read_gather_slot(machine_name, ensure_durable=ensure_durable)

    def read_rank_authority(self, *, ensure_durable: bool = False) -> RankBounds:
        return self._rank_authority.read_bounds(ensure_durable=ensure_durable)

    # --- Obligations ---

    def read_retired_obligation(
        self, obligation_id: OperationId, *, generation: Generation | int = 1
    ) -> Mapping[str, Any] | None:
        return self._obligation_store.read_retired_obligation(obligation_id, generation=generation)

    def read_obligation_item(
        self,
        obligation_id: OperationId,
        *,
        ensure_durable: bool = False,
    ) -> ObligationRecord | None:
        return self._obligation_store.read_obligation_item(obligation_id, ensure_durable=ensure_durable)

    def read_obligation_outbox(self, *, ensure_durable: bool = False) -> ObligationOutboxSnapshot:
        return self._obligation_store.read_obligation_outbox(ensure_durable=ensure_durable)

    def read_obligation_outbox_page(
        self,
        page_ref: str,
        *,
        expected_digest: Digest | None = None,
        ensure_durable: bool = False,
    ) -> ObligationOutboxPage:
        return self._obligation_store.read_obligation_outbox_page(
            page_ref,
            expected_digest=expected_digest,
            ensure_durable=ensure_durable,
        )

    # --- Machines & blobs ---

    def read_machine_record(self, machine_name: MachineName) -> MachineDeclaration | None:
        return self._registration_store.read_machine_record(machine_name)

    def read_machine_registration(
        self,
        machine_name: MachineName,
        *,
        ensure_durable: bool = False,
    ) -> RegistrationRecord | None:
        return self._registration_store.read_machine_registration(
            machine_name,
            ensure_durable=ensure_durable,
        )

    def read_machine_state(
        self,
        machine_name: MachineName,
        section: MachineStateSection,
    ) -> Mapping[str, Any] | None:
        return self._registration_store.read_machine_state(machine_name, section)

    def list_eligible_machine_names(self, *, ensure_durable: bool = False) -> tuple[MachineName, ...]:
        """Return sorted registered machine names whose current registration status is ``eligible``."""
        machines_dir = self._layout.machines_dir
        try:
            entries = sorted(os.listdir(machines_dir))
        except FileNotFoundError:
            return ()
        eligible: list[MachineName] = []
        for name in entries:
            try:
                mname = MachineName(name)
            except ValidationError:
                continue
            reg = self.read_machine_registration(mname, ensure_durable=ensure_durable)
            if reg is not None and reg.status == "eligible":
                eligible.append(mname)
        return tuple(eligible)

    def read_blob(
        self,
        blob_ref: str,
        *,
        expected_digest: Digest | None = None,
    ) -> Mapping[str, Any]:
        return self._blob_store.read_json(blob_ref, expected_digest=expected_digest)


class ProjectStore:
    """Sole public write facade for the L1 ``project`` shared authority kernel."""

    def __init__(
        self,
        shared_root: Path | str,
        *,
        storage: DurableStore,
        projection_sink: ProjectionSink = NULL_PROJECTION_SINK,
        locks: ProjectLockManager | None = None,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self._layout = ProjectLayout(lexical_absolute_path(shared_root))
        self._storage = storage
        self._projection_sink = projection_sink
        self._locks = locks if locks is not None else ProjectLockManager(self._layout)
        self._now_fn = now_fn
        self._staging = StagingArea(self._layout.tmp_dir, "project", "store")

        self._config_store = ProjectConfigStore(self._layout, storage=self._storage, locks=self._locks)
        self._lease_policy_store = LeasePolicyStore(self._layout, storage=self._storage, locks=self._locks)
        self._blob_store = ProjectBlobStore(self._layout, storage=self._storage, locks=self._locks)
        self._rank_authority = RankAuthorityStore(
            self._layout,
            storage=self._storage,
            locks=self._locks,
            staging=self._staging,
        )
        self._task_store = TaskCellStore(
            self._layout,
            storage=self._storage,
            locks=self._locks,
            blob_store=self._blob_store,
            staging=self._staging,
        )
        self._group_store = GroupCellStore(
            self._layout,
            storage=self._storage,
            locks=self._locks,
            staging=self._staging,
        )
        self._registration_store = RegistrationStore(
            self._layout,
            storage=self._storage,
            locks=self._locks,
            staging=self._staging,
        )
        self._obligation_store = ObligationStore(
            self._layout,
            storage=self._storage,
            locks=self._locks,
            staging=self._staging,
        )
        self._submission_pages = SubmissionPagesStore(
            self._layout,
            storage=self._storage,
            locks=self._locks,
            staging=self._staging,
            blob_store=self._blob_store,
        )

        self._services_lock = threading.Lock()
        self._cached_services: _ProjectServices | None = None

        self._reader = ProjectTruthReader(
            self._layout,
            storage=self._storage,
            locks=self._locks,
            staging=self._staging,
            config_store=self._config_store,
            lease_policy_store=self._lease_policy_store,
            blob_store=self._blob_store,
            rank_authority=self._rank_authority,
            task_store=self._task_store,
            group_store=self._group_store,
            registration_store=self._registration_store,
            obligation_store=self._obligation_store,
            submission_pages=self._submission_pages,
            project_id_resolver=lambda: self._services().project_id,
            scope_fences_resolver=lambda blocking=True: self._services(blocking=blocking).scope_fences,
            dependency_graph_resolver=lambda: self._services().dependency_graph,
            gather_store_resolver=lambda: self._services().gather_store,
        )

    @property
    def reader(self) -> ProjectTruthReader:
        return self._reader

    @property
    def layout(self) -> ProjectLayout:
        return self._layout

    @property
    def locks(self) -> ProjectLockManager:
        return self._locks

    def _build_services(self, project_id: ProjectId) -> _ProjectServices:
        scope_fences = ScopeFenceStore(
            self._layout,
            project_id=project_id,
            storage=self._storage,
            locks=self._locks,
            staging=self._staging,
        )
        project_tx = ProjectTx(
            self._layout,
            project_id=project_id,
            storage=self._storage,
            locks=self._locks,
            scope_fences=scope_fences,
            projection_sink=self._projection_sink,
        )
        dependency_graph = DependencyGraphStore(
            self._layout,
            project_id=project_id,
            storage_store=self._storage,
            locks=self._locks,
            task_store=self._task_store,
            project_tx=project_tx,
            staging=self._staging,
        )
        gather_store = GatherStore(
            self._layout,
            project_id=project_id,
            storage=self._storage,
            locks=self._locks,
            task_store=self._task_store,
            group_store=self._group_store,
            registration_store=self._registration_store,
            scope_fences=scope_fences,
            project_tx=project_tx,
            staging=self._staging,
        )
        submission_service = SubmissionService(
            self._layout,
            project_id=project_id,
            storage=self._storage,
            locks=self._locks,
            scope_fences=scope_fences,
            blob_store=self._blob_store,
            rank_authority=self._rank_authority,
            task_store=self._task_store,
            group_store=self._group_store,
            obligation_store=self._obligation_store,
            pages_store=self._submission_pages,
            dependency_graph=dependency_graph,
            project_tx=project_tx,
            projection_sink=self._projection_sink,
        )
        claim_kwargs: dict[str, Any] = {
            "project_id": project_id,
            "storage": self._storage,
            "locks": self._locks,
            "task_store": self._task_store,
            "group_store": self._group_store,
            "gather_store": gather_store,
            "registration_store": self._registration_store,
            "obligation_store": self._obligation_store,
            "scope_fences": scope_fences,
            "project_tx": project_tx,
            "config_store": self._config_store,
            "lease_policy_store": self._lease_policy_store,
            "submission_pages": self._submission_pages,
            "staging": self._staging,
        }
        if self._now_fn is not None:
            claim_kwargs["now_fn"] = self._now_fn
        execution_claim_service = ExecutionClaimService(self._layout, **claim_kwargs)
        execution_lifecycle_service = ExecutionLifecycleService(
            self._layout,
            project_id=project_id,
            storage=self._storage,
            locks=self._locks,
            task_store=self._task_store,
            lease_policy_store=self._lease_policy_store,
            project_tx=project_tx,
            projection_sink=self._projection_sink,
        )
        reconcile_service = ReconcileService(
            self._layout,
            project_id=project_id,
            storage=self._storage,
            locks=self._locks,
            task_store=self._task_store,
            project_tx=project_tx,
        )
        queue_control_service = QueueControlService(
            self._layout,
            project_id=project_id,
            storage=self._storage,
            locks=self._locks,
            task_store=self._task_store,
            group_store=self._group_store,
            rank_authority=self._rank_authority,
            scope_fences=scope_fences,
            pages_store=self._submission_pages,
            project_tx=project_tx,
            projection_sink=self._projection_sink,
            staging=self._staging,
        )
        cleanup_service = CleanupService(
            self._layout,
            project_id=project_id,
            storage=self._storage,
            locks=self._locks,
            scope_fences=scope_fences,
            blob_store=self._blob_store,
            task_store=self._task_store,
            registration_store=self._registration_store,
            obligation_store=self._obligation_store,
            dependency_graph=dependency_graph,
            project_tx=project_tx,
            projection_sink=self._projection_sink,
            staging=self._staging,
        )
        group_control_service = GroupControlService(
            self._layout,
            project_id=project_id,
            storage=self._storage,
            locks=self._locks,
            scope_fences=scope_fences,
            group_store=self._group_store,
            task_store=self._task_store,
            obligation_store=self._obligation_store,
            pages_store=self._submission_pages,
            submission_service=submission_service,
            lifecycle_service=execution_lifecycle_service,
            project_tx=project_tx,
            projection_sink=self._projection_sink,
        )
        return _ProjectServices(
            project_id=project_id,
            scope_fences=scope_fences,
            project_tx=project_tx,
            dependency_graph=dependency_graph,
            gather_store=gather_store,
            submission_service=submission_service,
            execution_claim_service=execution_claim_service,
            execution_lifecycle_service=execution_lifecycle_service,
            reconcile_service=reconcile_service,
            queue_control_service=queue_control_service,
            cleanup_service=cleanup_service,
            group_control_service=group_control_service,
        )

    def _services(self, *, blocking: bool = True) -> _ProjectServices:
        cached = self._cached_services
        if cached is not None:
            return cached
        if not self._services_lock.acquire(blocking=blocking):
            raise FailClosedError(
                "schema_lock_unavailable",
                "Project services initialization lock contended.",
                reason=project_reason(ProjectReasonCode.LOCK_CONTENDED),
            )
        try:
            if self._cached_services is None:
                cached_pid = self._reader.cached_project_id
                pid = (
                    cached_pid
                    if cached_pid is not None
                    else self._reader.read_project_identity(blocking=blocking).project_id
                )
                self._cached_services = self._build_services(pid)
            return self._cached_services
        finally:
            self._services_lock.release()

    def _scan_observed_queue_ranks(self) -> tuple[int, ...]:
        tasks_dir = self._layout.tasks_dir
        if not tasks_dir.is_dir():
            return ()
        observed: list[int] = []
        for name in sorted(os.listdir(tasks_dir)):
            try:
                task_id = TaskId(name)
            except ValidationError:
                continue
            task = self._task_store.read_task(task_id)
            if task is not None and task.scheduling.queue_rank is not None:
                observed.append(task.scheduling.queue_rank)
        return tuple(observed)

    # --- Format, Init & Config ---

    def initialize_project(
        self,
        *,
        actor: VerifiedActor,
        project_id: ProjectId | str | None = None,
        updated_at: datetime | None = None,
    ) -> ProjectIdentity:
        """Initialize Format-7 shared root with zero-symlink canonicalization (AA-03)."""
        _require_any_capability(
            actor,
            _INITIALIZE_ANY_CAPABILITIES,
            fallback_required=PrincipalCapabilities.MUTATE_REGISTRATION,
            operation="initialize_project",
        )
        identity = initialize_shared_root(
            self._layout.shared_root,
            storage=self._storage,
            project_id=project_id,
            created_at=updated_at,
            locks=self._locks.hierarchy,
        )
        with self._services_lock:
            if self._cached_services is None or self._cached_services.project_id != identity.project_id:
                self._cached_services = self._build_services(identity.project_id)
            services = self._cached_services
        if services.scope_fences.read_scope_fence(_READY_CATALOG_SCOPE_KEY, ensure_durable=False) is None:
            with (
                self._locks.shared(self._locks.schema_key(), create=False),
                self._locks.exclusive(self._locks.scope_key(_READY_CATALOG_SCOPE_KEY)),
            ):
                if services.scope_fences.read_scope_fence(_READY_CATALOG_SCOPE_KEY, ensure_durable=False) is None:
                    services.scope_fences.commit_scope_rebuild(
                        CommitScopeRebuildRequest(
                            scope_key=_READY_CATALOG_SCOPE_KEY,
                            expected_rev=ExpectedRevision(Revision(0)),
                            tx_id=TxId("init-ready-catalog"),
                            covered_rev=1,
                            domain_meta={"owner_keys_digest": canonical_json_digest([])},
                            updated_at=identity.created_at,
                        ),
                        actor=actor,
                    )
        if services.scope_fences.read_scope_fence(_DEP_GRAPH_SCOPE_KEY, ensure_durable=False) is None:
            with (
                self._locks.shared(self._locks.schema_key(), create=False),
                self._locks.exclusive(self._locks.scope_key(_DEP_GRAPH_SCOPE_KEY)),
            ):
                if services.scope_fences.read_scope_fence(_DEP_GRAPH_SCOPE_KEY, ensure_durable=False) is None:
                    services.scope_fences.commit_scope_rebuild(
                        CommitScopeRebuildRequest(
                            scope_key=_DEP_GRAPH_SCOPE_KEY,
                            expected_rev=ExpectedRevision(Revision(0)),
                            tx_id=TxId("init-dep-graph"),
                            covered_rev=1,
                            domain_meta={"covered_graph_rev": 0},
                            updated_at=identity.created_at,
                        ),
                        actor=actor,
                    )
        return identity

    def validate_project_contract(self) -> ProjectSchema:
        return validate_project_schema(
            self._layout.shared_root,
            storage=self._storage,
            locks=self._locks.hierarchy,
        )

    def write_mount_qualification(
        self,
        cert: MountQualificationRecord,
        *,
        actor: VerifiedActor,
        fence: MutationFence | None = None,
    ) -> MountQualificationRecord:
        _require_actor(actor).require(
            PrincipalCapabilities.MUTATE_REGISTRATION,
            operation="write_mount_qualification",
        )
        return self._config_store.write_mount_qualification(cert, mutation_fence=fence)

    def read_launch_handoff_policy(self) -> LaunchHandoffPolicy:
        return self._config_store.read_launch_handoff_policy()

    def save_launch_handoff_policy(
        self,
        policy: LaunchHandoffPolicy,
        *,
        actor: VerifiedActor,
        fence: MutationFence | None = None,
    ) -> LaunchHandoffPolicy:
        _require_actor(actor).require(
            PrincipalCapabilities.MUTATE_REGISTRATION,
            operation="save_launch_handoff_policy",
        )
        return self._config_store.save_launch_handoff_policy(policy, mutation_fence=fence)

    def update_launch_handoff_policy(
        self,
        updater: Callable[[LaunchHandoffPolicy], LaunchHandoffPolicy],
        *,
        actor: VerifiedActor,
        fence: MutationFence | None = None,
    ) -> tuple[LaunchHandoffPolicy, LaunchHandoffPolicy]:
        _require_actor(actor).require(
            PrincipalCapabilities.MUTATE_REGISTRATION,
            operation="update_launch_handoff_policy",
        )
        return self._config_store.update_launch_handoff_policy(updater, mutation_fence=fence)

    def read_progress_policy(self) -> ProgressPolicy:
        return self._config_store.read_progress_policy()

    def save_progress_policy(
        self,
        policy: ProgressPolicy,
        *,
        actor: VerifiedActor,
        fence: MutationFence | None = None,
    ) -> ProgressPolicy:
        _require_actor(actor).require(
            PrincipalCapabilities.MUTATE_REGISTRATION,
            operation="save_progress_policy",
        )
        return self._config_store.save_progress_policy(policy, mutation_fence=fence)

    def save_lease_policy(
        self,
        policy: LeasePolicy,
        *,
        actor: VerifiedActor,
        fence: MutationFence | None = None,
    ) -> LeasePolicy:
        _require_actor(actor).require(
            PrincipalCapabilities.MUTATE_REGISTRATION,
            operation="save_lease_policy",
        )
        return self._lease_policy_store.save_lease_policy(policy, mutation_fence=fence)

    def update_lease_policy(
        self,
        updater: Callable[[LeasePolicy], LeasePolicy],
        *,
        actor: VerifiedActor,
        fence: MutationFence | None = None,
    ) -> tuple[LeasePolicy, LeasePolicy]:
        _require_actor(actor).require(
            PrincipalCapabilities.MUTATE_REGISTRATION,
            operation="update_lease_policy",
        )
        return self._lease_policy_store.update_lease_policy(updater, mutation_fence=fence)

    # --- W: Submission / Rank / Dependencies / Gather / Queue & Group Controls ---

    def preview_submission(
        self,
        req: SubmissionRequest,
        *,
        actor: VerifiedActor,
    ) -> SubmissionPreview:
        return self._services().submission_service.preview_submission(req, actor=actor)

    def validate_submission_prerequisites(
        self,
        req: SubmissionRequest,
        *,
        actor: VerifiedActor,
    ) -> None:
        self._services().submission_service.validate_submission_prerequisites(req, actor=actor)

    def lookup_existing_submission(
        self,
        req: SubmissionRequest,
        *,
        actor: VerifiedActor,
        strict_raw_idempotency: bool = False,
    ) -> PreparedSubmission | None:
        return self._services().submission_service.lookup_existing_submission(
            req,
            actor=actor,
            strict_raw_idempotency=strict_raw_idempotency,
        )

    def prepare_submission(
        self,
        req: SubmissionRequest,
        *,
        actor: VerifiedActor,
        updated_at: datetime | str | None = None,
        fence: MutationFence | None = None,
        strict_raw_idempotency: bool = False,
    ) -> PreparedSubmission:
        return self._services().submission_service.prepare_submission(
            req,
            actor=actor,
            updated_at=updated_at,
            mutation_fence=fence,
            strict_raw_idempotency=strict_raw_idempotency,
        )

    def continue_submission(
        self,
        op_id: OperationId,
        prepared_rev: ExpectedRevision,
        *,
        actor: VerifiedActor,
        require_registered_actor: bool = False,
        updated_at: datetime | str | None = None,
        fence: MutationFence | None = None,
    ) -> SubmissionResult:
        return self._services().submission_service.continue_submission(
            op_id,
            prepared_rev,
            actor=actor,
            require_registered_actor=require_registered_actor,
            updated_at=updated_at,
            mutation_fence=fence,
        )

    def abort_submission(
        self,
        op_id: OperationId,
        prepared_rev: ExpectedRevision,
        *,
        reason: ReasonRef,
        actor: VerifiedActor,
        updated_at: datetime | str | None = None,
        fence: MutationFence | None = None,
    ) -> SubmissionAbortResult:
        return self._services().submission_service.abort_submission(
            op_id,
            prepared_rev,
            reason=reason,
            actor=actor,
            updated_at=updated_at,
            mutation_fence=fence,
        )

    def finalize_submission_step(
        self,
        req: FinalizeSubmissionStepRequest,
        *,
        budget: WorkBudget,
        actor: VerifiedActor,
        fence: MutationFence | None = None,
    ) -> ObligationBusinessStepResult:
        return self._services().submission_service.finalize_submission_step(
            req,
            budget=budget,
            actor=actor,
            fence=fence,
        )

    def edit_dependencies(
        self,
        req: DependencyEditRequest,
        *,
        actor: VerifiedActor,
        updated_at: datetime | str | None = None,
        fence: MutationFence | None = None,
    ) -> DependencyGraphDecision:
        return self._services().dependency_graph.edit_dependencies(
            req,
            actor=actor,
            updated_at=updated_at,
            mutation_fence=fence,
        )

    def materialize_pending_dependency_tx(
        self,
        *,
        actor: VerifiedActor,
        max_txs: int | None = None,
        updated_at: datetime | str | None = None,
        fence: MutationFence | None = None,
    ) -> int:
        return self._services().dependency_graph.materialize_pending_dependency_tx(
            actor=actor,
            max_txs=max_txs,
            updated_at=updated_at,
            mutation_fence=fence,
        )

    def arm_gather(
        self,
        req: ArmGatherRequest,
        *,
        actor: VerifiedActor,
        updated_at: datetime | str | None = None,
        fence: MutationFence | None = None,
    ) -> GatherOutcome:
        return self._services().gather_store.arm_gather(
            req,
            actor=actor,
            updated_at=updated_at,
            mutation_fence=fence,
        )

    def ungather(
        self,
        task_id: TaskId,
        *,
        actor: VerifiedActor,
        expected_rev: ExpectedRevision | int | None = None,
        updated_at: datetime | str | None = None,
        fence: MutationFence | None = None,
    ) -> GatherOutcome:
        return self._services().gather_store.ungather(
            task_id,
            actor=actor,
            expected_rev=expected_rev,
            updated_at=updated_at,
            mutation_fence=fence,
        )

    def reconcile_gather_slot(
        self,
        machine_name: MachineName,
        *,
        now_utc: datetime,
        expected_gather_generation: Generation | None = None,
        actor: VerifiedActor,
        fence: MutationFence | None = None,
        machine_view: MachineView | None = None,
        target_structurally_infeasible: bool = False,
    ) -> GatherReconcileOutcome:
        return self._services().gather_store.reconcile_gather_slot(
            machine_name,
            now_utc=now_utc,
            expected_gather_generation=expected_gather_generation,
            actor=actor,
            fence=fence,
            machine_view=machine_view,
            target_structurally_infeasible=target_structurally_infeasible,
        )

    def repair_rank_authority(
        self,
        *,
        actor: VerifiedActor,
        observed_ranks: Sequence[int] | None = None,
        tx_id: TxId | None = None,
        fence: MutationFence | None = None,
    ) -> RankBounds:
        checked_actor = _require_any_capability(
            actor,
            _REPAIR_RANK_ANY_CAPABILITIES,
            fallback_required=PrincipalCapabilities.ADVANCE_OBLIGATION,
            operation="repair_rank_authority",
        )
        ranks = observed_ranks if observed_ranks is not None else self._scan_observed_queue_ranks()
        resolved_tx_id = tx_id if tx_id is not None else TxId(f"tx-repair-rank-{secrets.token_hex(8)}")
        return self._rank_authority.repair_rank_authority(
            ranks,
            tx_id=resolved_tx_id,
            actor=checked_actor,
            mutation_fence=fence,
        )

    def move_tasks(
        self,
        task_ids: Sequence[TaskId],
        *,
        position: Literal["front", "back"],
        actor: VerifiedActor,
        expected_revs: Mapping[TaskId, ExpectedRevision | int] | None = None,
        tx_id: TxId | None = None,
        updated_at: datetime | str | None = None,
        fence: MutationFence | None = None,
    ) -> QueueControlEnvelope:
        return self._services().queue_control_service.move_tasks(
            task_ids,
            position=position,
            actor=actor,
            expected_revs=expected_revs,
            tx_id=tx_id,
            updated_at=updated_at,
            fence=fence,
        )

    def expedite_tasks(
        self,
        task_ids: Sequence[TaskId],
        *,
        expedited: bool,
        actor: VerifiedActor,
        expected_revs: Mapping[TaskId, ExpectedRevision | int] | None = None,
        tx_id: TxId | None = None,
        updated_at: datetime | str | None = None,
        fence: MutationFence | None = None,
    ) -> QueueControlEnvelope:
        return self._services().queue_control_service.expedite_tasks(
            task_ids,
            expedited=expedited,
            actor=actor,
            expected_revs=expected_revs,
            tx_id=tx_id,
            updated_at=updated_at,
            fence=fence,
        )

    def pause_tasks(
        self,
        task_ids: Sequence[TaskId],
        *,
        actor: VerifiedActor,
        expected_revs: Mapping[TaskId, ExpectedRevision | int] | None = None,
        tx_id: TxId | None = None,
        updated_at: datetime | str | None = None,
        fence: MutationFence | None = None,
    ) -> QueueControlEnvelope:
        return self._services().queue_control_service.pause_tasks(
            task_ids,
            actor=actor,
            expected_revs=expected_revs,
            tx_id=tx_id,
            updated_at=updated_at,
            fence=fence,
        )

    def resume_tasks(
        self,
        task_ids: Sequence[TaskId],
        *,
        actor: VerifiedActor,
        expected_revs: Mapping[TaskId, ExpectedRevision | int] | None = None,
        tx_id: TxId | None = None,
        updated_at: datetime | str | None = None,
        fence: MutationFence | None = None,
    ) -> QueueControlEnvelope:
        return self._services().queue_control_service.resume_tasks(
            task_ids,
            actor=actor,
            expected_revs=expected_revs,
            tx_id=tx_id,
            updated_at=updated_at,
            fence=fence,
        )

    def set_task_placement(
        self,
        task_id: TaskId,
        placement: TaskPlacement,
        *,
        actor: VerifiedActor,
        expected_rev: ExpectedRevision | int | None = None,
        tx_id: TxId | None = None,
        updated_at: datetime | str | None = None,
        fence: MutationFence | None = None,
    ) -> QueueControlEnvelope:
        return self._services().queue_control_service.set_task_placement(
            task_id,
            placement,
            actor=actor,
            expected_rev=expected_rev,
            tx_id=tx_id,
            updated_at=updated_at,
            fence=fence,
        )

    def create_group(
        self,
        group_name: GroupName,
        *,
        worker_set: Mapping[str, Any] | None = None,
        observation_policy: Any | None = None,
        priority: GroupPriority | str = GroupPriority.NORMAL,
        actor: VerifiedActor,
        tx_id: TxId | None = None,
        updated_at: datetime | str | None = None,
        fence: MutationFence | None = None,
    ) -> GroupAggregate:
        return self._services().group_control_service.create_group(
            group_name,
            worker_set=worker_set,
            observation_policy=observation_policy,
            priority=priority,
            actor=actor,
            tx_id=tx_id,
            updated_at=updated_at,
            fence=fence,
        )

    def update_group_config(
        self,
        group_name: GroupName,
        *,
        observation_policy: Any | None = None,
        priority: GroupPriority | str | None = None,
        actor: VerifiedActor,
        tx_id: TxId | None = None,
        updated_at: datetime | str | None = None,
        fence: MutationFence | None = None,
    ) -> GroupAggregate:
        return self._services().group_control_service.update_group_config(
            group_name,
            observation_policy=observation_policy,
            priority=priority,
            actor=actor,
            tx_id=tx_id,
            updated_at=updated_at,
            fence=fence,
        )

    def pause_group(
        self,
        group_name: GroupName,
        *,
        actor: VerifiedActor,
        tx_id: TxId | None = None,
        updated_at: datetime | str | None = None,
        fence: MutationFence | None = None,
    ) -> GroupAggregate:
        return self._services().group_control_service.pause_group(
            group_name,
            actor=actor,
            tx_id=tx_id,
            updated_at=updated_at,
            fence=fence,
        )

    def resume_group(
        self,
        group_name: GroupName,
        *,
        actor: VerifiedActor,
        tx_id: TxId | None = None,
        updated_at: datetime | str | None = None,
        fence: MutationFence | None = None,
    ) -> GroupAggregate:
        return self._services().group_control_service.resume_group(
            group_name,
            actor=actor,
            tx_id=tx_id,
            updated_at=updated_at,
            fence=fence,
        )

    def update_group_workers(
        self,
        req: GroupWorkerUpdateRequest,
        *,
        actor: VerifiedActor,
        updated_at: datetime | str | None = None,
        fence: MutationFence | None = None,
    ) -> GroupAggregate:
        return self._services().group_control_service.update_group_workers(
            req,
            actor=actor,
            updated_at=updated_at,
            fence=fence,
        )

    def begin_group_cancel(
        self,
        group_name: GroupName,
        *,
        terminate_running: bool,
        actor: VerifiedActor,
        obligation_id: OperationId | None = None,
        tx_id: TxId | None = None,
        updated_at: datetime | str | None = None,
        fence: MutationFence | None = None,
    ) -> GroupCancelStarted:
        return self._services().group_control_service.begin_group_cancel(
            group_name,
            terminate_running=terminate_running,
            actor=actor,
            obligation_id=obligation_id,
            tx_id=tx_id,
            updated_at=updated_at,
            fence=fence,
        )

    def advance_group_cancel_step(
        self,
        req: GroupCancelStepRequest,
        *,
        budget: WorkBudget,
        actor: VerifiedActor,
        fence: MutationFence | None = None,
    ) -> ObligationBusinessStepResult:
        return self._services().group_control_service.advance_group_cancel_step(
            req,
            budget=budget,
            actor=actor,
            fence=fence,
        )

    def begin_worker_removal(
        self,
        group_name: GroupName,
        machine_name: MachineName,
        *,
        terminate_running: bool,
        actor: VerifiedActor,
        obligation_id: OperationId | None = None,
        tx_id: TxId | None = None,
        updated_at: datetime | str | None = None,
        fence: MutationFence | None = None,
    ) -> WorkerRemovalStarted:
        return self._services().group_control_service.begin_worker_removal(
            group_name,
            machine_name,
            terminate_running=terminate_running,
            actor=actor,
            obligation_id=obligation_id,
            tx_id=tx_id,
            updated_at=updated_at,
            fence=fence,
        )

    def complete_worker_removal_step(
        self,
        req: WorkerRemovalStepRequest,
        *,
        budget: WorkBudget,
        actor: VerifiedActor,
        fence: MutationFence | None = None,
    ) -> ObligationBusinessStepResult:
        return self._services().group_control_service.complete_worker_removal_step(
            req,
            budget=budget,
            actor=actor,
            fence=fence,
        )

    def escalate_worker_removal_terminate(
        self,
        group_name: GroupName,
        machine_name: MachineName,
        obligation_id: OperationId,
        *,
        expected_worker_state_epoch: int,
        actor: VerifiedActor,
        tx_id: TxId | None = None,
        updated_at: datetime | str | None = None,
        fence: MutationFence | None = None,
    ) -> bool:
        return self._services().group_control_service.escalate_worker_removal_terminate(
            group_name,
            machine_name,
            obligation_id,
            expected_worker_state_epoch=expected_worker_state_epoch,
            actor=actor,
            tx_id=tx_id,
            updated_at=updated_at,
            fence=fence,
        )

    def verify_worker_removal_obligation_binding(
        self,
        *,
        obligation_id: OperationId,
        group_name: GroupName,
        machine_name: MachineName,
        expected_worker_state_epoch: int,
        terminate_running: bool,
        cursor: Mapping[str, Any],
    ) -> bool:
        return self._services().group_control_service.verify_worker_removal_obligation_binding(
            obligation_id=obligation_id,
            group_name=group_name,
            machine_name=machine_name,
            expected_worker_state_epoch=expected_worker_state_epoch,
            terminate_running=terminate_running,
            cursor=cursor,
        )

    # --- E: Execution claim, lifecycle & reconcile ---

    def commit_claim(
        self,
        req: CommitClaimRequest,
        *,
        actor: VerifiedActor,
        fence: MutationFence | None = None,
    ) -> CommitClaimOutcome:
        return self._services().execution_claim_service.commit_claim(req, actor=actor, fence=fence)

    def renew_attempt_lease(
        self,
        req: RenewLeaseRequest,
        *,
        actor: VerifiedActor,
        fence: MutationFence | None = None,
    ) -> RenewLeaseOutcome:
        return self._services().execution_claim_service.renew_attempt_lease(req, actor=actor, fence=fence)

    def authorize_launch(
        self,
        req: AuthorizeLaunchRequest,
        *,
        actor: VerifiedActor,
        fence: MutationFence | None = None,
    ) -> AuthorizeLaunchOutcome:
        return self._services().execution_claim_service.authorize_launch(req, actor=actor, fence=fence)

    def consume_launch(
        self,
        claimant: LaunchClaimant,
        *,
        actor: VerifiedActor,
        updated_at: datetime | str | None = None,
        mutation_fence: MutationFence | None = None,
    ) -> ConsumeLaunchOutcome:
        return self._services().execution_claim_service.consume_launch(
            claimant,
            actor=actor,
            updated_at=updated_at,
            mutation_fence=mutation_fence,
        )

    def close_unconsumed_launch(
        self,
        req: CloseUnconsumedLaunchRequest,
        *,
        actor: VerifiedActor,
        fence: MutationFence | None = None,
    ) -> CloseLaunchOutcome:
        return self._services().execution_claim_service.close_unconsumed_launch(req, actor=actor, fence=fence)

    def sync_running_attempt(
        self,
        req: SyncRunningRequest,
        *,
        actor: VerifiedActor,
        fence: MutationFence | None = None,
    ) -> SyncRunningOutcome:
        return self._services().execution_lifecycle_service.sync_running_attempt(req, actor=actor, fence=fence)

    def commit_termination_signal(
        self,
        req: CommitTerminationRequest,
        *,
        actor: VerifiedActor,
        fence: MutationFence | None = None,
    ) -> CommitTerminationOutcome:
        return self._services().execution_lifecycle_service.commit_termination_signal(req, actor=actor, fence=fence)

    def commit_terminal(
        self,
        req: CommitTerminalRequest,
        *,
        actor: VerifiedActor,
        fence: MutationFence | None = None,
    ) -> CommitTerminalOutcome:
        return self._services().execution_lifecycle_service.commit_terminal(req, actor=actor, fence=fence)

    def commit_historical_terminal(
        self,
        req: CommitHistoricalTerminalRequest,
        *,
        actor: VerifiedActor,
        fence: MutationFence | None = None,
    ) -> CommitTerminalOutcome:
        return self._services().execution_lifecycle_service.commit_historical_terminal(req, actor=actor, fence=fence)

    def expire_prelaunch_claim(
        self,
        req: ExpirePrelaunchRequest,
        *,
        reclaimer_clock: ClockObservation,
        actor: VerifiedActor,
        fence: MutationFence | None = None,
    ) -> ExpireClaimOutcome:
        return self._services().execution_lifecycle_service.expire_prelaunch_claim(
            req,
            reclaimer_clock=reclaimer_clock,
            actor=actor,
            fence=fence,
        )

    def supersede_active_attempt(
        self,
        req: SupersedeRequest,
        *,
        actor: VerifiedActor,
        updated_at: datetime | str | None = None,
        fence: MutationFence | None = None,
    ) -> SupersedeOutcome:
        return self._services().execution_lifecycle_service.supersede_active_attempt(
            req,
            actor=actor,
            updated_at=updated_at,
            fence=fence,
        )

    def retry_task(
        self,
        task_id: TaskId,
        *,
        actor: VerifiedActor,
        expected_rev: ExpectedRevision | int | None = None,
        expected_phase: str | None = None,
        expected_failed_attempt_id: AttemptId | str | None = None,
        expected_group_name: GroupName | str | None = None,
        tx_id: TxId | None = None,
        updated_at: datetime | str | None = None,
        fence: MutationFence | None = None,
    ) -> TaskAggregate:
        return self._services().execution_lifecycle_service.retry_task(
            task_id,
            actor=actor,
            expected_rev=expected_rev,
            expected_phase=expected_phase,
            expected_failed_attempt_id=expected_failed_attempt_id,
            expected_group_name=expected_group_name,
            tx_id=tx_id,
            updated_at=updated_at,
            fence=fence,
        )

    def cancel_task(
        self,
        task_id: TaskId,
        *,
        terminate_running: bool,
        actor: VerifiedActor,
        expected_rev: ExpectedRevision | int | None = None,
        expected_phase: str | None = None,
        op_id: OperationId | None = None,
        tx_id: TxId | None = None,
        updated_at: datetime | str | None = None,
        fence: MutationFence | None = None,
    ) -> TaskAggregate:
        return self._services().execution_lifecycle_service.cancel_task(
            task_id,
            terminate_running=terminate_running,
            actor=actor,
            expected_rev=expected_rev,
            expected_phase=expected_phase,
            op_id=op_id,
            tx_id=tx_id,
            updated_at=updated_at,
            fence=fence,
        )

    def ack_release_due(
        self,
        task_id: TaskId,
        effect_id: str,
        *,
        actor: VerifiedActor,
        tx_id: TxId | None = None,
        updated_at: datetime | str | None = None,
        fence: MutationFence | None = None,
    ) -> AckReleaseOutcome:
        return self._services().execution_lifecycle_service.ack_release_due(
            task_id,
            effect_id,
            actor=actor,
            tx_id=tx_id,
            updated_at=updated_at,
            fence=fence,
        )

    def resolve_or_seal_tx(
        self,
        req: ReconcileTxRequest,
        *,
        actor: VerifiedActor,
        fence: MutationFence | None = None,
        updated_at: datetime | str | None = None,
    ) -> Resolution:
        return self._services().reconcile_service.resolve_or_seal_tx(
            req,
            actor=actor,
            fence=fence,
            updated_at=updated_at,
        )

    # --- G: Registration, cleanup, closed GC, obligations & ScopeFence handoff ---

    def register_machine(
        self,
        req: RegisterMachineRequest,
        *,
        actor: VerifiedActor,
        fence: MutationFence | None = None,
    ) -> RegistrationRecord:
        return self._registration_store.register_machine(
            req,
            actor=_require_actor(actor),
            mutation_fence=fence,
        )

    def validate_and_renew_registration(
        self,
        req: RegistrationRenewRequest,
        *,
        actor: VerifiedActor,
        fence: MutationFence | None = None,
        budget: WorkBudget | None = None,
    ) -> RegistrationOutcome:
        return self._registration_store.validate_and_renew_registration(
            req,
            actor=_require_actor(actor),
            mutation_fence=fence,
            budget=budget,
        )

    def publish_machine_snapshot(
        self,
        req: MachineSnapshotRequest,
        *,
        actor: VerifiedActor,
        fence: MutationFence | None = None,
    ) -> SnapshotPublishOutcome:
        return self._registration_store.publish_machine_snapshot(
            req,
            actor=_require_actor(actor),
            mutation_fence=fence,
        )

    def inspect_retirement_evidence(
        self,
        machine_name: MachineName,
        *,
        reclaimer_clock: ClockObservation,
        active_task_ids: Sequence[TaskId] = (),
        clock_skew_allowance_seconds: float = 0.0,
        now_utc: datetime | None = None,
        now_monotonic: float | None = None,
    ) -> RetirementEvidenceReport:
        return self._registration_store.inspect_retirement_evidence(
            machine_name,
            reclaimer_clock=reclaimer_clock,
            active_task_ids=active_task_ids,
            clock_skew_allowance_seconds=clock_skew_allowance_seconds,
            now_utc=now_utc,
            now_monotonic=now_monotonic,
        )

    def validate_cleanup_waivers(
        self,
        waivers: Mapping[str, str],
        *,
        offline_waivers: Mapping[str, str] = MappingProxyType({}),
        local_machine_name: MachineName | None = None,
        ensure_durable: bool = False,
        now_utc: datetime | None = None,
        reclaimer_clock: ClockObservation | None = None,
        clock_skew_allowance_seconds: float | None = None,
        now_monotonic: float | None = None,
    ) -> Mapping[str, str]:
        from .cleanup import validate_cleanup_waivers as _validate_waivers

        return _validate_waivers(
            self._registration_store,
            waivers,
            offline_waivers=offline_waivers,
            local_machine_name=local_machine_name,
            tasks=self._task_store,
            layout=self._layout,
            ensure_durable=ensure_durable,
            now_utc=now_utc,
            reclaimer_clock=reclaimer_clock,
            clock_skew_allowance_seconds=clock_skew_allowance_seconds,
            now_monotonic=now_monotonic,
        )

    def assess_cleanup_eligibility(
        self,
        task_ids: Sequence[TaskId],
        *,
        waived_unregistered_machines: Sequence[str] = (),
        waived_offline_machines: Sequence[str] = (),
    ) -> dict[str, Any]:
        return self._services().cleanup_service.assess_cleanup_eligibility(
            task_ids,
            waived_unregistered_machines=waived_unregistered_machines,
            waived_offline_machines=waived_offline_machines,
        )

    def precheck_successor_registration(
        self,
        req: SuccessorPrecheckRequest,
        *,
        now_utc: datetime | None = None,
    ) -> SuccessorPrecheckResult:
        return self._registration_store.precheck_successor_registration(req, now_utc=now_utc)

    def retire_machine(
        self,
        req: RetireMachineRequest,
        *,
        reclaimer_clock: ClockObservation,
        actor: VerifiedActor,
        fence: MutationFence | None = None,
    ) -> RegistrationRecord:
        return self._registration_store.retire_machine(
            req,
            reclaimer_clock=reclaimer_clock,
            actor=_require_actor(actor),
            mutation_fence=fence,
        )

    def prepare_task_cleanup(
        self,
        req: CleanupPrepareRequest,
        *,
        actor: VerifiedActor,
        updated_at: datetime | str | None = None,
        fence: MutationFence | None = None,
        verify_reverse_coverage: Callable[[TaskId], None] | None = None,
        reclaimer_clock: ClockObservation | None = None,
        clock_skew_allowance_seconds: float | None = None,
        now_monotonic: float | None = None,
    ) -> CleanupPrepared:
        return self._services().cleanup_service.prepare_task_cleanup(
            req,
            actor=actor,
            updated_at=updated_at,
            fence=fence,
            verify_reverse_coverage=verify_reverse_coverage,
            reclaimer_clock=reclaimer_clock,
            clock_skew_allowance_seconds=clock_skew_allowance_seconds,
            now_monotonic=now_monotonic,
        )

    def record_cleanup_ack(
        self,
        req: CleanupAckRequest,
        *,
        actor: VerifiedActor,
        fence: MutationFence | None = None,
    ) -> CleanupAckOutcome:
        return self._services().cleanup_service.record_cleanup_ack(req, actor=actor, fence=fence)

    def finalize_task_cleanup_step(
        self,
        req: FinalizeTaskCleanupStepRequest,
        *,
        budget: WorkBudget,
        actor: VerifiedActor,
        verify_reverse_coverage: Callable[[TaskId], ReasonRef | None] | None = None,
        fence: MutationFence | None = None,
    ) -> ObligationBusinessStepResult:
        return self._services().cleanup_service.finalize_task_cleanup_step(
            req,
            budget=budget,
            verify_reverse_coverage=verify_reverse_coverage,
            actor=actor,
            fence=fence,
        )

    def gc_unreferenced_blob(
        self,
        blob_ref: str,
        *,
        audit_proof: ClosedAuditProof,
        expected_stat: tuple[int, int, int] | os.stat_result,
        expected_submissions_dir_stamp: DirectoryStamp,
        actor: VerifiedActor,
        fence: MutationFence | None = None,
    ) -> bool:
        return self._services().cleanup_service.gc_unreferenced_blob(
            blob_ref,
            audit_proof=audit_proof,
            expected_stat=expected_stat,
            expected_submissions_dir_stamp=expected_submissions_dir_stamp,
            actor=actor,
            fence=fence,
        )

    def gc_orphan_task_artifact(
        self,
        task_id: TaskId,
        artifact_ref: str,
        *,
        actor: VerifiedActor,
        fence: MutationFence | None = None,
    ) -> bool:
        return self._services().cleanup_service.gc_orphan_task_artifact(
            task_id,
            artifact_ref,
            actor=actor,
            fence=fence,
        )

    def compact_authority_cell(
        self,
        cell_kind: CompactCellKind | str,
        entity_id: str,
        *,
        budget: WorkBudget,
        actor: VerifiedActor,
        fence: MutationFence | None = None,
        blocking: bool = True,
        result_out: list[CompactionOutcome] | None = None,
        expected_scope_project_id: ProjectId | None = None,
    ) -> int:
        try:
            services = self._services(blocking=blocking)
        except FailClosedError as exc:
            if result_out is not None and exc.reason == project_reason(ProjectReasonCode.LOCK_CONTENDED):
                result_out.append(CompactionOutcome(0, 0, False, True))
            raise
        return services.cleanup_service.compact_authority_cell(
            cell_kind,
            entity_id,
            budget=budget,
            actor=actor,
            fence=fence,
            blocking=blocking,
            result_out=result_out,
            expected_scope_project_id=expected_scope_project_id,
        )

    def gc_closed_tmp_generation(
        self,
        runtime_id: RuntimeId | str,
        build_gen: str,
        *,
        budget: WorkBudget,
        actor: VerifiedActor,
        fence: MutationFence | None = None,
    ) -> int:
        return self._services().cleanup_service.gc_closed_tmp_generation(
            runtime_id,
            build_gen,
            budget=budget,
            actor=actor,
            fence=fence,
        )

    def select_due_obligation(
        self,
        *,
        now_utc: datetime,
        local_deferrals: Mapping[str, datetime] | None = None,
        local_order: Sequence[tuple[int, str | None]] | None = None,
        draining_only: bool = False,
        target_obligation_id: OperationId | None = None,
        budget: WorkBudget | None = None,
        cursor: OutboxScanCursor | None = None,
    ) -> ObligationSelection:
        return self._obligation_store.select_due_obligation(
            now_utc=now_utc,
            local_deferrals=local_deferrals,
            local_order=local_order,
            draining_only=draining_only,
            target_obligation_id=target_obligation_id,
            budget=budget,
            cursor=cursor,
        )

    def commit_obligation_step(
        self,
        req: CommitObligationStepRequest,
        *,
        actor: VerifiedActor,
        fence: MutationFence | None = None,
        budget: WorkBudget | None = None,
    ) -> ObligationStepOutcome:
        return self._obligation_store.commit_obligation_step(
            req,
            actor=_require_actor(actor),
            mutation_fence=fence,
            budget=budget,
        )

    def reconcile_pending_sync(
        self,
        *,
        actor: VerifiedActor,
        fence: MutationFence | None = None,
        budget: WorkBudget | None = None,
    ) -> bool:
        try:
            return self._obligation_store.reconcile_pending_sync(
                actor=_require_actor(actor),
                mutation_fence=fence,
                budget=budget,
            )
        except _BudgetExhaustedError as exc:
            raise BudgetExhaustedError("budget_exhausted", str(exc) or "Obligation work budget exhausted.") from exc

    def confirm_outbox_tail(
        self,
        *,
        now_utc: datetime,
        checked_slot: ObligationKey | None,
        local_deferrals: Mapping[str, datetime] | None = None,
        local_machine_name: MachineName | None = None,
        budget: WorkBudget | None = None,
        cursor: OutboxScanCursor | None = None,
    ) -> OutboxTailProof:
        return self._obligation_store.confirm_outbox_tail(
            now_utc=now_utc,
            checked_slot=checked_slot,
            local_deferrals=local_deferrals,
            local_machine_name=local_machine_name,
            budget=budget,
            cursor=cursor,
        )

    def clear_scope_tx(
        self,
        req: ClearScopeTxRequest,
        *,
        actor: VerifiedActor,
        fence: MutationFence | None = None,
    ) -> ScopeFenceSnapshot:
        checked_actor = _require_actor(actor)
        checked_actor.require(PrincipalCapabilities.ADVANCE_OBLIGATION, operation="clear_scope_tx")
        return self._services().scope_fences.clear_scope_tx(
            req,
            actor=checked_actor,
            mutation_fence=fence,
        )

    def commit_scope_rebuild(
        self,
        req: CommitScopeRebuildRequest,
        *,
        actor: VerifiedActor,
        fence: MutationFence | None = None,
    ) -> ScopeFenceSnapshot:
        checked_actor = _require_actor(actor)
        checked_actor.require(PrincipalCapabilities.ADVANCE_OBLIGATION, operation="commit_scope_rebuild")
        return self._services().scope_fences.commit_scope_rebuild(
            req,
            actor=checked_actor,
            mutation_fence=fence,
        )

    def bump_scope_fences(
        self,
        req: BumpScopeFencesRequest,
        *,
        actor: VerifiedActor,
        fence: MutationFence | None = None,
    ) -> tuple[ScopeFenceSnapshot, ...]:
        checked_actor = _require_actor(actor)
        checked_actor.require(PrincipalCapabilities.ADVANCE_OBLIGATION, operation="bump_scope_fences")
        return self._services().scope_fences.bump_scope_fences(
            req,
            actor=checked_actor,
            mutation_fence=fence,
        )
