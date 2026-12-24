"""P0 fault-injection invariants for projection coverage, CoW publishing, and determinism.

Exercises real ``ProjectStore``, ``ScopeFenceStore``, ``ProjectionSinkImpl``,
``CoverageVerifier``, ``MonotonicProjectionPublisher``, ``ReadyIndex``,
``ObservationIndex``, ``ObservationQueryStore``,
``DependencyIndex``, ``QueueEngine``, ``handle_projection_repair``, and
``ProjectAuditEngine`` end-to-end with zero storage/lock mocking:

1. ``A X Y B`` 4-point cross-owner migration + ``AB-03`` ``ready:catalog`` /
   ``dep:graph`` fail-closed when ``covered_rev < rev`` and ``pending_empty``.
2. Cross-scope prerequisite completion race (``extra_prereq_scopes`` +
   ``DependencyIndex`` wakeup & corrupt-index escalation to ``ready:catalog``).
3. Out-of-order ``(task_rev, tombstone_bit)`` suppression, spilled CoW
   ``deletion_floors``, and full ``clear_all_floors`` clearing without resurrection.
4. Stalled writer help-repair (``reconcile_stalled_pending`` +
   ``handle_projection_repair``) with zero lock-order inversions and zombie seal.
5. 4x ``PYTHONHASHSEED`` isolated subprocess 16-shard determinism &
   ``machine_subset_id`` single-authority delegation.
6. Strict ``storage.read_only_guard()`` + ``chmod 0555``/``0444`` + missing lock
   file zero-write / zero-lock-creation degradation across all read surfaces.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.project.dependency_graph import DependencyGraphStore
from qqtools.plugins.qexp.project.submission import SubmissionItemInput
from qqtools.plugins.qexp.project.task_cell import TaskCellStore
from qqtools.plugins.qexp.projections.coverage import (
    COW_MANIFEST_MAX_BYTES,
    CoverageState,
    CoverageStatus,
    CoverageVector,
    CoverageVerifier,
    CowPageStore,
    DeletionFloor,
    LeafApplyResult,
    MonotonicDelta,
    MonotonicProjectionPublisher,
    ProjectionReasonCode,
    apply_monotonic_map_deltas,
    default_leaf_base_dir,
    projection_leaf_lock_key,
)
from qqtools.plugins.qexp.projections.dependencies import (
    DependencyIndex,
    dependency_shard_hex,
    dependency_shard_scope_key,
)
from qqtools.plugins.qexp.projections.observation import (
    ObservationIndex,
    ObservationQueryStore,
    ObservationRow,
    observation_shard_hex,
    observation_shard_scope_key,
)
from qqtools.plugins.qexp.projections.ready import (
    QueueEngine,
    QueueInspectQuery,
    ReadyIndex,
    eligibility_key_for_machines,
    ready_owner_dir,
)
from qqtools.plugins.qexp.projections.runner import ProjectAuditEngine, RunnerContext, handle_projection_repair
from qqtools.plugins.qexp.projections.sink import ProjectionSinkImpl

_UTC = datetime(2026, 12, 21, 23, 30, 0, tzinfo=timezone.utc)
_UTC_STR = "2026-12-21T23:30:00Z"
_PROJECT_ID = kernel.ProjectId("proj-g2-p0-a1")
_M1 = kernel.MachineName("gpu-01")
_M2 = kernel.MachineName("gpu-02")
_HOST_1 = kernel.HostId("host-1")
_HOST_2 = kernel.HostId("host-2")
_RT_1 = kernel.RuntimeId("1" * 64)
_RT_2 = kernel.RuntimeId("2" * 64)
_BOOT_1 = kernel.BootId("00000000-0000-4000-8000-000000000001")
_GRP_S1 = kernel.GroupName("grp-s1")
_GRP_S2 = kernel.GroupName("grp-s2")
_GRP_SPILL = kernel.GroupName("grp-spill")
_CATALOG_SCOPE = kernel.ScopeKey("ready:catalog")
_DEP_GRAPH_SCOPE = kernel.ScopeKey("dep:graph")
_REPO_SRC = str(project.lexical_absolute_path(__file__).parents[4] / "src")


def _actor(
    principal: kernel.PrincipalKind = kernel.PrincipalKind.LIVE_AGENT,
    *,
    machine: kernel.MachineName = _M1,
    runtime_id: kernel.RuntimeId = _RT_1,
    reg_gen: str = "reg-gen-1",
) -> kernel.VerifiedActor:
    caps = kernel.effective_capabilities(principal)
    needs_claim = kernel.PrincipalCapabilities.CLAIM_AND_RENEW in caps
    return kernel.VerifiedActor(
        principal=principal,
        machine_name=machine,
        capabilities=caps,
        runtime_id=runtime_id if needs_claim else None,
        executor_epoch=kernel.Epoch(1) if needs_claim else None,
        registration_generation=kernel.Incarnation(reg_gen) if needs_claim else None,
    )


def _tid(seed: int) -> kernel.TaskId:
    return kernel.TaskId.from_entropy(seed.to_bytes(8, "big"))


def _digest(label: str) -> kernel.Digest:
    return kernel.Digest(storage.canonical_json_digest({"label": label}))


def _budget(items: int = 64, ops: int = 256) -> kernel.WorkBudget:
    tick = [0]

    def _clock() -> int:
        tick[0] += 10_000
        return tick[0]

    return kernel.WorkBudget(
        kernel.WorkBudgetPolicy(items_limit=items, operations_limit=ops, initial_batch_size=min(4, items)),
        clock_ns=_clock,
    )


def _machine_view(
    machine: kernel.MachineName,
    *,
    visible: tuple[int, ...] = (0, 1, 2, 3),
    cpus: int = 8,
) -> kernel.MachineView:
    return kernel.MachineView(
        machine_name=machine,
        visible_gpus=visible,
        draining_gpus=(),
        reserved_gpus=(),
        external_busy_gpus=(),
        external_vram_policy=kernel.ExternalVramPolicy.SKIP_BUSY,
        unreserved_gpu_capacity=len(visible),
        unreserved_cpu_capacity=cpus,
        group_gpu_usage={},
    )


def _sel_ctx(
    machine: kernel.MachineName,
    *,
    free_capacity: int = 2,
    lane: kernel.Lane = kernel.Lane.GPU,
) -> kernel.SelectionContext:
    return kernel.SelectionContext(machine, lane, kernel.AdmissionRole.PRIMARY, None, free_capacity, {})


class _PausableForwardingSink:
    """Forwards ``on_committed_events`` to ``ProjectionSinkImpl`` or defers for crash simulation."""

    def __init__(self) -> None:
        self.target: ProjectionSinkImpl | None = None
        self.paused = False
        self.deferred: list[tuple[project.DomainEvent, ...]] = []

    def on_committed_events(self, events: tuple[project.DomainEvent, ...]) -> None:
        if self.paused:
            self.deferred.append(events)
            return
        if self.target is not None:
            self.target.on_committed_events(events)

    def flush(self) -> None:
        assert self.target is not None
        pending, self.deferred = self.deferred, []
        was_paused = self.paused
        self.paused = False
        try:
            for batch in pending:
                self.target.on_committed_events(batch)
        finally:
            self.paused = was_paused


class _RecordingLockHierarchy(storage.LockHierarchy):
    """Records nested lock acquisition edges to catch any rank/domain inversion."""

    def __init__(self) -> None:
        super().__init__()
        self.edges: list[tuple[tuple[str, int], tuple[str, int]]] = []

    def _record(self, key: storage.LockKey) -> None:
        held = self.held_locks()
        if held:
            top_key, _ = held[-1]
            self.edges.append(((top_key.domain, top_key.rank), (key.domain, key.rank)))

    def shared(self, key: storage.LockKey, *, blocking: bool = True, create: bool = False):  # type: ignore[override]
        self._record(key)
        return super().shared(key, blocking=blocking, create=create)

    def exclusive(self, key: storage.LockKey, *, blocking: bool = True, create: bool = False):  # type: ignore[override]
        self._record(key)
        return super().exclusive(key, blocking=blocking, create=create)


class _RecordingProjectStore(project.ProjectStore):
    """Asserts exact lock discipline across ``clear_scope_tx`` and ``resolve_or_seal_tx``."""

    def __init__(
        self,
        shared_root: Path,
        *,
        storage_store: storage.DurableStore,
        locks: project.ProjectLockManager | None = None,
        projection_sink: project.ProjectionSink | None = None,
    ) -> None:
        super().__init__(
            shared_root,
            storage=storage_store,
            locks=locks,
            projection_sink=projection_sink,
            require_class_a_for_multiwriter=False,
            now_fn=lambda: _UTC,
        )
        self.clear_held_snapshots: list[tuple[tuple[int, str], ...]] = []
        self.resolve_held_snapshots: list[tuple[tuple[int, str], ...]] = []

    def _held_snapshot(self) -> tuple[tuple[int, str], ...]:
        return tuple((key.rank, mode) for key, mode in self.locks.held_locks())

    def clear_scope_tx(
        self,
        req: project.ClearScopeTxRequest,
        *,
        actor: kernel.VerifiedActor,
        fence: storage.MutationFence | None = None,
    ) -> project.ScopeFenceSnapshot:
        held = self._held_snapshot()
        self.clear_held_snapshots.append(held)
        assert (10, "shared") in held
        assert any(rank in (80, 81) and mode == "exclusive" for rank, mode in held)
        assert all(rank != 90 for rank, _ in held)
        return super().clear_scope_tx(req, actor=actor, fence=fence)

    def resolve_or_seal_tx(
        self,
        req: project.ReconcileTxRequest,
        *,
        actor: kernel.VerifiedActor,
        fence: storage.MutationFence | None = None,
        updated_at: datetime | str | None = None,
    ) -> project.Resolution:
        held = self._held_snapshot()
        self.resolve_held_snapshots.append(held)
        assert held == ()
        return super().resolve_or_seal_tx(req, actor=actor, fence=fence, updated_at=updated_at)


class _Harness:
    """Real Format-7 ``ProjectStore`` wired to all real ``projections/`` components."""

    def __init__(
        self,
        tmp_path: Path,
        *,
        name: str = "shared",
        hierarchy: storage.LockHierarchy | None = None,
        store_factory: Callable[..., project.ProjectStore] | None = None,
    ) -> None:
        self.store = storage.DurableStore()
        self.root = tmp_path / name / ".qexp"
        self.fwd = _PausableForwardingSink()
        layout = project.ProjectLayout(self.root)
        self.locks = project.ProjectLockManager(layout, hierarchy=hierarchy)
        if store_factory is not None:
            self.proj = store_factory(self.root, storage_store=self.store, locks=self.locks, projection_sink=self.fwd)
        else:
            self.proj = project.ProjectStore(
                self.root,
                storage=self.store,
                locks=self.locks,
                projection_sink=self.fwd,
                require_class_a_for_multiwriter=False,
                now_fn=lambda: _UTC,
            )
        self.agent1 = _actor(kernel.PrincipalKind.LIVE_AGENT, machine=_M1, runtime_id=_RT_1, reg_gen="reg-gen-1")
        self.agent2 = _actor(kernel.PrincipalKind.LIVE_AGENT, machine=_M2, runtime_id=_RT_2, reg_gen="reg-gen-2")
        self.op = _actor(kernel.PrincipalKind.CLI, machine=_M1)
        self.proj.initialize_project(actor=self.agent1, project_id=_PROJECT_ID, updated_at=_UTC)
        self.layout = self.proj.layout
        self.proj.register_machine(
            project.RegisterMachineRequest(
                machine_name=_M1,
                runtime_id=_RT_1,
                shared_root=self.root,
                host_id=_HOST_1,
                registration_generation=kernel.Incarnation("reg-gen-1"),
                now_utc=_UTC,
            ),
            actor=self.agent1,
        )
        self.proj.register_machine(
            project.RegisterMachineRequest(
                machine_name=_M2,
                runtime_id=_RT_2,
                shared_root=self.root,
                host_id=_HOST_2,
                registration_generation=kernel.Incarnation("reg-gen-2"),
                now_utc=_UTC,
            ),
            actor=self.agent2,
        )
        self.fences = project.ScopeFenceStore(self.layout, project_id=_PROJECT_ID, storage=self.store, locks=self.locks)
        self.ready = ReadyIndex(
            self.layout, project_id=_PROJECT_ID, storage=self.store, locks=self.locks, project_store=self.proj
        )
        self.obs_idx = ObservationIndex(
            self.layout, project_id=_PROJECT_ID, storage=self.store, locks=self.locks, project_store=self.proj
        )
        self.dep_idx = DependencyIndex(
            self.layout, project_id=_PROJECT_ID, storage=self.store, locks=self.locks, project_store=self.proj
        )
        self.sink = ProjectionSinkImpl(
            self.proj,
            default_actor=self.agent1,
            ready_index=self.ready,
            observation_index=self.obs_idx,
            dependency_index=self.dep_idx,
            storage=self.store,
            locks=self.locks,
        )
        self.fwd.target = self.sink
        self.verifier = CoverageVerifier(
            self.layout,
            project_id=_PROJECT_ID,
            reader=self.proj.reader,
            storage=self.store,
            locks=self.locks.hierarchy,
        )
        self.obs_qs = ObservationQueryStore(
            self.obs_idx,
            verifier=self.verifier,
            reader=self.proj.reader,
            storage=self.store,
            locks=self.locks,
        )
        self.queue = QueueEngine(
            self.ready,
            obs_query_store=self.obs_qs,
            verifier=self.verifier,
            reader=self.proj.reader,
            storage=self.store,
            locks=self.locks,
        )

    def runner_ctx(self, *, now_utc: datetime = _UTC) -> RunnerContext:
        return RunnerContext(
            project_id=_PROJECT_ID,
            layout=self.layout,
            local_machine_name=_M1,
            store=self.proj,
            reader=self.proj.reader,
            now_utc=lambda: now_utc,
            locks=self.locks.hierarchy,
        )

    def clean_root_fence(self, scope_key: kernel.ScopeKey, tx_name: str, *, meta: dict[str, Any] | None = None) -> None:
        with self.locks.shared(self.locks.schema_key(), create=False):
            with self.locks.exclusive(self.locks.scope_key(scope_key)):
                cur = self.proj.reader.read_scope_fence(scope_key, ensure_durable=True)
                exp = kernel.ExpectedRevision(kernel.Revision(0) if cur is None else cur.rev)
                next_rev = 1 if cur is None else cur.rev.value + 1
                inc = cur.scope_incarnation if cur is not None else kernel.Incarnation(f"inc-{tx_name}")
                clear_ids = () if cur is None else tuple(it.tx_id for it in cur.pending.values())
                self.proj.commit_scope_rebuild(
                    project.CommitScopeRebuildRequest(
                        scope_key=scope_key,
                        expected_rev=exp,
                        tx_id=kernel.TxId(tx_name),
                        covered_rev=next_rev,
                        scope_incarnation=inc,
                        domain_meta=meta if meta is not None else ({} if cur is None else dict(cur.domain_meta)),
                        clear_tx_ids=clear_ids,
                        view_root=None if cur is None else cur.view_root,
                        view_root_digest=None if cur is None else cur.view_root_digest,
                        updated_at=_UTC,
                    ),
                    actor=self.agent1,
                )

    def rebuild_all_clean(self, *, extra_ready_owners: Sequence[kernel.ScopeKey] = ()) -> None:
        dep_graph = DependencyGraphStore(
            self.layout,
            project_id=_PROJECT_ID,
            storage_store=self.store,
            locks=self.locks,
            task_store=TaskCellStore(self.layout, storage=self.store, locks=self.locks),
        )
        snap = dep_graph.read_dependency_graph(ensure_durable=True)
        self.clean_root_fence(
            _CATALOG_SCOPE,
            "tx-clean-cat",
            meta={"owner_keys_digest": storage.canonical_json_digest([])},
        )
        self.clean_root_fence(
            _DEP_GRAPH_SCOPE,
            "tx-clean-dep",
            meta={"covered_graph_rev": snap.graph_rev},
        )
        for idx in range(project.OBSERVATION_SHARD_COUNT):
            self.obs_idx.rebuild_shard(f"{idx:02x}", actor=self.agent1, updated_at=_UTC)
        for idx in range(project.DEPENDENCY_SHARD_COUNT):
            self.dep_idx.rebuild_shard(f"{idx:02x}", actor=self.agent1, updated_at=_UTC)
        for sk in extra_ready_owners:
            self.ready.rebuild_owner(sk, actor=self.agent1, updated_at=_UTC)

    def submit_group_tasks(
        self,
        *,
        group: kernel.GroupName,
        names: tuple[str, ...],
        workers: dict[str, dict[str, Any]],
        paused: bool = False,
    ) -> tuple[kernel.TaskId, ...]:
        items = tuple(
            SubmissionItemInput(
                command=("python3", "-c", "pass"),
                working_directory="/tmp",
                lane=kernel.Lane.GPU,
                requested_gpus=1,
                name=name,
                placement=kernel.TaskPlacement(kernel.PlacementMode.GROUP),
            )
            for name in names
        )
        req = project.SubmissionRequest(
            items=items,
            target_group=group,
            create_group=True,
            worker_delta=workers,
        )
        prep = self.proj.prepare_submission(req, actor=self.op, updated_at=_UTC)
        res = self.proj.continue_submission(
            prep.operation_id,
            kernel.ExpectedRevision(prep.prepared_rev),
            actor=self.op,
            updated_at=_UTC,
        )
        if paused:
            self.proj.pause_tasks(res.task_ids, actor=self.op, updated_at=_UTC)
        return res.task_ids

    def submit_machine_task(
        self,
        *,
        name: str,
        machine: kernel.MachineName,
        paused: bool = False,
    ) -> kernel.TaskId:
        req = project.SubmissionRequest(
            items=(
                SubmissionItemInput(
                    command=("python3", "-c", "pass"),
                    working_directory="/tmp",
                    lane=kernel.Lane.GPU,
                    requested_gpus=1,
                    name=name,
                    placement=kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (machine,)),
                ),
            ),
        )
        prep = self.proj.prepare_submission(req, actor=self.op, updated_at=_UTC)
        res = self.proj.continue_submission(
            prep.operation_id,
            kernel.ExpectedRevision(prep.prepared_rev),
            actor=self.op,
            updated_at=_UTC,
        )
        (task_id,) = res.task_ids
        if paused:
            self.proj.pause_tasks((task_id,), actor=self.op, updated_at=_UTC)
        return task_id

    def _clock_obs(self, tag: str) -> kernel.ClockObservation:
        return kernel.ClockObservation(
            observation_id=f"clk-{tag}",
            provider=kernel.ClockProviderKind.CHRONY,
            observed_at=_UTC,
            monotonic_observed_at=time.monotonic(),
            boot_id=_BOOT_1,
            lower_error_seconds=0.01,
            upper_error_seconds=0.01,
            max_drift_rate=1e-4,
            provider_margin_seconds=0.05,
        )

    def start_task_running(
        self,
        task_id: kernel.TaskId,
        *,
        machine: kernel.MachineName = _M1,
        actor: kernel.VerifiedActor | None = None,
        host_id: kernel.HostId = _HOST_1,
        runtime_id: kernel.RuntimeId = _RT_1,
    ) -> tuple[kernel.AttemptId, kernel.FencingToken, kernel.ProcessIdentity]:
        use_actor = self.agent1 if actor is None else actor
        tag = task_id.value[-8:]
        acq_id = kernel.AcquisitionId(f"acq-{tag}")
        clock_obs = self._clock_obs(tag)
        claim = self.proj.commit_claim(
            project.CommitClaimRequest(
                task_id=task_id,
                tx_id=kernel.TxId(f"tx-claim-{tag}"),
                machine_name=machine,
                acquisition_id=acq_id,
                assigned_gpus=(0,),
                clock_observation=clock_obs,
                machine_view=kernel.MachineView(machine_name=machine, group_usage_known=True),
                updated_at=_UTC,
            ),
            actor=use_actor,
        )
        assert claim.status == "committed" and claim.active_claim is not None
        active = claim.active_claim
        launch_id = kernel.LaunchId(f"launch-{tag}")
        auth = self.proj.authorize_launch(
            project.AuthorizeLaunchRequest(
                task_id=task_id,
                tx_id=kernel.TxId(f"tx-auth-{tag}"),
                attempt_id=active.attempt_id,
                fencing_token=active.fencing_token,
                machine_name=machine,
                acquisition_id=acq_id,
                launch_id=launch_id,
                caller_clock=clock_obs,
                updated_at=_UTC,
            ),
            actor=use_actor,
        )
        assert auth.status == "authorized"
        claimant = kernel.LaunchClaimant(
            runtime_id=runtime_id,
            project_id=_PROJECT_ID,
            binding_gen=kernel.Incarnation("reg-gen-1" if machine == _M1 else "reg-gen-2"),
            acquisition_id=acq_id,
            attempt_id=active.attempt_id,
            fencing_token=active.fencing_token,
            launch_id=launch_id,
            runner_nonce=kernel.Nonce("a" * 16),
            host_id=host_id,
            boot_id=_BOOT_1,
            pid_ns=4026531836,
            wrapper_pid=4242,
            wrapper_start_ticks=99,
        )
        runner_actor = kernel.VerifiedActor(
            principal=kernel.PrincipalKind.RUNNER,
            machine_name=machine,
            capabilities=kernel.PrincipalCapabilities.CONSUME_LAUNCH_GATE,
            runtime_id=runtime_id,
            executor_epoch=kernel.Epoch(1),
            registration_generation=kernel.Incarnation("reg-gen-1" if machine == _M1 else "reg-gen-2"),
        )
        consumed = self.proj.consume_launch(claimant, actor=runner_actor, updated_at=_UTC)
        assert consumed.status is kernel.ConsumeLaunchStatus.FIRST_GRANTED
        proc = kernel.ProcessIdentity(
            host_id=host_id,
            boot_id=_BOOT_1,
            pid_ns=4026531836,
            wrapper_pid=4242,
            wrapper_start_ticks=99,
            process_group_id=4242,
            process_group_start_ticks=99,
        )
        sync = self.proj.sync_running_attempt(
            project.SyncRunningRequest(
                task_id=task_id,
                attempt_id=active.attempt_id,
                fencing_token=active.fencing_token,
                process_identity=proc,
                launch_claimant=claimant,
                running_at=_UTC,
            ),
            actor=use_actor,
        )
        assert sync.status == "committed"
        return active.attempt_id, active.fencing_token, proc

    def finish_running_task(
        self,
        task_id: kernel.TaskId,
        attempt_id: kernel.AttemptId,
        fencing_token: kernel.FencingToken,
        proc: kernel.ProcessIdentity,
        *,
        actor: kernel.VerifiedActor | None = None,
        terminal_phase: str = "succeeded",
    ) -> None:
        use_actor = self.agent1 if actor is None else actor
        term = self.proj.commit_terminal(
            project.CommitTerminalRequest(
                task_id=task_id,
                attempt_id=attempt_id,
                fencing_token=fencing_token,
                terminal_phase=terminal_phase,  # type: ignore[arg-type]
                completed_at=_UTC,
                exit_code=0 if terminal_phase == "succeeded" else 1,
                process_identity=proc,
            ),
            actor=use_actor,
        )
        assert term.status == "committed"


class _MapLeafApplier:
    """Minimal ``LeafApplier`` persisting CoW manifest maps and ``DeletionFloor``s."""

    def __init__(self, h: _Harness, scope_key: kernel.ScopeKey, incarnation: str) -> None:
        self._cow = CowPageStore(
            default_leaf_base_dir(h.layout, scope_key),
            project_id=_PROJECT_ID,
            domain=project.scope_domain(scope_key),
            scope_key=scope_key,
            storage=h.store,
        )
        self._locks = h.locks
        self._leaf_key = projection_leaf_lock_key(h.layout, scope_key)
        self._inc = incarnation
        self.next_rev = 0
        self.clear_flags: list[bool] = []

    def read_state(
        self,
        manifest_rel: str,
        manifest_digest: kernel.Digest | None,
    ) -> tuple[dict[str, dict[str, Any]], dict[str, DeletionFloor]]:
        raw = self._cow.read_manifest(manifest_rel, expected_digest=manifest_digest)
        entries = dict(raw.get("entries", {}))
        floors = {k: DeletionFloor.from_dict(v) for k, v in raw.get("deletion_floors", {}).items()}
        return entries, floors

    def apply_to_leaf(
        self,
        current_manifest: Mapping[str, Any] | None,
        deltas: Sequence[MonotonicDelta],
        *,
        clear_all_floors: bool,
    ) -> LeafApplyResult:
        self._locks.assert_held(self._locks.schema_key(), min_mode="shared")
        self._locks.assert_held(self._leaf_key, min_mode="exclusive")
        self.clear_flags.append(clear_all_floors)
        entries: Mapping[str, Mapping[str, Any]] = (
            {} if current_manifest is None else current_manifest.get("entries", {})
        )
        raw_floors: Mapping[str, Any] = {} if current_manifest is None else current_manifest.get("deletion_floors", {})
        floors = {k: DeletionFloor.from_dict(v) for k, v in raw_floors.items()}
        next_entries, next_floors, changed = apply_monotonic_map_deltas(
            entries,
            floors,
            deltas,
            clear_all_floors=clear_all_floors,
        )
        if not changed:
            return LeafApplyResult(view_root=None, view_root_digest=None, changed=False)
        self.next_rev += 1
        rel, digest = self._cow.write_manifest(
            incarnation=self._inc,
            rev=self.next_rev,
            page_refs=(),
            extra_fields={
                "entries": next_entries,
                "deletion_floors": {k: v.to_dict() for k, v in sorted(next_floors.items())},
            },
        )
        return LeafApplyResult(view_root=rel, view_root_digest=digest, changed=True)


def _chmod_tree(root: Path, dir_mode: int, file_mode: int) -> None:
    for dirpath, _dirnames, filenames in os.walk(root):
        for fname in filenames:
            os.chmod(Path(dirpath) / fname, file_mode)
    for dirpath, dirnames, _filenames in os.walk(root, topdown=False):
        for dname in dirnames:
            os.chmod(Path(dirpath) / dname, dir_mode)
    os.chmod(root, dir_mode)


def _snapshot_tree(root: Path) -> dict[str, tuple[int, int, int, int]]:
    snap: dict[str, tuple[int, int, int, int]] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        for name in sorted(dirnames) + sorted(filenames):
            path = Path(dirpath) / name
            st = os.lstat(path)
            snap[str(path.relative_to(root))] = (st.st_mode, st.st_ino, st.st_size, st.st_mtime_ns)
    return snap


def _ready_upsert(
    tx_id: kernel.TxId,
    task_id: kernel.TaskId,
    *,
    queue_rank: int,
    source_task_rev: int,
    ready_generation: int = 1,
) -> MonotonicDelta:
    return MonotonicDelta(
        tx_id=tx_id,
        entity_id=task_id.value,
        source_rev=(source_task_rev, 0),
        op="upsert",
        tombstone_bit=0,
        payload={
            "queue_rank": queue_rank,
            "task_id": task_id.value,
            "ready_generation": ready_generation,
            "source_task_rev": source_task_rev,
            "tombstone_bit": 0,
            "eligibility_key": "any",
            "lane": "gpu",
            "width": 1,
        },
    )


def _ready_delete(
    tx_id: kernel.TxId,
    task_id: kernel.TaskId,
    *,
    source_task_rev: int,
    permanent: bool = False,
) -> MonotonicDelta:
    bit = 1 if permanent else 0
    return MonotonicDelta(
        tx_id=tx_id,
        entity_id=task_id.value,
        source_rev=(source_task_rev, bit),
        op="delete",
        tombstone_bit=bit,  # type: ignore[arg-type]
    )


def _bump_task_fence(
    h: _Harness,
    scope_key: kernel.ScopeKey,
    tx_name: str,
    *,
    subject_id: str,
    min_source_rev: int = 1,
    op_kind: str = "upsert",
    permanent_delete: bool = False,
) -> project.ScopeFenceSnapshot:
    return h.proj.bump_scope_fences(
        project.BumpScopeFencesRequest(
            touches=(
                project.ScopeTouch(
                    scope_key=scope_key,
                    entity_kind="task",
                    subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
                    subject_id=subject_id,
                    min_source_rev=min_source_rev,
                    op_kind=op_kind,
                    permanent_delete=permanent_delete,
                ),
            ),
            tx_id=kernel.TxId(tx_name),
            updated_at=_UTC,
        ),
        actor=h.agent1,
    )[0]


def test_p0_a1_cross_owner_migration_a_x_y_b_four_points(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0-A1 #1a: A / X / Y / B migration points and V_before(A)->migrate->V_before(B) race."""
    h = _Harness(tmp_path, name="migrate")
    owner_a = kernel.ScopeKey(f"ready:machine.{_M1.value}")
    owner_b = kernel.ScopeKey(f"ready:machine.{_M2.value}")

    # Seed both tasks on owner B (gpu-02) while owner A (gpu-01) starts clean & empty.
    t_mig = h.submit_machine_task(name="mig-task", machine=_M2)
    t_before = h.submit_machine_task(name="pre-mig-task", machine=_M2)
    h.proj.pause_tasks((t_before,), actor=h.op, updated_at=_UTC)
    h.rebuild_all_clean(extra_ready_owners=(owner_a, owner_b))

    base_a = h.queue.probe_primary_demand(_machine_view(_M1), 2, "gpu")
    assert base_a.state is kernel.PrimaryDemandState.NO_PRIMARY_DEMAND
    assert base_a.witness is not None
    base_b = h.queue.probe_primary_demand(_machine_view(_M2), 2, "gpu")
    assert base_b.state is kernel.PrimaryDemandState.PRIMARY_DEMAND
    assert base_b.blocking_task_id == t_mig

    # Point A (migration completes BEFORE target fence / V_before scan starts):
    h.proj.resume_tasks((t_before,), actor=h.op, updated_at=_UTC)
    h.proj.set_task_placement(
        t_before,
        kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_M1,)),
        actor=h.op,
        tx_id=kernel.TxId("tx-point-a-move"),
        updated_at=_UTC,
    )
    status_a, vec_a, dirty_a = h.verifier.capture_vector("ready", (owner_a, owner_b))
    assert status_a is CoverageStatus.VERIFIED and dirty_a == () and vec_a is not None
    proof_a = h.verifier.finalize_proof(vec_a)
    assert proof_a.verdict is kernel.ProofVerdict.VERIFIED
    sel_a = h.queue.select_next(_sel_ctx(_M1), _machine_view(_M1))
    assert isinstance(sel_a.outcome, kernel.Selected) and sel_a.outcome.candidate.task_id == t_before
    # Pause t_before so remaining checks isolate t_mig cleanly.
    h.proj.pause_tasks((t_before,), actor=h.op, updated_at=_UTC)

    # Point X (mid-pending: fences bumped + truth committed, sink paused before publishing either owner):
    h.fwd.paused = True
    h.proj.set_task_placement(
        t_mig,
        kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_M1,)),
        actor=h.op,
        tx_id=kernel.TxId("tx-point-x-move"),
        updated_at=_UTC,
    )
    assert len(h.fwd.deferred) == 1
    status_x, vec_x, dirty_x = h.verifier.capture_vector("ready", (owner_a, owner_b))
    assert status_x is CoverageStatus.PENDING_WRITES
    assert vec_x is not None and vec_x.is_clean() is False
    assert {owner_a, owner_b, _CATALOG_SCOPE} <= set(dirty_x)
    res_x = h.verifier.finalize_proof(vec_x)
    assert res_x.verdict is kernel.ProofVerdict.INCOMPLETE and res_x.proof is None
    assert isinstance(h.queue.select_next(_sel_ctx(_M1), _machine_view(_M1)).outcome, kernel.Unresolved)
    assert isinstance(h.queue.select_next(_sel_ctx(_M2), _machine_view(_M2)).outcome, kernel.Unresolved)
    assert h.queue.probe_primary_demand(_machine_view(_M1), 2, "gpu").witness is None
    assert h.queue.probe_primary_demand(_machine_view(_M2), 2, "gpu").witness is None

    # Point Y (source owner B updated & cleared while target owner A + ready:catalog remain pending):
    orig_apply_ready = h.ready.apply_ready_deltas

    def _source_only_apply(
        scope_key: kernel.ScopeKey,
        tx_id: kernel.TxId,
        deltas: Sequence[MonotonicDelta],
        *,
        actor: kernel.VerifiedActor,
        **kwargs: Any,
    ) -> Any:
        if scope_key == owner_a:
            return "deferred_for_point_y"
        return orig_apply_ready(scope_key, tx_id, deltas, actor=actor, **kwargs)

    # Flush deferred batch while holding back owner_a publish AND catalog/obs clears via targeted sink call.
    deferred_events = h.fwd.deferred[0]
    b_only_events = tuple(ev for ev in deferred_events if isinstance(ev, project.TaskUpsertedEvent))
    assert len(b_only_events) == 1
    orig_obs_apply = h.obs_idx.apply_task_deltas
    monkeypatch.setattr(h.ready, "apply_ready_deltas", _source_only_apply)
    monkeypatch.setattr(h.obs_idx, "apply_task_deltas", lambda *a, **kw: "deferred_for_point_y")
    h.sink.on_committed_events(b_only_events)
    monkeypatch.setattr(h.ready, "apply_ready_deltas", orig_apply_ready)
    monkeypatch.setattr(h.obs_idx, "apply_task_deltas", orig_obs_apply)

    fence_b_mid = h.proj.reader.read_scope_fence(owner_b, ensure_durable=True)
    fence_a_mid = h.proj.reader.read_scope_fence(owner_a, ensure_durable=True)
    assert fence_b_mid is not None and fence_b_mid.pending_empty is True
    assert fence_a_mid is not None and fence_a_mid.pending_empty is False
    assert h.ready.read_owner_manifest(owner_b) is not None

    status_y, vec_y, dirty_y = h.verifier.capture_vector("ready", (owner_a, owner_b))
    assert status_y is CoverageStatus.PENDING_WRITES and vec_y is not None
    assert owner_a in dirty_y and _CATALOG_SCOPE in dirty_y
    res_y = h.verifier.finalize_proof(vec_y)
    assert res_y.verdict is kernel.ProofVerdict.INCOMPLETE and res_y.proof is None
    probe_b_y = h.queue.probe_primary_demand(_machine_view(_M2), 2, "gpu")
    assert probe_b_y.state is kernel.PrimaryDemandState.UNRESOLVED and probe_b_y.witness is None
    sel_a_y = h.queue.select_next(_sel_ctx(_M1), _machine_view(_M1))
    assert isinstance(sel_a_y.outcome, kernel.Unresolved) and sel_a_y.coverage_proof is None

    # Point B (complete target publish & catalog clear -> clean convergence):
    h.fwd.paused = False
    h.fwd.flush()
    status_b, vec_b, dirty_b = h.verifier.capture_vector("ready", (owner_a, owner_b))
    assert status_b is CoverageStatus.VERIFIED and dirty_b == () and vec_b is not None
    res_b = h.verifier.finalize_proof(vec_b)
    assert res_b.verdict is kernel.ProofVerdict.VERIFIED and res_b.proof is not None
    sel_a_b = h.queue.select_next(_sel_ctx(_M1), _machine_view(_M1))
    assert isinstance(sel_a_b.outcome, kernel.Selected) and sel_a_b.outcome.candidate.task_id == t_mig
    assert h.queue.probe_primary_demand(_machine_view(_M1), 2, "gpu").state is kernel.PrimaryDemandState.PRIMARY_DEMAND
    probe_b_b = h.queue.probe_primary_demand(_machine_view(_M2), 2, "gpu")
    assert probe_b_b.state is kernel.PrimaryDemandState.NO_PRIMARY_DEMAND and probe_b_b.witness is not None

    # True V_before(A) -> complete B->A migration -> V_before(B) interleaving:
    # A is sampled clean & empty BEFORE migration, then migration completes cleanly,
    # then B is sampled clean & empty AFTER migration. The assembled torn vector looks
    # clean locally (both A and B empty), yet Phase-2 finalize_proof MUST reject it as STALE.
    h.proj.set_task_placement(
        t_mig,
        kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_M2,)),
        actor=h.op,
        tx_id=kernel.TxId("tx-reset-to-b"),
        updated_at=_UTC,
    )
    st_a_torn, vec_a_torn, dirty_a_torn = h.verifier.capture_vector("ready", (owner_a,))
    assert st_a_torn is CoverageStatus.VERIFIED and dirty_a_torn == () and vec_a_torn is not None
    assert vec_a_torn.catalog_entry is not None

    h.proj.set_task_placement(
        t_mig,
        kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_M1,)),
        actor=h.op,
        tx_id=kernel.TxId("tx-interleaved-b-to-a"),
        updated_at=_UTC,
    )
    st_b_torn, vec_b_torn, dirty_b_torn = h.verifier.capture_vector("ready", (owner_b,), include_catalog=False)
    assert st_b_torn is CoverageStatus.PENDING_WRITES and dirty_b_torn == (_CATALOG_SCOPE,)
    assert vec_b_torn is not None and len(vec_b_torn.entries) == 1
    assert vec_b_torn.entries[0].pending_empty is True
    assert vec_b_torn.entries[0].covered_rev == vec_b_torn.entries[0].rev

    torn_v_before = CoverageVector(
        domain="ready",
        catalog_entry=vec_a_torn.catalog_entry,
        entries=tuple(sorted((*vec_a_torn.entries, *vec_b_torn.entries), key=lambda e: e.scope_key)),
    )
    assert torn_v_before.is_clean() is True
    stale_res = h.verifier.finalize_proof(torn_v_before)
    assert stale_res.verdict is kernel.ProofVerdict.STALE
    assert stale_res.status is CoverageStatus.CONCURRENT_CHANGE
    assert stale_res.proof is None
    assert stale_res.reason == ProjectionReasonCode.VECTOR_CHANGED.to_ref()
    assert owner_a in stale_res.dirty_scope_keys

    # Same true V_before(A) -> migrate B->A -> V_before(B) interleaving inside
    # QueueEngine.probe_primary_demand MUST refuse to mint PrimaryEmptinessWitness.
    h.proj.set_task_placement(
        t_mig,
        kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_M2,)),
        actor=h.op,
        tx_id=kernel.TxId("tx-reset-to-b-2"),
        updated_at=_UTC,
    )
    orig_capture = h.verifier.capture_vector
    injected = False

    def _torn_capture(
        domain: Any,
        scope_keys: Sequence[kernel.ScopeKey] | None = None,
        *,
        include_catalog: bool = True,
    ):
        nonlocal injected
        if not injected and domain == "ready" and scope_keys is not None and owner_a in scope_keys:
            injected = True
            sa, va, da = orig_capture("ready", (owner_a,), include_catalog=include_catalog)
            assert sa is CoverageStatus.VERIFIED and da == () and va is not None
            h.proj.set_task_placement(
                t_mig,
                kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_M1,)),
                actor=h.op,
                tx_id=kernel.TxId("tx-race-probe-b-to-a"),
                updated_at=_UTC,
            )
            remaining_keys = tuple(k for k in scope_keys if k != owner_a)
            if not remaining_keys:
                return sa, va, da
            sr, vr, dr = orig_capture("ready", remaining_keys, include_catalog=False)
            assert vr is not None
            assert all(e.pending_empty and e.covered_rev == e.rev for e in vr.entries)
            assert dr in ((), (_CATALOG_SCOPE,))
            merged = CoverageVector(
                domain="ready",
                catalog_entry=va.catalog_entry,
                entries=tuple(sorted((*va.entries, *vr.entries), key=lambda e: e.scope_key)),
            )
            assert merged.is_clean() is True
            return CoverageStatus.VERIFIED, merged, ()
        return orig_capture(domain, scope_keys, include_catalog=include_catalog)

    monkeypatch.setattr(h.verifier, "capture_vector", _torn_capture)
    raced_probe = h.queue.probe_primary_demand(_machine_view(_M1), 2, "gpu")
    assert injected is True
    assert raced_probe.state is kernel.PrimaryDemandState.UNRESOLVED
    assert raced_probe.witness is None


@pytest.mark.parametrize(
    ("domain", "catalog_scope", "entity_kind", "leaf_scope"),
    [
        ("ready", _CATALOG_SCOPE, "catalog", kernel.ScopeKey(f"ready:machine.{_M1.value}")),
        ("dependency", _DEP_GRAPH_SCOPE, "dependency", kernel.ScopeKey("dep:00")),
    ],
)
def test_p0_a1_ab03_catalog_and_dep_graph_fail_closed(
    tmp_path: Path,
    domain: str,
    catalog_scope: kernel.ScopeKey,
    entity_kind: str,
    leaf_scope: kernel.ScopeKey,
) -> None:
    """P0-A1 #1b (AB-03): covered_rev < fence.rev with pending_empty=True must reject VERIFIED."""
    h = _Harness(tmp_path, name=f"ab03-{domain}")
    h.rebuild_all_clean(extra_ready_owners=(kernel.ScopeKey(f"ready:machine.{_M1.value}"),))

    # Advance catalog fence to rev=20 while deliberately leaving covered_rev=19 and pending={}.
    cur = h.proj.reader.read_scope_fence(catalog_scope, ensure_durable=True)
    assert cur is not None
    step = 0
    tx_ids: list[kernel.TxId] = []
    rev = cur.rev.value
    while rev < 19:
        step += 1
        tx_id = kernel.TxId(f"ab03-{entity_kind}-{step}")
        tx_ids.append(tx_id)
        bumped = h.proj.bump_scope_fences(
            project.BumpScopeFencesRequest(
                touches=(
                    project.ScopeTouch(
                        scope_key=catalog_scope,
                        entity_kind=entity_kind,  # type: ignore[arg-type]
                        subject_id=f"s-{step}",
                        min_source_rev=step,
                        op_kind="upsert",
                    ),
                ),
                tx_id=tx_id,
                updated_at=_UTC,
            ),
            actor=h.agent1,
        )[0]
        rev = bumped.rev.value
    with h.locks.shared(h.locks.schema_key(), create=False), h.locks.exclusive(h.locks.scope_key(catalog_scope)):
        cleared = h.proj.clear_scope_tx(
            project.ClearScopeTxRequest(
                scope_key=catalog_scope,
                expected_rev=kernel.ExpectedRevision(kernel.Revision(19)),
                tx_id=kernel.TxId(f"ab03-{entity_kind}-clear"),
                clear_tx_ids=tuple(tx_ids),
                covered_rev=19,
                updated_at=_UTC,
            ),
            actor=h.agent1,
        )
    assert cleared.rev.value == 20
    assert cleared.covered_rev == 19
    assert cleared.pending_empty is True

    status, vec, dirty = h.verifier.capture_vector(domain, (leaf_scope,))  # type: ignore[arg-type]
    assert status is CoverageStatus.PENDING_WRITES
    assert vec is not None
    assert vec.catalog_entry is not None
    assert vec.catalog_entry.rev == 20
    assert vec.catalog_entry.covered_rev == 19
    assert vec.catalog_entry.pending_empty is True
    assert vec.is_clean() is False
    assert catalog_scope in dirty

    fin = h.verifier.finalize_proof(vec)
    assert fin.verdict is not kernel.ProofVerdict.VERIFIED
    assert fin.verdict is kernel.ProofVerdict.INCOMPLETE
    assert fin.envelope.state is CoverageState.INCOMPLETE
    assert fin.proof is None
    assert catalog_scope in fin.dirty_scope_keys

    without_cat = CoverageVector(domain=domain, catalog_entry=None, entries=vec.entries)  # type: ignore[arg-type]
    assert without_cat.is_clean() is False
    assert h.verifier.finalize_proof(without_cat).proof is None

    if domain == "ready":
        probe = h.queue.probe_primary_demand(_machine_view(_M1), 2, "gpu")
        assert probe.state is kernel.PrimaryDemandState.UNRESOLVED
        assert probe.witness is None


def test_p0_a1_cross_scope_prereq_completion_race_and_dep_wakeup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0-A1 #2: extra_prereq_scopes pinning, DependencyIndex wakeup, and corrupt fallback."""
    h = _Harness(tmp_path, name="prereq-race")
    s1 = kernel.ScopeKey(f"ready:group.{_GRP_S1.value}")
    s2 = kernel.ScopeKey(f"ready:group.{_GRP_S2.value}")

    (t1,) = h.submit_group_tasks(
        group=_GRP_S1,
        names=("prereq-t1",),
        workers={_M1.value: {"role": "primary", "state": "active", "gpu_limit_gpus": 4}},
    )
    (t2,) = h.submit_group_tasks(
        group=_GRP_S2,
        names=("downstream-t2",),
        workers={_M2.value: {"role": "primary", "state": "active", "gpu_limit_gpus": 4}},
    )
    h.proj.edit_dependencies(
        project.DependencyEditRequest(task_id=t2, depends_on_task_ids=(t1,)),
        actor=h.op,
    )
    h.rebuild_all_clean(extra_ready_owners=(s1, s2))
    att1, tok1, proc1 = h.start_task_running(t1, machine=_M1, actor=h.agent1, host_id=_HOST_1, runtime_id=_RT_1)
    p_obs = observation_shard_scope_key(t1)

    # While T1 is non-terminal, QueueEngine skips T2 AND pins T1's obs:<shard> in extra_prereq_scopes.
    sel_wait = h.queue.select_next(_sel_ctx(_M2), _machine_view(_M2))
    assert isinstance(sel_wait.outcome, kernel.Exhausted)
    assert sel_wait.skipped_dependencies_waiting == (t2,)
    assert sel_wait.pinned_prereq_scopes == (p_obs,)
    assert sel_wait.coverage_proof is not None
    assert p_obs in {e.scope_key for e in sel_wait.coverage_proof.extra_prereq_scopes}

    prim_wait = h.queue.probe_primary_demand(_machine_view(_M2), 2, "gpu")
    assert prim_wait.state is kernel.PrimaryDemandState.NO_PRIMARY_DEMAND
    assert prim_wait.witness is not None
    assert p_obs in prim_wait.witness.verified_scopes

    # Race: commit T1 terminal (through ProjectStore + ProjectionSinkImpl!) between Phase 1 and Phase 2.
    s2_fence_before = h.proj.reader.read_scope_fence(s2, ensure_durable=True)
    assert s2_fence_before is not None
    orig_finalize = h.verifier.finalize_proof
    completed_during_race = False

    def _complete_t1_before_finalize(
        vec: CoverageVector,
        *,
        extra_prereq_scope_keys: Sequence[kernel.ScopeKey] = (),
    ):
        nonlocal completed_during_race
        if not completed_during_race and p_obs in extra_prereq_scope_keys:
            completed_during_race = True
            h.finish_running_task(t1, att1, tok1, proc1, actor=h.agent1, terminal_phase="succeeded")
        return orig_finalize(vec, extra_prereq_scope_keys=extra_prereq_scope_keys)

    monkeypatch.setattr(h.verifier, "finalize_proof", _complete_t1_before_finalize)
    raced_sel = h.queue.select_next(_sel_ctx(_M2), _machine_view(_M2))
    assert completed_during_race is True
    assert isinstance(raced_sel.outcome, kernel.Unresolved)
    assert raced_sel.coverage_proof is None

    # DependencyIndex wakeup bumped S2's ready scope fence AND cleared wake-* synchronously.
    s2_fence_after = h.proj.reader.read_scope_fence(s2, ensure_durable=True)
    assert s2_fence_after is not None
    assert s2_fence_after.rev.value > s2_fence_before.rev.value
    assert s2_fence_after.pending_empty is True
    assert s2_fence_after.covered_rev == s2_fence_after.rev.value

    targets = h.dep_idx.resolve_wakeup_targets(t1)
    assert targets.fallback_bump_catalog is False
    assert t2 in targets.dependent_task_ids
    assert s2 in targets.ready_scope_keys

    # T2 becomes selectable immediately via synchronous ProjectionSinkImpl delivery (zero manual rebuild_owner).
    monkeypatch.setattr(h.verifier, "finalize_proof", orig_finalize)
    sel_ready = h.queue.select_next(_sel_ctx(_M2), _machine_view(_M2))
    assert isinstance(sel_ready.outcome, kernel.Selected)
    assert sel_ready.outcome.candidate.task_id == t2

    # Corrupting T1's dependency shard manifest escalates wakeup cleanly to ready:catalog.
    # (Tested in dedicated test below so Real Bug #2 on wake-* clearing does not mask it.)


def test_p0_a1_corrupt_dep_index_escalates_wakeup_to_catalog(tmp_path: Path) -> None:
    """P0-A1 #2b: corrupt dependency shard escalates terminal wakeup to ready:catalog."""
    h = _Harness(tmp_path, name="prereq-corrupt")
    s1 = kernel.ScopeKey(f"ready:group.{_GRP_S1.value}")
    s2 = kernel.ScopeKey(f"ready:group.{_GRP_S2.value}")
    (t1b,) = h.submit_group_tasks(
        group=_GRP_S1,
        names=("prereq-t1b",),
        workers={_M1.value: {"role": "primary", "state": "active", "gpu_limit_gpus": 4}},
    )
    (t2,) = h.submit_group_tasks(
        group=_GRP_S2,
        names=("downstream-t2",),
        workers={_M2.value: {"role": "primary", "state": "active", "gpu_limit_gpus": 4}},
    )
    h.proj.edit_dependencies(
        project.DependencyEditRequest(task_id=t2, depends_on_task_ids=(t1b,)),
        actor=h.op,
    )
    h.rebuild_all_clean(extra_ready_owners=(s1, s2))
    att1b, tok1b, proc1b = h.start_task_running(t1b, machine=_M1, actor=h.agent1, host_id=_HOST_1, runtime_id=_RT_1)
    dep_scope = dependency_shard_scope_key(t1b)
    dep_fence = h.proj.reader.read_scope_fence(dep_scope, ensure_durable=True)
    assert dep_fence is not None and dep_fence.view_root is not None
    dep_manifest = default_leaf_base_dir(h.layout, dep_scope) / dep_fence.view_root
    dep_manifest.write_bytes(b"{corrupt-dep-manifest")

    corrupt_targets = h.dep_idx.resolve_wakeup_targets(t1b)
    assert corrupt_targets.fallback_bump_catalog is True
    assert corrupt_targets.coverage.verdict is kernel.ProofVerdict.CORRUPT

    cat_before = h.proj.reader.read_scope_catalog(ensure_durable=True)
    h.finish_running_task(t1b, att1b, tok1b, proc1b, actor=h.agent1, terminal_phase="succeeded")
    cat_after = h.proj.reader.read_scope_catalog(ensure_durable=True)
    assert cat_after.rev.value > cat_before.rev.value
    assert cat_after.pending_empty is True
    assert cat_after.covered_rev == cat_after.rev.value


def test_p0_a1_submission_clears_ready_catalog_pending_intent(tmp_path: Path) -> None:
    """P0-A1 #1c: real submission through ProjectionSinkImpl must leave ready:catalog clean."""
    h = _Harness(tmp_path, name="sub-catalog-clean")
    owner = kernel.ScopeKey(f"ready:machine.{_M1.value}")
    h.rebuild_all_clean(extra_ready_owners=(owner,))
    h.submit_machine_task(name="sub-clean-task", machine=_M1)
    cat = h.proj.reader.read_scope_catalog(ensure_durable=True)
    assert cat.pending_empty is True, f"ready:catalog leaked pending intents: {list(cat.pending)}"
    assert cat.covered_rev == cat.rev.value


def test_p0_a1_out_of_order_tombstone_suppression_spill_and_floor_clear(tmp_path: Path) -> None:
    """P0-A1 #3: (rev, tombstone_bit) monotonicity, spilled deletion_floors, and clear_all_floors."""
    # (a) Out-of-order TaskCleanedEvent (6, 1) suppresses (6, 0) & (5, 0) via deletion_floors; clears on pending_empty.
    # Use a dedicated harness so synthetic _MapLeafApplier metadata on obs:0a never collides with real ObservationIndex shards.
    h_a = _Harness(tmp_path, name="ooo-tombstone-a")
    obs_scope = kernel.ScopeKey("obs:0a")
    _bump_task_fence(h_a, obs_scope, "tx-live", subject_id="task-clean-a", min_source_rev=6)
    _bump_task_fence(
        h_a, obs_scope, "tx-clean", subject_id="task-clean-a", min_source_rev=6, op_kind="delete", permanent_delete=True
    )
    _bump_task_fence(h_a, obs_scope, "tx-same", subject_id="task-clean-a", min_source_rev=6)
    bumped = _bump_task_fence(h_a, obs_scope, "tx-old", subject_id="task-clean-a", min_source_rev=5)

    applier = _MapLeafApplier(h_a, obs_scope, bumped.scope_incarnation.value)
    pub: MonotonicProjectionPublisher[MonotonicDelta] = MonotonicProjectionPublisher(
        h_a.proj,
        project_id=_PROJECT_ID,
        storage=h_a.store,
        locks=h_a.locks,
        scope_fences=h_a.fences,
    )
    assert (
        pub.publish_deltas(
            obs_scope,
            kernel.TxId("tx-live"),
            (
                MonotonicDelta(
                    kernel.TxId("tx-live"),
                    "task-clean-a",
                    (6, 0),
                    "upsert",
                    0,
                    {"source_task_rev": 6, "tombstone_bit": 0, "v": 6},
                ),
            ),
            applier=applier,
            actor=h_a.agent1,
        )
        == "published"
    )
    assert (
        pub.publish_deltas(
            obs_scope,
            kernel.TxId("tx-clean"),
            (MonotonicDelta(kernel.TxId("tx-clean"), "task-clean-a", (6, 1), "delete", 1),),
            applier=applier,
            actor=h_a.agent1,
        )
        == "published"
    )
    snap_mid = h_a.fences.read_scope_fence(obs_scope)
    assert snap_mid is not None and snap_mid.view_root is not None
    entries_mid, floors_mid = applier.read_state(snap_mid.view_root, snap_mid.view_root_digest)
    assert entries_mid == {}
    assert floors_mid == {"task-clean-a": DeletionFloor(rev=(6,), tombstone_bit=1)}

    assert (
        pub.publish_deltas(
            obs_scope,
            kernel.TxId("tx-same"),
            (
                MonotonicDelta(
                    kernel.TxId("tx-same"),
                    "task-clean-a",
                    (6, 0),
                    "upsert",
                    0,
                    {"source_task_rev": 6, "tombstone_bit": 0, "v": 6},
                ),
            ),
            applier=applier,
            actor=h_a.agent1,
        )
        == "noop_monotonic"
    )
    assert (
        pub.publish_deltas(
            obs_scope,
            kernel.TxId("tx-old"),
            (
                MonotonicDelta(
                    kernel.TxId("tx-old"),
                    "task-clean-a",
                    (5, 0),
                    "upsert",
                    0,
                    {"source_task_rev": 5, "tombstone_bit": 0, "v": 5},
                ),
            ),
            applier=applier,
            actor=h_a.agent1,
        )
        == "published"
    )
    snap_done = h_a.fences.read_scope_fence(obs_scope)
    assert snap_done is not None and snap_done.pending_empty is True
    assert snap_done.covered_rev == snap_done.rev.value
    assert snap_done.view_root is not None
    entries_done, floors_done = applier.read_state(snap_done.view_root, snap_done.view_root_digest)
    assert entries_done == {}
    assert floors_done == {}

    h = _Harness(tmp_path, name="ooo-tombstone")

    # (b) Large deletion_floors spill to CoW pages in ReadyIndex, block (6,0)/(5,0), then clear_all_floors.
    spill_scope = kernel.ScopeKey(f"ready:group.{_GRP_SPILL.value}")
    with h.locks.shared(h.locks.schema_key(), create=False), h.locks.exclusive(h.locks.scope_key(spill_scope)):
        h.proj.commit_scope_rebuild(
            project.CommitScopeRebuildRequest(
                scope_key=spill_scope,
                expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
                tx_id=kernel.TxId("tx-spill-init"),
                covered_rev=1,
                scope_incarnation=kernel.Incarnation("inc-spill-init"),
                updated_at=_UTC,
            ),
            actor=h.agent1,
        )

    total = 2_016
    ids = [_tid(50_000 + i) for i in range(total)]
    tx_seed = kernel.TxId("tx-spill-seed")
    _bump_task_fence(h, spill_scope, tx_seed.value, subject_id=ids[0].value, min_source_rev=6)
    seed_deltas = [_ready_upsert(tx_seed, tid, queue_rank=i, source_task_rev=6) for i, tid in enumerate(ids)]
    assert h.ready.apply_ready_deltas(spill_scope, tx_seed, seed_deltas, actor=h.agent1) == "published"

    m0 = h.ready.read_owner_manifest(spill_scope)
    assert m0 is not None
    seeded = list(h.ready.iter_bucket_entries(spill_scope, "any.gpu.w1", manifest=m0))
    assert len(seeded) == total

    tx_hold = kernel.TxId("tx-spill-hold")
    _bump_task_fence(h, spill_scope, tx_hold.value, subject_id=ids[0].value, min_source_rev=6)
    assert h.ready.compact_stale_prefix(spill_scope, "any.gpu.w1", dead_entries=seeded[:2_000], actor=h.agent1) is True

    # Add a permanent tombstone (6, 1) floor on victim ids[2000] alongside the 2,000 spilled floors.
    tomb_victim = ids[2_000]
    tx_tomb = kernel.TxId("tx-spill-tomb")
    _bump_task_fence(
        h,
        spill_scope,
        tx_tomb.value,
        subject_id=tomb_victim.value,
        min_source_rev=6,
        op_kind="delete",
        permanent_delete=True,
    )
    assert (
        h.ready.apply_ready_deltas(
            spill_scope,
            tx_tomb,
            (_ready_delete(tx_tomb, tomb_victim, source_task_rev=6, permanent=True),),
            actor=h.agent1,
        )
        == "published"
    )

    fence_spilled = h.proj.reader.read_scope_fence(spill_scope, ensure_durable=True)
    assert fence_spilled is not None and fence_spilled.view_root is not None
    owner_dir = ready_owner_dir(h.layout, f"group.{_GRP_SPILL.value}")
    assert (owner_dir / fence_spilled.view_root).stat().st_size <= COW_MANIFEST_MAX_BYTES
    cow = CowPageStore(owner_dir, project_id=_PROJECT_ID, domain="ready", scope_key=spill_scope, storage=h.store)
    raw_manifest = cow.read_manifest(fence_spilled.view_root, expected_digest=fence_spilled.view_root_digest)
    assert "deletion_floor_refs" in raw_manifest and raw_manifest["deletion_floors"] == {}

    with storage.read_only_guard("verify_spilled_floors_ro"):
        m_spilled = h.ready.read_owner_manifest(spill_scope)
        assert m_spilled is not None
        assert len(m_spilled.deletion_floors) == 2_001
        assert m_spilled.deletion_floors[tomb_victim.value] == DeletionFloor(rev=(6,), tombstone_bit=1)

    # Delayed (6, 0) and (5, 0) upserts must be suppressed by spilled floors (no resurrection).
    for stale_rev in (6, 5):
        tx_late = kernel.TxId(f"tx-spill-late-{stale_rev}")
        _bump_task_fence(h, spill_scope, tx_late.value, subject_id=tomb_victim.value, min_source_rev=stale_rev)
        assert (
            h.ready.apply_ready_deltas(
                spill_scope,
                tx_late,
                (_ready_upsert(tx_late, tomb_victim, queue_rank=0, source_task_rev=stale_rev),),
                actor=h.agent1,
            )
            == "noop_monotonic"
        )
    assert tomb_victim not in [e.task_id for e in h.ready.iter_bucket_entries(spill_scope, "any.gpu.w1")]

    # Clearing final pending tx clears ALL spilled deletion_floors cleanly without resurrection.
    assert h.ready.apply_ready_deltas(spill_scope, tx_hold, (), actor=h.agent1) == "published"
    fence_final = h.proj.reader.read_scope_fence(spill_scope, ensure_durable=True)
    assert fence_final is not None and fence_final.pending_empty is True
    assert fence_final.covered_rev == fence_final.rev.value
    assert fence_final.view_root is not None
    raw_final = cow.read_manifest(fence_final.view_root, expected_digest=fence_final.view_root_digest)
    assert "deletion_floor_refs" not in raw_final
    assert raw_final["deletion_floors"] == {}
    remaining = [e.task_id for e in h.ready.iter_bucket_entries(spill_scope, "any.gpu.w1")]
    assert remaining == ids[2_001:]

    # (c) ProjectionSinkImpl end-to-end: TaskCleanedEvent(rev, 1) suppresses delayed TaskUpsertedEvent(rev, 0).
    t_sink = h.submit_machine_task(name="sink-tomb", machine=_M1)
    agg = h.proj.reader.read_task(t_sink, ensure_durable=True)
    assert agg is not None and agg.rev is not None
    o_scope = observation_shard_scope_key(t_sink)
    r_scope = kernel.ScopeKey(f"ready:machine.{_M1.value}")
    tx_c = kernel.TxId("tx-sink-clean")
    tx_s = kernel.TxId("tx-sink-stale")
    for tx, perm in ((tx_c, True), (tx_s, False)):
        h.proj.bump_scope_fences(
            project.BumpScopeFencesRequest(
                touches=(
                    project.ScopeTouch(o_scope, "task", t_sink.value, agg.rev.value, "clean", permanent_delete=perm),
                    project.ScopeTouch(r_scope, "task", t_sink.value, agg.rev.value, "clean", permanent_delete=perm),
                ),
                tx_id=tx,
                updated_at=_UTC,
            ),
            actor=h.agent1,
        )
    h.sink.on_committed_events((project.TaskCleanedEvent(t_sink, agg.rev, tx_c, r_scope),))
    h.sink.on_committed_events((project.TaskUpsertedEvent(t_sink, agg.rev, tx_s, r_scope, r_scope, False, agg),))
    assert all(row.task_id != t_sink.value for row in h.obs_idx.read_shard_rows(observation_shard_hex(t_sink)))
    m_r = h.ready.read_owner_manifest(r_scope)
    assert m_r is not None
    assert all(
        e.task_id != t_sink for bn in m_r.buckets for e in h.ready.iter_bucket_entries(r_scope, bn, manifest=m_r)
    )
    assert h.sink.error_count == 0

    # (d) Live non-tombstone out-of-order suppression: v6->v5 AND resume@7->pause@6
    # across both ObservationIndex and ReadyIndex.
    t_live = _tid(60_001)
    live_obs = observation_shard_scope_key(t_live)
    live_obs_hex = observation_shard_hex(t_live)
    live_rdy = kernel.ScopeKey(f"ready:group.{_GRP_SPILL.value}")

    def _obs_payload(rev: int, *, paused: bool, queue_rank: int) -> dict[str, Any]:
        return ObservationRow(
            task_id=t_live.value,
            source_task_rev=rev,
            tombstone_bit=0,
            submission_op_id=None,
            name="ooo-live",
            group_name=_GRP_SPILL.value,
            phase="queued",
            paused=paused,
            phase_changed_at=_UTC_STR,
            lane="gpu",
            requested_gpus=1,
            requested_cpus=None,
            queue_rank=queue_rank,
            claim_machine=None,
            current_attempt_id=None,
            created_at=_UTC_STR,
        ).to_dict()

    # v6 arrives before v5 while both pending -> v5 suppressed as noop_monotonic, leaf keeps v6.
    _bump_task_fence(h, live_obs, "tx-ooo-v5", subject_id=t_live.value, min_source_rev=5)
    _bump_task_fence(h, live_obs, "tx-ooo-v6", subject_id=t_live.value, min_source_rev=6)
    _bump_task_fence(h, live_rdy, "tx-ooo-v5", subject_id=t_live.value, min_source_rev=5)
    _bump_task_fence(h, live_rdy, "tx-ooo-v6", subject_id=t_live.value, min_source_rev=6)

    assert (
        h.obs_idx.apply_task_deltas(
            live_obs,
            kernel.TxId("tx-ooo-v6"),
            (
                MonotonicDelta(
                    kernel.TxId("tx-ooo-v6"),
                    t_live.value,
                    (6, 0),
                    "upsert",
                    0,
                    _obs_payload(6, paused=False, queue_rank=1),
                ),
            ),
            actor=h.agent1,
        )
        == "published"
    )
    assert (
        h.obs_idx.apply_task_deltas(
            live_obs,
            kernel.TxId("tx-ooo-v5"),
            (
                MonotonicDelta(
                    kernel.TxId("tx-ooo-v5"),
                    t_live.value,
                    (5, 0),
                    "upsert",
                    0,
                    _obs_payload(5, paused=False, queue_rank=99),
                ),
            ),
            actor=h.agent1,
        )
        == "noop_monotonic"
    )
    assert (
        h.ready.apply_ready_deltas(
            live_rdy,
            kernel.TxId("tx-ooo-v6"),
            (_ready_upsert(kernel.TxId("tx-ooo-v6"), t_live, queue_rank=1, source_task_rev=6),),
            actor=h.agent1,
        )
        == "published"
    )
    assert (
        h.ready.apply_ready_deltas(
            live_rdy,
            kernel.TxId("tx-ooo-v5"),
            (_ready_upsert(kernel.TxId("tx-ooo-v5"), t_live, queue_rank=99, source_task_rev=5),),
            actor=h.agent1,
        )
        == "noop_monotonic"
    )
    obs_v6 = next(row for row in h.obs_idx.read_shard_rows(live_obs_hex) if row.task_id == t_live.value)
    assert obs_v6.source_task_rev == 6 and obs_v6.queue_rank == 1
    rdy_v6 = next(e for e in h.ready.iter_bucket_entries(live_rdy, "any.gpu.w1") if e.task_id == t_live)
    assert rdy_v6.source_task_rev == 6 and rdy_v6.queue_rank == 1

    # resume@7 arrives before delayed pause@6 -> pause@6 MUST NOT overwrite ObservationIndex or delete from ReadyIndex.
    _bump_task_fence(h, live_obs, "tx-pause-6", subject_id=t_live.value, min_source_rev=6)
    _bump_task_fence(h, live_obs, "tx-resume-7", subject_id=t_live.value, min_source_rev=7)
    _bump_task_fence(h, live_rdy, "tx-pause-6", subject_id=t_live.value, min_source_rev=6, op_kind="delete")
    _bump_task_fence(h, live_rdy, "tx-resume-7", subject_id=t_live.value, min_source_rev=7, op_kind="upsert")

    assert (
        h.obs_idx.apply_task_deltas(
            live_obs,
            kernel.TxId("tx-resume-7"),
            (
                MonotonicDelta(
                    kernel.TxId("tx-resume-7"),
                    t_live.value,
                    (7, 0),
                    "upsert",
                    0,
                    _obs_payload(7, paused=False, queue_rank=1),
                ),
            ),
            actor=h.agent1,
        )
        == "published"
    )
    assert (
        h.obs_idx.apply_task_deltas(
            live_obs,
            kernel.TxId("tx-pause-6"),
            (
                MonotonicDelta(
                    kernel.TxId("tx-pause-6"),
                    t_live.value,
                    (6, 0),
                    "upsert",
                    0,
                    _obs_payload(6, paused=True, queue_rank=1),
                ),
            ),
            actor=h.agent1,
        )
        == "noop_monotonic"
    )
    assert (
        h.ready.apply_ready_deltas(
            live_rdy,
            kernel.TxId("tx-resume-7"),
            (_ready_upsert(kernel.TxId("tx-resume-7"), t_live, queue_rank=1, source_task_rev=7),),
            actor=h.agent1,
        )
        == "published"
    )
    assert (
        h.ready.apply_ready_deltas(
            live_rdy,
            kernel.TxId("tx-pause-6"),
            (_ready_delete(kernel.TxId("tx-pause-6"), t_live, source_task_rev=6),),
            actor=h.agent1,
        )
        == "noop_monotonic"
    )

    obs_final = next(row for row in h.obs_idx.read_shard_rows(live_obs_hex) if row.task_id == t_live.value)
    assert obs_final.source_task_rev == 7 and obs_final.paused is False
    rdy_final = next(e for e in h.ready.iter_bucket_entries(live_rdy, "any.gpu.w1") if e.task_id == t_live)
    assert rdy_final.source_task_rev == 7
    for sk in (live_obs, live_rdy):
        fence_ok = h.proj.reader.read_scope_fence(sk, ensure_durable=True)
        assert fence_ok is not None and fence_ok.pending_empty is True
        assert fence_ok.covered_rev == fence_ok.rev.value


def test_p0_a1_stalled_writer_help_repair_zero_lock_inversion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0-A1 #4: stalled pending help-repair seals zombie with zero LockOrderViolationError."""
    rec_hier = _RecordingLockHierarchy()
    spy_holder: list[_RecordingProjectStore] = []

    def _make_spy(root: Path, **kwargs: Any) -> _RecordingProjectStore:
        spy = _RecordingProjectStore(root, **kwargs)
        spy_holder.append(spy)
        return spy

    h = _Harness(tmp_path, name="stalled-repair", hierarchy=rec_hier, store_factory=_make_spy)
    spy = spy_holder[0]
    t_live = h.submit_machine_task(name="repair-target", machine=_M1)
    obs_scope = observation_shard_scope_key(t_live)
    h.rebuild_all_clean(extra_ready_owners=(kernel.ScopeKey(f"ready:machine.{_M1.value}"),))

    # Simulate crashed writer #1: bumped obs_scope pending intent, died before Task CAS.
    bumped1 = h.proj.bump_scope_fences(
        project.BumpScopeFencesRequest(
            touches=(
                project.ScopeTouch(
                    scope_key=obs_scope,
                    entity_kind="task",
                    subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
                    subject_id=t_live.value,
                    min_source_rev=99,
                    op_kind="upsert",
                ),
            ),
            tx_id=kernel.TxId("tx-stalled-direct"),
            updated_at=_UTC,
        ),
        actor=h.agent1,
    )[0]
    applier = _MapLeafApplier(h, obs_scope, bumped1.scope_incarnation.value)
    pub: MonotonicProjectionPublisher[MonotonicDelta] = MonotonicProjectionPublisher(
        spy,
        project_id=_PROJECT_ID,
        storage=h.store,
        locks=h.locks,
        scope_fences=h.fences,
    )
    rec_hier.edges.clear()
    spy.clear_held_snapshots.clear()
    spy.resolve_held_snapshots.clear()
    resolutions = pub.reconcile_stalled_pending(
        obs_scope,
        actor=h.agent1,
        max_intents=8,
        project_reader=h.proj.reader,
        applier=applier,
    )
    assert len(resolutions) == 1
    assert resolutions[0].resolution_decision is kernel.TxDecisionStatus.SEALED_REJECTED
    assert resolutions[0].resolution_effect is kernel.EffectStatus.PROVEN_NO_EFFECT
    assert spy.resolve_held_snapshots == [()]
    assert len(spy.clear_held_snapshots) == 1

    # Verify zero lock-order inversions (no 80/81 -> 10..69 or 90 -> 80/81 edges).
    for (dom_a, rank_a), (dom_b, rank_b) in rec_hier.edges:
        assert dom_a == dom_b
        assert rank_a < rank_b

    # Zombie writer waking up hits Pending-Membership Gate AND loses Task CAS.
    zombie_out = pub.publish_deltas(
        obs_scope,
        kernel.TxId("tx-stalled-direct"),
        (MonotonicDelta(kernel.TxId("tx-stalled-direct"), t_live.value, (99, 0), "upsert", 0, {"v": 99}),),
        applier=applier,
        actor=h.agent1,
    )
    assert zombie_out == "already_reconciled"

    tasks = TaskCellStore(h.layout, storage=h.store, locks=h.locks)
    cur_task = tasks.read_task(t_live, ensure_durable=True)
    assert cur_task is not None and cur_task.rev is not None
    ptx = project.ProjectTx(
        h.layout, project_id=_PROJECT_ID, storage=h.store, locks=h.locks, require_class_a_for_multiwriter=False
    )
    late_cas = tasks.publish_task_via_tx(
        ptx,
        t_live,
        expected_rev=kernel.ExpectedRevision(kernel.Revision(cur_task.rev.value - 1)),
        tx_id=kernel.TxId("tx-stalled-direct"),
        build_update=lambda cur: (cur, lambda: None, ()),  # type: ignore[arg-type,return-value]
        scope_touches=(),
        actor=h.agent1,
        updated_at=_UTC_STR,
        require_class_a=False,
    )
    assert late_cas.outcome == "lost"

    # Also exercise handle_projection_repair end-to-end on a second stalled pending intent.
    bumped2 = h.proj.bump_scope_fences(
        project.BumpScopeFencesRequest(
            touches=(
                project.ScopeTouch(
                    scope_key=obs_scope,
                    entity_kind="task",
                    subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
                    subject_id=t_live.value,
                    min_source_rev=100,
                    op_kind="upsert",
                ),
            ),
            tx_id=kernel.TxId("tx-stalled-handler"),
            updated_at=_UTC,
        ),
        actor=h.agent1,
    )[0]
    obl_store = project.ObligationStore(h.layout, storage=h.store, locks=h.locks)
    enq = obl_store.enqueue_obligation(
        obligation_id=kernel.OperationId("obl-repair-p0-a1"),
        obligation_kind="projection_repair",
        target_id=obs_scope.value,
        tx_id=kernel.TxId("tx-enq-repair"),
        actor=h.op,
        phase="reconciling",
        payload={"scope_key": obs_scope.value, "scope_incarnation": bumped2.scope_incarnation.value},
        due_at=_UTC_STR,
        created_at=_UTC_STR,
    )
    assert enq.record is not None
    real_hier = storage.LockHierarchy()
    real_locks = project.ProjectLockManager(h.layout, hierarchy=real_hier)
    real_store = project.ProjectStore(
        h.root,
        storage=h.store,
        locks=real_locks,
        require_class_a_for_multiwriter=False,
        now_fn=lambda: _UTC,
    )
    handler_edges: list[tuple[tuple[str, int], tuple[str, int]]] = []
    orig_shared = real_hier.shared
    orig_exclusive = real_hier.exclusive

    def _rec_shared(key: storage.LockKey, *, blocking: bool = True, create: bool = False):
        held = real_hier.held_locks()
        if held:
            top_key, _ = held[-1]
            handler_edges.append(((top_key.domain, top_key.rank), (key.domain, key.rank)))
        return orig_shared(key, blocking=blocking, create=create)

    def _rec_exclusive(key: storage.LockKey, *, blocking: bool = True, create: bool = False):
        held = real_hier.held_locks()
        if held:
            top_key, _ = held[-1]
            handler_edges.append(((top_key.domain, top_key.rank), (key.domain, key.rank)))
        return orig_exclusive(key, blocking=blocking, create=create)

    monkeypatch.setattr(real_hier, "shared", _rec_shared)
    monkeypatch.setattr(real_hier, "exclusive", _rec_exclusive)
    real_ctx = RunnerContext(
        project_id=_PROJECT_ID,
        layout=h.layout,
        local_machine_name=_M1,
        store=real_store,
        reader=real_store.reader,
        now_utc=lambda: _UTC,
        locks=real_hier,
    )
    repair_res = handle_projection_repair(real_ctx, enq.record, _budget(), actor=h.agent1)
    assert repair_res.next_state == "COMPLETED"
    for (dom_a, rank_a), (dom_b, rank_b) in handler_edges:
        assert dom_a == dom_b
        assert rank_a < rank_b

    st, vec, dirty = h.verifier.capture_vector("observation", (obs_scope,))
    assert st is CoverageStatus.VERIFIED and dirty == () and vec is not None
    assert h.verifier.finalize_proof(vec).verdict is kernel.ProofVerdict.VERIFIED


def test_p0_a1_four_hashseeds_16_shard_and_subset_determinism() -> None:
    """P0-A1 #5: 4 isolated subprocesses with distinct PYTHONHASHSEEDs agree byte-for-byte.

    Uses ``python -s -P`` rather than ``-I`` because CPython's ``-I`` implies ``-E``,
    which ignores ``PYTHONHASHSEED`` and would silently randomize the seed instead of
    testing the four requested seeds (1, 42, 1337, 99999).
    """
    seeds = ("1", "42", "1337", "99999")
    probe = "\n".join(
        (
            "import sys",
            "sys.path.insert(0, sys.argv[1])",
            "from qqtools.plugins.qexp import kernel, project, storage",
            "from qqtools.plugins.qexp.projections.dependencies import dependency_shard_hex",
            "from qqtools.plugins.qexp.projections.observation import observation_shard_hex",
            "from qqtools.plugins.qexp.projections.ready import eligibility_key_for_machines",
            "tids = [kernel.TaskId.from_entropy(i.to_bytes(8, 'big')) for i in range(1, 257)]",
            "obs = [observation_shard_hex(t) for t in tids]",
            "dep = [dependency_shard_hex(t) for t in tids]",
            "sets = [",
            "    ('gpu-03', 'gpu-01', 'gpu-02'),",
            "    ('node-b', 'node-a'),",
            "    ('z9', 'a1', 'm5', 'c3'),",
            "]",
            "subs = []",
            "for s in sets:",
            "    ms = tuple(kernel.MachineName(x) for x in sorted(s))",
            "    ek, sid, _ = eligibility_key_for_machines(s)",
            "    pk = project.ready_eligibility_key(kernel.TaskPlacement(kernel.PlacementMode.MACHINES, ms))",
            "    assert sid == kernel.machine_subset_id(ms)",
            "    assert ek == f'sub.{sid}' and pk == f'subset.{sid}'",
            "    subs.append(sid)",
            "out = {'obs': obs, 'dep': dep, 'subs': subs}",
            "digest_line = storage.canonical_json_bytes(out).decode('utf-8')",
            "print(hash('probe'))",
            "print(digest_line)",
        )
    )
    probe_hashes: set[int] = set()
    baseline_bytes: bytes | None = None
    for seed in seeds:
        proc = subprocess.run(
            [sys.executable, "-s", "-P", "-c", probe, _REPO_SRC],
            env={"PYTHONHASHSEED": seed, "PATH": os.environ.get("PATH", "")},
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        hash_line, payload_line = proc.stdout.strip().splitlines()
        probe_hashes.add(int(hash_line))
        payload_bytes = payload_line.encode("utf-8")
        if baseline_bytes is None:
            baseline_bytes = payload_bytes
            decoded = storage.decode_strict_json_object(payload_bytes, max_bytes=65_536, record_type="hashseed_probe")
            assert len(set(decoded["obs"])) == project.OBSERVATION_SHARD_COUNT
            assert len(set(decoded["dep"])) == project.DEPENDENCY_SHARD_COUNT
            assert len(decoded["subs"]) == 3
        else:
            assert payload_bytes == baseline_bytes, f"Mismatch under PYTHONHASHSEED={seed}"
    assert len(probe_hashes) == len(seeds), f"Expected {len(seeds)} distinct hash seeds, got {probe_hashes}"

    # Verify single-authority delegation via AST: eligibility_key_for_machines delegates to kernel.machine_subset_id.
    ready_layout_path = Path(_REPO_SRC) / "qqtools/plugins/qexp/projections/ready/layout.py"
    ready_tree = ast.parse(ready_layout_path.read_text(encoding="utf-8"), filename=str(ready_layout_path))
    elig_fn = next(
        node
        for node in ready_tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "eligibility_key_for_machines"
    )
    called_attrs = {
        node.func.attr
        for node in ast.walk(elig_fn)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert "machine_subset_id" in called_attrs
    assert "canonical_json_digest" not in called_attrs

    kernel_ids_path = Path(_REPO_SRC) / "qqtools/plugins/qexp/kernel/ids.py"
    kernel_ids_tree = ast.parse(kernel_ids_path.read_text(encoding="utf-8"), filename=str(kernel_ids_path))
    shard_fn = next(
        node for node in kernel_ids_tree.body if isinstance(node, ast.FunctionDef) and node.name == "stable_shard_index"
    )
    assert not any(
        isinstance(node, ast.Constant) and type(node.value) is int and node.value == 16 for node in ast.walk(shard_fn)
    )


def test_p0_a1_strict_readonly_guard_chmod_0555_and_missing_lock(tmp_path: Path) -> None:
    """P0-A1 #6: chmod 0555/0444 + missing lock file under read_only_guard() does zero writes."""
    h = _Harness(tmp_path, name="ro-guard")
    t_queued = h.submit_machine_task(name="ro-queued", machine=_M1, paused=True)
    t_run = h.submit_machine_task(name="ro-running", machine=_M1)
    att, tok, proc = h.start_task_running(t_run, machine=_M1, actor=h.agent1, host_id=_HOST_1, runtime_id=_RT_1)
    h.finish_running_task(t_run, att, tok, proc, actor=h.agent1, terminal_phase="succeeded")
    h.proj.repair_rank_authority(actor=h.op, observed_ranks=(0, 1))
    h.rebuild_all_clean(extra_ready_owners=(kernel.ScopeKey(f"ready:machine.{_M1.value}"),))

    qstore = ObservationQueryStore(
        h.obs_idx,
        verifier=h.verifier,
        reader=h.proj.reader,
        storage=h.store,
        locks=h.locks,
    )
    assert qstore.list_tasks().coverage.state is CoverageState.VERIFIED

    audit_engine = ProjectAuditEngine()
    mviews = {_M1.value: _machine_view(_M1)}
    obs_scope = observation_shard_scope_key(t_queued)
    obs_lock = h.layout.scope_lock_file(obs_scope)

    # Phase 1: healthy chmod 0555 / 0444 shared root under read_only_guard().
    _chmod_tree(h.root, 0o555, 0o444)
    before_healthy = _snapshot_tree(h.root)
    try:
        with storage.read_only_guard("p0_a1_ro_healthy"):
            q_snap = h.queue.inspect_queue(QueueInspectQuery(worker=_M1.value), machine_views=mviews)
            assert q_snap.coverage.state is CoverageState.VERIFIED
            assert qstore.list_tasks().coverage.state is CoverageState.VERIFIED
            assert qstore.list_history().coverage.state is CoverageState.VERIFIED
            assert qstore.lookup_prefix("ro-que").status == "unique"
            assert qstore.dashboard_summary().coverage.state is CoverageState.VERIFIED
            paused_ids, paused_env = qstore.query_paused_queued()
            assert paused_env.state is CoverageState.VERIFIED and paused_ids == (t_queued.value,)
            assert qstore.explain_task_readiness(t_queued).coverage.state is CoverageState.VERIFIED
            audit_ok = audit_engine.verify_shared_integrity(h.runner_ctx())
            assert audit_ok.healthy is True and audit_ok.coverage.state is CoverageState.VERIFIED
            cap_st, cap_vec, _ = h.verifier.capture_vector("observation", (obs_scope,))
            assert cap_st is CoverageStatus.VERIFIED and cap_vec is not None
            assert h.verifier.finalize_proof(cap_vec).verdict is kernel.ProofVerdict.VERIFIED
        # Zero inode/size/mode/mtime drift (restore perms only in finally).
        assert _snapshot_tree(h.root) == before_healthy
    finally:
        _chmod_tree(h.root, 0o755, 0o644)

    # Phase 2: missing observation shard lock file + chmod 0555 / 0444 under read_only_guard().
    assert obs_lock.exists()
    obs_st, pre_obs_vec, _ = h.verifier.capture_vector("observation", (obs_scope,))
    assert obs_st is CoverageStatus.VERIFIED and pre_obs_vec is not None
    obs_lock.unlink()
    assert not obs_lock.exists()

    _chmod_tree(h.root, 0o555, 0o444)
    before_missing = _snapshot_tree(h.root)
    try:
        with storage.read_only_guard("p0_a1_ro_missing_lock"):
            q_miss = h.queue.inspect_queue(QueueInspectQuery(worker=_M1.value), machine_views=mviews)
            assert q_miss.coverage.state is CoverageState.UNVERIFIED
            assert qstore.list_tasks().coverage.state is CoverageState.UNVERIFIED
            assert qstore.list_history().coverage.state is CoverageState.UNVERIFIED
            assert qstore.lookup_prefix("ro-que").coverage.state is CoverageState.UNVERIFIED
            assert qstore.dashboard_summary().coverage.state is CoverageState.UNVERIFIED
            p_ids, p_env = qstore.query_paused_queued()
            assert p_ids == () and p_env.state is CoverageState.UNVERIFIED
            assert qstore.explain_task_readiness(t_queued).coverage.state is CoverageState.UNVERIFIED

            audit_miss = audit_engine.verify_shared_integrity(h.runner_ctx())
            assert audit_miss.healthy is False
            assert audit_miss.coverage.state is CoverageState.UNVERIFIED

            c_st, c_vec, c_dirty = h.verifier.capture_vector("observation", (obs_scope,))
            assert c_st is CoverageStatus.UNVERIFIED and c_vec is None and c_dirty == (obs_scope,)
            fin_miss = h.verifier.finalize_proof(pre_obs_vec)
            assert fin_miss.verdict is kernel.ProofVerdict.UNVERIFIED
            assert fin_miss.reason == ProjectionReasonCode.FENCE_LOCK_MISSING.to_ref()
            # Ensure missing lock specifically yields FENCE_LOCK_MISSING on CoverageVerifier
            # and degrades ObservationIndex.check_health_readonly to UNVERIFIED / INDEX_UNAVAILABLE.
            health = h.obs_idx.check_health_readonly(observation_shard_hex(t_queued))
            assert len(health) == 1 and health[0].healthy is False
            assert health[0].coverage.state is CoverageState.UNVERIFIED
            assert health[0].coverage.reason == ProjectionReasonCode.INDEX_UNAVAILABLE.to_ref()
        assert _snapshot_tree(h.root) == before_missing
        assert not obs_lock.exists()
    finally:
        _chmod_tree(h.root, 0o755, 0o644)
    assert time.monotonic() >= 0.0
