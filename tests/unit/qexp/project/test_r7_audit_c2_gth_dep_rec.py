"""Round-7 Track-1 regression tests (c2: gather, dependency_graph, group_cancel, recovery).

Covers:
- T1-P0-4: ``GatherStore`` only marks ``ready:gather.<machine>`` when it mutates the slot,
  and only marks task owner/obs scopes for tasks actually mutated in that step.
- T1-P0-5: ``DependencyGraphStore.register_submission_edges`` marks ``dep:*`` ScopeFences
  only after backpressure and cycle validation succeed.
- T1-P1-3: ``DependencyGraphStore.materialize_pending_dependency_tx`` marks only
  actually-materialized tasks' owner/obs ScopeFences using ``_ref.tx_id``.
- T1-P1-1: concurrent claim between pre-read and lock during ``group_cancel(terminate_running=True)``
  waits instead of prematurely completing.
- T1-P1-2: ``RecoveryStore.confirm_enablement`` (Crash-4B replay) and ``_reconcile_ahead``
  mirror the live registry binding to ``projects-inventory.json``.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, storage
from qqtools.plugins.qexp.machine import MachineIdentity
from qqtools.plugins.qexp.machine.capacity import CapacityLedger
from qqtools.plugins.qexp.machine.paths import MachinePaths
from qqtools.plugins.qexp.machine.recovery import RecoveryStore, SharedPrecheckOutcome, SharedRetirementEvidence
from qqtools.plugins.qexp.machine.registry import ProjectBinding, ProjectRegistry, RegistrySnapshot
from qqtools.plugins.qexp.project.blobs import ProjectBlobStore
from qqtools.plugins.qexp.project.dependency_graph import (
    MAX_UNMATERIALIZED_TX_REFS,
    DependencyCycleError,
    DependencyEditRequest,
    DependencyGraphStore,
)
from qqtools.plugins.qexp.project.events import DomainEvent, TaskUpsertedEvent
from qqtools.plugins.qexp.project.execution_lifecycle import ExecutionLifecycleService
from qqtools.plugins.qexp.project.format import initialize_shared_root
from qqtools.plugins.qexp.project.gather import ArmGatherRequest, GatherSlotSnapshot, GatherStore
from qqtools.plugins.qexp.project.group_cell import GroupCellStore
from qqtools.plugins.qexp.project.group_control import GroupCancelStepRequest, GroupControlService
from qqtools.plugins.qexp.project.layout import (
    ProjectLayout,
    dependency_shard_scope_key,
    observation_shard_scope_key,
    ready_owner_scope_key,
)
from qqtools.plugins.qexp.project.locks import LockSpec, ProjectLockManager
from qqtools.plugins.qexp.project.obligations import ObligationStore
from qqtools.plugins.qexp.project.rank_authority import RankAuthorityStore
from qqtools.plugins.qexp.project.registration import RegisterMachineRequest, RegistrationStore
from qqtools.plugins.qexp.project.scope_fence import ScopeFenceStore
from qqtools.plugins.qexp.project.submission import SubmissionItemInput, SubmissionRequest, SubmissionService
from qqtools.plugins.qexp.project.submission_pages import SubmissionPagesStore
from qqtools.plugins.qexp.project.task_cell import (
    TaskActiveClaim,
    TaskActor,
    TaskAggregate,
    TaskCellStore,
    TaskCurrentAttempt,
    TaskSchedulingState,
    TaskSpecRef,
)
from qqtools.plugins.qexp.project.tx import ProjectTx

_T0 = datetime(2026, 12, 24, 12, 0, 0, tzinfo=timezone.utc)
_T0_STR = "2026-12-24T12:00:00Z"
_PROJECT_ID = kernel.ProjectId("proj-r7-c2")
_MACHINE_A = kernel.MachineName("gpu-01")
_GROUP = kernel.GroupName("exp-r7")
_RUNTIME = kernel.RuntimeId("a" * 64)
_INC = kernel.Incarnation("c" * 32)
_CLI = kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=_MACHINE_A)
_RUNNER = kernel.VerifiedActor.for_principal(kernel.PrincipalKind.RUNNER, machine_name=_MACHINE_A)
_UTC_RETIRED = "2026-12-24T09:00:00Z"
_UTC_CHECKED = "2026-12-24T09:01:00Z"
_DIGEST_PROOF = kernel.Digest("1" * 64)
_DIGEST_PRECHECK = kernel.Digest("2" * 64)


def _tid(label: str) -> kernel.TaskId:
    return kernel.TaskId.from_entropy(hashlib.sha256(label.encode("utf-8")).digest())


def _digest(label: str) -> kernel.Digest:
    return kernel.Digest(storage.canonical_json_digest({"label": label}))


def _budget(items_limit: int = 64, operations_limit: int = 256) -> kernel.WorkBudget:
    ticks = [0]

    def _clock_ns() -> int:
        ticks[0] += 1_000
        return ticks[0]

    return kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=items_limit,
            operations_limit=operations_limit,
            soft_deadline_ms=60_000,
            initial_batch_size=min(4, items_limit),
        ),
        clock_ns=_clock_ns,
    )


class _RecordingSink:
    def __init__(self) -> None:
        self.events: list[DomainEvent] = []

    def on_committed_events(self, events: tuple[DomainEvent, ...]) -> None:
        self.events.extend(events)


def _pending_for_keys(scope_fences: ScopeFenceStore, keys: tuple[kernel.ScopeKey, ...]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for sk in keys:
        snap = scope_fences.read_scope_fence(sk, ensure_durable=True)
        if snap is not None and snap.pending:
            out[sk.value] = sorted(snap.pending.keys())
    return out


def _make_env(tmp_path: Path) -> dict[str, Any]:
    store = storage.DurableStore()
    root = tmp_path / "shared" / ".qexp"
    initialize_shared_root(root, storage=store, project_id=_PROJECT_ID, created_at=_T0)
    layout = ProjectLayout(root)
    locks = ProjectLockManager(layout)
    sink = _RecordingSink()
    scope_fences = ScopeFenceStore(layout, project_id=_PROJECT_ID, storage=store, locks=locks)
    blobs = ProjectBlobStore(layout, storage=store, locks=locks)
    ranks = RankAuthorityStore(layout, storage=store, locks=locks)
    tx = ProjectTx(
        layout,
        project_id=_PROJECT_ID,
        storage=store,
        locks=locks,
        scope_fences=scope_fences,
        projection_sink=sink,
        require_class_a_for_multiwriter=False,
    )
    tasks = TaskCellStore(layout, storage=store, locks=locks, blob_store=blobs)
    groups = GroupCellStore(layout, storage=store, locks=locks)
    regs = RegistrationStore(layout, storage=store, locks=locks)
    obligations = ObligationStore(layout, storage=store, locks=locks)
    pages = SubmissionPagesStore(layout, storage=store, locks=locks, blob_store=blobs)
    deps = DependencyGraphStore(
        layout,
        project_id=_PROJECT_ID,
        storage_store=store,
        locks=locks,
        task_store=tasks,
        project_tx=tx,
    )
    gathers = GatherStore(
        layout,
        project_id=_PROJECT_ID,
        storage=store,
        locks=locks,
        scope_fences=scope_fences,
        task_store=tasks,
        group_store=groups,
        registration_store=regs,
        project_tx=tx,
    )
    lifecycle = ExecutionLifecycleService(
        layout,
        project_id=_PROJECT_ID,
        storage=store,
        locks=locks,
        task_store=tasks,
        project_tx=tx,
    )
    submissions = SubmissionService(
        layout,
        project_id=_PROJECT_ID,
        storage=store,
        locks=locks,
        scope_fences=scope_fences,
        blob_store=blobs,
        rank_authority=ranks,
        task_store=tasks,
        group_store=groups,
        obligation_store=obligations,
        pages_store=pages,
        dependency_graph=deps,
        project_tx=tx,
    )
    ctrl = GroupControlService(
        layout,
        project_id=_PROJECT_ID,
        storage=store,
        locks=locks,
        scope_fences=scope_fences,
        group_store=groups,
        task_store=tasks,
        obligation_store=obligations,
        pages_store=pages,
        submission_service=submissions,
        lifecycle_service=lifecycle,
        project_tx=tx,
    )
    return {
        "layout": layout,
        "storage": store,
        "locks": locks,
        "sink": sink,
        "scope_fences": scope_fences,
        "blobs": blobs,
        "tx": tx,
        "tasks": tasks,
        "groups": groups,
        "regs": regs,
        "obligations": obligations,
        "pages": pages,
        "deps": deps,
        "gathers": gathers,
        "lifecycle": lifecycle,
        "submissions": submissions,
        "ctrl": ctrl,
    }


def _seed_task(
    env: dict[str, Any],
    task_id: kernel.TaskId,
    *,
    group_name: kernel.GroupName | None = None,
    scheduling: TaskSchedulingState | None = None,
) -> TaskAggregate:
    tasks: TaskCellStore = env["tasks"]
    tx: ProjectTx = env["tx"]
    locks: ProjectLockManager = env["locks"]
    agg = TaskAggregate(
        task_id=task_id,
        name=f"task-{task_id.value[:6]}",
        created_at=_T0_STR,
        updated_at=_T0_STR,
        phase="queued",
        phase_changed_at=_T0_STR,
        spec_ref=TaskSpecRef(
            lane=kernel.Lane.GPU,
            requested_gpus=1,
            requested_cpus=None,
            working_directory="/tmp",
            spec_digest=_digest("spec-" + task_id.value),
            inline_spec={"cmd": ["echo", "ok"]},
        ),
        placement=kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(_MACHINE_A,)),
        scheduling=scheduling if scheduling is not None else TaskSchedulingState(queue_rank=1),
        actor=TaskActor.from_verified(_CLI),
        group_name=group_name,
        rev=kernel.Revision(1),
    )
    res = tx.run_cell_tx(
        locks=(LockSpec(locks.task_key(task_id), mode="exclusive"),),
        scope_touches=(),
        cell=tasks.cell(task_id),
        expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
        tx_id=kernel.TxId(f"seed-{task_id.value[:8]}"),
        build_payload=lambda _prev: (agg.to_payload(), ()),
        actor=_CLI,
        updated_at=_T0_STR,
    )
    assert res.outcome == "won"
    loaded = tasks.read_task(task_id, ensure_durable=True)
    assert loaded is not None
    return loaded


def test_t1_p0_4_gather_marks_only_mutated_scopes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = _make_env(tmp_path)
    regs: RegistrationStore = env["regs"]
    gathers: GatherStore = env["gathers"]
    scopes: ScopeFenceStore = env["scope_fences"]
    tasks: TaskCellStore = env["tasks"]
    groups: GroupCellStore = env["groups"]

    regs.register_machine(
        RegisterMachineRequest(
            machine_name=_MACHINE_A,
            runtime_id=_RUNTIME,
            shared_root=env["layout"].shared_root,
            registration_generation=_INC,
            now_utc=_T0,
        ),
        actor=_CLI,
    )
    tid = _tid("gth-task-1")
    task = _seed_task(env, tid)
    slot_scope = kernel.ScopeKey(f"ready:gather.{_MACHINE_A.value}")
    owner_scope = ready_owner_scope_key(task.placement, group_name=None)
    obs_scope = observation_shard_scope_key(tid)

    phase1_pending: dict[str, list[str]] = {}
    orig_cas_slot = gathers._cas_slot

    def _spy_cas_slot(
        current: GatherSlotSnapshot, next_slot: GatherSlotSnapshot, *, tx_id: kernel.TxId
    ) -> GatherSlotSnapshot:
        if next_slot.phase == "ARMING":
            phase1_pending.update(_pending_for_keys(scopes, (slot_scope, owner_scope, obs_scope)))
        return orig_cas_slot(current, next_slot, tx_id=tx_id)

    phase2b_pending: dict[str, list[str]] = {}
    orig_cas_overlay = gathers._cas_task_gather_overlay

    def _spy_cas_overlay(
        current_task: TaskAggregate,
        binding: kernel.GatherBinding | None,
        **kwargs: Any,
    ) -> TaskAggregate:
        phase2b_pending.update(_pending_for_keys(scopes, (slot_scope, owner_scope, obs_scope)))
        return orig_cas_overlay(current_task, binding, **kwargs)

    monkeypatch.setattr(gathers, "_cas_slot", _spy_cas_slot)
    monkeypatch.setattr(gathers, "_cas_task_gather_overlay", _spy_cas_overlay)

    outcome = gathers.arm_gather(
        ArmGatherRequest(machine_name=_MACHINE_A, task_id=tid, gather_id=kernel.GatherId("gth-1")),
        actor=_CLI,
        updated_at=_T0,
    )
    assert outcome.status == "armed"
    # Phase 1 mutates ONLY the gather slot -> task owner/obs scopes must NOT be marked.
    assert slot_scope.value in phase1_pending
    assert owner_scope.value not in phase1_pending
    assert obs_scope.value not in phase1_pending
    # Phase 2b mutates ONLY the task overlay -> no gth-set-* intent may be added to ready:gather.<machine>.
    assert owner_scope.value in phase2b_pending
    assert obs_scope.value in phase2b_pending
    assert not any(tx.startswith("gth-set-") for tx in phase2b_pending.get(slot_scope.value, []))

    # Release a stale binding when the slot is already ACTIVE for a different gather_id ->
    # task overlay is cleared, slot is NOT mutated, so no stuck intent may remain on ready:gather.<machine>.
    pre_slot_snap = scopes.read_scope_fence(slot_scope, ensure_durable=True)
    assert pre_slot_snap is not None
    pre_pending_keys = set(pre_slot_snap.pending.keys())

    cur_task = tasks.read_task(tid, ensure_durable=True)
    assert cur_task is not None and cur_task.scheduling.gather is not None
    assert groups is not None
    cur_slot = gathers.read_gather_slot(_MACHINE_A, ensure_durable=True)
    idle_slot = GatherSlotSnapshot(
        machine_name=_MACHINE_A,
        phase="IDLE",
        generation=cur_slot.generation + 1,
        updated_at=_T0_STR,
        actor=cur_slot.actor,
    )
    with env["locks"].acquire_specs((LockSpec(env["locks"].gather_key(_MACHINE_A), mode="exclusive"),)):
        gathers._cas_slot(cur_slot, idle_slot, tx_id=kernel.TxId("tx-force-idle"))

    release_out = gathers.release_task_gather_binding(
        tid,
        cur_task.scheduling.gather,
        actor=_CLI,
        updated_at=_T0,
    )
    assert release_out.status == "cleared"
    post_slot_snap = scopes.read_scope_fence(slot_scope, ensure_durable=True)
    assert post_slot_snap is not None
    assert set(post_slot_snap.pending.keys()) == pre_pending_keys


def test_t1_p0_5_register_submission_edges_no_intents_on_cycle_or_backpressure(tmp_path: Path) -> None:
    env = _make_env(tmp_path)
    deps: DependencyGraphStore = env["deps"]
    scopes: ScopeFenceStore = env["scope_fences"]

    t_a, t_b = _tid("dep-a"), _tid("dep-b")
    _seed_task(env, t_a)
    _seed_task(env, t_b)
    deps.register_submission_edges({t_a: (t_b,)}, tx_id=kernel.TxId("sub-init"), actor=_CLI, updated_at=_T0)

    watched = (
        kernel.ScopeKey("dep:graph"),
        dependency_shard_scope_key(t_a),
        dependency_shard_scope_key(t_b),
    )

    with pytest.raises(DependencyCycleError):
        deps.register_submission_edges({t_b: (t_a,)}, tx_id=kernel.TxId("sub-cycle"), actor=_CLI, updated_at=_T0)
    for tx_ids in _pending_for_keys(scopes, watched).values():
        assert "sub-cycle" not in tx_ids

    for idx in range(MAX_UNMATERIALIZED_TX_REFS):
        t_x = _tid(f"bp-x-{idx}")
        deps.register_submission_edges(
            {t_x: (t_b,)},
            tx_id=kernel.TxId(f"sub-bp-{idx}"),
            actor=_CLI,
            track_unmaterialized=True,
            updated_at=_T0,
        )

    t_over = _tid("bp-over")
    with pytest.raises(kernel.ConflictError, match="backpressure"):
        deps.register_submission_edges(
            {t_over: (t_b,)},
            tx_id=kernel.TxId("sub-bp-over"),
            actor=_CLI,
            track_unmaterialized=True,
            updated_at=_T0,
        )
    for tx_ids in _pending_for_keys(
        scopes, (kernel.ScopeKey("dep:graph"), dependency_shard_scope_key(t_over))
    ).values():
        assert "sub-bp-over" not in tx_ids


def test_t1_p1_3_materialize_marks_only_updated_tasks_under_ref_tx_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _make_env(tmp_path)
    deps: DependencyGraphStore = env["deps"]
    scopes: ScopeFenceStore = env["scope_fences"]
    tasks: TaskCellStore = env["tasks"]
    sink: _RecordingSink = env["sink"]

    t_a, t_skip, t_dep = _tid("mat-a"), _tid("mat-skip"), _tid("mat-dep")
    task_a = _seed_task(env, t_a)
    _seed_task(env, t_dep)
    _seed_task(env, t_skip)

    ref_tx = kernel.TxId("dep-ref-tx-1")
    with pytest.raises(RuntimeError, match="crash-after-graph"):
        deps.edit_dependencies(
            DependencyEditRequest(task_id=t_a, depends_on_task_ids=(t_dep,), tx_id=ref_tx),
            actor=_CLI,
            updated_at=_T0,
            _inject_crash_after_graph_cas=lambda _rev: (_ for _ in ()).throw(RuntimeError("crash-after-graph")),
        )

    # Also test a skipped task that already has dependency_graph_rev >= ref.graph_rev.
    pending_graph = deps.read_dependency_graph(ensure_durable=True)
    assert len(pending_graph.unmaterialized_tx_refs) == 1
    skip_obs = observation_shard_scope_key(t_skip)
    owner_a = ready_owner_scope_key(task_a.placement, group_name=None)
    obs_a = observation_shard_scope_key(t_a)

    observed_before_cas: dict[str, list[str]] = {}
    orig_mat = deps._materialize_task_update_locked

    def _spy_mat(task: TaskAggregate, **kwargs: Any) -> Any:
        for sk in (owner_a, obs_a):
            snap = scopes._load_for_write(sk)
            if snap is not None and snap.pending:
                observed_before_cas[sk.value] = sorted(snap.pending.keys())
        return orig_mat(task, **kwargs)

    monkeypatch.setattr(deps, "_materialize_task_update_locked", _spy_mat)
    sink.events.clear()

    count = deps.materialize_pending_dependency_tx(actor=_CLI, updated_at=_T0)
    assert count == 1
    assert observed_before_cas.get(owner_a.value) == [ref_tx.value]
    assert observed_before_cas.get(obs_a.value) == [ref_tx.value]
    skip_obs_snap = scopes.read_scope_fence(skip_obs, ensure_durable=True)
    assert skip_obs_snap is None or ref_tx.value not in skip_obs_snap.pending

    upserted = [ev for ev in sink.events if isinstance(ev, TaskUpsertedEvent)]
    assert len(upserted) == 1
    assert upserted[0].tx_id == ref_tx
    after_a = tasks.read_task(t_a, ensure_durable=True)
    assert after_a is not None and after_a.depends_on_task_ids == (t_dep,)


def test_t1_p1_1_concurrent_claim_during_group_cancel_waits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _make_env(tmp_path)
    req = SubmissionRequest(
        items=(
            SubmissionItemInput(
                command=("sleep", "60"),
                working_directory="/work",
                lane=kernel.Lane.GPU,
                requested_gpus=1,
                name="race-task",
            ),
        ),
        target_group=_GROUP,
        create_group=True,
        worker_delta={},
        idempotency_key="idem-r7-cancel-race",
    )
    prep = env["submissions"].prepare_submission(req, actor=_CLI, updated_at=_T0)
    sub = env["submissions"].continue_submission(
        prep.operation_id,
        kernel.ExpectedRevision(prep.prepared_rev),
        actor=_CLI,
        updated_at=_T0,
    )
    task_id = sub.task_ids[0]

    started = env["ctrl"].begin_group_cancel(_GROUP, terminate_running=True, updated_at=_T0, actor=_CLI)

    # Inject a concurrent claim right after the unlocked pre-read, before cancel_staged_task_locked runs.
    ctrl = env["ctrl"]
    tasks: TaskCellStore = env["tasks"]
    injected = {"done": False}
    from qqtools.plugins.qexp.project import _group_control_scan

    orig_run = _group_control_scan._GroupIntervalScanner.run_cancel_staged_task_budgeted

    def _racy_run(self: Any, **kwargs: Any) -> Any:
        if not injected["done"] and kwargs["task_id"] == task_id:
            injected["done"] = True
            cur = tasks.read_task(task_id, ensure_durable=True)
            assert cur is not None and cur.rev is not None and cur.cell_incarnation is not None
            att_id = kernel.AttemptId(task_id=task_id, attempt_number=1)
            token = kernel.FencingToken(1)
            launch_id = kernel.LaunchId("e" * 32)
            acq_id = kernel.AcquisitionId("acq-r7-race")
            claim = TaskActiveClaim(
                attempt_id=att_id,
                attempt_number=1,
                fencing_token=token,
                machine_name=_MACHINE_A,
                runtime_id=_RUNTIME,
                registration_generation=_INC,
                acquisition_id=acq_id,
                assigned_gpus=(0,),
                assigned_cpus=0,
                authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
                initial_lease_expires_at=None,
            )
            claimant = kernel.LaunchClaimant(
                runtime_id=_RUNTIME,
                project_id=_PROJECT_ID,
                binding_gen=_INC,
                acquisition_id=acq_id,
                attempt_id=att_id,
                fencing_token=token,
                launch_id=launch_id,
                runner_nonce=kernel.Nonce("d" * 32),
                host_id=kernel.HostId("host-1"),
                boot_id=kernel.BootId("12345678-1234-5678-1234-567812345678"),
                pid_ns=4026531836,
                wrapper_pid=100,
                wrapper_start_ticks=12345,
            )
            attempt = TaskCurrentAttempt(
                attempt_id=att_id,
                attempt_number=1,
                phase="running",
                launch_id=launch_id,
                launch_consumed=True,
                launch_claimant=claimant,
                timestamps={"started_at": _T0_STR},
            )
            claimed = replace(
                cur,
                phase="running",
                phase_changed_at=_T0_STR,
                fencing_epoch=1,
                next_attempt_number=2,
                active_claim=claim,
                current_attempt=attempt,
                rev=None,
                cell_incarnation=None,
            )
            with env["locks"].acquire_specs((LockSpec(env["locks"].task_key(task_id), mode="exclusive"),)):
                res = tasks.cell(task_id).cas_publish(
                    cur.rev.value,
                    claimed.to_payload(),
                    tx_id="tx-racer-claim",
                    commit_nonce="e" * 32,
                    causal_chain_verifier=tasks.build_causal_chain_verifier(task_id),
                    expected_incarnation=cur.cell_incarnation.value,
                )
            assert isinstance(res, storage.Won)
        return orig_run(self, **kwargs)

    monkeypatch.setattr(_group_control_scan._GroupIntervalScanner, "run_cancel_staged_task_budgeted", _racy_run)

    step = ctrl.advance_group_cancel_step(
        GroupCancelStepRequest(group_name=_GROUP, obligation_id=started.obligation_id, updated_at=_T0),
        budget=_budget(),
        actor=_CLI,
    )
    assert injected["done"] is True
    assert step.status == "waiting"
    assert step.idle_blocking is True

    after = tasks.read_task(task_id, ensure_durable=True)
    assert after is not None
    assert after.phase == "running"
    assert after.control.terminate_running is True


def test_t1_p1_2_recovery_confirm_replay_and_reconcile_ahead_mirror_inventory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = MachinePaths(tmp_path / "runtime", allow_volatile_for_test=True)
    old_root = tmp_path / "old" / ".qexp"
    new_root = tmp_path / "new" / ".qexp"
    old_root.mkdir(parents=True)
    new_root.mkdir(parents=True)

    ident = MachineIdentity(paths).load_or_initialize()
    registry = ProjectRegistry(paths)
    ledger = CapacityLedger(paths)
    store = RecoveryStore(paths, registry, ledger)

    b1 = ProjectBinding(
        project_id=kernel.ProjectId("proj-r7-rec"),
        shared_root=str(old_root),
        machine_name=_MACHINE_A,
        enabled=True,
        binding_generation=kernel.Incarnation("gen-1"),
        runtime_id=ident.runtime_id,
        runtime_root=str(paths.root),
    )
    assert isinstance(registry.upsert_binding(b1), RegistrySnapshot)

    proof = SharedRetirementEvidence(
        project_id=b1.project_id,
        machine_name=b1.machine_name,
        retired_generation=b1.binding_generation,
        successor_generation=kernel.Incarnation("gen-2"),
        retirement_proof_digest=_DIGEST_PROOF,
        retired_at=_UTC_RETIRED,
        shared_root=str(new_root),
    )
    preview = store.preview(b1.project_id, proof)
    op_id = kernel.OperationId("op-r7-rec-01")
    store.prepare(b1.project_id, operation_id=op_id, expected_digest=preview.expected_digest, shared_proof=proof)
    store.install_disabled_successor(b1.project_id, op_id)

    # Simulate stale inventory after install_disabled_successor -> _reconcile_ahead must mirror it back.
    with store._hold_locks():
        registry.mirror_recovery_binding_to_inventory_locked(
            project_id=b1.project_id,
            new_shared_root=str(old_root),
            new_enabled=True,
            registry_revision=1,
        )
        op = store.read_operation(op_id)
        assert op is not None
        stale_op = replace(op, phase="prepared")
        store._save_op(stale_op, create=False)
        snap = registry.load_uncached()
        live_b = next(b for b in snap.bindings if b.project_id == b1.project_id)
        reconciled = store._reconcile_ahead(snap, live_b, stale_op)
        assert reconciled.phase == "awaiting_precheck"

    inv_mid = {e["project_id"]: e for e in registry.load_inventory()["entries"]}
    assert inv_mid["proj-r7-rec"]["shared_root"] == str(new_root)
    assert inv_mid["proj-r7-rec"]["enabled"] is False

    store.record_precheck_result(
        b1.project_id,
        op_id,
        SharedPrecheckOutcome(
            operation_id=op_id,
            project_id=b1.project_id,
            successor_generation=kernel.Incarnation("gen-2"),
            passed=True,
            precheck_digest=_DIGEST_PRECHECK,
            checked_at=_UTC_CHECKED,
        ),
    )
    # Simulate Crash 4B: registry commits confirmed_rec + enabled=True, then crash before inventory mirror & receipt.
    orig_mirror = registry.mirror_recovery_binding_to_inventory_locked
    orig_save_receipt = store._save_receipt
    monkeypatch.setattr(registry, "mirror_recovery_binding_to_inventory_locked", lambda **_kw: None)
    monkeypatch.setattr(store, "_save_receipt", lambda _rec: (_ for _ in ()).throw(RuntimeError("crash-4b")))
    with pytest.raises(RuntimeError, match="crash-4b"):
        store.confirm_enablement(b1.project_id, op_id, confirm_generation=kernel.Incarnation("gen-2"))
    inv_crashed = {e["project_id"]: e for e in registry.load_inventory()["entries"]}
    assert inv_crashed["proj-r7-rec"]["enabled"] is False

    # Restore real mirror & receipt save -> replay hits Step 1 and mirrors enabled=True to inventory.
    monkeypatch.setattr(registry, "mirror_recovery_binding_to_inventory_locked", orig_mirror)
    monkeypatch.setattr(store, "_save_receipt", orig_save_receipt)
    store.confirm_enablement(b1.project_id, op_id, confirm_generation=kernel.Incarnation("gen-2"))
    inv_final = {e["project_id"]: e for e in registry.load_inventory()["entries"]}
    assert inv_final["proj-r7-rec"]["shared_root"] == str(new_root)
    assert inv_final["proj-r7-rec"]["enabled"] is True


def test_t1_p1_3_materialize_multi_task_same_owner_reconciles_both(tmp_path: Path) -> None:
    """Two tasks sharing an owner scope materialized from one ref get distinct tx_ids and both reconcile."""
    from qqtools.plugins.qexp import project
    from qqtools.plugins.qexp.projections.coverage.publisher import MonotonicProjectionPublisher

    store = storage.DurableStore()
    root = tmp_path / "shared" / ".qexp"
    initialize_shared_root(root, storage=store, project_id=_PROJECT_ID, created_at=_T0)
    sink = _RecordingSink()
    proj = project.ProjectStore(
        root,
        storage=store,
        projection_sink=sink,
        require_class_a_for_multiwriter=False,
    )
    scopes = proj.reader._scope_fences()
    deps = proj.reader._dependency_graph()
    env = {
        "tasks": proj.reader._task_store,
        "tx": ProjectTx(
            proj.layout,
            project_id=_PROJECT_ID,
            storage=store,
            locks=proj.locks,
            scope_fences=scopes,
            projection_sink=sink,
            require_class_a_for_multiwriter=False,
        ),
        "locks": proj.locks,
    }
    deps._tx = env["tx"]

    t_a, t_b, t_dep = _tid("mat-multi-a"), _tid("mat-multi-b"), _tid("mat-multi-dep")
    task_a = _seed_task(env, t_a)
    _seed_task(env, t_b)
    _seed_task(env, t_dep)
    owner_scope = ready_owner_scope_key(task_a.placement, group_name=None)

    # Register a single unmaterialized batch updating both t_a and t_b (same owner scope).
    batch_tx = kernel.TxId("sub-multi-same-owner")
    deps.register_submission_edges(
        {t_a: (t_dep,), t_b: (t_dep,)},
        tx_id=batch_tx,
        actor=_CLI,
        track_unmaterialized=True,
        updated_at=_T0,
    )
    sink.events.clear()

    count = deps.materialize_pending_dependency_tx(actor=_CLI, updated_at=_T0)
    assert count == 1

    # Both tasks must have distinct non-colliding PendingTxIntents with their own subject_id.
    owner_snap = scopes.read_scope_fence(owner_scope, ensure_durable=True)
    assert owner_snap is not None
    pending_by_subject = {it.subject_id: it for it in scopes.iter_pending_intents(owner_snap, ensure_durable=True)}
    assert t_a.value in pending_by_subject
    assert t_b.value in pending_by_subject
    assert pending_by_subject[t_a.value].tx_id != pending_by_subject[t_b.value].tx_id

    upserted = {ev.task_id: ev for ev in sink.events if isinstance(ev, TaskUpsertedEvent)}
    assert set(upserted) == {t_a, t_b}
    assert upserted[t_a].tx_id == pending_by_subject[t_a.value].tx_id
    assert upserted[t_b].tx_id == pending_by_subject[t_b.value].tx_id

    # Simulate crash before projection sink: reconcile_stalled_pending must apply & clear both tasks.
    projected_ids: list[str] = []

    from qqtools.plugins.qexp.projections.coverage.publisher import LeafApplyResult, MonotonicDelta

    class _FakeApplier:
        def apply_to_leaf(
            self,
            current_manifest: Any,
            deltas: Any,
            *,
            clear_all_floors: bool,
        ) -> LeafApplyResult:
            for d in deltas:
                projected_ids.append(d.entity_id)
            return LeafApplyResult(view_root=None, view_root_digest=None, changed=bool(deltas))

    pub: MonotonicProjectionPublisher[MonotonicDelta] = MonotonicProjectionPublisher(
        proj,
        project_id=_PROJECT_ID,
        storage=store,
        locks=proj.locks,
        scope_fences=scopes,
    )
    resolutions = pub.reconcile_stalled_pending(
        owner_scope,
        actor=_CLI,
        max_intents=8,
        project_reader=proj.reader,
        task_delta_builder=lambda intent, _res, task, _tomb: (
            (
                MonotonicDelta(
                    tx_id=intent.tx_id,
                    entity_id=task.task_id.value,
                    source_rev=(task.rev.value,),
                    op="upsert",
                    payload={"task_id": task.task_id.value},
                ),
            )
            if task is not None and task.rev is not None
            else ()
        ),
        applier=_FakeApplier(),
    )
    assert len(resolutions) == 2
    assert {r.tx_id for r in resolutions} == {
        pending_by_subject[t_a.value].tx_id,
        pending_by_subject[t_b.value].tx_id,
    }
    assert set(projected_ids) == {t_a.value, t_b.value}
    assert all(r.action in {"published", "cleared"} for r in resolutions), resolutions
    after_owner = scopes.read_scope_fence(owner_scope, ensure_durable=True)
    assert after_owner is not None and not after_owner.pending
