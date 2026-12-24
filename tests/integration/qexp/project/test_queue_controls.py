"""Integration tests for ``qexp_v2.project.queue_controls`` (G1-P17)."""

from __future__ import annotations

import ast
import secrets
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, storage
from qqtools.plugins.qexp.project import queue_controls as qc_mod
from qqtools.plugins.qexp.project.events import (
    DomainEvent,
    ProjectReasonCode,
    ScopeCatalogChangedEvent,
    TaskUpsertedEvent,
)
from qqtools.plugins.qexp.project.format import initialize_shared_root
from qqtools.plugins.qexp.project.group_cell import GroupCellStore, GroupWorkerEntry
from qqtools.plugins.qexp.project.layout import ProjectLayout, observation_shard_scope_key, ready_owner_scope_key
from qqtools.plugins.qexp.project.locks import ProjectLockManager
from qqtools.plugins.qexp.project.queue_controls import (
    QueueControlEnvelope,
    QueueControlItemResult,
    QueueControlItemStatus,
    QueueControlService,
)
from qqtools.plugins.qexp.project.rank_authority import RankAuthorityStore
from qqtools.plugins.qexp.project.reconcile import ReconcileService, ReconcileTxRequest
from qqtools.plugins.qexp.project.registration import RegisterMachineRequest, RegistrationStore
from qqtools.plugins.qexp.project.scope_fence import ScopeFenceStore
from qqtools.plugins.qexp.project.task_cell import (
    TaskActiveClaim,
    TaskActor,
    TaskAggregate,
    TaskCellStore,
    TaskControlState,
    TaskCurrentAttempt,
    TaskSchedulingState,
    TaskSpecRef,
    TaskTombstone,
)

_UTC = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
_UTC_STR = "2026-12-21T12:00:00Z"
_M1 = kernel.MachineName("gpu-01")
_M2 = kernel.MachineName("gpu-02")
_M3 = kernel.MachineName("gpu-03")
_GROUP = kernel.GroupName("exp-a")


def _new_task_id() -> kernel.TaskId:
    return kernel.TaskId.from_entropy(secrets.token_bytes(8))


def _cli_actor() -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=_M1)


def _worker_cli_actor() -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.WORKER,
        delegator=kernel.PrincipalKind.CLI,
        machine_name=_M1,
    )


def _live_agent_actor() -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.LIVE_AGENT,
        machine_name=_M1,
        runtime_id=kernel.RuntimeId("1" * 64),
        executor_epoch=kernel.Epoch(1),
        registration_generation=kernel.Incarnation("reg-gen-1"),
    )


def _worker_live_agent_actor() -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.WORKER,
        delegator=kernel.PrincipalKind.LIVE_AGENT,
        machine_name=_M1,
        runtime_id=kernel.RuntimeId("1" * 64),
        executor_epoch=kernel.Epoch(1),
        registration_generation=kernel.Incarnation("reg-gen-1"),
    )


def _cli_drain_actor() -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI_DRAIN, machine_name=_M1)


def _worker_cli_drain_actor() -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.WORKER,
        delegator=kernel.PrincipalKind.CLI_DRAIN,
        machine_name=_M1,
    )


def _runner_actor() -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(kernel.PrincipalKind.RUNNER, machine_name=_M1)


class _RecordingSink:
    def __init__(self, locks: ProjectLockManager) -> None:
        self._locks = locks
        self.batches: list[tuple[DomainEvent, ...]] = []
        self.stack_empty_on_call: list[bool] = []

    def on_committed_events(self, events: tuple[DomainEvent, ...]) -> None:
        self.stack_empty_on_call.append(len(self._locks.held_locks()) == 0)
        self.batches.append(events)

    @property
    def events(self) -> list[DomainEvent]:
        return [ev for batch in self.batches for ev in batch]


class _SpyLockHierarchy(storage.LockHierarchy):
    """Records every lock acquire/release and the simultaneously held ranks."""

    def __init__(self) -> None:
        super().__init__()
        self.history: list[tuple[str, int, str, tuple[int, ...]]] = []

    @contextmanager
    def _wrap(self, ctx: Any, key: storage.LockKey, kind: str) -> Any:
        with ctx as acq:
            held_ranks = tuple(k.rank for k, _ in self.held_locks())
            self.history.append((f"acquire:{kind}", key.rank, key.canonical_path, held_ranks))
            try:
                yield acq
            finally:
                self.history.append((f"release:{kind}", key.rank, key.canonical_path, held_ranks))

    def shared(self, key: storage.LockKey, *, blocking: bool = True, create: bool = False) -> Any:
        return self._wrap(super().shared(key, blocking=blocking, create=create), key, "sh")

    def exclusive(self, key: storage.LockKey, *, blocking: bool = True, create: bool = True) -> Any:
        return self._wrap(super().exclusive(key, blocking=blocking, create=create), key, "ex")


def _build_env(tmp_path: Path, *, use_spy: bool = False) -> dict[str, Any]:
    store = storage.DurableStore()
    root = tmp_path / "proj" / ".qexp"
    identity = initialize_shared_root(root, storage=store, created_at=_UTC)
    layout = ProjectLayout(root)
    hierarchy = _SpyLockHierarchy() if use_spy else storage.LockHierarchy()
    locks = ProjectLockManager(layout, hierarchy=hierarchy)
    sink = _RecordingSink(locks)
    tasks = TaskCellStore(layout, storage=store, locks=locks)
    groups = GroupCellStore(layout, storage=store, locks=locks)
    ranks = RankAuthorityStore(layout, storage=store, locks=locks)
    scopes = ScopeFenceStore(layout, project_id=identity.project_id, storage=store, locks=locks)
    registrations = RegistrationStore(layout, storage=store, locks=locks)
    for idx, mach in enumerate((_M1, _M2, kernel.MachineName("gpu-03")), start=1):
        reg_actor = kernel.VerifiedActor.for_principal(
            kernel.PrincipalKind.CLI,
            machine_name=mach,
            runtime_id=kernel.RuntimeId(f"{idx}" * 64),
            registration_generation=kernel.Incarnation(f"gen-{idx:04d}"),
        )
        registrations.register_machine(
            RegisterMachineRequest(
                machine_name=mach,
                runtime_id=kernel.RuntimeId(f"{idx}" * 64),
                shared_root=root,
                host_id=kernel.HostId(f"host-{idx}"),
                registration_generation=kernel.Incarnation(f"gen-{idx:04d}"),
            ),
            actor=reg_actor,
        )
    service = QueueControlService(
        layout,
        project_id=identity.project_id,
        storage=store,
        locks=locks,
        task_store=tasks,
        group_store=groups,
        rank_authority=ranks,
        scope_fences=scopes,
        projection_sink=sink,
        require_class_a_for_multiwriter=False,
    )
    return {
        "store": store,
        "layout": layout,
        "project_id": identity.project_id,
        "hierarchy": hierarchy,
        "locks": locks,
        "sink": sink,
        "tasks": tasks,
        "groups": groups,
        "ranks": ranks,
        "scopes": scopes,
        "service": service,
    }


def _seed_group(
    env: dict[str, Any],
    group_name: kernel.GroupName = _GROUP,
    workers: dict[str, GroupWorkerEntry] | None = None,
) -> None:
    worker_map = (
        workers
        if workers is not None
        else {
            _M1.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=4, state_epoch=1),
            _M2.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=4, state_epoch=1),
        }
    )
    groups: GroupCellStore = env["groups"]
    locks: ProjectLockManager = env["locks"]
    tx_id = kernel.TxId(f"seed-grp-{secrets.token_hex(4)}")
    payload = groups.prepare_group_write(
        group_name=group_name,
        tx_id=tx_id,
        worker_set=worker_map,
        updated_at=_UTC_STR,
        actor=_cli_actor(),
    )
    with locks.shared(locks.schema_key(), create=False), locks.exclusive(locks.group_key(group_name), create=True):
        cell = groups.cell(group_name)
        outcome = cell.cas_publish(
            0,
            payload,
            tx_id=tx_id.value,
            commit_nonce=secrets.token_hex(16),
            causal_chain_verifier=lambda hr, _tx, n: cell.verify_hash_chain_membership(hr, 1, n),
        )
        assert isinstance(outcome, storage.Won)


def _seed_task(
    env: dict[str, Any],
    *,
    task_id: kernel.TaskId | None = None,
    group_name: kernel.GroupName | None = None,
    placement: kernel.TaskPlacement | None = None,
    queue_rank: int = 10,
    paused: bool = False,
    phase: str = "queued",
    claimed: bool = False,
    cleanup_pending: bool = False,
    gather: kernel.GatherBinding | None = None,
    requested_gpus: int = 1,
) -> TaskAggregate:
    tid = task_id or _new_task_id()
    if placement is None:
        placement = (
            kernel.TaskPlacement(mode=kernel.PlacementMode.GROUP)
            if group_name is not None
            else kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(_M1,))
        )
    inline = {"command": ["python", "train.py"]}
    spec_ref = TaskSpecRef(
        lane=kernel.Lane.GPU,
        requested_gpus=requested_gpus,
        requested_cpus=None,
        working_directory="/tmp/work",
        spec_digest=kernel.Digest(storage.canonical_json_digest(inline)),
        inline_spec=inline,
    )
    active_claim: TaskActiveClaim | None = None
    current_attempt: TaskCurrentAttempt | None = None
    fencing_epoch = 0
    if claimed or phase == "running":
        attempt_id = kernel.AttemptId(tid, 1)
        fencing_epoch = 1
        active_claim = TaskActiveClaim(
            attempt_id=attempt_id,
            attempt_number=1,
            fencing_token=kernel.FencingToken(1),
            machine_name=_M1,
            runtime_id=kernel.RuntimeId("a" * 64),
            registration_generation=kernel.Incarnation("reg-1"),
            acquisition_id=kernel.AcquisitionId("acq-1"),
            assigned_gpus=(0,),
            assigned_cpus=0,
            authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
        )
        current_attempt = TaskCurrentAttempt(
            attempt_id=attempt_id,
            attempt_number=1,
            phase="running" if phase == "running" else "claimed",
            launch_id=kernel.LaunchId("launch-1") if phase == "running" else None,
            launch_authorized_at=_UTC_STR if phase == "running" else None,
        )

    agg = TaskAggregate(
        task_id=tid,
        name=f"task-{tid.value}",
        created_at=_UTC_STR,
        updated_at=_UTC_STR,
        phase=phase,  # type: ignore[arg-type]
        phase_changed_at=_UTC_STR,
        spec_ref=spec_ref,
        group_name=group_name,
        placement=placement,
        scheduling=TaskSchedulingState(
            queue_rank=queue_rank,
            paused=paused,
            paused_at=_UTC_STR if paused else None,
            gather=gather,
        ),
        control=TaskControlState(
            cleanup_pending=cleanup_pending,
            cleanup_op_id=kernel.OperationId("cln-1") if cleanup_pending else None,
        ),
        actor=TaskActor.from_verified(_cli_actor()),
        fencing_epoch=fencing_epoch,
        active_claim=active_claim,
        current_attempt=current_attempt,
    )
    tasks: TaskCellStore = env["tasks"]
    locks: ProjectLockManager = env["locks"]
    tx_id = kernel.TxId(f"seed-{tid.value}")
    with locks.shared(locks.schema_key(), create=False), locks.exclusive(locks.task_key(tid), create=True):
        cell = tasks.cell(tid)
        outcome = cell.cas_publish(
            0,
            agg.to_payload(),
            tx_id=tx_id.value,
            commit_nonce=secrets.token_hex(16),
            causal_chain_verifier=lambda hr, _tx, n: cell.verify_hash_chain_membership(hr, 1, n),
        )
        assert isinstance(outcome, storage.Won)
    loaded = tasks.read_task(tid)
    assert loaded is not None
    return loaded


def test_exports_and_import_boundaries() -> None:
    expected = {
        "QueueControlEnvelope",
        "QueueControlItemResult",
        "QueueControlItemStatus",
        "QueueControlService",
    }
    assert set(qc_mod.__all__) == expected
    assert all(not name.startswith("_") for name in qc_mod.__all__)
    assert QueueControlItemStatus is not None

    src_path = Path(qc_mod.__file__)
    source = src_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(src_path))
    forbidden_siblings = {
        "submission",
        "execution_claim",
        "execution_lifecycle",
        "reconcile",
        "cleanup",
        "group_control",
        "store",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.level > 0 or (node.module is not None and not node.module.startswith("qqtools.")), (
                f"Non-relative internal import: {ast.dump(node)}"
            )
            if node.level == 1 and node.module in forbidden_siblings:
                pytest.fail(f"Forbidden Tier 3C/3D/4 import: .{node.module}")
            if node.module and "qexp." in node.module:
                pytest.fail(f"Legacy qexp import forbidden: {node.module}")
        if isinstance(node, ast.Attribute):
            if node.attr in {"loads", "dumps", "flock", "resolve"}:
                if isinstance(node.value, ast.Name) and node.value.id in {"json", "fcntl", "Path"}:
                    pytest.fail(f"Forbidden bare call: {node.value.id}.{node.attr}")


def test_move_tasks_front_and_back_releases_rank65_before_task_scope_locks(tmp_path: Path) -> None:
    env = _build_env(tmp_path, use_spy=True)
    _seed_group(env)
    ranks: RankAuthorityStore = env["ranks"]
    ranks.allocate_back(10, tx_id=kernel.TxId("seed-ranks"), actor=_cli_actor())

    t1 = _seed_task(env, queue_rank=5)
    t2 = _seed_task(env, group_name=_GROUP, queue_rank=8)

    spy: _SpyLockHierarchy = env["hierarchy"]
    spy.history.clear()

    service: QueueControlService = env["service"]
    tx_front = kernel.TxId("tx-move-front-1")
    front_env = service.move_tasks((t2.task_id, t1.task_id), position="front", actor=_cli_actor(), tx_id=tx_front)

    assert isinstance(front_env, QueueControlEnvelope)
    assert front_env.operation == "move_tasks_front"
    assert front_env.updated_count == 2
    assert front_env.unchanged_count == 0
    assert front_env.rejected_count == 0
    assert [item.status for item in front_env.items] == ["updated", "updated"]
    # Caller order preserved: t2 < t1 < old min_rank (1)
    r_t2 = front_env.items[0].queue_rank
    r_t1 = front_env.items[1].queue_rank
    assert r_t2 is not None and r_t1 is not None
    assert r_t2 < r_t1 < 1

    # Verify Rank 65 acquired and released strictly before any of ranks 40/50/80/81.
    rank65_releases = [i for i, ev in enumerate(spy.history) if ev[0] == "release:ex" and ev[1] == 65]
    assert len(rank65_releases) == 1
    first_task_or_scope_idx = next(i for i, ev in enumerate(spy.history) if ev[1] in {40, 50, 80, 81})
    assert rank65_releases[0] < first_task_or_scope_idx
    for event, rank, _path, held_ranks in spy.history:
        if rank in {40, 50, 70, 80, 81}:
            assert 65 not in held_ranks, f"Rank 65 held during {event} rank={rank}"
        if rank == 65:
            assert not any(r >= 70 for r in held_ranks)

    # Verify task state, tx_decisions, dirty scopes, and post-commit events.
    tasks: TaskCellStore = env["tasks"]
    scopes: ScopeFenceStore = env["scopes"]
    t2_after = tasks.read_task(t2.task_id)
    t1_after = tasks.read_task(t1.task_id)
    assert t2_after is not None and t1_after is not None
    assert t2_after.scheduling.queue_rank == r_t2
    assert t1_after.scheduling.queue_rank == r_t1
    assert t2_after.rev == kernel.Revision(2)
    assert t1_after.rev == kernel.Revision(2)

    dec2 = tasks.lookup_tx_decision(t2.task_id, front_env.items[0].tx_id)  # type: ignore[arg-type]
    assert dec2 is not None
    assert dec2.subject_kind is kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION
    assert dec2.op_kind == "move_tasks_front"
    assert dec2.outcome == "committed"

    assert front_env.tx_id == tx_front
    assert front_env.items[0].tx_id is not None and front_env.items[1].tx_id is not None
    assert front_env.items[0].tx_id != front_env.items[1].tx_id
    for item, tid, owner in (
        (front_env.items[0], t2.task_id, ready_owner_scope_key(t2.placement, group_name=_GROUP)),
        (front_env.items[1], t1.task_id, ready_owner_scope_key(t1.placement)),
    ):
        assert item.tx_id is not None
        owner_fence = scopes.read_scope_fence(owner)
        obs_fence = scopes.read_scope_fence(observation_shard_scope_key(tid))
        assert owner_fence is not None and item.tx_id.value in owner_fence.pending
        assert owner_fence.pending[item.tx_id.value].subject_id == tid.value
        assert obs_fence is not None and item.tx_id.value in obs_fence.pending
        assert obs_fence.pending[item.tx_id.value].subject_id == tid.value

    sink: _RecordingSink = env["sink"]
    assert all(sink.stack_empty_on_call)
    assert len(sink.events) == 2
    assert all(isinstance(ev, TaskUpsertedEvent) and not ev.entered_terminal for ev in sink.events)

    # move_tasks(position="back") allocates strictly above previous max_rank (10).
    spy.history.clear()
    tx_back = kernel.TxId("tx-move-back-1")
    back_env = service.move_tasks((t1.task_id, t2.task_id), position="back", actor=_cli_actor(), tx_id=tx_back)
    assert back_env.updated_count == 2
    b_t1 = back_env.items[0].queue_rank
    b_t2 = back_env.items[1].queue_rank
    assert b_t1 is not None and b_t2 is not None
    assert 10 < b_t1 < b_t2

    r65_rel = next(i for i, ev in enumerate(spy.history) if ev[0] == "release:ex" and ev[1] == 65)
    first_40_50_81 = next(i for i, ev in enumerate(spy.history) if ev[1] in {40, 50, 80, 81})
    assert r65_rel < first_40_50_81

    # Validation checks.
    with pytest.raises(kernel.ValidationError):
        service.move_tasks((t1.task_id,), position="middle", actor=_cli_actor())  # type: ignore[arg-type]
    with pytest.raises(kernel.ValidationError):
        service.move_tasks((), position="front", actor=_cli_actor())
    with pytest.raises(kernel.ValidationError):
        service.move_tasks((t1.task_id, t1.task_id), position="front", actor=_cli_actor())


def test_pause_and_resume_tasks_idempotency_and_events(tmp_path: Path) -> None:
    env = _build_env(tmp_path)
    t_active = _seed_task(env, paused=False)
    t_paused = _seed_task(env, paused=True)
    missing_id = _new_task_id()

    service: QueueControlService = env["service"]
    tasks: TaskCellStore = env["tasks"]
    scopes: ScopeFenceStore = env["scopes"]
    sink: _RecordingSink = env["sink"]

    tx_pause = kernel.TxId("tx-pause-1")
    p_env = service.pause_tasks((t_active.task_id, t_paused.task_id, missing_id), actor=_cli_actor(), tx_id=tx_pause)
    assert p_env.updated_count == 1
    assert p_env.unchanged_count == 1
    assert p_env.rejected_count == 1
    assert [it.status for it in p_env.items] == ["updated", "unchanged", "rejected"]
    assert p_env.items[0].previous_paused is False
    assert p_env.items[0].paused is True
    assert p_env.items[2].reason == kernel.ReasonRef("project", ProjectReasonCode.TASK_NOT_FOUND.value)

    active_after = tasks.read_task(t_active.task_id)
    paused_after = tasks.read_task(t_paused.task_id)
    assert active_after is not None and active_after.scheduling.paused is True
    assert active_after.scheduling.paused_at == _UTC_STR or active_after.scheduling.paused_at is not None
    assert active_after.rev == kernel.Revision(2)
    assert paused_after is not None and paused_after.rev == kernel.Revision(1)

    p_item_tx = p_env.items[0].tx_id
    assert p_env.tx_id == tx_pause
    assert p_item_tx is not None
    dec = tasks.lookup_tx_decision(t_active.task_id, p_item_tx)
    assert dec is not None and dec.op_kind == "pause_task"
    assert dec.subject_kind is kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION

    owner_fence = scopes.read_scope_fence(ready_owner_scope_key(t_active.placement))
    obs_fence = scopes.read_scope_fence(observation_shard_scope_key(t_active.task_id))
    assert owner_fence is not None and p_item_tx.value in owner_fence.pending
    assert owner_fence.pending[p_item_tx.value].subject_id == t_active.task_id.value
    assert obs_fence is not None and p_item_tx.value in obs_fence.pending
    assert obs_fence.pending[p_item_tx.value].subject_id == t_active.task_id.value
    assert len(sink.events) == 1
    assert isinstance(sink.events[0], TaskUpsertedEvent)
    assert sink.events[0].entered_terminal is False

    # Repeat pause is idempotent unchanged (zero writes, zero new events).
    tx_pause_2 = kernel.TxId("tx-pause-2")
    p_env_2 = service.pause_tasks((t_active.task_id,), actor=_cli_actor(), tx_id=tx_pause_2)
    assert p_env_2.unchanged_count == 1
    assert p_env_2.updated_count == 0
    assert tasks.read_task(t_active.task_id).rev == kernel.Revision(2)  # type: ignore[union-attr]
    assert tx_pause_2.value not in scopes.read_scope_fence(ready_owner_scope_key(t_active.placement)).pending  # type: ignore[union-attr]
    assert len(sink.events) == 1

    # Resume toggles back to paused=False.
    tx_resume = kernel.TxId("tx-resume-1")
    r_env = service.resume_tasks((t_active.task_id,), actor=_cli_actor(), tx_id=tx_resume)
    assert r_env.updated_count == 1
    resumed = tasks.read_task(t_active.task_id)
    assert resumed is not None
    assert resumed.scheduling.paused is False
    assert resumed.scheduling.paused_at is None
    assert resumed.rev == kernel.Revision(3)
    assert r_env.items[0].tx_id is not None
    dec_res = tasks.lookup_tx_decision(t_active.task_id, r_env.items[0].tx_id)
    assert dec_res is not None and dec_res.op_kind == "resume_task"

    # Repeat resume is unchanged with zero rev bump.
    r_env_2 = service.resume_tasks((t_active.task_id,), actor=_cli_actor())
    assert r_env_2.unchanged_count == 1
    assert tasks.read_task(t_active.task_id).rev == kernel.Revision(3)  # type: ignore[union-attr]


def test_set_task_placement_cross_owner_catalog_and_validations(tmp_path: Path) -> None:
    env = _build_env(tmp_path, use_spy=True)
    _seed_group(
        env,
        workers={
            _M1.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=4, state_epoch=1),
            _M2.value: GroupWorkerEntry(state="draining", scheduling_role="primary", gpu_limit_gpus=4, state_epoch=1),
        },
    )
    t_std = _seed_task(env, placement=kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_M1,)))
    t_grp = _seed_task(env, group_name=_GROUP, placement=kernel.TaskPlacement(kernel.PlacementMode.GROUP))
    t_gather = _seed_task(
        env,
        placement=kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_M1, _M2)),
        gather=kernel.GatherBinding(
            gather_id=kernel.GatherId("gth-1"),
            target_machine=_M1,
            generation=kernel.Generation(1),
        ),
    )

    service: QueueControlService = env["service"]
    scopes: ScopeFenceStore = env["scopes"]
    tasks: TaskCellStore = env["tasks"]
    sink: _RecordingSink = env["sink"]
    spy: _SpyLockHierarchy = env["hierarchy"]

    # 1. Cross-owner: ready:machine.gpu-01 -> ready:machine.gpu-02
    spy.history.clear()
    tx1 = kernel.TxId("tx-place-m2")
    p_m2 = kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_M2,))
    res1 = service.set_task_placement(t_std.task_id, p_m2, actor=_cli_actor(), tx_id=tx1)
    assert res1.updated_count == 1
    assert res1.items[0].placement == p_m2

    # Assert strict lock order: 10(SH) -> 50(EX) -> 80(EX ready:catalog) -> sorted 81(EX)
    order_ranks = [ev[1] for ev in spy.history if ev[0].startswith("acquire:")]
    idx_80 = order_ranks.index(80)
    assert all(r < 80 for r in order_ranks[:idx_80])
    assert all(r == 81 for r in order_ranks[idx_80 + 1 :])

    catalog_scope = kernel.ScopeKey("ready:catalog")
    old_scope = kernel.ScopeKey("ready:machine.gpu-01")
    new_scope = kernel.ScopeKey("ready:machine.gpu-02")
    obs_scope = observation_shard_scope_key(t_std.task_id)

    for sk in (catalog_scope, old_scope, new_scope, obs_scope):
        snap = scopes.read_scope_fence(sk)
        assert snap is not None and tx1.value in snap.pending, f"Scope {sk.value} missing pending tx"

    batch1 = sink.batches[-1]
    task_evs = [ev for ev in batch1 if isinstance(ev, TaskUpsertedEvent)]
    cat_evs = [ev for ev in batch1 if isinstance(ev, ScopeCatalogChangedEvent)]
    assert len(task_evs) == 1
    assert task_evs[0].previous_ready_owner == old_scope
    assert task_evs[0].current_ready_owner == new_scope
    assert task_evs[0].entered_terminal is False
    assert len(cat_evs) == 1
    assert cat_evs[0].catalog_rev == scopes.read_scope_fence(catalog_scope).rev  # type: ignore[union-attr]

    # 2. Cross-owner: ready:machine.gpu-02 -> ready:standalone
    tx2 = kernel.TxId("tx-place-standalone")
    p_multi = kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_M1, _M2))
    res2 = service.set_task_placement(t_std.task_id, p_multi, actor=_cli_actor(), tx_id=tx2)
    assert res2.updated_count == 1
    standalone_scope = kernel.ScopeKey("ready:standalone")
    for sk in (catalog_scope, new_scope, standalone_scope, obs_scope):
        snap = scopes.read_scope_fence(sk)
        assert snap is not None and tx2.value in snap.pending
    batch2 = sink.batches[-1]
    assert any(
        isinstance(ev, TaskUpsertedEvent)
        and ev.previous_ready_owner == new_scope
        and ev.current_ready_owner == standalone_scope
        for ev in batch2
    )
    assert any(isinstance(ev, ScopeCatalogChangedEvent) for ev in batch2)

    # 3. Same-owner change (ready:standalone -> ready:standalone) skips ready:catalog.
    tx3 = kernel.TxId("tx-place-same-owner")
    p_multi_2 = kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_M1, _M3))
    res3 = service.set_task_placement(t_std.task_id, p_multi_2, actor=_cli_actor(), tx_id=tx3)
    assert res3.updated_count == 1
    assert tx3.value not in scopes.read_scope_fence(catalog_scope).pending  # type: ignore[union-attr]
    assert not any(isinstance(ev, ScopeCatalogChangedEvent) for ev in sink.batches[-1])

    # 4. Unchanged placement is zero-write.
    rev_before = tasks.read_task(t_std.task_id).rev  # type: ignore[union-attr]
    res_same = service.set_task_placement(t_std.task_id, p_multi_2, actor=_cli_actor())
    assert res_same.unchanged_count == 1
    assert tasks.read_task(t_std.task_id).rev == rev_before  # type: ignore[union-attr]

    # 5. Reject PlacementMode.GROUP on standalone task.
    res_grp_reject = service.set_task_placement(
        t_std.task_id, kernel.TaskPlacement(kernel.PlacementMode.GROUP), actor=_cli_actor()
    )
    assert res_grp_reject.rejected_count == 1
    assert res_grp_reject.items[0].detail == "group_placement_requires_group"

    # 6. Retargeting away from active GatherBinding target_machine auto-releases the Gather overlay.
    res_gth_release = service.set_task_placement(
        t_gather.task_id, kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_M2,)), actor=_cli_actor()
    )
    assert res_gth_release.updated_count == 1
    updated_gather_task = tasks.read_task(t_gather.task_id)
    assert updated_gather_task is not None
    assert updated_gather_task.scheduling.gather is None
    assert updated_gather_task.placement == kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_M2,))

    # 7. Grouped task rejects draining/unknown worker, accepts active worker.
    res_drain = service.set_task_placement(
        t_grp.task_id, kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_M2,)), actor=_cli_actor()
    )
    assert res_drain.rejected_count == 1
    assert res_drain.items[0].detail == "worker_not_active:gpu-02:draining"

    res_ok_grp = service.set_task_placement(
        t_grp.task_id, kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_M1,)), actor=_cli_actor()
    )
    assert res_ok_grp.updated_count == 1
    assert tasks.read_task(t_grp.task_id).placement == kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_M1,))  # type: ignore[union-attr]


def test_ineligible_tasks_rejected_without_mutating_rev(tmp_path: Path) -> None:
    env = _build_env(tmp_path)
    tasks: TaskCellStore = env["tasks"]
    service: QueueControlService = env["service"]

    t_claimed = _seed_task(env, claimed=True)
    t_running = _seed_task(env, phase="running")
    t_succeeded = _seed_task(env, phase="succeeded")
    t_failed = _seed_task(env, phase="failed")
    t_cancelled = _seed_task(env, phase="cancelled")
    t_cleanup = _seed_task(env, cleanup_pending=True)
    t_tombstoned = _seed_task(env)
    tasks.write_tombstone(
        TaskTombstone(
            task_id=t_tombstoned.task_id,
            cleanup_obligation_id=kernel.OperationId("cln-tomb"),
            cleaned_at=_UTC_STR,
            cleaned_by_machine=_M1,
            final_task_rev=kernel.Revision(1),
            required_machines=(_M1,),
            last_attempt_number=0,
            fencing_epoch=0,
        )
    )
    t_missing = _new_task_id()

    ineligible_tasks = [t_claimed, t_running, t_succeeded, t_failed, t_cancelled, t_cleanup, t_tombstoned]
    ineligible_ids = [t.task_id for t in ineligible_tasks] + [t_missing]
    initial_revs = {t.task_id: t.rev for t in ineligible_tasks}

    for env_res in (
        service.move_tasks(ineligible_ids, position="front", actor=_cli_actor()),
        service.pause_tasks(ineligible_ids, actor=_cli_actor()),
        service.resume_tasks(ineligible_ids, actor=_cli_actor()),
    ):
        assert env_res.updated_count == 0
        assert env_res.unchanged_count == 0
        assert env_res.rejected_count == len(ineligible_ids)
        assert all(item.status == "rejected" and item.reason is not None for item in env_res.items)

    new_placement = kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_M2,))
    for tid in ineligible_ids:
        res = service.set_task_placement(tid, new_placement, actor=_cli_actor())
        assert res.rejected_count == 1
        assert res.items[0].status == "rejected"

    for tid, rev in initial_revs.items():
        cur = tasks.read_task(tid)
        assert cur is not None and cur.rev == rev

    # Ensure zero ranks were allocated when all move_tasks targets were ineligible.
    assert env["ranks"].read_bounds().empty is True


def test_capability_denial_matrix(tmp_path: Path) -> None:
    env = _build_env(tmp_path)
    t1 = _seed_task(env)
    service: QueueControlService = env["service"]
    target_placement = kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_M2,))

    denied_actors = [
        _runner_actor(),
        _cli_drain_actor(),
        _live_agent_actor(),
        _worker_live_agent_actor(),
        _worker_cli_drain_actor(),
    ]
    for actor in denied_actors:
        with pytest.raises(kernel.CapabilityDeniedError):
            service.move_tasks((t1.task_id,), position="front", actor=actor)
        with pytest.raises(kernel.CapabilityDeniedError):
            service.pause_tasks((t1.task_id,), actor=actor)
        with pytest.raises(kernel.CapabilityDeniedError):
            service.resume_tasks((t1.task_id,), actor=actor)
        with pytest.raises(kernel.CapabilityDeniedError):
            service.set_task_placement(t1.task_id, target_placement, actor=actor)

    # CLI and WORKER(CLI) both succeed.
    assert service.pause_tasks((t1.task_id,), actor=_cli_actor()).updated_count == 1
    assert service.resume_tasks((t1.task_id,), actor=_worker_cli_actor()).updated_count == 1
    assert service.move_tasks((t1.task_id,), position="front", actor=_worker_cli_actor()).updated_count == 1
    assert service.set_task_placement(t1.task_id, target_placement, actor=_worker_cli_actor()).updated_count == 1


def test_replan_with_fresh_tx_id_when_optimistic_read_is_stale(tmp_path: Path) -> None:
    env = _build_env(tmp_path)
    t1 = _seed_task(env, placement=kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_M1,)))
    service: QueueControlService = env["service"]

    # Simulate optimistic read seeing stale rev=1 while real task was already bumped to rev=2.
    stale_snapshot = env["tasks"].read_task(t1.task_id)
    assert stale_snapshot is not None
    bumped = service.pause_tasks((t1.task_id,), actor=_cli_actor(), tx_id=kernel.TxId("tx-bump"))
    assert bumped.updated_count == 1

    orig_opt_read = service._read_task_optimistic
    calls = {"n": 0}

    def _stale_once(task_id: kernel.TaskId) -> tuple[TaskAggregate | None, bool]:
        calls["n"] += 1
        if calls["n"] == 1:
            return stale_snapshot, False
        return orig_opt_read(task_id)

    service._read_task_optimistic = _stale_once  # type: ignore[method-assign]
    base_tx = kernel.TxId("tx-replan-base")
    res = service.set_task_placement(
        t1.task_id,
        kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_M2,)),
        actor=_cli_actor(),
        tx_id=base_tx,
    )
    assert calls["n"] >= 2
    assert res.updated_count == 1
    assert res.tx_id != base_tx
    assert res.items[0].task_rev == kernel.Revision(3)


def test_multitask_batch_crash_is_independently_reconcilable(tmp_path: Path) -> None:
    """Two tasks sharing ONE ready owner and ONE obs shard get distinct per-task pending intents."""
    env = _build_env(tmp_path)
    # Find two TaskIds that hash into the exact same obs shard.
    t1_id = _new_task_id()
    target_obs = observation_shard_scope_key(t1_id)
    t2_id = _new_task_id()
    while t2_id == t1_id or observation_shard_scope_key(t2_id) != target_obs:
        t2_id = _new_task_id()

    placement = kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_M1,))
    t1 = _seed_task(env, task_id=t1_id, placement=placement, queue_rank=10)
    t2 = _seed_task(env, task_id=t2_id, placement=placement, queue_rank=20)
    owner_scope = ready_owner_scope_key(placement)
    assert observation_shard_scope_key(t1.task_id) == observation_shard_scope_key(t2.task_id) == target_obs

    service: QueueControlService = env["service"]
    scopes: ScopeFenceStore = env["scopes"]
    orig_publish = service._prepare_and_publish_task
    published_ids: list[kernel.TaskId] = []

    class _SimulatedCrash(RuntimeError):
        pass

    def _crash_on_second(current: TaskAggregate, **kwargs: Any) -> TaskAggregate:
        if len(published_ids) == 1:
            raise _SimulatedCrash("crash between task 1 CAS and task 2 CAS")
        updated = orig_publish(current, **kwargs)
        published_ids.append(current.task_id)
        return updated

    service._prepare_and_publish_task = _crash_on_second  # type: ignore[method-assign]
    batch_tx = kernel.TxId("tx-batch-crash-1")
    with pytest.raises(_SimulatedCrash):
        service.move_tasks((t1.task_id, t2.task_id), position="front", actor=_cli_actor(), tx_id=batch_tx)

    assert published_ids == [t1.task_id]
    env["locks"].assert_stack_empty()

    # Both owner and shared obs scopes must hold TWO distinct real per-task pending intents.
    for sk in (owner_scope, target_obs):
        fence_snap = scopes.read_scope_fence(sk)
        assert fence_snap is not None
        assert len(fence_snap.pending) == 2
        subjects = {intent.subject_id: intent for intent in fence_snap.pending.values()}
        assert set(subjects) == {t1.task_id.value, t2.task_id.value}
        assert all(not sid.startswith("batch:") for sid in subjects)
        assert subjects[t1.task_id.value].min_source_rev == 2
        assert subjects[t2.task_id.value].min_source_rev == 2
        assert subjects[t1.task_id.value].tx_id != subjects[t2.task_id.value].tx_id

    owner_snap = scopes.read_scope_fence(owner_scope)
    assert owner_snap is not None
    intents_by_subject = {intent.subject_id: intent for intent in owner_snap.pending.values()}
    tx_t1 = intents_by_subject[t1.task_id.value].tx_id
    tx_t2 = intents_by_subject[t2.task_id.value].tx_id

    # End-to-end A3 repair proof via ReconcileService (mode="scope_fence_seal").
    reconciler = ReconcileService(
        env["layout"],
        project_id=env["project_id"],
        storage=env["store"],
        locks=env["locks"],
        task_store=env["tasks"],
        require_class_a_for_multiwriter=False,
    )
    res_t1 = reconciler.resolve_or_seal_tx(
        ReconcileTxRequest(
            task_id=t1.task_id,
            tx_id=tx_t1,
            subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
            mode="scope_fence_seal",
        ),
        actor=_cli_actor(),
    )
    assert res_t1.decision is kernel.TxDecisionStatus.COMMITTED
    assert res_t1.effect_status is kernel.EffectStatus.COMMITTED

    res_t2 = reconciler.resolve_or_seal_tx(
        ReconcileTxRequest(
            task_id=t2.task_id,
            tx_id=tx_t2,
            subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
            mode="scope_fence_seal",
        ),
        actor=_cli_actor(),
    )
    assert res_t2.decision is kernel.TxDecisionStatus.SEALED_REJECTED
    assert res_t2.effect_status is kernel.EffectStatus.PROVEN_NO_EFFECT

    # Re-verify task 2 was NOT mutated for queue_rank and now carries sealed_rejected decision.
    t2_after = env["tasks"].read_task(t2.task_id)
    assert t2_after is not None and t2_after.scheduling.queue_rank == 20
    dec_t2 = env["tasks"].lookup_tx_decision(t2.task_id, tx_t2)
    assert dec_t2 is not None and dec_t2.outcome == "sealed_rejected"
