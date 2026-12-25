"""Integration tests for ``qexp_v2.project.gather``."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.kernel import (
    CapabilityDeniedError,
    Digest,
    Epoch,
    ExpectedRevision,
    GatherId,
    GatherPolicyState,
    Generation,
    GroupName,
    Incarnation,
    Lane,
    MachineName,
    MachineView,
    OperationId,
    PlacementMode,
    PrincipalKind,
    ProjectId,
    RuntimeId,
    ScopeKey,
    TaskId,
    TaskPlacement,
    TxId,
    TxSubjectKind,
    VerifiedActor,
    effective_capabilities,
)
from qqtools.plugins.qexp.project.events import DomainEvent, GatherSlotUpdatedEvent, TaskUpsertedEvent
from qqtools.plugins.qexp.project.format import initialize_shared_root
from qqtools.plugins.qexp.project.gather import (
    GATHER_SLOT_MAX_BYTES,
    ArmGatherRequest,
    GatherSlotSnapshot,
    GatherStore,
    GatherTargetRef,
    SharedGatherLockRank,
)
from qqtools.plugins.qexp.project.group_cell import GroupCellStore, GroupWorkerEntry
from qqtools.plugins.qexp.project.layout import ProjectLayout, observation_shard_scope_key, ready_owner_scope_key
from qqtools.plugins.qexp.project.locks import SHARED_LOCK_RANKS, LockSpec, ProjectLockManager
from qqtools.plugins.qexp.project.registration import RegisterMachineRequest, RegistrationStore, RetireMachineRequest
from qqtools.plugins.qexp.project.scope_fence import ScopeFenceStore
from qqtools.plugins.qexp.project.task_cell import (
    TaskActor,
    TaskAggregate,
    TaskCellStore,
    TaskControlState,
    TaskSchedulingState,
    TaskSpecRef,
)
from qqtools.plugins.qexp.project.tx import ProjectTx
from qqtools.plugins.qexp.storage import DurableStore, LockHierarchy, LockKey, LockMode, StagingArea, read_only_guard

_UTC = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
_UTC_ISO = "2026-12-21T12:00:00Z"
_PROJECT_ID = ProjectId("proj-gather-test")
_MACHINE = MachineName("gpu-01")
_MACHINE_2 = MachineName("gpu-02")
_GROUP_A = GroupName("exp-alpha")
_GROUP_B = GroupName("exp-beta")
_TASK_OLD = TaskId("000000000001")
_TASK_NEW = TaskId("000000000002")
_TASK_COMP = TaskId("000000000003")
_RUNTIME = RuntimeId("a" * 64)
_REG_GEN = Incarnation("reg-gen-0001")


def _cli_actor() -> VerifiedActor:
    return VerifiedActor.for_principal(PrincipalKind.CLI, machine_name=_MACHINE)


def _agent_actor() -> VerifiedActor:
    return VerifiedActor(
        principal=PrincipalKind.LIVE_AGENT,
        capabilities=effective_capabilities(PrincipalKind.LIVE_AGENT),
        machine_name=_MACHINE,
        runtime_id=_RUNTIME,
        executor_epoch=Epoch(1),
        registration_generation=_REG_GEN,
    )


def _drain_actor() -> VerifiedActor:
    return VerifiedActor.for_principal(PrincipalKind.CLI_DRAIN, machine_name=_MACHINE)


def _runner_actor() -> VerifiedActor:
    return VerifiedActor.for_principal(PrincipalKind.RUNNER, machine_name=_MACHINE)


class _RecordingSink:
    def __init__(self, locks: ProjectLockManager) -> None:
        self._locks = locks
        self.batches: list[tuple[DomainEvent, ...]] = []

    def on_committed_events(self, events: tuple[DomainEvent, ...]) -> None:
        self._locks.assert_stack_empty()
        self.batches.append(events)

    @property
    def flat(self) -> tuple[DomainEvent, ...]:
        return tuple(ev for batch in self.batches for ev in batch)


class _SpyLockHierarchy(LockHierarchy):
    def __init__(self) -> None:
        super().__init__()
        self.acquisitions: list[tuple[int, LockMode, str, tuple[tuple[int, LockMode], ...]]] = []

    @contextmanager
    def shared(self, key: LockKey, *, blocking: bool = True, create: bool = False):
        held_before = tuple((k.rank, m) for k, m in self.held_locks())
        self.acquisitions.append((key.rank, "shared", key.canonical_path, held_before))
        with super().shared(key, blocking=blocking, create=create) as acq:
            yield acq

    @contextmanager
    def exclusive(self, key: LockKey, *, blocking: bool = True, create: bool = True):
        held_before = tuple((k.rank, m) for k, m in self.held_locks())
        self.acquisitions.append((key.rank, "exclusive", key.canonical_path, held_before))
        with super().exclusive(key, blocking=blocking, create=create) as acq:
            yield acq


class _GatherEnv:
    def __init__(self, shared_root: Path) -> None:
        self.shared_root = shared_root
        self.layout = ProjectLayout(shared_root)
        self.storage = DurableStore()
        initialize_shared_root(shared_root, storage=self.storage, project_id=_PROJECT_ID, created_at=_UTC)
        self.hierarchy = _SpyLockHierarchy()
        self.locks = ProjectLockManager(self.layout, hierarchy=self.hierarchy)
        self.staging = StagingArea(self.layout.tmp_dir, "test", "gather")
        self.scopes = ScopeFenceStore(self.layout, project_id=_PROJECT_ID, storage=self.storage, locks=self.locks)
        self.sink = _RecordingSink(self.locks)
        self.tx = ProjectTx(
            self.layout,
            project_id=_PROJECT_ID,
            storage=self.storage,
            locks=self.locks,
            scope_fences=self.scopes,
            projection_sink=self.sink,
            require_class_a_for_multiwriter=False,
        )
        self.tasks = TaskCellStore(self.layout, storage=self.storage, locks=self.locks, staging=self.staging)
        self.groups = GroupCellStore(self.layout, storage=self.storage, locks=self.locks, staging=self.staging)
        self.regs = RegistrationStore(self.layout, storage=self.storage, locks=self.locks, staging=self.staging)
        self.gathers = GatherStore(
            self.layout,
            project_id=_PROJECT_ID,
            storage=self.storage,
            locks=self.locks,
            task_store=self.tasks,
            group_store=self.groups,
            registration_store=self.regs,
            scope_fences=self.scopes,
            project_tx=self.tx,
            staging=self.staging,
        )

    def register_machine(self, machine: MachineName = _MACHINE, *, gen: Incarnation = _REG_GEN) -> None:
        self.regs.register_machine(
            RegisterMachineRequest(
                machine_name=machine,
                runtime_id=_RUNTIME,
                shared_root=self.shared_root,
                registration_generation=gen,
                now_utc=_UTC,
            ),
            actor=_cli_actor(),
        )

    def create_group(self, group: GroupName, *, machines: Sequence[MachineName] = (_MACHINE,)) -> None:
        workers = {
            m.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=None, state_epoch=1)
            for m in machines
        }
        tx_id = TxId(f"grp-init-{group.value}")
        payload = self.groups.prepare_group_write(
            group_name=group,
            tx_id=tx_id,
            worker_set=workers,
            updated_at=_UTC,
            actor=_cli_actor(),
        )
        res = self.tx.run_cell_tx(
            locks=(LockSpec(self.locks.group_key(group), mode="exclusive"),),
            scope_touches=(),
            cell=self.groups.cell(group),
            expected_rev=ExpectedRevision(self._zero_rev()),
            tx_id=tx_id,
            build_payload=lambda _snap: (payload, ()),
            actor=_cli_actor(),
            updated_at=_UTC,
        )
        assert res.outcome == "won"

    def _zero_rev(self):
        from qqtools.plugins.qexp.kernel import Revision

        return Revision(0)

    def create_task(
        self,
        task_id: TaskId,
        *,
        group_name: GroupName | None,
        requested_gpus: int = 2,
        queue_rank: int = 1,
        placement: TaskPlacement | None = None,
        paused: bool = False,
        cancel_requested: bool = False,
    ) -> TaskAggregate:
        resolved_placement = (
            placement
            if placement is not None
            else (
                TaskPlacement(PlacementMode.GROUP)
                if group_name is not None
                else TaskPlacement(PlacementMode.MACHINES, (_MACHINE,))
            )
        )
        agg = TaskAggregate(
            task_id=task_id,
            name=f"task-{task_id.value}",
            created_at=_UTC_ISO,
            updated_at=_UTC_ISO,
            phase="queued",
            phase_changed_at=_UTC_ISO,
            spec_ref=TaskSpecRef(
                lane=Lane.GPU,
                requested_gpus=requested_gpus,
                requested_cpus=None,
                working_directory="/tmp",
                spec_digest=Digest("b" * 64),
                inline_spec={"command": ["python", "train.py"]},
            ),
            placement=resolved_placement,
            scheduling=TaskSchedulingState(
                queue_rank=queue_rank,
                paused=paused,
                paused_at=_UTC_ISO if paused else None,
            ),
            actor=TaskActor.from_verified(_cli_actor()),
            group_name=group_name,
            group_seq=1 if group_name is not None else None,
            control=TaskControlState(
                cancellation_requested_at=_UTC_ISO if cancel_requested else None,
                cancellation_op_id=OperationId("cancel-1") if cancel_requested else None,
            ),
        )
        res = self.tasks.publish_task_via_tx(
            self.tx,
            task_id,
            expected_rev=ExpectedRevision(self._zero_rev()),
            tx_id=TxId(f"tsk-init-{task_id.value}"),
            build_update=lambda _cur: (agg, lambda: None, ()),
            actor=_cli_actor(),
            updated_at=_UTC,
        )
        assert res.outcome == "won"
        assert res.task is not None
        return res.task

    def mutate_task(self, task_id: TaskId, **updates: Any) -> TaskAggregate:
        tx_id = TxId(f"tsk-mut-{task_id.value}")
        res = self.tasks.publish_task_via_tx(
            self.tx,
            task_id,
            expected_rev=ExpectedRevision(self.tasks.read_task(task_id).rev),  # type: ignore[arg-type, union-attr]
            tx_id=tx_id,
            build_update=lambda cur: (
                replace(cur, updated_at=_UTC_ISO, rev=None, cell_incarnation=None, **updates),
                lambda: None,
                (),
            ),  # type: ignore[arg-type]
            actor=_cli_actor(),
            updated_at=_UTC,
        )
        assert res.outcome == "won"
        assert res.task is not None
        return res.task


def _make_env(tmp_path: Path) -> _GatherEnv:
    env = _GatherEnv(tmp_path / "proj" / ".qexp")
    env.register_machine(_MACHINE)
    env.create_group(_GROUP_A, machines=(_MACHINE,))
    env.create_group(_GROUP_B, machines=(_MACHINE,))
    env.create_task(_TASK_OLD, group_name=_GROUP_A, requested_gpus=2, queue_rank=1)
    env.create_task(_TASK_NEW, group_name=_GROUP_B, requested_gpus=4, queue_rank=2)
    env.sink.batches.clear()
    env.hierarchy.acquisitions.clear()
    return env


def test_lock_rank_and_read_only_uninitialized(tmp_path: Path) -> None:
    assert SharedGatherLockRank.GATHER.value == 60
    assert SHARED_LOCK_RANKS["GATHER"] == SharedGatherLockRank.GATHER.value

    shared_root = tmp_path / "ro" / ".qexp"
    storage = DurableStore()
    initialize_shared_root(shared_root, storage=storage, project_id=_PROJECT_ID, created_at=_UTC)
    store = GatherStore(shared_root, project_id=_PROJECT_ID, storage=storage)
    gather_dir = ProjectLayout(shared_root).gather_dir(_MACHINE)
    assert not gather_dir.exists()

    with read_only_guard():
        snap = store.read_gather_slot(_MACHINE)
    assert snap.phase == "IDLE"
    assert snap.generation == 0
    assert snap.rev is not None and snap.rev.value == 0
    assert not gather_dir.exists()


def test_full_lifecycle_arm_replace_ungather_and_clear_on_claim(tmp_path: Path) -> None:
    env = _make_env(tmp_path)
    actor = _cli_actor()

    # Capability enforcement
    with pytest.raises(CapabilityDeniedError):
        env.gathers.arm_gather(ArmGatherRequest(machine_name=_MACHINE, task_id=_TASK_OLD), actor=_drain_actor())
    with pytest.raises(CapabilityDeniedError):
        env.gathers.ungather(_TASK_OLD, actor=_agent_actor())
    with pytest.raises(CapabilityDeniedError):
        env.gathers.reconcile_gather_slot(_MACHINE, now_utc=_UTC, actor=_runner_actor())

    # Arm IDLE -> ARMING -> ACTIVE (old task)
    out1 = env.gathers.arm_gather(
        ArmGatherRequest(machine_name=_MACHINE, task_id=_TASK_OLD, gather_id=GatherId("gth-1")),
        actor=actor,
        updated_at=_UTC,
    )
    assert out1.status == "armed"
    assert out1.slot is not None and out1.slot.phase == "ACTIVE"
    assert out1.slot.generation == 1
    assert out1.slot.active_target is not None
    assert out1.slot.active_target.task_id == _TASK_OLD
    assert out1.slot.active_target.group_name == _GROUP_A
    assert out1.slot.active_target.owner_scope_key == ScopeKey(f"ready:group.{_GROUP_A.value}")

    old_task = env.tasks.read_task(_TASK_OLD)
    assert old_task is not None and old_task.scheduling.gather is not None
    assert old_task.scheduling.gather.target_machine == _MACHINE
    assert old_task.scheduling.gather.gather_id == GatherId("gth-1")
    assert old_task.scheduling.gather.generation == Generation(1)
    assert any(
        rec.subject_kind is TxSubjectKind.TASK_WORKLOAD_MUTATION and rec.op_kind == "gather_overlay"
        for rec in old_task.tx_decisions.hot.values()
    )

    gather_events = [ev for ev in env.sink.flat if isinstance(ev, GatherSlotUpdatedEvent)]
    assert [ev.phase for ev in gather_events] == ["ARMING", "ACTIVE"]
    assert any(isinstance(ev, TaskUpsertedEvent) and ev.task_id == _TASK_OLD for ev in env.sink.flat)

    # Verify persisted Gather slot cell size <= GATHER_SLOT_MAX_BYTES
    version_files = list(env.layout.gather_dir(_MACHINE).glob("v*.json"))
    assert version_files and all(p.stat().st_size <= GATHER_SLOT_MAX_BYTES for p in version_files)

    # Read persisted ACTIVE slot under read_only_guard()
    with read_only_guard():
        ro_active = env.gathers.read_gather_slot(_MACHINE)
    assert ro_active.phase == "ACTIVE"
    assert ro_active.active_target is not None and ro_active.active_target.task_id == _TASK_OLD

    # Replace ACTIVE(old) -> ARMING(old+new) -> ACTIVE(new)
    env.sink.batches.clear()
    out2 = env.gathers.arm_gather(
        ArmGatherRequest(
            machine_name=_MACHINE,
            task_id=_TASK_NEW,
            gather_id=GatherId("gth-2"),
            replace_existing=True,
        ),
        actor=actor,
        updated_at=_UTC,
    )
    assert out2.status == "armed"
    assert out2.slot is not None and out2.slot.phase == "ACTIVE"
    assert out2.slot.generation == 2
    assert out2.slot.active_target is not None and out2.slot.active_target.task_id == _TASK_NEW
    assert env.tasks.read_task(_TASK_OLD).scheduling.gather is None  # type: ignore[union-attr]
    new_binding = env.tasks.read_task(_TASK_NEW).scheduling.gather  # type: ignore[union-attr]
    assert new_binding is not None
    assert new_binding.gather_id == GatherId("gth-2")
    assert new_binding.generation == Generation(2)
    assert [ev.phase for ev in env.sink.flat if isinstance(ev, GatherSlotUpdatedEvent)] == ["ARMING", "ACTIVE"]

    # Ungather ACTIVE(new) -> IDLE
    env.sink.batches.clear()
    ung = env.gathers.ungather(_TASK_NEW, actor=actor, updated_at=_UTC)
    assert ung.status == "ungathered"
    assert ung.slot is not None and ung.slot.phase == "IDLE"
    assert ung.slot.generation == 2
    assert env.tasks.read_task(_TASK_NEW).scheduling.gather is None  # type: ignore[union-attr]
    assert [ev.phase for ev in env.sink.flat if isinstance(ev, GatherSlotUpdatedEvent)] == ["IDLE"]

    # Re-arm and clear_overlay_on_claim (agent actor holds CLAIM_AND_RENEW)
    out3 = env.gathers.arm_gather(
        ArmGatherRequest(machine_name=_MACHINE, task_id=_TASK_OLD, gather_id=GatherId("gth-3")),
        actor=actor,
        updated_at=_UTC,
    )
    assert out3.status == "armed" and out3.slot is not None and out3.slot.generation == 3
    env.sink.batches.clear()
    cleared = env.gathers.clear_overlay_on_claim(_TASK_OLD, actor=_agent_actor(), updated_at=_UTC)
    assert cleared.status == "cleared"
    assert cleared.slot is not None and cleared.slot.phase == "IDLE"
    assert cleared.slot.generation == 3
    assert env.tasks.read_task(_TASK_OLD).scheduling.gather is None  # type: ignore[union-attr]
    assert [ev.phase for ev in env.sink.flat if isinstance(ev, GatherSlotUpdatedEvent)] == ["IDLE"]


def test_pre_write_scope_fence_dirty_before_mutation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = _make_env(tmp_path)
    actor = _cli_actor()

    env.gathers.arm_gather(
        ArmGatherRequest(machine_name=_MACHINE, task_id=_TASK_OLD, gather_id=GatherId("gth-old")),
        actor=actor,
        updated_at=_UTC,
    )

    gather_scope = ScopeKey(f"ready:gather.{_MACHINE.value}")
    old_owner = ready_owner_scope_key(env.tasks.read_task(_TASK_OLD).placement, group_name=_GROUP_A)  # type: ignore[union-attr]
    new_owner = ready_owner_scope_key(env.tasks.read_task(_TASK_NEW).placement, group_name=_GROUP_B)  # type: ignore[union-attr]
    old_obs = observation_shard_scope_key(_TASK_OLD)
    new_obs = observation_shard_scope_key(_TASK_NEW)
    expected_scopes = (gather_scope, old_owner, new_owner, old_obs, new_obs)

    pre_revs = {
        sk: (0 if (snap := env.scopes.read_scope_fence(sk)) is None else snap.rev.value) for sk in expected_scopes
    }

    slot_observed_before_cas: dict[ScopeKey, bool] = {}
    orig_cas_slot = env.gathers._cas_slot

    def _spy_cas_slot(current: GatherSlotSnapshot, next_slot: GatherSlotSnapshot, *, tx_id: TxId) -> GatherSlotSnapshot:
        if next_slot.phase == "ARMING" and not slot_observed_before_cas:
            snap = env.scopes._load_for_write(gather_scope)
            assert snap is not None
            slot_observed_before_cas[gather_scope] = snap.rev.value > pre_revs[gather_scope] and not snap.pending_empty
            for sk in (old_owner, new_owner, old_obs, new_obs):
                task_snap = env.scopes._load_for_write(sk)
                slot_observed_before_cas[sk] = task_snap is not None and task_snap.rev.value > pre_revs[sk]
        return orig_cas_slot(current, next_slot, tx_id=tx_id)

    task_observed_before_cas: dict[ScopeKey, bool] = {}
    orig_cas_overlay = env.gathers._cas_task_gather_overlay

    def _spy_cas_overlay(
        current_task: TaskAggregate,
        binding: Any,
        **kwargs: Any,
    ) -> TaskAggregate:
        owner_sk = ready_owner_scope_key(current_task.placement, group_name=current_task.group_name)
        obs_sk = observation_shard_scope_key(current_task.task_id)
        for sk in (owner_sk, obs_sk):
            snap = env.scopes._load_for_write(sk)
            assert snap is not None
            task_observed_before_cas[sk] = snap.rev.value > pre_revs[sk] and not snap.pending_empty
        return orig_cas_overlay(current_task, binding, **kwargs)

    monkeypatch.setattr(env.gathers, "_cas_slot", _spy_cas_slot)
    monkeypatch.setattr(env.gathers, "_cas_task_gather_overlay", _spy_cas_overlay)

    with pytest.raises(RuntimeError, match="crash-3a"):
        env.gathers.arm_gather(
            ArmGatherRequest(
                machine_name=_MACHINE,
                task_id=_TASK_NEW,
                gather_id=GatherId("gth-new"),
                replace_existing=True,
            ),
            actor=actor,
            updated_at=_UTC,
            failpoint=lambda point: (
                (_ for _ in ()).throw(RuntimeError("crash-3a")) if point == "after_arming" else None
            ),
        )

    assert slot_observed_before_cas[gather_scope] is True
    assert not any(slot_observed_before_cas[sk] for sk in (old_owner, new_owner, old_obs, new_obs))
    gather_fence = env.scopes.read_scope_fence(gather_scope)
    assert gather_fence is not None and gather_fence.domain_meta.get("gather_rev", 0) >= 2

    # Continue replacement through phase 2a/2b to confirm task overlay CAS marks ready:group.* / obs:* first.
    env.gathers.reconcile_gather_slot(_MACHINE, now_utc=_UTC, actor=actor)
    env.gathers.arm_gather(
        ArmGatherRequest(
            machine_name=_MACHINE,
            task_id=_TASK_NEW,
            gather_id=GatherId("gth-new-2"),
            replace_existing=True,
        ),
        actor=actor,
        updated_at=_UTC,
    )
    assert task_observed_before_cas.get(new_owner) is True
    assert task_observed_before_cas.get(new_obs) is True


@pytest.mark.parametrize("crash_point", ["after_arming", "after_clear_old", "after_set_new"])
def test_arming_crash_points_recover_cleanly(tmp_path: Path, crash_point: str) -> None:
    env = _make_env(tmp_path)
    actor = _cli_actor()

    out1 = env.gathers.arm_gather(
        ArmGatherRequest(machine_name=_MACHINE, task_id=_TASK_OLD, gather_id=GatherId("gth-old")),
        actor=actor,
        updated_at=_UTC,
    )
    assert out1.status == "armed"

    def _fail(point: str) -> None:
        if point == crash_point:
            raise RuntimeError(f"boom-{point}")

    with pytest.raises(RuntimeError, match=f"boom-{crash_point}"):
        env.gathers.arm_gather(
            ArmGatherRequest(
                machine_name=_MACHINE,
                task_id=_TASK_NEW,
                gather_id=GatherId("gth-new"),
                replace_existing=True,
            ),
            actor=actor,
            updated_at=_UTC,
            failpoint=_fail,
        )

    crashed_slot = env.gathers.read_gather_slot(_MACHINE)
    assert crashed_slot.phase == "ARMING"
    assert crashed_slot.generation == 2
    assert crashed_slot.arming_old_target is not None and crashed_slot.arming_old_target.task_id == _TASK_OLD
    assert crashed_slot.arming_old_target.group_name == _GROUP_A
    assert crashed_slot.arming_old_target.generation == Generation(1)
    assert crashed_slot.arming_new_target is not None and crashed_slot.arming_new_target.task_id == _TASK_NEW
    assert crashed_slot.arming_new_target.group_name == _GROUP_B
    assert crashed_slot.arming_new_target.generation == Generation(2)

    rec = env.gathers.reconcile_gather_slot(
        _MACHINE,
        now_utc=_UTC,
        expected_gather_generation=Generation(2),
        actor=_agent_actor(),
    )
    if crash_point in {"after_arming", "after_clear_old"}:
        assert rec.action == "rolled_back_to_idle"
        assert rec.slot.phase == "IDLE"
        assert rec.slot.generation == 2
        if crash_point == "after_arming":
            assert rec.cleared_task_ids == (_TASK_OLD,)
        else:
            assert rec.cleared_task_ids == ()
        assert env.tasks.read_task(_TASK_OLD).scheduling.gather is None  # type: ignore[union-attr]
        assert env.tasks.read_task(_TASK_NEW).scheduling.gather is None  # type: ignore[union-attr]
    else:
        assert rec.action == "completed_to_active"
        assert rec.slot.phase == "ACTIVE"
        assert rec.slot.generation == 2
        assert rec.slot.active_target is not None and rec.slot.active_target.task_id == _TASK_NEW
        assert env.tasks.read_task(_TASK_OLD).scheduling.gather is None  # type: ignore[union-attr]
        assert env.tasks.read_task(_TASK_NEW).scheduling.gather is not None  # type: ignore[union-attr]


def test_arming_crash_3c_cancelled_task_and_retired_machine_roll_back(tmp_path: Path) -> None:
    # Subcase A: new task cancelled before reconcile at crash 3C -> IDLE
    env_a = _make_env(tmp_path / "cancel")
    env_a.gathers.arm_gather(
        ArmGatherRequest(machine_name=_MACHINE, task_id=_TASK_OLD, gather_id=GatherId("gth-old")),
        actor=_cli_actor(),
        updated_at=_UTC,
    )
    with pytest.raises(RuntimeError, match="boom-3c"):
        env_a.gathers.arm_gather(
            ArmGatherRequest(
                machine_name=_MACHINE, task_id=_TASK_NEW, gather_id=GatherId("gth-new"), replace_existing=True
            ),
            actor=_cli_actor(),
            updated_at=_UTC,
            failpoint=lambda pt: (_ for _ in ()).throw(RuntimeError("boom-3c")) if pt == "after_set_new" else None,
        )
    env_a.mutate_task(
        _TASK_NEW,
        control=TaskControlState(
            cancellation_requested_at=_UTC_ISO,
            cancellation_op_id=OperationId("cancel-new"),
        ),
    )
    rec_a = env_a.gathers.reconcile_gather_slot(
        _MACHINE, now_utc=_UTC, expected_gather_generation=Generation(2), actor=_agent_actor()
    )
    assert rec_a.action == "rolled_back_to_idle"
    assert rec_a.cleared_task_ids == (_TASK_NEW,)
    assert rec_a.slot.phase == "IDLE"
    assert env_a.tasks.read_task(_TASK_NEW).scheduling.gather is None  # type: ignore[union-attr]

    # Subcase B: machine retired while ACTIVE -> released_to_idle
    env_b = _make_env(tmp_path / "retire")
    env_b.gathers.arm_gather(
        ArmGatherRequest(machine_name=_MACHINE, task_id=_TASK_OLD, gather_id=GatherId("gth-ret")),
        actor=_cli_actor(),
        updated_at=_UTC,
    )
    from qqtools.plugins.qexp.kernel import BootId, ClockObservation, ClockProviderKind
    from qqtools.plugins.qexp.project.registration import RegistrationRenewRequest

    env_b.regs.validate_and_renew_registration(
        RegistrationRenewRequest(
            machine_name=_MACHINE,
            runtime_id=_RUNTIME,
            registration_generation=_REG_GEN,
            lease_ttl_seconds=10.0,
            now_utc=_UTC,
        ),
        actor=_cli_actor(),
    )
    clock = ClockObservation(
        observation_id="clk-1",
        provider=ClockProviderKind.CHRONY,
        observed_at=_UTC,
        monotonic_observed_at=100.0,
        boot_id=BootId("12345678-1234-4234-8234-123456789abc"),
        lower_error_seconds=-0.001,
        upper_error_seconds=0.001,
        max_drift_rate=0.0001,
        provider_margin_seconds=0.001,
    )
    env_b.regs.retire_machine(
        RetireMachineRequest(
            machine_name=_MACHINE,
            expected_generation=_REG_GEN,
            reason="maintenance",
            now_utc=_UTC + timedelta(days=1),
            now_monotonic=clock.monotonic_observed_at,
        ),
        reclaimer_clock=clock,
        actor=_cli_actor(),
    )
    rec_b = env_b.gathers.reconcile_gather_slot(_MACHINE, now_utc=_UTC, actor=_agent_actor())
    assert rec_b.action == "released_to_idle"
    assert rec_b.cleared_task_ids == (_TASK_OLD,)
    assert rec_b.slot.phase == "IDLE"
    assert env_b.tasks.read_task(_TASK_OLD).scheduling.gather is None  # type: ignore[union-attr]

    # Subcase C: machine retired while ARMING at crash 3C -> clears new overlay and rolls back to IDLE
    env_c = _make_env(tmp_path / "retire-3c")
    with pytest.raises(RuntimeError, match="boom-3c"):
        env_c.gathers.arm_gather(
            ArmGatherRequest(machine_name=_MACHINE, task_id=_TASK_NEW, gather_id=GatherId("gth-r3c")),
            actor=_cli_actor(),
            updated_at=_UTC,
            failpoint=lambda pt: (_ for _ in ()).throw(RuntimeError("boom-3c")) if pt == "after_set_new" else None,
        )
    env_c.regs.validate_and_renew_registration(
        RegistrationRenewRequest(
            machine_name=_MACHINE,
            runtime_id=_RUNTIME,
            registration_generation=_REG_GEN,
            lease_ttl_seconds=10.0,
            now_utc=_UTC,
        ),
        actor=_cli_actor(),
    )
    env_c.regs.retire_machine(
        RetireMachineRequest(
            machine_name=_MACHINE,
            expected_generation=_REG_GEN,
            reason="drain",
            now_utc=_UTC + timedelta(days=1),
            now_monotonic=clock.monotonic_observed_at,
        ),
        reclaimer_clock=clock,
        actor=_cli_actor(),
    )
    rec_c = env_c.gathers.reconcile_gather_slot(
        _MACHINE, now_utc=_UTC, expected_gather_generation=Generation(1), actor=_agent_actor()
    )
    assert rec_c.action == "rolled_back_to_idle"
    assert rec_c.cleared_task_ids == (_TASK_NEW,)
    assert rec_c.slot.phase == "IDLE"
    assert env_c.tasks.read_task(_TASK_NEW).scheduling.gather is None  # type: ignore[union-attr]


def test_expected_gather_generation_ab01_guard(tmp_path: Path) -> None:
    env = _make_env(tmp_path)

    # Uninitialized synthetic IDLE (gen=0) vs expected_gather_generation=1
    rec0 = env.gathers.reconcile_gather_slot(
        _MACHINE, now_utc=_UTC, expected_gather_generation=Generation(1), actor=_agent_actor()
    )
    assert rec0.action == "noop_generation_mismatch"
    assert rec0.slot.phase == "IDLE"
    assert rec0.slot.generation == 0
    assert not env.layout.gather_dir(_MACHINE).exists()

    with pytest.raises(RuntimeError, match="boom-3a"):
        env.gathers.arm_gather(
            ArmGatherRequest(machine_name=_MACHINE, task_id=_TASK_OLD, gather_id=GatherId("gth-1")),
            actor=_cli_actor(),
            updated_at=_UTC,
            failpoint=lambda pt: (_ for _ in ()).throw(RuntimeError("boom-3a")) if pt == "after_arming" else None,
        )

    before_slot = env.gathers.read_gather_slot(_MACHINE)
    env.sink.batches.clear()
    rec_stale = env.gathers.reconcile_gather_slot(
        _MACHINE, now_utc=_UTC, expected_gather_generation=Generation(99), actor=_agent_actor()
    )
    assert rec_stale.action == "noop_generation_mismatch"
    assert rec_stale.slot == before_slot
    assert env.sink.batches == []
    assert env.gathers.read_gather_slot(_MACHINE) == before_slot


def test_competitor_blocking_delegates_to_kernel_policy(tmp_path: Path) -> None:
    env = _make_env(tmp_path)
    view_accum = MachineView(
        machine_name=_MACHINE,
        visible_gpus=(0, 1, 2, 3),
        unreserved_gpu_capacity=2,
        unreserved_cpu_capacity=8,
    )

    # While ARMING: GPU competitor blocked (UNRESOLVED), CPU competitor exempt (G-09).
    with pytest.raises(RuntimeError, match="boom-3a"):
        env.gathers.arm_gather(
            ArmGatherRequest(machine_name=_MACHINE, task_id=_TASK_NEW, gather_id=GatherId("gth-arm")),
            actor=_cli_actor(),
            updated_at=_UTC,
            failpoint=lambda pt: (_ for _ in ()).throw(RuntimeError("boom-3a")) if pt == "after_arming" else None,
        )
    slot_arm, dec_arm, comp_gpu = env.gathers.evaluate_competitor_admission(
        _MACHINE,
        machine_view=view_accum,
        competitor_gpus=1,
        same_group=False,
        competitor_task_id=_TASK_COMP,
    )
    assert slot_arm.phase == "ARMING"
    assert dec_arm is not None and dec_arm.state is GatherPolicyState.UNRESOLVED
    assert comp_gpu.allowed is False

    _, _, comp_cpu = env.gathers.evaluate_competitor_admission(
        _MACHINE,
        machine_view=view_accum,
        competitor_gpus=0,
        same_group=True,
        competitor_task_id=_TASK_COMP,
    )
    assert comp_cpu.allowed is True

    # Recover to IDLE, then arm ACTIVE for 4-GPU task.
    env.gathers.reconcile_gather_slot(_MACHINE, now_utc=_UTC, actor=_agent_actor())

    # Reject PERMANENTLY_INFEASIBLE via kernel.evaluate_gather_policy
    view_tiny = MachineView(
        machine_name=_MACHINE,
        visible_gpus=(0, 1),
        unreserved_gpu_capacity=2,
        unreserved_cpu_capacity=8,
    )
    rej = env.gathers.arm_gather(
        ArmGatherRequest(machine_name=_MACHINE, task_id=_TASK_NEW, machine_view=view_tiny),
        actor=_cli_actor(),
        updated_at=_UTC,
    )
    assert rej.status == "rejected"
    assert rej.policy_decision is not None
    assert rej.policy_decision.state is GatherPolicyState.PERMANENTLY_INFEASIBLE

    armed = env.gathers.arm_gather(
        ArmGatherRequest(
            machine_name=_MACHINE,
            task_id=_TASK_NEW,
            gather_id=GatherId("gth-4gpu"),
            machine_view=view_accum,
        ),
        actor=_cli_actor(),
        updated_at=_UTC,
    )
    assert armed.status == "armed"

    # ACCUMULATING (2 free < 4 requested): GPU competitor blocked.
    _, dec_act, comp_blocked = env.gathers.evaluate_competitor_admission(
        _MACHINE,
        machine_view=view_accum,
        competitor_gpus=1,
        same_group=False,
        competitor_task_id=_TASK_COMP,
    )
    assert dec_act is not None and dec_act.state is GatherPolicyState.ACCUMULATING
    assert comp_blocked.allowed is False

    # RUNNABLE with surplus (6 free, 4 requested, 1 competitor -> 5 remaining >= 4): allowed.
    view_surplus = MachineView(
        machine_name=_MACHINE,
        visible_gpus=(0, 1, 2, 3, 4, 5),
        unreserved_gpu_capacity=6,
        unreserved_cpu_capacity=8,
    )
    _, dec_run, comp_allowed = env.gathers.evaluate_competitor_admission(
        _MACHINE,
        machine_view=view_surplus,
        competitor_gpus=1,
        same_group=False,
        competitor_task_id=_TASK_COMP,
    )
    assert dec_run is not None and dec_run.state is GatherPolicyState.RUNNABLE
    assert comp_allowed.allowed is True


def test_strict_lock_order_no_rank_inversions(tmp_path: Path) -> None:
    env = _make_env(tmp_path)
    actor = _cli_actor()

    env.gathers.arm_gather(
        ArmGatherRequest(machine_name=_MACHINE, task_id=_TASK_OLD, gather_id=GatherId("gth-1")),
        actor=actor,
        updated_at=_UTC,
    )
    env.hierarchy.acquisitions.clear()

    env.gathers.arm_gather(
        ArmGatherRequest(
            machine_name=_MACHINE,
            task_id=_TASK_NEW,
            gather_id=GatherId("gth-2"),
            replace_existing=True,
        ),
        actor=actor,
        updated_at=_UTC,
    )
    assert env.hierarchy.acquisitions

    for rank, _mode, path, held_before in env.hierarchy.acquisitions:
        # Never acquire GROUP(40) or TASK(50) while holding GATHER(60).
        if rank in (40, 50):
            assert all(held_rank != 60 for held_rank, _ in held_before), (
                f"Rank {rank} ({path}) acquired while holding GATHER(60): {held_before}"
            )
        if held_before:
            max_held_rank = max(held_rank for held_rank, _ in held_before)
            assert rank >= max_held_rank, f"Lock inversion: acquiring rank {rank} ({path}) while holding {held_before}"

    # Confirm the full ordering chain was actually exercised in a single write tx.
    write_ranks_with_gather = [
        (tuple(r for r, _ in held), rank)
        for rank, _mode, _path, held in env.hierarchy.acquisitions
        if rank == 81 and any(r == 60 for r, _ in held)
    ]
    assert any(
        10 in held and 40 in held and 50 in held and 60 in held and 67 in held for held, _ in write_ranks_with_gather
    )
    env.locks.assert_stack_empty()


def test_reconcile_ab01_race_after_plan_zero_scope_fence_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _make_env(tmp_path)
    actor = _cli_actor()

    env.gathers.arm_gather(
        ArmGatherRequest(machine_name=_MACHINE, task_id=_TASK_OLD, gather_id=GatherId("gth-old")),
        actor=actor,
        updated_at=_UTC,
    )
    with pytest.raises(RuntimeError, match="boom-3a"):
        env.gathers.arm_gather(
            ArmGatherRequest(
                machine_name=_MACHINE,
                task_id=_TASK_NEW,
                gather_id=GatherId("gth-new"),
                replace_existing=True,
            ),
            actor=actor,
            updated_at=_UTC,
            failpoint=lambda pt: (_ for _ in ()).throw(RuntimeError("boom-3a")) if pt == "after_arming" else None,
        )

    other_gathers = GatherStore(
        env.layout,
        project_id=_PROJECT_ID,
        storage=env.storage,
        locks=ProjectLockManager(env.layout, hierarchy=LockHierarchy()),
        project_tx=ProjectTx(
            env.layout,
            project_id=_PROJECT_ID,
            storage=env.storage,
            locks=ProjectLockManager(env.layout, hierarchy=LockHierarchy()),
            require_class_a_for_multiwriter=False,
        ),
    )

    watched_scopes = (
        ScopeKey(f"ready:gather.{_MACHINE.value}"),
        ScopeKey(f"ready:group.{_GROUP_A.value}"),
        ScopeKey(f"ready:group.{_GROUP_B.value}"),
        observation_shard_scope_key(_TASK_OLD),
        observation_shard_scope_key(_TASK_NEW),
    )
    orig_acquire_specs = env.locks.acquire_specs
    race_state: dict[str, Any] = {"fired": False}

    @contextmanager
    def _racing_acquire_specs(specs: Sequence[LockSpec]):
        if not race_state["fired"]:
            race_state["fired"] = True
            # Advance generation cleanly after optimistic planning, before reconcile takes business locks.
            rec_adv = other_gathers.reconcile_gather_slot(
                _MACHINE,
                now_utc=_UTC,
                expected_gather_generation=Generation(2),
                actor=_agent_actor(),
            )
            assert rec_adv.action == "rolled_back_to_idle"
            rearmed = other_gathers.arm_gather(
                ArmGatherRequest(machine_name=_MACHINE, task_id=_TASK_NEW, gather_id=GatherId("gth-gen3")),
                actor=actor,
                updated_at=_UTC,
            )
            assert rearmed.status == "armed" and rearmed.slot is not None and rearmed.slot.generation == 3
            race_state["gather_slot"] = other_gathers.read_gather_slot(_MACHINE)
            race_state["scope_revs"] = {
                sk: (0 if (snap := env.scopes.read_scope_fence(sk)) is None else snap.rev.value)
                for sk in watched_scopes
            }
            race_state["task_revs"] = {
                tid: env.tasks.read_task(tid).rev.value  # type: ignore[union-attr]
                for tid in (_TASK_OLD, _TASK_NEW)
            }
            env.sink.batches.clear()
            env.hierarchy.acquisitions.clear()
        with orig_acquire_specs(specs) as acqs:
            yield acqs

    monkeypatch.setattr(env.locks, "acquire_specs", _racing_acquire_specs)

    stale = env.gathers.reconcile_gather_slot(
        _MACHINE,
        now_utc=_UTC,
        expected_gather_generation=Generation(2),
        actor=_agent_actor(),
    )
    reconcile_acquisitions = list(env.hierarchy.acquisitions)
    assert race_state["fired"] is True
    assert stale.action == "noop_generation_mismatch"
    assert stale.slot == race_state["gather_slot"]
    assert all(rank != 81 for rank, _mode, _path, _held in reconcile_acquisitions)
    assert env.gathers.read_gather_slot(_MACHINE) == race_state["gather_slot"]
    assert {
        sk: (0 if (snap := env.scopes.read_scope_fence(sk)) is None else snap.rev.value) for sk in watched_scopes
    } == race_state["scope_revs"]
    assert {
        tid: env.tasks.read_task(tid).rev.value  # type: ignore[union-attr]
        for tid in (_TASK_OLD, _TASK_NEW)
    } == race_state["task_revs"]
    assert env.sink.batches == []
    env.locks.assert_stack_empty()


def test_clear_overlay_on_claim_at_crash_3a_clears_old_and_new_targets(tmp_path: Path) -> None:
    env = _make_env(tmp_path)
    actor = _cli_actor()

    env.gathers.arm_gather(
        ArmGatherRequest(machine_name=_MACHINE, task_id=_TASK_OLD, gather_id=GatherId("gth-old")),
        actor=actor,
        updated_at=_UTC,
    )
    with pytest.raises(RuntimeError, match="boom-3a"):
        env.gathers.arm_gather(
            ArmGatherRequest(
                machine_name=_MACHINE,
                task_id=_TASK_NEW,
                gather_id=GatherId("gth-new"),
                replace_existing=True,
            ),
            actor=actor,
            updated_at=_UTC,
            failpoint=lambda pt: (_ for _ in ()).throw(RuntimeError("boom-3a")) if pt == "after_arming" else None,
        )

    assert env.gathers.read_gather_slot(_MACHINE).phase == "ARMING"
    assert env.tasks.read_task(_TASK_OLD).scheduling.gather is not None  # type: ignore[union-attr]
    assert env.tasks.read_task(_TASK_NEW).scheduling.gather is None  # type: ignore[union-attr]

    outcome = env.gathers.clear_overlay_on_claim(
        _TASK_NEW,
        machine_name=_MACHINE,
        expected_gather_id=GatherId("gth-new"),
        expected_gather_generation=Generation(2),
        actor=_agent_actor(),
        updated_at=_UTC,
    )
    assert outcome.status == "cleared"
    assert outcome.slot is not None and outcome.slot.phase == "IDLE"
    assert outcome.slot.generation == 2
    assert env.tasks.read_task(_TASK_OLD).scheduling.gather is None  # type: ignore[union-attr]
    assert env.tasks.read_task(_TASK_NEW).scheduling.gather is None  # type: ignore[union-attr]
    assert env.gathers.read_gather_slot(_MACHINE).phase == "IDLE"


def test_target_structurally_infeasible_honored_without_machine_view(tmp_path: Path) -> None:
    # Arm rejected when machine_view=None and target_structurally_infeasible=True.
    env_arm = _make_env(tmp_path / "arm")
    rej = env_arm.gathers.arm_gather(
        ArmGatherRequest(
            machine_name=_MACHINE,
            task_id=_TASK_NEW,
            machine_view=None,
            target_structurally_infeasible=True,
        ),
        actor=_cli_actor(),
        updated_at=_UTC,
    )
    assert rej.status == "rejected"
    assert rej.policy_decision is not None
    assert rej.policy_decision.state is GatherPolicyState.PERMANENTLY_INFEASIBLE

    # Crash 3C recovery with machine_view=None and target_structurally_infeasible=True -> IDLE + overlay cleared.
    env_3c = _make_env(tmp_path / "crash3c")
    env_3c.gathers.arm_gather(
        ArmGatherRequest(machine_name=_MACHINE, task_id=_TASK_OLD, gather_id=GatherId("gth-old")),
        actor=_cli_actor(),
        updated_at=_UTC,
    )
    with pytest.raises(RuntimeError, match="boom-3c"):
        env_3c.gathers.arm_gather(
            ArmGatherRequest(
                machine_name=_MACHINE,
                task_id=_TASK_NEW,
                gather_id=GatherId("gth-new"),
                replace_existing=True,
            ),
            actor=_cli_actor(),
            updated_at=_UTC,
            failpoint=lambda pt: (_ for _ in ()).throw(RuntimeError("boom-3c")) if pt == "after_set_new" else None,
        )
    rec_3c = env_3c.gathers.reconcile_gather_slot(
        _MACHINE,
        now_utc=_UTC,
        expected_gather_generation=Generation(2),
        actor=_agent_actor(),
        machine_view=None,
        target_structurally_infeasible=True,
    )
    assert rec_3c.action == "rolled_back_to_idle"
    assert rec_3c.cleared_task_ids == (_TASK_NEW,)
    assert rec_3c.slot.phase == "IDLE"
    assert rec_3c.policy_decision is not None
    assert rec_3c.policy_decision.state is GatherPolicyState.PERMANENTLY_INFEASIBLE
    assert env_3c.tasks.read_task(_TASK_NEW).scheduling.gather is None  # type: ignore[union-attr]

    # ACTIVE slot recovery with machine_view=None and target_structurally_infeasible=True -> IDLE + overlay cleared.
    env_act = _make_env(tmp_path / "active")
    env_act.gathers.arm_gather(
        ArmGatherRequest(machine_name=_MACHINE, task_id=_TASK_OLD, gather_id=GatherId("gth-act")),
        actor=_cli_actor(),
        updated_at=_UTC,
    )
    rec_act = env_act.gathers.reconcile_gather_slot(
        _MACHINE,
        now_utc=_UTC,
        expected_gather_generation=Generation(1),
        actor=_agent_actor(),
        machine_view=None,
        target_structurally_infeasible=True,
    )
    assert rec_act.action == "released_to_idle"
    assert rec_act.cleared_task_ids == (_TASK_OLD,)
    assert rec_act.slot.phase == "IDLE"
    assert rec_act.policy_decision is not None
    assert rec_act.policy_decision.state is GatherPolicyState.PERMANENTLY_INFEASIBLE
    assert env_act.tasks.read_task(_TASK_OLD).scheduling.gather is None  # type: ignore[union-attr]


def test_target_structurally_infeasible_with_unknown_authority_preserves_barrier(tmp_path: Path) -> None:
    # ARMING 3C with machine_view=None, target_structurally_infeasible=True, authority_known=False -> UNRESOLVED, barrier kept.
    env_3c = _make_env(tmp_path / "crash3c-unknown")
    env_3c.gathers.arm_gather(
        ArmGatherRequest(machine_name=_MACHINE, task_id=_TASK_OLD, gather_id=GatherId("gth-old")),
        actor=_cli_actor(),
        updated_at=_UTC,
    )
    with pytest.raises(RuntimeError, match="boom-3c"):
        env_3c.gathers.arm_gather(
            ArmGatherRequest(
                machine_name=_MACHINE,
                task_id=_TASK_NEW,
                gather_id=GatherId("gth-new"),
                replace_existing=True,
            ),
            actor=_cli_actor(),
            updated_at=_UTC,
            failpoint=lambda pt: (_ for _ in ()).throw(RuntimeError("boom-3c")) if pt == "after_set_new" else None,
        )
    rec_3c = env_3c.gathers.reconcile_gather_slot(
        _MACHINE,
        now_utc=_UTC,
        expected_gather_generation=Generation(2),
        actor=_agent_actor(),
        machine_view=None,
        target_structurally_infeasible=True,
        authority_known=False,
    )
    assert rec_3c.action == "completed_to_active"
    assert rec_3c.cleared_task_ids == ()
    assert rec_3c.slot.phase == "ACTIVE"
    assert rec_3c.policy_decision is not None
    assert rec_3c.policy_decision.state is GatherPolicyState.UNRESOLVED
    assert rec_3c.policy_decision.barrier_active is True
    assert env_3c.tasks.read_task(_TASK_NEW).scheduling.gather is not None  # type: ignore[union-attr]

    # ACTIVE with machine_view=None, target_structurally_infeasible=True, authority_known=False -> UNRESOLVED, barrier kept.
    env_act = _make_env(tmp_path / "active-unknown")
    env_act.gathers.arm_gather(
        ArmGatherRequest(machine_name=_MACHINE, task_id=_TASK_OLD, gather_id=GatherId("gth-act")),
        actor=_cli_actor(),
        updated_at=_UTC,
    )
    rec_act = env_act.gathers.reconcile_gather_slot(
        _MACHINE,
        now_utc=_UTC,
        expected_gather_generation=Generation(1),
        actor=_agent_actor(),
        machine_view=None,
        target_structurally_infeasible=True,
        authority_known=False,
    )
    assert rec_act.action == "noop_still_active"
    assert rec_act.cleared_task_ids == ()
    assert rec_act.slot.phase == "ACTIVE"
    assert rec_act.policy_decision is not None
    assert rec_act.policy_decision.state is GatherPolicyState.UNRESOLVED
    assert rec_act.policy_decision.barrier_active is True
    assert env_act.tasks.read_task(_TASK_OLD).scheduling.gather is not None  # type: ignore[union-attr]
