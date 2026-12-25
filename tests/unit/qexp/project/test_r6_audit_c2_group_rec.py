"""Round-6 Track-1 audit regression tests (c2: group_cancel, recovery, registry, idle_guardian)."""

from __future__ import annotations

import json
import os
import secrets
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from qqtools.plugins.qexp.execution import idle_guardian
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AttemptId,
    AuthorityMode,
    BootId,
    Digest,
    ExpectedRevision,
    FencingToken,
    GroupName,
    HostId,
    Incarnation,
    Lane,
    LaunchClaimant,
    LaunchId,
    MachineName,
    Nonce,
    OperationId,
    PrincipalKind,
    ProjectId,
    RuntimeId,
    TaskId,
    TxId,
    VerifiedActor,
    WaitScope,
    WorkBudget,
    WorkBudgetPolicy,
)
from qqtools.plugins.qexp.machine import MachineIdentity
from qqtools.plugins.qexp.machine.capacity import CapacityLedger
from qqtools.plugins.qexp.machine.paths import MachinePaths
from qqtools.plugins.qexp.machine.recovery import RecoveryStore, SharedPrecheckOutcome, SharedRetirementEvidence
from qqtools.plugins.qexp.machine.registry import ProjectBinding, ProjectRegistry, RegistrySnapshot
from qqtools.plugins.qexp.project.blobs import ProjectBlobStore
from qqtools.plugins.qexp.project.dependency_graph import DependencyGraphStore
from qqtools.plugins.qexp.project.execution_lifecycle import ExecutionLifecycleService
from qqtools.plugins.qexp.project.format import initialize_shared_root
from qqtools.plugins.qexp.project.group_cell import GroupCellStore
from qqtools.plugins.qexp.project.group_control import GroupCancelStepRequest, GroupControlService
from qqtools.plugins.qexp.project.layout import ProjectLayout
from qqtools.plugins.qexp.project.locks import LockSpec, ProjectLockManager
from qqtools.plugins.qexp.project.obligations import CommitObligationStepRequest, ObligationStore
from qqtools.plugins.qexp.project.rank_authority import RankAuthorityStore
from qqtools.plugins.qexp.project.scope_fence import ScopeFenceStore
from qqtools.plugins.qexp.project.submission import SubmissionItemInput, SubmissionRequest, SubmissionService
from qqtools.plugins.qexp.project.submission_pages import SubmissionPagesStore
from qqtools.plugins.qexp.project.task_cell import TaskActiveClaim, TaskCellStore, TaskCurrentAttempt
from qqtools.plugins.qexp.project.tx import ProjectTx
from qqtools.plugins.qexp.storage import DurableStore

_T0 = datetime(2026, 12, 24, 12, 0, 0, tzinfo=timezone.utc)
_T0_STR = "2026-12-24T12:00:00Z"
_GROUP = GroupName("exp-r6-c2")
_MACHINE = MachineName("gpu-01")
_RUNTIME = RuntimeId("a" * 64)
_INC = Incarnation("c" * 32)
_PROJECT_ID = ProjectId("proj-r6-c2")
_CLI_ACTOR = VerifiedActor.for_principal(PrincipalKind.CLI, machine_name=_MACHINE)
_RUNNER_ACTOR = VerifiedActor.for_principal(PrincipalKind.RUNNER, machine_name=_MACHINE)
_UTC_RETIRED = "2026-12-24T09:00:00Z"
_UTC_CHECKED = "2026-12-24T09:01:00Z"
_DIGEST_PROOF = Digest("1" * 64)
_DIGEST_PRECHECK = Digest("2" * 64)


def _budget(items_limit: int = 64, operations_limit: int = 256) -> WorkBudget:
    ticks = [0]

    def _clock_ns() -> int:
        ticks[0] += 1_000
        return ticks[0]

    return WorkBudget(
        WorkBudgetPolicy(
            items_limit=items_limit,
            operations_limit=operations_limit,
            soft_deadline_ms=60_000,
            initial_batch_size=min(4, items_limit),
        ),
        clock_ns=_clock_ns,
    )


def _make_project_env(tmp_path: Path) -> dict[str, Any]:
    storage = DurableStore()
    root = tmp_path / "shared" / ".qexp"
    initialize_shared_root(root, storage=storage, project_id=_PROJECT_ID, created_at=_T0)
    layout = ProjectLayout(root)
    locks = ProjectLockManager(layout)
    scopes = ScopeFenceStore(layout, project_id=_PROJECT_ID, storage=storage, locks=locks)
    blobs = ProjectBlobStore(layout, storage=storage, locks=locks)
    ranks = RankAuthorityStore(layout, storage=storage, locks=locks)
    tasks = TaskCellStore(layout, storage=storage, locks=locks, blob_store=blobs)
    groups = GroupCellStore(layout, storage=storage, locks=locks)
    obligations = ObligationStore(layout, storage=storage, locks=locks)
    pages = SubmissionPagesStore(layout, storage=storage, locks=locks, blob_store=blobs)
    tx = ProjectTx(
        layout,
        project_id=_PROJECT_ID,
        storage=storage,
        locks=locks,
        scope_fences=scopes,
        require_class_a_for_multiwriter=False,
    )
    dep_graph = DependencyGraphStore(
        layout,
        project_id=_PROJECT_ID,
        storage_store=storage,
        locks=locks,
        task_store=tasks,
        project_tx=tx,
    )
    submission = SubmissionService(
        layout,
        project_id=_PROJECT_ID,
        storage=storage,
        locks=locks,
        scope_fences=scopes,
        blob_store=blobs,
        rank_authority=ranks,
        task_store=tasks,
        group_store=groups,
        obligation_store=obligations,
        pages_store=pages,
        dependency_graph=dep_graph,
        project_tx=tx,
    )
    lifecycle = ExecutionLifecycleService(
        layout,
        project_id=_PROJECT_ID,
        storage=storage,
        locks=locks,
        task_store=tasks,
        project_tx=tx,
    )
    ctrl = GroupControlService(
        layout,
        project_id=_PROJECT_ID,
        storage=storage,
        locks=locks,
        scope_fences=scopes,
        group_store=groups,
        task_store=tasks,
        obligation_store=obligations,
        pages_store=pages,
        submission_service=submission,
        lifecycle_service=lifecycle,
        project_tx=tx,
    )
    return {
        "locks": locks,
        "tasks": tasks,
        "groups": groups,
        "obligations": obligations,
        "tx": tx,
        "submission": submission,
        "ctrl": ctrl,
    }


def _commit_step(env: dict[str, Any], obl_id: Any, step: Any, *, tx_id: str) -> None:
    obl_rec = env["obligations"].read_obligation_item(obl_id, ensure_durable=True)
    assert obl_rec is not None
    next_state = "COMPLETED" if step.status == "completed" else ("WAITING" if step.status == "waiting" else "PENDING")
    res = env["obligations"].commit_obligation_step(
        CommitObligationStepRequest(
            expected_key=obl_rec.key,
            tx_id=TxId(tx_id),
            next_state=next_state,
            next_phase=step.next_phase,
            next_cursor=step.next_cursor or {},
            next_due_at=_T0_STR,
            wait_scope=step.wait_scope,
            idle_blocking=step.idle_blocking,
            retirement_proof=step.retirement_proof,
            updated_at=_T0,
        ),
        actor=_CLI_ACTOR,
    )
    assert res.status == "committed"


def _rewrite_task(env: dict[str, Any], task_id: TaskId, *, tx_id: str, **changes: Any) -> None:
    locks: ProjectLockManager = env["locks"]
    tasks: TaskCellStore = env["tasks"]
    tx: ProjectTx = env["tx"]
    lock = (LockSpec(locks.task_key(task_id), mode="exclusive"),)

    def _action() -> tuple[Any, list[Any]]:
        cur = tasks.read_task(task_id, ensure_durable=True)
        assert cur is not None and cur.rev is not None
        nxt = replace(cur, **changes)
        tasks.cell(task_id).cas_publish(
            cur.rev.value,
            nxt.to_payload(),
            tx_id=tx_id,
            commit_nonce=secrets.token_hex(16),
            causal_chain_verifier=tasks.build_causal_chain_verifier(task_id),
            expected_incarnation=None if cur.cell_incarnation is None else cur.cell_incarnation.value,
        )
        return nxt, []

    res = tx.run_locked_tx(
        locks=lock,
        scope_touches=(),
        tx_id=TxId(tx_id),
        action=_action,
        actor=_RUNNER_ACTOR,
        updated_at=_T0_STR,
    )
    assert res.outcome == "won"


def _submit_group_tasks(env: dict[str, Any], names: list[str], *, idem_key: str) -> tuple[TaskId, ...]:
    req = SubmissionRequest(
        items=tuple(
            SubmissionItemInput(
                command=("echo", "hi"),
                working_directory="/work",
                lane=Lane.GPU,
                requested_gpus=1,
                name=name,
            )
            for name in names
        ),
        target_group=_GROUP,
        create_group=True,
        worker_delta={},
        idempotency_key=idem_key,
    )
    prep = env["submission"].prepare_submission(req, actor=_CLI_ACTOR, updated_at=_T0)
    sub = env["submission"].continue_submission(
        prep.operation_id,
        ExpectedRevision(prep.prepared_rev),
        actor=_CLI_ACTOR,
        updated_at=_T0,
    )
    return sub.task_ids


def _mark_task_running(env: dict[str, Any], task_id: TaskId, *, suffix: str) -> None:
    aid = AttemptId(task_id=task_id, attempt_number=1)
    token = FencingToken(1)
    launch_id = LaunchId("e" * 32)
    acq_id = AcquisitionId(f"acq-r6-{suffix}")
    claim = TaskActiveClaim(
        attempt_id=aid,
        attempt_number=1,
        fencing_token=token,
        machine_name=_MACHINE,
        runtime_id=_RUNTIME,
        registration_generation=_INC,
        acquisition_id=acq_id,
        assigned_gpus=(0,),
        assigned_cpus=0,
        authority_mode=AuthorityMode.HOLDER_BOUND,
        initial_lease_expires_at=None,
    )
    claimant = LaunchClaimant(
        runtime_id=_RUNTIME,
        project_id=_PROJECT_ID,
        binding_gen=_INC,
        acquisition_id=acq_id,
        attempt_id=aid,
        fencing_token=token,
        launch_id=launch_id,
        runner_nonce=Nonce("d" * 32),
        host_id=HostId("host-1"),
        boot_id=BootId("12345678-1234-5678-1234-567812345678"),
        pid_ns=4026531836,
        wrapper_pid=100,
        wrapper_start_ticks=12345,
    )
    attempt = TaskCurrentAttempt(
        attempt_id=aid,
        attempt_number=1,
        phase="running",
        launch_id=launch_id,
        launch_consumed=True,
        launch_claimant=claimant,
        timestamps={"started_at": _T0_STR},
    )
    _rewrite_task(
        env,
        task_id,
        tx_id=f"tx-set-running-r6-{suffix}",
        phase="running",
        fencing_epoch=1,
        next_attempt_number=2,
        active_claim=claim,
        current_attempt=attempt,
    )


def _submit_one_running_task(env: dict[str, Any]) -> TaskId:
    (task_id,) = _submit_group_tasks(env, ["run-01"], idem_key="idem-r6-c2-01")
    _mark_task_running(env, task_id, suffix="01")
    return task_id


def test_t1_p1_1_group_cancel_terminate_running_waits_until_terminal(tmp_path: Path) -> None:
    env = _make_project_env(tmp_path)
    task_id = _submit_one_running_task(env)

    started = env["ctrl"].begin_group_cancel(
        _GROUP,
        terminate_running=True,
        updated_at=_T0,
        actor=_CLI_ACTOR,
    )
    step1 = env["ctrl"].advance_group_cancel_step(
        GroupCancelStepRequest(
            group_name=_GROUP,
            obligation_id=started.obligation_id,
            updated_at=_T0,
        ),
        budget=_budget(),
        actor=_CLI_ACTOR,
    )
    assert step1.status == "waiting"
    assert step1.wait_scope == WaitScope.SHARED
    assert step1.idle_blocking is True
    _commit_step(env, started.obligation_id, step1, tx_id="tx-obl-step-1")

    group_mid = env["groups"].read_group(_GROUP, ensure_durable=True)
    assert group_mid is not None
    barrier_mid = next(b for b in group_mid.cancellation_barriers if b.obligation_id == started.obligation_id)
    assert barrier_mid.state == "active"

    task_mid = env["tasks"].read_task(task_id, ensure_durable=True)
    assert task_mid is not None and task_mid.rev is not None
    assert task_mid.control.terminate_running is True

    # Second waiting poll while still running must short-circuit without rewriting task.rev.
    step_wait2 = env["ctrl"].advance_group_cancel_step(
        GroupCancelStepRequest(
            group_name=_GROUP,
            obligation_id=started.obligation_id,
            updated_at=_T0,
            cursor=step1.next_cursor,
        ),
        budget=_budget(),
        actor=_CLI_ACTOR,
    )
    assert step_wait2.status == "waiting"
    assert step_wait2.payload_updates is not None
    assert step_wait2.payload_updates["cancelled_tasks"] == 0
    _commit_step(env, started.obligation_id, step_wait2, tx_id="tx-obl-step-2")

    task_mid2 = env["tasks"].read_task(task_id, ensure_durable=True)
    assert task_mid2 is not None and task_mid2.rev == task_mid.rev

    # Mark the running task terminal and clear active_claim/current_attempt.
    _rewrite_task(
        env,
        task_id,
        tx_id="tx-settle-r6-01",
        phase="cancelled",
        active_claim=None,
        current_attempt=None,
    )

    step_done = env["ctrl"].advance_group_cancel_step(
        GroupCancelStepRequest(
            group_name=_GROUP,
            obligation_id=started.obligation_id,
            updated_at=_T0,
            cursor=step_wait2.next_cursor,
        ),
        budget=_budget(),
        actor=_CLI_ACTOR,
    )
    assert step_done.status == "completed"
    group_done = env["groups"].read_group(_GROUP, ensure_durable=True)
    assert group_done is not None
    assert all(b.obligation_id != started.obligation_id for b in group_done.cancellation_barriers)
    assert group_done.completed_high_watermark >= 1


def test_t1_p1_1_group_cancel_multi_task_partial_budget_preserves_earliest_active(tmp_path: Path) -> None:
    env = _make_project_env(tmp_path)
    t_queued, t_run1, t_run2 = _submit_group_tasks(env, ["q-00", "r-01", "r-02"], idem_key="idem-r6-multi-01")
    _mark_task_running(env, t_run1, suffix="m1")
    _mark_task_running(env, t_run2, suffix="m2")

    started = env["ctrl"].begin_group_cancel(
        _GROUP,
        terminate_running=True,
        updated_at=_T0,
        actor=_CLI_ACTOR,
    )
    cursor: Any = {}
    wait_step = None
    for idx in range(10):
        step = env["ctrl"].advance_group_cancel_step(
            GroupCancelStepRequest(
                group_name=_GROUP,
                obligation_id=started.obligation_id,
                updated_at=_T0,
                cursor=cursor,
            ),
            budget=_budget(items_limit=1),
            actor=_CLI_ACTOR,
        )
        _commit_step(env, started.obligation_id, step, tx_id=f"tx-obl-multi-{idx}")
        cursor = step.next_cursor
        assert step.status in {"progressed", "waiting"}
        if step.status == "waiting" and step.wait_scope == WaitScope.SHARED:
            wait_step = step
            break

    assert wait_step is not None
    assert wait_step.next_cursor is not None
    assert wait_step.next_cursor["item_index"] == 1
    assert wait_step.next_cursor["earliest_active"] is None

    tq = env["tasks"].read_task(t_queued, ensure_durable=True)
    tr1 = env["tasks"].read_task(t_run1, ensure_durable=True)
    tr2 = env["tasks"].read_task(t_run2, ensure_durable=True)
    assert tq is not None and tq.phase == "cancelled"
    assert tr1 is not None and tr1.control.terminate_running is True
    assert tr2 is not None and tr2.control.terminate_running is True


def test_t1_p1_1_group_cancel_non_terminating_completes_while_task_running(tmp_path: Path) -> None:
    env = _make_project_env(tmp_path)
    task_id = _submit_one_running_task(env)

    started = env["ctrl"].begin_group_cancel(
        _GROUP,
        terminate_running=False,
        updated_at=_T0,
        actor=_CLI_ACTOR,
    )
    step = env["ctrl"].advance_group_cancel_step(
        GroupCancelStepRequest(
            group_name=_GROUP,
            obligation_id=started.obligation_id,
            updated_at=_T0,
        ),
        budget=_budget(),
        actor=_CLI_ACTOR,
    )
    assert step.status == "completed"
    task_after = env["tasks"].read_task(task_id, ensure_durable=True)
    assert task_after is not None
    assert task_after.phase == "running"
    assert task_after.control.terminate_running is False


def test_t1_p1_2_cross_root_recovery_mirrors_inventory(tmp_path: Path) -> None:
    paths = MachinePaths(tmp_path / "runtime", allow_volatile_for_test=True)
    old_root = tmp_path / "old" / ".qexp"
    new_root = tmp_path / "new" / ".qexp"
    other_root = tmp_path / "other" / ".qexp"
    old_root.mkdir(parents=True)
    new_root.mkdir(parents=True)
    other_root.mkdir(parents=True)

    ident = MachineIdentity(paths).load_or_initialize()
    registry = ProjectRegistry(paths)
    ledger = CapacityLedger(paths)
    store = RecoveryStore(paths, registry, ledger)

    b1 = ProjectBinding(
        project_id=ProjectId("proj-move-01"),
        shared_root=str(old_root),
        machine_name=MachineName("gpu-01"),
        enabled=True,
        binding_generation=Incarnation("gen-1"),
        runtime_id=ident.runtime_id,
        runtime_root=str(paths.root),
    )
    b2 = ProjectBinding(
        project_id=ProjectId("proj-other-01"),
        shared_root=str(other_root),
        machine_name=MachineName("gpu-01"),
        enabled=True,
        binding_generation=Incarnation("gen-1"),
        runtime_id=ident.runtime_id,
        runtime_root=str(paths.root),
    )
    assert isinstance(registry.upsert_binding(b1), RegistrySnapshot)
    assert isinstance(registry.upsert_binding(b2), RegistrySnapshot)

    proof = SharedRetirementEvidence(
        project_id=b1.project_id,
        machine_name=b1.machine_name,
        retired_generation=b1.binding_generation,
        successor_generation=Incarnation("gen-2"),
        retirement_proof_digest=_DIGEST_PROOF,
        retired_at=_UTC_RETIRED,
        shared_root=str(new_root),
    )
    preview = store.preview(b1.project_id, proof)
    op_id = OperationId("op-rec-move-01")
    store.prepare(
        b1.project_id,
        operation_id=op_id,
        expected_digest=preview.expected_digest,
        shared_proof=proof,
    )
    inv_prep = {e["project_id"]: e for e in registry.load_inventory()["entries"]}
    assert inv_prep["proj-move-01"]["enabled"] is False
    assert inv_prep["proj-move-01"]["shared_root"] == str(old_root)

    store.install_disabled_successor(b1.project_id, op_id)
    inv_inst = {e["project_id"]: e for e in registry.load_inventory()["entries"]}
    assert inv_inst["proj-move-01"]["shared_root"] == str(new_root)
    assert inv_inst["proj-move-01"]["enabled"] is False

    store.record_precheck_result(
        b1.project_id,
        op_id,
        SharedPrecheckOutcome(
            operation_id=op_id,
            project_id=b1.project_id,
            successor_generation=Incarnation("gen-2"),
            passed=True,
            precheck_digest=_DIGEST_PRECHECK,
            checked_at=_UTC_CHECKED,
        ),
    )
    store.confirm_enablement(b1.project_id, op_id, confirm_generation=Incarnation("gen-2"))
    inv_done = {e["project_id"]: e for e in registry.load_inventory()["entries"]}
    assert inv_done["proj-move-01"]["shared_root"] == str(new_root)
    assert inv_done["proj-move-01"]["enabled"] is True

    # Subsequent mutations on other projects must succeed (no inventory_missing_entry).
    res = registry.set_enabled(b2.project_id, False, expected_machine_name=b2.machine_name)
    assert isinstance(res, tuple)


def test_t1_p2_1_upsert_binding_initializes_empty_registry_before_inventory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = MachinePaths(tmp_path / "runtime", allow_volatile_for_test=True)
    shared_root = tmp_path / "shared" / ".qexp"
    shared_root.mkdir(parents=True)
    ident = MachineIdentity(paths).load_or_initialize()
    registry = ProjectRegistry(paths)
    assert not paths.projects_registry_file.exists()

    orig_create = registry._create_inventory_entry_locked

    def _boom_after_inventory(inv: Any, pid: Any, sroot: str, enabled: bool) -> None:
        orig_create(inv, pid, sroot, enabled)
        raise RuntimeError("simulated crash after inventory write")

    monkeypatch.setattr(registry, "_create_inventory_entry_locked", _boom_after_inventory)
    binding = ProjectBinding(
        project_id=ProjectId("proj-init-01"),
        shared_root=str(shared_root),
        machine_name=MachineName("gpu-01"),
        enabled=True,
        binding_generation=Incarnation("gen-1"),
        runtime_id=ident.runtime_id,
        runtime_root=str(paths.root),
    )
    with pytest.raises(RuntimeError, match="simulated crash after inventory write"):
        registry.upsert_binding(binding)

    # Empty registry file was persisted before inventory write, preventing binding_registry_lost.
    assert paths.projects_registry_file.exists()
    raw = json.loads(paths.projects_registry_file.read_text(encoding="utf-8"))
    assert raw["bindings"] == []
    assert isinstance(registry.reconcile_inventory_from_registry(), dict)


def test_t1_p2_2_idle_guardian_clears_log_fd_before_rotate_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    read_fd, write_fd = os.pipe()
    os.write(write_fd, b"x" * 16)
    os.close(write_fd)

    stdout = os.fdopen(read_fd, "rb", closefd=True)
    proc = SimpleNamespace(
        pid=os.getpid(),
        stdout=stdout,
        returncode=0,
        poll=lambda: 0,
    )
    cfg = SimpleNamespace(
        instance_dir=tmp_path,
        expected_parent_pid=os.getpid(),
        parent_pidfd=None,
        stop_timeout_seconds=1.0,
    )
    monkeypatch.setattr(idle_guardian, "IDLE_COMMAND_LOG_MAX_BYTES", 8)
    monkeypatch.setattr(idle_guardian, "_parent_alive", lambda *_args: True)
    monkeypatch.setattr(idle_guardian, "_signal_pgid", lambda *_args: False)
    monkeypatch.setattr(idle_guardian.os, "waitpid", lambda *_args: (0, 0))

    closed_fds: list[int] = []
    real_close = os.close

    def _track_close(fd: int) -> None:
        closed_fds.append(fd)
        real_close(fd)

    def _fail_replace(_src: Any, _dst: Any) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(idle_guardian.os, "close", _track_close)
    monkeypatch.setattr(idle_guardian.os, "replace", _fail_replace)

    rc, _reason = idle_guardian._supervise(cfg, proc, os.getpgrp(), os.getpid(), lambda: None)  # type: ignore[arg-type]
    assert rc == 0
    # Each closed fd must be closed at most once (no double-close of stale log_fd).
    assert len(closed_fds) == len(set(closed_fds))
