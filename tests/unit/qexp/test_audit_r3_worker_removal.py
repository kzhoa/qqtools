"""Focused regression tests for Round-3 qexp worker-removal & runner fixes (A-3, A-7, A-8, A-10)."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.app.commands.group_ops import (
    cancel_group,
    create_group,
    drain_group_worker,
    remove_group_worker,
)
from qqtools.plugins.qexp.app.commands.models import OperationalError
from qqtools.plugins.qexp.project._group_control_types import _ScanCursor
from qqtools.plugins.qexp.project.execution_claim import CommitClaimRequest
from qqtools.plugins.qexp.project.group_cell import GroupWorkerEntry
from qqtools.plugins.qexp.project.group_control import WorkerRemovalStepRequest
from qqtools.plugins.qexp.project.obligations import (
    CommitObligationStepRequest,
    ObligationBusinessStepResult,
    ObligationRecord,
    ObligationStore,
)
from qqtools.plugins.qexp.project.registration import RegisterMachineRequest
from qqtools.plugins.qexp.project.submission import SubmissionItemInput, SubmissionRequest
from qqtools.plugins.qexp.projections.runner.contracts import ProgressScope, WaitScope
from qqtools.plugins.qexp.projections.runner.engine import _normalize_workload, _unchanged
from qqtools.plugins.qexp.projections.runner.handlers_workloads import WorkloadStepResult
from qqtools.plugins.qexp.projections.sink import ProjectionSinkImpl

_M1 = kernel.MachineName("gpu-01")
_M2 = kernel.MachineName("gpu-02")
_T0 = datetime(2026, 12, 24, 9, 0, 0, tzinfo=timezone.utc)


def _cli_actor(machine: kernel.MachineName = _M1) -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=machine)


def _agent_actor(
    machine: kernel.MachineName = _M1, *, runtime_id: str = "a" * 64, gen: str = "gen-0001"
) -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.LIVE_AGENT,
        machine_name=machine,
        runtime_id=kernel.RuntimeId(runtime_id),
        registration_generation=kernel.Incarnation(gen),
        executor_epoch=kernel.Epoch(1),
    )


def _init_store(tmp_path: Path, *, now_utc: datetime = _T0) -> tuple[Path, project.ProjectStore]:
    root = tmp_path / "proj" / ".qexp"
    durable = storage.DurableStore()
    project.initialize_shared_root(root, storage=durable, created_at=now_utc)
    base_store = project.ProjectStore(
        root, storage=durable, require_class_a_for_multiwriter=False, now_fn=lambda: now_utc
    )
    sink = ProjectionSinkImpl(base_store, default_actor=_cli_actor(), storage=durable, locks=base_store.locks)
    store = project.ProjectStore(
        root,
        storage=durable,
        projection_sink=sink,
        require_class_a_for_multiwriter=False,
        now_fn=lambda: now_utc,
    )
    for idx, mach in enumerate((_M1, _M2), start=1):
        actor = _agent_actor(mach, runtime_id=f"{idx}" * 64, gen=f"gen-{idx:04d}")
        store.register_machine(
            RegisterMachineRequest(
                machine_name=mach,
                runtime_id=kernel.RuntimeId(f"{idx}" * 64),
                shared_root=root,
                host_id=kernel.HostId(f"host-{idx}"),
                registration_generation=kernel.Incarnation(f"gen-{idx:04d}"),
                now_utc=now_utc,
            ),
            actor=actor,
        )
    return root, store


def _submit_one(
    store: project.ProjectStore,
    task_id: str,
    *,
    op_id: str,
    group_name: kernel.GroupName,
    gpus: int = 1,
) -> kernel.TaskId:
    tid = kernel.TaskId(task_id)
    prep = store.prepare_submission(
        SubmissionRequest(
            operation_id=kernel.OperationId(op_id),
            idempotency_key=f"idem-{op_id}",
            target_group=group_name,
            items=(
                SubmissionItemInput(
                    task_id=tid,
                    name=f"t-{task_id}",
                    command=("echo", "hi"),
                    working_directory="/tmp",
                    lane=kernel.Lane.GPU,
                    requested_gpus=gpus,
                    placement=kernel.TaskPlacement(kernel.PlacementMode.GROUP),
                ),
            ),
        ),
        actor=_cli_actor(),
        updated_at=_T0,
    )
    res = store.continue_submission(
        prep.operation_id,
        kernel.ExpectedRevision(prep.prepared_rev),
        actor=_cli_actor(),
        updated_at=_T0,
    )
    assert res.status == "committed"
    return tid


# ---------------------------------------------------------------------------
# A-3: Retrying blocked worker remove must NOT roll draining back to active
# ---------------------------------------------------------------------------


def test_a3_retry_blocked_worker_remove_keeps_worker_draining(tmp_path: Path) -> None:
    root, store = _init_store(tmp_path)
    grp = kernel.GroupName("grp-a3")
    create_group(
        root,
        grp,
        workers={
            _M1.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=4, state_epoch=1),
            _M2.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=1, state_epoch=1),
        },
        actor=_cli_actor(),
        store=store,
    )
    tid = _submit_one(store, "000000000101", op_id="op-a3", group_name=grp, gpus=2)

    with pytest.raises(OperationalError) as exc1:
        remove_group_worker(root, grp, _M1, actor=_cli_actor(), store=store)
    assert exc1.value.code == "worker_removal_blocked"
    assert tid.value in exc1.value.details["blocking_task_ids"]

    grp1 = store.reader.read_group(grp, ensure_durable=True)
    assert grp1 is not None and grp1.worker_set[_M1.value].state == "draining"
    obl_id_1 = grp1.worker_set[_M1.value].removal_obligation_id
    assert obl_id_1 is not None

    # Retrying remove_group_worker must adopt the active obligation (with blocking_task_ids in payload)
    # and raise worker_removal_blocked again WITHOUT rolling the worker back to active.
    with pytest.raises(OperationalError) as exc2:
        remove_group_worker(root, grp, _M1, actor=_cli_actor(), store=store)
    assert exc2.value.code == "worker_removal_blocked"
    assert tid.value in exc2.value.details["blocking_task_ids"]

    grp2 = store.reader.read_group(grp, ensure_durable=True)
    assert grp2 is not None and grp2.worker_set[_M1.value].state == "draining"
    assert grp2.worker_set[_M1.value].removal_obligation_id == obl_id_1


# ---------------------------------------------------------------------------
# A-7: Monotonic --all (terminate_running=True) escalation after drain
# ---------------------------------------------------------------------------


def test_a7_remove_with_terminate_escalates_existing_drain_and_never_downgrades(tmp_path: Path) -> None:
    root, store = _init_store(tmp_path)
    grp = kernel.GroupName("grp-a7")
    create_group(
        root,
        grp,
        workers={
            _M1.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=4, state_epoch=1),
        },
        actor=_cli_actor(),
        store=store,
    )
    tid = _submit_one(store, "000000000201", op_id="op-a7", group_name=grp, gpus=1)
    agent1 = _agent_actor(_M1, runtime_id="1" * 64, gen="gen-0001")
    task_before = store.reader.read_task(tid, ensure_durable=True)
    assert task_before is not None
    grp_before = store.reader.read_group(grp, ensure_durable=True)
    assert grp_before is not None
    claim_res = store.commit_claim(
        CommitClaimRequest(
            task_id=tid,
            tx_id=kernel.TxId("tx-a7-claim"),
            machine_name=_M1,
            acquisition_id=kernel.AcquisitionId("acq-a7-1"),
            assigned_gpus=(0,),
            authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
            machine_view=kernel.MachineView(
                machine_name=_M1, visible_gpus=(0, 1, 2, 3), reserved_gpus=(), group_usage_known=True
            ),
            expected_group_worker_set_epoch=grp_before.worker_set_epoch,
            expected_worker_state_epoch=grp_before.worker_set[_M1.value].state_epoch,
            updated_at=_T0,
        ),
        actor=agent1,
    )
    assert claim_res.status == "committed", claim_res.reason

    started_drain = drain_group_worker(root, grp, _M1, terminate_running=False, actor=_cli_actor(), store=store)
    assert started_drain.terminate_running is False

    rt_dir = tmp_path / "rt"
    rt_dir.mkdir()
    activations: list[Path] = []
    remove_group_worker(
        root,
        grp,
        _M1,
        terminate_running=True,
        actor=_cli_actor(),
        runtime_root=rt_dir,
        store=store,
        activate=True,
        activate_cb=lambda p: activations.append(p),
        allow_volatile_for_test=True,
    )

    obl = store.reader.read_obligation_item(started_drain.obligation_id, ensure_durable=True)
    assert obl is not None
    assert obl.payload["terminate_running"] is True

    # Running task must have cancellation requested with terminate_running=True.
    task_after = store.reader.read_task(tid, ensure_durable=True)
    assert task_after is not None
    assert task_after.control.cancellation_requested_at is not None
    assert task_after.control.terminate_running is True

    # Intent binding must remain valid for the escalated terminate_running=True policy.
    assert store.verify_worker_removal_obligation_binding(
        obligation_id=started_drain.obligation_id,
        group_name=grp,
        machine_name=_M1,
        expected_worker_state_epoch=started_drain.expected_worker_state_epoch,
        terminate_running=True,
        cursor=obl.cursor,
    )

    # Subsequent remove_group_worker with terminate_running=False must NEVER downgrade True -> False.
    remove_group_worker(
        root,
        grp,
        _M1,
        terminate_running=False,
        actor=_cli_actor(),
        runtime_root=rt_dir,
        store=store,
        activate=False,
    )
    obl_after = store.reader.read_obligation_item(started_drain.obligation_id, ensure_durable=True)
    assert obl_after is not None
    assert obl_after.payload["terminate_running"] is True
    # Since the claimed attempt is still active, worker removal waited and triggered activation.
    assert activations == [rt_dir]


# ---------------------------------------------------------------------------
# A-8: On-demand agent activation for cancel_group & remove_group_worker
# ---------------------------------------------------------------------------


def test_a8_cancel_group_activates_when_pending_and_blocked_remove_does_not(tmp_path: Path) -> None:
    root, store = _init_store(tmp_path)
    rt_dir = tmp_path / "rt"
    rt_dir.mkdir()
    grp = kernel.GroupName("grp-a8")
    create_group(
        root,
        grp,
        workers={
            _M1.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=4, state_epoch=1),
        },
        actor=_cli_actor(),
        store=store,
    )
    _submit_one(store, "000000000301", op_id="op-a8-1", group_name=grp, gpus=1)
    _submit_one(store, "000000000302", op_id="op-a8-2", group_name=grp, gpus=1)

    # max_steps=0 leaves cancel_group in "progressed", which must trigger activation.
    calls: list[Path] = []
    cancel_group(
        root,
        grp,
        max_steps=0,
        activate=True,
        activate_cb=lambda p: calls.append(p),
        allow_volatile_for_test=True,
        runtime_root=rt_dir,
        actor=_cli_actor(),
        store=store,
    )
    assert calls == [rt_dir]

    # A statically blocked worker removal (no surviving eligible worker) raises worker_removal_blocked
    # and should NOT trigger local agent activation.
    grp_blk = kernel.GroupName("grp-a8-blk")
    create_group(
        root,
        grp_blk,
        workers={
            _M1.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=4, state_epoch=1),
        },
        actor=_cli_actor(),
        store=store,
    )
    _submit_one(store, "000000000303", op_id="op-a8-3", group_name=grp_blk, gpus=1)
    blk_calls: list[Path] = []
    with pytest.raises(OperationalError) as exc:
        remove_group_worker(
            root,
            grp_blk,
            _M1,
            activate=True,
            activate_cb=lambda p: blk_calls.append(p),
            allow_volatile_for_test=True,
            runtime_root=rt_dir,
            actor=_cli_actor(),
            store=store,
        )
    assert exc.value.code == "worker_removal_blocked"
    assert blk_calls == []


# ---------------------------------------------------------------------------
# A-10: _normalize_workload forwards payload_updates & checks payload diff
# ---------------------------------------------------------------------------


def _sample_obligation(payload: dict[str, object]) -> ObligationRecord:
    cursor: dict[str, object] = {}
    return ObligationRecord(
        rev=kernel.Revision(1),
        cell_incarnation=kernel.Incarnation("a" * 32),
        obligation_id=kernel.OperationId("obl-wrem-a10"),
        obligation_kind="worker_remove",
        target_id="grp:gpu-01",
        generation=kernel.Generation(1),
        state="WAITING",
        phase="drain_worker",
        cursor=MappingProxyType(cursor),
        cursor_digest=kernel.Digest(storage.canonical_json_digest(cursor)),
        progress_rev=kernel.Revision(1),
        due_at="2026-12-24T09:00:00.000000Z",
        retry_count=0,
        payload=MappingProxyType(payload),
        draining_eligible=False,
        idle_blocking=True,
        retirement_proof=None,
        updated_at="2026-12-24T09:00:00.000000Z",
        created_at="2026-12-24T09:00:00.000000Z",
        schema_format=7,
        wait_scope=WaitScope.SHARED,
    )


def test_a10_normalize_workload_forwards_payload_updates_and_detects_diff() -> None:
    rec = _sample_obligation({"group_name": "grp", "machine_name": "gpu-01", "blocking_task_ids": ()})
    biz = ObligationBusinessStepResult(
        status="waiting",
        next_phase="drain_worker",
        next_cursor={},
        wait_scope=WaitScope.SHARED,
        idle_blocking=True,
        payload_updates={"blocking_task_ids": ("000000000101",)},
    )
    wres = WorkloadStepResult(
        obligation_id=rec.obligation_id,
        obligation_kind="worker_remove",
        status="waiting",
        progress_scope=ProgressScope.NONE,
        wait_scope=WaitScope.SHARED,
        completed=False,
        next_phase="drain_worker",
        next_cursor={},
        idle_blocking=True,
        business_result=biz,
    )
    norm = _normalize_workload(rec, wres)
    assert norm.payload_updates == {"blocking_task_ids": ("000000000101",)}
    assert norm.skip_shared_commit is False
    assert _unchanged(rec, "WAITING", "drain_worker", {}, WaitScope.SHARED, True, norm.payload_updates) is False

    # Same payload value (tuple vs list normalizes equally) counts as unchanged.
    rec_with_blocker = _sample_obligation(
        {"group_name": "grp", "machine_name": "gpu-01", "blocking_task_ids": ["000000000101"]}
    )
    assert _unchanged(
        rec_with_blocker,
        "WAITING",
        "drain_worker",
        {},
        WaitScope.SHARED,
        True,
        {"blocking_task_ids": ("000000000101",)},
    )


# ---------------------------------------------------------------------------
# Round-3 sign-off regressions: crash-recoverable escalation, publisher conflict,
# unchanged HMAC key, cursor reset, and True -> False downgrade rejection
# ---------------------------------------------------------------------------


def test_a7_interrupted_escalation_recovers_and_keeps_hmac_key_and_rejects_downgrade(tmp_path: Path) -> None:
    root, store = _init_store(tmp_path)
    grp = kernel.GroupName("grp-a7-crash")
    create_group(
        root,
        grp,
        workers={
            _M1.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=4, state_epoch=1),
            _M2.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=4, state_epoch=1),
        },
        actor=_cli_actor(),
        store=store,
    )
    _submit_one(store, "000000000401", op_id="op-a7-crash", group_name=grp, gpus=1)
    started = drain_group_worker(root, grp, _M1, terminate_running=False, actor=_cli_actor(), store=store)

    intent_path = store.layout.obligations_dir / "intents" / f"{started.obligation_id.value}.json"
    intent_before = json.loads(intent_path.read_text(encoding="utf-8"))
    hmac_before = intent_before["cursor_hmac_key"]

    # Advance obligation to a non-initial signed cursor before interrupted escalation.
    obl_store = ObligationStore(store.layout, storage=store._storage, locks=store.locks)  # noqa: SLF001
    obl_init = store.reader.read_obligation_item(started.obligation_id, ensure_durable=True)
    assert obl_init is not None
    non_initial_cursor = (
        _ScanCursor(interval_index=1)
        .bound(
            obligation_id=started.obligation_id,
            group_name=grp,
            generation=started.expected_worker_state_epoch,
        )
        .to_dict(mac_key=hmac_before)
    )
    adv = obl_store.commit_obligation_step(
        CommitObligationStepRequest(
            expected_key=obl_init.key,
            tx_id=kernel.TxId("tx-a7-adv-cur"),
            next_state="WAITING",
            next_phase="drain_worker",
            next_cursor=non_initial_cursor,
            next_due_at=None,
        ),
        actor=_cli_actor(),
    )
    assert adv.status == "committed"

    # Simulate a crash after flipping intent.json to True, before obligation payload commits True.
    intent_before["terminate_running"] = True
    intent_path.write_text(json.dumps(intent_before), encoding="utf-8")

    # 1) Direct complete_worker_removal_step reconciles monotonically and resets the non-initial cursor.
    step_res = store.complete_worker_removal_step(
        WorkerRemovalStepRequest(
            group_name=grp,
            machine_name=_M1,
            obligation_id=started.obligation_id,
            expected_worker_state_epoch=started.expected_worker_state_epoch,
            terminate_running=True,
            cursor=non_initial_cursor,
        ),
        budget=kernel.WorkBudget(kernel.WorkBudgetPolicy(items_limit=10), clock_ns=time.monotonic_ns),
        actor=_cli_actor(),
    )
    assert step_res.status == "progressed"
    assert step_res.payload_updates == {"terminate_running": True}
    assert step_res.next_cursor is not None
    assert step_res.next_cursor["interval_index"] == 0

    # 2) Calling remove_group_worker(terminate_running=True) commits the escalated obligation
    #    with the EXACT same cursor_hmac_key and resets the non-initial cursor.
    remove_group_worker(root, grp, _M1, terminate_running=True, actor=_cli_actor(), store=store, activate=False)
    intent_after = json.loads(intent_path.read_text(encoding="utf-8"))
    assert intent_after["terminate_running"] is True
    assert intent_after["cursor_hmac_key"] == hmac_before

    # 3) Direct True -> False downgrade on ObligationStore is still rejected.
    # Test downgrade rejection on a fresh escalated active obligation.
    create_group(
        root,
        kernel.GroupName("grp-a7-dg"),
        workers={
            _M1.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=4, state_epoch=1),
        },
        actor=_cli_actor(),
        store=store,
    )
    started_dg = drain_group_worker(
        root, kernel.GroupName("grp-a7-dg"), _M1, terminate_running=False, actor=_cli_actor(), store=store
    )
    assert store.escalate_worker_removal_terminate(
        kernel.GroupName("grp-a7-dg"),
        _M1,
        started_dg.obligation_id,
        expected_worker_state_epoch=started_dg.expected_worker_state_epoch,
        actor=_cli_actor(),
    )
    obl_dg = store.reader.read_obligation_item(started_dg.obligation_id, ensure_durable=True)
    assert obl_dg is not None and obl_dg.payload["terminate_running"] is True
    with pytest.raises(kernel.ValidationError) as exc_dg:
        obl_store.commit_obligation_step(
            CommitObligationStepRequest(
                expected_key=obl_dg.key,
                tx_id=kernel.TxId("tx-a7-downgrade"),
                next_state="PENDING",
                next_phase="drain_worker",
                next_cursor=dict(obl_dg.cursor),
                next_due_at=None,
                payload_updates={"terminate_running": False},
            ),
            actor=_cli_actor(),
        )
    assert exc_dg.value.code == "immutable_obligation_payload"


def test_a3_original_publisher_reuses_concurrent_adopter_obligation_without_rollback(tmp_path: Path) -> None:
    root, store = _init_store(tmp_path)
    grp = kernel.GroupName("grp-a3-race")
    create_group(
        root,
        grp,
        workers={
            _M1.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=4, state_epoch=1),
            _M2.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=1, state_epoch=1),
        },
        actor=_cli_actor(),
        store=store,
    )
    tid = _submit_one(store, "000000000402", op_id="op-a3-race", group_name=grp, gpus=2)

    gc_svc = store._services().group_control_service  # noqa: SLF001

    def _interleave(point: str) -> None:
        if point == "after_group_cas_before_enqueue":
            # Caller B adopts A's draining worker, enqueues, and records blocking_task_ids.
            with pytest.raises(OperationalError) as exc_b:
                remove_group_worker(root, grp, _M1, actor=_cli_actor(), store=store, activate=False)
            assert exc_b.value.code == "worker_removal_blocked"
            assert tid.value in exc_b.value.details["blocking_task_ids"]

    started_a = gc_svc.begin_worker_removal(
        grp,
        _M1,
        terminate_running=False,
        actor=_cli_actor(),
        failpoint=_interleave,
    )
    assert started_a.replayed is True
    grp_after = store.reader.read_group(grp, ensure_durable=True)
    assert grp_after is not None and grp_after.worker_set[_M1.value].state == "draining"
    assert grp_after.worker_set[_M1.value].removal_obligation_id == started_a.obligation_id


def test_a7_reader_observes_stale_false_intent_then_escalated_true_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, store = _init_store(tmp_path)
    grp = kernel.GroupName("grp-a7-reread")
    create_group(
        root,
        grp,
        workers={
            _M1.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=4, state_epoch=1),
            _M2.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=4, state_epoch=1),
        },
        actor=_cli_actor(),
        store=store,
    )
    started = drain_group_worker(root, grp, _M1, terminate_running=False, actor=_cli_actor(), store=store)
    assert store.escalate_worker_removal_terminate(
        grp,
        _M1,
        started.obligation_id,
        expected_worker_state_epoch=started.expected_worker_state_epoch,
        actor=_cli_actor(),
    )

    rt = store._services().group_control_service._rt  # noqa: SLF001
    orig_require = rt.require_obligation_intent
    calls = {"n": 0}

    def _stale_first_require(*args: object, **kwargs: object) -> tuple[bool, str]:
        calls["n"] += 1
        auth_term, key = orig_require(*args, **kwargs)  # type: ignore[arg-type]
        if calls["n"] == 1:
            return False, key
        return auth_term, key

    monkeypatch.setattr(rt, "require_obligation_intent", _stale_first_require)
    step_res = store.complete_worker_removal_step(
        WorkerRemovalStepRequest(
            group_name=grp,
            machine_name=_M1,
            obligation_id=started.obligation_id,
            expected_worker_state_epoch=started.expected_worker_state_epoch,
            terminate_running=True,
            cursor={},
        ),
        budget=kernel.WorkBudget(kernel.WorkBudgetPolicy(items_limit=10), clock_ns=time.monotonic_ns),
        actor=_cli_actor(),
    )
    assert calls["n"] == 2
    assert step_res.status == "completed"


def test_a9_cli_recovers_verified_stale_completion_in_double_runner_race(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A-9: CLI must classify verified noop_stale identically to runner (COMPLETED, never SUPERSEDED)."""
    root, store = _init_store(tmp_path)
    grp = kernel.GroupName("grp-a9-cli-win")
    create_group(
        root,
        grp,
        workers={
            _M1.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=4, state_epoch=1),
            _M2.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=4, state_epoch=1),
        },
        actor=_cli_actor(),
        store=store,
    )
    started = drain_group_worker(root, grp, _M1, terminate_running=False, actor=_cli_actor(), store=store)

    orig_complete = store.complete_worker_removal_step
    raced = {"done": False}

    def _runner_completes_first(req: WorkerRemovalStepRequest, **kwargs: object) -> ObligationBusinessStepResult:
        if not raced["done"]:
            raced["done"] = True
            # Simulate background runner committing draining(E) -> removing(E+1) BEFORE retiring the obligation.
            runner_res = orig_complete(req, **kwargs)  # type: ignore[arg-type]
            assert runner_res.status == "completed"
        # CLI's own attempt now observes noop_stale against removing(E+1).
        return orig_complete(req, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(store, "complete_worker_removal_step", _runner_completes_first)
    refreshed = remove_group_worker(root, grp, _M1, actor=_cli_actor(), store=store)
    assert raced["done"] is True
    assert refreshed.worker_set[_M1.value].state == "removing"

    obl_after = store.reader.read_obligation_item(started.obligation_id, ensure_durable=True)
    assert obl_after is not None
    assert obl_after.state == "COMPLETED"
    assert obl_after.state != "SUPERSEDED"


def test_a9_cli_rejects_unverified_noop_stale_as_pending_not_superseded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A-9: unverified noop_stale must remain pending, never falsely COMPLETED or SUPERSEDED."""
    root, store = _init_store(tmp_path)
    grp = kernel.GroupName("grp-a9-cli-unverified")
    create_group(
        root,
        grp,
        workers={
            _M1.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=4, state_epoch=1),
            _M2.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=4, state_epoch=1),
        },
        actor=_cli_actor(),
        store=store,
    )
    started = drain_group_worker(root, grp, _M1, terminate_running=False, actor=_cli_actor(), store=store)

    def _always_noop_stale(req: WorkerRemovalStepRequest, **kwargs: object) -> ObligationBusinessStepResult:
        return ObligationBusinessStepResult(status="noop_stale", next_phase="done", next_cursor=req.cursor)

    monkeypatch.setattr(store, "complete_worker_removal_step", _always_noop_stale)
    remove_group_worker(root, grp, _M1, actor=_cli_actor(), store=store, activate=False)

    obl_after = store.reader.read_obligation_item(started.obligation_id, ensure_durable=True)
    assert obl_after is not None
    assert obl_after.state not in {"COMPLETED", "SUPERSEDED"}


def test_a9_classifier_rejects_mismatched_durable_identity_and_bad_binding(tmp_path: Path) -> None:
    """A-9: classifier must fail closed on mismatched group/machine/obligation_id or invalid binding."""
    from dataclasses import replace as dc_replace

    from qqtools.plugins.qexp.project.group_control import classify_worker_removal_stale_outcome

    root, store = _init_store(tmp_path)
    grp = kernel.GroupName("grp-a9-mismatch")
    create_group(
        root,
        grp,
        workers={
            _M1.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=4, state_epoch=1),
            _M2.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=4, state_epoch=1),
        },
        actor=_cli_actor(),
        store=store,
    )
    started = drain_group_worker(root, grp, _M1, terminate_running=False, actor=_cli_actor(), store=store)
    obl = store.reader.read_obligation_item(started.obligation_id, ensure_durable=True)
    assert obl is not None
    step_done = store.complete_worker_removal_step(
        WorkerRemovalStepRequest(
            group_name=grp,
            machine_name=_M1,
            obligation_id=started.obligation_id,
            expected_worker_state_epoch=started.expected_worker_state_epoch,
            terminate_running=False,
            cursor=dict(obl.cursor),
        ),
        budget=kernel.WorkBudget(kernel.WorkBudgetPolicy(items_limit=10), clock_ns=time.monotonic_ns),
        actor=_cli_actor(),
    )
    assert step_done.status == "completed"
    grp_removing = store.reader.read_group(grp, ensure_durable=True)
    assert grp_removing is not None
    raw_noop = ObligationBusinessStepResult(status="noop_stale", next_phase="done", next_cursor=obl.cursor)

    # Mismatched payload group_name, machine_name, obligation_id, and failed binding must all fail closed.
    bad_group = dc_replace(obl, payload=MappingProxyType({**obl.payload, "group_name": "other-group"}))
    bad_machine = dc_replace(obl, payload=MappingProxyType({**obl.payload, "machine_name": _M2.value}))
    bad_obl_id = dc_replace(obl, obligation_id=kernel.OperationId("obl-other-000"))

    for bad_obl, binding_ok in (
        (bad_group, True),
        (bad_machine, True),
        (bad_obl_id, True),
        (obl, False),
    ):
        res = classify_worker_removal_stale_outcome(
            group=grp_removing,
            read_durable_obligation=lambda _o=bad_obl: _o,
            obligation_id=started.obligation_id,
            group_name=grp,
            machine_name=_M1,
            expected_worker_state_epoch=started.expected_worker_state_epoch,
            terminate_running=False,
            verify_binding=lambda _c, _ok=binding_ok: _ok,
            raw_result=raw_noop,
        )
        assert res.status == "noop_stale"


@pytest.mark.parametrize("terminal_state", ["SUPERSEDED", "CANCELLED"])
def test_a9_cli_does_not_treat_superseded_or_cancelled_as_completed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, terminal_state: str
) -> None:
    """A-9: CLI worker removal must NOT treat SUPERSEDED/CANCELLED obligations as completed or allow purge."""
    from dataclasses import replace as dc_replace

    root, store = _init_store(tmp_path)
    durable = store._storage  # noqa: SLF001
    obligations = ObligationStore(store.layout, storage=durable, locks=store.locks)
    grp = kernel.GroupName(f"grp-a9-term-{terminal_state.lower()}")
    create_group(
        root,
        grp,
        workers={
            _M1.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=4, state_epoch=1),
            _M2.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=4, state_epoch=1),
        },
        actor=_cli_actor(),
        store=store,
    )
    started = drain_group_worker(root, grp, _M1, terminate_running=False, actor=_cli_actor(), store=store)
    obl = obligations.read_obligation_item(started.obligation_id, ensure_durable=True)
    assert obl is not None
    if terminal_state == "SUPERSEDED":
        obligations.commit_obligation_step(
            CommitObligationStepRequest(
                expected_key=obl.key,
                tx_id=kernel.TxId("tx-a9-force-superseded"),
                next_state="SUPERSEDED",
                next_phase="done",
                next_cursor=dict(obl.cursor),
                next_due_at=obl.due_at,
            ),
            actor=_cli_actor(),
        )
    else:
        # Defensive guard: simulate a reader returning CANCELLED directly (not constructible via ObligationRecord).
        from types import SimpleNamespace

        orig_read = store.reader.read_obligation_item
        fake_cancelled = SimpleNamespace(
            **{f: getattr(obl, f) for f in obl.__slots__ if f != "state"}, state="CANCELLED"
        )
        monkeypatch.setattr(
            store.reader,
            "read_obligation_item",
            lambda oid, **kw: fake_cancelled if oid == started.obligation_id else orig_read(oid, **kw),
        )
    with pytest.raises(OperationalError) as exc_info:
        remove_group_worker(root, grp, _M1, purge=True, activate=False, actor=_cli_actor(), store=store)
    assert exc_info.value.code == "worker_removal_pending"
    assert exc_info.value.details is not None
    assert exc_info.value.details["status"] == terminal_state.lower()


def test_a9_purge_rejects_reactivated_or_later_epoch_worker(tmp_path: Path) -> None:
    """P1 #3: purge bound to completed removal's worker_state_epoch refuses deleting a newer incarnation."""
    from qqtools.plugins.qexp.project.group_control import GroupWorkerUpdateRequest

    root, store = _init_store(tmp_path)
    grp = kernel.GroupName("grp-a9-purge-epoch")
    create_group(
        root,
        grp,
        workers={
            _M1.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=4, state_epoch=1),
            _M2.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=4, state_epoch=1),
        },
        actor=_cli_actor(),
        store=store,
    )
    first_removed = remove_group_worker(root, grp, _M1, purge=False, activate=False, actor=_cli_actor(), store=store)
    first_epoch = first_removed.worker_set[_M1.value].state_epoch
    assert first_removed.worker_set[_M1.value].state == "removing"

    # Reactivate _M1 and complete a SECOND removal so it is removing at a strictly newer epoch.
    store.update_group_workers(
        GroupWorkerUpdateRequest(group_name=grp, worker_updates={_M1.value: {"state": "active"}}),
        actor=_cli_actor(),
    )
    with pytest.raises(kernel.ConflictError) as exc_active:
        store.update_group_workers(
            GroupWorkerUpdateRequest(
                group_name=grp,
                worker_updates={_M1.value: None},
                expected_worker_state_epochs={_M1.value: first_epoch},
            ),
            actor=_cli_actor(),
        )
    assert exc_active.value.code == "worker_epoch_mismatch"

    second_removed = remove_group_worker(root, grp, _M1, purge=False, activate=False, actor=_cli_actor(), store=store)
    second_epoch = second_removed.worker_set[_M1.value].state_epoch
    assert second_epoch > first_epoch

    # Stale purge using first_epoch MUST be rejected; purge using second_epoch succeeds.
    with pytest.raises(kernel.ConflictError) as exc_stale:
        store.update_group_workers(
            GroupWorkerUpdateRequest(
                group_name=grp,
                worker_updates={_M1.value: None},
                expected_worker_state_epochs={_M1.value: first_epoch},
            ),
            actor=_cli_actor(),
        )
    assert exc_stale.value.code == "worker_epoch_mismatch"

    purged = store.update_group_workers(
        GroupWorkerUpdateRequest(
            group_name=grp,
            worker_updates={_M1.value: None},
            expected_worker_state_epochs={_M1.value: second_epoch},
            expected_worker_set_epoch=second_removed.worker_set_epoch,
        ),
        actor=_cli_actor(),
    )
    assert _M1.value not in purged.worker_set


def test_a9_purge_aba_guard_rejects_same_state_epoch_after_readd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1 #3 ABA: remove_group_worker(purge=True) binds purge to retirement_proof.worker_set_epoch."""
    from qqtools.plugins.qexp.project.group_control import GroupWorkerUpdateRequest

    root, store = _init_store(tmp_path)
    grp = kernel.GroupName("grp-a9-purge-aba")
    create_group(
        root,
        grp,
        workers={
            _M1.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=4, state_epoch=0),
            _M2.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=4, state_epoch=0),
        },
        actor=_cli_actor(),
        store=store,
    )
    # Intercept right AFTER the real COMPLETED obligation commit (BEFORE remove_group_worker selects
    # expected_worker_set_epoch / builds GroupWorkerUpdateRequest) and run a full
    # purge -> re-add (resets state_epoch=0) -> remove cycle!
    orig_commit = ObligationStore.commit_obligation_step
    interleaved = {"done": False}

    def _aba_after_complete_commit(
        self: ObligationStore, req: CommitObligationStepRequest, *args: object, **kwargs: object
    ) -> object:
        res = orig_commit(self, req, *args, **kwargs)  # type: ignore[arg-type]
        if req.next_state == "COMPLETED" and not interleaved["done"]:
            interleaved["done"] = True
            store.update_group_workers(
                GroupWorkerUpdateRequest(group_name=grp, worker_updates={_M1.value: None}),
                actor=_cli_actor(),
            )
            store.update_group_workers(
                GroupWorkerUpdateRequest(group_name=grp, worker_updates={_M1.value: {"state": "active"}}),
                actor=_cli_actor(),
            )
            remove_group_worker(root, grp, _M1, purge=False, activate=False, actor=_cli_actor(), store=store)
        return res

    monkeypatch.setattr(ObligationStore, "commit_obligation_step", _aba_after_complete_commit)
    with pytest.raises(kernel.ConflictError) as exc_aba:
        remove_group_worker(root, grp, _M1, purge=True, activate=False, actor=_cli_actor(), store=store)
    assert interleaved["done"] is True
    assert exc_aba.value.code == "worker_epoch_mismatch"
    after_reject = store.reader.read_group(grp, ensure_durable=True)
    assert after_reject is not None and _M1.value in after_reject.worker_set
    assert after_reject.worker_set[_M1.value].state == "removing"


def test_a9_post_cas_conflict_reread_superseded_not_completed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P2 #4: after CAS conflict, re-reading a SUPERSEDED obligation must return 'superseded' (not 'completed')."""
    from qqtools.plugins.qexp.app.commands.group_ops import _run_obligation_loop

    root, store = _init_store(tmp_path)
    durable = store._storage  # noqa: SLF001
    obligations = ObligationStore(store.layout, storage=durable, locks=store.locks)
    grp = kernel.GroupName("grp-a9-conflict-sup")
    create_group(
        root,
        grp,
        workers={
            _M1.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=4, state_epoch=1),
            _M2.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=4, state_epoch=1),
        },
        actor=_cli_actor(),
        store=store,
    )
    started = drain_group_worker(root, grp, _M1, terminate_running=False, actor=_cli_actor(), store=store)
    obl = obligations.read_obligation_item(started.obligation_id, ensure_durable=True)
    assert obl is not None

    def _step_then_supersede(cur: dict[str, object], _budget: kernel.WorkBudget) -> ObligationBusinessStepResult:
        # Another actor wins the CAS and marks the obligation SUPERSEDED before our commit_obligation_step runs.
        obligations.commit_obligation_step(
            CommitObligationStepRequest(
                expected_key=obl.key,
                tx_id=kernel.TxId("tx-a9-racer-superseded"),
                next_state="SUPERSEDED",
                next_phase="done",
                next_cursor=dict(cur),
                next_due_at=obl.due_at,
            ),
            actor=_cli_actor(),
        )
        return ObligationBusinessStepResult(status="progressed", next_phase="drain_worker", next_cursor=cur)

    # First verify real commit_obligation_step -> already_terminal returns non-completed ("intervention").
    status_term, steps_term, _ = _run_obligation_loop(
        store,
        durable,
        started.obligation_id,
        _step_then_supersede,
        actor=_cli_actor(),
        max_steps=4,
        noop_stale_stays_pending=True,
    )
    assert steps_term == 1
    assert status_term == "intervention"

    # Now verify the conflict/lost retry path on a FRESH PENDING obligation that gets SUPERSEDED by a racer!
    started2 = drain_group_worker(root, grp, _M2, terminate_running=False, actor=_cli_actor(), store=store)
    obl2 = obligations.read_obligation_item(started2.obligation_id, ensure_durable=True)
    assert obl2 is not None and obl2.state == "PENDING"
    orig_commit = ObligationStore.commit_obligation_step
    first_call = {"done": True}

    def _racer_supersedes_and_returns_conflict(
        self: ObligationStore, req: CommitObligationStepRequest, *args: object, **kwargs: object
    ) -> object:
        if first_call["done"]:
            first_call["done"] = False
            from types import SimpleNamespace

            orig_commit(
                self,
                CommitObligationStepRequest(
                    expected_key=obl2.key,
                    tx_id=kernel.TxId("tx-a9-conflict-racer-sup"),
                    next_state="SUPERSEDED",
                    next_phase="done",
                    next_cursor=dict(obl2.cursor),
                    next_due_at=obl2.due_at,
                ),
                actor=_cli_actor(),
            )
            return SimpleNamespace(status="conflict", record=None)
        return orig_commit(self, req, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(ObligationStore, "commit_obligation_step", _racer_supersedes_and_returns_conflict)
    status_conflict, steps_conflict, _ = _run_obligation_loop(
        store,
        durable,
        started2.obligation_id,
        lambda cur, _b: ObligationBusinessStepResult(status="progressed", next_phase="drain_worker", next_cursor=cur),
        actor=_cli_actor(),
        max_steps=4,
        noop_stale_stays_pending=True,
    )
    assert steps_conflict == 1
    assert status_conflict == "superseded"
