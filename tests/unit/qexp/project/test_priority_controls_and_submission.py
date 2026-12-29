"""Unit tests for Group priority controls, Task expedite_tasks, and sparse expedited submission."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp.kernel import (
    ConflictError,
    Digest,
    Epoch,
    ExpectedRevision,
    FailClosedError,
    GroupName,
    GroupPriority,
    Incarnation,
    Lane,
    MachineName,
    OperationId,
    PlacementMode,
    PrincipalKind,
    ProjectId,
    RuntimeId,
    TaskId,
    TaskPlacement,
    ValidationError,
    VerifiedActor,
    WorkBudget,
    WorkBudgetPolicy,
)
from qqtools.plugins.qexp.project.events import ProjectReasonCode, project_reason
from qqtools.plugins.qexp.project.group_cell import GroupObservationPolicy, compute_group_epoch_digest
from qqtools.plugins.qexp.project.store import ProjectStore
from qqtools.plugins.qexp.project.submission import (
    FinalizeSubmissionStepRequest,
    SubmissionItemInput,
    SubmissionRequest,
    _task_item_input_digest,
)
from qqtools.plugins.qexp.project.submission_pages import SubmissionTaskPlanItem, plan_item_spills
from qqtools.plugins.qexp.project.task_cell import TaskSpecRef
from qqtools.plugins.qexp.storage import DurableStore, canonical_json_digest

_PROJECT_ID = ProjectId("proj-priority-controls")
_MACHINE_A = MachineName("gpu-01")
_CLI_ACTOR = VerifiedActor.for_principal(PrincipalKind.CLI, machine_name=_MACHINE_A)
_RUNNER_ACTOR = VerifiedActor.for_principal(
    PrincipalKind.RUNNER,
    machine_name=_MACHINE_A,
    runtime_id=RuntimeId("a" * 64),
    executor_epoch=Epoch(1),
    registration_generation=Incarnation("b" * 32),
)
_TS = datetime(2026, 12, 29, 5, 0, 0, tzinfo=timezone.utc)


def _new_store(tmp_path: Path, name: str = "store") -> ProjectStore:
    store = ProjectStore(tmp_path / name / ".qexp", storage=DurableStore())
    store.initialize_project(actor=_CLI_ACTOR, project_id=_PROJECT_ID, updated_at=_TS)
    return store


def _submit_standalone(
    store: ProjectStore,
    *,
    expedited: bool = False,
    idem_key: str | None = None,
    command: tuple[str, ...] = ("echo", "hi"),
    extra_spec: dict[str, object] | None = None,
    placement: TaskPlacement | None = None,
) -> tuple[OperationId, TaskId]:
    req = SubmissionRequest(
        items=(
            SubmissionItemInput(
                command=command,
                working_directory="/tmp",
                lane=Lane.CPU,
                requested_cpus=1,
                placement=placement or TaskPlacement(mode=PlacementMode.MACHINES, machines=(_MACHINE_A,)),
                expedited=expedited,
                extra_spec=extra_spec or {},
            ),
        ),
        idempotency_key=idem_key,
    )
    prep = store.prepare_submission(req, actor=_CLI_ACTOR, updated_at=_TS)
    res = store.continue_submission(prep.operation_id, ExpectedRevision(prep.prepared_rev), actor=_CLI_ACTOR)
    assert res.status == "committed"
    return prep.operation_id, res.task_ids[0]


def test_group_create_and_update_config_priority(tmp_path: Path) -> None:
    store = _new_store(tmp_path)
    g_high = GroupName("grp-high")
    g_low = GroupName("grp-low")
    g_norm = GroupName("grp-norm")

    created_high = store.create_group(g_high, priority=GroupPriority.HIGH, actor=_CLI_ACTOR, updated_at=_TS)
    created_low = store.create_group(g_low, priority="low", actor=_CLI_ACTOR, updated_at=_TS)
    created_norm = store.create_group(g_norm, actor=_CLI_ACTOR, updated_at=_TS)

    assert created_high.priority is GroupPriority.HIGH
    assert created_low.priority is GroupPriority.LOW
    assert created_norm.priority is GroupPriority.NORMAL

    with pytest.raises(ValidationError, match="priority"):
        store.create_group(GroupName("grp-bad"), priority="urgent", actor=_CLI_ACTOR, updated_at=_TS)

    with pytest.raises(ValidationError, match="observation_policy or priority"):
        store.update_group_config(g_high, actor=_CLI_ACTOR, updated_at=_TS)

    with pytest.raises(ValidationError, match="priority"):
        store.update_group_config(g_high, priority="urgent", actor=_CLI_ACTOR, updated_at=_TS)

    # Set observation policy first; priority must remain HIGH.
    pol = GroupObservationPolicy(live_progress_mode="on", source="configured")
    after_pol = store.update_group_config(g_high, observation_policy=pol, actor=_CLI_ACTOR, updated_at=_TS)
    assert after_pol.priority is GroupPriority.HIGH
    assert after_pol.observation_policy == pol

    # Update only priority; observation policy preserved, epochs untouched.
    after_prio = store.update_group_config(g_high, priority=GroupPriority.LOW, actor=_CLI_ACTOR, updated_at=_TS)
    assert after_prio.priority is GroupPriority.LOW
    assert after_prio.observation_policy == pol
    assert after_prio.dispatch_epoch == after_pol.dispatch_epoch
    assert after_prio.worker_set_epoch == after_pol.worker_set_epoch
    assert after_prio.rev is not None and after_pol.rev is not None
    assert after_prio.rev.value == after_pol.rev.value + 1

    # No-op repeat does not advance rev.
    noop = store.update_group_config(g_high, priority="low", actor=_CLI_ACTOR, updated_at=_TS)
    assert noop.rev == after_prio.rev


def test_expedite_tasks_lifecycle_and_guards(tmp_path: Path) -> None:
    store = _new_store(tmp_path)
    _, tid = _submit_standalone(store, expedited=False, idem_key="exp-target")
    before = store.reader.read_task(tid, ensure_durable=True)
    assert before is not None and before.rev is not None
    assert before.scheduling.expedited is False

    # Pause first so we confirm expedite preserves paused + queue_rank + placement.
    store.pause_tasks((tid,), actor=_CLI_ACTOR, updated_at=_TS)
    paused = store.reader.read_task(tid, ensure_durable=True)
    assert paused is not None and paused.rev is not None and paused.scheduling.paused is True

    # Strict bool validation.
    with pytest.raises(ValidationError):
        store.expedite_tasks((tid,), expedited=1, actor=_CLI_ACTOR, updated_at=_TS)  # type: ignore[arg-type]

    # Set expedited=True.
    env_on = store.expedite_tasks((tid,), expedited=True, actor=_CLI_ACTOR, updated_at=_TS)
    assert env_on.items[0].status == "updated"
    assert env_on.items[0].previous_expedited is False
    assert env_on.items[0].expedited is True
    on_task = store.reader.read_task(tid, ensure_durable=True)
    assert on_task is not None and on_task.rev is not None
    assert on_task.scheduling.expedited is True
    assert on_task.scheduling.paused is True
    assert on_task.scheduling.queue_rank == paused.scheduling.queue_rank
    assert on_task.placement == paused.placement
    assert on_task.scheduling.ready_generation == paused.scheduling.ready_generation + 1

    # Idempotent repeat returns unchanged (no rev / ready_generation bump).
    env_idem = store.expedite_tasks((tid,), expedited=True, actor=_CLI_ACTOR, updated_at=_TS)
    assert env_idem.items[0].status == "unchanged"
    idem_task = store.reader.read_task(tid, ensure_durable=True)
    assert idem_task is not None
    assert idem_task.rev == on_task.rev
    assert idem_task.scheduling.ready_generation == on_task.scheduling.ready_generation

    # Expected rev mismatch rejects.
    env_drift = store.expedite_tasks(
        (tid,),
        expedited=False,
        expected_revs={tid: on_task.rev.value - 1},
        actor=_CLI_ACTOR,
        updated_at=_TS,
    )
    assert env_drift.items[0].status == "rejected"

    # Clear expedited=False.
    env_off = store.expedite_tasks((tid,), expedited=False, actor=_CLI_ACTOR, updated_at=_TS)
    assert env_off.items[0].status == "updated"
    assert env_off.items[0].previous_expedited is True
    assert env_off.items[0].expedited is False

    # Missing task rejects.
    missing_tid = TaskId.from_entropy((9999).to_bytes(8, "big"))
    env_missing = store.expedite_tasks((missing_tid,), expedited=True, actor=_CLI_ACTOR, updated_at=_TS)
    assert env_missing.items[0].status == "rejected"


def test_expedite_tasks_rejects_uncommitted_prepared_draft_even_when_target_false(tmp_path: Path) -> None:
    store = _new_store(tmp_path)
    req = SubmissionRequest(
        items=(
            SubmissionItemInput(
                command=("echo", "draft"),
                working_directory="/tmp",
                lane=Lane.CPU,
                requested_cpus=1,
                placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(_MACHINE_A,)),
                expedited=False,
            ),
        ),
        idempotency_key="draft-sub",
    )
    prep = store.prepare_submission(req, actor=_CLI_ACTOR, updated_at=_TS)
    draft_tid = next(store._submission_pages.iter_plan_items(prep.operation_id)).task_id

    def _boom(name: str) -> None:
        if name == "before_manifest_commit":
            raise RuntimeError("failpoint:before_manifest_commit")

    with pytest.raises(RuntimeError, match="failpoint:before_manifest_commit"):
        store._services().submission_service.continue_submission(
            prep.operation_id,
            ExpectedRevision(prep.prepared_rev),
            actor=_CLI_ACTOR,
            failpoint=_boom,
        )

    manifest = store._submission_pages.read_manifest(prep.operation_id, ensure_durable=True)
    assert manifest is not None and manifest.state == "PREPARED"

    # Target expedited=False matches default False, MUST still reject as submission_uncommitted.
    env = store.expedite_tasks((draft_tid,), expedited=False, actor=_CLI_ACTOR, updated_at=_TS)
    assert env.items[0].status == "rejected"
    assert env.items[0].detail == "submission_uncommitted"


def test_submission_expedited_sparse_encoding_digests_and_spill(tmp_path: Path) -> None:
    store = _new_store(tmp_path)

    # 1) Legacy plan item JSON without "expedited" decodes as False; unknown keys fail closed.
    spec = TaskSpecRef(
        lane=Lane.CPU,
        requested_gpus=0,
        requested_cpus=1,
        working_directory="/tmp",
        spec_digest=Digest("c" * 64),
        inline_spec={"command": ["echo", "legacy"]},
    )
    tid_legacy = TaskId.from_entropy((42).to_bytes(8, "big"))
    legacy_dict = {
        "task_id": tid_legacy.value,
        "name": "legacy-task",
        "group_seq_offset": None,
        "placement": {"mode": "machines", "machines": [_MACHINE_A.value]},
        "spec_ref": spec.to_dict(),
        "depends_on_task_ids": [],
        "depends_on_blob_ref": None,
        "rank_offset": 0,
    }
    decoded = SubmissionTaskPlanItem.from_dict(legacy_dict)
    assert decoded.expedited is False
    assert "expedited" not in decoded.to_dict()

    with pytest.raises(FailClosedError):
        SubmissionTaskPlanItem.from_dict({**legacy_dict, "unexpected": True})

    # 2) Non-expedited submission omits "expedited" from persisted page JSON and matches pre-upgrade tx digest.
    op_norm, tid_norm = _submit_standalone(store, expedited=False, idem_key="sparse-normal", command=("echo", "norm"))
    page_norm = json.loads((store.layout.submission_dir(op_norm) / "pages" / "p000000.json").read_text())
    assert "expedited" not in page_norm["items"][0]
    norm_task = store.reader.read_task(tid_norm, ensure_durable=True)
    assert norm_task is not None and norm_task.scheduling.expedited is False

    expected_legacy_tx_digest = Digest(
        canonical_json_digest(
            {
                "op_id": op_norm.value,
                "task_id": decoded.task_id.value,
                "name": decoded.name,
                "queue_rank": 1,
                "group_seq": None,
                "spec_digest": decoded.spec_ref.spec_digest.value,
                "depends_on_task_ids": [],
                "depends_on_blob_ref": None,
            }
        )
    )
    assert _task_item_input_digest(op_norm, decoded, 1, None) == expected_legacy_tx_digest

    # 3) Expedited submission emits "expedited": True in page JSON and materializes TaskSchedulingState.expedited=True.
    op_exp, tid_exp = _submit_standalone(store, expedited=True, idem_key="sparse-exp", command=("echo", "exp"))
    page_exp = json.loads((store.layout.submission_dir(op_exp) / "pages" / "p000000.json").read_text())
    assert page_exp["items"][0]["expedited"] is True
    exp_task = store.reader.read_task(tid_exp, ensure_durable=True)
    assert exp_task is not None and exp_task.scheduling.expedited is True

    # 4) Forced-spill path preserves expedited=True.
    spilled = plan_item_spills(
        task_id=tid_legacy,
        name="spilled-exp",
        group_seq_offset=None,
        placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(_MACHINE_A,)),
        spec_ref=spec,
        expedited=True,
        max_single_item_bytes=0,
    )
    assert spilled.plan_item.expedited is True
    assert spilled.plan_item.to_dict()["expedited"] is True
    assert spilled.plan_item.spec_ref.blob_ref is not None

    # 5) Same idempotency_key with different expedited raises ConflictError.
    with pytest.raises(ConflictError):
        store.prepare_submission(
            SubmissionRequest(
                items=(
                    SubmissionItemInput(
                        command=("echo", "norm"),
                        working_directory="/tmp",
                        lane=Lane.CPU,
                        requested_cpus=1,
                        placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(_MACHINE_A,)),
                        expedited=True,
                    ),
                ),
                idempotency_key="sparse-normal",
            ),
            actor=_CLI_ACTOR,
            updated_at=_TS,
        )

    # 6) Finalizer recovery after deleting a committed expedited task restores expedited=True.
    shutil.rmtree(store.layout.task_dir(tid_exp))
    assert store.reader.read_task(tid_exp, ensure_durable=True) is None
    fin = store._services().submission_service.finalize_submission_step(
        FinalizeSubmissionStepRequest(operation_id=op_exp),
        budget=WorkBudget(
            WorkBudgetPolicy(items_limit=64, operations_limit=256, bytes_limit=4_000_000), clock_ns=lambda: 0
        ),
        actor=_CLI_ACTOR,
    )
    assert fin.status == "completed"
    recovered = store.reader.read_task(tid_exp, ensure_durable=True)
    assert recovered is not None and recovered.scheduling.expedited is True


def test_group_priority_preserved_across_submission_commit_and_abort(tmp_path: Path) -> None:
    store = _new_store(tmp_path)
    grp = GroupName("grp-prio-sub")
    store.create_group(grp, priority=GroupPriority.HIGH, actor=_CLI_ACTOR, updated_at=_TS)

    # PREPARED -> COMMITTED preserves priority=HIGH and valid group_epoch_digest.
    prep_commit = store.prepare_submission(
        SubmissionRequest(
            items=(
                SubmissionItemInput(
                    command=("echo", "g1"),
                    working_directory="/tmp",
                    lane=Lane.CPU,
                    requested_cpus=1,
                    expedited=True,
                ),
            ),
            target_group=grp,
            idempotency_key="grp-commit",
        ),
        actor=_CLI_ACTOR,
        updated_at=_TS,
    )
    res_commit = store.continue_submission(
        prep_commit.operation_id, ExpectedRevision(prep_commit.prepared_rev), actor=_CLI_ACTOR
    )
    assert res_commit.status == "committed"
    g_after_commit = store.reader.read_group(grp, ensure_durable=True)
    assert g_after_commit is not None and g_after_commit.priority is GroupPriority.HIGH
    assert g_after_commit.group_epoch_digest == compute_group_epoch_digest(
        group_name=grp,
        dispatch_state=g_after_commit.dispatch_state,
        dispatch_epoch=g_after_commit.dispatch_epoch,
        worker_set_epoch=g_after_commit.worker_set_epoch,
        worker_set=g_after_commit.worker_set,
        cancellation_barriers=g_after_commit.cancellation_barriers,
        priority=g_after_commit.priority,
    )

    # Change priority while a submission is PREPARED, then ABORT: new priority must survive.
    prep_abort = store.prepare_submission(
        SubmissionRequest(
            items=(
                SubmissionItemInput(
                    command=("echo", "g2"),
                    working_directory="/tmp",
                    lane=Lane.CPU,
                    requested_cpus=1,
                ),
            ),
            target_group=grp,
            idempotency_key="grp-abort",
        ),
        actor=_CLI_ACTOR,
        updated_at=_TS,
    )

    def _fail_after_pending(name: str) -> None:
        if name == "after_group_pending":
            raise RuntimeError("failpoint:after_group_pending")

    with pytest.raises(RuntimeError, match="failpoint:after_group_pending"):
        store._services().submission_service.continue_submission(
            prep_abort.operation_id,
            ExpectedRevision(prep_abort.prepared_rev),
            actor=_CLI_ACTOR,
            failpoint=_fail_after_pending,
        )

    store.update_group_config(grp, priority=GroupPriority.LOW, actor=_CLI_ACTOR, updated_at=_TS)
    abort_res = store.abort_submission(
        prep_abort.operation_id,
        ExpectedRevision(prep_abort.prepared_rev),
        reason=project_reason(ProjectReasonCode.VALIDATION_FAILED),
        actor=_CLI_ACTOR,
    )
    assert abort_res.status == "aborted"
    g_after_abort = store.reader.read_group(grp, ensure_durable=True)
    assert g_after_abort is not None and g_after_abort.priority is GroupPriority.LOW
    assert g_after_abort.pending_submission is None
    assert g_after_abort.group_epoch_digest == compute_group_epoch_digest(
        group_name=grp,
        dispatch_state=g_after_abort.dispatch_state,
        dispatch_epoch=g_after_abort.dispatch_epoch,
        worker_set_epoch=g_after_abort.worker_set_epoch,
        worker_set=g_after_abort.worker_set,
        cancellation_barriers=g_after_abort.cancellation_barriers,
        priority=g_after_abort.priority,
    )


def test_retry_task_preserves_expedited(tmp_path: Path) -> None:
    from dataclasses import replace

    from qqtools.plugins.qexp.kernel import (
        AcquisitionId,
        AttemptId,
        BootId,
        FencingToken,
        HostId,
        LaunchClaimant,
        LaunchId,
        Nonce,
    )
    from qqtools.plugins.qexp.project.execution_lifecycle import (
        _build_attempt_archive_payload,
        _build_claim_archive_payload,
    )
    from qqtools.plugins.qexp.project.locks import LockSpec
    from qqtools.plugins.qexp.project.task_cell import TaskActiveClaim, TaskArchiveRef, TaskCurrentAttempt

    store = _new_store(tmp_path)
    _, tid = _submit_standalone(store, expedited=True, idem_key="retry-exp")
    task = store.reader.read_task(tid, ensure_durable=True)
    assert task is not None and task.rev is not None and task.scheduling.expedited is True

    att_id = AttemptId(tid, 1)
    token = FencingToken(1)
    lch_id = LaunchId("lch_1")
    assert _RUNNER_ACTOR.runtime_id is not None
    claimant = LaunchClaimant(
        runtime_id=_RUNNER_ACTOR.runtime_id,
        project_id=_PROJECT_ID,
        binding_gen=Incarnation("b" * 32),
        acquisition_id=AcquisitionId("acq_retry_exp_001"),
        attempt_id=att_id,
        fencing_token=token,
        launch_id=lch_id,
        runner_nonce=Nonce("c" * 32),
        host_id=HostId("host-gpu-01"),
        boot_id=BootId("12345678-1234-5678-1234-567812345678"),
        pid_ns=4026531836,
        wrapper_pid=12345,
        wrapper_start_ticks=67890,
    )
    from qqtools.plugins.qexp.kernel import AuthorityMode

    claim = TaskActiveClaim(
        attempt_id=att_id,
        attempt_number=1,
        fencing_token=token,
        machine_name=_MACHINE_A,
        runtime_id=_RUNNER_ACTOR.runtime_id,
        registration_generation=Incarnation("b" * 32),
        acquisition_id=AcquisitionId("acq_retry_exp_001"),
        assigned_gpus=(),
        assigned_cpus=1,
        authority_mode=AuthorityMode.BOUNDED_LEASE,
    )
    attempt = TaskCurrentAttempt(
        attempt_id=att_id,
        attempt_number=1,
        phase="running",
        launch_id=lch_id,
        launch_consumed=True,
        launch_claimant=claimant,
        process_identity=None,
        timestamps={"claimed_at": "2026-12-29T05:00:00Z"},
    )
    from qqtools.plugins.qexp.kernel import TxId

    fail_tx = TxId("tx-fail-setup-001")
    att_payload = _build_attempt_archive_payload(
        task,
        attempt_id=att_id,
        attempt_number=1,
        phase="failed",
        tx_id=fail_tx,
        archived_at="2026-12-29T05:01:00Z",
        final=True,
        claim=claim,
        attempt=attempt,
        reason="exit_nonzero",
        exit_code=1,
    )
    clm_payload = _build_claim_archive_payload(
        task,
        claim,
        tx_id=fail_tx,
        archived_at="2026-12-29T05:01:00Z",
        reason="terminal_failed",
        launch_consumed=True,
        extra={"terminal_phase": "failed"},
    )
    cell = store._task_store.cell(tid)
    with store._locks.acquire_specs((LockSpec(store._locks.task_key(tid), mode="exclusive"),)):
        archive_ref: TaskArchiveRef = store._task_store.write_archive_pair(
            tid,
            1,
            token,
            fail_tx,
            att_payload,
            clm_payload,
        )
        failed_agg = replace(
            task,
            phase="failed",
            phase_changed_at="2026-12-29T05:01:00Z",
            updated_at="2026-12-29T05:01:00Z",
            next_attempt_number=2,
            last_archive_ref=archive_ref,
        )
        cell.cas_publish(
            task.rev.value,
            failed_agg.to_payload(),
            tx_id=fail_tx.value,
            commit_nonce="d" * 32,
            causal_chain_verifier=store._task_store.build_causal_chain_verifier(tid),
            expected_incarnation=task.cell_incarnation.value if task.cell_incarnation else None,
        )
    retried = store.retry_task(tid, actor=_CLI_ACTOR, updated_at=_TS)
    assert retried.phase == "queued"
    assert retried.scheduling.expedited is True
