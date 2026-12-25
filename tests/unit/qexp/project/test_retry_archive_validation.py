"""Regression tests for P32/R78 failed-only winning archive pair validation on retry."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.app.commands.models import FrozenTaskTarget
from qqtools.plugins.qexp.app.commands.task_ops import _freeze_task, retry_tasks
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AttemptId,
    AuthorityMode,
    BootId,
    ConflictError,
    Digest,
    ExpectedRevision,
    FailClosedError,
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
    PlacementMode,
    PrincipalKind,
    ProjectId,
    Revision,
    RuntimeId,
    TaskId,
    TaskPlacement,
    TxId,
    ValidationError,
    VerifiedActor,
)
from qqtools.plugins.qexp.project.execution_claim import ExecutionClaimService
from qqtools.plugins.qexp.project.execution_lifecycle import (
    ExecutionLifecycleService,
    _build_attempt_archive_payload,
    _build_claim_archive_payload,
)
from qqtools.plugins.qexp.project.format import initialize_shared_root
from qqtools.plugins.qexp.project.group_cell import GroupObservationPolicy, GroupWorkerEntry
from qqtools.plugins.qexp.project.layout import ProjectLayout
from qqtools.plugins.qexp.project.locks import ProjectLockManager
from qqtools.plugins.qexp.project.store import ProjectStore
from qqtools.plugins.qexp.project.task_cell import (
    TaskActiveClaim,
    TaskActor,
    TaskAggregate,
    TaskArchiveRef,
    TaskCellStore,
    TaskControlState,
    TaskCurrentAttempt,
    TaskSchedulingState,
    TaskSpecRef,
    resolve_archive_terminal_phase,
)
from qqtools.plugins.qexp.project.tx import ProjectTx
from qqtools.plugins.qexp.storage import DurableStore, StagingArea, canonical_json_digest

_BOOT_ID = BootId("12345678-1234-5678-1234-567812345678")
_HOST_ID = HostId("host-gpu-01")

_T0 = datetime(2026, 12, 24, 12, 0, 0, tzinfo=timezone.utc)
_PROJECT_ID = ProjectId("proj-retry-archive")
_MACHINE = MachineName("gpu-01")
_RUNTIME_ID = RuntimeId("a" * 64)
_INC = Incarnation("b" * 32)
_GROUP = GroupName("exp-a")

_CLI_ACTOR = VerifiedActor.for_principal(PrincipalKind.CLI, machine_name=_MACHINE)


def _ts(offset_sec: int = 0) -> str:
    return (_T0 + timedelta(seconds=offset_sec)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _task_id(idx: int) -> TaskId:
    return TaskId(f"{idx:012d}")


def _setup(tmp_path: Path) -> tuple[ProjectLayout, DurableStore, TaskCellStore, ExecutionLifecycleService]:
    root = tmp_path / ".qexp"
    store = DurableStore()
    identity = initialize_shared_root(root, storage=store, project_id=_PROJECT_ID, created_at=_T0)
    layout = ProjectLayout(identity.canonical_shared_root)
    locks = ProjectLockManager(layout)
    tasks = TaskCellStore(layout, storage=store, locks=locks)
    lifecycle = ExecutionLifecycleService(
        layout,
        project_id=_PROJECT_ID,
        storage=store,
        locks=locks,
        task_store=tasks,
        require_class_a_for_multiwriter=False,
    )
    return layout, store, tasks, lifecycle


def _make_claimant(task_id: TaskId, attempt_number: int, token: int, launch_id: LaunchId) -> LaunchClaimant:
    return LaunchClaimant(
        runtime_id=_RUNTIME_ID,
        project_id=_PROJECT_ID,
        binding_gen=_INC,
        acquisition_id=AcquisitionId(f"acq_{attempt_number}"),
        attempt_id=AttemptId(task_id, attempt_number),
        fencing_token=FencingToken(token),
        launch_id=launch_id,
        runner_nonce=Nonce(f"{attempt_number:032x}"),
        host_id=_HOST_ID,
        boot_id=_BOOT_ID,
        pid_ns=4026531836,
        wrapper_pid=1000 + attempt_number,
        wrapper_start_ticks=5000 + attempt_number,
    )


def _ordinary_failed_payloads(
    agg: TaskAggregate,
    *,
    attempt_id: AttemptId,
    attempt_number: int,
    fencing_token: FencingToken,
    tx_id: TxId,
    phase: str = "failed",
    final: bool = False,
    claim_overrides: dict[str, Any] | None = None,
    attempt_overrides: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    claim = TaskActiveClaim(
        attempt_id=attempt_id,
        attempt_number=attempt_number,
        fencing_token=fencing_token,
        machine_name=_MACHINE,
        runtime_id=_RUNTIME_ID,
        registration_generation=_INC,
        acquisition_id=AcquisitionId(f"acq_{attempt_number}"),
        assigned_gpus=(0,),
        assigned_cpus=4,
        authority_mode=AuthorityMode.HOLDER_BOUND,
    )
    attempt = TaskCurrentAttempt(
        attempt_id=attempt_id,
        attempt_number=attempt_number,
        phase="running",
        launch_id=LaunchId(f"lch_{attempt_number}"),
        launch_consumed=True,
        launch_claimant=_make_claimant(
            agg.task_id, attempt_number, fencing_token.value, LaunchId(f"lch_{attempt_number}")
        ),
        process_identity=None,
        timestamps={"claimed_at": _ts(0)},
    )
    att_payload = _build_attempt_archive_payload(
        agg,
        attempt_id=attempt_id,
        attempt_number=attempt_number,
        phase=phase,
        tx_id=tx_id,
        archived_at=_ts(1),
        final=final,
        claim=claim,
        attempt=attempt,
        reason="exit_nonzero",
        exit_code=1,
    )
    clm_payload = _build_claim_archive_payload(
        agg,
        claim,
        tx_id=tx_id,
        archived_at=_ts(1),
        reason="terminal_failed",
        launch_consumed=True,
        extra={"terminal_phase": phase},
    )
    if attempt_overrides:
        att_payload.update(attempt_overrides)
    if claim_overrides:
        clm_payload.update(claim_overrides)
    return att_payload, clm_payload


def _unconsumed_failed_payloads(
    task_id: TaskId,
    *,
    attempt_id: AttemptId,
    attempt_number: int,
    fencing_token: FencingToken,
    tx_id: TxId,
    terminal_phase: str = "failed",
    claim_overrides: dict[str, Any] | None = None,
    attempt_overrides: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    clm_payload: dict[str, Any] = {
        "task_id": task_id.value,
        "attempt_id": attempt_id.value,
        "fencing_token": fencing_token.value,
        "machine_name": _MACHINE.value,
        "runtime_id": _RUNTIME_ID.value,
        "registration_generation": _INC.value,
        "acquisition_id": f"acq_{attempt_number}",
        "assigned_gpus": [0],
        "assigned_cpus": 4,
        "authority_mode": "class_a",
        "launch_consumed": False,
        "launch_was_unconsumed": True,
        "closed_tx_id": tx_id.value,
        "closed_at": _ts(1),
        "reason": "unconsumed_close",
    }
    att_payload: dict[str, Any] = {
        "task_id": task_id.value,
        "attempt_id": attempt_id.value,
        "attempt_number": attempt_number,
        "fencing_token": fencing_token.value,
        "launch_id": f"lch_{attempt_number}",
        "launch_consumed": False,
        "launch_was_unconsumed": True,
        "terminal_phase": terminal_phase,
        "closed_tx_id": tx_id.value,
        "closed_at": _ts(1),
        "reason": "unconsumed_close",
        "timestamps": {"claimed_at": _ts(0)},
    }
    if attempt_overrides:
        att_payload.update(attempt_overrides)
    if claim_overrides:
        clm_payload.update(claim_overrides)
    return att_payload, clm_payload


def _seed_failed_task(
    tasks: TaskCellStore,
    task_id: TaskId,
    *,
    attempt_id: AttemptId | None = None,
    attempt_number: int = 1,
    next_attempt_number: int = 2,
    fencing_token: int = 1,
    group_name: GroupName | None = None,
    archive_mode: str = "ordinary",
    archive_phase: str = "failed",
    archive_final: bool = False,
    with_archive_ref: bool = True,
    claim_overrides: dict[str, Any] | None = None,
    attempt_overrides: dict[str, Any] | None = None,
    tx_id: TxId | None = None,
) -> tuple[TaskAggregate, AttemptId]:
    resolved_aid = attempt_id or AttemptId(task_id, attempt_number)
    resolved_tx = tx_id or TxId(f"term_{task_id.value}_{attempt_number}")
    ftok = FencingToken(fencing_token)
    placement = (
        TaskPlacement(PlacementMode.GROUP, ())
        if group_name is not None
        else TaskPlacement(PlacementMode.MACHINES, (_MACHINE,))
    )
    base_agg = TaskAggregate(
        task_id=task_id,
        name="retry-test",
        created_at=_ts(0),
        updated_at=_ts(1),
        phase="failed",
        phase_reason="failed",
        phase_changed_at=_ts(1),
        spec_ref=TaskSpecRef(
            lane=Lane.GPU,
            requested_gpus=1,
            requested_cpus=None,
            working_directory="/workspace/exp",
            spec_digest=Digest(canonical_json_digest({"task_id": task_id.value})),
            inline_spec={"command": ["echo", "hi"]},
        ),
        placement=placement,
        scheduling=TaskSchedulingState(queue_rank=10, ready_generation=1),
        actor=TaskActor.from_verified(_CLI_ACTOR),
        submission_op_id=OperationId("sub-001"),
        group_name=group_name,
        group_seq=1 if group_name is not None else None,
        control=TaskControlState(cancellation_requested_at=_ts(0), terminate_running=True),
        fencing_epoch=fencing_token + 1,
        next_attempt_number=next_attempt_number,
        active_claim=None,
        current_attempt=None,
        last_archive_ref=None,
    )
    archive_ref: TaskArchiveRef | None = None
    if with_archive_ref:
        if archive_mode == "ordinary":
            att_payload, clm_payload = _ordinary_failed_payloads(
                base_agg,
                attempt_id=resolved_aid,
                attempt_number=attempt_number,
                fencing_token=ftok,
                tx_id=resolved_tx,
                phase=archive_phase,
                final=archive_final,
                claim_overrides=claim_overrides,
                attempt_overrides=attempt_overrides,
            )
        elif archive_mode == "close_unconsumed":
            att_payload, clm_payload = _unconsumed_failed_payloads(
                task_id,
                attempt_id=resolved_aid,
                attempt_number=attempt_number,
                fencing_token=ftok,
                tx_id=resolved_tx,
                terminal_phase=archive_phase,
                claim_overrides=claim_overrides,
                attempt_overrides=attempt_overrides,
            )
        else:
            raise AssertionError(f"Unknown archive_mode: {archive_mode}")
        archive_ref = tasks.write_archive_pair(
            task_id,
            attempt_number,
            ftok,
            resolved_tx,
            att_payload,
            clm_payload,
        )
    agg = TaskAggregate(
        **{
            **{f: getattr(base_agg, f) for f in base_agg.__dataclass_fields__ if f != "last_archive_ref"},
            "last_archive_ref": archive_ref,
        }
    )
    tx_for_seed = ProjectTx(
        tasks._layout,
        project_id=_PROJECT_ID,
        storage=tasks._storage,
        locks=tasks._locks,
        require_class_a_for_multiwriter=False,
    )
    res = tasks.publish_task_via_tx(
        tx_for_seed,
        task_id,
        expected_rev=ExpectedRevision(Revision(0)),
        tx_id=TxId(f"seed_{task_id.value}"),
        build_update=lambda _cur: (agg, lambda: None, ()),
        actor=_CLI_ACTOR,
        updated_at=_ts(1),
        commit_nonce=f"nonce_{task_id.value}",
    )
    assert res.outcome == "won" and res.task is not None
    return res.task, resolved_aid


def test_resolve_archive_terminal_phase_variants() -> None:
    assert resolve_archive_terminal_phase({"phase": "failed", "tx_id": "t1", "archived_at": _ts(0)}) == "failed"
    assert (
        resolve_archive_terminal_phase({"terminal_phase": "failed", "closed_tx_id": "t1", "closed_at": _ts(0)})
        == "failed"
    )
    assert resolve_archive_terminal_phase({"phase": "failed"}) is None
    assert resolve_archive_terminal_phase({"terminal_phase": "failed"}) is None
    assert (
        resolve_archive_terminal_phase(
            {
                "phase": "failed",
                "tx_id": "t1",
                "archived_at": _ts(0),
                "terminal_phase": "cancelled",
            }
        )
        is None
    )
    assert (
        resolve_archive_terminal_phase(
            {
                "terminal_phase": "failed",
                "closed_tx_id": "t1",
                "closed_at": _ts(0),
                "tx_id": "t2",
            }
        )
        is None
    )


def test_retry_accepts_ordinary_non_final_failed_archive(tmp_path: Path) -> None:
    _layout, _store, tasks, lifecycle = _setup(tmp_path)
    tid = _task_id(1)
    seeded, aid = _seed_failed_task(tasks, tid, archive_mode="ordinary", archive_final=False)

    retried = lifecycle.retry_task(
        tid,
        actor=_CLI_ACTOR,
        expected_rev=ExpectedRevision(seeded.rev),
        expected_phase="failed",
        expected_failed_attempt_id=aid,
        tx_id=TxId("retry-ordinary"),
        updated_at=_ts(2),
    )
    assert retried.phase == "queued"
    assert retried.control.cancellation_requested_at is None
    assert retried.control.terminate_running is False


def test_retry_accepts_close_unconsumed_failed_archive(tmp_path: Path) -> None:
    _layout, _store, tasks, lifecycle = _setup(tmp_path)
    tid = _task_id(2)
    seeded, aid = _seed_failed_task(tasks, tid, archive_mode="close_unconsumed", archive_phase="failed")

    retried = lifecycle.retry_task(
        tid,
        actor=_CLI_ACTOR,
        expected_rev=ExpectedRevision(seeded.rev),
        expected_phase="failed",
        expected_failed_attempt_id=aid,
        tx_id=TxId("retry-unconsumed"),
        updated_at=_ts(2),
    )
    assert retried.phase == "queued"


def test_retry_rejects_missing_last_archive_ref(tmp_path: Path) -> None:
    _layout, _store, tasks, lifecycle = _setup(tmp_path)
    tid = _task_id(3)
    _seed_failed_task(tasks, tid, with_archive_ref=False)

    with pytest.raises(FailClosedError, match="no winning last_archive_ref"):
        lifecycle.retry_task(tid, actor=_CLI_ACTOR, tx_id=TxId("retry-missing-ref"), updated_at=_ts(2))


def test_retry_rejects_missing_archive_files(tmp_path: Path) -> None:
    layout, _store, tasks, lifecycle = _setup(tmp_path)
    tid = _task_id(4)
    seeded, _aid = _seed_failed_task(tasks, tid)
    assert seeded.last_archive_ref is not None
    os.unlink(layout.shared_root / seeded.last_archive_ref.attempt_ref)

    with pytest.raises(FailClosedError) as exc_info:
        lifecycle.retry_task(tid, actor=_CLI_ACTOR, tx_id=TxId("retry-missing-att"), updated_at=_ts(2))
    assert exc_info.value.code == "archive_pair_missing"


def test_retry_rejects_digest_mismatch(tmp_path: Path) -> None:
    layout, _store, tasks, lifecycle = _setup(tmp_path)
    tid = _task_id(5)
    seeded, _aid = _seed_failed_task(tasks, tid)
    assert seeded.last_archive_ref is not None
    att_path = layout.shared_root / seeded.last_archive_ref.attempt_ref
    data = json.loads(att_path.read_text(encoding="utf-8"))
    data["reason"] = "tampered"
    att_path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(FailClosedError) as exc_info:
        lifecycle.retry_task(tid, actor=_CLI_ACTOR, tx_id=TxId("retry-tampered"), updated_at=_ts(2))
    assert exc_info.value.code == "archive_ref_digest_mismatch"


def test_retry_rejects_corrupt_archive_json(tmp_path: Path) -> None:
    layout, _store, tasks, lifecycle = _setup(tmp_path)
    tid = _task_id(6)
    seeded, _aid = _seed_failed_task(tasks, tid)
    assert seeded.last_archive_ref is not None
    clm_path = layout.shared_root / seeded.last_archive_ref.claim_ref
    clm_path.write_text("{not-json", encoding="utf-8")

    with pytest.raises(FailClosedError) as exc_info:
        lifecycle.retry_task(tid, actor=_CLI_ACTOR, tx_id=TxId("retry-corrupt"), updated_at=_ts(2))
    assert exc_info.value.code == "archive_pair_corrupt"


def test_retry_rejects_symlink_archive_ref(tmp_path: Path) -> None:
    layout, _store, tasks, lifecycle = _setup(tmp_path)
    tid = _task_id(7)
    seeded, _aid = _seed_failed_task(tasks, tid)
    assert seeded.last_archive_ref is not None
    att_path = layout.shared_root / seeded.last_archive_ref.attempt_ref
    outside = tmp_path / "outside.json"
    outside.write_bytes(att_path.read_bytes())
    att_path.unlink()
    att_path.symlink_to(outside)

    with pytest.raises(FailClosedError) as exc_info:
        lifecycle.retry_task(tid, actor=_CLI_ACTOR, tx_id=TxId("retry-symlink"), updated_at=_ts(2))
    assert exc_info.value.code == "archive_ref_unsafe"


def test_task_archive_ref_rejects_traversal() -> None:
    dummy_digest = Digest(canonical_json_digest({"a": 1}))
    with pytest.raises(ValidationError) as exc_info:
        TaskArchiveRef(attempt_ref="../escape.json", claim_ref="claims/archive/x/1.json", digest=dummy_digest)
    assert exc_info.value.code == "invalid_attempt_ref"


def test_retry_rejects_mismatched_claim_attempt_pair(tmp_path: Path) -> None:
    _layout, _store, tasks, lifecycle = _setup(tmp_path)
    tid = _task_id(8)
    _seed_failed_task(tasks, tid, claim_overrides={"fencing_token": 999})

    with pytest.raises(FailClosedError) as exc_info:
        lifecycle.retry_task(tid, actor=_CLI_ACTOR, tx_id=TxId("retry-mismatch"), updated_at=_ts(2))
    assert exc_info.value.code == "archive_pair_mismatch"


@pytest.mark.parametrize("archive_mode", ["ordinary", "close_unconsumed"])
@pytest.mark.parametrize("bad_phase", ["succeeded", "cancelled"])
def test_retry_rejects_non_failed_archive_phase(tmp_path: Path, archive_mode: str, bad_phase: str) -> None:
    _layout, _store, tasks, lifecycle = _setup(tmp_path)
    tid = _task_id(9)
    _seed_failed_task(tasks, tid, archive_mode=archive_mode, archive_phase=bad_phase)

    with pytest.raises(FailClosedError) as exc_info:
        lifecycle.retry_task(tid, actor=_CLI_ACTOR, tx_id=TxId("retry-bad-phase"), updated_at=_ts(2))
    assert exc_info.value.code == "archive_phase_not_failed"


def test_retry_rejects_stale_historical_attempt_number(tmp_path: Path) -> None:
    _layout, _store, tasks, lifecycle = _setup(tmp_path)
    tid = _task_id(10)
    # Task has moved on to next_attempt_number=4, but last_archive_ref still points at attempt 1.
    _seed_failed_task(tasks, tid, attempt_number=1, next_attempt_number=4)

    with pytest.raises(FailClosedError) as exc_info:
        lifecycle.retry_task(tid, actor=_CLI_ACTOR, tx_id=TxId("retry-stale-num"), updated_at=_ts(2))
    assert exc_info.value.code == "archive_attempt_stale"


def test_retry_rejects_stale_frozen_attempt_and_group_and_rev(tmp_path: Path) -> None:
    layout, store, tasks, lifecycle = _setup(tmp_path)
    ps = ProjectStore(layout.shared_root, storage=store, require_class_a_for_multiwriter=False)
    ps.create_group(
        _GROUP,
        worker_set={
            "gpu-01": GroupWorkerEntry(
                state="active",
                scheduling_role="primary",
                gpu_limit_gpus=None,
                state_epoch=1,
            )
        },
        observation_policy=GroupObservationPolicy(),
        actor=_CLI_ACTOR,
        tx_id=TxId("create-grp"),
        updated_at=_ts(0),
    )

    tid = _task_id(11)
    seeded, aid = _seed_failed_task(tasks, tid, group_name=_GROUP)

    with pytest.raises(ConflictError) as exc_aid:
        lifecycle.retry_task(
            tid,
            actor=_CLI_ACTOR,
            expected_rev=ExpectedRevision(seeded.rev),
            expected_failed_attempt_id=AttemptId(tid, 999),
            expected_group_name=_GROUP,
        )
    assert exc_aid.value.code == "failed_attempt_mismatch"

    with pytest.raises(ConflictError) as exc_aid_str:
        lifecycle.retry_task(
            tid,
            actor=_CLI_ACTOR,
            expected_rev=ExpectedRevision(seeded.rev),
            expected_failed_attempt_id=AttemptId(tid, 999).value,
            expected_group_name=_GROUP,
        )
    assert exc_aid_str.value.code == "failed_attempt_mismatch"

    with pytest.raises(ConflictError) as exc_grp:
        lifecycle.retry_task(
            tid,
            actor=_CLI_ACTOR,
            expected_rev=ExpectedRevision(seeded.rev),
            expected_failed_attempt_id=aid,
            expected_group_name=GroupName("other-grp"),
        )
    assert exc_grp.value.code == "group_membership_mismatch"

    with pytest.raises(ConflictError):
        lifecycle.retry_task(
            tid,
            actor=_CLI_ACTOR,
            expected_rev=ExpectedRevision(Revision(seeded.rev.value + 1)),  # type: ignore[union-attr]
            expected_failed_attempt_id=aid,
            expected_group_name=_GROUP,
        )

    retried = lifecycle.retry_task(
        tid,
        actor=_CLI_ACTOR,
        expected_rev=ExpectedRevision(seeded.rev),
        expected_failed_attempt_id=aid,
        expected_group_name=_GROUP,
        tx_id=TxId("retry-grp-ok"),
        updated_at=_ts(2),
    )
    assert retried.phase == "queued"


def test_freeze_task_captures_failed_attempt_id_and_group_and_forwards_in_retry_tasks(tmp_path: Path) -> None:
    layout, store, tasks, _lifecycle = _setup(tmp_path)
    ps = ProjectStore(layout.shared_root, storage=store, require_class_a_for_multiwriter=False)
    ps.create_group(
        _GROUP,
        worker_set={
            "gpu-01": GroupWorkerEntry(
                state="active",
                scheduling_role="primary",
                gpu_limit_gpus=None,
                state_epoch=1,
            )
        },
        observation_policy=GroupObservationPolicy(),
        actor=_CLI_ACTOR,
        tx_id=TxId("create-grp-freeze"),
        updated_at=_ts(0),
    )
    tid = _task_id(12)
    seeded, aid = _seed_failed_task(tasks, tid, group_name=_GROUP, archive_mode="close_unconsumed")

    frozen = _freeze_task(seeded, shared_root=layout.shared_root, store=store)
    assert isinstance(frozen, FrozenTaskTarget)
    assert frozen.attempt_id is None
    assert frozen.failed_attempt_id == aid
    assert frozen.group_name == _GROUP.value
    stale = FrozenTaskTarget(
        task_id=frozen.task_id,
        expected_task_rev=frozen.expected_task_rev,
        phase=frozen.phase,
        failed_attempt_id=AttemptId(tid, 999),
        group_name=frozen.group_name,
    )
    res_stale = retry_tasks(
        layout.shared_root,
        (stale,),
        activate=False,
        actor=_CLI_ACTOR,
        store=ps,
    )
    assert res_stale.conflict_count == 1
    assert res_stale.items[0].status == "conflict"

    res_ok = retry_tasks(
        layout.shared_root,
        (frozen,),
        activate=False,
        actor=_CLI_ACTOR,
        store=ps,
    )
    assert res_ok.applied_count == 1
    assert res_ok.items[0].status == "applied"


def test_execution_claim_revocation_reuses_shared_archive_verification(tmp_path: Path) -> None:
    layout, store, tasks, _lifecycle = _setup(tmp_path)
    tid = _task_id(13)
    seeded, aid = _seed_failed_task(tasks, tid, archive_mode="close_unconsumed", fencing_token=3)
    claim_service = ExecutionClaimService(
        layout,
        project_id=_PROJECT_ID,
        storage=store,
        task_store=tasks,
        staging=StagingArea(layout.tmp_dir, "project", "claim"),
    )
    claimant = _make_claimant(tid, 1, 3, LaunchId("lch_1"))
    matched_ref = claim_service._verify_winning_last_archive_revocation(seeded, claimant)
    assert seeded.last_archive_ref is not None
    assert matched_ref == seeded.last_archive_ref.claim_ref


def test_retry_rejects_bool_fencing_token_and_foreign_attempt_id(tmp_path: Path) -> None:
    _layout, _store, tasks, lifecycle = _setup(tmp_path)
    tid_bool = _task_id(14)
    _seed_failed_task(
        tasks,
        tid_bool,
        attempt_overrides={"fencing_token": True},
        claim_overrides={"fencing_token": True},
    )
    with pytest.raises(FailClosedError) as exc_bool:
        lifecycle.retry_task(tid_bool, actor=_CLI_ACTOR, tx_id=TxId("retry-bool-tok"), updated_at=_ts(2))
    assert exc_bool.value.code == "archive_pair_mismatch"

    tid_foreign = _task_id(15)
    other_tid = _task_id(99)
    foreign_aid = AttemptId(other_tid, 1).value
    _seed_failed_task(
        tasks,
        tid_foreign,
        attempt_overrides={"attempt_id": foreign_aid},
        claim_overrides={"attempt_id": foreign_aid},
    )
    with pytest.raises(FailClosedError) as exc_foreign:
        lifecycle.retry_task(tid_foreign, actor=_CLI_ACTOR, tx_id=TxId("retry-foreign-aid"), updated_at=_ts(2))
    assert exc_foreign.value.code == "archive_pair_mismatch"


def test_retry_rejects_noncanonical_archive_ref_path(tmp_path: Path) -> None:
    layout, _store, tasks, lifecycle = _setup(tmp_path)
    tid = _task_id(16)
    other_tid = _task_id(98)
    seeded, _aid = _seed_failed_task(tasks, tid)
    assert seeded.last_archive_ref is not None

    # Copy valid archive payloads under a foreign task's directory and re-sign digest.
    att_data = json.loads((layout.shared_root / seeded.last_archive_ref.attempt_ref).read_text(encoding="utf-8"))
    clm_data = json.loads((layout.shared_root / seeded.last_archive_ref.claim_ref).read_text(encoding="utf-8"))
    wrong_ref = tasks.write_archive_pair(
        other_tid,
        1,
        FencingToken(1),
        TxId(f"term_{tid.value}_1"),
        att_data,
        clm_data,
    )
    bad_agg = TaskAggregate(
        **{
            **{f: getattr(seeded, f) for f in seeded.__dataclass_fields__ if f != "last_archive_ref"},
            "last_archive_ref": wrong_ref,
        }
    )
    tx_for_seed = ProjectTx(
        tasks._layout,
        project_id=_PROJECT_ID,
        storage=tasks._storage,
        locks=tasks._locks,
        require_class_a_for_multiwriter=False,
    )
    tasks.publish_task_via_tx(
        tx_for_seed,
        tid,
        expected_rev=ExpectedRevision(seeded.rev),
        tx_id=TxId("tamper-noncanonical"),
        build_update=lambda _cur: (bad_agg, lambda: None, ()),
        actor=_CLI_ACTOR,
        updated_at=_ts(2),
        commit_nonce="nonce-noncanonical",
    )
    with pytest.raises(FailClosedError) as exc_nc:
        lifecycle.retry_task(tid, actor=_CLI_ACTOR, tx_id=TxId("retry-noncanonical"), updated_at=_ts(3))
    assert exc_nc.value.code == "archive_ref_noncanonical"


def test_retry_idempotent_replay_and_mismatched_attempt_rejection(tmp_path: Path) -> None:
    _layout, _store, tasks, lifecycle = _setup(tmp_path)
    tid = _task_id(17)
    seeded, aid = _seed_failed_task(tasks, tid)
    replay_tx = TxId("retry-idempotent-17")

    first = lifecycle.retry_task(
        tid,
        actor=_CLI_ACTOR,
        expected_rev=ExpectedRevision(seeded.rev),
        expected_phase="failed",
        expected_failed_attempt_id=aid,
        tx_id=replay_tx,
        updated_at=_ts(2),
    )
    assert first.phase == "queued"

    # Repeating the identical request replays cleanly even though rev/phase advanced.
    replayed = lifecycle.retry_task(
        tid,
        actor=_CLI_ACTOR,
        expected_rev=ExpectedRevision(seeded.rev),
        expected_phase="failed",
        expected_failed_attempt_id=aid,
        tx_id=replay_tx,
        updated_at=_ts(3),
    )
    assert replayed.rev == first.rev
    assert replayed.phase == "queued"

    # Reusing the same tx_id with a different expected_failed_attempt_id fails closed.
    with pytest.raises(ConflictError) as exc_mismatch:
        lifecycle.retry_task(
            tid,
            actor=_CLI_ACTOR,
            expected_rev=ExpectedRevision(seeded.rev),
            expected_phase="failed",
            expected_failed_attempt_id=AttemptId(tid, 999),
            tx_id=replay_tx,
            updated_at=_ts(4),
        )
    assert exc_mismatch.value.code == "failed_attempt_mismatch"


def test_retry_rejects_grouped_task_when_group_missing(tmp_path: Path) -> None:
    _layout, _store, tasks, lifecycle = _setup(tmp_path)
    tid = _task_id(18)
    _seed_failed_task(tasks, tid, group_name=_GROUP)

    with pytest.raises(ConflictError) as exc_grp:
        lifecycle.retry_task(tid, actor=_CLI_ACTOR, tx_id=TxId("retry-missing-grp"), updated_at=_ts(2))
    assert exc_grp.value.code == "group_not_found"


@pytest.mark.parametrize(
    ("archive_mode", "tx_key"),
    [("ordinary", "tx_id"), ("close_unconsumed", "closed_tx_id")],
)
def test_retry_rejects_mismatched_claim_tx_id(tmp_path: Path, archive_mode: str, tx_key: str) -> None:
    _layout, _store, tasks, lifecycle = _setup(tmp_path)
    tid = _task_id(19 if archive_mode == "ordinary" else 20)
    _seed_failed_task(
        tasks,
        tid,
        archive_mode=archive_mode,
        claim_overrides={tx_key: "tx_other_claim"},
    )
    with pytest.raises(FailClosedError) as exc_tx:
        lifecycle.retry_task(tid, actor=_CLI_ACTOR, tx_id=TxId("retry-bad-clm-tx"), updated_at=_ts(2))
    assert exc_tx.value.code == "archive_pair_mismatch"
