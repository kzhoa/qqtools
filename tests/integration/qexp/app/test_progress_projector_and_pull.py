"""Integration tests for ``app.progress.projector``, ``pull_log``, and ``reader``."""

from __future__ import annotations

import os
import shutil
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.app.progress.policy import set_progress_policy, show_progress_policy
from qqtools.plugins.qexp.app.progress.projector import (
    MAX_SNAPSHOT_V3_BYTES,
    SharedProgressProjectionLockRank,
    progress_projection_lock_key,
    publish_v3_snapshot,
)
from qqtools.plugins.qexp.app.progress.pull_log import (
    LogPullRequest,
    pull_progress_batch,
    pull_progress_from_attempt_log,
    read_confined_log_tail,
)
from qqtools.plugins.qexp.app.progress.reader import (
    arbitrate_progress,
    observe_task_progress,
    progress_snapshot_path,
    read_push_v3_snapshot,
)
from qqtools.plugins.qexp.isolation.contracts import PublishProgressRequestPayload
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AttemptId,
    AuthorityMode,
    AuthorityStaleError,
    ConflictError,
    Digest,
    Epoch,
    ExpectedRevision,
    FailClosedError,
    FencingToken,
    Incarnation,
    Lane,
    MachineName,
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
from qqtools.plugins.qexp.project.layout import ProjectLayout
from qqtools.plugins.qexp.project.registration import RegisterMachineRequest
from qqtools.plugins.qexp.project.scope_fence import ScopeFenceStore
from qqtools.plugins.qexp.project.store import ProjectStore
from qqtools.plugins.qexp.project.task_cell import (
    TaskActiveClaim,
    TaskAggregate,
    TaskCellStore,
    TaskControlState,
    TaskCurrentAttempt,
    TaskSchedulingState,
    TaskSpecRef,
    TaskTombstone,
)
from qqtools.plugins.qexp.project.tx import ProjectTx
from qqtools.plugins.qexp.storage import (
    DurableStore,
    IoBoundaryViolationError,
    LockOrderViolationError,
    ReadOnlyViolationError,
    StrictJsonCodec,
    assert_lock_stack_empty,
    canonical_json_digest,
    forbid_root_io_guard,
    read_only_guard,
)

_T0 = "2026-12-22T08:00:00Z"
_T1 = "2026-12-22T08:00:05Z"
_CODEC = StrictJsonCodec(max_depth=16)
_MACHINE = MachineName("gpu-01")
_PROJECT_ID = ProjectId("proj-progress-test")
_RUNTIME_ID = RuntimeId("c" * 64)
_REG_GEN = Incarnation("a" * 32)
_STALE_GEN = Incarnation("b" * 32)
_AGENT_ACTOR = VerifiedActor.for_principal(
    PrincipalKind.LIVE_AGENT,
    machine_name=_MACHINE,
    runtime_id=_RUNTIME_ID,
    executor_epoch=Epoch(1),
    registration_generation=_REG_GEN,
)
_CLI_ACTOR = VerifiedActor.for_principal(PrincipalKind.CLI, machine_name=_MACHINE)


def _task_id(seed: int) -> TaskId:
    return TaskId.from_entropy(seed.to_bytes(8, "big"))


def _make_payload_req(
    task_id: TaskId,
    attempt_id: AttemptId,
    fencing_token: FencingToken,
    *,
    seq: int,
    current: int,
    total: int = 10,
    producer_context_id: str = "ctx-1",
    digest_override: Digest | None = None,
) -> PublishProgressRequestPayload:
    payload = {
        "protocol_version": 3,
        "update_id": f"upd-{seq}",
        "activity": {"stage": "train", "current": current, "total": total, "unit": "batch", "message": "running"},
        "overall": None,
        "metrics": {"loss": 1.0 / (current + 1)},
        "completeness": {"complete": True, "omitted_metrics": 0, "reasons": []},
    }
    raw_json = _CODEC.encode_canonical_bytes(payload).decode("utf-8")
    digest = digest_override if digest_override is not None else Digest(_CODEC.digest(payload))
    return PublishProgressRequestPayload(
        task_id=task_id,
        attempt_id=attempt_id,
        fencing_token=fencing_token,
        producer_context_id=producer_context_id,
        progress_seq=seq,
        payload_json=raw_json,
        payload_digest=digest,
    )


def _init_store_with_task(
    tmp_path: Path,
    *,
    seed: int = 1,
    phase: str = "running",
    attempt_phase: str = "running",
    cleanup_pending: bool = False,
) -> tuple[ProjectStore, TaskAggregate]:
    shared_root = tmp_path / ".qexp"
    durable = DurableStore(codec=_CODEC)
    store = ProjectStore(shared_root, storage=durable, require_class_a_for_multiwriter=False)
    store.initialize_project(actor=_CLI_ACTOR, project_id=_PROJECT_ID)
    store.register_machine(
        RegisterMachineRequest(
            machine_name=_MACHINE,
            runtime_id=_RUNTIME_ID,
            shared_root=shared_root,
            registration_generation=_REG_GEN,
        ),
        actor=_CLI_ACTOR,
    )
    tid = _task_id(seed)
    aid = AttemptId(task_id=tid, attempt_number=1)
    token = FencingToken(1)
    claim = (
        TaskActiveClaim(
            attempt_id=aid,
            attempt_number=1,
            fencing_token=token,
            machine_name=_MACHINE,
            runtime_id=_RUNTIME_ID,
            registration_generation=_REG_GEN,
            acquisition_id=AcquisitionId("acq-1"),
            assigned_gpus=(0,),
            assigned_cpus=4,
            authority_mode=AuthorityMode.HOLDER_BOUND,
        )
        if phase != "queued"
        else None
    )
    attempt = (
        TaskCurrentAttempt(attempt_id=aid, attempt_number=1, phase=attempt_phase)  # type: ignore[arg-type]
        if phase != "queued"
        else None
    )
    agg = TaskAggregate(
        task_id=tid,
        name="train-job",
        created_at=_T0,
        updated_at=_T0,
        phase=phase,  # type: ignore[arg-type]
        phase_changed_at=_T0,
        spec_ref=TaskSpecRef(
            lane=Lane.GPU,
            requested_gpus=1,
            requested_cpus=None,
            working_directory="/work",
            spec_digest=Digest(canonical_json_digest({"cmd": ["train"]})),
        ),
        placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(_MACHINE,)),
        scheduling=TaskSchedulingState(queue_rank=1),
        active_claim=claim,
        current_attempt=attempt,
    )
    if cleanup_pending:
        from dataclasses import replace

        agg = replace(agg, control=TaskControlState(cleanup_pending=True))
    cell_store = TaskCellStore(store.layout, storage=durable, locks=store.locks)
    fences = ScopeFenceStore(store.layout, project_id=_PROJECT_ID, storage=durable, locks=store.locks)
    tx = ProjectTx(
        store.layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=store.locks,
        scope_fences=fences,
        require_class_a_for_multiwriter=False,
    )

    def _build(_cur: TaskAggregate | None) -> tuple[TaskAggregate, Any, tuple[Any, ...]]:
        def _noop() -> None:
            return None

        return agg, _noop, ()

    result = cell_store.publish_task_via_tx(
        tx,
        tid,
        expected_rev=ExpectedRevision(Revision(0)),
        tx_id=TxId(f"seed-{tid.value}"),
        build_update=_build,
        actor=_AGENT_ACTOR,
        updated_at=_T0,
    )
    assert result.outcome == "won" and result.task is not None
    return store, result.task


def test_projector_monotonic_seq_digest_fencing_and_lock_order(tmp_path: Path) -> None:
    store, task = _init_store_with_task(tmp_path)
    assert SharedProgressProjectionLockRank.PROGRESS_PROJECTION == 75
    assert task.active_claim is not None and task.current_attempt is not None
    tid, aid, token = task.task_id, task.current_attempt.attempt_id, task.active_claim.fencing_token

    # Initial publish succeeds with lock stack empty on return
    req1 = _make_payload_req(tid, aid, token, seq=10, current=2)
    res1 = publish_v3_snapshot(store, req1, actor=_AGENT_ACTOR, registration_generation=_REG_GEN, now_utc=_T0)
    assert res1.accepted_progress_seq == 10
    assert res1.superseded is False
    assert_lock_stack_empty()

    # Equal and lower seq are superseded without overwriting
    for stale_seq in (10, 9):
        stale_req = _make_payload_req(tid, aid, token, seq=stale_seq, current=9)
        stale_res = publish_v3_snapshot(
            store, stale_req, actor=_AGENT_ACTOR, registration_generation=_REG_GEN, now_utc=_T1
        )
        assert stale_res.accepted_progress_seq == 10
        assert stale_res.superseded is True
    snap_path = progress_snapshot_path(store.layout, tid, aid)
    stored = DurableStore(codec=_CODEC).read_json_limited(snap_path, max_bytes=MAX_SNAPSHOT_V3_BYTES)
    assert stored["progress_seq"] == 10
    assert stored["progress"]["activity"]["current"] == 2

    # Strictly greater seq updates snapshot; identical semantic payload keeps advanced_at
    same_content_req = _make_payload_req(tid, aid, token, seq=11, current=2)
    res2 = publish_v3_snapshot(
        store, same_content_req, actor=_AGENT_ACTOR, registration_generation=_REG_GEN, now_utc=_T1
    )
    assert res2.accepted_progress_seq == 11
    assert res2.superseded is False
    stored2 = DurableStore(codec=_CODEC).read_json_limited(snap_path, max_bytes=MAX_SNAPSHOT_V3_BYTES)
    assert stored2["reported_at"] == _T1
    assert stored2["advanced_at"] == _T0

    # Rejects mismatched digest, fencing_token, and registration_generation
    bad_digest_req = _make_payload_req(tid, aid, token, seq=12, current=3, digest_override=Digest("0" * 64))
    with pytest.raises(ValidationError):
        publish_v3_snapshot(store, bad_digest_req, actor=_AGENT_ACTOR, registration_generation=_REG_GEN, now_utc=_T1)
    bad_token_req = _make_payload_req(tid, aid, FencingToken(99), seq=12, current=3)
    with pytest.raises(AuthorityStaleError):
        publish_v3_snapshot(store, bad_token_req, actor=_AGENT_ACTOR, registration_generation=_REG_GEN, now_utc=_T1)
    with pytest.raises(AuthorityStaleError):
        publish_v3_snapshot(
            store, same_content_req, actor=_AGENT_ACTOR, registration_generation=_STALE_GEN, now_utc=_T1
        )

    # publish_v3_snapshot enforces SCHEMA(10, SH) -> MACHINE(67, SH) -> PROGRESS_PROJECTION(75, EX),
    # so invoking it while holding TASK(50) fails fast with LockOrderViolationError.
    seq12_req = _make_payload_req(tid, aid, token, seq=12, current=5)
    with store.locks.exclusive(store.locks.task_key(tid)):
        with pytest.raises(LockOrderViolationError):
            publish_v3_snapshot(store, seq12_req, actor=_AGENT_ACTOR, registration_generation=_REG_GEN, now_utc=_T1)
        # Cleanup's direct TASK(50) -> PROGRESS_PROJECTION(75) lock ordering remains valid.
        with store.locks.exclusive(progress_projection_lock_key(store.layout, tid), create=True):
            assert [key.rank for key, _ in store.locks.held_locks()] == [50, 75]
        assert [key.rank for key, _ in store.locks.held_locks()] == [50]
    assert_lock_stack_empty()


def test_read_confined_log_tail_symlinks_bounds_deadline_and_contextvars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    logs_root = tmp_path / "logs"
    task_dir = logs_root / "task-1"
    task_dir.mkdir(parents=True)
    secret = tmp_path / "secret.log"
    secret.write_text("[2026-12-22T08:00:00Z] [Train] Batch 1/10\n", encoding="utf-8")

    # Symlink file & symlink directory rejected
    (task_dir / "sym.log").symlink_to(secret)
    assert read_confined_log_tail(logs_root, Path("task-1/sym.log"), max_bytes=1024) is None
    (logs_root / "symdir").symlink_to(task_dir)
    assert read_confined_log_tail(logs_root, Path("symdir/log.log"), max_bytes=1024) is None

    # Parent traversal rejected
    assert read_confined_log_tail(logs_root, Path("../secret.log"), max_bytes=1024) is None

    # Tail bound drops leading partial line
    big_log = task_dir / "attempt-1.log"
    lines = [f"[2026-12-22T08:00:00Z] [Train] Batch {i}/200 loss=0.5\n" for i in range(1, 201)]
    big_log.write_text("".join(lines), encoding="utf-8")
    tail = read_confined_log_tail(logs_root, Path("task-1/attempt-1.log"), max_bytes=256)
    assert tail is not None
    assert len(tail[0].encode("utf-8")) <= 256
    assert "Batch 200/200" in tail[0]

    # Expired deadline returns None
    assert (
        read_confined_log_tail(logs_root, Path("task-1/attempt-1.log"), max_bytes=256, deadline=time.monotonic() - 1.0)
        is None
    )

    # forbid_root_io_guard propagates via contextvars.copy_context() into worker threads
    req = LogPullRequest("task-1", "task-1-attempt-1", 1, "gpu-01", logs_root, Path("task-1/attempt-1.log"))
    with forbid_root_io_guard([logs_root], process_wide=False):
        with pytest.raises(IoBoundaryViolationError):
            pull_progress_batch([req])

    # Scoped read_only_guard(process_wide=False) propagates into worker threads
    from qqtools.plugins.qexp.app.progress import pull_log
    from qqtools.plugins.qexp.storage import assert_writable

    orig_read = pull_log.read_confined_log_tail

    def _attempt_write_inside_worker(
        root: Path, rel: Path, *, max_bytes: int, deadline: float | None = None
    ) -> tuple[str, datetime] | None:
        assert_writable(root / rel)
        return orig_read(root, rel, max_bytes=max_bytes, deadline=deadline)

    monkeypatch.setattr(pull_log, "read_confined_log_tail", _attempt_write_inside_worker)
    with read_only_guard("test_pull_ro", process_wide=False):
        with pytest.raises(ReadOnlyViolationError):
            pull_progress_batch([req])


def test_arbitration_never_masks_unavailable_and_skips_terminal_or_queued(tmp_path: Path) -> None:
    store, task = _init_store_with_task(tmp_path, seed=2)
    assert task.active_claim is not None and task.current_attempt is not None
    tid, aid, token = task.task_id, task.current_attempt.attempt_id, task.active_claim.fencing_token
    layout: ProjectLayout = store.layout
    log_path = layout.attempt_log_file(tid, aid)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("[2026-12-22T08:00:00Z] [Train] Epoch 1/2 Batch 4/10 loss=0.3\n", encoding="utf-8")

    # (1) no_report + running task -> Pull succeeds
    pulled = observe_task_progress(layout, task, store=DurableStore(codec=_CODEC), enable_pull=True)
    assert pulled["status"] == "available"
    assert pulled["source"] == "log"
    assert pulled["progress"]["activity"]["current"] == 4

    # (2) Accepted Push v3 beats Pull
    req = _make_payload_req(tid, aid, token, seq=1, current=7)
    publish_v3_snapshot(store, req, actor=_AGENT_ACTOR, registration_generation=_REG_GEN, now_utc=_T0)
    calls: list[str] = []

    def _spy_pull() -> dict[str, Any]:
        calls.append("called")
        return pulled

    push_win = observe_task_progress(layout, task, store=DurableStore(codec=_CODEC), pull_fn=_spy_pull)
    assert push_win["status"] == "available"
    assert push_win["source"] == "push"
    assert push_win["progress"]["activity"]["current"] == 7
    assert calls == []

    # (3) Push unavailable (identity_mismatch, invalid_snapshot, read_failed, cleanup) NEVER masks with Pull
    mismatch = read_push_v3_snapshot(
        layout,
        task_id=tid,
        attempt_id=aid,
        fencing_token=FencingToken(999),
        registration_generation=_REG_GEN,
        machine_name=_MACHINE,
    )
    assert mismatch["reason"] == "identity_mismatch"
    assert arbitrate_progress(mismatch, task_phase="running", attempt_phase="running", pull_fn=_spy_pull) == mismatch
    assert calls == []

    snap_path = progress_snapshot_path(layout, tid, aid)
    snap_path.write_text("{corrupt", encoding="utf-8")
    corrupt_obs = observe_task_progress(layout, task, store=DurableStore(codec=_CODEC), pull_fn=_spy_pull)
    assert corrupt_obs["observation_state"] == "unavailable"
    assert corrupt_obs["reason"] == "invalid_snapshot"
    assert calls == []

    # read_failed (symlink snapshot)
    snap_path.unlink()
    dummy = tmp_path / "dummy.json"
    dummy.write_text("{}", encoding="utf-8")
    os.symlink(dummy, snap_path)
    read_fail = observe_task_progress(layout, task, store=DurableStore(codec=_CODEC), pull_fn=_spy_pull)
    assert read_fail["reason"] == "read_failed"
    assert calls == []

    # cleanup_pending
    _, cleanup_task = _init_store_with_task(tmp_path / "cleanup", seed=3, cleanup_pending=True)
    cleanup_obs = observe_task_progress(layout, cleanup_task, store=DurableStore(codec=_CODEC), pull_fn=_spy_pull)
    assert cleanup_obs["reason"] == "cleanup"
    assert calls == []

    # (4) Terminal and queued tasks NEVER trigger Pull
    _, term_task = _init_store_with_task(tmp_path / "term", seed=4, phase="succeeded")
    term_obs = observe_task_progress(
        ProjectLayout(tmp_path / "term" / ".qexp"), term_task, store=DurableStore(codec=_CODEC), pull_fn=_spy_pull
    )
    assert term_obs["observation_state"] == "no_report"
    assert calls == []

    _, queued_task = _init_store_with_task(tmp_path / "queued", seed=5, phase="queued")
    queued_obs = observe_task_progress(
        ProjectLayout(tmp_path / "queued" / ".qexp"), queued_task, store=DurableStore(codec=_CODEC), pull_fn=_spy_pull
    )
    assert queued_obs["observation_state"] == "pending"
    assert calls == []


def test_projector_cleanup_race_50_to_75_does_not_recreate_snapshot_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, task = _init_store_with_task(tmp_path, seed=10)
    assert task.active_claim is not None and task.current_attempt is not None
    tid, aid, token = task.task_id, task.current_attempt.attempt_id, task.active_claim.fencing_token
    snap_dir = store.layout.task_progress_dir(tid)
    snap_dir.mkdir(parents=True, exist_ok=True)
    req = _make_payload_req(tid, aid, token, seq=1, current=3)
    race_done = threading.Event()
    cleanup_errors: list[BaseException] = []
    orig_exclusive = store.locks.exclusive

    @contextmanager
    def _race_before_lock75(key: Any, *, blocking: bool = True, create: bool = True) -> Any:
        if key.rank == 75 and not race_done.is_set():
            race_done.set()

            def _cleanup_worker() -> None:
                try:
                    with (
                        store.locks.exclusive(store.locks.task_key(tid)),
                        store.locks.exclusive(store.locks.progress_projection_key(tid)),
                    ):
                        shutil.rmtree(snap_dir, ignore_errors=False)
                        tombstone = TaskTombstone(
                            task_id=tid,
                            cleanup_obligation_id=OperationId("op-cleanup-10"),
                            cleaned_at=_T1,
                            cleaned_by_machine=_MACHINE,
                            final_task_rev=Revision(1),
                            required_machines=(_MACHINE,),
                            last_attempt_number=1,
                            fencing_epoch=1,
                        )
                        TaskCellStore(
                            store.layout, storage=DurableStore(codec=_CODEC), locks=store.locks
                        ).write_tombstone(tombstone)
                except BaseException as exc:
                    cleanup_errors.append(exc)

            worker = threading.Thread(target=_cleanup_worker)
            worker.start()
            worker.join(timeout=5.0)
            assert not worker.is_alive()
            assert cleanup_errors == []
        with orig_exclusive(key, blocking=blocking, create=create) as acq:
            yield acq

    monkeypatch.setattr(store.locks, "exclusive", _race_before_lock75)
    with pytest.raises(ConflictError):
        publish_v3_snapshot(store, req, actor=_AGENT_ACTOR, registration_generation=_REG_GEN, now_utc=_T1)
    assert cleanup_errors == []
    assert not snap_dir.exists()
    assert_lock_stack_empty()


def test_projector_fails_closed_on_corrupt_or_unreadable_existing_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, task = _init_store_with_task(tmp_path, seed=11)
    assert task.active_claim is not None and task.current_attempt is not None
    tid, aid, token = task.task_id, task.current_attempt.attempt_id, task.active_claim.fencing_token
    snap_path = progress_snapshot_path(store.layout, tid, aid)

    # Corrupt existing snapshot must fail closed without overwriting
    snap_path.parent.mkdir(parents=True, exist_ok=True)
    snap_path.write_text("{corrupt", encoding="utf-8")
    req_low = _make_payload_req(tid, aid, token, seq=1, current=1)
    with pytest.raises(FailClosedError):
        publish_v3_snapshot(store, req_low, actor=_AGENT_ACTOR, registration_generation=_REG_GEN, now_utc=_T0)
    assert snap_path.read_text(encoding="utf-8") == "{corrupt"

    # Valid high-seq snapshot + injected transient OSError on read must fail closed without overwriting
    snap_path.unlink()
    req_high = _make_payload_req(tid, aid, token, seq=50, current=8)
    publish_v3_snapshot(store, req_high, actor=_AGENT_ACTOR, registration_generation=_REG_GEN, now_utc=_T0)
    orig_bytes = snap_path.read_bytes()

    orig_read_json = DurableStore.read_json_limited

    def _transient_io_err(self: DurableStore, path: Path, **kwargs: Any) -> dict[str, Any]:
        if path == snap_path:
            raise OSError("transient EIO")
        return orig_read_json(self, path, **kwargs)

    monkeypatch.setattr(DurableStore, "read_json_limited", _transient_io_err)
    with pytest.raises(FailClosedError):
        publish_v3_snapshot(store, req_low, actor=_AGENT_ACTOR, registration_generation=_REG_GEN, now_utc=_T1)
    assert snap_path.read_bytes() == orig_bytes
    assert_lock_stack_empty()


def test_pull_deadlines_discard_late_results_and_surface_guard_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qqtools.plugins.qexp.app.progress import pull_log

    logs_root = tmp_path / "logs"
    task_dir = logs_root / "task-dl"
    task_dir.mkdir(parents=True)
    (task_dir / "fast.log").write_text("[2026-12-22T08:00:00Z] [Train] Batch 5/10\n", encoding="utf-8")
    (task_dir / "slow.log").write_text("[2026-12-22T08:00:00Z] [Train] Batch 9/10\n", encoding="utf-8")
    orig_read = pull_log.read_confined_log_tail

    def _slow_read(
        root: Path, rel: Path, *, max_bytes: int, deadline: float | None = None
    ) -> tuple[str, datetime] | None:
        if rel.name == "slow.log":
            time.sleep(0.25)
            return "[2026-12-22T08:00:00Z] [Train] Batch 9/10\n", datetime.now(timezone.utc)
        return orig_read(root, rel, max_bytes=max_bytes, deadline=deadline)

    monkeypatch.setattr(pull_log, "read_confined_log_tail", _slow_read)

    # Single-task pull returns None promptly within caller timeout
    t0 = time.monotonic()
    single = pull_progress_from_attempt_log(
        tmp_path,
        "task-dl",
        "slow",
        attempt_number=1,
        machine_name="gpu-01",
        relative_path=Path("task-dl/slow.log"),
        timeout_seconds=0.05,
    )
    elapsed = time.monotonic() - t0
    assert single is None
    assert elapsed < 0.20

    # Batch keeps fast result and discards slow result finished after per-task deadline
    reqs = [
        LogPullRequest("task-dl", "fast", 1, "gpu-01", logs_root, Path("task-dl/fast.log")),
        LogPullRequest("task-dl", "slow", 1, "gpu-01", logs_root, Path("task-dl/slow.log")),
    ]
    batch = pull_progress_batch(reqs, per_task_timeout_seconds=0.05, batch_timeout_seconds=0.30)
    assert batch["fast"] is not None
    assert batch["fast"]["progress"]["activity"]["current"] == 5
    assert batch["slow"] is None

    # Guard exception from a fast worker surfaces immediately while a slow sibling is sleeping
    def _guard_and_slow(
        root: Path, rel: Path, *, max_bytes: int, deadline: float | None = None
    ) -> tuple[str, datetime] | None:
        if rel.name == "slow.log":
            time.sleep(0.30)
            return None
        raise ReadOnlyViolationError("blocked in worker")

    monkeypatch.setattr(pull_log, "read_confined_log_tail", _guard_and_slow)
    t1 = time.monotonic()
    with pytest.raises(ReadOnlyViolationError):
        pull_progress_batch(reqs, per_task_timeout_seconds=0.30, batch_timeout_seconds=0.50)
    assert time.monotonic() - t1 < 0.20


def test_set_progress_policy_concurrent_partial_updates_preserve_both(tmp_path: Path) -> None:
    store, _ = _init_store_with_task(tmp_path, seed=12)
    durable = DurableStore(codec=_CODEC)
    set_progress_policy(store.layout, store=durable, enabled=True, sample_interval_seconds=5.0)
    barrier = threading.Barrier(2)
    errors: list[BaseException] = []

    def _update(kwargs: dict[str, Any]) -> None:
        try:
            barrier.wait(timeout=5.0)
            set_progress_policy(store.layout, store=durable, **kwargs)
        except BaseException as exc:
            errors.append(exc)

    t_enabled = threading.Thread(target=_update, args=({"enabled": False},))
    t_interval = threading.Thread(target=_update, args=({"sample_interval_seconds": 12.0},))
    t_enabled.start()
    t_interval.start()
    t_enabled.join(timeout=5.0)
    t_interval.join(timeout=5.0)
    assert not errors
    view = show_progress_policy(store.layout, store=durable)
    assert view.enabled is False
    assert view.sample_interval_seconds == 12.0


def test_pull_shared_pool_caps_threads_and_waits_nearest_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qqtools.plugins.qexp.app.progress import pull_log

    logs_root = tmp_path / "logs"
    release = threading.Event()
    entered = threading.Event()

    def _stalled_read(
        root: Path, rel: Path, *, max_bytes: int, deadline: float | None = None
    ) -> tuple[str, datetime] | None:
        entered.set()
        release.wait(timeout=5.0)
        return None

    monkeypatch.setattr(pull_log, "read_confined_log_tail", _stalled_read)
    reqs = [LogPullRequest("t", f"att-{i}", 1, "gpu-01", logs_root, Path(f"t/att-{i}.log")) for i in range(12)]
    try:
        # 50ms per-task deadline MUST return near 50ms, NOT wait for 1.0s batch deadline.
        t0 = time.monotonic()
        res = pull_progress_batch(reqs, per_task_timeout_seconds=0.05, batch_timeout_seconds=1.0)
        elapsed = time.monotonic() - t0
        assert entered.is_set()
        assert all(val is None for val in res.values())
        assert elapsed < 0.35

        # Repeated timed-out batches MUST NOT spawn > MAX_CONCURRENT_LOG_PULLS threads.
        pull_progress_batch(reqs, per_task_timeout_seconds=0.03, batch_timeout_seconds=0.05)
        pull_threads = [t for t in threading.enumerate() if t.name.startswith("qexp-pull-")]
        assert len(pull_threads) <= pull_log.MAX_CONCURRENT_LOG_PULLS
    finally:
        release.set()
        time.sleep(0.05)


def test_set_progress_policy_rejecting_fence_creates_no_lock_file(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.storage import MutationFence, MutationFenceError

    layout = ProjectLayout(tmp_path / ".qexp")
    layout.locks_dir.mkdir(parents=True, exist_ok=True)
    layout.schema_lock_file.touch()
    assert not layout.project_config_lock_file.exists()

    def _reject() -> None:
        raise MutationFenceError("fenced")

    fence = MutationFence(root=layout.shared_root, before_write=_reject)
    with pytest.raises(MutationFenceError):
        set_progress_policy(layout, store=DurableStore(codec=_CODEC), enabled=False, mutation_fence=fence)
    assert not layout.project_config_lock_file.exists()


def test_pull_late_guard_exception_invokes_done_callback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from qqtools.plugins.qexp.app.progress import pull_log

    entered = threading.Event()
    proceed = threading.Event()
    reported = threading.Event()
    seen: list[BaseException] = []
    expected_exc = ReadOnlyViolationError("delayed guard violation")

    def _delayed_guard(
        root: Path, rel: Path, *, max_bytes: int, deadline: float | None = None
    ) -> tuple[str, datetime] | None:
        entered.set()
        proceed.wait(timeout=5.0)
        raise expected_exc

    def _on_late(exc: BaseException) -> None:
        seen.append(exc)
        reported.set()

    monkeypatch.setattr(pull_log, "read_confined_log_tail", _delayed_guard)
    req = LogPullRequest("t", "late-guard-att", 1, "gpu-01", tmp_path / "logs", Path("t/late-guard-att.log"))
    res = pull_progress_batch(
        [req],
        per_task_timeout_seconds=0.05,
        batch_timeout_seconds=0.10,
        on_late_guard_error=_on_late,
    )
    assert entered.wait(timeout=2.0)
    assert res["late-guard-att"] is None
    assert not reported.is_set()
    proceed.set()
    assert reported.wait(timeout=2.0)
    assert seen == [expected_exc]


def test_app_progress_init_is_lazy_in_fresh_isolated_process() -> None:
    import subprocess
    import sys

    src_root = Path(__file__).resolve().parents[4] / "src"
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(src_root)!r}); "
        "import qqtools.plugins.qexp.app.progress as p; "
        "loaded = [m for m in sys.modules if m.startswith('qqtools.plugins.qexp.app.progress.')]; "
        "assert loaded == [], loaded; "
        "assert 'format_progress_eta' in dir(p)"
    )
    proc = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=False, timeout=20)
    assert proc.returncode == 0, proc.stderr or proc.stdout
