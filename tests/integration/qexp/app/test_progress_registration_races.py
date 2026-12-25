"""Progress publication and observation registration race tests (W6-A: N07, D13, D14, D20)."""

from __future__ import annotations

import json
import multiprocessing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel
from qqtools.plugins.qexp.app.progress.projector import MAX_SNAPSHOT_V3_BYTES, publish_v3_snapshot
from qqtools.plugins.qexp.app.progress.reader import (
    observe_attempt_progress,
    observe_task_progress,
    progress_snapshot_path,
    validate_snapshot_v3,
)
from qqtools.plugins.qexp.isolation.contracts import PublishProgressRequestPayload
from qqtools.plugins.qexp.project.registration import RegisterMachineRequest
from qqtools.plugins.qexp.project.scope_fence import ScopeFenceStore
from qqtools.plugins.qexp.project.store import ProjectStore
from qqtools.plugins.qexp.project.task_cell import (
    TaskActiveClaim,
    TaskAggregate,
    TaskCellStore,
    TaskCurrentAttempt,
    TaskSchedulingState,
    TaskSpecRef,
)
from qqtools.plugins.qexp.project.tx import ProjectTx
from qqtools.plugins.qexp.storage import DurableStore, StrictJsonCodec, canonical_json_digest

_T0 = datetime(2026, 12, 24, 10, 0, 0, tzinfo=timezone.utc)
_T0_STR = "2026-12-24T10:00:00Z"
_T1_STR = "2026-12-24T10:00:05Z"
_T2_STR = "2026-12-24T10:00:10Z"
_CODEC = StrictJsonCodec(max_depth=16)
_MACHINE = kernel.MachineName("gpu-prog-race")
_PROJECT_ID = kernel.ProjectId("proj-w6a-prog")
_RT_1 = kernel.RuntimeId("1" * 64)
_RT_2 = kernel.RuntimeId("2" * 64)
_GEN_1 = kernel.Incarnation("a" * 32)
_GEN_2 = kernel.Incarnation("b" * 32)

_CLI_ACTOR = kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=_MACHINE)
_GEN1_ACTOR = kernel.VerifiedActor.for_principal(
    kernel.PrincipalKind.LIVE_AGENT,
    machine_name=_MACHINE,
    runtime_id=_RT_1,
    executor_epoch=kernel.Epoch(1),
    registration_generation=_GEN_1,
)
_GEN2_ACTOR = kernel.VerifiedActor.for_principal(
    kernel.PrincipalKind.LIVE_AGENT,
    machine_name=_MACHINE,
    runtime_id=_RT_2,
    executor_epoch=kernel.Epoch(1),
    registration_generation=_GEN_2,
)


def _task_id(seed: int) -> kernel.TaskId:
    return kernel.TaskId.from_entropy(seed.to_bytes(8, "big"))


def _make_store(shared_root: Path) -> ProjectStore:
    durable = DurableStore(codec=_CODEC)
    return ProjectStore(shared_root, storage=durable, require_class_a_for_multiwriter=False)


def _make_req(
    task_id: kernel.TaskId,
    attempt_id: kernel.AttemptId,
    token: kernel.FencingToken,
    *,
    seq: int,
    current: int,
    total: int = 100,
    observed_at: str | None = None,
    message: str = "train",
    producer_context_id: str = "ctx-w6a",
) -> PublishProgressRequestPayload:
    body = {
        "protocol_version": 3,
        "update_id": f"upd-{seq}",
        "activity": {"stage": "train", "current": current, "total": total, "unit": "step", "message": message},
        "overall": {"current": current, "total": total, "unit": "step", "label": "Epoch 1"},
        "metrics": {"loss": round(1.0 / (current + 1), 6)},
        "completeness": {"complete": True, "omitted_metrics": 0, "reasons": []},
    }
    raw_json = _CODEC.encode_canonical_bytes(body).decode("utf-8")
    return PublishProgressRequestPayload(
        task_id=task_id,
        attempt_id=attempt_id,
        fencing_token=token,
        producer_context_id=producer_context_id,
        progress_seq=seq,
        payload_json=raw_json,
        payload_digest=kernel.Digest(_CODEC.digest(body)),
        observed_at=observed_at,
    )


def _init_running_task(
    tmp_path: Path,
    *,
    seed: int,
    lease_ttl_seconds: float | None = 10.0,
    reg_now_utc: datetime = _T0,
) -> tuple[Path, ProjectStore, TaskAggregate]:
    shared_root = tmp_path / ".qexp"
    durable = DurableStore(codec=_CODEC)
    store = ProjectStore(shared_root, storage=durable, require_class_a_for_multiwriter=False)
    store.initialize_project(actor=_CLI_ACTOR, project_id=_PROJECT_ID)
    store.register_machine(
        RegisterMachineRequest(
            machine_name=_MACHINE,
            runtime_id=_RT_1,
            shared_root=shared_root,
            registration_generation=_GEN_1,
            lease_ttl_seconds=lease_ttl_seconds,
            now_utc=reg_now_utc,
        ),
        actor=_CLI_ACTOR,
    )
    tid = _task_id(seed)
    aid = kernel.AttemptId(task_id=tid, attempt_number=1)
    token = kernel.FencingToken(1)
    agg = TaskAggregate(
        task_id=tid,
        name=f"prog-job-{seed}",
        created_at=_T0_STR,
        updated_at=_T0_STR,
        phase="running",
        phase_changed_at=_T0_STR,
        spec_ref=TaskSpecRef(
            lane=kernel.Lane.GPU,
            requested_gpus=1,
            requested_cpus=None,
            working_directory="/work",
            spec_digest=kernel.Digest(canonical_json_digest({"cmd": ["train"], "seed": seed})),
        ),
        placement=kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(_MACHINE,)),
        scheduling=TaskSchedulingState(queue_rank=1),
        next_attempt_number=2,
        active_claim=TaskActiveClaim(
            attempt_id=aid,
            attempt_number=1,
            fencing_token=token,
            machine_name=_MACHINE,
            runtime_id=_RT_1,
            registration_generation=_GEN_1,
            acquisition_id=kernel.AcquisitionId(f"acq-{seed}"),
            assigned_gpus=(0,),
            assigned_cpus=4,
            authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
        ),
        current_attempt=TaskCurrentAttempt(attempt_id=aid, attempt_number=1, phase="running"),
    )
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
    res = cell_store.publish_task_via_tx(
        tx,
        tid,
        expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
        tx_id=kernel.TxId(f"seed-{tid.value}"),
        build_update=lambda _cur: (agg, lambda: None, ()),
        actor=_GEN1_ACTOR,
        updated_at=_T0_STR,
    )
    assert res.outcome == "won" and res.task is not None
    return shared_root, store, res.task


def _worker_publish_loop(
    shared_root_str: str,
    task_id_str: str,
    attempt_num: int,
    token_val: int,
    barrier: Any,
    out_q: Any,
) -> None:
    store = _make_store(Path(shared_root_str))
    tid = kernel.TaskId(task_id_str)
    aid = kernel.AttemptId(task_id=tid, attempt_number=attempt_num)
    tok = kernel.FencingToken(token_val)
    accepted_seqs: list[int] = []
    rejected: list[tuple[int, str]] = []
    unexpected: list[str] = []
    barrier.wait(timeout=10.0)
    for seq in range(1, 13):
        ts = kernel.format_utc_seconds(_T0 + timedelta(seconds=seq))
        req = _make_req(tid, aid, tok, seq=seq, current=seq, observed_at=ts)
        try:
            res = publish_v3_snapshot(
                store,
                req,
                actor=_GEN1_ACTOR,
                registration_generation=_GEN_1,
                project_id=_PROJECT_ID,
            )
            if not res.superseded:
                accepted_seqs.append(seq)
        except (kernel.AuthorityStaleError, kernel.ConflictError) as exc:
            rejected.append((seq, exc.code))
        except Exception as exc:  # noqa: BLE001
            unexpected.append(f"{type(exc).__name__}: {exc}")
    out_q.put(("publish", accepted_seqs, rejected, unexpected))


def _worker_supersede_reg(shared_root_str: str, barrier: Any, out_q: Any, sup_at: datetime) -> None:
    store = _make_store(Path(shared_root_str))
    barrier.wait(timeout=10.0)
    try:
        rec = store.register_machine(
            RegisterMachineRequest(
                machine_name=_MACHINE,
                runtime_id=_RT_2,
                shared_root=Path(shared_root_str),
                registration_generation=_GEN_2,
                supersede_existing=True,
                lease_ttl_seconds=120.0,
                now_utc=sup_at,
            ),
            actor=_CLI_ACTOR,
        )
        out_q.put(("supersede", rec.status, rec.registration_generation.value))
    except Exception as exc:  # noqa: BLE001
        out_q.put(("supersede", "err", f"{type(exc).__name__}: {exc}"))


def test_superseding_registration_blocks_stale_publish_and_forged_new_gen(tmp_path: Path) -> None:
    shared_root, store, task = _init_running_task(tmp_path, seed=401, lease_ttl_seconds=10.0)
    assert task.active_claim is not None and task.current_attempt is not None
    tid, aid, tok = task.task_id, task.current_attempt.attempt_id, task.active_claim.fencing_token
    snap_path = progress_snapshot_path(store.layout, tid, aid)

    # Publish initial snapshot under eligible gen1.
    r1 = publish_v3_snapshot(
        store,
        _make_req(tid, aid, tok, seq=1, current=10, observed_at=_T0_STR),
        actor=_GEN1_ACTOR,
        registration_generation=_GEN_1,
        project_id=_PROJECT_ID,
    )
    assert r1.accepted_progress_seq == 1 and not r1.superseded
    before_bytes = snap_path.read_bytes()
    assert len(before_bytes) <= MAX_SNAPSHOT_V3_BYTES

    # Supersede gen1 with gen2 after lease expiry.
    store.register_machine(
        RegisterMachineRequest(
            machine_name=_MACHINE,
            runtime_id=_RT_2,
            shared_root=shared_root,
            registration_generation=_GEN_2,
            supersede_existing=True,
            lease_ttl_seconds=120.0,
            now_utc=_T0 + timedelta(seconds=120),
        ),
        actor=_CLI_ACTOR,
    )

    # Stale gen1 publication is rejected and snapshot is untouched.
    with pytest.raises((kernel.AuthorityStaleError, kernel.ConflictError)):
        publish_v3_snapshot(
            store,
            _make_req(tid, aid, tok, seq=2, current=20, observed_at=_T1_STR),
            actor=_GEN1_ACTOR,
            registration_generation=_GEN_1,
            project_id=_PROJECT_ID,
        )
    assert snap_path.read_bytes() == before_bytes

    # New gen2 cannot overwrite gen1's claim snapshot either.
    with pytest.raises((kernel.AuthorityStaleError, kernel.ConflictError)):
        publish_v3_snapshot(
            store,
            _make_req(tid, aid, tok, seq=2, current=20, observed_at=_T2_STR),
            actor=_GEN2_ACTOR,
            registration_generation=_GEN_2,
            project_id=_PROJECT_ID,
        )
    assert snap_path.read_bytes() == before_bytes


def test_observation_transitions_to_registration_superseded_without_leaking_stale_data(tmp_path: Path) -> None:
    shared_root, store, task = _init_running_task(tmp_path, seed=402, lease_ttl_seconds=10.0)
    assert task.active_claim is not None and task.current_attempt is not None
    tid, aid, tok = task.task_id, task.current_attempt.attempt_id, task.active_claim.fencing_token

    publish_v3_snapshot(
        store,
        _make_req(tid, aid, tok, seq=1, current=50, observed_at=_T0_STR, message="live-metric"),
        actor=_GEN1_ACTOR,
        registration_generation=_GEN_1,
        project_id=_PROJECT_ID,
    )

    # Before supersession, observation sees the live snapshot.
    live_obs = observe_task_progress(store.layout, task, enable_pull=False)
    assert live_obs["status"] == "available"
    assert live_obs["source"] == "push"
    assert live_obs["reported_at"] == _T0_STR
    assert live_obs["advanced_at"] == _T0_STR
    assert len(json.dumps(live_obs).encode("utf-8")) <= MAX_SNAPSHOT_V3_BYTES

    # Supersede gen1 with gen2.
    store.register_machine(
        RegisterMachineRequest(
            machine_name=_MACHINE,
            runtime_id=_RT_2,
            shared_root=shared_root,
            registration_generation=_GEN_2,
            supersede_existing=True,
            lease_ttl_seconds=120.0,
            now_utc=_T0 + timedelta(seconds=120),
        ),
        actor=_CLI_ACTOR,
    )

    # Both task-level and attempt-level observation MUST report no_report / registration_superseded.
    sup_obs = observe_task_progress(store.layout, task, enable_pull=False)
    assert sup_obs["status"] == "unavailable"
    assert sup_obs["observation_state"] == "no_report"
    assert sup_obs["reason"] == "registration_superseded"
    assert "metrics" not in sup_obs or not sup_obs["metrics"]
    assert len(json.dumps(sup_obs).encode("utf-8")) <= MAX_SNAPSHOT_V3_BYTES

    att_obs = observe_attempt_progress(
        store.layout,
        task_id=tid,
        attempt_id=aid,
        fencing_token=tok,
        registration_generation=_GEN_1,
        machine_name=_MACHINE,
        task_phase="running",
        attempt_phase="running",
        enable_pull=False,
    )
    assert att_obs["status"] == "unavailable"
    assert att_obs["observation_state"] == "no_report"
    assert att_obs["reason"] == "registration_superseded"


def test_multiprocess_barrier_publish_vs_supersede_strictly_fenced(tmp_path: Path) -> None:
    shared_root, store, task = _init_running_task(tmp_path, seed=403, lease_ttl_seconds=10.0)
    assert task.active_claim is not None and task.current_attempt is not None
    tid, aid, tok = task.task_id, task.current_attempt.attempt_id, task.active_claim.fencing_token
    snap_path = progress_snapshot_path(store.layout, tid, aid)

    ctx = multiprocessing.get_context("fork")
    barrier = ctx.Barrier(2)
    out_q: Any = ctx.Queue()

    sup_at = _T0 + timedelta(seconds=120)
    p_pub = ctx.Process(
        target=_worker_publish_loop,
        args=(str(shared_root), tid.value, aid.attempt_number, tok.value, barrier, out_q),
    )
    p_sup = ctx.Process(target=_worker_supersede_reg, args=(str(shared_root), barrier, out_q, sup_at))
    try:
        p_pub.start()
        p_sup.start()
        p_pub.join(timeout=10.0)
        p_sup.join(timeout=10.0)
        assert p_pub.exitcode == 0
        assert p_sup.exitcode == 0
        results = dict((item[0], item[1:]) for item in (out_q.get(timeout=2.0), out_q.get(timeout=2.0)))
    finally:
        for proc in (p_pub, p_sup):
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2.0)
        out_q.close()
        out_q.join_thread()
    accepted_seqs, rejected, unexpected = results["publish"]
    sup_status, sup_gen = results["supersede"]
    assert unexpected == [], f"Unexpected errors during concurrent publish: {unexpected}"
    assert sup_status == "eligible" and sup_gen == _GEN_2.value
    assert len(accepted_seqs) + len(rejected) == 12
    rejected_seqs = [seq for seq, _ in rejected]
    rejected_codes = [code for _, code in rejected]
    # Monotonic cutoff: once superseded, no higher progress_seq may be accepted.
    if accepted_seqs and rejected_seqs:
        assert max(accepted_seqs) < min(rejected_seqs), (accepted_seqs, rejected)
    assert all(code == "registration_runtime_mismatch" for code in rejected_codes), rejected_codes

    # Accepted writes MUST be durably reflected in the snapshot; zero corrupt JSON <= 8 KiB.
    if accepted_seqs:
        assert snap_path.exists()
    if snap_path.exists():
        raw_bytes = snap_path.read_bytes()
        assert len(raw_bytes) <= MAX_SNAPSHOT_V3_BYTES
        decoded = validate_snapshot_v3(_CODEC.decode_object(raw_bytes, max_bytes=MAX_SNAPSHOT_V3_BYTES))
        assert decoded["progress_seq"] == max(accepted_seqs)
        assert decoded["task_id"] == tid.value
        assert decoded["attempt_id"] == aid.value

    # Post-barrier gen1 publish MUST fail with exact registration_runtime_mismatch code.
    with pytest.raises(kernel.ConflictError) as exc_post:
        publish_v3_snapshot(
            store,
            _make_req(tid, aid, tok, seq=99, current=99, observed_at=_T2_STR),
            actor=_GEN1_ACTOR,
            registration_generation=_GEN_1,
            project_id=_PROJECT_ID,
        )
    assert exc_post.value.code == "registration_runtime_mismatch"

    # Observation after supersession MUST report registration_superseded.
    obs = observe_task_progress(store.layout, task, enable_pull=False)
    assert obs["status"] == "unavailable"
    assert obs["observation_state"] == "no_report"
    assert obs["reason"] == "registration_superseded"
    store.locks.assert_stack_empty()
