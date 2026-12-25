"""Regression tests for Wave-2 audit fixes (A1 #16/#19/#21 and A2 #25/#26/#27/#31/#32)."""

from __future__ import annotations

import io
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from qqtools.plugins.qexp.agent.progress_mailbox import LiveAttemptRef, ProgressMailboxReader
from qqtools.plugins.qexp.app.cli.completion import complete_tokens
from qqtools.plugins.qexp.app.cli.parser import build_parser
from qqtools.plugins.qexp.app.notifications.delivery import _task_event
from qqtools.plugins.qexp.app.progress.projector import MAX_SNAPSHOT_V3_BYTES, publish_v3_snapshot
from qqtools.plugins.qexp.app.progress.pull_log import parse_progress_from_log_text
from qqtools.plugins.qexp.app.progress.reader import advancement_key_v3 as reader_advancement_key_v3
from qqtools.plugins.qexp.app.progress.reader import progress_snapshot_path
from qqtools.plugins.qexp.app.progress.reader import semantic_key_v3 as reader_semantic_key_v3
from qqtools.plugins.qexp.app.queries._task_io import observe_archived_progress, observe_live_progress
from qqtools.plugins.qexp.app.queries.facade import QueryFacade
from qqtools.plugins.qexp.app.queries.summary import _enrich_ps_rows
from qqtools.plugins.qexp.entry.cli import main as cli_main
from qqtools.plugins.qexp.isolation.contracts import PublishProgressRequestPayload
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AttemptId,
    AuthorityMode,
    Digest,
    Epoch,
    ExpectedRevision,
    FencingToken,
    Incarnation,
    Lane,
    MachineName,
    PlacementMode,
    PrincipalKind,
    ProjectId,
    Revision,
    RuntimeId,
    TaskId,
    TaskPlacement,
    TxId,
    VerifiedActor,
)
from qqtools.plugins.qexp.project.execution_lifecycle import (
    CommitTerminalRequest,
    ExecutionLifecycleService,
    TaskUpsertedEvent,
)
from qqtools.plugins.qexp.project.registration import RegisterMachineRequest
from qqtools.plugins.qexp.project.scope_fence import ScopeFenceStore
from qqtools.plugins.qexp.project.store import ProjectStore
from qqtools.plugins.qexp.project.task_cell import (
    TaskActiveClaim,
    TaskAggregate,
    TaskArchiveRef,
    TaskCellStore,
    TaskCurrentAttempt,
    TaskSchedulingState,
    TaskSpecRef,
)
from qqtools.plugins.qexp.project.tx import ProjectTx
from qqtools.plugins.qexp.storage import DurableStore, StrictJsonCodec, canonical_json_digest
from qqtools.qexp._wire_v3 import advancement_key_v3 as wire_advancement_key_v3
from qqtools.qexp._wire_v3 import semantic_key_v3 as wire_semantic_key_v3

_T0 = "2026-12-22T08:00:00Z"
_T1 = "2026-12-22T08:00:05Z"
_T2 = "2026-12-22T08:00:10Z"
_T3 = "2026-12-22T08:00:15Z"
_CODEC = StrictJsonCodec(max_depth=16)
_MACHINE = MachineName("gpu-01")
_PROJECT_ID = ProjectId("proj-audit-fixes")
_RUNTIME_ID = RuntimeId("c" * 64)
_REG_GEN = Incarnation("a" * 32)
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


def _make_v3_req(
    task_id: TaskId,
    attempt_id: AttemptId,
    fencing_token: FencingToken,
    *,
    seq: int,
    update_id: str,
    producer_context_id: str,
    stage: str = "train",
    current: int = 2,
    total: int = 10,
    unit: str = "batch",
    message: str | None = "running",
    overall: dict[str, Any] | None = None,
    metrics: dict[str, float] | None = None,
    completeness: dict[str, Any] | None = None,
) -> PublishProgressRequestPayload:
    payload = {
        "protocol_version": 3,
        "update_id": update_id,
        "activity": {"stage": stage, "current": current, "total": total, "unit": unit, "message": message},
        "overall": overall,
        "metrics": {"loss": 0.5} if metrics is None else metrics,
        "completeness": {"complete": True, "omitted_metrics": 0, "reasons": []}
        if completeness is None
        else completeness,
    }
    raw_json = _CODEC.encode_canonical_bytes(payload).decode("utf-8")
    return PublishProgressRequestPayload(
        task_id=task_id,
        attempt_id=attempt_id,
        fencing_token=fencing_token,
        producer_context_id=producer_context_id,
        progress_seq=seq,
        payload_json=raw_json,
        payload_digest=Digest(_CODEC.digest(payload)),
    )


def _seed_task(
    tmp_path: Path,
    *,
    seed: int = 1,
    phase: str = "running",
) -> tuple[ProjectStore, TaskAggregate]:
    durable = DurableStore(codec=_CODEC)
    shared_root = tmp_path / ".qexp"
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
        if phase == "running"
        else None
    )
    attempt = TaskCurrentAttempt(attempt_id=aid, attempt_number=1, phase="running") if phase == "running" else None
    agg = TaskAggregate(
        task_id=tid,
        name="audit-job",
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
        next_attempt_number=2 if phase == "running" else 1,
        active_claim=claim,
        current_attempt=attempt,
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
        expected_rev=ExpectedRevision(Revision(0)),
        tx_id=TxId(f"seed-{tid.value}"),
        build_update=lambda _cur: (agg, lambda: None, ()),
        actor=_AGENT_ACTOR,
        updated_at=_T0,
    )
    assert res.outcome == "won" and res.task is not None
    return store, res.task


def test_a1_16_a2_25_advancement_key_and_restart_freshness(tmp_path: Path) -> None:
    base = {
        "protocol_version": 3,
        "update_id": "u1",
        "activity": {"stage": "train", "current": 5, "total": 10, "unit": "batch", "message": "msg1"},
        "overall": {"current": 5, "total": 20, "unit": "batch", "label": "Epoch 1"},
        "metrics": {"loss": 1.0},
        "completeness": {"complete": True, "omitted_metrics": 0, "reasons": []},
    }
    meta_changed = {
        **base,
        "update_id": "u2",
        "activity": {**base["activity"], "message": "msg2"},
        "overall": {**base["overall"], "label": "Epoch 1b"},
        "metrics": {"loss": 0.4},
        "completeness": {"complete": False, "omitted_metrics": 1, "reasons": ["metric_limit"]},
    }
    assert wire_semantic_key_v3(base) != wire_semantic_key_v3(meta_changed)
    assert reader_semantic_key_v3(base) != reader_semantic_key_v3(meta_changed)
    assert wire_advancement_key_v3(base) == wire_advancement_key_v3(meta_changed)
    assert reader_advancement_key_v3(base) == reader_advancement_key_v3(meta_changed)

    overall_changed = {**base, "overall": {**base["overall"], "current": 6}}
    assert wire_advancement_key_v3(base) != wire_advancement_key_v3(overall_changed)
    assert reader_advancement_key_v3(base) != reader_advancement_key_v3(overall_changed)

    store, task = _seed_task(tmp_path, seed=10, phase="running")
    assert task.active_claim is not None and task.current_attempt is not None
    tid, aid, tok = task.task_id, task.current_attempt.attempt_id, task.active_claim.fencing_token
    snap_path = progress_snapshot_path(store.layout, tid, aid)
    durable = DurableStore(codec=_CODEC)

    req1 = _make_v3_req(
        tid,
        aid,
        tok,
        seq=10,
        update_id="upd-1",
        producer_context_id="inst-1:1",
        current=2,
        overall={"current": 2, "total": 20, "unit": "batch", "label": "Train"},
    )
    publish_v3_snapshot(store, req1, actor=_AGENT_ACTOR, registration_generation=_REG_GEN, now_utc=_T0)

    # Daemon restart (new producer_context_id, higher startup_sequence) with unchanged source_update_id:
    # neither reported_at nor advanced_at may be stamped with _T1.
    req_restart = _make_v3_req(
        tid,
        aid,
        tok,
        seq=2_000_000_010,
        update_id="upd-1",
        producer_context_id="inst-2:2",
        current=2,
        overall={"current": 2, "total": 20, "unit": "batch", "label": "Train"},
    )
    publish_v3_snapshot(store, req_restart, actor=_AGENT_ACTOR, registration_generation=_REG_GEN, now_utc=_T1)
    snap1 = durable.read_json_limited(snap_path, max_bytes=MAX_SNAPSHOT_V3_BYTES)
    assert snap1["reported_at"] == _T0
    assert snap1["advanced_at"] == _T0
    assert snap1["producer_context_id"] == "inst-2:2"

    # New update_id with metric/message/label/completeness-only changes updates reported_at but NOT advanced_at.
    req_meta = _make_v3_req(
        tid,
        aid,
        tok,
        seq=2_000_000_011,
        update_id="upd-2",
        producer_context_id="inst-2:2",
        current=2,
        message="still running",
        overall={"current": 2, "total": 20, "unit": "batch", "label": "Train (slow)"},
        metrics={"loss": 0.25},
        completeness={"complete": False, "omitted_metrics": 1, "reasons": ["metric_limit"]},
    )
    publish_v3_snapshot(store, req_meta, actor=_AGENT_ACTOR, registration_generation=_REG_GEN, now_utc=_T2)
    snap2 = durable.read_json_limited(snap_path, max_bytes=MAX_SNAPSHOT_V3_BYTES)
    assert snap2["reported_at"] == _T2
    assert snap2["advanced_at"] == _T0

    # New update_id with overall counter change updates both reported_at and advanced_at.
    req_adv = _make_v3_req(
        tid,
        aid,
        tok,
        seq=2_000_000_012,
        update_id="upd-3",
        producer_context_id="inst-2:2",
        current=2,
        overall={"current": 3, "total": 20, "unit": "batch", "label": "Train (slow)"},
    )
    publish_v3_snapshot(store, req_adv, actor=_AGENT_ACTOR, registration_generation=_REG_GEN, now_utc=_T3)
    snap3 = durable.read_json_limited(snap_path, max_bytes=MAX_SNAPSHOT_V3_BYTES)
    assert snap3["reported_at"] == _T3
    assert snap3["advanced_at"] == _T3


def test_a1_19_queued_retry_cancel_does_not_attribute_prior_attempt(tmp_path: Path) -> None:
    store, task = _seed_task(tmp_path, seed=20, phase="running")
    assert task.active_claim is not None and task.current_attempt is not None
    tid, aid, tok = task.task_id, task.current_attempt.attempt_id, task.active_claim.fencing_token

    # Publish v3 progress during attempt 1, then fail attempt 1 via TaskLifecycleService.
    req = _make_v3_req(tid, aid, tok, seq=5, update_id="upd-fail", producer_context_id="inst-1:1", current=4)
    publish_v3_snapshot(store, req, actor=_AGENT_ACTOR, registration_generation=_REG_GEN, now_utc=_T0)

    durable = DurableStore(codec=_CODEC)
    lifecycle = ExecutionLifecycleService(
        store.layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=store.locks,
        require_class_a_for_multiwriter=False,
    )
    term_out = lifecycle.commit_terminal(
        CommitTerminalRequest(
            task_id=tid,
            attempt_id=aid,
            fencing_token=tok,
            terminal_phase="failed",
            exit_code=2,
            reason="nonzero_exit",
            completed_at=_T1,
        ),
        actor=_AGENT_ACTOR,
    )
    assert term_out.status == "committed" and term_out.task is not None
    assert term_out.task.last_archive_ref is not None

    # Retry back to queued, then cancel while still queued (no new attempt).
    queued_task = lifecycle.retry_task(tid, actor=_CLI_ACTOR, updated_at=_T2)
    assert queued_task.phase == "queued"
    assert queued_task.last_archive_ref is not None

    with store.locks.exclusive(store.locks.task_key(tid)):
        cur = store.reader.read_task(tid)
        assert cur is not None
        cancelled_task, _, events, changed = lifecycle.cancel_task_in_tx(
            cur,
            terminate_running=False,
            tx_id=TxId("tx-queued-cancel"),
            actor=_CLI_ACTOR,
            updated_at=_T3,
        )
    assert changed is True
    assert cancelled_task.phase == "cancelled"
    assert cancelled_task.last_archive_ref is not None
    assert len(events) == 1
    upserted = events[0]
    assert isinstance(upserted, TaskUpsertedEvent)

    notif = _task_event(upserted, store.layout, _PROJECT_ID.value, _MACHINE.value, store=durable)
    assert notif is not None
    assert notif.phase == "cancelled"
    assert notif.attempt_id != aid.value
    assert "queued-cancel" in notif.attempt_id
    assert notif.exit_code is None
    assert notif.execution_machine_name is None
    assert notif.execution_started_at is None
    assert notif.duration_ms is None

    # Terminal progress reader must also refuse stale attempt-1 archive for queued-retry cancel.
    facade = QueryFacade(runtime_root=None)
    assert observe_archived_progress(facade, store.layout, cancelled_task) is None
    assert observe_live_progress(facade, store.layout, cancelled_task, False, None, 65536, 0.3) is None


def test_a1_21_mailbox_forget_attempt_evicts_high_water_and_errors(tmp_path: Path) -> None:
    reader = ProgressMailboxReader(tmp_path, startup_sequence=1, clock=lambda: _T0)
    tid1, tid2 = _task_id(30), _task_id(31)
    aid1, aid2 = AttemptId(tid1, 1), AttemptId(tid2, 1)
    ref1 = LiveAttemptRef(_PROJECT_ID, tid1, aid1, FencingToken(1), mailbox_path=tmp_path / "m1.json")
    ref2 = LiveAttemptRef(_PROJECT_ID, tid2, aid2, FencingToken(1), mailbox_path=tmp_path / "missing.json")
    valid_v3 = {
        "protocol_version": 3,
        "update_id": "u-7",
        "local_seq": 7,
        "activity": {"stage": "train", "current": 7, "total": 100, "unit": "step", "message": None},
        "overall": None,
        "metrics": {"loss": 0.5},
        "completeness": {"complete": True, "omitted_metrics": 0, "reasons": []},
    }
    (tmp_path / "m1.json").write_text(json.dumps(valid_v3), encoding="utf-8")

    samples = reader.poll_batch([ref1, ref2])
    assert len(samples) == 1
    assert ref1.attempt_key in reader._last_local_seq
    assert ref2.attempt_key in reader.last_errors

    reader.forget_attempt(ref1.attempt_key)
    reader.forget_attempt(_PROJECT_ID, aid2)
    assert ref1.attempt_key not in reader._last_local_seq
    assert ref2.attempt_key not in reader.last_errors
    assert not reader.is_halted_overflow(ref1.attempt_key)


def test_a2_26_enrich_ps_rows_populates_terminal_archived_progress(tmp_path: Path) -> None:
    store, task = _seed_task(tmp_path, seed=40, phase="running")
    assert task.active_claim is not None and task.current_attempt is not None
    tid, aid, tok = task.task_id, task.current_attempt.attempt_id, task.active_claim.fencing_token

    req = _make_v3_req(tid, aid, tok, seq=3, update_id="upd-done", producer_context_id="inst-1:1", current=10)
    publish_v3_snapshot(store, req, actor=_AGENT_ACTOR, registration_generation=_REG_GEN, now_utc=_T0)

    durable = DurableStore(codec=_CODEC)
    lifecycle = ExecutionLifecycleService(
        store.layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=store.locks,
        require_class_a_for_multiwriter=False,
    )
    term_out = lifecycle.commit_terminal(
        CommitTerminalRequest(
            task_id=tid,
            attempt_id=aid,
            fencing_token=tok,
            terminal_phase="succeeded",
            exit_code=0,
            completed_at=_T1,
        ),
        actor=_AGENT_ACTOR,
    )
    assert term_out.status == "committed" and term_out.task is not None
    done_task = term_out.task
    assert done_task.rev is not None

    facade = QueryFacade(runtime_root=None)
    row = {
        "task_id": tid.value,
        "phase": "succeeded",
        "source_task_rev": done_task.rev.value,
        "current_attempt_id": None,
    }
    enriched = facade.run_read_only(lambda: _enrich_ps_rows(facade, store.layout, store.reader, [row], budget=[10]))
    assert len(enriched) == 1
    assert enriched[0]["progress"]["activity"]["current"] == 10
    assert enriched[0]["progress"]["source"] == "push"


def test_a2_27_qpipeline_validation_progress_visible_to_pull() -> None:
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from qqtools.plugins.qpipeline.runner.agent import RunningAgent
    from qqtools.plugins.qpipeline.runner.contracts import ObserverBindings, Stage
    from qqtools.plugins.qpipeline.runner.runner_utils.progress import ProgressTracker

    messages: list[str] = []
    logger = SimpleNamespace(info=messages.append, warning=messages.append)
    tracker = ProgressTracker(logger=logger, print_freq=2, render_type="plain", rank=0)
    hub = ObserverBindings(logger=logger)
    hub.bind("progress_tick", tracker.on_progress_tick)
    hub.bind("table_update", tracker.on_table_update)
    hub.bind("evaluation_started", tracker.on_eval_start)
    hub.bind("evaluation_committed", tracker.on_eval_end)
    hub.freeze()

    agent = RunningAgent.__new__(RunningAgent)
    agent.config = SimpleNamespace(print_freq=2, distributed=False)
    agent.device = torch.device("cpu")
    agent.logger = logger
    agent.observers = hub
    agent.state = SimpleNamespace(epoch=1, global_step=12)
    agent.task = SimpleNamespace(
        has_implemented=lambda _name: False,
        batch_metric=lambda _out, _batch: {"loss": 0.25},
    )
    agent._prepare_batch = lambda b: b
    agent._forward_batch = lambda model, b: (model(b[0]), b)

    loader = DataLoader(TensorDataset(torch.zeros(5, 2)), batch_size=1)
    model = torch.nn.Linear(2, 1)
    agent._evaluate_loader(model, loader, stage=Stage.VAL)

    val_lines = [m for m in messages if m.startswith("[Val] ")]
    # 5 batches with print_freq=2 -> batches 2, 4, and final 5.
    assert len(val_lines) == 3
    parsed = parse_progress_from_log_text(
        f"[2026-12-22T08:00:00Z] {val_lines[-1]}\n",
        task_id="0123456789ab",
        attempt_id="0123456789ab-attempt-1",
        attempt_number=1,
        machine_name="gpu-01",
    )
    assert parsed is not None
    assert parsed["progress"]["activity"]["stage"] == "validation"
    assert parsed["progress"]["activity"]["current"] == 5
    assert parsed["progress"]["activity"]["total"] == 5


def test_a2_31_fast_path_use_parse_error_emits_json() -> None:
    out = io.StringIO()
    err = io.StringIO()
    rc = cli_main(["use", "--bogus-flag", "--json"], stdout=out, stderr=err)
    assert rc == 2
    assert err.getvalue() == ""
    payload = json.loads(out.getvalue())
    assert payload["ok"] is False
    assert payload["error"]["code"] == "usage_error"
    assert payload["error"]["exit_code"] == 2


def test_a2_32_completion_excludes_unsupported_all_handle() -> None:
    parser = build_parser()
    for cmd in ("cancel", "retry", "wait"):
        cands = complete_tokens(["qexp", cmd, "@"], cword=2, parser=parser)
        assert "@all" not in cands
