"""End-to-end integration tests for ``app.queries.tasks`` and ``app.queries.summary``."""

from __future__ import annotations

import os
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.app.progress.projector import publish_v3_snapshot
from qqtools.plugins.qexp.app.queries import CoverageState, QueryFacade
from qqtools.plugins.qexp.app.queries.summary import (
    build_history_page,
    build_ps_summary,
    explain_task_readiness,
    inspect_project_status,
)
from qqtools.plugins.qexp.app.queries.tasks import (
    build_task_why,
    inspect_current_task,
    inspect_task,
    list_task_attempts,
    list_tasks,
    list_tasks_page,
    read_task_log_range,
    show_task_attempt,
)
from qqtools.plugins.qexp.isolation.contracts import PublishProgressRequestPayload
from qqtools.plugins.qexp.project.submission import SubmissionItemInput
from qqtools.plugins.qexp.projections.coverage import ProjectionReasonCode
from qqtools.plugins.qexp.projections.observation import ObservationIndex, observation_shard_hex

_T0 = datetime(2026, 12, 22, 8, 0, 0, tzinfo=timezone.utc)
_T1 = _T0 + timedelta(seconds=10)
_T2 = _T0 + timedelta(seconds=20)
_T3 = _T0 + timedelta(seconds=30)
_T4 = _T0 + timedelta(seconds=40)
_PROJECT_ID = kernel.ProjectId("proj-q02-test")
_MACHINE = kernel.MachineName("gpu-01")
_RUNTIME_ID = kernel.RuntimeId("c" * 64)
_REG_GEN = kernel.Incarnation("a" * 32)
_HOST_ID = kernel.HostId("host-gpu-01")
_BOOT_ID = kernel.BootId("12345678-1234-5678-1234-567812345678")
_PID_NS = 4026531836
_CODEC = storage.StrictJsonCodec(max_depth=16)


def _agent_actor() -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.LIVE_AGENT,
        machine_name=_MACHINE,
        runtime_id=_RUNTIME_ID,
        executor_epoch=kernel.Epoch(1),
        registration_generation=_REG_GEN,
    )


def _cli_actor() -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=_MACHINE)


def _runner_actor() -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(kernel.PrincipalKind.RUNNER, machine_name=_MACHINE)


def _tid(seed: int) -> kernel.TaskId:
    return kernel.TaskId.from_entropy(seed.to_bytes(8, "big"))


def _clock(ts: datetime, obs_id: str = "obs-1") -> kernel.ClockObservation:
    return kernel.ClockObservation(
        observation_id=obs_id,
        provider=kernel.ClockProviderKind.CHRONY,
        observed_at=ts,
        monotonic_observed_at=10.0,
        boot_id=_BOOT_ID,
        lower_error_seconds=-0.002,
        upper_error_seconds=0.002,
        max_drift_rate=1e-6,
        provider_margin_seconds=0.001,
    )


def _submit_task(
    store: project.ProjectStore,
    tid: kernel.TaskId,
    name: str,
    *,
    op_suffix: str,
    depends_on: tuple[kernel.TaskId, ...] = (),
) -> None:
    actor = _cli_actor()
    item = SubmissionItemInput(
        task_id=tid,
        name=name,
        command=("python3", "-c", "print('ok')"),
        working_directory="/tmp",
        placement=kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(_MACHINE,)),
        depends_on_task_ids=depends_on,
    )
    prepared = store.prepare_submission(
        project.SubmissionRequest(
            items=(item,),
            idempotency_key=f"idem-{op_suffix}",
            operation_id=kernel.OperationId(f"op-{op_suffix}"),
        ),
        actor=actor,
        updated_at=_T0,
    )
    res = store.continue_submission(
        prepared.operation_id,
        kernel.ExpectedRevision(prepared.prepared_rev),
        actor=actor,
        updated_at=_T0,
    )
    assert res.status == "committed"


def _claim_and_start(
    store: project.ProjectStore,
    tid: kernel.TaskId,
    *,
    tag: str,
    pid: int,
    claim_at: datetime = _T1,
) -> tuple[kernel.AttemptId, kernel.FencingToken, kernel.ProcessIdentity]:
    agent = _agent_actor()
    runner = _runner_actor()
    acq_id = kernel.AcquisitionId(f"acq-{tag}")
    launch_id = kernel.LaunchId(f"launch-{tag}")
    claim = store.commit_claim(
        project.CommitClaimRequest(
            task_id=tid,
            tx_id=kernel.TxId(f"tx-claim-{tag}"),
            machine_name=_MACHINE,
            acquisition_id=acq_id,
            assigned_gpus=(0,),
            authority_mode=kernel.AuthorityMode.BOUNDED_LEASE,
            clock_observation=_clock(claim_at, f"obs-claim-{tag}"),
            lease_ttl_seconds=600.0,
            updated_at=claim_at,
        ),
        actor=agent,
    )
    assert claim.status == "committed" and claim.active_claim is not None, claim
    aid = claim.active_claim.attempt_id
    ftok = claim.active_claim.fencing_token
    auth = store.authorize_launch(
        project.AuthorizeLaunchRequest(
            task_id=tid,
            tx_id=kernel.TxId(f"tx-auth-{tag}"),
            attempt_id=aid,
            fencing_token=ftok,
            machine_name=_MACHINE,
            acquisition_id=acq_id,
            launch_id=launch_id,
            launch_handoff_timeout_seconds=120.0,
            caller_clock=_clock(claim_at, f"obs-auth-{tag}"),
            updated_at=claim_at,
        ),
        actor=agent,
    )
    assert auth.status == "authorized", auth
    claimant = kernel.LaunchClaimant(
        runtime_id=_RUNTIME_ID,
        project_id=_PROJECT_ID,
        binding_gen=_REG_GEN,
        acquisition_id=acq_id,
        attempt_id=aid,
        fencing_token=ftok,
        launch_id=launch_id,
        runner_nonce=kernel.Nonce(f"{pid:032x}"),
        host_id=_HOST_ID,
        boot_id=_BOOT_ID,
        pid_ns=_PID_NS,
        wrapper_pid=pid,
        wrapper_start_ticks=pid * 10,
    )
    consumed = store.consume_launch(claimant, actor=runner, updated_at=claim_at)
    assert consumed.status is kernel.ConsumeLaunchStatus.FIRST_GRANTED, consumed
    proc_id = kernel.ProcessIdentity(
        host_id=_HOST_ID,
        boot_id=_BOOT_ID,
        pid_ns=_PID_NS,
        wrapper_pid=pid,
        wrapper_start_ticks=pid * 10,
        process_group_id=pid,
        process_group_start_ticks=pid * 10,
    )
    synced = store.sync_running_attempt(
        project.SyncRunningRequest(
            task_id=tid,
            attempt_id=aid,
            fencing_token=ftok,
            process_identity=proc_id,
            launch_claimant=claimant,
            tx_id=kernel.TxId(f"tx-run-{tag}"),
            running_at=claim_at,
        ),
        actor=agent,
    )
    assert synced.status == "committed", synced
    return aid, ftok, proc_id


def _finish_task(
    store: project.ProjectStore,
    tid: kernel.TaskId,
    aid: kernel.AttemptId,
    ftok: kernel.FencingToken,
    proc_id: kernel.ProcessIdentity,
    *,
    tag: str,
    phase: str,
    exit_code: int,
    completed_at: datetime,
    reason: str | None = None,
) -> None:
    out = store.commit_terminal(
        project.CommitTerminalRequest(
            task_id=tid,
            attempt_id=aid,
            fencing_token=ftok,
            terminal_phase=phase,  # type: ignore[arg-type]
            tx_id=kernel.TxId(f"tx-term-{tag}"),
            completed_at=completed_at,
            exit_code=exit_code,
            reason=reason,
            process_identity=proc_id,
        ),
        actor=_agent_actor(),
    )
    assert out.status == "committed", out


def _write_log(layout: project.ProjectLayout, tid: kernel.TaskId, aid: kernel.AttemptId, text: str) -> Path:
    path = layout.attempt_log_file(tid, aid)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _rebuild_all_obs(
    layout: project.ProjectLayout, proj_store: project.ProjectStore, dstore: storage.DurableStore
) -> None:
    obs_index = ObservationIndex(
        layout, project_id=_PROJECT_ID, storage=dstore, locks=proj_store.locks, project_store=proj_store
    )
    actor = _agent_actor()
    for idx in range(project.OBSERVATION_SHARD_COUNT):
        obs_index.rebuild_shard(f"{idx:02x}", actor=actor, updated_at=_T4)


def _push_v3(
    proj_store: project.ProjectStore,
    tid: kernel.TaskId,
    aid: kernel.AttemptId,
    ftok: kernel.FencingToken,
) -> None:
    payload = {
        "protocol_version": 3,
        "update_id": "upd-1",
        "activity": {"stage": "train", "current": 4, "total": 10, "unit": "epoch", "message": "epoch 4"},
        "overall": {"current": 4, "total": 10, "unit": "epoch", "label": "train"},
        "metrics": {"loss": 0.42},
        "completeness": {"complete": True, "omitted_metrics": 0, "reasons": []},
    }
    raw_json = _CODEC.encode_canonical_bytes(payload, max_bytes=8_192, record_type="progress_v3.payload").decode(
        "utf-8"
    )
    req = PublishProgressRequestPayload(
        task_id=tid,
        attempt_id=aid,
        fencing_token=ftok,
        producer_context_id="ctx-q02",
        progress_seq=1_000_000_001,
        payload_json=raw_json,
        payload_digest=kernel.Digest(_CODEC.digest(payload)),
    )
    res = publish_v3_snapshot(
        proj_store,
        req,
        actor=_agent_actor(),
        registration_generation=_REG_GEN,
        now_utc=kernel.format_utc_seconds(_T2),
    )
    assert res.accepted_progress_seq == 1_000_000_001, res


def _build_fixture(tmp_path: Path) -> dict[str, Any]:
    dstore = storage.DurableStore()
    root = tmp_path / "shared" / ".qexp"
    proj_store = project.ProjectStore(root, storage=dstore, require_class_a_for_multiwriter=False, now_fn=lambda: _T1)
    agent = _agent_actor()
    proj_store.initialize_project(actor=agent, project_id=_PROJECT_ID, updated_at=_T0)
    proj_store.register_machine(
        project.RegisterMachineRequest(
            machine_name=_MACHINE,
            runtime_id=_RUNTIME_ID,
            shared_root=root,
            host_id=_HOST_ID,
            registration_generation=_REG_GEN,
            now_utc=_T0,
        ),
        actor=agent,
    )
    layout = proj_store.layout

    t_run_push = _tid(1)
    t_run_pull = _tid(2)
    t_run_bad = _tid(3)
    t_failed = _tid(4)
    t_succ = _tid(5)
    t_paused = _tid(6)
    t_ready = _tid(7)
    t_blocked = _tid(8)

    for tid, name, suffix in (
        (t_run_push, "run-push", "runpush"),
        (t_run_pull, "run-pull", "runpull"),
        (t_run_bad, "run-bad-push", "runbad"),
        (t_failed, "failed-job", "failed"),
        (t_succ, "succ-job", "succ"),
        (t_paused, "paused-job", "paused"),
        (t_ready, "ready-job", "ready"),
    ):
        _submit_task(proj_store, tid, name, op_suffix=suffix)
    _submit_task(proj_store, t_blocked, "blocked-job", op_suffix="blocked", depends_on=(t_failed,))

    proj_store.pause_tasks(
        (t_paused,),
        tx_id=kernel.TxId("tx-pause-1"),
        actor=_cli_actor(),
        updated_at=_T1,
    )

    a_push, f_push, _ = _claim_and_start(proj_store, t_run_push, tag="push", pid=1001, claim_at=_T1)
    _push_v3(proj_store, t_run_push, a_push, f_push)
    _write_log(layout, t_run_push, a_push, "line1\nline2\n")

    a_pull, _, _ = _claim_and_start(proj_store, t_run_pull, tag="pull", pid=1011, claim_at=_T1)
    _write_log(
        layout,
        t_run_pull,
        a_pull,
        "2026-12-22T08:00:10Z [Train] Epoch 1/5 Batch 2/10 loss=0.9\n"
        "2026-12-22T08:00:20Z [Train] Epoch 1/5 Batch 4/10 loss=0.7\n",
    )

    a_bad, _, _ = _claim_and_start(proj_store, t_run_bad, tag="bad", pid=1021, claim_at=_T1)
    bad_snap = layout.task_progress_dir(t_run_bad) / f"{a_bad.value}.json"
    bad_snap.parent.mkdir(parents=True, exist_ok=True)
    bad_snap.write_text("{corrupt-json", encoding="utf-8")

    a_fail, f_fail, p_fail = _claim_and_start(proj_store, t_failed, tag="fail", pid=1031, claim_at=_T1)
    fail_log_lines = "".join(f"step {i}\n" for i in range(1, 20)) + "RuntimeError: CUDA out of memory\n"
    _write_log(layout, t_failed, a_fail, fail_log_lines)
    _finish_task(
        proj_store,
        t_failed,
        a_fail,
        f_fail,
        p_fail,
        tag="fail",
        phase="failed",
        exit_code=137,
        completed_at=_T3,
        reason="process_exit_nonzero",
    )

    a_succ, f_succ, p_succ = _claim_and_start(proj_store, t_succ, tag="succ", pid=1041, claim_at=_T1)
    _write_log(layout, t_succ, a_succ, "done ok\n")
    _finish_task(
        proj_store,
        t_succ,
        a_succ,
        f_succ,
        p_succ,
        tag="succ",
        phase="succeeded",
        exit_code=0,
        completed_at=_T4,
    )

    _rebuild_all_obs(layout, proj_store, dstore)
    return {
        "root": root,
        "layout": layout,
        "store": dstore,
        "proj_store": proj_store,
        "t_run_push": t_run_push,
        "a_push": a_push,
        "t_run_pull": t_run_pull,
        "a_pull": a_pull,
        "t_run_bad": t_run_bad,
        "a_bad": a_bad,
        "t_failed": t_failed,
        "a_fail": a_fail,
        "t_succ": t_succ,
        "a_succ": a_succ,
        "t_paused": t_paused,
        "t_ready": t_ready,
        "t_blocked": t_blocked,
    }


def _chmod_tree(root: Path, dir_mode: int, file_mode: int) -> None:
    for dirpath, dirnames, filenames in os.walk(root, topdown=False):
        dp = Path(dirpath)
        for fname in filenames:
            fp = dp / fname
            if not fp.is_symlink():
                os.chmod(fp, file_mode)
        os.chmod(dp, dir_mode)


def _snapshot_tree(root: Path) -> set[str]:
    return sorted(os.fspath(p.relative_to(root)) for p in root.rglob("*"))  # type: ignore[return-value]


def test_tasks_inspect_progress_arbitration_and_concurrent_fence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fx = _build_fixture(tmp_path)
    facade = QueryFacade(shared_root=fx["root"], process_wide_guard=True)

    # Push v3 wins and never invokes pull_fn.
    pull_calls = 0

    def _forbid_pull() -> dict[str, Any] | None:
        nonlocal pull_calls
        pull_calls += 1
        return None

    push_view = inspect_task(facade, fx["t_run_push"], pull_fn=_forbid_pull)
    assert push_view.observation_state == "available"
    assert push_view.coverage.state is CoverageState.VERIFIED
    assert push_view.progress is not None
    assert push_view.progress.status == "available"
    assert push_view.progress.source == "push"
    assert push_view.progress.protocol_version == 3
    assert push_view.progress.metrics["loss"] == 0.42  # type: ignore[index]
    assert push_view.current_attempt is not None
    assert push_view.current_attempt.gpu_ids == (0,)
    assert pull_calls == 0
    assert push_view.to_dict()["task_id"] == fx["t_run_push"].value

    # No Push snapshot falls back to Pull on live running task.
    pull_view = inspect_current_task(facade, fx["t_run_pull"])
    assert pull_view.progress is not None
    assert pull_view.progress.status == "available"
    assert pull_view.progress.source == "log"
    assert pull_view.progress.activity["current"] == 4  # type: ignore[index]

    # Corrupt Push snapshot returns unavailable and NEVER falls back to Pull.
    bad_view = inspect_task(facade, fx["t_run_bad"], pull_fn=_forbid_pull)
    assert bad_view.progress is not None
    assert bad_view.progress.status == "unavailable"
    assert bad_view.progress.reason is not None
    assert bad_view.progress.reason.code == "invalid_snapshot"
    assert pull_calls == 0

    # Queued and terminal tasks NEVER pull.
    queued_view = inspect_task(facade, fx["t_ready"], pull_fn=_forbid_pull)
    assert queued_view.progress is not None
    assert queued_view.progress.detail == "pending"
    fail_view = inspect_task(facade, fx["t_failed"], pull_fn=_forbid_pull)
    assert fail_view.progress is None
    assert fail_view.current_attempt is not None
    assert fail_view.current_attempt.exit_code == 137
    succ_view = inspect_task(facade, fx["t_succ"], pull_fn=_forbid_pull)
    assert succ_view.progress is None
    assert succ_view.current_attempt is not None
    assert succ_view.current_attempt.exit_code == 0
    assert pull_calls == 0

    # Blocked task exposes dependencies & blocking_dependencies.
    blocked_view = inspect_task(facade, fx["t_blocked"])
    assert blocked_view.dependencies == (fx["t_failed"].value,)
    assert blocked_view.blocking_dependencies == (fx["t_failed"].value,)

    # Missing & invalid task IDs.
    missing = inspect_task(facade, _tid(999))
    assert missing.observation_state == "unavailable"
    assert missing.reason == kernel.ReasonRef("query", "task_not_found")
    bad_id = inspect_task(facade, "bad id!!")
    assert bad_id.observation_state == "unavailable"
    assert bad_id.coverage.state is CoverageState.UNVERIFIED

    # Simulated concurrent transition between read 1 and read 2 triggers signature fence.
    orig_read_task = project.ProjectTruthReader.read_task
    calls: dict[str, int] = {}

    def _racy_read_task(self: project.ProjectTruthReader, tid: kernel.TaskId, *, ensure_durable: bool = False):
        agg = orig_read_task(self, tid, ensure_durable=ensure_durable)
        if tid == fx["t_run_push"] and agg is not None:
            cnt = calls.get(tid.value, 0) + 1
            calls[tid.value] = cnt
            if cnt == 2:
                return replace(agg, phase="failed", phase_changed_at=kernel.format_utc_seconds(_T4))
        return agg

    monkeypatch.setattr(project.ProjectTruthReader, "read_task", _racy_read_task)
    racy = inspect_current_task(facade, fx["t_run_push"])
    assert racy.observation_state == "unavailable"
    assert racy.reason == kernel.ReasonRef("query", "concurrent_transition")
    assert racy.coverage.verdict is kernel.ProofVerdict.STALE
    assert racy.to_dict()["observation_state"] == "unavailable"


def test_tasks_list_why_attempts_and_logs(tmp_path: Path) -> None:
    fx = _build_fixture(tmp_path)
    facade = QueryFacade(shared_root=fx["root"], process_wide_guard=True)

    # list_tasks & list_tasks_page pagination
    all_list = list_tasks(facade, limit=50)
    assert all_list.coverage.state is CoverageState.VERIFIED
    assert all_list.total_matched == 8
    assert len(all_list.items) == 8

    running_list = list_tasks(facade, phase="running")
    assert running_list.total_matched == 3

    p1 = list_tasks_page(facade, page_size=3)
    assert len(p1.items) == 3 and p1.has_more and p1.next_cursor is not None
    p2 = list_tasks_page(facade, page_size=3, cursor=p1.next_cursor)
    assert len(p2.items) == 3 and p2.has_more and p2.next_cursor is not None
    p3 = list_tasks_page(facade, page_size=3, cursor=p2.next_cursor)
    assert len(p3.items) == 2 and not p3.has_more and p3.next_cursor is None
    seen = [it["task_id"] for pg in (p1, p2, p3) for it in pg.items]
    assert len(seen) == len(set(seen)) == 8

    # build_task_why
    why_fail = build_task_why(facade, fx["t_failed"], failure_log_tail_bytes=128)
    assert why_fail.coverage.state is CoverageState.VERIFIED
    assert why_fail.phase == "failed"
    assert why_fail.failure_log_tail is not None
    assert "CUDA out of memory" in why_fail.failure_log_tail
    assert why_fail.last_attempt is not None and why_fail.last_attempt.exit_code == 137
    assert any("retry" in (h.command or "") for h in why_fail.hints)

    why_blocked = build_task_why(facade, fx["t_blocked"])
    assert not why_blocked.ready
    assert why_blocked.blocking_dependencies == (fx["t_failed"].value,)
    assert any(fx["t_failed"].value in (h.command or "") for h in why_blocked.hints)

    why_paused = build_task_why(facade, fx["t_paused"])
    assert not why_paused.ready and "task_paused" in why_paused.reasons
    assert any("resume" in (h.command or "") for h in why_paused.hints)

    why_ready = build_task_why(facade, fx["t_ready"])
    assert why_ready.ready and why_ready.to_dict()["ready"] is True

    # attempts
    att_list = list_task_attempts(facade, fx["t_failed"])
    assert att_list.coverage.state is CoverageState.VERIFIED
    assert att_list.total_count == 1
    assert att_list.attempts[0].attempt_id == fx["a_fail"].value

    att_detail = show_task_attempt(facade, fx["t_failed"], fx["a_fail"])
    assert att_detail is not None
    assert att_detail.exit_code == 137 and att_detail.gpu_ids == (0,)
    assert att_detail.log_path is not None

    live_detail = show_task_attempt(facade, fx["t_run_push"])
    assert live_detail is not None and live_detail.progress is not None
    assert live_detail.progress.source == "push"

    # logs: tail, offset range, and symlink rejection
    tail = read_task_log_range(facade, fx["t_failed"], tail_bytes=40)
    assert tail.coverage.state is CoverageState.VERIFIED
    assert "CUDA out of memory" in tail.content and tail.eof is True

    r1 = read_task_log_range(facade, fx["t_failed"], offset=0, max_bytes=10)
    assert r1.bytes_read == 10 and r1.eof is False and r1.total_bytes is not None
    r2 = read_task_log_range(facade, fx["t_failed"], offset=10, max_bytes=65_536)
    assert r2.eof is True and "CUDA out of memory" in (r1.content + r2.content)

    # Symlink log rejected
    sym_tid, sym_aid = fx["t_ready"], kernel.AttemptId(task_id=fx["t_ready"], attempt_number=1)
    sym_path = fx["layout"].attempt_log_file(sym_tid, sym_aid)
    sym_path.parent.mkdir(parents=True, exist_ok=True)
    target = tmp_path / "secret.txt"
    target.write_text("secret", encoding="utf-8")
    os.symlink(target, sym_path)
    sym_view = read_task_log_range(facade, sym_tid, attempt_id=sym_aid)
    assert sym_view.coverage.state is CoverageState.UNVERIFIED
    assert sym_view.reason == kernel.ReasonRef("query", "unsafe_log_path")
    assert sym_view.content == ""


def test_summary_history_project_status_and_readiness(tmp_path: Path) -> None:
    fx = _build_fixture(tmp_path)
    facade = QueryFacade(shared_root=fx["root"], process_wide_guard=True)

    ps = build_ps_summary(facade, now_utc=datetime(2026, 12, 22, 12, 0, 0, tzinfo=timezone.utc))
    assert ps.coverage.state is CoverageState.VERIFIED
    assert ps.total_tasks == 8
    assert ps.paused_queued_count == 1
    assert ps.phase_counts["running"] == 3
    assert ps.phase_counts["queued"] == 3
    assert ps.phase_counts["failed"] == 1
    assert ps.phase_counts["succeeded"] == 1
    assert len(ps.recent_failed_sample) == 1
    assert len(ps.recent_terminal_sample) == 1
    assert ps.to_dict()["total_tasks"] == 8
    # Running rows are enriched read-only with live start timestamp & push-v3 progress when available.
    from collections.abc import Mapping

    by_id = {row["task_id"]: row for row in ps.active_sample}
    run_push = by_id[fx["t_run_push"].value]
    assert isinstance(run_push.get("started_at"), str) and run_push["started_at"]
    assert isinstance(run_push.get("progress"), Mapping) and run_push["progress"].get("overall") is not None
    assert run_push["progress"].get("source") == "push"
    # Running task without Push snapshot falls back to bounded log-tail Pull with global overall + ETA.
    run_pull = by_id[fx["t_run_pull"].value]
    assert isinstance(run_pull.get("progress"), Mapping)
    assert run_pull["progress"].get("source") == "log"
    assert run_pull["progress"].get("overall") == {"current": 4, "total": 50, "unit": "batch", "label": "Training"}
    assert run_pull["progress"].get("eta_seconds") == pytest.approx(230.0)
    # Corrupt Push snapshot surfaces as structured unavailable and is never masked by Pull fallback in ps.
    run_bad = by_id[fx["t_run_bad"].value]
    bad_prog = run_bad.get("progress")
    assert isinstance(bad_prog, Mapping)
    assert bad_prog.get("status") == "unavailable"
    assert bad_prog.get("source") == "push"
    assert bad_prog.get("reason") == {"namespace": "progress", "code": "invalid_snapshot"}
    # Failed sample carries authoritative phase_reason from the task head.
    assert ps.recent_failed_sample[0].get("reason") == "process_exit_nonzero"
    # Revision/attempt guard: if task aggregate advanced past observation row's rev/attempt, enrichment skips it.
    from qqtools.plugins.qexp.app.queries.summary import _enrich_ps_rows

    stale_row_obj = type(
        "_StaleRow",
        (),
        {
            "to_dict": lambda self: {
                **dict(run_push),
                "source_task_rev": int(run_push["source_task_rev"]) - 1,
                "started_at": None,
                "progress": None,
            }
        },
    )()
    stale_enriched = _enrich_ps_rows(
        facade, fx["layout"], facade.project_reader(fx["root"]), (stale_row_obj,), budget=[5]
    )
    assert stale_enriched[0].get("progress") is None
    assert stale_enriched[0].get("started_at") is None

    h1 = build_history_page(facade, limit=1)
    assert len(h1.items) == 1 and h1.has_more and h1.next_cursor is not None
    assert h1.items[0]["phase"] in ("succeeded", "failed")
    h2 = build_history_page(facade, limit=1, cursor=h1.next_cursor)
    assert len(h2.items) == 1 and not h2.has_more and h2.next_cursor is None
    assert h1.items[0]["task_id"] != h2.items[0]["task_id"]

    status = inspect_project_status(facade, task_ids=(fx["t_ready"], fx["t_blocked"], fx["t_paused"]))
    assert status.coverage.state is CoverageState.VERIFIED
    assert status.project_id == _PROJECT_ID.value
    assert status.schema_format == 7
    assert _MACHINE.value in status.registered_machines
    assert status.total_tasks == 8
    assert len(status.readiness) == 3
    assert status.to_dict()["schema_format"] == 7

    rd_ready = explain_task_readiness(facade, fx["t_ready"])
    assert rd_ready.found and rd_ready.ready and rd_ready.coverage.state is CoverageState.VERIFIED
    rd_blocked = explain_task_readiness(facade, fx["t_blocked"])
    assert rd_blocked.found and not rd_blocked.ready
    assert rd_blocked.blocking_dependencies == (fx["t_failed"].value,)
    rd_missing = explain_task_readiness(facade, _tid(998))
    assert not rd_missing.found and not rd_missing.ready


def test_chmod_read_only_zero_writes_and_missing_schema_lock(tmp_path: Path) -> None:
    fx = _build_fixture(tmp_path)
    root: Path = fx["root"]
    before = _snapshot_tree(root)
    facade = QueryFacade(shared_root=root, process_wide_guard=True)

    _chmod_tree(root, 0o555, 0o444)
    try:
        views = [
            inspect_task(facade, fx["t_run_push"]),
            inspect_current_task(facade, fx["t_run_pull"]),
            list_tasks(facade),
            list_tasks_page(facade, page_size=4),
            build_task_why(facade, fx["t_failed"]),
            list_task_attempts(facade, fx["t_failed"]),
            show_task_attempt(facade, fx["t_failed"]),
            read_task_log_range(facade, fx["t_failed"], tail_bytes=64),
            build_ps_summary(facade),
            build_history_page(facade, limit=5),
            inspect_project_status(facade),
            explain_task_readiness(facade, fx["t_ready"]),
        ]
        for view in views:
            assert view is not None
            assert isinstance(view.to_dict(), dict)
        assert _snapshot_tree(root) == before
    finally:
        _chmod_tree(root, 0o755, 0o644)

    # Missing locks/schema.lock must report UNVERIFIED and NEVER recreate the lock file.
    schema_lock: Path = fx["layout"].schema_lock_file
    schema_lock.unlink()
    assert not schema_lock.exists()

    ps_unv = build_ps_summary(facade)
    assert ps_unv.coverage.state is CoverageState.UNVERIFIED
    assert ps_unv.coverage.reason == ProjectionReasonCode.FENCE_LOCK_MISSING.to_ref()
    hist_unv = build_history_page(facade)
    assert hist_unv.coverage.state is CoverageState.UNVERIFIED
    status_unv = inspect_project_status(facade)
    assert status_unv.coverage.state is CoverageState.UNVERIFIED
    rd_unv = explain_task_readiness(facade, fx["t_ready"])
    assert rd_unv.coverage.state is CoverageState.UNVERIFIED
    show_unv = inspect_task(facade, fx["t_run_push"])
    assert show_unv.coverage.state is CoverageState.UNVERIFIED
    list_unv = list_tasks(facade)
    assert list_unv.coverage.state is CoverageState.UNVERIFIED
    att_unv = list_task_attempts(facade, fx["t_failed"])
    assert att_unv.coverage.state is CoverageState.UNVERIFIED
    why_unv = build_task_why(facade, fx["t_failed"])
    assert why_unv.coverage.state is CoverageState.UNVERIFIED
    att_detail_unv = show_task_attempt(facade, fx["t_failed"], fx["a_fail"])
    assert att_detail_unv is not None
    assert att_detail_unv.phase == "unavailable"
    assert att_detail_unv.reason == ProjectionReasonCode.FENCE_LOCK_MISSING.to_ref()
    log_unv = read_task_log_range(facade, fx["t_failed"], attempt_id=fx["a_fail"])
    assert log_unv.coverage.state is CoverageState.UNVERIFIED
    assert log_unv.coverage.reason == ProjectionReasonCode.FENCE_LOCK_MISSING.to_ref()
    assert not schema_lock.exists()

    # Guard propagation: attempting a write inside facade.run_read_only raises ReadOnlyViolationError.
    with pytest.raises(storage.ReadOnlyViolationError):
        facade.run_read_only(storage.assert_writable, root)


def test_dirty_scope_fence_reports_non_verified_coverage(tmp_path: Path) -> None:
    fx = _build_fixture(tmp_path)
    proj_store: project.ProjectStore = fx["proj_store"]
    tid: kernel.TaskId = fx["t_ready"]
    hx = observation_shard_hex(tid)
    scope = kernel.ScopeKey(f"obs:{hx}")
    proj_store.bump_scope_fences(
        project.BumpScopeFencesRequest(
            touches=(
                project.ScopeTouch(
                    scope_key=scope,
                    entity_kind="task",
                    subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
                    subject_id=tid.value,
                    min_source_rev=99,
                    op_kind="upsert",
                ),
            ),
            tx_id=kernel.TxId("tx-dirty-obs"),
            updated_at=_T4,
        ),
        actor=_agent_actor(),
    )
    facade = QueryFacade(shared_root=fx["root"], process_wide_guard=True)
    ps = build_ps_summary(facade, now_utc=datetime(2026, 12, 22, 12, 0, 0, tzinfo=timezone.utc))
    assert ps.coverage.state is not CoverageState.VERIFIED
    lst = list_tasks(facade)
    assert lst.coverage.state is not CoverageState.VERIFIED
    status = inspect_project_status(facade)
    assert status.coverage.state is not CoverageState.VERIFIED


def test_r1_orphan_archive_corrupt_evidence_and_detached_cold_chain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fx = _build_fixture(tmp_path)
    layout: project.ProjectLayout = fx["layout"]
    t_failed: kernel.TaskId = fx["t_failed"]
    facade = QueryFacade(shared_root=fx["root"], process_wide_guard=True)

    # Orphan pre-CAS archive sorting after the committed winning archive MUST be ignored.
    orphan_path = layout.attempt_archive_dir(t_failed) / "99.ffffffffffffffff.json"
    orphan_path.write_text(
        storage.canonical_json_bytes(
            {
                "schema_format": project.FORMAT_VERSION,
                "kind": "attempt_archive",
                "task_id": t_failed.value,
                "attempt_id": f"{t_failed.value}-attempt-99",
                "attempt_number": 99,
                "phase": "succeeded",
                "exit_code": 0,
            }
        ).decode("utf-8"),
        encoding="utf-8",
    )
    shown = inspect_task(facade, t_failed)
    assert shown.attempt_count == 1
    assert shown.current_attempt is not None and shown.current_attempt.attempt_number == 1
    assert shown.current_attempt.exit_code == 137
    assert shown.coverage.state is CoverageState.VERIFIED
    atts = list_task_attempts(facade, t_failed)
    assert atts.total_count == 1 and atts.coverage.state is CoverageState.VERIFIED

    # Corrupt task head MUST produce UNVERIFIED (never VERIFIED empty list).
    orig_read_task = project.ProjectTruthReader.read_task

    def _corrupt_read_task(self: project.ProjectTruthReader, tid: kernel.TaskId, *, ensure_durable: bool = False):
        if tid == t_failed:
            raise kernel.FailClosedError("corrupt_task_record", "simulated corruption")
        return orig_read_task(self, tid, ensure_durable=ensure_durable)

    monkeypatch.setattr(project.ProjectTruthReader, "read_task", _corrupt_read_task)
    bad_atts = list_task_attempts(facade, t_failed)
    assert bad_atts.coverage.state is CoverageState.UNVERIFIED
    assert bad_atts.attempts == ()
    bad_why = build_task_why(facade, t_failed)
    assert bad_why.coverage.state is CoverageState.UNVERIFIED
    monkeypatch.setattr(project.ProjectTruthReader, "read_task", orig_read_task)

    # Cold detached page chain is traversed and live detached state overrides provisional archive.
    task_agg = fx["proj_store"].reader.read_task(t_failed)
    assert task_agg is not None
    det_aid = kernel.AttemptId(task_id=t_failed, attempt_number=1)
    det_entry = project.task_cell.DetachedAttemptEntry(
        attempt_id=det_aid,
        attempt_number=1,
        fencing_token=kernel.FencingToken(1),
        machine_name=_MACHINE,
        acquisition_id=kernel.AcquisitionId("acq-det-cold"),
        launch_id=kernel.LaunchId("launch-det-cold"),
        superseded_tx_id=kernel.TxId("tx-sup-cold"),
        superseded_at=kernel.format_utc_seconds(_T3),
    )
    cold_page_rel = "detached/p000000.0123456789abcdef.deadbeef.json"
    cold_env = {
        "schema_format": project.FORMAT_VERSION,
        "kind": "detached_attempts_page",
        "task_id": t_failed.value,
        "page_index": 0,
        "prev_page": None,
        "items": [det_entry.to_dict()],
    }
    cold_bytes = storage.canonical_json_bytes(cold_env, record_type="detached_attempts_page")
    cold_digest = kernel.Digest(storage.sha256_bytes(cold_bytes))
    cold_file = layout.task_dir(t_failed) / cold_page_rel
    cold_file.parent.mkdir(parents=True, exist_ok=True)
    cold_file.write_bytes(cold_bytes)
    cold_root = project.task_cell.PageChainRoot(page_ref=cold_page_rel, page_index=0, digest=cold_digest, total_live=1)
    patched = replace(
        task_agg,
        detached_live_attempts=project.task_cell.DetachedAttemptsState(hot=(), detached_attempts_root=cold_root),
    )
    monkeypatch.setattr(
        project.ProjectTruthReader,
        "read_task",
        lambda self, tid, *, ensure_durable=False: (
            patched if tid == t_failed else orig_read_task(self, tid, ensure_durable=ensure_durable)
        ),
    )
    det_atts = list_task_attempts(facade, t_failed)
    assert det_atts.coverage.state is CoverageState.VERIFIED
    assert det_atts.total_count == 1
    assert det_atts.attempts[0].phase == "detached"
    monkeypatch.setattr(project.ProjectTruthReader, "read_task", orig_read_task)

    # Referenced archive digest mismatch downgrades coverage to UNVERIFIED.
    assert task_agg.last_archive_ref is not None
    winning_arch = layout.shared_root / task_agg.last_archive_ref.attempt_ref
    tampered = winning_arch.read_text(encoding="utf-8").replace("137", "99")
    winning_arch.write_text(tampered, encoding="utf-8")
    tampered_view = inspect_task(facade, t_failed)
    assert tampered_view.coverage.state is CoverageState.UNVERIFIED
    assert any(w.startswith("archive_digest_mismatch") for w in tampered_view.warnings)


def test_r1_raw_log_bytes_unreadable_and_retried_why(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fx = _build_fixture(tmp_path)
    layout: project.ProjectLayout = fx["layout"]
    facade = QueryFacade(shared_root=fx["root"], process_wide_guard=True)

    # Invalid UTF-8 byte accounting uses raw descriptor bytes, not replacement UTF-8 re-encoding.
    raw_tid, raw_aid = fx["t_ready"], kernel.AttemptId(task_id=fx["t_ready"], attempt_number=1)
    raw_log = layout.attempt_log_file(raw_tid, raw_aid)
    raw_log.parent.mkdir(parents=True, exist_ok=True)
    raw_log.write_bytes(b"\xff\xfehello")
    raw_view = read_task_log_range(facade, raw_tid, attempt_id=raw_aid)
    assert raw_view.coverage.state is CoverageState.VERIFIED
    assert raw_view.bytes_read == 7
    assert raw_view.total_bytes == 7
    assert raw_view.offset == 0
    assert raw_view.eof is True

    # Empty regular log file is VERIFIED with zero bytes.
    raw_log.write_bytes(b"")
    empty_view = read_task_log_range(facade, raw_tid, attempt_id=raw_aid)
    assert empty_view.coverage.state is CoverageState.VERIFIED
    assert empty_view.total_bytes == 0 and empty_view.bytes_read == 0 and empty_view.eof is True

    # Unreadable regular log file reports UNVERIFIED when not running as root (chmod 0o000).
    if os.geteuid() != 0:
        os.chmod(raw_log, 0o000)
        try:
            unr = read_task_log_range(facade, raw_tid, attempt_id=raw_aid)
            assert unr.coverage.state is CoverageState.UNVERIFIED
            assert unr.reason == kernel.ReasonRef("query", "log_unreadable")
        finally:
            os.chmod(raw_log, 0o644)
    else:
        orig_open = os.open

        def _deny_log(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
            if path == raw_log.name:
                raise PermissionError("simulated EACCES")
            return orig_open(path, flags, *args, **kwargs)

        monkeypatch.setattr(os, "open", _deny_log)
        unr = read_task_log_range(facade, raw_tid, attempt_id=raw_aid)
        assert unr.coverage.state is CoverageState.UNVERIFIED
        assert unr.reason == kernel.ReasonRef("query", "log_unreadable")
        monkeypatch.setattr(os, "open", orig_open)

    # Historical failed attempt must NOT override retried queued/paused task in build_task_why.
    t_failed: kernel.TaskId = fx["t_failed"]
    orig_read_task = project.ProjectTruthReader.read_task

    from qqtools.plugins.qexp.projections.observation.query_store import ObservationQueryStore, TaskReadinessExplanation

    orig_exp = ObservationQueryStore.explain_task_readiness

    def _paused_exp(self: ObservationQueryStore, task_id: Any) -> TaskReadinessExplanation:
        if task_id == t_failed:
            return TaskReadinessExplanation(
                t_failed.value,
                True,
                "queued",
                True,
                None,
                None,
                "gpu",
                False,
                ("task_paused",),
                (),
                (),
                facade.verified_coverage(),
            )
        return orig_exp(self, task_id)

    monkeypatch.setattr(ObservationQueryStore, "explain_task_readiness", _paused_exp)
    why_retried = build_task_why(facade, t_failed)
    assert why_retried.phase == "queued"
    assert why_retried.failure_log_tail is None
    assert why_retried.last_attempt is not None and why_retried.last_attempt.phase == "failed"
    assert any("resume" in (h.command or "") for h in why_retried.hints)
    assert not any("retry" in (h.command or "") for h in why_retried.hints)
    monkeypatch.setattr(project.ProjectTruthReader, "read_task", orig_read_task)


def test_r1_project_status_machine_registration_truth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fx = _build_fixture(tmp_path)
    layout: project.ProjectLayout = fx["layout"]
    facade = QueryFacade(shared_root=fx["root"], process_wide_guard=True)

    # Empty machine directory (no registration record) must NOT appear in registered_machines.
    (layout.machines_dir / "ghost-empty").mkdir(parents=True, exist_ok=True)
    # Retired machine must NOT appear in active registered_machines.
    retired_name = kernel.MachineName("gpu-retired")
    retired_rt = kernel.RuntimeId("e" * 64)
    retired_gen = kernel.Incarnation("f" * 32)
    retired_actor = kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.LIVE_AGENT,
        machine_name=retired_name,
        runtime_id=retired_rt,
        executor_epoch=kernel.Epoch(1),
        registration_generation=retired_gen,
    )
    fx["proj_store"].register_machine(
        project.RegisterMachineRequest(
            machine_name=retired_name,
            runtime_id=retired_rt,
            shared_root=fx["root"],
            host_id=kernel.HostId("host-retired"),
            registration_generation=retired_gen,
            lease_ttl_seconds=10.0,
            now_utc=_T0,
        ),
        actor=retired_actor,
    )
    fx["proj_store"].retire_machine(
        project.RetireMachineRequest(
            machine_name=retired_name,
            expected_generation=retired_gen,
            reason="decommissioned",
            now_utc=_T2,
            now_monotonic=10.0,
        ),
        actor=retired_actor,
        reclaimer_clock=_clock(_T2, "obs-retire"),
    )

    st = inspect_project_status(facade)
    assert st.coverage.state is CoverageState.VERIFIED
    assert st.registered_machines == (_MACHINE.value,)

    # Corrupt registration read MUST downgrade coverage to UNVERIFIED.
    orig_read_reg = project.ProjectTruthReader.read_machine_registration

    def _corrupt_reg(self: project.ProjectTruthReader, mname: kernel.MachineName, *, ensure_durable: bool = False):
        if mname == retired_name:
            raise kernel.FailClosedError("corrupt_registration", "simulated")
        return orig_read_reg(self, mname, ensure_durable=ensure_durable)

    monkeypatch.setattr(project.ProjectTruthReader, "read_machine_registration", _corrupt_reg)
    st_bad = inspect_project_status(facade)
    assert st_bad.coverage.state is CoverageState.UNVERIFIED
    assert any(w.startswith("machine_registration_unreadable:gpu-retired") for w in st_bad.warnings)


def test_r2_close_unconsumed_final_mismatch_guard_prop_and_machine_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fx = _build_fixture(tmp_path)
    layout: project.ProjectLayout = fx["layout"]
    t_failed: kernel.TaskId = fx["t_failed"]
    t_ready: kernel.TaskId = fx["t_ready"]
    facade = QueryFacade(shared_root=fx["root"], process_wide_guard=True)

    # (a) ReadOnlyViolationError propagates THROUGH public query methods uncaught.
    orig_read_task = project.ProjectTruthReader.read_task

    def _ro_boom(self: project.ProjectTruthReader, tid: kernel.TaskId, *, ensure_durable: bool = False):
        raise storage.ReadOnlyViolationError("simulated ro violation")

    monkeypatch.setattr(project.ProjectTruthReader, "read_task", _ro_boom)
    for fn in (
        lambda: inspect_task(facade, t_failed),
        lambda: list_task_attempts(facade, t_failed),
        lambda: show_task_attempt(facade, t_failed),
        lambda: build_task_why(facade, t_failed),
        lambda: read_task_log_range(facade, t_failed),
    ):
        with pytest.raises(storage.ReadOnlyViolationError):
            fn()
    monkeypatch.setattr(project.ProjectTruthReader, "read_task", orig_read_task)

    orig_read_reg = project.ProjectTruthReader.read_machine_registration

    def _ro_reg_boom(self: project.ProjectTruthReader, mname: kernel.MachineName, *, ensure_durable: bool = False):
        raise storage.ReadOnlyViolationError("simulated ro reg violation")

    monkeypatch.setattr(project.ProjectTruthReader, "read_machine_registration", _ro_reg_boom)
    with pytest.raises(storage.ReadOnlyViolationError):
        inspect_project_status(facade)
    monkeypatch.setattr(project.ProjectTruthReader, "read_machine_registration", orig_read_reg)

    # (b) Valid close_unconsumed_launch attempt archive (no schema_format / kind) is accepted.
    cu_aid = kernel.AttemptId(task_id=t_ready, attempt_number=1)
    cu_att_rel = f"attempts/{t_ready.value}/1.1111111111111111.json"
    cu_claim_rel = f"claims/archive/{t_ready.value}/1.1111111111111111.json"
    cu_att_payload = {
        "task_id": t_ready.value,
        "attempt_id": cu_aid.value,
        "attempt_number": 1,
        "fencing_token": 1,
        "launch_id": "launch-cu",
        "launch_consumed": False,
        "launch_was_unconsumed": True,
        "terminal_phase": "cancelled",
        "closed_tx_id": "tx-cu-1",
        "closed_at": kernel.format_utc_seconds(_T2),
        "reason": "unconsumed_timeout",
        "timestamps": {"claimed_at": kernel.format_utc_seconds(_T1)},
    }
    cu_claim_payload = {
        "task_id": t_ready.value,
        "attempt_id": cu_aid.value,
        "fencing_token": 1,
        "machine_name": _MACHINE.value,
        "runtime_id": _RUNTIME_ID.value,
        "registration_generation": _REG_GEN.value,
        "acquisition_id": "acq-cu",
        "assigned_gpus": [0],
        "assigned_cpus": 0,
        "authority_mode": "bounded_lease",
        "launch_consumed": False,
        "launch_was_unconsumed": True,
        "closed_tx_id": "tx-cu-1",
        "closed_at": kernel.format_utc_seconds(_T2),
        "reason": "unconsumed_timeout",
    }
    cu_att_path = layout.shared_root / cu_att_rel
    cu_claim_path = layout.shared_root / cu_claim_rel
    cu_att_path.parent.mkdir(parents=True, exist_ok=True)
    cu_claim_path.parent.mkdir(parents=True, exist_ok=True)
    cu_att_path.write_bytes(storage.canonical_json_bytes(cu_att_payload))
    cu_claim_path.write_bytes(storage.canonical_json_bytes(cu_claim_payload))
    cu_dig = kernel.Digest(
        storage.canonical_json_digest(
            {
                "attempt_ref": cu_att_rel,
                "claim_ref": cu_claim_rel,
                "attempt_digest": storage.canonical_json_digest(cu_att_payload),
                "claim_digest": storage.canonical_json_digest(cu_claim_payload),
            }
        )
    )
    ready_agg = fx["proj_store"].reader.read_task(t_ready)
    assert ready_agg is not None
    ready_patched = replace(
        ready_agg,
        last_archive_ref=project.task_cell.TaskArchiveRef(cu_att_rel, cu_claim_rel, cu_dig),
    )
    monkeypatch.setattr(
        project.ProjectTruthReader,
        "read_task",
        lambda self, tid, *, ensure_durable=False: (
            ready_patched if tid == t_ready else orig_read_task(self, tid, ensure_durable=ensure_durable)
        ),
    )
    cu_atts = list_task_attempts(facade, t_ready)
    assert cu_atts.coverage.state is CoverageState.VERIFIED
    assert cu_atts.total_count == 1
    assert cu_atts.attempts[0].phase == "cancelled"
    cu_detail = show_task_attempt(facade, t_ready, cu_aid)
    assert cu_detail is not None and cu_detail.gpu_ids == (0,) and cu_detail.phase == "cancelled"
    monkeypatch.setattr(project.ProjectTruthReader, "read_task", orig_read_task)

    # (c) Mismatched .final. archive is rejected and does NOT override live detached attempt.
    fail_agg = fx["proj_store"].reader.read_task(t_failed)
    assert fail_agg is not None
    det_aid = kernel.AttemptId(task_id=t_failed, attempt_number=1)
    det_entry = project.task_cell.DetachedAttemptEntry(
        attempt_id=det_aid,
        attempt_number=1,
        fencing_token=kernel.FencingToken(1),
        machine_name=_MACHINE,
        acquisition_id=kernel.AcquisitionId("acq-det-mm"),
        launch_id=kernel.LaunchId("launch-det-mm"),
        superseded_tx_id=kernel.TxId("tx-sup-mm"),
        superseded_at=kernel.format_utc_seconds(_T3),
    )
    bad_final_rel = f"attempts/{t_failed.value}/1.final.2222222222222222.json"
    bad_final_path = layout.shared_root / bad_final_rel
    bad_final_path.write_bytes(
        storage.canonical_json_bytes(
            {
                "schema_format": project.FORMAT_VERSION,
                "kind": "attempt_archive",
                "final": True,
                "task_id": t_failed.value,
                "attempt_id": det_aid.value,
                "attempt_number": 1,
                "fencing_token": 99,  # mismatches committed decision fencing_token=1
                "phase": "succeeded",  # mismatches committed decision terminal_phase="failed"
            }
        )
    )
    mm_dec = project.task_cell.TxDecisionRecord(
        tx_id=kernel.TxId("tx-fin-mm"),
        subject_kind=kernel.TxSubjectKind.HISTORICAL_TERMINAL,
        op_kind="historical_terminal",
        outcome="committed",
        commit_nonce="nonce-mm",
        input_digest=kernel.Digest(storage.canonical_json_digest({"k": "mm"})),
        rev=1,
        summary={
            "attempt_id": det_aid.value,
            "fencing_token": 1,
            "terminal_phase": "failed",
            "final_archive_ref": bad_final_rel,
        },
    )
    mm_agg = replace(
        fail_agg,
        last_archive_ref=None,
        detached_live_attempts=project.task_cell.DetachedAttemptsState(hot=(det_entry,)),
        tx_decisions=project.task_cell.TxDecisionTable(hot={mm_dec.tx_id.value: mm_dec}),
    )
    monkeypatch.setattr(
        project.ProjectTruthReader,
        "read_task",
        lambda self, tid, *, ensure_durable=False: (
            mm_agg if tid == t_failed else orig_read_task(self, tid, ensure_durable=ensure_durable)
        ),
    )
    mm_atts = list_task_attempts(facade, t_failed)
    assert mm_atts.coverage.state is CoverageState.UNVERIFIED
    assert any("final_mismatch" in w for w in mm_atts.warnings)
    assert len(mm_atts.attempts) == 1 and mm_atts.attempts[0].phase == "detached"
    monkeypatch.setattr(project.ProjectTruthReader, "read_task", orig_read_task)

    # (d) Digest mismatch degrades BOTH show_task_attempt and read_task_log_range.
    assert fail_agg.last_archive_ref is not None
    winning_arch = layout.shared_root / fail_agg.last_archive_ref.attempt_ref
    winning_arch.write_text(winning_arch.read_text(encoding="utf-8").replace("137", "77"), encoding="utf-8")
    deg_detail = show_task_attempt(facade, t_failed, fx["a_fail"])
    assert deg_detail is not None and deg_detail.phase == "unavailable"
    assert deg_detail.reason == kernel.ReasonRef("query", "evidence_unverified")
    deg_log = read_task_log_range(facade, t_failed)
    assert deg_log.coverage.state is CoverageState.UNVERIFIED
    assert any(w.startswith("archive_digest_mismatch") for w in deg_log.warnings)

    # (e) Missing machine_lock on a registered machine with artifacts yields UNVERIFIED.
    mlock = layout.machine_lock_file(_MACHINE)
    mlock.unlink()
    assert not mlock.exists()
    st_mlock = inspect_project_status(facade)
    assert st_mlock.coverage.state is CoverageState.UNVERIFIED
    assert f"machine_lock_missing:{_MACHINE.value}" in st_mlock.warnings
    assert not mlock.exists()

    # (f) OSError / ESTALE from validate_safe_attempt_log_path yields UNVERIFIED log_transient_error.
    orig_val = project.validate_safe_attempt_log_path

    def _estale(*_args: Any, **_kwargs: Any) -> Path:
        raise OSError(116, "Stale file handle")

    monkeypatch.setattr(project, "validate_safe_attempt_log_path", _estale)
    stale_log = read_task_log_range(facade, t_failed, attempt_id=fx["a_fail"])
    assert stale_log.coverage.state is CoverageState.UNVERIFIED
    assert stale_log.reason == kernel.ReasonRef("query", "log_transient_error")
    monkeypatch.setattr(project, "validate_safe_attempt_log_path", orig_val)


def test_r3_final_missing_field_implicit_latest_corrupt_and_zero_mutation_intercept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fx = _build_fixture(tmp_path)
    layout: project.ProjectLayout = fx["layout"]
    t_failed: kernel.TaskId = fx["t_failed"]
    facade = QueryFacade(shared_root=fx["root"], process_wide_guard=True)
    orig_read_task = project.ProjectTruthReader.read_task

    # 1. Decision missing fencing_token MUST fail closed and NOT override live detached state.
    fail_agg = fx["proj_store"].reader.read_task(t_failed)
    assert fail_agg is not None
    det_aid = kernel.AttemptId(task_id=t_failed, attempt_number=1)
    det_entry = project.task_cell.DetachedAttemptEntry(
        attempt_id=det_aid,
        attempt_number=1,
        fencing_token=kernel.FencingToken(1),
        machine_name=_MACHINE,
        acquisition_id=kernel.AcquisitionId("acq-det-r3"),
        launch_id=kernel.LaunchId("launch-det-r3"),
        superseded_tx_id=kernel.TxId("tx-sup-r3"),
        superseded_at=kernel.format_utc_seconds(_T3),
    )
    fin_rel = f"attempts/{t_failed.value}/1.final.3333333333333333.json"
    fin_path = layout.shared_root / fin_rel
    fin_path.write_bytes(
        storage.canonical_json_bytes(
            {
                "schema_format": project.FORMAT_VERSION,
                "kind": "attempt_archive",
                "final": True,
                "task_id": t_failed.value,
                "attempt_id": det_aid.value,
                "attempt_number": 1,
                "fencing_token": 1,
                "phase": "failed",
            }
        )
    )
    missing_ftok_dec = project.task_cell.TxDecisionRecord(
        tx_id=kernel.TxId("tx-fin-noftok"),
        subject_kind=kernel.TxSubjectKind.HISTORICAL_TERMINAL,
        op_kind="historical_terminal",
        outcome="committed",
        commit_nonce="nonce-noftok",
        input_digest=kernel.Digest(storage.canonical_json_digest({"k": "noftok"})),
        rev=1,
        summary={
            "attempt_id": det_aid.value,
            "terminal_phase": "failed",
            "final_archive_ref": fin_rel,
        },
    )
    agg_noftok = replace(
        fail_agg,
        last_archive_ref=None,
        detached_live_attempts=project.task_cell.DetachedAttemptsState(hot=(det_entry,)),
        tx_decisions=project.task_cell.TxDecisionTable(hot={missing_ftok_dec.tx_id.value: missing_ftok_dec}),
    )
    monkeypatch.setattr(
        project.ProjectTruthReader,
        "read_task",
        lambda self, tid, *, ensure_durable=False: (
            agg_noftok if tid == t_failed else orig_read_task(self, tid, ensure_durable=ensure_durable)
        ),
    )
    r3_atts = list_task_attempts(facade, t_failed)
    assert r3_atts.coverage.state is CoverageState.UNVERIFIED
    assert any("final_mismatch" in w for w in r3_atts.warnings)
    assert len(r3_atts.attempts) == 1 and r3_atts.attempts[0].phase == "detached"
    monkeypatch.setattr(project.ProjectTruthReader, "read_task", orig_read_task)

    # 2. Implicit latest show_task_attempt(attempt_id=None) returns unavailable when latest archive is corrupt
    #    even when an older valid archive is present.
    assert fail_agg.last_archive_ref is not None
    bad_latest_dec = project.task_cell.TxDecisionRecord(
        tx_id=kernel.TxId("tx-arch-badlatest"),
        subject_kind=kernel.TxSubjectKind.TERMINAL_ATTEMPT,
        op_kind="terminal_attempt",
        outcome="committed",
        commit_nonce="nonce-badlatest",
        input_digest=kernel.Digest(storage.canonical_json_digest({"k": "badlatest"})),
        rev=99,
        summary={
            "archive_attempt_ref": f"attempts/{t_failed.value}/2.missing000000000.json",
            "archive_claim_ref": f"claims/archive/{t_failed.value}/2.missing000000000.json",
            "archive_digest": "0" * 64,
        },
    )
    agg_badlatest = replace(
        fail_agg,
        tx_decisions=project.task_cell.TxDecisionTable(
            hot={**fail_agg.tx_decisions.hot, bad_latest_dec.tx_id.value: bad_latest_dec}
        ),
    )
    monkeypatch.setattr(
        project.ProjectTruthReader,
        "read_task",
        lambda self, tid, *, ensure_durable=False: (
            agg_badlatest if tid == t_failed else orig_read_task(self, tid, ensure_durable=ensure_durable)
        ),
    )
    imp_detail = show_task_attempt(facade, t_failed)
    assert imp_detail is not None
    assert imp_detail.phase == "unavailable"
    assert imp_detail.reason == kernel.ReasonRef("query", "evidence_unverified")
    monkeypatch.setattr(project.ProjectTruthReader, "read_task", orig_read_task)

    # 3. Real mutation interception across all 12 public query entrypoints (zero write/create/exclusive calls).
    import builtins
    import io

    mutations: list[str] = []
    write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
    orig_open = os.open
    orig_builtins_open = builtins.open
    orig_io_open = io.open
    orig_mkdir = os.mkdir
    orig_makedirs = os.makedirs
    orig_link = os.link
    orig_replace = os.replace
    orig_rename = os.rename
    orig_unlink = os.unlink
    orig_write_text = Path.write_text
    orig_write_bytes = Path.write_bytes
    orig_exclusive = storage.LockHierarchy.exclusive
    orig_shared = storage.LockHierarchy.shared

    def _is_write_mode(mode: Any) -> bool:
        return isinstance(mode, str) and any(ch in mode for ch in ("w", "a", "x", "+"))

    def _watch_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if flags & write_flags:
            mutations.append(f"os.open({path!r}, flags={flags:#x})")
        return orig_open(path, flags, *args, **kwargs)

    def _watch_builtins_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any):
        if _is_write_mode(mode):
            mutations.append(f"builtins.open({file!r}, mode={mode!r})")
        return orig_builtins_open(file, mode, *args, **kwargs)

    def _watch_io_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any):
        if _is_write_mode(mode):
            mutations.append(f"io.open({file!r}, mode={mode!r})")
        return orig_io_open(file, mode, *args, **kwargs)

    def _watch_mkdir(path: Any, *args: Any, **kwargs: Any) -> None:
        mutations.append(f"os.mkdir({path!r})")
        return orig_mkdir(path, *args, **kwargs)

    def _watch_makedirs(path: Any, *args: Any, **kwargs: Any) -> None:
        mutations.append(f"os.makedirs({path!r})")
        return orig_makedirs(path, *args, **kwargs)

    def _watch_link(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        mutations.append(f"os.link({src!r}, {dst!r})")
        return orig_link(src, dst, *args, **kwargs)

    def _watch_replace(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        mutations.append(f"os.replace({src!r}, {dst!r})")
        return orig_replace(src, dst, *args, **kwargs)

    def _watch_rename(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        mutations.append(f"os.rename({src!r}, {dst!r})")
        return orig_rename(src, dst, *args, **kwargs)

    def _watch_unlink(path: Any, *args: Any, **kwargs: Any) -> None:
        mutations.append(f"os.unlink({path!r})")
        return orig_unlink(path, *args, **kwargs)

    def _watch_write_text(self: Path, *args: Any, **kwargs: Any) -> int:
        mutations.append(f"Path.write_text({self!r})")
        return orig_write_text(self, *args, **kwargs)

    def _watch_write_bytes(self: Path, *args: Any, **kwargs: Any) -> int:
        mutations.append(f"Path.write_bytes({self!r})")
        return orig_write_bytes(self, *args, **kwargs)

    def _watch_exclusive(self: storage.LockHierarchy, key: Any, *args: Any, **kwargs: Any):
        mutations.append(f"LockHierarchy.exclusive({key!r})")
        return orig_exclusive(self, key, *args, **kwargs)

    def _watch_shared(self: storage.LockHierarchy, key: Any, *args: Any, **kwargs: Any):
        if kwargs.get("create", False):
            mutations.append(f"LockHierarchy.shared({key!r}, create=True)")
        return orig_shared(self, key, *args, **kwargs)

    monkeypatch.setattr(os, "open", _watch_open)
    monkeypatch.setattr(builtins, "open", _watch_builtins_open)
    monkeypatch.setattr(io, "open", _watch_io_open)
    monkeypatch.setattr(os, "mkdir", _watch_mkdir)
    monkeypatch.setattr(os, "makedirs", _watch_makedirs)
    monkeypatch.setattr(os, "link", _watch_link)
    monkeypatch.setattr(os, "replace", _watch_replace)
    monkeypatch.setattr(os, "rename", _watch_rename)
    monkeypatch.setattr(os, "unlink", _watch_unlink)
    monkeypatch.setattr(Path, "write_text", _watch_write_text)
    monkeypatch.setattr(Path, "write_bytes", _watch_write_bytes)
    monkeypatch.setattr(storage.LockHierarchy, "exclusive", _watch_exclusive)
    monkeypatch.setattr(storage.LockHierarchy, "shared", _watch_shared)

    inspect_task(facade, fx["t_run_push"])
    inspect_current_task(facade, fx["t_run_pull"])
    list_tasks(facade)
    list_tasks_page(facade, page_size=4)
    build_task_why(facade, t_failed)
    list_task_attempts(facade, t_failed)
    show_task_attempt(facade, t_failed)
    read_task_log_range(facade, t_failed, tail_bytes=64)
    build_ps_summary(facade)
    build_history_page(facade, limit=5)
    inspect_project_status(facade)
    explain_task_readiness(facade, fx["t_ready"])
    assert mutations == [], f"Unexpected mutations during read-only queries: {mutations}"
