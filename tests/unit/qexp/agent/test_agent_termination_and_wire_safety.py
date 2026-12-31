"""Regression tests for Wave-4 Audit Fix Track R4-C2.

Covers:
- T1-P1-4: Monotonic SIGTERM->SIGKILL grace period (forward UTC jump ignored,
  backward/paused UTC tolerated, restart grants fresh grace period).
- T1-P1-5: Wrapper identity verification required before termination signaling.
- T2-P0-4: C3-5 synthetic recovery cleanup yields to authoritative
  ``LocalCleanupIntent`` on rejected / ``incomplete_verified_attempt_ids`` ack.
- T2-P0-5: Wire v3 reader and writer FD-leak fixes on failure paths.
- T2-P2-1: Unicode C1 control character rejection in wire v3 ``valid_text()``.
- T2-P1-5: Mailbox rejects oversized (> 8 KiB) whitespace-padded wire v3 reports.
- T2-P1-6: Failed / ``UNKNOWN`` ``PUBLISH_PROGRESS`` retains the latest pending
  progress sample with backoff unless superseded by a newer ``progress_seq``.
"""

from __future__ import annotations

import json
import os
import signal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from qqtools.plugins.qexp import isolation as _iso
from qqtools.plugins.qexp import kernel as _k
from qqtools.plugins.qexp import machine as _m
from qqtools.plugins.qexp.agent import dispatch as _dp
from qqtools.plugins.qexp.agent import local_lanes as _ll
from qqtools.plugins.qexp.agent import progress_mailbox as _pm
from qqtools.plugins.qexp.agent import state as _st
from qqtools.plugins.qexp.execution import process_probe as _pp
from qqtools.plugins.qexp.execution import termination as _tm
from qqtools.plugins.qexp.storage.locks import LockHierarchy
from qqtools.plugins.qexp.storage.store import DurableStore
from qqtools.qexp import _wire_v3 as _w3

_NOW_UTC = "2026-12-24T20:00:00Z"
_RID = _k.RuntimeId("a" * 64)
_INST = _k.InstanceId("b" * 32)
_HOST = _k.HostId("host-1")
_BOOT = _k.BootId("550e8400-e29b-41d4-a716-446655440000")
_GEN_1 = _k.Incarnation("0195f1e2d3c4b5a69788796a5b4c3d01")
_REQ_1 = _k.RequestId("1" * 32)
_DIG_1 = _k.Digest("c" * 64)
_TASK_1 = _k.TaskId("000000000001")
_ATT_1 = _k.AttemptId(_TASK_1, 1)
_ATT_2 = _k.AttemptId(_TASK_1, 2)
_ACQ_1 = _k.AcquisitionId("acq-r4c2-0001")
_ACQ_2 = _k.AcquisitionId("acq-r4c2-0002")
_OP_OBL = _k.OperationId("obl-cleanup-r4c2")
_TOK_1 = _k.FencingToken(1)
_PROJ_1 = _k.ProjectId("proj-a")


def _bk() -> _iso.BindingKey:
    return _iso.BindingKey(_RID, _PROJ_1, _GEN_1)


def _binding(bk: _iso.BindingKey) -> _m.ProjectBinding:
    return _m.ProjectBinding(
        project_id=bk.project_id,
        shared_root="/tmp/r4c2/proj-a",
        machine_name=_k.MachineName("m0"),
        runtime_id=bk.runtime_id,
        binding_generation=bk.binding_gen,
        enabled=True,
        runtime_root="/tmp/r4c2-rt",
    )


def _reactor_state(bk: _iso.BindingKey) -> _st.ReactorState:
    st = _st.ReactorState(
        runtime_id=_RID,
        instance_id=_INST,
        startup_sequence=1,
        host_id=_HOST,
        boot_id=_BOOT,
        pid=123,
        start_ticks=456,
        executor_epoch=_k.Epoch(1),
        registry_revision=_k.Revision(1),
        cold_census_complete=True,
    )
    st.bindings[bk] = _st.BindingRuntimeState(binding=_binding(bk), validated_registry_rev=_k.Revision(1))
    return st


def _make_coord(
    st: _st.ReactorState,
    *,
    supervisor: Any = None,
    clock_mono: Any = lambda: 10.0,
) -> tuple[_dp.DispatchCoordinator, MagicMock]:
    port = MagicMock()
    port.submit.return_value = None
    port.in_flight_bindings.return_value = frozenset()
    ledger = MagicMock(spec=_m.CapacityLedger)
    ledger.load_cpu_lane_policy.return_value = SimpleNamespace(capacity=4)
    lane = MagicMock(spec=_ll.LocalCommitLane)
    lane.ledger = ledger
    lane.evaluate_degraded_state.return_value = _st.DegradedAdmissionState()
    lane.submit.return_value = True
    coord = _dp.DispatchCoordinator(
        st,
        port,
        lane,
        ledger=lane.ledger,
        supervisor=supervisor,
        machine_name=_k.MachineName("m0"),
        runtime_root=Path("/tmp/r4c2-rt"),
        available_gpus=(0, 1),
        runner_argv_builder=lambda *a, **kw: ("true",),
        clock_mono=clock_mono,
        clock_utc_fn=lambda: _NOW_UTC,
    )
    return coord, port


def _proc_id(*, wrapper_pid: int | None = 4242, wrapper_ticks: int | None = 999) -> _k.ProcessIdentity:
    return _k.ProcessIdentity(
        host_id=_HOST,
        boot_id=_BOOT,
        pid_ns=4026531836,
        wrapper_pid=wrapper_pid,
        wrapper_start_ticks=wrapper_ticks,
        process_group_id=4242,
        process_group_start_ticks=999,
    )


def _create_committed_decision(
    root: Path,
    *,
    locks: LockHierarchy,
    storage: DurableStore,
    grace_seconds: float = 10.0,
    now_utc: str = "2026-12-24T20:00:00.000000Z",
    process_identity: _k.ProcessIdentity | None = None,
) -> _tm.TerminationDecision:
    dec, created = _tm.create_or_load_termination_decision(
        root,
        project_id=_PROJ_1,
        binding_gen=_GEN_1,
        acquisition_id=_ACQ_1,
        task_id=_TASK_1,
        attempt_id=_ATT_1,
        fencing_token=_TOK_1,
        cause="cancel_r4c2",
        process_identity=_proc_id() if process_identity is None else process_identity,
        grace_seconds=grace_seconds,
        now_utc=now_utc,
        locks=locks,
        storage=storage,
    )
    assert created is True and dec is not None
    committed = _tm.mark_termination_shared_committed(
        root,
        project_id=_PROJ_1,
        attempt_id=_ATT_1,
        decision_id=dec.decision_id,
        committed_at=now_utc,
        locks=locks,
        storage=storage,
    )
    assert committed is not None
    return committed


def _valid_v3_payload(*, stage: str = "train", local_seq: int = 1) -> dict[str, Any]:
    return {
        "protocol_version": 3,
        "update_id": f"upd-{local_seq}",
        "local_seq": local_seq,
        "activity": {"stage": stage, "current": 1, "total": 10, "unit": "step", "message": None},
        "overall": None,
        "metrics": {"loss": 0.5},
        "completeness": {"complete": True, "omitted_metrics": 0, "reasons": []},
    }


def _fd_count() -> int:
    return len(os.listdir("/proc/self/fd"))


# ---------------------------------------------------------------------------
# T1-P1-4: Monotonic SIGTERM->SIGKILL grace & fresh grace on restart
# ---------------------------------------------------------------------------


def test_termination_grace_uses_monotonic_deadline_and_fresh_restart_grace(tmp_path: Path) -> None:
    locks, storage = LockHierarchy(), DurableStore()
    dec = _create_committed_decision(tmp_path, locks=locks, storage=storage, grace_seconds=10.0)
    signals: list[tuple[int, int]] = []
    deadlines: dict[tuple[_k.ProjectId, _k.AttemptId, str], float] = {}
    alive = lambda _pi: _pp.ProcessProbeResult(_pp.ProbeVerdict.ALIVE, None, "alive")  # noqa: E731
    send = lambda pgid, sig: signals.append((pgid, sig)) or "delivered"  # noqa: E731

    # 1. Deliver SIGTERM at mono=100.0, utc=20:00:00.
    s1 = _tm.step_termination_signal(
        tmp_path,
        project_id=_PROJ_1,
        attempt_id=_ATT_1,
        decision_id=dec.decision_id,
        now_utc="2026-12-24T20:00:00.000000Z",
        now_mono=100.0,
        sigterm_deadlines=deadlines,
        locks=locks,
        storage=storage,
        probe_fn=alive,
        signal_fn=send,  # type: ignore[arg-type]
    )
    assert s1.status == "sigterm_sent"
    assert signals == [(4242, int(signal.SIGTERM))]

    # 2. Forward wall-clock jump (+11s UTC) while monotonic moved only +1s -> STILL waiting_grace!
    s2 = _tm.step_termination_signal(
        tmp_path,
        project_id=_PROJ_1,
        attempt_id=_ATT_1,
        decision_id=dec.decision_id,
        now_utc="2026-12-24T20:00:11.000000Z",
        now_mono=101.0,
        sigterm_deadlines=deadlines,
        locks=locks,
        storage=storage,
        probe_fn=alive,
        signal_fn=send,  # type: ignore[arg-type]
    )
    assert s2.status == "waiting_grace"
    assert signals == [(4242, int(signal.SIGTERM))]

    # 3. Simulated supervisor restart (empty deadlines dict) even after long UTC downtime -> fresh grace!
    restarted_deadlines: dict[tuple[_k.ProjectId, _k.AttemptId, str], float] = {}
    s3 = _tm.step_termination_signal(
        tmp_path,
        project_id=_PROJ_1,
        attempt_id=_ATT_1,
        decision_id=dec.decision_id,
        now_utc="2026-12-24T20:05:00.000000Z",
        now_mono=500.0,
        sigterm_deadlines=restarted_deadlines,
        locks=locks,
        storage=storage,
        probe_fn=alive,
        signal_fn=send,  # type: ignore[arg-type]
    )
    assert s3.status == "waiting_grace"
    assert signals == [(4242, int(signal.SIGTERM))]

    # 4. At mono=509.9 (< 510.0), still waiting; at mono=510.0 (even with UTC paused), SIGKILL escalates!
    s4 = _tm.step_termination_signal(
        tmp_path,
        project_id=_PROJ_1,
        attempt_id=_ATT_1,
        decision_id=dec.decision_id,
        now_utc="2026-12-24T20:05:00.000000Z",
        now_mono=509.9,
        sigterm_deadlines=restarted_deadlines,
        locks=locks,
        storage=storage,
        probe_fn=alive,
        signal_fn=send,  # type: ignore[arg-type]
    )
    assert s4.status == "waiting_grace"

    s5 = _tm.step_termination_signal(
        tmp_path,
        project_id=_PROJ_1,
        attempt_id=_ATT_1,
        decision_id=dec.decision_id,
        now_utc="2026-12-24T20:05:00.000000Z",
        now_mono=510.0,
        sigterm_deadlines=restarted_deadlines,
        locks=locks,
        storage=storage,
        probe_fn=alive,
        signal_fn=send,  # type: ignore[arg-type]
    )
    assert s5.status == "sigkill_sent"
    assert signals[-1] == (4242, int(signal.SIGKILL))

    # 5. Default call path (without now_mono) also uses process-local monotonic time
    #    and ignores forward UTC wall-clock jumps.
    root_default = tmp_path / "default_mono"
    dec_def = _create_committed_decision(root_default, locks=locks, storage=storage, grace_seconds=10.0)
    sig_def: list[tuple[int, int]] = []
    send_def = lambda pgid, sig: sig_def.append((pgid, sig)) or "delivered"  # noqa: E731
    d1 = _tm.step_termination_signal(
        root_default,
        project_id=_PROJ_1,
        attempt_id=_ATT_1,
        decision_id=dec_def.decision_id,
        now_utc="2026-12-24T20:00:00.000000Z",
        locks=locks,
        storage=storage,
        probe_fn=alive,
        signal_fn=send_def,  # type: ignore[arg-type]
    )
    assert d1.status == "sigterm_sent"
    d2 = _tm.step_termination_signal(
        root_default,
        project_id=_PROJ_1,
        attempt_id=_ATT_1,
        decision_id=dec_def.decision_id,
        now_utc="2026-12-24T20:00:30.000000Z",
        locks=locks,
        storage=storage,
        probe_fn=alive,
        signal_fn=send_def,  # type: ignore[arg-type]
    )
    assert d2.status == "waiting_grace"
    assert sig_def == [(4242, int(signal.SIGTERM))]

    # 6. AttemptSupervisor._unlink_local cleans up _sigterm_deadlines for the attempt.
    from qqtools.plugins.qexp.execution import supervisor as _sup

    sup = _sup.AttemptSupervisor(
        machine_root=tmp_path / "sup_rt",
        instance_id=_INST,
        capabilities=_k.PrincipalCapabilities.OBSERVE | _k.PrincipalCapabilities.SEND_SIGNAL,
        responsibilities=MagicMock(),
        sync_sink=MagicMock(),
        locks=locks,
        storage=storage,
    )
    dkey = (_PROJ_1, _ATT_1, dec.decision_id)
    sup._sigterm_deadlines[dkey] = 999.0
    rec = MagicMock()
    rec.identity.project_id = _PROJ_1
    rec.identity.attempt_id = _ATT_1
    sup._records[_ACQ_1] = rec
    sup._unlink_local(_ACQ_1)
    assert dkey not in sup._sigterm_deadlines


# ---------------------------------------------------------------------------
# T1-P1-5: Wrapper identity verification before signaling
# ---------------------------------------------------------------------------


def test_termination_rejects_missing_or_unverifiable_wrapper_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    locks, storage = LockHierarchy(), DurableStore()

    # 1. Creating a new decision with missing wrapper fields is rejected.
    with pytest.raises(_k.ValidationError) as exc_info:
        _tm.create_or_load_termination_decision(
            tmp_path,
            project_id=_PROJ_1,
            binding_gen=_GEN_1,
            acquisition_id=_ACQ_1,
            task_id=_TASK_1,
            attempt_id=_ATT_1,
            fencing_token=_TOK_1,
            cause="no_wrapper",
            process_identity=_proc_id(wrapper_pid=None, wrapper_ticks=None),
            grace_seconds=5.0,
            now_utc="2026-12-24T20:00:00.000000Z",
            locks=locks,
            storage=storage,
        )
    assert exc_info.value.code == "wrapper_identity_missing"

    # 2. A persisted legacy decision with wrapper_pid=None cannot be signaled.
    dec = _create_committed_decision(tmp_path, locks=locks, storage=storage, grace_seconds=5.0)
    path = _tm.termination_decision_path(tmp_path, _PROJ_1, _ATT_1, dec.decision_id)
    raw = json.loads(path.read_text("utf-8"))
    raw["process_identity"]["wrapper_pid"] = None
    raw["process_identity"]["wrapper_start_ticks"] = None
    storage.atomic_replace_json(path, raw, max_bytes=_tm.TERMINATION_MAX_BYTES)

    signals: list[tuple[int, int]] = []
    send = lambda pgid, sig: signals.append((pgid, sig)) or "delivered"  # noqa: E731
    out_missing = _tm.step_termination_signal(
        tmp_path,
        project_id=_PROJ_1,
        attempt_id=_ATT_1,
        decision_id=dec.decision_id,
        now_utc="2026-12-24T20:00:01.000000Z",
        locks=locks,
        storage=storage,
        probe_fn=lambda _pi: _pp.ProcessProbeResult(_pp.ProbeVerdict.ALIVE, None, "alive"),
        signal_fn=send,  # type: ignore[arg-type]
    )
    assert out_missing.status == "invalid"
    assert out_missing.reason is not None and out_missing.reason.code == "wrapper_identity_missing"
    assert signals == []

    # 3. Valid wrapper fields, group ALIVE, wrapper UNKNOWN -> deferred_unknown_probe, no signal.
    root2 = tmp_path / "m2"
    dec2 = _create_committed_decision(root2, locks=locks, storage=storage, grace_seconds=5.0)
    monkeypatch.setattr(
        _pp,
        "probe_process_group",
        lambda _pi: _pp.ProcessProbeResult(_pp.ProbeVerdict.ALIVE, None, "alive"),
    )
    monkeypatch.setattr(
        _pp,
        "probe_wrapper_process",
        lambda **_kw: _pp.ProcessProbeResult(
            _pp.ProbeVerdict.UNKNOWN, _k.ReasonRef("execution", "probe_unknown"), "unknown"
        ),
    )
    out_unverified = _tm.step_termination_signal(
        root2,
        project_id=_PROJ_1,
        attempt_id=_ATT_1,
        decision_id=dec2.decision_id,
        now_utc="2026-12-24T20:00:01.000000Z",
        locks=locks,
        storage=storage,
        signal_fn=send,  # type: ignore[arg-type]
    )
    assert out_unverified.status == "deferred_unknown_probe"
    assert signals == []


# ---------------------------------------------------------------------------
# T2-P0-4: C3-5 synthetic recovery yields to authoritative LocalCleanupIntent
# ---------------------------------------------------------------------------


def test_synthetic_recovery_cleanup_yields_on_incomplete_ack() -> None:
    bk = _bk()
    st = _reactor_state(bk)
    now = 100.0
    coord, _port = _make_coord(st, clock_mono=lambda: now)

    synthetic_intent = _iso.LocalCleanupIntent(
        obligation_id=_OP_OBL,
        task_id=_TASK_1,
        cleanup_revision=_k.Revision(1),
        required_local_machine=_k.MachineName("m0"),
        expected_attempt_ids=(_ATT_2,),
        shared_proof_kind="task_tombstone",
        shared_proof_ref="tasks/000000000001/tombstone.json",
        shared_proof_digest=_DIG_1,
    )
    coord._dedup_cleanup(bk, synthetic_intent, now, synthetic=True)
    key = _st.LocalCleanupKey(bk, _OP_OBL, _TASK_1, _k.Revision(1))
    assert key in st.pending_local_cleanups
    assert key in coord._synthetic_cleanups
    st.pending_local_cleanups[key].stage = "ack_in_flight"
    coord._dom_acks[key] = MagicMock()

    # Simulate worker rejecting synthetic ack with incomplete_verified_attempt_ids.
    req = coord._mk_req(bk, _iso.OperationKind.ADVANCE_OBLIGATION_STEP, None)
    coord._inflight[req.request_id] = _dp._PortMeta(req, ack_key=key)
    ev = _iso.PortEvent(
        request_id=req.request_id,
        tx_id=req.tx_id,
        operation_kind=_iso.OperationKind.ADVANCE_OBLIGATION_STEP,
        binding_key=bk,
        registry_revision=_k.Revision(1),
        executor_epoch=_k.Epoch(1),
        authority_status=_k.AuthorityStatus.CURRENT,
        effect_status=_k.EffectStatus.PROVEN_NO_EFFECT,
        reason=_k.ReasonRef("runner", "incomplete_verified_attempt_ids"),
        worker_slot=0,
        latency_ms=1.0,
        payload=_iso.AdvanceObligationStepResponsePayload(
            obligation_id=_OP_OBL,
            progress_scope=_k.ProgressScope.NONE,
            wait_scope=_k.WaitScope.LOCAL_BLOCKER,
            more=True,
            next_cursor=None,
            idle_blocking=True,
        ),
    )
    coord.ingest_port_event(ev, now_mono=now)

    # Synthetic entry must be dropped and deferred ONLY in _synthetic_cleanup_defer
    # so ordinary obligation maintenance remains immediately eligible.
    assert key not in st.pending_local_cleanups
    assert key not in coord._synthetic_cleanups
    assert key not in coord._dom_acks
    assert (bk, _OP_OBL) not in coord._shared_cleanup_defer
    assert not coord.is_obligation_deferred(_OP_OBL, binding_key=bk, now_mono=now)
    assert coord._synthetic_cleanup_defer[(bk, _OP_OBL)] >= now + coord._defer_s

    auth_intent = _iso.LocalCleanupIntent(
        obligation_id=_OP_OBL,
        task_id=_TASK_1,
        cleanup_revision=_k.Revision(1),
        required_local_machine=_k.MachineName("m0"),
        expected_attempt_ids=(_ATT_1, _ATT_2),
        shared_proof_kind="task_tombstone",
        shared_proof_ref="tasks/000000000001/tombstone.json",
        shared_proof_digest=_DIG_1,
    )
    coord._dedup_cleanup(bk, auth_intent, now + 1.0)
    assert st.pending_local_cleanups[key].intent.expected_attempt_ids == (_ATT_1, _ATT_2)
    assert key not in coord._synthetic_cleanups
    assert (bk, _OP_OBL) not in coord._synthetic_cleanup_defer

    # Same-key authoritative intent arriving while a synthetic entry is STILL active
    # must replace the incomplete synthetic intent and clear stale _dom_acks.
    coord._dedup_cleanup(bk, synthetic_intent, now + 2.0, synthetic=True)
    st.pending_local_cleanups[key] = _st.PendingLocalCleanup(key, synthetic_intent, "receipt_committed", None, now)
    coord._synthetic_cleanups.add(key)
    coord._dom_acks[key] = MagicMock()
    coord._dedup_cleanup(bk, auth_intent, now + 3.0)
    assert st.pending_local_cleanups[key].intent.expected_attempt_ids == (_ATT_1, _ATT_2)
    assert st.pending_local_cleanups[key].stage == "pending_local"
    assert key not in coord._dom_acks
    assert key not in coord._synthetic_cleanups


# ---------------------------------------------------------------------------
# T2-P0-5 & T2-P2-1: Wire v3 FD leaks & C1 control character rejection
# ---------------------------------------------------------------------------


def test_wire_v3_reader_and_writer_do_not_leak_fds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target_dir = tmp_path / "a_directory"
    target_dir.mkdir()
    before_read = _fd_count()
    for _ in range(5):
        with pytest.raises(IsADirectoryError):
            _w3.read_payload_v3(target_dir)
    assert _fd_count() == before_read

    target_file = tmp_path / "progress.json"
    real_replace = os.replace
    real_unlink = os.unlink

    def _boom_replace(_src: Any, _dst: Any, **_kw: Any) -> None:
        raise OSError("injected replace failure")

    def _boom_unlink(path: Any, **_kw: Any) -> None:
        raise PermissionError(f"injected unlink failure: {path}")

    monkeypatch.setattr(os, "replace", _boom_replace)
    monkeypatch.setattr(os, "unlink", _boom_unlink)
    before_write = _fd_count()
    for _ in range(5):
        with pytest.raises(PermissionError):
            _w3.replace_advisory_snapshot(target_file, _valid_v3_payload())
    assert _fd_count() == before_write
    monkeypatch.setattr(os, "replace", real_replace)
    monkeypatch.setattr(os, "unlink", real_unlink)


def test_wire_v3_rejects_c1_control_characters() -> None:
    for code in (0x80, 0x85, 0x9B, 0x9F):
        bad_stage = f"x{chr(code)}y"
        assert _w3.valid_text(bad_stage, _w3.MAX_STAGE_BYTES) is False
        with pytest.raises(ValueError):
            _w3.validate_payload_v3(_valid_v3_payload(stage=bad_stage))


# ---------------------------------------------------------------------------
# T2-P1-5: Mailbox rejects oversized (> 8 KiB) whitespace-padded wire v3 files
# ---------------------------------------------------------------------------


def test_mailbox_rejects_oversized_whitespace_padded_v3_payload(tmp_path: Path) -> None:
    assert _pm.PROGRESS_MAILBOX_READ_MAX_BYTES == _w3.MAX_PAYLOAD_V3_BYTES == 8_192
    mb = tmp_path / "progress.json"
    compact = json.dumps(_valid_v3_payload(local_seq=1), separators=(",", ":"))
    padded = compact + (" " * (9_000 - len(compact)))
    assert len(padded.encode("utf-8")) == 9_000
    mb.write_text(padded, encoding="utf-8")

    reader = _pm.ProgressMailboxReader(startup_sequence=1)
    ref = _pm.LiveAttemptRef(_PROJ_1, _TASK_1, _ATT_1, _TOK_1, mailbox_path=mb)
    assert reader.poll_batch([ref]) == ()
    assert reader.last_errors[(_PROJ_1, _ATT_1)] == "RecordSizeError"


# ---------------------------------------------------------------------------
# T2-P1-6: Failed PUBLISH_PROGRESS retains latest pending sample with backoff
# ---------------------------------------------------------------------------


def test_failed_progress_publication_retains_latest_sample_with_backoff() -> None:
    bk = _bk()
    st = _reactor_state(bk)
    now = 50.0
    coord, _port = _make_coord(st, clock_mono=lambda: now)
    pk = (_PROJ_1, _ATT_1)
    s1 = _pm.ProgressSample(
        _PROJ_1, _TASK_1, _ATT_1, _TOK_1, 1_000_000_001, _valid_v3_payload(local_seq=1), 1, _NOW_UTC
    )
    s2 = _pm.ProgressSample(
        _PROJ_1, _TASK_1, _ATT_1, _TOK_1, 1_000_000_002, _valid_v3_payload(local_seq=2), 2, _NOW_UTC
    )

    # Case 1: UNKNOWN completion restores s1 when no newer sample arrived, with backoff.
    req1 = coord._mk_req(bk, _iso.OperationKind.PUBLISH_PROGRESS, None)
    coord._inflight[req1.request_id] = _dp._PortMeta(req1, prog_key=pk, prog_sample=s1)
    ev1 = _iso.PortEvent(
        request_id=req1.request_id,
        tx_id=req1.tx_id,
        operation_kind=_iso.OperationKind.PUBLISH_PROGRESS,
        binding_key=bk,
        registry_revision=_k.Revision(1),
        executor_epoch=_k.Epoch(1),
        authority_status=_k.AuthorityStatus.CURRENT,
        effect_status=_k.EffectStatus.UNKNOWN,
        reason=_k.ReasonRef("isolation", "timeout"),
        worker_slot=0,
        latency_ms=1.0,
        payload=None,
    )
    coord.ingest_port_event(ev1, now_mono=now)
    assert coord._prog_buf[pk] == s1
    assert coord._prog_intents(now) == []  # backed off
    assert len(coord._prog_intents(now + coord._defer_s)) == 1  # eligible after backoff

    # Case 2: If a newer sample s2 superseded s1 while in flight, keep s2.
    coord._prog_buf[pk] = s2
    req2 = coord._mk_req(bk, _iso.OperationKind.PUBLISH_PROGRESS, None)
    coord._inflight[req2.request_id] = _dp._PortMeta(req2, prog_key=pk, prog_sample=s1)
    ev2 = _iso.PortEvent(
        request_id=req2.request_id,
        tx_id=req2.tx_id,
        operation_kind=_iso.OperationKind.PUBLISH_PROGRESS,
        binding_key=bk,
        registry_revision=_k.Revision(1),
        executor_epoch=_k.Epoch(1),
        authority_status=_k.AuthorityStatus.CURRENT,
        effect_status=_k.EffectStatus.PROVEN_NO_EFFECT,
        reason=_k.ReasonRef("isolation", "transient"),
        worker_slot=0,
        latency_ms=1.0,
        payload=None,
    )
    coord.ingest_port_event(ev2, now_mono=now)
    assert coord._prog_buf[pk] == s2

    # Case 3: Verified supersession (PROVEN_NO_EFFECT with superseded=True and
    # accepted_progress_seq >= failed.progress_seq) completes without re-queuing.
    coord._prog_buf.pop(pk, None)
    req3 = coord._mk_req(bk, _iso.OperationKind.PUBLISH_PROGRESS, None)
    coord._inflight[req3.request_id] = _dp._PortMeta(req3, prog_key=pk, prog_sample=s1)
    ev3 = _iso.PortEvent(
        request_id=req3.request_id,
        tx_id=req3.tx_id,
        operation_kind=_iso.OperationKind.PUBLISH_PROGRESS,
        binding_key=bk,
        registry_revision=_k.Revision(1),
        executor_epoch=_k.Epoch(1),
        authority_status=_k.AuthorityStatus.CURRENT,
        effect_status=_k.EffectStatus.PROVEN_NO_EFFECT,
        reason=None,
        worker_slot=0,
        latency_ms=1.0,
        payload=_iso.PublishProgressResponsePayload(
            task_id=_TASK_1,
            attempt_id=_ATT_1,
            accepted_progress_seq=s2.progress_seq,
            superseded=True,
        ),
    )
    coord.ingest_port_event(ev3, now_mono=now)
    assert pk not in coord._prog_buf
    assert pk not in coord._prog_retry_after
