"""Integration tests for ``qexp_v2.execution.termination``.

Exercises ``LOCAL:60 ATTEMPT_CONTROL`` lock-rank invariants, monotonic state
transitions, real subprocess-group ``SIGTERM -> grace -> SIGKILL -> confirmed``
escalation, mismatched identity fail-closed refusal, real cross-process
``LOCK_NB`` contention, and ``LockHierarchy`` order violations.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.execution.errors import EvidenceCorruptError, ExecutionError
from qqtools.plugins.qexp.execution.evidence import termination_dir
from qqtools.plugins.qexp.execution.launch_gate import launch_gate_lock_key
from qqtools.plugins.qexp.execution.process_probe import (
    ProbeVerdict,
    ProcessProbeResult,
    current_process_identity_parts,
    probe_process_group,
)
from qqtools.plugins.qexp.execution.proofs import compute_termination_decision_id
from qqtools.plugins.qexp.execution.termination import (
    DEFAULT_SIGTERM_GRACE_SECONDS,
    TERMINATION_MAX_BYTES,
    TERMINATION_SCHEMA_VERSION,
    LocalAttemptControlLockRank,
    SharedCommitmentState,
    SignalAttemptRecord,
    SignalStepOutcome,
    TerminationDecision,
    TerminationState,
    attempt_control_lock_key,
    attempt_control_lock_path,
    create_or_load_termination_decision,
    list_termination_decisions,
    mark_termination_shared_committed,
    mark_termination_superseded,
    read_termination_decision,
    step_termination_signal,
    termination_decision_path,
)
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AttemptId,
    BootId,
    FencingToken,
    HostId,
    Incarnation,
    ProcessIdentity,
    ProjectId,
    ReasonRef,
    TaskId,
    ValidationError,
    parse_utc_strict,
)
from qqtools.plugins.qexp.storage.errors import LockOrderViolationError
from qqtools.plugins.qexp.storage.locks import LockHierarchy, LockKey, assert_lock_stack_empty
from qqtools.plugins.qexp.storage.os_env import SignalOutcome
from qqtools.plugins.qexp.storage.store import DurableStore

REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "src"

_PROJECT_ID = ProjectId("proj-term")
_TASK_ID = TaskId("0123456789ab")
_ATTEMPT_ID = AttemptId(_TASK_ID, 1)
_ACQ_ID = AcquisitionId("acq-term-1")
_BINDING_GEN = Incarnation("inc-term-1")
_TOKEN = FencingToken(7)
_HOST_ID = HostId("host-term-1")
_BOOT_ID = BootId("00000000-0000-4000-8000-000000000001")
_T0 = "2026-12-20T14:00:00.000000Z"
_T1 = "2026-12-20T14:00:01.000000Z"
_T2 = "2026-12-20T14:00:02.000000Z"
_T3 = "2026-12-20T14:00:05.000000Z"
_T4 = "2026-12-20T14:00:15.000000Z"
_T5 = "2026-12-20T14:00:20.000000Z"


def _fmt_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _now_utc() -> str:
    return _fmt_utc(datetime.now(timezone.utc))


def _make_identity(
    *,
    host_id: HostId = _HOST_ID,
    boot_id: BootId = _BOOT_ID,
    pid_ns: int = 4026531836,
    pid: int = 12345,
    ticks: int = 54321,
) -> ProcessIdentity:
    return ProcessIdentity(
        host_id=host_id,
        boot_id=boot_id,
        pid_ns=pid_ns,
        wrapper_pid=pid,
        wrapper_start_ticks=ticks,
        process_group_id=pid,
        process_group_start_ticks=ticks,
    )


def _create_decision(
    machine_root: Path,
    *,
    locks: LockHierarchy,
    storage: DurableStore,
    cause: str = "cancel_requested",
    process_identity: ProcessIdentity | None = None,
    grace_seconds: float = DEFAULT_SIGTERM_GRACE_SECONDS,
    now_utc: str = _T0,
    blocking: bool = False,
) -> tuple[TerminationDecision | None, bool]:
    return create_or_load_termination_decision(
        machine_root,
        project_id=_PROJECT_ID,
        binding_gen=_BINDING_GEN,
        acquisition_id=_ACQ_ID,
        task_id=_TASK_ID,
        attempt_id=_ATTEMPT_ID,
        fencing_token=_TOKEN,
        cause=cause,
        process_identity=_make_identity() if process_identity is None else process_identity,
        grace_seconds=grace_seconds,
        now_utc=now_utc,
        locks=locks,
        storage=storage,
        blocking=blocking,
    )


def _real_identity_from_child(ready_line: str) -> ProcessIdentity:
    payload = json.loads(ready_line)
    return ProcessIdentity(
        host_id=HostId(payload["host_id"]),
        boot_id=BootId(payload["boot_id"]),
        pid_ns=int(payload["pid_ns"]),
        wrapper_pid=int(payload["pid"]),
        wrapper_start_ticks=int(payload["start_ticks"]),
        process_group_id=int(payload["pgid"]),
        process_group_start_ticks=int(payload["start_ticks"]),
    )


def _spawn_sigterm_ignoring_group() -> tuple[subprocess.Popen[str], ProcessIdentity]:
    script = (
        "import json, os, signal, time\n"
        "from qqtools.plugins.qexp.execution.process_probe import current_process_identity_parts\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "host_id, boot_id, pid_ns, pid, ticks = current_process_identity_parts()\n"
        "print(json.dumps({\n"
        "    'host_id': host_id.value,\n"
        "    'boot_id': boot_id.value,\n"
        "    'pid_ns': pid_ns,\n"
        "    'pid': pid,\n"
        "    'pgid': os.getpgrp(),\n"
        "    'start_ticks': ticks,\n"
        "}), flush=True)\n"
        "while True:\n"
        "    time.sleep(0.2)\n"
    )
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(SRC_ROOT) if not existing_pp else f"{SRC_ROOT}:{existing_pp}"
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
        env=env,
    )
    assert proc.stdout is not None
    ready_line = proc.stdout.readline()
    assert ready_line, f"child exited early: rc={proc.poll()} stderr={proc.stderr.read() if proc.stderr else ''}"
    identity = _real_identity_from_child(ready_line)
    assert identity.process_group_id == proc.pid
    return proc, identity


def _cleanup_child(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    for stream in (proc.stdout, proc.stderr):
        if stream is not None:
            stream.close()


def _hold_lock_in_subprocess(machine_root: Path) -> subprocess.Popen[str]:
    script = (
        "import sys\n"
        "from pathlib import Path\n"
        "from qqtools.plugins.qexp.execution.termination import attempt_control_lock_key\n"
        "from qqtools.plugins.qexp.kernel import AttemptId, ProjectId, TaskId\n"
        "from qqtools.plugins.qexp.storage.locks import LockHierarchy\n"
        "root = Path(sys.argv[1])\n"
        "key = attempt_control_lock_key(root, ProjectId('proj-term'), AttemptId(TaskId('0123456789ab'), 1))\n"
        "with LockHierarchy().exclusive(key, blocking=True, create=True) as acq:\n"
        "    assert acq.acquired\n"
        "    print('LOCKED', flush=True)\n"
        "    sys.stdin.read()\n"
    )
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(SRC_ROOT) if not existing_pp else f"{SRC_ROOT}:{existing_pp}"
    proc = subprocess.Popen(
        [sys.executable, "-c", script, str(machine_root)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    assert proc.stdout is not None
    line = proc.stdout.readline().strip()
    assert line == "LOCKED", f"lock holder failed: {proc.stderr.read() if proc.stderr else ''}"
    return proc


def _release_holder(proc: subprocess.Popen[str]) -> None:
    if proc.stdin is not None:
        proc.stdin.close()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
    for stream in (proc.stdout, proc.stderr):
        if stream is not None:
            stream.close()


# ---------------------------------------------------------------------------
# 1. Lock rank & path contract
# ---------------------------------------------------------------------------


def test_lock_rank_and_paths_match_contract(tmp_path: Path) -> None:
    assert LocalAttemptControlLockRank.ATTEMPT_CONTROL == 60
    assert int(LocalAttemptControlLockRank.ATTEMPT_CONTROL) == 60
    assert TERMINATION_SCHEMA_VERSION == 2
    assert TERMINATION_MAX_BYTES == 65_536

    lock_path = attempt_control_lock_path(tmp_path, _PROJECT_ID, _ATTEMPT_ID)
    assert lock_path == tmp_path / "locks" / f"attempt-control-{_PROJECT_ID.value}-{_ATTEMPT_ID.value}.lock"

    key = attempt_control_lock_key(tmp_path, _PROJECT_ID, _ATTEMPT_ID)
    assert key == LockKey(domain="local", rank=60, path=lock_path)

    decision_id = compute_termination_decision_id(
        project_id=_PROJECT_ID,
        binding_gen=_BINDING_GEN,
        acquisition_id=_ACQ_ID,
        task_id=_TASK_ID,
        attempt_id=_ATTEMPT_ID,
        fencing_token=_TOKEN,
        cause="cancel_requested",
    )
    assert termination_decision_path(tmp_path, _PROJECT_ID, _ATTEMPT_ID, decision_id) == (
        termination_dir(tmp_path, _PROJECT_ID, _ATTEMPT_ID) / f"{decision_id}.json"
    )
    for bad_id in ("../escape", "term-abc", "term-" + "A" * 48, "term-" + "a" * 47, "a/b"):
        with pytest.raises(ValidationError):
            termination_decision_path(tmp_path, _PROJECT_ID, _ATTEMPT_ID, bad_id)


# ---------------------------------------------------------------------------
# 2. Monotonic state machine, persistence, validation, and strict decode
# ---------------------------------------------------------------------------


def test_monotonic_state_machine_and_idempotence(tmp_path: Path) -> None:
    locks = LockHierarchy()
    storage = DurableStore()

    decision, created = _create_decision(tmp_path, locks=locks, storage=storage, now_utc=_T0)
    assert created is True
    assert decision is not None
    assert decision.state is TerminationState.PENDING
    assert decision.shared_commitment is SharedCommitmentState.PENDING
    assert decision.grace_seconds == DEFAULT_SIGTERM_GRACE_SECONDS

    # Idempotent reload returns (existing, False)
    reloaded, created_again = _create_decision(tmp_path, locks=locks, storage=storage, now_utc=_T1)
    assert created_again is False
    assert reloaded == decision

    # Conflicting immutable creation field fails closed
    with pytest.raises(ExecutionError, match="conflicts"):
        _create_decision(
            tmp_path,
            locks=locks,
            storage=storage,
            process_identity=_make_identity(ticks=99999),
            now_utc=_T1,
        )
    with pytest.raises(ExecutionError, match="conflicts"):
        _create_decision(tmp_path, locks=locks, storage=storage, grace_seconds=3.0, now_utc=_T1)

    # Signaling refused while shared_commitment == pending (even if probe reports ALIVE or ABSENT)
    signals: list[tuple[int, int]] = []
    uncommitted = step_termination_signal(
        tmp_path,
        project_id=_PROJECT_ID,
        attempt_id=_ATTEMPT_ID,
        decision_id=decision.decision_id,
        now_utc=_T1,
        locks=locks,
        storage=storage,
        probe_fn=lambda _pi: ProcessProbeResult(verdict=ProbeVerdict.ALIVE, reason=None, exact_state="alive"),
        signal_fn=lambda pgid, sig: signals.append((pgid, sig)) or "delivered",  # type: ignore[func-returns-value]
    )
    assert uncommitted.status == "deferred_uncommitted"
    assert uncommitted.decision == decision
    assert uncommitted.reason is not None
    assert signals == []

    # Advance pending -> signal_committed; idempotent replay preserves state
    committed = mark_termination_shared_committed(
        tmp_path,
        project_id=_PROJECT_ID,
        attempt_id=_ATTEMPT_ID,
        decision_id=decision.decision_id,
        committed_at=_T1,
        locks=locks,
        storage=storage,
    )
    assert committed is not None
    assert committed.state is TerminationState.SIGNAL_COMMITTED
    assert committed.shared_commitment is SharedCommitmentState.COMMITTED
    assert committed.shared_committed_at == _T1

    assert (
        mark_termination_shared_committed(
            tmp_path,
            project_id=_PROJECT_ID,
            attempt_id=_ATTEMPT_ID,
            decision_id=decision.decision_id,
            committed_at=_T2,
            locks=locks,
            storage=storage,
        )
        == committed
    )

    # Natural exit bypass rejected after signal_committed
    with pytest.raises(ExecutionError, match="cannot supersede"):
        mark_termination_superseded(
            tmp_path,
            project_id=_PROJECT_ID,
            attempt_id=_ATTEMPT_ID,
            decision_id=decision.decision_id,
            superseded_at=_T2,
            locks=locks,
            storage=storage,
        )

    # Advance signal_committed -> sigterm_sent -> sigkill_sent -> confirmed
    sent_term = step_termination_signal(
        tmp_path,
        project_id=_PROJECT_ID,
        attempt_id=_ATTEMPT_ID,
        decision_id=decision.decision_id,
        now_utc=_T2,
        now_mono=100.0,
        locks=locks,
        storage=storage,
        probe_fn=lambda _pi: ProcessProbeResult(verdict=ProbeVerdict.ALIVE, reason=None, exact_state="alive"),
        signal_fn=lambda pgid, sig: signals.append((pgid, sig)) or "delivered",  # type: ignore[func-returns-value]
    )
    assert sent_term.status == "sigterm_sent"
    assert sent_term.decision is not None
    assert signals == [(12345, int(signal.SIGTERM))]

    # Calling mark_termination_shared_committed on sigterm_sent MUST NOT regress state
    assert (
        mark_termination_shared_committed(
            tmp_path,
            project_id=_PROJECT_ID,
            attempt_id=_ATTEMPT_ID,
            decision_id=decision.decision_id,
            committed_at=_T3,
            locks=locks,
            storage=storage,
        )
        == sent_term.decision
    )
    with pytest.raises(ExecutionError, match="cannot supersede"):
        mark_termination_superseded(
            tmp_path,
            project_id=_PROJECT_ID,
            attempt_id=_ATTEMPT_ID,
            decision_id=decision.decision_id,
            superseded_at=_T3,
            locks=locks,
            storage=storage,
        )

    # Within grace waits
    waiting = step_termination_signal(
        tmp_path,
        project_id=_PROJECT_ID,
        attempt_id=_ATTEMPT_ID,
        decision_id=decision.decision_id,
        now_utc=_T3,
        now_mono=101.0,
        locks=locks,
        storage=storage,
        probe_fn=lambda _pi: ProcessProbeResult(verdict=ProbeVerdict.ALIVE, reason=None, exact_state="alive"),
        signal_fn=lambda pgid, sig: signals.append((pgid, sig)) or "delivered",  # type: ignore[func-returns-value]
    )
    assert waiting.status == "waiting_grace"
    assert len(signals) == 1

    # Past grace sends SIGKILL
    sent_kill = step_termination_signal(
        tmp_path,
        project_id=_PROJECT_ID,
        attempt_id=_ATTEMPT_ID,
        decision_id=decision.decision_id,
        now_utc=_T4,
        now_mono=110.0,
        locks=locks,
        storage=storage,
        probe_fn=lambda _pi: ProcessProbeResult(verdict=ProbeVerdict.ALIVE, reason=None, exact_state="alive"),
        signal_fn=lambda pgid, sig: signals.append((pgid, sig)) or "delivered",  # type: ignore[func-returns-value]
    )
    assert sent_kill.status == "sigkill_sent"
    assert signals[-1] == (12345, int(signal.SIGKILL))

    # Re-stepping while sigkill_sent and still ALIVE re-sends SIGKILL idempotently
    resent_kill = step_termination_signal(
        tmp_path,
        project_id=_PROJECT_ID,
        attempt_id=_ATTEMPT_ID,
        decision_id=decision.decision_id,
        now_utc=_T5,
        now_mono=115.0,
        locks=locks,
        storage=storage,
        probe_fn=lambda _pi: ProcessProbeResult(verdict=ProbeVerdict.ALIVE, reason=None, exact_state="alive"),
        signal_fn=lambda pgid, sig: signals.append((pgid, sig)) or "delivered",  # type: ignore[func-returns-value]
    )
    assert resent_kill.status == "sigkill_sent"
    assert resent_kill.decision is not None
    assert len(resent_kill.decision.signal_attempts) == 3

    # Natural exit after SIGKILL -> confirmed; supersede still rejected
    confirmed = step_termination_signal(
        tmp_path,
        project_id=_PROJECT_ID,
        attempt_id=_ATTEMPT_ID,
        decision_id=decision.decision_id,
        now_utc=_T5,
        locks=locks,
        storage=storage,
        probe_fn=lambda _pi: ProcessProbeResult(
            verdict=ProbeVerdict.ABSENT,
            reason=ReasonRef("execution", "process_absent"),
            exact_state="exited_absent",
        ),
        signal_fn=lambda pgid, sig: signals.append((pgid, sig)) or "delivered",  # type: ignore[func-returns-value]
    )
    assert confirmed.status == "confirmed"
    assert confirmed.decision is not None
    assert confirmed.decision.confirmed_at == _T5
    assert (
        mark_termination_shared_committed(
            tmp_path,
            project_id=_PROJECT_ID,
            attempt_id=_ATTEMPT_ID,
            decision_id=decision.decision_id,
            committed_at=_T5,
            locks=locks,
            storage=storage,
        )
        == confirmed.decision
    )
    with pytest.raises(ExecutionError, match="cannot supersede"):
        mark_termination_superseded(
            tmp_path,
            project_id=_PROJECT_ID,
            attempt_id=_ATTEMPT_ID,
            decision_id=decision.decision_id,
            superseded_at=_T5,
            locks=locks,
            storage=storage,
        )

    # Terminal confirmed step is a no-op
    signal_count = len(signals)
    assert (
        step_termination_signal(
            tmp_path,
            project_id=_PROJECT_ID,
            attempt_id=_ATTEMPT_ID,
            decision_id=decision.decision_id,
            now_utc=_T5,
            locks=locks,
            storage=storage,
            probe_fn=lambda _pi: pytest.fail("should not probe confirmed decision"),
            signal_fn=lambda _p, _s: pytest.fail("should not signal confirmed decision"),
        ).status
        == "confirmed"
    )
    assert len(signals) == signal_count
    assert_lock_stack_empty()


def test_natural_exit_supersede_bypass_and_model_invariants(tmp_path: Path) -> None:
    locks = LockHierarchy()
    storage = DurableStore()

    decision, created = _create_decision(tmp_path, locks=locks, storage=storage, cause="natural_exit_race", now_utc=_T0)
    assert created is True
    assert decision is not None

    superseded = mark_termination_superseded(
        tmp_path,
        project_id=_PROJECT_ID,
        attempt_id=_ATTEMPT_ID,
        decision_id=decision.decision_id,
        superseded_at=_T1,
        locks=locks,
        storage=storage,
    )
    assert superseded is not None
    assert superseded.state is TerminationState.SUPERSEDED
    assert superseded.superseded_at == _T1
    assert superseded.shared_commitment is SharedCommitmentState.PENDING

    # Idempotent replay on superseded
    assert (
        mark_termination_superseded(
            tmp_path,
            project_id=_PROJECT_ID,
            attempt_id=_ATTEMPT_ID,
            decision_id=decision.decision_id,
            superseded_at=_T2,
            locks=locks,
            storage=storage,
        )
        == superseded
    )
    # Reject committing a superseded decision
    with pytest.raises(ExecutionError, match="superseded"):
        mark_termination_shared_committed(
            tmp_path,
            project_id=_PROJECT_ID,
            attempt_id=_ATTEMPT_ID,
            decision_id=decision.decision_id,
            committed_at=_T2,
            locks=locks,
            storage=storage,
        )
    # Step returns superseded without probing or signaling
    outcome = step_termination_signal(
        tmp_path,
        project_id=_PROJECT_ID,
        attempt_id=_ATTEMPT_ID,
        decision_id=decision.decision_id,
        now_utc=_T2,
        locks=locks,
        storage=storage,
        probe_fn=lambda _pi: pytest.fail("should not probe superseded decision"),
        signal_fn=lambda _p, _s: pytest.fail("should not signal superseded decision"),
    )
    assert outcome.status == "superseded"

    # Model-level regression and exact-key validation
    with pytest.raises(ValidationError):
        replace(decision, decision_id="term-" + "0" * 48)
    with pytest.raises(ValidationError):
        replace(decision, state=TerminationState.SIGNAL_COMMITTED)
    with pytest.raises(ValidationError):
        replace(
            decision,
            shared_commitment=SharedCommitmentState.COMMITTED,
            shared_committed_at=_T1,
            state=TerminationState.SIGKILL_SENT,
            sigkill_sent_at=_T1,
            updated_at=_T1,
            signal_attempts=(SignalAttemptRecord("SIGKILL", _T1, "delivered"),),
        )
    with pytest.raises(ValidationError):
        replace(
            decision,
            signal_attempts=(SignalAttemptRecord("SIGTERM", _T0, "delivered"),),
        )

    raw = decision.to_dict()
    raw["extra_key"] = True
    with pytest.raises(EvidenceCorruptError):
        TerminationDecision.from_dict(raw)
    missing = decision.to_dict()
    missing.pop("grace_seconds")
    with pytest.raises(EvidenceCorruptError):
        TerminationDecision.from_dict(missing)


def test_list_read_strict_validation_and_signal_edge_cases(tmp_path: Path) -> None:
    locks = LockHierarchy()
    storage = DurableStore()

    assert list_termination_decisions(tmp_path, _PROJECT_ID, _ATTEMPT_ID, storage=storage) == ()

    d_late, _ = _create_decision(tmp_path, locks=locks, storage=storage, cause="cause_b", now_utc=_T2)
    d_early, _ = _create_decision(tmp_path, locks=locks, storage=storage, cause="cause_a", now_utc=_T1)
    assert d_late is not None and d_early is not None

    # Transient DurableStore temp files (.<decision_id>.json.<32-hex>.tmp) are ignored during scan
    t_dir = termination_dir(tmp_path, _PROJECT_ID, _ATTEMPT_ID)
    real_tmp = t_dir / f".{d_early.decision_id}.json.{'a' * 32}.tmp"
    real_tmp.write_text("partial", encoding="utf-8")
    listed = list_termination_decisions(tmp_path, _PROJECT_ID, _ATTEMPT_ID, storage=storage)
    assert [item.decision_id for item in listed] == [d_early.decision_id, d_late.decision_id]

    # Non-DurableStore temp files and symlinked temp names are rejected fail-closed
    for bad_name in (f"{d_early.decision_id}.json.abc123.tmp", ".foo.tmp"):
        bad_tmp = t_dir / bad_name
        bad_tmp.write_text("partial", encoding="utf-8")
        with pytest.raises(EvidenceCorruptError):
            list_termination_decisions(tmp_path, _PROJECT_ID, _ATTEMPT_ID, storage=storage)
        bad_tmp.unlink()
    sym_tmp = t_dir / f".{d_early.decision_id}.json.{'b' * 32}.tmp"
    os.symlink(real_tmp, sym_tmp)
    with pytest.raises(EvidenceCorruptError):
        list_termination_decisions(tmp_path, _PROJECT_ID, _ATTEMPT_ID, storage=storage)
    sym_tmp.unlink()

    # Wrong filename rejected
    bad_path = t_dir / f"{d_late.decision_id}.json"
    tampered_path = tmp_path / "wrong.json"
    tampered_path.write_bytes(bad_path.read_bytes())
    with pytest.raises(EvidenceCorruptError):
        read_termination_decision(tampered_path, storage=storage)

    # Unexpected non-matching .json rejected fail-closed
    rogue = t_dir / "rogue.json"
    rogue.write_text("{}", encoding="utf-8")
    with pytest.raises(EvidenceCorruptError):
        list_termination_decisions(tmp_path, _PROJECT_ID, _ATTEMPT_ID, storage=storage)
    rogue.unlink()

    # Symlink rejected by O_NOFOLLOW
    sym = t_dir / f"term-{'f' * 48}.json"
    os.symlink(bad_path, sym)
    with pytest.raises(EvidenceCorruptError):
        read_termination_decision(sym, storage=storage)
    with pytest.raises(EvidenceCorruptError):
        list_termination_decisions(tmp_path, _PROJECT_ID, _ATTEMPT_ID, storage=storage)
    sym.unlink()

    # Signal failure leaves state unchanged; absent_or_mismatch re-probes before confirming
    mark_termination_shared_committed(
        tmp_path,
        project_id=_PROJECT_ID,
        attempt_id=_ATTEMPT_ID,
        decision_id=d_early.decision_id,
        committed_at=_T1,
        locks=locks,
        storage=storage,
    )
    failed = step_termination_signal(
        tmp_path,
        project_id=_PROJECT_ID,
        attempt_id=_ATTEMPT_ID,
        decision_id=d_early.decision_id,
        now_utc=_T2,
        locks=locks,
        storage=storage,
        probe_fn=lambda _pi: ProcessProbeResult(verdict=ProbeVerdict.ALIVE, reason=None, exact_state="alive"),
        signal_fn=lambda _p, _s: "failed",
    )
    assert failed.status == "invalid"
    assert failed.decision is not None
    assert failed.decision.state is TerminationState.SIGNAL_COMMITTED

    probe_seq = iter(
        (
            ProcessProbeResult(verdict=ProbeVerdict.ALIVE, reason=None, exact_state="alive"),
            ProcessProbeResult(
                verdict=ProbeVerdict.ABSENT,
                reason=ReasonRef("execution", "process_absent"),
                exact_state="exited_absent",
            ),
        )
    )
    raced = step_termination_signal(
        tmp_path,
        project_id=_PROJECT_ID,
        attempt_id=_ATTEMPT_ID,
        decision_id=d_early.decision_id,
        now_utc=_T2,
        locks=locks,
        storage=storage,
        probe_fn=lambda _pi: next(probe_seq),
        signal_fn=lambda _p, _s: "absent_or_mismatch",
    )
    assert raced.status == "confirmed"

    # Bounded signal_attempts prevents exceeding TERMINATION_MAX_BYTES on repeated SIGKILLs
    mark_termination_shared_committed(
        tmp_path,
        project_id=_PROJECT_ID,
        attempt_id=_ATTEMPT_ID,
        decision_id=d_late.decision_id,
        committed_at=_T2,
        locks=locks,
        storage=storage,
    )
    cur_dt = parse_utc_strict(_T3)
    cur_mono = 200.0
    alive_probe = lambda _pi: ProcessProbeResult(verdict=ProbeVerdict.ALIVE, reason=None, exact_state="alive")
    ok_sig: Any = lambda _p, _s: "delivered"
    step_termination_signal(
        tmp_path,
        project_id=_PROJECT_ID,
        attempt_id=_ATTEMPT_ID,
        decision_id=d_late.decision_id,
        now_utc=_fmt_utc(cur_dt),
        now_mono=cur_mono,
        locks=locks,
        storage=storage,
        probe_fn=alive_probe,
        signal_fn=ok_sig,
    )
    cur_dt += timedelta(seconds=20)
    cur_mono += 20.0
    last_outcome: SignalStepOutcome | None = None
    for _ in range(132):
        last_outcome = step_termination_signal(
            tmp_path,
            project_id=_PROJECT_ID,
            attempt_id=_ATTEMPT_ID,
            decision_id=d_late.decision_id,
            now_utc=_fmt_utc(cur_dt),
            now_mono=cur_mono,
            locks=locks,
            storage=storage,
            probe_fn=alive_probe,
            signal_fn=ok_sig,
        )
        cur_dt += timedelta(milliseconds=10)
        cur_mono += 0.01
    assert last_outcome is not None
    assert last_outcome.status == "sigkill_sent"
    assert last_outcome.decision is not None
    assert len(last_outcome.decision.signal_attempts) == 128
    assert termination_decision_path(tmp_path, _PROJECT_ID, _ATTEMPT_ID, d_late.decision_id).stat().st_size <= (
        TERMINATION_MAX_BYTES
    )


# ---------------------------------------------------------------------------
# 3. Real subprocess group: SIGTERM -> waiting_grace -> SIGKILL -> confirmed
# ---------------------------------------------------------------------------


def test_real_subprocess_group_sigterm_grace_sigkill_confirmed(tmp_path: Path) -> None:
    locks = LockHierarchy()
    storage = DurableStore()
    proc, identity = _spawn_sigterm_ignoring_group()
    try:
        t_create = _now_utc()
        decision, created = _create_decision(
            tmp_path,
            locks=locks,
            storage=storage,
            cause="user_cancel_real_pgid",
            process_identity=identity,
            grace_seconds=0.4,
            now_utc=t_create,
        )
        assert created is True
        assert decision is not None

        committed = mark_termination_shared_committed(
            tmp_path,
            project_id=_PROJECT_ID,
            attempt_id=_ATTEMPT_ID,
            decision_id=decision.decision_id,
            committed_at=_now_utc(),
            locks=locks,
            storage=storage,
        )
        assert committed is not None

        # Step 1: real SIGTERM delivered; subprocess ignores it and stays alive
        step1 = step_termination_signal(
            tmp_path,
            project_id=_PROJECT_ID,
            attempt_id=_ATTEMPT_ID,
            decision_id=decision.decision_id,
            now_utc=_now_utc(),
            locks=locks,
            storage=storage,
        )
        assert step1.status == "sigterm_sent"
        assert step1.decision is not None
        assert step1.decision.state is TerminationState.SIGTERM_SENT

        # Step 2: within grace window -> waiting_grace, child still alive
        step2 = step_termination_signal(
            tmp_path,
            project_id=_PROJECT_ID,
            attempt_id=_ATTEMPT_ID,
            decision_id=decision.decision_id,
            now_utc=_fmt_utc(parse_utc_strict(step1.decision.sigterm_sent_at or t_create) + timedelta(seconds=0.1)),
            locks=locks,
            storage=storage,
        )
        assert step2.status == "waiting_grace"
        assert proc.poll() is None

        # Step 3: past grace window -> real SIGKILL kills the group
        time.sleep(0.45)
        step3 = step_termination_signal(
            tmp_path,
            project_id=_PROJECT_ID,
            attempt_id=_ATTEMPT_ID,
            decision_id=decision.decision_id,
            now_utc=_now_utc(),
            locks=locks,
            storage=storage,
        )
        assert step3.status == "sigkill_sent"
        assert step3.decision is not None
        assert step3.decision.state is TerminationState.SIGKILL_SENT

        rc = proc.wait(timeout=5)
        assert rc == -int(signal.SIGKILL)

        # Step 4: real OS probe reports ABSENT -> confirmed
        step4 = step_termination_signal(
            tmp_path,
            project_id=_PROJECT_ID,
            attempt_id=_ATTEMPT_ID,
            decision_id=decision.decision_id,
            now_utc=_now_utc(),
            locks=locks,
            storage=storage,
        )
        assert step4.status == "confirmed"
        assert step4.decision is not None
        assert step4.decision.state is TerminationState.CONFIRMED
        assert [rec.signal_name for rec in step4.decision.signal_attempts] == ["SIGTERM", "SIGKILL"]
    finally:
        _cleanup_child(proc)
    assert_lock_stack_empty()


# ---------------------------------------------------------------------------
# 4. Mismatched start_ticks / host_id / pid_ns -> UNKNOWN -> zero signals
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mismatch_field", ["start_ticks", "host_id", "pid_ns"])
def test_mismatched_identity_refuses_to_signal(tmp_path: Path, mismatch_field: str) -> None:
    locks = LockHierarchy()
    storage = DurableStore()
    proc, real_id = _spawn_sigterm_ignoring_group()
    try:
        if mismatch_field == "start_ticks":
            spoofed = replace(
                real_id,
                wrapper_start_ticks=real_id.wrapper_start_ticks + 1,
                process_group_start_ticks=real_id.process_group_start_ticks + 1,
            )
        elif mismatch_field == "host_id":
            spoofed = replace(real_id, host_id=HostId("foreign-host-xyz"))
        else:
            spoofed = replace(real_id, pid_ns=real_id.pid_ns + 1)

        assert probe_process_group(spoofed).verdict is ProbeVerdict.UNKNOWN

        t_now = _now_utc()
        decision, _ = _create_decision(
            tmp_path,
            locks=locks,
            storage=storage,
            cause=f"mismatch_{mismatch_field}",
            process_identity=spoofed,
            now_utc=t_now,
        )
        assert decision is not None
        mark_termination_shared_committed(
            tmp_path,
            project_id=_PROJECT_ID,
            attempt_id=_ATTEMPT_ID,
            decision_id=decision.decision_id,
            committed_at=_now_utc(),
            locks=locks,
            storage=storage,
        )

        signal_calls: list[tuple[int, int]] = []

        def _spy_signal(pgid: int, signum: int) -> SignalOutcome:
            signal_calls.append((pgid, signum))
            return "delivered"

        outcome = step_termination_signal(
            tmp_path,
            project_id=_PROJECT_ID,
            attempt_id=_ATTEMPT_ID,
            decision_id=decision.decision_id,
            now_utc=_now_utc(),
            locks=locks,
            storage=storage,
            signal_fn=_spy_signal,
        )
        assert outcome.status == "deferred_unknown_probe"
        assert outcome.reason is not None
        assert outcome.decision is not None
        assert outcome.decision.state is TerminationState.SIGNAL_COMMITTED
        assert signal_calls == []
        assert proc.poll() is None
    finally:
        _cleanup_child(proc)
    assert_lock_stack_empty()


# ---------------------------------------------------------------------------
# 5. Cross-process LOCK_NB contention returns deferred_lock_busy immediately
# ---------------------------------------------------------------------------


def test_nonblocking_lock_contention_returns_immediately(tmp_path: Path) -> None:
    locks = LockHierarchy()
    storage = DurableStore()
    decision, created = _create_decision(tmp_path, locks=locks, storage=storage, now_utc=_T0)
    assert created is True and decision is not None

    holder = _hold_lock_in_subprocess(tmp_path)
    try:
        start = time.monotonic()
        assert _create_decision(tmp_path, locks=locks, storage=storage, now_utc=_T1, blocking=False) == (None, False)
        assert (
            mark_termination_shared_committed(
                tmp_path,
                project_id=_PROJECT_ID,
                attempt_id=_ATTEMPT_ID,
                decision_id=decision.decision_id,
                committed_at=_T1,
                locks=locks,
                storage=storage,
                blocking=False,
            )
            is None
        )
        assert (
            mark_termination_superseded(
                tmp_path,
                project_id=_PROJECT_ID,
                attempt_id=_ATTEMPT_ID,
                decision_id=decision.decision_id,
                superseded_at=_T1,
                locks=locks,
                storage=storage,
                blocking=False,
            )
            is None
        )
        outcome = step_termination_signal(
            tmp_path,
            project_id=_PROJECT_ID,
            attempt_id=_ATTEMPT_ID,
            decision_id=decision.decision_id,
            now_utc=_T1,
            locks=locks,
            storage=storage,
            blocking=False,
        )
        elapsed = time.monotonic() - start
        assert outcome.status == "deferred_lock_busy"
        assert outcome.decision is None
        assert outcome.reason is not None
        assert elapsed < 2.0
    finally:
        _release_holder(holder)
    assert_lock_stack_empty()


# ---------------------------------------------------------------------------
# 6. LockHierarchy rank guard: ATTEMPT_CONTROL(60) -> LOCAL_ADMISSION(40) forbidden
# ---------------------------------------------------------------------------


def test_lock_order_guard_blocks_60_to_40_and_60_to_50(tmp_path: Path) -> None:
    locks = LockHierarchy()
    control_key = attempt_control_lock_key(tmp_path, _PROJECT_ID, _ATTEMPT_ID)
    admission_key = LockKey(domain="local", rank=40, path=tmp_path / "locks" / "local_admission.lock")
    gate_key = launch_gate_lock_key(tmp_path, _PROJECT_ID, _ATTEMPT_ID)

    with locks.exclusive(control_key, blocking=False, create=True) as acq:
        assert acq.acquired
        with pytest.raises(LockOrderViolationError):
            with locks.exclusive(admission_key, blocking=False, create=True):
                pass
        with pytest.raises(LockOrderViolationError):
            with locks.exclusive(gate_key, blocking=False, create=True):
                pass

    # Ascending 50 -> 60 remains valid
    with locks.exclusive(gate_key, blocking=False, create=True) as gate_acq:
        assert gate_acq.acquired
        with locks.exclusive(control_key, blocking=False, create=True) as ctrl_acq:
            assert ctrl_acq.acquired
    assert_lock_stack_empty()


def test_invalid_signal_history_rejected_and_blocks_sigkill(tmp_path: Path) -> None:
    locks = LockHierarchy()
    storage = DurableStore()
    decision, created = _create_decision(tmp_path, locks=locks, storage=storage, grace_seconds=0.0, now_utc=_T0)
    assert created is True and decision is not None
    committed = mark_termination_shared_committed(
        tmp_path,
        project_id=_PROJECT_ID,
        attempt_id=_ATTEMPT_ID,
        decision_id=decision.decision_id,
        committed_at=_T1,
        locks=locks,
        storage=storage,
    )
    assert committed is not None

    with pytest.raises(ValidationError, match="invalid signal outcome"):
        SignalAttemptRecord("SIGTERM", _T2, "bogus")  # type: ignore[arg-type]

    base = committed.to_dict()
    invalid_cases: list[dict[str, Any]] = [
        # sigterm_sent with only failed SIGTERM
        {
            **base,
            "state": "sigterm_sent",
            "sigterm_sent_at": _T2,
            "updated_at": _T2,
            "signal_attempts": [{"signal_name": "SIGTERM", "sent_at": _T2, "outcome": "failed", "reason": None}],
        },
        # sigterm_sent with mismatched sigterm_sent_at vs delivered SIGTERM sent_at
        {
            **base,
            "state": "sigterm_sent",
            "sigterm_sent_at": _T2,
            "updated_at": _T3,
            "signal_attempts": [{"signal_name": "SIGTERM", "sent_at": _T3, "outcome": "delivered", "reason": None}],
        },
        # sigterm_sent with attempt before shared_committed_at
        {
            **base,
            "state": "sigterm_sent",
            "sigterm_sent_at": _T0,
            "updated_at": _T2,
            "signal_attempts": [{"signal_name": "SIGTERM", "sent_at": _T0, "outcome": "delivered", "reason": None}],
        },
        # Out-of-order signal_attempts timestamps
        {
            **base,
            "state": "sigkill_sent",
            "sigterm_sent_at": _T3,
            "sigkill_sent_at": _T2,
            "updated_at": _T3,
            "signal_attempts": [
                {"signal_name": "SIGTERM", "sent_at": _T3, "outcome": "delivered", "reason": None},
                {"signal_name": "SIGKILL", "sent_at": _T2, "outcome": "delivered", "reason": None},
            ],
        },
        # sigkill_sent without prior delivered SIGTERM
        {
            **base,
            "state": "sigkill_sent",
            "sigterm_sent_at": _T2,
            "sigkill_sent_at": _T3,
            "updated_at": _T3,
            "signal_attempts": [{"signal_name": "SIGKILL", "sent_at": _T3, "outcome": "delivered", "reason": None}],
        },
        # Same-microsecond [SIGKILL, SIGTERM] order rejected
        {
            **base,
            "state": "sigkill_sent",
            "sigterm_sent_at": _T2,
            "sigkill_sent_at": _T2,
            "updated_at": _T2,
            "signal_attempts": [
                {"signal_name": "SIGKILL", "sent_at": _T2, "outcome": "delivered", "reason": None},
                {"signal_name": "SIGTERM", "sent_at": _T2, "outcome": "delivered", "reason": None},
            ],
        },
        # sigkill_sent before configured grace period (30s grace, 3s elapsed)
        {
            **base,
            "grace_seconds": 30.0,
            "state": "sigkill_sent",
            "sigterm_sent_at": _T2,
            "sigkill_sent_at": _T3,
            "updated_at": _T3,
            "signal_attempts": [
                {"signal_name": "SIGTERM", "sent_at": _T2, "outcome": "delivered", "reason": None},
                {"signal_name": "SIGKILL", "sent_at": _T3, "outcome": "delivered", "reason": None},
            ],
        },
        # confirmed with attempt recorded after confirmed_at
        {
            **base,
            "state": "confirmed",
            "sigterm_sent_at": _T2,
            "confirmed_at": _T2,
            "updated_at": _T3,
            "signal_attempts": [
                {"signal_name": "SIGTERM", "sent_at": _T2, "outcome": "delivered", "reason": None},
                {"signal_name": "SIGTERM", "sent_at": _T3, "outcome": "delivered", "reason": None},
            ],
        },
    ]
    for case in invalid_cases:
        with pytest.raises(EvidenceCorruptError):
            TerminationDecision.from_dict(case)

    # Corrupt persisted failed-only sigterm_sent file refuses to escalate to SIGKILL
    path = termination_decision_path(tmp_path, _PROJECT_ID, _ATTEMPT_ID, decision.decision_id)
    storage.atomic_replace_json(path, invalid_cases[0], max_bytes=TERMINATION_MAX_BYTES)
    signals: list[tuple[int, int]] = []
    outcome = step_termination_signal(
        tmp_path,
        project_id=_PROJECT_ID,
        attempt_id=_ATTEMPT_ID,
        decision_id=decision.decision_id,
        now_utc=_T4,
        locks=locks,
        storage=storage,
        probe_fn=lambda _pi: ProcessProbeResult(verdict=ProbeVerdict.ALIVE, reason=None, exact_state="alive"),
        signal_fn=lambda pgid, sig: signals.append((pgid, sig)) or "delivered",  # type: ignore[func-returns-value]
    )
    assert outcome.status == "invalid"
    assert outcome.decision is None
    assert signals == []
    assert_lock_stack_empty()


def test_lock_order_guard_blocks_reverse_40_to_60(tmp_path: Path) -> None:
    locks = LockHierarchy()
    storage = DurableStore()
    decision, created = _create_decision(tmp_path, locks=locks, storage=storage, now_utc=_T0)
    assert created is True and decision is not None
    admission_key = LockKey(domain="local", rank=40, path=tmp_path / "locks" / "local_admission.lock")

    with locks.exclusive(admission_key, blocking=False, create=True) as acq:
        assert acq.acquired
        with pytest.raises(LockOrderViolationError, match="40 -> 60"):
            _create_decision(tmp_path, locks=locks, storage=storage, cause="other_cause", now_utc=_T1)
        with pytest.raises(LockOrderViolationError, match="40 -> 60"):
            mark_termination_shared_committed(
                tmp_path,
                project_id=_PROJECT_ID,
                attempt_id=_ATTEMPT_ID,
                decision_id=decision.decision_id,
                committed_at=_T1,
                locks=locks,
                storage=storage,
            )
        with pytest.raises(LockOrderViolationError, match="40 -> 60"):
            mark_termination_superseded(
                tmp_path,
                project_id=_PROJECT_ID,
                attempt_id=_ATTEMPT_ID,
                decision_id=decision.decision_id,
                superseded_at=_T1,
                locks=locks,
                storage=storage,
            )
        with pytest.raises(LockOrderViolationError, match="40 -> 60"):
            step_termination_signal(
                tmp_path,
                project_id=_PROJECT_ID,
                attempt_id=_ATTEMPT_ID,
                decision_id=decision.decision_id,
                now_utc=_T1,
                locks=locks,
                storage=storage,
            )
    assert_lock_stack_empty()
