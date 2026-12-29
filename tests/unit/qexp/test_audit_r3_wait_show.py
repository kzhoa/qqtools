"""Regression tests for Round-3 wait/show/progress audit fixes (B-1, B-9, B-14, B-2 light, B-11)."""

from __future__ import annotations

import argparse
import io
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel
from qqtools.plugins.qexp.app.cli import dispatch as _dispatch  # noqa: F401
from qqtools.plugins.qexp.app.cli import handlers_everyday as _h
from qqtools.plugins.qexp.app.cli.dispatch import CliRuntimeContext
from qqtools.plugins.qexp.app.commands import wait_logs as _wl
from qqtools.plugins.qexp.app.commands.models import ProjectResolution, UsageError, WaitResult
from qqtools.plugins.qexp.app.queries import _task_io
from qqtools.plugins.qexp.app.queries import tasks as _tasks
from qqtools.plugins.qexp.app.queries.models import ObservationMeta
from qqtools.plugins.qexp.isolation import BindingKey
from qqtools.plugins.qexp.projections.coverage.vector import CoverageEnvelope, CoverageState

_TID_A = kernel.TaskId("nt6prjsa14j5")
_AID_1 = kernel.AttemptId(task_id=_TID_A, attempt_number=1)
_AID_2 = kernel.AttemptId(task_id=_TID_A, attempt_number=2)
_BK = BindingKey(
    project_id=kernel.ProjectId("proj-001"),
    runtime_id=kernel.RuntimeId("a" * 64),
    binding_gen=kernel.Incarnation("bg-1"),
)
_REV = kernel.Revision(1)


def _verified_cov() -> CoverageEnvelope:
    return CoverageEnvelope(state=CoverageState.VERIFIED, verdict=kernel.ProofVerdict.VERIFIED)


def _make_ctx(tmp_path: Path) -> CliRuntimeContext:
    return CliRuntimeContext(
        cwd=tmp_path,
        env={},
        stdin=io.StringIO(),
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        is_tty=False,
        runtime_root=str(tmp_path / "rt"),
        project_arg=None,
        expected_machine=None,
        output_format="human",
        details=False,
        quiet=False,
        yes=True,
        no_input=True,
        color=False,
        unicode=False,
        terminal_width=100,
    )


def _make_proj(tmp_path: Path) -> ProjectResolution:
    proj_dir = tmp_path / "proj"
    return ProjectResolution(
        shared_root=proj_dir / ".qexp",
        project_root=proj_dir,
        project_id=kernel.ProjectId("proj-001"),
        source="cli",
        machine_name=kernel.MachineName("node-a"),
    )


def _fake_port(entries: dict[str, str], *, verdict: kernel.ProofVerdict | None = kernel.ProofVerdict.VERIFIED) -> Any:
    event = SimpleNamespace(
        payload=SimpleNamespace(
            summary_entries=entries,
            verdict=verdict,
            reason=None,
        ),
        reason=None,
    )
    return SimpleNamespace(execute=lambda _req, **_kw: event)


# ---------------------------------------------------------------------------
# B-1: shared_settled="true" with unconsumed_closed on queued task is NOT terminal
# ---------------------------------------------------------------------------


def test_b1_poll_task_isolated_ignores_unconsumed_closed_on_queued_task() -> None:
    port = _fake_port(
        {
            "task_phase": "queued",
            "shared_settled": "true",
            "shared_proof_kind": "unconsumed_closed",
        }
    )
    out = _wl._poll_task_isolated(
        _TID_A,
        pinned_attempt_id=None,
        port=port,
        binding_key=_BK,
        canonical_shared_root="/tmp/shared",
        registry_revision=_REV,
        binding_enabled=True,
        deadline_mono=100.0,
        monotonic_fn=lambda: 10.0,
    )
    assert out.verified is True
    assert out.phase == "queued"
    assert out.terminal is False


def test_b1_poll_task_isolated_accepts_terminal_attempt_shared_settlement() -> None:
    port = _fake_port(
        {
            "task_phase": "running",
            "shared_settled": "true",
            "shared_proof_kind": "terminal_attempt",
            "shared_outcome": "succeeded",
        }
    )
    out = _wl._poll_task_isolated(
        _TID_A,
        pinned_attempt_id=None,
        port=port,
        binding_key=_BK,
        canonical_shared_root="/tmp/shared",
        registry_revision=_REV,
        binding_enabled=True,
        deadline_mono=100.0,
        monotonic_fn=lambda: 10.0,
    )
    assert out.verified is True
    assert out.terminal is True
    assert out.phase == "succeeded"


def test_b1_poll_task_isolated_missing_verdict_does_not_trigger_shared_terminal_proof() -> None:
    port = _fake_port(
        {
            "task_phase": "running",
            "shared_settled": "true",
            "shared_proof_kind": "terminal_attempt",
            "shared_outcome": "succeeded",
        },
        verdict=None,
    )
    out = _wl._poll_task_isolated(
        _TID_A,
        pinned_attempt_id=None,
        port=port,
        binding_key=_BK,
        canonical_shared_root="/tmp/shared",
        registry_revision=_REV,
        binding_enabled=True,
        deadline_mono=100.0,
        monotonic_fn=lambda: 10.0,
    )
    assert out.verified is True
    assert out.terminal is False
    assert out.phase == "running"


# ---------------------------------------------------------------------------
# B-9: show & untimed wait must not attribute earlier failed attempt to cancelled queued retry
# ---------------------------------------------------------------------------


def test_b9_inspect_current_task_skips_mismatched_prior_archive_for_cancelled_retry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    task = SimpleNamespace(
        task_id=_TID_A,
        name="retry-task",
        phase="cancelled",
        phase_changed_at="2026-01-01T00:10:00Z",
        created_at="2026-01-01T00:00:00Z",
        phase_reason=None,
        current_attempt=None,
        active_claim=None,
        group_name=None,
        spec_ref=SimpleNamespace(
            lane=SimpleNamespace(value="gpu"),
            requested_gpus=1,
            requested_cpus=1,
            blob_ref=None,
            inline_spec=None,
        ),
        scheduling=SimpleNamespace(paused=False, queue_rank=0, expedited=False),
        placement=SimpleNamespace(mode=SimpleNamespace(value="any"), machines=()),
        control=SimpleNamespace(cleanup_pending=False),
        rev=kernel.Revision(4),
        cell_incarnation=None,
        fencing_epoch=1,
        next_attempt_number=2,
        tx_decisions=SimpleNamespace(hot={}),
        last_archive_ref=None,
    )
    prior_archive = {
        "task_id": _TID_A.value,
        "attempt_id": _AID_1.value,
        "phase": "failed",
        "archived_at": "2026-01-01T00:05:00Z",
    }
    prior_summary = SimpleNamespace(
        attempt_id=_AID_1.value,
        attempt_number=1,
        phase="failed",
        exit_code=1,
    )
    attempts = {_AID_1.value: (prior_archive, None, prior_summary, True, False)}

    reader = SimpleNamespace(read_blob=lambda *_a, **_kw: None)
    facade = SimpleNamespace(
        run_read_only=lambda fn: fn(),
        project_layout=lambda _root: SimpleNamespace(shared_root=tmp_path),
        project_reader=lambda _root: reader,
        verified_coverage=lambda: _verified_cov(),
        incomplete_coverage=lambda r: CoverageEnvelope(
            state=CoverageState.INCOMPLETE, verdict=kernel.ProofVerdict.INCOMPLETE, reason=r
        ),
        unverified_coverage=lambda r, **_kw: CoverageEnvelope(
            state=CoverageState.UNVERIFIED, verdict=kernel.ProofVerdict.UNVERIFIED, reason=r
        ),
    )

    monkeypatch.setattr(_tasks, "schema_lock_cov", lambda *_a, **_kw: None)
    monkeypatch.setattr(_tasks, "read_task_safe", lambda *_a, **_kw: (task, None))
    monkeypatch.setattr(_tasks, "observe_live_progress", lambda *_a, **_kw: None)
    monkeypatch.setattr(_tasks, "collect_attempts", lambda *_a, **_kw: (attempts, []))
    monkeypatch.setattr(_tasks, "read_deps", lambda *_a, **_kw: ((), (), []))
    monkeypatch.setattr(_tasks, "coverage_from_warnings", lambda *_a, **_kw: _verified_cov())
    monkeypatch.setattr(_tasks, "safe_meta", lambda *_a, **_kw: ObservationMeta(coverage=_verified_cov()))
    monkeypatch.setattr(
        _tasks,
        "attempt_detail",
        lambda *_a, **_kw: pytest.fail("attempt_detail must not be called for mismatched prior archive"),
    )

    view = _tasks.inspect_current_task(facade, _TID_A, shared_root=tmp_path, enable_pull=False)
    assert view.phase == "cancelled"
    assert view.current_attempt is None
    assert view.attempt_count == 1


def test_b9_reconcile_attempt_pin_does_not_pin_stale_prior_attempt() -> None:
    pinned_attempts: dict[str, str | None] = {}
    pinned_next: dict[str, int | None] = {_TID_A.value: 2}
    decision = _wl._reconcile_attempt_pin(
        _TID_A,
        eff_phase="cancelled",
        observed_attempt_id=_AID_1.value,
        observed_attempt_number=1,
        observed_next_attempt_number=2,
        pinned_attempts=pinned_attempts,
        pinned_next_attempts=pinned_next,
    )
    assert decision.superseded is False
    assert decision.stale_attempt is True
    assert decision.pinned_attempt_id is None
    assert _TID_A.value not in pinned_attempts


def test_b9_poll_one_untimed_does_not_attach_stale_attempt_exit_code(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    stale_view = SimpleNamespace(
        phase="cancelled",
        coverage=_verified_cov(),
        current_attempt=SimpleNamespace(attempt_id=_AID_1.value, attempt_number=1, exit_code=137),
    )
    monkeypatch.setattr(_wl, "inspect_task", lambda *_a, **_kw: stale_view)

    res, timed_out = _wl._poll_one(
        _TID_A,
        WaitResult(_TID_A.value, False, "queued", 0.0),
        qf=SimpleNamespace(),
        root_path=tmp_path,
        port=None,
        binding_key=_BK,
        canonical=str(tmp_path),
        rev=_REV,
        enabled=True,
        started=0.0,
        deadline=None,
        pinned_attempts={_TID_A.value: None},
        pinned_next_attempts={_TID_A.value: 2},
        monotonic_fn=lambda: 1.0,
    )
    assert timed_out is False
    assert res.terminal is True
    assert res.phase == "cancelled"
    assert res.attempt_id is None
    assert res.exit_code is None


# ---------------------------------------------------------------------------
# B-14: reject non-finite durations (inf, nan, 1e309)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_raw", ["1e309", "inf", "-inf", "nan", float("inf"), float("-inf"), float("nan")])
def test_b14_parse_float_duration_rejects_non_finite(bad_raw: object) -> None:
    with pytest.raises(UsageError) as exc_info:
        _h._parse_float_duration(bad_raw, name="timeout")
    assert exc_info.value.code == "invalid_duration"


@pytest.mark.parametrize("bad_timeout", [float("inf"), float("-inf"), float("nan")])
def test_b14_wait_for_tasks_and_task_reject_non_finite_timeout(tmp_path: Path, bad_timeout: float) -> None:
    with pytest.raises(UsageError) as exc_info:
        _wl.wait_for_tasks((_TID_A,), shared_root=tmp_path, runtime_root=tmp_path, timeout_seconds=bad_timeout)
    assert exc_info.value.code == "invalid_timeout"

    with pytest.raises(UsageError) as exc_info2:
        _wl.wait_for_task(_TID_A, shared_root=tmp_path, runtime_root=tmp_path, timeout_seconds=bad_timeout)
    assert exc_info2.value.code == "invalid_timeout"


@pytest.mark.parametrize("bad_interval", [float("inf"), float("-inf"), float("nan"), -0.1])
def test_b14_wait_for_tasks_rejects_non_finite_interval(tmp_path: Path, bad_interval: float) -> None:
    with pytest.raises(UsageError) as exc_info:
        _wl.wait_for_tasks((_TID_A,), shared_root=tmp_path, runtime_root=tmp_path, poll_interval_seconds=bad_interval)
    assert exc_info.value.code == "invalid_interval"


# ---------------------------------------------------------------------------
# B-2 light: timed wait skips _resolve_read_target for exact TaskId
# ---------------------------------------------------------------------------


def test_b2_porcelain_wait_timed_exact_task_id_skips_resolve_read_target(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ctx = _make_ctx(tmp_path)
    proj = _make_proj(tmp_path)
    monkeypatch.setattr(
        _h, "resolve_project_ctx", lambda _ctx: pytest.fail("timed wait must not resolve project in-process")
    )
    monkeypatch.setattr(_h, "resolve_runtime_root", lambda _ctx: tmp_path / "rt")
    monkeypatch.setattr(_h, "make_query_facade", lambda *_a, **_kw: SimpleNamespace())

    setup_calls: list[tuple[tuple[str, ...], float]] = []

    def _fake_setup(**kw: Any) -> _wl.TimedWaitSetupResult:
        setup_calls.append((tuple(kw["targets"]), float(kw["deadline_mono"])))
        return _wl.TimedWaitSetupResult(status="ok", project=proj, targets=(_TID_A.value,), pinned_attempts=None)

    called_wait: list[tuple[str, float | None, float | None]] = []

    def _fake_wait_for_task(tid: str, **kw: Any) -> WaitResult:
        called_wait.append((tid, kw.get("timeout_seconds"), kw.get("deadline_mono")))
        return WaitResult(tid, True, "succeeded", 0.01, False, None, 0, _verified_cov(), "done")

    monkeypatch.setattr(_h, "run_timed_wait_setup_isolated", _fake_setup)
    monkeypatch.setattr(
        _h, "_resolve_read_target", lambda *_a, **_kw: pytest.fail("must not call _resolve_read_target")
    )
    monkeypatch.setattr(_h, "wait_for_task", _fake_wait_for_task)

    args = argparse.Namespace(targets=[_TID_A.value], group=None, timeout="10s", interval="0.5s", mode="all")
    out = _h._porcelain_wait(args, ctx)
    assert out.exit_code == 0
    assert len(setup_calls) == 1
    assert setup_calls[0][0] == (_TID_A.value,)
    assert len(called_wait) == 1
    assert called_wait[0][0] == _TID_A.value
    assert called_wait[0][1] is None
    assert called_wait[0][2] == setup_calls[0][1]


def test_b2_porcelain_wait_untimed_still_calls_resolve_read_target(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ctx = _make_ctx(tmp_path)
    proj = _make_proj(tmp_path)
    monkeypatch.setattr(_h, "resolve_project_ctx", lambda _ctx: proj)
    monkeypatch.setattr(_h, "resolve_runtime_root", lambda _ctx: tmp_path / "rt")
    monkeypatch.setattr(_h, "make_query_facade", lambda *_a, **_kw: SimpleNamespace())

    resolve_calls: list[str] = []

    def _fake_resolve(raw: str, **_kw: Any) -> str:
        resolve_calls.append(raw)
        return _TID_A.value

    monkeypatch.setattr(_h, "_resolve_read_target", _fake_resolve)
    monkeypatch.setattr(
        _h,
        "wait_for_task",
        lambda tid, **_kw: WaitResult(tid, True, "succeeded", 0.01, False, None, 0, _verified_cov(), "done"),
    )

    args = argparse.Namespace(targets=[_TID_A.value], group=None, timeout=None, interval="0.5s", mode="all")
    out = _h._porcelain_wait(args, ctx)
    assert out.exit_code == 0
    assert resolve_calls == [_TID_A.value]


def test_b2_porcelain_wait_timed_prefix_resolves_and_missing_exact_id_exits_1(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ctx = _make_ctx(tmp_path)
    proj = _make_proj(tmp_path)
    monkeypatch.setattr(
        _h, "resolve_project_ctx", lambda _ctx: pytest.fail("timed wait must not resolve project in-process")
    )
    monkeypatch.setattr(_h, "resolve_runtime_root", lambda _ctx: tmp_path / "rt")
    monkeypatch.setattr(_h, "make_query_facade", lambda *_a, **_kw: SimpleNamespace())

    setup_targets: list[tuple[str, ...]] = []

    def _fake_setup(**kw: Any) -> _wl.TimedWaitSetupResult:
        setup_targets.append(tuple(kw["targets"]))
        return _wl.TimedWaitSetupResult(status="ok", project=proj, targets=(_TID_A.value,), pinned_attempts=None)

    monkeypatch.setattr(_h, "run_timed_wait_setup_isolated", _fake_setup)
    monkeypatch.setattr(
        _h, "_resolve_read_target", lambda *_a, **_kw: pytest.fail("must not call _resolve_read_target in-process")
    )
    monkeypatch.setattr(
        _h,
        "wait_for_task",
        lambda tid, **_kw: WaitResult(tid, True, "missing", 0.01, False, None, None, _verified_cov(), "missing"),
    )

    out_prefix = _h._porcelain_wait(
        argparse.Namespace(targets=["nt6pr"], group=None, timeout="10s", interval="0.5s", mode="all"), ctx
    )
    assert setup_targets == [("nt6pr",)]
    assert out_prefix.exit_code == 1

    setup_targets.clear()
    out_exact = _h._porcelain_wait(
        argparse.Namespace(targets=[_TID_A.value], group=None, timeout="10s", interval="0.5s", mode="all"), ctx
    )
    assert setup_targets == [(_TID_A.value,)]
    assert out_exact.exit_code == 1


# ---------------------------------------------------------------------------
# B-11: reject stale running Push v3 progress when machine registration superseded
# ---------------------------------------------------------------------------


def test_b11_observe_live_progress_rejects_superseded_registration_generation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from qqtools.plugins.qexp.app.progress import reader as _reader

    gen1 = kernel.Incarnation("gen-1")
    gen2 = kernel.Incarnation("gen-2")
    task = SimpleNamespace(
        task_id=_TID_A,
        phase="running",
        active_claim=SimpleNamespace(
            fencing_token=kernel.FencingToken(1),
            registration_generation=gen1,
            machine_name=kernel.MachineName("node-a"),
        ),
        current_attempt=SimpleNamespace(attempt_id=_AID_1, phase="running"),
        control=SimpleNamespace(cleanup_pending=False),
    )
    facade = SimpleNamespace(store=SimpleNamespace())
    layout = _task_io.project.ProjectLayout(tmp_path)

    class _FakeReader:
        def __init__(self, _layout: Any, storage: Any = None) -> None:
            pass

        def read_machine_registration(self, _machine: Any, *, ensure_durable: bool = False) -> Any:
            return SimpleNamespace(status="eligible", registration_generation=gen2)

    monkeypatch.setattr(_task_io.project, "ProjectTruthReader", _FakeReader)
    monkeypatch.setattr(
        _reader,
        "read_push_v3_snapshot",
        lambda *_a, **_kw: pytest.fail("must not read stale Push snapshot after generation supersession"),
    )

    pv_no_pull = _task_io.observe_live_progress(facade, layout, task, False, None, 1024, 0.1)
    assert pv_no_pull is not None
    assert pv_no_pull.status == "unavailable"
    assert pv_no_pull.reason is not None
    assert pv_no_pull.reason.code == "registration_superseded"

    pv_pull = _task_io.observe_live_progress(
        facade,
        layout,
        task,
        True,
        lambda: {
            "status": "available",
            "source": "pull",
            "protocol_version": 3,
            "task_id": _TID_A.value,
            "attempt_id": _AID_1.value,
        },
        1024,
        0.1,
    )
    assert pv_pull is not None
    assert pv_pull.status == "available"
    assert pv_pull.source == "pull"


def test_b11_observe_live_progress_allows_matching_eligible_registration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    gen1 = kernel.Incarnation("gen-1")
    task = SimpleNamespace(
        task_id=_TID_A,
        phase="running",
        active_claim=SimpleNamespace(
            fencing_token=kernel.FencingToken(1),
            registration_generation=gen1,
            machine_name=kernel.MachineName("node-a"),
        ),
        current_attempt=SimpleNamespace(attempt_id=_AID_1, phase="running"),
        control=SimpleNamespace(cleanup_pending=False),
    )
    facade = SimpleNamespace(store=SimpleNamespace())
    layout = _task_io.project.ProjectLayout(tmp_path)

    class _FakeReader:
        def __init__(self, _layout: Any, storage: Any = None) -> None:
            pass

        def read_machine_registration(self, _machine: Any, *, ensure_durable: bool = False) -> Any:
            return SimpleNamespace(status="eligible", registration_generation=gen1)

    from qqtools.plugins.qexp.app.progress import reader as _reader

    monkeypatch.setattr(_task_io.project, "ProjectTruthReader", _FakeReader)
    monkeypatch.setattr(
        _reader,
        "read_push_v3_snapshot",
        lambda *_a, **_kw: {"status": "available", "source": "push", "protocol_version": 3},
    )

    pv = _task_io.observe_live_progress(facade, layout, task, False, None, 1024, 0.1)
    assert pv is not None
    assert pv.status == "available"


def test_b11_observe_live_progress_terminal_task_skips_registration_check(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    task = SimpleNamespace(
        task_id=_TID_A,
        phase="succeeded",
        active_claim=None,
        current_attempt=None,
        control=SimpleNamespace(cleanup_pending=False),
    )
    facade = SimpleNamespace(store=SimpleNamespace())
    layout = _task_io.project.ProjectLayout(tmp_path)

    class _FailReader:
        def __init__(self, _layout: Any, storage: Any = None) -> None:
            pytest.fail("terminal progress must not check machine registration")

    monkeypatch.setattr(_task_io.project, "ProjectTruthReader", _FailReader)
    monkeypatch.setattr(
        _task_io,
        "observe_archived_progress",
        lambda *_a, **_kw: {"status": "available", "source": "push", "protocol_version": 3},
    )

    pv = _task_io.observe_live_progress(facade, layout, task, False, None, 1024, 0.1)
    assert pv is not None
    assert pv.status == "available"
