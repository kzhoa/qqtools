"""Regression tests for Round-2 CLI/control-plane audit findings (#2, #8, #11, #12, #22-#24, #38, #40, #41)."""

from __future__ import annotations

import io
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel
from qqtools.plugins.qexp.app.cli import dispatch as _dispatch  # noqa: F401
from qqtools.plugins.qexp.app.cli import handlers_everyday as _h
from qqtools.plugins.qexp.app.cli.dispatch import CliRuntimeContext
from qqtools.plugins.qexp.app.cli.watch import WatchFrame, WatchLoop
from qqtools.plugins.qexp.app.commands import wait_logs as _wl
from qqtools.plugins.qexp.app.commands.models import OperationalError, ProjectResolution, UsageError
from qqtools.plugins.qexp.app.commands.task_ops import ALLOWED_PHASE_HANDLES_BY_COMMAND
from qqtools.plugins.qexp.app.queries import agent_health as _ah
from qqtools.plugins.qexp.projections.coverage.vector import CoverageEnvelope, CoverageState

_TID_A = kernel.TaskId("nt6prjsa14j5")
_TID_B = kernel.TaskId("nt6prjsa14j6")
_AID_1 = kernel.AttemptId(task_id=_TID_A, attempt_number=1).value
_AID_2 = kernel.AttemptId(task_id=_TID_A, attempt_number=2).value
_AID_3 = kernel.AttemptId(task_id=_TID_A, attempt_number=3).value
_AID_B1 = kernel.AttemptId(task_id=_TID_B, attempt_number=1).value
_AID_B2 = kernel.AttemptId(task_id=_TID_B, attempt_number=2).value
_DIGEST = kernel.Digest("0" * 64)


def _verified_cov() -> CoverageEnvelope:
    return CoverageEnvelope(state=CoverageState.VERIFIED, verdict=kernel.ProofVerdict.VERIFIED)


def _make_ctx(tmp_path: Path, *, project_arg: str | None = None) -> tuple[CliRuntimeContext, io.StringIO, io.StringIO]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    ctx = CliRuntimeContext(
        cwd=tmp_path,
        env={},
        stdin=io.StringIO(),
        stdout=stdout,
        stderr=stderr,
        is_tty=False,
        runtime_root=str(tmp_path / "rt"),
        project_arg=project_arg,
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
    return ctx, stdout, stderr


def _make_proj(tmp_path: Path, *, machine_name: str = "node-a") -> ProjectResolution:
    proj_dir = tmp_path / "proj"
    shared_root = proj_dir / ".qexp"
    return ProjectResolution(
        shared_root=shared_root,
        project_root=proj_dir,
        project_id=kernel.ProjectId("proj-001"),
        source="cli",
        machine_name=kernel.MachineName(machine_name),
    )


def _stub_facade() -> Any:
    return SimpleNamespace(
        run_read_only=lambda fn: fn(),
        project_reader=lambda _root: SimpleNamespace(read_task=lambda *_a, **_kw: None),
        observation_query_store=lambda _root: SimpleNamespace(),
        store=SimpleNamespace(),
    )


# ---------------------------------------------------------------------------
# CLI #11: untimed wait attempt pinning & detached supersession
# ---------------------------------------------------------------------------


def test_wait_queued_retry_pins_next_attempt_and_detects_detached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Authoritative next_attempt_number=2 beats undercounted attempt_count=0 on incomplete archive.
    facade_next2 = SimpleNamespace(
        run_read_only=lambda fn: fn(),
        project_reader=lambda _root: SimpleNamespace(
            read_task=lambda *_a, **_kw: SimpleNamespace(next_attempt_number=2)
        ),
        observation_query_store=lambda _root: SimpleNamespace(),
        store=SimpleNamespace(),
    )
    views_skip = iter(
        [
            SimpleNamespace(phase="queued", current_attempt=None, attempt_count=0, coverage=_verified_cov()),
            SimpleNamespace(
                phase="running",
                current_attempt=SimpleNamespace(attempt_id=_AID_3, attempt_number=3, exit_code=None),
                attempt_count=1,
                coverage=_verified_cov(),
            ),
        ]
    )
    monkeypatch.setattr(_wl, "resolve_target", lambda *_a, **_kw: SimpleNamespace(task_ids=(_TID_A,)))
    monkeypatch.setattr(_wl, "inspect_task", lambda *_a, **_kw: next(views_skip))
    skip_res = _wl.wait_for_task(
        _TID_A,
        shared_root=tmp_path / ".qexp",
        facade=facade_next2,
        poll_interval_seconds=0.0,
        sleep_fn=lambda _s: None,
    )
    assert skip_res.terminal is True
    assert skip_res.phase == "superseded"
    # Reports RESERVED attempt #2 ID, not successor #3 ID.
    assert skip_res.attempt_id == _AID_2
    assert _h._wait_item_exit_code(skip_res) == 5

    # Timed isolated wait also reserves next_attempt_number=2 and reports reserved #2 when #3 appears.
    iso_replies = iter(
        [
            {"task_phase": "queued", "next_attempt_number": "2"},
            {"task_phase": "running", "attempt_id": _AID_3},
        ]
    )

    class _IsoSkipPort:
        def execute(self, _req: Any, *, timeout_seconds: float) -> Any:
            _ = timeout_seconds
            return SimpleNamespace(
                authority_status=kernel.AuthorityStatus.CURRENT,
                reason=None,
                payload=SimpleNamespace(verdict=kernel.ProofVerdict.VERIFIED, summary_entries=next(iso_replies)),
            )

    now_vals = iter([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    timed_skip = _wl.wait_for_task(
        _TID_A,
        shared_root=tmp_path / ".qexp",
        runtime_root=tmp_path / "rt",
        timeout_seconds=10.0,
        poll_interval_seconds=0.0,
        isolated_port=_IsoSkipPort(),
        facade=_stub_facade(),
        monotonic_fn=lambda: next(now_vals, 0.6),
        sleep_fn=lambda _s: None,
    )
    assert timed_skip.terminal is True
    assert timed_skip.phase == "superseded"
    assert timed_skip.attempt_id == _AID_2

    # Real detached detection via list_task_attempts (aggregate phase stays "queued"/"running").
    det_views = iter(
        [
            SimpleNamespace(
                phase="running",
                current_attempt=SimpleNamespace(attempt_id=_AID_1, attempt_number=1, exit_code=None),
                attempt_count=1,
                coverage=_verified_cov(),
            ),
            SimpleNamespace(
                phase="queued",
                current_attempt=None,
                attempt_count=1,
                coverage=_verified_cov(),
            ),
        ]
    )
    monkeypatch.setattr(_wl, "inspect_task", lambda *_a, **_kw: next(det_views))
    monkeypatch.setattr(
        _wl,
        "list_task_attempts",
        lambda *_a, **_kw: SimpleNamespace(
            attempts=(SimpleNamespace(attempt_id=_AID_1, attempt_number=1, phase="detached", exit_code=None),)
        ),
    )
    det_res = _wl.wait_for_task(
        _TID_A,
        shared_root=tmp_path / ".qexp",
        facade=_stub_facade(),
        poll_interval_seconds=0.0,
        sleep_fn=lambda _s: None,
    )
    assert det_res.terminal is True
    assert det_res.phase == "superseded"
    assert det_res.attempt_id == _AID_1
    assert _h._wait_item_exit_code(det_res) == 5


# ---------------------------------------------------------------------------
# CLI #12: timed group wait preserves observed terminal failure
# ---------------------------------------------------------------------------


def test_timed_group_wait_preserves_observed_failure() -> None:
    from qqtools.plugins.qexp.isolation import ObservedTaskState

    sweeps = iter(
        [
            (
                ObservedTaskState(task_id=_TID_A, phase="failed"),
                ObservedTaskState(task_id=_TID_B, phase="running"),
            ),
            (
                ObservedTaskState(task_id=_TID_A, phase="succeeded"),
                ObservedTaskState(task_id=_TID_B, phase="succeeded"),
            ),
        ]
    )
    point_b = iter(
        [
            {"task_phase": "running", "attempt_id": _AID_B1},
            {"task_phase": "succeeded", "attempt_id": _AID_B1},
        ]
    )

    class _FakePort:
        def execute(self, req: Any, *, timeout_seconds: float) -> Any:
            _ = timeout_seconds
            if req.payload.task_id is not None:
                payload = SimpleNamespace(
                    verdict=kernel.ProofVerdict.VERIFIED,
                    summary_entries=next(point_b),
                )
            else:
                states = next(sweeps)
                payload = SimpleNamespace(
                    verdict=kernel.ProofVerdict.VERIFIED,
                    summary_entries={"coverage_state": "verified"},
                    scope_vector_digest=_DIGEST,
                    task_states=states,
                    more=False,
                    continuation_cursor=None,
                )
            return SimpleNamespace(
                authority_status=kernel.AuthorityStatus.CURRENT,
                reason=None,
                payload=payload,
            )

    now_vals = iter([0.0 + i * 0.1 for i in range(20)])
    res = _wl.wait_for_tasks(
        (),
        shared_root=Path("/tmp/fake/.qexp"),
        runtime_root=Path("/tmp/rt"),
        group="g1",
        timeout_seconds=10.0,
        poll_interval_seconds=0.0,
        isolated_port=_FakePort(),
        facade=_stub_facade(),
        monotonic_fn=lambda: next(now_vals, 5.0),
        sleep_fn=lambda _s: None,
    )
    by_id = {item.task_id: item for item in res.results}
    assert by_id[_TID_A.value].phase == "failed"
    assert by_id[_TID_B.value].phase == "succeeded"
    assert by_id[_TID_B.value].attempt_id == _AID_B1
    assert res.failed_count == 1
    assert res.succeeded_count == 1


def test_timed_group_wait_detects_retry_between_sweeps() -> None:
    from qqtools.plugins.qexp.isolation import ObservedTaskState

    sweeps = iter(
        [
            (ObservedTaskState(task_id=_TID_B, phase="running"),),
            # Between sweeps, attempt #1 failed, retried, and attempt #2 succeeded.
            (ObservedTaskState(task_id=_TID_B, phase="succeeded"),),
        ]
    )
    points = iter(
        [
            {"task_phase": "running", "attempt_id": _AID_B1, "next_attempt_number": "2"},
            # Real production worker protocol (entry/worker.py:829): pinned observation
            # returns the requested attempt_id with superseded/shared_settled entries.
            {
                "task_phase": "succeeded",
                "attempt_id": _AID_B1,
                "superseded": "true",
                "shared_settled": "false",
                "next_attempt_number": "3",
            },
        ]
    )

    class _FakePort:
        def execute(self, req: Any, *, timeout_seconds: float) -> Any:
            _ = timeout_seconds
            if req.payload.task_id is not None:
                payload = SimpleNamespace(
                    verdict=kernel.ProofVerdict.VERIFIED,
                    summary_entries=next(points),
                )
            else:
                payload = SimpleNamespace(
                    verdict=kernel.ProofVerdict.VERIFIED,
                    summary_entries={"coverage_state": "verified"},
                    scope_vector_digest=_DIGEST,
                    task_states=next(sweeps),
                    more=False,
                    continuation_cursor=None,
                )
            return SimpleNamespace(
                authority_status=kernel.AuthorityStatus.CURRENT,
                reason=None,
                payload=payload,
            )

    now_vals = iter([0.0 + i * 0.1 for i in range(20)])
    res = _wl.wait_for_tasks(
        (),
        shared_root=Path("/tmp/fake/.qexp"),
        runtime_root=Path("/tmp/rt"),
        group="g1",
        timeout_seconds=10.0,
        poll_interval_seconds=0.0,
        isolated_port=_FakePort(),
        facade=_stub_facade(),
        monotonic_fn=lambda: next(now_vals, 5.0),
        sleep_fn=lambda _s: None,
    )
    assert res.results[0].terminal is True
    assert res.results[0].phase == "superseded"
    assert res.results[0].attempt_id == _AID_B1


def test_timed_group_wait_pinned_running_successor_detects_supersession() -> None:
    from qqtools.plugins.qexp.isolation import ObservedTaskState

    sweeps = iter(
        [
            # Sweep shows task still "running" because successor attempt #2 is active.
            (ObservedTaskState(task_id=_TID_B, phase="running"),),
        ]
    )
    points = iter(
        [
            {
                "task_phase": "running",
                "attempt_id": _AID_B1,
                "superseded": "true",
                "shared_settled": "false",
                "next_attempt_number": "3",
            },
        ]
    )

    class _FakePort:
        def execute(self, req: Any, *, timeout_seconds: float) -> Any:
            _ = timeout_seconds
            if req.payload.task_id is not None:
                payload = SimpleNamespace(
                    verdict=kernel.ProofVerdict.VERIFIED,
                    summary_entries=next(points),
                )
            else:
                payload = SimpleNamespace(
                    verdict=kernel.ProofVerdict.VERIFIED,
                    summary_entries={"coverage_state": "verified"},
                    scope_vector_digest=_DIGEST,
                    task_states=next(sweeps),
                    more=False,
                    continuation_cursor=None,
                )
            return SimpleNamespace(
                authority_status=kernel.AuthorityStatus.CURRENT,
                reason=None,
                payload=payload,
            )

    now_vals = iter([0.0 + i * 0.1 for i in range(10)])
    res = _wl.wait_for_tasks(
        (),
        shared_root=Path("/tmp/fake/.qexp"),
        runtime_root=Path("/tmp/rt"),
        group="g1",
        timeout_seconds=10.0,
        poll_interval_seconds=0.0,
        isolated_port=_FakePort(),
        facade=_stub_facade(),
        pinned_attempts={_TID_B.value: _AID_B1},
        monotonic_fn=lambda: next(now_vals, 5.0),
        sleep_fn=lambda _s: None,
    )
    assert res.results[0].terminal is True
    assert res.results[0].phase == "superseded"
    assert res.results[0].attempt_id == _AID_B1


def test_wait_queued_to_terminal_retry_supersession_single_and_group(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.isolation import ObservedTaskState

    # Single timed wait: reserved attempt #2 fails AND successor #3 succeeds between polls.
    # Unpinned terminal observation has attempt_id=None and next_attempt_number="4".
    single_replies = iter(
        [
            {"task_phase": "queued", "next_attempt_number": "2"},
            {"task_phase": "succeeded", "next_attempt_number": "4"},
        ]
    )

    class _SinglePort:
        def execute(self, _req: Any, *, timeout_seconds: float) -> Any:
            _ = timeout_seconds
            return SimpleNamespace(
                authority_status=kernel.AuthorityStatus.CURRENT,
                reason=None,
                payload=SimpleNamespace(verdict=kernel.ProofVerdict.VERIFIED, summary_entries=next(single_replies)),
            )

    single_now = iter([0.0 + i * 0.1 for i in range(10)])
    single_res = _wl.wait_for_task(
        _TID_A,
        shared_root=tmp_path / ".qexp",
        runtime_root=tmp_path / "rt",
        timeout_seconds=10.0,
        poll_interval_seconds=0.0,
        isolated_port=_SinglePort(),
        facade=_stub_facade(),
        monotonic_fn=lambda: next(single_now, 5.0),
        sleep_fn=lambda _s: None,
    )
    assert single_res.terminal is True
    assert single_res.phase == "superseded"
    assert single_res.attempt_id == _AID_2

    # Timed group wait: same queued-to-terminal jump where #2 failed and #3 succeeded between sweeps.
    grp_sweeps = iter(
        [
            (ObservedTaskState(task_id=_TID_A, phase="queued"),),
            (ObservedTaskState(task_id=_TID_A, phase="succeeded"),),
        ]
    )
    grp_points = iter(
        [
            {"task_phase": "queued", "next_attempt_number": "2"},
            {"task_phase": "succeeded", "next_attempt_number": "4"},
        ]
    )

    class _GroupPort:
        def execute(self, req: Any, *, timeout_seconds: float) -> Any:
            _ = timeout_seconds
            if req.payload.task_id is not None:
                payload = SimpleNamespace(
                    verdict=kernel.ProofVerdict.VERIFIED,
                    summary_entries=next(grp_points),
                )
            else:
                payload = SimpleNamespace(
                    verdict=kernel.ProofVerdict.VERIFIED,
                    summary_entries={"coverage_state": "verified"},
                    scope_vector_digest=_DIGEST,
                    task_states=next(grp_sweeps),
                    more=False,
                    continuation_cursor=None,
                )
            return SimpleNamespace(
                authority_status=kernel.AuthorityStatus.CURRENT,
                reason=None,
                payload=payload,
            )

    grp_now = iter([0.0 + i * 0.1 for i in range(20)])
    grp_res = _wl.wait_for_tasks(
        (),
        shared_root=tmp_path / ".qexp",
        runtime_root=tmp_path / "rt",
        group="g1",
        timeout_seconds=10.0,
        poll_interval_seconds=0.0,
        isolated_port=_GroupPort(),
        facade=_stub_facade(),
        monotonic_fn=lambda: next(grp_now, 5.0),
        sleep_fn=lambda _s: None,
    )
    assert grp_res.results[0].terminal is True
    assert grp_res.results[0].phase == "superseded"
    assert grp_res.results[0].attempt_id == _AID_2


def test_wait_reservation_rejects_attempt_count_and_handles_claim_race(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # attempt_count alone must never be trusted as reservation evidence.
    assert _wl._parse_next_attempt_number_from_entries({"task_phase": "queued", "attempt_count": "0"}) is None
    assert _wl._parse_next_attempt_number_from_entries({"task_phase": "queued", "next_attempt_number": "2"}) == 2

    # Claim race: view looked queued with no attempt, but read_task sees claimed attempt #1.
    facade_raced = SimpleNamespace(
        run_read_only=lambda fn: fn(),
        project_reader=lambda _root: SimpleNamespace(
            read_task=lambda *_a, **_kw: SimpleNamespace(
                next_attempt_number=2,
                current_attempt=SimpleNamespace(attempt_id=kernel.AttemptId.parse(_AID_1)),
            )
        ),
        observation_query_store=lambda _root: SimpleNamespace(),
        store=SimpleNamespace(),
    )
    views_raced = iter(
        [
            SimpleNamespace(phase="queued", current_attempt=None, attempt_count=0, coverage=_verified_cov()),
            SimpleNamespace(
                phase="succeeded",
                current_attempt=SimpleNamespace(attempt_id=_AID_1, attempt_number=1, exit_code=0),
                attempt_count=1,
                coverage=_verified_cov(),
            ),
        ]
    )
    monkeypatch.setattr(_wl, "resolve_target", lambda *_a, **_kw: SimpleNamespace(task_ids=(_TID_A,)))
    monkeypatch.setattr(_wl, "inspect_task", lambda *_a, **_kw: next(views_raced))
    raced_res = _wl.wait_for_task(
        _TID_A,
        shared_root=tmp_path / ".qexp",
        facade=facade_raced,
        poll_interval_seconds=0.0,
        sleep_fn=lambda _s: None,
    )
    assert raced_res.terminal is True
    assert raced_res.phase == "succeeded"
    assert raced_res.attempt_id == _AID_1


# ---------------------------------------------------------------------------
# CLI #22: logs -f & --follow-retries boundaries
# ---------------------------------------------------------------------------


def test_logs_rejects_attempt_with_follow_retries(tmp_path: Path) -> None:
    ctx, _, _ = _make_ctx(tmp_path)
    args = SimpleNamespace(
        target=_TID_A.value,
        attempt=1,
        follow=False,
        follow_retries=True,
        tail=None,
        interval="0.1",
    )
    with pytest.raises(UsageError) as exc_info:
        _h._porcelain_logs(args, ctx)
    assert exc_info.value.code == "conflicting_flags"


def test_logs_follow_retries_emits_attempt_boundary_marker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx, _stdout, stderr = _make_ctx(tmp_path)
    proj = _make_proj(tmp_path)
    monkeypatch.setattr(_h, "resolve_project_ctx", lambda *_a, **_kw: proj)
    monkeypatch.setattr(_h, "make_query_facade", lambda *_a, **_kw: _stub_facade())
    monkeypatch.setattr(_h, "_resolve_read_target", lambda *_a, **_kw: _TID_A.value)

    att1 = SimpleNamespace(attempt_id=_AID_1, attempt_number=1)
    att2 = SimpleNamespace(attempt_id=_AID_2, attempt_number=2)
    listings = iter(
        [
            SimpleNamespace(attempts=(att1,)),
            SimpleNamespace(attempts=(att1, att2)),
        ]
    )
    views = iter(
        [
            SimpleNamespace(phase="failed", current_attempt=att1),
            SimpleNamespace(phase="failed", current_attempt=att1),
            SimpleNamespace(phase="cleaned", current_attempt=None),
        ]
    )
    streamed: list[str] = []
    monkeypatch.setattr(_h, "list_task_attempts", lambda *_a, **_kw: next(listings))
    monkeypatch.setattr(_h, "inspect_current_task", lambda *_a, **_kw: next(views))
    monkeypatch.setattr(
        _h,
        "stream_task_logs",
        lambda *_a, attempt_id=None, **_kw: streamed.append(str(attempt_id)) or 0,
    )

    args = SimpleNamespace(
        target=_TID_A.value,
        attempt=None,
        follow=True,
        follow_retries=True,
        tail=None,
        interval="0.01",
    )
    rc = _h._porcelain_logs(args, ctx)
    assert rc == 0
    assert streamed == [_AID_1, _AID_2]
    assert f"=== attempt #2 ({_AID_2}) ===" in stderr.getvalue()


def test_logs_default_follow_continues_across_queued_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx, _stdout, stderr = _make_ctx(tmp_path)
    proj = _make_proj(tmp_path)
    monkeypatch.setattr(_h, "resolve_project_ctx", lambda *_a, **_kw: proj)
    monkeypatch.setattr(_h, "make_query_facade", lambda *_a, **_kw: _stub_facade())
    monkeypatch.setattr(_h, "_resolve_read_target", lambda *_a, **_kw: _TID_A.value)

    att1 = SimpleNamespace(attempt_id=_AID_1, attempt_number=1)
    att2 = SimpleNamespace(attempt_id=_AID_2, attempt_number=2)
    listings = iter(
        [
            SimpleNamespace(attempts=(att1,)),
            SimpleNamespace(attempts=(att1, att2)),
            SimpleNamespace(attempts=(att1, att2)),
        ]
    )
    views = iter(
        [
            SimpleNamespace(phase="running", current_attempt=att1),
            # After att1 drains, retry is already queued.
            SimpleNamespace(phase="queued", current_attempt=None),
            SimpleNamespace(phase="succeeded", current_attempt=att2),
        ]
    )
    streamed: list[str] = []
    monkeypatch.setattr(_h, "list_task_attempts", lambda *_a, **_kw: next(listings))
    monkeypatch.setattr(_h, "inspect_current_task", lambda *_a, **_kw: next(views))
    monkeypatch.setattr(
        _h,
        "stream_task_logs",
        lambda *_a, attempt_id=None, **_kw: streamed.append(str(attempt_id)) or 0,
    )

    args = SimpleNamespace(
        target=_TID_A.value,
        attempt=None,
        follow=True,
        follow_retries=False,
        tail=None,
        interval="0.01",
    )
    rc = _h._porcelain_logs(args, ctx)
    assert rc == 0
    assert streamed == [_AID_1, _AID_2]
    assert f"=== attempt #2 ({_AID_2}) ===" in stderr.getvalue()


def test_logs_default_follow_fails_on_unverified_and_waits_on_empty_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx, _stdout, _stderr = _make_ctx(tmp_path)
    proj = _make_proj(tmp_path)
    monkeypatch.setattr(_h, "resolve_project_ctx", lambda *_a, **_kw: proj)
    monkeypatch.setattr(_h, "make_query_facade", lambda *_a, **_kw: _stub_facade())
    monkeypatch.setattr(_h, "_resolve_read_target", lambda *_a, **_kw: _TID_A.value)

    args = SimpleNamespace(
        target=_TID_A.value,
        attempt=None,
        follow=True,
        follow_retries=False,
        tail=None,
        interval="0.01",
    )

    # Unverified listing coverage must fail non-zero instead of returning exit 0.
    unver_cov = CoverageEnvelope(
        state=CoverageState.UNVERIFIED,
        verdict=kernel.ProofVerdict.UNVERIFIED,
        reason=kernel.ReasonRef("task", "read_failed"),
    )
    monkeypatch.setattr(
        _h,
        "list_task_attempts",
        lambda *_a, **_kw: SimpleNamespace(attempts=(), coverage=unver_cov),
    )
    with pytest.raises(OperationalError) as exc_info:
        _h._porcelain_logs(args, ctx)
    assert exc_info.value.code == "coverage_unverified"

    # Empty verified listing while task is still running must keep polling until attempt appears.
    att1 = SimpleNamespace(attempt_id=_AID_1, attempt_number=1)
    listings = iter(
        [
            SimpleNamespace(attempts=(), coverage=_verified_cov()),
            SimpleNamespace(attempts=(), coverage=_verified_cov()),
            SimpleNamespace(attempts=(att1,), coverage=_verified_cov()),
            SimpleNamespace(attempts=(att1,), coverage=_verified_cov()),
        ]
    )
    views = iter(
        [
            SimpleNamespace(phase="running", current_attempt=None),
            SimpleNamespace(phase="running", current_attempt=None),
            SimpleNamespace(phase="succeeded", current_attempt=att1),
        ]
    )
    streamed: list[str] = []
    monkeypatch.setattr(_h, "list_task_attempts", lambda *_a, **_kw: next(listings))
    monkeypatch.setattr(_h, "inspect_current_task", lambda *_a, **_kw: next(views))
    monkeypatch.setattr(
        _h,
        "stream_task_logs",
        lambda *_a, attempt_id=None, **_kw: streamed.append(str(attempt_id)) or 0,
    )
    rc = _h._porcelain_logs(args, ctx)
    assert rc == 0
    assert streamed == [_AID_1]


@pytest.mark.parametrize("gone_phase", ["missing", "cleaned"])
def test_stream_task_logs_stops_on_disappearance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gone_phase: str
) -> None:
    monkeypatch.setattr(
        _wl,
        "read_task_log_range",
        lambda *_a, **_kw: SimpleNamespace(attempt_id=None, reason=kernel.ReasonRef("task", "attempt_not_found")),
    )
    monkeypatch.setattr(
        _wl,
        "inspect_task",
        lambda *_a, **_kw: SimpleNamespace(phase=gone_phase, current_attempt=None),
    )
    monkeypatch.setattr(_wl, "list_task_attempts", lambda *_a, **_kw: SimpleNamespace(attempts=()))

    # Pre-attempt metadata loop must exit immediately instead of polling forever.
    written = _wl.stream_task_logs(
        _TID_A,
        shared_root=tmp_path / ".qexp",
        stdout_stream=io.BytesIO(),
        stderr_stream=io.StringIO(),
        follow=True,
        poll_interval_seconds=0.0,
        facade=_stub_facade(),
        sleep_fn=lambda _s: (_ for _ in ()).throw(AssertionError("should not sleep on disappeared task")),
    )
    assert written == 0

    # _is_attempt_finished must return True for missing/cleaned even when attempt listing is empty.
    assert _wl._is_attempt_finished(_stub_facade(), tmp_path / ".qexp", _TID_A, kernel.AttemptId.parse(_AID_1)) is True


def test_stream_task_logs_waits_for_upcoming_queued_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    logs_dir = tmp_path / ".qexp" / "logs" / _TID_A.value
    logs_dir.mkdir(parents=True)
    (logs_dir / f"{_AID_2}.log").write_bytes(b"attempt2-output\n")

    views = iter(
        [
            SimpleNamespace(phase="queued", current_attempt=None),
            SimpleNamespace(phase="running", current_attempt=SimpleNamespace(attempt_id=_AID_2, attempt_number=2)),
            SimpleNamespace(phase="succeeded", current_attempt=SimpleNamespace(attempt_id=_AID_2, attempt_number=2)),
        ]
    )
    seen_attempt_args: list[str | None] = []

    def _fake_read_range(_qf: Any, _tid: Any, *, attempt_id: Any = None, **_kw: Any) -> Any:
        seen_attempt_args.append(attempt_id)
        return SimpleNamespace(attempt_id=attempt_id or _AID_2, reason=None)

    monkeypatch.setattr(_wl, "resolve_target", lambda *_a, **_kw: SimpleNamespace(task_ids=(_TID_A,)))
    monkeypatch.setattr(_wl, "inspect_task", lambda *_a, **_kw: next(views))
    monkeypatch.setattr(_wl, "read_task_log_range", _fake_read_range)
    monkeypatch.setattr(_wl.project, "validate_safe_attempt_log_path", lambda *_a, **_kw: None)

    out = io.BytesIO()
    err = io.StringIO()
    written = _wl.stream_task_logs(
        _TID_A,
        shared_root=tmp_path / ".qexp",
        stdout_stream=out,
        stderr_stream=err,
        follow=True,
        poll_interval_seconds=0.0,
        facade=_stub_facade(),
        sleep_fn=lambda _s: None,
    )
    assert seen_attempt_args == [_AID_2]
    assert written == len(b"attempt2-output\n")
    assert out.getvalue() == b"attempt2-output\n"


# ---------------------------------------------------------------------------
# CLI #23: unreadable logs raise OperationalError / exit 1 (never poll forever)
# ---------------------------------------------------------------------------


def test_unreadable_logs_raise_operational_error_and_exit_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        _wl,
        "inspect_task",
        lambda *_a, **_kw: SimpleNamespace(phase="running", current_attempt=SimpleNamespace(attempt_id=_AID_1)),
    )
    monkeypatch.setattr(
        _wl,
        "read_task_log_range",
        lambda *_a, **_kw: SimpleNamespace(attempt_id=_AID_1, reason=None),
    )
    monkeypatch.setattr(_wl.project, "validate_safe_attempt_log_path", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        _wl, "_read_raw_log_slice", lambda *_a, **_kw: _wl._LogReadResult(kind="permanent", code="log_unreadable")
    )

    with pytest.raises(OperationalError) as exc_follow:
        _wl.stream_task_logs(
            _TID_A,
            shared_root=tmp_path / ".qexp",
            stdout_stream=io.BytesIO(),
            stderr_stream=io.StringIO(),
            follow=True,
            poll_interval_seconds=0.0,
            facade=_stub_facade(),
        )
    assert exc_follow.value.code == "log_unreadable"

    with pytest.raises(OperationalError) as exc_tail:
        _wl.read_task_log_tail_lines(
            _TID_A,
            5,
            shared_root=tmp_path / ".qexp",
            stderr_stream=io.StringIO(),
            facade=_stub_facade(),
        )
    assert exc_tail.value.code == "log_unreadable"

    # CLI _porcelain_logs returns exit code 1 when probe reports log_unreadable.
    ctx, _, stderr = _make_ctx(tmp_path)
    proj = _make_proj(tmp_path)
    monkeypatch.setattr(_h, "resolve_project_ctx", lambda *_a, **_kw: proj)
    monkeypatch.setattr(_h, "make_query_facade", lambda *_a, **_kw: _stub_facade())
    monkeypatch.setattr(_h, "_resolve_read_target", lambda *_a, **_kw: _TID_A.value)
    monkeypatch.setattr(
        _h,
        "read_task_log_range",
        lambda *_a, **_kw: SimpleNamespace(reason=kernel.ReasonRef("logs", "log_unreadable")),
    )
    args = SimpleNamespace(
        target=_TID_A.value,
        attempt=None,
        follow=False,
        follow_retries=False,
        tail=None,
        interval="0.1",
    )
    assert _h._porcelain_logs(args, ctx) == 1
    assert "log_unreadable" in stderr.getvalue()


# ---------------------------------------------------------------------------
# CLI #24: status --check rejects EXITING and backpressure_active
# ---------------------------------------------------------------------------


def test_status_check_rejects_exiting_and_backpressure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx, _, _ = _make_ctx(tmp_path, project_arg=str(tmp_path / "proj"))
    binding = SimpleNamespace(
        project_id=kernel.ProjectId("proj-001"),
        shared_root=str(tmp_path / "proj" / ".qexp"),
        binding_generation=kernel.Incarnation("0" * 32),
        enabled=True,
    )
    monkeypatch.setattr(_h, "make_query_facade", lambda *_a, **_kw: _stub_facade())
    monkeypatch.setattr(_h, "_resolve_local_status_binding", lambda *_a, **_kw: binding)

    project_item = {
        "project_id": "proj-001",
        "shared_root": str(tmp_path / "proj" / ".qexp"),
        "binding_generation": "0" * 32,
        "enabled": True,
    }
    # EXITING lifecycle must fail readiness with agent_not_active even when healthy=False.
    exiting_view = SimpleNamespace(
        healthy=False,
        agent_running=True,
        lifecycle_state="EXITING",
        intake="blocked",
        recovery={"state": "none", "required": False, "reasons": []},
        requires_action=True,
        roster_known=True,
        projects={"total": 1, "enabled": 1, "disabled": 0, "items": [project_item]},
        issues=[{"code": "agent_not_active", "message": "Agent is exiting."}],
        capabilities={},
        reasons=(kernel.ReasonRef("machine", "agent_not_active"),),
        to_dict=lambda: {"healthy": False, "agent_running": True, "lifecycle_state": "EXITING"},
    )
    ok_res = SimpleNamespace(
        by_project_gpus={}, by_project_cpus={}, capacity_uncertain=False, backpressure_active=False
    )
    monkeypatch.setattr(_h, "inspect_machine_status", lambda *_a, **_kw: exiting_view)
    monkeypatch.setattr(_h, "inspect_reservations", lambda *_a, **_kw: ok_res)
    out_exit = _h._porcelain_status(SimpleNamespace(check=True), ctx)
    assert out_exit.exit_code == 1
    assert out_exit.payload["check"] == {"passed": False, "reason": "agent_not_active", "scope": "project"}

    # Backpressure must report backpressure_active even when healthy=False.
    bp_view = SimpleNamespace(
        healthy=False,
        agent_running=True,
        lifecycle_state="ACTIVE",
        intake="blocked",
        recovery={"state": "required", "required": True, "reasons": ["backpressure_active"]},
        requires_action=True,
        roster_known=True,
        projects={"total": 1, "enabled": 1, "disabled": 0, "items": [project_item]},
        issues=[{"code": "backpressure_active", "message": "Backpressure active."}],
        capabilities={},
        reasons=(kernel.ReasonRef("machine", "backpressure_active"),),
        to_dict=lambda: {"healthy": False, "agent_running": True, "lifecycle_state": "ACTIVE"},
    )
    bp_res = SimpleNamespace(by_project_gpus={}, by_project_cpus={}, capacity_uncertain=False, backpressure_active=True)
    monkeypatch.setattr(_h, "inspect_machine_status", lambda *_a, **_kw: bp_view)
    monkeypatch.setattr(_h, "inspect_reservations", lambda *_a, **_kw: bp_res)
    out_bp = _h._porcelain_status(SimpleNamespace(check=True), ctx)
    assert out_bp.exit_code == 1
    assert out_bp.payload["check"] == {"passed": False, "reason": "backpressure_active", "scope": "project"}


@pytest.mark.parametrize(
    ("lifecycle_state", "backpressure_active", "expected_reason"),
    [
        ("EXITING", False, "agent_not_active"),
        ("ACTIVE", True, "backpressure_active"),
    ],
)
def test_inspect_machine_status_requires_active_and_no_backpressure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    lifecycle_state: str,
    backpressure_active: bool,
    expected_reason: str,
) -> None:
    paths = SimpleNamespace(root=tmp_path / "rt")
    monkeypatch.setattr(
        _ah,
        "_build_local_context",
        lambda *_a, **_kw: (
            paths,
            SimpleNamespace(runtime_id=kernel.RuntimeId("0" * 64)),
            SimpleNamespace(machine_name=kernel.MachineName("node-a"), agent_mode="on_demand"),
            SimpleNamespace(state=lifecycle_state),
            SimpleNamespace(
                telemetry_coverage="complete",
                summary_health_state="healthy",
                progress_evidence_stale=False,
                reasons=(),
                faults={},
            ),
            True,
            None,
            [],
            [],
        ),
    )
    monkeypatch.setattr(
        _ah, "ProjectRegistry", lambda _p: SimpleNamespace(load_uncached=lambda: SimpleNamespace(bindings=()))
    )
    monkeypatch.setattr(
        _ah,
        "_safe_observe_capacity",
        lambda *_a, **_kw: (
            SimpleNamespace(
                capacity_uncertain=False,
                backpressure_active=backpressure_active,
                held_gpu_ids=(),
                held_cpu_slots=0,
            ),
            SimpleNamespace(reason=None),
        ),
    )
    monkeypatch.setattr(
        _ah,
        "_build_idle_summary",
        lambda *_a, **_kw: _ah.QueueIdleSummary(configured_enabled=False, capability_status="disabled"),
    )
    monkeypatch.setattr(_ah, "_read_gpu_policy_summary", lambda *_a, **_kw: {})
    monkeypatch.setattr(_ah, "_read_cpu_policy_summary", lambda *_a, **_kw: {})
    facade = SimpleNamespace(
        run_read_only=lambda fn: fn(),
        verified_coverage=lambda: _verified_cov(),
    )
    view = _ah.inspect_machine_status(facade, runtime_root=tmp_path / "rt")
    assert view.lifecycle_state == lifecycle_state
    assert view.healthy is False
    assert any(r.code == expected_reason for r in view.reasons)


# ---------------------------------------------------------------------------
# CLI #40: append-mode watch emits stale warning & recovery notice
# ---------------------------------------------------------------------------


def test_watch_append_mode_emits_stale_and_recovery_notice() -> None:
    calls = 0

    def _fetch() -> WatchFrame:
        nonlocal calls
        calls += 1
        if calls in {2, 3}:
            raise TimeoutError("nfs stall")
        return WatchFrame(payload={"phase": "running"}, rendered_human="phase: running")

    stdout = io.StringIO()
    loop = WatchLoop(
        _fetch,
        stdout=stdout,
        stderr=io.StringIO(),
        interval_seconds=0.0,
        max_iterations=4,
        use_ansi=False,
        color=False,
        sleep=lambda _s: None,
        now_utc=lambda: datetime(2026, 12, 24, 0, 0, 0, tzinfo=timezone.utc),
    )
    assert loop.run() == 0
    text = stdout.getvalue()
    assert text.count("Stale view: nfs stall") == 1
    assert text.count("Recovered: observation healthy.") == 1
    assert text.count("phase: running") == 3


# ---------------------------------------------------------------------------
# CLI #41: show --watch stops on cleaned/missing even with --follow-retries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gone_phase", ["cleaned", "missing"])
def test_show_watch_stops_on_disappearance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gone_phase: str) -> None:
    ctx, stdout, _ = _make_ctx(tmp_path)
    proj = _make_proj(tmp_path)
    monkeypatch.setattr(_h, "resolve_project_ctx", lambda *_a, **_kw: proj)
    monkeypatch.setattr(_h, "make_query_facade", lambda *_a, **_kw: _stub_facade())
    monkeypatch.setattr(_h, "_resolve_read_target", lambda *_a, **_kw: _TID_A.value)
    monkeypatch.setattr(
        _h,
        "inspect_current_task",
        lambda *_a, **_kw: SimpleNamespace(phase=gone_phase, progress=None, current_attempt=None),
    )
    monkeypatch.setattr(_h, "render", lambda *_a, **_kw: f"Task {_TID_A.value}: {gone_phase}")

    args = SimpleNamespace(
        target=_TID_A.value,
        watch=True,
        interval="0.01",
        follow_retries=True,
    )
    rc = _h._porcelain_show(args, ctx)
    assert rc == 0
    assert f"Task {_TID_A.value} is {gone_phase}; stopping watch." in stdout.getvalue()


# ---------------------------------------------------------------------------
# handlers_everyday.py cross-card wiring (#2, #8, Batch 2 #13, #38)
# ---------------------------------------------------------------------------


def test_up_adopt_existing_requires_explicit_path(tmp_path: Path) -> None:
    ctx, _, _ = _make_ctx(tmp_path)
    args = SimpleNamespace(path=None, init=False, up_machine=None, adopt_existing=True)
    with pytest.raises(UsageError) as exc_info:
        _h._porcelain_up(args, ctx)
    assert exc_info.value.code == "invalid_adopt_scope"


def test_porcelain_clone_forwards_raw_placement_and_uses_proj_machine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx, _, _ = _make_ctx(tmp_path)
    proj = _make_proj(tmp_path, machine_name="host-verified")
    captured: dict[str, Any] = {}

    monkeypatch.setattr(_h, "resolve_project_ctx", lambda *_a, **_kw: proj)
    monkeypatch.setattr(_h, "make_query_facade", lambda *_a, **_kw: _stub_facade())
    monkeypatch.setattr(_h, "_resolve_write_target", lambda *_a, **_kw: _TID_A.value)
    monkeypatch.setattr(_h, "_local_runtime_id", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        _h,
        "local_machine_name",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should use proj.machine_name")),
    )

    def _fake_clone(_src: Any, **kw: Any) -> Any:
        captured.update(kw)
        return SimpleNamespace(outcome="committed", activation=None, warnings=(), task_ids=(_TID_B.value,))

    monkeypatch.setattr(_h, "clone_task", _fake_clone)

    args = SimpleNamespace(
        target=_TID_A.value,
        argv=[],
        no_group=False,
        group=None,
        workers=None,
        env_assignments=None,
        unset_env=None,
        depends_on=None,
        placement_workers=["current"],
        cpu=False,
        gpus=None,
        cpus=None,
        name=None,
        cwd=None,
        inherit_env=None,
        live_progress_override=None,
        front=False,
        idempotency_key="idem-k1",
        dry_run=False,
        no_activate=True,
    )
    out = _h._porcelain_clone(args, ctx)
    assert out.exit_code == 0
    assert captured["placement"] == {"mode": "machines", "machines": ["current"]}
    assert captured["submitting_machine"] == "host-verified"
    assert captured["idempotency_key"] == "idem-k1"


def test_cancel_and_retry_pass_allowed_phase_handles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx, _, _ = _make_ctx(tmp_path)
    proj = _make_proj(tmp_path)
    seen: list[frozenset[str] | None] = []

    monkeypatch.setattr(_h, "resolve_project_ctx", lambda *_a, **_kw: proj)
    monkeypatch.setattr(_h, "make_query_facade", lambda *_a, **_kw: _stub_facade())
    monkeypatch.setattr(
        _h,
        "collect_frozen_targets",
        lambda *_a, allowed_phase_handles=None, **_kw: seen.append(allowed_phase_handles) or (),
    )

    cancel_args = SimpleNamespace(targets=["@active"], all=False, group=None, supersede_attempt=None)
    with pytest.raises(OperationalError, match="No matching tasks"):
        _h._porcelain_cancel(cancel_args, ctx)

    retry_args = SimpleNamespace(targets=["@failed"], group=None, supersede_attempt=None)
    with pytest.raises(OperationalError, match="No matching tasks"):
        _h._porcelain_retry(retry_args, ctx)

    assert seen == [
        ALLOWED_PHASE_HANDLES_BY_COMMAND["cancel"],
        ALLOWED_PHASE_HANDLES_BY_COMMAND["retry"],
    ]
