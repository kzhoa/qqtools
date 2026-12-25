"""Focused regression tests for Round-3 Audit Track R3-C5 (queries, views, hints, progress ETA)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from qqtools.plugins.qexp.app.cli.output import views_queue, views_task
from qqtools.plugins.qexp.app.cli.output.hints import build_next_hints
from qqtools.plugins.qexp.app.cli.output.registry import OutputKind, RenderContext
from qqtools.plugins.qexp.app.progress.format import ProgressEtaTracker
from qqtools.plugins.qexp.app.queries.agent_health import _assess_binding_name_mismatch
from qqtools.plugins.qexp.app.queries.models import AttemptSummaryView
from qqtools.plugins.qexp.app.queries.tasks import build_task_why
from qqtools.plugins.qexp.kernel import ProofVerdict, ReasonRef
from qqtools.plugins.qexp.machine.paths import DEFAULT_MACHINE_RUNTIME_ROOT
from qqtools.plugins.qexp.projections.coverage.vector import CoverageEnvelope, CoverageState

_PLAIN = RenderContext(color=False, unicode=False, terminal_width=100, details=False)
_DETAILS = RenderContext(color=False, unicode=False, terminal_width=100, details=True)
_VERIFIED = CoverageEnvelope(state=CoverageState.VERIFIED, verdict=ProofVerdict.VERIFIED)
_TID = "c5zxbmxv5h0m"
_AID = f"{_TID}-attempt-1"


def _obs(
    current: int,
    total: int,
    reported_at: str,
    *,
    stage: str = "train",
    unit: str = "steps",
    source: str | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "status": "available",
        "reported_at": reported_at,
        "advanced_at": reported_at,
        "progress": {
            "activity": {"stage": stage, "current": current, "total": total, "unit": unit},
        },
    }
    if source is not None:
        payload["source"] = source
    return payload


# ---------------------------------------------------------------------------
# A3-4: Non-default --runtime-root preserved in mismatch & doctor cues
# ---------------------------------------------------------------------------


def test_a3_4_mismatch_repair_commands_include_non_default_runtime_root() -> None:
    binding = SimpleNamespace(
        machine_name=SimpleNamespace(value="old-host"),
        shared_root="/data/my proj",
        project_id=SimpleNamespace(value="proj-1"),
    )
    mismatch = _assess_binding_name_mismatch(binding, "new-host", runtime_root="/alt/rt dir")
    assert mismatch is not None
    opts = mismatch["repair_options"]
    assert opts[0] == "qexp --runtime-root '/alt/rt dir' agent name --set-to old-host"
    assert "qexp --runtime-root '/alt/rt dir' project disable '/data/my proj'" in opts[1]
    assert "qexp --runtime-root '/alt/rt dir' project drain '/data/my proj'" in opts[1]
    assert "qexp --runtime-root '/alt/rt dir' project remove '/data/my proj'" in opts[1]
    assert "qexp --runtime-root '/alt/rt dir' project register '/data/my proj'" in opts[1]

    default_resolved = str(Path(DEFAULT_MACHINE_RUNTIME_ROOT).expanduser().resolve())
    default_mismatch = _assess_binding_name_mismatch(binding, "new-host", runtime_root=default_resolved)
    assert default_mismatch is not None
    assert "--runtime-root" not in default_mismatch["repair_options"][0]

    # When callers omit runtime_root, derive it from binding.runtime_root automatically
    bound_alt = SimpleNamespace(
        machine_name=SimpleNamespace(value="old-host"),
        shared_root="/data/my proj",
        project_id=SimpleNamespace(value="proj-1"),
        runtime_root="/alt/bound",
    )
    derived = _assess_binding_name_mismatch(bound_alt, "new-host")
    assert derived is not None
    assert derived["repair_options"][0] == "qexp --runtime-root /alt/bound agent name --set-to old-host"


# ---------------------------------------------------------------------------
# S3-1: Superseding retry/cancel render explicit duplicate-execution cues
# ---------------------------------------------------------------------------


def test_s3_1_batch_mutation_renders_duplicate_execution_warning() -> None:
    with_warning = {
        "operation": "retry",
        "applied_count": 1,
        "skipped_count": 0,
        "failed_count": 0,
        "conflict_count": 0,
        "warnings": [
            "Superseded attempt may keep running and cause duplicate execution or external output writes.",
        ],
        "items": [{"task_id": _TID, "status": "applied", "message": "retried"}],
        "coverage": _VERIFIED,
    }
    out_w = views_task.render_batch_mutation(with_warning, _PLAIN)
    assert "duplicate execution" in out_w.lower()
    assert "external output writes" in out_w.lower()

    with_flag = {
        "operation": "cancel",
        "applied_count": 1,
        "skipped_count": 0,
        "failed_count": 0,
        "conflict_count": 0,
        "items": [{"task_id": _TID, "status": "applied", "superseded_attempt_id": _AID}],
        "coverage": _VERIFIED,
    }
    out_f = views_task.render_batch_mutation(with_flag, _PLAIN)
    assert "duplicate execution" in out_f.lower()
    assert "external output writes" in out_f.lower()

    with_structured_warning = {
        "operation": "retry",
        "applied_count": 1,
        "skipped_count": 0,
        "failed_count": 0,
        "conflict_count": 0,
        "warnings": [
            {
                "code": "duplicate_execution_warning",
                "message": "Old attempt may still write outputs; duplicate execution possible.",
            },
        ],
        "items": [{"task_id": _TID, "status": "applied", "message": "retried"}],
        "coverage": _VERIFIED,
    }
    out_s = views_task.render_batch_mutation(with_structured_warning, _PLAIN)
    assert "Old attempt may still write outputs; duplicate execution possible." in out_s
    assert "{'code'" not in out_s


# ---------------------------------------------------------------------------
# S3-3: Retry hints distinguish succeeded retries from conflicts
# ---------------------------------------------------------------------------


def test_s3_3_retry_hints_only_follow_logs_on_applied_retry() -> None:
    conflict_hints = [
        h
        for h in build_next_hints(
            OutputKind.BATCH_MUTATION,
            {
                "action": "retry",
                "task_id": _TID,
                "applied_count": 0,
                "conflict_count": 1,
                "skipped_count": 0,
                "failed_count": 0,
            },
        )
    ]
    assert not any("logs" in cmd for cmd in conflict_hints)
    assert any(f"show {_TID}" in cmd for cmd in conflict_hints)
    assert any(f"clone {_TID}" in cmd for cmd in conflict_hints)

    applied_hints = [
        h
        for h in build_next_hints(
            OutputKind.BATCH_MUTATION,
            {
                "action": "retry",
                "task_id": _TID,
                "applied_count": 1,
                "conflict_count": 0,
                "skipped_count": 0,
                "failed_count": 0,
            },
        )
    ]
    assert any(f"logs {_TID} -f" in cmd for cmd in applied_hints)

    conflict_out = views_task.render_batch_mutation(
        {
            "operation": "retry",
            "applied_count": 0,
            "skipped_count": 0,
            "failed_count": 0,
            "conflict_count": 1,
            "items": [{"task_id": _TID, "status": "conflict", "message": "not retryable"}],
            "coverage": _VERIFIED,
        },
        _PLAIN,
    )
    assert "logs " not in conflict_out
    assert f"show {_TID}" in conflict_out
    assert f"clone {_TID}" in conflict_out


# ---------------------------------------------------------------------------
# S3-8: Human progress absence states & Progress status in --details
# ---------------------------------------------------------------------------


def _task_show_payload(
    *,
    phase: str,
    attempt_count: int = 0,
    progress: dict[str, object] | None = None,
    policy_enabled: bool | None = None,
) -> dict[str, object]:
    p: dict[str, object] = {
        "task_id": _TID,
        "phase": phase,
        "attempt_count": attempt_count,
        "coverage": _VERIFIED,
    }
    if progress is not None:
        p["progress"] = progress
    if policy_enabled is not None:
        p["progress_policy_enabled"] = policy_enabled
    return p


def test_s3_8_progress_absence_states_and_details_status_row() -> None:
    queued_out = views_task.render_task_show(
        _task_show_payload(
            phase="queued",
            attempt_count=0,
            progress={"status": "unavailable", "observation_state": "not_started"},
        ),
        _PLAIN,
    )
    assert "Progress: Not started" in queued_out

    running_out = views_task.render_task_show(
        _task_show_payload(
            phase="running",
            attempt_count=1,
            progress={"status": "unavailable", "observation_state": "no_report"},
        ),
        _DETAILS,
    )
    assert "Progress: No report yet" in running_out
    assert "Progress status: no_report" in running_out

    terminal_out = views_task.render_task_show(
        _task_show_payload(phase="succeeded", attempt_count=1, progress=None),
        _PLAIN,
    )
    assert "Progress: No report recorded" in terminal_out

    disabled_out = views_task.render_task_show(
        _task_show_payload(
            phase="running",
            attempt_count=1,
            progress={"status": "unavailable", "observation_state": "no_report"},
            policy_enabled=False,
        ),
        _PLAIN,
    )
    assert "Progress: disabled" in disabled_out

    spec_disabled = views_task.render_task_show(
        {
            **_task_show_payload(
                phase="running",
                attempt_count=1,
                progress={"status": "unavailable", "observation_state": "no_report"},
            ),
            "spec_ref": {"live_progress": False},
        },
        _PLAIN,
    )
    assert "Progress: disabled" in spec_disabled

    invalid_running = views_task.render_task_show(
        _task_show_payload(
            phase="running",
            attempt_count=1,
            progress={"status": "unavailable", "observation_state": "invalid_snapshot"},
        ),
        _DETAILS,
    )
    assert "No report yet" not in invalid_running
    assert "unavailable (invalid_snapshot)" in invalid_running
    assert "Progress status: invalid_snapshot" in invalid_running

    retried_queued = views_task.render_task_show(
        _task_show_payload(
            phase="queued",
            attempt_count=1,
            progress={"status": "unavailable", "observation_state": "pending"},
        ),
        _PLAIN,
    )
    assert "Progress: Not started" in retried_queued
    assert "unavailable (pending)" not in retried_queued

    avail_details = views_task.render_task_show(
        _task_show_payload(
            phase="running",
            attempt_count=1,
            progress={
                "status": "available",
                "observation_state": "available",
                "reported_at": "2026-01-01T00:00:00Z",
                "advanced_at": "2026-01-01T00:00:00Z",
                "activity": {"stage": "train", "current": 5, "total": 10, "unit": "steps"},
            },
        ),
        _DETAILS,
    )
    assert "Progress status: available" in avail_details


# ---------------------------------------------------------------------------
# A3-13: group cancel renders completion_state / obligation_id honestly
# ---------------------------------------------------------------------------


def test_a3_13_group_cancel_incomplete_hides_no_tasks_matched() -> None:
    waiting_payload = {
        "group_name": "train-g",
        "applied_count": 0,
        "skipped_count": 0,
        "failed_count": 0,
        "completion_state": "waiting",
        "obligation_id": "obl-123",
        "items": [],
        "coverage": _VERIFIED,
    }
    out_w = views_queue.render_group_cancel(waiting_payload, _PLAIN)
    assert "No tasks matched." not in out_w
    assert "waiting" in out_w
    assert "obl-123" in out_w

    completed_empty = {
        "group_name": "train-g",
        "applied_count": 0,
        "skipped_count": 0,
        "failed_count": 0,
        "completion_state": "completed",
        "items": [],
        "coverage": _VERIFIED,
    }
    out_c = views_queue.render_group_cancel(completed_empty, _PLAIN)
    assert "No tasks matched." in out_c

    cancel_missing_state = {
        "group_name": "train-g",
        "applied_count": 0,
        "skipped_count": 0,
        "failed_count": 0,
        "items": [],
        "coverage": _VERIFIED,
    }
    assert "No tasks matched." not in views_queue.render_group_cancel(cancel_missing_state, _PLAIN)
    assert "No tasks matched." in views_queue.render_group_retry(cancel_missing_state, _PLAIN)


# ---------------------------------------------------------------------------
# A3-15: why --tail N enforces exact line limit in query & view
# ---------------------------------------------------------------------------


def test_a3_15_build_task_why_applies_exact_tail_line_limit() -> None:
    fake_log = "\n".join(f"line-{i}" for i in range(1, 26))
    fake_exp = SimpleNamespace(
        found=True,
        phase="failed",
        ready=False,
        reasons=("task_failed",),
        blocking_dependencies=(),
        satisfied_dependencies=(),
        group_name=None,
        group_dispatch_state=None,
        coverage=_VERIFIED,
    )
    fake_attempt = AttemptSummaryView(
        attempt_id=_AID,
        task_id=_TID,
        attempt_number=1,
        phase="failed",
        exit_code=1,
        reason=None,
    )
    fake_facade = SimpleNamespace(
        project_layout=lambda _root: SimpleNamespace(logs_dir=Path("/tmp/logs"), shared_root=Path("/tmp/proj")),
        project_reader=lambda _root: object(),
        observation_query_store=lambda _root: SimpleNamespace(explain_task_readiness=lambda _tid: fake_exp),
        run_read_only=lambda fn: fn(),
        unverified_coverage=lambda r: CoverageEnvelope(
            state=CoverageState.UNVERIFIED, verdict=ProofVerdict.UNVERIFIED, reason=r
        ),
    )

    with (
        patch("qqtools.plugins.qexp.app.queries.tasks.schema_lock_cov", return_value=None),
        patch("qqtools.plugins.qexp.app.queries.tasks.read_task_safe", return_value=(None, None)),
        patch(
            "qqtools.plugins.qexp.app.queries.tasks.collect_attempts",
            return_value=({(1, _AID): (None, None, fake_attempt)}, []),
        ),
        patch("qqtools.plugins.qexp.app.queries.tasks.latest_attempt_key", return_value=(1, _AID)),
        patch("qqtools.plugins.qexp.app.queries.tasks.read_confined_log_tail", return_value=(fake_log, 0)),
        patch("qqtools.plugins.qexp.app.queries.tasks.safe_meta", return_value=None),
    ):
        view_1 = build_task_why(fake_facade, _TID, failure_log_tail_lines=1)
        assert view_1.failure_log_tail == "line-25"

        view_default = build_task_why(fake_facade, _TID)
        assert view_default.failure_log_tail is not None
        assert view_default.failure_log_tail.splitlines() == [f"line-{i}" for i in range(16, 26)]

        view_22 = build_task_why(fake_facade, _TID, failure_log_tail_lines=22)
        rendered_22 = views_task.render_task_why(view_22, _PLAIN)
        assert "line-4" in rendered_22
        assert "line-25" in rendered_22


# ---------------------------------------------------------------------------
# A3-16: ProgressEtaTracker resets baseline when source switches Pull <-> Push
# ---------------------------------------------------------------------------


def test_a3_16_progress_eta_tracker_resets_on_source_switch() -> None:
    tracker = ProgressEtaTracker()
    assert tracker.update(_obs(10, 100, "2026-01-01T00:00:00Z", source="pull"), attempt_id=_AID) is None
    # Switching from pull to push with identical attempt/stage/unit/total must reset baseline
    assert tracker.update(_obs(20, 100, "2026-01-01T00:00:10Z", source="push"), attempt_id=_AID) is None
    # Next push sample estimates ETA strictly from push baseline (20 -> 40 in 10s => 60/2 = 30s)
    eta = tracker.update(_obs(40, 100, "2026-01-01T00:00:20Z", source="push"), attempt_id=_AID)
    assert eta == pytest.approx(30.0, rel=1e-6)
    # Switching back to pull via explicit source kwarg also resets
    assert tracker.update(_obs(50, 100, "2026-01-01T00:00:30Z"), attempt_id=_AID, source="pull") is None
