"""End-to-end integration tests for `qexp ps` failed-task recency window and idle hint suppression."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import init_shared_root, observer, submit
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.setup import initialize_machine, register_projects
from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.runtime import tasks as task_runtime
from qqtools.plugins.qexp.runtime.observation.api import ObservationError
from qqtools.plugins.qexp.runtime.records import AttemptRecord
from qqtools.plugins.qexp.runtime.store import atomic_replace
from qqtools.plugins.qexp.runtime.tasks import save_task

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def _utc_stamp(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def _setup_cli_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    rt_root = tmp_path / "runtime"
    monkeypatch.setenv("QEXP_MACHINE_RUNTIME_ROOT", str(rt_root))
    runtime = MachineRuntime(rt_root)
    initialize_machine(runtime, "g1")
    project_root = tmp_path / "proj"
    cfg = init_shared_root(project_root / ".qexp", "g1", runtime_root=rt_root)
    register_projects(runtime, [project_root])
    return {"runtime": runtime, "cfg": cfg, "project_root": project_root}


def _create_task_in_phase(
    cfg: Any,
    monkeypatch: pytest.MonkeyPatch,
    *,
    phase: str,
    phase_changed_at: datetime,
    name: str,
    finished_at: datetime | None = None,
    exit_code: int | None = None,
) -> Any:
    stamp = _utc_stamp(phase_changed_at)
    monkeypatch.setattr(task_runtime, "utc_now", lambda: stamp)
    task = submit(cfg, ["true"], name=name)
    if finished_at is not None or exit_code is not None:
        attempt = AttemptRecord.claimed(
            task,
            cfg.machine_name,
            [0],
            f"res-{task.task_id}-1",
            1,
            authority_mode="bounded_lease",
            clock_evidence={"source": "local", "authority": "local"},
            attempt_id=f"att-{task.task_id}-1",
        )
        attempt.phase = phase if phase in {"succeeded", "failed", "cancelled"} else "failed"
        attempt.timestamps["running_at"] = stamp
        if finished_at is not None:
            attempt.timestamps["finished_at"] = _utc_stamp(finished_at)
        attempt.result["exit_code"] = exit_code if exit_code is not None else 1
        attempt.result["category"] = "completed" if attempt.phase == "succeeded" else "failed"
        att_path = cfg.shared_root / "attempts" / task.task_id / "1.json"
        log = cfg.shared_root / "logs" / task.task_id / f"{attempt.attempt_id}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.touch()
        attempt.process["log_references"] = [str(log)]
        atomic_replace(att_path, attempt.to_dict())
        task.attempt_control["current_attempt_id"] = attempt.attempt_id
        task.attempt_control["current_attempt_number"] = 1
    task.state["projection"] = phase
    save_task(cfg, task)
    return task


def _run_ps(project_root: Path, capsys: pytest.CaptureFixture[str], *extra: str) -> tuple[int, str]:
    code = main(["ps", "-p", str(project_root), *extra])
    captured = capsys.readouterr()
    return code, captured.out


def test_read_dashboard_summary_default_unfiltered_and_opt_in_recency_budget_and_stop_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    now = datetime.now(timezone.utc).replace(microsecond=0)
    stale_time = now - timedelta(days=5)
    recent_time = now - timedelta(hours=2)

    active_ids = [
        _create_task_in_phase(
            cfg, monkeypatch, phase="running", phase_changed_at=now - timedelta(minutes=i), name=f"run-{i}"
        ).task_id
        for i in range(6)
    ]
    stale_failed_ids = [
        _create_task_in_phase(
            cfg, monkeypatch, phase="failed", phase_changed_at=stale_time + timedelta(seconds=i), name=f"old-fail-{i}"
        ).task_id
        for i in range(4)
    ]

    # 1. Default (recent_failed_since=None) stays unfiltered, preserving Group notification behavior.
    unfiltered = observer.read_dashboard_summary(cfg, total_limit=20, active_limit=20, recent_failed_limit=10)
    assert unfiltered["phase_counts"]["failed"] == 4
    assert unfiltered["recent_failed_count"] == 4
    assert {row["task_id"] for row in unfiltered["recent_failed_samples"]} == set(stale_failed_ids)

    # 2. With recent_failed_since set and 0 recent failures, stale failures do NOT steal active read budget.
    cutoff = now - timedelta(hours=24)
    budgeted = observer.read_dashboard_summary(
        cfg,
        total_limit=6,
        active_limit=6,
        recent_failed_limit=5,
        recent_terminal_limit=5,
        recent_failed_since=cutoff,
    )
    assert budgeted["phase_counts"]["failed"] == 4
    assert budgeted["recent_failed_count"] == 0
    assert budgeted["recent_failed_samples"] == []
    assert {row["task_id"] for row in budgeted["active_samples"]} == set(active_ids)

    # 3. With a recent failure added and generous budget, stop_reason is "complete" (never false budget_exhausted).
    recent_failed = _create_task_in_phase(
        cfg, monkeypatch, phase="failed", phase_changed_at=recent_time, name="recent-fail"
    )
    complete = observer.read_dashboard_summary(
        cfg,
        total_limit=20,
        active_limit=20,
        recent_failed_limit=5,
        recent_terminal_limit=10,
        recent_failed_since=_utc_stamp(cutoff),
    )
    assert complete["phase_counts"]["failed"] == 5
    assert complete["recent_failed_count"] == 1
    assert [row["task_id"] for row in complete["recent_failed_samples"]] == [recent_failed.task_id]
    assert complete["completeness"]["recent_failed_truncated"] is False
    assert complete["completeness"]["stop_reason"] == "complete"
    # recent_terminal_samples remains unfiltered by recent_failed_since.
    assert len(complete["recent_terminal_samples"]) == 5

    # 4. Invalid recent_failed_since inputs fail closed with ObservationError("invalid_argument", ...).
    for bad in (datetime(2026, 12, 12, 0, 0, 0), "not-a-timestamp", "2026-12-12T00:00:00", 12345):
        with pytest.raises(ObservationError) as exc_info:
            observer.read_dashboard_summary(cfg, recent_failed_since=bad)  # type: ignore[arg-type]
        assert exc_info.value.code == "invalid_argument"


def test_finished_at_fallback_and_post_hydration_cutoff(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    now = datetime.now(timezone.utc).replace(microsecond=0)
    cutoff = now - timedelta(hours=24)

    # Attemptless recent failure (finished_at=None, recent phase_changed_at) -> included.
    recent_no_attempt = _create_task_in_phase(
        cfg, monkeypatch, phase="failed", phase_changed_at=now - timedelta(hours=1), name="recent-no-att"
    )
    # Attemptless stale failure (finished_at=None, stale phase_changed_at) -> excluded.
    _create_task_in_phase(
        cfg, monkeypatch, phase="failed", phase_changed_at=now - timedelta(days=3), name="stale-no-att"
    )
    # Recent phase_changed_at but stale attempt finished_at -> excluded after hydration.
    _create_task_in_phase(
        cfg,
        monkeypatch,
        phase="failed",
        phase_changed_at=now - timedelta(minutes=30),
        finished_at=now - timedelta(days=2),
        name="stale-finished-at",
    )

    summary = observer.read_dashboard_summary(cfg, recent_failed_since=cutoff)
    assert summary["phase_counts"]["failed"] == 3
    assert [row["task_id"] for row in summary["recent_failed_samples"]] == [recent_no_attempt.task_id]
    assert summary["recent_failed_samples"][0]["finished_at"] is None
    assert summary["recent_failed_count"] == 1
    assert summary["completeness"]["stop_reason"] == "complete"


def test_cli_ps_active_project_omits_stale_failed_section_and_preserves_footer_and_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ws = _setup_cli_workspace(tmp_path, monkeypatch)
    cfg, project_root = ws["cfg"], ws["project_root"]
    now = datetime.now(timezone.utc).replace(microsecond=0)

    _create_task_in_phase(cfg, monkeypatch, phase="running", phase_changed_at=now - timedelta(minutes=5), name="live")
    for i in range(3):
        _create_task_in_phase(
            cfg,
            monkeypatch,
            phase="failed",
            phase_changed_at=now - timedelta(days=3, seconds=i),
            finished_at=now - timedelta(days=3, seconds=i),
            name=f"stale-{i}",
        )

    code, out = _run_ps(project_root, capsys)
    assert code == 0
    assert "Running (1)" in out
    assert "Failed (" not in out
    assert "3 failed" in out
    assert "qexp history" in out

    code_json, raw_json = _run_ps(project_root, capsys, "--json")
    assert code_json == 0
    payload = json.loads(raw_json)
    proj = payload["projects"][0]
    assert proj["counts"]["failed"] == 3
    assert proj["recent_failed_count"] == 0
    assert proj["recent_failed_window_seconds"] == 86400
    assert [row["phase"] for row in proj["tasks"]] == ["running"]
    assert proj["tasks"][0]["phase_changed_at"] is not None


def test_cli_ps_active_project_reconciles_recent_failed_heading_and_footer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ws = _setup_cli_workspace(tmp_path, monkeypatch)
    cfg, project_root = ws["cfg"], ws["project_root"]
    now = datetime.now(timezone.utc).replace(microsecond=0)

    _create_task_in_phase(cfg, monkeypatch, phase="running", phase_changed_at=now - timedelta(minutes=2), name="live")
    recent_fail = _create_task_in_phase(
        cfg,
        monkeypatch,
        phase="failed",
        phase_changed_at=now - timedelta(hours=1),
        finished_at=now - timedelta(hours=1),
        name="recent-fail",
    )
    for i in range(4):
        _create_task_in_phase(
            cfg,
            monkeypatch,
            phase="failed",
            phase_changed_at=now - timedelta(days=4, seconds=i),
            finished_at=now - timedelta(days=4, seconds=i),
            name=f"old-fail-{i}",
        )

    code, out = _run_ps(project_root, capsys)
    assert code == 0
    assert "Running (1)" in out
    assert "Failed (1 recent)" in out
    assert recent_fail.task_id in out
    assert "5 failed" in out
    assert "qexp history" in out

    code_json, raw_json = _run_ps(project_root, capsys, "--json")
    assert code_json == 0
    proj = json.loads(raw_json)["projects"][0]
    assert proj["counts"]["failed"] == 5
    assert proj["recent_failed_count"] == 1
    assert proj["recent_failed_window_seconds"] == 86400
    failed_rows = [row for row in proj["tasks"] if row["phase"] == "failed"]
    assert [row["task_id"] for row in failed_rows] == [recent_fail.task_id]
    assert failed_rows[0]["phase_changed_at"] is not None


def test_cli_ps_idle_project_suppresses_stale_failed_hints_and_keeps_recent_hints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ws = _setup_cli_workspace(tmp_path, monkeypatch)
    cfg, project_root = ws["cfg"], ws["project_root"]
    now = datetime.now(timezone.utc).replace(microsecond=0)

    stale_fail = _create_task_in_phase(
        cfg,
        monkeypatch,
        phase="failed",
        phase_changed_at=now - timedelta(days=5),
        finished_at=now - timedelta(days=5),
        name="ancient-fail",
    )

    code, stale_out = _run_ps(project_root, capsys)
    assert code == 0
    assert "No active tasks. Recent completed (1):" in stale_out
    assert stale_fail.task_id in stale_out
    assert f"qexp why {stale_fail.task_id}" not in stale_out
    assert f"qexp retry {stale_fail.task_id}" not in stale_out
    assert "Next: qexp history" in stale_out

    # Add a recent (<24h) failed task with finished_at=None (falls back to phase_changed_at).
    recent_fail = _create_task_in_phase(
        cfg,
        monkeypatch,
        phase="failed",
        phase_changed_at=now - timedelta(hours=2),
        name="fresh-fail",
    )

    code2, recent_out = _run_ps(project_root, capsys)
    assert code2 == 0
    assert "No active tasks. Recent completed (2):" in recent_out
    assert f"Next: qexp why {recent_fail.task_id}" in recent_out
    assert f"To retry: qexp retry {recent_fail.task_id}" in recent_out

    # Add a newer phase_changed_at row whose actual Attempt finished_at is stale (>24h):
    # recent_terminal_samples orders this row FIRST, so idle hint selection must skip it
    # and still attach hints to the genuinely recent failed task behind it.
    stale_finished_newest_phase = _create_task_in_phase(
        cfg,
        monkeypatch,
        phase="failed",
        phase_changed_at=now - timedelta(minutes=10),
        finished_at=now - timedelta(days=3),
        name="late-phase-old-finish",
    )

    code3, mixed_out = _run_ps(project_root, capsys)
    assert code3 == 0
    assert "No active tasks. Recent completed (3):" in mixed_out
    assert stale_finished_newest_phase.task_id in mixed_out
    assert f"Next: qexp why {stale_finished_newest_phase.task_id}" not in mixed_out
    assert f"Next: qexp why {recent_fail.task_id}" in mixed_out
    assert f"To retry: qexp retry {recent_fail.task_id}" in mixed_out
    assert "Next: qexp history" not in mixed_out
