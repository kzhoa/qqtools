"""Integration tests for `qexp history` newest-first pagination and output."""

from __future__ import annotations

import json
import shlex
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.cli import entrypoint
from qqtools.plugins.qexp.runtime.observation.maintenance import ObservationMaintenance, request_rebuild
from qqtools.plugins.qexp.runtime.observation.projection import read_state
from qqtools.plugins.qexp.runtime.paths import task_path
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def _rebuild_observation(cfg) -> None:
    if read_state(cfg) is not None:
        request_rebuild(cfg)
    worker = ObservationMaintenance(cfg)
    try:
        for _ in range(500):
            worker.advance()
            state = read_state(cfg)
            if state is not None and state.get("state") == "active" and not state.get("dirty"):
                return
        raise AssertionError(f"observation index did not converge: {read_state(cfg)!r}")
    finally:
        worker.close()


def test_history_cross_page_mixed_terminal_monotonic_order(tmp_path: Path, capsys) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "host", runtime_root=tmp_path / "rt")
    specs = [
        ("t1", "succeeded", "2026-12-07T01:00:00Z"),
        ("t2", "failed", "2026-12-07T02:00:00Z"),
        ("t3", "cancelled", "2026-12-07T03:00:00Z"),
        ("t4", "succeeded", "2026-12-07T04:00:00Z"),
        ("t5", "failed", "2026-12-07T05:00:00Z"),
    ]
    created_ids: list[str] = []
    for name, phase, ts in specs:
        rec = submit(cfg, ["true"], name=name)
        created_ids.append(rec.task_id)
        tpath = task_path(cfg.shared_root, rec.task_id)
        doc = read_json(tpath)
        doc["task"]["state"]["projection"] = phase
        doc["task"]["state"]["phase_changed_at"] = ts
        doc["meta"]["updated_at"] = ts
        doc["task"]["state"]["finished_at"] = ts
        atomic_replace(tpath, doc)

    # Rebuild observation index so recency partitions reflect the terminal timestamps.
    _rebuild_observation(cfg)

    seen_ids: list[str] = []
    seen_timestamps: list[str] = []
    cursor: str | None = None
    for _ in range(5):
        argv = ["--project", str(cfg.project_root), "history", "--page-size", "2", "--json"]
        if cursor is not None:
            argv.extend(["--cursor", cursor])
        rc = entrypoint.main(argv)
        assert rc == 0
        page = json.loads(capsys.readouterr().out)
        for item in page["items"]:
            seen_ids.append(item["task_id"])
            seen_timestamps.append(item["phase_changed_at"])
        cursor = page["next_cursor"]
        if cursor is None:
            break

    # Strictly newest-transition-first across all 5 mixed-terminal tasks across pages.
    assert seen_ids == list(reversed(created_ids))
    assert seen_timestamps == sorted(seen_timestamps, reverse=True)

    # The printed Plumbing continuation must preserve the ordering encoded in its cursor.
    assert entrypoint.main(["-p", str(cfg.project_root), "task", "list", "--order", "latest", "--page-size", "2"]) == 0
    first_page = capsys.readouterr().out
    following = next(line.strip() for line in first_page.splitlines() if "--cursor " in line)
    assert entrypoint.main(shlex.split(following)[1:]) == 0
    second_page = capsys.readouterr().out
    assert created_ids[2] in second_page and created_ids[1] in second_page
    assert created_ids[4] not in second_page

    # Single-phase filter works and human output renders cleanly.
    rc = entrypoint.main(["--project", str(cfg.project_root), "history", "--phase", "failed"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Recent completed tasks (newest first):" in out
    assert created_ids[4] in out
    assert created_ids[1] in out
    assert created_ids[0] not in out


def test_history_populates_attempt_duration_exit_code_and_handles_no_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    from qqtools.plugins.qexp.runtime.observation import api as obs_api
    from qqtools.plugins.qexp.runtime.paths import attempt_path
    from qqtools.plugins.qexp.runtime.records import AttemptRecord

    cfg = init_shared_root(tmp_path / ".qexp", "host", runtime_root=tmp_path / "rt")
    t_failed = submit(cfg, ["false"], name="fail-job")
    t_ok = submit(cfg, ["true"], name="ok-job")
    t_cancelled = submit(cfg, ["true"], name="cancelled-queued")

    def _write_terminal(task_id: str, phase: str, changed_at: str, *, attempt_num: int | None, exit_code: int | None):
        tpath = task_path(cfg.shared_root, task_id)
        doc = read_json(tpath)
        doc["task"]["state"]["projection"] = phase
        doc["task"]["state"]["phase_changed_at"] = changed_at
        doc["meta"]["updated_at"] = changed_at
        if attempt_num is not None:
            doc["task"]["attempt_control"]["current_attempt_number"] = attempt_num
            doc["task"]["attempt_control"]["next_attempt_number"] = attempt_num + 1
        atomic_replace(tpath, doc)
        if attempt_num is not None:
            from qqtools.plugins.qexp.runtime.tasks import load_task

            task_rec = load_task(cfg, task_id)
            attempt = AttemptRecord.claimed(
                task_rec,
                "host",
                [0],
                "res-1",
                1,
                authority_mode="holder_bound",
                clock_evidence=None,
                attempt_id=f"attempt-{task_id}",
            )
            attempt.attempt_number = attempt_num
            attempt.phase = phase
            attempt.timestamps["process_created_at"] = "2026-12-07T01:00:00Z"
            attempt.timestamps["running_at"] = "2026-12-07T01:00:02Z"
            attempt.timestamps["finished_at"] = "2026-12-07T01:01:30Z"
            attempt.result["exit_code"] = exit_code
            apath = attempt_path(cfg.shared_root, task_id, attempt_num)
            apath.parent.mkdir(parents=True, exist_ok=True)
            atomic_replace(apath, attempt.to_dict())

    _write_terminal(t_failed.task_id, "failed", "2026-12-07T03:00:00Z", attempt_num=1, exit_code=2)
    _write_terminal(t_ok.task_id, "succeeded", "2026-12-07T02:00:00Z", attempt_num=1, exit_code=0)
    _write_terminal(t_cancelled.task_id, "cancelled", "2026-12-07T01:00:00Z", attempt_num=None, exit_code=None)
    _rebuild_observation(cfg)

    # Full page includes started_at, finished_at, exit_code for Attempt rows and null for no-Attempt row.
    assert entrypoint.main(["--project", str(cfg.project_root), "history", "--json"]) == 0
    page = json.loads(capsys.readouterr().out)
    by_id = {item["task_id"]: item for item in page["items"]}
    assert by_id[t_failed.task_id]["started_at"] == "2026-12-07T01:00:00Z"
    assert by_id[t_failed.task_id]["finished_at"] == "2026-12-07T01:01:30Z"
    assert by_id[t_failed.task_id]["exit_code"] == 2
    assert by_id[t_ok.task_id]["exit_code"] == 0
    assert by_id[t_cancelled.task_id]["started_at"] is None
    assert by_id[t_cancelled.task_id]["finished_at"] is None
    assert by_id[t_cancelled.task_id]["exit_code"] is None

    # Human output displays formatted elapsed duration and exit code.
    assert entrypoint.main(["--project", str(cfg.project_root), "history"]) == 0
    human = capsys.readouterr().out
    assert "1m 30s" in human
    assert "exit 2" in human

    # Attempt reads are bounded strictly to page_size accepted rows (even when filtering).
    from qqtools.plugins.qexp import task_list_observation

    attempt_reads: list[str] = []
    original_summary = task_list_observation.read_attempt_summary_fields

    def counted_summary(c, task):
        attempt_reads.append(task.task_id)
        return original_summary(c, task)

    monkeypatch.setattr(task_list_observation, "read_attempt_summary_fields", counted_summary)
    bounded_page = obs_api.list_history_page(cfg, page_size=1)
    assert len(bounded_page["items"]) == 1
    assert len(attempt_reads) == 1

    # check_read revision window still detects concurrent mutation after Attempt reads.
    from qqtools.plugins.qexp.runtime.observation import projection

    monkeypatch.setattr(
        projection,
        "check_read",
        lambda *_args: (_ for _ in ()).throw(obs_api.ObservationError("index_unavailable", "changed")),
    )
    with pytest.raises(obs_api.ObservationError, match="changed"):
        obs_api.list_history_page(cfg, page_size=2)
