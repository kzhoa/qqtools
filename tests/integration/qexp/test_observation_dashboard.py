"""Phase recency, bounded dashboard reads and offline rebuild continuity."""

import os
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root, observer, submit
from qqtools.plugins.qexp.runtime import tasks
from qqtools.plugins.qexp.runtime.observation import dashboard, event_log, projection
from qqtools.plugins.qexp.runtime.observation.maintenance import ObservationMaintenance
from qqtools.plugins.qexp.runtime.paths import task_path
from qqtools.plugins.qexp.runtime.records import TASK_PHASES, TaskRecord
from qqtools.plugins.qexp.runtime.store import atomic_replace
from qqtools.plugins.qexp.runtime.tasks import delete_task, load_task, save_task

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


@pytest.fixture
def cfg(tmp_path):
    return init_shared_root(tmp_path / ".qexp", "host", runtime_root=tmp_path / "runtime")


def _ids(summary, section):
    return [sample["task_id"] for sample in summary[section]]


def test_phase_timestamp_survives_same_phase_and_changes_on_retry(cfg, monkeypatch):
    stamps = [f"2026-12-06T12:00:0{i}Z" for i in range(5)]
    monkeypatch.setattr(tasks, "utc_now", lambda: stamps[0])
    task = submit(cfg, ["true"])
    for index, phase in enumerate(["queued", "running", "failed", "queued"]):
        monkeypatch.setattr(tasks, "utc_now", lambda index=index: stamps[index])
        task.state["projection"] = phase
        save_task(cfg, task)
        assert load_task(cfg, task.task_id).state["phase_changed_at"] == stamps[index]
        task.state["phase_changed_at"] = stamps[4]
        task.name = f"renamed-{phase}"
        monkeypatch.setattr(tasks, "utc_now", lambda: stamps[4])
        save_task(cfg, task)
        summary = observer.read_dashboard_summary(cfg)
        row = (summary["active_samples"] or summary["recent_failed_samples"])[0]
        assert row["phase_changed_at"] == stamps[index]
        assert row["phase"] == phase
        assert row["name"] == task.name
        assert summary["phase_counts"] == {p: int(p == phase) for p in TASK_PHASES}
        assert bool(summary["recent_failed_samples"]) == (phase == "failed")
    doc = load_task(cfg, task.task_id).to_dict()
    del doc["task"]["state"]["phase_changed_at"]
    with pytest.raises((KeyError, ValueError), match="phase_changed_at"):
        TaskRecord.from_dict(doc)
    delete_task(cfg, task.task_id)
    empty = observer.read_dashboard_summary(cfg)
    assert empty["counts_exact"]
    assert empty["phase_counts"] == dict.fromkeys(TASK_PHASES, 0)


@pytest.mark.parametrize("limit", [1, 2])
def test_hydration_race_spends_one_shared_budget(cfg, monkeypatch, limit):
    task = submit(cfg, ["true"])
    task.state["projection"] = "failed"
    save_task(cfg, task)
    revision = event_log.current_stream_watermark(cfg, projection.read_state(cfg)["generation"])
    reads = []

    def race(cfg, task_id):
        if not reads:
            task.state["projection"] = "queued"
            save_task(cfg, task)
        reads.append(task_id)
        return load_task(cfg, task_id)

    monkeypatch.setattr(dashboard, "load_task", race)
    result = observer.read_dashboard_summary(cfg, total_limit=limit)
    assert result["reads_consumed"] == result["completeness"]["reads_consumed"] == len(reads) == limit
    assert result["counts_exact"]
    if limit == 1:
        assert result["revision"] == revision
        assert result["phase_counts"]["failed"] == 1
        assert result["recent_failed_samples"][0]["phase"] == "failed"
        assert _ids(result, "recent_terminal_samples") == [task.task_id]
        assert result["completeness"]["stop_reason"] == "budget_exhausted"
    else:
        assert result["revision"] > revision
        assert result["phase_counts"]["queued"] == 1
        assert result["active_samples"][0]["phase"] == "queued"
        assert result["recent_failed_samples"] == []


@pytest.mark.parametrize("state", ["building", "degraded", "dirty", "absent"])
def test_unavailable_projection_reports_unknown_counts(cfg, state):
    current = projection.read_state(cfg)
    if state == "absent":
        shutil.rmtree(projection.observation_path(cfg))
    else:
        if state == "dirty":
            current["dirty"] = True
        else:
            current["state"] = state
        projection.write_state(cfg, current)
    result = observer.read_dashboard_summary(cfg)
    assert not result["counts_exact"]
    assert result["observation_state"] == ("degraded" if state == "dirty" else state)
    assert result["phase_counts"] == {}
    assert result["completeness"]["stop_reason"] == "index_unavailable"
    assert result["reads_consumed"] == 0


def test_bad_task_enrichment_keeps_snapshot_and_healthy_rows(cfg):
    bad = submit(cfg, ["true"])
    good = submit(cfg, ["true"], name="healthy")
    damaged = bad.to_dict()
    damaged["task"]["control"] = []
    atomic_replace(task_path(cfg.shared_root, bad.task_id), damaged)
    summary = observer.read_dashboard_summary(cfg)
    assert summary["counts_exact"] and summary["phase_counts"]["queued"] == 2
    rows = {row["task_id"]: row for row in summary["active_samples"]}
    assert rows[bad.task_id]["phase_changed_at"] == bad.state["phase_changed_at"]
    assert rows[bad.task_id]["progress"]["reason"] == "read_failed"
    assert rows[good.task_id]["name"] == "healthy"


def test_recency_keys_span_utc_seconds_and_preserve_long_ids(cfg):
    entries = [("0001-01-01T00:00:00Z", "a" * 250), ("9999-12-31T23:59:59Z", "b" * 250)]
    encoded = sorted(projection._recency_key(key, stamp) for stamp, key in entries)
    assert [projection.decode_recency_key(key) for key in encoded] == entries[::-1]


def test_large_history_rebuild_reproduces_bounded_dashboard(cfg, monkeypatch):
    template = submit(cfg, ["true"], task_id="z00000000000")
    document = template.to_dict()
    base_time = datetime(2026, 12, 1, tzinfo=timezone.utc)
    phases = ["failed"] * 500 + ["succeeded", "cancelled", "queued", "blocked", "running"]
    expected = {phase: [] for phase in TASK_PHASES}
    expected["queued"].append((template.state["phase_changed_at"], template.task_id))
    for i, phase in enumerate(phases):
        # Pair failures in the same second to exercise the ascending ID tie-break.
        stamp = (base_time + timedelta(seconds=i // 2)).strftime("%Y-%m-%dT%H:%M:%SZ")
        key = f"{i:012d}"
        document["task"].update(task_id=key, state={"projection": phase, "phase_changed_at": stamp})
        atomic_replace(task_path(cfg.shared_root, key), document)
        expected[phase].append((stamp, key))

    def recent(entries):
        return sorted(sorted(entries, key=lambda entry: entry[1]), key=lambda entry: entry[0], reverse=True)

    previous = None
    for _ in range(2):
        shutil.rmtree(projection.observation_path(cfg))
        owner = ObservationMaintenance(cfg)
        try:
            for _step in range(2500):
                owner.advance()
                state = projection.read_state(cfg)
                if state and state["state"] == "active":
                    break
            else:
                pytest.fail("observation rebuild stalled")
        finally:
            owner.close()
        seen = []

        def measured(cfg, task_id):
            seen.append(task_id)
            return load_task(cfg, task_id)

        original_scandir = os.scandir

        def no_task_inventory(path=".", *args, **kwargs):
            if os.fspath(path) == str(cfg.shared_root / "tasks"):
                pytest.fail("dashboard inventoried tasks directory")
            return original_scandir(path, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(dashboard, "load_task", measured)
            patch.setattr(os, "scandir", no_task_inventory)
            result = observer.read_dashboard_summary(
                cfg, total_limit=12, recent_failed_limit=5, recent_terminal_limit=5
            )
        assert result["counts_exact"]
        assert result["phase_counts"] == {p: len(entries) for p, entries in expected.items()}
        active = [k for p in ("running", "queued", "blocked") for _, k in recent(expected[p])]
        failed = [k for _, k in recent(expected["failed"])[:5]]
        terminal = [k for _, k in recent(expected["failed"] + expected["succeeded"] + expected["cancelled"])[:5]]
        from qqtools.plugins.qexp.commands.summary import _summarize_project_tasks

        with monkeypatch.context() as patch:
            patch.setattr(os, "scandir", no_task_inventory)
            ps = _summarize_project_tasks(cfg, selected_project_id="project", task_limit=12)
        assert _ids(ps, "tasks") == active
        assert ps["recent_failed_count"] == 0
        assert ps["counts_exact"] and ps["counts"] == result["phase_counts"]
        assert ps["reads_consumed"] <= 12
        assert _ids(result, "active_samples") == active
        assert _ids(result, "recent_failed_samples") == failed
        assert _ids(result, "recent_terminal_samples") == terminal
        assert result["reads_consumed"] == len(seen) == len(set(active + failed + terminal))
        assert result["completeness"]["recent_terminal_truncated"]
        if previous:
            assert previous["generation"] != result["generation"]
            for field in ("phase_counts", "active_samples", "recent_failed_samples", "recent_terminal_samples"):
                assert previous[field] == result[field]
        previous = result


def test_idle_dashboard_prefers_new_terminal_rows_at_every_budget(cfg, monkeypatch):
    from qqtools.plugins.qexp.commands.summary import _summarize_project_tasks

    latest = []
    for i in range(10):
        stamp = f"2026-12-{1 + i // 5:02}T00:00:00Z"
        monkeypatch.setattr(tasks, "utc_now", lambda stamp=stamp: stamp)
        task = submit(cfg, ["true"])
        task.state["projection"] = "failed" if i < 5 else "succeeded"
        save_task(cfg, task)
        if i >= 5:
            latest.append(task.task_id)
    for limit in (1, 5, 50):
        result = _summarize_project_tasks(cfg, selected_project_id="project", task_limit=limit)
        assert _ids(result, "tasks") == sorted(latest)[:limit]
        assert result["reads_consumed"] <= limit and result["counts_exact"]


def test_dashboard_per_phase_budgets_prevent_running_from_starving_other_phases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    base = datetime(2026, 12, 10, tzinfo=timezone.utc)
    idx = 0
    for phase, count in (("running", 50), ("queued", 5), ("blocked", 5), ("failed", 5)):
        for _ in range(count):
            stamp = (base + timedelta(seconds=idx)).strftime("%Y-%m-%dT%H:%M:%SZ")
            idx += 1
            monkeypatch.setattr(tasks, "utc_now", lambda s=stamp: s)
            t = submit(cfg, ["true"], name=f"{phase}-{idx}")
            t.state["projection"] = phase
            save_task(cfg, t)

    summary = observer.read_dashboard_summary(
        cfg, total_limit=50, active_limit=50, recent_failed_limit=5, recent_terminal_limit=5
    )
    assert summary["reads_consumed"] <= 50
    active_phases = [row["phase"] for row in summary["active_samples"]]
    assert "running" in active_phases
    assert "queued" in active_phases
    assert "blocked" in active_phases
    assert len(summary["recent_failed_samples"]) == 5
