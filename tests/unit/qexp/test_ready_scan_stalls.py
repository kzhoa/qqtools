from dataclasses import replace
from types import SimpleNamespace

from qqtools.plugins.qexp.agent.project_io.scheduling import stalls


def test_only_consecutive_same_position_yields_warn_and_progress_clears_status(monkeypatch):
    now = 0
    monkeypatch.setattr(stalls.time, "monotonic", lambda: now)
    tracker = stalls.ScanStalls()
    req = SimpleNamespace(
        project_id="project",
        operation_kind="scheduler_observe",
        parameters={"lane": "gpu", "admission_role": "primary"},
        executor_epoch="epoch",
        registry_revision=1,
        registration_generation="binding",
    )
    sample = stalls.ScanYield("shared", "dependency", 0, "p", "previous", 5, 1, "child", 1, 0, 125, 8)
    for offset in range(10):
        tracker.observe(req, replace(sample, dependency_offset=offset))
        assert not tracker.active()
    for change in ({"stage": "classification"}, {"source_revision": 6}, {"completed_routes": 3}):
        for _ in range(2):
            tracker.observe(req, replace(sample, **change))
        assert not tracker.active()
    for count in range(1, 5):
        tracker.observe(req, replace(sample, operations=count, elapsed_ms=count * 100))
        assert bool(tracker.active()) == (count >= 3)
        warnings = tracker.take_warnings()
        assert len(warnings) == int(count == 3)
        if warnings:
            assert warnings[0]["dependency_task"] == "child"
            assert warnings[0]["elapsed_ms"] == 300 and warnings[0]["operations"] == 3
    now += 60
    tracker.observe(req, sample)
    assert len(tracker.take_warnings()) == 1
    tracker.observe(req, None)  # empty completion or a known dependency wait
    assert not tracker.active()
    for _ in range(2):
        tracker.observe(req, sample)
    assert not tracker.active() and not tracker.take_warnings()
