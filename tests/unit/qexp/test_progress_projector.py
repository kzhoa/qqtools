"""Deterministic projector policy tests; no agents or GPUs required."""

import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from qqtools.plugins.qexp.runtime import progress as progress_runtime
from qqtools.plugins.qexp.runtime import progress_cleanup_v3 as cleanup_v3
from qqtools.plugins.qexp.runtime import progress_v3 as runtime
from qqtools.qexp._progress_protocol import read_advisory_snapshot, replace_advisory_snapshot


@pytest.fixture
def channel(tmp_path):
    cfg = SimpleNamespace(runtime_root=tmp_path / "rt", shared_root=tmp_path / "shared", machine_name="m1")
    task = SimpleNamespace(task_id="task")
    attempt = SimpleNamespace(
        task_id="task", attempt_id="a1", attempt_number=1, authorization={"launch_id": "launch-1"}
    )
    path = runtime.prepare_progress_v3_channel(cfg, task, attempt, wrapper_start_time_ticks=100, interval_seconds=30)
    assert path is not None
    clock = [0.0]
    flags = {"fencing_token": 1, "terminal": False, "retired": False}

    def resolve(cfg, context):
        if flags["retired"]:
            return None
        return {**context, "fencing_token": flags["fencing_token"], "terminal": flags["terminal"]}

    def wall():
        return (datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=clock[0])).isoformat()

    def projector(generation="generation-1"):
        return runtime.ProgressV3Projector(
            cfg,
            clock=lambda: clock[0],
            wall_clock=wall,
            resolver=resolve,
            registration_generation=generation,
        )

    def send(update_id, *, stage="train", current=1, total=10, message=None):
        replace_advisory_snapshot(
            Path(path),
            {
                "protocol_version": 3,
                "update_id": update_id,
                "activity": {
                    "stage": stage,
                    "current": current,
                    "total": total,
                    "unit": "step",
                    "message": message,
                },
                "overall": None,
                "metrics": {},
                "completeness": {"complete": True, "omitted_metrics": 0, "reasons": []},
            },
        )

    shared = runtime._shared_path(cfg, "task", "a1")
    return SimpleNamespace(
        cfg=cfg,
        clock=clock,
        flags=flags,
        projector=projector,
        send=send,
        shared=shared,
        mailbox=Path(path),
    )


def test_current_snapshot_and_restart_dedupe(channel):
    c = channel
    c.send("one")
    c.projector()._observe("a1")
    first = read_advisory_snapshot(c.shared)
    c.clock[0] = 100
    c.projector()._observe("a1")
    assert read_advisory_snapshot(c.shared) == first
    assert first["fencing_token"] == 1
    assert first["registration_generation"] == "generation-1"
    assert first["sequence"] == 1


def test_message_reports_without_advancing(channel):
    c = channel
    p = c.projector()
    c.send("one", message="a")
    p._observe("a1")
    first = read_advisory_snapshot(c.shared)
    c.clock[0] = p._entries["a1"]["cache_next_due"]
    c.send("two", message="b")
    p._observe("a1")
    second = read_advisory_snapshot(c.shared)
    assert second["reported_at"] != first["reported_at"]
    assert second["advanced_at"] == first["advanced_at"]
    c.clock[0] = p._entries["a1"]["cache_next_due"]
    c.send("three", current=2)
    p._observe("a1")
    assert read_advisory_snapshot(c.shared)["advanced_at"] != first["advanced_at"]


def test_shared_writes_are_coalesced_and_stage_bursts_bounded(channel, monkeypatch):
    c = channel
    p = c.projector()
    writes = {"cache": [], "shared": []}
    from qqtools.plugins.qexp.runtime import progress_v2 as v2_runtime

    original = v2_runtime.replace_advisory_snapshot
    cache = c.cfg.runtime_root / "progress-v3-observed" / "a1.json"

    def record(path, value, **kwargs):
        if path == c.shared:
            writes["shared"].append(c.clock[0])
        elif path == cache:
            writes["cache"].append(c.clock[0])
        return original(path, value, **kwargs)

    monkeypatch.setattr(v2_runtime, "replace_advisory_snapshot", record)
    for i in range(26):
        c.clock[0] = i * 4
        c.send(f"update-{i}", current=i, total=5000)
        p._observe("a1")
    for output_writes in writes.values():
        assert output_writes[0] == 0
        assert all(b - a >= 30 - 1e-9 for a, b in zip(output_writes, output_writes[1:]))
    writes = {"cache": [], "shared": []}
    for i in range(1, 101):
        c.clock[0] = 100 + i / 20
        c.send(f"stage-{i}", stage=f"stage-{i}")
        p._observe("a1")
    assert writes == {"cache": [], "shared": []}


def test_stage_change_waits_for_configured_interval(channel):
    c = channel
    p = c.projector()
    c.send("one")
    p._observe("a1")
    c.clock[0] = 1
    c.send("two", stage="validation", current=None, total=None)
    p._observe("a1")
    assert read_advisory_snapshot(c.shared)["progress"]["activity"]["stage"] == "train"
    c.clock[0] = p._entries["a1"]["cache_next_due"]
    p._observe("a1")
    assert read_advisory_snapshot(c.shared)["progress"]["activity"]["stage"] == "validation"


def test_slow_cache_and_shared_writes_preserve_phase_and_minimum_spacing(channel, monkeypatch):
    from qqtools.plugins.qexp.runtime import progress_v2 as v2_runtime

    c = channel
    p = c.projector()
    c.send("one")
    p._observe("a1")
    c.send("two", current=2)
    c.clock[0] = p._entries["a1"]["cache_next_due"]
    cache = c.cfg.runtime_root / "progress-v3-observed" / "a1.json"
    original = v2_runtime.replace_advisory_snapshot
    completed = {}

    def slow(path, value, **kwargs):
        if path == cache:
            c.clock[0] += 5
            completed["cache"] = c.clock[0]
        elif path == c.shared:
            c.clock[0] += 7
            completed["shared"] = c.clock[0]
        return original(path, value, **kwargs)

    monkeypatch.setattr(v2_runtime, "replace_advisory_snapshot", slow)
    p._observe("a1")

    state = p._entries["a1"]
    assert state["cache_next_due"] >= completed["cache"] + 30
    assert state["shared_next_due"] >= completed["shared"] + 30


def test_fencing_recovery_preserves_freshness(channel):
    c = channel
    c.send("one")
    c.projector()._observe("a1")
    first = read_advisory_snapshot(c.shared)
    c.clock[0] = 100
    c.flags["fencing_token"] = 2
    restarted = c.projector()
    restarted._observe("a1")
    c.clock[0] = restarted._entries["a1"]["shared_next_due"]
    restarted._observe("a1")
    second = read_advisory_snapshot(c.shared)
    assert second["fencing_token"] == 2
    assert second["reported_at"] == first["reported_at"]
    assert second["advanced_at"] == first["advanced_at"]
    assert second["sequence"] == first["sequence"]


def test_registration_generation_fences_old_projection_without_fabricating_freshness(channel):
    c = channel
    c.send("one")
    c.projector("generation-1")._observe("a1")
    first = read_advisory_snapshot(c.shared)
    assert first["registration_generation"] == "generation-1"
    c.clock[0] = 10
    restarted = c.projector("generation-2")
    restarted._observe("a1")
    c.clock[0] = restarted._entries["a1"]["shared_next_due"]
    restarted._observe("a1")
    second = read_advisory_snapshot(c.shared)
    assert second["registration_generation"] == "generation-2"
    assert second["reported_at"] == first["reported_at"]
    assert second["advanced_at"] == first["advanced_at"]
    assert second["sequence"] == first["sequence"]


def test_superseded_attempt_does_not_publish(channel):
    c = channel
    p = c.projector()
    c.send("one")
    p._observe("a1")
    first = read_advisory_snapshot(c.shared)
    c.flags["retired"] = True
    c.clock[0] = 10
    c.send("old-writer", current=9)
    p._observe("a1")
    assert read_advisory_snapshot(c.shared) == first
    assert not (c.cfg.runtime_root / "progress-v3-contexts" / "a1.json").exists()


def test_fast_terminal_keeps_final_snapshot_without_process_records(channel):
    c = channel
    c.send("one", current=10)
    c.flags["terminal"] = True
    c.projector().tick()
    assert read_advisory_snapshot(c.shared)["progress"]["activity"]["current"] == 10
    for name in ("progress", "progress-v3-contexts", "progress-v3-observed"):
        assert list((c.cfg.runtime_root / name).iterdir()) == []


def test_unintegrated_terminal_has_no_fabricated_progress(channel):
    c = channel
    c.flags["terminal"] = True
    c.projector()._observe("a1")
    assert not c.shared.exists()


def test_projection_failure_recovers_latest_state(channel, monkeypatch):
    from qqtools.plugins.qexp.runtime import progress_v2 as v2_runtime

    c = channel
    p = c.projector()
    c.send("one")
    p._observe("a1")
    original = v2_runtime.replace_advisory_snapshot

    def fail_shared(path, *args, **kwargs):
        if path == c.shared:
            raise OSError("shared filesystem unavailable")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(v2_runtime, "replace_advisory_snapshot", fail_shared)
    c.clock[0] = p._entries["a1"]["cache_next_due"]
    c.send("two", current=2)
    p._observe("a1")
    assert read_advisory_snapshot(c.shared)["progress"]["activity"]["current"] == 1
    monkeypatch.setattr(v2_runtime, "replace_advisory_snapshot", original)
    c.clock[0] = p._entries["a1"]["shared_next_due"]
    p._observe("a1")
    assert read_advisory_snapshot(c.shared)["progress"]["activity"]["current"] == 2


def test_terminal_cache_and_shared_failures_retry_without_publishing_uncheckpointed_time(channel, monkeypatch):
    from qqtools.plugins.qexp.runtime import progress_v2 as v2_runtime

    c = channel
    p = c.projector()
    c.send("final", current=10)
    c.flags["terminal"] = True
    cache = c.cfg.runtime_root / "progress-v3-observed" / "a1.json"
    original = v2_runtime.replace_advisory_snapshot
    failures = {cache: 1, c.shared: 1}

    def fail_once(path, value, **kwargs):
        if failures.get(path, 0):
            failures[path] -= 1
            raise OSError("temporary")
        return original(path, value, **kwargs)

    monkeypatch.setattr(v2_runtime, "replace_advisory_snapshot", fail_once)
    p._observe("a1")
    assert not c.shared.exists()
    p._observe("a1")
    assert cache.exists()
    assert not c.shared.exists()
    p._observe("a1")
    assert read_advisory_snapshot(c.shared)["progress"]["activity"]["current"] == 10
    assert not (c.cfg.runtime_root / "progress-v3-contexts" / "a1.json").exists()


def test_bad_payload_preserves_last_good_value_and_bounded_diagnostic(channel):
    c = channel
    p = c.projector()
    c.send("one")
    p._observe("a1")
    first = read_advisory_snapshot(c.shared)
    c.mailbox.write_bytes(b"x" * 10000)
    for _ in range(100):
        p._observe("a1")
    assert read_advisory_snapshot(c.shared) == first


def test_cleanup_and_no_recreation(channel):
    c = channel
    c.send("one")
    p = c.projector()
    p._observe("a1")
    cleanup_v3.cleanup_local_progress_v3(c.cfg, "task", {"a1"})
    cleanup_v3.cleanup_shared_progress_v3(c.cfg, "task")
    p.tick()
    assert not c.shared.parent.exists()
    assert not c.mailbox.exists()
    with pytest.raises(FileNotFoundError):
        c.mailbox.parent.rmdir()
        replace_advisory_snapshot(
            c.mailbox,
            {
                "protocol_version": 3,
                "update_id": "late",
                "activity": {"stage": "train", "current": 2, "total": 10, "unit": "step", "message": None},
                "overall": None,
                "metrics": {},
                "completeness": {"complete": True, "omitted_metrics": 0, "reasons": []},
            },
        )


def test_local_cleanup_io_failure_is_advisory(channel, monkeypatch):
    c = channel
    c.send("one")
    context = c.cfg.runtime_root / "progress-v3-contexts" / "a1.json"
    original_unlink = Path.unlink

    def fail_context(self, *args, **kwargs):
        if self == context:
            raise OSError("read-only filesystem")
        return original_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_context)
    assert isinstance(cleanup_v3.cleanup_local_progress_v3(c.cfg, "task", {"a1"}), list)


def test_shared_cleanup_lock_failure_is_advisory(channel, monkeypatch):
    def fail_lock(*args, **kwargs):
        raise OSError("shared filesystem unavailable")

    monkeypatch.setattr(cleanup_v3, "exclusive", fail_lock)
    assert cleanup_v3.cleanup_shared_progress_v3(channel.cfg, "task") == []


def test_shared_cleanup_waits_for_projection_and_wins(channel, monkeypatch):
    from qqtools.plugins.qexp.runtime import progress_v2 as v2_runtime

    c = channel
    c.send("one")
    p = c.projector()
    original = v2_runtime.replace_advisory_snapshot
    entered, release, cleaned = threading.Event(), threading.Event(), threading.Event()

    def blocked(path, value, **kwargs):
        if path == c.shared:
            entered.set()
            release.wait(2)
        return original(path, value, **kwargs)

    monkeypatch.setattr(v2_runtime, "replace_advisory_snapshot", blocked)
    publisher = threading.Thread(target=p._observe, args=("a1",))
    publisher.start()
    assert entered.wait(1)
    c.flags["retired"] = True

    def clean():
        cleanup_v3.cleanup_shared_progress_v3(c.cfg, "task")
        cleaned.set()

    cleaner = threading.Thread(target=clean)
    cleaner.start()
    time.sleep(0.05)
    assert not cleaned.is_set()
    release.set()
    publisher.join(2)
    cleaner.join(2)
    assert cleaned.is_set()
    assert not c.shared.parent.exists()
    p._observe("a1")
    assert not c.shared.parent.exists()


def test_cleanup_race_cannot_resurrect_local_observation(channel, monkeypatch):
    from qqtools.plugins.qexp.runtime import progress_v2 as v2_runtime

    c = channel
    c.send("one")
    original = v2_runtime.replace_advisory_snapshot
    observed = c.cfg.runtime_root / "progress-v3-observed" / "a1.json"
    context = c.cfg.runtime_root / "progress-v3-contexts" / "a1.json"

    def racing_write(path, value, **kwargs):
        if path == observed:
            context.unlink()
        return original(path, value, **kwargs)

    monkeypatch.setattr(v2_runtime, "replace_advisory_snapshot", racing_write)
    c.projector()._observe("a1")
    assert not observed.exists()
    assert not c.shared.exists()


@pytest.mark.parametrize("field,value", [("protocol_version", True), ("reported_at", None), ("status", "available")])
def test_corrupt_restore_does_not_prevent_new_report(channel, field, value):
    c = channel
    c.send("one")
    c.projector()._observe("a1")
    local = c.cfg.runtime_root / "progress-v3-observed" / "a1.json"
    bad = read_advisory_snapshot(local)
    bad[field] = value
    replace_advisory_snapshot(local, bad)
    restarted = c.projector()
    restarted._observe("a1")
    c.clock[0] = restarted._entries["a1"]["cache_next_due"]
    c.send("two", current=2)
    restarted._observe("a1")
    assert read_advisory_snapshot(c.shared)["progress"]["activity"]["current"] == 2
