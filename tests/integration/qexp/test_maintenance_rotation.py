"""Fair service and proof of waiting across persistent selector turns."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.runtime import maintenance_outbox as queue
from qqtools.plugins.qexp.runtime import maintenance_service as service
from qqtools.plugins.qexp.runtime.store import JSONRecordSizeError, atomic_replace, json_encoded_size, read_json

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]
LATER = "2099-01-01T00:00:00+00:00"
DUE = "2000-01-01T00:00:00+00:00"


@pytest.fixture
def cfg(tmp_path):
    return init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")


def key(name):
    return dict(kind="ready", target_id=name, work_generation=name)


def add(cfg, name):
    return queue.activate_work(cfg, queue.prepare_work(cfg, **key(name)))


def take(cfg):
    return queue.select_due_work(cfg, max_scan=1)["descriptor"]["identity"]["target_id"]


def test_continuous_arrivals_cannot_extend_the_current_round(cfg):
    add(cfg, "a")
    assert take(cfg) == "a"
    for i in range(16):
        queue.update_work(cfg, **key("a"), state="running", cursor={"page": i + 1}, meaningful_progress=True)
        peer = f"peer-{i}"
        add(cfg, peer)
        assert take(cfg) == "a"
        assert take(cfg) == peer
        queue.retire_work(cfg, **key(peer), proof={"done": True})
    assert queue.read_work(cfg, **key("a"))["cursor"] == {"page": 16}


def test_due_retry_joins_behind_already_due_peers(cfg):
    for name in "abc":
        add(cfg, name)
    queue.update_work(cfg, **key("b"), due_at=LATER)
    assert take(cfg) == "a"
    queue.update_work(cfg, **key("b"), due_at=DUE)
    assert [take(cfg) for _ in range(6)] == list("cabcab")


def test_crash_after_selection_does_not_authorize_wait(cfg):
    add(cfg, "first")
    add(cfg, "later")
    queue.update_work(cfg, **key("later"), due_at=LATER)
    child = """
import os,sys
from pathlib import Path
from qqtools.plugins.qexp.layout import load_root_config
from qqtools.plugins.qexp.runtime.maintenance_outbox import select_due_work
cfg=load_root_config(Path(sys.argv[1]),"gpu-1")
choice=select_due_work(cfg,max_scan=1)["descriptor"]
os._exit(47 if choice["identity"]["target_id"]=="first" else 48)
"""
    proc = subprocess.run([sys.executable, "-c", child, str(cfg.shared_root)], timeout=20)
    assert proc.returncode == 47
    assert queue.project_wait_summary(cfg)["has_runnable"]
    assert take(cfg) == "first"
    assert queue.read_work(cfg, **key("first"))["state"] == "pending"


def test_negative_pass_restarts_across_legacy_and_activation(cfg):
    for name in "ab":
        add(cfg, name)
        queue.update_work(cfg, **key(name), due_at=LATER)

    def inspect():
        return queue.select_due_work(cfg, max_scan=1)

    assert inspect()["more"]
    path = queue._state_path(cfg)
    doc = read_json(path)
    state = doc["maintenance_queue"]
    state.pop("pass_revision")
    state.pop("ready_order")
    atomic_replace(path, doc)
    assert inspect()["more"]
    assert inspect() == {"descriptor": None, "next_due_at": LATER, "more": False}
    assert inspect()["next_due_at"] == LATER
    add(cfg, "c")
    assert take(cfg) == "c"
    queue.update_work(cfg, **key("c"), due_at=LATER)
    assert inspect()["more"]
    queue.update_work(cfg, **key("a"), due_at=DUE)
    assert take(cfg) == "a"


def test_failed_descriptor_replace_repairs_missing_metadata(cfg, monkeypatch):
    add(cfg, "a")
    add(cfg, "b")

    def interrupted(*args):
        raise OSError("cut")

    with monkeypatch.context() as mp:
        mp.setattr(queue, "_write_record", interrupted)
        with pytest.raises(OSError, match="cut"):
            queue.update_work(cfg, **key("a"), due_at=LATER, publish_activation=False)
    assert "due_at" not in read_json(queue._state_path(cfg))["maintenance_queue"]["active_slots"]["1"]
    assert [take(cfg), take(cfg)] == ["a", "b"]


def test_overflow_does_not_allocate_slot_and_legacy_writer_can_resume(cfg, monkeypatch):
    for i in range(12):
        add(cfg, f"task-{i}")
    path = queue._state_path(cfg)
    expanded = read_json(path)
    legacy = json.loads(json.dumps(expanded))
    state = legacy["maintenance_queue"]
    state.pop("ready_order")
    state.update(cursor_position=12, cycle_remaining=11, cycle_min_due=LATER)
    state["selection_revision"] += 1
    cap = json_encoded_size(legacy)
    assert cap < json_encoded_size(expanded)
    monkeypatch.setattr(queue, "_QUEUE_STATE_MAX_BYTES", cap)
    assert take(cfg) == "task-0"
    assert path.stat().st_size <= cap
    current = read_json(path)["maintenance_queue"]
    assert current["ready_order"][-1] == 1
    atomic_replace(path, legacy)
    assert len({take(cfg) for _ in range(12)}) == 12
    before = set(queue._slot_root(cfg).iterdir())
    with pytest.raises(JSONRecordSizeError):
        add(cfg, "too-many")
    assert set(queue._slot_root(cfg).iterdir()) == before


def test_absent_audit_scope_cannot_settle_its_due_peer(cfg):
    identity = dict(kind="full_audit", target_id="project", work_generation="orphan")
    queue.activate_work(cfg, queue.prepare_work(cfg, **identity))
    add(cfg, "peer")
    result = service._advance_outbox(cfg, reservation_runtime_root=cfg.runtime_root, max_scan=1)
    assert result["needs_confirmation"]
    assert queue.read_work(cfg, **identity)["retirement_proof"]["source"] == "full_audit_scope_absent"
    assert take(cfg) == "peer"


def test_selection_failure_settles_one_reserved_step(cfg, monkeypatch):
    from qqtools.plugins.qexp.runtime.work_budget import InvocationLedger

    ledger = InvocationLedger(1, clock_ns=lambda: 0)
    monkeypatch.setattr(service.maintenance_full_audit, "create_invocation_ledger", lambda _: ledger)

    def fail(*args, **kwargs):
        raise OSError("cut")

    monkeypatch.setattr(service, "select_due_work", fail)
    with pytest.raises(OSError, match="cut"):
        service._advance_outbox(cfg, reservation_runtime_root=cfg.runtime_root, max_scan=1)
    assert ledger.operations_reserved == 0
    assert ledger.operations_consumed == 32 + service.maintenance_full_audit.FULL_AUDIT_OPERATION_RESERVATION <= 256


@pytest.mark.parametrize("count", [1, 2])
def test_handoff_covers_only_a_verified_singleton(cfg, count):
    for i in range(count):
        queue.prepare_work(cfg, kind="availability", target_id=f"handoff{i}", work_generation="gen")
    progress = service._advance_outbox(cfg, reservation_runtime_root=cfg.runtime_root, max_scan=1)
    assert progress["maintenance_state"] == "waiting"
    assert progress["needs_confirmation"] == (count > 1)
    if count == 2:
        assert progress["more"]
        second = service._advance_outbox(cfg, reservation_runtime_root=cfg.runtime_root, max_scan=1)
        assert second["descriptor_identity"] != progress["descriptor_identity"]
        assert second["needs_confirmation"]
        assert queue.select_due_work(cfg, max_scan=1)["more"]
        assert queue.select_due_work(cfg, max_scan=1)["next_due_at"] == progress["descriptor"]["due_at"]


@pytest.mark.parametrize("hint", [[2, 2], [2, 999], ["unknown"]])
def test_invalid_rotation_hints_cannot_drop_live_peers(cfg, hint):
    for name in "ab":
        add(cfg, name)
    path = queue._state_path(cfg)
    doc = read_json(path)
    doc["maintenance_queue"]["ready_order"] = hint
    atomic_replace(path, doc)
    assert [take(cfg), take(cfg)] == ["a", "b"]


def test_subsecond_retry_precedes_new_slot_with_rounded_timestamp(cfg, monkeypatch):
    from datetime import datetime, timezone

    class Clock(datetime):
        micros = 100000

        @classmethod
        def now(cls, tz=None):
            return cls(2030, 1, 1, 10, 0, 0, cls.micros, tzinfo=timezone.utc)

    monkeypatch.setattr(queue, "datetime", Clock)
    monkeypatch.setattr(queue, "utc_now", lambda: "2030-01-01T10:00:00Z")
    add(cfg, "a")
    queue.update_work(cfg, **key("a"), due_at="2030-01-01T10:00:00.200000Z", publish_activation=False)
    Clock.micros = 800000
    add(cfg, "b")
    assert [take(cfg), take(cfg)] == ["a", "b"]


def test_full_legacy_queue_can_finish_negative_pass_without_headroom(cfg, monkeypatch):
    for name in "abcd":
        add(cfg, name)
        queue.update_work(cfg, **key(name), state="waiting", due_at="2099-01-01T00:00:00Z", publish_activation=False)
    path = queue._state_path(cfg)
    legacy = read_json(path)
    legacy["maintenance_queue"].pop("ready_order")
    cap = json_encoded_size(legacy)
    atomic_replace(path, legacy)
    monkeypatch.setattr(queue, "_QUEUE_STATE_MAX_BYTES", cap)
    for i in range(4):
        result = queue.select_due_work(cfg, max_scan=1)
        assert result["more"] == (i < 3)
        assert path.stat().st_size <= cap
        raw = read_json(path)["maintenance_queue"]
        for field in ("pass_revision", "verified_prefix", "ready_order"):
            raw.pop(field, None)
        assert json_encoded_size({"maintenance_queue": raw}) <= cap
    assert result["next_due_at"] == "2099-01-01T00:00:00Z"
    queue.update_work(cfg, **key("a"), due_at="2000-01-01T00:00:00.000001+00:00", publish_activation=False)
    assert take(cfg) == "a"


@pytest.mark.parametrize("late_state", ["running", "waiting", "completed", "intervention"])
def test_late_projection_result_cannot_replace_peer_checkpoint(cfg, monkeypatch, late_state):
    identity = dict(kind="ready_v3", target_id="project", work_generation="rebuild")
    queue.activate_work(cfg, queue.prepare_work(cfg, **identity))

    def delayed_step(cfg, descriptor, **kwargs):
        for page in (1, 2):
            queue.update_work(cfg, **identity, state="running", cursor={"page": page}, meaningful_progress=True)
        return {"state": late_state, "cursor": {"page": 1}, "meaningful_progress": True}

    monkeypatch.setattr(service, "_advance_projection_work", delayed_step)
    result = service._advance_outbox(cfg, reservation_runtime_root=cfg.runtime_root, max_scan=1)
    current = queue.read_work(cfg, **identity)
    assert current["state"] == "running" and current["cursor"] == {"page": 2}
    assert result["descriptor"] == current
