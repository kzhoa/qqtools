"""Recovery of an interrupted schema 6 worker-removal abandonment."""

import pytest

from qqtools.plugins.qexp import submit
from qqtools.plugins.qexp.commands import worker_removal
from qqtools.plugins.qexp.commands.group import change_worker
from qqtools.plugins.qexp.runtime.group_discovery.coverage import GroupCoverage
from qqtools.plugins.qexp.runtime.operation_store import active_operation_path, locate_operation_path
from qqtools.plugins.qexp.runtime.paths import group_path
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from tests.helpers.qexp_discovery import discover_group, isolated_group
from tests.integration.qexp.test_indexed_worker_removal import advance_until, remove

pytestmark = pytest.mark.integration


def test_abandon_replays_without_reopening_admission(tmp_path, monkeypatch):
    cfg = isolated_group(tmp_path, tail=0)
    submit(cfg, ["true"], group="experiment")
    discover_group(cfg)

    def uncertified(*args):
        raise ValueError("requested membership sequence is not certified")

    monkeypatch.setattr(GroupCoverage, "read_member", uncertified)
    operation_id = remove(cfg, terminate_running=True)
    blocked = advance_until(cfg, operation_id, lambda item: item["state"] == "blocked")
    assert "not certified" in blocked["blocked_reason"]
    active = active_operation_path(cfg, "group_control", operation_id)
    original = active.read_bytes()
    worker_removal.reconcile_worker_removal(cfg, active, "experiment")
    assert active.read_bytes() == original
    group = group_path(cfg.shared_root, "experiment")
    saved = read_json(group)
    changed = read_json(group)
    changed["group"]["worker_set"]["g1"]["state_epoch"] += 1
    atomic_replace(group, changed)
    with pytest.raises(ValueError, match="incarnation"):
        worker_removal.abandon_worker_removal(cfg, "experiment", operation_id)
    assert active.read_bytes() == original
    atomic_replace(group, saved)

    with monkeypatch.context() as patch:
        persist = worker_removal._persist_operation

        def crash(cfg, operation):
            if operation["group_control"]["state"] == "superseded":
                raise InterruptedError("after binding commit")
            persist(cfg, operation)

        patch.setattr(worker_removal, "_persist_operation", crash)
        with pytest.raises(InterruptedError):
            worker_removal.abandon_worker_removal(cfg, "experiment", operation_id)

    worker = read_json(group)["group"]["worker_set"]["g1"]
    assert worker["state"] == "draining" and "removal_operation_id" not in worker
    assert active.exists()
    committed_group = read_json(group)
    edited_group = read_json(group)
    edited_group["worker_control"] = {"operation_id": "newer"}
    atomic_replace(group, edited_group)
    with pytest.raises(ValueError, match="receipt"):
        worker_removal.reconcile_worker_removal(cfg, active, "experiment")
    assert active.exists()
    atomic_replace(group, committed_group)
    worker_removal.reconcile_worker_removal(cfg, active, "experiment")
    assert not active.exists()
    archive = locate_operation_path(cfg, "group_control", operation_id)
    assert read_json(archive)["group_control"]["state"] == "superseded"
    assert worker_removal.abandon_worker_removal(cfg, "experiment", operation_id)["state"] == "superseded"
    change_worker(cfg, "experiment", "g1", "resume")
    assert read_json(group)["group"]["worker_set"]["g1"]["state"] == "active"
