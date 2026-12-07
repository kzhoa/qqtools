"""Group service readiness and durable locators."""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path

import pytest

from qqtools.plugins.qexp.commands.task import edit_dependencies, submit
from qqtools.plugins.qexp.runtime.group_discovery import activation, locator
from qqtools.plugins.qexp.runtime.group_discovery.coverage import GroupCoverage
from qqtools.plugins.qexp.runtime.group_discovery.maintenance import GroupMaintenance
from qqtools.plugins.qexp.runtime.group_namespace import group_authority_identity
from qqtools.plugins.qexp.runtime.locks import group_writer_lock
from qqtools.plugins.qexp.runtime.paths import group_path
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from tests.helpers.qexp_discovery import isolated_group

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def activate(cfg) -> dict[str, object]:
    assert activation.is_group_service_active(cfg.shared_root)
    return locator.read_group_service_layout_marker(cfg.shared_root)


def test_layout_precreates_exact_identity_bound_shards(tmp_path):
    cfg = isolated_group(tmp_path, tail=0)
    layout = locator.ensure_group_service_layout(cfg)
    root = cfg.shared_root / "operations/group-service-v1"
    expected = [f"{lane}/{shard:02x}" for lane in locator.LANES for shard in range(256)]
    assert layout == read_json(root / "layout.json")
    assert layout["identity"] == {
        "project_id": group_authority_identity(cfg.shared_root)["project_id"],
        "group_directory_identity": group_authority_identity(cfg.shared_root)["directory_identity"],
    }
    assert layout["lanes"] == ["control", "maintenance", "membership"]
    assert (
        layout["manifest_digest"]
        == hashlib.sha256(json.dumps(expected, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    )
    assert [item.relative_to(root).as_posix() for item in sorted(root.glob("*/*")) if item.is_dir()] == expected


def test_locator_publication_coalesces_with_monotonic_generation(tmp_path):
    cfg = isolated_group(tmp_path, tail=0)
    locator.ensure_group_service_layout(cfg)
    with group_writer_lock(cfg, "experiment"):
        first = locator.publish_group_locator_locked(cfg, "experiment", "membership", "submission_commit")
        second = locator.publish_group_locator_locked(cfg, "experiment", "membership", "submission_finalize")
    assert first["generation"] == 1
    assert second["generation"] == 2
    assert locator.read_group_locator(cfg.shared_root, "experiment", "membership") == second
    assert set(second) == {"version", "identity", "service", "generation", "published_at", "reason"}


def test_generation_fence_preserves_concurrent_publication(tmp_path):
    cfg = isolated_group(tmp_path, tail=0)
    locator.ensure_group_service_layout(cfg)
    with group_writer_lock(cfg, "experiment"):
        observed = locator.publish_group_locator_locked(cfg, "experiment", "control", "task_change")
        newer = locator.publish_group_locator_locked(cfg, "experiment", "control", "group_operation")
        assert not locator.acknowledge_group_locator_locked(
            cfg, "experiment", "control", observed["generation"], retirement_ready=lambda: True
        )
    assert locator.read_group_locator(cfg.shared_root, "experiment", "control") == newer


def test_acknowledgement_requires_authoritative_retirement_proof(tmp_path):
    cfg = isolated_group(tmp_path, tail=0)
    locator.ensure_group_service_layout(cfg)
    with group_writer_lock(cfg, "experiment"):
        record = locator.publish_group_locator_locked(cfg, "experiment", "maintenance", "metadata_cleanup")
        assert not locator.acknowledge_group_locator_locked(
            cfg, "experiment", "maintenance", record["generation"], retirement_ready=lambda: False
        )
        assert locator.acknowledge_group_locator_locked(
            cfg, "experiment", "maintenance", record["generation"], retirement_ready=lambda: True
        )
    assert locator.read_group_locator(cfg.shared_root, "experiment", "maintenance") is None


def test_identity_mismatch_fails_closed_without_replacing_record(tmp_path):
    cfg = isolated_group(tmp_path, tail=0)
    locator.ensure_group_service_layout(cfg)
    path = locator.group_locator_path(cfg.shared_root, "experiment", "membership")
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(
        path,
        {
            "version": 1,
            "identity": {
                "project_id": "wrong",
                "group_directory_identity": {},
                "group": "experiment",
            },
            "service": "membership",
            "generation": 9,
            "published_at": "2026-09-23T00:00:00+00:00",
            "reason": "submission_commit",
        },
    )
    before = path.read_bytes()
    with group_writer_lock(cfg, "experiment"):
        with pytest.raises(RuntimeError, match="identity"):
            locator.publish_group_locator_locked(cfg, "experiment", "membership", "submission_commit")
    assert path.read_bytes() == before


def test_active_locator_traversal_does_not_enumerate_group_history(tmp_path, monkeypatch):
    cfg = isolated_group(tmp_path, tail=0)
    activate(cfg)
    with group_writer_lock(cfg, "experiment"):
        expected = locator.publish_group_locator_locked(cfg, "experiment", "control", "task_change")
    group_root = cfg.shared_root / "groups-v2"
    original = locator.read_directory_entry

    def guarded(path: Path, offset: int):
        assert path != group_root
        assert path != cfg.shared_root / "operations/submissions"
        return original(path, offset)

    monkeypatch.setattr(locator, "read_directory_entry", guarded)
    traversal = locator.GroupLocatorTraversal(cfg.shared_root, "control")
    for _ in range(1024):
        found = traversal.advance()
        if found is not None:
            break
    assert found == expected


@pytest.mark.parametrize("damage", ["missing", "wrong_manifest"])
def test_schema_fence_prevents_fallback_after_activation_record_damage(tmp_path, monkeypatch, damage):
    from qqtools.plugins.qexp.runtime.group_discovery import discovery as service
    from qqtools.plugins.qexp.runtime.group_discovery import probe

    cfg = isolated_group(tmp_path, tail=0)
    record = activate(cfg)
    path = locator.group_service_root(cfg.shared_root) / "layout.json"
    if damage == "missing":
        path.unlink()
    else:
        atomic_replace(path, dict(record, manifest_digest="0" * 64))

    assert not activation.is_group_service_active(cfg.shared_root)
    result = probe.probe_group_service(cfg.shared_root, probe.initial_group_service_probe_state())
    assert result["state"] == "pending" and result["candidate"] is None

    def unavailable(*args, **kwargs):
        raise OSError("unavailable locator")

    monkeypatch.setattr(locator, "publish_group_locator_locked", unavailable)
    with group_writer_lock(cfg, "experiment"), pytest.raises(RuntimeError, match="activation evidence is unavailable"):
        service.publish_group_locator_for_transition(cfg, "experiment", "control", "task_change")


def test_active_metadata_damage_transitions_to_degraded(tmp_path):
    cfg = isolated_group(tmp_path, tail=0)
    activate(cfg)
    (cfg.shared_root / "operations/group-service-v1/layout.json").unlink()
    assert not activation.is_group_service_active(cfg.shared_root)


def test_maintenance_checkpoint_survives_and_acknowledges_exact_generation(tmp_path, monkeypatch):
    from qqtools.plugins.qexp.runtime.group_discovery import maintenance as maintenance_module

    cfg = isolated_group(tmp_path, tail=0)
    activate(cfg)
    with group_writer_lock(cfg, "experiment"):
        observed = locator.publish_group_locator_locked(cfg, "experiment", "maintenance", "metadata_cleanup")
    ticks = iter(range(0, 100_000, 2))
    monkeypatch.setattr(maintenance_module.time, "monotonic", lambda: float(next(ticks)))
    service = GroupMaintenance(cfg.shared_root, "experiment")
    for _ in range(2_000):
        service.advance(locator_generation=observed["generation"])
        if service.acknowledge_if_quiescent(observed["generation"]):
            break
    else:
        raise AssertionError("maintenance quiescence pass did not converge")
    checkpoint = read_json(GroupCoverage(cfg.shared_root, "experiment").directory / "maintenance/quiescence-v1.json")
    assert set(checkpoint) == {"version", "identity", "locator_generation", "pass_id", "next_lane", "lanes"}
    assert checkpoint["locator_generation"] == observed["generation"]
    assert all(lane["state"] == "complete" for lane in checkpoint["lanes"].values())
    assert locator.read_group_locator(cfg.shared_root, "experiment", "maintenance") is None


def test_maintenance_checkpoint_rebuilds_for_new_generation_and_corruption(tmp_path, monkeypatch):
    from qqtools.plugins.qexp.runtime.group_discovery import maintenance as maintenance_module

    cfg = isolated_group(tmp_path, tail=0)
    activate(cfg)
    with group_writer_lock(cfg, "experiment"):
        first = locator.publish_group_locator_locked(cfg, "experiment", "maintenance", "metadata_cleanup")
    ticks = iter(range(0, 100_000, 2))
    monkeypatch.setattr(maintenance_module.time, "monotonic", lambda: float(next(ticks)))
    service = GroupMaintenance(cfg.shared_root, "experiment")
    service.advance(locator_generation=first["generation"])
    path = GroupCoverage(cfg.shared_root, "experiment").directory / "maintenance/quiescence-v1.json"
    first_checkpoint = read_json(path)

    with group_writer_lock(cfg, "experiment"):
        second = locator.publish_group_locator_locked(cfg, "experiment", "maintenance", "metadata_cleanup")
    service.advance(locator_generation=second["generation"])
    second_checkpoint = read_json(path)
    assert second_checkpoint["locator_generation"] == second["generation"]
    assert second_checkpoint["pass_id"] != first_checkpoint["pass_id"]
    assert service.open_descriptor_count == 0

    atomic_replace(path, {"invalid": True})
    restarted = GroupMaintenance(cfg.shared_root, "experiment")
    restarted.advance(locator_generation=second["generation"])
    rebuilt = read_json(path)
    assert rebuilt["locator_generation"] == second["generation"]
    assert set(rebuilt) == {"version", "identity", "locator_generation", "pass_id", "next_lane", "lanes"}


def test_new_membership_generation_rechecks_prior_pending_submission(tmp_path):
    from qqtools.plugins.qexp.runtime.group_discovery.discovery import GroupDiscoveryService

    cfg = isolated_group(tmp_path, tail=0)
    activate(cfg)
    path = group_path(cfg.shared_root, "experiment")
    group = read_json(path)
    group["group"]["pending_submission_commit"] = {"operation_id": uuid.uuid4().hex}
    atomic_replace(path, group)
    service = GroupDiscoveryService(cfg.shared_root, "experiment", locator_generation=1)

    for _ in range(20):
        result = service.advance()
        if result["state"] == "error":
            break
    assert result["state"] == "error"
    assert service._phase == "blocked"

    group = read_json(path)
    group["group"]["pending_submission_commit"] = None
    atomic_replace(path, group)
    service.update_locator_generation(2)
    for _ in range(20):
        result = service.advance()
        if result["state"] == "complete":
            break
    assert result["state"] == "complete"


def test_dependency_edit_publishes_control_locator_before_task_effect(tmp_path):
    cfg = isolated_group(tmp_path, tail=0)
    activate(cfg)
    parent = submit(cfg, ["true"], task_id="parente47100", group="experiment", working_dir=tmp_path)
    child = submit(cfg, ["true"], task_id="chdddc900000", group="experiment", working_dir=tmp_path)

    edit_dependencies(cfg, child.task_id, [parent.task_id], action="add")

    record = locator.read_group_locator(cfg.shared_root, "experiment", "control")
    assert record is not None
    assert record["reason"] == "task_change"
