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


def test_empty_project_has_closed_group_quiescence_proof(tmp_path: Path) -> None:
    from qqtools.plugins.qexp import init_shared_root
    from qqtools.plugins.qexp.runtime.group_discovery.probe import (
        initial_group_service_probe_state,
        probe_group_service,
    )

    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")

    evidence = probe_group_service(cfg.shared_root, initial_group_service_probe_state())

    assert evidence["state"] == "quiescent"
    assert evidence["candidate"] is None
    assert evidence["probe_state"]["mode"] == "locator"


def _advance_until_terminal(cfg, candidate, continuation, *, limit=2_000):
    from qqtools.plugins.qexp.runtime.group_discovery.advance import advance_group_service
    from qqtools.plugins.qexp.runtime.group_discovery.probe import initial_group_service_probe_state

    for _ in range(limit):
        result = advance_group_service(cfg, candidate, continuation, initial_group_service_probe_state())
        continuation = result["continuation"]
        if result["state"] in {"quiescent", "stale", "blocked"}:
            return result
    raise AssertionError(f"Group-service transaction did not converge: {result}")


def test_resume_after_failed_active_source_write(tmp_path, monkeypatch):
    from dataclasses import replace

    from qqtools.plugins.qexp.runtime.group_discovery import discovery
    from qqtools.plugins.qexp.runtime.group_discovery.advance import (
        advance_group_service,
        initial_discovery_continuation,
    )
    from qqtools.plugins.qexp.runtime.group_discovery.probe import initial_group_service_probe_state
    from qqtools.plugins.qexp.runtime.paths import submission_path
    from tests.helpers.qexp_discovery import source_file

    cfg = replace(isolated_group(tmp_path, tail=1), runtime_root=tmp_path / "runtime")
    source_file(submission_path(cfg.shared_root, "batch"), operation="batch")
    discovery.publish_submission_debt(cfg.shared_root, "experiment", "batch")
    with group_writer_lock(cfg, "experiment"):
        record = locator.publish_group_locator_locked(cfg, "experiment", "membership", "submission_commit")
    candidate = {"group": "experiment", "lane": "membership", "generation": record["generation"]}
    original = discovery.atomic_replace

    def fail_active(path, value):
        if path.name == "active-source.json":
            raise OSError("active source unavailable")
        return original(path, value)

    with monkeypatch.context() as fault:
        fault.setattr(discovery, "atomic_replace", fail_active)
        failed = advance_group_service(
            cfg, candidate, initial_discovery_continuation(), initial_group_service_probe_state()
        )
    assert failed["state"] == "blocked"
    assert failed["continuation"]["debt_offset"] == 0
    result = _advance_until_terminal(cfg, candidate, failed["continuation"])
    assert result["state"] == "quiescent"
    assert GroupCoverage(cfg.shared_root, "experiment").status().is_complete


def test_membership_transaction_retires_exact_locator_generation(tmp_path):
    from dataclasses import replace

    from qqtools.plugins.qexp.runtime.group_discovery.advance import initial_discovery_continuation

    cfg = isolated_group(tmp_path, tail=0)
    cfg = replace(cfg, runtime_root=tmp_path / "runtime")
    assert activation.is_group_service_active(cfg.shared_root)
    with group_writer_lock(cfg, "experiment"):
        record = locator.publish_group_locator_locked(cfg, "experiment", "membership", "submission_commit")

    result = _advance_until_terminal(
        cfg,
        {"group": "experiment", "lane": "membership", "generation": record["generation"]},
        initial_discovery_continuation(),
    )

    assert result["state"] == "quiescent"
    assert locator.read_group_locator(cfg.shared_root, "experiment", "membership") is None


def test_control_transaction_carries_cursor_until_exact_retirement(tmp_path):
    from dataclasses import replace

    from qqtools.plugins.qexp.runtime.group_discovery.advance import initial_control_continuation

    cfg = isolated_group(tmp_path, tail=0)
    cfg = replace(cfg, runtime_root=tmp_path / "runtime")
    assert activation.is_group_service_active(cfg.shared_root)
    with group_writer_lock(cfg, "experiment"):
        record = locator.publish_group_locator_locked(cfg, "experiment", "control", "task_change")

    result = _advance_until_terminal(
        cfg,
        {"group": "experiment", "lane": "control", "generation": record["generation"]},
        initial_control_continuation(),
    )

    assert result["state"] == "quiescent"
    assert locator.read_group_locator(cfg.shared_root, "experiment", "control") is None


@pytest.mark.parametrize("size", [20_645, 65_537, 1_048_577])
def test_membership_uses_publication_proof_for_large_creation_submission(tmp_path, size):
    from qqtools.plugins.qexp.runtime.group_discovery.advance import initial_discovery_continuation
    from qqtools.plugins.qexp.runtime.submission_control import publish_submission

    cfg = isolated_group(tmp_path, tail=0)
    publish_submission(cfg, {"submission": {"operation_id": "batch", "state": "committed", "padding": "x" * size}})
    with group_writer_lock(cfg, "experiment"):
        path = group_path(cfg.shared_root, "experiment")
        record = read_json(path)
        record["group"]["creation_operation_id"] = "batch"
        atomic_replace(path, record)
        generation = locator.publish_group_locator_locked(cfg, "experiment", "membership", "submission_finalize")[
            "generation"
        ]
    candidate = {"group": "experiment", "lane": "membership", "generation": generation}
    result = _advance_until_terminal(cfg, candidate, initial_discovery_continuation())
    assert result["state"] == "quiescent"
    assert locator.read_group_locator(cfg.shared_root, "experiment", "membership") is None


def test_membership_rejects_unpublished_creation_even_for_provisional_reader(tmp_path, caplog):
    from qqtools.plugins.qexp.runtime.group_discovery.advance import initial_discovery_continuation
    from qqtools.plugins.qexp.runtime.group_namespace import provisional_group_reader
    from qqtools.plugins.qexp.runtime.paths import submission_path

    cfg = isolated_group(tmp_path, tail=0)
    with group_writer_lock(cfg, "experiment"):
        path = group_path(cfg.shared_root, "experiment")
        record = read_json(path)
        record["group"]["creation_operation_id"] = "batch"
        atomic_replace(path, record)
        generation = locator.publish_group_locator_locked(cfg, "experiment", "membership", "submission_finalize")[
            "generation"
        ]
    candidate = {"group": "experiment", "lane": "membership", "generation": generation}
    source = submission_path(cfg.shared_root, "batch")
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("{")
    with provisional_group_reader():
        result = _advance_until_terminal(cfg, candidate, initial_discovery_continuation())
    assert result["state"] == "blocked"
    assert "GroupPublicationUnavailable" in caplog.text
    assert locator.read_group_locator(cfg.shared_root, "experiment", "membership")["generation"] == generation


def test_blocked_membership_cursor_reaches_healthy_group_without_retiring_bad_locator(tmp_path):
    from qqtools.plugins.qexp.commands.group import create_group
    from qqtools.plugins.qexp.runtime.group_discovery.advance import initial_discovery_continuation
    from qqtools.plugins.qexp.runtime.group_discovery.probe import (
        initial_group_service_probe_state,
        probe_group_service,
    )
    from qqtools.plugins.qexp.runtime.paths import submission_path

    cfg = isolated_group(tmp_path, tail=0)
    create_group(cfg, "other")
    root = cfg.shared_root
    for name in ("experiment", "other"):
        with group_writer_lock(cfg, name):
            locator.publish_group_locator_locked(cfg, name, "membership", "submission_finalize")
    first = probe_group_service(root, initial_group_service_probe_state())
    broken = first["candidate"]
    assert broken["lane"] == "membership"
    with group_writer_lock(cfg, broken["group"]):
        path = group_path(root, broken["group"])
        record = read_json(path)
        record["group"]["creation_operation_id"] = "broken"
        atomic_replace(path, record)
        source = submission_path(root, "broken")
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("{")
    assert _advance_until_terminal(cfg, broken, initial_discovery_continuation())["state"] == "blocked"
    second = probe_group_service(root, first["probe_state"])["candidate"]
    assert second["group"] != broken["group"]
    assert _advance_until_terminal(cfg, second, initial_discovery_continuation())["state"] == "quiescent"
    assert probe_group_service(root, initial_group_service_probe_state())["candidate"] == broken


def test_membership_retirement_distinguishes_lock_contention_from_replacement(tmp_path):
    from qqtools.plugins.qexp.runtime.group_discovery.discovery import GroupDiscoveryService

    cfg = isolated_group(tmp_path, tail=0)
    root = cfg.shared_root
    with group_writer_lock(cfg, "experiment"):
        observed = locator.publish_group_locator_locked(cfg, "experiment", "membership", "submission_finalize")
    service = GroupDiscoveryService(root, "experiment", locator_generation=observed["generation"])
    assert service.advance()["state"] == "waiting"
    assert service.advance()["state"] == "complete"
    with group_writer_lock(cfg, "experiment"):
        result = service.retire_membership()
        assert (result.state, result.reason) == ("blocked", "group_lock_busy")
        replacement = locator.publish_group_locator_locked(cfg, "experiment", "membership", "submission_finalize")
    assert service.retire_membership().state == "stale"
    assert locator.read_group_locator(root, "experiment", "membership") == replacement


def test_busy_membership_publication_yields_after_one_attempt(tmp_path, monkeypatch):
    from qqtools.plugins.qexp.runtime.group_discovery import discovery
    from qqtools.plugins.qexp.runtime.group_discovery.advance import initial_discovery_continuation
    from qqtools.plugins.qexp.runtime.group_discovery.coverage import PublicationStep
    from qqtools.plugins.qexp.runtime.paths import submission_path
    from tests.helpers.qexp_discovery import source_file

    cfg = isolated_group(tmp_path, tail=1)
    source_file(submission_path(cfg.shared_root, "batch"), operation="batch")
    discovery.publish_submission_debt(cfg.shared_root, "experiment", "batch")
    with group_writer_lock(cfg, "experiment"):
        record = locator.publish_group_locator_locked(cfg, "experiment", "membership", "submission_commit")
    candidate = {"group": "experiment", "lane": "membership", "generation": record["generation"]}
    attempts = 0

    def busy(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        return PublicationStep("waiting", 0, "busy")

    with monkeypatch.context() as fault:
        fault.setattr(GroupCoverage, "publish", busy)
        result = _advance_until_terminal(cfg, candidate, initial_discovery_continuation())
    assert attempts == 1 and result["state"] == "blocked"
    assert _advance_until_terminal(cfg, candidate, result["continuation"])["state"] == "quiescent"
