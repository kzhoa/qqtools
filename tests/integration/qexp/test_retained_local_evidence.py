"""Cleanup and binding retirement for retained local recovery coverage."""

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.agent.context import MachineRuntime, ProjectRemovalBlocked
from qqtools.plugins.qexp.runtime.paths import local_paths
from qqtools.plugins.qexp.runtime.responsibility import responsibility_root
from qqtools.plugins.qexp.runtime.responsibility_cleanup import CLEANUP_FORMAT, CleanupRequest, complete_cleanup
from qqtools.plugins.qexp.runtime.responsibility_store import Conflict, Ledger
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json

pytestmark = pytest.mark.integration


def bridge_evidence(tmp_path):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "old")
    runtime = MachineRuntime(tmp_path / "machine")
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
    target = runtime.project_paths(binding.project_id)["root"]
    target.mkdir(parents=True)
    source = local_paths(cfg.runtime_root)["registrations"] / "task-attempt-1.json"
    value = {
        "process_registration": {
            "protocol_version": 1,
            "task_id": "task",
            "attempt_id": "task-attempt-1",
            "wrapper_pid": 99999991,
            "wrapper_start_time_ticks": 1,
        }
    }
    ledger = Ledger.open_or_create(responsibility_root(target))
    ledger.capture_source(source.stem, {"task_id": "task", "attempt_number": 1}, cfg.runtime_root)
    atomic_replace(local_paths(target)["registrations"] / source.name, value)
    return cfg.runtime_root, target, source, value


@pytest.mark.parametrize("lane", ["cpu_active", "cpu_provisional"])
def test_cpu_reservation_only_binding_cannot_be_removed(tmp_path, lane):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "local")
    runtime = MachineRuntime(tmp_path / "machine")
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
    target = runtime.project_paths(binding.project_id)["root"]
    target.mkdir(parents=True)
    reservation = runtime.paths[lane] / "cpu-pending.json"
    atomic_replace(reservation, {"reservation": {"reservation_id": "cpu-pending", "project_id": binding.project_id}})
    unrelated = runtime.paths[lane] / "cpu-other.json"
    atomic_replace(unrelated, {"reservation": {"reservation_id": "cpu-other", "project_id": "another-project"}})
    disabled = runtime.set_enabled(binding.project_id, False)

    assert runtime.binding_blockers(disabled) == ["reservation:cpu-pending"]
    with pytest.raises(ProjectRemovalBlocked) as exc:
        runtime.remove_binding(disabled.project_id)
    assert exc.value.code == "project_remove_local_evidence"
    assert "reservation:cpu-pending" in exc.value.blockers
    assert runtime.binding_state(disabled) == "draining"
    assert target.exists() and reservation.exists() and unrelated.exists()

    reservation.unlink()
    runtime.remove_binding(disabled.project_id)
    assert unrelated.exists()


def test_cleanup_retires_retained_source_before_target(tmp_path):
    source_root, target, source, _value = bridge_evidence(tmp_path)
    # The released bridge may leave source copies under the retained membership.
    late = local_paths(source_root)["observations"] / source.name
    atomic_replace(
        late, {"exit_observation": {"protocol_version": 1, "attempt_id": "task-attempt-1", "observed_exit_code": 0}}
    )
    ledger = Ledger(responsibility_root(target))
    request = CleanupRequest(
        "task-attempt-1",
        {"task_id": "task", "attempt_number": 1},
        {"format": CLEANUP_FORMAT, "task_id": "task", "attempt_id": "task-attempt-1", "basis": "terminal_attempt"},
    )

    assert not complete_cleanup(ledger, target, request)
    assert not late.exists()
    assert (local_paths(target)["registrations"] / source.name).exists()
    entry = ledger.lookup(request.identity)
    assert entry["cleanup_receipt"] == request.receipt
    assert complete_cleanup(ledger, target, CleanupRequest.from_entry(entry))
    assert not (local_paths(target)["registrations"] / source.name).exists()
    assert ledger.find(request.identity) is None


def test_source_cleanup_barrier_failure_keeps_receipt_and_destination(tmp_path, monkeypatch):
    _source_root, target, source, value = bridge_evidence(tmp_path)
    atomic_replace(source, value)
    ledger = Ledger(responsibility_root(target))
    request = CleanupRequest(
        "task-attempt-1",
        {"task_id": "task", "attempt_number": 1},
        {"format": CLEANUP_FORMAT, "task_id": "task", "attempt_id": "task-attempt-1", "basis": "terminal_attempt"},
    )
    original_sync = ledger.io.sync_directory

    def fail_sync(path, label):
        if path == source.parent:
            raise OSError("source cleanup barrier interrupted")
        return original_sync(path, label)

    with monkeypatch.context() as patch:
        patch.setattr(ledger.io, "sync_directory", fail_sync)
        with pytest.raises(OSError, match="source cleanup barrier interrupted"):
            complete_cleanup(ledger, target, request)
    assert not source.exists()
    assert (local_paths(target)["registrations"] / source.name).exists()
    entry = ledger.lookup(request.identity)
    assert entry["cleanup_receipt"] == request.receipt
    assert complete_cleanup(ledger, target, CleanupRequest.from_entry(entry))
    assert ledger.find(request.identity) is None


def test_source_capture_can_fill_unknown_locator_but_cannot_change_known_identity(tmp_path):
    ledger = Ledger.open_or_create(tmp_path / "members")
    generation = ledger.capture_source("custom", {"task_id": None, "attempt_number": None}, tmp_path / "old")
    resolved = ledger.resolve_locator("custom", {"task_id": "task", "attempt_number": 2})
    assert resolved > generation
    assert ledger.lookup("custom")["legacy_source"] == str(tmp_path / "old")
    assert ledger.capture_source("custom", {"task_id": None, "attempt_number": None}, tmp_path / "old") == resolved
    with pytest.raises(Conflict, match="different identity"):
        ledger.resolve_locator("custom", {"task_id": "another", "attempt_number": 2})
    with pytest.raises(Conflict, match="different legacy"):
        ledger.capture_source("custom", {"task_id": "task", "attempt_number": 2}, tmp_path / "another")
    assert ledger.lookup("custom")["generation"] == resolved


@pytest.mark.parametrize("is_corrupt", [False, True])
def test_binding_removal_cannot_discard_receipt_only_or_unavailable_membership(tmp_path, is_corrupt):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1")
    runtime = MachineRuntime(tmp_path / "machine")
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
    target = runtime.project_paths(binding.project_id)["root"]
    # Membership itself is the remaining owner.
    target.mkdir(parents=True)
    ledger = Ledger.open_or_create(responsibility_root(target))
    identity = "task-attempt-1"
    generation = ledger.publish(identity, {"task_id": "task", "attempt_number": 1})
    receipt = {"format": CLEANUP_FORMAT, "task_id": "task", "attempt_id": identity, "basis": "terminal_attempt"}
    ledger.handoff(identity, generation, cleanup_receipt=receipt)
    if is_corrupt:
        (ledger.root / "marker").write_text("broken")
    disabled = runtime.set_enabled(binding.project_id, False)

    with pytest.raises(ProjectRemovalBlocked) as exc:
        runtime.remove_binding(disabled.project_id)
    assert exc.value.code == "project_remove_local_evidence"
    assert any("recovery_responsibilities" in item for item in exc.value.blockers)

    assert target.exists()
    assert runtime.binding_state(disabled) == "draining"


def test_cleanup_waits_for_a_writer_still_present_in_legacy_source(tmp_path):
    import os

    from qqtools.plugins.qexp.runner import _process_start_time_ticks

    _source_root, target, source, value = bridge_evidence(tmp_path)
    source_value = {
        "process_registration": {
            **value["process_registration"],
            "wrapper_pid": os.getpid(),
            "wrapper_start_time_ticks": _process_start_time_ticks(os.getpid()),
        }
    }
    atomic_replace(source, source_value)
    ledger = Ledger(responsibility_root(target))
    request = CleanupRequest(
        "task-attempt-1",
        {"task_id": "task", "attempt_number": 1},
        {"format": CLEANUP_FORMAT, "task_id": "task", "attempt_id": "task-attempt-1", "basis": "terminal_attempt"},
    )

    assert not complete_cleanup(ledger, target, request)
    assert read_json(source) == source_value
    assert (local_paths(target)["registrations"] / source.name).exists()
    assert ledger.lookup(request.identity)["stage"] == "active"
    assert "cleanup_receipt" not in ledger.lookup(request.identity)


def test_source_attachment_cannot_expand_an_existing_cleanup_receipt(tmp_path):
    ledger = Ledger.open_or_create(tmp_path / "members")
    payload = {"task_id": "task", "attempt_number": 1}
    generation = ledger.publish("attempt", payload)
    receipt = {"format": CLEANUP_FORMAT, "task_id": "task", "attempt_id": "attempt", "basis": "terminal_attempt"}
    generation = ledger.handoff("attempt", generation, cleanup_receipt=receipt)

    with pytest.raises(Conflict, match="cleanup already owns"):
        ledger.capture_source("attempt", payload, tmp_path / "old")

    assert ledger.lookup("attempt")["generation"] == generation
    assert "legacy_source" not in ledger.lookup("attempt")
