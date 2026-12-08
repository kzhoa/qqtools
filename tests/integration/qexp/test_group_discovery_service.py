"""Background discovery, post-bootstrap debt, and restart collaboration."""

import os

import pytest

from qqtools.plugins.qexp import submit
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.runtime.group_discovery.coverage import GroupCoverage
from qqtools.plugins.qexp.runtime.group_discovery.discovery import GroupDiscoveryService, publish_submission_debt
from qqtools.plugins.qexp.runtime.group_discovery.driver import ProjectionDriver
from qqtools.plugins.qexp.runtime.paths import submission_path
from qqtools.plugins.qexp.runtime.store import read_json
from qqtools.plugins.qexp.runtime.submission import SubmissionFinalizationError
from tests.helpers.qexp_discovery import isolated_group, set_tail, source_file

pytestmark = pytest.mark.integration


def close(service):
    service.request_close()
    for _ in range(10000):
        if service.is_closed:
            return
        service.advance()
    raise AssertionError("background service retained source resources")


def finish(service):
    for _ in range(20000):
        result = service.advance()
        state = result.get("state") if isinstance(result, dict) else result.state
        if state == "complete":
            return result
    raise AssertionError(f"background service did not converge: {result}")


def test_background_bootstrap_and_restart_do_not_reparse_confirmed_history(tmp_path, monkeypatch):
    cfg = isolated_group(tmp_path, tail=2)
    source_file(
        submission_path(cfg.shared_root, "batch"), operation="batch", tasks=["task-a", "task-b"], sequences=[1, 2]
    )
    publish_submission_debt(cfg.shared_root, "experiment", "batch")
    service = GroupDiscoveryService(cfg.shared_root, "experiment", locator_generation=1)
    try:
        finish(service)
        assert GroupCoverage(cfg.shared_root, "experiment").status().is_complete
    finally:
        close(service)

    scandir = os.scandir

    def guarded(path):
        assert isinstance(path, int) or os.fspath(path) != str(cfg.shared_root / "operations/submissions"), (
            "healthy restart scanned source history"
        )
        return scandir(path)

    def forbidden(*args, **kwargs):
        pytest.fail("healthy restart parsed confirmed history")

    with monkeypatch.context() as guard:
        guard.setattr(os, "scandir", guarded)
        guard.setattr(ProjectionDriver, "advance", forbidden)
        resumed = GroupDiscoveryService(cfg.shared_root, "experiment", locator_generation=1)
        try:
            finish(resumed)
        finally:
            close(resumed)


def test_new_debt_extends_coverage_without_historical_enumeration(tmp_path, monkeypatch):
    cfg = isolated_group(tmp_path, tail=1)
    source_file(submission_path(cfg.shared_root, "first"), operation="first")
    publish_submission_debt(cfg.shared_root, "experiment", "first")
    service = GroupDiscoveryService(cfg.shared_root, "experiment", locator_generation=1)
    try:
        finish(service)
    finally:
        close(service)
    source_file(submission_path(cfg.shared_root, "later"), operation="later", tasks=["task-b"], sequences=[2])
    publish_submission_debt(cfg.shared_root, "experiment", "later")
    set_tail(cfg, 2)
    scandir = os.scandir

    def guarded(path):
        assert isinstance(path, int) or os.fspath(path) != str(cfg.shared_root / "operations/submissions")
        return scandir(path)

    with monkeypatch.context() as guard:
        guard.setattr(os, "scandir", guarded)
        resumed = GroupDiscoveryService(cfg.shared_root, "experiment", locator_generation=1)
        try:
            finish(resumed)
            status = GroupCoverage(cfg.shared_root, "experiment").status()
            assert (status.prefix, status.tail, status.is_complete) == (2, 2, True)
        finally:
            close(resumed)


def test_submission_publishes_debt_before_clearing_group_pending(tmp_path, monkeypatch):
    from qqtools.plugins.qexp.runtime import submission as submission_module

    cfg = isolated_group(tmp_path, tail=0)
    original = submission_module._write_group_record
    saw_finalization = False

    def guarded(config, path, record):
        nonlocal saw_finalization
        if record["group"].get("next_membership_sequence", 1) > 1 and not record["group"].get(
            "pending_submission_commit"
        ):
            debts = list((cfg.shared_root / "operations/group-discovery/active").glob("*/*.json"))
            assert debts, "pending locator disappeared before discoverable coverage debt"
            operation_ids = {read_json(debt).get("operation_id") for debt in debts}
            # The pending finalizer has one currently committed source in this isolated fixture.
            sources = list((cfg.shared_root / "operations/submissions").glob("*.json"))
            assert any(read_json(source)["submission"]["operation_id"] in operation_ids for source in sources)
            saw_finalization = True
        return original(config, path, record)

    monkeypatch.setattr(submission_module, "_write_group_record", guarded)
    task = submit(cfg, ["true"], group="experiment")
    assert task is not None
    assert saw_finalization


def test_directory_eof_with_missing_membership_stays_unavailable(tmp_path):
    cfg = isolated_group(tmp_path, tail=2)
    source_file(submission_path(cfg.shared_root, "later"), operation="later", tasks=["task-b"], sequences=[2])
    service = GroupDiscoveryService(cfg.shared_root, "experiment", locator_generation=1)
    try:
        for _ in range(600):
            service.advance()
        status = GroupCoverage(cfg.shared_root, "experiment").status()
        assert status.prefix == 0
        assert not status.is_complete
    finally:
        close(service)


def test_failed_debt_publication_retains_pending_and_recovery_completes(tmp_path, monkeypatch):
    from qqtools.plugins.qexp.runtime import submission as submission_module
    from qqtools.plugins.qexp.runtime.group_discovery import discovery as service_module
    from qqtools.plugins.qexp.runtime.paths import group_path

    cfg = isolated_group(tmp_path, tail=0)

    def fail(*args, **kwargs):
        raise OSError("debt publication interrupted")

    with monkeypatch.context() as crashing:
        crashing.setattr(service_module, "publish_submission_debt", fail)
        with pytest.raises(SubmissionFinalizationError, match="debt publication interrupted") as failure:
            submit(cfg, ["true"], group="experiment", idempotency_key="crashed-finalizer")
    assert failure.value.idempotency_key == "crashed-finalizer"
    assert isinstance(failure.value.__cause__, OSError)
    group = read_json(group_path(cfg.shared_root, "experiment"))["group"]
    assert group["pending_submission_commit"]
    operation = group["pending_submission_commit"]["operation_id"]
    source = read_json(submission_path(cfg.shared_root, operation))["submission"]
    assert source["state"] == "committed"
    submission_module.finalize_submission_group(cfg, source)
    assert not read_json(group_path(cfg.shared_root, "experiment"))["group"]["pending_submission_commit"]
    service = GroupDiscoveryService(cfg.shared_root, "experiment", locator_generation=1)
    try:
        finish(service)
        assert GroupCoverage(cfg.shared_root, "experiment").status().is_complete
    finally:
        close(service)


def test_preparing_source_revision_does_not_hide_later_commit(tmp_path):
    cfg = isolated_group(tmp_path, tail=0)
    path = submission_path(cfg.shared_root, "changing")
    source_file(path, operation="changing", state="preparing")
    service = GroupDiscoveryService(cfg.shared_root, "experiment", locator_generation=1)
    try:
        finish(service)
    finally:
        close(service)
    replacement = source_file(path.with_suffix(".new"), operation="changing")
    replacement.replace(path)
    publish_submission_debt(cfg.shared_root, "experiment", "changing")
    set_tail(cfg, 1)
    resumed = GroupDiscoveryService(cfg.shared_root, "experiment", locator_generation=1)
    try:
        finish(resumed)
        assert GroupCoverage(cfg.shared_root, "experiment").status().is_complete
    finally:
        close(resumed)


def test_agent_lifecycle_uses_typed_group_service_and_exits_when_idle(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    cfg = isolated_group(tmp_path, tail=1)
    source_file(submission_path(cfg.shared_root, "batch"), operation="batch")
    from qqtools.plugins.qexp.runtime.group_discovery import locator
    from qqtools.plugins.qexp.runtime.locks import group_writer_lock

    publish_submission_debt(cfg.shared_root, "experiment", "batch")
    with group_writer_lock(cfg, "experiment"):
        locator.publish_group_locator_locked(cfg, "experiment", "membership", "submission_commit")
    coverage = GroupCoverage(cfg.shared_root, "experiment")
    assert not coverage.status().is_complete
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1", agent_mode="on_demand")
    runtime.add_binding(cfg.shared_root, cfg.machine_name)
    program = r"""
import sys
from qqtools.plugins.qexp.agent import lifecycle
lifecycle.run_machine_agent_loop(sys.argv[1], loop_interval=0.05, available_gpus=[])
"""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[3] / "src")
    child = subprocess.Popen(
        [sys.executable, "-c", program, str(runtime.root)],
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        _stdout, stderr = child.communicate(timeout=60)
        assert child.returncode == 0, stderr.decode()
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
    stopped = read_json(runtime.paths["agent"] / "status.json")["machine_agent"]
    assert (stopped["state"], stopped["stop_reason"]) == ("stopped", "idle")
    assert coverage.status().is_complete
    assert coverage.read_member(1).task_id == "task-a"
    assert not runtime.paths["pid"].exists()


def test_empty_debt_directory_finishes_bootstrap(tmp_path):
    import hashlib

    cfg = isolated_group(tmp_path, tail=0)
    debt_dir = cfg.shared_root / "operations/group-discovery/active" / hashlib.sha256(b"experiment").hexdigest()
    debt_dir.mkdir(parents=True)
    service = GroupDiscoveryService(cfg.shared_root, "experiment", locator_generation=1)
    try:
        for _ in range(200):
            result = service.advance()
            if result["state"] == "complete":
                break
        assert result["state"] == "complete", result
    finally:
        close(service)


@pytest.mark.qexp_fast_io
@pytest.mark.parametrize(("tail", "damage"), [(64, None), (65, None), (130, None), (130, "missing"), (130, "conflict")])
def test_coverage_after_source_debt_is_exhausted(tmp_path, tail, damage):
    from tests.helpers.qexp_discovery import confirmed_source

    cfg = isolated_group(tmp_path, tail=tail)
    coverage = GroupCoverage(cfg.shared_root, "experiment")
    sequences = list(range(1, tail + 1))
    source = confirmed_source(cfg, coverage, "batch", [f"task-{i}" for i in sequences], sequences)
    while coverage.publish(source, max_members=64).state == "progressed":
        pass
    if damage:
        slot = coverage.directory / "members/65.json"
        if damage == "missing":
            slot.unlink()
        else:
            slot.write_bytes(slot.with_name("64.json").read_bytes())
    service = GroupDiscoveryService(cfg.shared_root, "experiment", locator_generation=1)
    try:
        service.advance()
        for prefix in range(64, tail, 64):
            assert service.advance() == {"state": "progressed", "reason": None, "prefix": prefix, "tail": tail}
            if damage:
                break
        result = service.advance()
        if damage:
            reason = (
                "invalid_member_slot" if damage == "conflict" else "membership_coverage_incomplete_without_source_debt"
            )
            assert result == {"state": "error", "reason": reason, "prefix": 64, "tail": tail}
        else:
            assert result == {"state": "complete", "reason": None, "prefix": tail, "tail": tail}
    finally:
        close(service)
