"""Writers validate capabilities inside the fence, before any authority mutation."""

from contextlib import contextmanager
from threading import Event, Thread

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.commands.cleanup import clean, reconcile_cleanup_operations
from qqtools.plugins.qexp.commands.group import create_group, group_control
from qqtools.plugins.qexp.runtime import locks
from qqtools.plugins.qexp.runtime.paths import attempt_path, group_path, task_path
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task
from qqtools.plugins.qexp.scheduling.offline_authority import fail_attempt
from tests.helpers.qexp.scheduling import claim_task

pytestmark = pytest.mark.integration


def install_gate(cfg, gate):
    with locks.schema_lock(cfg.shared_root):
        path = cfg.shared_root / "schema" / "version.json"
        value = read_json(path)
        if gate == "required":
            value["schema"]["required_capabilities"].append("future-writer-v1")
        elif gate == "activating":
            value["schema"]["required_capabilities"] = ["task-events-v1", "ranked-queue-activating-v1"]
        else:
            value["schema"]["required_capabilities"] = ["task-events-v1"]
        atomic_replace(path, value)


@pytest.fixture
def cfg(tmp_path):
    return init_shared_root(tmp_path / ".qexp", "writer", runtime_root=tmp_path / "runtime")


@pytest.mark.parametrize("require_narrow", [False, True])
@pytest.mark.parametrize("gate", ["required", "unactivated"])
def test_cached_task_writer_rejects_before_entering_authority_section(cfg, require_narrow, gate):
    task = submit(cfg, ["true"])
    cached = load_task(cfg, task.task_id)
    path = task_path(cfg.shared_root, task.task_id)
    original = path.read_bytes()
    install_gate(cfg, gate)
    has_entered = False
    with pytest.raises(RuntimeError, match="capabilit|narrow writer protocol"):
        with locks.schema_writer_lock(cfg, require_narrow=require_narrow):
            has_entered = True
            save_task(cfg, cached)
    assert not has_entered
    assert path.read_bytes() == original


@pytest.mark.parametrize("gate", ["required", "activating"])
def test_ungrouped_submission_rechecks_after_waiting_for_schema_fence(cfg, monkeypatch, gate):
    entered, resume = Event(), Event()
    original = locks.schema_reader_lock
    outcomes = []

    @contextmanager
    def delayed(*args, **kwargs):
        entered.set()
        assert resume.wait(5)
        with original(*args, **kwargs) as acquired:
            yield acquired

    def writer():
        try:
            outcomes.append(submit(cfg, ["true"]))
        except BaseException as exc:
            outcomes.append(exc)

    monkeypatch.setattr(locks, "schema_reader_lock", delayed)
    thread = Thread(target=writer)
    thread.start()
    try:
        assert entered.wait(5)
        install_gate(cfg, gate)
    finally:
        resume.set()
        thread.join(5)
    assert not thread.is_alive()
    assert len(outcomes) == 1 and isinstance(outcomes[0], RuntimeError), outcomes
    assert ("expected schema 7" if gate == "required" else "fenced") in str(outcomes[0])
    assert not list((cfg.shared_root / "tasks").glob("*.json"))


@pytest.mark.parametrize("gate", ["required", "unactivated"])
def test_group_control_rejects_before_group_truth_mutation(cfg, gate):
    create_group(cfg, "experiment")
    path = group_path(cfg.shared_root, "experiment")
    before = path.read_bytes()
    install_gate(cfg, gate)
    with pytest.raises(RuntimeError, match="capabilit"):
        group_control(cfg, "experiment", "pause")
    assert path.read_bytes() == before


@pytest.mark.parametrize("gate", ["required", "unactivated"])
def test_interrupted_cleanup_with_missing_task_cannot_delete_attempts_after_gate(cfg, monkeypatch, gate):
    from qqtools.plugins.qexp.runtime import cleanup_maintenance as cleanup

    task = submit(cfg, ["true"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    assert fail_attempt(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token, "fixture")
    path = attempt_path(cfg.shared_root, task.task_id, 1)
    before = path.read_bytes()
    original = cleanup.shutil.rmtree

    def interrupt(directory, *args, **kwargs):
        if directory == path.parent:
            raise OSError("interrupted after Task deletion")
        return original(directory, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(cleanup.shutil, "rmtree", interrupt)
        with pytest.raises(OSError, match="interrupted after Task deletion"):
            clean(cfg, task_id=task.task_id)
    assert not task_path(cfg.shared_root, task.task_id).exists()
    assert path.read_bytes() == before
    install_gate(cfg, gate)
    with pytest.raises(RuntimeError, match="capabilit"):
        reconcile_cleanup_operations(cfg)
    assert path.read_bytes() == before


def test_ranked_capability_gate_precedes_terminal_attempt_mutation(cfg):
    task = submit(cfg, ["true"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    path = attempt_path(cfg.shared_root, task.task_id, 1)
    before = path.read_bytes()
    install_gate(cfg, "unactivated")
    with pytest.raises(RuntimeError, match="capabilit"):
        fail_attempt(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token, "rejected")
    assert path.read_bytes() == before
