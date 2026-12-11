"""A durable cancellation barrier fences claims and fresh launch authorization."""

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.commands import group as group_commands
from qqtools.plugins.qexp.commands.group import create_group, group_control
from qqtools.plugins.qexp.commands.task import retry
from qqtools.plugins.qexp.runtime.operation_store import locate_operation_path
from qqtools.plugins.qexp.runtime.paths import group_path
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.tasks import load_task
from qqtools.plugins.qexp.scheduling.offline_authority import fail_attempt, resume_starting_attempt
from tests.helpers.qexp.scheduling import authorize_launch, claim_task
from tests.helpers.qexp_discovery import discover_group, finish_group_cancel

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def setup_task(tmp_path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    create_group(cfg, "exp")
    return cfg, submit(cfg, ["true"], group="exp")


def publish_barrier(cfg, monkeypatch, *, terminate=False):
    original_write = group_commands.write_active_operation

    def interrupted(cfg, kind, operation_id, value, *, checkpoint=False):
        path = original_write(cfg, kind, operation_id, value, checkpoint=checkpoint)
        if kind == "group_control" and value["group_control"]["state"] == "converging":
            raise OSError("cancel creator interrupted before first member")
        return path

    with monkeypatch.context() as patch:
        patch.setattr(group_commands, "write_active_operation", interrupted)
        with pytest.raises(OSError, match="creator interrupted"):
            group_control(cfg, "exp", "cancel", terminate_running=terminate)
    return read_json(group_path(cfg.shared_root, "exp"))["cancellation_operation"]["operation_id"]


def test_barrier_blocks_claim_but_not_members_added_after_watermark(tmp_path, monkeypatch):
    cfg, task = setup_task(tmp_path)
    publish_barrier(cfg, monkeypatch)
    assert claim_task(cfg, task.task_id, [0]) is None
    assert load_task(cfg, task.task_id).state["projection"] == "queued"
    later = submit(cfg, ["true"], group="exp")
    assert claim_task(cfg, later.task_id, [0]) is not None


@pytest.mark.parametrize("resume", [False, True])
def test_barrier_blocks_previously_claimed_but_unauthorized_launch(tmp_path, monkeypatch, resume):
    cfg, task = setup_task(tmp_path)
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    publish_barrier(cfg, monkeypatch)
    if resume:
        assert resume_starting_attempt(cfg, task.task_id) is None
    else:
        assert not authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    assert load_task(cfg, task.task_id).state["projection"] == "cancelled"


@pytest.mark.parametrize("terminate", [False, True])
def test_committed_launch_obeys_running_cancellation_semantics(tmp_path, monkeypatch, terminate):
    cfg, task = setup_task(tmp_path)
    attempt = claim_task(cfg, task.task_id, [0])
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    launch_id = load_task(cfg, task.task_id).claim_control["active_claim"]["launch_id"]
    publish_barrier(cfg, monkeypatch, terminate=terminate)
    resumed = resume_starting_attempt(cfg, task.task_id)
    if terminate:
        assert resumed is None
        assert load_task(cfg, task.task_id).state["projection"] == "cancelled"
    else:
        assert resumed is not None
        assert resumed.authorization["launch_id"] == launch_id


def test_default_cancel_request_does_not_revoke_committed_launch(tmp_path):
    cfg, task = setup_task(tmp_path)
    attempt = claim_task(cfg, task.task_id, [0])
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    launch_id = load_task(cfg, task.task_id).claim_control["active_claim"]["launch_id"]
    discover_group(cfg, "exp")
    operation = group_control(cfg, "exp", "cancel")["cancellation_operation"]
    finish_group_cancel(cfg, "exp", operation["operation_id"])
    resumed = resume_starting_attempt(cfg, task.task_id)
    assert resumed is not None
    assert resumed.authorization["launch_id"] == launch_id


def test_completed_cancel_does_not_prohibit_independent_retry(tmp_path):
    cfg, task = setup_task(tmp_path)
    attempt = claim_task(cfg, task.task_id, [0])
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    assert fail_attempt(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token, "failure")
    discover_group(cfg, "exp")
    operation = group_control(cfg, "exp", "cancel")["cancellation_operation"]
    finish_group_cancel(cfg, "exp", operation["operation_id"])
    retry(cfg, task.task_id)
    assert claim_task(cfg, task.task_id, [0]) is not None


def test_missing_operation_does_not_silently_disable_a_barrier(tmp_path, monkeypatch):
    cfg, task = setup_task(tmp_path)
    operation_id = publish_barrier(cfg, monkeypatch)
    locate_operation_path(cfg, "group_control", operation_id).unlink()
    assert claim_task(cfg, task.task_id, [0]) is None


@pytest.mark.parametrize("damage", ["non_object", "invalid_state"])
def test_malformed_operation_fails_closed_without_crashing_claim(tmp_path, monkeypatch, damage):
    cfg, task = setup_task(tmp_path)
    operation_id = publish_barrier(cfg, monkeypatch)
    path = locate_operation_path(cfg, "group_control", operation_id)
    if damage == "non_object":
        path.write_text("[]")
    else:
        record = read_json(path)
        record["group_control"]["state"] = []
        atomic_replace(path, record)
    assert claim_task(cfg, task.task_id, [0]) is None


def test_pause_after_committed_authorization_preserves_original_launch(tmp_path):
    cfg, task = setup_task(tmp_path)
    attempt = claim_task(cfg, task.task_id, [0])
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    launch_id = load_task(cfg, task.task_id).claim_control["active_claim"]["launch_id"]
    group_control(cfg, "exp", "pause")
    resumed = resume_starting_attempt(cfg, task.task_id)
    assert resumed is not None
    assert resumed.authorization["launch_id"] == launch_id


@pytest.mark.parametrize("cleanup_timing", ["before_cancel", "during_cancel"])
def test_group_cancel_preserves_cleanup_membership_boundary(tmp_path, monkeypatch, cleanup_timing: str):
    from qqtools.plugins.qexp.commands import cleanup as cleanup_commands
    from qqtools.plugins.qexp.commands import task as task_commands
    from qqtools.plugins.qexp.commands.group import reconcile_group_cancel_operations
    from qqtools.plugins.qexp.runtime.operation_store import active_operation_path, archived_operation_path
    from qqtools.plugins.qexp.runtime.paths import submission_path, task_path

    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    create_group(cfg, "exp")

    old = submit(cfg, ["echo", "old"], group="exp")
    old_submission_id = old.submission_operation_id
    assert old_submission_id is not None
    assert old.group_membership_sequence == 1
    task_commands.cancel(cfg, old.task_id, terminate_running=False)
    keep = submit(cfg, ["echo", "keep"], group="exp")
    assert keep.group_membership_sequence == 2

    with monkeypatch.context() as patch:
        patch.setattr(cleanup_commands, "_finalize_cleanup_if_ready", lambda *_args: [])
        cleanup_commands.clean(cfg, task_id=old.task_id, reservation_runtime_root=cfg.runtime_root)

    old_path = task_path(cfg.shared_root, old.task_id)
    cleanup_path = locate_operation_path(cfg, "cleanup", old.task_id)
    cleanup = read_json(cleanup_path)["cleanup"]
    assert old_path.exists()
    assert cleanup["state"] == "waiting_ack"
    assert cleanup["required_machines"] == ["g1"]
    assert cleanup["acknowledgements"]["g1"]["acknowledged_at"]
    assert isinstance(cleanup["acknowledgements"]["g1"]["removed"], list)
    assert cleanup["pending_machines"] == []

    if cleanup_timing == "before_cancel":
        cleanup_commands.reconcile_cleanup_operations(cfg, reservation_runtime_root=cfg.runtime_root)
        assert not old_path.exists()
        group = group_control(cfg, "exp", "cancel")
        operation_id = group["cancellation_operation"]["operation_id"]
    else:
        original_write = group_commands.write_active_operation

        def fail_before_first_task(cfg_, kind, operation_id_, value, *, checkpoint=False):
            result = original_write(cfg_, kind, operation_id_, value, checkpoint=checkpoint)
            if kind == "group_control" and value["group_control"]["state"] == "converging":
                raise OSError("interrupted before first Group member")
            return result

        with monkeypatch.context() as patch:
            patch.setattr(group_commands, "write_active_operation", fail_before_first_task)
            with pytest.raises(OSError, match="interrupted before first Group member"):
                group_control(cfg, "exp", "cancel")

        group_snapshot = read_json(group_path(cfg.shared_root, "exp"))
        cancellation_snapshot = group_snapshot["cancellation_operation"]
        operation_id = cancellation_snapshot["operation_id"]
        assert cancellation_snapshot["membership_high_watermark"] == 2
        assert any(
            barrier["operation_id"] == operation_id and barrier["membership_high_watermark"] == 2
            for barrier in group_snapshot["group"]["cancellation_barriers"]
        )
        control_path = locate_operation_path(cfg, "group_control", operation_id)
        control = read_json(control_path)["group_control"]
        assert control["state"] == "converging"
        assert control["membership_high_watermark"] == 2
        assert old_path.exists()

        cleanup_commands.reconcile_cleanup_operations(cfg, reservation_runtime_root=cfg.runtime_root)
        assert not old_path.exists()
        outstanding = read_json(locate_operation_path(cfg, "group_control", operation_id))["group_control"]
        assert outstanding["state"] == "converging"

    discover_group(cfg, "exp")
    finish_group_cancel(cfg, "exp", operation_id)

    cleanup_archive = archived_operation_path(cfg, "cleanup", old.task_id)
    assert cleanup_archive.is_file()
    assert not cleanup_archive.is_symlink()
    assert not active_operation_path(cfg, "cleanup", old.task_id).exists()
    cleanup_record = read_json(cleanup_archive)
    cleanup = cleanup_record["cleanup"]
    assert cleanup["state"] == "completed"
    assert cleanup["task_id"] == old.task_id
    assert cleanup["group_name"] == "exp"
    assert cleanup["submission_operation_id"] == old_submission_id
    assert cleanup["terminal_state"] == "cancelled"
    assert not old_path.exists()

    submission = read_json(submission_path(cfg.shared_root, old_submission_id))["submission"]
    assert submission["state"] == "committed"
    assert submission["target_group"] == "exp"
    assert submission["resolved_context"]["task_ids"] == [old.task_id]
    assert submission["commit_plan"]["group_membership_sequences"] == [1]

    keep_record = read_json(task_path(cfg.shared_root, keep.task_id))["task"]
    assert keep_record["state"]["projection"] == "cancelled"

    control_record = read_json(locate_operation_path(cfg, "group_control", operation_id))
    control = control_record["group_control"]
    assert control["state"] == "completed"
    assert control["membership_high_watermark"] == 2
    assert control["progress"]["target_tasks"] == 1
    assert control["pending_machine_acknowledgements"] == {}

    assert cleanup_commands.reconcile_cleanup_operations(cfg, reservation_runtime_root=cfg.runtime_root) == []
    assert reconcile_group_cancel_operations(cfg) == []
    assert read_json(locate_operation_path(cfg, "cleanup", old.task_id)) == cleanup_record
    assert read_json(locate_operation_path(cfg, "group_control", operation_id)) == control_record
    assert not old_path.exists()
    assert read_json(task_path(cfg.shared_root, keep.task_id))["task"]["state"]["projection"] == "cancelled"


@pytest.mark.parametrize("terminate_running", [False, True])
def test_group_cancel_rechecks_retried_failed_task_after_interruption(
    tmp_path, monkeypatch: pytest.MonkeyPatch, terminate_running: bool
) -> None:
    from qqtools.plugins.qexp.commands.group import reconcile_group_cancel_operations
    from qqtools.plugins.qexp.runtime import group_cancellation
    from qqtools.plugins.qexp.runtime.operation_store import active_operation_path, archived_operation_path
    from qqtools.plugins.qexp.runtime.paths import attempt_path
    from qqtools.plugins.qexp.runtime.records import AttemptRecord
    from qqtools.plugins.qexp.runtime.resources.reservations import reserved_gpu_ids

    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    create_group(cfg, "exp")
    original = submit(cfg, ["true"], group="exp")
    assert original.group_membership_sequence == 1
    original_identity = (original.task_id, original.submission_operation_id)

    attempt = claim_task(cfg, original.task_id, [0])
    assert attempt is not None
    assert authorize_launch(cfg, original.task_id, attempt.attempt_id, attempt.current_fencing_token)
    assert fail_attempt(cfg, original.task_id, attempt.attempt_id, attempt.current_fencing_token, "test_failure")
    original_attempt_path = attempt_path(cfg.shared_root, original.task_id, attempt.attempt_number)
    original_attempt = AttemptRecord.from_dict(read_json(original_attempt_path))
    assert original_attempt.phase == "failed"
    discover_group(cfg, "exp")

    visited: list[tuple[str, int | None]] = []
    real_apply = group_cancellation._apply_group_cancel_locked

    def interrupt_after_terminal_visit(cfg_arg, task_arg, control_arg):
        progress_key, terminal = real_apply(cfg_arg, task_arg, control_arg)
        assert task_arg.task_id == original.task_id
        assert task_arg.group_membership_sequence == original.group_membership_sequence
        assert progress_key == "already_terminal"
        assert terminal is None
        visited.append((task_arg.task_id, task_arg.group_membership_sequence))
        raise OSError("after terminal visit")

    with monkeypatch.context() as patch:
        patch.setattr(group_cancellation, "_apply_group_cancel_locked", interrupt_after_terminal_visit)
        with pytest.raises(OSError, match="after terminal visit"):
            group_control(cfg, "exp", "cancel", terminate_running=terminate_running)

    assert visited == [(original.task_id, 1)]
    operation_id = read_json(group_path(cfg.shared_root, "exp"))["cancellation_operation"]["operation_id"]
    active_path = active_operation_path(cfg, "group_control", operation_id)
    interrupted = read_json(active_path)["group_control"]
    assert interrupted["state"] == "converging"
    assert interrupted["membership_high_watermark"] == 1

    retried = retry(cfg, original.task_id)
    assert retried.state["projection"] == "queued"
    assert (retried.task_id, retried.submission_operation_id) == original_identity
    assert retried.group_membership_sequence == 1
    assert retried.attempt_control["current_attempt_id"] is None
    assert AttemptRecord.from_dict(read_json(original_attempt_path)) == original_attempt

    later = submit(cfg, ["true"], group="exp")
    assert later.group_membership_sequence == 2
    later_before_reconcile = load_task(cfg, later.task_id).to_dict()

    discover_group(cfg, "exp")
    finish_group_cancel(cfg, "exp", operation_id)
    operation_archive = archived_operation_path(cfg, "group_control", operation_id)
    completed_record = read_json(operation_archive)
    completed = completed_record["group_control"]
    cancelled = load_task(cfg, original.task_id)
    assert cancelled.state["projection"] == "cancelled"
    assert cancelled.control["cancellation_operation_id"] == operation_id
    assert cancelled.control["terminate_running"] is terminate_running
    assert load_task(cfg, later.task_id).state["projection"] == "queued"
    assert load_task(cfg, later.task_id).to_dict() == later_before_reconcile
    assert not active_path.exists()
    assert completed["state"] == "completed"
    assert completed["membership_high_watermark"] == 1
    assert completed["progress"]["target_tasks"] == 1
    assert completed["pending_machine_acknowledgements"] == {}
    assert cancelled.claim_control["active_claim"] is None
    assert reserved_gpu_ids(cfg.runtime_root) == set()
    assert sorted(original_attempt_path.parent.glob("*.json")) == [original_attempt_path]
    assert AttemptRecord.from_dict(read_json(original_attempt_path)) == original_attempt

    cancelled_before_repeat = cancelled.to_dict()
    assert reconcile_group_cancel_operations(cfg) == []
    assert load_task(cfg, original.task_id).to_dict() == cancelled_before_repeat
    assert load_task(cfg, later.task_id).to_dict() == later_before_reconcile
    assert read_json(operation_archive) == completed_record
    assert AttemptRecord.from_dict(read_json(original_attempt_path)) == original_attempt
