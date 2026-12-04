from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import pytest

from qqtools.plugins.qexp import batch_submit, init_shared_root
from qqtools.plugins.qexp.commands import task as task_commands
from qqtools.plugins.qexp.commands.group import change_worker, create_group, group_control
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.runtime import submission as submission_runtime
from qqtools.plugins.qexp.runtime import submission_plan
from qqtools.plugins.qexp.runtime.paths import group_path, submission_path, task_path
from qqtools.plugins.qexp.runtime.ready.primary_candidates import candidate_path, route_key
from qqtools.plugins.qexp.runtime.ready.routes import reference_for_generation
from qqtools.plugins.qexp.runtime.store import read_json
from qqtools.plugins.qexp.runtime.submission import SubmissionFinalizationError, advance_submission_cleanup_step
from qqtools.plugins.qexp.runtime.tasks import load_task
from tests.helpers.qexp_discovery import discover_group, finish_group_cancel

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def _manifest(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "runs.yaml"
    path.write_text(body, encoding="utf-8")
    return path


def _existing_group(cfg: RootConfig, name: str = "exp") -> None:
    create_group(cfg, name)


def test_nested_task_private_overrides_spillover_defaults(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    _existing_group(cfg)
    manifest = _manifest(
        tmp_path,
        """
defaults:
  placement:
    sharing:
      mode: spillover
      fallback_machines: group
      offer:
        after_seconds: 600
tasks:
  - name: private-control
    placement:
      sharing:
        mode: private
    command: [echo, ok]
""",
    )

    task = batch_submit(cfg, manifest, group="exp")[0]

    assert task.placement_policy["sharing_mode"] == "private"
    assert task.placement_policy["fallback_constraint"] == "group"
    assert task.placement_policy["offer_after_seconds"] is None
    assert task.placement_runtime["offer_eligible_at"] is None


def test_manifest_normalizes_primary_and_borrow_workers(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    manifest = _manifest(
        tmp_path,
        """
group:
  workers:
    primary:
      g1: 1
    borrow:
      g2: 2
      g3: null
tasks:
  - command: [echo, ok]
""",
    )

    batch_submit(cfg, manifest, group="exp")
    group = read_json(group_path(cfg.shared_root, "exp"))["group"]["worker_set"]

    assert group == {
        "g1": {
            "state": "active",
            "scheduling_role": "primary",
            "gpu_limit_gpus": 1,
            "state_epoch": 1,
            "added_at": group["g1"]["added_at"],
            "added_by_operation": group["g1"]["added_by_operation"],
            "drain_requested_at": None,
            "remove_requested_at": None,
            "terminate_running": False,
        },
        "g2": {
            "state": "active",
            "scheduling_role": "borrow",
            "gpu_limit_gpus": 2,
            "state_epoch": 1,
            "added_at": group["g2"]["added_at"],
            "added_by_operation": group["g2"]["added_by_operation"],
            "drain_requested_at": None,
            "remove_requested_at": None,
            "terminate_running": False,
        },
        "g3": {
            "state": "active",
            "scheduling_role": "borrow",
            "gpu_limit_gpus": None,
            "state_epoch": 1,
            "added_at": group["g3"]["added_at"],
            "added_by_operation": group["g3"]["added_by_operation"],
            "drain_requested_at": None,
            "remove_requested_at": None,
            "terminate_running": False,
        },
    }


def test_submission_rejects_obsolete_worker_limit_field():
    with pytest.raises(ValueError, match="obsolete borrow_limit_gpus"):
        submission_plan._worker_additions(
            {
                "gpu-1": {
                    "scheduling_role": "borrow",
                    "borrow_limit_gpus": 2,
                }
            }
        )


def test_manifest_rejects_duplicate_yaml_machine_keys(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    manifest = _manifest(
        tmp_path,
        """
group:
  workers:
    borrow:
      gpu-1: 1
      gpu-1: 4
tasks:
  - command: [echo, ok]
""",
    )

    with pytest.raises(ValueError, match=r"duplicate key 'gpu-1'"):
        batch_submit(cfg, manifest, group="exp")
    assert not group_path(cfg.shared_root, "exp").exists()


def test_manifest_preserves_yaml_anchor_and_merge_defaults(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    _existing_group(cfg)
    manifest = _manifest(
        tmp_path,
        """
defaults: &defaults
  requested_gpus: 2
  working_directory: /tmp/qexp-defaults
tasks:
  - <<: *defaults
    command: [echo, ok]
""",
    )

    task = batch_submit(cfg, manifest, group="exp")[0]

    assert task.spec.requested_gpus == 2
    assert task.spec.working_directory == "/tmp/qexp-defaults"


def test_manifest_rejects_duplicate_yaml_merge_keys(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    manifest = _manifest(
        tmp_path,
        """
group:
  workers:
    borrow:
      <<: &low {gpu-1: 1}
      <<: &high {gpu-1: 4}
tasks:
  - command: [echo, ok]
""",
    )

    with pytest.raises(ValueError, match=r"duplicate key '<<'"):
        batch_submit(cfg, manifest, group="exp")
    assert not group_path(cfg.shared_root, "exp").exists()


@pytest.mark.parametrize(
    "workers",
    [
        "primary: [g1]\n  borrow: [g1]",
        "primary: [g1, g1]",
        "primary: [g1]\n  borrow:\n    g2: 0",
        "primary: [g1]\n  borrow:\n    g2: nope",
    ],
)
def test_manifest_rejects_invalid_worker_pool_before_group_creation(tmp_path: Path, workers: str):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    manifest = _manifest(
        tmp_path,
        f"""
group:
  workers:
    {workers}
tasks:
  - command: [echo, ok]
""",
    )

    with pytest.raises(ValueError):
        batch_submit(cfg, manifest, group="exp")
    assert not group_path(cfg.shared_root, "exp").exists()


def test_tasks_can_use_different_nested_placement_in_one_group(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    init_shared_root(cfg.shared_root, "g2", runtime_root=tmp_path / "g2-rt")
    init_shared_root(cfg.shared_root, "g3", runtime_root=tmp_path / "g3-rt")
    _existing_group(cfg)
    manifest = _manifest(
        tmp_path,
        """
group:
  workers: [g2, g3]
defaults:
  placement:
    home_machine: g2
    sharing:
      mode: spillover
      fallback_machines: group
tasks:
  - name: shared
    command: [echo, shared]
  - name: private
    placement:
      home_machine: current
      sharing:
        mode: private
    command: [echo, private]
  - name: constrained
    placement:
      sharing:
        fallback_machines: [g3]
    command: [echo, constrained]
""",
    )

    shared, private, constrained = batch_submit(cfg, manifest, group="exp")

    assert shared.placement_policy["home_machine"] == "g2"
    assert shared.placement_policy["sharing_mode"] == "spillover"
    assert private.placement_policy["home_machine"] == "g1"
    assert private.placement_policy["sharing_mode"] == "private"
    assert constrained.placement_policy["home_machine"] == "g2"
    assert constrained.placement_policy["fallback_constraint"] == ["g3"]
    group = read_json(group_path(cfg.shared_root, "exp"))
    assert set(group["group"]["worker_set"]) == {"g1", "g2", "g3"}


def test_current_home_and_generated_task_ids_are_frozen_for_idempotency(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "g1")
    _existing_group(cfg)
    manifest = _manifest(
        tmp_path,
        """
tasks:
  - placement:
      home_machine: current
    command: [echo, ok]
""",
    )

    first = batch_submit(cfg, manifest, group="exp", idempotency_key="same")[0]
    other = RootConfig(cfg.shared_root, cfg.project_root, "g2", tmp_path / "g2")
    second = batch_submit(other, manifest, group="exp", idempotency_key="same")[0]

    assert second.task_id == first.task_id
    assert second.placement_policy["home_machine"] == "g1"


def test_group_workers_allow_new_home_and_are_recorded_in_resolved_context(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    init_shared_root(cfg.shared_root, "g2", runtime_root=tmp_path / "g2-rt")
    _existing_group(cfg)
    manifest = _manifest(
        tmp_path,
        """
group:
  workers: [g2]
tasks:
  - placement:
      home_machine: g2
    command: [echo, ok]
""",
    )

    task = batch_submit(cfg, manifest, group="exp", idempotency_key="workers")[0]
    operation = read_json(submission_path(cfg.shared_root, task.submission_operation_id))

    assert task.placement_policy["home_machine"] == "g2"
    assert operation["submission"]["resolved_context"]["worker_set_additions"] == {
        "g2": {"scheduling_role": "primary", "gpu_limit_gpus": None}
    }
    assert operation["submission"]["resolved_context"]["planned_worker_set"] == ["g1", "g2"]


def test_worker_set_epoch_changes_only_when_a_worker_is_added(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    _existing_group(cfg)
    first = _manifest(tmp_path, "tasks:\n  - command: [echo, one]\n")

    batch_submit(cfg, first, group="exp")
    group = read_json(group_path(cfg.shared_root, "exp"))
    assert group["group"]["worker_set_epoch"] == 0
    assert group["group"]["worker_set"]["g1"]["state_epoch"] == 0

    second = _manifest(tmp_path, "tasks:\n  - command: [echo, two]\n")
    batch_submit(cfg, second, group="exp")
    group = read_json(group_path(cfg.shared_root, "exp"))
    assert group["group"]["worker_set_epoch"] == 0


def test_rejects_unknown_manifest_fields_with_yaml_path(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    manifest = _manifest(
        tmp_path,
        """
defaults:
  placement:
    workers: [g2]
tasks:
  - command: [echo, ok]
""",
    )

    with pytest.raises(ValueError, match=r"defaults\.placement\.workers is not allowed"):
        batch_submit(cfg, manifest, group="exp")


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("workers: [g2]\ntasks:\n  - command: [echo, ok]\n", r"root\.workers is not allowed"),
        ("group:\n  workers: [g2]\ntasks:\n  - command: [echo, ok]\n", r"workers.*Group"),
        ("tasks: {}\n", r"tasks must be a non-empty list"),
        ("tasks:\n  - placement: []\n    command: [echo, ok]\n", r"tasks\[0\]\.placement must be a mapping"),
    ],
)
def test_manifest_allow_list_and_type_errors(tmp_path: Path, body: str, message: str):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    with pytest.raises(ValueError, match=message):
        batch_submit(cfg, _manifest(tmp_path, body), group=None)


def test_manifest_group_name_is_used_and_cli_group_overrides_it(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    manifest = _manifest(
        tmp_path,
        "group:\n  name: from-file\ntasks:\n  - command: [echo, ok]\n",
    )

    from_file = batch_submit(cfg, manifest, idempotency_key="from-file")
    from_cli = batch_submit(cfg, manifest, group="from-cli", idempotency_key="from-cli")

    assert from_file[0].group_name == "from-file"
    assert from_cli[0].group_name == "from-cli"


def test_flat_task_fields_work_with_deprecation_warning(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    _existing_group(cfg)
    manifest = _manifest(
        tmp_path,
        """
tasks:
  - name: legacy
    sharing_mode: spillover
    fallback_machines: group
    offer_after_seconds: null
    command: [echo, ok]
""",
    )

    with pytest.warns(FutureWarning, match="deprecated flat placement fields"):
        task = batch_submit(cfg, manifest, group="exp")[0]

    assert task.placement_policy["sharing_mode"] == "spillover"


def test_rejects_flat_and_nested_duplicate_semantic_fields(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    manifest = _manifest(
        tmp_path,
        """
tasks:
  - sharing_mode: spillover
    placement:
      sharing:
        mode: spillover
    command: [echo, ok]
""",
    )

    with pytest.raises(ValueError, match=r"tasks\[0\] declares placement\.sharing\.mode and sharing_mode"):
        batch_submit(cfg, manifest, group="exp")


def test_rejects_task_private_with_task_level_fallback_or_offer(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    manifest = _manifest(
        tmp_path,
        """
tasks:
  - placement:
      sharing:
        mode: private
        fallback_machines: group
    command: [echo, ok]
""",
    )

    with pytest.raises(ValueError, match=r"tasks\[0\] declares private sharing with fallback or offer"):
        batch_submit(cfg, manifest, group="exp")


def test_rejects_defaults_private_with_fallback_or_offer(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    manifest = _manifest(
        tmp_path,
        """
defaults:
  placement:
    sharing:
      mode: private
      fallback_machines: group
tasks:
  - command: [echo, ok]
""",
    )

    with pytest.raises(ValueError, match="defaults.placement declares private sharing with fallback or offer"):
        batch_submit(cfg, manifest, group="exp")


def test_failed_submission_removes_operation_owned_group(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    init_shared_root(cfg.shared_root, "g2", runtime_root=tmp_path / "g2-rt")
    manifest = _manifest(
        tmp_path,
        """
group:
  workers: [g2]
tasks:
  - placement:
      home_machine: g2
    command: [echo, ok]
""",
    )

    def fail_after_prepare(operation_id: str, key: str) -> None:
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        batch_submit(cfg, manifest, group="exp", on_prepared=fail_after_prepare)

    assert not group_path(cfg.shared_root, "exp").exists()
    assert not list((cfg.shared_root / "tasks").glob("*.json"))


def test_failed_operation_commit_removes_operation_owned_group(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    init_shared_root(cfg.shared_root, "g2", runtime_root=tmp_path / "g2-rt")
    manifest = _manifest(
        tmp_path,
        """
group:
  workers: [g2]
tasks:
  - placement:
      home_machine: g2
    command: [echo, ok]
""",
    )
    original_atomic_replace = submission_runtime.atomic_replace

    def fail_committed_submission_write(path: Path, value: dict) -> None:
        submission = value.get("submission")
        if submission and submission.get("state") == "committed":
            raise OSError("simulated committed operation write failure")
        original_atomic_replace(path, value)

    monkeypatch.setattr(submission_runtime, "atomic_replace", fail_committed_submission_write)

    with pytest.raises(OSError, match="simulated committed operation write failure"):
        batch_submit(cfg, manifest, group="exp")

    assert not group_path(cfg.shared_root, "exp").exists()
    assert not list((cfg.shared_root / "tasks").glob("*.json"))
    operation_files = list((cfg.shared_root / "operations" / "submissions").glob("*.json"))
    assert len(operation_files) == 1
    assert read_json(operation_files[0])["submission"]["state"] == "aborted"


def test_resumable_worker_rollback_removes_primary_candidates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    init_shared_root(cfg.shared_root, "g2", runtime_root=tmp_path / "g2-rt")
    create_group(cfg, "exp", workers=["g1"])
    seed = batch_submit(cfg, _manifest(tmp_path, "tasks:\n  - command: [echo, seed]\n"), group="exp")[0]
    task_commands.share(cfg, seed.task_id)
    seed = load_task(cfg, seed.task_id)
    reference = reference_for_generation(cfg, seed.task_id, seed.ready_generation)
    assert reference is not None
    candidate = candidate_path(cfg, route_key("shared", "g2"), reference.identity)
    original_task_locks = submission_runtime.task_locks

    class SimulatedCrash(BaseException):
        pass

    @contextmanager
    def crash_before_task_stage(*_args, **_kwargs):
        raise SimulatedCrash
        yield

    manifest = _manifest(
        tmp_path,
        """
group:
  workers:
    primary:
      g2: null
tasks:
  - command: [echo, new]
""",
    )
    monkeypatch.setattr(submission_runtime, "task_locks", crash_before_task_stage)
    with pytest.raises(SimulatedCrash):
        batch_submit(cfg, manifest, group="exp", idempotency_key="worker-rollback")
    monkeypatch.setattr(submission_runtime, "task_locks", original_task_locks)

    group = read_json(group_path(cfg.shared_root, "exp"))
    operation_id = group["group"]["pending_submission_commit"]["operation_id"]
    assert candidate.exists()

    for _ in range(4):
        advance_submission_cleanup_step(cfg, operation_id)
        if "g2" not in read_json(group_path(cfg.shared_root, "exp"))["group"]["worker_set"]:
            break

    assert "g2" not in read_json(group_path(cfg.shared_root, "exp"))["group"]["worker_set"]
    assert not candidate.exists()


def test_committed_operation_keeps_group_pending_when_finalizer_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    init_shared_root(cfg.shared_root, "g2", runtime_root=tmp_path / "g2-rt")
    manifest = _manifest(
        tmp_path,
        """
group:
  workers: [g2]
tasks:
  - placement:
      home_machine: g2
    command: [echo, ok]
""",
    )
    key = "finalizer-retry"
    original_atomic_replace = submission_runtime.atomic_replace

    def fail_group_finalizer(path: Path, value: dict) -> None:
        if path == group_path(cfg.shared_root, "exp") and value["group"].get("pending_submission_commit") is None:
            raise OSError("simulated Group finalizer failure")
        original_atomic_replace(path, value)

    monkeypatch.setattr(submission_runtime, "atomic_replace", fail_group_finalizer)

    with pytest.raises(SubmissionFinalizationError, match="simulated Group finalizer failure") as failure:
        batch_submit(cfg, manifest, group="exp", idempotency_key=key)

    operation_files = list((cfg.shared_root / "operations" / "submissions").glob("*.json"))
    assert len(operation_files) == 1
    operation = read_json(operation_files[0])["submission"]
    assert operation["state"] == "committed"
    assert failure.value.operation_id == operation["operation_id"]
    assert failure.value.idempotency_key == key
    assert isinstance(failure.value.__cause__, OSError)
    group = read_json(group_path(cfg.shared_root, "exp"))
    assert group["group"]["pending_submission_commit"]["operation_id"] == operation["operation_id"]
    assert set(group["group"]["worker_set"]) == {"g2"}
    assert len(list((cfg.shared_root / "tasks").glob("*.json"))) == 1

    monkeypatch.setattr(submission_runtime, "atomic_replace", original_atomic_replace)
    retried = batch_submit(cfg, manifest, group="exp", idempotency_key=key)
    assert retried.state == "committed"
    group = read_json(group_path(cfg.shared_root, "exp"))
    assert group["group"]["pending_submission_commit"] is None
    assert group["group"]["next_membership_sequence"] == 2


def test_group_cancel_finalizes_committed_submission_before_watermark(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    init_shared_root(cfg.shared_root, "g2", runtime_root=tmp_path / "g2-rt")
    manifest = _manifest(
        tmp_path,
        """
group:
  workers: [g2]
tasks:
  - placement:
      home_machine: g2
    command: [echo, ok]
""",
    )
    original_atomic_replace = submission_runtime.atomic_replace

    def fail_group_finalizer(path: Path, value: dict) -> None:
        if path == group_path(cfg.shared_root, "exp") and value["group"].get("pending_submission_commit") is None:
            raise OSError("simulated Group finalizer failure")
        original_atomic_replace(path, value)

    monkeypatch.setattr(submission_runtime, "atomic_replace", fail_group_finalizer)
    with pytest.raises(SubmissionFinalizationError, match="simulated Group finalizer failure") as failure:
        batch_submit(cfg, manifest, group="exp", idempotency_key="cancel-finalizer")
    assert failure.value.idempotency_key == "cancel-finalizer"
    assert isinstance(failure.value.__cause__, OSError)

    monkeypatch.setattr(submission_runtime, "atomic_replace", original_atomic_replace)
    group = group_control(cfg, "exp", "cancel")
    discover_group(cfg, "exp")
    finish_group_cancel(cfg, "exp", group["cancellation_operation"]["operation_id"])

    task_id = next(path.stem for path in (cfg.shared_root / "tasks").glob("*.json"))
    task = read_json(task_path(cfg.shared_root, task_id))["task"]
    assert task["state"]["projection"] == "cancelled"
    assert group["group"]["pending_submission_commit"] is None
    assert group["group"]["next_membership_sequence"] == 2
    assert group["cancellation_operation"]["membership_high_watermark"] == 1


def test_rejects_home_or_fallback_outside_active_planned_workers(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    init_shared_root(cfg.shared_root, "g2", runtime_root=tmp_path / "g2-rt")
    _existing_group(cfg)
    batch_submit(cfg, _manifest(tmp_path, "tasks:\n  - command: [echo, seed]\n"), group="exp")
    change_worker(cfg, "exp", "g2", "add")
    change_worker(cfg, "exp", "g2", "drain")
    manifest = _manifest(
        tmp_path,
        """
tasks:
  - placement:
      home_machine: g2
    command: [echo, ok]
""",
    )

    with pytest.raises(ValueError, match="not an active worker"):
        batch_submit(cfg, manifest, group="exp")


def test_allows_ungrouped_private_remote_home_but_rejects_spillover(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    init_shared_root(cfg.shared_root, "g2", runtime_root=tmp_path / "g2-rt")
    spillover = _manifest(
        tmp_path,
        """
tasks:
  - placement:
      sharing:
        mode: spillover
    command: [echo, ok]
""",
    )
    with pytest.raises(ValueError, match="ungrouped tasks must use private placement"):
        batch_submit(cfg, spillover)

    remote_home = _manifest(
        tmp_path,
        """
tasks:
  - placement:
      home_machine: g2
    command: [echo, ok]
""",
    )
    task = batch_submit(cfg, remote_home)[0]
    assert task.placement_policy["home_machine"] == "g2"
    assert task.placement_policy["sharing_mode"] == "private"
