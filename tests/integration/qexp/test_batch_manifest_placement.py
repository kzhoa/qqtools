from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import pytest

from qqtools.plugins.qexp import batch_submit, init_shared_root
from qqtools.plugins.qexp.commands.group import change_worker, create_group, group_control
from qqtools.plugins.qexp.commands.task import submit_request
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.manifest import parse_submission_manifest
from qqtools.plugins.qexp.runtime import submission as submission_runtime
from qqtools.plugins.qexp.runtime import submission_plan
from qqtools.plugins.qexp.runtime.paths import group_path, submission_path, task_path
from qqtools.plugins.qexp.runtime.placement import base_placement
from qqtools.plugins.qexp.runtime.ready_v3 import bucket_address_for_task, verify_ranked_bucket_membership
from qqtools.plugins.qexp.runtime.store import read_json
from qqtools.plugins.qexp.runtime.submission import SubmissionFinalizationError, advance_submission_cleanup_step
from qqtools.plugins.qexp.runtime.tasks import load_task
from qqtools.plugins.qexp.submission_contracts import ProjectSelection, SubmissionRequest
from tests.helpers.qexp_discovery import discover_group, finish_group_cancel

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def _manifest(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "runs.yaml"
    path.write_text(body, encoding="utf-8")
    return path


def _existing_group(cfg: RootConfig, name: str = "exp") -> None:
    create_group(cfg, name)


def test_fork_b_placement_inheritance_overrides_and_defaults(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    init_shared_root(cfg.shared_root, "g2", runtime_root=tmp_path / "g2-rt")
    create_group(cfg, "exp", workers=["g1", "g2"])

    # 1. defaults.placement (group) -> tasks[].placement (machines: [current]) override & inheritance
    manifest = _manifest(
        tmp_path,
        """
defaults:
  placement:
    mode: group
tasks:
  - name: inherited-pool
    command: [echo, pool]
  - name: pinned-current
    placement:
      mode: machines
      machines: [current]
    command: [echo, pinned]
""",
    )
    pool_task, pinned_task = batch_submit(cfg, manifest, group="exp")
    assert base_placement(pool_task).to_dict() == {"mode": "group", "machines": []}
    assert base_placement(pinned_task).to_dict() == {"mode": "machines", "machines": ["g1"]}

    # 2. defaults.placement (mode: machines) -> tasks[].placement (machines: [g2] inheriting mode, or mode: group)
    machines_default_manifest = _manifest(
        tmp_path,
        """
defaults:
  placement:
    mode: machines
    machines: [g1, g2]
tasks:
  - name: inherited-subset
    command: [echo, subset]
  - name: narrowed-machines
    placement:
      machines: [g2]
    command: [echo, narrowed]
  - name: back-to-group
    placement:
      mode: group
    command: [echo, grp]
""",
    )
    parsed = parse_submission_manifest(machines_default_manifest, group_name="exp", submitting_machine="g1")
    assert [item["placement"] for item in parsed.specs] == [
        {"mode": "machines", "machines": ["g1", "g2"]},
        {"mode": "machines", "machines": ["g2"]},
        {"mode": "group", "machines": []},
    ]
    assert [src["placement"] for src in parsed.field_sources] == ["defaults", "task", "task"]

    # Dry-run preview preserves placement without persisting tasks
    before_tasks = set((cfg.shared_root / "tasks").glob("*.json"))
    preview = submit_request(
        cfg,
        SubmissionRequest(
            mode="file",
            specs=parsed.specs,
            group_name=parsed.group_name,
            group_source="cli",
            workers=parsed.workers,
            workers_declared=parsed.workers_declared,
            project=ProjectSelection(cfg.project_root, "cli"),
            invocation_cwd=tmp_path,
            manifest_path=machines_default_manifest,
            idempotency_key=None,
            dry_run=True,
            field_sources=parsed.field_sources,
            default_grouped_placement="group",
        ),
    )
    assert len(preview.tasks) == 3
    assert set((cfg.shared_root / "tasks").glob("*.json")) == before_tasks

    subset_task, narrowed_task, group_task = batch_submit(cfg, machines_default_manifest, group="exp")
    assert base_placement(subset_task).to_dict() == {"mode": "machines", "machines": ["g1", "g2"]}
    assert base_placement(narrowed_task).to_dict() == {"mode": "machines", "machines": ["g2"]}
    assert base_placement(group_task).to_dict() == {"mode": "group", "machines": []}

    # 3. Omitted placement defaults: grouped -> {mode: group, machines: []}, ungrouped -> {mode: machines, machines: [g1]}
    omitted_manifest = _manifest(tmp_path, "tasks:\n  - command: [echo, omitted]\n")
    grouped_omitted = batch_submit(cfg, omitted_manifest, group="exp")[0]
    ungrouped_omitted = batch_submit(cfg, omitted_manifest)[0]
    assert base_placement(grouped_omitted).to_dict() == {"mode": "group", "machines": []}
    assert base_placement(ungrouped_omitted).to_dict() == {"mode": "machines", "machines": ["g1"]}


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
    mode: group
tasks:
  - name: shared
    command: [echo, shared]
  - name: private
    placement:
      mode: machines
      machines: [current]
    command: [echo, private]
  - name: constrained
    placement:
      mode: machines
      machines: [g3, g2]
    command: [echo, constrained]
""",
    )

    shared, private, constrained = batch_submit(cfg, manifest, group="exp")

    assert base_placement(shared).to_dict() == {"mode": "group", "machines": []}
    assert base_placement(private).to_dict() == {"mode": "machines", "machines": ["g1"]}
    assert base_placement(constrained).to_dict() == {"mode": "machines", "machines": ["g2", "g3"]}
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
      mode: machines
      machines: [current]
    command: [echo, ok]
""",
    )

    first = batch_submit(cfg, manifest, group="exp", idempotency_key="same")[0]
    other = RootConfig(cfg.shared_root, cfg.project_root, "g2", tmp_path / "g2")
    second = batch_submit(other, manifest, group="exp", idempotency_key="same")[0]

    assert second.task_id == first.task_id
    assert base_placement(second).to_dict() == {"mode": "machines", "machines": ["g1"]}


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
      mode: machines
      machines: [g2]
    command: [echo, ok]
""",
    )

    task = batch_submit(cfg, manifest, group="exp", idempotency_key="workers")[0]
    operation = read_json(submission_path(cfg.shared_root, task.submission_operation_id))

    assert base_placement(task).to_dict() == {"mode": "machines", "machines": ["g2"]}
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


@pytest.mark.parametrize(
    ("body", "expected_field"),
    [
        ("defaults:\n  home_machine: g1\ntasks:\n  - command: [echo, ok]\n", r"defaults\.home_machine"),
        (
            "defaults:\n  placement:\n    home_machine: g1\ntasks:\n  - command: [echo, ok]\n",
            r"defaults\.placement\.home_machine",
        ),
        (
            "defaults:\n  placement:\n    sharing:\n      mode: spillover\ntasks:\n  - command: [echo, ok]\n",
            r"defaults\.placement\.sharing",
        ),
        ("tasks:\n  - home_machine: g1\n    command: [echo, ok]\n", r"tasks\[0\]\.home_machine"),
        ("tasks:\n  - sharing_mode: spillover\n    command: [echo, ok]\n", r"tasks\[0\]\.sharing_mode"),
        ("tasks:\n  - fallback_machines: [g2]\n    command: [echo, ok]\n", r"tasks\[0\]\.fallback_machines"),
        ("tasks:\n  - offer_after_seconds: 60\n    command: [echo, ok]\n", r"tasks\[0\]\.offer_after_seconds"),
        (
            "tasks:\n  - placement:\n      sharing:\n        mode: private\n    command: [echo, ok]\n",
            r"tasks\[0\]\.placement\.sharing",
        ),
        (
            "tasks:\n  - placement:\n      offer_after_seconds: 60\n    command: [echo, ok]\n",
            r"tasks\[0\]\.placement\.offer_after_seconds",
        ),
    ],
)
def test_manifest_rejects_legacy_placement_keys_with_fork_b_guidance(
    tmp_path: Path, body: str, expected_field: str
) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    manifest = _manifest(tmp_path, body)
    with pytest.raises(ValueError, match=rf"{expected_field}.*Fork B\+ placement"):
        batch_submit(cfg, manifest, group="exp")

    valid_manifest = _manifest(tmp_path, "tasks:\n  - command: [echo, ok]\n")
    with pytest.raises(ValueError, match=r"home_machine override is no longer supported.*Fork B\+ placement"):
        parse_submission_manifest(valid_manifest, home_machine="g1")


@pytest.mark.parametrize(
    ("body", "group_arg", "message"),
    [
        (
            "tasks:\n  - placement:\n      mode: group\n      machines: [g1]\n    command: [echo, ok]\n",
            "exp",
            r"tasks\[0\]\.placement\.machines is forbidden when tasks\[0\]\.placement\.mode is 'group'",
        ),
        (
            "tasks:\n  - placement:\n      mode: machines\n    command: [echo, ok]\n",
            "exp",
            r"tasks\[0\]\.placement\.machines is required",
        ),
        (
            "tasks:\n  - placement:\n      mode: machines\n      machines: []\n    command: [echo, ok]\n",
            "exp",
            r"tasks\[0\]\.placement\.machines is required",
        ),
        (
            "tasks:\n  - placement:\n      mode: spillover\n    command: [echo, ok]\n",
            "exp",
            r"tasks\[0\]\.placement\.mode must be 'group' or 'machines'",
        ),
        (
            "defaults:\n  placement:\n    machines: [g1]\ntasks:\n  - command: [echo, ok]\n",
            "exp",
            r"defaults\.placement\.mode must be 'group' or 'machines'",
        ),
    ],
)
def test_manifest_rejects_invalid_fork_b_placement_combinations(
    tmp_path: Path, body: str, group_arg: str | None, message: str
) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    with pytest.raises(ValueError, match=message):
        batch_submit(cfg, _manifest(tmp_path, body), group=group_arg)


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
      mode: machines
      machines: [g2]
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
      mode: machines
      machines: [g2]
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


def test_resumable_worker_rollback_removes_provisional_worker_and_preserves_ready_v3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    init_shared_root(cfg.shared_root, "g2", runtime_root=tmp_path / "g2-rt")
    create_group(cfg, "exp", workers=["g1"])
    seed = batch_submit(cfg, _manifest(tmp_path, "tasks:\n  - command: [echo, seed]\n"), group="exp")[0]
    seed = load_task(cfg, seed.task_id)
    assert verify_ranked_bucket_membership(
        cfg,
        bucket_address_for_task(seed).bucket_key,
        task_id=seed.task_id,
        queue_rank=int(seed.queue_rank),
        ready_gen=int(seed.ready_generation),
    )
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
    assert "g2" in group["group"]["worker_set"]

    for _ in range(6):
        res = advance_submission_cleanup_step(cfg, operation_id)
        if res["state"] == "completed":
            break

    final_group = read_json(group_path(cfg.shared_root, "exp"))["group"]
    assert "g2" not in final_group["worker_set"]
    assert final_group["pending_submission_commit"] is None
    assert verify_ranked_bucket_membership(
        cfg,
        bucket_address_for_task(seed).bucket_key,
        task_id=seed.task_id,
        queue_rank=int(seed.queue_rank),
        ready_gen=int(seed.ready_generation),
    )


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
      mode: machines
      machines: [g2]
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
      mode: machines
      machines: [g2]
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
      mode: machines
      machines: [g2]
    command: [echo, ok]
""",
    )

    with pytest.raises(ValueError, match="not an active worker"):
        batch_submit(cfg, manifest, group="exp")


def test_allows_ungrouped_remote_machine_but_rejects_group_mode(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    init_shared_root(cfg.shared_root, "g2", runtime_root=tmp_path / "g2-rt")
    group_mode = _manifest(
        tmp_path,
        """
tasks:
  - placement:
      mode: group
    command: [echo, ok]
""",
    )
    with pytest.raises(ValueError, match="requires a grouped manifest"):
        batch_submit(cfg, group_mode)

    remote_machine = _manifest(
        tmp_path,
        """
tasks:
  - placement:
      mode: machines
      machines: [g2]
    command: [echo, ok]
""",
    )
    task = batch_submit(cfg, remote_machine)[0]
    assert base_placement(task).to_dict() == {"mode": "machines", "machines": ["g2"]}


def test_compact_ids_resolve_manifest_keys_before_freezing_plan(tmp_path, monkeypatch):
    from qqtools.plugins.qexp.runtime.operation_store import archived_operation_path
    from qqtools.plugins.qexp.runtime.records import COMPACT_TASK_ID_PATTERN

    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    external = submission_runtime.submit_specs(cfg, [{"command": ["true"]}])[0]
    manifest = _manifest(
        tmp_path,
        f"""
tasks:
  - key: train
    depends_on_keys: [prep]
    depends_on_task_ids: [{external.task_id!r}]
    command: [train]
  - key: prep
    command: [prep]
""",
    )
    tombstone = "aaaaaaaaaaaa"
    archived_operation_path(cfg, "cleanup", tombstone).touch()
    with monkeypatch.context() as patch:
        ids = iter([external.task_id, tombstone, "bbbbbbbbbbbb", "bbbbbbbbbbbb", "cccccccccccc"])
        patch.setattr(submission_plan, "new_task_id", lambda: next(ids))
        train, prep = batch_submit(cfg, manifest, idempotency_key="fixed")
        replay = batch_submit(cfg, manifest, idempotency_key="fixed")
    assert [task.task_id for task in replay] == [train.task_id, prep.task_id] == ["bbbbbbbbbbbb", "cccccccccccc"]
    assert sorted(load_task(cfg, train.task_id).depends_on_task_ids) == sorted([external.task_id, prep.task_id])
    fresh = batch_submit(cfg, manifest)
    assert set(task.task_id for task in fresh).isdisjoint(task.task_id for task in replay)
    assert all(COMPACT_TASK_ID_PATTERN.fullmatch(task.task_id) for task in [*fresh, external])
    assert fresh[1].task_id in fresh[0].depends_on_task_ids


def test_manifest_replay_finishes_interrupted_dependent_publication(tmp_path, monkeypatch):
    from qqtools.plugins.qexp.runtime.dependency_projection import projected_dependents

    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    manifest = _manifest(
        tmp_path,
        """
tasks:
  - key: downstream
    depends_on_keys: [upstream]
    command: [train]
  - key: upstream
    command: [prep]
""",
    )
    save = submission_runtime.save_task

    def interrupt_after_task_truth(cfg, task):
        save(cfg, task)
        if task.depends_on_task_ids:
            raise KeyboardInterrupt()

    with monkeypatch.context() as patch:
        patch.setattr(submission_runtime, "save_task", interrupt_after_task_truth)
        with pytest.raises(KeyboardInterrupt):
            batch_submit(cfg, manifest, idempotency_key="recover")
    downstream, upstream = batch_submit(cfg, manifest, idempotency_key="recover")
    assert projected_dependents(cfg, upstream.task_id) == [downstream.task_id]
    assert downstream.depends_on_task_ids == [upstream.task_id]
    for published in (upstream, downstream):
        loaded = load_task(cfg, published.task_id)
        assert verify_ranked_bucket_membership(
            cfg,
            bucket_address_for_task(loaded).bucket_key,
            task_id=loaded.task_id,
            queue_rank=int(loaded.queue_rank),
            ready_gen=int(loaded.ready_generation),
        )


@pytest.mark.parametrize("invalid_state", ["cleaning", "uncommitted"])
def test_external_dependency_is_validated_before_preview_and_plan(tmp_path, invalid_state):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    parent = submission_runtime.submit_specs(cfg, [{"command": ["true"]}])[0]
    if invalid_state == "cleaning":
        parent.control["cleanup_operation_id"] = "cleanup"
        submission_runtime.save_task(cfg, parent)
        reason = "being cleaned"
    else:
        path = submission_path(cfg.shared_root, parent.submission_operation_id)
        op = read_json(path)
        op["submission"]["state"] = "preparing"
        submission_runtime.publish_submission(cfg, op)
        reason = "not been committed"
    before = set((cfg.shared_root / "operations").rglob("*.json"))
    specs = [{"command": ["true"], "depends_on_task_ids": [parent.task_id]}]
    for submit in (submission_runtime.preview_specs, submission_runtime.submit_specs):
        with pytest.raises(ValueError, match=reason):
            submit(cfg, specs, idempotency_key="blocked")
        assert set((cfg.shared_root / "operations").rglob("*.json")) == before


def test_manifest_abort_cleanup_resumes_after_dependent_unlink(tmp_path, monkeypatch):
    from qqtools.plugins.qexp.runtime.dependency_projection import projected_dependents

    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    parent = submission_runtime.submit_specs(cfg, [{"command": ["true"]}])[0]
    manifest = _manifest(
        tmp_path,
        f"""
tasks:
  - key: child
    depends_on_keys: [prep]
    depends_on_task_ids: ["{parent.task_id}"]
    command: [child]
  - key: prep
    command: [prep]
""",
    )
    publish = submission_runtime.publish_submission

    def interrupt_commit(cfg, operation):
        if operation["submission"]["state"] == "committed":
            raise KeyboardInterrupt
        publish(cfg, operation)

    prepared = []
    with monkeypatch.context() as patch:
        patch.setattr(submission_runtime, "publish_submission", interrupt_commit)
        with pytest.raises(KeyboardInterrupt):
            batch_submit(cfg, manifest, on_prepared=lambda operation_id, key: prepared.append(operation_id))
    (operation_id,) = prepared
    op_path = submission_path(cfg.shared_root, operation_id)
    op = read_json(op_path)
    child, prep = op["submission"]["resolved_context"]["task_ids"]
    # An interrupted legacy cursor counted input-order children. Restart from owned truth.
    op["submission"].update(
        state="aborted",
        maintenance_cleanup={
            "state": "pending",
            "stage": "tasks",
            "task_offset": 1,
            "worker_offset": 0,
        },
    )
    publish(cfg, op)
    unlink = Path.unlink

    def interrupt_unlink(path, **kwargs):
        unlink(path, **kwargs)
        if path == task_path(cfg.shared_root, child):
            raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", interrupt_unlink)
        with pytest.raises(KeyboardInterrupt):
            advance_submission_cleanup_step(cfg, operation_id)
    stored = read_json(op_path)["submission"]["maintenance_cleanup"]
    assert stored["task_ids"] == [child, prep]
    monkeypatch.setattr(submission_plan, "task_staging_order", lambda *_: pytest.fail("sorted again on resume"))
    for _ in range(3):
        result = advance_submission_cleanup_step(cfg, operation_id)
    assert result["state"] == "completed"
    assert not any(task_path(cfg.shared_root, task_id).exists() for task_id in [child, prep])
    assert projected_dependents(cfg, parent.task_id) == []


def test_exhausted_task_id_allocator_leaves_no_frozen_plan(tmp_path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    occupied = submission_runtime.submit_specs(cfg, [{"command": ["true"]}])[0]
    before = set((cfg.shared_root / "operations").rglob("*.json"))
    draws = []

    def collide():
        draws.append(occupied.task_id)
        return occupied.task_id

    monkeypatch.setattr(submission_plan, "new_task_id", collide)
    specs = [{"key": "job", "command": ["true"]}]
    preview = submission_runtime.preview_specs(cfg, specs)
    assert preview.tasks[0]["key"] == "job" and preview.tasks[0]["task_id"] is None
    assert not draws
    with pytest.raises(RuntimeError, match="collision retries"):
        submission_runtime.submit_specs(cfg, specs, idempotency_key="exhausted")
    assert len(draws) == 9
    assert set((cfg.shared_root / "operations").rglob("*.json")) == before


@pytest.mark.parametrize(
    ("second_key", "dependency", "message"),
    [("parent", "parent", "duplicate manifest key"), ("other", "missing", "unknown manifest dependency")],
)
def test_python_batch_validates_local_references_before_allocation(
    tmp_path, monkeypatch, second_key, dependency, message
):
    cfg = init_shared_root(tmp_path / ".qexp", "host", runtime_root=tmp_path / "rt")
    specs = [
        {"command": ["true"], "key": "parent"},
        {"command": ["true"], "key": second_key},
        {"command": ["true"], "depends_on_keys": [dependency]},
    ]
    monkeypatch.setattr(submission_plan, "new_task_id", lambda: pytest.fail("allocated for invalid batch"))
    for submit in (submission_runtime.preview_specs, submission_runtime.submit_specs):
        with pytest.raises(ValueError, match=message):
            submit(cfg, specs, kind="bulk")
    assert not list((cfg.shared_root / "operations/submissions").glob("*.json"))


def test_bounded_cleanup_sorts_chain_once_and_checks_saved_order(tmp_path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "host", runtime_root=tmp_path / "rt")
    specs = [
        {"command": ["true"], "key": str(index), "depends_on_keys": [str(index - 1)] if index else []}
        for index in range(24)
    ]
    tasks = submission_runtime.submit_specs(cfg, specs, kind="bulk")
    operation_id = tasks.operation_id
    path = submission_path(cfg.shared_root, operation_id)
    operation = read_json(path)
    operation["submission"]["state"] = "aborted"
    submission_runtime.publish_submission(cfg, operation)
    sort = submission_plan.task_staging_order
    calls = []

    def count_sorts(specs):
        calls.append(len(specs))
        return sort(specs)

    assert advance_submission_cleanup_step(cfg, operation_id)["stage"] == "group"
    assert advance_submission_cleanup_step(cfg, operation_id)["stage"] == "tasks"
    monkeypatch.setattr(submission_plan, "task_staging_order", count_sorts)
    for offset, task in enumerate(reversed(list(tasks))):
        assert task_path(cfg.shared_root, task.task_id).exists()
        if offset == 1:
            operation = read_json(path)
            cursor = operation["submission"]["maintenance_cleanup"]
            cursor["task_ids"].reverse()
            submission_runtime.publish_submission(cfg, operation)
            with pytest.raises(RuntimeError, match="persisted submission cleanup Task order"):
                advance_submission_cleanup_step(cfg, operation_id)
            cursor["task_ids"].reverse()
            submission_runtime.publish_submission(cfg, operation)
        assert advance_submission_cleanup_step(cfg, operation_id)["state"] == "in_progress"
        assert not task_path(cfg.shared_root, task.task_id).exists()
    assert advance_submission_cleanup_step(cfg, operation_id)["state"] == "completed"
    assert calls == [len(specs)]


def test_bounded_cleanup_waits_for_other_submissions_projection(tmp_path):
    from qqtools.plugins.qexp.runtime.dependency_projection import projected_dependents

    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    parent = submission_runtime.submit_specs(cfg, [{"command": ["true"]}])[0]
    children = [
        submission_runtime.submit_specs(cfg, [{"command": ["true"], "depends_on_task_ids": [parent.task_id]}])[0]
        for _ in range(2)
    ]
    for child in children:
        op = read_json(submission_path(cfg.shared_root, child.submission_operation_id))
        op["submission"].update(
            state="aborted",
            maintenance_cleanup={
                "state": "pending",
                "stage": "tasks",
                "task_offset": 0,
                "worker_offset": 0,
                "task_order": "dependents_first",
            },
        )
        submission_runtime.publish_submission(cfg, op)
    first, second = [child.submission_operation_id for child in children]
    assert advance_submission_cleanup_step(cfg, first)["state"] == "in_progress"
    assert advance_submission_cleanup_step(cfg, second)["state"] == "waiting"
    assert task_path(cfg.shared_root, children[1].task_id).is_file()
    assert advance_submission_cleanup_step(cfg, first)["state"] == "completed"
    assert projected_dependents(cfg, parent.task_id) == [children[1].task_id]
    assert advance_submission_cleanup_step(cfg, second)["state"] == "in_progress"
    assert advance_submission_cleanup_step(cfg, second)["state"] == "completed"
    assert projected_dependents(cfg, parent.task_id) == []


def test_keyless_manifest_replays_persisted_pre_compact_request(tmp_path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    manifest = _manifest(tmp_path, "tasks:\n  - command: [echo, hello]\n")
    # Exact normalized request emitted by the v1.4.6 manifest reader.
    old = dict(
        task_id=None,
        name=None,
        command=["echo", "hello"],
        requested_gpus=1,
        requested_cpus=None,
        working_directory=str(tmp_path),
        depends_on_task_ids=[],
        home_machine="current",
        sharing_mode="private",
        fallback_machines="group",
        offer_after_seconds=None,
    )
    with monkeypatch.context() as patch:
        patch.setattr(submission_plan, "new_task_id", lambda: "0123456789abcdef")
        first = submission_runtime.submit_specs(cfg, [old], kind="bulk", idempotency_key="repeat")
    replay = batch_submit(cfg, manifest, idempotency_key="repeat")
    assert replay.is_replay and replay.operation_id == first.operation_id
    assert [item.task_id for item in replay] == ["0123456789abcdef"]


def test_preview_with_external_task_named_like_preview_label(tmp_path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    with monkeypatch.context() as patch:
        patch.setattr(submission_plan, "new_task_id", lambda: "preview-0")
        external = submission_runtime.submit_specs(cfg, [{"command": ["true"]}])[0]
    specs = [
        {"key": "first", "command": ["true"], "depends_on_task_ids": [external.task_id]},
        {"key": "second", "command": ["true"], "depends_on_keys": ["first"]},
    ]
    preview = submission_runtime.preview_specs(cfg, specs)
    assert preview.tasks[0]["depends_on_task_ids"] == ["preview-0"]
    assert preview.tasks[1]["depends_on_keys"] == ["first"]
    first, second = submission_runtime.submit_specs(cfg, specs)
    assert first.depends_on_task_ids == ["preview-0"]
    assert second.depends_on_task_ids == [first.task_id]


def test_generated_child_can_reference_explicit_parent_in_same_batch(tmp_path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    parent_id = "000000000001"
    specs = [
        {"command": ["child"], "depends_on_task_ids": [parent_id]},
        {"command": ["parent"], "task_id": parent_id},
    ]
    preview = submission_runtime.preview_specs(cfg, specs, kind="bulk")
    assert preview.tasks[0]["task_id"] is None
    assert preview.tasks[0]["depends_on_task_ids"] == [parent_id]
    child, parent = submission_runtime.submit_specs(cfg, specs, kind="bulk")
    assert child.task_id != parent.task_id == parent_id
    assert child.depends_on_task_ids == [parent_id]
