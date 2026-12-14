"""L1 read tolerance and clean-cut surface tests after libtmux/tmux removal."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.cli.entrypoint import main as cli_main
from qqtools.plugins.qexp.commands.configuration import show_config
from qqtools.plugins.qexp.commands.plumbing import list_task_attempts, show_task_attempt
from qqtools.plugins.qexp.manifest import parse_submission_manifest
from qqtools.plugins.qexp.observer import inspect_task
from qqtools.plugins.qexp.offline_inventory import _inventory
from qqtools.plugins.qexp.runtime.compact_task_records import admission_baseline
from qqtools.plugins.qexp.runtime.paths import attempt_path, submission_path
from qqtools.plugins.qexp.runtime.project_contract import validate_project_layout, validate_root_contract
from qqtools.plugins.qexp.runtime.records import SCHEMA_VERSION, AttemptRecord, TaskRecord, TaskSpec
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.submission_plan import (
    decode_submission_plan,
    encode_submission_plan,
    normalize_submission_request,
    prepare_submission_plan,
)


def test_legacy_tmux_policy_file_is_tolerated_on_disk(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    (cfg.shared_root / "tmux-policy.json").write_text(
        json.dumps({"version": 1, "enabled": True}),
        encoding="utf-8",
    )

    validate_project_layout(cfg)
    validate_root_contract(cfg, check_attempt_logs=False)
    shown = show_config(None, cfg=cfg, runtime=object())
    assert "tmux" not in shown["sections"]


def test_legacy_attempt_tmux_reference_is_tolerated(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = TaskRecord.new_ranked(
        task_id="000000000001",
        machine="gpu-1",
        spec=TaskSpec(["echo", "ok"], str(tmp_path), 1, None, "gpu"),
        queue_rank=1,
    )
    task.attempt_control["current_attempt_number"] = 1
    task.attempt_control["next_attempt_number"] = 2
    from qqtools.plugins.qexp.runtime.tasks import save_task

    save_task(cfg, task)
    attempt = AttemptRecord.from_dict(
        {
            "meta": {
                "schema_version": SCHEMA_VERSION,
                "revision": 1,
                "created_at": "2026-07-24T00:00:00Z",
                "updated_at": "2026-07-24T00:00:00Z",
                "updated_by": {"actor_type": "test", "machine_name": "gpu-1", "process_id": "0"},
            },
            "attempt": {
                "attempt_id": "000000000001-attempt-1",
                "task_id": "000000000001",
                "attempt_number": 1,
                "phase": "succeeded",
                "machine_name": "gpu-1",
                "assigned_gpus": [0],
                "reservation_id": "res-1",
                "current_fencing_token": 1,
                "token_history": [1],
                "lease": {
                    "claimed_at": "2026-07-24T00:00:00Z",
                    "renewed_at": "2026-07-24T00:00:00Z",
                    "expires_at": None,
                    "clock_evidence": None,
                },
                "authority_mode": "holder_bound",
                "authorization": {"group_name": None, "group_dispatch_epoch": None, "group_worker_set_epoch": None},
                "process": {
                    "wrapper_pid": 123,
                    "wrapper_start_time_ticks": 456,
                    "process_group_id": 123,
                    "process_group_start_time_ticks": 456,
                    "tmux_reference": "@37",
                    "local_process_manifest": "",
                    "log_references": [],
                },
                "termination": {
                    "requested_by_operation_id": None,
                    "requested_at": None,
                    "acknowledged_at": None,
                    "result": None,
                },
                "timestamps": {
                    "launch_authorized_at": "2026-07-24T00:00:00Z",
                    "process_created_at": "2026-07-24T00:00:00Z",
                    "running_at": "2026-07-24T00:00:01Z",
                    "orphaned_at": None,
                    "recovered_at": None,
                    "finished_at": "2026-07-24T00:00:02Z",
                },
                "result": {"exit_code": 0, "signal": None, "category": "succeeded", "reason": "exit_zero"},
            },
        }
    )
    assert attempt.process["tmux_reference"] == "@37"
    atomic_replace(attempt_path(cfg.shared_root, task.task_id, 1), attempt.to_dict())

    inspected = inspect_task(cfg, task.task_id)
    assert "observation" not in inspected
    attempts = list_task_attempts(cfg, task.task_id)
    assert len(attempts["items"]) == 1
    assert "tmux_reference" not in attempts["items"][0]
    shown_attempt = show_task_attempt(cfg, task.task_id, 1)
    assert "tmux_reference" not in shown_attempt

    new_attempt = AttemptRecord.claimed(
        task,
        "gpu-1",
        [0],
        "res-2",
        2,
        authority_mode="bounded_lease",
        clock_evidence=None,
    )
    assert "tmux_reference" not in new_attempt.process


def test_legacy_submission_task_observation_is_ignored_without_error(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    op_path = submission_path(cfg.shared_root, task.submission_operation_id)
    operation = read_json(op_path)
    assert "task_observation" not in operation

    legacy_operation = {
        **operation,
        "task_observation": {
            "version": 1,
            "tasks": [{"task_id": task.task_id, "tmux_override": True}],
        },
    }
    atomic_replace(op_path, legacy_operation)

    decoded = decode_submission_plan(read_json(op_path))
    assert decoded.task_ids == (task.task_id,)

    compacted = admission_baseline(legacy_operation, {task.task_id: "000000000002"}, {task.task_id})
    assert "task_observation" not in compacted

    task_ids, cleanup_ids, retained = _inventory(cfg)
    assert task.task_id in task_ids
    assert cleanup_ids == set()
    assert retained == set()

    request = normalize_submission_request(
        [{"command": ["echo", "next"]}], group_name=None, kind="single", worker_set=None
    )
    new_plan = prepare_submission_plan(cfg, request, idempotency_key="fresh-op")
    encoded = encode_submission_plan(new_plan)
    assert "task_observation" not in encoded


@pytest.mark.parametrize(
    "argv",
    [
        ["attach", "task-1"],
        ["run", "--tmux", "--", "echo", "ok"],
        ["run", "--no-tmux", "--", "echo", "ok"],
        ["project", "config", "show", "tmux"],
        ["project", "config", "set", "tmux", "--enabled"],
        ["show", "task-1", "--watch", "--observer-attempt-id", "att-1"],
    ],
)
def test_retired_tmux_cli_surface_is_rejected(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli_main(argv)
    assert exc.value.code == 2


@pytest.mark.parametrize(
    "yaml_text",
    [
        "defaults:\n  tmux: true\ntasks:\n  - command: [echo, ok]\n",
        "tasks:\n  - command: [echo, ok]\n    tmux: false\n",
    ],
)
def test_manifest_rejects_retired_tmux_keys(tmp_path: Path, yaml_text: str) -> None:
    manifest = tmp_path / "runs.yaml"
    manifest.write_text(yaml_text, encoding="utf-8")
    with pytest.raises(ValueError, match=r"\.tmux is not allowed\."):
        parse_submission_manifest(manifest)
