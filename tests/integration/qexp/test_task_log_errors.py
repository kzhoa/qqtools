from __future__ import annotations

import shlex
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.cli import entrypoint
from qqtools.plugins.qexp.cli.parser import build_parser
from qqtools.plugins.qexp.commands import logs as log_commands
from qqtools.plugins.qexp.runtime.paths import attempt_path
from qqtools.plugins.qexp.runtime.records import SCHEMA_VERSION, AttemptRecord, TaskRecord
from qqtools.plugins.qexp.runtime.store import atomic_replace
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task


def _make_project_with_queued_task(tmp_path: Path, task_id: str) -> Path:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    task = TaskRecord.from_dict(
        {
            "meta": {
                "schema_version": SCHEMA_VERSION,
                "revision": 1,
                "created_at": "2026-09-21T00:00:00Z",
                "updated_at": "2026-09-21T00:00:00Z",
                "updated_by": {"actor_type": "test", "machine_name": "gpu-1", "process_id": "0"},
            },
            "task": {
                "task_id": task_id,
                "group_name": None,
                "group_membership_sequence": None,
                "submission_operation_id": None,
                "name": "train",
                "depends_on_task_ids": [],
                "ready_generation": 0,
                "spec": {
                    "command": ["true"],
                    "working_directory": str(tmp_path),
                    "requested_gpus": 1,
                    "requested_cpus": None,
                },
                "placement_policy": {
                    "home_machine": "gpu-1",
                    "sharing_mode": "private",
                    "fallback_machines": [],
                },
                "placement_runtime": {"queue_scope": "home", "offer_clock_evidence": None},
                "state": {"projection": "queued", "reason": None},
                "control": {"cleanup_operation_id": None, "cleanup_state": None},
                "attempt_control": {
                    "next_attempt_number": 1,
                    "current_attempt_number": None,
                    "current_attempt_id": None,
                },
                "claim_control": {"fencing_epoch": 0, "active_claim": None},
            },
        }
    )
    save_task(cfg, task)
    return tmp_path


def test_task_logs_distinguishes_missing_attempt_from_storage_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    project_dir = _make_project_with_queued_task(tmp_path, "task-queued")
    runtime_dir = tmp_path / "machine-runtime"
    exit_code = entrypoint.main(
        ["--project", str(project_dir), "--machine-runtime-root", str(runtime_dir), "task", "logs", "task-queued"]
    )
    assert exit_code == 1
    err = capsys.readouterr().err
    assert "has no Attempt records yet" in err
    next_line = next(line.removeprefix("Next: ") for line in err.splitlines() if line.startswith("Next: "))
    parsed = build_parser().parse_args(shlex.split(next_line)[1:])
    assert parsed.task_id == "task-queued"

    cfg = init_shared_root(tmp_path / "proj_log_missing" / ".qexp", "gpu-1", runtime_root=tmp_path / "rt2")
    _make_project_with_queued_task(tmp_path / "proj_log_missing", "task-missing-log")
    task_with_attempt = load_task(cfg, "task-missing-log")
    attempt = AttemptRecord.claimed(
        task_with_attempt,
        "gpu-1",
        [0],
        "res-1",
        1,
        authority_mode="holder_bound",
        clock_evidence=None,
        attempt_id="att-1",
    )
    atomic_replace(attempt_path(cfg.shared_root, "task-missing-log", 1), attempt.to_dict())
    task_with_attempt.attempt_control["current_attempt_number"] = 1
    task_with_attempt.attempt_control["current_attempt_id"] = "att-1"
    task_with_attempt.attempt_control["next_attempt_number"] = 2
    save_task(cfg, task_with_attempt)

    exit_code_missing_log = entrypoint.main(
        [
            "--project",
            str(tmp_path / "proj_log_missing"),
            "--machine-runtime-root",
            str(runtime_dir),
            "task",
            "logs",
            "task-missing-log",
        ]
    )
    assert exit_code_missing_log == 1
    err_missing_log = capsys.readouterr().err
    assert "was not found at" in err_missing_log
    next_missing_log = next(
        line.removeprefix("Next: ") for line in err_missing_log.splitlines() if line.startswith("Next: ")
    )
    parsed_missing_log = build_parser().parse_args(shlex.split(next_missing_log)[1:])
    assert parsed_missing_log.task_id == "task-missing-log"

    def raise_permission(*_args: object, **_kwargs: object) -> None:
        raise PermissionError("storage denied")

    monkeypatch.setattr(log_commands, "write_log_to_stream", raise_permission)
    with pytest.raises(PermissionError, match="storage denied"):
        entrypoint.main(
            ["--project", str(project_dir), "--machine-runtime-root", str(runtime_dir), "task", "logs", "task-queued"]
        )
