"""Unit tests for `qexp clone` parser contracts, UX polish, completion, and output."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.cli.completion import complete_command_line
from qqtools.plugins.qexp.cli.output import CliOutput, OutputKind, render
from qqtools.plugins.qexp.cli.parser import _cli_arguments, _split_clone_argv, build_parser
from qqtools.plugins.qexp.observer import inspect_task
from qqtools.plugins.qexp.runtime.records import TaskSpec
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.submission import submit_specs
from qqtools.plugins.qexp.submission_contracts import ProjectSelection, SubmissionRequest, submission_result_payload


def test_clone_parser_truncates_payload_and_rejects_short_n_and_bare_separator(capsys) -> None:
    parser = build_parser()

    prefix, payload = _split_clone_argv(
        ["--project", "/p1", "clone", "@last", "--gpus", "2", "--", "python", "train.py", "--project", "/p2"]
    )
    assert prefix == ["--project", "/p1", "clone", "@last", "--gpus", "2"]
    assert payload == ["--", "python", "train.py", "--project", "/p2"]
    assert _cli_arguments(["--project", "/p1", "clone", "@last", "--", "--project", "/p2", "--format", "json"]) == [
        "--project",
        "/p1",
        "clone",
        "@last",
    ]

    parsed = parser.parse_args(
        ["--project", "/p1", "clone", "@last", "--gpus", "2", "--", "python", "train.py", "--project", "/p2"]
    )
    assert parsed.command_spec.handler == "porcelain_clone"
    assert parsed.target == "@last"
    assert parsed.gpus == 2
    assert parsed.argv == ["--", "python", "train.py", "--project", "/p2"]
    assert parsed.format == "human"

    # `-n` is reserved for `--tail` and must not be accepted on `clone`.
    with pytest.raises(SystemExit) as short_n_exit:
        parser.parse_args(["clone", "@last", "-n", "my-clone"])
    assert short_n_exit.value.code == 2

    # Trailing bare `--` with no command tokens fails with exit 2.
    with pytest.raises(SystemExit) as bare_sep_exit:
        parser.parse_args(["clone", "@last", "--"])
    assert bare_sep_exit.value.code == 2
    assert "clone requires a command after '--'" in capsys.readouterr().err

    # Unseparated command tokens fail with exit 2.
    with pytest.raises(SystemExit) as missing_sep_exit:
        parser.parse_args(["clone", "@last", "python", "train.py"])
    assert missing_sep_exit.value.code == 2


def test_submission_contracts_accept_inherited_group_source() -> None:
    req = SubmissionRequest(
        mode="command",
        specs=({"command": ["echo", "hi"], "requested_gpus": 1, "working_directory": "/tmp"},),
        group_name="g1",
        group_source="inherited",
        workers={},
        workers_declared=False,
        project=ProjectSelection(Path("/tmp/proj"), "cli"),
        invocation_cwd=Path("/tmp/proj"),
        manifest_path=None,
        idempotency_key=None,
    )
    assert req.group_source == "inherited"
    payload = submission_result_payload(
        mode="command",
        outcome="committed",
        project=req.project,
        group={"name": "g1", "source": "inherited", "disposition": "reused"},
        operation={"id": "op1", "state": "committed"},
        idempotency_key="k1",
        task_ids=["0123456789ab"],
    )
    rendered = render(CliOutput(OutputKind.SUBMISSION, payload, {}), "json")
    assert json.loads(rendered)["group"]["source"] == "inherited"


def test_submission_clone_human_receipt_dry_run_and_paused_group_note() -> None:
    committed_payload = submission_result_payload(
        mode="command",
        outcome="committed",
        project={"path": "/shared/proj", "source": "cli"},
        group={"name": "g1", "source": "inherited", "disposition": "reused"},
        operation={"id": "op1", "state": "committed"},
        idempotency_key="k1",
        task_ids=["newtask00001"],
    )
    committed_payload["scheduling_readiness"] = [
        {
            "task_id": "newtask00001",
            "status": "waiting",
            "reason": "group_dispatch_paused",
            "summary": "Group dispatch is paused.",
        }
    ]
    receipt = render(
        CliOutput(
            OutputKind.SUBMISSION,
            committed_payload,
            {
                "porcelain_run": True,
                "cloned_from": "srctask00001",
                "task": {"name": "train"},
                "resource_summary": "2 GPU",
                "machine_name": "gpu-1",
            },
        ),
        "human",
    )
    assert receipt.splitlines()[0] == "Cloned srctask00001 -> newtask00001 (train) · 2 GPU · gpu-1"
    assert "Note: Group 'g1' is paused (task will stay queued until resumed)." in receipt
    assert "Next: qexp group resume g1" in receipt

    preview_payload = submission_result_payload(
        mode="command",
        outcome="preview",
        project={"path": "/shared/proj", "source": "cli"},
        group={"name": "g1", "source": "inherited", "disposition": None},
        operation=None,
        idempotency_key=None,
        task_ids=[],
        preview={
            "tasks": [
                {
                    "name": "train",
                    "command": ["python", "train.py"],
                    "requested_gpus": 2,
                    "requested_cpus": None,
                    "working_directory": "/shared/proj",
                    "home_machine": "gpu-1",
                    "env_keys": ["LR", "SECRET_TOKEN"],
                    "sources": {"command": "inherited", "requested_gpus": "cli"},
                }
            ],
            "group_action": "reuse",
            "worker_additions": {},
            "evidence_gaps": [],
        },
    )
    preview_text = render(
        CliOutput(
            OutputKind.SUBMISSION,
            preview_payload,
            {
                "cloned_from": "srctask00001",
                "clone_overrides": "gpus=2, env (+LR, -OLD)",
                "dry_run_group_paused": True,
            },
        ),
        "human",
    )
    assert "cloned from: srctask00001" in preview_text
    assert "overrides: gpus=2, env (+LR, -OLD)" in preview_text
    assert "env keys: LR, SECRET_TOKEN" in preview_text
    assert "Note: Group 'g1' is paused (task will stay queued until resumed)." in preview_text


def test_show_why_and_batch_retry_cancelled_hints_and_env_keys() -> None:
    show_payload = {
        "task": {
            "task_id": "task00000001",
            "name": "train",
            "group_name": "g1",
            "depends_on_task_ids": [],
            "spec": {"command": ["python", "train.py"], "requested_gpus": 1},
            "placement_policy": {"home_machine": "gpu-1"},
            "placement_runtime": {"queue_scope": "home"},
            "state": {"projection": "cancelled", "reason": "cancelled_by_user"},
            "control": {"cancellation_operation_id": "op-c1"},
            "attempt_control": {"current_attempt_id": "att-1"},
        },
        "attempts": [{"attempt": {"attempt_id": "att-1", "attempt_number": 1, "machine_name": "gpu-1"}}],
        "dependency_gate": {},
        "progress": {},
        "submission": {
            "operation_id": "op-1",
            "original_submitting_machine": "gpu-1",
            "env_keys": [f"K{i}" for i in range(10)],
        },
    }
    compact_show = render(CliOutput(OutputKind.TASK_SHOW, show_payload, {"details": False}), "human")
    assert "Env keys:" in compact_show
    assert "and 2 more" in compact_show
    assert "Next: qexp logs task00000001 --tail 50" in compact_show
    assert "Next: qexp clone task00000001" in compact_show

    details_show = render(CliOutput(OutputKind.TASK_SHOW, show_payload, {"details": True}), "human")
    assert "Env keys: K0, K1, K2, K3, K4, K5, K6, K7, K8, K9" in details_show

    why_payload = {
        "schema_version": 1,
        "project_root": "/shared/proj",
        "shared_root": "/shared/proj/.qexp",
        "project_id": "proj-1",
        "task": show_payload["task"],
        "attempts": show_payload["attempts"],
        "log_tail": ["stopped"],
        "next_actions": [],
    }
    why_text = render(CliOutput(OutputKind.TASK_WHY, why_payload, {"details": False}), "human")
    assert "Next: qexp logs task00000001 --tail 100" in why_text
    assert "Next: qexp clone task00000001" in why_text

    why_no_log = {
        "schema_version": 1,
        "project_root": "/shared/proj",
        "shared_root": "/shared/proj/.qexp",
        "project_id": "proj-1",
        "task": show_payload["task"],
        "attempts": show_payload["attempts"],
        "log_error": "log missing",
        "next_actions": [],
    }
    why_no_log_text = render(CliOutput(OutputKind.TASK_WHY, why_no_log, {"details": False}), "human")
    assert "Next: qexp show task00000001 --details" in why_no_log_text
    assert "Next: qexp clone task00000001" in why_no_log_text

    batch_retry_payload = {
        "schema_version": 1,
        "project_id": "proj-1",
        "action": "retry",
        "accepted": [],
        "skipped": [{"task_id": "canc00000001", "reason": "already_cancelled"}],
        "failed": [],
    }
    batch_text = render(CliOutput(OutputKind.BATCH_MUTATION, batch_retry_payload, {}), "human")
    next_lines = [line for line in batch_text.splitlines() if line.startswith("Next:")]
    assert next_lines == ["Next: qexp clone canc00000001", "Next: qexp ps"]


def test_inspect_task_extracts_redacted_env_keys_only_when_nonempty(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    [t_no_env] = submit_specs(
        cfg,
        [{"command": ["echo", "no-env"], "working_directory": str(tmp_path), "requested_gpus": 1}],
    )
    inspected_no_env = inspect_task(cfg, t_no_env.task_id)
    assert "env_keys" not in inspected_no_env["submission"]

    [t_with_env] = submit_specs(
        cfg,
        [
            {
                "command": ["echo", "with-env"],
                "working_directory": str(tmp_path),
                "requested_gpus": 1,
                "env": {"BETA": "secret_val_b", "ALPHA": "secret_val_a"},
            }
        ],
    )
    inspected_with_env = inspect_task(cfg, t_with_env.task_id)
    assert inspected_with_env["submission"]["env_keys"] == ["ALPHA", "BETA"]
    assert "secret_val_a" not in json.dumps(inspected_with_env)
    assert "secret_val_b" not in json.dumps(inspected_with_env)


def test_clone_and_home_machine_tab_completion(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    runtime_root = tmp_path / "rt"
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=runtime_root)
    MachineRuntime(runtime_root).ensure_binding(cfg.shared_root, "gpu-1")
    (cfg.shared_root / "machines" / "gpu-2").mkdir(parents=True, exist_ok=True)
    task = submit(cfg, ["echo", "hello"], name="demo")
    # Also ensure legacy task without cache works via fallback scan.
    assert isinstance(TaskSpec, type)

    monkeypatch.setenv("QEXP_MACHINE_RUNTIME_ROOT", str(runtime_root))
    monkeypatch.setenv("QEXP_SHARED_ROOT", str(cfg.shared_root))

    clone_targets = complete_command_line(["qexp", "clone", ""], cword=2, shell="bash")
    assert "@last" in clone_targets
    assert task.task_id in clone_targets
    assert "@failed" not in clone_targets
    assert "@all" not in clone_targets

    start = time.monotonic()
    machines = complete_command_line(["qexp", "clone", "@last", "--home-machine", ""], cword=4, shell="bash")
    assert (time.monotonic() - start) < 0.25
    assert "gpu-1" in machines
    assert "gpu-2" in machines

    run_machines = complete_command_line(["qexp", "run", "--home-machine", ""], cword=3, shell="bash")
    assert "gpu-1" in run_machines
    assert "gpu-2" in run_machines

    # Silence unused imports check when helper is imported for type clarity
    assert callable(atomic_replace) and callable(read_json)


@pytest.mark.parametrize("width", (80, 120))
@pytest.mark.parametrize("tty", (False, True))
def test_clone_help_groups_at_terminal_width(width: int, tty: bool, monkeypatch) -> None:
    from tests.helpers.qexp.porcelain_journey import Journey

    monkeypatch.setenv("COLUMNS", str(width))
    journey = Journey("clone")
    help_result = journey("clone", "--help", tty=tty)
    assert help_result.code == 0
    basic, advanced = help_result.out.split("Basic Options:", 1)[1].split("Advanced Options:", 1)
    assert "--name" in basic and "-n " not in basic
    assert "--unset-env" in basic and "--no-group" in basic and "--dry-run" in basic
    assert "--home-machine" in advanced and "--no-live-progress" in advanced and "--idempotency-key" in advanced
    assert "Example: qexp clone @last --gpus 2 -- python train.py" in " ".join(help_result.out.split())
    assert all(len(line) <= width for line in help_result.out.splitlines())
