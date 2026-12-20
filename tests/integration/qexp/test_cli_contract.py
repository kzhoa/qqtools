import json
import os
import shlex
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.lifecycle import MachineAgentStartError, MachineAgentStopError, get_machine_agent_status
from qqtools.plugins.qexp.agent.setup import initialize_machine, register_projects
from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.commands.group import create_group
from qqtools.plugins.qexp.layout import load_context
from qqtools.plugins.qexp.runtime.attempt_logs import log_readiness, new_generation
from qqtools.plugins.qexp.runtime.paths import attempt_path
from qqtools.plugins.qexp.runtime.records import AttemptRecord
from qqtools.plugins.qexp.runtime.resources.reservations import active_reservations
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task
from qqtools.plugins.qexp.scheduling.offline_authority import fail_attempt
from tests.helpers.qexp.scheduling import authorize_launch, claim_task

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def _base_args(cfg) -> list[str]:
    machine_runtime_root = cfg.runtime_root.parent / "machine-runtime"
    MachineRuntime(machine_runtime_root).ensure_binding(cfg.shared_root, cfg.machine_name)
    return [
        "--project",
        str(cfg.shared_root),
        "--runtime-root",
        str(cfg.runtime_root),
        "--machine-runtime-root",
        str(machine_runtime_root),
    ]


def _mark_legacy_orphaned(cfg, task, attempt) -> None:
    """Build the supported historical orphan image without expiring new durable ownership."""
    path = attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number)
    stored_attempt = read_json(path)
    stored_attempt["attempt"]["phase"] = "orphaned"
    stored_attempt["attempt"]["timestamps"]["orphaned_at"] = "2026-10-01T00:00:00Z"
    atomic_replace(path, stored_attempt)
    stored_task = load_task(cfg, task.task_id)
    stored_task.state = {"projection": "blocked", "reason": "orphaned_attempt_requires_recovery"}
    stored_task.claim_control["active_claim"] = None
    stored_task.attempt_control["current_attempt_id"] = None
    stored_task.meta["revision"] += 1
    save_task(cfg, stored_task)


def test_explicit_cli_validation_errors_are_structured(tmp_path: Path, capsys) -> None:
    assert main(["agent", "init", "--format=json"]) == 2
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "invalid_argument"

    assert (
        main(
            [
                "--machine-runtime-root",
                str(tmp_path / "machine-runtime"),
                "agent",
                "start",
                "--timeout",
                "0",
                "--format=json",
            ]
        )
        == 2
    )
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "invalid_argument"

    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    assert main([*_base_args(cfg), "retry", task.task_id, "--quiet", "--format=json"]) == 2
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "invalid_argument"


def test_task_cancel_reports_pending_acknowledgement(tmp_path: Path, capsys):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    assert main([*_base_args(cfg), "cancel", "--yes", task.task_id, "--format=json"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["action"] == "cancel"
    assert output["accepted"] == [{"task_id": task.task_id, "reason": "cancellation_requested"}]


def test_prelaunch_cancel_reports_completed_without_pending_acknowledgement(tmp_path: Path, capsys):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    assert main([*_base_args(cfg), "cancel", "--yes", task.task_id, "--format=json"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["accepted"] == [{"task_id": task.task_id, "reason": "cancelled"}]
    assert load_task(cfg, task.task_id).state["projection"] == "cancelled"


def test_blocked_orphan_cancel_reports_blocked_recovery_state(tmp_path: Path, capsys) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    _mark_legacy_orphaned(cfg, task, attempt)

    assert main([*_base_args(cfg), "cancel", "--yes", task.task_id, "--format=json"]) == 0

    output = json.loads(capsys.readouterr().out)
    assert output["accepted"] == [{"task_id": task.task_id, "reason": "cancellation_requested"}]
    assert load_task(cfg, task.task_id).state["projection"] == "blocked"


def test_task_retry_rejects_blocked_orphan_fail_closed(tmp_path: Path, monkeypatch, capsys):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    _mark_legacy_orphaned(cfg, task, attempt)
    monkeypatch.setattr(
        "qqtools.plugins.qexp.cli.porcelain_handlers.ensure_local_agent_active", lambda *_args, **_kwargs: False
    )

    assert main([*_base_args(cfg), "retry", "--yes", task.task_id]) != 0
    assert load_task(cfg, task.task_id).state["projection"] == "blocked"


def test_task_retry_quiet_preserves_task_id_only_output(tmp_path: Path, monkeypatch, capsys) -> None:
    from qqtools.plugins.qexp.scheduling.offline_authority import fail_attempt

    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    assert fail_attempt(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token, "test_failure")
    monkeypatch.setattr(
        "qqtools.plugins.qexp.cli.porcelain_handlers.ensure_local_agent_active", lambda *_args, **_kwargs: False
    )

    assert main([*_base_args(cfg), "retry", task.task_id, "--quiet", "--yes"]) == 0

    captured = capsys.readouterr()
    assert captured.out == f"{task.task_id}\n"
    assert captured.err == ""


def test_clean_cli_reports_dry_run_candidates(tmp_path: Path, capsys):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    assert fail_attempt(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token, "test_failure")
    assert main([*_base_args(cfg), "admin", "clean", "--task-id", task.task_id, "--dry-run", "--format=json"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["candidates"] == [task.task_id]
    assert output["removed"] == []
    assert output["outcome"] == "preview"
    assert output["deletion"] == "none"
    assert output["deletion_performed"] is False
    assert output["candidate_count"] == 1
    assert output["removed_count"] == 0


def test_clean_help_documents_group_scope_and_work_directory_boundary(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["admin", "clean", "--help"])

    assert exc_info.value.code == 0
    output = capsys.readouterr().out
    assert "--group GROUP" in output
    assert "preserving experiment work directories" in output


def test_help_explains_existing_project_machine_join_and_context_only_use(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["--help"])

    assert exc_info.value.code == 0
    top_level_output = " ".join(capsys.readouterr().out.split())
    assert "qexp agent init --machine NAME" in top_level_output
    assert "qexp project register PATH" in top_level_output
    assert "qexp use only saves local CLI" in top_level_output

    with pytest.raises(SystemExit) as exc_info:
        main(["agent", "init", "--help"])

    assert exc_info.value.code == 0
    init_output = " ".join(capsys.readouterr().out.split())
    assert "local machine identity and global agent policy" in init_output
    assert "qexp project register" in init_output

    with pytest.raises(SystemExit) as exc_info:
        main(["use", "--help"])

    assert exc_info.value.code == 0
    use_output = " ".join(capsys.readouterr().out.split())
    assert "does not initialize a shared root" in use_output
    assert "or register the project with the local machine agent" in use_output


@pytest.mark.parametrize("output_format", ["human", "json"])
def test_use_context_save_failure_is_bounded_and_format_independent(
    tmp_path: Path, monkeypatch, capsys, output_format: str
) -> None:
    shared_root = tmp_path / ".qexp"
    (shared_root / "project").mkdir(parents=True, exist_ok=True)
    (shared_root / "project" / "identity.json").write_text(
        json.dumps({"project": {"project_id": "proj-save-fail", "shared_root": str(shared_root)}}),
        encoding="utf-8",
    )

    def fail_save_context(*args, **kwargs):
        raise OSError(30, "Read-only file system", "/readonly/.qqtools/qexp-context.json")

    monkeypatch.setattr("qqtools.plugins.qexp.saved_context.save_context", fail_save_context)

    assert main(["use", "--project", str(shared_root), "--format", output_format]) == 1

    captured = capsys.readouterr()
    if output_format == "json":
        error = json.loads(captured.out)["error"]
        assert error["code"] == "context_write_failed"
        assert "Read-only file system" in error["message"]
        assert captured.err == ""
    else:
        assert captured.out == ""
        assert "Read-only file system" in captured.err


def test_concurrent_use_writers_publish_complete_contexts(tmp_path, monkeypatch):
    import os
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from qqtools.plugins.qexp import saved_context

    locator = tmp_path / "context.json"
    monkeypatch.setattr(saved_context, "_CONTEXT_PATH", locator)
    barrier = Barrier(2)
    replace = os.replace

    def overlap_replaces(source, destination):
        if destination == locator:
            barrier.wait(timeout=5)
        return replace(source, destination)

    monkeypatch.setattr(os, "replace", overlap_replaces)
    roots = [tmp_path / name / ".qexp" for name in ("a", "b")]
    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(saved_context.save_context, roots)) == [locator, locator]
    assert saved_context.load_context() in [{"shared_root": str(root)} for root in roots]


def test_use_saves_only_a_stable_shared_root_and_show_has_a_fixed_contract(tmp_path: Path, monkeypatch, capsys) -> None:
    context_path = tmp_path / "context.json"
    monkeypatch.setattr("qqtools.plugins.qexp.saved_context._CONTEXT_PATH", context_path)
    project = tmp_path / "project" / ".qexp"
    (project / "project").mkdir(parents=True, exist_ok=True)
    (project / "project" / "identity.json").write_text(
        json.dumps({"project": {"project_id": "proj-contract", "shared_root": str(project)}}),
        encoding="utf-8",
    )
    other_directory = tmp_path / "other"
    other_directory.mkdir()
    monkeypatch.chdir(tmp_path)

    assert main(["use", "--project", "project/.qexp"]) == 0
    assert f"Selected default project: {project.parent} (" in capsys.readouterr().out
    assert json.loads(context_path.read_text(encoding="utf-8")) == {"shared_root": str(project)}
    monkeypatch.chdir(other_directory)
    assert main(["use", "--show", "--format=json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"shared_root": str(project)}
    assert load_context() == {"shared_root": str(project)}


@pytest.mark.parametrize("output_format", ["human", "json"])
def test_unexpected_handler_runtime_error_is_not_downgraded(tmp_path: Path, monkeypatch, output_format: str) -> None:
    monkeypatch.setattr(
        "qqtools.plugins.qexp.cli.local_handlers.get_machine_agent_status",
        lambda _runtime: (_ for _ in ()).throw(RuntimeError("programming defect")),
    )

    with pytest.raises(RuntimeError, match="programming defect"):
        main(
            [
                "--machine-runtime-root",
                str(tmp_path / "machine-runtime"),
                "agent",
                "status",
                "--format",
                output_format,
            ]
        )


def test_use_rejects_global_identity_assertion_without_writing_context(tmp_path: Path, monkeypatch, capsys) -> None:
    context_path = tmp_path / "context.json"
    monkeypatch.setattr("qqtools.plugins.qexp.saved_context._CONTEXT_PATH", context_path)
    root = tmp_path / "project" / ".qexp"

    assert main(["--expect-machine", "gpu-1", "use", "--project", str(root), "--format=json"]) == 2
    assert "does not accept a machine identity assertion" in json.loads(capsys.readouterr().out)["error"]["message"]
    assert not context_path.exists()


def test_use_rejects_subcommand_identity_assertion_without_writing_context(tmp_path: Path, monkeypatch) -> None:
    context_path = tmp_path / "context.json"
    monkeypatch.setattr("qqtools.plugins.qexp.saved_context._CONTEXT_PATH", context_path)
    root = tmp_path / "project" / ".qexp"

    assert main(["use", "--project", str(root), "--expect-machine", "gpu-1", "--format=json"]) == 2
    assert not context_path.exists()


def test_use_mode_conflicts_and_malformed_context_fail_without_rewriting(tmp_path: Path, monkeypatch, capsys) -> None:
    context_path = tmp_path / "context.json"
    monkeypatch.setattr("qqtools.plugins.qexp.saved_context._CONTEXT_PATH", context_path)
    context_path.write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError, match="Expected JSON object"):
        main(["use", "--show"])
    assert main(["use", "--project", str(tmp_path / ".qexp"), "--show"]) == 2
    assert "exactly one" in capsys.readouterr().err
    assert main(["use", "--clear", "--expect-machine", "gpu-1", "--format=json"]) == 2
    assert context_path.read_text(encoding="utf-8") == "[]"


def test_use_clear_is_idempotent_and_empty_show_is_explicit(tmp_path: Path, monkeypatch, capsys) -> None:
    context_path = tmp_path / "context.json"
    monkeypatch.setattr("qqtools.plugins.qexp.saved_context._CONTEXT_PATH", context_path)

    assert main(["use", "--clear"]) == 0
    assert "clear" in capsys.readouterr().out.lower()
    assert main(["use", "--show"]) == 0
    assert capsys.readouterr().out == "Saved Project: none (cwd discovery applies inside a Project)\n"


def test_unbound_context_allows_reads_but_mutations_explain_join_and_recovery(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    context_path = tmp_path / "context.json"
    monkeypatch.setattr("qqtools.plugins.qexp.saved_context._CONTEXT_PATH", context_path)
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    assert main(["use", "--project", str(cfg.shared_root)]) == 0

    assert main(["task", "list", "--format=json"]) == 0
    assert main(["run", "--no-activate", "--", "echo", "blocked"]) == 2
    error = capsys.readouterr().err
    command = next(line for line in error.splitlines() if line.startswith("qexp ") and "project register" in line)
    assert shlex.split(command) == [
        "qexp",
        "--machine-runtime-root",
        os.environ["QEXP_MACHINE_RUNTIME_ROOT"],
        "project",
        "register",
        str(cfg.project_root),
    ]
    assert not list((cfg.shared_root / "tasks").glob("*.json"))


def test_submit_requires_explicit_project_registration(tmp_path: Path, capsys):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    pid_path = cfg.runtime_root / "agent" / "agent.pid"
    pid_path.parent.mkdir(parents=True, exist_ok=True)
    pid_path.write_text("not-a-pid", encoding="utf-8")

    args = [
        "--project",
        str(cfg.shared_root),
        "--runtime-root",
        str(cfg.runtime_root),
        "--machine-runtime-root",
        str(tmp_path / "machine-runtime"),
        "run",
        "--",
        "echo",
        "ok",
    ]
    assert main(args) == 2
    error = capsys.readouterr().err
    command = next(line for line in error.splitlines() if line.startswith("qexp ") and "project register" in line)
    assert shlex.split(command) == [
        "qexp",
        "--machine-runtime-root",
        str(tmp_path / "machine-runtime"),
        "project",
        "register",
        str(cfg.project_root),
    ]


def test_agent_run_reports_foreground_start(tmp_path: Path, monkeypatch, capsys):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    from qqtools.plugins.qexp.agent.context import MachineRuntime

    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "gpu-1")
    runtime.add_binding(cfg.shared_root, cfg.machine_name)
    received = []

    def run_foreground(machine_runtime):
        assert machine_runtime.root == runtime.root
        received.append("manual_run")

    monkeypatch.setattr("qqtools.plugins.qexp.agent.lifecycle.run_machine_agent_loop", run_foreground)

    assert main(["--machine-runtime-root", str(runtime.root), "agent", "run"]) == 0
    assert received == ["manual_run"]
    assert capsys.readouterr().out == ""


def test_agent_run_already_running_is_operational(tmp_path: Path, monkeypatch, capsys) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "gpu-1")
    runtime.add_binding(cfg.shared_root, cfg.machine_name)
    monkeypatch.setattr(
        "qqtools.plugins.qexp.agent.lifecycle.run_machine_agent_loop",
        lambda _runtime: (_ for _ in ()).throw(MachineAgentStartError("already running")),
    )

    assert main(["--machine-runtime-root", str(runtime.root), "agent", "run"]) == 1
    assert "already running" in capsys.readouterr().err


def test_agent_run_has_no_finite_readiness_record(tmp_path: Path, monkeypatch, capsys):
    runtime_root = tmp_path / "machine-runtime"
    runtime = MachineRuntime(runtime_root)
    initialize_machine(runtime, "gpu-1")
    entered: list[Path] = []
    monkeypatch.setattr(
        "qqtools.plugins.qexp.agent.lifecycle.run_machine_agent_loop",
        lambda selected: entered.append(selected.root),
    )

    assert main(["--machine-runtime-root", str(runtime_root), "agent", "run"]) == 0
    assert entered == [runtime_root]
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "argv",
    [
        ["agent", "run", "--format=json"],
        ["--format=json", "agent", "run"],
    ],
)
def test_agent_run_rejects_format_before_runtime_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, argv: list[str]
) -> None:
    monkeypatch.setattr(
        "qqtools.plugins.qexp.cli.local_handlers.capture_readiness_snapshot",
        lambda _runtime: pytest.fail("format rejection performed a readiness read"),
    )
    monkeypatch.setattr(
        "qqtools.plugins.qexp.agent.lifecycle.run_machine_agent_loop",
        lambda _runtime: pytest.fail("format rejection entered the agent loop"),
    )

    assert main(["--machine-runtime-root", str(tmp_path / "machine-runtime"), *argv]) == 2


@pytest.mark.parametrize(
    "argv",
    [
        ["logs", "task-1", "--format=json"],
        ["--format=human", "logs", "task-1"],
        ["show", "task-1", "--watch", "--format=human"],
        ["--format=json", "show", "task-1", "--watch"],
    ],
)
def test_raw_and_continuous_task_commands_reject_format_before_project_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, argv: list[str]
) -> None:
    monkeypatch.setattr(
        "qqtools.plugins.qexp.cli.dispatch._resolve_cfg",
        lambda *_args, **_kwargs: pytest.fail("format rejection resolved Project state"),
    )

    assert main(["--machine-runtime-root", str(tmp_path / "machine-runtime"), *argv]) == 2


def test_init_rejects_project_runtime_root_after_cutover(tmp_path: Path, capsys) -> None:
    assert main(["--runtime-root", str(tmp_path / "runtime"), "agent", "init", "--machine", "gpu-1"]) == 2
    captured = capsys.readouterr()
    assert "does not accept --runtime-root" in captured.err


def test_submit_requests_local_agent_activation(tmp_path: Path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    reasons: list[str] = []
    monkeypatch.setattr(
        "qqtools.plugins.qexp.cli.submission.ensure_local_agent_active",
        lambda cfg, *, reason, **kwargs: reasons.append(reason) or True,
    )

    assert main([*_base_args(cfg), "run", "--", "echo", "ok"]) == 0
    assert reasons == ["submit"]


def test_submit_without_activation_persists_task_and_skips_local_agent(tmp_path: Path, monkeypatch, capsys):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    reasons: list[str] = []
    monkeypatch.setattr(
        "qqtools.plugins.qexp.cli.submission.ensure_local_agent_active",
        lambda cfg, *, reason, **kwargs: reasons.append(reason) or True,
    )

    assert main([*_base_args(cfg), "run", "--no-activate", "--quiet", "--", "echo", "ok"]) == 0
    task_id = capsys.readouterr().out.strip()

    assert reasons == []
    assert load_task(cfg, task_id).state["projection"] == "queued"


def test_submit_without_activation_does_not_start_local_agent(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")

    machine = MachineRuntime(cfg.runtime_root.parent / "machine-runtime")
    initialize_machine(machine, cfg.machine_name)
    assert get_machine_agent_status(machine)["is_running"] is False
    assert main([*_base_args(cfg), "run", "--no-activate", "--", "echo", "ok"]) == 0
    assert get_machine_agent_status(machine)["is_running"] is False


def test_batch_submit_requests_local_agent_activation(tmp_path: Path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    create_group(cfg, "demo")
    manifest = tmp_path / "runs.yaml"
    manifest.write_text("tasks:\n  - command: ['echo', 'ok']\n", encoding="utf-8")
    reasons: list[str] = []
    monkeypatch.setattr(
        "qqtools.plugins.qexp.cli.submission.ensure_local_agent_active",
        lambda cfg, *, reason, **kwargs: reasons.append(reason) or True,
    )

    assert main([*_base_args(cfg), "run", "--file", str(manifest), "--group", "demo"]) == 0
    assert reasons == ["submit"]


def test_retry_requests_local_agent_activation(tmp_path: Path, monkeypatch):
    cfg = init_shared_root(
        tmp_path / ".qexp",
        "gpu-1",
        runtime_root=tmp_path / "rt",
    )
    task = submit(cfg, ["echo", "ok"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    assert fail_attempt(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token, "test_failure")
    reasons: list[str] = []
    monkeypatch.setattr(
        "qqtools.plugins.qexp.cli.porcelain_handlers.ensure_local_agent_active",
        lambda cfg, *, reason, **kwargs: reasons.append(reason) or True,
    )

    assert main([*_base_args(cfg), "retry", task.task_id]) == 0
    assert reasons == ["retry"]


def test_retry_can_explicitly_supersede_exact_live_durable_attempt(tmp_path: Path, monkeypatch, capsys):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["sleep", "60"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    path = attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number)
    running_attempt = AttemptRecord.from_dict(read_json(path))
    log = cfg.shared_root / "logs" / task.task_id / f"{attempt.attempt_id}.log"
    log.parent.mkdir(exist_ok=True)
    log.touch()
    running_attempt.process["log_references"] = [str(log)]
    running_attempt.phase = "running"
    running_attempt.process.update(
        {
            "process_group_id": 9876,
            "process_group_start_time_ticks": 123,
        }
    )
    atomic_replace(path, running_attempt.to_dict())
    running_task = load_task(cfg, task.task_id)
    running_task.claim_control["active_claim"]["launch_state"] = "running"
    running_task.state = {"projection": "running", "reason": "running"}
    running_task.meta["revision"] += 1
    save_task(cfg, running_task)
    original_epoch = running_task.claim_control["fencing_epoch"]
    monkeypatch.setattr(
        "qqtools.plugins.qexp.cli.porcelain_handlers.ensure_local_agent_active",
        lambda *_args, **_kwargs: True,
    )

    argv = [
        *_base_args(cfg),
        "retry",
        task.task_id,
        "--supersede-attempt",
        attempt.attempt_id,
        "--format=json",
    ]
    assert main(argv) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["superseded_attempt_id"] == attempt.attempt_id
    assert output["terminate_old_process"] is False
    assert output["duplicate_execution_risk"] is True
    assert "may still be running" in output["warning"]
    assert "external output" in output["warning"]

    superseded = load_task(cfg, task.task_id)
    receipt = superseded.attempt_control["last_supersession"]
    assert superseded.state == {
        "phase_changed_at": ANY,
        "projection": "queued",
        "reason": "attempt_superseded_by_retry",
    }
    assert superseded.claim_control["active_claim"] is None
    assert superseded.claim_control["fencing_epoch"] == original_epoch + 1
    assert superseded.attempt_control["current_attempt_id"] is None
    assert receipt["attempt_id"] == attempt.attempt_id
    assert receipt["terminate_old_process"] is False
    assert receipt["duplicate_risk_acknowledged"] is True
    historical = AttemptRecord.from_dict(read_json(path))
    assert historical.phase == "running"
    assert historical.authorization["ownership_superseded"]["operation_id"] == receipt["operation_id"]
    assert len(active_reservations(cfg.runtime_root)) == 1

    # Exact replay returns the committed operation and does not advance fencing again.
    assert main(argv) == 0
    capsys.readouterr()
    replayed = load_task(cfg, task.task_id)
    assert replayed.claim_control["fencing_epoch"] == original_epoch + 1
    assert replayed.attempt_control["last_supersession"] == receipt
    assert len(active_reservations(cfg.runtime_root)) == 1

    successor = claim_task(cfg, task.task_id, [1])
    assert successor is not None
    assert authorize_launch(cfg, task.task_id, successor.attempt_id, successor.current_fencing_token)
    second_argv = [successor.attempt_id if item == attempt.attempt_id else item for item in argv]
    assert main(second_argv) == 0
    capsys.readouterr()
    after_second = load_task(cfg, task.task_id)
    second_receipt = after_second.attempt_control["last_supersession"]
    assert main(argv) == 0
    historical_output = json.loads(capsys.readouterr().out)
    assert historical_output["superseded_attempt_id"] == attempt.attempt_id
    assert load_task(cfg, task.task_id).to_dict() == after_second.to_dict()
    assert load_task(cfg, task.task_id).attempt_control["last_supersession"] == second_receipt
    assert len(active_reservations(cfg.runtime_root)) == 2


def test_group_resume_requests_local_agent_activation(tmp_path: Path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    main([*_base_args(cfg), "group", "create", "demo"])
    main([*_base_args(cfg), "group", "pause", "demo"])
    reasons: list[str] = []
    monkeypatch.setattr(
        "qqtools.plugins.qexp.cli.project_handlers.ensure_local_agent_active",
        lambda cfg, *, reason, **kwargs: reasons.append(reason) or True,
    )

    assert main([*_base_args(cfg), "group", "resume", "demo"]) == 0
    assert reasons == ["group-resume"]


def test_group_retry_failed_skips_blocked_orphans_and_requests_activation(tmp_path: Path, monkeypatch, capsys):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    create_group(cfg, "demo")
    failed_task = submit(cfg, ["echo", "failed"], group="demo")
    failed_attempt = claim_task(cfg, failed_task.task_id, [0])
    assert failed_attempt is not None
    assert fail_attempt(
        cfg, failed_task.task_id, failed_attempt.attempt_id, failed_attempt.current_fencing_token, "test_failure"
    )
    blocked_task = submit(cfg, ["echo", "blocked"], group="demo")
    orphaned_attempt = claim_task(cfg, blocked_task.task_id, [0])
    assert orphaned_attempt is not None
    assert authorize_launch(
        cfg, blocked_task.task_id, orphaned_attempt.attempt_id, orphaned_attempt.current_fencing_token
    )
    _mark_legacy_orphaned(cfg, blocked_task, orphaned_attempt)
    reasons: list[str] = []
    monkeypatch.setattr(
        "qqtools.plugins.qexp.cli.project_handlers.ensure_local_agent_active",
        lambda cfg, *, reason, **kwargs: reasons.append(reason) or True,
    )

    assert main([*_base_args(cfg), "group", "retry", "demo"]) == 0
    assert reasons == ["group-retry"]
    assert load_task(cfg, failed_task.task_id).state["projection"] == "queued"
    assert load_task(cfg, blocked_task.task_id).state["projection"] == "blocked"
    output = capsys.readouterr().out
    assert "Retried: 1" in output
    assert failed_task.task_id in output
    assert "Blocked: 1" in output


def test_agent_stop_returns_structured_status(tmp_path: Path, monkeypatch, capsys):
    runtime_root = tmp_path / "machine-runtime"
    monkeypatch.setattr(
        "qqtools.plugins.qexp.cli.local_handlers.stop_machine_agent",
        lambda _runtime: False,
    )
    monkeypatch.setattr(
        "qqtools.plugins.qexp.cli.local_handlers.get_machine_agent_status",
        lambda runtime: {
            "machine_runtime_root": str(runtime.root),
            "agent_state": "stopped",
            "pid": None,
            "is_running": False,
            "projects": [],
        },
    )

    assert main(["--machine-runtime-root", str(runtime_root), "agent", "stop", "--format=json"]) == 0
    assert json.loads(capsys.readouterr().out)["action"] == "already_stopped"


def test_agent_start_and_stop_named_process_failures_are_operational(tmp_path: Path, monkeypatch, capsys) -> None:
    runtime_root = tmp_path / "machine-runtime"
    monkeypatch.setattr(
        "qqtools.plugins.qexp.cli.local_handlers.capture_readiness_snapshot",
        lambda _runtime: {"project_ids": ["project-1"]},
    )
    monkeypatch.setattr(
        "qqtools.plugins.qexp.cli.local_handlers.MachineRuntime.load_registry",
        lambda _runtime: (1, [SimpleNamespace(project_id="project-1", enabled=True)]),
    )
    monkeypatch.setattr(
        "qqtools.plugins.qexp.cli.local_handlers.evaluate_readiness",
        lambda *_args: {"ready": False},
    )
    monkeypatch.setattr(
        "qqtools.plugins.qexp.cli.local_handlers.ensure_machine_agent_started",
        lambda _runtime: (_ for _ in ()).throw(MachineAgentStartError("spawn denied")),
    )

    assert main(["--machine-runtime-root", str(runtime_root), "agent", "start", "--format=json"]) == 1
    assert "spawn denied" in json.loads(capsys.readouterr().out)["error"]["message"]

    monkeypatch.setattr(
        "qqtools.plugins.qexp.cli.local_handlers.stop_machine_agent",
        lambda _runtime: (_ for _ in ()).throw(MachineAgentStopError("stop timed out")),
    )
    assert main(["--machine-runtime-root", str(runtime_root), "agent", "stop", "--format=json"]) == 1
    assert "stop timed out" in json.loads(capsys.readouterr().out)["error"]["message"]


def test_unexpected_setup_runtime_error_is_not_downgraded(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        "qqtools.plugins.qexp.cli.local_handlers.initialize_project",
        lambda _path: (_ for _ in ()).throw(RuntimeError("programming defect")),
    )

    with pytest.raises(RuntimeError, match="programming defect"):
        main(["project", "init", str(tmp_path / "project")])


def test_project_register_uninitialized_machine_is_operational(tmp_path: Path, capsys) -> None:
    assert (
        main(
            [
                "--machine-runtime-root",
                str(tmp_path / "machine-runtime"),
                "project",
                "register",
                str(tmp_path / "project"),
                "--format=json",
            ]
        )
        == 1
    )

    error = json.loads(capsys.readouterr().out)["error"]
    assert error["code"] == "operational_failure"
    assert "qexp agent init --machine NAME" in error["message"]


def test_agent_restart_returns_structured_status(tmp_path: Path, monkeypatch, capsys):
    runtime_root = tmp_path / "machine-runtime"

    class FakeProcess:
        pid = 987
        previous_pid = 432

    monkeypatch.setattr(
        "qqtools.plugins.qexp.cli.local_handlers.restart_machine_agent",
        lambda _runtime: FakeProcess(),
    )
    monkeypatch.setattr(
        "qqtools.plugins.qexp.cli.local_handlers.get_machine_agent_status",
        lambda runtime: {
            "machine_runtime_root": str(runtime.root),
            "agent_state": "active",
            "pid": 432,
            "is_running": True,
            "projects": [],
        },
    )

    assert main(["--machine-runtime-root", str(runtime_root), "agent", "restart", "--format=json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["pid"] == 987
    assert payload["previous_pid"] == 432
    assert payload["machine_runtime_root"] == str(runtime_root)


def test_machine_agent_status_rejects_an_uninitialized_runtime(tmp_path: Path, capsys) -> None:
    runtime_root = tmp_path / "machine-runtime"

    assert main(["--machine-runtime-root", str(runtime_root), "agent", "status", "--format=json"]) == 1
    output = capsys.readouterr()
    assert not output.err
    error = json.loads(output.out)["error"]
    assert error["code"] == "operational_failure"
    assert "qexp agent init --machine NAME" in error["message"]
    assert shlex.split(error["next_action"]) == [
        "qexp",
        "--machine-runtime-root",
        str(runtime_root),
        "agent",
        "init",
        "--machine",
        "NAME",
    ]


def test_read_only_task_list_does_not_initialize_machine_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    from qqtools.plugins.qexp.agent.context import MACHINE_RUNTIME_ENV

    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    machine_runtime_root = tmp_path / "unused-machine-runtime"
    monkeypatch.setenv(MACHINE_RUNTIME_ENV, str(machine_runtime_root))

    assert main([*_base_args(cfg), "task", "list", "--format=json"]) == 0

    assert json.loads(capsys.readouterr().out) == []
    assert not machine_runtime_root.exists()


def test_legacy_project_requires_explicit_migration(tmp_path: Path, monkeypatch, capsys) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "legacy-runtime")
    runtime_root = tmp_path / "machine-runtime"
    initialize_machine(MachineRuntime(runtime_root), "gpu-1")
    record_path = cfg.shared_root / "machines" / cfg.machine_name / "machine.json"
    registered = register_projects(MachineRuntime(runtime_root), [cfg.shared_root])
    assert registered["projects"][0]["status"] == "registered"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["machine"].pop("agent_runtime")
    record_path.write_text(json.dumps(record), encoding="utf-8")
    base = ["--machine-runtime-root", str(runtime_root), "agent"]
    monkeypatch.setattr(
        "qqtools.plugins.qexp.cli.local_handlers.ensure_machine_agent_started",
        lambda _runtime: (None, {}),
    )

    assert main([*base, "start", "--timeout", "0.1"]) == 2
    output = capsys.readouterr().out
    assert "Unsupported qexp schema" in output
    assert "expected schema 7" in output
    assert "admin migrate agent" not in output


def test_global_agent_status_and_stop_do_not_require_project_context(tmp_path: Path, monkeypatch, capsys) -> None:
    runtime_root = tmp_path / "machine-runtime"
    machine_status = {
        "machine_runtime_root": str(runtime_root),
        "agent_state": "active",
        "is_running": True,
        "pid": 4321,
        "registry_revision": 1,
        "projects": [],
        "upgrade": {"projects": []},
    }
    monkeypatch.setattr(
        "qqtools.plugins.qexp.cli.local_handlers.get_machine_agent_status", lambda _runtime: machine_status
    )
    monkeypatch.setattr("qqtools.plugins.qexp.cli.local_handlers.stop_machine_agent", lambda _runtime: True)

    assert main(["--machine-runtime-root", str(runtime_root), "agent", "status", "--format=json"]) == 0
    assert json.loads(capsys.readouterr().out)["agent_state"] == "active"

    assert main(["--machine-runtime-root", str(runtime_root), "agent", "stop", "--format=json"]) == 0
    assert json.loads(capsys.readouterr().out)["action"] == "stopped"


def test_explicit_machine_runtime_root_submits_through_global_activation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    from qqtools.plugins.qexp.agent.context import MachineRuntime

    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "legacy-runtime")
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    runtime.add_binding(cfg.shared_root, cfg.machine_name)
    monkeypatch.setattr(
        "qqtools.plugins.qexp.cli.submission.ensure_local_agent_active",
        lambda _cfg, *, reason, machine_runtime: machine_runtime.root == runtime.root and reason == "submit",
    )

    assert (
        main(
            [
                "--project",
                str(cfg.shared_root),
                "--runtime-root",
                str(cfg.runtime_root),
                "--machine-runtime-root",
                str(runtime.root),
                "run",
                "--",
                "echo",
                "ok",
            ]
        )
        == 0
    )
    assert capsys.readouterr().out.strip()


def test_managed_doctor_reads_project_local_process_evidence(tmp_path: Path, capsys) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "legacy-runtime")
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
    process_path = runtime.project_paths(binding.project_id)["processes"] / "missing.json"
    atomic_replace(process_path, {"process": {"task_id": "missing-task"}})

    result = main(
        [
            *_base_args(cfg),
            "--machine-runtime-root",
            str(runtime.root),
            "admin",
            "check",
            "--format=json",
        ]
    )

    output = json.loads(capsys.readouterr().out)
    assert result == 0
    assert any(issue["code"] == "process_manifest_task_missing" for issue in output["issues"])


@pytest.mark.parametrize("proof_state", ["missing", "stale", "malformed"])
def test_submit_requires_current_project_log_readiness(tmp_path: Path, capsys, proof_state: str):
    cfg = init_shared_root(tmp_path / ".qexp", "owner", runtime_root=tmp_path / "rt")
    args = _base_args(cfg)
    queued = submit(cfg, ["true"])
    proof = cfg.shared_root / "schema" / "attempt-log-readiness.json"
    verified = proof.read_bytes()
    if proof_state == "missing":
        proof.unlink()
    elif proof_state == "stale":
        record = read_json(proof)
        record["attempt_logs"]["generation"] = "0" * 32
        atomic_replace(proof, record)
    else:
        proof.write_bytes(b"{")
    before = {
        path.relative_to(cfg.shared_root): path.read_bytes() for path in cfg.shared_root.rglob("*") if path.is_file()
    }
    submit_args = [*args, "run", "--no-activate", "--format=json", "--", "true"]

    with pytest.raises(RuntimeError, match="Attempt log readiness"):
        submit(cfg, ["true"])
    assert claim_task(cfg, queued.task_id, [0]) is None
    assert main(submit_args) != 0
    result = capsys.readouterr()
    assert "Attempt log readiness" in result.out + result.err
    after = {
        path.relative_to(cfg.shared_root): path.read_bytes() for path in cfg.shared_root.rglob("*") if path.is_file()
    }
    assert after == before

    proof.write_bytes(verified)
    assert main(submit_args) == 0
    assert json.loads(capsys.readouterr().out)["outcome"] == "committed"


def test_submit_cli_replays_committed_operation_during_current_log_incident(tmp_path: Path, capsys):
    cfg = init_shared_root(tmp_path / ".qexp", "owner", runtime_root=tmp_path / "rt")
    args = _base_args(cfg)
    replay_args = [
        *args,
        "run",
        "--no-activate",
        "--format=json",
        "--idempotency-key",
        "accepted",
        "--",
        "true",
    ]
    assert main(replay_args) == 0
    first = json.loads(capsys.readouterr().out)
    readiness = log_readiness(cfg.shared_root)
    generation = new_generation()
    generation["attempt_log_generation"]["previously_verified_generation"] = readiness["generation"]
    atomic_replace(cfg.shared_root / "schema" / "attempt-log-generation.json", generation)

    assert main(replay_args) == 0
    replay = json.loads(capsys.readouterr().out)
    assert replay["operation"]["id"] == first["operation"]["id"]
    assert replay["task_ids"] == first["task_ids"]

    fresh_args = [
        *args,
        "run",
        "--no-activate",
        "--format=json",
        "--idempotency-key",
        "new",
        "--",
        "true",
    ]
    assert main(fresh_args) != 0
    result = capsys.readouterr()
    assert "current Attempt log is unavailable" in result.out + result.err


def test_unregistered_machine_submits_without_activation_then_enrolls(tmp_path, capsys):
    from qqtools.plugins.qexp.agent.setup import initialize_project

    root = tmp_path / "project"
    initialize_project(root)
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "newcomer")
    args = ["--machine-runtime-root", str(runtime.root)]
    assert main([*args, "--project", str(root), "run", "--no-activate", "--format=json", "--", "true"]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["outcome"] == "committed" and len(receipt["task_ids"]) == 1
    registration = root / ".qexp/machines/newcomer/registration.json"
    assert not registration.exists()
    assert main([*args, "project", "register", str(root), "--format=json"]) == 0
    assert read_json(registration)["registration"]["version"] == 1


@pytest.mark.parametrize(
    "damage", ["missing", "conflicting_annotation", "conflicting_receipt", "numeric_acknowledgement"]
)
def test_supersession_replay_repairs_only_missing_evidence(tmp_path, damage):
    from qqtools.plugins.qexp.commands.task import retry

    cfg = init_shared_root(tmp_path / ".qexp", "host", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["true"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    retry(cfg, task.task_id, supersede_attempt=attempt.attempt_id)
    path = attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number)
    original = read_json(path)["attempt"]["authorization"]
    record = read_json(path)
    evidence = record["attempt"]["authorization"]
    if damage == "missing":
        del evidence["ownership_superseded"]
        del evidence["supersession_receipt"]
    elif damage == "numeric_acknowledgement":
        evidence["supersession_receipt"]["duplicate_risk_acknowledged"] = 1
    else:
        field = "ownership_superseded" if damage == "conflicting_annotation" else "supersession_receipt"
        evidence[field]["operation_id"] = "conflict"
    atomic_replace(path, record)
    if damage == "missing":
        retry(cfg, task.task_id, supersede_attempt=attempt.attempt_id)
        assert read_json(path)["attempt"]["authorization"] == original
    else:
        with pytest.raises(ValueError, match="conflicting"):
            retry(cfg, task.task_id, supersede_attempt=attempt.attempt_id)
        assert read_json(path) == record


def test_retry_supersede_attempt_and_quiet_validation_contracts(tmp_path: Path, monkeypatch, capsys) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    t1 = submit(cfg, ["echo", "1"])
    t2 = submit(cfg, ["echo", "2"])
    attempt = claim_task(cfg, t1.task_id, [0])
    assert attempt is not None
    assert authorize_launch(cfg, t1.task_id, attempt.attempt_id, attempt.current_fencing_token)
    assert fail_attempt(cfg, t1.task_id, attempt.attempt_id, attempt.current_fencing_token, "fail")

    # --supersede-attempt rejects @failed and multi-target selection.
    assert main([*_base_args(cfg), "retry", "@failed", "--supersede-attempt", attempt.attempt_id, "--format=json"]) == 2
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "invalid_argument"
    assert main([*_base_args(cfg), "retry", t1.task_id, t2.task_id, "--supersede-attempt", attempt.attempt_id]) == 2
    capsys.readouterr()

    # --quiet accepts --no-input and prints accepted IDs one per line.
    monkeypatch.setattr(
        "qqtools.plugins.qexp.cli.porcelain_handlers.ensure_local_agent_active",
        lambda *_args, **_kwargs: False,
    )
    assert main([*_base_args(cfg), "retry", t1.task_id, "--quiet", "--no-input"]) == 0
    captured = capsys.readouterr()
    assert captured.out == f"{t1.task_id}\n"
    assert captured.err == ""


def test_wait_json_error_envelope_and_exact_resolution(tmp_path: Path, capsys) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"], name="unique_name")

    # Parser error with `--group g1` does not treat `g1` as `task_id`.
    assert main([*_base_args(cfg), "wait", "--group", "g1", "--timeout", "bad", "--json"]) == 2
    err_payload = json.loads(capsys.readouterr().out)
    assert err_payload["task_id"] is None
    assert err_payload["error"]["code"] == "invalid_input"

    # `wait --json <name>` uses exact resolution and does not match by name.
    assert main([*_base_args(cfg), "wait", "unique_name", "--json"]) == 6
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "task_missing"
    assert main([*_base_args(cfg), "wait", task.task_id, "--timeout", "0", "--json"]) == 4
    wait_payload = json.loads(capsys.readouterr().out)
    assert wait_payload["task_id"] == task.task_id


def test_completion_cli_and_complete_subprocess_zero_heavy_imports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import subprocess
    import sys

    src_root = Path(__file__).resolve().parents[3] / "src"
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()
    cfg = init_shared_root(proj_dir / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    runtime = MachineRuntime(tmp_path / "machine-rt")
    initialize_machine(runtime, "gpu-1")
    register_projects(runtime, [cfg.shared_root])
    task = submit(cfg, ["echo", "ok"], name="comp-task", group="comp-group")

    with pytest.raises(SystemExit) as help_exc:
        main(["--help"])
    assert help_exc.value.code == 0
    help_text = capsys.readouterr().out
    assert "completion" in help_text
    assert "__complete" not in help_text

    assert main(["completion", "fish"]) == 0
    assert "qexp __complete" in capsys.readouterr().out
    assert main(["completion", "bash", "--json"]) == 2
    capsys.readouterr()

    env = dict(os.environ)
    pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{src_root}{os.pathsep}{pythonpath}" if pythonpath else str(src_root)
    env["QEXP_MACHINE_RUNTIME_ROOT"] = str(runtime.root)
    env["QEXP_SHARED_ROOT"] = str(cfg.shared_root)
    env["HOME"] = str(tmp_path)
    script = (
        "import io, json, sys\n"
        "from contextlib import redirect_stdout\n"
        "from qqtools.plugins.qexp.cli.entrypoint import main\n"
        "buf = io.StringIO()\n"
        "with redirect_stdout(buf):\n"
        "    rc = main(['__complete', '--shell', 'zsh', '--cword', '2', '--', 'qexp', 'show', ''])\n"
        "heavy = [m for m in sys.modules if m.startswith(('torch', 'numpy', 'scipy', 'qqtools.plugins.qexp.agent', 'qqtools.plugins.qexp.runtime'))]\n"
        "print(json.dumps({'rc': rc, 'lines': buf.getvalue().splitlines(), 'heavy': heavy}))\n"
    )
    completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True, env=env)
    probe = json.loads(completed.stdout)
    assert probe["rc"] == 0
    assert probe["heavy"] == []
    assert any(line.startswith(f"{task.task_id}\tcomp-task · queued") for line in probe["lines"])


@pytest.mark.parametrize("option", ["--format=json", "--quiet", ""])
def test_retry_index_error_reports_committed_task_and_activates(tmp_path, monkeypatch, capsys, option):
    from qqtools.plugins.qexp.runtime.ready_v3 import (
        ReadyIndex,
        bucket_address_for_task,
        verify_ranked_bucket_membership,
    )

    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["false"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert fail_attempt(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token, "failure")
    reasons = []

    def interrupt(*args, **kwargs):
        raise OSError("publication interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(ReadyIndex, "publish_locked", interrupt)
        patch.setattr(
            "qqtools.plugins.qexp.cli.porcelain_handlers.ensure_local_agent_active",
            lambda cfg, *, reason, **kwargs: reasons.append(reason) or True,
        )
        assert main([*_base_args(cfg), "retry", task.task_id, "--yes", *([option] if option else [])]) == 0
    assert reasons == ["retry"]
    output = capsys.readouterr().out
    if option == "--format=json":
        result = json.loads(output)
        assert result["accepted"] == [{"task_id": task.task_id, "reason": "queued_next_attempt_index_recovery"}]
        assert result["failed"] == result["skipped"] == []
    elif option == "--quiet":
        assert output == task.task_id + "\n"
    else:
        assert task.task_id in output
        assert "Queued. Check ready index recovery." in output
    current = load_task(cfg, task.task_id)
    assert current.ready_generation == task.ready_generation + 1
    assert ReadyIndex(cfg).recover_dirty() == 1
    assert ReadyIndex(cfg).recover_dirty() == 0
    assert verify_ranked_bucket_membership(
        cfg,
        bucket_address_for_task(current).bucket_key,
        task_id=current.task_id,
        queue_rank=current.queue_rank,
        ready_gen=current.ready_generation,
    )
