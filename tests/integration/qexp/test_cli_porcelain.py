"""Behavior of everyday qexp commands and interactive setup."""

from __future__ import annotations

import contextlib
import io
import json
import re
import shlex
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.setup import initialize_machine, register_projects
from qqtools.plugins.qexp.cli.bootstrap import maybe_bootstrap_for_porcelain
from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.cli.errors import CliOperationalError, CliUsageError
from qqtools.plugins.qexp.cli.naming import derive_task_name
from qqtools.plugins.qexp.cli.output.primitives import format_next, task_action
from qqtools.plugins.qexp.cli.parser import build_parser
from qqtools.plugins.qexp.commands.last_pointer import pointer_path, read_last_task_id
from qqtools.plugins.qexp.layout import load_root_config, project_id, shared_attempt_log_path
from qqtools.plugins.qexp.runtime.records import AttemptRecord
from qqtools.plugins.qexp.runtime.store import atomic_replace
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task


class _FakeTty(io.StringIO):
    def __init__(self, initial: str = "") -> None:
        super().__init__(initial)

    def isatty(self) -> bool:
        return True


def _run_cli(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    code = main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _run_json(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, dict[str, Any], str]:
    if argv and argv[0] == "run":
        full_argv = [argv[0], "--json", *argv[1:]]
    elif "--" in argv:
        sep = argv.index("--")
        full_argv = [*argv[:sep], "--json", *argv[sep:]]
    else:
        full_argv = [*argv, "--json"]
    code, out, err = _run_cli(full_argv, capsys)
    return code, json.loads(out), err


def _assert_cli_command_parses(command: str) -> None:
    tokens = shlex.split(command)
    assert tokens[0] == "qexp"
    build_parser().parse_args(tokens[1:])


def _setup_cli_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    machine_name: str = "g1",
    with_project: bool = True,
) -> dict[str, Any]:
    home_dir = tmp_path / "home"
    home_dir.mkdir(parents=True, exist_ok=True)
    runtime_root = tmp_path / "machine-runtime"
    monkeypatch.setenv("HOME", str(home_dir))
    monkeypatch.setenv("QEXP_MACHINE_RUNTIME_ROOT", str(runtime_root))
    monkeypatch.setenv("TERM", "dumb")
    monkeypatch.setattr("qqtools.plugins.qexp.saved_context._CONTEXT_PATH", home_dir / ".qqtools" / "qexp-context.json")
    monkeypatch.chdir(tmp_path)

    activation_calls: list[str] = []
    monkeypatch.setattr(
        "qqtools.plugins.qexp.cli.submission.ensure_local_agent_active",
        lambda cfg, *, reason="submit", machine_runtime=None, **kw: activation_calls.append(reason) or False,
    )
    monkeypatch.setattr(
        "qqtools.plugins.qexp.cli.porcelain_handlers.ensure_local_agent_active",
        lambda cfg, *, reason="retry", machine_runtime=None, **kw: activation_calls.append(reason) or False,
    )

    project_root = tmp_path / "proj"
    cfg = None
    if with_project:
        initialize_machine(runtime_root, machine_name, agent_mode="on_demand")
        project_root.mkdir(parents=True, exist_ok=True)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            assert main(["project", "init", str(project_root)]) == 0
        register_projects(runtime_root, [project_root])
        cfg = load_root_config(project_root / ".qexp", machine_name=machine_name, runtime_root=runtime_root)

    return {
        "home": home_dir,
        "runtime_root": runtime_root,
        "runtime": MachineRuntime(runtime_root),
        "project_root": project_root,
        "cfg": cfg,
        "activation_calls": activation_calls,
    }


def _submit_task(
    project_root: Path,
    capsys: pytest.CaptureFixture[str],
    *,
    name: str | None = None,
    group: str | None = None,
    cmd: list[str] | None = None,
) -> dict[str, Any]:
    argv = ["run", "-p", str(project_root), "--no-activate", "--json"]
    if name:
        argv.extend(["--name", name])
    if group:
        argv.extend(["--group", group])
    argv.extend(["--", *(cmd or ["echo", "job"])])
    code, out, err = _run_cli(argv, capsys)
    assert code == 0, err
    return json.loads(out)


def _mark_task_phase(
    cfg: Any,
    task_id: str,
    *,
    phase: str,
    attempt_number: int = 1,
    reason: str | None = None,
    exit_code: int = 1,
    with_attempt: bool = True,
) -> AttemptRecord | None:
    task = load_task(cfg, task_id)
    attempt = None
    if with_attempt:
        attempt = AttemptRecord.claimed(
            task,
            cfg.machine_name,
            [0],
            f"res-{task_id}-{attempt_number}",
            attempt_number,
            authority_mode="bounded_lease",
            clock_evidence={"source": "local", "authority": "local"},
            attempt_id=f"att-{attempt_number:03d}",
        )
        attempt_phase = (
            "failed"
            if phase == "failed"
            else "succeeded"
            if phase == "succeeded"
            else "orphaned"
            if phase == "blocked"
            else "cancelled"
            if phase == "cancelled"
            else "running"
        )
        now = datetime.now(timezone.utc).replace(microsecond=0)
        attempt.timestamps["running_at"] = (now - timedelta(seconds=10)).isoformat()
        if attempt_phase in {"failed", "succeeded", "cancelled"}:
            attempt.timestamps["finished_at"] = now.isoformat()
            attempt.result["exit_code"] = 0 if attempt_phase == "succeeded" else exit_code
            attempt.result["category"] = "completed" if attempt_phase == "succeeded" else "failed"
        att_path = cfg.shared_root / "attempts" / task_id / f"{attempt_number}.json"
        log = cfg.shared_root / "logs" / task_id / f"{attempt.attempt_id}.log"
        log.parent.mkdir(exist_ok=True)
        log.touch()
        attempt.process["log_references"] = [str(log)]
        attempt_doc = attempt.to_dict()
        attempt_doc["attempt"]["phase"] = attempt_phase
        atomic_replace(att_path, attempt_doc)
        task.attempt_control["current_attempt_number"] = attempt_number
        task.attempt_control["current_attempt_id"] = None if attempt_phase == "orphaned" else attempt.attempt_id
        task.attempt_control["next_attempt_number"] = attempt_number + 1
    if phase == "running":
        task.claim_control["active_claim"] = {
            "attempt_id": f"att-{attempt_number:03d}",
            "attempt_number": attempt_number,
            "machine_name": cfg.machine_name,
            "authority_mode": "holder_bound",
            "launch_state": "running",
        }
    else:
        task.claim_control["active_claim"] = None
    task.state = {"projection": phase, "reason": reason}
    task.meta["revision"] = int(task.meta.get("revision") or 0) + 1
    save_task(cfg, task)
    return attempt


@pytest.mark.parametrize("command", [["ps", "--watch"]])
def test_live_overview_renders_before_interrupt(tmp_path, monkeypatch, capsys, command):
    workspace = _setup_cli_workspace(tmp_path, monkeypatch)

    def interrupt(_seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr("qqtools.plugins.qexp.cli.porcelain_handlers._watch_sleep", interrupt)
    code, output, _ = _run_cli([*command, "-p", str(workspace["project_root"])], capsys)
    assert code == 130
    assert "g1" in output


@pytest.mark.parametrize(("flags", "unit"), [(["--cpu"], "CPU"), ([], "GPU")])
def test_show_last_displays_requested_resources(tmp_path, monkeypatch, capsys, flags, unit):
    workspace = _setup_cli_workspace(tmp_path, monkeypatch)
    monkeypatch.chdir(workspace["project_root"])
    code, submission, _ = _run_json(["run", *flags, "--no-activate", "--", "echo", "ok"], capsys)
    assert code == 0
    task_id = submission["task_ids"][0]

    code, summary, _ = _run_cli(["show", "@last"], capsys)
    assert code == 0
    assert task_id in summary
    assert f"Resources: 1 {unit}" in summary.splitlines()

    code, details, _ = _run_cli(["show", "@last", "--details"], capsys)
    assert code == 0
    assert f"  {unit}s: 1" in details.splitlines()


def test_show_watch_renders_selected_task(tmp_path, monkeypatch, capsys):
    workspace = _setup_cli_workspace(tmp_path, monkeypatch)
    project = workspace["project_root"]
    watched = _submit_task(project, capsys)["task_ids"][0]

    def interrupt_after_frame(_renderer, _payload, frame):
        assert watched in frame
        raise KeyboardInterrupt

    monkeypatch.setattr("qqtools.plugins.qexp.commands.watch.WatchRenderer.render", interrupt_after_frame)
    monkeypatch.setattr(sys, "stdout", _FakeTty())
    assert main(["show", watched, "--watch", "-p", str(project)]) == 130


def test_cli_groups_help_and_validates_output_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace = _setup_cli_workspace(tmp_path, monkeypatch, with_project=True)
    cfg = workspace["cfg"]
    project_root = workspace["project_root"]

    # Bare `qexp` prints grouped help and exits 0.
    bare_exit_code, help_out, _ = _run_cli([], capsys)
    assert bare_exit_code == 0
    assert "Everyday Commands" in help_out
    assert "Management Commands" in help_out
    assert "Admin & Recovery Commands" in help_out
    for cmd in ("ps", "run", "admin"):
        assert cmd in help_out
    for retired in ("top", "resolve", "notifications", "submit"):
        assert not re.search(rf"^\s+{re.escape(retired)}\b", help_out, re.MULTILINE)

    # Conflicting `--json` + `--format human` and `-p A --project B` fail BEFORE domain work (exit 2).
    format_conflict_exit_code, fmt_payload, _ = _run_cli(["ps", "--json", "--format", "human"], capsys)
    assert format_conflict_exit_code == 2
    assert "conflicting values for --format" in json.loads(fmt_payload)["error"]["message"]

    with pytest.raises(SystemExit) as project_conflict:
        main(["ps", "-p", str(project_root), "--project", str(tmp_path / "other")])
    assert project_conflict.value.code == 2
    assert "conflicting values for --project" in capsys.readouterr().err

    # Raw/continuous commands reject BOTH `--format json` and `--json` before domain work.
    for argv in (
        ["logs", "missing", "--json"],
        ["logs", "missing", "--format", "json"],
        ["show", "missing", "-w", "--json"],
        ["ps", "-w", "--format", "json"],
        ["ps", "-w", "--json"],
        ["--forma=json", "ps", "-w"],
    ):
        bad_exit_code, _, err_bad = _run_cli(argv, capsys)
        assert bad_exit_code == 2, (argv, err_bad)

    # Redirected `logs` emits raw bytes verbatim including non-UTF-8 bytes.
    raw_log_task = _submit_task(project_root, capsys)["task_ids"][0]
    _mark_task_phase(cfg, raw_log_task, phase="succeeded")
    raw_log = shared_attempt_log_path(cfg, raw_log_task, "att-001")
    raw_log.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes = b"line1\nraw:\xff\xfe\xfd\nline2\n"
    raw_log.write_bytes(raw_bytes)

    captured_stdout = io.BytesIO()

    class _BinStdout(io.TextIOWrapper):
        pass

    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(captured_stdout, encoding="utf-8", errors="surrogateescape"))
    log_exit_code = main(["logs", "@last", "-p", str(project_root)])
    sys.stdout.flush()
    assert log_exit_code == 0
    assert captured_stdout.getvalue() == raw_bytes


def test_shortcuts_apply_project_and_machine_settings_in_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace = _setup_cli_workspace(tmp_path, monkeypatch, with_project=True)
    project_root = workspace["project_root"]
    second_project = tmp_path / "proj2"
    second_project.mkdir()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        assert main(["project", "init", str(second_project)]) == 0
    register_projects(workspace["runtime_root"], [second_project])

    # `use PATH`, bare `use`, `use --clear`, and positional+flag conflict exit 2 without changing context.
    code, use_out, _ = _run_json(["use", str(project_root)], capsys)
    assert code == 0
    assert use_out["shared_root"] == str((project_root / ".qexp").resolve())

    show_exit_code, bare_out, _ = _run_json(["use"], capsys)
    assert show_exit_code == 0
    assert bare_out["shared_root"] == str((project_root / ".qexp").resolve())

    conflict_exit_code, _, _ = _run_json(["use", str(second_project), "--show"], capsys)
    assert conflict_exit_code == 2
    after_exit_code, after_out, _ = _run_json(["use", "--show"], capsys)
    assert after_exit_code == 0
    assert after_out["shared_root"] == str((project_root / ".qexp").resolve())

    clear_exit_code, clear_result, _ = _run_json(["use", "--clear"], capsys)
    assert clear_exit_code == 0
    assert clear_result["changed"] is True

    # `gpus` and `cpus` shortcuts.
    gpu_list_exit_code, explicit_gpu_policy, _ = _run_json(["gpus", "0,2"], capsys)
    assert gpu_list_exit_code == 0
    assert explicit_gpu_policy["configured_gpu_ids"] == [0, 2]

    no_gpus_exit_code, disabled_gpu_policy, _ = _run_json(["gpus", "none"], capsys)
    assert no_gpus_exit_code == 0
    assert disabled_gpu_policy["configured_gpu_ids"] == []

    all_gpus_exit_code, automatic_gpu_policy, _ = _run_json(["gpus", "all"], capsys)
    assert all_gpus_exit_code == 0
    assert automatic_gpu_policy["mode"] == "auto"

    zero_cpu_exit_code, zero_cpu_capacity, _ = _run_json(["cpus", "0"], capsys)
    assert zero_cpu_exit_code == 0
    assert zero_cpu_capacity["cpu_lane"]["capacity"] == 0

    four_cpu_exit_code, four_cpu_capacity, _ = _run_json(["cpus", "4"], capsys)
    assert four_cpu_exit_code == 0
    assert four_cpu_capacity["cpu_lane"]["capacity"] == 4

    # `notify`: default global scope vs explicit project scope, and effective scope in output.
    global_scope_exit_code, global_notifications, _ = _run_json(["notify", "show"], capsys)
    assert global_scope_exit_code == 0
    assert global_notifications["scope"] == "global"

    project_scope_exit_code, project_notifications, _ = _run_json(["notify", "show", "-p", str(project_root)], capsys)
    assert project_scope_exit_code == 0
    assert project_notifications["scope"] == "project"

    attached_exit_code, attached_scope, _ = _run_json(["notify", "show", f"-p{project_root}"], capsys)
    assert attached_exit_code == 0
    assert attached_scope["scope"] == "project"

    bad_scope_exit_code, _, _ = _run_json(["notify", "show", "--scope", "global", "-p", str(project_root)], capsys)
    assert bad_scope_exit_code == 2


def test_last_task_pointer_tracks_local_commits_per_project(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace = _setup_cli_workspace(tmp_path, monkeypatch, with_project=True)
    cfg = workspace["cfg"]
    project_root = workspace["project_root"]

    # Initialize secondary project & secondary MachineRuntime to test double isolation.
    second_project = tmp_path / "proj2"
    second_project.mkdir()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        assert main(["project", "init", str(second_project)]) == 0
    register_projects(workspace["runtime_root"], [second_project])
    second_project_config = load_root_config(
        second_project / ".qexp", machine_name="g1", runtime_root=workspace["runtime_root"]
    )

    # Fresh commit sets `@last`; replay after newer submission keeps newer `@last`; dry-run leaves `@last` alone.
    _submit_k1 = [
        "run",
        "-p",
        str(project_root),
        "--no-activate",
        "--idempotency-key",
        "k1",
        "--json",
        "--",
        "echo",
        "a",
    ]
    assert main(_submit_k1) == 0
    t_a = json.loads(capsys.readouterr().out)["task_ids"][0]
    assert read_last_task_id(workspace["runtime_root"], cfg, project_id=project_id(cfg.shared_root)) == t_a

    t_b = _submit_task(project_root, capsys)["task_ids"][0]

    # Dry-run does not update `@last`.
    assert main(["run", "-p", str(project_root), "--dry-run", "--", "echo", "dry"]) == 0
    capsys.readouterr()
    assert read_last_task_id(workspace["runtime_root"], cfg, project_id=project_id(cfg.shared_root)) == t_b

    # Same-key replay after newer submission leaves `@last` at `t_b`.
    assert main(_submit_k1) == 0
    capsys.readouterr()
    assert read_last_task_id(workspace["runtime_root"], cfg, project_id=project_id(cfg.shared_root)) == t_b

    # Second Project has its own independent `@last` (or unset until submitted there).
    p2_task = _submit_task(second_project, capsys)["task_ids"][0]
    assert (
        read_last_task_id(
            workspace["runtime_root"], second_project_config, project_id=project_id(second_project_config.shared_root)
        )
        == p2_task
    )
    assert read_last_task_id(workspace["runtime_root"], cfg, project_id=project_id(cfg.shared_root)) == t_b

    # Second MachineRuntime has independent `@last`.
    second_runtime_root = tmp_path / "machine-runtime-2"
    initialize_machine(second_runtime_root, "g2", agent_mode="on_demand")
    assert pointer_path(second_runtime_root, project_id(cfg.shared_root)).exists() is False

    # Manifest batch sets `@last` to the last Task in input order.
    manifest = tmp_path / "batch.json"
    manifest.write_text(
        json.dumps(
            {
                "tasks": [
                    {"name": "first", "command": ["echo", "1"], "requested_gpus": 1},
                    {"name": "second_last", "command": ["echo", "2"], "requested_gpus": 1},
                ],
            }
        ),
        encoding="utf-8",
    )
    batch_exit_code, batch_out, _ = _run_json(
        ["run", "-p", str(project_root), "--no-activate", "-f", str(manifest)], capsys
    )
    assert batch_exit_code == 0
    assert (
        read_last_task_id(workspace["runtime_root"], cfg, project_id=project_id(cfg.shared_root))
        == batch_out["task_ids"][-1]
    )

    # Local pointer write failure warns on stderr without failing committed submission.
    monkeypatch.setattr(
        "qqtools.plugins.qexp.commands.last_pointer.atomic_replace",
        lambda *_a, **_kw: (_ for _ in ()).throw(OSError("disk full")),
    )
    warn_exit_code, warn_out, warn_err = _run_cli(
        ["run", "-p", str(project_root), "--no-activate", "echo", "ok"],
        capsys,
    )
    assert warn_exit_code == 0
    assert "Submitted" in warn_out
    assert "warning:" in warn_err

    # Cleaned `@last` Task fails cleanly with `target_unavailable`.
    pointer_path(workspace["runtime_root"], project_id(cfg.shared_root)).unlink(missing_ok=True)
    unavailable_target_exit_code, unavail_payload, _ = _run_json(["show", "@last", "-p", str(project_root)], capsys)
    assert unavailable_target_exit_code == 1
    assert unavail_payload["error"]["code"] == "target_unavailable"


def test_run_reports_committed_task_when_agent_start_fails(tmp_path, monkeypatch, capsys):
    from qqtools.plugins.qexp.activation import AgentActivationError

    workspace = _setup_cli_workspace(tmp_path, monkeypatch)
    project = str(workspace["project_root"])

    def fail_start(*args, **kwargs):
        raise AgentActivationError("scheduler unavailable")

    monkeypatch.setattr("qqtools.plugins.qexp.cli.submission.ensure_local_agent_active", fail_start)
    code, out, err = _run_cli(["run", "--cpu", "-p", project, "--", "true"], capsys)
    assert code == 1
    assert "1 CPU" in out
    assert "do not resubmit" in out and "scheduler unavailable" in out
    assert "operation_id" not in err and "idempotency_key" not in err
    assert "Scheduling readiness" not in out and "task show" not in out
    start, show = [line[6:] for line in out.splitlines() if line.startswith("Next: ")]
    assert build_parser().parse_args(shlex.split(start)[1:]).command_spec.handler == "agent_start"
    args = build_parser().parse_args(shlex.split(show)[1:])
    assert args.command_spec.handler == "porcelain_show"
    assert args.project == project or Path(args.project) == Path(project) / ".qexp"


def test_run_resolves_submission_options_before_forwarding_command_arguments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Auto-name derivation unit cases.
    assert derive_task_name(["python", "scripts/finetune_lora.py", "--lr", "1e-4"]) == "finetune_lora"
    assert derive_task_name(["torchrun", "--nproc_per_node=4", "train.py", "--epochs", "3"]) == "train"
    assert derive_task_name(["uv", "run", "accelerate", "launch", "run_eval.py"]) == "run_eval"

    workspace = _setup_cli_workspace(tmp_path, monkeypatch, with_project=True)
    cfg = workspace["cfg"]
    project_a = workspace["project_root"]
    project_b = tmp_path / "proj_b"
    project_c = tmp_path / "proj_c"
    for p in (project_b, project_c):
        p.mkdir()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            assert main(["project", "init", str(p)]) == 0
        register_projects(workspace["runtime_root"], [p])

    # Stop-at-first-positional: payload `--project`, `--format`, `--machine` stay literal without `--`.
    forwarded_command_exit_code, command_preview, _ = _run_json(
        [
            "run",
            "-p",
            str(project_a),
            "--dry-run",
            "python",
            "scripts/finetune_lora.py",
            "--project",
            "foo",
            "--format",
            "bar",
            "--machine",
            "baz",
        ],
        capsys,
    )
    assert forwarded_command_exit_code == 0
    task_spec = command_preview["preview"]["tasks"][0]
    assert task_spec["name"] == "finetune_lora"
    assert task_spec["command"] == [
        "python",
        "scripts/finetune_lora.py",
        "--project",
        "foo",
        "--format",
        "bar",
        "--machine",
        "baz",
    ]

    # Project resolution parity: manifest in B invoked from C (or cwd A), QEXP_SHARED_ROOT=C overrides manifest parent.
    manifest_b = project_b / "sweep.json"
    manifest_b.write_text(json.dumps({"tasks": [{"name": "t_b", "command": ["echo", "b"], "requested_gpus": 1}]}))
    invalid_code, invalid_payload, _ = _run_json(["run", "-f", str(manifest_b), "-nunused", "--dry-run"], capsys)
    assert invalid_code == 2
    assert "--name" in invalid_payload["error"]["message"]

    code, out, _ = _run_cli([f"-p{project_a}", "run", "--json", "--dry-run", "echo", "--project", "app"], capsys)
    assert code == 0
    assert json.loads(out)["preview"]["tasks"][0]["command"] == ["echo", "--project", "app"]
    monkeypatch.chdir(project_a)
    manifest_project_exit_code, manifest_project_result, _ = _run_json(
        ["run", "-f", str(manifest_b), "--dry-run"], capsys
    )
    assert manifest_project_exit_code == 0
    assert Path(manifest_project_result["project"]["path"]).resolve() == project_b.resolve()

    monkeypatch.setenv("QEXP_SHARED_ROOT", str(project_c / ".qexp"))
    environment_project_exit_code, environment_project_result, _ = _run_json(
        ["run", "-f", str(manifest_b), "--dry-run"], capsys
    )
    assert environment_project_exit_code == 0
    assert Path(environment_project_result["project"]["path"]).resolve() == project_c.resolve()
    monkeypatch.delenv("QEXP_SHARED_ROOT")

    cpu_ok_exit_code, cpu_ok_payload, _ = _run_json(
        ["run", "-p", str(project_a), "--cpu", "--dry-run", "echo", "cpu"], capsys
    )
    assert cpu_ok_exit_code == 0
    assert cpu_ok_payload["preview"]["tasks"][0]["requested_cpus"] == 1
    assert cpu_ok_payload["preview"]["tasks"][0]["requested_gpus"] == 0

    ver_b = project_b / ".qexp" / "schema" / "version.json"
    ver_data = json.loads(ver_b.read_text(encoding="utf-8"))
    ver_data["schema"]["version"] = 6
    atomic_replace(ver_b, ver_data)
    cpu_err_exit_code, cpu_err_payload, _ = _run_json(
        ["run", "-p", str(project_b), "--cpu", "--no-activate", "echo", "cpu"], capsys
    )
    assert cpu_err_exit_code == 2
    assert "expected schema 7" in cpu_err_payload["error"]["message"]

    # Dependency targets use the same Project-scoped grammar on both submission commands.
    parent_exit_code, parent_out, _ = _run_json(
        ["run", "-p", str(project_a), "--no-activate", "echo", "p1"],
        capsys,
    )
    assert parent_exit_code == 0
    child_exit_code, child_out, _ = _run_json(
        ["run", "-p", str(project_a), "--no-activate", "--depends-on", "@last", "--dry-run", "echo", "child"],
        capsys,
    )
    assert child_exit_code == 0
    assert child_out["preview"]["tasks"][0]["depends_on_task_ids"] == parent_out["task_ids"]
    for selector in ("@last", parent_out["task_ids"][0][:8]):
        code, preview, _ = _run_json(
            ["run", "-p", str(project_a), "--depends-on", selector, "--dry-run", "--", "true"], capsys
        )
        assert code == 0 and preview["preview"]["tasks"][0]["depends_on_task_ids"] == parent_out["task_ids"]
    for selector in ("*child*", "no-such-human-name"):
        code, rejected, _ = _run_json(
            ["run", "-p", str(project_a), "--depends-on", selector, "--dry-run", "--", "true"], capsys
        )
        assert code == 2 and rejected["outcome"] == "rejected"

    assert load_task(cfg, parent_out["task_ids"][0]).name == "echo"


def test_target_picker_is_available_only_for_read_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace = _setup_cli_workspace(tmp_path, monkeypatch, with_project=True)
    project_root = workspace["project_root"]

    generated = iter(["aaaaaaaaaaaa", "bbbbbbbbbbb1", "bbbbbbbbbbb2"])
    monkeypatch.setattr("qqtools.plugins.qexp.runtime.submission_plan.new_task_id", lambda: next(generated))
    # Create full Task ID literally named `train`, plus 2 prefix-ambiguous tasks named `train` / `train_v2`.
    train = _submit_task(project_root, capsys, name="custom_id_task")["task_ids"][0]
    _submit_task(project_root, capsys, name="shared_train")
    pfx_dup_02 = _submit_task(project_root, capsys, name="shared_train")["task_ids"][0]

    # Exact full `task_id` precedence allows `cancel train`!
    cancel_exact_exit_code, exact_id_result, _ = _run_json(["cancel", "-p", str(project_root), train], capsys)
    assert cancel_exact_exit_code == 0
    assert exact_id_result["accepted"] == [{"task_id": train, "reason": "cancelled"}]

    # Ambiguous prefix on write fails exit 2 even on TTY.
    monkeypatch.setattr(sys, "stdin", _FakeTty("1\n"))
    monkeypatch.setattr(sys, "stdout", _FakeTty())
    ambiguous_prefix_exit_code = main(["cancel", "-p", str(project_root), "--json", "bbbbbbbb"])
    capsys.readouterr()
    assert ambiguous_prefix_exit_code == 2

    # Name/glob passed to mutation (`cancel` or `retry`) exits 2 EVEN ON INTERACTIVE TTY!
    for selector in ("shared_train", "shared_*"):
        monkeypatch.setattr(sys, "stdin", _FakeTty("1\n"))
        monkeypatch.setattr(sys, "stdout", _FakeTty())
        name_selector_exit_code = main(["cancel", "-p", str(project_root), selector])
        capsys.readouterr()
        assert name_selector_exit_code == 2

    # Read-only `show` on TTY with ambiguous name opens numbered picker and resolves chosen choice (2).
    monkeypatch.setattr(sys, "stdin", _FakeTty("2\n"))
    tty_out = _FakeTty()
    monkeypatch.setattr(sys, "stdout", tty_out)
    monkeypatch.setattr(sys, "stderr", _FakeTty())
    pick_exit_code = main(["show", "-p", str(project_root), "shared_train"])
    assert pick_exit_code == 0
    assert pfx_dup_02 in tty_out.getvalue()


def test_batch_mutations_apply_only_to_eligible_frozen_targets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace = _setup_cli_workspace(tmp_path, monkeypatch, with_project=True)
    cfg = workspace["cfg"]
    project_root = workspace["project_root"]

    # Acceptance case: `cancel @last` previews Task A, submits Task B before confirmation -> cancels ONLY Task A!
    task_a = _submit_task(project_root, capsys, name="alpha")["task_ids"][0]
    _mark_task_phase(cfg, task_a, phase="running")

    task_b = None

    def prompt_and_submit_b(_prompt: str) -> str:
        # While confirmation is waiting, submit Task B (`@last` now points to `task_b`!).
        nonlocal task_b
        assert main(["run", "-p", str(project_root), "--no-activate", "--", "echo", "b"]) == 0
        task_b = read_last_task_id(workspace["runtime_root"], cfg, project_id=project_id(cfg.shared_root))
        assert task_b and task_b != task_a
        return "y"

    orig_stdin = sys.stdin
    orig_stdout = sys.stdout
    orig_stderr = sys.stderr
    monkeypatch.setattr(sys, "stdin", _FakeTty())
    tty_out = _FakeTty()
    monkeypatch.setattr(sys, "stdout", tty_out)
    monkeypatch.setattr(sys, "stderr", _FakeTty())
    monkeypatch.setattr(
        "qqtools.plugins.qexp.cli.porcelain_handlers._prompt_confirm", lambda p, **kw: prompt_and_submit_b(p) == "y"
    )
    race_exit_code = main(["cancel", "@last", "-p", str(project_root)])
    monkeypatch.setattr(sys, "stdin", orig_stdin)
    monkeypatch.setattr(sys, "stdout", orig_stdout)
    monkeypatch.setattr(sys, "stderr", orig_stderr)
    capsys.readouterr()
    assert race_exit_code == 0
    assert load_task(cfg, task_a).control.get("cancellation_requested_at") is not None
    assert load_task(cfg, task_b).control.get("cancellation_requested_at") is None
    assert load_task(cfg, task_b).state["projection"] == "queued"

    # Non-interactive bulk cancel without `--yes` exits 2.
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    buf_no_yes = io.StringIO()
    monkeypatch.setattr(sys, "stdout", buf_no_yes)
    no_yes_exit_code = main(["cancel", "@queued", "-p", str(project_root), "--json"])
    monkeypatch.setattr(sys, "stdin", orig_stdin)
    monkeypatch.setattr(sys, "stdout", orig_stdout)
    assert no_yes_exit_code == 2

    # Bulk cancel: Task `q_keep` starts running & Task `q_new` arrives between preview and confirmation.
    q_stay_queued = _submit_task(project_root, capsys)["task_ids"][0]
    q_starts_running = _submit_task(project_root, capsys)["task_ids"][0]

    from qqtools.plugins.qexp.cli import porcelain_handlers
    from qqtools.plugins.qexp.commands.batch_mutations import collect_cancel_targets

    frozen, _ = collect_cancel_targets(cfg, workspace["runtime_root"], ["@queued"])
    # Simulate q_starts_running transitioning to running AND new task q_arrived_late submitted after preview.
    _mark_task_phase(cfg, q_starts_running, phase="running")
    q_arrived_late = _submit_task(project_root, capsys)["task_ids"][0]

    from qqtools.plugins.qexp.commands.batch_mutations import execute_guarded_cancel

    exec_ctx = workspace["runtime"].verified_execution_context(cfg.shared_root)
    cancel_payload, cancel_exit = execute_guarded_cancel(cfg, exec_ctx, frozen)
    assert cancel_exit == 1
    assert {item["task_id"] for item in cancel_payload["accepted"]} == {task_b, q_stay_queued}
    assert cancel_payload["skipped"] == [{"task_id": q_starts_running, "reason": "state_changed_since_preview"}]
    assert load_task(cfg, q_arrived_late).state["projection"] == "queued"
    assert porcelain_handlers is not None

    # Retry preserves refusal reasons when a selection mixes failed and ineligible Tasks.
    t_failed_ok = _submit_task(project_root, capsys)["task_ids"][0]
    _mark_task_phase(cfg, t_failed_ok, phase="failed")
    t_cancelled_hist = _submit_task(project_root, capsys)["task_ids"][0]
    _mark_task_phase(cfg, t_cancelled_hist, phase="cancelled")
    t_active_run = _submit_task(project_root, capsys)["task_ids"][0]
    _mark_task_phase(cfg, t_active_run, phase="running")

    mixed_retry_exit_code, retry_result, _ = _run_json(
        ["retry", "-p", str(project_root), "-y", t_failed_ok, t_cancelled_hist, t_active_run],
        capsys,
    )
    assert mixed_retry_exit_code == 1
    assert retry_result["accepted"] == [{"task_id": t_failed_ok, "reason": "queued_next_attempt"}]
    skipped_map = {item["task_id"]: item["reason"] for item in retry_result["skipped"]}
    assert t_cancelled_hist in skipped_map
    assert t_active_run in skipped_map


def test_wait_recognizes_prelaunch_cancellation_without_attempt(tmp_path, monkeypatch, capsys):
    from qqtools.plugins.qexp.commands.wait import wait_for_targets

    workspace = _setup_cli_workspace(tmp_path, monkeypatch)
    cfg = workspace["cfg"]
    task_id = _submit_task(workspace["project_root"], capsys)["task_ids"][0]

    def cancel_before_attempt_record(_delay):
        task = load_task(cfg, task_id)
        task.state.update(projection="cancelled", reason="cancelled_by_user")
        task.attempt_control.update(current_attempt_number=1, current_attempt_id=None)
        save_task(cfg, task)

    payload, code = wait_for_targets(cfg, [task_id], timeout_seconds=5, sleep=cancel_before_attempt_record)
    assert code == 1
    assert payload["results"][0]["outcome"] == "cancelled"
    code, result, _ = _run_json(["wait", task_id, "-p", str(workspace["project_root"]), "--timeout", "0"], capsys)
    assert code == 1
    assert result["outcome"] == "cancelled"


def test_wait_indexed_selection_limit(tmp_path, monkeypatch, capsys):
    from dataclasses import replace

    workspace = _setup_cli_workspace(tmp_path, monkeypatch)
    cfg = workspace["cfg"]
    project = workspace["project_root"]
    monkeypatch.setattr("qqtools.plugins.qexp.runtime.submission_plan.new_task_id", lambda: "000000000001")
    _submit_task(project, capsys, group="workers")
    seed = load_task(cfg, "000000000001")
    task_ids = [seed.task_id]
    for size in (199, 200, 201):
        while len(task_ids) < size:
            task_id = f"{len(task_ids) + 1:012d}"
            save_task(cfg, replace(seed, task_id=task_id))
            task_ids.append(task_id)
        for selector in (["--group", "workers"], ["@queued"]):
            code, payload, _ = _run_json(["wait", "-p", str(project), "--timeout", "0s", *selector], capsys)
            if size <= 200:
                assert code == 4
                assert [row["task_id"] for row in payload["results"]] == task_ids
            else:
                assert code == 2
                assert "exceeds 200 Tasks" in payload["error"]["message"]


@pytest.mark.parametrize("selector", [("@queued",), ("--group", "workers")], ids=["phase", "group"])
def test_wait_rejects_incomplete_index_snapshot(tmp_path, monkeypatch, capsys, selector):
    from functools import partial

    from qqtools.plugins.qexp import observer
    from qqtools.plugins.qexp.commands import wait

    project = _setup_cli_workspace(tmp_path, monkeypatch)["project_root"]
    for _ in range(2):
        _submit_task(project, capsys, group="workers")
    monkeypatch.setattr(observer, "list_tasks_page", partial(observer.list_tasks_page, candidate_limit=1))

    def unexpected_wait(*args, **kwargs):
        pytest.fail("wait_for_targets received an incomplete selection")

    monkeypatch.setattr(wait, "wait_for_targets", unexpected_wait)
    code, payload, _ = _run_json(["wait", "-p", str(project), *selector], capsys)
    assert code == 6
    assert payload["error"]["code"] == "incomplete_wait_snapshot"


def test_multi_target_wait_reports_outcomes_for_the_initial_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace = _setup_cli_workspace(tmp_path, monkeypatch, with_project=True)
    cfg = workspace["cfg"]
    project_root = workspace["project_root"]

    w_ok = _submit_task(project_root, capsys, group="grp_w")["task_ids"][0]
    w_fail = _submit_task(project_root, capsys, group="grp_w")["task_ids"][0]
    w_blocked = _submit_task(project_root, capsys, group="grp_w")["task_ids"][0]
    w_late_member = _submit_task(project_root, capsys, group="grp_w")["task_ids"][0]
    _mark_task_phase(cfg, w_ok, phase="succeeded")
    _mark_task_phase(cfg, w_fail, phase="failed")
    _mark_task_phase(cfg, w_blocked, phase="blocked", reason="dependency_failed")

    # Precedence `3 > 1 > 0`: mixed succeeded (0) + failed (1) + blocked (3) -> aggregate 3.
    wait_exit_code, wait_result, _ = _run_json(
        ["wait", "-p", str(project_root), "--timeout", "0s", w_ok, w_fail, w_blocked], capsys
    )
    assert wait_exit_code == 3
    assert wait_result["aggregate_exit_code"] == 3
    assert len(wait_result["results"]) == 3

    # Group snapshot pins current members and ignores new Group arrivals + timeout exit 4.
    from qqtools.plugins.qexp.commands.wait import wait_for_targets

    ticks = [0.0]
    mutated: list[bool] = []

    def fake_monotonic() -> float:
        return ticks[0]

    def fake_sleep(dt: float) -> None:
        ticks[0] += max(dt, 1.0)
        if not mutated:
            mutated.append(True)
            # Transition the running task and also submit a new Group member mid-wait;
            # new Group arrivals stay excluded from the pinned snapshot.
            _mark_task_phase(cfg, w_late_member, phase="running")
            _submit_task(project_root, capsys, group="grp_w")

    wait_res, wait_code = wait_for_targets(
        cfg,
        [w_ok, w_late_member],
        timeout_seconds=1.5,
        poll_interval_seconds=1.0,
        monotonic=fake_monotonic,
        sleep=fake_sleep,
    )
    assert wait_code == 4
    assert wait_res["aggregate_exit_code"] == 4

    # Empty Group snapshot returns exit 0 with empty results.
    from qqtools.plugins.qexp.commands.group import create_group

    create_group(cfg, "empty_grp", workers=["g1"])
    empty_exit_code, empty_payload, _ = _run_json(
        ["wait", "-p", str(project_root), "--group", "empty_grp", "--timeout", "1s"], capsys
    )
    assert empty_exit_code == 0
    assert empty_payload["results"] == []

    # KeyboardInterrupt yields 130.
    w_queued_intr = _submit_task(project_root, capsys)["task_ids"][0]

    def raise_interrupt(_dt: float) -> None:
        raise KeyboardInterrupt()

    intr_res, intr_code = wait_for_targets(
        cfg,
        [w_queued_intr],
        timeout_seconds=10.0,
        poll_interval_seconds=1.0,
        sleep=raise_interrupt,
    )
    assert intr_code == 130
    assert intr_res["aggregate_exit_code"] == 130


def test_observation_commands_render_details_and_report_unavailable_projects(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace = _setup_cli_workspace(tmp_path, monkeypatch, with_project=True)
    cfg = workspace["cfg"]
    project_root = workspace["project_root"]

    t_why_01 = _submit_task(project_root, capsys, name="ablation_lr3", cmd=["echo", "color\x1b[31m"])["task_ids"][0]
    _mark_task_phase(cfg, t_why_01, phase="failed")
    log_path = shared_attempt_log_path(cfg, t_why_01, "att-001")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("line 1\ntorch.cuda.OutOfMemoryError: CUDA out of memory.\n", encoding="utf-8")

    # `ps` vs `ps --details`: identical JSON contract; human `--details` reveals Plumbing commands.
    ps_exit_code, ps_plain_json, _ = _run_json(["ps", "-p", str(project_root)], capsys)
    detailed_ps_exit_code, detailed_ps_json, _ = _run_json(["ps", "-p", str(project_root), "--details"], capsys)
    assert ps_exit_code == 0 and detailed_ps_exit_code == 0
    assert ps_plain_json == detailed_ps_json

    ps_text_exit_code, detailed_ps_text, _ = _run_cli(["ps", "-p", str(project_root), "--details"], capsys)
    assert ps_text_exit_code == 0
    assert "qexp agent reservations" in detailed_ps_text
    actions = [line[6:] for line in detailed_ps_text.splitlines() if line.startswith("Next: ")]
    assert actions
    for action in actions:
        assert "|" not in shlex.split(action)
        _assert_cli_command_parses(action)

    # `why` vs `why --details`: identical JSON + parses Next actions.
    why_exit_code, why_plain_json, _ = _run_json(["why", t_why_01, "-p", str(project_root)], capsys)
    detailed_why_exit_code, detailed_why_json, _ = _run_json(
        ["why", t_why_01, "-p", str(project_root), "--details"], capsys
    )
    assert why_exit_code == 0 and detailed_why_exit_code == 0
    assert why_plain_json == detailed_why_json
    assert ["qexp", "retry", t_why_01, "--project", str(project_root)] in [
        shlex.split(command) for command in why_plain_json["next_actions"]
    ]
    why_text_exit_code, why_human, _ = _run_cli(["why", t_why_01, "-p", str(project_root), "--details"], capsys)
    assert why_text_exit_code == 0
    assert "\x1b" not in why_human
    assert "CUDA out of memory" in why_human
    assert "Plumbing Diagnostics" in why_human

    # `show` vs `show --details` JSON parity + concise vs detailed human view.
    show_exit_code, show_plain_json, _ = _run_json(["show", t_why_01, "-p", str(project_root)], capsys)
    detailed_show_exit_code, detailed_show_json, _ = _run_json(
        ["show", t_why_01, "-p", str(project_root), "--details"], capsys
    )
    assert show_exit_code == 0 and detailed_show_exit_code == 0
    assert show_plain_json == detailed_show_json
    show_text_exit_code, show_human, _ = _run_cli(["show", t_why_01, "-p", str(project_root), "--details"], capsys)
    assert show_text_exit_code == 0
    assert f"qexp admin attempts {t_why_01}" in show_human

    # `ps -a` missing mount reports `unavailable` without failing healthy projects.
    missing_proj = tmp_path / "missing-mount"
    missing_proj.mkdir()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        assert main(["project", "init", str(missing_proj)]) == 0
    register_projects(workspace["runtime_root"], [missing_proj])
    import shutil

    shutil.rmtree(missing_proj)
    first_project_page_exit_code, first_project_page, _ = _run_json(["ps", "-a", "--limit", "1"], capsys)
    assert first_project_page_exit_code == 0
    assert first_project_page["next_cursor"]
    second_project_page_exit_code, second_project_page, _ = _run_json(
        ["ps", "-a", "--limit", "1", "--cursor", first_project_page["next_cursor"]], capsys
    )
    assert second_project_page_exit_code == 0
    combined_statuses = {
        p["project_root"]: p["status"] for p in [*first_project_page["projects"], *second_project_page["projects"]]
    }
    assert combined_statuses[str(missing_proj)] == "unavailable"


@pytest.mark.parametrize("answers", ["", "y\n"])
def test_interactive_setup_eof_preserves_fresh_machine(tmp_path, monkeypatch, answers):
    monkeypatch.setattr(sys, "stdin", _FakeTty(answers))
    runtime_root = tmp_path / "rt"
    with pytest.raises(CliUsageError, match="EOF"):
        maybe_bootstrap_for_porcelain(
            explicit_project=None,
            runtime_root=runtime_root,
            invocation_cwd=tmp_path,
            interactive=True,
        )
    assert not runtime_root.exists()


def test_interactive_setup_initializes_fresh_state_and_rejects_damaged_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime_root = tmp_path / "rt"
    proj_dir = tmp_path / "fresh_proj"
    proj_dir.mkdir()
    answers = iter(["y", "node-99", "y"])
    bootstrap_activations: list[str] = []
    monkeypatch.setattr(
        "qqtools.plugins.qexp.activation.ensure_local_agent_active",
        lambda *_a, **_kw: bootstrap_activations.append("called") or False,
    )

    # Fresh machine + fresh project directory -> initializes & registers without starting agent.
    ok = maybe_bootstrap_for_porcelain(
        explicit_project=None,
        runtime_root=runtime_root,
        invocation_cwd=proj_dir,
        interactive=True,
        prompt_fn=lambda _p: next(answers),
    )
    assert ok is True
    assert (runtime_root / "identity.json").is_file()
    assert (proj_dir / ".qexp").is_dir()
    assert bootstrap_activations == []

    # Valid unregistered `.qexp` prompts ONLY register (never init).
    rt_unreg = tmp_path / "rt-unreg"
    initialize_machine(rt_unreg, "g-unreg", agent_mode="on_demand")
    existing_proj = tmp_path / "existing_proj"
    existing_proj.mkdir()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        assert main(["project", "init", str(existing_proj)]) == 0
    seen_prompts: list[str] = []
    assert maybe_bootstrap_for_porcelain(
        explicit_project=None,
        runtime_root=rt_unreg,
        invocation_cwd=existing_proj,
        interactive=True,
        prompt_fn=lambda p: seen_prompts.append(p) or "y",
    )
    assert len(seen_prompts) == 1 and "Register it now" in seen_prompts[0]

    # Damaged identity fails closed.
    (runtime_root / "identity.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(CliOperationalError) as dmg_exc:
        maybe_bootstrap_for_porcelain(
            explicit_project=None,
            runtime_root=runtime_root,
            invocation_cwd=proj_dir,
            interactive=True,
            prompt_fn=lambda _p: "y",
        )
    assert dmg_exc.value.code == "damaged_machine_runtime"

    # Residual runtime directory without identity fails closed.
    rt_residue = tmp_path / "rt-residue"
    rt_residue.mkdir()
    (rt_residue / "registry.json").write_text("{}", encoding="utf-8")
    with pytest.raises(CliOperationalError) as res_exc:
        maybe_bootstrap_for_porcelain(
            explicit_project=None,
            runtime_root=rt_residue,
            invocation_cwd=proj_dir,
            interactive=True,
            prompt_fn=lambda _p: "y",
        )
    assert res_exc.value.code == "residual_machine_runtime"


def test_interactive_setup_defaults_no_and_detects_enclosing_git_root(tmp_path: Path) -> None:
    runtime_root = tmp_path / "rt"
    initialize_machine(runtime_root, "node-99", agent_mode="on_demand")

    # Empty Enter defaults to No ([y/N]) and does not create .qexp.
    plain_dir = tmp_path / "plain_dir"
    plain_dir.mkdir()
    seen_plain: list[str] = []
    with pytest.raises(CliUsageError, match="Aborted"):
        maybe_bootstrap_for_porcelain(
            explicit_project=None,
            runtime_root=runtime_root,
            invocation_cwd=plain_dir,
            interactive=True,
            prompt_fn=lambda p: seen_plain.append(p) or "",
        )
    assert len(seen_plain) == 1 and "[y/N]" in seen_plain[0]
    assert not (plain_dir / ".qexp").exists()

    # Inside a git repo subdirectory, bootstrap detects the enclosing .git root.
    repo = tmp_path / "repo"
    subdir = repo / "experiments"
    subdir.mkdir(parents=True)
    (repo / ".git").mkdir()
    seen_git: list[str] = []
    assert (
        maybe_bootstrap_for_porcelain(
            explicit_project=None,
            runtime_root=runtime_root,
            invocation_cwd=subdir,
            interactive=True,
            prompt_fn=lambda p: seen_git.append(p) or "y",
        )
        is True
    )
    assert len(seen_git) == 1
    assert "enclosing git root" in seen_git[0] and "[y/N]" in seen_git[0]
    assert (repo / ".qexp").is_dir()
    assert not (subdir / ".qexp").exists()


@pytest.mark.parametrize("argv", [["cpus"], ["cpus", "0"], ["gpus"], ["gpus", "all"]])
def test_capacity_shortcuts_preserve_runtime_with_missing_identity(tmp_path, monkeypatch, capsys, argv):
    workspace = _setup_cli_workspace(tmp_path, monkeypatch, with_project=False)
    root = workspace["runtime_root"]
    root.mkdir()
    config = root / "config.json"
    config.write_bytes(b"{}")
    code, _, _ = _run_json(argv, capsys)
    assert code == 1
    assert list(root.iterdir()) == [config]
    assert config.read_bytes() == b"{}"


def test_filtered_cancel_preserves_phase_between_scan_and_freeze(tmp_path, monkeypatch, capsys):
    from qqtools.plugins.qexp.commands import batch_mutations

    workspace = _setup_cli_workspace(tmp_path, monkeypatch)
    project = workspace["project_root"]
    changing = _submit_task(project, capsys)["task_ids"][0]
    scan = batch_mutations._scan_phase_ids

    def start_after_scan(cfg, phase, *, budget):
        ids = scan(cfg, phase, budget=budget)
        assert ids == [changing]
        _mark_task_phase(cfg, changing, phase="running")
        return ids

    monkeypatch.setattr(batch_mutations, "_scan_phase_ids", start_after_scan)
    code, payload, _ = _run_json(["cancel", "@queued", "--yes", "-p", str(project)], capsys)
    assert code == 1
    assert payload["accepted"] == []
    assert payload["skipped"] == [{"task_id": changing, "reason": "state_changed_since_preview"}]
    assert load_task(workspace["cfg"], changing).control.get("cancellation_requested_at") is None


def test_concurrent_submission_replay_preserves_newer_last_task(tmp_path, monkeypatch, capsys):
    from qqtools.plugins.qexp.commands import task

    workspace = _setup_cli_workspace(tmp_path, monkeypatch)
    project = workspace["project_root"]
    argv = [
        "run",
        "-p",
        str(project),
        "--no-activate",
        "--idempotency-key",
        "same",
        "--",
        "echo",
        "one",
    ]
    submit = task.submit_request

    newer = None

    def interleave(cfg, request, **kwargs):
        monkeypatch.setattr(task, "submit_request", submit)
        assert main(argv) == 0
        capsys.readouterr()
        nonlocal newer
        newer = _submit_task(project, capsys)["task_ids"][0]
        return submit(cfg, request, **kwargs)

    monkeypatch.setattr(task, "submit_request", interleave)
    assert main(argv) == 0
    cfg = workspace["cfg"]
    assert read_last_task_id(workspace["runtime_root"], cfg, project_id=project_id(cfg.shared_root)) == newer


@pytest.mark.parametrize("args", [["cancel", "@queued", "--yes"], ["retry", "@failed"]])
def test_batch_index_failure_returns_observation_status(tmp_path, monkeypatch, capsys, args):
    from qqtools.plugins.qexp import observer
    from qqtools.plugins.qexp.runtime.observation.api import ObservationError

    workspace = _setup_cli_workspace(tmp_path, monkeypatch)

    def unavailable(*args, **kwargs):
        raise ObservationError("index_not_ready", "index is rebuilding")

    monkeypatch.setattr(observer, "list_tasks_page", unavailable)
    code, result, _ = _run_json([*args, "-p", str(workspace["project_root"])], capsys)
    assert code == 6
    assert result["action"] == args[0]
    assert result["error"]["code"] == "index_not_ready"
    assert result["accepted"] == result["skipped"] == result["failed"] == []


def test_ps_reads_elapsed_and_exit_code_for_selected_attempt(tmp_path, monkeypatch, capsys):
    ws = _setup_cli_workspace(tmp_path, monkeypatch)
    failed_run = _submit_task(ws["project_root"], capsys)["task_ids"][0]
    attempt = _mark_task_phase(ws["cfg"], failed_run, phase="failed", exit_code=17)
    code, payload, _ = _run_json(["ps", "-p", str(ws["project_root"])], capsys)
    assert code == 0
    (row,) = payload["projects"][0]["tasks"]
    assert row["started_at"] == attempt.timestamps["running_at"]
    assert row["finished_at"] == attempt.timestamps["finished_at"]
    assert row["exit_code"] == 17


def test_summary_uses_indexed_cpu_requests_and_group_fallback_is_bounded(tmp_path, monkeypatch, capsys):
    from qqtools.plugins.qexp import observer
    from qqtools.plugins.qexp.cli.porcelain_handlers import _snapshot_group_task_ids
    from qqtools.plugins.qexp.commands.summary import _summarize_project_tasks
    from qqtools.plugins.qexp.runtime.observation.api import ObservationError

    workspace = _setup_cli_workspace(tmp_path, monkeypatch)
    project = workspace["project_root"]
    cfg = workspace["cfg"]
    assert main(["run", "-p", str(project), "--no-activate", "--cpu", "echo"]) == 0
    capsys.readouterr()

    def forbid_fallback(*args):
        pytest.fail("CPU summary must come from the observation index")

    with monkeypatch.context() as patch:
        patch.setattr(observer, "list_tasks_page", forbid_fallback)
        code, payload, _ = _run_json(["ps", "-p", str(project)], capsys)
        (row,) = payload["projects"][0]["tasks"]
        assert code == 0 and (row["lane"], row["requested_cpus"], row["requested_gpus"]) == ("cpu", 1, 0)
    _submit_task(project, capsys)

    def unavailable(*args, **kwargs):
        raise ObservationError("index_not_ready", "index is rebuilding")

    monkeypatch.setattr(observer, "list_tasks_page", unavailable)
    summary = _summarize_project_tasks(cfg, selected_project_id=project_id(cfg.shared_root), task_limit=1)
    assert summary["counts_exact"] and summary["counts"]["queued"] == 2 and len(summary["tasks"]) == 1
    with pytest.raises(ObservationError, match="budget exhausted"):
        _snapshot_group_task_ids(cfg, "absent", limit=1)


def test_numbered_attempt_streams_tail_of_selected_log(tmp_path, monkeypatch, capsys):
    workspace = _setup_cli_workspace(tmp_path, monkeypatch)
    cfg, project = workspace["cfg"], workspace["project_root"]
    logs_task = _submit_task(project, capsys)["task_ids"][0]
    for number in (1, 2):
        attempt = _mark_task_phase(cfg, logs_task, phase="failed", attempt_number=number)
        path = shared_attempt_log_path(cfg, logs_task, attempt.attempt_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"first\n" * 100_000 + f"last-{number}\n".encode())

    def forbid_full_read(self):
        pytest.fail("tail must stream the selected Attempt")

    monkeypatch.setattr(Path, "read_bytes", forbid_full_read)
    code, out, _ = _run_cli(["logs", "-p", str(project), logs_task, "--attempt", "1", "--tail", "1"], capsys)
    assert code == 0 and out == "last-1\n"


def test_batch_observation_error_preserves_accepted_tasks(tmp_path, monkeypatch, capsys):
    from qqtools.plugins.qexp.commands import batch_mutations
    from qqtools.plugins.qexp.runtime.observation.api import ObservationError

    workspace = _setup_cli_workspace(tmp_path, monkeypatch)
    project = workspace["project_root"]
    first, second = [_submit_task(project, capsys)["task_ids"][0] for _ in range(2)]
    cancel = batch_mutations.cancel_task

    def fail_second(cfg, task_id, **kwargs):
        if task_id == second:
            raise ObservationError("index_unavailable", "Task observation failed")
        return cancel(cfg, task_id, **kwargs)

    monkeypatch.setattr(batch_mutations, "cancel_task", fail_second)
    code, result, _ = _run_json(["cancel", "--yes", "-p", str(project), first, second], capsys)
    assert code == 6
    assert [row["task_id"] for row in result["accepted"]] == [first]
    assert result["failed"] == [{"task_id": second, "reason": "index_unavailable"}]
    assert load_task(workspace["cfg"], second).state["projection"] == "queued"


@pytest.mark.parametrize("command", [["ps", "--watch"]])
def test_dashboard_project_notice_per_flushed_frame(tmp_path, monkeypatch, capsys, command):
    workspace = _setup_cli_workspace(tmp_path, monkeypatch)
    monkeypatch.setenv("QEXP_SHARED_ROOT", str(workspace["cfg"].shared_root))
    frames = []

    def capture_frame(_interval):
        frames.append(capsys.readouterr())
        if len(frames) == 2:
            raise KeyboardInterrupt

    monkeypatch.setattr("qqtools.plugins.qexp.cli.porcelain_handlers._watch_sleep", capture_frame)
    assert main(command) == 130
    line = f"Project: {workspace['project_root']} (from $QEXP_SHARED_ROOT)"
    for frame in frames:
        assert frame.out.splitlines().count(line) == 1
        assert frame.err == ""
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("command", [["ps"], ["ps", "--watch"]])
def test_dashboard_failure_before_first_frame(tmp_path, monkeypatch, capsys, command):
    workspace = _setup_cli_workspace(tmp_path, monkeypatch)
    monkeypatch.chdir(workspace["project_root"])

    def fail(*args, **kwargs):
        raise RuntimeError("frame unavailable")

    monkeypatch.setattr("qqtools.plugins.qexp.cli.porcelain_handlers.build_ps_summary", fail)
    with pytest.raises(RuntimeError, match="frame unavailable"):
        main(command)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == f"Project: {workspace['project_root']}\n"


@pytest.mark.parametrize("selection", ["parent", "explicit"])
def test_failed_task_copyable_hints_and_json_note(tmp_path, monkeypatch, capsys, selection):
    workspace = _setup_cli_workspace(tmp_path, monkeypatch)
    project = workspace["project_root"]
    generated = iter(["abcdef123450", "abcdef123451"])
    monkeypatch.setattr("qqtools.plugins.qexp.runtime.submission_plan.new_task_id", lambda: next(generated))
    task_id, _ = [
        _submit_task(project, capsys, name=name, cmd=["true"])["task_ids"][0] for name in ("seed233", "seed234")
    ]
    _mark_task_phase(workspace["cfg"], task_id, phase="failed")
    locator = ["-p", str(project)] if selection == "explicit" else []
    if selection == "parent":
        child = project / "sub"
        child.mkdir()
        monkeypatch.chdir(child)

    code, output, err = _run_cli(["ps", *locator], capsys)
    assert code == 0 and err == ""
    assert output.count("Project: ") == 1
    expected = ["qexp", "why", task_id]
    if selection == "explicit":
        expected += ["--project", str(project)]
    why = next(line.strip()[6:] for line in output.splitlines() if line.startswith("    Next: "))
    retry = next(line.strip()[10:] for line in output.splitlines() if line.startswith("    To retry: "))
    assert shlex.split(why) == expected
    assert shlex.split(retry) == ["qexp", "retry", *expected[2:]]
    code, payload, _ = _run_json(["ps", *locator], capsys)
    assert code == 0
    row = next(row for row in payload["projects"][0]["tasks"] if row["task_id"] == task_id)
    assert "no report yet" in row["note"]
    if selection == "parent":
        monkeypatch.setattr(
            "qqtools.plugins.qexp.cli.dispatch.implicit_project_directory",
            lambda: pytest.fail("parent selection should reuse the resolved Project"),
        )
    for view, expected in (("show", ["why", "retry"]), ("why", ["logs", "retry"])):
        code, output, _ = _run_cli([view, task_id, *locator], capsys)
        assert code == 0
        actions = [shlex.split(line[6:]) for line in output.splitlines() if line.startswith("Next: ")]
        assert [args[1] for args in actions] == expected
        for args in actions:
            assert args[2] == task_id
            assert ("--project" in args) == (selection == "explicit")
            _assert_cli_command_parses(shlex.join(args))


@pytest.mark.parametrize(
    "argv", [["gpus"], ["cpus"], ["project", "status"], ["agent", "status"], ["project", "config", "show"]]
)
def test_details_flag_preserves_json_bytes(tmp_path, monkeypatch, capsys, argv):
    workspace = _setup_cli_workspace(tmp_path, monkeypatch)
    monkeypatch.chdir(workspace["project_root"])
    # Responses with live timestamps are compared at one observation instant.
    from datetime import datetime as real_datetime
    from datetime import timezone

    from qqtools.plugins.qexp.commands import status

    class FrozenDateTime(real_datetime):
        @classmethod
        def now(cls, tz=None):
            instant = real_datetime(2026, 12, 7, tzinfo=timezone.utc)
            return instant.astimezone(tz) if tz else instant.replace(tzinfo=None)

    monkeypatch.setattr(status, "datetime", FrozenDateTime)
    baseline = _run_cli([*argv, "--json"], capsys)
    assert baseline[0] == 0
    for flags in (["--details", "--json"], ["--json", "--details"]):
        assert _run_cli([*argv, *flags], capsys) == baseline


def test_logs_preserve_raw_stdout_with_redirection_and_pipe(tmp_path, monkeypatch, capsys):
    import subprocess

    workspace = _setup_cli_workspace(tmp_path, monkeypatch)
    cfg, project = workspace["cfg"], workspace["project_root"]
    task_id = _submit_task(project, capsys)["task_ids"][0]
    attempt = _mark_task_phase(cfg, task_id, phase="failed")
    path = shared_attempt_log_path(cfg, task_id, attempt.attempt_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    contents = b"\x00training\r\n\xffno newline"
    path.write_bytes(contents)
    monkeypatch.chdir(project)
    command = ["logs", task_id]
    destination = tmp_path / "captured.log"
    with destination.open("w", encoding="utf-8") as stream, contextlib.redirect_stdout(stream):
        assert main(command) == 0
    assert destination.read_bytes() == contents
    expected_notice = f"Project: {project}\n"
    assert capsys.readouterr().err == expected_notice

    with subprocess.Popen(["cat"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as consumer:
        with io.TextIOWrapper(consumer.stdin, encoding="utf-8") as stream, contextlib.redirect_stdout(stream):
            assert main(command) == 0
        assert consumer.stdout.read() == contents
        assert consumer.wait(timeout=10) == 0
    assert capsys.readouterr().err == expected_notice


@pytest.mark.parametrize("task_count", [1, 10])
def test_manifest_confirmation_keeps_group_and_bounds_ids(tmp_path, monkeypatch, capsys, task_count):
    directory = tmp_path / "batch\rworkspace"
    directory.mkdir()
    project = _setup_cli_workspace(directory, monkeypatch)["project_root"]
    keys = [f"lf-stab-01-mix-c-{i:03d}" for i in range(task_count)]
    manifest = project / "batch.json"
    manifest.write_text(json.dumps({"tasks": [{"key": key, "command": ["true"]} for key in keys]}))
    code, output, _ = _run_cli(
        ["run", "-p", str(project), "--no-activate", "--group", "sweep", "-f", str(manifest)], capsys
    )
    assert code == 0
    assert f"Submitted {task_count} Task" in output and "Group: sweep" in output
    (operation_path,) = (project / ".qexp" / "operations" / "submissions").glob("*.json")
    task_ids = json.loads(operation_path.read_text())["submission"]["resolved_context"]["task_ids"]
    for key, task_id in zip(keys[:8], task_ids[:8], strict=True):
        assert f"{key}: {task_id}" in output
    if task_count > 8:
        assert "… (+2 more)" in output
        assert task_ids[-1] not in output and keys[-1] not in output
    assert output.count("Next:") == 1
    hint = next(line for line in output.splitlines() if line.startswith("Next:"))
    assert "$(printf " in hint and "\r" not in output


@pytest.mark.parametrize(
    ("command", "change", "field"), [("cpus", "3", "CPU capacity: 3"), ("gpus", "none", "Visible:")]
)
def test_details_on_resource_mutation_expands_confirmation(tmp_path, monkeypatch, capsys, command, change, field):
    _setup_cli_workspace(tmp_path, monkeypatch)
    code, concise, _ = _run_cli([command, change], capsys)
    assert code == 0 and "Revision:" not in concise and field in concise
    assert "Machine: g1" in concise
    code, expanded, _ = _run_cli([command, change, "--details"], capsys)
    assert code == 0 and "Revision:" in expanded


@pytest.mark.parametrize("phase", ["failed", "queued", "blocked"])
def test_why_without_logs_recommends_available_actions(tmp_path, monkeypatch, capsys, phase):
    workspace = _setup_cli_workspace(tmp_path, monkeypatch)
    monkeypatch.chdir(workspace["project_root"])
    task_id = _submit_task(workspace["project_root"], capsys)["task_ids"][0]
    attempt = _mark_task_phase(workspace["cfg"], task_id, phase=phase, with_attempt=phase == "failed")
    if attempt is not None:
        shared_attempt_log_path(workspace["cfg"], task_id, attempt.attempt_id).unlink()

    code, output, _ = _run_cli(["why", task_id], capsys)
    assert code == 0
    assert "Log note:" in output
    expected = [f"qexp show {task_id} --details"]
    if phase in {"queued", "blocked"}:
        expected.insert(0, "qexp project status")
    else:
        expected.append(f"qexp retry {task_id}")
    assert [line for line in output.splitlines() if line.startswith("Next: ")] == [f"Next: {cmd}" for cmd in expected]


def test_next_shell_command_preserves_project_path_and_task_operand():
    context = {"implicit_directory": "/shared/project"}
    path = "/elsewhere/work with\ttab"
    hint = format_next([task_action("why", "-task")], current=("ps",), presentation=context, project=path)
    shell_args = hint.removeprefix("Next: qexp ")
    assert shell_args.isprintable()
    completed = subprocess.run(
        ["sh", "-c", f"set -- {shell_args}; printf '%s' \"$3\""], capture_output=True, check=True
    )
    assert completed.stdout.decode() == path
    assert shell_args.endswith("-- -task")


def test_ps_all_charges_retry_reads_and_resumes_at_next_project(tmp_path, monkeypatch, capsys):
    from qqtools.plugins.qexp.commands.summary import build_ps_summary
    from qqtools.plugins.qexp.runtime.observation import dashboard

    ws = _setup_cli_workspace(tmp_path, monkeypatch)
    projects = [ws["project_root"]]
    for name in ("proj2", "proj3"):
        root = tmp_path / name
        root.mkdir()
        assert main(["project", "init", str(root)]) == 0
        register_projects(ws["runtime_root"], [root])
        projects.append(root)
    capsys.readouterr()
    for root in projects:
        _submit_task(root, capsys)
    cfg2 = load_root_config(projects[1] / ".qexp", machine_name="g1", runtime_root=ws["runtime_root"])
    failed = _submit_task(projects[1], capsys)["task_ids"][0]
    _mark_task_phase(cfg2, failed, phase="failed")
    reads = []

    def race(cfg, task_id):
        task = load_task(cfg, task_id)
        if cfg.project_root not in reads:
            task.state["projection"] = "running"
            save_task(cfg, task)
        reads.append(cfg.project_root)
        return task

    monkeypatch.setattr(dashboard, "load_task", race)
    page = build_ps_summary(ws["runtime"], all_projects=True, max_total_candidates=3, task_limit=2)
    assert reads == [projects[0], projects[0], projects[1]]
    assert [(p["observed_total"], p["reads_consumed"]) for p in page["projects"]] == [(1, 2), (1, 1)]
    following = build_ps_summary(ws["runtime"], all_projects=True, cursor=page["next_cursor"])
    assert [p["project_root"] for p in following["projects"]] == [str(projects[2])]
    assert following["next_cursor"] is None


def test_ps_json_distinguishes_unreadable_and_empty_dependencies(tmp_path, monkeypatch, capsys):
    from qqtools.plugins.qexp.runtime.paths import task_path

    ws = _setup_cli_workspace(tmp_path, monkeypatch)
    cfg = ws["cfg"]
    healthy, damaged = [_submit_task(ws["project_root"], capsys)["task_ids"][0] for _ in range(2)]
    document = load_task(cfg, damaged).to_dict()
    document["task"]["depends_on_task_ids"] = "unreadable"
    atomic_replace(task_path(cfg.shared_root, damaged), document)
    code, payload, err = _run_json(["ps", "-p", str(ws["project_root"])], capsys)
    assert code == 0, err
    rows = {row["task_id"]: row for row in payload["projects"][0]["tasks"]}
    assert rows[damaged]["depends_on_task_ids"] is None
    assert rows[healthy]["depends_on_task_ids"] == []


@pytest.mark.parametrize("state", ["building", "degraded", "dirty", "absent", "active"])
def test_ps_unknown_counts_are_visible_even_with_active_state(tmp_path, monkeypatch, capsys, state):
    from qqtools.plugins.qexp import observer
    from qqtools.plugins.qexp.runtime.observation import projection

    ws = _setup_cli_workspace(tmp_path, monkeypatch)
    cfg = ws["cfg"]
    current = projection.read_state(cfg)
    current["dirty"] = True
    if state in {"building", "degraded"}:
        current["state"] = state
    projection.write_state(cfg, current)
    if state == "absent":
        projection.observation_path(cfg).rename(tmp_path / "offline-index")
    if state == "active":
        dirty = observer.read_dashboard_summary(cfg)
        monkeypatch.setattr(
            observer, "read_dashboard_summary", lambda *a, **kw: {**dirty, "observation_state": "active"}
        )
    code, result, _ = _run_json(["ps", "-p", str(cfg.project_root)], capsys)
    project = result["projects"][0]
    assert code == 0 and not project["counts_exact"] and project["status"] == "partial"
    assert project["tasks"] == [] and project["counts"] == {}
    code, output, _ = _run_cli(["ps", "-p", str(cfg.project_root)], capsys)
    assert code == 0 and "counts unavailable" in output and "running=0" not in output


@pytest.mark.parametrize(("age", "included"), [(None, False), ("30", True), ("30d", False)])
def test_clean_selects_by_duration(tmp_path, monkeypatch, capsys, age, included):
    from datetime import datetime, timedelta, timezone

    from qqtools.plugins.qexp.runtime.paths import task_path
    from qqtools.plugins.qexp.runtime.store import read_json

    ws = _setup_cli_workspace(tmp_path, monkeypatch)
    project = ws["project_root"]
    task_id = _submit_task(project, capsys)["task_ids"][0]
    _mark_task_phase(ws["cfg"], task_id, phase="failed")
    path = task_path(ws["cfg"].shared_root, task_id)
    record = read_json(path)
    record["meta"]["updated_at"] = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
    atomic_replace(path, record)
    options = ["--older-than", age] if age else []
    code, result, _ = _run_json(["admin", "clean", "-p", str(project), "--dry-run", *options], capsys)
    assert code == 0 and result["candidates"] == ([task_id] if included else [])


def test_project_init_rejects_ignored_locator_before_writing(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    requested = tmp_path / "other"
    code, result, _ = _run_json(["project", "init", "-p", str(requested)], capsys)
    assert code == 2 and result["error"]["code"] == "invalid_argument"
    assert not (tmp_path / ".qexp").exists() and not requested.exists()


def test_ps_columns_group_filter_and_blocked_selectors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from qqtools.plugins.qexp.cli.errors import CliUsageError
    from qqtools.plugins.qexp.commands import batch_mutations
    from qqtools.plugins.qexp.commands.summary import _summarize_project_tasks

    rt_root = tmp_path / "rt"
    monkeypatch.setenv("QEXP_MACHINE_RUNTIME_ROOT", str(rt_root))
    runtime = MachineRuntime(rt_root)
    initialize_machine(runtime, "g1")
    cfg = init_shared_root(tmp_path / "proj" / ".qexp", "g1", runtime_root=rt_root)
    register_projects(runtime, [cfg.project_root])

    t_run = submit(cfg, ["true"], group="alpha", name="run-a")
    t_run.state["projection"] = "running"
    t_run.claim_control["active_claim"] = {
        "machine_name": "g1",
        "attempt_id": "att-1",
        "attempt_number": 1,
        "fencing_token": 1,
        "authority_mode": "holder_bound",
    }
    save_task(cfg, t_run)

    t_blk = submit(cfg, ["true"], group="alpha", name="blk-a", depends_on_task_ids=[t_run.task_id])
    t_blk.state["projection"] = "blocked"
    save_task(cfg, t_blk)

    t_beta = submit(cfg, ["true"], group="beta", name="fail-b")
    t_beta.state["projection"] = "failed"
    save_task(cfg, t_beta)

    ps_all = _summarize_project_tasks(cfg, selected_project_id="p", task_limit=50)
    by_id = {row["task_id"]: row for row in ps_all["tasks"]}
    assert by_id[t_run.task_id]["claim_machine"] == "g1"
    assert by_id[t_run.task_id]["placement"] == {"mode": "group", "machines": []}
    assert by_id[t_run.task_id]["group"] == "alpha"

    assert main(["ps", "--project", str(cfg.project_root), "--group", "alpha"]) == 0
    ps_out = capsys.readouterr().out
    assert "[alpha]" in ps_out
    assert "g1" in ps_out
    assert "[beta]" not in ps_out

    # @blocked allowed on cancel and wait; rejected on ordinary retry.
    blocked_targets, _ = batch_mutations.collect_cancel_targets(cfg, rt_root, ["@blocked"])
    assert [item.task_id for item in blocked_targets] == [t_blk.task_id]

    with pytest.raises(CliUsageError, match="not valid for retry"):
        batch_mutations.collect_retry_targets(cfg, rt_root, ["@blocked"])

    retry_beta, is_bulk = batch_mutations.collect_retry_targets(cfg, rt_root, [], group="beta")
    assert is_bulk is True
    assert [item.task_id for item in retry_beta] == [t_beta.task_id]


def test_qexp_use_validates_initialized_and_resolves_registered_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from qqtools.plugins.qexp import saved_context

    context_path = tmp_path / "context.json"
    monkeypatch.setattr(saved_context, "_CONTEXT_PATH", context_path)
    rt_root = tmp_path / "rt"
    monkeypatch.setenv("QEXP_MACHINE_RUNTIME_ROOT", str(rt_root))
    runtime = MachineRuntime(rt_root)
    initialize_machine(runtime, "g1")

    uninit = tmp_path / "uninitialized"
    uninit.mkdir()
    assert main(["use", str(uninit), "--format=json"]) == 1
    err_payload = json.loads(capsys.readouterr().out)
    assert err_payload["error"]["code"] == "project_not_initialized"

    proj = tmp_path / "my_experiment"
    cfg = init_shared_root(proj / ".qexp", "g1", runtime_root=rt_root)
    register_projects(runtime, [proj])

    assert main(["use", "my_experiment", "--format=json"]) == 0
    ok_payload = json.loads(capsys.readouterr().out)
    assert ok_payload["shared_root"] == str(cfg.shared_root)


def test_why_cli_extracts_last_traceback_from_32kib_tail_with_tail_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from qqtools.plugins.qexp.commands.summary import build_task_why
    from qqtools.plugins.qexp.runtime.paths import attempt_path, shared_paths
    from qqtools.plugins.qexp.runtime.records import AttemptRecord

    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["false"], name="tb-job")
    loaded = load_task(cfg, task.task_id)
    attempt = AttemptRecord.claimed(
        loaded,
        "gpu-1",
        [0],
        "res-1",
        1,
        authority_mode="holder_bound",
        clock_evidence=None,
        attempt_id="attempt-1",
    )
    atomic_replace(attempt_path(cfg.shared_root, task.task_id, 1), attempt.to_dict())
    loaded.state["projection"] = "failed"
    loaded.state["reason"] = "nonzero_exit"
    loaded.attempt_control["current_attempt_number"] = 1
    loaded.attempt_control["current_attempt_id"] = "attempt-1"
    loaded.attempt_control["next_attempt_number"] = 2
    save_task(cfg, loaded)

    log_dir = shared_paths(cfg.shared_root)["logs"] / task.task_id
    log_dir.mkdir(parents=True, exist_ok=True)
    noise_prefix = "filler log line\n" * 3000
    assert len(noise_prefix.encode("utf-8")) > 32 * 1024
    log_content = (
        noise_prefix
        + "Traceback (most recent call last):\n"
        + '  File "stale.py", line 1\n'
        + "KeyError: 'old'\n"
        + "retrying step\n"
        + "Traceback (most recent call last):\n"
        + '  File "train.py", line 12, in <module>\n'
        + "    train()\n"
        + '  File "train.py", line 44, in train\n'
        + "    loss.backward()\n"
        + "RuntimeError: CUDA out of memory\n"
        + "shutting down worker\n"
    )
    (log_dir / "attempt-1.log").write_text(log_content, encoding="utf-8")

    result = build_task_why(cfg, MachineRuntime(tmp_path / "rt"), task.task_id, log_tail_lines=4)
    assert result["log_tail_kind"] == "traceback"
    assert len(result["log_tail"]) == 4
    assert result["log_tail"][0] == "Traceback (most recent call last):"
    assert result["log_tail"][-1] == "RuntimeError: CUDA out of memory"

    monkeypatch.chdir(tmp_path)
    initialize_machine(tmp_path / "rt", "gpu-1")
    register_projects(tmp_path / "rt", [cfg.project_root])
    assert (
        main(
            ["--machine-runtime-root", str(tmp_path / "rt"), "why", "--project", str(tmp_path), task.task_id, "-n", "4"]
        )
        == 0
    )
    human_out = capsys.readouterr().out
    assert "Last Traceback (4 lines):" in human_out
    assert "RuntimeError: CUDA out of memory" in human_out

    assert (
        main(
            [
                "--machine-runtime-root",
                str(tmp_path / "rt"),
                "why",
                "--project",
                str(tmp_path),
                task.task_id,
                "--tail",
                "4",
                "--json",
            ]
        )
        == 0
    )
    json_out = json.loads(capsys.readouterr().out)
    assert json_out["log_tail_kind"] == "traceback"
    assert json_out["log_tail"][-1] == "RuntimeError: CUDA out of memory"
