"""Tests for interactive tree-rail prompts and dispatch output polish."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.setup import initialize_machine, register_projects
from qqtools.plugins.qexp.cli import bootstrap, dispatch, lifecycle_porcelain
from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.cli.errors import CliOperationalError
from qqtools.plugins.qexp.cli.outcome import CommandOutcome
from qqtools.plugins.qexp.cli.output import CliOutput, OutputKind
from qqtools.plugins.qexp.cli.output.style import BOLD, CYAN, DIM, RESET


class _FakeTtyBuffer(io.StringIO):
    def __init__(self, *, tty: bool = True, encoding: str = "utf-8") -> None:
        super().__init__()
        self._tty = tty
        self._encoding = encoding

    def isatty(self) -> bool:
        return self._tty

    @property
    def encoding(self) -> str:
        return self._encoding


def _setup_registered_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    project_dir = tmp_path / "proj"
    project_dir.mkdir()
    runtime_root = tmp_path / "machine-runtime"
    init_shared_root(project_dir / ".qexp", "g2", runtime_root=runtime_root)
    runtime = MachineRuntime(runtime_root)
    initialize_machine(runtime, "g2")
    register_projects(runtime, [project_dir])
    monkeypatch.chdir(project_dir)
    return project_dir, runtime_root


def test_bootstrap_prompt_no_project_no_git_root_non_tty(tmp_path: Path) -> None:
    runtime_root = tmp_path / "machine-runtime"
    initialize_machine(MachineRuntime(runtime_root), "g2")
    work_dir = tmp_path / "plain_dir"
    work_dir.mkdir()

    seen: list[str] = []

    def _prompt(msg: str) -> str:
        seen.append(msg)
        return "n"

    with pytest.raises(Exception, match="Aborted"):
        bootstrap.maybe_bootstrap_for_porcelain(
            runtime_root=runtime_root,
            invocation_cwd=work_dir,
            explicit_project=None,
            requires_project=True,
            interactive=True,
            prompt_fn=_prompt,
            stderr=_FakeTtyBuffer(tty=False),
        )

    assert len(seen) == 1
    prompt = seen[0]
    assert "\x1b[" not in prompt
    assert prompt.startswith("No qexp project found in:\n")
    assert f"  +- {work_dir}\n" in prompt
    assert "  `- Initialize and register it on g2? [y/N] " in prompt


def test_bootstrap_prompt_enclosing_git_root_tty_and_non_tty(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("TERM", raising=False)
    runtime_root = tmp_path / "machine-runtime"
    initialize_machine(MachineRuntime(runtime_root), "g2")
    git_root = tmp_path / "repo"
    (git_root / ".git").mkdir(parents=True)
    sub_dir = git_root / "sub"
    sub_dir.mkdir()

    tty_seen: list[str] = []
    with pytest.raises(Exception, match="Aborted"):
        bootstrap.maybe_bootstrap_for_porcelain(
            runtime_root=runtime_root,
            invocation_cwd=sub_dir,
            explicit_project=None,
            requires_project=True,
            interactive=True,
            prompt_fn=lambda msg: tty_seen.append(msg) or "n",
            stderr=_FakeTtyBuffer(tty=True),
        )

    assert len(tty_seen) == 1
    tty_prompt = tty_seen[0]
    assert "No qexp project found in:" in tty_prompt
    assert "enclosing git root" in tty_prompt
    assert f"{DIM}┌─ {RESET}" in tty_prompt
    assert f"{DIM}├─ {RESET}" in tty_prompt
    assert f"{DIM}└─ {RESET}" in tty_prompt
    assert f"{CYAN}{sub_dir}{RESET}" in tty_prompt
    assert f"{CYAN}{git_root}{RESET}" in tty_prompt
    assert f"{BOLD}g2{RESET}" in tty_prompt
    assert f"{DIM}[y/N] {RESET}" in tty_prompt

    plain_seen: list[str] = []
    with pytest.raises(Exception, match="Aborted"):
        bootstrap.maybe_bootstrap_for_porcelain(
            runtime_root=runtime_root,
            invocation_cwd=sub_dir,
            explicit_project=None,
            requires_project=True,
            interactive=True,
            prompt_fn=lambda msg: plain_seen.append(msg) or "n",
            stderr=_FakeTtyBuffer(tty=False),
        )

    plain_prompt = plain_seen[0]
    assert "\x1b[" not in plain_prompt
    assert f"  +- {sub_dir}\n" in plain_prompt
    assert f"  |- enclosing git root: {git_root}\n" in plain_prompt
    assert "  `- Initialize and register the git root on g2? [y/N] " in plain_prompt


def test_bootstrap_prompt_unregistered_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("TERM", raising=False)
    runtime_root = tmp_path / "machine-runtime"
    initialize_machine(MachineRuntime(runtime_root), "g2")
    project_dir = tmp_path / "existing_proj"
    project_dir.mkdir()
    init_shared_root(project_dir / ".qexp", "g2", runtime_root=runtime_root)

    seen: list[str] = []
    bootstrap.maybe_bootstrap_for_porcelain(
        runtime_root=runtime_root,
        invocation_cwd=project_dir,
        explicit_project=None,
        requires_project=True,
        interactive=True,
        prompt_fn=lambda msg: seen.append(msg) or "n",
        stderr=_FakeTtyBuffer(tty=True),
    )

    assert len(seen) == 1
    prompt = seen[0]
    assert f"Project is not registered on {BOLD}g2{RESET}:" in prompt
    assert f"{DIM}┌─ {RESET}{CYAN}{project_dir}{RESET}" in prompt
    assert f"{DIM}└─ {RESET}Register it now? {DIM}[Y/n] {RESET}" in prompt


def test_lifecycle_up_prompt_uses_tree_rail_block(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project_dir = tmp_path / "up_proj"
    project_dir.mkdir()
    plan = SimpleNamespace(
        project_directory=project_dir,
        machine_name="g2",
        needs_init=False,
        steps=("initialize machine runtime", "register project"),
        foreign_generation=None,
        runtime_id=None,
        binding=None,
        registration_state="unregistered",
    )
    monkeypatch.setattr(lifecycle_porcelain, "inspect_up_plan", lambda *a, **kw: plan)
    monkeypatch.setattr(lifecycle_porcelain, "is_interactive_session", lambda _args: True)

    seen: list[str] = []

    def _fake_ask(prompt: str, *, default_yes: bool = True) -> bool:
        seen.append(prompt)
        return False

    monkeypatch.setattr(lifecycle_porcelain, "ask_yes_no", _fake_ask)
    monkeypatch.setattr(lifecycle_porcelain.sys, "stderr", _FakeTtyBuffer(tty=False))

    args = SimpleNamespace(
        yes=False,
        no_input=False,
        format="human",
        machine_runtime_root=tmp_path / "rt",
        project=None,
        path=None,
        up_machine=None,
        init=False,
        expect_machine=None,
        adopt_existing=False,
    )
    with pytest.raises(Exception, match="cancelled"):
        lifecycle_porcelain.dispatch_up(args, invocation_cwd=project_dir)

    assert len(seen) == 1
    prompt = seen[0]
    assert "\x1b[" not in prompt
    assert prompt.startswith("Bring Project up?\n")
    assert "  initialize machine runtime\n  register project\n" in prompt
    assert f"  +- {project_dir}\n" in prompt
    assert "  `- Proceed [Y/n] " in prompt


def test_emit_user_error_stays_plain_and_parseable_on_tty_stderr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    err = CliOperationalError(
        "Something failed.",
        code="test_err",
        cause="underlying cause",
        next_action="qexp doctor",
    )

    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("TERM", raising=False)
    tty_err = _FakeTtyBuffer(tty=True)
    monkeypatch.setattr(dispatch.sys, "stderr", tty_err)
    code = dispatch._emit_user_error(err, "human")
    assert code != 0
    out = tty_err.getvalue()
    assert "\x1b[" not in out
    assert "Cause: underlying cause" in out.splitlines()
    assert "Next: qexp doctor" in out.splitlines()

    plain_err = _FakeTtyBuffer(tty=False)
    monkeypatch.setattr(dispatch.sys, "stderr", plain_err)
    dispatch._emit_user_error(err, "human")
    assert plain_err.getvalue() == out


def test_defer_project_presentation_and_terminal_width(monkeypatch: pytest.MonkeyPatch) -> None:
    def _ns(handler: str, *, dry_run: bool = False, fmt: str = "human", all_flag: bool = False) -> SimpleNamespace:
        return SimpleNamespace(
            command_spec=SimpleNamespace(handler=handler),
            dry_run=dry_run,
            format=fmt,
            all=all_flag,
        )

    assert dispatch._defer_project_presentation(_ns("machine_list")) is True
    assert dispatch._defer_project_presentation(_ns("machine_list", fmt="json")) is False
    assert dispatch._defer_project_presentation(_ns("porcelain_run", dry_run=True)) is True
    assert dispatch._defer_project_presentation(_ns("porcelain_run", dry_run=False)) is False
    assert dispatch._defer_project_presentation(_ns("porcelain_run", dry_run=True, fmt="json")) is False

    captured: list[CliOutput] = []
    monkeypatch.setattr(dispatch, "validate_command_outcome", lambda *_a: None)
    monkeypatch.setattr(dispatch, "render", lambda output, _fmt: captured.append(output) or "rendered")
    monkeypatch.setattr(dispatch.shutil, "get_terminal_size", lambda fallback=(120, 24): SimpleNamespace(columns=96))

    for kind in (OutputKind.GROUP_LIST, OutputKind.SUBMISSION, OutputKind.QUEUE):
        captured.clear()
        args = SimpleNamespace(
            command_spec=SimpleNamespace(handler="status", modes={"finite"}),
            format="human",
        )
        outcome = CommandOutcome(0, CliOutput(kind, {"schema_version": 1}))
        dispatch._finalize_outcome(args, outcome)
        assert len(captured) == 1
        assert captured[0].presentation.get("terminal_width") == 96


def test_cli_machine_list_and_dry_run_deduplicate_project_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    project_dir, runtime_root = _setup_registered_project(tmp_path, monkeypatch)

    rc = main(["--machine-runtime-root", str(runtime_root), "machine", "list"])
    assert rc == 0
    captured = capsys.readouterr()
    assert f"Project: {project_dir}" in captured.out
    assert "Project:" not in captured.err
    assert (captured.out + captured.err).count("Project:") == 1

    rc_dry = main(["--machine-runtime-root", str(runtime_root), "run", "--dry-run", "--", "echo", "ok"])
    assert rc_dry == 0
    dry_captured = capsys.readouterr()
    assert "Dry run" in dry_captured.out
    assert "Project:" not in dry_captured.err

    # JSON output remains untouched and valid
    rc_json = main(["--machine-runtime-root", str(runtime_root), "machine", "list", "--format=json"])
    assert rc_json == 0
    json_captured = capsys.readouterr()
    payload = json.loads(json_captured.out)
    assert isinstance(payload, list) and payload[0]["machine"]["machine_name"] == "g2"


def test_cli_machine_list_and_dry_run_preserve_implicit_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    project_dir, runtime_root = _setup_registered_project(tmp_path, monkeypatch)
    nested = project_dir / "nested" / "sub"
    nested.mkdir(parents=True)
    monkeypatch.chdir(nested)

    rc = main(["--machine-runtime-root", str(runtime_root), "machine", "list"])
    assert rc == 0
    captured = capsys.readouterr()
    assert f"Project: {project_dir} (from parent directory)" in captured.out
    assert "Project:" not in captured.err
    assert (captured.out + captured.err).count("Project:") == 1

    rc_dry = main(["--machine-runtime-root", str(runtime_root), "run", "--dry-run", "--", "echo", "ok"])
    assert rc_dry == 0
    dry_captured = capsys.readouterr()
    assert f"Project: {project_dir} (from parent directory)" in dry_captured.out
    assert "Project:" not in dry_captured.err
    assert (dry_captured.out + dry_captured.err).count("Project:") == 1

    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    monkeypatch.chdir(unrelated)
    monkeypatch.setenv("QEXP_SHARED_ROOT", str(project_dir / ".qexp"))

    rc_env = main(["--machine-runtime-root", str(runtime_root), "machine", "list"])
    assert rc_env == 0
    env_captured = capsys.readouterr()
    assert f"Project: {project_dir} (from $QEXP_SHARED_ROOT)" in env_captured.out
    assert "Project:" not in env_captured.err
    assert (env_captured.out + env_captured.err).count("Project:") == 1

    rc_env_dry = main(["--machine-runtime-root", str(runtime_root), "run", "--dry-run", "--", "echo", "ok"])
    assert rc_env_dry == 0
    env_dry_captured = capsys.readouterr()
    assert f"Project: {project_dir} (from $QEXP_SHARED_ROOT)" in env_dry_captured.out
    assert "Project:" not in env_dry_captured.err
    assert (env_dry_captured.out + env_dry_captured.err).count("Project:") == 1
