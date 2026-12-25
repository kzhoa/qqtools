"""Wave-4 R4-C4 regression tests for CLI entry, parser, dispatch, and handlers."""

from __future__ import annotations

import io
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from qqtools.plugins.qexp.app.cli import dispatch, handlers_everyday, handlers_mgmt_admin
from qqtools.plugins.qexp.app.cli.dispatch import CliRuntimeContext, select_project_or_path
from qqtools.plugins.qexp.app.cli.output import CliOutput, OutputKind
from qqtools.plugins.qexp.app.cli.parser import build_parser, preprocess_argv
from qqtools.plugins.qexp.app.cli.spec import get_command_spec
from qqtools.plugins.qexp.app.commands.models import (
    OperationalError,
    ProjectResolution,
    SubmissionCommandResult,
    UsageError,
)
from qqtools.plugins.qexp.entry import cli as entry_cli
from qqtools.plugins.qexp.kernel import MachineName, ProjectId


def _make_ctx(
    tmp_path: Path,
    *,
    stdout: io.StringIO | None = None,
    stderr: io.StringIO | None = None,
    stdin: io.StringIO | None = None,
    output_format: str = "human",
    project_arg: str | None = None,
    expected_machine: str | None = None,
    runtime_root: Path | None = None,
    yes: bool = False,
    no_input: bool = False,
    submission_mode: str | None = None,
    env: dict[str, str] | None = None,
) -> CliRuntimeContext:
    return CliRuntimeContext(
        runtime_root=runtime_root,
        expected_machine=expected_machine,
        project_arg=project_arg,
        output_format=output_format,  # type: ignore[arg-type]
        details=False,
        quiet=False,
        yes=yes,
        no_input=no_input,
        color=False,
        unicode=False,
        terminal_width=120,
        is_tty=False,
        stdin=stdin if stdin is not None else io.StringIO(""),
        stdout=stdout if stdout is not None else io.StringIO(),
        stderr=stderr if stderr is not None else io.StringIO(),
        cwd=tmp_path,
        env={} if env is None else dict(env),
        submission_mode=submission_mode,  # type: ignore[arg-type]
    )


def _fake_proj(tmp_path: Path, *, source: str = "cli", machine: str = "alpha") -> ProjectResolution:
    proj_root = tmp_path / "proj"
    return ProjectResolution(
        project_id=ProjectId("prj_000000000000000000000001"),
        project_root=proj_root,
        shared_root=proj_root / ".qexp",
        source=source,  # type: ignore[arg-type]
        machine_name=MachineName(machine),
    )


# ---------------------------------------------------------------------------
# 1. T3-P0-1: No ~ expansion mismatch in duplicate project selectors
# ---------------------------------------------------------------------------


def test_p0_1_tilde_and_home_project_selectors_conflict(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    home_lab = str(tmp_path / "home" / "lab")
    with pytest.raises(ValueError, match="conflicting values for --project"):
        preprocess_argv(["-p", home_lab, "project", "disable", "-p", "~/lab"])
    with pytest.raises(ValueError, match="conflicting values for --project"):
        preprocess_argv(["-p", "~/lab", "project", "disable", "-p", home_lab])


# ---------------------------------------------------------------------------
# 2. T3-P0-2: Root short-option clusters (-yy) and allow_abbrev=False
# ---------------------------------------------------------------------------


def test_p0_2_root_yy_preserves_run_payload_and_checks_use_conflict(tmp_path: Path) -> None:
    norm_help = preprocess_argv(["-yy", "run", "echo", "--help"])
    assert norm_help == ["-yy", "run", "--", "echo", "--help"]
    assert entry_cli._find_top_command(norm_help) == "run"

    norm_json = preprocess_argv(["-yy", "run", "echo", "--json"])
    assert norm_json == ["-yy", "run", "--", "echo", "--json"]
    assert "--format" not in norm_json

    out = io.StringIO()
    err = io.StringIO()
    rc = entry_cli.main(
        ["-yy", "-p", "/A", "use", "/B", "--json"],
        runtime_root=tmp_path / "rt",
        stdout=out,
        stderr=err,
        cwd=tmp_path,
        env={},
    )
    assert rc == 2
    assert json.loads(out.getvalue())["error"]["code"] == "usage_error"


def test_p0_2_abbreviated_no_in_rejected() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--no-in", "run", "--", "echo", "hi"])
    assert exc.value.code == 2


# ---------------------------------------------------------------------------
# 3. T3-P0-3: Post-commit stderr failures preserve committed receipt
# ---------------------------------------------------------------------------


class _FailingStderr(io.StringIO):
    def __init__(self, exc: BaseException) -> None:
        super().__init__()
        self._exc = exc

    def write(self, s: str) -> int:
        raise self._exc


@pytest.mark.parametrize(
    "exc,expected_rc",
    [
        (BrokenPipeError("pipe"), 1),
        (ValueError("I/O operation on closed file"), 1),
        (KeyboardInterrupt(), 130),
    ],
)
def test_p0_3_post_commit_stderr_failure_preserves_stdout_receipt(
    tmp_path: Path, exc: BaseException, expected_rc: int
) -> None:
    proj = _fake_proj(tmp_path)
    res = SubmissionCommandResult(
        mode="command",
        outcome="committed",
        project=proj,
        operation_id="op_1",
        idempotency_key="idem-1",
        group_name=None,
        task_ids=("tsk_000000000000000000000001",),
        preview=None,
        warnings=("activation failed warning",),
        activation={"activation_failed": True},
        error=None,
    )
    committed_out = CliOutput(
        OutputKind.SUBMISSION,
        res,
        exit_code=1,
        stderr_lines=("activation failed warning",),
        project_header=str(proj.project_root),
        project_source="cli",
        quiet_lines=res.task_ids,
    )
    stdout = io.StringIO()
    stderr = _FailingStderr(exc)
    with patch.dict(dispatch.HANDLER_REGISTRY, {"porcelain_run": lambda args, ctx: committed_out}):
        rc = entry_cli.main(
            ["run", "--json", "--", "echo", "hi"],
            runtime_root=tmp_path / "rt",
            stdout=stdout,
            stderr=stderr,
            cwd=tmp_path,
            env={},
        )
    assert rc == expected_rc
    payload = json.loads(stdout.getvalue())
    assert payload["outcome"] == "committed"
    assert payload["task_ids"] == ["tsk_000000000000000000000001"]
    assert payload["operation"]["id"] == "op_1"
    assert payload["idempotency_key"] == "idem-1"


def test_p0_3_pre_stdout_render_failure_still_reports_error(tmp_path: Path) -> None:
    proj = _fake_proj(tmp_path)
    res = SubmissionCommandResult(
        mode="command",
        outcome="committed",
        project=proj,
        operation_id="op_render_fail",
        idempotency_key="idem-render-fail",
        group_name="g1",
        task_ids=("000000000001",),
        preview=None,
        warnings=(),
        activation=None,
        error=None,
    )
    out_obj = CliOutput(
        OutputKind.SUBMISSION,
        res,
        exit_code=0,
        project_header=str(proj.project_root),
        project_source="cli",
    )
    stdout = io.StringIO()
    stderr = io.StringIO()
    with (
        patch.dict(dispatch.HANDLER_REGISTRY, {"porcelain_run": lambda args, ctx: out_obj}),
        patch.object(dispatch, "render", side_effect=RuntimeError("boom before stdout")),
    ):
        rc = entry_cli.main(
            ["run", "--json", "--", "echo", "hi"],
            runtime_root=tmp_path / "rt",
            stdout=stdout,
            stderr=stderr,
            cwd=tmp_path,
            env={},
        )
    assert rc == 1
    payload = json.loads(stdout.getvalue())
    assert payload["outcome"] == "committed"
    assert payload["task_ids"] == ["000000000001"]
    assert payload["operation"]["id"] == "op_render_fail"
    assert payload["idempotency_key"] == "idem-render-fail"
    assert payload["project"] == {"path": str(proj.project_root), "source": "cli"}
    assert payload["group"]["name"] == "g1"
    assert payload["error"]["code"] == "render_error"
    assert "boom before stdout" in payload["error"]["message"]


# ---------------------------------------------------------------------------
# 4. T3-P1-1: doctor --fix requires verified local binding
# ---------------------------------------------------------------------------


def test_p1_1_doctor_fix_requires_local_binding(tmp_path: Path) -> None:
    ctx = replace(_make_ctx(tmp_path, yes=True, runtime_root=tmp_path / "uninit-rt"), is_tty=True)
    args = SimpleNamespace(fix=True, project_arg=str(tmp_path / "proj"), path=str(tmp_path / "proj"))
    with (
        patch.object(handlers_everyday, "is_interactive_tty", return_value=True),
        patch.object(
            handlers_everyday,
            "resolve_project_ctx",
            side_effect=OperationalError("not bound", code="project_not_bound"),
        ) as mock_resolve,
    ):
        with pytest.raises(OperationalError) as exc:
            handlers_everyday._porcelain_doctor(args, ctx)
    assert exc.value.code == "project_not_bound"
    assert mock_resolve.call_args.kwargs["require_local_binding"] is True


# ---------------------------------------------------------------------------
# 5. T3-P1-3 & T3-P1-4: --workers current raw delta & --workers @all
# ---------------------------------------------------------------------------


def test_p1_3_workers_current_preserves_raw_literal() -> None:
    resolved_a, raw_a = handlers_everyday._parse_workers_delta_with_raw("current", group="g1", current_machine="alpha")
    resolved_b, raw_b = handlers_everyday._parse_workers_delta_with_raw("current", group="g1", current_machine="beta")
    assert set(resolved_a.keys()) == {"alpha"}
    assert set(resolved_b.keys()) == {"beta"}
    assert set(raw_a.keys()) == {"current"}
    assert raw_a == raw_b


def test_p1_4_workers_at_all_expands_or_fails_closed() -> None:
    from qqtools.plugins.qexp.kernel import GroupName
    from qqtools.plugins.qexp.project.submission import SubmissionItemInput, SubmissionRequest

    resolved, raw = handlers_everyday._parse_workers_delta_with_raw(
        "@all",
        group="g1",
        current_machine="alpha",
        eligible_machines=("alpha", "beta"),
    )
    assert set(resolved.keys()) == {"alpha", "beta"}
    assert raw == {"@all": {"scheduling_role": "primary", "gpu_limit_gpus": None}}
    req = SubmissionRequest(
        items=(SubmissionItemInput(command=("echo", "hi"), working_directory="/tmp"),),
        target_group=GroupName("g1"),
        worker_delta=resolved,
        expected_active_workers=tuple(sorted(resolved.keys())),
        raw_worker_delta=raw or None,
        raw_expected_active_workers=tuple(sorted(raw.keys())) if raw else None,
    )
    assert set(req.worker_delta.keys()) == {"alpha", "beta"}
    assert req.expected_active_workers == ("alpha", "beta")

    with pytest.raises(OperationalError) as exc:
        handlers_everyday._parse_workers_delta_with_raw(
            "@all",
            group="g1",
            current_machine="alpha",
            eligible_machines=(),
        )
    assert exc.value.code == "no_eligible_machines"


# ---------------------------------------------------------------------------
# 6. T3-P1-6: Interrupted submission abort exits 130
# ---------------------------------------------------------------------------


def test_p1_6_submission_interrupted_helper_handles_rejected_abort() -> None:
    res_abort = SimpleNamespace(
        outcome="rejected", error={"code": "submission_aborted", "details": {"interrupted": True}}
    )
    res_committed = SimpleNamespace(outcome="committed", error={"code": "interrupted", "details": {}})
    res_normal = SimpleNamespace(outcome="rejected", error={"code": "submission_aborted", "details": {}})
    assert handlers_everyday._submission_interrupted(res_abort) is True
    assert handlers_everyday._submission_interrupted(res_committed) is True
    assert handlers_everyday._submission_interrupted(res_normal) is False


# ---------------------------------------------------------------------------
# 7. T3-P1-7: admin log / attempts validate TaskId upfront
# ---------------------------------------------------------------------------


def test_p1_7_admin_log_and_attempts_reject_invalid_task_id(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path)
    args_log = SimpleNamespace(task_id="abc", attempt_number=None, offset=0, max_bytes=1024)
    args_att = SimpleNamespace(task_id="abc", attempt_number=None, cursor=None, limit=20)
    with pytest.raises(UsageError) as exc_log:
        handlers_mgmt_admin._task_log_read(args_log, ctx)
    assert exc_log.value.code == "invalid_task_id"
    assert exc_log.value.exit_code == 2

    with pytest.raises(UsageError) as exc_att:
        handlers_mgmt_admin._task_attempts(args_att, ctx)
    assert exc_att.value.code == "invalid_task_id"
    assert exc_att.value.exit_code == 2


# ---------------------------------------------------------------------------
# 8. T3-P1-8: Implicit project notice emitted before confirmation prompt
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "handler_name,cmd_args", [("_porcelain_cancel", {"all": True}), ("_porcelain_retry", {"group": "g1"})]
)
def test_p1_8_implicit_project_emitted_before_confirm_prompt(
    tmp_path: Path, handler_name: str, cmd_args: dict[str, Any]
) -> None:
    proj = _fake_proj(tmp_path, source="environment")
    stderr = io.StringIO()
    ctx = _make_ctx(tmp_path, stderr=stderr, yes=False)
    seen_before_prompt: list[str] = []

    def fake_ask_yes_no(*a: Any, **kw: Any) -> bool:
        seen_before_prompt.append(stderr.getvalue())
        return False

    fake_frozen = [
        SimpleNamespace(
            task_id=SimpleNamespace(value="000000000001"),
            phase="queued",
            attempt_id=None,
            fencing_token=None,
        ),
        SimpleNamespace(
            task_id=SimpleNamespace(value="000000000002"),
            phase="queued",
            attempt_id=None,
            fencing_token=None,
        ),
    ]
    ns_kwargs: dict[str, Any] = {
        "targets": [],
        "group": cmd_args.get("group"),
        "all": cmd_args.get("all", False),
        "supersede_attempt": None,
    }
    args = SimpleNamespace(**ns_kwargs)
    handler = getattr(handlers_everyday, handler_name)
    with (
        patch.object(handlers_everyday, "resolve_project_ctx", return_value=proj),
        patch.object(handlers_everyday, "make_query_facade", return_value=SimpleNamespace()),
        patch.object(handlers_everyday, "collect_frozen_targets", return_value=fake_frozen),
        patch.object(handlers_everyday, "_filter_frozen_by_group", return_value=fake_frozen),
        patch.object(handlers_everyday, "ask_yes_no", side_effect=fake_ask_yes_no),
    ):
        with pytest.raises(UsageError) as exc:
            handler(args, ctx)
    assert exc.value.code == "cancelled_by_user"
    assert seen_before_prompt
    assert "Project:" in seen_before_prompt[0]
    assert "$QEXP_SHARED_ROOT" in seen_before_prompt[0]


# ---------------------------------------------------------------------------
# 9. T3-P1-9 dispatch: machine mismatch remediation keeps --runtime-root
# ---------------------------------------------------------------------------


def test_p1_9_machine_mismatch_hint_includes_runtime_root(tmp_path: Path) -> None:
    rt = tmp_path / "rt with spaces"
    ctx = _make_ctx(tmp_path, expected_machine="want", runtime_root=rt)
    with pytest.raises(OperationalError) as exc:
        dispatch.assert_expected_machine(ctx, honor_env=False)
    assert exc.value.code == "machine_mismatch"
    assert exc.value.remediation
    cmd = exc.value.remediation[0].command
    assert cmd is not None
    assert "--runtime-root" in cmd
    assert "rt with spaces" in cmd
    assert "admin check --identity" in cmd or "agent name" in cmd


def test_p1_9_machine_mismatch_initialized_hint_includes_runtime_root(tmp_path: Path) -> None:
    rt = tmp_path / "rt with spaces"
    rt.mkdir()
    ctx = _make_ctx(tmp_path, expected_machine="want", runtime_root=rt)
    fake_cfg = SimpleNamespace(machine_name=MachineName("have"))
    with (
        patch.object(dispatch.MachinePaths, "resolve", return_value=SimpleNamespace()),
        patch.object(dispatch.MachineConfigStore, "__init__", return_value=None),
        patch.object(dispatch.MachineConfigStore, "load_readonly", return_value=fake_cfg),
    ):
        with pytest.raises(OperationalError) as exc:
            dispatch.assert_expected_machine(ctx, honor_env=False)
    assert exc.value.code == "machine_mismatch"
    cmd = exc.value.remediation[0].command
    assert cmd is not None
    assert "--runtime-root" in cmd
    assert "rt with spaces" in cmd
    assert "agent name" in cmd


# ---------------------------------------------------------------------------
# 10. T3-P1-10: /a and /a/.qexp normalize equally in status, down, and use
# ---------------------------------------------------------------------------


def test_p1_10_dot_qexp_equivalence_across_status_down_use(tmp_path: Path) -> None:
    assert preprocess_argv(["-p", "/a", "status", "-p", "/a/.qexp", "--json"])
    assert select_project_or_path("/a/.qexp", "/a") == "/a/.qexp"
    assert select_project_or_path("/a", "/a/.qexp") == "/a"

    out = io.StringIO()
    err = io.StringIO()
    rc = entry_cli.main(
        ["-p", str(tmp_path / "a"), "use", str(tmp_path / "a" / ".qexp"), "--json"],
        runtime_root=tmp_path / "rt",
        stdout=out,
        stderr=err,
        cwd=tmp_path,
        env={},
    )
    assert rc == 0
    assert json.loads(out.getvalue())["action"] == "set"


# ---------------------------------------------------------------------------
# 11. T3-P1-11: Early run validation error preserves submission_context
# ---------------------------------------------------------------------------


def test_p1_11_run_early_validation_error_preserves_submission_context(tmp_path: Path) -> None:
    proj = _fake_proj(tmp_path, source="cli")
    stdout = io.StringIO()
    ctx = _make_ctx(tmp_path, stdout=stdout, output_format="json", submission_mode="command")
    args = SimpleNamespace(
        manifest_file=None,
        argv=["echo", "hi"],
        group="G",
        idempotency_key="userkey",
        env_assignments=["bad_no_equals"],
        front=False,
        cpu=False,
        gpus=None,
        cpus=None,
        name=None,
        cwd=None,
        depends_on=None,
        live_progress_override=None,
        inherit_env="auto",
        workers=None,
        placement_workers=None,
        dry_run=False,
        no_activate=True,
        only=None,
        deps=None,
        no_group=False,
    )
    with patch.object(handlers_everyday, "resolve_project_ctx", return_value=proj):
        with pytest.raises(UsageError) as exc:
            handlers_everyday._porcelain_run(args, ctx)
    assert exc.value.code == "invalid_env"
    sub_ctx = exc.value.details["submission_context"]
    assert sub_ctx["project"] == {"path": str(proj.project_root), "source": "cli"}
    assert sub_ctx["group"]["name"] == "G"
    assert sub_ctx["idempotency_key"] == "userkey"


def test_p1_11_clone_invalid_group_preserves_submission_context(tmp_path: Path) -> None:
    proj = _fake_proj(tmp_path, source="cli")
    ctx = _make_ctx(tmp_path, output_format="json", submission_mode="command")
    args = SimpleNamespace(
        target="000000000001",
        argv=[],
        group="bad group",
        no_group=False,
        idempotency_key="clonekey",
        env_assignments=None,
        unset_env=None,
        front=False,
        cpu=False,
        gpus=None,
        cpus=None,
        name=None,
        cwd=None,
        depends_on=None,
        live_progress_override=None,
        inherit_env=None,
        workers=None,
        placement_workers=None,
        dry_run=False,
        no_activate=True,
    )
    with (
        patch.object(handlers_everyday, "resolve_project_ctx", return_value=proj),
        patch.object(handlers_everyday, "make_query_facade", return_value=SimpleNamespace()),
        patch.object(handlers_everyday, "_resolve_write_target", return_value="000000000001"),
        patch.object(
            handlers_everyday,
            "clone_task",
            side_effect=UsageError("invalid group name", code="invalid_group"),
        ),
    ):
        with pytest.raises(UsageError) as exc:
            handlers_everyday._porcelain_clone(args, ctx)
    assert exc.value.code == "invalid_group"
    sub_ctx = exc.value.details["submission_context"]
    assert sub_ctx["project"] == {"path": str(proj.project_root), "source": "cli"}
    assert sub_ctx["group"]["name"] == "bad group"
    assert sub_ctx["idempotency_key"] == "clonekey"


def test_p1_11_clone_invalid_group_dispatch_json_receipt(tmp_path: Path) -> None:
    proj = _fake_proj(tmp_path, source="cli")
    stdout = io.StringIO()
    stderr = io.StringIO()
    with (
        patch.object(handlers_everyday, "resolve_project_ctx", return_value=proj),
        patch.object(handlers_everyday, "make_query_facade", return_value=SimpleNamespace()),
        patch.object(handlers_everyday, "_resolve_write_target", return_value="000000000001"),
        patch.object(handlers_everyday, "_local_runtime_id", return_value=None),
        patch.object(
            handlers_everyday,
            "clone_task",
            side_effect=UsageError("invalid group name", code="invalid_group"),
        ),
    ):
        rc = dispatch.dispatch_cli(
            ["clone", "000000000001", "--json", "--group", "bad group", "--idempotency-key", "clonekey"],
            runtime_root=tmp_path / "rt",
            stdout=stdout,
            stderr=stderr,
            cwd=tmp_path,
            env={},
        )
    assert rc == 2, stdout.getvalue()
    payload = json.loads(stdout.getvalue())
    assert payload["outcome"] == "rejected"
    assert payload["error"]["code"] == "invalid_group"
    assert payload["project"] == {"path": str(proj.project_root), "source": "cli"}
    assert payload["group"]["name"] == "bad group"
    assert payload["idempotency_key"] == "clonekey"


# ---------------------------------------------------------------------------
# 12. T3-P1-12: Empty explicit setters raise exit 2 instead of reading
# ---------------------------------------------------------------------------


def test_p1_12_empty_explicit_setters_rejected(tmp_path: Path) -> None:
    out = io.StringIO()
    err = io.StringIO()
    rc = entry_cli.main(
        ["use", "--project", "", "--json"],
        runtime_root=tmp_path / "rt",
        stdout=out,
        stderr=err,
        cwd=tmp_path,
        env={},
    )
    assert rc == 2
    assert json.loads(out.getvalue())["error"]["code"] == "usage_error"

    ctx = _make_ctx(tmp_path, runtime_root=tmp_path / "rt")
    with pytest.raises(UsageError) as exc:
        handlers_mgmt_admin._agent_name(SimpleNamespace(set_to=""), ctx)
    assert exc.value.code == "invalid_machine_name"
    assert exc.value.exit_code == 2


# ---------------------------------------------------------------------------
# 13. T4-P1-01: agent init --details option exists
# ---------------------------------------------------------------------------


def test_t4_p1_01_agent_init_accepts_details_flag() -> None:
    from qqtools.plugins.qexp.app.cli.output import RenderContext
    from qqtools.plugins.qexp.app.cli.output.views_lifecycle import render_machine_init

    parser = build_parser()
    parsed = parser.parse_args(["agent", "init", "--machine", "alpha", "--details"])
    assert parsed.details is True
    assert get_command_spec(parsed) is not None
    rendered = render_machine_init(
        {
            "machine_name": "alpha",
            "runtime_root": "/srv/rt",
            "runtime_id": "rt_000000000000000000000001",
            "registry_revision": 1,
        },
        RenderContext(format="human", details=True),
    )
    assert "Runtime ID" in rendered
    assert "rt_000000000000000000000001" in rendered


def test_cross_track_saved_context_path_uses_custom_runtime_root(tmp_path: Path) -> None:
    custom_rt = tmp_path / "custom-rt"
    ctx = _make_ctx(tmp_path, runtime_root=custom_rt)
    with patch.object(dispatch, "format_project_source_suffix", return_value="from custom") as mock_suffix:
        line = dispatch.format_project_line(
            str(tmp_path / "proj"),
            "saved",
            cwd=ctx.cwd,
            saved_context_path=dispatch.resolve_runtime_root(ctx) / "cli" / "saved-context.json",
        )
    assert "from custom" in line
    assert mock_suffix.call_args.kwargs["saved_context_path"] == custom_rt / "cli" / "saved-context.json"


# ---------------------------------------------------------------------------
# 14. T4-P1-04: _parse_gpu_spec rejects empty comma-separated segments
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_spec", ["0,,2", ",0", "0,", ",", ""])
def test_t4_p1_04_parse_gpu_spec_rejects_empty_segments(bad_spec: str) -> None:
    with pytest.raises(UsageError):
        handlers_everyday._parse_gpu_spec(bad_spec)
