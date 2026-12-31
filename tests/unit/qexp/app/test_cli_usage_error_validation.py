"""Wave-8 R8-C4 regression tests ensuring invalid CLI arguments fail with exit 2 (UsageError/argparse)."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from qqtools.plugins.qexp.app.cli.dispatch import CliRuntimeContext

# isort: split
from qqtools.plugins.qexp.app.cli import handlers_everyday, handlers_mgmt_admin
from qqtools.plugins.qexp.app.cli.parser import build_parser
from qqtools.plugins.qexp.app.commands.models import ProjectResolution, UsageError
from qqtools.plugins.qexp.entry import cli as entry_cli
from qqtools.plugins.qexp.kernel import MachineName, ProjectId, ValidationError

_VALID_TASK_ID = "0123456789ab"


def _make_ctx(tmp_path: Path, *, project_arg: str | None = None) -> CliRuntimeContext:
    return CliRuntimeContext(
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        stdin=io.StringIO(),
        env={"QEXP_MACHINE_RUNTIME_ROOT": str(tmp_path / "rt")},
        cwd=tmp_path,
        project_arg=project_arg,
        runtime_root=tmp_path / "rt",
        expected_machine=None,
        output_format="human",
        color=False,
        unicode=False,
        terminal_width=120,
        is_tty=False,
        yes=False,
        no_input=True,
        quiet=False,
        details=False,
    )


def _proj_res(tmp_path: Path) -> ProjectResolution:
    root = tmp_path / "proj"
    shared = root / ".qexp"
    shared.mkdir(parents=True, exist_ok=True)
    return ProjectResolution(
        project_root=root,
        shared_root=shared,
        source="flag",
        project_id=ProjectId("prj_0123456789abcdef"),
        machine_name=MachineName("node-a"),
    )


# ---------------------------------------------------------------------------
# 1. parser.py cleanup and numeric bounds (exit 2 via argparse)
# ---------------------------------------------------------------------------


def test_parser_single_value_action_not_duplicated() -> None:
    parser_path = (
        Path(__file__).resolve().parents[4] / "src" / "qqtools" / "plugins" / "qexp" / "app" / "cli" / "parser.py"
    )
    text = parser_path.read_text(encoding="utf-8")
    assert text.count("class _SingleValueAction(") == 1


@pytest.mark.parametrize(
    "argv",
    [
        ["admin", "qualify-mount", "-p", "/tmp", "--rounds", "0"],
        ["admin", "qualify-mount", "-p", "/tmp", "--rounds", "-3"],
        ["admin", "qualify-mount", "-p", "/tmp", "--barrier-timeout", "0"],
        ["admin", "qualify-mount", "-p", "/tmp", "--barrier-timeout", "-1.5"],
        ["admin", "qualify-mount", "-p", "/tmp", "--barrier-timeout", "nan"],
        ["admin", "qualify-mount", "-p", "/tmp", "--barrier-timeout", "inf"],
        ["admin", "log", _VALID_TASK_ID, "--offset", "-1"],
        ["agent", "start", "--timeout", "0"],
        ["agent", "start", "--timeout", "0s"],
        ["agent", "start", "--timeout", "-5"],
        ["agent", "diagnostics", "active", "--limit", "0"],
        ["agent", "diagnostics", "active", "--limit", "-2"],
        ["agent", "diagnostics", "history", "--limit", "0"],
        ["agent", "diagnostics", "history", "--limit", "-2"],
        ["queue", "--group", "a..b"],
    ],
)
def test_parser_rejects_nonpositive_and_negative_args_with_exit_2(argv: list[str]) -> None:
    parser = build_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(argv)
    assert exc_info.value.code == 2


def test_parser_accepts_positive_duration_for_agent_start_timeout() -> None:
    ns = build_parser().parse_args(["agent", "start", "--timeout", "15s"])
    assert ns.timeout == 15.0


# ---------------------------------------------------------------------------
# 2. page-size bounds and invalid --cursor wrapped into UsageError
# ---------------------------------------------------------------------------


def test_group_list_and_history_page_size_above_1000_raise_usage_error(tmp_path: Path) -> None:
    proj = _proj_res(tmp_path)
    ctx = _make_ctx(tmp_path, project_arg=str(proj.project_root))

    g_args = SimpleNamespace(
        page_size="5000", cursor=None, all_groups=False, dispatch=None, worker_state=None, attention=False
    )
    with (
        patch.object(handlers_mgmt_admin, "resolve_project_ctx", return_value=proj),
        patch.object(handlers_mgmt_admin, "make_query_facade", return_value=MagicMock()),
        pytest.raises(UsageError) as exc_g,
    ):
        handlers_mgmt_admin._group_list(g_args, ctx)
    assert exc_g.value.code == "invalid_argument"

    h_args = SimpleNamespace(page_size=5000, cursor=None, phase=None, group=None)
    with pytest.raises(UsageError) as exc_h:
        handlers_everyday._porcelain_history(h_args, ctx)
    assert exc_h.value.code == "invalid_argument"


def test_invalid_cursor_wrapped_as_usage_error_across_paginated_handlers(tmp_path: Path) -> None:
    proj = _proj_res(tmp_path)
    ctx = _make_ctx(tmp_path, project_arg=str(proj.project_root))
    facade = MagicMock()

    # agent diagnostics history (real inspect_diagnostics cursor validation)
    diag_args = SimpleNamespace(limit=10, cursor="not-an-int", project_id=None, reason=None, producer=None, scope=None)
    with (
        patch.object(handlers_mgmt_admin, "make_query_facade", return_value=facade),
        pytest.raises(UsageError) as exc_d,
    ):
        handlers_mgmt_admin._agent_diag_history(diag_args, ctx)
    assert exc_d.value.code == "invalid_cursor"

    # group list (real list_groups_page cursor validation)
    g_args = SimpleNamespace(
        page_size="10", cursor="bad-cur", all_groups=False, dispatch=None, worker_state=None, attention=False
    )
    with (
        patch.object(handlers_mgmt_admin, "resolve_project_ctx", return_value=proj),
        patch.object(handlers_mgmt_admin, "make_query_facade", return_value=facade),
        pytest.raises(UsageError) as exc_g,
    ):
        handlers_mgmt_admin._group_list(g_args, ctx)
    assert exc_g.value.code == "invalid_cursor"

    # admin attempts (real list_task_attempts cursor validation)
    a_args = SimpleNamespace(task_id=_VALID_TASK_ID, attempt_number=None, limit=10, cursor="bad-cur")
    with (
        patch.object(handlers_mgmt_admin, "resolve_project_ctx", return_value=proj),
        patch.object(handlers_mgmt_admin, "make_query_facade", return_value=facade),
        pytest.raises(UsageError) as exc_a,
    ):
        handlers_mgmt_admin._task_attempts(a_args, ctx)
    assert exc_a.value.code == "invalid_cursor"


def test_non_cursor_validation_error_propagates_unwrapped(tmp_path: Path) -> None:
    proj = _proj_res(tmp_path)
    ctx = _make_ctx(tmp_path, project_arg=str(proj.project_root))
    facade = MagicMock()
    internal_err = ValidationError("internal_corrupt_state", "unrelated internal validation failure")

    # agent diagnostics history
    diag_args = SimpleNamespace(limit=10, cursor="0", project_id=None, reason=None, producer=None, scope=None)
    with (
        patch.object(handlers_mgmt_admin, "make_query_facade", return_value=facade),
        patch.object(handlers_mgmt_admin, "inspect_diagnostics", side_effect=internal_err),
        pytest.raises(ValidationError) as exc_d,
    ):
        handlers_mgmt_admin._agent_diag_history(diag_args, ctx)
    assert exc_d.value.code == "internal_corrupt_state"

    # group list
    g_args = SimpleNamespace(
        page_size="10", cursor="0", all_groups=False, dispatch=None, worker_state=None, attention=False
    )
    with (
        patch.object(handlers_mgmt_admin, "resolve_project_ctx", return_value=proj),
        patch.object(handlers_mgmt_admin, "make_query_facade", return_value=facade),
        patch.object(handlers_mgmt_admin, "list_groups_page", side_effect=internal_err),
        pytest.raises(ValidationError) as exc_g,
    ):
        handlers_mgmt_admin._group_list(g_args, ctx)
    assert exc_g.value.code == "internal_corrupt_state"

    # admin attempts
    a_args = SimpleNamespace(task_id=_VALID_TASK_ID, attempt_number=None, limit=10, cursor="0")
    with (
        patch.object(handlers_mgmt_admin, "resolve_project_ctx", return_value=proj),
        patch.object(handlers_mgmt_admin, "make_query_facade", return_value=facade),
        patch.object(handlers_mgmt_admin, "list_task_attempts", side_effect=internal_err),
        pytest.raises(ValidationError) as exc_a,
    ):
        handlers_mgmt_admin._task_attempts(a_args, ctx)
    assert exc_a.value.code == "internal_corrupt_state"


# ---------------------------------------------------------------------------
# 3. Invalid IDs -> UsageError (exit 2) instead of ValidationError (exit 1)
# ---------------------------------------------------------------------------


def test_invalid_ids_raise_usage_error_in_handlers(tmp_path: Path) -> None:
    proj = _proj_res(tmp_path)
    ctx = _make_ctx(tmp_path, project_arg=str(proj.project_root))

    # agent name --set-to <bad>
    with pytest.raises(UsageError) as exc:
        handlers_mgmt_admin._agent_name(SimpleNamespace(set_to="bad name!"), ctx)
    assert exc.value.code == "invalid_machine_name"

    # agent config set --name <bad>
    with pytest.raises(UsageError) as exc:
        handlers_mgmt_admin._agent_config_set(
            SimpleNamespace(
                name="bad name!",
                agent_mode=None,
                external_vram_policy=None,
                external_vram_threshold_mib=None,
                log_max_size=None,
            ),
            ctx,
        )
    assert exc.value.code == "invalid_machine_name"

    # agent init --machine <bad>
    with pytest.raises(UsageError) as exc:
        handlers_mgmt_admin._agent_init(
            SimpleNamespace(init_machine="bad name!", agent_mode=None, detach_old_runtime=False, yes=False),
            ctx,
        )
    assert exc.value.code == "invalid_machine_name"

    # machine show <bad>
    with pytest.raises(UsageError) as exc:
        handlers_mgmt_admin._machine_show(SimpleNamespace(name="bad name!"), ctx)
    assert exc.value.code == "invalid_machine_name"

    # group worker list <bad>
    with pytest.raises(UsageError) as exc:
        handlers_mgmt_admin._group_worker_list(SimpleNamespace(group_name="bad group!"), ctx)
    assert exc.value.code == "invalid_group_name"

    # queue --worker <bad>
    with pytest.raises(UsageError) as exc:
        handlers_everyday._porcelain_queue(SimpleNamespace(worker="bad name!", group=None, watch=False), ctx)
    assert exc.value.code == "invalid_machine_name"

    # admin operation <bad>
    with pytest.raises(UsageError) as exc:
        handlers_mgmt_admin._admin_operation_show(SimpleNamespace(reference="bad op!"), ctx)
    assert exc.value.code == "invalid_identifier"

    # admin retire --machine <bad>
    with pytest.raises(UsageError) as exc:
        handlers_mgmt_admin._admin_retire(
            SimpleNamespace(path=str(proj.project_root), project_machine="bad name!", plan=True, apply=None),
            ctx,
        )
    assert exc.value.code == "invalid_machine_name"

    # admin rebind --operation-id <bad>
    with pytest.raises(UsageError) as exc:
        handlers_mgmt_admin._admin_rebind(
            SimpleNamespace(
                selector=str(proj.project_root),
                operation_id="bad op!",
                expected=None,
                authorize_rebind=False,
                confirm_generation=None,
            ),
            ctx,
        )
    assert exc.value.code == "invalid_identifier"

    # admin unstick <bad_tid> / <bad_aid> / reservation:<bad_aid>:1 / malformed reservation:
    with (
        patch.object(handlers_mgmt_admin, "resolve_project_ctx", return_value=proj),
        patch("qqtools.plugins.qexp.app.commands.admin_ops._resolve_paths", return_value=MagicMock()),
    ):
        with pytest.raises(UsageError) as exc:
            handlers_mgmt_admin._admin_unstick(SimpleNamespace(task_id="bad tid!", expected_target="att_1"), ctx)
        assert exc.value.code == "invalid_task_id"

        with pytest.raises(UsageError) as exc:
            handlers_mgmt_admin._admin_unstick(SimpleNamespace(task_id=_VALID_TASK_ID, expected_target="bad aid!"), ctx)
        assert exc.value.code == "invalid_attempt_id"

        with pytest.raises(UsageError) as exc:
            handlers_mgmt_admin._admin_unstick(
                SimpleNamespace(task_id=_VALID_TASK_ID, expected_target="reservation:bad aid!:1"), ctx
            )
        assert exc.value.code == "invalid_attempt_id"

        with pytest.raises(UsageError) as exc:
            handlers_mgmt_admin._admin_unstick(
                SimpleNamespace(task_id=_VALID_TASK_ID, expected_target="reservation:too:many:parts"), ctx
            )
        assert exc.value.code == "invalid_expected_target"


def test_entry_cli_exits_2_for_invalid_machine_name_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = entry_cli.main(
        ["--machine-runtime-root", str(tmp_path / "rt"), "--json", "agent", "name", "--set-to", "bad name!"]
    )
    assert rc == 2
    out = capsys.readouterr().out
    assert "internal_error" not in out
    assert "invalid_machine_name" in out
