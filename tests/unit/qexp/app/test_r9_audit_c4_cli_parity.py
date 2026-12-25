"""Wave-9 Track-3 regression tests for CLI validation parity and fast-use checks."""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from qqtools.plugins.qexp.app.cli import dispatch  # noqa: F401

# isort: split
from qqtools.plugins.qexp.app.cli import handlers_mgmt_admin
from qqtools.plugins.qexp.app.cli.parser import build_parser
from qqtools.plugins.qexp.app.commands.machine_ctl import (
    notify_set,
    notify_setup,
    set_idle_job_config,
    set_project_config,
)
from qqtools.plugins.qexp.app.commands.models import OperationalError, ProjectResolution, UsageError
from qqtools.plugins.qexp.entry import cli as entry_cli
from qqtools.plugins.qexp.kernel import MachineName, ProjectId, Revision
from qqtools.plugins.qexp.machine import AgentConfig, MachineConfigStore, MachinePaths
from qqtools.plugins.qexp.project import initialize_shared_root
from qqtools.plugins.qexp.storage import DurableStore


def _run_cli(
    argv: list[str],
    *,
    cwd: Path,
    runtime_root: Path,
    env: dict[str, str] | None = None,
) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    rc = entry_cli.main(
        argv,
        runtime_root=runtime_root,
        stdin=io.StringIO(""),
        stdout=out,
        stderr=err,
        cwd=cwd,
        env=env or {},
    )
    return rc, out.getvalue(), err.getvalue()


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
# T3-P1-1: CLI ID / group / phase / machine / rebind validation parity
# ---------------------------------------------------------------------------


def test_t3_p1_1_admin_clean_invalid_task_id_exits_2(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    proj = _proj_res(tmp_path)
    with patch.object(handlers_mgmt_admin, "resolve_project_ctx", return_value=proj):
        rc, out, _ = _run_cli(
            ["-p", str(proj.project_root), "admin", "clean", "--task-id", "bad tid!", "--dry-run", "--json"],
            cwd=tmp_path,
            runtime_root=rt,
        )
    assert rc == 2
    payload = json.loads(out)
    assert payload["ok"] is False
    assert payload["error"]["code"] == "invalid_task_id"


@pytest.mark.parametrize(
    "argv",
    [
        ["wait", "--group", "bad group!"],
        ["task", "list", "--group", "bad group!"],
        ["admin", "clean", "--group", "bad group!"],
    ],
)
def test_t3_p1_1_invalid_group_rejected_by_parser(argv: list[str]) -> None:
    parser = build_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(argv)
    assert exc_info.value.code == 2


@pytest.mark.parametrize("bad_phase", ["QUEUED", "unknown", ""])
def test_t3_p1_1_task_list_invalid_phase_exits_2(tmp_path: Path, bad_phase: str) -> None:
    rt = tmp_path / "rt"
    proj = _proj_res(tmp_path)
    with patch.object(handlers_mgmt_admin, "resolve_project_ctx", return_value=proj):
        rc, out, _ = _run_cli(
            ["-p", str(proj.project_root), "task", "list", "--phase", bad_phase, "--json"],
            cwd=tmp_path,
            runtime_root=rt,
        )
    assert rc == 2
    payload = json.loads(out)
    assert payload["ok"] is False
    assert payload["error"]["code"] == "invalid_task_phase"


def test_t3_p1_1_up_invalid_machine_name_exits_2(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    proj = tmp_path / "proj"
    proj.mkdir()
    rc, out, _ = _run_cli(
        ["up", "--machine", "bad machine!", str(proj), "--json"],
        cwd=tmp_path,
        runtime_root=rt,
    )
    assert rc == 2
    payload = json.loads(out)
    assert payload["ok"] is False
    assert payload["error"]["code"] == "invalid_machine_name"


@pytest.mark.parametrize(
    ("extra_args", "expected_code"),
    [
        (["--operation-id", ""], "invalid_identifier"),
        (["--confirm-generation", "bad gen!"], "invalid_identifier"),
    ],
)
def test_t3_p1_1_admin_rebind_invalid_ids_exit_2(
    tmp_path: Path,
    extra_args: list[str],
    expected_code: str,
) -> None:
    rt = tmp_path / "rt"
    proj = tmp_path / "proj"
    proj.mkdir()
    rc, out, _ = _run_cli(
        ["admin", "rebind", str(proj), *extra_args, "--json"],
        cwd=tmp_path,
        runtime_root=rt,
    )
    assert rc == 2
    payload = json.loads(out)
    assert payload["ok"] is False
    assert payload["error"]["code"] == expected_code


# ---------------------------------------------------------------------------
# T3-P1-2: Duration flag bounds and UsageError mapping in machine_ctl
# ---------------------------------------------------------------------------


def test_t3_p1_2_notify_setup_invalid_webhook_raises_usage_error(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    with pytest.raises(UsageError) as exc_info:
        notify_setup(rt, webhook="http://insecure.example.com/hook", allow_volatile_for_test=True)
    assert exc_info.value.code == "invalid_webhook_url"


def test_t3_p1_2_notify_set_invalid_webhook_env_raises_usage_error(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    rt.mkdir()
    with pytest.raises(UsageError) as exc_info:
        notify_set(rt, webhook_env="not-valid-env!", allow_volatile_for_test=True)
    assert exc_info.value.code == "invalid_argument"
    assert "webhook_env" in str(exc_info.value)


def test_t3_p1_2_notify_missing_runtime_root_raises_operational_error(tmp_path: Path) -> None:
    rt = tmp_path / "missing-rt"
    with pytest.raises(OperationalError) as set_exc:
        notify_set(rt, enabled=True, allow_volatile_for_test=True)
    assert set_exc.value.code == "notify_update_failed"

    with pytest.raises(OperationalError) as setup_exc:
        notify_setup(
            rt,
            webhook="https://open.feishu.cn/open-apis/bot/v2/hook/valid-token-123",
            allow_volatile_for_test=True,
        )
    assert setup_exc.value.code == "notify_setup_failed"


def test_t3_p1_2_notify_set_corrupt_policy_raises_operational_error(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    policy_file = rt / "notifications" / "policy-global.json"
    policy_file.parent.mkdir(parents=True)
    policy_file.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(OperationalError) as exc_info:
        notify_set(rt, enabled=True, allow_volatile_for_test=True)
    assert exc_info.value.code == "notify_update_failed"


def test_t3_p1_2_set_project_config_invalid_input_raises_usage_error(tmp_path: Path) -> None:
    proj = tmp_path / "proj" / ".qexp"
    proj.mkdir(parents=True)
    durable = DurableStore()
    initialize_shared_root(
        proj,
        storage=durable,
        project_id=ProjectId("prj_0123456789abcdef"),
    )
    with pytest.raises(UsageError) as exc_info:
        set_project_config(
            proj,
            "lease",
            {"clock_provider_priority": ["not_a_provider"]},
            machine_name="node-a",
            storage=durable,
        )
    assert exc_info.value.code == "invalid_argument"


def test_t3_p1_2_set_idle_job_config_invalid_args_raise_usage_error_and_conflict_operational(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    paths = MachinePaths.resolve(rt, allow_volatile_for_test=True)
    cfg_store = MachineConfigStore(paths)
    cfg_store.save_config(
        AgentConfig(
            schema_version=2,
            revision=Revision(1),
            machine_name=MachineName("node-a"),
            agent_mode="on_demand",
            loop_interval_s=1.0,
            updated_at="2026-01-01T00:00:00Z",
        )
    )
    with pytest.raises(UsageError) as exc_info:
        set_idle_job_config(rt, command="echo hi | cat", allow_volatile_for_test=True)
    assert exc_info.value.code == "shell_operator_forbidden"

    with pytest.raises(OperationalError) as conflict_exc:
        set_idle_job_config(rt, enabled=True, command="echo hi", gpu_ids=(0,), allow_volatile_for_test=True)
    assert conflict_exc.value.code == "idle_job_conflict"


@pytest.mark.parametrize(
    "argv",
    [
        ["notify", "set", "--timeout", "0"],
        ["notify", "set", "--timeout", "-1"],
        ["project", "config", "set", "progress", "--interval", "0"],
        ["project", "config", "set", "launch-handoff", "--timeout", "0"],
        ["project", "config", "set", "lease", "--renew-interval", "0"],
        ["project", "config", "set", "lease", "--max-clock-skew", "-0.1"],
        ["project", "config", "set", "lease", "--clock-observation-max-age", "0"],
        ["project", "config", "set", "lease", "--clock-provider-margin", "-1"],
        ["project", "config", "set", "lease", "--renewal-commit-margin", "-1"],
        ["agent", "config", "idle-job", "set", "--idle-delay", "-1"],
        ["agent", "config", "idle-job", "set", "--stop-timeout", "0"],
    ],
)
def test_t3_p1_2_duration_flags_reject_out_of_bound_values(argv: list[str]) -> None:
    parser = build_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(argv)
    assert exc_info.value.code == 2


@pytest.mark.parametrize(
    "argv",
    [
        ["project", "config", "set", "lease", "--max-clock-skew", "0"],
        ["project", "config", "set", "lease", "--clock-provider-margin", "0"],
        ["project", "config", "set", "lease", "--renewal-commit-margin", "0"],
        ["agent", "config", "idle-job", "set", "--idle-delay", "0"],
    ],
)
def test_t3_p1_2_nonnegative_duration_flags_allow_zero(argv: list[str]) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    assert args is not None


# ---------------------------------------------------------------------------
# T3-P1-3: fast `use` saved-context validation and tilde normalization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "content",
    [
        "{corrupt json",
        json.dumps({"schema_version": 1, "shared_root": "   ", "project_id": None, "updated_at": None}),
        json.dumps({"schema_version": 1, "shared_root": "/tmp/p/.qexp", "project_id": "bad id!", "updated_at": None}),
    ],
)
def test_t3_p1_3_fast_use_show_corrupt_saved_context_code(tmp_path: Path, content: str) -> None:
    rt = tmp_path / "rt"
    ctx_file = rt / "cli" / "saved-context.json"
    ctx_file.parent.mkdir(parents=True)
    ctx_file.write_text(content, encoding="utf-8")

    rc, out, _ = _run_cli(["use", "--show", "--json"], cwd=tmp_path, runtime_root=rt)

    assert rc == 1
    envelope = json.loads(out)
    assert envelope["ok"] is False
    assert envelope["error"]["code"] == "corrupt_saved_context"


def test_t3_p1_3_fast_use_tilde_and_expanded_path_do_not_conflict(tmp_path: Path) -> None:
    home = tmp_path / "home"
    proj = home / "proj"
    proj.mkdir(parents=True)
    rt = tmp_path / "rt"

    rc, out, err = _run_cli(
        ["-p", "~/proj", "use", str(proj), "--json"],
        cwd=tmp_path,
        runtime_root=rt,
        env={"HOME": str(home)},
    )

    assert rc == 0, err
    payload = json.loads(out)
    assert payload["action"] == "set"
    assert payload["shared_root"] == str(proj / ".qexp")
