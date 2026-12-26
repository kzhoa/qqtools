"""Wave-10 Track-3 regression tests for CLI validation parity and hygiene fixes."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from qqtools.plugins.qexp.app.cli import dispatch  # noqa: F401

# isort: split
from qqtools.plugins.qexp.app.cli import handlers_everyday, handlers_mgmt_admin
from qqtools.plugins.qexp.app.cli.dispatch import CliRuntimeContext
from qqtools.plugins.qexp.app.cli.parser import build_parser
from qqtools.plugins.qexp.app.commands import machine_ctl
from qqtools.plugins.qexp.app.commands.models import ProjectResolution, UsageError
from qqtools.plugins.qexp.entry import cli as entry_cli
from qqtools.plugins.qexp.kernel import MachineName, ProjectId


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


def _ctx(cwd: Path, env: dict[str, str] | None = None) -> CliRuntimeContext:
    return CliRuntimeContext(
        runtime_root=None,
        expected_machine=None,
        project_arg=None,
        output_format="human",
        details=False,
        quiet=False,
        yes=False,
        no_input=True,
        color=False,
        unicode=True,
        terminal_width=80,
        is_tty=False,
        stdin=io.StringIO(""),
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        cwd=cwd,
        env=env or {},
    )


# ---------------------------------------------------------------------------
# T3-P1-1: --interval validation at parse time and no falsy 0 fallback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cmd", [["ps"], ["queue"], ["logs"], ["show"], ["wait", "t_1"]])
@pytest.mark.parametrize("bad", ["0", "0s", "0.0", "-1", "-0.5s", "foo", "nan", "inf"])
def test_t3_p1_1_interval_rejects_invalid_values_without_watch(cmd: list[str], bad: str) -> None:
    parser = build_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args([*cmd, "--interval", bad])
    assert exc_info.value.code == 2


@pytest.mark.parametrize("cmd", [["ps"], ["queue"], ["logs"], ["show"], ["wait", "t_1"]])
@pytest.mark.parametrize(("raw", "expected"), [("0.5", 0.5), ("0.5s", 0.5), ("1.5m", 90.0)])
def test_t3_p1_1_interval_parses_positive_fractional_durations(cmd: list[str], raw: str, expected: float) -> None:
    parser = build_parser()
    args = parser.parse_args([*cmd, "--interval", raw])
    val = getattr(args, "interval", None)
    if val is None:
        val = getattr(args, "interval_seconds", None)
    assert val == pytest.approx(expected)


def test_t3_p1_1_resolve_interval_rejects_zero_and_supports_legacy_strings() -> None:
    assert handlers_everyday._resolve_interval(None, default=2.0) == 2.0
    assert handlers_everyday._resolve_interval(0.25, default=2.0) == 0.25
    assert handlers_everyday._resolve_interval("0.5s", default=2.0) == pytest.approx(0.5)
    for bad in (0, 0.0, "0", "0s", -1, "foo", "", "   "):
        with pytest.raises(UsageError) as exc_info:
            handlers_everyday._resolve_interval(bad, default=2.0)
        assert exc_info.value.code == "invalid_duration"


# ---------------------------------------------------------------------------
# T3-P1-2: Exit-2 UsageError for gpus and admin clean waiver machine names
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("spec", ["0,-1", "-1", "0,0", "1, 2, 1"])
def test_t3_p1_2_parse_gpu_spec_rejects_negative_and_duplicate_ids(spec: str) -> None:
    with pytest.raises(UsageError) as exc_info:
        handlers_everyday._parse_gpu_spec(spec)
    assert exc_info.value.code == "invalid_gpu_ids"


def test_t3_p1_2_parse_gpu_spec_accepts_valid_specs() -> None:
    assert handlers_everyday._parse_gpu_spec("all") == (None, "auto")
    assert handlers_everyday._parse_gpu_spec("none") == ((), "explicit")
    assert handlers_everyday._parse_gpu_spec("0, 2") == ((0, 2), "explicit")


@pytest.mark.parametrize("flag", ["--waive-unregistered-machine", "--waive-offline-machine"])
def test_t3_p1_2_admin_clean_invalid_waive_machine_exits_2(tmp_path: Path, flag: str) -> None:
    rt = tmp_path / "rt"
    proj = _proj_res(tmp_path)
    with patch.object(handlers_mgmt_admin, "resolve_project_ctx", return_value=proj):
        rc, out, _ = _run_cli(
            [
                "-p",
                str(proj.project_root),
                "admin",
                "clean",
                flag,
                "bad machine!",
                "--dry-run",
                "--json",
            ],
            cwd=tmp_path,
            runtime_root=rt,
        )
    assert rc == 2
    payload = json.loads(out)
    assert payload.get("ok") is False


# ---------------------------------------------------------------------------
# T3-P1-3: clone --workers @all --idempotency-key preserves additive semantics
# ---------------------------------------------------------------------------


def test_t3_p1_3_deferred_all_resolver_additive_when_enforce_false() -> None:
    fake_store = SimpleNamespace(
        reader=SimpleNamespace(list_eligible_machine_names=lambda: (MachineName("node-a"), MachineName("node-b")))
    )

    from dataclasses import dataclass

    @dataclass(frozen=True)
    class _Req:
        worker_delta: dict[str, dict[str, object]]
        expected_active_workers: tuple[str, ...] | None = None
        raw_worker_delta: dict[str, dict[str, object]] | None = None
        raw_expected_active_workers: tuple[str, ...] | None = None

    req = _Req(worker_delta={})
    additive_resolver = handlers_everyday._make_deferred_all_resolver(
        group="g1",
        current_machine="node-a",
        enforce_expected_active=False,
    )
    res_additive = additive_resolver(fake_store, req)
    assert set(res_additive.worker_delta.keys()) == {"node-a", "node-b"}
    assert res_additive.expected_active_workers is None
    assert res_additive.raw_expected_active_workers is None

    strict_resolver = handlers_everyday._make_deferred_all_resolver(
        group="g1",
        current_machine="node-a",
    )
    res_strict = strict_resolver(fake_store, req)
    assert res_strict.expected_active_workers == ("node-a", "node-b")
    assert res_strict.raw_expected_active_workers == ("@all",)


def test_t3_p1_3_porcelain_clone_passes_enforce_expected_active_false(tmp_path: Path) -> None:
    proj = _proj_res(tmp_path)
    ctx = _ctx(tmp_path)
    args = argparse.Namespace(
        target="t_123456",
        argv=[],
        name=None,
        group="g1",
        no_group=False,
        cwd=None,
        env_assignments=[],
        unset_env=[],
        inherit_env=None,
        depends_on=[],
        cpu=False,
        gpus=None,
        cpus=None,
        front=False,
        workers="@all",
        idempotency_key="k1",
        dry_run=False,
        no_activate=True,
        live_progress_override=None,
        placement_workers=None,
    )
    fake_res = SimpleNamespace(outcome="committed", activation=None, warnings=(), task_ids=("t_new",))
    captured: dict[str, object] = {}

    def _fake_clone_task(*_args: object, **kwargs: object) -> object:
        captured.update(kwargs)
        return fake_res

    with (
        patch.object(handlers_everyday, "resolve_project_ctx", return_value=proj),
        patch.object(handlers_everyday, "resolve_runtime_root", return_value=tmp_path / "rt"),
        patch.object(handlers_everyday, "make_query_facade", return_value=MagicMock()),
        patch.object(handlers_everyday, "_resolve_write_target", return_value="t_123456"),
        patch.object(handlers_everyday, "_validate_submission_cli_options"),
        patch.object(handlers_everyday, "clone_task", side_effect=_fake_clone_task),
    ):
        handlers_everyday._porcelain_clone(args, ctx)

    assert captured["raw_expected_active_workers"] is None
    resolver = captured["resolve_deferred_workers"]
    assert callable(resolver)
    fake_store = SimpleNamespace(reader=SimpleNamespace(list_eligible_machine_names=lambda: (MachineName("node-a"),)))
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class _Req:
        worker_delta: dict[str, dict[str, object]]
        expected_active_workers: tuple[str, ...] | None = None
        raw_worker_delta: dict[str, dict[str, object]] | None = None
        raw_expected_active_workers: tuple[str, ...] | None = None

    resolved = resolver(fake_store, _Req(worker_delta={}))
    assert resolved.expected_active_workers is None


# ---------------------------------------------------------------------------
# T3-P1-4: Reject empty --clock-provider-priority
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", ["", ",,,", "   ", " , , "])
def test_t3_p1_4_empty_clock_provider_priority_exits_2(tmp_path: Path, bad: str) -> None:
    rt = tmp_path / "rt"
    proj = _proj_res(tmp_path)
    with patch.object(handlers_mgmt_admin, "resolve_project_ctx", return_value=proj):
        rc, out, _ = _run_cli(
            [
                "-p",
                str(proj.project_root),
                "project",
                "config",
                "set",
                "lease",
                "--ttl",
                "60",
                "--clock-provider-priority",
                bad,
                "--json",
            ],
            cwd=tmp_path,
            runtime_root=rt,
        )
    assert rc == 2
    payload = json.loads(out)
    assert payload["error"]["code"] == "invalid_clock_provider_priority"


# ---------------------------------------------------------------------------
# Track-3 P2 hygiene fixes
# ---------------------------------------------------------------------------


def test_p2_fast_use_show_with_path_conflicts(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    rc, out, _ = _run_cli(["use", "--show", str(tmp_path / "proj"), "--json"], cwd=tmp_path, runtime_root=rt)
    assert rc == 2
    payload = json.loads(out)
    assert payload["error"]["code"] == "conflicting_flags"


def test_p2_handler_use_show_with_path_conflicts(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    args = argparse.Namespace(show=True, clear=False, use_path=str(tmp_path / "proj"), project=None)
    with patch.object(handlers_everyday, "resolve_runtime_root", return_value=tmp_path / "rt"):
        with pytest.raises(UsageError) as exc_info:
            handlers_everyday._use(args, ctx)
    assert exc_info.value.code == "conflicting_flags"


def test_p2_fast_use_saved_root_slash_dot_qexp_displays_root(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    ctx_file = rt / "cli" / "saved-context.json"
    ctx_file.parent.mkdir(parents=True, exist_ok=True)
    ctx_file.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "shared_root": "/.qexp",
                "project_id": None,
                "updated_at": "2026-01-01T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    rc, out, _ = _run_cli(["use", "--show"], cwd=tmp_path, runtime_root=rt)
    assert rc == 0
    assert out.strip() == "Saved project context: /"


def test_p2_resolve_cli_path_honors_ctx_env_home(tmp_path: Path) -> None:
    fake_home = str(tmp_path / "fake-home")
    ctx = _ctx(tmp_path / "work", env={"HOME": fake_home})
    assert handlers_mgmt_admin._resolve_cli_path("~", ctx) == fake_home
    assert handlers_mgmt_admin._resolve_cli_path("~/sub/dir", ctx) == str(Path(fake_home) / "sub" / "dir")


def test_p2_notify_functions_forward_env_to_resolve_paths(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    custom_env = {"XDG_STATE_HOME": str(tmp_path / "state")}
    with (
        patch.object(machine_ctl, "_resolve_paths", wraps=machine_ctl._resolve_paths) as spy,
        patch.object(machine_ctl.notif_store, "resolve_policy", return_value={"ok": True}),
    ):
        machine_ctl.notify_show(rt, env=custom_env, allow_volatile_for_test=True)
    assert spy.call_args.kwargs["env"] == custom_env

    fake_paths = SimpleNamespace(root=rt)
    fake_policy = {"revision": 0, "override": {"enabled": True, "destination": {"kind": "feishu"}}}
    with (
        patch.object(machine_ctl, "_resolve_paths", return_value=fake_paths) as spy,
        patch.object(machine_ctl.notif_store, "validate_webhook"),
        patch.object(machine_ctl.notif_store, "stage_webhook", return_value="cred_1"),
        patch.object(machine_ctl.notif_store, "policy_guard"),
        patch.object(machine_ctl.notif_store, "load_policy_unlocked", return_value=fake_policy),
        patch.object(machine_ctl.notif_store, "validate_override"),
        patch.object(machine_ctl.notif_store, "replace_policy_unlocked", return_value=fake_policy),
    ):
        machine_ctl.notify_setup(
            rt,
            webhook="https://open.feishu.cn/open-apis/bot/v2/hook/test",
            env=custom_env,
            allow_volatile_for_test=True,
        )
        assert [c.kwargs["env"] for c in spy.call_args_list] == [custom_env, custom_env]

        spy.reset_mock()
        machine_ctl.notify_set(rt, enabled=False, env=custom_env, allow_volatile_for_test=True)
        assert [c.kwargs["env"] for c in spy.call_args_list] == [custom_env, custom_env]

        spy.reset_mock()
        machine_ctl.notify_reset(rt, env=custom_env, allow_volatile_for_test=True)
        assert [c.kwargs["env"] for c in spy.call_args_list] == [custom_env]

        spy.reset_mock()
        machine_ctl.notify_enable(rt, env=custom_env, allow_volatile_for_test=True)
        assert [c.kwargs["env"] for c in spy.call_args_list] == [custom_env, custom_env]

        spy.reset_mock()
        machine_ctl.notify_disable(rt, env=custom_env, allow_volatile_for_test=True)
        assert [c.kwargs["env"] for c in spy.call_args_list] == [custom_env, custom_env]
