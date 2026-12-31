"""Focused regression tests for Wave 11 Card C5 (Track 3 CLI & context P1/P2 fixes)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from qqtools.plugins.qexp.app.cli import dispatch, handlers_everyday, handlers_mgmt_admin
from qqtools.plugins.qexp.app.commands import admin_ops, context, manifest, setup_lifecycle
from qqtools.plugins.qexp.app.commands.models import OperationalError, ProjectResolution, UsageError
from qqtools.plugins.qexp.kernel import MachineName, PrincipalKind, ProjectId, VerifiedActor


def _make_ctx(
    tmp_path: Path,
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    project_arg: str | None = None,
    runtime_root: Path | None = None,
) -> dispatch.CliRuntimeContext:
    return dispatch.CliRuntimeContext(
        runtime_root=runtime_root or (tmp_path / "rt"),
        expected_machine=None,
        project_arg=project_arg,
        output_format="json",
        details=False,
        quiet=False,
        yes=True,
        no_input=True,
        color=False,
        unicode=False,
        terminal_width=120,
        is_tty=False,
        stdin=io.StringIO(),
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        cwd=cwd or tmp_path,
        env={} if env is None else env,
    )


def _run_cli(
    argv: list[str],
    *,
    tmp_path: Path,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    rc = dispatch.dispatch_cli(
        argv,
        cwd=cwd or tmp_path,
        env={} if env is None else env,
        stdout=stdout,
        stderr=stderr,
        stdin=io.StringIO(),
    )
    return rc, stdout.getvalue(), stderr.getvalue()


# ---------------------------------------------------------------------------
# T3-P1-1: Reject negative --gpus even when combined with --cpu
# ---------------------------------------------------------------------------


def test_normalize_lane_overrides_rejects_negative_gpus_with_cpu() -> None:
    with pytest.raises(UsageError) as exc_info:
        handlers_everyday._normalize_lane_overrides(True, -1, None)
    assert exc_info.value.code == "invalid_lane"


def test_normalize_lane_overrides_rejects_negative_cpus() -> None:
    with pytest.raises(UsageError) as exc_info:
        handlers_everyday._normalize_lane_overrides(True, None, -2)
    assert exc_info.value.code == "invalid_lane"


@pytest.mark.parametrize("subcmd", ["run", "clone"])
def test_cli_cpu_with_negative_gpus_exits_2(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, subcmd: str) -> None:
    proj_dir = tmp_path / "proj"
    rt = tmp_path / "rt"
    proj_res = ProjectResolution(
        shared_root=proj_dir / ".qexp",
        project_root=proj_dir,
        project_id=ProjectId("0123456789abcdef0123456789abcdef"),
        source="cli",
        machine_name=MachineName("m1"),
    )
    monkeypatch.setattr(handlers_everyday, "resolve_project_ctx", lambda *a, **kw: proj_res)
    monkeypatch.setattr(handlers_everyday, "make_query_facade", lambda *a, **kw: object())
    monkeypatch.setattr(handlers_everyday, "_local_runtime_id", lambda *a, **kw: None)
    monkeypatch.setattr(handlers_everyday, "local_machine_name", lambda *a, **kw: "m1")
    ctx = _make_ctx(tmp_path, runtime_root=rt, project_arg=str(proj_dir))
    if subcmd == "run":
        args = SimpleNamespace(
            manifest_file=None,
            only=None,
            deps=None,
            argv=["echo", "hi"],
            group=None,
            env_assignments=[],
            front=False,
            cpu=True,
            gpus=-1,
            cpus=None,
            cwd=None,
            live_progress_override=None,
            inherit_env="auto",
            idempotency_key=None,
            placement_workers=None,
            dry_run=False,
            no_activate=True,
            name=None,
            depends_on=None,
        )
        with pytest.raises(UsageError) as exc_info:
            handlers_everyday._porcelain_run(args, ctx)
    else:
        monkeypatch.setattr(handlers_everyday, "_resolve_write_target", lambda *a, **kw: "0123456789ab")
        args = SimpleNamespace(
            task_id="0123456789ab",
            target="0123456789ab",
            argv=[],
            group=None,
            no_group=False,
            workers=None,
            env_assignments=[],
            unset_env=[],
            front=False,
            cpu=True,
            gpus=-1,
            cpus=None,
            cwd=None,
            live_progress_override=None,
            inherit_env=None,
            idempotency_key=None,
            placement_workers=None,
            dry_run=False,
            no_activate=True,
            name=None,
            depends_on=None,
        )
        with pytest.raises(UsageError) as exc_info:
            handlers_everyday._porcelain_clone(args, ctx)
    assert exc_info.value.code == "invalid_lane"


# ---------------------------------------------------------------------------
# T3-P1-2: admin qualify-mount --mode two_endpoint --probe-run-id exit 2
# ---------------------------------------------------------------------------


def test_qualify_mount_invalid_probe_run_id_raises_usage_error(tmp_path: Path) -> None:
    shared_root = tmp_path / "proj" / ".qexp"
    setup_lifecycle.init_project(shared_root, machine_name="m1")
    with pytest.raises(UsageError) as exc_info:
        admin_ops.qualify_mount(
            shared_root,
            runtime_root=tmp_path / "rt",
            machine_name="m1",
            actor=VerifiedActor.for_principal(PrincipalKind.CLI, machine_name=MachineName("m1")),
            mode="two_endpoint",
            role="alpha",
            probe_run_id="../bad",
        )
    assert exc_info.value.code == "invalid_probe_run_id"


def test_cli_admin_qualify_mount_invalid_probe_run_id_exits_2(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    proj_dir = tmp_path / "proj"
    rc, out, err = _run_cli(
        [
            "--runtime-root",
            str(rt),
            "-p",
            str(proj_dir),
            "admin",
            "qualify-mount",
            "--mode",
            "two_endpoint",
            "--role",
            "alpha",
            "--probe-run-id",
            "../bad",
            "--json",
        ],
        tmp_path=tmp_path,
    )
    assert rc == 2, f"expected exit 2, got {rc} stderr={err!r}"
    payload = json.loads(out or err)
    assert payload.get("code") == "invalid_probe_run_id" or payload.get("error", {}).get("code") == (
        "invalid_probe_run_id"
    )


# ---------------------------------------------------------------------------
# T3-P1-3: admin rebind --authorize-rebind --expected <malformed> exit 2
# ---------------------------------------------------------------------------


def test_cli_admin_rebind_malformed_expected_digest_exits_2(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    proj_dir = tmp_path / "proj"
    rc, _, err = _run_cli(
        [
            "--runtime-root",
            str(rt),
            "admin",
            "rebind",
            str(proj_dir),
            "--authorize-rebind",
            "--expected",
            "not-a-digest",
        ],
        tmp_path=tmp_path,
    )
    assert rc == 2, f"expected exit 2, got {rc} stderr={err!r}"


# ---------------------------------------------------------------------------
# T3-P1-4: _normalize_shared_root must not double .qexp on "." inside .qexp
# ---------------------------------------------------------------------------


def test_normalize_shared_root_dot_inside_dot_qexp(tmp_path: Path) -> None:
    dot_qexp = tmp_path / "proj" / ".qexp"
    dot_qexp.mkdir(parents=True)
    assert context._normalize_shared_root(".", invocation_cwd=dot_qexp) == dot_qexp
    assert context._normalize_shared_root(f"{dot_qexp}/.", invocation_cwd=tmp_path) == dot_qexp

    # Rejects '..' traversal and symlink + '..' BEFORE lexical normpath collapses them.
    real_dir = tmp_path / "real_target"
    real_dir.mkdir()
    link_dir = tmp_path / "symlink_dir"
    link_dir.symlink_to(real_dir)
    with pytest.raises(OperationalError) as trav_exc:
        context._normalize_shared_root(f"{link_dir}/../proj", invocation_cwd=tmp_path)
    assert trav_exc.value.code == "invalid_project_path"
    with pytest.raises(OperationalError) as rel_exc:
        context._normalize_shared_root("../proj", invocation_cwd=dot_qexp)
    assert rel_exc.value.code == "invalid_project_path"


def test_normalize_shared_root_root_dot_qexp() -> None:
    res = context._normalize_shared_root("/.qexp", invocation_cwd=Path("/"))
    assert res == Path("/.qexp")


def test_cli_use_dot_inside_dot_qexp_does_not_double(tmp_path: Path) -> None:
    dot_qexp = tmp_path / "proj" / ".qexp"
    dot_qexp.mkdir(parents=True)
    rt = tmp_path / "rt"
    rc, out, err = _run_cli(
        ["--runtime-root", str(rt), "use", "-p", ".", "--json"],
        tmp_path=tmp_path,
        cwd=dot_qexp,
    )
    assert rc == 0, f"expected exit 0, got {rc} stderr={err!r}"
    payload = json.loads(out)
    assert payload.get("shared_root", payload.get("data", {}).get("shared_root")) == str(dot_qexp)


# ---------------------------------------------------------------------------
# T3-P1-5: Honor env["HOME"] for ~ expansion across context, _use, manifest
# ---------------------------------------------------------------------------


def test_expand_home_uses_env_home(tmp_path: Path) -> None:
    fake_home = str(tmp_path / "fakehome")
    assert context._expand_home("~", {"HOME": fake_home}) == fake_home
    assert context._expand_home("~/proj", {"HOME": fake_home}) == f"{fake_home}/proj"
    assert context._expand_home("~/proj", {"HOME": "/"}) == "/proj"


def test_context_and_use_honor_env_home(tmp_path: Path) -> None:
    fake_home = tmp_path / "fakehome"
    proj_dir = fake_home / "myproj"
    (proj_dir / ".qexp").mkdir(parents=True)
    rt = fake_home / "rt"
    env = {"HOME": str(fake_home)}

    ctx_path = context.save_context(rt, "~/myproj", invocation_cwd=tmp_path, env=env)
    assert ctx_path == rt / "cli" / "saved-context.json"
    saved = context.load_saved_context(rt, env=env)
    assert saved is not None
    assert saved.shared_root == str(proj_dir / ".qexp")

    # Full CLI _use handler with custom HOME env
    rt2 = fake_home / "rt2"
    ctx = _make_ctx(tmp_path, cwd=tmp_path, env=env, runtime_root=rt2)
    args = SimpleNamespace(show=False, clear=False, use_path="~/myproj", project=None)
    res = handlers_everyday._use(args, ctx)
    assert res.payload["shared_root"] == str(proj_dir / ".qexp")
    assert res.payload["path"] == str(rt2 / "cli" / "saved-context.json")

    doctor_root = context.resolve_doctor_project_root(
        explicit_path="~/myproj",
        cwd=tmp_path,
        env=env,
    )
    assert doctor_root == (proj_dir / ".qexp", "cli")


def test_manifest_honors_env_home(tmp_path: Path) -> None:
    fake_home = tmp_path / "fakehome"
    manifest_dir = fake_home / "manifests"
    manifest_dir.mkdir(parents=True)
    manifest_file = manifest_dir / "job.json"
    manifest_file.write_text(
        json.dumps(
            {
                "defaults": {"working_directory": "~/work"},
                "tasks": [{"command": ["echo", "hi"]}],
            }
        ),
        encoding="utf-8",
    )
    env = {"HOME": str(fake_home)}
    loaded = manifest.read_submission_manifest("~/manifests/job.json", env=env)
    assert loaded["defaults"]["working_directory"] == "~/work"

    parsed = manifest.parse_manifest_file(
        "~/manifests/job.json",
        submission_env=env,
        submitting_machine="m1",
        invocation_cwd=tmp_path,
    )
    assert parsed.request.items[0].working_directory == str(fake_home / "work")


# ---------------------------------------------------------------------------
# Track-3 P2 hygiene fixes
# ---------------------------------------------------------------------------


def test_load_saved_context_rejects_whitespace_only_shared_root(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    ctx_file = rt / "cli" / "saved-context.json"
    ctx_file.parent.mkdir(parents=True)
    ctx_file.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "shared_root": "   ",
                "project_id": None,
                "updated_at": "2026-01-01T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(OperationalError) as exc_info:
        context.load_saved_context(rt)
    assert exc_info.value.code == "corrupt_saved_context"


def test_porcelain_gpus_show_mode_rejects_negative_expected_revision(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path)
    args = SimpleNamespace(spec=None, expected_revision=-1)
    with pytest.raises(UsageError) as exc_info:
        handlers_everyday._porcelain_gpus(args, ctx)
    assert exc_info.value.code == "invalid_expected_revision"


def test_eager_flag_validation_before_resolve_project(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path, runtime_root=tmp_path / "empty_rt")

    # _config_set: empty --clock-provider-priority
    with pytest.raises(UsageError) as exc_info:
        handlers_mgmt_admin._config_set(
            SimpleNamespace(
                section="lease",
                interval_seconds=None,
                timeout_seconds=None,
                lease_duration_seconds=None,
                renew_interval_seconds=None,
                clock_provider_priority=" , , ",
                max_skew_seconds=None,
            ),
            ctx,
        )
    assert exc_info.value.code == "invalid_clock_provider_priority"

    # _admin_ready_inspect: invalid --limit
    with pytest.raises(UsageError) as exc_info:
        handlers_mgmt_admin._admin_ready_inspect(SimpleNamespace(limit=0), ctx)
    assert exc_info.value.code == "invalid_argument"

    # _task_attempts: invalid --limit
    with pytest.raises(UsageError) as exc_info:
        handlers_mgmt_admin._task_attempts(
            SimpleNamespace(task_id="0123456789ab", attempt_number=None, limit=999, cursor=None),
            ctx,
        )
    assert exc_info.value.code == "invalid_argument"

    # _porcelain_cancel: empty targets
    with pytest.raises(UsageError) as exc_info:
        handlers_everyday._porcelain_cancel(
            SimpleNamespace(targets=[], all=False, group=None, supersede_attempt=None),
            ctx,
        )
    assert exc_info.value.code == "empty_targets"

    # _porcelain_retry: empty targets
    with pytest.raises(UsageError) as exc_info:
        handlers_everyday._porcelain_retry(
            SimpleNamespace(targets=[], group=None, supersede_attempt=None),
            ctx,
        )
    assert exc_info.value.code == "empty_targets"


def test_use_selector_normalization_matches_relative_and_tilde(tmp_path: Path) -> None:
    fake_home = tmp_path / "fakehome"
    env = {"HOME": str(fake_home)}
    assert dispatch.select_project_or_path("proj", "./proj", cwd=tmp_path, env=env, paths_only=True) == "proj"
    assert dispatch.select_project_or_path(
        str(fake_home / "proj"), "~/proj", cwd=tmp_path, env=env, paths_only=True
    ) == str(fake_home / "proj")
