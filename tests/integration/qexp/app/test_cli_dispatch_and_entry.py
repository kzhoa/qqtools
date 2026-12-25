"""Integration tests for ``app/cli/{dispatch,handlers_*}.py``, ``entry/cli.py``, and lazy ``qexp_v2.__init__``."""

from __future__ import annotations

import io
import os
import stat
import subprocess
import sys
import time
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import _pkg
from qqtools.plugins.qexp.app.cli import dispatch, handlers_everyday, watch
from qqtools.plugins.qexp.app.cli.output import OutputKind, register_renderer
from qqtools.plugins.qexp.app.cli.output import registry as output_registry
from qqtools.plugins.qexp.app.cli.parser import build_parser
from qqtools.plugins.qexp.app.cli.spec import get_command_spec, iter_leaf_parsers
from qqtools.plugins.qexp.app.commands import init_agent_runtime, init_project, register_project
from qqtools.plugins.qexp.app.commands.models import MultiWaitResult, WaitResult
from qqtools.plugins.qexp.app.commands.wait_logs import wait_for_tasks
from qqtools.plugins.qexp.entry import cli as entry_cli
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AttemptId,
    AuthorityMode,
    BootId,
    ClockObservation,
    ClockProviderKind,
    Digest,
    Epoch,
    LaunchId,
    MachineName,
    PrincipalKind,
    ProofVerdict,
    TaskId,
    TxId,
    VerifiedActor,
    format_utc_seconds,
)
from qqtools.plugins.qexp.machine import MachinePaths
from qqtools.plugins.qexp.project import (
    AuthorizeLaunchRequest,
    CommitClaimRequest,
    MountQualificationRecord,
    ProjectLayout,
    ProjectStore,
)
from qqtools.plugins.qexp.project.config import REQUIRED_CLASS_A_CHECKS
from qqtools.plugins.qexp.projections.coverage import CoverageEnvelope, CoverageState
from qqtools.plugins.qexp.storage import DurableStore
from qqtools.plugins.qexp.storage.codec import StrictJsonCodec

REPO_ROOT = Path(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..")))
SRC_ROOT = REPO_ROOT / "src"
PKG_NAME = _pkg.PACKAGE_ROOT
_JSON_CODEC = StrictJsonCodec(max_depth=64)
_HEAVY_PREFIXES: tuple[str, ...] = (
    f"{PKG_NAME}.app.cli.dispatch",
    f"{PKG_NAME}.app.queries",
    f"{PKG_NAME}.app.commands",
    f"{PKG_NAME}.project",
    f"{PKG_NAME}.machine",
    f"{PKG_NAME}.agent",
    f"{PKG_NAME}.execution",
    f"{PKG_NAME}.projections",
    "rich",
    "torch",
    "numpy",
)


def _loads_json(text: str) -> Any:
    return _JSON_CODEC.decode_object(text.encode("utf-8"), max_bytes=1_048_576, record_type="cli_test_output")


def _run_isolated_python(code: str, *, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    merged_env = dict(os.environ)
    if env:
        merged_env.update(env)
    return subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        env=merged_env,
        timeout=30,
        check=False,
    )


def _chmod_tree_readonly(root: Path) -> list[tuple[Path, int]]:
    saved: list[tuple[Path, int]] = []
    for dirpath, _dirnames, filenames in os.walk(root, topdown=False):
        cur_dir = Path(dirpath)
        for name in filenames:
            fp = cur_dir / name
            st = os.lstat(fp)
            if stat.S_ISLNK(st.st_mode):
                continue
            saved.append((fp, stat.S_IMODE(st.st_mode)))
            os.chmod(fp, stat.S_IMODE(st.st_mode) & ~0o222)
        st = os.lstat(cur_dir)
        saved.append((cur_dir, stat.S_IMODE(st.st_mode)))
        os.chmod(cur_dir, stat.S_IMODE(st.st_mode) & ~0o222)
    return saved


def _restore_modes(saved: list[tuple[Path, int]]) -> None:
    for path, mode in reversed(saved):
        try:
            os.chmod(path, mode | 0o700 if path.is_dir() else mode | 0o600)
        except OSError:
            pass


def _invoke_cli(
    argv: list[str],
    *,
    runtime_root: Path,
    cwd: Path,
    env: dict[str, str] | None = None,
    stdin_text: str = "",
    agent_run_handler: Any = None,
) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    stdin = io.StringIO(stdin_text)
    env_map = {"TERM": "dumb", "NO_COLOR": "1", "QEXP_MACHINE_RUNTIME_ROOT": str(runtime_root)}
    if env is not None:
        env_map.update(env)
    if agent_run_handler is None:
        rc = entry_cli.main(
            argv,
            runtime_root=runtime_root,
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
            cwd=cwd,
            env=env_map,
        )
    else:
        rc = dispatch.dispatch_cli(
            argv,
            runtime_root=runtime_root,
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
            cwd=cwd,
            env=env_map,
            agent_run_handler=agent_run_handler,
        )
    return rc, stdout.getvalue(), stderr.getvalue()


@pytest.fixture()
def volatile_allowed(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Allow ``tmp_path`` overlay/tmpfs runtime roots in integration tests."""
    orig_resolve = MachinePaths.resolve

    def _patched_resolve(
        cls: type[MachinePaths],
        root: Path | str | None = None,
        *,
        env: Any = None,
        allow_volatile_for_test: bool = False,
        mountinfo_text: str | None = None,
    ) -> MachinePaths:
        return orig_resolve(
            root,
            env=env,
            allow_volatile_for_test=True,
            mountinfo_text=mountinfo_text,
        )

    monkeypatch.setattr(MachinePaths, "resolve", classmethod(_patched_resolve))
    yield


@pytest.fixture()
def cli_world(tmp_path: Path, volatile_allowed: None) -> tuple[Path, Path, Path]:
    rt_root = tmp_path / "runtime"
    proj_dir = tmp_path / "project"
    proj_dir.mkdir()
    init_agent_runtime(rt_root, machine_name="host-a", agent_mode="on_demand", allow_volatile_for_test=True)
    res = init_project(proj_dir, machine_name="host-a")
    register_project(rt_root, res.shared_root, enabled=True, machine_name="host-a", allow_volatile_for_test=True)
    actor = VerifiedActor.for_principal(PrincipalKind.CLI, machine_name=MachineName("host-a"))
    cert = MountQualificationRecord(
        qualified=True,
        qualification_mode="two_endpoint",
        class_a_qualified=True,
        canonical_shared_root=str(res.shared_root),
        qualified_at="2026-12-22T00:00:00Z",
        endpoints=("host-a", "host-b"),
        report_digest=Digest("a" * 64),
        checks={name: True for name in REQUIRED_CLASS_A_CHECKS},
    )
    ProjectStore(res.shared_root, storage=DurableStore()).write_mount_qualification(cert, actor=actor)
    return rt_root, proj_dir, res.shared_root


@pytest.fixture()
def summary_renderer_cleanup() -> Iterator[None]:
    orig = dict(output_registry._CUSTOM_RENDERERS)
    try:
        yield
    finally:
        output_registry._CUSTOM_RENDERERS.clear()
        output_registry._CUSTOM_RENDERERS.update(orig)


def test_handler_registry_covers_all_99_exact_leaves() -> None:
    leaves = iter_leaf_parsers(build_parser())
    assert len(leaves) == 99
    expected = {get_command_spec(leaf).handler for leaf in leaves.values()}  # type: ignore[union-attr]
    actual = set(dispatch.HANDLER_REGISTRY)
    assert len(expected) == 99
    assert sorted(expected - actual) == []
    assert sorted(actual - expected) == []


def test_is_pure_read_only_matrix() -> None:
    parser = build_parser()
    ro_cases = [
        ["ps"],
        ["ps", "--watch"],
        ["queue"],
        ["history"],
        ["show", "t1"],
        ["why", "t1"],
        ["logs", "t1"],
        ["wait", "t1"],
        ["status"],
        ["doctor"],
        ["gpus"],
        ["cpus"],
        ["project", "status"],
        ["project", "list"],
        ["project", "config", "show"],
        ["task", "list"],
        ["task", "dependencies", "show", "t1"],
        ["task", "gather", "t1", "--worker", "host-a", "--dry-run"],
        ["task", "ungather", "t1", "--dry-run"],
        ["group", "list"],
        ["group", "show", "g1"],
        ["group", "worker", "list", "g1"],
        ["machine", "list"],
        ["machine", "show", "host-a"],
        ["notify", "show"],
        ["agent", "status"],
        ["agent", "name"],
        ["agent", "diagnostics", "active"],
        ["agent", "diagnostics", "history"],
        ["agent", "diagnostics", "repair", "--dry-run"],
        ["agent", "reservations"],
        ["agent", "config", "show"],
        ["agent", "config", "idle-job", "show"],
        ["admin", "check", "--identity"],
        ["admin", "binding"],
        ["admin", "ready", "-p", "/x"],
        ["admin", "operation", "op1", "-p", "/x"],
        ["admin", "attempts", "t1"],
        ["admin", "log", "t1"],
        ["admin", "retire", "/x", "--machine", "host-b", "--plan"],
        ["admin", "clean", "-p", "/x", "--dry-run"],
        ["admin", "upgrade", "status"],
    ]
    for argv in ro_cases:
        ns = parser.parse_args(argv)
        spec = get_command_spec(ns)
        assert spec is not None
        assert dispatch.is_pure_read_only(spec, ns) is True, f"expected read-only for {argv}"

    rw_cases = [
        ["doctor", "--fix"],
        ["gpus", "0,1"],
        ["cpus", "2"],
        ["run", "--", "echo", "hi"],
        ["cancel", "t1"],
        ["retry", "t1"],
        ["up", "/x"],
        ["down", "/x"],
        ["agent", "name", "--set-to", "host-b"],
        ["agent", "diagnostics", "repair", "--apply"],
        ["admin", "retire", "/x", "--machine", "host-b", "--apply", "0123456789abcdef"],
        ["admin", "qualify-mount", "-p", "/x"],
        ["admin", "repair", "-p", "/x"],
        ["admin", "clean", "-p", "/x"],
        ["task", "gather", "t1", "--worker", "host-a"],
        ["task", "ungather", "t1"],
    ]
    for argv in rw_cases:
        ns = parser.parse_args(argv)
        spec = get_command_spec(ns)
        assert spec is not None
        assert dispatch.is_pure_read_only(spec, ns) is False, f"expected read-write for {argv}"


def test_entry_cli_fast_path_help_complete_use_and_completion_isolated(tmp_path: Path) -> None:
    rt_root = tmp_path / "fast-rt"
    proj_dir = tmp_path / "fast-proj"
    proj_dir.mkdir()
    src_lit = repr(str(SRC_ROOT))
    heavy_lit = repr(_HEAVY_PREFIXES)

    for label, argv_list in (
        ("bare_help", []),
        ("help", ["--help"]),
        ("help_all", ["help", "options"]),
        ("sub_help", ["run", "--help"]),
        ("complete", ["__complete", "--shell", "bash", "--cword", "1", "--", "qexp", "p"]),
        ("completion", ["completion", "bash"]),
        ("use_set", ["use", "--runtime-root", str(rt_root), str(proj_dir), "--json"]),
        ("use_show", ["use", "--runtime-root", str(rt_root), "--show", "--json"]),
        ("use_clear", ["use", "--runtime-root", str(rt_root), "--clear", "--json"]),
    ):
        probe = "\n".join(
            [
                "import sys",
                f"sys.path.insert(0, {src_lit})",
                f"from {PKG_NAME}.entry import cli",
                f"rc = cli.main({argv_list!r})",
                "assert rc == 0, f'rc={rc}'",
                f"bad = sorted(m for m in sys.modules if any(m == p or m.startswith(p + '.') for p in {heavy_lit}))",
                f"assert not bad, f'heavy modules loaded for {label}: {{bad}}'",
            ]
        )
        proc = _run_isolated_python(probe)
        assert proc.returncode == 0, f"{label} failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
        if label == "bare_help":
            assert "usage:" in proc.stdout
        elif label == "use_set":
            data = _loads_json(proc.stdout)
            assert data["action"] == "set" and data["shared_root"] == str(proj_dir / ".qexp")
        elif label == "use_show":
            assert _loads_json(proc.stdout)["shared_root"] == str(proj_dir / ".qexp")
        elif label == "use_clear":
            assert _loads_json(proc.stdout)["cleared"] is True

    # Fast-path JSON errors stay structured on stdout.
    rc_err, out_err, err_err = _invoke_cli(["use", "--show", "--clear", "--json"], runtime_root=rt_root, cwd=proj_dir)
    assert rc_err == 2 and err_err == ""
    assert _loads_json(out_err)["ok"] is False

    rc_conf, out_conf, err_conf = _invoke_cli(["ps", "--format", "human", "--json"], runtime_root=rt_root, cwd=proj_dir)
    assert rc_conf == 2 and err_conf == ""
    assert _loads_json(out_conf)["ok"] is False


def test_run_dashdash_minus_h_does_not_trigger_fast_help(cli_world: tuple[Path, Path, Path]) -> None:
    rt_root, proj_dir, _ = cli_world
    rc, out, err = _invoke_cli(
        ["run", "-p", str(proj_dir), "--dry-run", "--json", "--", "python", "-h"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc == 0, f"err={err} out={out}"
    assert _loads_json(out)["outcome"] == "preview"


def test_qexp_v2_init_lazy_public_api_pep562() -> None:
    src_lit = repr(str(SRC_ROOT))
    probe = "\n".join(
        [
            "import sys",
            f"sys.path.insert(0, {src_lit})",
            f"import {PKG_NAME} as pkg",
            f"assert not any(m.startswith('{PKG_NAME}.app') or m.startswith('{PKG_NAME}.project') or m.startswith('{PKG_NAME}.machine') for m in sys.modules)",
            "assert pkg.__all__ == ('PACKAGE_ROOT',)",
            "for name in ('submit','batch_submit','cancel','retry','clean','inspect_task','list_tasks','list_groups','list_machines','read_logs','QueryFacade','ProjectStore','SubmissionRequest','SubmissionResult','MachinePaths','ProjectLayout','AgentConfig','RootConfig'):",
            "    assert callable(getattr(pkg, name)) or isinstance(getattr(pkg, name), type), name",
            "assert pkg.submit is pkg.batch_submit",
        ]
    )
    proc = _run_isolated_python(probe)
    assert proc.returncode == 0, f"lazy init failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"


def test_readonly_cli_under_chmod_a_w(cli_world: tuple[Path, Path, Path]) -> None:
    rt_root, proj_dir, shared_root = cli_world
    saved_modes = _chmod_tree_readonly(shared_root) + _chmod_tree_readonly(rt_root)
    try:
        for argv in (
            ["ps", "-p", str(proj_dir), "--json"],
            ["status", "--json"],
            ["doctor", "--json"],
            ["queue", "-p", str(proj_dir), "--json"],
            ["history", "-p", str(proj_dir), "--json"],
            ["project", "status", "-p", str(proj_dir), "--json"],
            ["agent", "status", "--json"],
            ["agent", "name", "--json"],
            ["admin", "check", "--identity", "--json"],
            ["admin", "clean", "-p", str(proj_dir), "--dry-run", "--json"],
        ):
            rc, out, err = _invoke_cli(argv, runtime_root=rt_root, cwd=proj_dir)
            parsed = _loads_json(out)
            assert isinstance(parsed, dict), f"{argv} returned non-dict:\nstdout={out}\nstderr={err}"
            assert "read_only_violation" not in out and "PermissionError" not in out
            assert "read_only_violation" not in err and "PermissionError" not in err
            if argv[0] == "doctor":
                assert rc in (0, 1) and "checks" in parsed
                assert parsed["healthy"] is False and parsed["coverage"]["state"] == "unverified"
            elif argv[:3] == ["admin", "clean", "-p"]:
                assert rc in (0, 6) and parsed["dry_run"] is True and parsed["prepared_obligations"] == []
            else:
                assert rc == 0, f"{argv} failed (rc={rc}):\nstdout={out}\nstderr={err}"
    finally:
        _restore_modes(saved_modes)


def test_expect_machine_mismatch_and_match(cli_world: tuple[Path, Path, Path]) -> None:
    rt_root, proj_dir, _ = cli_world
    rc_ok, out_ok, err_ok = _invoke_cli(
        ["status", "--expect-machine", "host-a", "--json"], runtime_root=rt_root, cwd=proj_dir
    )
    assert rc_ok == 0, f"err={err_ok}"
    assert _loads_json(out_ok)["machine_name"] == "host-a"

    rc_bad, out_bad, err_bad = _invoke_cli(
        ["status", "--expect-machine", "wrong-host", "--json"], runtime_root=rt_root, cwd=proj_dir
    )
    assert rc_bad == 1 and err_bad == ""
    err_json = _loads_json(out_bad)
    assert err_json["ok"] is False and err_json["error"]["code"] == "machine_mismatch"

    rc_human, out_human, err_human = _invoke_cli(
        ["status", "--expect-machine", "wrong-host"], runtime_root=rt_root, cwd=proj_dir
    )
    assert rc_human == 1 and out_human == ""
    assert "Error:" in err_human and "Next:" in err_human and "wrong-host" in err_human


def test_qexp_machine_env_assertion_and_conflict_fail_before_mutation(
    cli_world: tuple[Path, Path, Path],
) -> None:
    rt_root, proj_dir, shared_root = cli_world
    layout = ProjectLayout(shared_root)

    def _assert_no_submissions() -> None:
        assert list(layout.tasks_dir.iterdir()) == []
        assert list(layout.submissions_dir.iterdir()) == []

    # 1. Matching QEXP_MACHINE succeeds on read.
    rc_ok, out_ok, err_ok = _invoke_cli(
        ["status", "--json"], runtime_root=rt_root, cwd=proj_dir, env={"QEXP_MACHINE": "host-a"}
    )
    assert rc_ok == 0, f"err={err_ok}"
    assert _loads_json(out_ok)["machine_name"] == "host-a"

    # 2. Equal --expect-machine and QEXP_MACHINE succeeds.
    rc_eq, out_eq, err_eq = _invoke_cli(
        ["status", "--expect-machine", "host-a", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
        env={"QEXP_MACHINE": "host-a"},
    )
    assert rc_eq == 0, f"err={err_eq}"
    assert _loads_json(out_eq)["machine_name"] == "host-a"

    # 3. Mismatched QEXP_MACHINE fails closed BEFORE mutation on mutating command.
    rc_mis, out_mis, err_mis = _invoke_cli(
        ["run", "-p", str(proj_dir), "--no-activate", "--json", "--", "echo", "should-not-submit"],
        runtime_root=rt_root,
        cwd=proj_dir,
        env={"QEXP_MACHINE": "wrong-host"},
    )
    assert rc_mis == 1 and err_mis == ""
    assert _loads_json(out_mis)["error"]["code"] == "machine_mismatch"
    _assert_no_submissions()

    # 4. Conflicting --expect-machine and QEXP_MACHINE fails closed BEFORE mutation.
    rc_conf, out_conf, err_conf = _invoke_cli(
        [
            "run",
            "-p",
            str(proj_dir),
            "--expect-machine",
            "host-a",
            "--no-activate",
            "--json",
            "--",
            "echo",
            "should-not-submit",
        ],
        runtime_root=rt_root,
        cwd=proj_dir,
        env={"QEXP_MACHINE": "other-host"},
    )
    assert rc_conf == 2 and err_conf == ""
    assert _loads_json(out_conf)["error"]["code"] == "conflicting_machine_assertion"
    _assert_no_submissions()

    # 5. Empty or whitespace QEXP_MACHINE fails closed BEFORE mutation.
    for blank in ("", "   "):
        rc_blank, out_blank, err_blank = _invoke_cli(
            ["run", "-p", str(proj_dir), "--no-activate", "--json", "--", "echo", "should-not-submit"],
            runtime_root=rt_root,
            cwd=proj_dir,
            env={"QEXP_MACHINE": blank},
        )
        assert rc_blank == 2 and err_blank == ""
        assert _loads_json(out_blank)["error"]["code"] == "invalid_machine_assertion"
        _assert_no_submissions()

    # 6. Matching QEXP_MACHINE allows mutating submission to succeed.
    rc_run, out_run, err_run = _invoke_cli(
        ["run", "-p", str(proj_dir), "--no-activate", "--json", "--", "echo", "submitted-ok"],
        runtime_root=rt_root,
        cwd=proj_dir,
        env={"QEXP_MACHINE": "host-a"},
    )
    assert rc_run == 0, f"err={err_run}"
    assert len(_loads_json(out_run)["task_ids"]) == 1


def test_details_produces_byte_identical_json(cli_world: tuple[Path, Path, Path]) -> None:
    rt_root, proj_dir, _ = cli_world
    rc_run, out_run, err_run = _invoke_cli(
        ["run", "-p", str(proj_dir), "--no-activate", "--json", "--", "echo", "hello"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc_run == 0, f"err={err_run}"
    task_id = _loads_json(out_run)["task_ids"][0]

    for base_argv in (
        ["ps", "-p", str(proj_dir)],
        ["status"],
        ["doctor"],
        ["show", "-p", str(proj_dir), task_id],
        ["queue", "-p", str(proj_dir)],
    ):
        rc1, out1, err1 = _invoke_cli([*base_argv, "--json"], runtime_root=rt_root, cwd=proj_dir)
        rc2, out2, err2 = _invoke_cli([*base_argv, "--details", "--json"], runtime_root=rt_root, cwd=proj_dir)
        assert rc1 == rc2, f"{base_argv}: rc1={rc1} rc2={rc2} err1={err1} err2={err2}"
        assert rc1 == (1 if base_argv[0] == "doctor" else 0), f"{base_argv}: rc1={rc1}"
        assert out1 == out2, f"--details changed JSON output for {base_argv}"


def test_admin_qualify_mount_json(cli_world: tuple[Path, Path, Path]) -> None:
    rt_root, proj_dir, shared_root = cli_world
    # Existing valid Class A certificate must not be overwritten by single-host simulation.
    rc_prot, out_prot, err_prot = _invoke_cli(
        ["admin", "qualify-mount", "--project", str(proj_dir), "--rounds", "2", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc_prot == 1, f"err={err_prot}\nout={out_prot}"
    assert _loads_json(out_prot)["error"]["code"] == "mount_qualification_protected"

    # Without a Class A certificate, single-host simulation runs and emits the full JSON report.
    ProjectLayout(shared_root).mount_qualification_file.unlink()
    rc, out, err = _invoke_cli(
        ["admin", "qualify-mount", "--project", str(proj_dir), "--rounds", "2", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc == 1, f"err={err}\nout={out}"
    payload = _loads_json(out)
    assert payload["shared_root"] == str(shared_root)
    assert payload["qualified"] is False
    assert payload["qualification_class"] == "single_host_simulation"
    assert len(payload["checks"]) == 5 and all(chk["passed"] is True for chk in payload["checks"])
    assert ProjectLayout(shared_root).mount_qualification_file.is_file()


def test_supersede_attempt_scope_and_exact_attempt_match(cli_world: tuple[Path, Path, Path]) -> None:
    rt_root, proj_dir, shared_root = cli_world
    rc_run, out_run, err_run = _invoke_cli(
        ["run", "-p", str(proj_dir), "--no-activate", "--json", "--", "echo", "sup"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc_run == 0, err_run
    tid_str = _loads_json(out_run)["task_ids"][0]
    tid = TaskId(tid_str)

    # Bulk handle rejected with --supersede-attempt.
    rc_bulk, out_bulk, _ = _invoke_cli(
        ["cancel", "@queued", "--supersede-attempt", f"{tid_str}:att-1", "--yes", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc_bulk == 2 and _loads_json(out_bulk)["error"]["code"] == "invalid_supersede_scope"

    # Claim the task so it has an active attempt.
    pstore = ProjectStore(shared_root, storage=DurableStore())
    reg = pstore.reader.read_machine_registration(MachineName("host-a"))
    assert reg is not None
    actor = VerifiedActor.for_principal(
        PrincipalKind.LIVE_AGENT,
        machine_name=MachineName("host-a"),
        runtime_id=reg.runtime_id,
        executor_epoch=Epoch(1),
        registration_generation=reg.registration_generation,
    )
    now_dt = datetime.now(timezone.utc)
    now_str = format_utc_seconds(now_dt)
    obs_clk = ClockObservation(
        observation_id="clk-sup-1",
        provider=ClockProviderKind.CHRONY,
        observed_at=now_dt,
        monotonic_observed_at=time.monotonic(),
        boot_id=BootId("00000000-0000-4000-8000-000000000001"),
        lower_error_seconds=0.01,
        upper_error_seconds=0.01,
        max_drift_rate=1e-4,
        provider_margin_seconds=0.05,
    )
    claim_res = pstore.commit_claim(
        CommitClaimRequest(
            task_id=tid,
            tx_id=TxId("tx-sup-claim-1"),
            machine_name=MachineName("host-a"),
            acquisition_id=AcquisitionId("acq-sup-1"),
            assigned_gpus=(0,),
            authority_mode=AuthorityMode.BOUNDED_LEASE,
            clock_observation=obs_clk,
            lease_ttl_seconds=600.0,
            updated_at=now_str,
        ),
        actor=actor,
    )
    assert claim_res.status == "committed" and claim_res.active_claim is not None, claim_res
    aid = claim_res.active_claim.attempt_id
    auth_res = pstore.authorize_launch(
        AuthorizeLaunchRequest(
            task_id=tid,
            tx_id=TxId("tx-sup-auth-1"),
            attempt_id=aid,
            fencing_token=claim_res.active_claim.fencing_token,
            machine_name=MachineName("host-a"),
            acquisition_id=AcquisitionId("acq-sup-1"),
            launch_id=LaunchId("lch-sup-1"),
            caller_clock=obs_clk,
            updated_at=now_str,
        ),
        actor=actor,
    )
    assert auth_res.status == "authorized", auth_res
    # Non-empty logs stdout exits 0 (never returns byte count) and never injects Project: header.
    log_file = ProjectLayout(shared_root).logs_dir / tid_str / f"{aid.value}.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    log_file.write_bytes(b"line-1\nline-2\nline-3\n")
    rc_logs, out_logs, err_logs = _invoke_cli(["logs", tid_str], runtime_root=rt_root, cwd=proj_dir)
    assert rc_logs == 0, f"err={err_logs} out={out_logs!r}"
    assert out_logs == "line-1\nline-2\nline-3\n" and "Project:" in err_logs
    # Wrong attempt ID MUST conflict (never coerce to bool!).
    wrong_aid = AttemptId(tid, 2).value
    rc_wrong, out_wrong, err_wrong = _invoke_cli(
        ["cancel", tid_str, "--supersede-attempt", wrong_aid, "--yes", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc_wrong == 1, f"err={err_wrong} out={out_wrong}"
    assert _loads_json(out_wrong)["conflict_count"] == 1

    # Exact attempt ID succeeds.
    rc_ok, out_ok, err_ok = _invoke_cli(
        ["cancel", tid_str, "--supersede-attempt", aid.value, "--yes", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc_ok == 0, f"err={err_ok} out={out_ok}"
    assert _loads_json(out_ok)["applied_count"] == 1


def test_admin_retire_plan_and_apply_verification(cli_world: tuple[Path, Path, Path]) -> None:
    rt_root, proj_dir, _ = cli_world
    rc_plan, out_plan, err_plan = _invoke_cli(
        ["admin", "retire", str(proj_dir), "--machine", "host-a", "--plan", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc_plan == 0, f"err={err_plan} out={out_plan}"
    plan_data = _loads_json(out_plan)
    assert len(plan_data["plan_id"]) == 16

    rc_bad, out_bad, _ = _invoke_cli(
        ["admin", "retire", str(proj_dir), "--machine", "host-a", "--apply", "0000000000000000", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc_bad == 1 and _loads_json(out_bad)["error"]["code"] == "plan_id_mismatch"


def test_admin_clean_dry_run_is_zero_write(cli_world: tuple[Path, Path, Path]) -> None:
    rt_root, proj_dir, shared_root = cli_world
    rc_run, out_run, err_run = _invoke_cli(
        ["run", "-p", str(proj_dir), "--no-activate", "--json", "--", "echo", "clean-dry"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc_run == 0, err_run
    tid = _loads_json(out_run)["task_ids"][0]
    obligations_dir = ProjectLayout(shared_root).obligations_dir
    before = sorted(p.name for p in obligations_dir.iterdir()) if obligations_dir.exists() else []
    for argv in (
        ["admin", "clean", "--project", str(proj_dir), "--dry-run", "--json"],
        ["admin", "clean", "--project", str(proj_dir), "--dry-run", "--task-id", tid, "--json"],
    ):
        rc, out, err = _invoke_cli(argv, runtime_root=rt_root, cwd=proj_dir)
        assert rc in (0, 6), f"{argv} err={err} out={out}"
        payload = _loads_json(out)
        assert payload["dry_run"] is True and payload["prepared_obligations"] == []
    after = sorted(p.name for p in obligations_dir.iterdir()) if obligations_dir.exists() else []
    assert after == before


def test_group_worker_set_preserves_existing_gpu_limit(cli_world: tuple[Path, Path, Path]) -> None:
    rt_root, proj_dir, _ = cli_world
    rc_create, _, err_c = _invoke_cli(
        ["group", "create", "-p", str(proj_dir), "grp1", "--workers", "host-a", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc_create == 0, err_c
    rc_cap, _, err_cap = _invoke_cli(
        ["group", "worker", "set", "-p", str(proj_dir), "grp1", "host-a", "--gpu-limit-gpus", "2", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc_cap == 0, err_cap
    rc_role, out_role, err_role = _invoke_cli(
        ["group", "worker", "set", "-p", str(proj_dir), "grp1", "host-a", "--role", "borrow", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc_role == 0, err_role
    data = _loads_json(out_role)
    assert data["worker_set"]["host-a"]["gpu_limit_gpus"] == 2
    assert data["worker_set"]["host-a"]["scheduling_role"] == "borrow"


def test_run_cancel_retry_logs_use_and_project_header_rules(
    cli_world: tuple[Path, Path, Path],
    summary_renderer_cleanup: None,
) -> None:
    rt_root, proj_dir, _ = cli_world
    outside_cwd = proj_dir.parent
    rc_use, _, err_use = _invoke_cli(["use", str(proj_dir), "--json"], runtime_root=rt_root, cwd=outside_cwd)
    assert rc_use == 0, err_use

    rc_dry, out_dry, err_dry = _invoke_cli(
        ["run", "--dry-run", "--json", "--", "echo", "dry"], runtime_root=rt_root, cwd=outside_cwd
    )
    assert rc_dry == 0, err_dry
    assert _loads_json(out_dry)["outcome"] == "preview" and "Project:" in err_dry

    rc_run, out_run, err_run = _invoke_cli(
        ["run", "--no-activate", "--quiet", "--", "echo", "real"], runtime_root=rt_root, cwd=outside_cwd
    )
    assert rc_run == 0, err_run
    assert "Project:" not in out_run and "Project:" in err_run
    task_id = out_run.strip()
    assert task_id

    register_renderer(OutputKind.SUMMARY, lambda _payload, _ctx: "summary-body")
    rc_ps, out_ps, err_ps = _invoke_cli(["ps"], runtime_root=rt_root, cwd=outside_cwd)
    assert rc_ps == 0, err_ps
    assert out_ps.count("Project:") == 1 and "saved" in out_ps and "Project:" not in err_ps
    assert "summary-body" in out_ps

    # Raw logs stdout never injects Project: header (implicit notice goes to stderr).
    rc_logs, out_logs, err_logs = _invoke_cli(["logs", task_id], runtime_root=rt_root, cwd=outside_cwd)
    assert rc_logs == 0, err_logs
    assert "Project:" not in out_logs and "Project:" in err_logs

    rc_cancel, out_cancel, err_cancel = _invoke_cli(
        ["cancel", task_id, "--yes", "--json"], runtime_root=rt_root, cwd=outside_cwd
    )
    assert rc_cancel == 0, f"err={err_cancel} out={out_cancel}"
    assert _loads_json(out_cancel)["applied_count"] == 1

    rc_retry, out_retry, err_retry = _invoke_cli(
        ["retry", task_id, "--yes", "--json"], runtime_root=rt_root, cwd=outside_cwd
    )
    assert rc_retry != 0, f"expected failure for cancelled task retry: err={err_retry} out={out_retry}"
    assert "task_not_retryable" in (out_retry + err_retry)


def test_ps_watch_append_mode_no_rich(
    cli_world: tuple[Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    summary_renderer_cleanup: None,
) -> None:
    rt_root, proj_dir, _ = cli_world
    register_renderer(OutputKind.SUMMARY, lambda _payload, _ctx: "watch-frame-ok")
    orig_watch = watch.WatchLoop

    class _OneShotWatch(orig_watch):  # type: ignore[misc,valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs["max_iterations"] = 1
            kwargs["use_ansi"] = False
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(handlers_everyday, "WatchLoop", _OneShotWatch)
    rc, out, err = _invoke_cli(
        ["ps", "-p", str(proj_dir), "--watch", "--interval", "1"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc == 0, f"err={err}"
    assert "Project:" in out and "cli" in out and "watch-frame-ok" in out
    assert "rich" not in sys.modules


def test_admin_upgrade_all_7_static_format7_leaves(cli_world: tuple[Path, Path, Path]) -> None:
    rt_root, proj_dir, _ = cli_world
    cases = [
        ["admin", "upgrade", "status", "--json"],
        ["admin", "upgrade", "advance", "--json"],
        ["admin", "upgrade", "pause", "--project", str(proj_dir), "--reason", "maint", "--json"],
        ["admin", "upgrade", "plan", "--project", str(proj_dir), "--target", "all", "--json"],
        ["admin", "upgrade", "apply", "--project", str(proj_dir), "--repair-id", "r1", "--json"],
        ["admin", "upgrade", "validate", "--project", str(proj_dir), "--repair-id", "r1", "--json"],
        ["admin", "upgrade", "resume", "--project", str(proj_dir), "--json"],
    ]
    for argv in cases:
        rc, out, err = _invoke_cli(argv, runtime_root=rt_root, cwd=proj_dir)
        assert rc == 0, f"{argv} failed (rc={rc}): err={err} out={out}"
        payload = _loads_json(out)
        assert payload["active_upgrade"] is False and payload["schema_format"] == 7


def test_agent_run_forwards_available_gpus(cli_world: tuple[Path, Path, Path]) -> None:
    rt_root, proj_dir, _ = cli_world
    seen: list[list[str]] = []

    def _fake_agent(argv: Any) -> int:
        seen.append(list(argv))
        return 0

    rc, out, err = _invoke_cli(
        ["agent", "run", "--available-gpus", "0,1"],
        runtime_root=rt_root,
        cwd=proj_dir,
        agent_run_handler=_fake_agent,
    )
    assert rc == 0, f"err={err} out={out}"
    assert seen == [["--machine-runtime-root", str(rt_root), "--available-gpus", "0,1"]]


def test_status_relative_dot_project_matches_registered_cwd(cli_world: tuple[Path, Path, Path]) -> None:
    rt_root, proj_dir, _ = cli_world
    rc, out, err = _invoke_cli(["status", "-p", ".", "--json"], runtime_root=rt_root, cwd=proj_dir)
    assert rc == 0, f"err={err} out={out}"
    data = _loads_json(out)
    assert data["project"]["shared_root"] == str(proj_dir / ".qexp")


def test_ps_all_and_ps_all_watch_render_human(
    cli_world: tuple[Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rt_root, proj_dir, _ = cli_world
    rc, out, err = _invoke_cli(["ps", "--all"], runtime_root=rt_root, cwd=proj_dir)
    assert rc == 0, f"err={err} out={out}"
    assert "Project" in out or "project" in out

    orig_watch = watch.WatchLoop

    class _OneShotWatch(orig_watch):  # type: ignore[misc,valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs["max_iterations"] = 1
            kwargs["use_ansi"] = False
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(handlers_everyday, "WatchLoop", _OneShotWatch)
    rc_w, out_w, err_w = _invoke_cli(["ps", "--all", "--watch", "--interval", "1"], runtime_root=rt_root, cwd=proj_dir)
    assert rc_w == 0, f"err={err_w} out={out_w}"
    assert out_w.strip()


def test_wait_multi_exit_precedence_and_timed_group_isolated(
    cli_world: tuple[Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rt_root, proj_dir, shared_root = cli_world
    cov_ok = CoverageEnvelope(state=CoverageState.VERIFIED, verdict=ProofVerdict.VERIFIED)
    cov_bad = CoverageEnvelope(state=CoverageState.UNVERIFIED, verdict=ProofVerdict.UNVERIFIED)
    cases = [
        ([WaitResult("t1", True, "succeeded", 0.1, False, coverage=cov_ok)], 0),
        (
            [
                WaitResult("t1", True, "succeeded", 0.1, False, coverage=cov_ok),
                WaitResult("t2", True, "failed", 0.1, False, coverage=cov_ok),
            ],
            1,
        ),
        (
            [
                WaitResult("t1", True, "failed", 0.1, False, coverage=cov_ok),
                WaitResult("t2", False, "blocked", 0.1, False, coverage=cov_ok),
            ],
            3,
        ),
        (
            [
                WaitResult("t1", False, "blocked", 0.1, False, coverage=cov_ok),
                WaitResult("t2", False, "timeout", 0.1, True, coverage=cov_bad),
            ],
            4,
        ),
        (
            [
                WaitResult("t1", False, "timeout", 0.1, True, coverage=cov_bad),
                WaitResult("t2", False, "superseded", 0.1, False, coverage=cov_ok),
            ],
            5,
        ),
        (
            [
                WaitResult("t1", False, "superseded", 0.1, False, coverage=cov_ok),
                WaitResult("t2", False, "queued", 0.1, False, coverage=cov_bad),
            ],
            6,
        ),
    ]
    monkeypatch.setattr(handlers_everyday, "_resolve_read_target", lambda raw, **_kw: str(raw))
    for items, expected_rc in cases:
        fake_res = MultiWaitResult(
            results=tuple(items),
            all_terminal=all(it.terminal for it in items),
            timed_out=any(it.timed_out for it in items),
        )
        monkeypatch.setattr(handlers_everyday, "wait_for_tasks", lambda *_a, _r=fake_res, **_kw: _r)
        rc, _, err = _invoke_cli(
            ["wait", "t1", "t2", "-p", str(proj_dir), "--json"], runtime_root=rt_root, cwd=proj_dir
        )
        assert rc == expected_rc, f"expected {expected_rc}, got {rc} (err={err}) for {items}"

    # Timed --group wait freezes initial member IDs, exits on blocked, and polls explicit outside targets.
    from qqtools.plugins.qexp.isolation import ObservedTaskState, ObserveScopeStateResponsePayload
    from qqtools.plugins.qexp.kernel import AuthorityStatus, Digest
    from qqtools.plugins.qexp.projections.coverage.vector import ProjectionReasonCode

    seen_reqs: list[Any] = []
    t_out_id = TaskId("234567abcdef")
    t_g1_id = TaskId("345678abcdef")
    t_later_id = TaskId("456789abcdef")
    dig_1 = Digest("1" * 64)
    dig_2 = Digest("2" * 64)
    poll_seq = [
        ObserveScopeStateResponsePayload(
            scope_kind="attempt",
            verdict=ProofVerdict.VERIFIED,
            scope_vector_digest=dig_1,
            summary_entries={"group_name": "g1", "coverage_state": "verified"},
            more=False,
            task_states=(ObservedTaskState(t_g1_id, "queued"),),
        ),
        ObserveScopeStateResponsePayload(
            scope_kind="attempt",
            verdict=ProofVerdict.VERIFIED,
            scope_vector_digest=dig_2,
            summary_entries={"group_name": "g1", "coverage_state": "verified"},
            more=False,
            task_states=(
                ObservedTaskState(t_g1_id, "blocked"),
                ObservedTaskState(t_later_id, "queued"),
            ),
        ),
    ]

    class _FakePort:
        def execute(self, req: Any, timeout_seconds: float) -> Any:
            seen_reqs.append(req)
            if req.payload.task_id is not None:
                if req.payload.task_id == t_out_id:
                    entries = {
                        "task_id": req.payload.task_id.value,
                        "task_phase": "succeeded",
                        "shared_settled": "true",
                    }
                else:
                    grp_seen = max(0, sum(1 for r in seen_reqs if r.payload.task_id is None) - 1)
                    cur_sweep = poll_seq[min(grp_seen, len(poll_seq) - 1)]
                    matched = next((st for st in cur_sweep.task_states if st.task_id == req.payload.task_id), None)
                    phase = matched.phase if matched is not None else "queued"
                    entries = {
                        "task_id": req.payload.task_id.value,
                        "task_phase": phase,
                    }
                return type(
                    "_Evt",
                    (),
                    {
                        "reason": None,
                        "authority_status": AuthorityStatus.CURRENT,
                        "payload": ObserveScopeStateResponsePayload(
                            scope_kind="attempt",
                            verdict=ProofVerdict.VERIFIED,
                            summary_entries=entries,
                        ),
                    },
                )()
            grp_idx = min(sum(1 for r in seen_reqs if r.payload.task_id is None) - 1, len(poll_seq) - 1)
            return type(
                "_Evt",
                (),
                {
                    "reason": None,
                    "authority_status": AuthorityStatus.CURRENT,
                    "payload": poll_seq[grp_idx],
                },
            )()

    res_grp = wait_for_tasks(
        (t_out_id,),
        shared_root=shared_root,
        runtime_root=rt_root,
        group="g1",
        timeout_seconds=2.0,
        poll_interval_seconds=0.0,
        isolated_port=_FakePort(),
        allow_volatile_for_test=True,
    )
    assert [it.task_id for it in res_grp.results] == [t_out_id.value, t_g1_id.value]
    by_id = {it.task_id: it for it in res_grp.results}
    assert res_grp.all_terminal is True
    assert by_id[t_g1_id.value].phase == "blocked" and by_id[t_out_id.value].phase == "succeeded"
    assert any(r.payload.task_id == t_out_id for r in seen_reqs)
    grp_reqs = [r for r in seen_reqs if r.payload.task_id is None]
    assert len(grp_reqs) == 2 and grp_reqs[0].payload.scope_kind == "attempt"
    assert grp_reqs[0].payload.scope_keys == ("group:g1",)

    # Helper to wrap a scripted sequence of (reason, authority_status, payload) responses.
    def _evt(
        payload: Any,
        *,
        reason: Any = None,
        authority_status: Any = AuthorityStatus.CURRENT,
    ) -> Any:
        return type("_Evt", (), {"reason": reason, "authority_status": authority_status, "payload": payload})()

    class _ScriptPort:
        def __init__(self, fn: Any) -> None:
            self._fn = fn
            self.reqs: list[Any] = []

        def execute(self, req: Any, timeout_seconds: float) -> Any:
            self.reqs.append(req)
            return self._fn(req, len(self.reqs), timeout_seconds)

    t_a = TaskId("222222aaaaaa")
    t_b = TaskId("333333bbbbbb")
    t_c = TaskId("444444cccccc")

    # 1. Mixed-vector Page 1 (D1) vs Page 2 (D2) discards partial sweep, restarts from cursor=None, and converges.
    def _mixed_vector_script(req: Any, call_n: int, _to: float) -> Any:
        if call_n == 1:
            assert req.payload.continuation_cursor is None and req.payload.expected_vector_digest is None
            return _evt(
                ObserveScopeStateResponsePayload(
                    "attempt",
                    ProofVerdict.VERIFIED,
                    scope_vector_digest=dig_1,
                    continuation_cursor="cur-p1",
                    more=True,
                    task_states=(ObservedTaskState(t_a, "succeeded"),),
                    summary_entries={"group_name": "g1", "coverage_state": "verified"},
                )
            )
        if call_n == 2:
            assert req.payload.continuation_cursor == "cur-p1" and req.payload.expected_vector_digest == dig_1
            # Return mismatched digest D2 on Page 2 -> must discard & restart!
            return _evt(
                ObserveScopeStateResponsePayload(
                    "attempt",
                    ProofVerdict.VERIFIED,
                    scope_vector_digest=dig_2,
                    continuation_cursor=None,
                    more=False,
                    task_states=(ObservedTaskState(t_b, "succeeded"),),
                    summary_entries={"group_name": "g1", "coverage_state": "verified"},
                )
            )
        # Restarted sweep on D2 across 2 pages -> succeeds cleanly!
        if call_n == 3:
            assert req.payload.continuation_cursor is None and req.payload.expected_vector_digest is None
            return _evt(
                ObserveScopeStateResponsePayload(
                    "attempt",
                    ProofVerdict.VERIFIED,
                    scope_vector_digest=dig_2,
                    continuation_cursor="cur-r1",
                    more=True,
                    task_states=(ObservedTaskState(t_a, "succeeded"),),
                    summary_entries={"group_name": "g1", "coverage_state": "verified"},
                )
            )
        assert req.payload.continuation_cursor == "cur-r1" and req.payload.expected_vector_digest == dig_2
        return _evt(
            ObserveScopeStateResponsePayload(
                "attempt",
                ProofVerdict.VERIFIED,
                scope_vector_digest=dig_2,
                continuation_cursor=None,
                more=False,
                task_states=(ObservedTaskState(t_b, "succeeded"),),
                summary_entries={"group_name": "g1", "coverage_state": "verified"},
            )
        )

    sp_mixed = _ScriptPort(_mixed_vector_script)
    res_mixed = wait_for_tasks(
        (),
        shared_root=shared_root,
        runtime_root=rt_root,
        group="g1",
        timeout_seconds=2.0,
        poll_interval_seconds=0.0,
        isolated_port=sp_mixed,
        allow_volatile_for_test=True,
    )
    assert res_mixed.all_terminal is True and not res_mixed.timed_out
    assert [it.task_id for it in res_mixed.results] == [t_a.value, t_b.value]
    assert len(sp_mixed.reqs) == 4

    # 2. Full-sweep seen_cursors 2-cycle (A -> B -> A) rejected immediately fail-closed.
    def _cycle_script(_req: Any, call_n: int, _to: float) -> Any:
        cursors = {1: ("cur-A", t_a), 2: ("cur-B", t_b), 3: ("cur-A", t_c)}
        cur, tid = cursors[call_n]
        return _evt(
            ObserveScopeStateResponsePayload(
                "attempt",
                ProofVerdict.VERIFIED,
                scope_vector_digest=dig_1,
                continuation_cursor=cur,
                more=True,
                task_states=(ObservedTaskState(tid, "queued"),),
                summary_entries={"group_name": "g1", "coverage_state": "verified"},
            )
        )

    res_cyc = wait_for_tasks(
        (),
        shared_root=shared_root,
        runtime_root=rt_root,
        group="g1",
        timeout_seconds=2.0,
        poll_interval_seconds=0.0,
        isolated_port=_ScriptPort(_cycle_script),
        allow_volatile_for_test=True,
    )
    assert res_cyc.all_terminal is False and res_cyc.timed_out is False
    assert res_cyc.results[0].phase == "unverified"
    assert "cursor_cycle_detected" in res_cyc.results[0].summary

    # 3. STALE_FENCED with VERIFIED payload raises OperationalError unconditionally (Group AND point RPC).
    from qqtools.plugins.qexp.app.commands.models import OperationalError, UsageError
    from qqtools.plugins.qexp.isolation import IsolationReasonCode

    sp_fenced_grp = _ScriptPort(
        lambda _r, _n, _to: _evt(
            ObserveScopeStateResponsePayload(
                "attempt",
                ProofVerdict.VERIFIED,
                scope_vector_digest=dig_1,
                more=False,
                task_states=(ObservedTaskState(t_a, "succeeded"),),
                summary_entries={"group_name": "g1", "coverage_state": "verified"},
            ),
            reason=IsolationReasonCode.EXECUTOR_EPOCH_FENCED.to_ref(),
            authority_status=AuthorityStatus.STALE_FENCED,
        )
    )
    with pytest.raises(OperationalError) as exc_fg:
        wait_for_tasks(
            (),
            shared_root=shared_root,
            runtime_root=rt_root,
            group="g1",
            timeout_seconds=2.0,
            poll_interval_seconds=0.0,
            isolated_port=sp_fenced_grp,
            allow_volatile_for_test=True,
        )
    assert exc_fg.value.code == IsolationReasonCode.EXECUTOR_EPOCH_FENCED.value

    sp_fenced_pt = _ScriptPort(
        lambda r, _n, _to: _evt(
            ObserveScopeStateResponsePayload(
                "attempt",
                ProofVerdict.VERIFIED,
                summary_entries={
                    "task_id": r.payload.task_id.value,
                    "task_phase": "succeeded",
                    "shared_settled": "true",
                },
            ),
            reason=IsolationReasonCode.BINDING_AUTHORITY_FENCED.to_ref(),
            authority_status=AuthorityStatus.STALE_FENCED,
        )
    )
    with pytest.raises(OperationalError) as exc_fp:
        wait_for_tasks(
            (t_a,),
            shared_root=shared_root,
            runtime_root=rt_root,
            timeout_seconds=2.0,
            poll_interval_seconds=0.0,
            isolated_port=sp_fenced_pt,
            allow_volatile_for_test=True,
        )
    assert exc_fp.value.code == IsolationReasonCode.BINDING_AUTHORITY_FENCED.value

    # 4. Late VERIFIED reply arriving after deadline_mono discarded as timed_out=True (Group AND point RPC).
    clk_grp = [0.0]

    def _late_grp_script(_r: Any, _n: int, _to: float) -> Any:
        clk_grp[0] = 5.0  # Cross deadline (1.0) during RPC!
        return _evt(
            ObserveScopeStateResponsePayload(
                "attempt",
                ProofVerdict.VERIFIED,
                scope_vector_digest=dig_1,
                more=False,
                task_states=(ObservedTaskState(t_a, "succeeded"),),
                summary_entries={"group_name": "g1", "coverage_state": "verified"},
            )
        )

    res_late_grp = wait_for_tasks(
        (),
        shared_root=shared_root,
        runtime_root=rt_root,
        group="g1",
        timeout_seconds=1.0,
        poll_interval_seconds=0.0,
        isolated_port=_ScriptPort(_late_grp_script),
        monotonic_fn=lambda: clk_grp[0],
        sleep_fn=lambda _s: None,
        allow_volatile_for_test=True,
    )
    assert res_late_grp.timed_out is True and res_late_grp.all_terminal is False

    clk_pt = [0.0]

    def _late_pt_script(r: Any, _n: int, _to: float) -> Any:
        clk_pt[0] = 5.0
        return _evt(
            ObserveScopeStateResponsePayload(
                "attempt",
                ProofVerdict.VERIFIED,
                summary_entries={
                    "task_id": r.payload.task_id.value,
                    "task_phase": "succeeded",
                    "shared_settled": "true",
                },
            )
        )

    res_late_pt = wait_for_tasks(
        (t_a,),
        shared_root=shared_root,
        runtime_root=rt_root,
        timeout_seconds=1.0,
        poll_interval_seconds=0.0,
        isolated_port=_ScriptPort(_late_pt_script),
        monotonic_fn=lambda: clk_pt[0],
        sleep_fn=lambda _s: None,
        allow_volatile_for_test=True,
    )
    assert res_late_pt.timed_out is True and res_late_pt.all_terminal is False

    # 5. Malformed pages (unsorted/dup TaskId, empty nonfinal, missing digest, trailing cursor) fail closed.
    bad_payloads = [
        ObserveScopeStateResponsePayload(
            "attempt",
            ProofVerdict.VERIFIED,
            scope_vector_digest=dig_1,
            more=False,
            task_states=(ObservedTaskState(t_b, "succeeded"), ObservedTaskState(t_a, "succeeded")),
            summary_entries={"group_name": "g1", "coverage_state": "verified"},
        ),
        ObserveScopeStateResponsePayload(
            "attempt",
            ProofVerdict.VERIFIED,
            scope_vector_digest=dig_1,
            continuation_cursor="c1",
            more=True,
            task_states=(),
            summary_entries={"group_name": "g1", "coverage_state": "verified"},
        ),
        ObserveScopeStateResponsePayload(
            "attempt",
            ProofVerdict.VERIFIED,
            scope_vector_digest=None,
            more=False,
            task_states=(ObservedTaskState(t_a, "succeeded"),),
            summary_entries={"group_name": "g1", "coverage_state": "verified"},
        ),
        ObserveScopeStateResponsePayload(
            "attempt",
            ProofVerdict.VERIFIED,
            scope_vector_digest=dig_1,
            continuation_cursor="stray-cur",
            more=False,
            task_states=(ObservedTaskState(t_a, "succeeded"),),
            summary_entries={"group_name": "g1", "coverage_state": "verified"},
        ),
    ]
    for bad_pl in bad_payloads:
        r_bad = wait_for_tasks(
            (),
            shared_root=shared_root,
            runtime_root=rt_root,
            group="g1",
            timeout_seconds=2.0,
            poll_interval_seconds=0.0,
            isolated_port=_ScriptPort(lambda _r, _n, _to, _pl=bad_pl: _evt(_pl)),
            allow_volatile_for_test=True,
        )
        assert r_bad.all_terminal is False and r_bad.timed_out is False
        assert r_bad.results[0].phase == "unverified"

    # 6. BUDGET_EXHAUSTED fails closed immediately; transient PENDING_WRITES retries and converges.
    sp_budget = _ScriptPort(
        lambda _r, _n, _to: _evt(
            ObserveScopeStateResponsePayload(
                "attempt",
                ProofVerdict.INCOMPLETE,
                more=True,
                summary_entries={"group_name": "g1", "coverage_state": "incomplete"},
            ),
            reason=ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref(),
        )
    )
    res_bud = wait_for_tasks(
        (),
        shared_root=shared_root,
        runtime_root=rt_root,
        group="g1",
        timeout_seconds=2.0,
        poll_interval_seconds=0.0,
        isolated_port=sp_budget,
        allow_volatile_for_test=True,
    )
    assert len(sp_budget.reqs) == 1
    assert res_bud.results[0].phase == "unverified"
    assert res_bud.results[0].coverage is not None
    assert res_bud.results[0].coverage.state is CoverageState.INCOMPLETE
    assert res_bud.results[0].coverage.reason == ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref()

    def _pending_then_ok(_r: Any, call_n: int, _to: float) -> Any:
        if call_n == 1:
            return _evt(
                ObserveScopeStateResponsePayload(
                    "attempt",
                    ProofVerdict.INCOMPLETE,
                    more=True,
                    summary_entries={"group_name": "g1", "coverage_state": "incomplete"},
                ),
                reason=ProjectionReasonCode.PENDING_WRITES.to_ref(),
            )
        return _evt(
            ObserveScopeStateResponsePayload(
                "attempt",
                ProofVerdict.VERIFIED,
                scope_vector_digest=dig_1,
                more=False,
                task_states=(ObservedTaskState(t_a, "succeeded"),),
                summary_entries={"group_name": "g1", "coverage_state": "verified"},
            )
        )

    res_pend = wait_for_tasks(
        (),
        shared_root=shared_root,
        runtime_root=rt_root,
        group="g1",
        timeout_seconds=2.0,
        poll_interval_seconds=0.0,
        isolated_port=_ScriptPort(_pending_then_ok),
        allow_volatile_for_test=True,
    )
    assert res_pend.all_terminal is True and res_pend.results[0].task_id == t_a.value

    # 7. mode="any" vs "all", cleaned member point fallback, and isolated point-fallback error retry.
    res_any = wait_for_tasks(
        (),
        shared_root=shared_root,
        runtime_root=rt_root,
        group="g1",
        mode="any",
        timeout_seconds=2.0,
        poll_interval_seconds=0.0,
        isolated_port=_ScriptPort(
            lambda _r, _n, _to: _evt(
                ObserveScopeStateResponsePayload(
                    "attempt",
                    ProofVerdict.VERIFIED,
                    scope_vector_digest=dig_1,
                    more=False,
                    task_states=(ObservedTaskState(t_a, "succeeded"), ObservedTaskState(t_b, "queued")),
                    summary_entries={"group_name": "g1", "coverage_state": "verified"},
                )
            )
        ),
        allow_volatile_for_test=True,
    )
    assert res_any.all_terminal is False and res_any.succeeded_count == 1 and res_any.pending_count == 1

    pt_calls = [0]

    def _cleaned_and_retry_script(req: Any, _n: int, _to: float) -> Any:
        if req.payload.task_id is None:
            # Round 1 sees t_a queued & t_b queued; Round 2+ t_b was cleaned (absent from group) while t_a succeeded.
            if pt_calls[0] == 0 and len(sp_clean.reqs) == 1:
                return _evt(
                    ObserveScopeStateResponsePayload(
                        "attempt",
                        ProofVerdict.VERIFIED,
                        scope_vector_digest=dig_1,
                        more=False,
                        task_states=(ObservedTaskState(t_a, "queued"), ObservedTaskState(t_b, "queued")),
                        summary_entries={"group_name": "g1", "coverage_state": "verified"},
                    )
                )
            return _evt(
                ObserveScopeStateResponsePayload(
                    "attempt",
                    ProofVerdict.VERIFIED,
                    scope_vector_digest=dig_2,
                    more=False,
                    task_states=(ObservedTaskState(t_a, "succeeded"),),
                    summary_entries={"group_name": "g1", "coverage_state": "verified"},
                )
            )
        # Point fallback for cleaned t_b: first fails with real ReasonRef, second returns tombstone -> "cleaned".
        pt_calls[0] += 1
        if pt_calls[0] == 1:
            return _evt(
                None,
                reason=IsolationReasonCode.WORKER_EXITED_WITHOUT_RESPONSE.to_ref(),
            )
        return _evt(
            ObserveScopeStateResponsePayload(
                "attempt",
                ProofVerdict.VERIFIED,
                summary_entries={
                    "task_id": req.payload.task_id.value,
                    "task_tombstone": "true",
                    "shared_settled": "true",
                },
            )
        )

    sp_clean = _ScriptPort(_cleaned_and_retry_script)
    res_clean = wait_for_tasks(
        (),
        shared_root=shared_root,
        runtime_root=rt_root,
        group="g1",
        mode="all",
        timeout_seconds=2.0,
        poll_interval_seconds=0.0,
        isolated_port=sp_clean,
        allow_volatile_for_test=True,
    )
    assert res_clean.all_terminal is True and pt_calls[0] == 2
    by_clean = {it.task_id: it for it in res_clean.results}
    assert by_clean[t_a.value].phase == "succeeded" and by_clean[t_b.value].phase == "cleaned"

    # Empty group with no extra selectors raises UsageError("empty_targets").
    with pytest.raises(UsageError) as exc_empty:
        wait_for_tasks(
            (),
            shared_root=shared_root,
            runtime_root=rt_root,
            group="g1",
            timeout_seconds=2.0,
            poll_interval_seconds=0.0,
            isolated_port=_ScriptPort(
                lambda _r, _n, _to: _evt(
                    ObserveScopeStateResponsePayload(
                        "attempt",
                        ProofVerdict.VERIFIED,
                        scope_vector_digest=dig_1,
                        more=False,
                        task_states=(),
                        summary_entries={"group_name": "g1", "coverage_state": "verified"},
                    )
                )
            ),
            allow_volatile_for_test=True,
        )
    assert exc_empty.value.code == "empty_targets"

    # 8. CLI --json output for task list (page) and history exposes stop_reason.
    import json

    from qqtools.plugins.qexp.app.queries import QueryFacade, build_history_page, list_tasks_page

    qf = QueryFacade(rt_root, shared_root=shared_root, process_wide_guard=False)
    tp_doc = list_tasks_page(qf, page_size=10).to_dict()
    assert tp_doc["stop_reason"] in ("exhausted", "page_full", "budget_exhausted", "candidate_limit")
    hp_doc = build_history_page(qf, limit=10).to_dict()
    assert hp_doc["stop_reason"] in ("exhausted", "page_full", "budget_exhausted", "candidate_limit")

    rc_hist, out_hist, err_hist = _invoke_cli(
        ["history", "-p", str(proj_dir), "--json"], runtime_root=rt_root, cwd=proj_dir
    )
    assert rc_hist == 0, err_hist
    hist_doc = json.loads(out_hist)
    assert hist_doc["stop_reason"] in ("exhausted", "page_full", "budget_exhausted", "candidate_limit")

    rc_tl, out_tl, err_tl = _invoke_cli(
        ["task", "list", "--page-size", "10", "-p", str(proj_dir), "--json"], runtime_root=rt_root, cwd=proj_dir
    )
    assert rc_tl == 0, err_tl
    tl_doc = json.loads(out_tl)
    assert "stop_reason" in tl_doc and tl_doc["stop_reason"] in (
        "exhausted",
        "page_full",
        "budget_exhausted",
        "candidate_limit",
    )


def test_init_obs_bootstrap_catalog_clear_stdout_tty_color_and_cwd_paths() -> None:
    """Verify out-of-the-box verified ps/queue/history, stdout-only TTY color, and ctx.cwd path resolution."""
    import io
    import json
    import os
    import tempfile
    import typing

    from qqtools.plugins.qexp.app.cli.io_ux import is_interactive_tty, is_output_tty
    from qqtools.plugins.qexp.app.commands.setup_lifecycle import _cli_actor
    from qqtools.plugins.qexp.kernel import Digest, MachineName
    from qqtools.plugins.qexp.project import (
        REQUIRED_CLASS_A_CHECKS,
        MountQualificationRecord,
        ProjectStore,
        QualificationMode,
    )
    from qqtools.plugins.qexp.storage import DurableStore

    class _FakeTTY(io.StringIO):
        def __init__(self, tty: bool) -> None:
            super().__init__()
            self._tty = tty

        def isatty(self) -> bool:
            return self._tty

    with tempfile.TemporaryDirectory(prefix="qexp_cli_polish_", dir="/tmp") as td:
        base_dir = Path(td)
        proj_dir = base_dir / "vision_bench"
        rt_root = base_dir / "rt"
        proj_dir.mkdir()
        rt_root.mkdir()
        env = {"HOME": str(base_dir), "TERM": "xterm-256color", "COLUMNS": "104"}

        # Pass non-TTY stdin and TTY stdout WITHOUT chdir into proj_dir (cwd != os.getcwd())
        assert os.getcwd() != str(proj_dir)

        def _run(argv: list[str], *, tty_out: bool = False) -> tuple[int, str, str]:
            sin, sout, serr = _FakeTTY(False), _FakeTTY(tty_out), _FakeTTY(tty_out)
            assert is_output_tty(sout) is tty_out
            assert is_interactive_tty(stdin=sin, stdout=sout) is False
            rc = entry_cli.main(argv, runtime_root=rt_root, stdin=sin, stdout=sout, stderr=serr, cwd=proj_dir, env=env)
            return rc, sout.getvalue(), serr.getvalue()

        rc_init, _, err_init = _run(["agent", "init", "--machine", "gpu-01", "-y"])
        assert rc_init == 0, err_init
        assert _run(["project", "init"])[0] == 0

        from qqtools.plugins.qexp.kernel import ScopeKey

        pstore = ProjectStore(proj_dir / ".qexp", storage=DurableStore())
        before_shards = {
            f"{i:02x}": (
                (f := pstore.reader.read_scope_fence(ScopeKey(f"obs:{i:02x}"), ensure_durable=True)).cell_incarnation,
                f.rev,
            )
            for i in range(16)
        }
        # Repeated init_project must preserve all 16 existing healthy shard incarnations and revs (0 rebuilds).
        assert _run(["project", "init"])[0] == 0
        after_repeat = {
            f"{i:02x}": (
                (f := pstore.reader.read_scope_fence(ScopeKey(f"obs:{i:02x}"), ensure_durable=True)).cell_incarnation,
                f.rev,
            )
            for i in range(16)
        }
        assert after_repeat == before_shards

        # Interrupted bootstrap recovery: removing 1 shard fence and re-running init restores ONLY that shard.
        import shutil

        missing_dir = pstore.layout.scope_dir(ScopeKey("obs:07"))
        shutil.rmtree(missing_dir)
        assert pstore.reader.read_scope_fence(ScopeKey("obs:07"), ensure_durable=False) is None

        # Concurrent initialization race: if Initializer B publishes obs:07 AFTER Initializer A sees None
        # and BEFORE Initializer A commits, Initializer A must fail CAS and preserve B's shard incarnation/rev!
        from qqtools.plugins.qexp.projections.observation import ObservationIndex

        obs_idx_a = ObservationIndex(pstore.layout, storage=DurableStore(), locks=pstore.locks, project_store=pstore)
        obs_idx_b = ObservationIndex(pstore.layout, storage=DurableStore(), locks=pstore.locks, project_store=pstore)
        winner_holder: dict[str, tuple[str, int]] = {}
        orig_rebuild = obs_idx_a._rebuild_shard_from_fence

        def _raced_rebuild(hx, scope, fence, **kw):
            # Winner B initializes obs:07 right after A observed fence=None.
            res_b = obs_idx_b.bootstrap_shard_if_missing(hx, actor=_cli_actor(MachineName("gpu-02")))
            assert res_b is not None
            winner_holder["b"] = (res_b.snapshot.cell_incarnation.value, res_b.snapshot.rev.value)
            return orig_rebuild(hx, scope, fence, **kw)

        obs_idx_a._rebuild_shard_from_fence = _raced_rebuild  # type: ignore[method-assign]
        res_a = obs_idx_a.bootstrap_shard_if_missing("07", actor=_cli_actor(MachineName("gpu-01")))
        assert res_a is None
        restored = pstore.reader.read_scope_fence(ScopeKey("obs:07"), ensure_durable=True)
        assert restored is not None and restored.view_root is not None
        assert (restored.cell_incarnation.value, restored.rev.value) == winner_holder["b"]

        assert _run(["project", "init"])[0] == 0
        after_init_07 = pstore.reader.read_scope_fence(ScopeKey("obs:07"), ensure_durable=True)
        assert after_init_07 is not None
        assert (after_init_07.cell_incarnation.value, after_init_07.rev.value) == winner_holder["b"]
        for i in range(16):
            sh = f"{i:02x}"
            if sh != "07":
                cur = pstore.reader.read_scope_fence(ScopeKey(f"obs:{sh}"), ensure_durable=True)
                assert cur is not None and (cur.cell_incarnation, cur.rev) == before_shards[sh]

        # Relative "." must resolve against ctx.cwd (proj_dir), NOT process os.getcwd()
        rc_reg, _, err_reg = _run(["project", "register", "."])
        assert rc_reg == 0, err_reg

        mode_val = next(m for m in typing.get_args(QualificationMode) if "two" in m or "multi" in m)
        pstore.write_mount_qualification(
            MountQualificationRecord(
                qualified=True,
                class_a_qualified=True,
                qualification_mode=mode_val,
                canonical_shared_root=str((proj_dir / ".qexp").resolve()),
                qualified_at="2026-12-22T13:00:00Z",
                endpoints=("gpu-01", "gpu-02"),
                checks=tuple((k, True) for k in REQUIRED_CLASS_A_CHECKS),
                report_digest=Digest("a" * 64),
            ),
            actor=_cli_actor(MachineName("gpu-01")),
        )
        assert _run(["group", "create", "sweep-lr", "--workers", "gpu-01"])[0] == 0
        rc1, out1, err1 = _run(
            [
                "run",
                "-n",
                "train-base",
                "--group",
                "sweep-lr",
                "--gpus",
                "1",
                "--no-activate",
                "--json",
                "--",
                "python",
                "a.py",
            ]
        )
        assert rc1 == 0, err1
        tid1 = json.loads(out1)["task_ids"][0]
        rc2, out2, err2 = _run(
            [
                "run",
                "-n",
                "eval-ckpt",
                "--group",
                "sweep-lr",
                "--gpus",
                "1",
                "--depends-on",
                tid1,
                "--no-activate",
                "--json",
                "--",
                "python",
                "e.py",
            ]
        )
        assert rc2 == 0, err2
        tid2 = json.loads(out2)["task_ids"][0]
        rc3, out3, err3 = _run(
            ["run", "-n", "cancel-me", "--gpus", "1", "--no-activate", "--json", "--", "python", "c.py"]
        )
        assert rc3 == 0, err3
        tid3 = json.loads(out3)["task_ids"][0]
        assert _run(["cancel", tid3])[0] == 0

        from qqtools.plugins.qexp.app.cli.output.components import strip_ansi

        # Without ANY manual shard rebuild: ps, queue, history are VERIFIED, colored (ANSI), zero duplicate Project: stderr
        rc_ps, out_ps, err_ps = _run(["ps"], tty_out=True)
        assert rc_ps == 0, err_ps
        assert "Project:" not in err_ps
        assert "\x1b[" in out_ps  # stdout-only TTY emits ANSI colors
        plain_ps = strip_ansi(out_ps)
        assert "Observation unverified" not in plain_ps
        assert "● vision_bench · queued · 2 active" in plain_ps and "/.qexp" not in plain_ps
        assert "Local agent is stopped" in plain_ps
        assert "running 0 · queued 2" in plain_ps

        rc_q, out_q, err_q = _run(["queue"], tty_out=True)
        assert rc_q == 0, err_q
        assert "Project:" not in err_q
        assert "\x1b[" in out_q
        plain_q = strip_ansi(out_q)
        assert "Observation incomplete" not in plain_q
        assert "● Queue · queued · 1 machine" in plain_q and "◀═" in plain_q
        assert "Waiting on dependencies" in plain_q
        assert f"after {tid1}" in plain_q

        rc_h, out_h, err_h = _run(["history"], tty_out=True)
        assert rc_h == 0, err_h
        assert "Project:" not in err_h
        plain_h = strip_ansi(out_h)
        assert "Observation unverified" not in plain_h
        assert tid3 in plain_h and "cancelled" in plain_h and "\n\nNext: qexp ps" in plain_h

        rc_w, out_w, _ = _run(["why", tid2], tty_out=True)
        assert rc_w == 0
        plain_w = strip_ansi(out_w)
        assert f"Waiting on 1 upstream dependency: {tid1}" in plain_w
        assert f"Next: qexp why {tid1}" in plain_w


def test_cli_cwd_and_manifest_ancestor_discovery_notices_and_fail_closed(
    cli_world: tuple[Path, Path, Path],
    tmp_path: Path,
) -> None:
    rt_root, proj_a_dir, proj_a_shared = cli_world
    proj_b_dir = tmp_path / "proj_b"
    proj_b_shared = proj_b_dir / ".qexp"
    init_project(proj_b_shared, machine_name="host-a")
    register_project(rt_root, proj_b_shared, machine_name="host-a", enabled=True, allow_volatile_for_test=True)
    actor = VerifiedActor.for_principal(PrincipalKind.CLI, machine_name=MachineName("host-a"))
    cert_b = MountQualificationRecord(
        qualified=True,
        qualification_mode="two_endpoint",
        class_a_qualified=True,
        canonical_shared_root=str(proj_b_shared),
        qualified_at="2026-12-22T00:00:00Z",
        endpoints=("host-a", "host-b"),
        report_digest=Digest("b" * 64),
        checks={name: True for name in REQUIRED_CLASS_A_CHECKS},
    )
    ProjectStore(proj_b_shared, storage=DurableStore()).write_mount_qualification(cert_b, actor=actor)

    # Save proj_a as default context so we prove cwd_ancestor & manifest_ancestor beat saved context
    rc_use, _, err_use = _invoke_cli(["use", str(proj_a_dir), "--json"], runtime_root=rt_root, cwd=tmp_path)
    assert rc_use == 0, err_use

    nested_b = proj_b_dir / "nested" / "sub"
    nested_b.mkdir(parents=True)

    # 1) Exact project root discovery: inline Project line on stdout with NO "(from parent directory)" suffix
    rc_ps_root, out_ps_root, err_ps_root = _invoke_cli(["ps"], runtime_root=rt_root, cwd=proj_b_dir)
    assert rc_ps_root == 0, err_ps_root
    assert f"Project: {proj_b_dir}\n" in out_ps_root
    assert "(from parent directory)" not in out_ps_root
    assert "Project:" not in err_ps_root

    # 2) Nested subdirectory discovery: "(from parent directory)" on stdout for ps, stderr for JSON/quiet run
    rc_ps_sub, out_ps_sub, err_ps_sub = _invoke_cli(["ps"], runtime_root=rt_root, cwd=nested_b)
    assert rc_ps_sub == 0, err_ps_sub
    assert f"Project: {proj_b_dir} (from parent directory)" in out_ps_sub
    assert "Project:" not in err_ps_sub

    rc_dry, out_dry, err_dry = _invoke_cli(
        ["run", "--dry-run", "--json", "--", "echo", "from-nested"],
        runtime_root=rt_root,
        cwd=nested_b,
    )
    assert rc_dry == 0, err_dry
    dry_data = _loads_json(out_dry)
    assert dry_data["project"]["project_root"] == str(proj_b_dir)
    assert dry_data["project"]["source"] == "cwd_ancestor"
    assert f"Project: {proj_b_dir} (from parent directory)" in err_dry

    rc_quiet, out_quiet, err_quiet = _invoke_cli(
        ["run", "--no-activate", "--quiet", "--", "echo", "quiet-nested"],
        runtime_root=rt_root,
        cwd=nested_b,
    )
    assert rc_quiet == 0, err_quiet
    assert "Project:" not in out_quiet and out_quiet.strip()
    assert f"Project: {proj_b_dir} (from parent directory)" in err_quiet

    # 3) Manifest submission from inside proj_a pointing to manifest in proj_b picks proj_b (manifest_ancestor)
    manifest_b = nested_b / "batch.yaml"
    manifest_b.write_text("tasks:\n  - name: m1\n    command: [echo, from-manifest]\n", encoding="utf-8")
    rel_manifest_b = os.path.relpath(manifest_b, proj_a_dir)

    rc_m, out_m, err_m = _invoke_cli(
        ["run", "-f", rel_manifest_b, "--dry-run", "--json"],
        runtime_root=rt_root,
        cwd=proj_a_dir,
    )
    assert rc_m == 0, err_m
    m_data = _loads_json(out_m)
    assert m_data["project"]["project_root"] == str(proj_b_dir)
    assert m_data["project"]["source"] == "manifest_ancestor"
    assert f"Project: {proj_b_dir} (from manifest directory)" in err_m

    # Explicit -p overrides manifest_ancestor and adds no stderr notice
    rc_mp, out_mp, err_mp = _invoke_cli(
        ["run", "-p", str(proj_a_dir), "-f", "batch.yaml", "--dry-run", "--json"],
        runtime_root=rt_root,
        cwd=nested_b,
    )
    assert rc_mp == 0, err_mp
    mp_data = _loads_json(out_mp)
    assert mp_data["project"]["project_root"] == str(proj_a_dir)
    assert mp_data["project"]["source"] == "cli"
    assert "Project:" not in err_mp

    # QEXP_SHARED_ROOT overrides manifest_ancestor and emits "(from $QEXP_SHARED_ROOT)"
    rc_me, out_me, err_me = _invoke_cli(
        ["run", "-f", str(manifest_b), "--dry-run", "--json"],
        runtime_root=rt_root,
        cwd=nested_b,
        env={"QEXP_SHARED_ROOT": str(proj_a_shared)},
    )
    assert rc_me == 0, err_me
    me_data = _loads_json(out_me)
    assert me_data["project"]["project_root"] == str(proj_a_dir)
    assert me_data["project"]["source"] == "environment"
    assert f"Project: {proj_a_dir} (from $QEXP_SHARED_ROOT)" in err_me

    # 4) Fail-closed on malformed .qexp in cwd_ancestor (does NOT fall through to saved proj_a)
    bad_dir = tmp_path / "malformed_proj"
    bad_dir.mkdir()
    (bad_dir / ".qexp").write_text("corrupt", encoding="utf-8")
    rc_bad, out_bad, err_bad = _invoke_cli(["ps", "--json"], runtime_root=rt_root, cwd=bad_dir)
    assert rc_bad == 1
    assert _loads_json(out_bad)["error"]["code"] == "invalid_project_path"

    # 5) Machine/global/use/help paths do NOT trigger ancestor discovery inside a malformed .qexp dir
    rc_status, out_status, err_status = _invoke_cli(["status", "--json"], runtime_root=rt_root, cwd=bad_dir)
    assert rc_status == 0, err_status
    assert "Project:" not in err_status

    rc_use_show, out_use_show, err_use_show = _invoke_cli(
        ["use", "--show", "--json"], runtime_root=rt_root, cwd=bad_dir
    )
    assert rc_use_show == 0, err_use_show
    assert _loads_json(out_use_show)["shared_root"] == str(proj_a_shared)
    assert "Project:" not in err_use_show

    rc_help, out_help, err_help = _invoke_cli(["--help"], runtime_root=rt_root, cwd=bad_dir)
    assert rc_help == 0, err_help
    assert "Project:" not in err_help


def test_phase1b_cli_env_capture_replay_clone_and_group_live_progress_precedence(
    cli_world: tuple[Path, Path, Path],
) -> None:
    from qqtools.plugins.qexp.machine import MachineIdentity

    rt_root, proj_dir, shared_root = cli_world
    store = ProjectStore(shared_root, storage=DurableStore(), require_class_a_for_multiwriter=False)
    ident = MachineIdentity(MachinePaths.resolve(rt_root)).load_readonly()
    assert ident is not None

    # 1) Newly created Group defaults live_progress to False with source="default".
    rc_cg, out_cg, err_cg = _invoke_cli(
        ["group", "create", "exp-p1b", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc_cg == 0, f"err={err_cg} out={out_cg}"

    rc_gs0, out_gs0, err_gs0 = _invoke_cli(
        ["group", "show", "exp-p1b", "--progress", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc_gs0 == 0, f"err={err_gs0} out={out_gs0}"
    gs0 = _loads_json(out_gs0)
    assert gs0["live_progress"] is False
    assert gs0["source"] == "default"
    assert gs0["applies_to"] == "new_submissions"

    rc_gs0_h, out_gs0_h, err_gs0_h = _invoke_cli(
        ["group", "show", "exp-p1b", "--progress"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc_gs0_h == 0, f"err={err_gs0_h}"
    assert "disabled" in out_gs0_h.lower()

    # 2) Submit with curated + sensitive keys before enabling group live_progress.
    env_submit_1 = {
        "PATH": "/submit1/bin:/usr/bin",
        "HF_ENDPOINT": "https://submit1.hf.example",
        "WANDB_MODE": "offline",
        "HF_TOKEN": "hf_secret_never_persist",
        "AWS_SECRET_ACCESS_KEY": "aws_secret_never_persist",
    }
    rc_r1, out_r1, err_r1 = _invoke_cli(
        [
            "run",
            "--no-activate",
            "--group",
            "exp-p1b",
            "--idempotency-key",
            "idem-p1b-freeze",
            "--json",
            "--",
            "echo",
            "hello",
        ],
        runtime_root=rt_root,
        cwd=proj_dir,
        env=env_submit_1,
    )
    assert rc_r1 == 0, f"err={err_r1} out={out_r1}"
    tid1 = TaskId(_loads_json(out_r1)["task_ids"][0])
    t1 = store.reader.read_task(tid1, ensure_durable=True)
    assert t1 is not None and t1.live_progress is False
    rec1 = store.reader.read_task_env_record(tid1, ensure_durable=True)
    assert rec1 is not None
    assert rec1.capture.submitting_runtime_id == ident.runtime_id
    assert rec1.capture.captured_present["HF_ENDPOINT"] == "https://submit1.hf.example"
    assert rec1.capture.captured_present["WANDB_MODE"] == "offline"
    assert "HF_TOKEN" not in rec1.capture.captured_present
    assert "AWS_SECRET_ACCESS_KEY" not in rec1.capture.captured_present

    # 3) Enable live_progress on Group -> affects ONLY new submissions, NOT t1, NOT replay!
    rc_set_on, out_set_on, err_set_on = _invoke_cli(
        ["group", "set", "exp-p1b", "--live-progress", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc_set_on == 0, f"err={err_set_on} out={out_set_on}"
    set_on = _loads_json(out_set_on)
    assert set_on["live_progress"] is True
    assert set_on["source"] == "configured"

    # Replay with changed ambient shell env AND changed Group default returns original frozen Task!
    env_submit_2 = {
        "PATH": "/submit2/bin:/usr/bin",
        "HF_ENDPOINT": "https://submit2.hf.example",
        "WANDB_MODE": "online",
    }
    rc_replay, out_replay, err_replay = _invoke_cli(
        [
            "run",
            "--no-activate",
            "--group",
            "exp-p1b",
            "--idempotency-key",
            "idem-p1b-freeze",
            "--json",
            "--",
            "echo",
            "hello",
        ],
        runtime_root=rt_root,
        cwd=proj_dir,
        env=env_submit_2,
    )
    assert rc_replay == 0, f"err={err_replay} out={out_replay}"
    assert _loads_json(out_replay)["task_ids"] == [tid1.value]
    t1_after = store.reader.read_task(tid1, ensure_durable=True)
    assert t1_after is not None and t1_after.live_progress is False
    rec1_after = store.reader.read_task_env_record(tid1, ensure_durable=True)
    assert rec1_after is not None
    assert rec1_after.capture.captured_present["HF_ENDPOINT"] == "https://submit1.hf.example"

    # 3b) Retry of failed t1 after group set --live-progress preserves frozen live_progress=False & frozen capture.
    from datetime import datetime, timezone

    from qqtools.plugins.qexp.kernel import (
        AcquisitionId,
        AuthorityMode,
        BootId,
        ClockObservation,
        ClockProviderKind,
        Epoch,
        MachineName,
        PrincipalKind,
        TxId,
        VerifiedActor,
    )
    from qqtools.plugins.qexp.project import CommitClaimRequest, CommitTerminalRequest

    now_dt = datetime.now(timezone.utc)
    now_str = now_dt.isoformat().replace("+00:00", "Z")
    reg_t1 = store.reader.read_machine_registration(MachineName("host-a"), ensure_durable=True)
    assert reg_t1 is not None
    agent_actor = VerifiedActor.for_principal(
        PrincipalKind.LIVE_AGENT,
        machine_name=MachineName("host-a"),
        runtime_id=ident.runtime_id,
        executor_epoch=Epoch(1),
        registration_generation=reg_t1.registration_generation,
    )
    obs_clk = ClockObservation(
        observation_id="obs-p1b-fail",
        provider=ClockProviderKind.CHRONY,
        observed_at=now_dt,
        monotonic_observed_at=time.monotonic(),
        boot_id=BootId("00000000-0000-4000-8000-000000000001"),
        lower_error_seconds=0.01,
        upper_error_seconds=0.01,
        max_drift_rate=1e-4,
        provider_margin_seconds=0.05,
    )
    claim_t1 = store.commit_claim(
        CommitClaimRequest(
            task_id=tid1,
            tx_id=TxId("tx-p1b-claim"),
            machine_name=MachineName("host-a"),
            acquisition_id=AcquisitionId("acq-p1b-fail"),
            assigned_gpus=(0,),
            authority_mode=AuthorityMode.BOUNDED_LEASE,
            clock_observation=obs_clk,
            lease_ttl_seconds=600.0,
            updated_at=now_str,
        ),
        actor=agent_actor,
    )
    assert claim_t1.status == "committed" and claim_t1.active_claim is not None, claim_t1
    term_t1 = store.commit_terminal(
        CommitTerminalRequest(
            task_id=tid1,
            attempt_id=claim_t1.active_claim.attempt_id,
            fencing_token=claim_t1.active_claim.fencing_token,
            terminal_phase="failed",
            tx_id=TxId("tx-p1b-fail"),
            completed_at=now_str,
            exit_code=1,
            reason="simulated_failure",
        ),
        actor=agent_actor,
    )
    assert term_t1.status == "committed", term_t1
    rc_ret, out_ret, err_ret = _invoke_cli(
        ["retry", tid1.value, "--yes", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc_ret == 0, f"err={err_ret} out={out_ret}"
    t1_retried = store.reader.read_task(tid1, ensure_durable=True)
    assert t1_retried is not None and t1_retried.phase == "queued" and t1_retried.live_progress is False
    rec1_retried = store.reader.read_task_env_record(tid1, ensure_durable=True)
    assert rec1_retried is not None and rec1_retried.capture == rec1.capture

    # 4) New submission inherits Group's live_progress=True; explicit --no-live-progress overrides without mutating Group.
    rc_r2, out_r2, err_r2 = _invoke_cli(
        ["run", "--no-activate", "--group", "exp-p1b", "--json", "--", "echo", "inherit-on"],
        runtime_root=rt_root,
        cwd=proj_dir,
        env=env_submit_2,
    )
    assert rc_r2 == 0, f"err={err_r2} out={out_r2}"
    tid2 = TaskId(_loads_json(out_r2)["task_ids"][0])
    t2 = store.reader.read_task(tid2, ensure_durable=True)
    assert t2 is not None and t2.live_progress is True

    rc_r3, out_r3, err_r3 = _invoke_cli(
        [
            "run",
            "--no-activate",
            "--group",
            "exp-p1b",
            "--no-live-progress",
            "--no-inherit-env",
            "-e",
            "USER_FLAG=ok",
            "--json",
            "--",
            "echo",
            "override-off",
        ],
        runtime_root=rt_root,
        cwd=proj_dir,
        env=env_submit_2,
    )
    assert rc_r3 == 0, f"err={err_r3} out={out_r3}"
    tid3 = TaskId(_loads_json(out_r3)["task_ids"][0])
    t3 = store.reader.read_task(tid3, ensure_durable=True)
    assert t3 is not None and t3.live_progress is False
    rec3 = store.reader.read_task_env_record(tid3, ensure_durable=True)
    assert rec3 is not None
    assert rec3.spec.inherit_mode == "none"
    assert dict(rec3.spec.explicit_env) == {"USER_FLAG": "ok"}
    assert rec3.capture.is_empty is True

    # 5) Manifest precedence: invocation > task > manifest default > Group > false (null inherits default).
    manifest_path = proj_dir / "lp_precedence.yaml"
    manifest_path.write_text(
        "group:\n"
        "  name: exp-p1b\n"
        "defaults:\n"
        "  live_progress: false\n"
        "tasks:\n"
        "  - name: inherit-def\n"
        "    command: [echo, a]\n"
        "    live_progress: null\n"
        "  - name: task-on\n"
        "    command: [echo, b]\n"
        "    live_progress: true\n",
        encoding="utf-8",
    )
    rc_mf, out_mf, err_mf = _invoke_cli(
        ["run", "--no-activate", "-f", str(manifest_path), "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
        env=env_submit_1,
    )
    assert rc_mf == 0, f"err={err_mf} out={out_mf}"
    mf_tids = [TaskId(x) for x in _loads_json(out_mf)["task_ids"]]
    t_mf0 = store.reader.read_task(mf_tids[0], ensure_durable=True)
    t_mf1 = store.reader.read_task(mf_tids[1], ensure_durable=True)
    assert t_mf0 is not None and t_mf0.live_progress is False
    assert t_mf1 is not None and t_mf1.live_progress is True

    # 6) Clone resamples the clone invocation's environment capture (never carries stale source capture),
    #    retains frozen live_progress & explicit env/inherit_mode, and honors explicit overrides.
    rc_cl, out_cl, err_cl = _invoke_cli(
        ["clone", tid1.value, "--no-activate", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
        env=env_submit_2,
    )
    assert rc_cl == 0, f"err={err_cl} out={out_cl}"
    cl_tid = TaskId(_loads_json(out_cl)["task_ids"][0])
    cl_task = store.reader.read_task(cl_tid, ensure_durable=True)
    assert cl_task is not None and cl_task.live_progress is False
    cl_rec = store.reader.read_task_env_record(cl_tid, ensure_durable=True)
    assert cl_rec is not None
    assert cl_rec.capture != rec1.capture
    assert cl_rec.capture.submitting_runtime_id == ident.runtime_id
    assert cl_rec.capture.captured_present["HF_ENDPOINT"] == "https://submit2.hf.example"
    assert cl_rec.capture.captured_present["WANDB_MODE"] == "online"

    rc_cl_on, out_cl_on, err_cl_on = _invoke_cli(
        ["clone", tid1.value, "--live-progress", "--no-inherit-env", "--no-activate", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
        env=env_submit_2,
    )
    assert rc_cl_on == 0, f"err={err_cl_on} out={out_cl_on}"
    assert "TaskSpec v4" not in err_cl_on
    cl_on_tid = TaskId(_loads_json(out_cl_on)["task_ids"][0])
    cl_on_task = store.reader.read_task(cl_on_tid, ensure_durable=True)
    assert cl_on_task is not None and cl_on_task.live_progress is True
    cl_on_rec = store.reader.read_task_env_record(cl_on_tid, ensure_durable=True)
    assert cl_on_rec is not None and cl_on_rec.capture.is_empty is True

    # 7) group set --no-live-progress flips back to False with source="configured".
    rc_set_off, out_set_off, err_set_off = _invoke_cli(
        ["group", "set", "exp-p1b", "--no-live-progress", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc_set_off == 0, f"err={err_set_off} out={out_set_off}"
    set_off = _loads_json(out_set_off)
    assert set_off["live_progress"] is False
    assert set_off["source"] == "configured"


def test_clone_resamples_env_capture_and_omits_source_dependencies_by_default(
    cli_world: tuple[Path, Path, Path],
) -> None:
    rt_root, proj_dir, shared_root = cli_world
    store = ProjectStore(shared_root, storage=DurableStore(), require_class_a_for_multiwriter=False)

    # Create upstream dependency task and source task depending on it with explicit env & inherit_mode=local.
    rc_dep, out_dep, err_dep = _invoke_cli(
        ["run", "--no-activate", "--json", "--", "echo", "upstream"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc_dep == 0, f"err={err_dep} out={out_dep}"
    dep_tid = TaskId(_loads_json(out_dep)["task_ids"][0])

    env_src = {
        "PATH": "/src/bin:/usr/bin",
        "HF_ENDPOINT": "https://src.hf.example",
        "WANDB_MODE": "offline",
    }
    rc_src, out_src, err_src = _invoke_cli(
        [
            "run",
            "--no-activate",
            "--depends-on",
            dep_tid.value,
            "--inherit-local-env",
            "-e",
            "CUSTOM_VAR=keep-me",
            "--json",
            "--",
            "echo",
            "src-job",
        ],
        runtime_root=rt_root,
        cwd=proj_dir,
        env=env_src,
    )
    assert rc_src == 0, f"err={err_src} out={out_src}"
    src_tid = TaskId(_loads_json(out_src)["task_ids"][0])
    src_task = store.reader.read_task(src_tid, ensure_durable=True)
    assert src_task is not None and src_task.depends_on_task_ids == (dep_tid,)

    # Clone without --depends-on under a different shell env: resamples capture, keeps explicit env & inherit_mode,
    # and defaults depends_on_task_ids to empty ().
    env_clone = {
        "PATH": "/clone/bin:/usr/bin",
        "HF_ENDPOINT": "https://clone.hf.example",
        "WANDB_MODE": "online",
    }
    rc_cl, out_cl, err_cl = _invoke_cli(
        ["clone", src_tid.value, "--no-activate", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
        env=env_clone,
    )
    assert rc_cl == 0, f"err={err_cl} out={out_cl}"
    cl_tid = TaskId(_loads_json(out_cl)["task_ids"][0])
    cl_task = store.reader.read_task(cl_tid, ensure_durable=True)
    assert cl_task is not None
    assert cl_task.depends_on_task_ids == ()
    cl_env_rec = store.reader.read_task_env_record(cl_tid, ensure_durable=True)
    assert cl_env_rec is not None
    assert cl_env_rec.spec.inherit_mode == "local"
    assert dict(cl_env_rec.spec.explicit_env) == {"CUSTOM_VAR": "keep-me"}
    assert cl_env_rec.capture.captured_present["PATH"] == "/clone/bin:/usr/bin"
    assert cl_env_rec.capture.captured_present["HF_ENDPOINT"] == "https://clone.hf.example"
    assert cl_env_rec.capture.captured_present["WANDB_MODE"] == "online"

    # Explicit --depends-on on clone is honored.
    rc_cl2, out_cl2, err_cl2 = _invoke_cli(
        ["clone", src_tid.value, "--depends-on", dep_tid.value, "--no-activate", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
        env=env_clone,
    )
    assert rc_cl2 == 0, f"err={err_cl2} out={out_cl2}"
    cl2_tid = TaskId(_loads_json(out_cl2)["task_ids"][0])
    cl2_task = store.reader.read_task(cl2_tid, ensure_durable=True)
    assert cl2_task is not None and cl2_task.depends_on_task_ids == (dep_tid,)


def test_implicit_project_notice_emitted_before_submission_errors_and_not_duplicated_on_success(
    tmp_path: Path, cli_world: tuple[Path, Path, Path]
) -> None:
    rt_root, proj_dir, _shared_root = cli_world
    sub_dir = proj_dir / "nested" / "work"
    outside_dir = tmp_path / "outside_notice"
    sub_dir.mkdir(parents=True)
    outside_dir.mkdir(parents=True)

    # 1) Manifest parse error after manifest_ancestor discovery STILL emits Project: notice once on stderr.
    bad_manifest = proj_dir / "broken.yaml"
    bad_manifest.write_text("tasks: [not-a-valid-task-entry]\n", encoding="utf-8")
    rc_bad_m, _out_bad_m, err_bad_m = _invoke_cli(
        ["run", "-f", str(bad_manifest), "--no-activate"],
        runtime_root=rt_root,
        cwd=outside_dir,
    )
    assert rc_bad_m != 0
    assert err_bad_m.count(f"Project: {proj_dir} (from manifest directory)") == 1

    # 2) Submission failure (invalid env var) after cwd_ancestor discovery STILL emits Project: notice once on stderr.
    rc_bad_e, _out_bad_e, err_bad_e = _invoke_cli(
        ["run", "-e", "NOT_A_PAIR", "--no-activate", "--", "echo", "hi"],
        runtime_root=rt_root,
        cwd=sub_dir,
    )
    assert rc_bad_e != 0
    assert err_bad_e.count(f"Project: {proj_dir} (from parent directory)") == 1

    # 3) Successful run after cwd_ancestor discovery emits Project: notice ONCE (no duplicate).
    rc_ok, out_ok, err_ok = _invoke_cli(
        ["run", "--no-activate", "--json", "--", "echo", "ok"],
        runtime_root=rt_root,
        cwd=sub_dir,
    )
    assert rc_ok == 0, f"err={err_ok} out={out_ok}"
    assert err_ok.count(f"Project: {proj_dir} (from parent directory)") == 1

    # 4) Clone failure (missing target) and clone success after cwd_ancestor each emit Project: notice ONCE.
    rc_cl_fail, _out_cl_fail, err_cl_fail = _invoke_cli(
        ["clone", "000000000000", "--no-activate"],
        runtime_root=rt_root,
        cwd=sub_dir,
    )
    assert rc_cl_fail != 0
    assert err_cl_fail.count(f"Project: {proj_dir} (from parent directory)") == 1

    tid = _loads_json(out_ok)["task_ids"][0]
    rc_cl_ok, out_cl_ok, err_cl_ok = _invoke_cli(
        ["clone", tid, "--no-activate", "--json"],
        runtime_root=rt_root,
        cwd=sub_dir,
    )
    assert rc_cl_ok == 0, f"err={err_cl_ok} out={out_cl_ok}"
    assert err_cl_ok.count(f"Project: {proj_dir} (from parent directory)") == 1

    # 5) Closed stderr pipe raising BrokenPipeError MUST NOT cause false exit 0 with empty stdout (A-R2-P1-2):
    #    dry-run completes with exit 0 + preview JSON; live run/clone reach disclosure handling and exit nonzero with JSON.
    class _BrokenPipeStderr(io.StringIO):
        def write(self, s: str) -> int:
            raise BrokenPipeError("simulated closed stderr pipe")

    dry_out_bp = io.StringIO()
    rc_bp_dry = entry_cli.main(
        ["run", "--dry-run", "--no-activate", "--json", "--", "echo", "bp-dry"],
        runtime_root=rt_root,
        stdin=io.StringIO(""),
        stdout=dry_out_bp,
        stderr=_BrokenPipeStderr(),
        cwd=sub_dir,
        env={"TERM": "dumb", "NO_COLOR": "1", "QEXP_MACHINE_RUNTIME_ROOT": str(rt_root)},
    )
    assert rc_bp_dry == 0
    assert _loads_json(dry_out_bp.getvalue())["outcome"] == "preview"

    run_out_bp = io.StringIO()
    rc_bp_run = entry_cli.main(
        ["run", "--no-activate", "--json", "--", "echo", "bp-run"],
        runtime_root=rt_root,
        stdin=io.StringIO(""),
        stdout=run_out_bp,
        stderr=_BrokenPipeStderr(),
        cwd=sub_dir,
        env={"TERM": "dumb", "NO_COLOR": "1", "QEXP_MACHINE_RUNTIME_ROOT": str(rt_root)},
    )
    assert rc_bp_run != 0
    assert _loads_json(run_out_bp.getvalue())["outcome"] == "rejected"

    clone_out_bp = io.StringIO()
    rc_bp_clone = entry_cli.main(
        ["clone", tid, "--no-activate", "--json"],
        runtime_root=rt_root,
        stdin=io.StringIO(""),
        stdout=clone_out_bp,
        stderr=_BrokenPipeStderr(),
        cwd=sub_dir,
        env={"TERM": "dumb", "NO_COLOR": "1", "QEXP_MACHINE_RUNTIME_ROOT": str(rt_root)},
    )
    assert rc_bp_clone != 0
    assert _loads_json(clone_out_bp.getvalue())["outcome"] == "rejected"

    # 6) Real OS closed stderr pipe in a subprocess (A-R3-P1-1): advisory Project: stderr notice must not
    #    leave buffered bytes that cause Python shutdown to exit 120 on dry-run or read-only commands,
    #    while live submission must still fail closed on mandatory disclosure with nonzero exit + rejected JSON.
    sub_env = {k: v for k, v in os.environ.items() if not k.startswith("QEXP_")}
    sub_env.update(
        {
            "TERM": "dumb",
            "NO_COLOR": "1",
            "QEXP_MACHINE_RUNTIME_ROOT": str(rt_root),
            "PYTHONPATH": str(Path(__file__).resolve().parents[4] / "src"),
        }
    )

    _sub_bootstrap = (
        "import sys; "
        "from qqtools.plugins.qexp.machine import MachinePaths; "
        "from qqtools.plugins.qexp.entry import cli as entry_cli; "
        "_orig = MachinePaths.resolve; "
        "MachinePaths.resolve = classmethod(lambda cls, root=None, *, env=None, "
        "allow_volatile_for_test=False, mountinfo_text=None: "
        "_orig(root, env=env, allow_volatile_for_test=True, mountinfo_text=mountinfo_text)); "
        "raise SystemExit(entry_cli.main(sys.argv[1:]))"
    )

    def _run_with_closed_os_stderr(cli_args: list[str]) -> subprocess.CompletedProcess[str]:
        r_fd, w_fd = os.pipe()
        os.close(r_fd)
        try:
            return subprocess.run(
                [sys.executable, "-c", _sub_bootstrap, *cli_args],
                cwd=str(sub_dir),
                env=sub_env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=w_fd,
                text=True,
                timeout=30,
                check=False,
            )
        finally:
            os.close(w_fd)

    proc_dry = _run_with_closed_os_stderr(["run", "--dry-run", "--no-activate", "--json", "--", "echo", "os-bp-dry"])
    assert proc_dry.returncode == 0, f"expected exit 0, got {proc_dry.returncode}, stdout={proc_dry.stdout!r}"
    assert _loads_json(proc_dry.stdout)["outcome"] == "preview"

    proc_ps = _run_with_closed_os_stderr(["ps", "--json"])
    assert proc_ps.returncode == 0, f"expected exit 0, got {proc_ps.returncode}, stdout={proc_ps.stdout!r}"
    assert isinstance(_loads_json(proc_ps.stdout), dict)

    proc_live = _run_with_closed_os_stderr(["run", "--no-activate", "--json", "--", "echo", "os-bp-live"])
    assert proc_live.returncode != 0
    assert _loads_json(proc_live.stdout)["outcome"] == "rejected"

    # 7) write_advisory_stderr preserves custom stream wrappers (e.g. gzip-backed TextIOWrapper)
    #    and honors configured ASCII error handlers like backslashreplace (A-R4-P1-1).
    import gzip

    gz_path = tmp_path / "advisory.txt.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as gz_stream:
        dispatch.write_advisory_stderr(gz_stream, "Project: /tmp/proj (from parent directory)")
    with gzip.open(gz_path, "rt", encoding="utf-8") as gz_read:
        assert gz_read.read() == "Project: /tmp/proj (from parent directory)\n"

    ascii_buf = io.BytesIO()
    ascii_stream = io.TextIOWrapper(ascii_buf, encoding="ascii", errors="backslashreplace")
    dispatch.write_advisory_stderr(ascii_stream, "Project: /tmp/项目")
    assert ascii_buf.getvalue() == b"Project: /tmp/\\u9879\\u76ee\n"

    # Also prove the direct sys.stderr FileIO path honors encoding + backslashreplace.
    r_enc, w_enc = os.pipe()
    orig_stderr = sys.stderr
    try:
        pipe_stderr = io.TextIOWrapper(
            io.BufferedWriter(io.FileIO(w_enc, "wb", closefd=False)),
            encoding="ascii",
            errors="backslashreplace",
        )
        sys.stderr = pipe_stderr
        dispatch.write_advisory_stderr(sys.stderr, "Project: /tmp/项目")
        os.close(w_enc)
        w_enc = -1
        assert os.read(r_enc, 4096) == b"Project: /tmp/\\u9879\\u76ee\n"
    finally:
        sys.stderr = orig_stderr
        os.close(r_enc)
        if w_enc >= 0:
            os.close(w_enc)

    # 8) Stateful BOM encodings (utf-16, utf-8-sig) preserve incremental encoder state with no duplicate BOM (A-R5-P2-1).
    for bom_enc in ("utf-16", "utf-8-sig"):
        bom_env = {**sub_env, "PYTHONIOENCODING": bom_enc}
        bom_script = (
            "import sys; "
            "from qqtools.plugins.qexp.app.cli.dispatch import write_advisory_stderr; "
            "sys.stderr.write('prior\\n'); sys.stderr.flush(); "
            "write_advisory_stderr(sys.stderr, 'Project: /tmp/demo')"
        )
        proc_bom = subprocess.run(
            [sys.executable, "-c", bom_script],
            env=bom_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
            check=False,
        )
        assert proc_bom.returncode == 0
        decoded_err = proc_bom.stderr.decode(bom_enc)
        assert decoded_err == "prior\nProject: /tmp/demo\n"
        assert "\ufeff" not in decoded_err

    # 9) Disconnected Unix socketpair stderr AND mid-write pipe-close race both exit 0 without exit-120 (A-R6-P1-1).
    race_and_sock_script = "\n".join(
        [
            "import os, socket, sys",
            "from qqtools.plugins.qexp.machine import MachinePaths",
            "from qqtools.plugins.qexp.app.cli import dispatch, handlers_everyday",
            "from qqtools.plugins.qexp.entry import cli as entry_cli",
            "_orig = MachinePaths.resolve",
            "MachinePaths.resolve = classmethod(",
            "    lambda cls, root=None, *, env=None, allow_volatile_for_test=False, mountinfo_text=None: "
            "_orig(root, env=env, allow_volatile_for_test=True, mountinfo_text=mountinfo_text)",
            ")",
            "mode = sys.argv[1]",
            "if mode == 'socket':",
            "    a, b = socket.socketpair()",
            "    os.dup2(b.fileno(), 2)",
            "    b.close()",
            "    a.close()",
            "elif mode == 'race':",
            "    r, w = os.pipe()",
            "    os.dup2(w, 2)",
            "    os.close(w)",
            "    _orig_adv = dispatch.write_advisory_stderr",
            "    def _race_adv(stream, text):",
            "        os.close(r)",
            "        return _orig_adv(stream, text)",
            "    dispatch.write_advisory_stderr = _race_adv",
            "    handlers_everyday.write_advisory_stderr = _race_adv",
            "raise SystemExit(entry_cli.main(sys.argv[2:]))",
        ]
    )
    proc_sock = subprocess.run(
        [sys.executable, "-c", race_and_sock_script, "socket", "ps", "--json"],
        cwd=str(sub_dir),
        env=sub_env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc_sock.returncode == 0, f"socket ps exited {proc_sock.returncode}, stdout={proc_sock.stdout!r}"
    assert isinstance(_loads_json(proc_sock.stdout), dict)

    proc_race = subprocess.run(
        [
            sys.executable,
            "-c",
            race_and_sock_script,
            "race",
            "run",
            "--dry-run",
            "--no-activate",
            "--json",
            "--",
            "echo",
            "race-dry",
        ],
        cwd=str(sub_dir),
        env=sub_env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc_race.returncode == 0, f"race dry-run exited {proc_race.returncode}, stdout={proc_race.stdout!r}"
    assert _loads_json(proc_race.stdout)["outcome"] == "preview"
