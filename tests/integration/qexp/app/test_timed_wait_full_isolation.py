"""Integration tests for full-path timed-wait process isolation under one monotonic deadline (W2-E / B-2 full)."""

from __future__ import annotations

import io
import json
import os
import sys
import textwrap
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, project
from qqtools.plugins.qexp.app.cli import dispatch as _dispatch  # noqa: F401
from qqtools.plugins.qexp.app.cli import handlers_everyday as _h
from qqtools.plugins.qexp.app.cli.dispatch import CliRuntimeContext, dispatch_cli
from qqtools.plugins.qexp.app.commands import init_agent_runtime, init_project, register_project
from qqtools.plugins.qexp.app.commands import wait_logs as _wl
from qqtools.plugins.qexp.app.commands.models import (
    AmbiguousTargetError,
    OperationalError,
    ProjectResolution,
    RemediationStep,
    TargetCandidate,
    UsageError,
    WaitResult,
)
from qqtools.plugins.qexp.isolation import OneShotIsolatedPort, run_isolated_readonly_json
from qqtools.plugins.qexp.machine import MachinePaths
from qqtools.plugins.qexp.project import (
    CommitClaimRequest,
    CommitTerminalRequest,
    MountQualificationRecord,
    ProjectStore,
    SubmissionItemInput,
    SubmissionRequest,
)
from qqtools.plugins.qexp.project.config import REQUIRED_CLASS_A_CHECKS
from qqtools.plugins.qexp.projections.observation import ObservationIndex
from qqtools.plugins.qexp.projections.sink import ProjectionSinkImpl
from qqtools.plugins.qexp.storage import DurableStore

_REPO_SRC = str(Path(__file__).resolve().parents[5] / "src")
_TID_EXACT = kernel.TaskId("nt6prjsa14j5")


def _invoke_cli(
    argv: list[str],
    *,
    runtime_root: Path,
    cwd: Path,
    env: dict[str, str] | None = None,
    stdin_text: str = "",
) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    base_env = dict(os.environ)
    base_env["PYTHONPATH"] = f"{_REPO_SRC}:{base_env['PYTHONPATH']}" if base_env.get("PYTHONPATH") else _REPO_SRC
    if env:
        base_env.update(env)
    rc = dispatch_cli(
        argv,
        runtime_root=runtime_root,
        stdin=io.StringIO(stdin_text),
        stdout=out,
        stderr=err,
        cwd=cwd,
        env=base_env,
    )
    return rc, out.getvalue(), err.getvalue()


def _init_project_and_machine(tmp_path: Path) -> tuple[Path, Path, Path, kernel.ProjectId]:
    rt_root = tmp_path / "rt"
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir(parents=True, exist_ok=True)
    init_agent_runtime(rt_root, machine_name="node-a", agent_mode="on_demand", allow_volatile_for_test=True)
    res = init_project(proj_dir, machine_name="node-a")
    register_project(rt_root, res.shared_root, enabled=True, machine_name="node-a", allow_volatile_for_test=True)
    actor = kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=kernel.MachineName("node-a"))
    cert = MountQualificationRecord(
        qualified=True,
        qualification_mode="two_endpoint",
        class_a_qualified=True,
        canonical_shared_root=str(res.shared_root),
        qualified_at="2026-12-22T00:00:00Z",
        endpoints=("node-a", "node-b"),
        report_digest=kernel.Digest("a" * 64),
        checks={name: True for name in REQUIRED_CLASS_A_CHECKS},
    )
    ProjectStore(res.shared_root, storage=DurableStore()).write_mount_qualification(cert, actor=actor)
    return rt_root, proj_dir, res.shared_root, res.project_id


def _seed_terminal_task(
    shared_root: Path,
    *,
    task_id: kernel.TaskId,
    name: str = "demo-task",
    phase: str = "succeeded",
) -> kernel.TaskId:
    now = datetime.now(timezone.utc)
    durable = DurableStore()
    store = ProjectStore(shared_root, storage=durable, require_class_a_for_multiwriter=False)
    machine = kernel.MachineName("node-a")
    cli_actor = kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=machine)
    existing_reg = store.reader.read_machine_registration(machine, ensure_durable=False)
    if existing_reg is not None:
        rt_id = existing_reg.runtime_id
        reg_gen = existing_reg.registration_generation
    else:
        rt_id = kernel.RuntimeId("d" * 64)
        reg_gen = kernel.Incarnation("b" * 32)
    agent_actor = kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.LIVE_AGENT,
        machine_name=machine,
        runtime_id=rt_id,
        executor_epoch=kernel.Epoch(1),
        registration_generation=reg_gen,
    )
    if existing_reg is None:
        store.register_machine(
            project.RegisterMachineRequest(
                machine_name=machine,
                runtime_id=rt_id,
                shared_root=shared_root,
                host_id=kernel.HostId("host-node-a"),
                registration_generation=reg_gen,
                now_utc=now,
            ),
            actor=agent_actor,
        )
    item = SubmissionItemInput(
        task_id=task_id,
        name=name,
        command=("python3", "-c", "print('ok')"),
        working_directory=str(shared_root.parent),
        requested_gpus=1,
        placement=kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(machine,)),
    )
    prep = store.prepare_submission(
        SubmissionRequest(
            items=(item,),
            idempotency_key=f"idem-{task_id.value}",
            operation_id=kernel.OperationId(f"op-{task_id.value}"),
        ),
        actor=cli_actor,
        updated_at=now,
    )
    res = store.continue_submission(
        prep.operation_id,
        kernel.ExpectedRevision(prep.prepared_rev),
        actor=cli_actor,
        updated_at=now,
    )
    assert res.status == "committed", res
    sink = ProjectionSinkImpl(store, default_actor=cli_actor, storage=durable, locks=store.locks)
    sink.on_committed_events(res.events)

    if phase == "succeeded":
        task = store.reader.read_task(task_id, ensure_durable=True)
        assert task is not None and task.rev is not None
        clk = kernel.ClockObservation(
            observation_id=f"clk-{task_id.value}",
            provider=kernel.ClockProviderKind.CHRONY,
            observed_at=now + timedelta(seconds=1),
            monotonic_observed_at=10.0,
            boot_id=kernel.BootId("12345678-1234-5678-1234-567812345678"),
            lower_error_seconds=-0.002,
            upper_error_seconds=0.002,
            max_drift_rate=1e-6,
            provider_margin_seconds=0.001,
        )
        claim = store.commit_claim(
            CommitClaimRequest(
                task_id=task_id,
                tx_id=kernel.TxId(f"tx-claim-{task_id.value}"),
                machine_name=machine,
                acquisition_id=kernel.AcquisitionId(f"acq-{task_id.value}"),
                assigned_gpus=(0,),
                authority_mode=kernel.AuthorityMode.BOUNDED_LEASE,
                clock_observation=clk,
                lease_ttl_seconds=600.0,
                updated_at=now + timedelta(seconds=1),
                expected_task_rev=kernel.ExpectedRevision(task.rev),
            ),
            actor=agent_actor,
        )
        assert claim.status == "committed" and claim.active_claim is not None, claim
        term = store.commit_terminal(
            CommitTerminalRequest(
                task_id=task_id,
                attempt_id=claim.active_claim.attempt_id,
                fencing_token=claim.active_claim.fencing_token,
                terminal_phase="succeeded",
                tx_id=kernel.TxId(f"tx-term-{task_id.value}"),
                completed_at=now + timedelta(seconds=2),
                exit_code=0,
                reason="done_succeeded",
            ),
            actor=agent_actor,
        )
        assert term.status == "committed", term

    obs_idx = ObservationIndex(store.layout, storage=durable, locks=store.locks, project_store=store)
    for shard in range(16):
        obs_idx.rebuild_shard(f"{shard:02x}", actor=cli_actor, updated_at=now + timedelta(seconds=2))
    return task_id


def _write_sitecustomize(tmp_path: Path, hook_code: str) -> dict[str, str]:
    hook_dir = tmp_path / "hook_pkg"
    hook_dir.mkdir(parents=True, exist_ok=True)
    (hook_dir / "sitecustomize.py").write_text(textwrap.dedent(hook_code), encoding="utf-8")
    existing = os.environ.get("PYTHONPATH", "")
    py_path = f"{hook_dir}:{_REPO_SRC}" + (f":{existing}" if existing else "")
    return {"PYTHONPATH": py_path}


# ---------------------------------------------------------------------------
# 1. Real subprocess helper: timeout, late reply discard, zero zombie leak
# ---------------------------------------------------------------------------


def _count_open_fds() -> int:
    try:
        return len(os.listdir("/proc/self/fd"))
    except OSError:
        return 0


def test_run_isolated_readonly_json_times_out_and_reaps_cleanly() -> None:
    OneShotIsolatedPort.reap_all_pending(budget_seconds=0.5)
    script = "import socket, sys, time; s = socket.socket(fileno=int(sys.argv[1])); time.sleep(5.0); s.close()"
    fds_before = _count_open_fds()
    for _ in range(3):
        t0 = time.monotonic()
        res, timed_out, detail = run_isolated_readonly_json(
            (sys.executable, "-c", script),
            {"hello": "world"},
            timeout_seconds=0.3,
        )
        elapsed = time.monotonic() - t0
        assert res is None
        assert timed_out is True
        assert detail is not None
        assert elapsed < 1.5, f"expected bounded timeout, got {elapsed:.3f}s"
    time.sleep(0.05)
    OneShotIsolatedPort.reap_all_pending(budget_seconds=0.3)
    assert OneShotIsolatedPort.deferred_unreaped_children() == ()
    fds_after = _count_open_fds()
    assert fds_after <= fds_before + 1, f"FD leak detected: before={fds_before}, after={fds_after}"


def test_run_isolated_readonly_json_deadline_boundary_discards_ready_late_frame() -> None:
    # Return a valid frame right after deadline_mono passes so we test post-recv/post-decode discard.
    script = textwrap.dedent(
        """
        import socket, sys, time
        from qqtools.plugins.qexp.isolation.codec import FRAME_FLAG_RESPONSE, FrameReader, FrameWriter
        from qqtools.plugins.qexp.storage.codec import StrictJsonCodec

        sock = socket.socket(fileno=int(sys.argv[1]))
        reader = FrameReader(max_frame_bytes=65536)
        frames = []
        while not frames:
            chunk = sock.recv(65536)
            if not chunk:
                sys.exit(2)
            frames.extend(reader.feed(chunk))
        time.sleep(0.35)
        codec = StrictJsonCodec(max_depth=32)
        payload = codec.encode_canonical_bytes({"status": "ok", "late": True}, max_bytes=65536, record_type="setup_res")
        writer = FrameWriter()
        writer.enqueue(FRAME_FLAG_RESPONSE, payload, max_frame_bytes=65536)
        while writer.has_pending_bytes:
            writer.flush(sock)
        sock.close()
        """
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{_REPO_SRC}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else _REPO_SRC
    deadline = time.monotonic() + 0.2
    res, timed_out, _detail = run_isolated_readonly_json(
        (sys.executable, "-c", script),
        {"probe": 1},
        deadline_mono=deadline,
        env=env,
    )
    assert res is None
    assert timed_out is True
    # Already-expired deadline must return immediately without spawning.
    t0 = time.monotonic()
    res2, timed_out2, _detail2 = run_isolated_readonly_json(
        (sys.executable, "-c", "raise SystemExit(99)"),
        {"probe": 2},
        deadline_mono=time.monotonic() - 0.01,
        env=env,
    )
    assert res2 is None and timed_out2 is True
    assert time.monotonic() - t0 < 0.05
    OneShotIsolatedPort.reap_all_pending(budget_seconds=0.3)
    assert OneShotIsolatedPort.deferred_unreaped_children() == ()


def test_run_isolated_readonly_json_malformed_response_no_fd_leak() -> None:
    script = (
        "import socket, sys; "
        "s = socket.socket(fileno=int(sys.argv[1])); "
        "s.recv(4096); "
        "s.sendall(b'not-a-valid-frame'); "
        "s.close()"
    )
    fds_before = _count_open_fds()
    for _ in range(3):
        res, timed_out, detail = run_isolated_readonly_json(
            (sys.executable, "-c", script),
            {"x": 1},
            timeout_seconds=2.0,
        )
        assert res is None and timed_out is False and detail is not None
    assert _count_open_fds() <= fds_before + 1


# ---------------------------------------------------------------------------
# 2. Invalid / blank --timeout fails immediately before any FS I/O
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_timeout", ["", "   ", "0", "0s", "-1", "inf", "nan", "1e309"])
def test_timed_wait_rejects_invalid_timeout_before_project_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_timeout: str
) -> None:
    rt_root = tmp_path / "rt"
    cwd = tmp_path / "nowhere"
    cwd.mkdir()

    def _boom(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("must not touch shared/runtime filesystem for invalid --timeout")

    monkeypatch.setattr(_h, "run_timed_wait_setup_isolated", _boom)
    monkeypatch.setattr(_h, "resolve_project_ctx", _boom)
    monkeypatch.setattr(_h, "resolve_runtime_root", _boom)
    rc, out, _err = _invoke_cli(
        ["wait", _TID_EXACT.value, "--timeout", bad_timeout, "--json"],
        runtime_root=rt_root,
        cwd=cwd,
    )
    assert rc == 2
    payload = json.loads(out)
    assert payload["error"]["code"] in {"invalid_duration", "invalid_timeout"}


# ---------------------------------------------------------------------------
# 3. Blocked project discovery / schema / identity / prefix / phase expansion
# ---------------------------------------------------------------------------


def _marker_hook(marker: Path, target_import: str, attr: str, sleep_s: float = 8.0) -> str:
    return f"""
        import json, os, time
        from {target_import} import {attr} as _orig_val
        import {target_import} as _mod
        def _blocked(*_a, **_kw):
            with open({str(marker)!r}, "w", encoding="utf-8") as fh:
                json.dump({{"pid": os.getpid(), "hook": "{attr}"}}, fh)
            time.sleep({sleep_s})
        _mod.{attr} = _blocked
    """


def test_timed_wait_honors_timeout_when_project_discovery_blocks(tmp_path: Path) -> None:
    rt_root, proj_dir, _shared_root, _pid = _init_project_and_machine(tmp_path)
    marker = tmp_path / "marker_discover.json"
    hook_env = _write_sitecustomize(
        tmp_path,
        _marker_hook(marker, "qqtools.plugins.qexp.app.commands.context", "_discover_ancestor_project"),
    )
    t0 = time.monotonic()
    rc, out, _err = _invoke_cli(
        ["wait", _TID_EXACT.value, "--timeout", "2.5", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
        env=hook_env,
    )
    elapsed = time.monotonic() - t0
    assert rc == 4, f"expected wait timeout exit 4, got {rc} out={out}"
    assert elapsed < 5.0, f"project discovery ignored --timeout: {elapsed:.3f}s"
    assert marker.is_file(), "blocked hook was not actually entered in child process"
    info = json.loads(marker.read_text(encoding="utf-8"))
    assert info["pid"] != os.getpid()
    parsed = json.loads(out)
    assert parsed["timed_out"] is True
    assert parsed["phase"] == "timeout"


def test_timed_wait_honors_timeout_when_schema_validation_blocks(tmp_path: Path) -> None:
    rt_root, proj_dir, _shared_root, _pid = _init_project_and_machine(tmp_path)
    marker = tmp_path / "marker_schema.json"
    hook_env = _write_sitecustomize(
        tmp_path,
        _marker_hook(marker, "qqtools.plugins.qexp.app.commands.context", "validate_project_schema"),
    )
    t0 = time.monotonic()
    rc, out, _err = _invoke_cli(
        ["-p", str(proj_dir), "wait", _TID_EXACT.value, "--timeout", "2.5", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
        env=hook_env,
    )
    elapsed = time.monotonic() - t0
    assert rc == 4, f"expected wait timeout exit 4, got {rc} out={out}"
    assert elapsed < 5.0, f"schema validation ignored --timeout: {elapsed:.3f}s"
    assert marker.is_file(), "blocked schema hook was not entered"
    assert json.loads(marker.read_text(encoding="utf-8"))["pid"] != os.getpid()
    assert json.loads(out)["timed_out"] is True


def test_timed_wait_honors_timeout_when_identity_read_blocks(tmp_path: Path) -> None:
    rt_root, proj_dir, _shared_root, _pid = _init_project_and_machine(tmp_path)
    marker = tmp_path / "marker_identity.json"
    hook_env = _write_sitecustomize(
        tmp_path,
        _marker_hook(marker, "qqtools.plugins.qexp.app.commands.context", "read_project_identity"),
    )
    t0 = time.monotonic()
    rc, out, _err = _invoke_cli(
        ["-p", str(proj_dir), "wait", _TID_EXACT.value, "--timeout", "2.5", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
        env=hook_env,
    )
    elapsed = time.monotonic() - t0
    assert rc == 4, f"expected wait timeout exit 4, got {rc} out={out}"
    assert elapsed < 5.0, f"identity read ignored --timeout: {elapsed:.3f}s"
    assert marker.is_file(), "blocked identity hook was not entered"
    assert json.loads(marker.read_text(encoding="utf-8"))["pid"] != os.getpid()
    assert json.loads(out)["timed_out"] is True


def test_timed_wait_honors_timeout_when_prefix_lookup_blocks(tmp_path: Path) -> None:
    rt_root, proj_dir, _shared_root, _pid = _init_project_and_machine(tmp_path)
    marker = tmp_path / "marker_prefix.json"
    hook_env = _write_sitecustomize(
        tmp_path,
        f"""
        import json, os, time
        from qqtools.plugins.qexp.projections.observation import ObservationQueryStore
        def _slow_lookup(self, *_a, **_kw):
            with open({str(marker)!r}, "w", encoding="utf-8") as fh:
                json.dump({{"pid": os.getpid(), "hook": "lookup_id_prefix"}}, fh)
            time.sleep(8.0)
        ObservationQueryStore.lookup_id_prefix = _slow_lookup
        """,
    )
    t0 = time.monotonic()
    rc, out, _err = _invoke_cli(
        ["-p", str(proj_dir), "wait", "demo-prefix", "--timeout", "2.5", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
        env=hook_env,
    )
    elapsed = time.monotonic() - t0
    assert rc == 4, f"expected wait timeout exit 4, got {rc} out={out}"
    assert elapsed < 5.0, f"prefix lookup ignored --timeout: {elapsed:.3f}s"
    assert marker.is_file(), "blocked prefix hook was not entered"
    assert json.loads(marker.read_text(encoding="utf-8"))["pid"] != os.getpid()
    assert json.loads(out)["timed_out"] is True


def test_timed_wait_honors_timeout_when_phase_expansion_blocks(tmp_path: Path) -> None:
    rt_root, proj_dir, _shared_root, _pid = _init_project_and_machine(tmp_path)
    marker = tmp_path / "marker_phase.json"
    hook_env = _write_sitecustomize(
        tmp_path,
        _marker_hook(marker, "qqtools.plugins.qexp.app.commands.task_ops", "collect_frozen_targets"),
    )
    t0 = time.monotonic()
    rc, out, _err = _invoke_cli(
        ["-p", str(proj_dir), "wait", "@queued", "--timeout", "2.5", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
        env=hook_env,
    )
    elapsed = time.monotonic() - t0
    assert rc == 4, f"expected wait timeout exit 4, got {rc} out={out}"
    assert elapsed < 5.0, f"phase expansion ignored --timeout: {elapsed:.3f}s"
    assert marker.is_file(), "blocked phase hook was not entered"
    assert json.loads(marker.read_text(encoding="utf-8"))["pid"] != os.getpid()
    assert json.loads(out)["timed_out"] is True


# ---------------------------------------------------------------------------
# 4. Shared single deadline across slow setup + polling
# ---------------------------------------------------------------------------


def test_timed_wait_shares_single_deadline_across_setup_and_polling(tmp_path: Path) -> None:
    rt_root, proj_dir, shared_root, _pid = _init_project_and_machine(tmp_path)
    tid = _seed_terminal_task(
        shared_root,
        task_id=kernel.TaskId("nt6prjsa14j5"),
        name="slow-setup-task",
        phase="queued",
    )
    hook_env = _write_sitecustomize(
        tmp_path,
        """
        import time
        from qqtools.plugins.qexp.app.commands import context as _ctx
        _orig = _ctx.validate_project_schema
        def _delay_schema(*a, **kw):
            time.sleep(0.55)
            return _orig(*a, **kw)
        _ctx.validate_project_schema = _delay_schema
        """,
    )
    t0 = time.monotonic()
    rc, out, _err = _invoke_cli(
        ["-p", str(proj_dir), "wait", tid.value, "--timeout", "1.0", "--interval", "0.1", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
        env=hook_env,
    )
    elapsed = time.monotonic() - t0
    assert rc == 4, f"expected exit 4, got {rc} out={out}"
    assert elapsed < 2.2, f"setup + polling exceeded shared deadline: {elapsed:.3f}s"
    parsed = json.loads(out)
    assert parsed["timed_out"] is True


# ---------------------------------------------------------------------------
# 5. Normal timed wait still succeeds (exact ID, prefix, name, multi-target, JSON)
# ---------------------------------------------------------------------------


def test_normal_timed_wait_exact_id_prefix_name_and_multi_target_succeed_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt_root, proj_dir, shared_root, _pid = _init_project_and_machine(tmp_path)
    t1 = _seed_terminal_task(shared_root, task_id=kernel.TaskId("aa1111111111"), name="ok-one", phase="succeeded")
    t2 = _seed_terminal_task(shared_root, task_id=kernel.TaskId("bb2222222222"), name="ok-two", phase="succeeded")
    orig_resolve = MachinePaths.resolve

    def _resolve_volatile_parent(
        cls: type[MachinePaths],
        runtime_root: Path | str,
        *,
        env: Any = None,
        allow_volatile_for_test: bool = False,
        mountinfo_text: str | None = None,
    ) -> MachinePaths:
        return orig_resolve(runtime_root, env=env, allow_volatile_for_test=True, mountinfo_text=mountinfo_text)

    monkeypatch.setattr(MachinePaths, "resolve", classmethod(_resolve_volatile_parent))
    hook_env = _write_sitecustomize(
        tmp_path,
        """
        from qqtools.plugins.qexp.machine import MachinePaths
        _orig = MachinePaths.resolve
        def _resolve_volatile(cls, runtime_root, *, env=None, allow_volatile_for_test=False, mountinfo_text=None):
            return _orig.__func__(cls, runtime_root, env=env, allow_volatile_for_test=True, mountinfo_text=mountinfo_text)
        MachinePaths.resolve = classmethod(_resolve_volatile)
        """,
    )

    rc1, out1, err1 = _invoke_cli(
        ["-p", str(proj_dir), "wait", t1.value, "--timeout", "10", "--interval", "0.1", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
        env=hook_env,
    )
    assert rc1 == 0, f"expected 0, got {rc1} out={out1} err={err1}"
    p1 = json.loads(out1)
    assert p1["task_id"] == t1.value
    assert p1["phase"] == "succeeded"
    assert p1["terminal"] is True
    assert p1["timed_out"] is False

    rc_pref, out_pref, err_pref = _invoke_cli(
        ["-p", str(proj_dir), "wait", "aa1111", "--timeout", "10", "--interval", "0.1", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
        env=hook_env,
    )
    assert rc_pref == 0, f"expected 0, got {rc_pref} out={out_pref} err={err_pref}"
    assert json.loads(out_pref)["task_id"] == t1.value

    rc_name, out_name, err_name = _invoke_cli(
        ["-p", str(proj_dir), "wait", "ok-two", "--timeout", "10", "--interval", "0.1", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
        env=hook_env,
    )
    assert rc_name == 0, f"expected 0, got {rc_name} out={out_name} err={err_name}"
    assert json.loads(out_name)["task_id"] == t2.value

    rc2, out2, err2 = _invoke_cli(
        ["-p", str(proj_dir), "wait", t1.value, t2.value, "--timeout", "10", "--interval", "0.1", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
        env=hook_env,
    )
    assert rc2 == 0, f"expected 0, got {rc2} out={out2} err={err2}"
    p2 = json.loads(out2)
    assert p2["all_terminal"] is True
    assert p2["timed_out"] is False
    assert p2["succeeded_count"] == 2


def test_timed_wait_ambiguous_target_returns_candidates_to_cli_without_child_stdin(tmp_path: Path) -> None:
    rt_root, proj_dir, shared_root, _pid = _init_project_and_machine(tmp_path)
    _seed_terminal_task(shared_root, task_id=kernel.TaskId("cc1111111111"), name="dup-name", phase="succeeded")
    _seed_terminal_task(shared_root, task_id=kernel.TaskId("cc2222222222"), name="dup-name", phase="succeeded")

    rc, out, err = _invoke_cli(
        ["-p", str(proj_dir), "wait", "cc", "--no-input", "--timeout", "10", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc != 0
    payload = json.loads(out)
    assert payload["error"]["code"] == "ambiguous_target", f"unexpected error: {payload} err={err}"
    assert len(payload["error"]["details"]["candidates"]) == 2
    assert payload["error"]["remediation"], "expected remediation preserved from setup child"


def test_timed_wait_propagates_exact_deadline_mono_to_polling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proj = ProjectResolution(
        shared_root=tmp_path / "proj" / ".qexp",
        project_root=tmp_path / "proj",
        project_id=kernel.ProjectId("proj-dl"),
        source="cli",
        machine_name=kernel.MachineName("node-a"),
    )
    seen_setup_dl: list[float] = []
    seen_poll_dl: list[tuple[float | None, float | None]] = []

    def _fake_setup(**kw: Any) -> _wl.TimedWaitSetupResult:
        seen_setup_dl.append(float(kw["deadline_mono"]))
        return _wl.TimedWaitSetupResult(status="ok", project=proj, targets=(_TID_EXACT.value,))

    def _fake_wait_for_task(tid: str, **kw: Any) -> WaitResult:
        from qqtools.plugins.qexp.projections.coverage.vector import CoverageEnvelope, CoverageState

        seen_poll_dl.append((kw.get("deadline_mono"), kw.get("started_mono")))
        cov = CoverageEnvelope(state=CoverageState.VERIFIED, verdict=kernel.ProofVerdict.VERIFIED)
        return WaitResult(tid, True, "succeeded", 0.01, False, coverage=cov)

    monkeypatch.setattr(_h, "run_timed_wait_setup_isolated", _fake_setup)
    monkeypatch.setattr(_h, "wait_for_task", _fake_wait_for_task)
    monkeypatch.setattr(_h, "make_query_facade", lambda *_a, **_kw: object())

    import argparse

    ctx = CliRuntimeContext(
        runtime_root=tmp_path / "rt",
        expected_machine=None,
        project_arg=str(tmp_path / "proj"),
        output_format="json",
        details=False,
        quiet=False,
        yes=True,
        no_input=True,
        color=False,
        unicode=False,
        terminal_width=100,
        is_tty=False,
        stdin=io.StringIO(),
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        cwd=tmp_path,
        env={},
    )
    out = _h._porcelain_wait(
        argparse.Namespace(targets=[_TID_EXACT.value], group=None, timeout="5", interval="0.1", mode="all"), ctx
    )
    assert out.exit_code == 0
    assert len(seen_setup_dl) == 1 and len(seen_poll_dl) == 1
    assert seen_poll_dl[0][0] == seen_setup_dl[0]
    assert seen_poll_dl[0][1] is not None and seen_poll_dl[0][1] < seen_setup_dl[0]


def test_timed_wait_interactive_picker_times_out_within_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r_fd, w_fd = os.pipe()
    try:
        in_stream = os.fdopen(r_fd, "r", encoding="utf-8")
        err_stream = io.StringIO()
        monkeypatch.setattr(os, "isatty", lambda _fd: True)
        ctx = CliRuntimeContext(
            runtime_root=tmp_path / "rt",
            expected_machine=None,
            project_arg=None,
            output_format="human",
            details=False,
            quiet=False,
            yes=False,
            no_input=False,
            color=False,
            unicode=False,
            terminal_width=100,
            is_tty=True,
            stdin=in_stream,
            stdout=io.StringIO(),
            stderr=err_stream,
            cwd=tmp_path,
            env={},
        )
        amb = AmbiguousTargetError(
            "cc",
            (
                TargetCandidate(kernel.TaskId("cc1111111111"), "a", "queued", None, "2026-01-01T00:00:00Z"),
                TargetCandidate(kernel.TaskId("cc2222222222"), "b", "queued", None, "2026-01-01T00:00:00Z"),
            ),
            remediation=(RemediationStep("Pass full ID"),),
        )
        t0 = time.monotonic()
        picked = _h._pick_ambiguous_target_with_deadline(amb, ctx=ctx, deadline_mono=t0 + 0.15)
        elapsed = time.monotonic() - t0
        assert picked is None
        assert elapsed < 0.8
        in_stream.close()
    finally:
        os.close(w_fd)


def test_timed_wait_error_roundtrip_preserves_not_found_and_coverage_unverified() -> None:
    for err in (
        OperationalError(
            "missing task",
            code="task_not_found",
            reason=kernel.ReasonRef("task", "not_found"),
            remediation=(RemediationStep("Check tasks", "qexp ps"),),
            details={"selector": "missing-x", "nested": {"k": [1, 2, 3]}},
        ),
        OperationalError(
            "unverified",
            code="coverage_unverified",
            reason=kernel.ReasonRef("coverage", "incomplete"),
            details={"coverage_state": "incomplete"},
        ),
    ):
        err.exit_code = 6 if err.code == "coverage_unverified" else 1
        wire = _wl._serialize_setup_error(err)
        with pytest.raises(OperationalError) as exc_info:
            _wl._raise_setup_error(wire)
        got = exc_info.value
        assert got.code == err.code
        assert got.reason == err.reason
        assert got.exit_code == err.exit_code
        assert got.details == err.details
        assert got.remediation == err.remediation


def test_timed_wait_missing_multi_target_prefix_does_not_hit_coerce_task_id(tmp_path: Path) -> None:
    rt_root, proj_dir, _shared_root, _pid = _init_project_and_machine(tmp_path)
    rc, out, _err = _invoke_cli(
        ["-p", str(proj_dir), "wait", "missing-a", "missing-b", "--timeout", "5", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc == 1
    parsed = json.loads(out)
    assert parsed["all_terminal"] is True
    assert parsed["timed_out"] is False
    assert [r["phase"] for r in parsed["results"]] == ["missing", "missing"]


def test_deadline_mono_wait_uses_real_oneshot_isolated_port(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rt_root, proj_dir, shared_root, _pid = _init_project_and_machine(tmp_path)
    tid = _seed_terminal_task(shared_root, task_id=kernel.TaskId("dd1111111111"), name="iso-poll", phase="succeeded")
    orig_resolve = MachinePaths.resolve

    def _resolve_volatile_parent(
        cls: type[MachinePaths],
        runtime_root: Path | str,
        *,
        env: Any = None,
        allow_volatile_for_test: bool = False,
        mountinfo_text: str | None = None,
    ) -> MachinePaths:
        return orig_resolve(runtime_root, env=env, allow_volatile_for_test=True, mountinfo_text=mountinfo_text)

    monkeypatch.setattr(MachinePaths, "resolve", classmethod(_resolve_volatile_parent))

    exec_calls: list[float] = []
    orig_execute = OneShotIsolatedPort.execute

    def _spy_execute(self: OneShotIsolatedPort, req: Any, *, timeout_seconds: float, gate_token: Any = None) -> Any:
        exec_calls.append(timeout_seconds)
        return orig_execute(self, req, timeout_seconds=timeout_seconds, gate_token=gate_token)

    monkeypatch.setattr(OneShotIsolatedPort, "execute", _spy_execute)
    monkeypatch.setattr(_wl, "inspect_task", lambda *_a, **_kw: pytest.fail("must not poll synchronously"))

    now = time.monotonic()
    res = _wl.wait_for_task(
        tid,
        shared_root=shared_root,
        runtime_root=rt_root,
        timeout_seconds=None,
        deadline_mono=now + 5.0,
        started_mono=now,
        poll_interval_seconds=0.1,
        allow_volatile_for_test=True,
    )
    assert exec_calls, "expected OneShotIsolatedPort.execute to be called when deadline_mono is set"
    assert all(0.0 < t <= 5.0 for t in exec_calls)
    assert res.task_id == tid.value


def test_interactive_picker_partial_line_without_newline_times_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r_fd, w_fd = os.pipe()
    try:
        os.write(w_fd, b"1")  # partial input, NO newline!
        in_stream = os.fdopen(r_fd, "r", encoding="utf-8")
        monkeypatch.setattr(os, "isatty", lambda _fd: True)
        ctx = CliRuntimeContext(
            runtime_root=tmp_path / "rt",
            expected_machine=None,
            project_arg=None,
            output_format="human",
            details=False,
            quiet=False,
            yes=False,
            no_input=False,
            color=False,
            unicode=False,
            terminal_width=100,
            is_tty=True,
            stdin=in_stream,
            stdout=io.StringIO(),
            stderr=io.StringIO(),
            cwd=tmp_path,
            env={},
        )
        amb = AmbiguousTargetError(
            "cc",
            (
                TargetCandidate(kernel.TaskId("cc1111111111"), "a", "queued", None, "2026-01-01T00:00:00Z"),
                TargetCandidate(kernel.TaskId("cc2222222222"), "b", "queued", None, "2026-01-01T00:00:00Z"),
            ),
            remediation=(RemediationStep("Pass full ID"),),
        )
        t0 = time.monotonic()
        picked = _h._pick_ambiguous_target_with_deadline(amb, ctx=ctx, deadline_mono=t0 + 0.15)
        elapsed = time.monotonic() - t0
        assert picked is None
        assert elapsed < 0.8
        in_stream.close()
    finally:
        os.close(w_fd)


def test_run_isolated_readonly_json_early_exit_no_fd_leak() -> None:
    fds_before = _count_open_fds()
    for _ in range(3):
        res, timed_out, detail = run_isolated_readonly_json(
            (sys.executable, "-c", "import sys; sys.exit(0)"),
            {"x": 1},
            timeout_seconds=2.0,
        )
        assert res is None and timed_out is False and detail is not None
    assert _count_open_fds() <= fds_before + 1


def test_timed_wait_error_roundtrip_deep_details_and_many_remediations() -> None:
    nested: dict[str, Any] = {"leaf": "ok"}
    for i in range(10):
        nested = {f"lvl_{i}": nested}
    rems = tuple(RemediationStep(f"step-{i}", f"cmd-{i}", f"detail-{i}") for i in range(40))
    err = OperationalError("deep", code="coverage_unverified", remediation=rems, details=nested)
    wire = _wl._serialize_setup_error(err)
    with pytest.raises(OperationalError) as exc_info:
        _wl._raise_setup_error(wire)
    assert exc_info.value.details == nested
    assert exc_info.value.remediation == rems
