"""Integration tests for public CLI contracts, no-rich parity, and read-only shared root (W6-C)."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, project
from qqtools.plugins.qexp.app.commands import init_agent_runtime, init_project, register_project
from qqtools.plugins.qexp.machine import MachineIdentity, MachinePaths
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
_MACHINE = kernel.MachineName("node-a")
_ANSI_ESC = "\x1b"
_BOOT_ID = kernel.BootId("12345678-1234-5678-1234-567812345678")
_PID_NS = 4026531836

# Inline launcher that blocks importing optional ``rich`` via ``sys.meta_path``
# before invoking the real ``qqtools.plugins.qexp.entry.cli.main`` entrypoint.
_NO_RICH_RUNNER = (
    "import sys\n"
    "class _BlockRich:\n"
    "    def find_spec(self, fullname, path=None, target=None):\n"
    "        if fullname == 'rich' or fullname.startswith('rich.'):\n"
    "            raise ModuleNotFoundError(f'blocked optional rich: {fullname}')\n"
    "        return None\n"
    "sys.meta_path.insert(0, _BlockRich())\n"
    "from qqtools.plugins.qexp.entry.cli import main\n"
    "raise SystemExit(main(sys.argv[1:]))\n"
)


def _child_env(runtime_root: Path) -> dict[str, str]:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    # Allow tmpfs-backed pytest tmp_path runtime roots inside child CLI processes.
    hook_dir = runtime_root.parent / "_qexp_test_hook"
    hook_dir.mkdir(parents=True, exist_ok=True)
    site_file = hook_dir / "sitecustomize.py"
    if not site_file.exists():
        site_file.write_text(
            "from qqtools.plugins.qexp.machine.paths import MachinePaths\n"
            "_orig_resolve = MachinePaths.resolve\n"
            "@classmethod\n"
            "def _allow_volatile(cls, root=None, *, env=None, allow_volatile_for_test=False, mountinfo_text=None):\n"
            "    return _orig_resolve(root, env=env, allow_volatile_for_test=True, mountinfo_text=mountinfo_text)\n"
            "MachinePaths.resolve = _allow_volatile\n",
            encoding="utf-8",
        )
    parts = [str(hook_dir), _REPO_SRC]
    if existing:
        parts.append(existing)
    env["PYTHONPATH"] = ":".join(parts)
    env["QEXP_MACHINE_RUNTIME_ROOT"] = str(runtime_root)
    return env


def _run_cli_bytes(
    argv: list[str],
    *,
    runtime_root: Path,
    cwd: Path,
    block_rich: bool = True,
    timeout: float = 30.0,
) -> tuple[int, bytes, bytes]:
    cmd = (
        [sys.executable, "-c", _NO_RICH_RUNNER, *argv]
        if block_rich
        else [sys.executable, "-m", "qqtools.plugins.qexp.entry.cli", *argv]
    )
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=_child_env(runtime_root),
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr


def _run_cli(
    argv: list[str],
    *,
    runtime_root: Path,
    cwd: Path,
    block_rich: bool = True,
    timeout: float = 30.0,
) -> tuple[int, str, str]:
    rc, out_b, err_b = _run_cli_bytes(argv, runtime_root=runtime_root, cwd=cwd, block_rich=block_rich, timeout=timeout)
    return rc, out_b.decode("utf-8"), err_b.decode("utf-8")


def _parse_clean_json(stdout: str | bytes, stderr: str | bytes, *, require_empty_stderr: bool = False) -> Any:
    text = stdout.decode("utf-8") if isinstance(stdout, bytes) else stdout
    err_text = stderr.decode("utf-8") if isinstance(stderr, bytes) else stderr
    assert _ANSI_ESC not in text, f"ESC byte leaked into JSON stdout: {text!r}"
    assert text.strip(), f"empty JSON stdout; stderr={err_text!r}"
    if require_empty_stderr:
        assert err_text == "", f"unexpected stderr output on clean JSON command: {err_text!r}"
    return json.loads(text)


def _snapshot_tree(root: Path) -> dict[str, tuple[str, int, int, str]]:
    snap: dict[str, tuple[str, int, int, str]] = {}
    for cur_root, dirnames, filenames in os.walk(root):
        dirnames.sort()
        filenames.sort()
        cur = Path(cur_root)
        rel_dir = cur.relative_to(root).as_posix()
        st = cur.lstat()
        snap[rel_dir] = ("dir", st.st_size, st.st_mtime_ns, "")
        for fname in filenames:
            fpath = cur / fname
            rel = fpath.relative_to(root).as_posix()
            fst = fpath.lstat()
            digest = (
                hashlib.sha256(fpath.read_bytes()).hexdigest() if fpath.is_file() and not fpath.is_symlink() else ""
            )
            snap[rel] = ("file", fst.st_size, fst.st_mtime_ns, digest)
    return snap


def _chmod_tree(root: Path, *, dir_mode: int, file_mode: int) -> None:
    if dir_mode & 0o200:
        os.chmod(root, dir_mode)
    for cur_root, _dirnames, filenames in os.walk(root, topdown=bool(dir_mode & 0o200)):
        cur = Path(cur_root)
        if not (dir_mode & 0o200):
            for fname in filenames:
                fpath = cur / fname
                if not fpath.is_symlink():
                    os.chmod(fpath, file_mode)
            os.chmod(cur, dir_mode)
        else:
            os.chmod(cur, dir_mode)
            for fname in filenames:
                fpath = cur / fname
                if not fpath.is_symlink():
                    os.chmod(fpath, file_mode)


def _clock(ts: datetime, obs_id: str) -> kernel.ClockObservation:
    return kernel.ClockObservation(
        observation_id=obs_id,
        provider=kernel.ClockProviderKind.CHRONY,
        observed_at=ts,
        monotonic_observed_at=10.0,
        boot_id=_BOOT_ID,
        lower_error_seconds=-0.002,
        upper_error_seconds=0.002,
        max_drift_rate=1e-6,
        provider_margin_seconds=0.001,
    )


def _setup_workspace(
    tmp_path: Path,
    *,
    register: bool = True,
    with_tasks: bool = True,
    include_active_gpu: bool = True,
) -> tuple[Path, Path, Path, dict[str, str]]:
    rt_root = tmp_path / "rt"
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir(parents=True, exist_ok=True)
    init_agent_runtime(rt_root, machine_name="node-a", agent_mode="on_demand", allow_volatile_for_test=True)
    res = init_project(proj_dir, machine_name="node-a")
    if register:
        register_project(rt_root, res.shared_root, enabled=True, machine_name="node-a", allow_volatile_for_test=True)

    durable = DurableStore()
    store = ProjectStore(res.shared_root, storage=durable, require_class_a_for_multiwriter=False)
    cli_actor = kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=_MACHINE)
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
    store.write_mount_qualification(cert, actor=cli_actor)

    task_ids: dict[str, str] = {}
    if with_tasks:
        now = datetime.now(timezone.utc)
        existing_reg = store.reader.read_machine_registration(_MACHINE, ensure_durable=False)
        if existing_reg is not None:
            rt_id = existing_reg.runtime_id
            reg_gen = existing_reg.registration_generation
        else:
            rt_id = kernel.RuntimeId("d" * 64)
            reg_gen = kernel.Incarnation("b" * 32)
        agent_actor = kernel.VerifiedActor.for_principal(
            kernel.PrincipalKind.LIVE_AGENT,
            machine_name=_MACHINE,
            runtime_id=rt_id,
            executor_epoch=kernel.Epoch(1),
            registration_generation=reg_gen,
        )
        if existing_reg is None:
            store.register_machine(
                project.RegisterMachineRequest(
                    machine_name=_MACHINE,
                    runtime_id=rt_id,
                    shared_root=res.shared_root,
                    host_id=kernel.HostId("host-node-a"),
                    registration_generation=reg_gen,
                    now_utc=now,
                ),
                actor=agent_actor,
            )
        sink = ProjectionSinkImpl(store, default_actor=cli_actor, storage=durable, locks=store.locks)

        def _submit(tid_str: str, name: str, *, gpus: int = 0, submitted_at: datetime | None = None) -> kernel.TaskId:
            tid = kernel.TaskId(tid_str)
            ts = submitted_at or now
            item = SubmissionItemInput(
                task_id=tid,
                name=name,
                command=("python3", "-c", "print('ok')"),
                working_directory=str(proj_dir),
                requested_gpus=gpus,
                placement=kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(_MACHINE,)),
            )
            prep = store.prepare_submission(
                SubmissionRequest(
                    items=(item,),
                    idempotency_key=f"idem-{tid.value}",
                    operation_id=kernel.OperationId(f"op-{tid.value}"),
                ),
                actor=cli_actor,
                updated_at=ts,
            )
            sub = store.continue_submission(
                prep.operation_id,
                kernel.ExpectedRevision(prep.prepared_rev),
                actor=cli_actor,
                updated_at=ts,
            )
            assert sub.status == "committed", sub
            sink.on_committed_events(sub.events)
            return tid

        def _finish(tid: kernel.TaskId, *, phase: str, completed_at: datetime) -> None:
            task = store.reader.read_task(tid, ensure_durable=True)
            assert task is not None and task.rev is not None
            claim = store.commit_claim(
                CommitClaimRequest(
                    task_id=tid,
                    tx_id=kernel.TxId(f"tx-claim-{tid.value}"),
                    machine_name=_MACHINE,
                    acquisition_id=kernel.AcquisitionId(f"acq-{tid.value}"),
                    assigned_gpus=(0,),
                    authority_mode=kernel.AuthorityMode.BOUNDED_LEASE,
                    clock_observation=_clock(completed_at - timedelta(seconds=1), f"clk-{tid.value}"),
                    lease_ttl_seconds=600.0,
                    updated_at=completed_at - timedelta(seconds=1),
                    expected_task_rev=kernel.ExpectedRevision(task.rev),
                ),
                actor=agent_actor,
            )
            assert claim.status == "committed" and claim.active_claim is not None, claim
            term = store.commit_terminal(
                CommitTerminalRequest(
                    task_id=tid,
                    attempt_id=claim.active_claim.attempt_id,
                    fencing_token=claim.active_claim.fencing_token,
                    terminal_phase=phase,
                    tx_id=kernel.TxId(f"tx-term-{tid.value}"),
                    completed_at=completed_at,
                    exit_code=0 if phase == "succeeded" else 1,
                    reason=f"done_{phase}",
                ),
                actor=agent_actor,
            )
            assert term.status == "committed", term

        if include_active_gpu:
            t_gpu = _submit("w6cpabgp0001", "gather-gpu", gpus=2, submitted_at=now - timedelta(minutes=2))
            task_ids["gpu"] = t_gpu.value
        t_ok = _submit("w6cpabak0002", "done-ok", gpus=1, submitted_at=now - timedelta(hours=2))
        _finish(t_ok, phase="succeeded", completed_at=now - timedelta(hours=1, minutes=59))
        t_fail_old = _submit("w6cpabdf0003", "old-fail", gpus=1, submitted_at=now - timedelta(hours=30))
        _finish(t_fail_old, phase="failed", completed_at=now - timedelta(hours=29))
        t_fail_recent = _submit("w6cpabnf0004", "recent-fail", gpus=1, submitted_at=now - timedelta(minutes=10))
        _finish(t_fail_recent, phase="failed", completed_at=now - timedelta(minutes=9))

        obs_idx = ObservationIndex(store.layout, storage=durable, locks=store.locks, project_store=store)
        for shard in range(16):
            obs_idx.rebuild_shard(f"{shard:02x}", actor=cli_actor, updated_at=now)

        task_ids.update(
            {
                "ok": t_ok.value,
                "fail_old": t_fail_old.value,
                "fail_recent": t_fail_recent.value,
            }
        )

    return rt_root, proj_dir, res.shared_root, task_ids


def _setup_two_runtimes_for_adoption(tmp_path: Path) -> tuple[Path, Path, Path, Path, ProjectStore, Any, kernel.HostId]:
    rt_a = tmp_path / "rt_a"
    rt_b = tmp_path / "rt_b"
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir(parents=True, exist_ok=True)
    init_agent_runtime(rt_a, machine_name="node-a", agent_mode="on_demand", allow_volatile_for_test=True)
    init_agent_runtime(rt_b, machine_name="node-a", agent_mode="on_demand", allow_volatile_for_test=True)
    res = init_project(proj_dir, machine_name="node-a")
    register_project(rt_a, res.shared_root, enabled=True, machine_name="node-a", allow_volatile_for_test=True)
    store = ProjectStore(res.shared_root, storage=DurableStore(), require_class_a_for_multiwriter=False)
    reg = store.reader.read_machine_registration(_MACHINE, ensure_durable=False)
    assert reg is not None
    ident_a = MachineIdentity(MachinePaths.resolve(rt_a, allow_volatile_for_test=True)).load_readonly()
    assert ident_a is not None
    return rt_a, rt_b, proj_dir, res.shared_root, store, reg, ident_a.host_id


def _expire_registration(store: ProjectStore, reg: Any) -> None:
    reg_store = store._registration_store  # noqa: SLF001
    with reg_store._locked(_MACHINE, write=True, global_reg=False):  # noqa: SLF001
        head = reg_store._cell(_MACHINE).read_latest(ensure_durable=True)  # noqa: SLF001
        assert hasattr(head, "snapshot")
        payload = dict(head.snapshot.payload)
        payload["last_renewed_at"] = "2020-01-01T00:00:00Z"
        payload["lease_expires_at"] = "2020-01-01T00:00:10Z"
        payload["updated_at"] = "2020-01-01T00:00:00Z"
        reg_store._publish(_MACHINE, head.snapshot.rev, payload)  # noqa: SLF001


def _submit_holder_bound_task(
    store: ProjectStore,
    proj_dir: Path,
    reg: Any,
    host_id: kernel.HostId,
    tid_str: str,
    *,
    sync_running: bool,
) -> tuple[kernel.TaskId, kernel.AttemptId]:
    tid = kernel.TaskId(tid_str)
    cli = kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=_MACHINE)
    agent = kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.LIVE_AGENT,
        machine_name=_MACHINE,
        runtime_id=reg.runtime_id,
        executor_epoch=kernel.Epoch(1),
        registration_generation=reg.registration_generation,
    )
    runner = kernel.VerifiedActor.for_principal(kernel.PrincipalKind.RUNNER, machine_name=_MACHINE)
    ts = datetime.now(timezone.utc) - timedelta(seconds=5)
    item = SubmissionItemInput(
        task_id=tid,
        name=f"adopt-{tid_str}",
        command=("python3", "-c", "print('ok')"),
        working_directory=str(proj_dir),
        requested_gpus=1,
        placement=kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(_MACHINE,)),
    )
    prep = store.prepare_submission(
        SubmissionRequest(
            items=(item,),
            idempotency_key=f"idem-{tid_str}",
            operation_id=kernel.OperationId(f"op-{tid_str}"),
        ),
        actor=cli,
        updated_at=ts,
    )
    sub = store.continue_submission(
        prep.operation_id,
        kernel.ExpectedRevision(prep.prepared_rev),
        actor=cli,
        updated_at=ts,
    )
    assert sub.status == "committed", sub
    acq_id = kernel.AcquisitionId(f"acq-{tid_str}")
    claim = store.commit_claim(
        CommitClaimRequest(
            task_id=tid,
            tx_id=kernel.TxId(f"tx-claim-{tid_str}"),
            machine_name=_MACHINE,
            acquisition_id=acq_id,
            assigned_gpus=(0,),
            authority_mode=kernel.AuthorityMode.BOUNDED_LEASE,
            clock_observation=_clock(ts, f"clk-c-{tid_str}"),
            lease_ttl_seconds=600.0,
            updated_at=ts,
        ),
        actor=agent,
    )
    assert claim.status == "committed" and claim.active_claim is not None, claim
    aid = claim.active_claim.attempt_id
    ftok = claim.active_claim.fencing_token
    if not sync_running:
        return tid, aid

    ident = store.reader.read_project_identity()
    launch_id = kernel.LaunchId(f"launch-{tid_str}")
    auth = store.authorize_launch(
        project.AuthorizeLaunchRequest(
            task_id=tid,
            tx_id=kernel.TxId(f"tx-auth-{tid_str}"),
            attempt_id=aid,
            fencing_token=ftok,
            machine_name=_MACHINE,
            acquisition_id=acq_id,
            launch_id=launch_id,
            launch_handoff_timeout_seconds=120.0,
            caller_clock=_clock(ts, f"clk-a-{tid_str}"),
            updated_at=ts,
        ),
        actor=agent,
    )
    assert auth.status == "authorized", auth
    claimant = kernel.LaunchClaimant(
        runtime_id=reg.runtime_id,
        project_id=ident.project_id,
        binding_gen=reg.registration_generation,
        acquisition_id=acq_id,
        attempt_id=aid,
        fencing_token=ftok,
        launch_id=launch_id,
        runner_nonce=kernel.Nonce(f"{4242:032x}"),
        host_id=host_id,
        boot_id=_BOOT_ID,
        pid_ns=_PID_NS,
        wrapper_pid=4242,
        wrapper_start_ticks=42420,
    )
    consumed = store.consume_launch(claimant, actor=runner, updated_at=ts)
    assert consumed.status is kernel.ConsumeLaunchStatus.FIRST_GRANTED, consumed
    proc_id = kernel.ProcessIdentity(
        host_id=host_id,
        boot_id=_BOOT_ID,
        pid_ns=_PID_NS,
        wrapper_pid=4242,
        wrapper_start_ticks=42420,
        process_group_id=4242,
        process_group_start_ticks=42420,
    )
    synced = store.sync_running_attempt(
        project.SyncRunningRequest(
            task_id=tid,
            attempt_id=aid,
            fencing_token=ftok,
            process_identity=proc_id,
            launch_claimant=claimant,
            tx_id=kernel.TxId(f"tx-run-{tid_str}"),
            running_at=ts,
        ),
        actor=agent,
    )
    assert synced.status == "committed", synced
    return tid, aid


def test_status_doctor_and_module_entrypoint_no_rich_contracts(tmp_path: Path) -> None:
    rt_root, proj_dir, _shared_root, _ids = _setup_workspace(tmp_path, register=True, with_tasks=False)

    # Real `python -m qqtools.plugins.qexp.entry.cli` subprocess baseline.
    rc_mod, out_mod_b, err_mod_b = _run_cli_bytes(
        ["status", "--json"], runtime_root=rt_root, cwd=proj_dir, block_rich=False
    )
    assert rc_mod == 0, (out_mod_b, err_mod_b)
    status_mod = _parse_clean_json(out_mod_b, err_mod_b)

    # No-rich subprocess parity + exact raw-bytes --json == --json --details equality.
    rc_s, out_s_b, err_s_b = _run_cli_bytes(["status", "--json"], runtime_root=rt_root, cwd=proj_dir)
    rc_sd, out_sd_b, err_sd_b = _run_cli_bytes(["status", "--json", "--details"], runtime_root=rt_root, cwd=proj_dir)
    assert rc_s == 0 and rc_sd == 0, (err_s_b, err_sd_b)
    assert out_s_b == out_sd_b
    status_json = _parse_clean_json(out_s_b, err_s_b)
    assert status_json == status_mod
    assert status_json["kind"] == "status"
    assert status_json["scope"] == "machine"

    # Explicit project scope + exact raw-bytes --details equality.
    rc_sp, out_sp_b, err_sp_b = _run_cli_bytes(
        ["status", "-p", str(proj_dir), "--json"], runtime_root=rt_root, cwd=proj_dir
    )
    rc_spd, out_spd_b, err_spd_b = _run_cli_bytes(
        ["status", "-p", str(proj_dir), "--json", "--details"], runtime_root=rt_root, cwd=proj_dir
    )
    assert rc_sp == 0 and rc_spd == 0, (err_sp_b, err_spd_b)
    assert out_sp_b == out_spd_b
    assert err_spd_b == b""
    sp_json = _parse_clean_json(out_sp_b, err_sp_b, require_empty_stderr=True)
    assert sp_json["scope"] == "project"

    # status --check with no running agent must deterministically exit 1 with check.passed == False.
    rc_chk, out_chk_b, err_chk_b = _run_cli_bytes(["status", "--check", "--json"], runtime_root=rt_root, cwd=proj_dir)
    rc_chkd, out_chkd_b, err_chkd_b = _run_cli_bytes(
        ["status", "--check", "--json", "--details"], runtime_root=rt_root, cwd=proj_dir
    )
    assert rc_chk == 1 and rc_chkd == 1, (out_chk_b, err_chk_b)
    assert out_chk_b == out_chkd_b
    chk_json = _parse_clean_json(out_chk_b, err_chk_b)
    assert chk_json["check"]["passed"] is False

    # Doctor: machine-only (outside project cwd), explicit -p PATH, combined (inside project cwd),
    # and exact raw-bytes --json == --json --details equality.
    for argv, d_cwd, expected_scope, require_machine in (
        (["doctor", "--json"], tmp_path, "machine", False),
        (["doctor", "-p", str(proj_dir), "--json"], proj_dir, "project", False),
        (["doctor", "--json"], proj_dir, "project", True),
    ):
        rc_d, out_d_b, err_d_b = _run_cli_bytes(argv, runtime_root=rt_root, cwd=d_cwd)
        rc_dd, out_dd_b, err_dd_b = _run_cli_bytes([*argv, "--details"], runtime_root=rt_root, cwd=d_cwd)
        assert rc_d == rc_dd, (argv, out_d_b, out_dd_b)
        assert out_d_b == out_dd_b, f"doctor --json != --json --details for {argv}"
        assert err_dd_b == err_d_b, f"doctor stderr differed with --details for {argv}"
        d_json = _parse_clean_json(out_d_b, err_d_b, require_empty_stderr=not require_machine)
        assert d_json["scope"] == expected_scope, (argv, d_json.get("scope"))
        if require_machine:
            assert "machine" in d_json
            err_text = err_d_b.decode("utf-8")
            assert err_text.startswith("Project: ") and str(proj_dir) in err_text


def test_admin_repair_upgrade_ps_task_list_and_gather_contracts(tmp_path: Path) -> None:
    rt_root, proj_dir, shared_root, ids = _setup_workspace(tmp_path, register=True, with_tasks=True)
    store = ProjectStore(shared_root, storage=DurableStore(), require_class_a_for_multiwriter=False)

    # 1. admin upgrade status --json (D17 Format-7 healthy + legacy Format-6 / missing / corrupt honesty checks).
    rc_up, out_up, err_up = _run_cli(["admin", "upgrade", "status", "--json"], runtime_root=rt_root, cwd=proj_dir)
    assert rc_up == 0, (out_up, err_up)
    up_json = _parse_clean_json(out_up, err_up, require_empty_stderr=True)
    assert up_json["active_upgrade"] is False
    assert up_json["schema_format"] == 7
    assert "external offline migration tool" not in out_up.lower()

    legacy_proj = tmp_path / "legacy_proj"
    legacy_proj.mkdir(parents=True, exist_ok=True)
    legacy_res = init_project(legacy_proj, machine_name="node-a")
    legacy_schema_path = legacy_res.shared_root / "schema" / "version.json"
    legacy_schema = json.loads(legacy_schema_path.read_text(encoding="utf-8"))
    legacy_schema["format"] = 6
    legacy_schema["minimum_reader_format"] = 6
    legacy_schema_path.write_text(json.dumps(legacy_schema), encoding="utf-8")
    rc_leg, out_leg, err_leg = _run_cli(
        ["-p", str(legacy_proj), "admin", "upgrade", "status", "--json"],
        runtime_root=rt_root,
        cwd=tmp_path,
    )
    leg_json = _parse_clean_json(out_leg, err_leg)
    assert rc_leg != 0, (out_leg, err_leg)
    assert "external offline migration" not in out_leg.lower()
    assert "external migration tool" not in out_leg.lower()
    assert leg_json["ok"] is False
    leg_err = leg_json["error"]
    assert leg_err["code"] == "unsupported_project_format", leg_err
    assert "format 6" in leg_err["message"].lower() and "format-7" in leg_err["message"].lower(), leg_err

    missing_proj = tmp_path / "does_not_exist_proj"
    rc_mis, out_mis, err_mis = _run_cli(
        ["-p", str(missing_proj), "admin", "upgrade", "status", "--json"],
        runtime_root=rt_root,
        cwd=tmp_path,
    )
    mis_json = _parse_clean_json(out_mis, err_mis)
    assert rc_mis != 0 and mis_json["ok"] is False
    assert mis_json["error"]["code"] == "project_not_initialized"

    corrupt_proj = tmp_path / "corrupt_schema_proj"
    corrupt_proj.mkdir(parents=True, exist_ok=True)
    corrupt_res = init_project(corrupt_proj, machine_name="node-a")
    (corrupt_res.shared_root / "schema" / "version.json").write_text("{corrupt-json", encoding="utf-8")
    rc_cor, out_cor, err_cor = _run_cli(
        ["-p", str(corrupt_proj), "admin", "upgrade", "status", "--json"],
        runtime_root=rt_root,
        cwd=tmp_path,
    )
    cor_json = _parse_clean_json(out_cor, err_cor)
    assert rc_cor != 0 and cor_json["ok"] is False
    assert cor_json["error"]["code"] != "project_not_initialized"

    # 2. admin repair --max-work-items: partial non-strict exit 0 vs --strict exit 1, then completed healthy exit 0.
    rc_rep_part, out_rep_part, err_rep_part = _run_cli(
        ["-p", str(proj_dir), "admin", "repair", "--max-work-items", "1", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    rep_part = _parse_clean_json(out_rep_part, err_rep_part)
    assert rc_rep_part == 0, (out_rep_part, err_rep_part)
    assert rep_part["incomplete"] is True

    rc_rep_strict, out_rep_strict, err_rep_strict = _run_cli(
        ["-p", str(proj_dir), "admin", "repair", "--max-work-items", "1", "--strict", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    rep_strict = _parse_clean_json(out_rep_strict, err_rep_strict)
    assert rc_rep_strict == 1, (out_rep_strict, err_rep_strict)
    assert rep_strict["incomplete"] is True

    rc_rep_full = 0
    rep_full: dict[str, Any] = {}
    for _ in range(10):
        rc_rep_full, out_rep_full, err_rep_full = _run_cli(
            ["-p", str(proj_dir), "admin", "repair", "--max-work-items", "64", "--strict", "--json"],
            runtime_root=rt_root,
            cwd=proj_dir,
        )
        rep_full = _parse_clean_json(out_rep_full, err_rep_full)
        if rep_full.get("complete") is True:
            break
    assert rep_full["complete"] is True, rep_full
    assert rep_full["healthy"] is True, rep_full
    assert rep_full["outcome"] == "completed", rep_full
    assert rc_rep_full == 0, (rep_full, err_rep_full)

    # 3. ps --json: active sampling with 24h recent failure cutoff vs exact historical failed count (2).
    rc_ps, out_ps, err_ps = _run_cli(["-p", str(proj_dir), "ps", "--json"], runtime_root=rt_root, cwd=proj_dir)
    assert rc_ps == 0, (out_ps, err_ps)
    ps_json = _parse_clean_json(out_ps, err_ps, require_empty_stderr=True)
    assert ps_json["phase_counts"]["failed"] == 2
    recent_ids = {item["task_id"] for item in ps_json.get("recent_failed_sample", [])}
    assert ids["fail_recent"] in recent_ids
    assert ids["fail_old"] not in recent_ids

    # Implicit project discovery keeps stdout strictly JSON and sends any notice only to stderr.
    rc_imp, out_imp, err_imp = _run_cli(["ps", "--json"], runtime_root=rt_root, cwd=proj_dir)
    assert rc_imp == 0, (out_imp, err_imp)
    imp_json = _parse_clean_json(out_imp, err_imp)
    assert imp_json["phase_counts"]["failed"] == 2

    # 4. task list --view progress --page-size 1 continuation re-executed via real subprocess yields page 2 task.
    rc_l1, out_l1, err_l1 = _run_cli(
        ["-p", str(proj_dir), "task", "list", "--view", "progress", "--page-size", "1"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc_l1 == 0, (out_l1, err_l1)
    assert _ANSI_ESC not in out_l1
    next_line = next(line for line in out_l1.splitlines() if line.strip().startswith("Next: qexp task list"))
    assert "--view progress" in next_line
    assert "--page-size 1" in next_line
    next_argv = shlex.split(next_line.strip().removeprefix("Next: qexp "))
    rc_l2, out_l2, err_l2 = _run_cli(next_argv, runtime_root=rt_root, cwd=proj_dir)
    assert rc_l2 == 0, (out_l2, err_l2)
    assert out_l1.splitlines()[0].split() == out_l2.splitlines()[0].split()
    page1_tids = {tid for tid in ids.values() if tid in out_l1}
    page2_tids = {tid for tid in ids.values() if tid in out_l2}
    assert len(page1_tids) == 1 and len(page2_tids) == 1
    assert page1_tids != page2_tids

    # 5. task gather --dry-run / gather / ungather --dry-run / ungather with persisted state checks.
    gpu_tid = ids["gpu"]
    before_task = store.reader.read_task(kernel.TaskId(gpu_tid), ensure_durable=True)
    assert before_task is not None and before_task.rev is not None
    rev_before = before_task.rev

    rc_gd, out_gd, err_gd = _run_cli(
        ["-p", str(proj_dir), "task", "gather", gpu_tid, "--worker", "node-a", "--dry-run", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc_gd == 1, (out_gd, err_gd)
    gd_item = _parse_clean_json(out_gd, err_gd)["items"][0]
    assert gd_item["details"]["preserved_placement_mode"] == "machines"
    assert gd_item["details"]["preserved_placement_machines"] == ["node-a"]
    after_gd_task = store.reader.read_task(kernel.TaskId(gpu_tid), ensure_durable=True)
    assert after_gd_task is not None and after_gd_task.rev == rev_before

    rc_g, out_g, err_g = _run_cli(
        ["-p", str(proj_dir), "task", "gather", gpu_tid, "--worker", "node-a", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc_g == 0, (out_g, err_g)
    g_item = _parse_clean_json(out_g, err_g)["items"][0]
    assert g_item["status"] == "applied"
    assert g_item["details"]["worker"] == "node-a"
    after_g_task = store.reader.read_task(kernel.TaskId(gpu_tid), ensure_durable=True)
    assert after_g_task is not None and after_g_task.rev > rev_before
    rev_after_g = after_g_task.rev

    rc_ugd, out_ugd, err_ugd = _run_cli(
        ["-p", str(proj_dir), "task", "ungather", gpu_tid, "--dry-run", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    ugd_item = _parse_clean_json(out_ugd, err_ugd)["items"][0]
    assert ugd_item["details"]["eligible"] is True
    assert ugd_item["details"]["target_machine"] == "node-a"
    after_ugd_task = store.reader.read_task(kernel.TaskId(gpu_tid), ensure_durable=True)
    assert after_ugd_task is not None and after_ugd_task.rev == rev_after_g

    rc_ug, out_ug, err_ug = _run_cli(
        ["-p", str(proj_dir), "task", "ungather", gpu_tid],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc_ug == 0, (out_ug, err_ug)
    assert gpu_tid in out_ug
    assert "Preserved placement: node-a" in out_ug
    assert "queue --worker node-a" in out_ug
    after_ug_task = store.reader.read_task(kernel.TaskId(gpu_tid), ensure_durable=True)
    assert after_ug_task is not None and after_ug_task.rev > rev_after_g


def test_ps_idle_json_unifies_recent_terminals_and_suppresses_failure_sample(tmp_path: Path) -> None:
    rt_root, proj_dir, _shared_root, ids = _setup_workspace(
        tmp_path,
        register=True,
        with_tasks=True,
        include_active_gpu=False,
    )
    rc_ps, out_ps, err_ps = _run_cli(["-p", str(proj_dir), "ps", "--json"], runtime_root=rt_root, cwd=proj_dir)
    assert rc_ps == 0, (out_ps, err_ps)
    ps_json = _parse_clean_json(out_ps, err_ps, require_empty_stderr=True)
    assert ps_json["phase_counts"]["failed"] == 2
    assert ps_json["recent_failed_sample"] == []
    terminal_ids = {item["task_id"] for item in ps_json.get("recent_terminal_sample", [])}
    assert ids["ok"] in terminal_ids
    assert ids["fail_recent"] in terminal_ids


@pytest.mark.parametrize("raw_timeout", ["30s", "5m", "1.5s"])
def test_project_drain_timeout_accepts_durations_subprocess(tmp_path: Path, raw_timeout: str) -> None:
    rt_root, proj_dir, _shared_root, _ids = _setup_workspace(tmp_path, register=True, with_tasks=False)
    rc_dis, out_dis, err_dis = _run_cli(
        ["project", "disable", str(proj_dir), "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc_dis == 0, (out_dis, err_dis)
    rc, out, err = _run_cli(
        ["project", "drain", str(proj_dir), "--timeout", raw_timeout, "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc == 0, f"expected rc=0 for --timeout {raw_timeout!r}, got rc={rc} out={out!r} err={err!r}"
    _parse_clean_json(out, err)


@pytest.mark.parametrize("raw_timeout", ["-1s", "nan"])
def test_project_drain_timeout_rejects_invalid_subprocess(tmp_path: Path, raw_timeout: str) -> None:
    rt_root, proj_dir, _shared_root, _ids = _setup_workspace(tmp_path, register=True, with_tasks=False)
    rc, _out, err = _run_cli(
        ["project", "drain", str(proj_dir), "--timeout", raw_timeout],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc == 2, f"expected rc=2 for --timeout {raw_timeout!r}, got rc={rc} err={err!r}"


def test_project_register_adopt_existing_verified_empty_claim_and_unknown(tmp_path: Path) -> None:
    # (a) Verified empty claims.
    _rt_a, rt_b, proj_dir, _shared, store, reg, _host_a = _setup_two_runtimes_for_adoption(tmp_path / "empty")
    _expire_registration(store, reg)
    rc_a, out_a, err_a = _run_cli(
        ["project", "register", str(proj_dir), "--adopt-existing", "--json"],
        runtime_root=rt_b,
        cwd=proj_dir,
    )
    assert rc_a == 0, (out_a, err_a)
    pa = _parse_clean_json(out_a, err_a)["projects"][0]
    assert pa["adopted"] is True
    assert pa["adopted_active_claims_verified"] is True
    assert pa["adopted_active_claims_status"] == "verified"
    assert pa["adopted_active_claims"] == []

    # (b) Verified active post-launch HOLDER_BOUND claim -> supersede_eligible=True.
    _rt_a2, rt_b2, proj_dir2, _shared2, store2, reg2, host_a2 = _setup_two_runtimes_for_adoption(tmp_path / "active")
    tid, aid = _submit_holder_bound_task(store2, proj_dir2, reg2, host_a2, "w6cadapt0001", sync_running=True)
    _expire_registration(store2, reg2)
    rc_b, out_b, err_b = _run_cli(
        ["project", "register", str(proj_dir2), "--adopt-existing", "--json"],
        runtime_root=rt_b2,
        cwd=proj_dir2,
    )
    assert rc_b == 0, (out_b, err_b)
    pb = _parse_clean_json(out_b, err_b)["projects"][0]
    assert pb["adopted"] is True
    assert pb["adopted_active_claims_verified"] is True
    assert pb["adopted_active_claims_status"] == "verified"
    assert len(pb["adopted_active_claims"]) == 1
    claim_info = pb["adopted_active_claims"][0]
    assert claim_info["task_id"] == tid.value
    assert claim_info["attempt_id"] == aid.value
    assert claim_info["supersede_eligible"] is True

    # (c) Corrupt task cell -> adopted_active_claims_status == "unknown", verified == False.
    _rt_a3, rt_b3, proj_dir3, _shared3, store3, reg3, host_a3 = _setup_two_runtimes_for_adoption(tmp_path / "corrupt")
    bad_tid, _bad_aid = _submit_holder_bound_task(store3, proj_dir3, reg3, host_a3, "w6cadapt0002", sync_running=False)
    _expire_registration(store3, reg3)
    bad_dir = store3.layout.task_dir(bad_tid)
    json_files = sorted(bad_dir.glob("*.json"))
    assert json_files
    for jf in json_files:
        jf.write_text("{not valid json", encoding="utf-8")
    rc_c, out_c, err_c = _run_cli(
        ["project", "register", str(proj_dir3), "--adopt-existing", "--json"],
        runtime_root=rt_b3,
        cwd=proj_dir3,
    )
    assert rc_c == 0, (out_c, err_c)
    pc = _parse_clean_json(out_c, err_c)["projects"][0]
    assert pc["adopted"] is True
    assert pc["adopted_active_claims_verified"] is False
    assert pc["adopted_active_claims_status"] == "unknown"


def test_readonly_commands_succeed_on_chmod_0555_shared_root_with_zero_writes(tmp_path: Path) -> None:
    rt_root, proj_dir, shared_root, ids = _setup_workspace(tmp_path, register=True, with_tasks=True)
    before = _snapshot_tree(shared_root)
    _chmod_tree(shared_root, dir_mode=0o555, file_mode=0o444)
    try:
        for argv in (
            ["status", "--json"],
            ["-p", str(proj_dir), "ps", "--json"],
            ["-p", str(proj_dir), "show", ids["ok"], "--json"],
            ["-p", str(proj_dir), "why", ids["ok"], "--json"],
            ["-p", str(proj_dir), "queue", "--json"],
            ["-p", str(proj_dir), "history", "--json"],
        ):
            rc, out, err = _run_cli(argv, runtime_root=rt_root, cwd=proj_dir)
            _parse_clean_json(out, err, require_empty_stderr=True)
            assert rc == 0, f"expected rc=0 for {argv}, got rc={rc}: out={out!r} err={err!r}"

        # admin check uses a bounded budget so it may exit 0 (verified) or 1 (partial coverage), never crash.
        rc_chk, out_chk, err_chk = _run_cli(
            ["-p", str(proj_dir), "admin", "check", "--json"], runtime_root=rt_root, cwd=proj_dir
        )
        chk_payload = _parse_clean_json(out_chk, err_chk)
        assert rc_chk in {0, 1}, (out_chk, err_chk)
        if rc_chk == 1:
            assert chk_payload["coverage"]["state"] == "partial"

        # Doctor may exit 0 (healthy/warning) or 1 (action needed due to stopped agent), never crash.
        rc_doc, out_doc, err_doc = _run_cli(
            ["doctor", "-p", str(proj_dir), "--json"], runtime_root=rt_root, cwd=proj_dir
        )
        doc_payload = _parse_clean_json(out_doc, err_doc)
        assert rc_doc in {0, 1}, (out_doc, err_doc)
        assert doc_payload["scope"] == "project"
    finally:
        _chmod_tree(shared_root, dir_mode=0o755, file_mode=0o644)

    after = _snapshot_tree(shared_root)
    assert after == before
