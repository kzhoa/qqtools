"""Integration tests for isolated timed-wait setup and ``qexp wait --timeout`` (W6-C)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, project
from qqtools.plugins.qexp.app.commands import init_agent_runtime, init_project, register_project
from qqtools.plugins.qexp.app.commands.wait_logs import run_timed_wait_setup_isolated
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
_TID_SUCCEEDED = kernel.TaskId("w6csac000001")
_TID_FAILED = kernel.TaskId("w6cfaf000002")
_TID_CANCELLED = kernel.TaskId("w6ccan000003")
_TID_QUEUED = kernel.TaskId("w6cqev000004")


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


def _list_live_pids_in_pgid(pgid: int) -> list[int]:
    """Return all PIDs (including zombies) currently belonging to process group ``pgid``."""
    pids: list[int] = []
    proc_root = Path("/proc")
    assert proc_root.is_dir(), "/proc is required to verify zero surviving process-group members"
    target = str(pgid)
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat_text = (entry / "stat").read_text(encoding="utf-8")
            after_comm = stat_text.rsplit(")", 1)[1].split()
            proc_pgid = after_comm[2]
            if proc_pgid == target:
                pids.append(int(entry.name))
        except OSError:
            continue
    return pids


def _run_cli_subprocess(
    argv: list[str],
    *,
    runtime_root: Path,
    cwd: Path,
    timeout: float = 30.0,
) -> tuple[int, str, str, list[int]]:
    proc = subprocess.Popen(
        [sys.executable, "-m", "qqtools.plugins.qexp.entry.cli", *argv],
        cwd=str(cwd),
        env=_child_env(runtime_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    pgid = proc.pid
    stdout, stderr = proc.communicate(timeout=timeout)
    surviving = _list_live_pids_in_pgid(pgid)
    return proc.returncode, stdout, stderr, surviving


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


def _setup_project_with_tasks(tmp_path: Path) -> tuple[Path, Path, Path]:
    rt_root = tmp_path / "rt"
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir(parents=True, exist_ok=True)
    init_agent_runtime(rt_root, machine_name="node-a", agent_mode="on_demand", allow_volatile_for_test=True)
    res = init_project(proj_dir, machine_name="node-a")
    register_project(rt_root, res.shared_root, enabled=True, machine_name="node-a", allow_volatile_for_test=True)

    cli_actor = kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=_MACHINE)
    durable = DurableStore()
    store = ProjectStore(res.shared_root, storage=durable, require_class_a_for_multiwriter=False)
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

    specs: list[tuple[kernel.TaskId, str, str]] = [
        (_TID_SUCCEEDED, "alpha-ok", "succeeded"),
        (_TID_FAILED, "beta-fail", "failed"),
        (_TID_CANCELLED, "gamma-cancel", "cancelled"),
        (_TID_QUEUED, "delta-queued", "queued"),
    ]
    sink = ProjectionSinkImpl(store, default_actor=cli_actor, storage=durable, locks=store.locks)
    for idx, (tid, name, target_phase) in enumerate(specs):
        item = SubmissionItemInput(
            task_id=tid,
            name=name,
            command=("python3", "-c", "print('ok')"),
            working_directory=str(proj_dir),
            requested_gpus=1,
            placement=kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(_MACHINE,)),
        )
        t_sub = now + timedelta(seconds=idx * 5)
        prep = store.prepare_submission(
            SubmissionRequest(
                items=(item,),
                idempotency_key=f"idem-{tid.value}",
                operation_id=kernel.OperationId(f"op-{tid.value}"),
            ),
            actor=cli_actor,
            updated_at=t_sub,
        )
        sub = store.continue_submission(
            prep.operation_id,
            kernel.ExpectedRevision(prep.prepared_rev),
            actor=cli_actor,
            updated_at=t_sub,
        )
        assert sub.status == "committed", sub
        sink.on_committed_events(sub.events)

        if target_phase in {"succeeded", "failed"}:
            task = store.reader.read_task(tid, ensure_durable=True)
            assert task is not None and task.rev is not None
            clk = kernel.ClockObservation(
                observation_id=f"clk-{tid.value}",
                provider=kernel.ClockProviderKind.CHRONY,
                observed_at=t_sub + timedelta(seconds=1),
                monotonic_observed_at=10.0 + idx * 5,
                boot_id=kernel.BootId("12345678-1234-5678-1234-567812345678"),
                lower_error_seconds=-0.002,
                upper_error_seconds=0.002,
                max_drift_rate=1e-6,
                provider_margin_seconds=0.001,
            )
            claim = store.commit_claim(
                CommitClaimRequest(
                    task_id=tid,
                    tx_id=kernel.TxId(f"tx-claim-{tid.value}"),
                    machine_name=_MACHINE,
                    acquisition_id=kernel.AcquisitionId(f"acq-{tid.value}"),
                    assigned_gpus=(0,),
                    authority_mode=kernel.AuthorityMode.BOUNDED_LEASE,
                    clock_observation=clk,
                    lease_ttl_seconds=600.0,
                    updated_at=t_sub + timedelta(seconds=1),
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
                    terminal_phase=target_phase,
                    tx_id=kernel.TxId(f"tx-term-{tid.value}"),
                    completed_at=t_sub + timedelta(seconds=2),
                    exit_code=0 if target_phase == "succeeded" else 1,
                    reason=f"done_{target_phase}",
                ),
                actor=agent_actor,
            )
            assert term.status == "committed", term
        elif target_phase == "cancelled":
            task = store.reader.read_task(tid, ensure_durable=True)
            assert task is not None and task.rev is not None
            store.cancel_task(
                tid,
                terminate_running=False,
                actor=cli_actor,
                expected_rev=kernel.ExpectedRevision(task.rev),
                tx_id=kernel.TxId(f"tx-cancel-{tid.value}"),
                updated_at=t_sub + timedelta(seconds=1),
            )

    obs_idx = ObservationIndex(store.layout, storage=durable, locks=store.locks, project_store=store)
    for shard in range(16):
        obs_idx.rebuild_shard(f"{shard:02x}", actor=cli_actor, updated_at=now + timedelta(seconds=30))

    return rt_root, proj_dir, res.shared_root


def test_run_timed_wait_setup_isolated_readonly_chmod_0555(tmp_path: Path) -> None:
    rt_root, proj_dir, shared_root = _setup_project_with_tasks(tmp_path)
    before = _snapshot_tree(shared_root)
    _chmod_tree(shared_root, dir_mode=0o555, file_mode=0o444)
    try:
        setup = run_timed_wait_setup_isolated(
            project_arg=str(proj_dir),
            runtime_root=rt_root,
            cwd=proj_dir,
            env=_child_env(rt_root),
            targets=(_TID_SUCCEEDED.value, "w6cfaf", "gamma-cancel"),
            passthrough_missing=False,
            deadline_mono=time.monotonic() + 15.0,
        )
        assert setup.status == "ok", setup
        assert setup.project is not None
        assert setup.targets == (_TID_SUCCEEDED.value, _TID_FAILED.value, _TID_CANCELLED.value)
        assert setup.missing_targets == ()

        # Also exercise full CLI subprocess against the chmod 0555 shared root.
        rc, out, err, surviving = _run_cli_subprocess(
            ["-p", str(proj_dir), "wait", _TID_SUCCEEDED.value, "--timeout", "10", "--json"],
            runtime_root=rt_root,
            cwd=proj_dir,
        )
        assert rc == 0, (out, err)
        assert surviving == [], f"leaked process group members: {surviving}"
        assert "\x1b" not in out
        payload = json.loads(out)
        assert payload["task_id"] == _TID_SUCCEEDED.value
        assert payload["phase"] == "succeeded"
        assert payload["terminal"] is True
        assert payload["timed_out"] is False
    finally:
        _chmod_tree(shared_root, dir_mode=0o755, file_mode=0o644)

    after = _snapshot_tree(shared_root)
    assert after == before


@pytest.mark.parametrize(
    ("selector", "expected_tid", "expected_phase", "expected_rc"),
    [
        (_TID_SUCCEEDED.value, _TID_SUCCEEDED.value, "succeeded", 0),
        ("w6cfaf", _TID_FAILED.value, "failed", 1),
        ("gamma-cancel", _TID_CANCELLED.value, "cancelled", 1),
    ],
)
def test_wait_already_terminal_selectors_return_immediately(
    tmp_path: Path,
    selector: str,
    expected_tid: str,
    expected_phase: str,
    expected_rc: int,
) -> None:
    rt_root, proj_dir, _shared_root = _setup_project_with_tasks(tmp_path)
    rc, out, err, surviving = _run_cli_subprocess(
        ["-p", str(proj_dir), "wait", selector, "--timeout", "30", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc == expected_rc, (out, err)
    assert surviving == [], f"leaked process group members: {surviving}"
    assert "\x1b" not in out
    payload: dict[str, Any] = json.loads(out)
    assert payload["task_id"] == expected_tid
    assert payload["phase"] == expected_phase
    assert payload["terminal"] is True
    assert payload["timed_out"] is False


def test_wait_multi_target_terminal_and_queued_timeout(tmp_path: Path) -> None:
    rt_root, proj_dir, _shared_root = _setup_project_with_tasks(tmp_path)

    # Multi-target wait over already-terminal tasks (mixed succeeded + failed -> exit 1).
    rc, out, err, surviving = _run_cli_subprocess(
        [
            "-p",
            str(proj_dir),
            "wait",
            _TID_SUCCEEDED.value,
            "w6cfaf",
            "gamma-cancel",
            "--timeout",
            "30",
            "--json",
        ],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc == 1, (out, err)
    assert surviving == [], f"leaked process group members: {surviving}"
    assert "\x1b" not in out
    multi = json.loads(out)
    assert multi["all_terminal"] is True
    assert multi["timed_out"] is False
    by_id = {item["task_id"]: item for item in multi["results"]}
    assert by_id[_TID_SUCCEEDED.value]["phase"] == "succeeded"
    assert by_id[_TID_FAILED.value]["phase"] == "failed"
    assert by_id[_TID_CANCELLED.value]["phase"] == "cancelled"

    # Wait by task *name* ("delta-queued") with a short timeout: if setup had timed out
    # before resolving the selector, task_id would still be the raw name instead of _TID_QUEUED.
    rc_to, out_to, err_to, surviving_to = _run_cli_subprocess(
        ["-p", str(proj_dir), "wait", "delta-queued", "--timeout", "1.5", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc_to == 4, (out_to, err_to)
    assert surviving_to == [], f"leaked process group members: {surviving_to}"
    assert "\x1b" not in out_to
    to_payload = json.loads(out_to)
    assert to_payload["task_id"] == _TID_QUEUED.value
    assert to_payload["timed_out"] is True
    assert to_payload["phase"] == "timeout"
    assert to_payload["terminal"] is False
    assert to_payload["elapsed_seconds"] > 0
    detail_text = json.dumps(to_payload).lower()
    assert "timed out" in detail_text
    assert "setup" not in detail_text or "after setup" in detail_text
