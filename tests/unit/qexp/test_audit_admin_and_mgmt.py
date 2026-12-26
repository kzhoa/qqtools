"""Regression tests for Wave-2 admin, management, query, and parser audit fixes."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stderr
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel
from qqtools.plugins.qexp.app.cli.parser import build_parser
from qqtools.plugins.qexp.app.commands import admin_ops
from qqtools.plugins.qexp.app.commands.group_ops import create_group
from qqtools.plugins.qexp.app.commands.models import UsageError
from qqtools.plugins.qexp.app.commands.setup_lifecycle import init_agent_runtime, init_project, register_project
from qqtools.plugins.qexp.app.commands.submission import submit_tasks
from qqtools.plugins.qexp.app.commands.task_ops import cancel_tasks
from qqtools.plugins.qexp.app.notifications import store as notif_store
from qqtools.plugins.qexp.entry.cli import main
from qqtools.plugins.qexp.machine.paths import MachinePaths
from qqtools.plugins.qexp.project import ObligationStore, ProjectStore, SubmissionItemInput, SubmissionRequest
from qqtools.plugins.qexp.project.obligations import CommitObligationStepRequest
from qqtools.plugins.qexp.storage import DurableStore


@pytest.fixture(autouse=True)
def _allow_volatile_tmp_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    orig_resolve = MachinePaths.resolve

    def _resolve_allow(cls, root=None, *, env=None, allow_volatile_for_test=False, mountinfo_text=None):
        return orig_resolve(root, env=env, allow_volatile_for_test=True, mountinfo_text=mountinfo_text)

    monkeypatch.setattr(MachinePaths, "resolve", classmethod(_resolve_allow))


def _cli(argv: list[str], *, rt: Path, cwd: Path) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    rc = main(
        ["--runtime-root", str(rt), *argv],
        env={"QEXP_RUNTIME_ROOT": str(rt)},
        cwd=cwd,
        stdout=out,
        stderr=err,
    )
    return rc, out.getvalue(), err.getvalue()


def _setup_env(tmp_path: Path, *, machine: str = "host-a") -> tuple[Path, Path, Path]:
    rt = tmp_path / "rt"
    proj = tmp_path / "proj"
    proj.mkdir()
    init_agent_runtime(rt, machine_name=machine, agent_mode="daemon", allow_volatile_for_test=True)
    shared_root = init_project(proj, machine_name=machine).shared_root
    register_project(rt, proj, allow_volatile_for_test=True)
    return rt, proj, shared_root


def _actor(machine: str = "host-a") -> kernel.VerifiedActor:
    return kernel.VerifiedActor(
        kernel.PrincipalKind.CLI,
        kernel.MachineName(machine),
        kernel.effective_capabilities(kernel.PrincipalKind.CLI),
    )


def _commit_terminal_task(
    shared_root: Path,
    *,
    name: str,
    machine: str = "host-a",
) -> str:
    act = _actor(machine)
    sub = submit_tasks(
        SubmissionRequest(
            items=(
                SubmissionItemInput(
                    command=("true",),
                    working_directory=str(shared_root.parent),
                    lane=kernel.Lane.CPU,
                    requested_gpus=0,
                    requested_cpus=1,
                    name=name,
                    placement=kernel.TaskPlacement(
                        mode=kernel.PlacementMode.MACHINES,
                        machines=(kernel.MachineName(machine),),
                    ),
                ),
            ),
        ),
        shared_root=shared_root,
        actor=act,
    )
    tid = sub.task_ids[0]
    res = cancel_tasks(shared_root, (tid,), actor=act)
    assert res.applied_count == 1
    return tid


# ---------------------------------------------------------------------------
# A2 #1: admin clean --limit 0 / negative limits rejected
# ---------------------------------------------------------------------------


def test_a2_1_clean_limits_rejected_at_parser_and_command(tmp_path: Path) -> None:
    parser = build_parser()
    for bad in (
        ["admin", "clean", "-p", "/tmp/p", "--limit", "0"],
        ["admin", "clean", "-p", "/tmp/p", "--limit", "-1"],
        ["admin", "clean", "-p", "/tmp/p", "--max-work-items", "0"],
        ["admin", "clean", "-p", "/tmp/p", "--max-work-items", "-3"],
    ):
        with redirect_stderr(io.StringIO()), pytest.raises(SystemExit) as exc:
            parser.parse_args(bad)
        assert exc.value.code == 2

    rt, proj, shared_root = _setup_env(tmp_path)
    _commit_terminal_task(shared_root, name="done-1")
    with pytest.raises(UsageError):
        admin_ops.clean_project(shared_root, task_ids=(), max_steps=0)


# ---------------------------------------------------------------------------
# A2 #2: parser rejects repeated -f/--file cleanly
# ---------------------------------------------------------------------------


def test_a2_2_parser_rejects_repeated_manifest_file(tmp_path: Path) -> None:
    parser = build_parser()
    single = parser.parse_args(["run", "-f", "jobs.yml"])
    assert single.manifest_file == "jobs.yml"

    with redirect_stderr(io.StringIO()), pytest.raises(SystemExit) as exc:
        parser.parse_args(["run", "-f", "a.yml", "-f", "b.yml"])
    assert exc.value.code == 2


# ---------------------------------------------------------------------------
# A2 #6: agent config idle-job set preserves --working-directory
# ---------------------------------------------------------------------------


def test_a2_6_idle_job_set_preserves_working_directory(tmp_path: Path) -> None:
    rt, proj, _ = _setup_env(tmp_path)
    work_dir = tmp_path / "idle_work"
    work_dir.mkdir()

    rc1, out1, err1 = _cli(
        [
            "agent",
            "config",
            "idle-job",
            "set",
            "--enable",
            "--command",
            "python idle.py",
            "--working-directory",
            str(work_dir),
        ],
        rt=rt,
        cwd=proj,
    )
    assert rc1 == 0, f"err={err1!r} out={out1!r}"

    rc2, _, err2 = _cli(
        ["agent", "config", "idle-job", "set", "--idle-delay", "600"],
        rt=rt,
        cwd=proj,
    )
    assert rc2 == 0, err2

    rc3, out3, err3 = _cli(["agent", "config", "idle-job", "show", "--json"], rt=rt, cwd=proj)
    assert rc3 == 0, err3
    cfg = json.loads(out3)["config"]
    assert cfg["working_directory"] == str(work_dir)
    assert cfg["idle_delay_seconds"] == 600


# ---------------------------------------------------------------------------
# A1 #17: agent config set/show external VRAM policy & threshold
# ---------------------------------------------------------------------------


def test_a1_17_agent_config_external_vram_wiring(tmp_path: Path) -> None:
    rt, proj, _ = _setup_env(tmp_path)
    rc, out, err = _cli(
        [
            "agent",
            "config",
            "set",
            "--external-vram-policy",
            "skip-busy",
            "--external-vram-threshold-mib",
            "2048",
            "--json",
        ],
        rt=rt,
        cwd=proj,
    )
    assert rc == 0, f"err={err!r} out={out!r}"
    updates = json.loads(out)["updates"]
    assert updates[0]["new_value"]["external_vram_policy"] == "skip-busy"
    assert updates[0]["new_value"]["external_vram_threshold_mib"] == 2048

    rc2, out2, err2 = _cli(["agent", "config", "show", "--json"], rt=rt, cwd=proj)
    assert rc2 == 0, err2
    cfg = json.loads(out2)["config"]
    assert cfg["external_vram_policy"] == "skip-busy"
    assert cfg["external_vram_threshold_mib"] == 2048


# ---------------------------------------------------------------------------
# A2 #16: bulk task move @queued preserves queue_rank order
# ---------------------------------------------------------------------------


def test_a2_16_bulk_move_queued_preserves_queue_rank_order(tmp_path: Path) -> None:
    rt, proj, shared_root = _setup_env(tmp_path)
    pstore = ProjectStore(shared_root, storage=DurableStore())
    act = _actor()
    sub = submit_tasks(
        SubmissionRequest(
            items=(
                SubmissionItemInput(
                    task_id=kernel.TaskId("zzzz00000001"),
                    command=("true",),
                    working_directory=str(proj),
                    lane=kernel.Lane.CPU,
                    requested_gpus=0,
                    requested_cpus=1,
                    name="first-rank",
                    placement=kernel.TaskPlacement(
                        mode=kernel.PlacementMode.MACHINES,
                        machines=(kernel.MachineName("host-a"),),
                    ),
                ),
                SubmissionItemInput(
                    task_id=kernel.TaskId("aaaa00000002"),
                    command=("true",),
                    working_directory=str(proj),
                    lane=kernel.Lane.CPU,
                    requested_gpus=0,
                    requested_cpus=1,
                    name="second-rank",
                    placement=kernel.TaskPlacement(
                        mode=kernel.PlacementMode.MACHINES,
                        machines=(kernel.MachineName("host-a"),),
                    ),
                ),
            ),
        ),
        shared_root=shared_root,
        actor=act,
    )
    assert len(sub.task_ids) == 2
    t_first = pstore.reader.read_task(kernel.TaskId("zzzz00000001"))
    t_second = pstore.reader.read_task(kernel.TaskId("aaaa00000002"))
    assert t_first is not None and t_second is not None
    assert t_first.scheduling.queue_rank < t_second.scheduling.queue_rank

    rc, out, err = _cli(["task", "move", "@queued", "--front", "--json"], rt=rt, cwd=proj)
    assert rc == 0, f"err={err!r} out={out!r}"

    t_first_after = pstore.reader.read_task(kernel.TaskId("zzzz00000001"))
    t_second_after = pstore.reader.read_task(kernel.TaskId("aaaa00000002"))
    assert t_first_after is not None and t_second_after is not None
    assert t_first_after.scheduling.queue_rank < t_second_after.scheduling.queue_rank


# ---------------------------------------------------------------------------
# A2 #17: task placement set --dry-run matches execution validation
# ---------------------------------------------------------------------------


def test_a2_17_placement_set_dry_run_matches_execution(tmp_path: Path) -> None:
    rt, proj, _ = _setup_env(tmp_path)
    rc_s, out_s, err_s = _cli(
        ["run", "--cpu", "--no-activate", "--name", "ungrouped", "--json", "--", "true"],
        rt=rt,
        cwd=proj,
    )
    assert rc_s == 0, err_s
    tid = json.loads(out_s)["task_ids"][0]

    rc_dry, out_dry, _ = _cli(
        ["task", "placement", "set", tid, "--group-pool", "--dry-run", "--json"],
        rt=rt,
        cwd=proj,
    )
    rc_exec, out_exec, _ = _cli(
        ["task", "placement", "set", tid, "--group-pool", "--json"],
        rt=rt,
        cwd=proj,
    )
    assert rc_dry == 1
    assert rc_exec == 1
    assert "group_placement_requires_group" in out_dry
    assert "group_placement_requires_group" in out_exec


# ---------------------------------------------------------------------------
# A2 #18: task list --json includes placement, dependency fields & cursors
# ---------------------------------------------------------------------------


def test_a2_18_task_list_json_fields_and_continuation(tmp_path: Path) -> None:
    rt, proj, shared_root = _setup_env(tmp_path)
    failed_id = _commit_terminal_task(shared_root, name="upstream-cancel")
    rc1, out1, err1 = _cli(
        ["run", "--cpu", "--no-activate", "--name", "t-ready", "--json", "--", "true"],
        rt=rt,
        cwd=proj,
    )
    assert rc1 == 0, f"err={err1!r} out={out1!r}"
    ready_id = json.loads(out1)["task_ids"][0]

    rc2, out2, err2 = _cli(
        ["run", "--cpu", "--no-activate", "--name", "t-wait", "--depends-on", ready_id, "--json", "--", "true"],
        rt=rt,
        cwd=proj,
    )
    assert rc2 == 0, err2
    wait_id = json.loads(out2)["task_ids"][0]

    rc3, out3, err3 = _cli(
        ["run", "--cpu", "--no-activate", "--name", "t-blocked", "--depends-on", failed_id, "--json", "--", "true"],
        rt=rt,
        cwd=proj,
    )
    assert rc3 == 0, err3
    blocked_id = json.loads(out3)["task_ids"][0]

    rc_list, out_list, err_list = _cli(["task", "list", "--limit", "2", "--json"], rt=rt, cwd=proj)
    assert rc_list == 0, err_list
    payload = json.loads(out_list)
    assert payload["has_more"] is True
    assert payload["next_cursor"] is not None
    assert "stop_reason" in payload

    rc_all, out_all, err_all = _cli(["task", "list", "--limit", "20", "--json"], rt=rt, cwd=proj)
    assert rc_all == 0, err_all
    by_id = {row["task_id"]: row for row in json.loads(out_all)["items"]}
    assert by_id[ready_id]["placement"]["mode"] == "machines"
    assert by_id[ready_id]["depends_on_task_ids"] == []
    assert by_id[ready_id]["dependency_state"] == "ready"
    assert by_id[ready_id]["dependency_reasons"] == []

    assert by_id[wait_id]["depends_on_task_ids"] == [ready_id]
    assert by_id[wait_id]["dependency_state"] == "waiting"
    assert by_id[wait_id]["dependency_reasons"] == [{"task_id": ready_id, "reason": "prerequisite_queued"}]

    assert by_id[blocked_id]["depends_on_task_ids"] == [failed_id]
    assert by_id[blocked_id]["dependency_state"] == "blocked"
    assert by_id[blocked_id]["dependency_reasons"] == [{"task_id": failed_id, "reason": "prerequisite_cancelled"}]


# ---------------------------------------------------------------------------
# A2 #21: admin upgrade status -p/--project reachable
# ---------------------------------------------------------------------------


def test_a2_21_admin_upgrade_status_project_reachable(tmp_path: Path) -> None:
    rt, proj, _ = _setup_env(tmp_path)
    rc_static, out_static, err_static = _cli(["admin", "upgrade", "status", "--json"], rt=rt, cwd=proj)
    assert rc_static == 0, err_static
    assert json.loads(out_static)["shared_root"] is None

    rc_proj, out_proj, err_proj = _cli(["admin", "upgrade", "status", "-p", str(proj), "--json"], rt=rt, cwd=tmp_path)
    assert rc_proj == 0, err_proj
    data = json.loads(out_proj)
    assert data["schema_format"] == 7
    assert data["shared_root"] is not None


# ---------------------------------------------------------------------------
# A2 #23: admin repair --retry-intervention & bounded --max-work-items
# ---------------------------------------------------------------------------


def test_a2_23_admin_repair_budget_and_retry_intervention(tmp_path: Path) -> None:
    parser = build_parser()
    for bad in (
        ["admin", "repair", "-p", "/tmp/p", "--max-work-items", "0"],
        ["admin", "repair", "-p", "/tmp/p", "--max-work-items", "65"],
    ):
        with redirect_stderr(io.StringIO()), pytest.raises(SystemExit) as exc:
            parser.parse_args(bad)
        assert exc.value.code == 2

    rt, proj, shared_root = _setup_env(tmp_path)
    pstore = ProjectStore(shared_root, storage=DurableStore())
    act = _actor()
    oid = kernel.OperationId("op-interv-1")
    ostore = ObligationStore(pstore.layout, storage=DurableStore(), locks=pstore.locks)
    enq = ostore.enqueue_obligation(
        obligation_id=oid,
        obligation_kind="task_cleanup",
        target_id="000000000001",
        actor=act,
        tx_id=kernel.TxId("tx-enq-interv-1"),
    )
    assert enq.record is not None
    ostore.commit_obligation_step(
        CommitObligationStepRequest(
            expected_key=enq.record.key,
            tx_id=kernel.TxId("tx-mark-interv-1"),
            next_state="INTERVENTION",
            next_phase="blocked",
            next_cursor={},
            next_due_at=kernel.format_utc_seconds(datetime.now(timezone.utc)),
        ),
        actor=act,
    )

    # Without --retry-intervention, repair is blocked (exit 1).
    rc_blk, out_blk, _ = _cli(["admin", "repair", "-p", str(proj), "--json"], rt=rt, cwd=proj)
    assert rc_blk == 1
    blk_data = json.loads(out_blk)
    assert "blocked_count" in blk_data, out_blk
    assert blk_data["blocked_count"] >= 1

    # Bounded --max-work-items 1 reports incomplete slice (complete=False) without exceeding budget.
    rc_inc, out_inc, _ = _cli(
        ["admin", "repair", "-p", str(proj), "--retry-intervention", "--max-work-items", "1", "--json"],
        rt=rt,
        cwd=proj,
    )
    inc_data = json.loads(out_inc)
    assert "retry_intervention" in inc_data, out_inc
    assert inc_data["retry_intervention"] is True
    assert inc_data["max_work_items"] == 1
    assert inc_data["complete"] is False

    # Strict mode fails on incomplete slice.
    rc_strict, _, _ = _cli(
        ["admin", "repair", "-p", str(proj), "--max-work-items", "1", "--strict", "--json"],
        rt=rt,
        cwd=proj,
    )
    assert rc_strict == 1


# ---------------------------------------------------------------------------
# A2 #24: admin clean --waive-unregistered-machine wired in preview & exec
# ---------------------------------------------------------------------------


def test_a2_24_admin_clean_waive_unregistered_machine(tmp_path: Path) -> None:
    rt, proj, shared_root = _setup_env(tmp_path)
    tid = _commit_terminal_task(shared_root, name="clean-me")

    # Waiving an eligible registered machine fails in both dry-run and execution.
    rc_bad_dry, _, _ = _cli(
        [
            "admin",
            "clean",
            "-p",
            str(proj),
            "--task-id",
            tid,
            "--waive-unregistered-machine",
            "host-a",
            "--dry-run",
            "--json",
        ],
        rt=rt,
        cwd=proj,
    )
    assert rc_bad_dry != 0

    # Waiving an unregistered machine succeeds in dry-run and execution.
    rc_dry, out_dry, err_dry = _cli(
        [
            "admin",
            "clean",
            "-p",
            str(proj),
            "--task-id",
            tid,
            "--waive-unregistered-machine",
            "retired-node",
            "--dry-run",
            "--json",
        ],
        rt=rt,
        cwd=proj,
    )
    assert rc_dry == 0, f"err={err_dry!r} out={out_dry!r}"
    assert json.loads(out_dry)["waived_unregistered_machines"] == ["retired-node"]

    rc_exec, out_exec, err_exec = _cli(
        [
            "admin",
            "clean",
            "-p",
            str(proj),
            "--task-id",
            tid,
            "--waive-unregistered-machine",
            "retired-node",
            "--json",
        ],
        rt=rt,
        cwd=proj,
    )
    assert rc_exec == 0, err_exec
    exec_data = json.loads(out_exec)
    assert len(exec_data["prepared_obligations"]) == 1
    assert exec_data["waived_unregistered_machines"] == ["retired-node"]


def test_admin_clean_waive_offline_machine_cli_preview_and_exec(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import time as _time
    from datetime import timedelta

    from qqtools.plugins.qexp.project import RegisterMachineRequest

    rt, proj, shared_root = _setup_env(tmp_path)
    pstore = ProjectStore(shared_root, storage=DurableStore())
    now_dt = datetime.now(timezone.utc)
    past_dt = now_dt - timedelta(hours=2)

    # Register one live peer and one lease-expired peer.
    pstore.register_machine(
        RegisterMachineRequest(
            machine_name=kernel.MachineName("peer-live"),
            runtime_id=kernel.RuntimeId("2" * 64),
            shared_root=shared_root,
            host_id=kernel.HostId("2" * 64),
            lease_ttl_seconds=600.0,
            now_utc=now_dt,
        ),
        actor=_actor("peer-live"),
    )
    pstore.register_machine(
        RegisterMachineRequest(
            machine_name=kernel.MachineName("peer-dead"),
            runtime_id=kernel.RuntimeId("3" * 64),
            shared_root=shared_root,
            host_id=kernel.HostId("3" * 64),
            lease_ttl_seconds=600.0,
            now_utc=past_dt,
        ),
        actor=_actor("peer-dead"),
    )

    tid_str = _commit_terminal_task(shared_root, name="dead-peer-task", machine="peer-dead")
    tid = kernel.TaskId(tid_str)

    def _healthy_clock(policy=None) -> kernel.ClockObservation:
        return kernel.ClockObservation(
            observation_id="obs-cli-offline-waive",
            provider=kernel.ClockProviderKind.CHRONY,
            observed_at=datetime.now(timezone.utc),
            monotonic_observed_at=_time.monotonic(),
            boot_id=kernel.BootId("00000000-0000-4000-8000-000000000001"),
            lower_error_seconds=0.0,
            upper_error_seconds=0.01,
            max_drift_rate=1e-4,
            provider_margin_seconds=0.005,
        )

    monkeypatch.setattr(admin_ops, "observe_local_clock", _healthy_clock)

    # First run clean without waiver: obligation stalls waiting on peer-dead (host-a is NOT required).
    rc_wait, out_wait, err_wait = _cli(
        ["admin", "clean", "-p", str(proj), "--task-id", tid.value, "--json"],
        rt=rt,
        cwd=proj,
    )
    assert rc_wait == 0, f"err={err_wait!r} out={out_wait!r}"
    wait_data = json.loads(out_wait)
    assert wait_data["obligations_drained"] is False
    assert len(wait_data["waiting_obligations"]) == 1

    # Waiving a live unexpired peer fails in dry-run.
    rc_live_dry, _, _ = _cli(
        [
            "admin",
            "clean",
            "-p",
            str(proj),
            "--task-id",
            tid.value,
            "--waive-offline-machine",
            "peer-live",
            "--dry-run",
            "--json",
        ],
        rt=rt,
        cwd=proj,
    )
    assert rc_live_dry != 0

    # Dry-run without waiver reports the already-prepared task as blocked.
    rc_dry_nowaive, out_dry_nowaive, err_dry_nowaive = _cli(
        [
            "admin",
            "clean",
            "-p",
            str(proj),
            "--task-id",
            tid.value,
            "--dry-run",
            "--json",
        ],
        rt=rt,
        cwd=proj,
    )
    assert rc_dry_nowaive == 0, f"err={err_dry_nowaive!r} out={out_dry_nowaive!r}"
    dry_nowaive = json.loads(out_dry_nowaive)
    assert dry_nowaive["count"] == 0
    assert tid.value in dry_nowaive["blocked_task_ids"]

    # Dry-run with expired peer validates cleanly, marks the pending awaiting_acks task eligible,
    # and reports waived_offline_machines.
    rc_dry, out_dry, err_dry = _cli(
        [
            "admin",
            "clean",
            "-p",
            str(proj),
            "--task-id",
            tid.value,
            "--waive-offline-machine",
            "peer-dead",
            "--dry-run",
            "--json",
        ],
        rt=rt,
        cwd=proj,
    )
    assert rc_dry == 0, f"err={err_dry!r} out={out_dry!r}"
    dry_data = json.loads(out_dry)
    assert dry_data["waived_offline_machines"] == ["peer-dead"]
    assert dry_data["count"] == 1
    assert dry_data["eligible_task_ids"] == [tid.value]
    assert dry_data["blocked_task_ids"] == []
    assert dry_data["skipped"] == {}

    # Re-running clean with --waive-offline-machine peer-dead unblocks and drains the existing obligation.
    rc_exec, out_exec, err_exec = _cli(
        [
            "admin",
            "clean",
            "-p",
            str(proj),
            "--task-id",
            tid.value,
            "--waive-offline-machine",
            "peer-dead",
            "--json",
        ],
        rt=rt,
        cwd=proj,
    )
    assert rc_exec == 0, f"err={err_exec!r} out={out_exec!r}"
    exec_data = json.loads(out_exec)
    assert exec_data["waived_offline_machines"] == ["peer-dead"]
    assert exec_data["obligations_drained"] is True
    assert len(exec_data["completed_obligations"]) == 1
    assert pstore.reader.read_task_tombstone(kernel.TaskId(tid.value), ensure_durable=True) is not None


def test_clean_project_refreshes_reclaimer_clock_across_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Batch clean_project refreshes reclaimer_clock mid-loop when monotonic age crosses half max_age."""
    from datetime import datetime, timedelta, timezone

    from qqtools.plugins.qexp import kernel
    from qqtools.plugins.qexp.app.commands import admin_ops
    from qqtools.plugins.qexp.project import RegisterMachineRequest

    _, _, shared_root = _setup_env(tmp_path)
    act = _actor()
    pstore = ProjectStore(shared_root, storage=DurableStore())
    past = datetime.now(timezone.utc) - timedelta(hours=2)
    pstore.register_machine(
        RegisterMachineRequest(
            machine_name=kernel.MachineName("peer-dead"),
            runtime_id=kernel.RuntimeId("e" * 64),
            shared_root=shared_root,
            host_id=kernel.HostId("3" * 64),
            lease_ttl_seconds=60.0,
            now_utc=past,
        ),
        actor=act,
    )
    tids = [
        kernel.TaskId(_commit_terminal_task(shared_root, name=f"batch-dead-{idx}", machine="peer-dead"))
        for idx in range(2)
    ]
    admin_ops.repair_project(shared_root, machine_name="host-a", actor=act)

    mono_now = [1000.0]
    clock_calls: list[float] = []

    def _fake_mono() -> float:
        return mono_now[0]

    def _fake_observe_clock(*, policy: Any = None) -> kernel.ClockObservation:
        del policy
        clock_calls.append(mono_now[0])
        return kernel.ClockObservation(
            observation_id=f"batch-clk-{len(clock_calls)}",
            provider=kernel.ClockProviderKind.CHRONY,
            observed_at=datetime.now(timezone.utc),
            monotonic_observed_at=mono_now[0],
            boot_id=kernel.BootId("00000000-0000-4000-8000-000000000001"),
            lower_error_seconds=0.0,
            upper_error_seconds=0.01,
            max_drift_rate=1e-4,
            provider_margin_seconds=0.005,
        )

    orig_prepare = ProjectStore.prepare_task_cleanup

    def _slow_prepare(self: ProjectStore, *args: Any, **kwargs: Any) -> Any:
        out = orig_prepare(self, *args, **kwargs)
        # Simulate slow first task pushing monotonic time past half clock_observation_max_age_seconds (15s).
        mono_now[0] += 25.0
        return out

    monkeypatch.setattr(admin_ops, "observe_local_clock", _fake_observe_clock)
    monkeypatch.setattr(admin_ops.time, "monotonic", _fake_mono)
    monkeypatch.setattr(
        "qqtools.plugins.qexp.project.cleanup.time.monotonic",
        _fake_mono,
    )
    monkeypatch.setattr(ProjectStore, "prepare_task_cleanup", _slow_prepare)

    res = admin_ops.clean_project(
        shared_root,
        task_ids=tuple(tids),
        machine_name="host-a",
        waive_offline_machines=("peer-dead",),
        prepare_only=False,
        max_steps=32,
        actor=act,
    )
    assert res["obligations_drained"] is True
    assert len(res["completed_obligations"]) == 2
    assert len(clock_calls) >= 2, f"Expected clock refresh across slow batch, saw calls={clock_calls!r}"


def test_admin_clean_dry_run_exec_parity_replay_unrelated_and_mixed_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M2 parity: dry-run & exec agree on idempotent replay after reconnect, unrelated live peers, and mixed --group."""
    import time as _time
    from datetime import timedelta

    from qqtools.plugins.qexp.app.commands import admin_ops
    from qqtools.plugins.qexp.project import RegisterMachineRequest

    rt, proj, shared_root = _setup_env(tmp_path)
    pstore = ProjectStore(shared_root, storage=DurableStore())
    now_dt = datetime.now(timezone.utc)
    past_dt = now_dt - timedelta(hours=2)

    for idx, (m_str, reg_ts) in enumerate(
        (("peer-d1", past_dt), ("peer-d2", past_dt), ("peer-unused-dead", past_dt), ("peer-live", now_dt)),
        start=2,
    ):
        pstore.register_machine(
            RegisterMachineRequest(
                machine_name=kernel.MachineName(m_str),
                runtime_id=kernel.RuntimeId(f"{idx:064x}"),
                shared_root=shared_root,
                host_id=kernel.HostId(f"{idx:064x}"),
                lease_ttl_seconds=600.0,
                now_utc=reg_ts,
            ),
            actor=_actor(m_str),
        )

    def _healthy_clock(policy=None) -> kernel.ClockObservation:
        return kernel.ClockObservation(
            observation_id="obs-parity-test",
            provider=kernel.ClockProviderKind.CHRONY,
            observed_at=datetime.now(timezone.utc),
            monotonic_observed_at=_time.monotonic(),
            boot_id=kernel.BootId("00000000-0000-4000-8000-000000000001"),
            lower_error_seconds=0.0,
            upper_error_seconds=0.01,
            max_drift_rate=1e-4,
            provider_margin_seconds=0.005,
        )

    monkeypatch.setattr(admin_ops, "observe_local_clock", _healthy_clock)

    # Task requiring both peer-d1 and peer-d2 (prepared through CLI so observation coverage stays verified).
    sub_two = submit_tasks(
        SubmissionRequest(
            items=(
                SubmissionItemInput(
                    name="two-dead-peers",
                    command=("true",),
                    working_directory=str(shared_root.parent),
                    lane=kernel.Lane.CPU,
                    requested_gpus=0,
                    requested_cpus=1,
                    placement=kernel.TaskPlacement(
                        mode=kernel.PlacementMode.MACHINES,
                        machines=(kernel.MachineName("peer-d1"), kernel.MachineName("peer-d2")),
                    ),
                ),
            ),
        ),
        shared_root=shared_root,
        actor=_actor("host-a"),
    )
    t_two = kernel.TaskId(sub_two.task_ids[0])
    assert cancel_tasks(shared_root, (t_two.value,), actor=_actor("host-a")).applied_count == 1
    rc_prep, out_prep, err_prep = _cli(
        ["admin", "clean", "-p", str(proj), "--task-id", t_two.value, "--json"],
        rt=rt,
        cwd=proj,
    )
    assert rc_prep == 0, f"err={err_prep!r} out={out_prep!r}"

    # Waive peer-d1 via CLI (still waiting on peer-d2).
    rc_w1, out_w1, err_w1 = _cli(
        ["admin", "clean", "-p", str(proj), "--task-id", t_two.value, "--waive-offline-machine", "peer-d1", "--json"],
        rt=rt,
        cwd=proj,
    )
    assert rc_w1 == 0, f"err={err_w1!r} out={out_w1!r}"
    assert json.loads(out_w1)["applied_waived_offline_machines"] == ["peer-d1"]

    # Now peer-d1 reconnects and renews its lease (becomes LIVE again!).
    reg_d1 = pstore.reader.read_machine_registration(kernel.MachineName("peer-d1"))
    assert reg_d1 is not None
    pstore.register_machine(
        RegisterMachineRequest(
            machine_name=kernel.MachineName("peer-d1"),
            runtime_id=reg_d1.runtime_id,
            shared_root=shared_root,
            host_id=kernel.HostId("2" * 64),
            registration_generation=reg_d1.registration_generation,
            lease_ttl_seconds=600.0,
            now_utc=datetime.now(timezone.utc),
        ),
        actor=_actor("peer-d1"),
    )

    # Parity 1: Replaying --waive-offline-machine peer-d1 after peer-d1 reconnected succeeds in BOTH dry-run & exec.
    rc_dry_replay, out_dry_replay, err_dry_replay = _cli(
        [
            "admin",
            "clean",
            "-p",
            str(proj),
            "--task-id",
            t_two.value,
            "--waive-offline-machine",
            "peer-d1",
            "--dry-run",
            "--json",
        ],
        rt=rt,
        cwd=proj,
    )
    assert rc_dry_replay == 0, f"dry-run replay should succeed after reconnect: err={err_dry_replay!r}"
    rc_exec_replay, _, err_exec_replay = _cli(
        ["admin", "clean", "-p", str(proj), "--task-id", t_two.value, "--waive-offline-machine", "peer-d1", "--json"],
        rt=rt,
        cwd=proj,
    )
    assert rc_exec_replay == 0, f"exec replay should succeed after reconnect: err={err_exec_replay!r}"

    # Parity 2: Unrelated live peer rejected in BOTH dry-run AND execution.
    rc_dry_unrel, _, _ = _cli(
        [
            "admin",
            "clean",
            "-p",
            str(proj),
            "--task-id",
            t_two.value,
            "--waive-offline-machine",
            "peer-live",
            "--dry-run",
            "--json",
        ],
        rt=rt,
        cwd=proj,
    )
    rc_exec_unrel, _, _ = _cli(
        [
            "admin",
            "clean",
            "-p",
            str(proj),
            "--task-id",
            t_two.value,
            "--waive-offline-machine",
            "peer-live",
            "--json",
        ],
        rt=rt,
        cwd=proj,
    )
    assert rc_dry_unrel != 0 and rc_exec_unrel != 0

    # Complete t_two by waiving peer-d2 so Parity 3 starts with a clean outbox.
    rc_w2, out_w2, err_w2 = _cli(
        ["admin", "clean", "-p", str(proj), "--task-id", t_two.value, "--waive-offline-machine", "peer-d2", "--json"],
        rt=rt,
        cwd=proj,
    )
    assert rc_w2 == 0, f"err={err_w2!r} out={out_w2!r}"
    assert json.loads(out_w2)["obligations_drained"] is True

    # Parity 3: Mixed --group CLI clean (one task needing peer-d2, one unclaimed group task needing no peers)
    # + unused expired peer: drains both tasks and reports only effective applied_waived_offline_machines.
    create_group(shared_root, "grp-mix", workers={"host-a": {}, "peer-d2": {}}, actor=_actor("host-a"))
    sub_unclaimed = submit_tasks(
        SubmissionRequest(
            target_group=kernel.GroupName("grp-mix"),
            items=(
                SubmissionItemInput(
                    name="grp-mix-unclaimed",
                    command=("echo", "ok"),
                    working_directory="/tmp",
                    lane=kernel.Lane.CPU,
                    requested_gpus=0,
                    requested_cpus=1,
                    placement=kernel.TaskPlacement(kernel.PlacementMode.GROUP),
                ),
            ),
        ),
        shared_root=shared_root,
        actor=_actor("host-a"),
    )
    t_grp_unclaimed = kernel.TaskId(sub_unclaimed.task_ids[0])
    assert cancel_tasks(shared_root, (t_grp_unclaimed.value,), actor=_actor("host-a")).applied_count == 1

    sub_peer = submit_tasks(
        SubmissionRequest(
            target_group=kernel.GroupName("grp-mix"),
            items=(
                SubmissionItemInput(
                    name="grp-mix-peer-d2",
                    command=("echo", "ok"),
                    working_directory="/tmp",
                    lane=kernel.Lane.CPU,
                    requested_gpus=0,
                    requested_cpus=1,
                    placement=kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (kernel.MachineName("peer-d2"),)),
                ),
            ),
        ),
        shared_root=shared_root,
        actor=_actor("host-a"),
    )
    t_grp_peer = kernel.TaskId(sub_peer.task_ids[0])
    assert cancel_tasks(shared_root, (t_grp_peer.value,), actor=_actor("host-a")).applied_count == 1
    for _ in range(5):
        rc_rep, out_rep, err_rep = _cli(
            ["admin", "repair", "-p", str(proj), "--max-work-items", "64", "--json"], rt=rt, cwd=proj
        )
        assert rc_rep == 0, f"repair err={err_rep!r} out={out_rep!r}"
        if not json.loads(out_rep).get("rerun_required"):
            break

    rc_grp_dry, out_grp_dry, err_grp_dry = _cli(
        [
            "admin",
            "clean",
            "-p",
            str(proj),
            "--group",
            "grp-mix",
            "--older-than",
            "0s",
            "--waive-offline-machine",
            "peer-d2",
            "--waive-offline-machine",
            "peer-unused-dead",
            "--dry-run",
            "--json",
        ],
        rt=rt,
        cwd=proj,
    )
    assert rc_grp_dry == 0, f"err={err_grp_dry!r} out={out_grp_dry!r}"
    assert json.loads(out_grp_dry)["count"] == 2

    rc_grp, out_grp, err_grp = _cli(
        [
            "admin",
            "clean",
            "-p",
            str(proj),
            "--group",
            "grp-mix",
            "--older-than",
            "0s",
            "--waive-offline-machine",
            "peer-d2",
            "--waive-offline-machine",
            "peer-unused-dead",
            "--json",
        ],
        rt=rt,
        cwd=proj,
    )
    assert rc_grp == 0, f"err={err_grp!r} out={out_grp!r}"
    res_grp = json.loads(out_grp)
    assert res_grp["obligations_drained"] is True, f"res_grp={res_grp!r}"
    assert len(res_grp["completed_obligations"]) == 2
    assert res_grp["waived_offline_machines"] == ["peer-d2", "peer-unused-dead"]
    assert res_grp["applied_waived_offline_machines"] == ["peer-d2"]
    assert pstore.reader.read_task_tombstone(t_grp_unclaimed, ensure_durable=True) is not None
    assert pstore.reader.read_task_tombstone(t_grp_peer, ensure_durable=True) is not None

    # R3 M2: Cross-obligation mixed batch where peer-d1 is ALREADY satisfied on Task A (and now LIVE)
    # while peer-d1 is UNRELATED on Task B (both awaiting offline peer-d2).
    # Both dry-run (validate_clean_waivers) and execution (clean_project) MUST reject live peer-d1
    # AND execution MUST NOT partially commit peer-d2 waiver on Task A!
    t_a_str = _commit_terminal_task(shared_root, name="mix-exist-a", machine="peer-d2")
    t_b_str = _commit_terminal_task(shared_root, name="mix-exist-b", machine="peer-d2")
    t_a, t_b = kernel.TaskId(t_a_str), kernel.TaskId(t_b_str)
    # Re-expire peer-d1 briefly so we can legitimately waive peer-d1 on Task A, then bring peer-d1 back online.
    pstore.register_machine(
        RegisterMachineRequest(
            machine_name=kernel.MachineName("peer-d1"),
            runtime_id=reg_d1.runtime_id,
            shared_root=shared_root,
            host_id=kernel.HostId("2" * 64),
            registration_generation=reg_d1.registration_generation,
            lease_ttl_seconds=60.0,
            now_utc=past_dt,
        ),
        actor=_actor("peer-d1"),
    )
    prep_a = pstore.prepare_task_cleanup(
        admin_ops.CleanupPrepareRequest(
            task_id=t_a,
            participating_machines=(kernel.MachineName("peer-d1"), kernel.MachineName("peer-d2")),
            operator_waived_offline_machine={"peer-d1": "cli_admin_clean_offline_waiver:actor=host-a"},
        ),
        actor=_actor("host-a"),
        reclaimer_clock=_healthy_clock(),
    )
    pstore.prepare_task_cleanup(
        admin_ops.CleanupPrepareRequest(task_id=t_b),
        actor=_actor("host-a"),
    )
    # Bring peer-d1 back LIVE.
    pstore.register_machine(
        RegisterMachineRequest(
            machine_name=kernel.MachineName("peer-d1"),
            runtime_id=reg_d1.runtime_id,
            shared_root=shared_root,
            host_id=kernel.HostId("2" * 64),
            registration_generation=reg_d1.registration_generation,
            lease_ttl_seconds=600.0,
            now_utc=datetime.now(timezone.utc),
        ),
        actor=_actor("peer-d1"),
    )
    with pytest.raises(kernel.ConflictError) as exc_dry_mix:
        admin_ops.validate_clean_waivers(
            shared_root,
            task_ids=(t_a, t_b),
            waive_offline_machines=("peer-d1", "peer-d2"),
            machine_name="host-a",
            actor=_actor("host-a"),
        )
    assert exc_dry_mix.value.code == "cannot_waive_eligible_machine"

    with pytest.raises(kernel.ConflictError) as exc_exec_mix:
        admin_ops.clean_project(
            shared_root,
            task_ids=(t_a, t_b),
            machine_name="host-a",
            waive_offline_machines=("peer-d1", "peer-d2"),
            prepare_only=True,
            actor=_actor("host-a"),
        )
    assert exc_exec_mix.value.code == "cannot_waive_eligible_machine"
    # Task A must NOT have had peer-d2 partially committed before Task B rejected peer-d1!
    obl_a_after = pstore.reader.read_obligation_item(prep_a.obligation_id, ensure_durable=True)
    assert obl_a_after is not None and "peer-d2" not in obl_a_after.payload.get("acknowledgements", {})


# ---------------------------------------------------------------------------
# A2 #28: group list pagination does not terminate early at >256/300 groups
# ---------------------------------------------------------------------------


def test_a2_28_group_list_pagination_beyond_300(tmp_path: Path) -> None:
    rt, proj, shared_root = _setup_env(tmp_path)
    act = _actor()
    for i in range(301):
        create_group(shared_root, f"grp-{i:03d}", actor=act)

    seen: list[str] = []
    cursor: str | None = None
    pages = 0
    while True:
        cmd = ["group", "list", "--all", "--page-size", "50", "--json"]
        if cursor is not None:
            cmd.extend(["--cursor", cursor])
        rc, out, err = _cli(cmd, rt=rt, cwd=proj)
        assert rc == 0, f"err={err!r} out={out!r}"
        data = json.loads(out)
        pages += 1
        rows = data.get("groups") if "groups" in data else data["items"]
        seen.extend(g.get("group_name") or g["name"] for g in rows)
        if data.get("total_count") is not None:
            assert data["total_count"] == 301
        if not data["has_more"]:
            assert data["next_cursor"] is None
            break
        assert isinstance(data["next_cursor"], str) and data["next_cursor"]
        assert data["next_cursor"] != cursor
        cursor = data["next_cursor"]

    assert pages == 7
    assert len(seen) == 301
    assert len(set(seen)) == 301


# ---------------------------------------------------------------------------
# A2 #30: project config show includes redacted notification & per-section errors
# ---------------------------------------------------------------------------


def test_a2_30_project_config_show_includes_redacted_notification(tmp_path: Path) -> None:
    rt, proj, shared_root = _setup_env(tmp_path)
    pstore = ProjectStore(shared_root, storage=DurableStore())
    pid = pstore.reader.read_project_identity().project_id.value

    rc1, out1, err1 = _cli(["project", "config", "show", "--json"], rt=rt, cwd=proj)
    assert rc1 == 0, f"err={err1!r} out={out1!r}"
    cfg = json.loads(out1)
    assert set(("lease", "progress", "launch_handoff", "notification")).issubset(cfg.keys())

    # Corrupt project notification override file to verify per-section error isolation.
    notif_path = notif_store._scope_path(rt, "project", pid)
    notif_path.parent.mkdir(parents=True, exist_ok=True)
    notif_path.write_text("{corrupt-json", encoding="utf-8")

    rc2, out2, _ = _cli(["project", "config", "show", "--json"], rt=rt, cwd=proj)
    assert rc2 == 1
    cfg2 = json.loads(out2)
    assert cfg2["complete"] is False
    assert "notification" in cfg2["errors"]
    assert "ttl_seconds" in cfg2["lease"]


# ---------------------------------------------------------------------------
# R1 #1: idle-job set --working-directory "" clears working_directory
# ---------------------------------------------------------------------------


def test_idle_job_set_empty_working_directory_clears_value(tmp_path: Path) -> None:
    rt, proj, _ = _setup_env(tmp_path)

    rc_set, out_set, err_set = _cli(
        ["agent", "config", "idle-job", "set", "--command", "echo ok", "--working-directory", "/tmp", "--json"],
        rt=rt,
        cwd=proj,
    )
    assert rc_set == 0, f"err={err_set!r} out={out_set!r}"
    rc_s1, out_s1, err_s1 = _cli(["agent", "config", "idle-job", "show", "--json"], rt=rt, cwd=proj)
    assert rc_s1 == 0, f"err={err_s1!r} out={out_s1!r}"
    assert json.loads(out_s1)["config"]["working_directory"] == "/tmp"

    # Omitting --working-directory preserves the existing value.
    rc_keep, out_keep, err_keep = _cli(
        ["agent", "config", "idle-job", "set", "--idle-delay", "120", "--json"],
        rt=rt,
        cwd=proj,
    )
    assert rc_keep == 0, f"err={err_keep!r} out={out_keep!r}"
    rc_s2, out_s2, err_s2 = _cli(["agent", "config", "idle-job", "show", "--json"], rt=rt, cwd=proj)
    assert rc_s2 == 0, f"err={err_s2!r} out={out_s2!r}"
    assert json.loads(out_s2)["config"]["working_directory"] == "/tmp"

    # Passing "" clears working_directory to null.
    rc_clr, out_clr, err_clr = _cli(
        ["agent", "config", "idle-job", "set", "--working-directory", "", "--json"],
        rt=rt,
        cwd=proj,
    )
    assert rc_clr == 0, f"err={err_clr!r} out={out_clr!r}"

    rc_show, out_show, err_show = _cli(["agent", "config", "idle-job", "show", "--json"], rt=rt, cwd=proj)
    assert rc_show == 0, f"err={err_show!r} out={out_show!r}"
    show_cfg = json.loads(out_show)["config"]
    assert show_cfg["working_directory"] is None
    assert show_cfg["command"] == "echo ok"
