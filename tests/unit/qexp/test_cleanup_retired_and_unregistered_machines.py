"""End-to-end integration tests for cleanup waivers on retired, superseded, and unregistered peers."""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.agent.context import MachineRuntime, cleanup_capture_roots, resolve_execution_context
from qqtools.plugins.qexp.agent.setup import initialize_machine, initialize_project, register_projects
from qqtools.plugins.qexp.authority import AuthoritySupervisor
from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.commands.cleanup import _finalize_cleanup_if_ready, clean, reconcile_cleanup_operations
from qqtools.plugins.qexp.commands.task import submit
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.doctor import verify_integrity
from qqtools.plugins.qexp.layout import ensure_machine_layout, save_machine_registration
from qqtools.plugins.qexp.runtime.cleanup_maintenance import advance_cleanup_maintenance_step
from qqtools.plugins.qexp.runtime.cleanup_waivers import (
    WAIVED_REASON_MACHINE_RETIRED,
    WAIVED_REASON_MACHINE_SUPERSEDED,
    WAIVED_REASON_UNREGISTERED_MACHINE,
)
from qqtools.plugins.qexp.runtime.maintenance_hooks import maintenance_hooks
from qqtools.plugins.qexp.runtime.operation_store import locate_operation_path
from qqtools.plugins.qexp.runtime.paths import (
    attempt_path,
    local_paths,
    machine_registration_path,
    shared_paths,
    task_path,
)
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.scheduling.offline_authority import fail_attempt
from tests.helpers.qexp.scheduling import claim_task


def _run_cli(
    runtime: MachineRuntime,
    argv: list[str],
    capsys: pytest.CaptureFixture[str],
) -> tuple[int, str, str]:
    capsys.readouterr()
    code = main(["--machine-runtime-root", str(runtime.root), *argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _run_cli_json(
    runtime: MachineRuntime,
    argv: list[str],
    capsys: pytest.CaptureFixture[str],
) -> tuple[int, dict[str, Any], str]:
    code, out, err = _run_cli(runtime, [*argv, "--json"], capsys)
    return code, json.loads(out), err


def _setup_multi_machine_project(
    tmp_path: Path,
    peer_names: tuple[str, ...] = ("g2", "g3", "g4"),
) -> tuple[Path, MachineRuntime, RootConfig, dict[str, MachineRuntime]]:
    project_root = tmp_path / "project"
    initialize_project(project_root)

    g1_runtime = MachineRuntime(tmp_path / "runtimes" / "g1")
    initialize_machine(g1_runtime, "g1")
    register_projects(g1_runtime, [project_root])
    g1_binding = g1_runtime.resolve_project_binding(project_root / ".qexp")
    assert g1_binding is not None
    g1_context = resolve_execution_context(g1_binding.root_config(), machine_runtime_root=g1_runtime.root)
    ensure_machine_layout(g1_context.local_cfg)

    peers: dict[str, MachineRuntime] = {}
    for name in peer_names:
        peer_rt = MachineRuntime(tmp_path / "runtimes" / name)
        initialize_machine(peer_rt, name)
        register_projects(peer_rt, [project_root])
        peers[name] = peer_rt

    return project_root, g1_runtime, g1_context.local_cfg, peers


def _create_failed_task_on_machine(
    project_cfg: RootConfig,
    machine_name: str,
    *,
    reservation_root: Path,
    working_dir: Path,
) -> tuple[str, str]:
    peer_cfg = RootConfig.from_canonical_paths(
        project_cfg.shared_root,
        project_cfg.project_root,
        machine_name,
        reservation_root,
    )
    ensure_machine_layout(peer_cfg)
    task = submit(peer_cfg, ["true"], working_dir=working_dir)
    attempt = claim_task(peer_cfg, task.task_id, [0], reservation_runtime_root=reservation_root)
    assert attempt is not None
    assert fail_attempt(
        peer_cfg,
        task.task_id,
        attempt.attempt_id,
        attempt.current_fencing_token,
        "test_failure",
        reservation_runtime_root=reservation_root,
    )
    return task.task_id, attempt.attempt_id


def _retire_peer_via_cli(
    actor_runtime: MachineRuntime,
    project_root: Path,
    peer_name: str,
    capsys: pytest.CaptureFixture[str],
) -> dict[str, Any]:
    reg_path = machine_registration_path(project_root / ".qexp", peer_name)
    envelope = read_json(reg_path)
    envelope["registration"]["eligibility_expires_at"] = "2000-01-01T00:00:00Z"
    atomic_replace(reg_path, envelope)

    code, plan, err = _run_cli_json(
        actor_runtime,
        ["admin", "retire", str(project_root), "--machine", peer_name, "--plan"],
        capsys,
    )
    assert code == 0, err
    assert plan["status"] == "preview"
    plan_id = plan["plan_id"]
    assert isinstance(plan_id, str) and plan_id

    code, applied, err = _run_cli_json(
        actor_runtime,
        ["admin", "retire", str(project_root), "--machine", peer_name, "--apply", plan_id],
        capsys,
    )
    assert code == 0, err
    assert applied["status"] == "retired"
    return read_json(reg_path)["registration"]


def _drive_cleanup_maintenance_to_settlement(
    cfg: RootConfig,
    task_id: str,
    operation_id: str,
    *,
    reservation_runtime_root: Path,
    initial_cursor: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cursor: dict[str, Any] = dict(initial_cursor or {})
    with maintenance_hooks(capture_roots_resolver=cleanup_capture_roots):
        for _ in range(128):
            step = advance_cleanup_maintenance_step(
                cfg,
                task_id,
                operation_id,
                cursor,
                reservation_runtime_root=reservation_runtime_root,
            )
            if step["state"] in {"completed", "waiting", "intervention"}:
                return step
            cursor = dict(step["cursor"])
    raise AssertionError("advance_cleanup_maintenance_step did not settle within 128 steps")


def test_cli_clean_auto_waives_retired_peer_and_satisfies_returning_authority_tombstone(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project_root, g1_runtime, g1_cfg, peers = _setup_multi_machine_project(tmp_path, peer_names=("g3",))
    g3_runtime = peers["g3"]
    task_id, attempt_id = _create_failed_task_on_machine(
        g1_cfg,
        "g3",
        reservation_root=g3_runtime.root,
        working_dir=tmp_path,
    )

    retired_reg = _retire_peer_via_cli(g1_runtime, project_root, "g3", capsys)

    # Dry-run previews automatic retired-peer waiver in both JSON and human output.
    code, preview_json, err = _run_cli_json(
        g1_runtime,
        ["admin", "clean", "-p", str(project_root), "--task-id", task_id, "--dry-run"],
        capsys,
    )
    assert code == 0, err
    assert preview_json["outcome"] == "preview"
    assert preview_json["waiver_preview"] == {task_id: {"g3": WAIVED_REASON_MACHINE_RETIRED}}

    code, preview_human, err = _run_cli(
        g1_runtime,
        ["admin", "clean", "-p", str(project_root), "--task-id", task_id, "--dry-run"],
        capsys,
    )
    assert code == 0, err
    assert f"waive g3 ({WAIVED_REASON_MACHINE_RETIRED})" in preview_human
    assert task_path(g1_cfg.shared_root, task_id).exists()

    # Apply via real CLI completes immediately without waiting for g3.
    code, clean_json, err = _run_cli_json(
        g1_runtime,
        ["admin", "clean", "-p", str(project_root), "--task-id", task_id],
        capsys,
    )
    assert code == 0, err
    assert clean_json["outcome"] == "completed"
    assert clean_json["removed_task_ids"] == [task_id]
    assert clean_json["pending_task_ids"] == []
    assert not task_path(g1_cfg.shared_root, task_id).exists()
    assert not attempt_path(g1_cfg.shared_root, task_id, 1).exists()

    tombstone_path = locate_operation_path(g1_cfg, "cleanup", task_id)
    tombstone = read_json(tombstone_path)["cleanup"]
    assert tombstone["state"] == "completed"
    assert tombstone["required_machines"] == ["g1", "g3"]
    assert tombstone["pending_machines"] == []
    g3_ack = tombstone["acknowledgements"]["g3"]
    assert g3_ack["waived"] is True
    assert g3_ack["waived_reason"] == WAIVED_REASON_MACHINE_RETIRED
    assert g3_ack["waived_by_machine"] == "g1"
    assert g3_ack["removed"] == []
    assert isinstance(g3_ack["acknowledged_at"], str) and g3_ack["acknowledged_at"]
    assert g3_ack["retired_at"] == retired_reg["retired_at"]
    assert g3_ack["retired_generation"] == retired_reg["retired_generation"]

    # Returning retired machine g3 verifies the completed cleanup tombstone in AuthoritySupervisor.
    g3_binding = g3_runtime.resolve_project_binding(project_root / ".qexp")
    assert g3_binding is not None
    g3_cfg = g3_binding.root_config()
    ensure_machine_layout(g3_cfg)
    obs_path = local_paths(g3_cfg.runtime_root)["observations"] / f"{attempt_id}.json"
    atomic_replace(
        obs_path,
        {
            "exit_observation": {
                "protocol_version": 1,
                "task_id": task_id,
                "attempt_id": attempt_id,
                "observed_exit_code": 1,
            }
        },
    )
    cleanup_req = AuthoritySupervisor(
        g3_cfg,
        reservation_runtime_root=g3_runtime.root,
    )._cleanup_request(task_id, attempt_id)
    assert cleanup_req is not None
    assert cleanup_req.identity == attempt_id
    assert cleanup_req.receipt["basis"] == "completed_task_cleanup"

    check = verify_integrity(g1_cfg, reservation_runtime_root=g1_runtime.root)
    while not check["complete"]:
        check = verify_integrity(g1_cfg, reservation_runtime_root=g1_runtime.root)
    assert check["healthy"] is True


def test_stuck_waiting_ack_operations_unblock_across_all_reconciliation_paths_after_retirement(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project_root, g1_runtime, g1_cfg, peers = _setup_multi_machine_project(tmp_path, peer_names=("g3",))
    g3_runtime = peers["g3"]

    task_ids = [
        _create_failed_task_on_machine(g1_cfg, "g3", reservation_root=g3_runtime.root, working_dir=tmp_path)[0]
        for _ in range(4)
    ]

    # Before g3 is retired (still eligible), starting cleanup leaves all 4 operations stuck in waiting_ack.
    for tid in task_ids:
        code, waiting_res, err = _run_cli_json(
            g1_runtime,
            ["admin", "clean", "-p", str(project_root), "--task-id", tid],
            capsys,
        )
        assert code == 0, err
        assert waiting_res["outcome"] == "waiting"
        assert waiting_res["pending_task_ids"] == [tid]
        op_before = read_json(locate_operation_path(g1_cfg, "cleanup", tid))["cleanup"]
        assert op_before["state"] == "waiting_ack"
        assert op_before["pending_machines"] == ["g3"]
        assert task_path(g1_cfg.shared_root, tid).exists()

    # Now retire g3 via real CLI.
    _retire_peer_via_cli(g1_runtime, project_root, "g3", capsys)

    # Path 1: _finalize_cleanup_if_ready recomputes waivers instead of trusting cached pending_machines=["g3"].
    t0 = task_ids[0]
    op0_path = locate_operation_path(g1_cfg, "cleanup", t0)
    removed0 = _finalize_cleanup_if_ready(g1_cfg, op0_path)
    assert removed0
    assert not task_path(g1_cfg.shared_root, t0).exists()
    assert read_json(locate_operation_path(g1_cfg, "cleanup", t0))["cleanup"]["state"] == "completed"

    # Path 2: advance_cleanup_maintenance_step from await_ack stage unblocks t1.
    t1 = task_ids[1]
    op1 = read_json(locate_operation_path(g1_cfg, "cleanup", t1))["cleanup"]
    step1 = _drive_cleanup_maintenance_to_settlement(
        g1_cfg,
        t1,
        op1["operation_id"],
        reservation_runtime_root=g1_runtime.root,
    )
    assert step1["state"] == "completed"
    assert not task_path(g1_cfg.shared_root, t1).exists()
    tomb1 = read_json(locate_operation_path(g1_cfg, "cleanup", t1))["cleanup"]
    assert tomb1["state"] == "completed"
    assert tomb1["acknowledgements"]["g3"]["waived_reason"] == WAIVED_REASON_MACHINE_RETIRED

    # Path 3: direct reconcile_cleanup_operations(limit=1) unblocks one remaining active operation.
    reconciled = reconcile_cleanup_operations(
        g1_cfg,
        reservation_runtime_root=g1_runtime.root,
        limit=1,
    )
    assert len(reconciled) == 1
    assert reconciled[0]["state"] == "completed"
    reconciled_tid = reconciled[0]["task_id"]
    assert reconciled_tid in {task_ids[2], task_ids[3]}
    remaining_tid = task_ids[3] if reconciled_tid == task_ids[2] else task_ids[2]
    assert not task_path(g1_cfg.shared_root, reconciled_tid).exists()
    assert task_path(g1_cfg.shared_root, remaining_tid).exists()

    # Path 4: real CLI `qexp admin clean --task-id <remaining_tid>` unblocks the final stuck operation.
    code, unblocked_res, err = _run_cli_json(
        g1_runtime,
        ["admin", "clean", "-p", str(project_root), "--task-id", remaining_tid],
        capsys,
    )
    assert code == 0, err
    assert unblocked_res["outcome"] == "completed"
    assert unblocked_res["removed_task_ids"] == [remaining_tid]
    assert not task_path(g1_cfg.shared_root, remaining_tid).exists()
    for tid in (task_ids[2], task_ids[3]):
        tomb = read_json(locate_operation_path(g1_cfg, "cleanup", tid))["cleanup"]
        assert tomb["state"] == "completed"
        assert tomb["pending_machines"] == []
        assert tomb["acknowledgements"]["g3"]["waived_reason"] == WAIVED_REASON_MACHINE_RETIRED


def test_superseded_peer_is_auto_waived_while_eligible_and_expired_peers_remain_fail_closed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project_root, g1_runtime, g1_cfg, peers = _setup_multi_machine_project(
        tmp_path,
        peer_names=("g2", "g2exp", "g4"),
    )

    superseded_tid, _ = _create_failed_task_on_machine(
        g1_cfg,
        "g4",
        reservation_root=peers["g4"].root,
        working_dir=tmp_path,
    )
    eligible_tid, _ = _create_failed_task_on_machine(
        g1_cfg,
        "g2",
        reservation_root=peers["g2"].root,
        working_dir=tmp_path,
    )
    expired_tid, _ = _create_failed_task_on_machine(
        g1_cfg,
        "g2exp",
        reservation_root=peers["g2exp"].root,
        working_dir=tmp_path,
    )

    # Transition g4 registration to superseded, and expire g2exp without retiring it.
    g4_reg_path = machine_registration_path(g1_cfg.shared_root, "g4")
    g4_doc = read_json(g4_reg_path)
    g4_doc["registration"].update(
        {
            "state": "superseded",
            "superseded_at": "2026-12-13T20:00:00Z",
            "superseded_by_machine": "g4-renamed",
            "superseded_by_generation": "gen-g4-next",
        }
    )
    save_machine_registration(
        RootConfig.from_canonical_paths(g1_cfg.shared_root, g1_cfg.project_root, "g4", peers["g4"].root),
        g4_doc,
    )

    g2exp_reg_path = machine_registration_path(g1_cfg.shared_root, "g2exp")
    g2exp_doc = read_json(g2exp_reg_path)
    g2exp_doc["registration"]["eligibility_expires_at"] = "2000-01-01T00:00:00Z"
    atomic_replace(g2exp_reg_path, g2exp_doc)

    # Superseded peer task cleans immediately and records machine_superseded provenance.
    code, sup_res, err = _run_cli_json(
        g1_runtime,
        ["admin", "clean", "-p", str(project_root), "--task-id", superseded_tid],
        capsys,
    )
    assert code == 0, err
    assert sup_res["outcome"] == "completed"
    assert not task_path(g1_cfg.shared_root, superseded_tid).exists()
    sup_tomb = read_json(locate_operation_path(g1_cfg, "cleanup", superseded_tid))["cleanup"]
    assert sup_tomb["required_machines"] == ["g1", "g4"]
    assert sup_tomb["acknowledgements"]["g4"]["waived"] is True
    assert sup_tomb["acknowledgements"]["g4"]["waived_reason"] == WAIVED_REASON_MACHINE_SUPERSEDED
    assert sup_tomb["acknowledgements"]["g4"]["superseded_by_machine"] == "g4-renamed"
    assert sup_tomb["acknowledgements"]["g4"]["superseded_by_generation"] == "gen-g4-next"

    # Eligible offline peer g2 and un-retired expired peer g2exp both fail closed in waiting_ack.
    for blocked_tid, expected_peer in ((eligible_tid, "g2"), (expired_tid, "g2exp")):
        code, res, err = _run_cli_json(
            g1_runtime,
            ["admin", "clean", "-p", str(project_root), "--task-id", blocked_tid],
            capsys,
        )
        assert code == 0, err
        assert res["outcome"] == "waiting"
        assert res["pending_task_ids"] == [blocked_tid]
        assert task_path(g1_cfg.shared_root, blocked_tid).exists()

        op_path = locate_operation_path(g1_cfg, "cleanup", blocked_tid)
        op = read_json(op_path)["cleanup"]
        assert op["state"] == "waiting_ack"
        assert op["pending_machines"] == [expected_peer]
        assert expected_peer not in op["acknowledgements"]

        # Re-running maintenance step and finalizer also stay fail-closed.
        assert _finalize_cleanup_if_ready(g1_cfg, op_path) == []
        step = _drive_cleanup_maintenance_to_settlement(
            g1_cfg,
            blocked_tid,
            op["operation_id"],
            reservation_runtime_root=g1_runtime.root,
        )
        assert step["state"] == "waiting"
        assert step["reason"] == "cleanup_acknowledgement_pending"
        assert task_path(g1_cfg.shared_root, blocked_tid).exists()


def test_advance_cleanup_maintenance_step_auto_waives_retired_peer_from_local_preparing_stage(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project_root, g1_runtime, g1_cfg, peers = _setup_multi_machine_project(tmp_path, peer_names=("g3",))
    task_id, _ = _create_failed_task_on_machine(
        g1_cfg,
        "g3",
        reservation_root=peers["g3"].root,
        working_dir=tmp_path,
    )

    # Start cleanup operation BEFORE retiring g3 and without running convenience reconciler,
    # leaving the operation in 'preparing' with neither g1 nor g3 acknowledged yet.
    from qqtools.plugins.qexp.commands.cleanup import _cleanup_start_locks, _start_cleanup_operation
    from qqtools.plugins.qexp.runtime.tasks import load_task

    task = load_task(g1_cfg, task_id)
    with _cleanup_start_locks(g1_cfg, task):
        started = _start_cleanup_operation(g1_cfg, task)["cleanup"]
    assert started["state"] == "preparing"
    assert started["acknowledgements"] == {}
    assert started["pending_machines"] == ["g1", "g3"]

    # Retire g3 while g1 still has not acknowledged, so cleanup_maintenance.py's local-preparing branch
    # (before await_ack) must perform the automatic waiver.
    _retire_peer_via_cli(g1_runtime, project_root, "g3", capsys)

    cursor: dict[str, Any] = {}
    with maintenance_hooks(capture_roots_resolver=cleanup_capture_roots):
        for _ in range(64):
            step = advance_cleanup_maintenance_step(
                g1_cfg,
                task_id,
                started["operation_id"],
                cursor,
                reservation_runtime_root=g1_runtime.root,
            )
            cursor = dict(step["cursor"])
            if cursor.get("stage") == "await_ack":
                break
        else:
            raise AssertionError("local preparing stage did not transition to await_ack")

    mid_op = read_json(locate_operation_path(g1_cfg, "cleanup", task_id))["cleanup"]
    assert mid_op["state"] == "waiting_ack"
    assert "g1" in mid_op["acknowledgements"]
    assert mid_op["acknowledgements"]["g3"]["waived"] is True
    assert mid_op["acknowledgements"]["g3"]["waived_reason"] == WAIVED_REASON_MACHINE_RETIRED
    assert mid_op["pending_machines"] == []

    step = _drive_cleanup_maintenance_to_settlement(
        g1_cfg,
        task_id,
        started["operation_id"],
        reservation_runtime_root=g1_runtime.root,
        initial_cursor=cursor,
    )
    assert step["state"] == "completed"
    assert not task_path(g1_cfg.shared_root, task_id).exists()
    tombstone = read_json(locate_operation_path(g1_cfg, "cleanup", task_id))["cleanup"]
    assert tombstone["state"] == "completed"
    assert tombstone["required_machines"] == ["g1", "g3"]
    assert tombstone["pending_machines"] == []
    assert tombstone["acknowledgements"]["g3"]["waived_reason"] == WAIVED_REASON_MACHINE_RETIRED


def test_cli_waive_unregistered_machine_handles_legacy_dir_missing_dir_dry_run_and_scoped_unblocking(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project_root, g1_runtime, g1_cfg, _ = _setup_multi_machine_project(tmp_path, peer_names=())

    # g8: legacy declared machine directory with machine.json but NO registration.json.
    g8_rt = tmp_path / "unreg-rt" / "g8"
    g8_rt.mkdir(parents=True)
    task_g8_stuck, attempt_g8_stuck = _create_failed_task_on_machine(
        g1_cfg,
        "g8",
        reservation_root=g8_rt,
        working_dir=tmp_path,
    )
    task_g8_unselected, _ = _create_failed_task_on_machine(
        g1_cfg,
        "g8",
        reservation_root=g8_rt,
        working_dir=tmp_path,
    )
    g8_shared_dir = shared_paths(g1_cfg.shared_root)["machines"] / "g8"
    assert g8_shared_dir.exists()
    atomic_replace(g8_shared_dir / "machine.json", {"machine_name": "g8"})
    assert not machine_registration_path(g1_cfg.shared_root, "g8").exists()

    # g9: historical machine referenced ONLY in Task/Attempt metadata with NO machines/g9/ directory at all.
    g9_rt = tmp_path / "unreg-rt" / "g9"
    g9_rt.mkdir(parents=True)
    task_g9, _ = _create_failed_task_on_machine(
        g1_cfg,
        "g9",
        reservation_root=g9_rt,
        working_dir=tmp_path,
    )
    g9_shared_dir = shared_paths(g1_cfg.shared_root)["machines"] / "g9"
    if g9_shared_dir.exists():
        import shutil

        shutil.rmtree(g9_shared_dir)
    assert not g9_shared_dir.exists()

    # Without --waive-unregistered-machine, both g8 tasks enter waiting_ack and stall on g8.
    for tid in (task_g8_stuck, task_g8_unselected):
        res = clean(g1_cfg, task_id=tid, reservation_runtime_root=g1_runtime.root)
        assert res["outcome"] == "waiting"
        assert res["pending_task_ids"] == [tid]

    # Dry-run with repeatable --waive-unregistered-machine previews waiver and preserves flag in Next: command.
    code, dry_out, err = _run_cli(
        g1_runtime,
        [
            "admin",
            "clean",
            "-p",
            str(project_root),
            "--task-id",
            task_g8_stuck,
            "--waive-unregistered-machine",
            "g9",
            "--waive-unregistered-machine",
            "g8",
            "--dry-run",
        ],
        capsys,
    )
    assert code == 0, err
    assert f"waive g8 ({WAIVED_REASON_UNREGISTERED_MACHINE})" in dry_out
    next_line = next(line for line in dry_out.splitlines() if line.startswith("Next: "))
    next_argv = shlex.split(next_line.removeprefix("Next: "))
    assert next_argv[0] == "qexp"
    assert "--waive-unregistered-machine" in next_argv
    waived_in_next = [
        next_argv[idx + 1] for idx, tok in enumerate(next_argv[:-1]) if tok == "--waive-unregistered-machine"
    ]
    assert waived_in_next == ["g8", "g9"]

    # Execute exact Next: command (stripping leading 'qexp' and any --machine-runtime-root passed by helper) via CLI.
    cli_args = next_argv[1:]
    capsys.readouterr()
    assert main(cli_args) == 0
    apply_out = capsys.readouterr().out
    assert "1 removed, 0 pending, 0 blocked." in apply_out
    assert f"Waived acknowledgement from g8 ({WAIVED_REASON_UNREGISTERED_MACHINE})" in apply_out
    assert not task_path(g1_cfg.shared_root, task_g8_stuck).exists()

    # Unselected active cleanup operation task_g8_unselected was NOT mutated by scoped --task-id clean!
    assert task_path(g1_cfg.shared_root, task_g8_unselected).exists()
    unselected_op = read_json(locate_operation_path(g1_cfg, "cleanup", task_g8_unselected))["cleanup"]
    assert unselected_op["state"] == "waiting_ack"
    assert unselected_op["pending_machines"] == ["g8"]
    assert "g8" not in unselected_op["acknowledgements"]

    # Clean g9 (no machines/g9/ directory) via CLI JSON mode and verify registration.json / machines/g9/ are untouched.
    code, g9_json, err = _run_cli_json(
        g1_runtime,
        [
            "admin",
            "clean",
            "-p",
            str(project_root),
            "--task-id",
            task_g9,
            "--waive-unregistered-machine",
            "g9",
        ],
        capsys,
    )
    assert code == 0, err
    assert g9_json["outcome"] == "completed"
    assert g9_json["removed_task_ids"] == [task_g9]
    assert g9_json["waived_unregistered_machines"] == ["g9"]
    assert not task_path(g1_cfg.shared_root, task_g9).exists()
    assert not machine_registration_path(g1_cfg.shared_root, "g8").exists()
    assert not g9_shared_dir.exists()

    # Verify tombstone on task_g8_stuck satisfies AuthoritySupervisor._cleanup_request if g8 ever returns.
    returning_g8 = RootConfig.from_canonical_paths(
        g1_cfg.shared_root,
        g1_cfg.project_root,
        "g8",
        g8_rt,
    )
    ensure_machine_layout(returning_g8)
    atomic_replace(
        local_paths(returning_g8.runtime_root)["observations"] / f"{attempt_g8_stuck}.json",
        {
            "exit_observation": {
                "protocol_version": 1,
                "task_id": task_g8_stuck,
                "attempt_id": attempt_g8_stuck,
                "observed_exit_code": 1,
            }
        },
    )
    req = AuthoritySupervisor(returning_g8, reservation_runtime_root=g8_rt)._cleanup_request(
        task_g8_stuck,
        attempt_g8_stuck,
    )
    assert req is not None
    assert req.receipt["basis"] == "completed_task_cleanup"


def test_cli_waive_unregistered_machine_rejects_eligible_retired_local_and_active_attempt_peers(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project_root, g1_runtime, g1_cfg, peers = _setup_multi_machine_project(tmp_path, peer_names=("g2", "g3"))
    _retire_peer_via_cli(g1_runtime, project_root, "g3", capsys)

    # Create a terminal task on g1 so a valid cleanup candidate exists.
    local_tid, _ = _create_failed_task_on_machine(
        g1_cfg,
        "g1",
        reservation_root=g1_runtime.root,
        working_dir=tmp_path,
    )

    # 1. Eligible registered peer g2 -> rejected with exit code 2 directing to `qexp admin retire`.
    code, err_payload, _ = _run_cli_json(
        g1_runtime,
        [
            "admin",
            "clean",
            "-p",
            str(project_root),
            "--task-id",
            local_tid,
            "--waive-unregistered-machine",
            "g2",
            "--dry-run",
        ],
        capsys,
    )
    assert code == 2
    assert err_payload["error"]["code"] == "invalid_argument"
    assert "qexp admin retire" in err_payload["error"]["message"]

    # 2. Retired peer g3 -> rejected with exit code 2 explaining automatic waiver.
    code, err_payload, _ = _run_cli_json(
        g1_runtime,
        [
            "admin",
            "clean",
            "-p",
            str(project_root),
            "--task-id",
            local_tid,
            "--waive-unregistered-machine",
            "g3",
        ],
        capsys,
    )
    assert code == 2
    assert "already automatically waived" in err_payload["error"]["message"]

    # 3. Local machine g1 -> rejected with exit code 2.
    code, _, human_err = _run_cli(
        g1_runtime,
        [
            "admin",
            "clean",
            "-p",
            str(project_root),
            "--task-id",
            local_tid,
            "--waive-unregistered-machine",
            "g1",
        ],
        capsys,
    )
    assert code == 2
    assert "Cannot waive local machine" in human_err

    # 4. Unregistered peer g8 with an unresolved active Attempt -> rejected listing blocking Attempt ID.
    g8_rt = tmp_path / "unreg-rt" / "g8"
    g8_rt.mkdir(parents=True)
    g8_cfg = RootConfig.from_canonical_paths(g1_cfg.shared_root, g1_cfg.project_root, "g8", g8_rt)
    ensure_machine_layout(g8_cfg)
    import shutil

    shutil.rmtree(shared_paths(g1_cfg.shared_root)["machines"] / "g8", ignore_errors=True)
    active_task = submit(g8_cfg, ["sleep", "10"], working_dir=tmp_path)
    active_attempt = claim_task(g8_cfg, active_task.task_id, [0], reservation_runtime_root=g8_rt)
    assert active_attempt is not None

    code, err_payload, _ = _run_cli_json(
        g1_runtime,
        [
            "admin",
            "clean",
            "-p",
            str(project_root),
            "--task-id",
            local_tid,
            "--waive-unregistered-machine",
            "g8",
        ],
        capsys,
    )
    assert code == 2
    assert active_attempt.attempt_id in err_payload["error"]["message"]
    # Candidate local_tid was NOT cleaned because upfront validation failed before mutation.
    assert task_path(g1_cfg.shared_root, local_tid).exists()


def _create_failed_task_on_g1_with_historical_peer_attempt(
    g1_cfg: RootConfig,
    *,
    g1_reservation_root: Path,
    historical_peer: str,
    historical_peer_reservation_root: Path,
    working_dir: Path,
) -> str:
    """Create a terminal Task whose home_machine is active g1 with Attempt 1 on historical_peer and Attempt 2 on g1."""
    from qqtools.plugins.qexp.commands.task import retry
    from qqtools.plugins.qexp.runtime.tasks import load_task, save_task

    peer_cfg = RootConfig.from_canonical_paths(
        g1_cfg.shared_root,
        g1_cfg.project_root,
        historical_peer,
        historical_peer_reservation_root,
    )
    ensure_machine_layout(peer_cfg)
    task = submit(peer_cfg, ["true"], working_dir=working_dir)
    attempt1 = claim_task(peer_cfg, task.task_id, [0], reservation_runtime_root=historical_peer_reservation_root)
    assert attempt1 is not None
    assert fail_attempt(
        peer_cfg,
        task.task_id,
        attempt1.attempt_id,
        attempt1.current_fencing_token,
        "historical_peer_failure",
        reservation_runtime_root=historical_peer_reservation_root,
    )

    retry(peer_cfg, task.task_id)
    reloaded = load_task(g1_cfg, task.task_id)
    if reloaded.is_ranked_queue and reloaded.placement is not None:
        reloaded.placement = {"mode": "machines", "machines": ["g1"]}
    elif reloaded.placement_policy is not None:
        reloaded.placement_policy["home_machine"] = "g1"
    save_task(g1_cfg, reloaded)

    attempt2 = claim_task(g1_cfg, task.task_id, [0], reservation_runtime_root=g1_reservation_root)
    assert attempt2 is not None
    assert attempt2.attempt_number == 2
    assert fail_attempt(
        g1_cfg,
        task.task_id,
        attempt2.attempt_id,
        attempt2.current_fencing_token,
        "local_retry_failure",
        reservation_runtime_root=g1_reservation_root,
    )
    return task.task_id


def test_direct_reconcile_cleanup_operations_rejects_bare_string_and_active_attempt_peer(
    tmp_path: Path,
) -> None:
    import shutil

    _, g1_runtime, g1_cfg, _ = _setup_multi_machine_project(tmp_path, peer_names=("g2",))
    g8_rt = tmp_path / "unreg-rt" / "g8"
    g8_rt.mkdir(parents=True)

    stuck_tid, _ = _create_failed_task_on_machine(
        g1_cfg,
        "g8",
        reservation_root=g8_rt,
        working_dir=tmp_path,
    )
    shutil.rmtree(shared_paths(g1_cfg.shared_root)["machines"] / "g8", ignore_errors=True)

    # Start cleanup without waiver so stuck_tid sits in waiting_ack on g8.
    waiting = clean(g1_cfg, task_id=stuck_tid, reservation_runtime_root=g1_runtime.root)
    assert waiting["outcome"] == "waiting"
    assert waiting["pending_task_ids"] == [stuck_tid]

    # 1. Bare str and bytes are rejected by direct reconcile_cleanup_operations.
    for bad_seq in ("g8", b"g8"):
        with pytest.raises(ValueError, match="waived_unregistered_machines must be a sequence"):
            reconcile_cleanup_operations(
                g1_cfg,
                reservation_runtime_root=g1_runtime.root,
                waived_unregistered_machines=bad_seq,  # type: ignore[arg-type]
            )

    # 2. Eligible registered peer and local machine are rejected by direct reconcile_cleanup_operations.
    with pytest.raises(ValueError, match="qexp admin retire"):
        reconcile_cleanup_operations(
            g1_cfg,
            reservation_runtime_root=g1_runtime.root,
            waived_unregistered_machines=["g2"],
        )
    with pytest.raises(ValueError, match="Cannot waive local machine"):
        reconcile_cleanup_operations(
            g1_cfg,
            reservation_runtime_root=g1_runtime.root,
            waived_unregistered_machines=["g1"],
        )

    # 3. Unregistered peer g8 with an active Attempt is rejected upfront without waiving stuck_tid.
    g8_cfg = RootConfig.from_canonical_paths(g1_cfg.shared_root, g1_cfg.project_root, "g8", g8_rt)
    ensure_machine_layout(g8_cfg)
    shutil.rmtree(shared_paths(g1_cfg.shared_root)["machines"] / "g8", ignore_errors=True)
    active_task = submit(g8_cfg, ["sleep", "10"], working_dir=tmp_path)
    active_attempt = claim_task(g8_cfg, active_task.task_id, [0], reservation_runtime_root=g8_rt)
    assert active_attempt is not None

    with pytest.raises(ValueError, match=active_attempt.attempt_id):
        reconcile_cleanup_operations(
            g1_cfg,
            reservation_runtime_root=g1_runtime.root,
            waived_unregistered_machines=["g8"],
        )
    assert task_path(g1_cfg.shared_root, stuck_tid).exists()
    op_still_waiting = read_json(locate_operation_path(g1_cfg, "cleanup", stuck_tid))["cleanup"]
    assert op_still_waiting["state"] == "waiting_ack"
    assert "g8" not in op_still_waiting["acknowledgements"]

    # 4. Once the active Attempt on g8 terminates, direct reconcile_cleanup_operations cleanly waives g8.
    assert fail_attempt(
        g8_cfg,
        active_task.task_id,
        active_attempt.attempt_id,
        active_attempt.current_fencing_token,
        "terminated",
        reservation_runtime_root=g8_rt,
    )
    shutil.rmtree(shared_paths(g1_cfg.shared_root)["machines"] / "g8", ignore_errors=True)

    reconciled = reconcile_cleanup_operations(
        g1_cfg,
        reservation_runtime_root=g1_runtime.root,
        waived_unregistered_machines=["g8"],
        waiver_task_ids={stuck_tid},
    )
    assert len(reconciled) == 1
    assert reconciled[0]["task_id"] == stuck_tid
    assert reconciled[0]["state"] == "completed"
    assert reconciled[0]["waived_machines"] == {"g8": WAIVED_REASON_UNREGISTERED_MACHINE}
    assert not task_path(g1_cfg.shared_root, stuck_tid).exists()


def test_bulk_clean_older_than_zero_cleans_historical_peer_attempts_on_active_home_and_reports_unreconciled_waivers(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import shutil

    project_root, g1_runtime, g1_cfg, peers = _setup_multi_machine_project(tmp_path, peer_names=("g2", "g3"))
    g8_rt = tmp_path / "unreg-rt" / "g8"
    g8_rt.mkdir(parents=True)

    hist_retired_tid = _create_failed_task_on_g1_with_historical_peer_attempt(
        g1_cfg,
        g1_reservation_root=g1_runtime.root,
        historical_peer="g3",
        historical_peer_reservation_root=peers["g3"].root,
        working_dir=tmp_path,
    )
    hist_unreg_tid = _create_failed_task_on_g1_with_historical_peer_attempt(
        g1_cfg,
        g1_reservation_root=g1_runtime.root,
        historical_peer="g8",
        historical_peer_reservation_root=g8_rt,
        working_dir=tmp_path,
    )
    shutil.rmtree(shared_paths(g1_cfg.shared_root)["machines"] / "g8", ignore_errors=True)

    eligible_peer_tid, _ = _create_failed_task_on_machine(
        g1_cfg,
        "g2",
        reservation_root=peers["g2"].root,
        working_dir=tmp_path,
    )
    local_only_tid, _ = _create_failed_task_on_machine(
        g1_cfg,
        "g1",
        reservation_root=g1_runtime.root,
        working_dir=tmp_path,
    )

    _retire_peer_via_cli(g1_runtime, project_root, "g3", capsys)

    # Verify both historical-peer tasks currently point strictly at active g1 for home/placement.
    for tid in (hist_retired_tid, hist_unreg_tid):
        raw_task = read_json(task_path(g1_cfg.shared_root, tid))["task"]
        if raw_task.get("placement") is not None:
            assert raw_task["placement"]["machines"] == ["g1"]
        else:
            assert raw_task["placement_policy"]["home_machine"] == "g1"

    code, bulk_json, err = _run_cli_json(
        g1_runtime,
        [
            "admin",
            "clean",
            "-p",
            str(project_root),
            "--older-than",
            "0",
            "--waive-unregistered-machine",
            "g8",
        ],
        capsys,
    )
    assert code == 0, err
    assert bulk_json["outcome"] == "waiting"
    assert set(bulk_json["removed_task_ids"]) == {hist_retired_tid, hist_unreg_tid, local_only_tid}
    assert bulk_json["pending_task_ids"] == [eligible_peer_tid]
    assert bulk_json["operations"][hist_retired_tid]["waived_machines"] == {"g3": WAIVED_REASON_MACHINE_RETIRED}
    assert bulk_json["operations"][hist_unreg_tid]["waived_machines"] == {
        "g8": WAIVED_REASON_UNREGISTERED_MACHINE,
    }
    assert bulk_json["operations"][local_only_tid]["waived_machines"] == {}
    assert not task_path(g1_cfg.shared_root, hist_retired_tid).exists()
    assert not task_path(g1_cfg.shared_root, hist_unreg_tid).exists()
    assert not task_path(g1_cfg.shared_root, local_only_tid).exists()
    assert task_path(g1_cfg.shared_root, eligible_peer_tid).exists()

    check = verify_integrity(g1_cfg, reservation_runtime_root=g1_runtime.root)
    while not check["complete"]:
        check = verify_integrity(g1_cfg, reservation_runtime_root=g1_runtime.root)
    assert check["healthy"] is True

    # Also verify >64 candidates in a single bulk clean (--limit 100 vs 64-item reconcile batch):
    # by pigeonhole principle, at least 1 of the 65 newly started retired-peer operations sits outside
    # the 64-item reconcile batch and must still report waived_machines in JSON and human output.
    from qqtools.plugins.qexp.cli.output import CliOutput, OutputKind, render

    overflow_tids = [
        _create_failed_task_on_machine(
            g1_cfg,
            "g3",
            reservation_root=peers["g3"].root,
            working_dir=tmp_path,
        )[0]
        for _ in range(65)
    ]
    code, overflow_json, err = _run_cli_json(
        g1_runtime,
        ["admin", "clean", "-p", str(project_root), "--older-than", "0", "--limit", "100"],
        capsys,
    )
    assert code == 0, err
    unreconciled_g3 = [tid for tid in overflow_tids if tid in overflow_json["pending_task_ids"]]
    assert len(unreconciled_g3) >= 1
    for tid in unreconciled_g3:
        op_entry = overflow_json["operations"][tid]
        assert op_entry["state"] == "preparing"
        assert op_entry["waived_machines"] == {"g3": WAIVED_REASON_MACHINE_RETIRED}
    rendered_human = render(CliOutput(OutputKind.CLEAN, overflow_json), "human")
    sample_unreconciled = unreconciled_g3[0]
    assert (
        f"  {sample_unreconciled} · preparing\n    Waived acknowledgement from g3 ({WAIVED_REASON_MACHINE_RETIRED})"
    ) in rendered_human


@pytest.mark.parametrize("legacy_wait", [False, True])
def test_acknowledged_peer_preserves_pending_machine_cursor(tmp_path: Path, legacy_wait: bool) -> None:
    _, runtime, g1, peers = _setup_multi_machine_project(tmp_path, peer_names=("g2",))
    g2 = RootConfig.from_canonical_paths(g1.shared_root, g1.project_root, "g2", peers["g2"].root)
    task_id, _ = _create_failed_task_on_machine(g1, "g1", reservation_root=runtime.root, working_dir=tmp_path)
    clean(g2, task_id=task_id, reservation_runtime_root=peers["g2"].root)
    operation = read_json(locate_operation_path(g1, "cleanup", task_id))["cleanup"]
    assert operation["pending_machines"] == ["g1"]

    def advance(cfg, cursor):
        return advance_cleanup_maintenance_step(cfg, task_id, operation["operation_id"], cursor)

    with maintenance_hooks(capture_roots_resolver=cleanup_capture_roots):
        first = advance(g1, {})
        assert first["state"] == "in_progress"
        cursor = first["cursor"]
        if legacy_wait:
            cursor["stage"] = "await_ack"
        else:
            waiting = advance(g2, cursor)
            assert waiting["state"] == "waiting"
            assert waiting["cursor"] == cursor
        for _ in range(128):
            step = advance(g1, cursor)
            if step["state"] == "completed":
                break
            assert step["state"] == "in_progress", step
            cursor = step["cursor"]
        else:
            pytest.fail("cleanup did not finish")
