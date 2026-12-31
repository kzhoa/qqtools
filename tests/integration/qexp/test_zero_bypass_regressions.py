"""Zero-bypass regression tests for Wave R1 pre-cutover fixes (P0-1..P0-4, P0-6, P0-7)."""

from __future__ import annotations

import os
import sys
import tempfile
import time
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.app.commands import admin_ops, setup_lifecycle, submission, task_ops
from qqtools.plugins.qexp.app.commands.models import OperationalError
from qqtools.plugins.qexp.app.queries import QueryFacade, inspect_project_doctor, inspect_task
from qqtools.plugins.qexp.entry.runner import ProjectRunnerLaunchGatePort
from qqtools.plugins.qexp.project.execution_claim import AuthorizeLaunchRequest, CommitClaimRequest
from qqtools.plugins.qexp.project.execution_lifecycle import CommitTerminalRequest, SyncRunningRequest
from qqtools.plugins.qexp.project.submission import SubmissionItemInput, SubmissionRequest
from qqtools.plugins.qexp.projections.coverage.vector import CoverageState

pytestmark = [pytest.mark.integration]


@pytest.fixture
def work_root() -> Iterator[Path]:
    with tempfile.TemporaryDirectory(prefix="qexp-wave-r1-", dir="/tmp") as raw:
        yield Path(raw)


def _utc_now() -> str:
    return kernel.format_utc_seconds(datetime.now(timezone.utc))


def _cli_actor(machine_name: str = "box1") -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=kernel.MachineName(machine_name))


def _worker_actor(
    machine_name: str,
    runtime_id: kernel.RuntimeId,
    reg_gen: kernel.Incarnation,
) -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.WORKER,
        delegator=kernel.PrincipalKind.LIVE_AGENT,
        machine_name=kernel.MachineName(machine_name),
        runtime_id=runtime_id,
        executor_epoch=kernel.Epoch(1),
        registration_generation=reg_gen,
    )


@pytest.mark.parametrize("mount_report", ["single", "missing", "failed"])
def test_init_submit_consume_sync_and_retry_cold_decisions(work_root: Path, mount_report: str) -> None:
    """Exercise the default write paths independently of the optional mount diagnostic."""
    rt1 = work_root / "rt1"
    rt2 = work_root / "rt2"
    proj_dir = work_root / "proj"
    proj_dir.mkdir()

    # 1. Init agent 1 + project + register WITHOUT any Class A mount certificate.
    setup_lifecycle.init_agent_runtime(rt1, machine_name="box1", allow_volatile_for_test=True)
    shared_root = setup_lifecycle.init_project(proj_dir, machine_name="box1").shared_root
    binding = setup_lifecycle.register_project(rt1, shared_root, allow_volatile_for_test=True)

    # Freshly initialized project has clean ready:catalog and dep:graph -> doctor healthy!
    facade = QueryFacade(shared_root=shared_root, runtime_root=rt1)
    doc = inspect_project_doctor(facade, shared_root=shared_root, runtime_root=rt1, allow_volatile_for_test=True)
    assert doc.healthy is True, doc.checks
    assert doc.coverage.state is CoverageState.VERIFIED

    if mount_report == "failed":
        store = project.ProjectStore(shared_root, storage=storage.DurableStore())
        store.write_mount_qualification(
            project.MountQualificationRecord(
                qualified=False,
                class_a_qualified=False,
                qualification_mode="two_endpoint",
                canonical_shared_root=str(shared_root),
                qualified_at=_utc_now(),
                endpoints=("cloned-id", "cloned-id"),
                report_digest=kernel.Digest("a" * 64),
                checks={"flock_cross_endpoint_mutex": False},
            ),
            actor=_cli_actor(),
        )
    if mount_report != "single":
        setup_lifecycle.init_agent_runtime(rt2, machine_name="box2", allow_volatile_for_test=True)
        second = setup_lifecycle.register_project(rt2, shared_root, allow_volatile_for_test=True)
        assert second.runtime_id != binding.runtime_id
        reader = project.ProjectTruthReader(shared_root, storage=storage.DurableStore())
        assert set(reader.list_eligible_machine_names()) == {kernel.MachineName("box1"), kernel.MachineName("box2")}
        report = reader.read_mount_qualification()
        assert (report is None) == (mount_report == "missing")
        if report is not None:
            assert report.qualified is False

    req = SubmissionRequest(
        items=(
            SubmissionItemInput(
                command=(sys.executable, "-c", "print('ok')"),
                working_directory=str(proj_dir),
                lane=kernel.Lane.CPU,
                requested_gpus=0,
                requested_cpus=1,
                name="zero-bypass-task",
                placement=kernel.TaskPlacement(
                    mode=kernel.PlacementMode.MACHINES,
                    machines=(kernel.MachineName("box1"),),
                ),
            ),
        ),
        idempotency_key="wave-r1-zero-bypass-1",
    )
    sub_res = submission.submit_tasks(
        req,
        shared_root=shared_root,
        actor=_cli_actor("box1"),
        runtime_root=rt1,
        activate=False,
        allow_volatile_for_test=True,
    )
    assert len(sub_res.task_ids) == 1
    tid = kernel.TaskId(sub_res.task_ids[0])

    # 4. Run 2 attempts (fail + retry + succeed) using HOLDER_BOUND (default 1.0s skew policy, no clock dependency),
    #    including runner consume_launch (no projections import) + worker sync_running + commit_terminal.
    store = task_ops.build_project_store(shared_root, actor=_cli_actor("box1"))
    w_actor = _worker_actor("box1", binding.runtime_id, binding.binding_generation)
    gate_port = ProjectRunnerLaunchGatePort(
        shared_root=shared_root,
        runtime_root=rt1,
        machine_name=kernel.MachineName("box1"),
    )

    for attempt_idx, final_phase in ((1, "failed"), (2, "succeeded")):
        acq = kernel.AcquisitionId(f"acq-r1-{attempt_idx}")
        claim_out = store.commit_claim(
            CommitClaimRequest(
                task_id=tid,
                tx_id=kernel.TxId(f"tx-claim-{attempt_idx}"),
                machine_name=kernel.MachineName("box1"),
                acquisition_id=acq,
                assigned_gpus=(),
                assigned_cpus=1,
                authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
            ),
            actor=w_actor,
        )
        assert claim_out.status == "committed" and claim_out.active_claim is not None
        aid = claim_out.active_claim.attempt_id
        ftok = claim_out.active_claim.fencing_token
        launch_id = kernel.LaunchId(f"lnch-r1-{attempt_idx:08x}")

        auth_out = store.authorize_launch(
            AuthorizeLaunchRequest(
                task_id=tid,
                tx_id=kernel.TxId(f"tx-auth-{attempt_idx}"),
                attempt_id=aid,
                fencing_token=ftok,
                machine_name=kernel.MachineName("box1"),
                acquisition_id=acq,
                launch_id=launch_id,
            ),
            actor=w_actor,
        )
        assert auth_out.status == "authorized"

        # Runner consumes launch gate (marks obs:<shard> pending without importing projections).
        m_ident = store.reader.read_machine_record(kernel.MachineName("box1"))
        host_id = m_ident.host_id if (m_ident is not None and m_ident.host_id is not None) else kernel.HostId("host-1")
        claimant = kernel.LaunchClaimant(
            runtime_id=binding.runtime_id,
            project_id=binding.project_id,
            binding_gen=binding.binding_generation,
            acquisition_id=acq,
            attempt_id=aid,
            fencing_token=ftok,
            launch_id=launch_id,
            runner_nonce=kernel.Nonce(f"{attempt_idx:032x}"),
            host_id=host_id,
            boot_id=kernel.BootId("11111111-2222-3333-4444-555555555555"),
            pid_ns=1,
            wrapper_pid=os.getpid(),
            wrapper_start_ticks=12345,
        )
        consume_res = gate_port.consume_launch(claimant)
        assert consume_res.status is kernel.ConsumeLaunchStatus.FIRST_GRANTED

        # While consume_launch is pending, doctor --project MUST detect the dirty obs:<shard> fence!
        doc_mid = inspect_project_doctor(
            facade, shared_root=shared_root, runtime_root=rt1, allow_volatile_for_test=True
        )
        assert doc_mid.healthy is False
        assert any(c.name == "scope_fences" and c.status == "fail" for c in doc_mid.checks)

        # Worker sync_running_attempt subsumes consume_launch pending intent automatically!
        sync_out = store.sync_running_attempt(
            SyncRunningRequest(
                task_id=tid,
                attempt_id=aid,
                fencing_token=ftok,
                process_identity=kernel.ProcessIdentity(
                    host_id=host_id,
                    boot_id=kernel.BootId("11111111-2222-3333-4444-555555555555"),
                    pid_ns=1,
                    wrapper_pid=os.getpid(),
                    wrapper_start_ticks=12345,
                    process_group_id=os.getpid(),
                    process_group_start_ticks=12345,
                ),
                tx_id=kernel.TxId(f"tx-sync-{attempt_idx}"),
            ),
            actor=w_actor,
        )
        assert sync_out.status == "committed"

        # Immediately after sync_running_attempt, obs:<shard> MUST be clean again!
        doc_clean = inspect_project_doctor(
            facade, shared_root=shared_root, runtime_root=rt1, allow_volatile_for_test=True
        )
        assert doc_clean.healthy is True, doc_clean.checks

        term_out = store.commit_terminal(
            CommitTerminalRequest(
                task_id=tid,
                attempt_id=aid,
                fencing_token=ftok,
                terminal_phase=final_phase,
                tx_id=kernel.TxId(f"tx-term-{attempt_idx}"),
                exit_code=1 if final_phase == "failed" else 0,
                completed_at=_utc_now(),
            ),
            actor=w_actor,
        )
        assert term_out.status == "committed"

        if attempt_idx == 1:
            store.retry_task(tid, actor=_cli_actor("box1"), tx_id=kernel.TxId("tx-retry-1"))

    # 5. Retried task has >8 decisions (cold_count > 0); inspect_task MUST be VERIFIED with both attempts!
    final_agg = store.reader.read_task(tid, ensure_durable=True)
    assert final_agg is not None
    assert final_agg.tx_decisions.cold_count > 0
    show_view = inspect_task(facade, tid, shared_root=shared_root)
    assert show_view.coverage.state is CoverageState.VERIFIED, (show_view.coverage, show_view.warnings)
    assert show_view.attempt_count == 2

    # Clone of retried task MUST succeed cleanly!
    clone_res = submission.clone_task(
        tid,
        shared_root=shared_root,
        actor=_cli_actor("box1"),
        runtime_root=rt1,
        activate=False,
        allow_volatile_for_test=True,
    )
    assert len(clone_res.task_ids) == 1

    # admin_ops.repair_project verifies everything cleanly via bounded resumable FullAuditCoordinator.
    rep: dict[str, object] = {}
    for _ in range(4):
        rep = admin_ops.repair_project(shared_root, machine_name="box1")
        if rep["complete"]:
            break
    assert rep["complete"] is True
    assert rep["healthy"] is True
    assert rep["outcome"] == "completed"
    doc_final = inspect_project_doctor(facade, shared_root=shared_root, runtime_root=rt1, allow_volatile_for_test=True)
    assert doc_final.healthy is True, doc_final.checks


def test_commit_claim_rejects_bounded_lease_with_overskew_clock(work_root: Path) -> None:
    """BOUNDED_LEASE commit_claim rejects clock bound > max_clock_skew_seconds symmetrically with authorize_launch."""
    rt = work_root / "rt"
    proj_dir = work_root / "proj"
    proj_dir.mkdir()
    setup_lifecycle.init_agent_runtime(rt, machine_name="box1", allow_volatile_for_test=True)
    shared_root = setup_lifecycle.init_project(proj_dir, machine_name="box1").shared_root
    binding = setup_lifecycle.register_project(rt, shared_root, allow_volatile_for_test=True)
    sub_res = submission.submit_tasks(
        SubmissionRequest(
            items=(
                SubmissionItemInput(
                    command=(sys.executable, "-c", "pass"),
                    working_directory=str(proj_dir),
                    lane=kernel.Lane.CPU,
                    requested_gpus=0,
                    requested_cpus=1,
                    placement=kernel.TaskPlacement(
                        mode=kernel.PlacementMode.MACHINES,
                        machines=(kernel.MachineName("box1"),),
                    ),
                ),
            ),
            idempotency_key="wave-r1-clock-sym-1",
        ),
        shared_root=shared_root,
        actor=_cli_actor("box1"),
        runtime_root=rt,
        activate=False,
        allow_volatile_for_test=True,
    )
    tid = kernel.TaskId(sub_res.task_ids[0])
    store = task_ops.build_project_store(shared_root, actor=_cli_actor("box1"))
    w_actor = _worker_actor("box1", binding.runtime_id, binding.binding_generation)
    bad_obs = kernel.ClockObservation(
        observation_id="obs-overskew-1",
        provider=kernel.ClockProviderKind.LINUX_ADJTIMEX,
        observed_at=datetime.now(timezone.utc),
        monotonic_observed_at=time.monotonic(),
        boot_id=kernel.BootId("11111111-2222-3333-4444-555555555555"),
        lower_error_seconds=2.0,
        upper_error_seconds=2.0,
        max_drift_rate=0.0005,
        provider_margin_seconds=0.001,
    )
    out = store.commit_claim(
        CommitClaimRequest(
            task_id=tid,
            tx_id=kernel.TxId("tx-overskew"),
            machine_name=kernel.MachineName("box1"),
            acquisition_id=kernel.AcquisitionId("acq-overskew"),
            assigned_gpus=(),
            assigned_cpus=1,
            authority_mode=kernel.AuthorityMode.BOUNDED_LEASE,
            clock_observation=bad_obs,
        ),
        actor=w_actor,
    )
    assert out.status == "rejected"
    assert out.reason is not None and out.reason.code == "clock_bound_exceeds_policy"
    # Task remains cleanly queued (no zombie claim created!).
    task_after = store.reader.read_task(tid, ensure_durable=True)
    assert task_after is not None and task_after.phase == "queued" and task_after.active_claim is None
