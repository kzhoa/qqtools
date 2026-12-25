"""Integration tests for ``app/commands/{setup_lifecycle,machine_ctl,admin_ops}.py`` (G3-C04)."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.agent.telemetry import FaultStore
from qqtools.plugins.qexp.app.commands import admin_ops, machine_ctl, setup_lifecycle
from qqtools.plugins.qexp.app.commands.activation import ActivationResult, StopAgentResult
from qqtools.plugins.qexp.app.commands.models import OperationalError, UsageError
from qqtools.plugins.qexp.app.notifications import store as notif_store
from qqtools.plugins.qexp.execution import evidence as exec_evidence
from qqtools.plugins.qexp.execution.supervisor import AttemptSupervisor
from qqtools.plugins.qexp.isolation.contracts import (
    IsolationReasonCode,
    ObserveScopeStateResponsePayload,
    PortEvent,
    PortRequest,
)
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AuthorityStatus,
    BootId,
    ClockObservation,
    ClockProviderKind,
    Digest,
    EffectStatus,
    ExpectedRevision,
    FencingToken,
    HostId,
    Incarnation,
    InstanceId,
    Lane,
    LaunchClaimant,
    LaunchId,
    MachineName,
    Nonce,
    OperationId,
    PlacementMode,
    PrincipalCapabilities,
    PrincipalKind,
    ProcessIdentity,
    ProofVerdict,
    ReasonRef,
    Revision,
    RuntimeId,
    TaskId,
    TaskPlacement,
    TxId,
    VerifiedActor,
    effective_capabilities,
    format_utc_seconds,
)
from qqtools.plugins.qexp.machine import (
    CapacityLedger,
    GpuDiscovery,
    LocalAdmissionLockRank,
    LocalResponsibilityRecord,
    LocalResponsibilityState,
    MachineError,
    MachineIdentity,
    MachinePaths,
    ProjectRegistry,
    ResponsibilityExecution,
    ResponsibilityIdentity,
    ResponsibilityResources,
    ResponsibilitySendGate,
    ResponsibilitySettlement,
    SharedPrecheckOutcome,
    SharedRetirementEvidence,
)
from qqtools.plugins.qexp.project import (
    AuthorizeLaunchRequest,
    CommitClaimRequest,
    ProjectStore,
    RegistrationRenewRequest,
    SubmissionItemInput,
    SubmissionRequest,
)
from qqtools.plugins.qexp.storage import (
    DurableStore,
    atomic_replace_json,
    forbid_root_io_guard,
    os_env,
    read_only_guard,
)

NOW = datetime(2026, 12, 22, 10, 0, 0, tzinfo=timezone.utc)
NOW_ISO = format_utc_seconds(NOW)
BOOT_ID = BootId("550e8400-e29b-41d4-a716-446655440000")
NODE_A = MachineName("node-a")
DIGEST_A = Digest("a" * 64)


def _persistent_mount(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_classify(_path: str | Path, *, mountinfo_text: str | None = None) -> os_env.MountClassification:
        return os_env.MountClassification(fstype="ext4", mount_point="/", locality="local_persistent", is_overlay=False)

    monkeypatch.setattr(os_env, "classify_filesystem_mount", _fake_classify)


def _clock_obs(obs_id: str = "obs-1") -> ClockObservation:
    return ClockObservation(
        observation_id=obs_id,
        provider=ClockProviderKind.CHRONY,
        observed_at=NOW,
        monotonic_observed_at=time.monotonic(),
        boot_id=BOOT_ID,
        lower_error_seconds=0.05,
        upper_error_seconds=0.05,
        max_drift_rate=1e-4,
        provider_margin_seconds=0.1,
    )


def _cli_actor(machine_name: MachineName = NODE_A) -> VerifiedActor:
    return VerifiedActor.for_principal(PrincipalKind.CLI, machine_name=machine_name)


def _agent_actor(runtime_id: RuntimeId, reg_gen: Incarnation, machine_name: MachineName = NODE_A) -> VerifiedActor:
    from qqtools.plugins.qexp.kernel import Epoch

    return VerifiedActor.for_principal(
        PrincipalKind.LIVE_AGENT,
        machine_name=machine_name,
        runtime_id=runtime_id,
        instance_id=InstanceId("1" * 32),
        executor_epoch=Epoch(1),
        registration_generation=reg_gen,
    )


def _submit_one_task(shared_root: Path, task_name: str = "train-1") -> TaskId:
    store = DurableStore()
    pstore = ProjectStore(shared_root, storage=store, require_class_a_for_multiwriter=False)
    actor = _cli_actor()
    req = SubmissionRequest(
        idempotency_key=f"idem-{task_name}",
        items=(
            SubmissionItemInput(
                name=task_name,
                command=("python3", "-c", "print('ok')"),
                working_directory="/tmp",
                lane=Lane.GPU,
                requested_gpus=1,
                placement=TaskPlacement(PlacementMode.MACHINES, (NODE_A,)),
            ),
        ),
    )
    prep = pstore.prepare_submission(req, actor=actor, updated_at=NOW)
    res = pstore.continue_submission(
        prep.operation_id, ExpectedRevision(prep.prepared_rev), actor=actor, updated_at=NOW
    )
    assert len(res.task_ids) == 1
    return res.task_ids[0]


def _seed_settled_responsibility(
    paths: MachinePaths,
    runtime_id: RuntimeId,
    project_id: Any,
    shared_root: Path,
    task_id: TaskId,
    reg_gen: Incarnation,
) -> AcquisitionId:
    from qqtools.plugins.qexp.kernel import AttemptId

    acq_id = AcquisitionId("acq-settled-001")
    attempt_id = AttemptId(task_id, 1)
    rec = LocalResponsibilityRecord(
        schema_version=2,
        acquisition_id=acq_id,
        rev=1,
        state=LocalResponsibilityState.SHARED_SETTLED,
        capacity_held=False,
        identity=ResponsibilityIdentity(
            runtime_id=runtime_id,
            project_id=project_id,
            shared_root=os.fspath(shared_root),
            machine_name=NODE_A,
            binding_generation=reg_gen,
            task_id=task_id,
            group_name=None,
            attempt_id=attempt_id,
            attempt_number=1,
            fencing_token=FencingToken(1),
        ),
        resources=ResponsibilityResources(
            lane="gpu",
            gpu_ids=(0,),
            cpu_slots=None,
            admission_role="primary",
            admitted_as_borrow=False,
            borrow_grant_id=None,
            gpu_limit_gpus=None,
            group_worker_set_epoch=None,
            worker_state_epoch=None,
        ),
        send_gate=ResponsibilitySendGate(tx_id=None, executor_epoch=None, request_id=None, committed_at=None),
        execution=ResponsibilityExecution(
            launch_id=None,
            launch_claimant=None,
            process_identity=None,
            process_created_at=None,
            launch_unverifiable_intent_digest=None,
            launch_unverifiable_reason=None,
            detached_historical=False,
            evidence_dir_created=False,
            termination_decision_id=None,
            termination_reason=None,
            termination_requested_at=None,
            local_exited_at=NOW_ISO,
            local_exit_proof={"exit_code": 0},
        ),
        settlement=ResponsibilitySettlement(
            shared_outcome="succeeded",
            shared_proof_kind="terminal_attempt",
            shared_proof_ref=f"tasks/{task_id.value}/v1.json",
            shared_proof_digest=DIGEST_A,
            shared_settled_at=NOW_ISO,
            release_due_effect_id=None,
            task_cleaned_tombstone=False,
        ),
        cleanup_receipt=None,
        created_at=NOW_ISO,
        updated_at=NOW_ISO,
    )
    atomic_replace_json(paths.responsibility_file(acq_id), rec.to_dict(), max_bytes=32_768, mode=0o644)
    return acq_id


# ---------------------------------------------------------------------------
# 1. setup_lifecycle
# ---------------------------------------------------------------------------


def test_setup_lifecycle_init_plan_up_drain_and_down_guards(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _persistent_mount(monkeypatch)
    runtime_root = tmp_path / "runtime"
    proj_a_root = tmp_path / "proj_a" / ".qexp"
    proj_b_root = tmp_path / "proj_b" / ".qexp"

    # plan_up on fresh uninitialized paths must perform zero writes under read_only_guard.
    with read_only_guard("test_plan_up_ro", process_wide=True):
        plan = setup_lifecycle.plan_up(runtime_root, proj_a_root, machine_name=NODE_A)
    assert plan.init_project is True
    assert plan.register_project is True
    assert plan.start_agent is True
    assert "init_agent_runtime" in plan.steps
    assert not runtime_root.exists()
    assert not proj_a_root.exists()

    # execute_up initializes runtime + Format-7 project + registers + activates.
    activated: list[Path] = []
    up_res = setup_lifecycle.execute_up(
        runtime_root,
        proj_a_root,
        machine_name=NODE_A,
        allow_init=True,
        activate_cb=lambda rt: activated.append(rt) or {"status": "active"},
    )
    assert up_res.outcome == "ready"
    assert up_res.agent_started is True
    assert activated == [runtime_root]
    assert (proj_a_root / "schema" / "version.json").exists()

    # Register a second enabled project so down(stop_agent=True) refuses while enabled.
    setup_lifecycle.init_project(proj_b_root, machine_name=NODE_A)
    binding_b = setup_lifecycle.register_project(runtime_root, proj_b_root, enabled=True, machine_name=NODE_A)
    stopped: list[Path] = []
    with pytest.raises(OperationalError) as exc_info:
        setup_lifecycle.execute_down(runtime_root, proj_a_root, stop_agent=True, stop_cb=stopped.append)
    assert exc_info.value.code == "agent_stop_refused"
    assert stopped == []

    # Removing an enabled project must refuse.
    with pytest.raises(OperationalError):
        setup_lifecycle.remove_project(runtime_root, proj_b_root)

    # Seed a settled responsibility for proj_b and spy on AttemptSupervisor.drain_settled.
    paths = MachinePaths.resolve(runtime_root)
    ident = MachineIdentity(paths).load_readonly()
    assert ident is not None
    task_id = _submit_one_task(proj_b_root, "drain-task")
    _seed_settled_responsibility(
        paths, ident.runtime_id, binding_b.project_id, proj_b_root, task_id, binding_b.binding_generation
    )

    observed_caps: list[tuple[PrincipalCapabilities, bool]] = []
    orig_drain = AttemptSupervisor.drain_settled

    def _spy_drain(self: AttemptSupervisor, *args: Any, **kwargs: Any) -> Any:
        observed_caps.append((self._capabilities, self._launcher is None))
        return orig_drain(self, *args, **kwargs)

    monkeypatch.setattr(AttemptSupervisor, "drain_settled", _spy_drain)

    # OneShotIsolatedPort timeout returns structured unavailable/timeout cleanly.
    captured_delegators: list[PrincipalKind] = []

    class _TimeoutPort:
        def execute(self, req: PortRequest[Any], *, timeout_seconds: float, gate_token: Any = None) -> PortEvent[Any]:
            captured_delegators.append(req.delegator_principal)
            return PortEvent(
                request_id=req.request_id,
                tx_id=req.tx_id,
                operation_kind=req.operation_kind,
                binding_key=req.binding_key,
                executor_epoch=req.registry_revision,  # type: ignore[arg-type]
                registry_revision=req.registry_revision,
                authority_status=AuthorityStatus.CURRENT,
                effect_status=EffectStatus.PROVEN_NO_EFFECT,
                reason=IsolationReasonCode.ONESHOT_TIMEOUT.to_ref(),
                payload=None,
                worker_slot=None,
                latency_ms=1.0,
            )

    with forbid_root_io_guard((proj_b_root,), reason="test_drain_no_shared_io", process_wide=True):
        timed_out = setup_lifecycle.drain_project(
            runtime_root,
            proj_b_root,
            wait=True,
            timeout_seconds=0.2,
            oneshot_port_factory=lambda _rt, _rid: _TimeoutPort(),
        )
    assert observed_caps == [(effective_capabilities(PrincipalKind.CLI_DRAIN), True)]
    assert captured_delegators == [PrincipalKind.CLI_DRAIN]
    assert timed_out.outcome == "timed_out"
    assert timed_out.details["state"] == "unavailable"
    assert timed_out.details["reason"] == {"namespace": "isolation", "code": "timeout"}

    # Clean drain with quiescent mock port completes cleanly and lets stop_agent succeed.
    class _QuiescentPort:
        def execute(self, req: PortRequest[Any], *, timeout_seconds: float, gate_token: Any = None) -> PortEvent[Any]:
            return PortEvent(
                request_id=req.request_id,
                tx_id=req.tx_id,
                operation_kind=req.operation_kind,
                binding_key=req.binding_key,
                executor_epoch=req.registry_revision,  # type: ignore[arg-type]
                registry_revision=req.registry_revision,
                authority_status=AuthorityStatus.CURRENT,
                effect_status=EffectStatus.PROVEN_NO_EFFECT,
                reason=None,
                payload=ObserveScopeStateResponsePayload(
                    scope_kind="drain_status", verdict=ProofVerdict.VERIFIED, quiescent=True
                ),
                worker_slot=None,
                latency_ms=1.0,
            )

    down_res = setup_lifecycle.execute_down(
        runtime_root,
        proj_b_root,
        wait=True,
        stop_agent=True,
        timeout_seconds=1.0,
        stop_cb=stopped.append,
        oneshot_port_factory=lambda _rt, _rid: _QuiescentPort(),
    )
    assert down_res.agent_stopped is True
    assert stopped == [runtime_root]
    removed = setup_lifecycle.remove_project(runtime_root, proj_b_root)
    assert removed.project_id == binding_b.project_id


# ---------------------------------------------------------------------------
# 2. machine_ctl
# ---------------------------------------------------------------------------


def test_machine_ctl_policies_project_config_and_notify_isolation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _persistent_mount(monkeypatch)
    runtime_root = tmp_path / "runtime"
    shared_root = tmp_path / "proj" / ".qexp"
    setup_lifecycle.init_agent_runtime(runtime_root, machine_name=NODE_A, agent_mode="daemon")
    setup_lifecycle.init_project(shared_root, machine_name=NODE_A)

    # GPU policy set + CAS conflict + auto reset + show.
    g1 = machine_ctl.set_gpu_policy(runtime_root, (1, 0), expected_revision=0)
    assert g1.new_value["configured_gpu_ids"] == (0, 1)
    with pytest.raises(OperationalError):
        machine_ctl.set_gpu_policy(runtime_root, (0,), expected_revision=0)
    g_view = machine_ctl.show_gpu_policy(runtime_root, discover_fn=lambda: GpuDiscovery((0, 1, 2), "available"))
    assert g_view.visible_gpu_ids == (0, 1)
    g_reset = machine_ctl.set_gpu_policy(runtime_root, None, mode="auto", expected_revision=1)
    assert g_reset.new_value["mode"] == "auto"

    # CPU lane + agent name + agent config + idle-job mutual exclusion.
    cpu_res = machine_ctl.set_cpu_lane(runtime_root, 6)
    assert cpu_res.new_value["capacity"] == 6
    assert machine_ctl.show_cpu_lane(runtime_root).capacity == 6

    rename_res = machine_ctl.set_agent_name(runtime_root, "node-z")
    assert rename_res.new_value == "node-z"

    idle_res = machine_ctl.set_idle_job_config(runtime_root, enabled=True, command="sleep 10", gpu_ids=(-1,))
    assert idle_res.new_value["enabled"] is True
    assert machine_ctl.show_idle_job_config(runtime_root) is not None
    with pytest.raises(OperationalError):
        machine_ctl.set_agent_config(runtime_root, agent_mode="on_demand")
    machine_ctl.set_idle_job_config(runtime_root, enabled=False)
    mode_res = machine_ctl.set_agent_config(runtime_root, agent_mode="on_demand", loop_interval_s=3.5)
    assert mode_res.new_value["agent_mode"] == "on_demand"

    # Project config: progress, launch_handoff, lease.
    prog = machine_ctl.set_project_config(
        shared_root,
        "progress",
        {"sample_interval_seconds": 12.0, "live_progress_mode": "disabled"},
        machine_name="node-z",
    )
    assert prog.new_value["sample_interval_seconds"] == 12.0
    assert (
        machine_ctl.reset_project_config(shared_root, "progress", machine_name="node-z").new_value[
            "sample_interval_seconds"
        ]
        == 30.0
    )

    handoff = machine_ctl.set_project_config(
        shared_root, "launch_handoff", {"handoff_timeout_seconds": 45.0}, machine_name="node-z"
    )
    assert handoff.new_value["handoff_timeout_seconds"] == 45.0
    lease = machine_ctl.set_project_config(shared_root, "lease", {"ttl_seconds": 180}, machine_name="node-z")
    assert lease.new_value["ttl_seconds"] == 180
    assert machine_ctl.reset_project_config(shared_root, "lease", machine_name="node-z").new_value["ttl_seconds"] == 120

    # Notify setup/show/set/enable/disable/reset/test (0o600 cred + zero shared dedup claims on test).
    webhook = "https://open.feishu.cn/open-apis/bot/v2/hook/test-secret-token"
    setup_res = machine_ctl.notify_setup(runtime_root, webhook=webhook, events="failed")
    cred_id = setup_res.new_value["override"]["destination"]["credential_id"]
    cred_mode = stat.S_IMODE(os.lstat(notif_store.credential_path(Path(runtime_root), cred_id)).st_mode)
    assert cred_mode == 0o600
    assert machine_ctl.notify_show(runtime_root)["events"] == "failed"

    machine_ctl.notify_disable(runtime_root)
    assert machine_ctl.notify_show(runtime_root)["enabled"] is False
    machine_ctl.notify_enable(runtime_root)
    assert machine_ctl.notify_show(runtime_root)["enabled"] is True

    sent_events: list[Any] = []

    class _FakeNotifier:
        name = "feishu"

        def send(self, event: Any, *, webhook: str, secret: str | None, timeout_seconds: float) -> dict[str, Any]:
            sent_events.append((event.event_type, webhook, timeout_seconds))
            return {"http_status": 200, "business_code": "0"}

    test_out = machine_ctl.notify_test(runtime_root, shared_root=shared_root, registry={"feishu": _FakeNotifier()})
    assert test_out["http_status"] == 200
    assert len(sent_events) == 1
    notif_dir = shared_root / "notifications"
    assert not notif_dir.exists() or list(notif_dir.iterdir()) == []

    machine_ctl.notify_reset(runtime_root)
    assert machine_ctl.notify_show(runtime_root)["enabled"] is False


# ---------------------------------------------------------------------------
# 3. admin_ops
# ---------------------------------------------------------------------------


def test_admin_ops_qualify_retire_rebind_repair_clean_unstick_and_upgrade_stub(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _persistent_mount(monkeypatch)
    runtime_root = tmp_path / "runtime"
    shared_root = tmp_path / "proj" / ".qexp"
    setup_lifecycle.init_agent_runtime(runtime_root, machine_name=NODE_A)
    proj = setup_lifecycle.init_project(shared_root, machine_name=NODE_A)
    binding = setup_lifecycle.register_project(runtime_root, shared_root, enabled=True, machine_name=NODE_A)
    paths = MachinePaths.resolve(runtime_root)
    ident = MachineIdentity(paths).load_readonly()
    assert ident is not None

    # 1. qualify_mount persists real mount-qualification.json certificate (simulation stays qualified=False).
    mq = admin_ops.qualify_mount(shared_root, runtime_root=runtime_root, machine_name=NODE_A, rounds=1)
    assert mq.qualified is False
    assert mq.qualification_class == "single_host_simulation"
    assert mq.report_path is not None and Path(mq.report_path).is_file()
    assert len(mq.checks) == 5

    # 2. submit + claim + unstick_attempt (commit_terminal) fires NotificationEventSink via CompositeProjectionSink.
    webhook = "https://open.feishu.cn/open-apis/bot/v2/hook/unstick-secret-token"
    machine_ctl.notify_setup(runtime_root, webhook=webhook, events="all")
    tid = _submit_one_task(shared_root, "stuck-task")
    pstore = ProjectStore(shared_root, storage=DurableStore(), require_class_a_for_multiwriter=False)
    task_agg = pstore.reader.read_task(tid)
    assert task_agg is not None
    agent_actor = _agent_actor(ident.runtime_id, binding.binding_generation)
    from qqtools.plugins.qexp.kernel import AuthorityMode

    claim_out = pstore.commit_claim(
        CommitClaimRequest(
            task_id=tid,
            tx_id=TxId("tx-claim-stuck-01"),
            machine_name=NODE_A,
            acquisition_id=AcquisitionId("acq-stuck-01"),
            assigned_gpus=(0,),
            assigned_cpus=0,
            authority_mode=AuthorityMode.BOUNDED_LEASE,
            clock_observation=_clock_obs("obs-claim"),
            expected_task_rev=ExpectedRevision(task_agg.rev),
            updated_at=NOW,
        ),
        actor=agent_actor,
    )
    assert claim_out.active_claim is not None
    sent: list[str] = []

    class _FakeNotifier:
        name = "feishu"

        def send(self, event: Any, *, webhook: str, secret: str | None, timeout_seconds: float) -> dict[str, Any]:
            sent.append(event.task_id)
            return {"http_status": 200, "business_code": "0"}

    unstick = admin_ops.unstick_attempt(
        shared_root,
        runtime_root,
        tid,
        claim_out.active_claim.attempt_id,
        action="commit_terminal",
        machine_name=NODE_A,
        fencing_token=claim_out.active_claim.fencing_token,
        terminal_phase="failed",
        notifier_registry={"feishu": _FakeNotifier()},
        require_class_a_for_multiwriter=False,
    )
    assert unstick["outcome"] == "committed"
    assert sent == [tid.value]

    # 3. repair_project runs bounded resumable audit/repair until complete and rebuilds dirty scopes.
    #    (commit_claim above used a sinkless ProjectStore, leaving fresh pending_writes on ready scopes.)
    rep: dict[str, Any] = {}
    for _ in range(4):
        rep = admin_ops.repair_project(
            shared_root, machine_name=NODE_A, max_steps=4, require_class_a_for_multiwriter=False
        )
        if rep["complete"]:
            break
    assert rep["complete"] is True
    assert rep["rebuilt_ready_owners"] >= 1
    assert rep["outcome"] == "blocked"
    assert any(f.get("reason") == {"namespace": "projections", "code": "pending_writes"} for f in rep["findings"])

    # 4. clean_project prepares cleanup tombstone and advances obligation steps.
    cleaned = admin_ops.clean_project(
        shared_root, task_ids=(tid,), machine_name=NODE_A, prepare_only=True, require_class_a_for_multiwriter=False
    )
    assert len(cleaned["prepared_obligations"]) == 1

    # 5. retire_machine requires an expired lease and retires the registered machine.
    reg_store = pstore._registration_store  # noqa: SLF001
    with reg_store._locked(NODE_A, write=True, global_reg=False):  # noqa: SLF001
        head_reg = reg_store._cell(NODE_A).read_latest(ensure_durable=True)  # noqa: SLF001
        assert hasattr(head_reg, "snapshot")
        exp_payload = dict(head_reg.snapshot.payload)
        exp_payload["last_renewed_at"] = "2020-01-01T00:00:00Z"
        exp_payload["lease_expires_at"] = "2020-01-01T00:00:10Z"
        exp_payload["updated_at"] = "2020-01-01T00:00:00Z"
        reg_store._publish(NODE_A, head_reg.snapshot.rev, exp_payload)  # noqa: SLF001
    ret = admin_ops.retire_machine(
        shared_root,
        NODE_A,
        expected_generation=binding.binding_generation,
        reason="hardware_decommission",
        reclaimer_clock=_clock_obs("obs-retire"),
    )
    assert ret["status"] == "retired"

    # 6. rebind_project diagnoses identity and previews recovery.
    diag = admin_ops.rebind_project(runtime_root, binding.project_id, action="diagnose_identity")
    assert diag["status"] == "healthy"
    proof = SharedRetirementEvidence(
        project_id=binding.project_id,
        machine_name=NODE_A,
        retired_generation=binding.binding_generation,
        successor_generation=Incarnation("gen-successor-1"),
        retirement_proof_digest=DIGEST_A,
        retired_at=NOW_ISO,
    )
    prev = admin_ops.rebind_project(runtime_root, binding.project_id, action="preview", shared_proof=proof)
    assert prev["project_id"] == proj.project_id.value  # type: ignore[union-attr]

    # 7. repair_agent_diagnostics resets faults when idle and refuses when scheduler.lock is held.
    store = DurableStore()
    store.ensure_directory(paths.diagnostics_dir, mode=0o755)
    dirty_faults = FaultStore()
    dirty_faults.record(code="test_fault", subject_key="s", source_revision=1, observed_at=NOW_ISO)
    store.atomic_replace_json(
        paths.diagnostics_faults_file,
        dirty_faults.to_payload(
            runtime_id=ident.runtime_id, instance_id=InstanceId("2" * 32), sample_seq=1, persisted_at=NOW_ISO
        ),
        max_bytes=131_072,
    )
    repaired_diag = admin_ops.repair_agent_diagnostics(runtime_root)
    assert repaired_diag["changed"] is True
    assert "reset_faults" in repaired_diag["actions"]
    assert (
        store.read_json_limited(paths.diagnostics_faults_file, max_bytes=131_072, record_type="faults")["active"] == []
    )

    paths.scheduler_lock.parent.mkdir(parents=True, exist_ok=True)
    paths.scheduler_lock.touch()
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import fcntl, sys; f=open(sys.argv[1],'r+b'); fcntl.flock(f, fcntl.LOCK_EX); print('L', flush=True); sys.stdin.read()",
            str(paths.scheduler_lock),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "L"
        with pytest.raises(OperationalError) as exc_info:
            admin_ops.repair_agent_diagnostics(runtime_root)
        assert exc_info.value.code == "agent_running"
    finally:
        if holder.stdin is not None:
            holder.stdin.close()
        holder.wait(timeout=5)

    # 8. Static Format-7 admin_upgrade_action performs zero disk modifications.
    virgin_dir = tmp_path / "virgin_upgrade"
    for act in ("advance", "pause", "plan", "apply", "validate", "resume"):
        res = admin_ops.admin_upgrade_action(act, shared_root=virgin_dir)  # type: ignore[arg-type]
        assert res.code == "NoActiveUpgrade"
        assert res.schema_format == 7
        assert res.active_upgrade is False
        assert res.changed is False
    assert not virgin_dir.exists()
    with pytest.raises(UsageError):
        admin_ops.admin_upgrade_action("migrate")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 4. Adversarial R1 regression tests
# ---------------------------------------------------------------------------


def _dead_claimant(
    runtime_id: RuntimeId,
    project_id: Any,
    binding_gen: Incarnation,
    acq_id: AcquisitionId,
    attempt_id: Any,
    fencing_token: FencingToken,
    launch_id: LaunchId,
) -> LaunchClaimant:
    scope = os_env.current_process_scope()
    return LaunchClaimant(
        runtime_id=runtime_id,
        project_id=project_id,
        binding_gen=binding_gen,
        acquisition_id=acq_id,
        attempt_id=attempt_id,
        fencing_token=fencing_token,
        launch_id=launch_id,
        runner_nonce=Nonce("ab" * 16),
        host_id=HostId(scope.host_id),
        boot_id=BootId(scope.boot_id),
        pid_ns=scope.pid_ns_inode,
        wrapper_pid=999_999,
        wrapper_start_ticks=1,
    )


def test_setup_lifecycle_adversarial_supersede_format_outcomes_and_sibling_drain(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _persistent_mount(monkeypatch)
    rt_a = tmp_path / "rt_a"
    rt_b = tmp_path / "rt_b"
    proj_a = tmp_path / "proj_a" / ".qexp"
    proj_b = tmp_path / "proj_b" / ".qexp"
    proj_v6 = tmp_path / "proj_v6" / ".qexp"

    # Format-6 root preserves unsupported_project_format + offline migration remediation.
    (proj_v6 / "schema").mkdir(parents=True)
    (proj_v6 / "locks").mkdir(parents=True)
    (proj_v6 / "locks" / "schema.lock").touch()
    atomic_replace_json(
        proj_v6 / "schema" / "version.json",
        {"name": "qexp-project", "format": 6, "minimum_reader_format": 6, "created_at": NOW_ISO},
        max_bytes=4096,
    )
    setup_lifecycle.init_agent_runtime(rt_a, machine_name=NODE_A)
    with pytest.raises(OperationalError) as fmt_exc:
        setup_lifecycle.register_project(rt_a, proj_v6, machine_name=NODE_A)
    assert fmt_exc.value.code == "unsupported_project_format"
    assert fmt_exc.value.remediation

    # Ordinary register_project and active-lease allow_supersede must NOT supersede an actively eligible registration.
    setup_lifecycle.init_project(proj_a, machine_name=NODE_A)
    setup_lifecycle.register_project(rt_a, proj_a, enabled=True, machine_name=NODE_A)
    setup_lifecycle.init_agent_runtime(rt_b, machine_name=NODE_A)
    with pytest.raises(OperationalError) as sup_exc:
        setup_lifecycle.register_project(rt_b, proj_a, enabled=True, machine_name=NODE_A)
    assert sup_exc.value.code == "machine_already_registered"
    with pytest.raises(OperationalError) as active_sup_exc:
        setup_lifecycle.register_project(rt_b, proj_a, enabled=False, machine_name=NODE_A, allow_supersede=True)
    assert active_sup_exc.value.code == "registration_still_eligible"
    # Once the old lease has expired, allow_supersede=True succeeds.
    pstore_a = ProjectStore(proj_a, storage=DurableStore(), require_class_a_for_multiwriter=False)
    reg_store_a = pstore_a._registration_store  # noqa: SLF001
    with reg_store_a._locked(NODE_A, write=True, global_reg=False):  # noqa: SLF001
        head_reg_a = reg_store_a._cell(NODE_A).read_latest(ensure_durable=True)  # noqa: SLF001
        assert hasattr(head_reg_a, "snapshot")
        exp_payload_a = dict(head_reg_a.snapshot.payload)
        exp_payload_a["last_renewed_at"] = "2020-01-01T00:00:00Z"
        exp_payload_a["lease_expires_at"] = "2020-01-01T00:00:10Z"
        exp_payload_a["updated_at"] = "2020-01-01T00:00:00Z"
        reg_store_a._publish(NODE_A, head_reg_a.snapshot.rev, exp_payload_a)  # noqa: SLF001
    superseded = setup_lifecycle.register_project(
        rt_b, proj_a, enabled=False, machine_name=NODE_A, allow_supersede=True
    )
    assert superseded.enabled is False

    # Real ActivationResult(outcome="failed") and StopAgentResult(outcome="timeout") propagate cleanly.
    setup_lifecycle.init_project(proj_b, machine_name=NODE_A)
    up_fail = setup_lifecycle.execute_up(
        rt_b,
        proj_b,
        machine_name=NODE_A,
        activate_cb=lambda _rt: ActivationResult(
            outcome="failed", reason=ReasonRef("activation", "spawn_failed"), detail="boom"
        ),
    )
    assert up_fail.outcome == "failed"
    assert up_fail.agent_started is False
    assert up_fail.agent_status == "failed"

    # Even when lifecycle.json says ACTIVE with a dead owner PID, plan_up sets start_agent=True
    # and execute_up still invokes activate_cb rather than skipping activation.
    from qqtools.plugins.qexp.machine import AgentLifecycleStore, LifecycleOwner

    paths_b = MachinePaths.resolve(rt_b)
    lc_b = AgentLifecycleStore(paths_b)
    lc_cur = lc_b.read_lifecycle_readonly()
    assert lc_cur is not None
    dead_owner = LifecycleOwner(instance_id=InstanceId("9" * 32), boot_id=BOOT_ID, pid=999_997, start_ticks=1)
    atomic_replace_json(
        paths_b.agent_lifecycle_file,
        {
            **lc_cur.to_dict(),
            "state": "ACTIVE",
            "owner": dead_owner.to_dict(),
        },
        max_bytes=16_384,
    )
    stale_plan = setup_lifecycle.plan_up(rt_b, proj_b, machine_name=NODE_A)
    assert stale_plan.start_agent is True
    called_active: list[Path] = []
    up_recover = setup_lifecycle.execute_up(
        rt_b,
        proj_b,
        machine_name=NODE_A,
        activate_cb=lambda rt: called_active.append(rt) or ActivationResult(outcome="started"),
    )
    assert called_active == [rt_b]
    assert up_recover.outcome == "ready"
    assert up_recover.agent_started is True

    # Unverified / missing drain_status payload must NOT be treated as drained, and request carries attenuated caps.
    captured_reqs: list[tuple[PortRequest[Any], float]] = []

    class _UnverifiedPort:
        def execute(self, req: PortRequest[Any], *, timeout_seconds: float, gate_token: Any = None) -> PortEvent[Any]:
            captured_reqs.append((req, timeout_seconds))
            return PortEvent(
                request_id=req.request_id,
                tx_id=req.tx_id,
                operation_kind=req.operation_kind,
                binding_key=req.binding_key,
                executor_epoch=req.registry_revision,  # type: ignore[arg-type]
                registry_revision=req.registry_revision,
                authority_status=AuthorityStatus.CURRENT,
                effect_status=EffectStatus.PROVEN_NO_EFFECT,
                reason=None,
                payload=None,
                worker_slot=None,
                latency_ms=1.0,
            )

    unverified = setup_lifecycle.drain_project(
        rt_b, proj_b, wait=True, timeout_seconds=0.5, oneshot_port_factory=lambda _rt, _rid: _UnverifiedPort()
    )
    assert unverified.outcome == "partial"
    assert unverified.details["state"] == "unavailable"
    req_seen, rem_t = captured_reqs[0]
    assert rem_t > 0.0
    assert req_seen.delegator_principal is PrincipalKind.CLI_DRAIN
    assert (req_seen.actor_capabilities & ~effective_capabilities(PrincipalKind.CLI_DRAIN)) == 0

    # execute_down(stop_agent=True) verifies DISABLED sibling project shared drainage too.
    sibling_calls: list[str] = []

    class _SiblingFailPort:
        def execute(self, req: PortRequest[Any], *, timeout_seconds: float, gate_token: Any = None) -> PortEvent[Any]:
            sibling_calls.append(req.canonical_shared_root)
            is_b = req.canonical_shared_root == str(proj_b)
            payload = (
                ObserveScopeStateResponsePayload(
                    scope_kind="drain_status", verdict=ProofVerdict.VERIFIED, quiescent=True
                )
                if is_b
                else ObserveScopeStateResponsePayload(scope_kind="drain_status", verdict=ProofVerdict.UNVERIFIED)
            )
            return PortEvent(
                request_id=req.request_id,
                tx_id=req.tx_id,
                operation_kind=req.operation_kind,
                binding_key=req.binding_key,
                executor_epoch=req.registry_revision,  # type: ignore[arg-type]
                registry_revision=req.registry_revision,
                authority_status=AuthorityStatus.CURRENT,
                effect_status=EffectStatus.PROVEN_NO_EFFECT,
                reason=None,
                payload=payload,
                worker_slot=None,
                latency_ms=1.0,
            )

    with pytest.raises(OperationalError) as sib_exc:
        setup_lifecycle.execute_down(
            rt_b,
            proj_b,
            wait=True,
            stop_agent=True,
            timeout_seconds=1.0,
            oneshot_port_factory=lambda _rt, _rid: _SiblingFailPort(),
        )
    assert sib_exc.value.code == "agent_stop_refused"
    assert str(proj_a) in sibling_calls

    # StopAgentResult(outcome="timeout") reports failed, not stopped.
    class _AllQuiescentPort:
        def execute(self, req: PortRequest[Any], *, timeout_seconds: float, gate_token: Any = None) -> PortEvent[Any]:
            return PortEvent(
                request_id=req.request_id,
                tx_id=req.tx_id,
                operation_kind=req.operation_kind,
                binding_key=req.binding_key,
                executor_epoch=req.registry_revision,  # type: ignore[arg-type]
                registry_revision=req.registry_revision,
                authority_status=AuthorityStatus.CURRENT,
                effect_status=EffectStatus.PROVEN_NO_EFFECT,
                reason=None,
                payload=ObserveScopeStateResponsePayload(
                    scope_kind="drain_status", verdict=ProofVerdict.VERIFIED, quiescent=True
                ),
                worker_slot=None,
                latency_ms=1.0,
            )

    down_timeout = setup_lifecycle.execute_down(
        rt_b,
        proj_b,
        wait=True,
        stop_agent=True,
        timeout_seconds=1.0,
        stop_cb=lambda _rt: StopAgentResult(outcome="timeout", reason=ReasonRef("activation", "stop_timeout")),
        oneshot_port_factory=lambda _rt, _rid: _AllQuiescentPort(),
    )
    assert down_timeout.outcome == "failed"
    assert down_timeout.agent_stopped is False

    # remove_project passes expected_revision CAS to ProjectRegistry.remove_binding.
    seen_revs: list[ExpectedRevision | None] = []
    orig_remove = ProjectRegistry.remove_binding

    def _spy_remove(self: ProjectRegistry, *args: Any, **kwargs: Any) -> Any:
        seen_revs.append(kwargs.get("expected_revision"))
        return orig_remove(self, *args, **kwargs)

    monkeypatch.setattr(ProjectRegistry, "remove_binding", _spy_remove)
    setup_lifecycle.remove_project(rt_b, proj_b)
    assert len(seen_revs) == 1 and isinstance(seen_revs[0], ExpectedRevision)


def test_machine_ctl_agent_config_defaults_expected_revision(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _persistent_mount(monkeypatch)
    runtime_root = tmp_path / "runtime"
    setup_lifecycle.init_agent_runtime(runtime_root, machine_name=NODE_A, agent_mode="daemon")
    from qqtools.plugins.qexp.machine import MachineConfigStore

    orig_save = MachineConfigStore.save_config
    captured: list[ExpectedRevision | None] = []

    def _spy_save(self: MachineConfigStore, *args: Any, **kwargs: Any) -> Any:
        captured.append(kwargs.get("expected_revision"))
        return orig_save(self, *args, **kwargs)

    monkeypatch.setattr(MachineConfigStore, "save_config", _spy_save)
    res = machine_ctl.set_agent_config(runtime_root, loop_interval_s=9.0)
    assert res.new_value["loop_interval_s"] == 9.0
    assert len(captured) == 1 and captured[0] == ExpectedRevision(Revision(1))


def test_admin_ops_dual_crash_unstick_delivery_fence_and_full_recovery_lifecycle(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _persistent_mount(monkeypatch)
    runtime_root = tmp_path / "runtime"
    shared_root = tmp_path / "proj" / ".qexp"
    setup_lifecycle.init_agent_runtime(runtime_root, machine_name=NODE_A)
    setup_lifecycle.init_project(shared_root, machine_name=NODE_A)
    binding = setup_lifecycle.register_project(runtime_root, shared_root, enabled=True, machine_name=NODE_A)
    paths = MachinePaths.resolve(runtime_root)
    ident = MachineIdentity(paths).load_readonly()
    assert ident is not None
    pstore = ProjectStore(shared_root, storage=DurableStore(), require_class_a_for_multiwriter=False)
    agent_actor = _agent_actor(ident.runtime_id, binding.binding_generation)
    from qqtools.plugins.qexp.kernel import AuthorityMode

    # 1. Pending-only dual-crash (intent_pending.json + dead wrapper + launch_consumed=False) -> auto close_unconsumed.
    tid_pend = _submit_one_task(shared_root, "pending-only")
    agg_p = pstore.reader.read_task(tid_pend)
    assert agg_p is not None
    acq_p = AcquisitionId("acq-pending-01")
    live_now = datetime.now(timezone.utc)
    live_clock = ClockObservation(
        observation_id="obs-pend",
        provider=ClockProviderKind.CHRONY,
        observed_at=live_now,
        monotonic_observed_at=time.monotonic(),
        boot_id=BOOT_ID,
        lower_error_seconds=0.05,
        upper_error_seconds=0.05,
        max_drift_rate=1e-4,
        provider_margin_seconds=0.1,
    )
    claim_p = pstore.commit_claim(
        CommitClaimRequest(
            task_id=tid_pend,
            tx_id=TxId("tx-claim-pend-01"),
            machine_name=NODE_A,
            acquisition_id=acq_p,
            assigned_gpus=(0,),
            assigned_cpus=0,
            authority_mode=AuthorityMode.BOUNDED_LEASE,
            clock_observation=live_clock,
            expected_task_rev=ExpectedRevision(agg_p.rev),
            updated_at=live_now,
        ),
        actor=agent_actor,
    )
    assert claim_p.active_claim is not None
    lid_p = LaunchId("launch-pending-01")
    auth_p = pstore.authorize_launch(
        AuthorizeLaunchRequest(
            task_id=tid_pend,
            tx_id=TxId("tx-auth-pend-01"),
            attempt_id=claim_p.active_claim.attempt_id,
            fencing_token=claim_p.active_claim.fencing_token,
            machine_name=NODE_A,
            acquisition_id=acq_p,
            launch_id=lid_p,
            caller_clock=live_clock,
            updated_at=live_now,
        ),
        actor=agent_actor,
    )
    assert auth_p.status == "authorized"
    clm_p = _dead_claimant(
        ident.runtime_id,
        binding.project_id,
        binding.binding_generation,
        acq_p,
        claim_p.active_claim.attempt_id,
        claim_p.active_claim.fencing_token,
        lid_p,
    )
    exec_evidence.write_intent_pending(paths.root, exec_evidence.IntentPendingRecord(tid_pend, 1, clm_p, NOW_ISO))
    closed = admin_ops.unstick_attempt(
        shared_root,
        runtime_root,
        tid_pend,
        claim_p.active_claim.attempt_id,
        action="auto",
        machine_name=NODE_A,
        require_class_a_for_multiwriter=False,
    )
    assert closed["action"] == "close_unconsumed"
    assert closed["outcome"] == "closed_unconsumed"

    # 2. Consumed-only (intent.json without registration.json, dead wrapper) -> fail-closed launch_unverifiable.
    tid_cons = _submit_one_task(shared_root, "consumed-only")
    agg_c = pstore.reader.read_task(tid_cons)
    assert agg_c is not None
    acq_c = AcquisitionId("acq-consumed-01")
    claim_c = pstore.commit_claim(
        CommitClaimRequest(
            task_id=tid_cons,
            tx_id=TxId("tx-claim-cons-01"),
            machine_name=NODE_A,
            acquisition_id=acq_c,
            assigned_gpus=(0,),
            assigned_cpus=0,
            authority_mode=AuthorityMode.BOUNDED_LEASE,
            clock_observation=_clock_obs("obs-cons"),
            expected_task_rev=ExpectedRevision(agg_c.rev),
            updated_at=NOW,
        ),
        actor=agent_actor,
    )
    assert claim_c.active_claim is not None
    clm_c = _dead_claimant(
        ident.runtime_id,
        binding.project_id,
        binding.binding_generation,
        acq_c,
        claim_c.active_claim.attempt_id,
        claim_c.active_claim.fencing_token,
        LaunchId("launch-consumed-01"),
    )
    exec_evidence.write_launch_intent(
        paths.root,
        exec_evidence.LaunchIntentRecord(
            claimant=clm_c,
            task_id=tid_cons,
            attempt_number=1,
            assigned_gpus=(0,),
            is_cpu_only=False,
            command=("echo", "hi"),
            working_directory=str(tmp_path),
            consume_winner_proof={
                "cell_incarnation": "inc-1",
                "rev": 1,
                "tx_id": "tx-consume-01",
                "commit_nonce": "0123456789abcdef",
            },
            created_at=NOW_ISO,
        ),
    )
    with pytest.raises(OperationalError) as cons_exc:
        admin_ops.unstick_attempt(
            shared_root,
            runtime_root,
            tid_cons,
            claim_c.active_claim.attempt_id,
            action="auto",
            machine_name=NODE_A,
            require_class_a_for_multiwriter=False,
        )
    assert cons_exc.value.code == "launch_unverifiable"

    # 3. Empty evidence bundle -> auto refuses to default to supersede.
    tid_empty = _submit_one_task(shared_root, "empty-ev")
    agg_e = pstore.reader.read_task(tid_empty)
    assert agg_e is not None
    claim_e = pstore.commit_claim(
        CommitClaimRequest(
            task_id=tid_empty,
            tx_id=TxId("tx-claim-empty-01"),
            machine_name=NODE_A,
            acquisition_id=AcquisitionId("acq-empty-01"),
            assigned_gpus=(0,),
            assigned_cpus=0,
            authority_mode=AuthorityMode.BOUNDED_LEASE,
            clock_observation=_clock_obs("obs-empty"),
            expected_task_rev=ExpectedRevision(agg_e.rev),
            updated_at=NOW,
        ),
        actor=agent_actor,
    )
    assert claim_e.active_claim is not None
    with pytest.raises(OperationalError) as emp_exc:
        admin_ops.unstick_attempt(
            shared_root,
            runtime_root,
            tid_empty,
            claim_e.active_claim.attempt_id,
            action="auto",
            machine_name=NODE_A,
            require_class_a_for_multiwriter=False,
        )
    assert emp_exc.value.code == "unstick_requires_explicit_action"

    # 4. Default delivery_fence blocks notification send if binding/runtime changes.
    fence = admin_ops._make_delivery_fence(
        paths,
        shared_root=shared_root,
        project_id=binding.project_id,
        expected_runtime_id=ident.runtime_id,
        expected_binding_gen=Incarnation("gen-stale-999"),
        storage=DurableStore(),
    )
    with pytest.raises(OperationalError) as fence_exc:
        fence()
    assert fence_exc.value.code == "delivery_fenced"

    # 5. Full RecoveryStore lifecycle via rebind_project (incl. failed precheck blocking confirm).
    from datetime import timedelta as _td

    from qqtools.plugins.qexp.project import ExpirePrelaunchRequest, RetireMachineRequest

    setup_lifecycle.disable_project(runtime_root, shared_root)
    retire_dt = max(NOW, datetime.now(timezone.utc)) + _td(hours=2)
    retire_clock = ClockObservation(
        observation_id="obs-retire-rebind",
        provider=ClockProviderKind.CHRONY,
        observed_at=retire_dt,
        monotonic_observed_at=500.0,
        boot_id=BOOT_ID,
        lower_error_seconds=0.005,
        upper_error_seconds=0.005,
        max_drift_rate=0.0001,
        provider_margin_seconds=0.0,
    )
    cli_retire_actor = VerifiedActor.for_principal(PrincipalKind.CLI, machine_name=NODE_A)
    cli_drain_actor = VerifiedActor.for_principal(PrincipalKind.CLI_DRAIN, machine_name=NODE_A)
    for _tid_open, _claim_open, _tx_sfx in (
        (tid_cons, claim_c.active_claim, "cons"),
        (tid_empty, claim_e.active_claim, "empty"),
    ):
        assert _claim_open is not None
        pstore.expire_prelaunch_claim(
            ExpirePrelaunchRequest(
                task_id=_tid_open,
                tx_id=TxId(f"tx-exp-rebind-{_tx_sfx}"),
                attempt_id=_claim_open.attempt_id,
                fencing_token=_claim_open.fencing_token,
                expired_at=retire_dt,
                now_monotonic=500.0,
            ),
            reclaimer_clock=retire_clock,
            actor=cli_drain_actor,
        )
    pstore.retire_machine(
        RetireMachineRequest(
            machine_name=NODE_A,
            expected_generation=binding.binding_generation,
            reason="rebind_test_retire",
            now_utc=retire_dt,
            now_monotonic=500.0,
        ),
        reclaimer_clock=retire_clock,
        actor=cli_retire_actor,
    )
    succ_gen = Incarnation("gen-successor-2")
    proof = SharedRetirementEvidence(
        project_id=binding.project_id,
        machine_name=NODE_A,
        retired_generation=binding.binding_generation,
        successor_generation=succ_gen,
        retirement_proof_digest=DIGEST_A,
        retired_at=retire_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    prev = admin_ops.rebind_project(runtime_root, binding.project_id, action="preview", shared_proof=proof)
    assert prev["can_prepare"] is True
    op_id = OperationId("op-rebind-01")
    prep = admin_ops.rebind_project(
        runtime_root,
        binding.project_id,
        action="prepare",
        operation_id=op_id,
        expected_digest=prev["expected_digest"],
        shared_proof=proof,
    )
    assert prep["phase"] == "prepared"
    inst = admin_ops.rebind_project(runtime_root, binding.project_id, action="install_successor", operation_id=op_id)
    assert inst["phase"] == "awaiting_precheck"
    fail_pre = admin_ops.rebind_project(
        runtime_root,
        binding.project_id,
        action="record_precheck",
        operation_id=op_id,
        precheck_outcome=SharedPrecheckOutcome(
            operation_id=op_id,
            project_id=binding.project_id,
            successor_generation=succ_gen,
            passed=False,
            precheck_digest=Digest("b" * 64),
            checked_at=NOW_ISO,
            failure_reasons=(ReasonRef("project", "registration_missing"),),
        ),
    )
    assert fail_pre["phase"] == "awaiting_precheck"
    with pytest.raises(MachineError):
        admin_ops.rebind_project(
            runtime_root,
            binding.project_id,
            action="confirm",
            operation_id=op_id,
            confirm_generation=succ_gen,
        )
    pass_pre = admin_ops.rebind_project(
        runtime_root,
        binding.project_id,
        action="record_precheck",
        operation_id=op_id,
        precheck_outcome=SharedPrecheckOutcome(
            operation_id=op_id,
            project_id=binding.project_id,
            successor_generation=succ_gen,
            passed=True,
            precheck_digest=Digest("c" * 64),
            checked_at=NOW_ISO,
        ),
    )
    assert pass_pre["phase"] == "awaiting_confirmation"
    conf = admin_ops.rebind_project(
        runtime_root,
        binding.project_id,
        action="confirm",
        operation_id=op_id,
        confirm_generation=succ_gen,
    )
    assert conf["status"] == "confirmed"
    shared_after = pstore.reader.read_machine_registration(NODE_A, ensure_durable=True)
    assert shared_after is not None
    assert shared_after.status == "eligible"
    assert shared_after.registration_generation == succ_gen
    from dataclasses import replace as _replace

    agent_actor = _replace(agent_actor, registration_generation=succ_gen)

    # 6. Real LocalResponsibilityRecord + mismatched exit.json -> verify_exit_proof blocks commit_terminal.
    tid_bad_exit = _submit_one_task(shared_root, "bad-exit-rec")
    agg_bx = pstore.reader.read_task(tid_bad_exit)
    assert agg_bx is not None
    acq_bx = AcquisitionId("acq-bad-exit-01")
    claim_bx = pstore.commit_claim(
        CommitClaimRequest(
            task_id=tid_bad_exit,
            tx_id=TxId("tx-claim-bx-01"),
            machine_name=NODE_A,
            acquisition_id=acq_bx,
            assigned_gpus=(0,),
            assigned_cpus=0,
            authority_mode=AuthorityMode.BOUNDED_LEASE,
            clock_observation=_clock_obs("obs-bx"),
            expected_task_rev=ExpectedRevision(agg_bx.rev),
            updated_at=NOW,
        ),
        actor=agent_actor,
    )
    assert claim_bx.active_claim is not None
    scope = os_env.current_process_scope()
    pi_bx = ProcessIdentity(
        host_id=HostId(scope.host_id),
        boot_id=BootId(scope.boot_id),
        pid_ns=scope.pid_ns_inode,
        wrapper_pid=None,
        wrapper_start_ticks=None,
        process_group_id=999_998,
        process_group_start_ticks=1,
    )
    rec_bx = LocalResponsibilityRecord(
        schema_version=2,
        acquisition_id=acq_bx,
        rev=1,
        state=LocalResponsibilityState.LIVE,
        capacity_held=True,
        identity=ResponsibilityIdentity(
            runtime_id=ident.runtime_id,
            project_id=binding.project_id,
            shared_root=os.fspath(shared_root),
            machine_name=NODE_A,
            binding_generation=succ_gen,
            task_id=tid_bad_exit,
            group_name=None,
            attempt_id=claim_bx.active_claim.attempt_id,
            attempt_number=1,
            fencing_token=claim_bx.active_claim.fencing_token,
        ),
        resources=ResponsibilityResources(
            lane="gpu",
            gpu_ids=(0,),
            cpu_slots=None,
            admission_role="primary",
            admitted_as_borrow=False,
            borrow_grant_id=None,
            gpu_limit_gpus=None,
            group_worker_set_epoch=None,
            worker_state_epoch=None,
        ),
        send_gate=ResponsibilitySendGate(tx_id=None, executor_epoch=None, request_id=None, committed_at=None),
        execution=ResponsibilityExecution(
            launch_id=LaunchId("launch-bx-01"),
            launch_claimant=None,
            process_identity=pi_bx,
            process_created_at=NOW_ISO,
            launch_unverifiable_intent_digest=None,
            launch_unverifiable_reason=None,
            detached_historical=False,
            evidence_dir_created=True,
            termination_decision_id=None,
            termination_reason=None,
            termination_requested_at=None,
            local_exited_at=None,
            local_exit_proof=None,
        ),
        settlement=ResponsibilitySettlement(
            shared_outcome=None,
            shared_proof_kind=None,
            shared_proof_ref=None,
            shared_proof_digest=None,
            shared_settled_at=None,
            release_due_effect_id=None,
            task_cleaned_tombstone=False,
        ),
        cleanup_receipt=None,
        created_at=NOW_ISO,
        updated_at=NOW_ISO,
    )
    atomic_replace_json(paths.responsibility_file(acq_bx), rec_bx.to_dict(), max_bytes=32_768, mode=0o644)
    exec_evidence.write_exit(
        paths.root,
        exec_evidence.ExitRecord(
            project_id=binding.project_id,
            task_id=tid_bad_exit,
            attempt_id=claim_bx.active_claim.attempt_id,
            attempt_number=1,
            acquisition_id=acq_bx,
            fencing_token=FencingToken(claim_bx.active_claim.fencing_token.value + 99),
            launch_id=LaunchId("launch-bx-wrong"),
            runner_nonce=Nonce("cd" * 16),
            process_identity=pi_bx,
            observed_exit_code=0,
            signal=None,
            observed_at=NOW_ISO,
        ),
    )
    with pytest.raises(OperationalError) as bx_exc:
        admin_ops.unstick_attempt(
            shared_root,
            runtime_root,
            tid_bad_exit,
            claim_bx.active_claim.attempt_id,
            action="auto",
            acquisition_id=acq_bx,
            machine_name=NODE_A,
            require_class_a_for_multiwriter=False,
        )
    assert bx_exc.value.code == "exit_identity_mismatch"

    # 7. Real AUTH_PENDING record without MUTATE_CAPACITY fails closed via plan_attempt_reconciliation.
    tid_cap = _submit_one_task(shared_root, "auth-pend-cap")
    agg_cap = pstore.reader.read_task(tid_cap)
    assert agg_cap is not None
    acq_cap = AcquisitionId("acq-auth-cap-01")
    claim_cap = pstore.commit_claim(
        CommitClaimRequest(
            task_id=tid_cap,
            tx_id=TxId("tx-claim-cap-01"),
            machine_name=NODE_A,
            acquisition_id=acq_cap,
            assigned_gpus=(0,),
            assigned_cpus=0,
            authority_mode=AuthorityMode.BOUNDED_LEASE,
            clock_observation=_clock_obs("obs-cap"),
            expected_task_rev=ExpectedRevision(agg_cap.rev),
            updated_at=NOW,
        ),
        actor=agent_actor,
    )
    assert claim_cap.active_claim is not None
    rec_cap = LocalResponsibilityRecord(
        schema_version=2,
        acquisition_id=acq_cap,
        rev=1,
        state=LocalResponsibilityState.AUTH_PENDING,
        capacity_held=True,
        identity=ResponsibilityIdentity(
            runtime_id=ident.runtime_id,
            project_id=binding.project_id,
            shared_root=os.fspath(shared_root),
            machine_name=NODE_A,
            binding_generation=succ_gen,
            task_id=tid_cap,
            group_name=None,
            attempt_id=claim_cap.active_claim.attempt_id,
            attempt_number=1,
            fencing_token=claim_cap.active_claim.fencing_token,
        ),
        resources=rec_bx.resources,
        send_gate=rec_bx.send_gate,
        execution=ResponsibilityExecution(
            launch_id=LaunchId("launch-cap-01"),
            launch_claimant=None,
            process_identity=None,
            process_created_at=None,
            launch_unverifiable_intent_digest=None,
            launch_unverifiable_reason=None,
            detached_historical=False,
            evidence_dir_created=False,
            termination_decision_id=None,
            termination_reason=None,
            termination_requested_at=None,
            local_exited_at=None,
            local_exit_proof=None,
        ),
        settlement=rec_bx.settlement,
        cleanup_receipt=None,
        created_at=NOW_ISO,
        updated_at=NOW_ISO,
    )
    atomic_replace_json(paths.responsibility_file(acq_cap), rec_cap.to_dict(), max_bytes=32_768, mode=0o644)
    with pytest.raises(OperationalError) as cap_exc:
        admin_ops.unstick_attempt(
            shared_root,
            runtime_root,
            tid_cap,
            claim_cap.active_claim.attempt_id,
            action="auto",
            acquisition_id=acq_cap,
            machine_name=NODE_A,
            require_class_a_for_multiwriter=False,
        )
    assert cap_exc.value.code == "requires_agent_capacity_authority"

    # 8. Wrong acquisition_id while a real responsibility exists fails closed with acquisition_id_mismatch.
    with pytest.raises(OperationalError) as mis_exc:
        admin_ops.unstick_attempt(
            shared_root,
            runtime_root,
            tid_cap,
            claim_cap.active_claim.attempt_id,
            action="auto",
            acquisition_id=AcquisitionId("acq-wrong-999"),
            machine_name=NODE_A,
            require_class_a_for_multiwriter=False,
        )
    assert mis_exc.value.code == "acquisition_id_mismatch"

    # 9. BusyLockYield on read_census fails closed instead of treating contention as empty.
    from qqtools.plugins.qexp.machine import BusyLockYield

    monkeypatch.setattr(CapacityLedger, "read_census", lambda self, **kw: BusyLockYield("local_admission"))
    with pytest.raises(OperationalError) as busy_exc:
        admin_ops.unstick_attempt(
            shared_root,
            runtime_root,
            tid_empty,
            claim_e.active_claim.attempt_id,
            action="auto",
            machine_name=NODE_A,
            require_class_a_for_multiwriter=False,
        )
    assert busy_exc.value.code == "local_admission_busy_or_unverified"


def test_execute_up_readiness_probe_retries_transient_unverified_and_fails_fast(tmp_path: Path) -> None:
    runtime_root = tmp_path / "rt-up-probe"
    proj_root = tmp_path / "proj-up-probe" / ".qexp"
    setup_lifecycle.init_agent_runtime(runtime_root, machine_name=NODE_A, allow_volatile_for_test=True)
    setup_lifecycle.init_project(proj_root, machine_name=NODE_A)

    calls = 0

    class _TransientThenVerifiedPort:
        def execute(self, req: PortRequest[Any], *, timeout_seconds: float, gate_token: Any = None) -> PortEvent[Any]:
            nonlocal calls
            calls += 1
            verdict = ProofVerdict.UNVERIFIED if calls == 1 else ProofVerdict.VERIFIED
            return PortEvent(
                request_id=req.request_id,
                tx_id=req.tx_id,
                operation_kind=req.operation_kind,
                binding_key=req.binding_key,
                executor_epoch=req.registry_revision,  # type: ignore[arg-type]
                registry_revision=req.registry_revision,
                authority_status=AuthorityStatus.CURRENT,
                effect_status=EffectStatus.PROVEN_NO_EFFECT,
                reason=None,
                payload=ObserveScopeStateResponsePayload(scope_kind="primary_demand", verdict=verdict),
                worker_slot=None,
                latency_ms=1.0,
            )

    res_ok = setup_lifecycle.execute_up(
        runtime_root,
        proj_root,
        machine_name=NODE_A,
        timeout_seconds=2.0,
        allow_volatile_for_test=True,
        activate_cb=lambda _rt: ActivationResult(outcome="started"),
        oneshot_port_factory=lambda _rt, _rid: _TransientThenVerifiedPort(),
    )
    assert calls == 2
    assert res_ok.outcome == "ready"
    assert res_ok.warnings == ()

    non_retry_calls = 0

    class _NonRetryablePort:
        def execute(self, req: PortRequest[Any], *, timeout_seconds: float, gate_token: Any = None) -> PortEvent[Any]:
            nonlocal non_retry_calls
            non_retry_calls += 1
            return PortEvent(
                request_id=req.request_id,
                tx_id=req.tx_id,
                operation_kind=req.operation_kind,
                binding_key=req.binding_key,
                executor_epoch=req.registry_revision,  # type: ignore[arg-type]
                registry_revision=req.registry_revision,
                authority_status=AuthorityStatus.CURRENT,
                effect_status=EffectStatus.PROVEN_NO_EFFECT,
                reason=ReasonRef("isolation", "binding_disabled"),
                payload=ObserveScopeStateResponsePayload(scope_kind="primary_demand", verdict=ProofVerdict.UNVERIFIED),
                worker_slot=None,
                latency_ms=1.0,
            )

    res_partial = setup_lifecycle.execute_up(
        runtime_root,
        proj_root,
        machine_name=NODE_A,
        timeout_seconds=2.0,
        allow_volatile_for_test=True,
        activate_cb=lambda _rt: ActivationResult(outcome="already_running"),
        oneshot_port_factory=lambda _rt, _rid: _NonRetryablePort(),
    )
    assert non_retry_calls == 1
    assert res_partial.outcome == "partial"
    assert any("binding_disabled" in w for w in res_partial.warnings)
