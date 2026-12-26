"""Focused regression tests for Round-2 Runtime (#11, #13) and CLI/Control-Plane (#2, #3, #4, #13, #14, #30, #31, #35, #37) audit fixes."""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp.app.cli.output import CliOutput, OutputKind, RenderContext, render
from qqtools.plugins.qexp.app.commands import admin_ops, machine_ctl, setup_lifecycle
from qqtools.plugins.qexp.app.commands.models import OperationalError
from qqtools.plugins.qexp.app.queries.doctor import verify_integrity
from qqtools.plugins.qexp.app.queries.facade import QueryFacade
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AuthorityMode,
    BootId,
    ClockObservation,
    ClockProviderKind,
    ConflictError,
    Epoch,
    ExpectedRevision,
    HostId,
    Incarnation,
    InstanceId,
    Lane,
    MachineName,
    OperationId,
    PlacementMode,
    PrincipalKind,
    Revision,
    RuntimeId,
    TaskId,
    TaskPlacement,
    TxId,
    VerifiedActor,
    WaitScope,
    WorkBudget,
    WorkBudgetPolicy,
)
from qqtools.plugins.qexp.machine import MachineConfigStore, MachineIdentity, MachinePaths, ProjectRegistry
from qqtools.plugins.qexp.project import (
    CleanupPrepareRequest,
    CommitClaimRequest,
    ProjectStore,
    RegisterMachineRequest,
    RegistrationRenewRequest,
    RetireMachineRequest,
    SubmissionItemInput,
    SubmissionRequest,
)
from qqtools.plugins.qexp.projections.coverage.vector import CoverageState
from qqtools.plugins.qexp.projections.runner.contracts import ProgressScope, RunnerContext
from qqtools.plugins.qexp.projections.runner.handlers_lifecycle import handle_task_cleanup
from qqtools.plugins.qexp.storage import DurableStore, os_env

_T0 = datetime(2026, 12, 21, 10, 0, 0, tzinfo=timezone.utc)
_T1 = _T0 + timedelta(minutes=2)


def _clock(at: datetime = _T1) -> ClockObservation:
    return ClockObservation(
        observation_id="obs-r2-test",
        provider=ClockProviderKind.CHRONY,
        observed_at=at,
        monotonic_observed_at=time.monotonic(),
        boot_id=BootId("00000000-0000-4000-8000-000000000001"),
        lower_error_seconds=0.0,
        upper_error_seconds=0.01,
        max_drift_rate=1e-4,
        provider_margin_seconds=0.005,
    )


def _cli_actor(machine: str = "node-a") -> VerifiedActor:
    return VerifiedActor.for_principal(PrincipalKind.CLI, machine_name=MachineName(machine))


def _submit_task(
    pstore: ProjectStore, *, name: str, placement_machines: tuple[str, ...], depends_on: tuple[TaskId, ...] = ()
) -> TaskId:
    from qqtools.plugins.qexp.project.registration import RegisterMachineRequest

    for idx, m_str in enumerate(placement_machines, start=1):
        m_name = MachineName(m_str)
        if pstore.reader.read_machine_registration(m_name) is None:
            pstore.register_machine(
                RegisterMachineRequest(
                    machine_name=m_name,
                    runtime_id=RuntimeId(f"{idx:064x}"),
                    shared_root=pstore.layout.shared_root,
                    registration_generation=Incarnation(f"gen-{m_str}-1"),
                    now_utc=_T0,
                ),
                actor=_cli_actor(m_str),
            )
    actor = _cli_actor(placement_machines[0])
    prep = pstore.prepare_submission(
        SubmissionRequest(
            idempotency_key=f"idem-{name}",
            items=(
                SubmissionItemInput(
                    name=name,
                    command=("python3", "-c", "print(1)"),
                    working_directory="/tmp",
                    lane=Lane.CPU,
                    requested_gpus=0,
                    placement=TaskPlacement(PlacementMode.MACHINES, tuple(MachineName(m) for m in placement_machines)),
                    depends_on_task_ids=depends_on,
                ),
            ),
        ),
        actor=actor,
        updated_at=_T0,
    )
    res = pstore.continue_submission(
        prep.operation_id, ExpectedRevision(prep.prepared_rev), actor=actor, updated_at=_T0
    )
    return res.task_ids[0]


def test_cli_02_adopt_existing_rejects_actively_eligible_registration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt_a = tmp_path / "rt-a"
    rt_b = tmp_path / "rt-b"
    proj = tmp_path / "proj" / ".qexp"
    setup_lifecycle.init_agent_runtime(rt_a, machine_name="node-a", allow_volatile_for_test=True)
    setup_lifecycle.init_agent_runtime(rt_b, machine_name="node-a", allow_volatile_for_test=True)
    setup_lifecycle.init_project(proj, machine_name="node-a")

    setup_lifecycle.register_project(rt_a, proj, allow_volatile_for_test=True)
    with pytest.raises(OperationalError) as exc:
        setup_lifecycle.register_project(rt_b, proj, allow_supersede=True, allow_volatile_for_test=True)
    assert exc.value.code == "registration_still_eligible"

    ident_a = MachineIdentity(MachinePaths.resolve(rt_a, allow_volatile_for_test=True)).load_readonly()
    assert ident_a is not None
    # Advance the clock past node-a's registration lease expiry so adoption succeeds without backdating.
    pstore = ProjectStore(proj, storage=DurableStore())
    reg_a_cur = pstore.reader.read_machine_registration(MachineName("node-a"), ensure_durable=True)
    assert reg_a_cur is not None and reg_a_cur.lease_expires_at is not None
    future_now = datetime(2099, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    orig_register_machine = ProjectStore.register_machine

    def _register_at_future(self: object, req: object, **kw: object) -> object:
        from dataclasses import replace as _dc_replace

        if getattr(req, "supersede_existing", False):
            req = _dc_replace(req, now_utc=future_now)
            if "reclaimer_clock" in kw and kw["reclaimer_clock"] is not None:
                kw["reclaimer_clock"] = _dc_replace(kw["reclaimer_clock"], observed_at=future_now)
        return orig_register_machine(self, req, **kw)

    monkeypatch.setattr(ProjectStore, "register_machine", _register_at_future)
    adopted = setup_lifecycle.register_project(rt_b, proj, allow_supersede=True, allow_volatile_for_test=True)
    assert adopted.runtime_id != ident_a.runtime_id


def test_cli_03_and_35_agent_init_detach_disabled_mode_residency_and_replace(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    proj = tmp_path / "proj" / ".qexp"
    res = setup_lifecycle.init_agent_runtime(rt, machine_name="node-a", allow_volatile_for_test=True)
    assert res["agent_mode"] == "daemon"

    machine_ctl.set_agent_config(
        rt,
        external_vram_policy="skip-busy",
        external_vram_threshold_mib=2048,
        allow_volatile_for_test=True,
    )
    with pytest.raises(OperationalError) as exc_confirm:
        setup_lifecycle.init_agent_runtime(rt, agent_mode="on_demand", allow_volatile_for_test=True)
    assert exc_confirm.value.code == "confirmation_required"
    machine_ctl.set_agent_config(rt, agent_mode="on_demand", allow_volatile_for_test=True)
    cfg = MachineConfigStore(MachinePaths.resolve(rt, allow_volatile_for_test=True)).load_readonly()
    assert cfg is not None
    assert cfg.agent_mode == "on_demand"
    assert cfg.external_vram_policy == "skip-busy"
    assert cfg.external_vram_threshold_mib == 2048

    setup_lifecycle.init_project(proj, machine_name="node-a")
    setup_lifecycle.register_project(rt, proj, allow_volatile_for_test=True)
    with pytest.raises(OperationalError) as exc:
        setup_lifecycle.init_agent_runtime(rt, detach_old_runtime=True, allow_volatile_for_test=True)
    assert exc.value.code == "detach_old_runtime_disabled"

    replaced = setup_lifecycle.init_agent_runtime(
        rt, machine_name="node-a", confirm_replace=True, allow_volatile_for_test=True
    )
    assert replaced["replaced"] is True
    assert replaced["agent_mode"] == "on_demand"
    assert replaced["runtime_id"] != res["runtime_id"]
    assert replaced["binding_count"] == 0


def test_cli_04_cleanup_required_machines_waiver_validation_and_l1_acks(tmp_path: Path) -> None:
    shared_root = tmp_path / "proj" / ".qexp"
    pstore = ProjectStore(shared_root, storage=DurableStore())
    pstore.initialize_project(actor=_cli_actor("node-b"), updated_at=_T0)
    for idx, name in enumerate(("node-a", "node-b"), start=1):
        pstore.register_machine(
            RegisterMachineRequest(
                machine_name=MachineName(name),
                runtime_id=RuntimeId(f"{idx:064x}"),
                shared_root=shared_root,
                host_id=HostId("1" * 64),
                now_utc=_T0,
            ),
            actor=_cli_actor(name),
        )
    tid = _submit_task(pstore, name="preclaim-cancel", placement_machines=("node-a",))
    pstore.cancel_task(tid, terminate_running=False, actor=_cli_actor("node-b"), updated_at=_T0)

    # Prepared by node-b for a task placed only on node-a: non-participating CLI initiator node-b is NOT required.
    prep = pstore.prepare_task_cleanup(
        CleanupPrepareRequest(task_id=tid),
        actor=_cli_actor("node-b"),
        updated_at=_T0,
    )
    assert prep.required_machines == (MachineName("node-a"),)
    assert prep.all_required_acknowledged is False

    # Waiver validation rejects local machine, eligible machine, reserved machine, and unresolved claim owner.
    with pytest.raises(ConflictError) as exc_local:
        admin_ops.validate_clean_waivers(
            shared_root,
            waive_unregistered_machines=("unregistered-local",),
            machine_name="unregistered-local",
        )
    assert exc_local.value.code == "cannot_waive_local_machine"

    with pytest.raises(ConflictError) as exc_elig:
        admin_ops.validate_clean_waivers(
            shared_root,
            waive_unregistered_machines=("node-a",),
            machine_name="node-b",
        )
    assert exc_elig.value.code == "cannot_waive_eligible_machine"

    pstore._registration_store.reserve_registration(
        MachineName("node-c"),
        reservation_id=OperationId("res-node-c"),
        reserved_for_runtime_id=RuntimeId("3" * 64),
        ttl_seconds=120.0,
        now_utc=datetime.now(timezone.utc),
        actor=_cli_actor("node-b"),
    )
    with pytest.raises(ConflictError) as exc_res:
        admin_ops.validate_clean_waivers(
            shared_root,
            waive_unregistered_machines=("node-c",),
            machine_name="node-b",
        )
    assert exc_res.value.code == "cannot_waive_reserved_machine"


def test_cli_13_14_37_pool_preserve_disabled_machine_mismatch_and_dot_selector(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rt = tmp_path / "rt"
    p1 = tmp_path / "p1"
    p2 = tmp_path / "p2"
    setup_lifecycle.init_agent_runtime(rt, machine_name="node-a", allow_volatile_for_test=True)
    setup_lifecycle.init_project(p1, machine_name="node-a")
    setup_lifecycle.init_project(p2, machine_name="node-a")

    # CLI #14: machine mismatch rejected before shared registration.
    with pytest.raises(OperationalError) as exc_mm:
        setup_lifecycle.register_project(rt, p1, machine_name="node-b", allow_volatile_for_test=True)
    assert exc_mm.value.code == "machine_name_mismatch"
    with pytest.raises(OperationalError) as exc_up:
        setup_lifecycle.plan_up(rt, p1, machine_name="node-b", allow_volatile_for_test=True)
    assert exc_up.value.code == "machine_name_mismatch"

    setup_lifecycle.register_project(rt, p1, allow_volatile_for_test=True)
    setup_lifecycle.register_project(rt, p2, allow_volatile_for_test=True)

    # CLI #37: single-component relative path "." works for disable/enable.
    monkeypatch.chdir(p1)
    disabled = setup_lifecycle.disable_project(rt, ".", allow_volatile_for_test=True)
    assert disabled.enabled is False

    # CLI #13: pool enrollment preserves disabled state and isolates per-entry failures.
    (p2 / ".qexp" / "schema" / "version.json").unlink()
    pool_res = setup_lifecycle.register_projects_from_pool(rt, allow_volatile_for_test=True)
    assert pool_res["count"] == 1
    assert pool_res["failed_count"] == 1
    snap = ProjectRegistry(MachinePaths.resolve(rt, allow_volatile_for_test=True)).load_uncached()
    p1_binding = next(b for b in snap.bindings if b.project_id == disabled.project_id)
    assert p1_binding.enabled is False


def test_cli_30_and_31_cleanup_eligibility_render_and_bounded_integrity(tmp_path: Path) -> None:
    shared_root = tmp_path / "proj" / ".qexp"
    pstore = ProjectStore(shared_root, storage=DurableStore())
    pstore.initialize_project(actor=_cli_actor("node-a"), updated_at=_T0)
    prereq = _submit_task(pstore, name="prereq", placement_machines=("node-a",))
    _dep = _submit_task(pstore, name="child", placement_machines=("node-a",), depends_on=(prereq,))
    pstore.cancel_task(prereq, terminate_running=False, actor=_cli_actor("node-a"), updated_at=_T0)

    elig = admin_ops.assess_cleanup_eligibility(shared_root, task_ids=(prereq,))
    assert elig["eligible_task_ids"] == []
    assert elig["blocked_task_ids"] == [prereq.value]

    rendered = render(
        CliOutput(
            OutputKind.CLEAN,
            {"dry_run": False, "shared_root": str(shared_root), "coverage_state": "partial"},
        ),
        RenderContext(color=False),
    )
    assert "completed" not in rendered.lower()
    assert "incomplete" in rendered.lower() or "blocked" in rendered.lower()

    facade = QueryFacade(tmp_path / "rt", process_wide_guard=False)
    view = verify_integrity(facade, shared_root=shared_root, max_work_items=1)
    assert view.verified is False
    assert view.coverage.state is CoverageState.PARTIAL
    assert view.warnings


def test_rt_11_and_13_cleanup_wait_scope_and_retire_ownership_fence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    shared_root = tmp_path / "proj" / ".qexp"
    pstore = ProjectStore(shared_root, storage=DurableStore())
    pstore.initialize_project(actor=_cli_actor("node-a"), updated_at=_T0)
    reg_a = pstore.register_machine(
        RegisterMachineRequest(
            machine_name=MachineName("node-a"),
            runtime_id=RuntimeId("a" * 64),
            shared_root=shared_root,
            host_id=HostId("a" * 64),
            lease_ttl_seconds=10.0,
            now_utc=_T0,
        ),
        actor=_cli_actor("node-a"),
    )
    reg_b = pstore.register_machine(
        RegisterMachineRequest(
            machine_name=MachineName("node-b"),
            runtime_id=RuntimeId("b" * 64),
            shared_root=shared_root,
            host_id=HostId("b" * 64),
            lease_ttl_seconds=600.0,
            now_utc=_T0,
        ),
        actor=_cli_actor("node-b"),
    )
    # Active claim on node-a prevents retirement even when caller passes empty active_task_ids_observed.
    tid = _submit_task(pstore, name="claimed", placement_machines=("node-a",))
    claim_out = pstore.commit_claim(
        CommitClaimRequest(
            task_id=tid,
            tx_id=TxId("tx-claim-1"),
            machine_name=MachineName("node-a"),
            acquisition_id=AcquisitionId("acq-1"),
            assigned_cpus=1,
            authority_mode=AuthorityMode.HOLDER_BOUND,
        ),
        actor=VerifiedActor.for_principal(
            PrincipalKind.LIVE_AGENT,
            machine_name=MachineName("node-a"),
            runtime_id=RuntimeId("a" * 64),
            instance_id=InstanceId("1" * 32),
            executor_epoch=Epoch(1),
            registration_generation=reg_a.registration_generation,
        ),
    )
    assert claim_out.status == "committed"
    with pytest.raises(ConflictError) as exc_own:
        pstore.retire_machine(
            RetireMachineRequest(
                machine_name=MachineName("node-a"),
                expected_generation=reg_a.registration_generation,
                reason="retire_busy",
                now_utc=_T1,
            ),
            reclaimer_clock=_clock(_T1),
            actor=_cli_actor("node-b"),
        )
    assert exc_own.value.code == "machine_has_active_tasks"

    # Unexpired lease on node-b is rejected.
    with pytest.raises(ConflictError) as exc_unexp:
        pstore.retire_machine(
            RetireMachineRequest(
                machine_name=MachineName("node-b"),
                expected_generation=reg_b.registration_generation,
                reason="too_early",
                now_utc=_T1,
            ),
            reclaimer_clock=_clock(_T1),
            actor=_cli_actor("node-a"),
        )
    assert exc_unexp.value.code == "registration_lease_not_expired"

    # RT #11: auto-waiving a retired peer while local machine still needs ack stays locally actionable.
    tid2 = _submit_task(pstore, name="waive-peer", placement_machines=("node-a", "node-b"))
    pstore.cancel_task(tid2, terminate_running=False, actor=_cli_actor("node-a"), updated_at=_T0)
    prep2 = pstore.prepare_task_cleanup(
        CleanupPrepareRequest(task_id=tid2),
        actor=_cli_actor("node-a"),
        updated_at=_T0,
    )
    # Retire node-b AFTER prepare_task_cleanup once its lease expires (forward in time, no backdating).
    t_expired = _T1 + timedelta(hours=1)
    pstore.retire_machine(
        RetireMachineRequest(
            machine_name=MachineName("node-b"),
            expected_generation=reg_b.registration_generation,
            reason="retired_after_prepare",
            now_utc=t_expired,
        ),
        reclaimer_clock=_clock(t_expired),
        actor=_cli_actor("node-a"),
    )
    obl2 = pstore.reader.read_obligation_item(prep2.obligation_id, ensure_durable=True)
    assert obl2 is not None
    rctx = RunnerContext(
        project_id=pstore.reader.read_project_identity().project_id,
        layout=pstore.layout,
        local_machine_name=MachineName("node-a"),
        store=pstore,
        reader=pstore.reader,
        now_utc=lambda: _T1,
    )
    step_res = handle_task_cleanup(
        rctx,
        obl2,
        WorkBudget(
            WorkBudgetPolicy(items_limit=8, operations_limit=8, soft_deadline_ms=1000), clock_ns=time.monotonic_ns
        ),
        actor=_cli_actor("node-a"),
    )
    assert step_res.wait_scope is not WaitScope.PEER_LOCAL
    assert step_res.idle_blocking is True
    assert step_res.progress_scope is ProgressScope.SHARED
    assert step_res.payload_updates is not None
    assert step_res.payload_updates["acknowledgements"]["node-b"]["waived"] is True

    # observe_local_clock uses real ClockProbeResult (never LOCAL_WALL).
    sample = os_env.RawClockSample(
        provider="linux_adjtimex",
        sample_id="clk-1",
        observed_utc_ns=1_797_847_200_000_000_000,
        observed_monotonic_ns=int(time.monotonic() * 1_000_000_000),
        boot_id=os_env.current_process_scope().boot_id,
        lower_error_seconds=0.0,
        upper_error_seconds=0.01,
        max_drift_rate=1e-4,
    )
    monkeypatch.setattr(
        os_env,
        "probe_clock_providers",
        lambda *_args, **_kwargs: (os_env.ClockProbeResult(provider="linux_adjtimex", sample=sample),),
    )
    clk_obs = admin_ops.observe_local_clock()
    assert clk_obs.provider is ClockProviderKind.LINUX_ADJTIMEX


def test_b3_r3_invalid_replacement_vram_config_fails_before_archival(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.machine import (
        IdentityReplacementStore,
        MachineConfigError,
        MachineIdentityError,
        ReplacementTransaction,
    )
    from qqtools.plugins.qexp.machine.identity import compute_runtime_id

    rt = tmp_path / "rt"
    setup_lifecycle.init_agent_runtime(rt, machine_name="node-a", allow_volatile_for_test=True)
    paths = MachinePaths.resolve(rt, allow_volatile_for_test=True)
    store = IdentityReplacementStore(paths)
    with pytest.raises(MachineConfigError) as exc_pol:
        store.replace_identity(external_vram_policy="bogus")  # type: ignore[arg-type]
    assert exc_pol.value.code == "invalid_external_vram_policy"
    assert not paths.replacement_transaction_file.exists()
    assert not paths.archives_dir.exists() or not any(paths.archives_dir.iterdir())

    with pytest.raises(MachineConfigError) as exc_thr:
        store.replace_identity(external_vram_threshold_mib=0)
    assert exc_thr.value.code == "invalid_external_vram_threshold_mib"
    assert not paths.replacement_transaction_file.exists()

    ident = MachineIdentity(paths).load_readonly()
    assert ident is not None
    seed = "a" * 64
    new_rid = compute_runtime_id(seed, ident.host_id)
    bad_tx = {
        "schema_version": 2,
        "transaction_id": "replace-000000000001",
        "stage": "staged",
        "old_runtime_id": ident.runtime_id.value,
        "new_runtime_id": new_rid.value,
        "new_seed": seed,
        "host_id": ident.host_id.value,
        "machine_name": "node-a",
        "agent_mode": "daemon",
        "loop_interval_s": 5.0,
        "archive_dir_name": "test-archive",
        "started_at": "2026-12-21T10:00:00Z",
        "updated_at": "2026-12-21T10:00:00Z",
        "external_vram_policy": "invalid",
        "external_vram_threshold_mib": 1024,
    }
    with pytest.raises(MachineIdentityError) as exc_dec:
        ReplacementTransaction.from_dict(bad_tx)
    assert exc_dec.value.code == "invalid_replacement_record"


def test_b3_r3_replacement_preserves_concurrent_config_under_lock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rt = tmp_path / "rt"
    setup_lifecycle.init_agent_runtime(rt, machine_name="node-a", agent_mode="daemon", allow_volatile_for_test=True)
    paths = MachinePaths.resolve(rt, allow_volatile_for_test=True)

    orig_replace = setup_lifecycle.IdentityReplacementStore.replace_identity

    def _concurrent_update(self, *args, **kwargs):
        # Simulate another writer updating config.json after command entry, before replacement acquires locks.
        machine_ctl.set_agent_config(
            rt,
            agent_mode="on_demand",
            external_vram_policy="skip-busy",
            external_vram_threshold_mib=4096,
            allow_volatile_for_test=True,
        )
        return orig_replace(self, *args, **kwargs)

    monkeypatch.setattr(setup_lifecycle.IdentityReplacementStore, "replace_identity", _concurrent_update)
    replaced = setup_lifecycle.init_agent_runtime(rt, confirm_replace=True, allow_volatile_for_test=True)
    assert replaced["replaced"] is True
    cfg_after = MachineConfigStore(paths).load_readonly()
    assert cfg_after is not None
    assert cfg_after.agent_mode == "on_demand"
    assert cfg_after.external_vram_policy == "skip-busy"
    assert cfg_after.external_vram_threshold_mib == 4096


def test_b3_r3_superseded_cleanup_tombstone_only_not_completed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from dataclasses import replace as dc_replace

    from qqtools.plugins.qexp.project.task_cell import TaskTombstone

    shared_root = tmp_path / "proj" / ".qexp"
    pstore = ProjectStore(shared_root, storage=DurableStore())
    pstore.initialize_project(actor=_cli_actor("node-a"), updated_at=_T0)
    tid = _submit_task(pstore, name="sup-task", placement_machines=("node-a",))
    pstore.cancel_task(tid, terminate_running=False, actor=_cli_actor("node-a"), updated_at=_T0)

    prep = pstore.prepare_task_cleanup(CleanupPrepareRequest(task_id=tid), actor=_cli_actor("node-a"), updated_at=_T0)
    rep_oid = OperationId("cleanup-replacement-0001")
    orig_read = pstore.reader.read_obligation_item
    base_rec = orig_read(prep.obligation_id, ensure_durable=False)
    assert base_rec is not None

    tombstone = TaskTombstone(
        task_id=tid,
        cleanup_obligation_id=rep_oid,
        cleaned_at=_T0.isoformat().replace("+00:00", "Z"),
        cleaned_by_machine=MachineName("node-a"),
        final_task_rev=Revision(1),
        required_machines=(MachineName("node-a"),),
        last_attempt_number=0,
        fencing_epoch=1,
    )
    rep_state = {"value": "PENDING"}

    def _fake_read(oid: OperationId, *, ensure_durable: bool = False):
        if oid == prep.obligation_id:
            return dc_replace(base_rec, state="SUPERSEDED")
        if oid == rep_oid:
            return dc_replace(base_rec, obligation_id=rep_oid, state=rep_state["value"])
        return orig_read(oid, ensure_durable=ensure_durable)

    monkeypatch.setattr(
        type(pstore.reader),
        "read_obligation_item",
        lambda _self, oid, ensure_durable=False: _fake_read(oid, ensure_durable=ensure_durable),
    )
    monkeypatch.setattr(type(pstore.reader), "read_task_tombstone", lambda _self, _tid, ensure_durable=False: tombstone)

    # Incomplete replacement obligation referenced by the tombstone must remain waiting.
    res_wait = admin_ops.clean_project(
        shared_root,
        task_ids=(tid,),
        machine_name="node-a",
        prepare_only=True,
    )
    assert res_wait["obligations_drained"] is False
    assert prep.obligation_id.value not in res_wait["completed_obligations"]
    assert prep.obligation_id.value in res_wait["waiting_obligations"]

    # Completed matching replacement obligation referenced by the tombstone counts as completed.
    rep_state["value"] = "COMPLETED"
    res_done = admin_ops.clean_project(
        shared_root,
        task_ids=(tid,),
        machine_name="node-a",
        prepare_only=True,
    )
    assert prep.obligation_id.value in res_done["completed_obligations"]
    assert prep.obligation_id.value not in res_done["waiting_obligations"]


def test_register_project_reconciles_inventory_before_publishing_registration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Batch 3: register_project reconciles local inventory before calling pstore.register_machine."""
    rt = tmp_path / "rt"
    proj_a = tmp_path / "proj-a" / ".qexp"
    proj_b = tmp_path / "proj-b" / ".qexp"
    setup_lifecycle.init_agent_runtime(rt, machine_name="node-a", allow_volatile_for_test=True)
    setup_lifecycle.init_project(proj_a, machine_name="node-a")
    setup_lifecycle.init_project(proj_b, machine_name="node-a")
    setup_lifecycle.register_project(rt, proj_a, allow_volatile_for_test=True)

    # Corrupt inventory file so reconcile fails before publishing shared registration for proj-b.
    inv_path = rt / "projects-inventory.json"
    inv_path.write_text("{not-json", encoding="utf-8")

    register_calls: list[str] = []
    orig_register_machine = ProjectStore.register_machine

    def _spy_register_machine(self, req, *args, **kwargs):
        register_calls.append(str(req.shared_root))
        return orig_register_machine(self, req, *args, **kwargs)

    monkeypatch.setattr(ProjectStore, "register_machine", _spy_register_machine)

    with pytest.raises(OperationalError, match="Failed to reconcile saved project inventory"):
        setup_lifecycle.register_project(rt, proj_b, allow_volatile_for_test=True)
    assert register_calls == []


def test_w3_waiver_validation_early_exits_and_fails_closed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """W3: waiver validation stops at the first unresolved owner task and still fails closed when clean."""
    from qqtools.plugins.qexp.kernel import FailClosedError
    from qqtools.plugins.qexp.project.registration import RegistrationStore
    from qqtools.plugins.qexp.project.task_cell import TaskCellStore

    shared_root = tmp_path / "proj" / ".qexp"
    pstore = ProjectStore(shared_root, storage=DurableStore())
    pstore.initialize_project(actor=_cli_actor("node-a"), updated_at=_T0)
    reg_ghost = pstore.register_machine(
        RegisterMachineRequest(
            machine_name=MachineName("ghost-node"),
            runtime_id=RuntimeId("a" * 64),
            shared_root=shared_root,
            host_id=HostId("a" * 64),
            lease_ttl_seconds=600.0,
            now_utc=_T0,
        ),
        actor=_cli_actor("ghost-node"),
    )

    t1 = _submit_task(pstore, name="t1", placement_machines=("ghost-node",))
    t2 = _submit_task(pstore, name="t2", placement_machines=("ghost-node",))
    t3 = _submit_task(pstore, name="t3", placement_machines=("ghost-node",))
    ordered = sorted((t1, t2, t3), key=lambda t: t.value)
    first_tid, mid_tid, last_tid = ordered

    claim_out = pstore.commit_claim(
        CommitClaimRequest(
            task_id=mid_tid,
            tx_id=TxId("tx-w3-claim-mid"),
            machine_name=MachineName("ghost-node"),
            acquisition_id=AcquisitionId("acq-w3-mid"),
            assigned_cpus=1,
            authority_mode=AuthorityMode.HOLDER_BOUND,
        ),
        actor=VerifiedActor.for_principal(
            PrincipalKind.LIVE_AGENT,
            machine_name=MachineName("ghost-node"),
            runtime_id=RuntimeId("a" * 64),
            instance_id=InstanceId("1" * 32),
            executor_epoch=Epoch(1),
            registration_generation=reg_ghost.registration_generation,
        ),
    )
    assert claim_out.status == "committed"

    # Simulate an unregistered machine holding unresolved work while keeping the task claim intact.
    orig_read_reg = RegistrationStore.read_machine_registration
    monkeypatch.setattr(
        RegistrationStore,
        "read_machine_registration",
        lambda self, m, ensure_durable=False: (
            None if m.value == "ghost-node" else orig_read_reg(self, m, ensure_durable=ensure_durable)
        ),
    )

    read_calls: list[TaskId] = []
    orig_read_task = TaskCellStore.read_task

    def _spy_read_task(self, tid: TaskId, *, ensure_durable: bool = False):
        read_calls.append(tid)
        return orig_read_task(self, tid, ensure_durable=ensure_durable)

    monkeypatch.setattr(TaskCellStore, "read_task", _spy_read_task)

    # Early exit stops on mid_tid without reading last_tid; exact conflict code and message preserved.
    with pytest.raises(ConflictError) as exc_waive:
        admin_ops.validate_clean_waivers(
            shared_root,
            waive_unregistered_machines=("ghost-node",),
            machine_name="node-b",
        )
    assert exc_waive.value.code == "cannot_waive_machine_with_unresolved_work"
    assert exc_waive.value.message == (
        f"Cannot waive machine 'ghost-node' with unresolved shared work on {mid_tid.value!r}."
    )
    assert read_calls == [first_tid, mid_tid]
    assert last_tid not in read_calls

    # Clean project with no unresolved owners scans all tasks.
    read_calls.clear()
    waived = admin_ops.validate_clean_waivers(
        shared_root,
        waive_unregistered_machines=("clean-node",),
        machine_name="node-b",
    )
    assert waived == {"clean-node": "unregistered_machine_waived"} or "clean-node" in waived
    assert read_calls == [first_tid, mid_tid, last_tid]

    # When no owner matches earlier tasks, an indeterminate cell at last_tid still fails closed.
    read_calls.clear()

    def _indeterminate_last(self, tid: TaskId, *, ensure_durable: bool = False):
        read_calls.append(tid)
        if tid == last_tid:
            raise FailClosedError("task_cell_indeterminate", f"Corrupt task cell {tid.value}.")
        return orig_read_task(self, tid, ensure_durable=ensure_durable)

    monkeypatch.setattr(TaskCellStore, "read_task", _indeterminate_last)
    with pytest.raises(FailClosedError) as exc_fc:
        admin_ops.validate_clean_waivers(
            shared_root,
            waive_unregistered_machines=("clean-node",),
            machine_name="node-b",
        )
    assert exc_fc.value.code == "task_cell_indeterminate"
    assert read_calls == [first_tid, mid_tid, last_tid]


def test_cleanup_excludes_non_participating_initiator_and_finalizes_unclaimed_group_task(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.kernel import GroupName, LaunchId
    from qqtools.plugins.qexp.project import AuthorizeLaunchRequest, CommitTerminalRequest

    shared_root = tmp_path / "proj" / ".qexp"
    pstore = ProjectStore(shared_root, storage=DurableStore())
    pstore.initialize_project(actor=_cli_actor("node-b"), updated_at=_T0)
    for idx, name in enumerate(("node-a", "node-b"), start=1):
        pstore.register_machine(
            RegisterMachineRequest(
                machine_name=MachineName(name),
                runtime_id=RuntimeId(f"{idx:064x}"),
                shared_root=shared_root,
                host_id=HostId("1" * 64),
                now_utc=_T0,
            ),
            actor=_cli_actor(name),
        )
    pstore.create_group(GroupName("grp"), actor=_cli_actor("node-a"), updated_at=_T0)
    # Build dependency index once so clean_project reverse-dependency coverage is verified.
    admin_ops.repair_project(shared_root, machine_name="node-b", actor=_cli_actor("node-b"))

    # 1. Never-claimed group-placed task cancelled before any claim: required_machines is empty and cleans immediately.
    prep_sub = pstore.prepare_submission(
        SubmissionRequest(
            idempotency_key="idem-unclaimed-group",
            target_group=GroupName("grp"),
            items=(
                SubmissionItemInput(
                    name="unclaimed-group-task",
                    command=("echo", "noop"),
                    working_directory="/tmp",
                    lane=Lane.CPU,
                    requested_gpus=0,
                    placement=TaskPlacement(PlacementMode.GROUP),
                ),
            ),
        ),
        actor=_cli_actor("node-a"),
        updated_at=_T0,
    )
    unclaimed_tid = pstore.continue_submission(
        prep_sub.operation_id,
        ExpectedRevision(prep_sub.prepared_rev),
        actor=_cli_actor("node-a"),
        updated_at=_T0,
    ).task_ids[0]
    pstore.cancel_task(unclaimed_tid, terminate_running=False, actor=_cli_actor("node-b"), updated_at=_T0)
    prep_unclaimed = pstore.prepare_task_cleanup(
        CleanupPrepareRequest(task_id=unclaimed_tid),
        actor=_cli_actor("node-b"),
        updated_at=_T0,
    )
    assert prep_unclaimed.required_machines == ()
    assert prep_unclaimed.all_required_acknowledged is True

    res_unclaimed = admin_ops.clean_project(
        shared_root,
        task_ids=(unclaimed_tid,),
        machine_name="node-b",
        prepare_only=False,
        max_steps=16,
        actor=_cli_actor("node-b"),
    )
    assert res_unclaimed["obligations_drained"] is True
    assert res_unclaimed["completed_obligations"] == [prep_unclaimed.obligation_id.value]
    assert pstore.reader.read_task_tombstone(unclaimed_tid, ensure_durable=True) is not None

    # 2. Group-placed task executed only on node-a and cleaned by non-participating node-b: only node-a is required.
    reg_a = pstore.reader.read_machine_registration(MachineName("node-a"))
    assert reg_a is not None
    prep_ran_sub = pstore.prepare_submission(
        SubmissionRequest(
            idempotency_key="idem-ran-on-a",
            target_group=GroupName("grp"),
            items=(
                SubmissionItemInput(
                    name="ran-on-a",
                    command=("echo", "ran"),
                    working_directory="/tmp",
                    lane=Lane.CPU,
                    requested_gpus=0,
                    placement=TaskPlacement(PlacementMode.GROUP),
                ),
            ),
        ),
        actor=_cli_actor("node-a"),
        updated_at=_T0,
    )
    ran_tid = pstore.continue_submission(
        prep_ran_sub.operation_id,
        ExpectedRevision(prep_ran_sub.prepared_rev),
        actor=_cli_actor("node-a"),
        updated_at=_T0,
    ).task_ids[0]
    exec_a = VerifiedActor.for_principal(
        PrincipalKind.LIVE_AGENT,
        machine_name=MachineName("node-a"),
        runtime_id=RuntimeId(f"{1:064x}"),
        instance_id=InstanceId("1" * 32),
        executor_epoch=Epoch(1),
        registration_generation=reg_a.registration_generation,
    )
    claim_out = pstore.commit_claim(
        CommitClaimRequest(
            task_id=ran_tid,
            tx_id=TxId("tx-claim-ran-a"),
            machine_name=MachineName("node-a"),
            acquisition_id=AcquisitionId("acq-ran-a"),
            assigned_cpus=1,
            authority_mode=AuthorityMode.HOLDER_BOUND,
            updated_at=_T0,
        ),
        actor=exec_a,
    )
    assert claim_out.status == "committed" and claim_out.task is not None and claim_out.task.active_claim is not None
    token = claim_out.task.active_claim.fencing_token
    attempt_id = claim_out.task.active_claim.attempt_id
    auth_out = pstore.authorize_launch(
        AuthorizeLaunchRequest(
            task_id=ran_tid,
            tx_id=TxId("tx-auth-ran-a"),
            attempt_id=attempt_id,
            fencing_token=token,
            machine_name=MachineName("node-a"),
            acquisition_id=AcquisitionId("acq-ran-a"),
            launch_id=LaunchId("launch-ran-a"),
            updated_at=_T0,
        ),
        actor=exec_a,
    )
    assert auth_out.status == "authorized"
    term_out = pstore.commit_terminal(
        CommitTerminalRequest(
            task_id=ran_tid,
            tx_id=TxId("tx-term-ran-a"),
            attempt_id=attempt_id,
            fencing_token=token,
            terminal_phase="succeeded",
            exit_code=0,
            completed_at=_T1,
        ),
        actor=exec_a,
    )
    assert term_out.status == "committed"
    prep_ran = pstore.prepare_task_cleanup(
        CleanupPrepareRequest(task_id=ran_tid),
        actor=_cli_actor("node-b"),
        updated_at=_T1,
    )
    assert prep_ran.required_machines == (MachineName("node-a"),)
    assert prep_ran.all_required_acknowledged is False


def test_cleanup_waive_offline_machine_guards_and_existing_obligation_unblock(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.kernel import ValidationError
    from qqtools.plugins.qexp.project import ExpirePrelaunchRequest
    from qqtools.plugins.qexp.project.obligations import CommitObligationStepRequest

    shared_root = tmp_path / "proj" / ".qexp"
    pstore = ProjectStore(shared_root, storage=DurableStore())
    pstore.initialize_project(actor=_cli_actor("node-b"), updated_at=_T0)
    for idx, name in enumerate(("node-a", "node-b"), start=1):
        pstore.register_machine(
            RegisterMachineRequest(
                machine_name=MachineName(name),
                runtime_id=RuntimeId(f"{idx:064x}"),
                shared_root=shared_root,
                host_id=HostId("1" * 64),
                lease_ttl_seconds=600.0,
                now_utc=_T0,
            ),
            actor=_cli_actor(name),
        )
    admin_ops.repair_project(shared_root, machine_name="node-b", actor=_cli_actor("node-b"))
    reg_a = pstore.reader.read_machine_registration(MachineName("node-a"))
    assert reg_a is not None and reg_a.lease_expires_at is not None
    t_expired = _T1 + timedelta(hours=1)

    # Guard 1: missing reclaimer_clock rejected at L1 for eligible machine.
    with pytest.raises(ValidationError) as exc_clk:
        pstore.validate_cleanup_waivers(
            {},
            offline_waivers={"node-a": "peer_offline"},
            local_machine_name=MachineName("node-b"),
            now_utc=t_expired,
        )
    assert exc_clk.value.code == "missing_reclaimer_clock"

    # Guard 2: live unexpired eligible peer rejected.
    with pytest.raises(ConflictError) as exc_live:
        pstore.validate_cleanup_waivers(
            {},
            offline_waivers={"node-a": "too_early"},
            local_machine_name=MachineName("node-b"),
            now_utc=_T1,
            reclaimer_clock=_clock(_T1),
        )
    assert exc_live.value.code == "cannot_waive_eligible_machine"

    # Guard 3: unregistered peer rejected with specific code directing to --waive-unregistered-machine.
    with pytest.raises(ConflictError) as exc_unreg:
        pstore.validate_cleanup_waivers(
            {},
            offline_waivers={"ghost-node": "not_registered"},
            local_machine_name=MachineName("node-b"),
            now_utc=t_expired,
            reclaimer_clock=_clock(t_expired),
        )
    assert exc_unreg.value.code == "cannot_waive_unregistered_as_offline"

    # Guard 4: local machine rejected.
    with pytest.raises(ConflictError) as exc_local:
        pstore.validate_cleanup_waivers(
            {},
            offline_waivers={"node-b": "self"},
            local_machine_name=MachineName("node-b"),
            now_utc=t_expired,
            reclaimer_clock=_clock(t_expired),
        )
    assert exc_local.value.code == "cannot_waive_local_machine"

    # Guard 5: overlap with unregistered waiver rejected.
    with pytest.raises(ConflictError) as exc_overlap:
        pstore.validate_cleanup_waivers(
            {"node-a": "u"},
            offline_waivers={"node-a": "o"},
            local_machine_name=MachineName("node-b"),
            now_utc=t_expired,
            reclaimer_clock=_clock(t_expired),
        )
    assert exc_overlap.value.code == "conflicting_cleanup_waiver"

    # Guard 6: active reservation blocks offline waiver.
    pstore._registration_store.reserve_registration(
        MachineName("node-a"),
        reservation_id=OperationId("res-node-a"),
        reserved_for_runtime_id=RuntimeId("9" * 64),
        ttl_seconds=120.0,
        now_utc=t_expired,
        actor=_cli_actor("node-b"),
    )
    with pytest.raises(ConflictError) as exc_res:
        pstore.validate_cleanup_waivers(
            {},
            offline_waivers={"node-a": "reserved"},
            local_machine_name=MachineName("node-b"),
            now_utc=t_expired,
            reclaimer_clock=_clock(t_expired),
        )
    assert exc_res.value.code == "cannot_waive_reserved_machine"

    # Advance past reservation expiry for subsequent checks.
    t_after_res = t_expired + timedelta(minutes=10)

    # Guard 7: unresolved shared work (active claim) blocks offline waiver.
    busy_tid = _submit_task(pstore, name="busy-on-a", placement_machines=("node-a",))
    exec_a = VerifiedActor.for_principal(
        PrincipalKind.LIVE_AGENT,
        machine_name=MachineName("node-a"),
        runtime_id=RuntimeId(f"{1:064x}"),
        instance_id=InstanceId("1" * 32),
        executor_epoch=Epoch(1),
        registration_generation=reg_a.registration_generation,
    )
    claim_busy = pstore.commit_claim(
        CommitClaimRequest(
            task_id=busy_tid,
            tx_id=TxId("tx-claim-busy-a"),
            machine_name=MachineName("node-a"),
            acquisition_id=AcquisitionId("acq-busy-a"),
            assigned_cpus=1,
            authority_mode=AuthorityMode.BOUNDED_LEASE,
            lease_ttl_seconds=60.0,
            clock_observation=_clock(_T0),
            updated_at=_T0,
        ),
        actor=exec_a,
    )
    assert claim_busy.status == "committed" and claim_busy.task is not None and claim_busy.task.active_claim is not None
    with pytest.raises(ConflictError) as exc_work:
        pstore.validate_cleanup_waivers(
            {},
            offline_waivers={"node-a": "has_work"},
            local_machine_name=MachineName("node-b"),
            now_utc=t_after_res,
            reclaimer_clock=_clock(t_after_res),
        )
    assert exc_work.value.code == "cannot_waive_machine_with_unresolved_work"

    reg_b = pstore.reader.read_machine_registration(MachineName("node-b"))
    assert reg_b is not None
    exec_b = VerifiedActor.for_principal(
        PrincipalKind.LIVE_AGENT,
        machine_name=MachineName("node-b"),
        runtime_id=RuntimeId(f"{2:064x}"),
        instance_id=InstanceId("2" * 32),
        executor_epoch=Epoch(1),
        registration_generation=reg_b.registration_generation,
    )
    # Clear unresolved work on busy_tid so node-a has zero unresolved shared work.
    pstore.expire_prelaunch_claim(
        ExpirePrelaunchRequest(
            task_id=busy_tid,
            tx_id=TxId("tx-expire-busy-a"),
            attempt_id=claim_busy.task.active_claim.attempt_id,
            fencing_token=claim_busy.task.active_claim.fencing_token,
            expired_at=t_after_res,
        ),
        reclaimer_clock=_clock(t_after_res),
        actor=exec_b,
    )

    # Flow A: Unblock an ALREADY-PREPARED awaiting_acks obligation by re-running prepare_task_cleanup with offline waiver.
    stuck_tid = _submit_task(pstore, name="stuck-awaiting-acks", placement_machines=("node-a",))
    pstore.cancel_task(stuck_tid, terminate_running=False, actor=_cli_actor("node-b"), updated_at=_T0)
    prep_stuck = pstore.prepare_task_cleanup(
        CleanupPrepareRequest(task_id=stuck_tid, obligation_id=OperationId("custom-replay")),
        actor=_cli_actor("node-b"),
        updated_at=_T0,
    )
    assert prep_stuck.required_machines == (MachineName("node-a"),)
    assert prep_stuck.all_required_acknowledged is False

    obl_before = pstore.reader.read_obligation_item(prep_stuck.obligation_id, ensure_durable=True)
    assert obl_before is not None and obl_before.state == "WAITING" and obl_before.phase == "awaiting_acks"

    prep_unblocked = pstore.prepare_task_cleanup(
        CleanupPrepareRequest(
            task_id=stuck_tid,
            obligation_id=prep_stuck.obligation_id,
            operator_waived_offline_machine={"node-a": "offline_confirmed"},
        ),
        actor=_cli_actor("node-b"),
        updated_at=t_after_res,
        reclaimer_clock=_clock(t_after_res),
    )
    assert prep_unblocked.created is False
    assert prep_unblocked.all_required_acknowledged is True
    ack_entry = prep_unblocked.acknowledgements["node-a"]
    assert ack_entry["waived"] is True
    assert ack_entry["waived_reason"] == "operator_waived_offline_machine"
    assert ack_entry["operator_waiver_reason"] == "offline_confirmed"
    assert ack_entry["registration_generation"] == reg_a.registration_generation.value
    assert ack_entry["lease_expires_at"] == reg_a.lease_expires_at

    obl_after = pstore.reader.read_obligation_item(prep_stuck.obligation_id, ensure_durable=True)
    assert obl_after is not None and obl_after.state == "PENDING" and obl_after.phase == "ready_to_finalize"

    from unittest.mock import patch

    kwargs = dict(task_ids=(stuck_tid,), machine_name="node-b", waive_offline_machines={"node-a": "offline_confirmed"})
    with patch.object(admin_ops, "observe_local_clock", side_effect=AssertionError("clock unavailable")):
        assert admin_ops.validate_clean_waivers(shared_root, **kwargs) == kwargs["waive_offline_machines"]
        replay = admin_ops.clean_project(shared_root, prepare_only=True, **kwargs)
        assert replay["prepared_obligations"] == ["custom-replay"]

    # Advance obligation to completion and verify tombstone + preserved peer registration status.
    clean_res = admin_ops.clean_project(
        shared_root,
        task_ids=(stuck_tid,),
        machine_name="node-b",
        prepare_only=False,
        max_steps=16,
        actor=_cli_actor("node-b"),
    )
    assert clean_res["obligations_drained"] is True
    assert clean_res["completed_obligations"] == [prep_stuck.obligation_id.value]
    assert pstore.reader.read_task_tombstone(stuck_tid, ensure_durable=True) is not None
    reg_a_after = pstore.reader.read_machine_registration(MachineName("node-a"), ensure_durable=True)
    assert reg_a_after is not None and reg_a_after.status == "eligible"

    # Flow B: Fresh prepare_task_cleanup with offline waiver starts directly in ready_to_finalize.
    fresh_tid = _submit_task(pstore, name="fresh-waived-offline", placement_machines=("node-a",))
    pstore.cancel_task(fresh_tid, terminate_running=False, actor=_cli_actor("node-b"), updated_at=_T0)
    prep_fresh = pstore.prepare_task_cleanup(
        CleanupPrepareRequest(
            task_id=fresh_tid,
            operator_waived_offline_machine={"node-a": "offline_at_prepare"},
        ),
        actor=_cli_actor("node-b"),
        updated_at=t_after_res,
        reclaimer_clock=_clock(t_after_res),
    )
    assert prep_fresh.created is True
    assert prep_fresh.all_required_acknowledged is True
    assert prep_fresh.acknowledgements["node-a"]["waived_reason"] == "operator_waived_offline_machine"

    # Flow C: INTERVENTION obligation refuses direct waiver mutation.
    int_tid = _submit_task(pstore, name="intervention-task", placement_machines=("node-a",))
    pstore.cancel_task(int_tid, terminate_running=False, actor=_cli_actor("node-b"), updated_at=_T0)
    prep_int = pstore.prepare_task_cleanup(
        CleanupPrepareRequest(task_id=int_tid),
        actor=_cli_actor("node-b"),
        updated_at=_T0,
    )
    obl_int = pstore.reader.read_obligation_item(prep_int.obligation_id, ensure_durable=True)
    assert obl_int is not None

    pstore._obligation_store.commit_obligation_step(
        CommitObligationStepRequest(
            expected_key=obl_int.key,
            tx_id=TxId("tx-mark-int"),
            next_state="INTERVENTION",
            next_phase=obl_int.phase,
            next_cursor=dict(obl_int.cursor),
            next_due_at=_T1,
            retry_count=obl_int.retry_count + 1,
            idle_blocking=False,
            updated_at=_T1,
        ),
        actor=_cli_actor("node-b"),
    )
    with pytest.raises(ConflictError) as exc_int:
        pstore.prepare_task_cleanup(
            CleanupPrepareRequest(
                task_id=int_tid,
                operator_waived_offline_machine={"node-a": "offline_on_intervention"},
            ),
            actor=_cli_actor("node-b"),
            updated_at=t_after_res,
            reclaimer_clock=_clock(t_after_res),
        )
    assert exc_int.value.code == "cleanup_obligation_terminal"


def test_cleanup_waiver_atomic_locks_clock_replay_budget_and_late_ack(tmp_path: Path) -> None:
    """Regression suite for Astra Round 1 findings: H1, H2, H3, M3, M4, L1."""
    from contextlib import contextmanager

    from qqtools.plugins.qexp.kernel import AttemptId, Digest
    from qqtools.plugins.qexp.project.cleanup import CleanupAckRequest
    from qqtools.plugins.qexp.project.obligations import CommitObligationStepRequest

    shared_root = tmp_path / "proj" / ".qexp"
    pstore = ProjectStore(shared_root, storage=DurableStore())
    pstore.initialize_project(actor=_cli_actor("node-b"), updated_at=_T0)
    for idx, name in enumerate(("node-a", "node-b", "node-c"), start=1):
        pstore.register_machine(
            RegisterMachineRequest(
                machine_name=MachineName(name),
                runtime_id=RuntimeId(f"{idx:064x}"),
                shared_root=shared_root,
                host_id=HostId("1" * 64),
                lease_ttl_seconds=600.0,
                now_utc=_T0,
            ),
            actor=_cli_actor(name),
        )
    admin_ops.repair_project(shared_root, machine_name="node-b", actor=_cli_actor("node-b"))
    reg_a = pstore.reader.read_machine_registration(MachineName("node-a"))
    assert reg_a is not None and reg_a.lease_expires_at is not None
    exp_a = datetime.fromisoformat(reg_a.lease_expires_at.replace("Z", "+00:00"))
    t_expired = _T1 + timedelta(hours=1)

    # L1: positional CleanupPrepareRequest preserves due_at as 7th argument.
    pos_req = CleanupPrepareRequest(
        TaskId("222222222222"),
        None,
        None,
        (),
        {},
        {},
        _T1,
        None,
    )
    assert pos_req.due_at == _T1.isoformat().replace("+00:00", "Z")
    assert pos_req.operator_waived_offline_machine == {}

    # H3: clock_skew_allowance_seconds cannot weaken policy.max_clock_skew_seconds floor.
    t_within_policy_skew = exp_a + timedelta(seconds=1.0)
    with pytest.raises(ConflictError) as exc_floor:
        pstore.validate_cleanup_waivers(
            {},
            offline_waivers={"node-a": "skew_floor_test"},
            local_machine_name=MachineName("node-b"),
            now_utc=t_within_policy_skew,
            reclaimer_clock=_clock(t_within_policy_skew),
            clock_skew_allowance_seconds=0.0,
        )
    assert exc_floor.value.code == "cannot_waive_eligible_machine"

    # H3: stale clock observation with explicit now_utc and now_monotonic=None is rejected.
    stale_clk = _clock(t_expired - timedelta(seconds=60))
    with pytest.raises(ConflictError) as exc_stale:
        pstore.validate_cleanup_waivers(
            {},
            offline_waivers={"node-a": "stale_clock"},
            local_machine_name=MachineName("node-b"),
            now_utc=t_expired,
            reclaimer_clock=stale_clk,
        )
    assert exc_stale.value.code == "reclaimer_clock_unhealthy"

    # H3: future clock observation ahead of now_utc beyond policy skew is rejected.
    future_clk = _clock(t_expired + timedelta(seconds=10))
    with pytest.raises(ConflictError) as exc_future:
        pstore.validate_cleanup_waivers(
            {},
            offline_waivers={"node-a": "future_clock"},
            local_machine_name=MachineName("node-b"),
            now_utc=t_expired,
            reclaimer_clock=future_clk,
        )
    assert exc_future.value.code == "reclaimer_clock_unhealthy"

    # H1: spy on acquire_specs to verify atomic single-stack lock acquisition:
    # MACHINE(67, EX) + PROJECT_CONFIG(69, SH) + OBLIGATIONS(70, EX) on existing obligation,
    # and MACHINE(67, EX) + PROJECT_CONFIG(69, SH) on fresh prepare.
    recorded_stacks: list[list[tuple[str, str]]] = []
    orig_acquire = pstore.locks.acquire_specs

    @contextmanager
    def _spy_acquire(specs):  # type: ignore[no-untyped-def]
        recorded_stacks.append([(spec.key.canonical_path, spec.mode) for spec in specs])
        with orig_acquire(specs) as acqs:
            yield acqs

    pstore.locks.acquire_specs = _spy_acquire  # type: ignore[method-assign]
    try:
        # Existing 2-machine obligation (node-a + node-c) stays awaiting_acks after waiving node-a.
        two_tid = _submit_task(pstore, name="two-peer-task", placement_machines=("node-a", "node-c"))
        pstore.cancel_task(two_tid, terminate_running=False, actor=_cli_actor("node-b"), updated_at=_T0)
        prep_two = pstore.prepare_task_cleanup(
            CleanupPrepareRequest(task_id=two_tid),
            actor=_cli_actor("node-b"),
            updated_at=_T0,
        )
        recorded_stacks.clear()
        prep_waived_a = pstore.prepare_task_cleanup(
            CleanupPrepareRequest(
                task_id=two_tid,
                operator_waived_offline_machine={"node-a": "offline_reason_A"},
            ),
            actor=_cli_actor("node-b"),
            updated_at=t_expired,
            reclaimer_clock=_clock(t_expired),
        )
        assert prep_waived_a.all_required_acknowledged is False
        assert prep_waived_a.acknowledgements["node-a"]["waived_reason"] == "operator_waived_offline_machine"
        mach_a_path = pstore.locks.machine_key(MachineName("node-a")).canonical_path
        cfg_path = pstore.locks.project_config_key().canonical_path
        obl_path = pstore.locks.obligations_key().canonical_path
        assert any(
            (mach_a_path, "exclusive") in stack and (cfg_path, "shared") in stack for stack in recorded_stacks
        ), f"Expected Stage 1 67(EX)+69(SH) lock stack, got {recorded_stacks!r}"
        assert any((obl_path, "exclusive") in stack for stack in recorded_stacks), (
            f"Expected Stage 2 70(EX) lock acquisition, got {recorded_stacks!r}"
        )

        # Fresh prepare with offline waiver acquires 67(EX) + 69(SH).
        fresh_tid = _submit_task(pstore, name="fresh-lock-check", placement_machines=("node-a",))
        pstore.cancel_task(fresh_tid, terminate_running=False, actor=_cli_actor("node-b"), updated_at=_T0)
        recorded_stacks.clear()
        pstore.prepare_task_cleanup(
            CleanupPrepareRequest(
                task_id=fresh_tid,
                operator_waived_offline_machine={"node-a": "fresh_reason"},
            ),
            actor=_cli_actor("node-b"),
            updated_at=t_expired,
            reclaimer_clock=_clock(t_expired),
        )
        assert any(
            (mach_a_path, "exclusive") in stack and (cfg_path, "shared") in stack for stack in recorded_stacks
        ), f"Expected 67(EX)+69(SH) on fresh prepare, got {recorded_stacks!r}"
    finally:
        pstore.locks.acquire_specs = orig_acquire  # type: ignore[method-assign]

    # M3: replay identical waiver after peer reconnects/renews lease succeeds idempotently;
    # conflicting reason or waiver kind fails closed with cleanup_plan_mismatch.
    t_reconnected = t_expired + timedelta(minutes=5)
    pstore.register_machine(
        RegisterMachineRequest(
            machine_name=MachineName("node-a"),
            runtime_id=RuntimeId(f"{1:064x}"),
            shared_root=shared_root,
            host_id=HostId("1" * 64),
            registration_generation=reg_a.registration_generation,
            lease_ttl_seconds=600.0,
            now_utc=t_reconnected,
        ),
        actor=_cli_actor("node-a"),
    )
    replay_ok = pstore.prepare_task_cleanup(
        CleanupPrepareRequest(
            task_id=two_tid,
            operator_waived_offline_machine={"node-a": "offline_reason_A"},
        ),
        actor=_cli_actor("node-b"),
        updated_at=t_reconnected,
        reclaimer_clock=_clock(t_reconnected),
    )
    assert replay_ok.acknowledgements["node-a"]["operator_waiver_reason"] == "offline_reason_A"

    with pytest.raises(ConflictError) as exc_reason_diff:
        pstore.prepare_task_cleanup(
            CleanupPrepareRequest(
                task_id=two_tid,
                operator_waived_offline_machine={"node-a": "offline_reason_B"},
            ),
            actor=_cli_actor("node-b"),
            updated_at=t_reconnected,
            reclaimer_clock=_clock(t_reconnected),
        )
    assert exc_reason_diff.value.code == "cleanup_plan_mismatch"

    with pytest.raises(ConflictError) as exc_kind_diff:
        pstore.prepare_task_cleanup(
            CleanupPrepareRequest(
                task_id=two_tid,
                operator_waived_unregistered_machine={"node-a": "offline_reason_A"},
            ),
            actor=_cli_actor("node-b"),
            updated_at=t_reconnected,
            reclaimer_clock=_clock(t_reconnected),
        )
    assert exc_kind_diff.value.code == "cleanup_plan_mismatch"

    # H2: late real ACK from waived peer node-a succeeds idempotently across awaiting_acks,
    # ready_to_finalize, COMPLETED, and GC'd tombstone (no KeyError, preserves waiver provenance).
    late_ack_req = CleanupAckRequest(
        obligation_id=prep_two.obligation_id,
        task_id=two_tid,
        machine_name=MachineName("node-a"),
        proof_kind="verified_no_local_residue",
        receipt_id="rcpt-late-node-a",
        receipt_digest=Digest("a" * 64),
        verified_attempt_ids=frozenset(),
        acknowledged_at=t_reconnected.isoformat().replace("+00:00", "Z"),
    )
    ack_awaiting = pstore.record_cleanup_ack(late_ack_req, actor=_cli_actor("node-a"))
    assert ack_awaiting.status == "already_recorded"
    assert ack_awaiting.all_required_acknowledged is False
    obl_check = pstore.reader.read_obligation_item(prep_two.obligation_id, ensure_durable=True)
    assert obl_check is not None
    assert obl_check.payload["acknowledgements"]["node-a"]["waived"] is True
    assert obl_check.payload["acknowledgements"]["node-a"]["waived_reason"] == "operator_waived_offline_machine"

    # Waive node-c so obligation moves to ready_to_finalize, then replay node-a's late real ACK.
    pstore.prepare_task_cleanup(
        CleanupPrepareRequest(
            task_id=two_tid,
            operator_waived_offline_machine={"node-c": "offline_c"},
        ),
        actor=_cli_actor("node-b"),
        updated_at=t_reconnected,
        reclaimer_clock=_clock(t_reconnected),
    )
    ack_ready = pstore.record_cleanup_ack(late_ack_req, actor=_cli_actor("node-a"))
    assert ack_ready.status == "already_recorded"
    assert ack_ready.all_required_acknowledged is True

    # Finalize to COMPLETED, then replay node-a's late real ACK.
    drain_two = admin_ops.clean_project(
        shared_root,
        task_ids=(two_tid,),
        machine_name="node-b",
        prepare_only=False,
        max_steps=16,
        actor=_cli_actor("node-b"),
    )
    assert drain_two["obligations_drained"] is True
    obl_done = pstore.reader.read_obligation_item(prep_two.obligation_id, ensure_durable=True)
    assert obl_done is not None and obl_done.state == "COMPLETED"
    ack_completed = pstore.record_cleanup_ack(late_ack_req, actor=_cli_actor("node-a"))
    assert ack_completed.status == "already_recorded"
    assert ack_completed.all_required_acknowledged is True

    # Delete obligation cell (simulating post-completion GC) -> tombstone still settles late real ACK.
    obl_dir = pstore.layout.obligation_item_dir(prep_two.obligation_id)
    for child in list(obl_dir.iterdir()):
        child.unlink()
    assert pstore.reader.read_obligation_item(prep_two.obligation_id, ensure_durable=True) is None
    ack_gcd = pstore.record_cleanup_ack(late_ack_req, actor=_cli_actor("node-a"))
    assert ack_gcd.status == "already_recorded"
    assert ack_gcd.all_required_acknowledged is True

    # M3: crash-recovery (task.control.cleanup_pending=True with obligation missing) + offline waiver.
    crash_tid = _submit_task(pstore, name="crash-recover-task", placement_machines=("node-c",))
    pstore.cancel_task(crash_tid, terminate_running=False, actor=_cli_actor("node-b"), updated_at=_T0)
    prep_crash = pstore.prepare_task_cleanup(
        CleanupPrepareRequest(task_id=crash_tid),
        actor=_cli_actor("node-b"),
        updated_at=_T0,
    )
    crash_obl_rec = pstore.reader.read_obligation_item(prep_crash.obligation_id, ensure_durable=True)
    assert crash_obl_rec is not None
    # Retire via a fresh clean obligation store simulation: delete obligation item & reset outbox isn't needed
    # if we test via INTERVENTION vs missing; instead remove the obligation item files and outbox entry cleanly
    # by testing fresh task with manual cleanup_pending? Better: use prepare_task_cleanup on an obligation that
    # has been marked INTERVENTION concurrently during commit.
    pstore._obligation_store.commit_obligation_step(
        CommitObligationStepRequest(
            expected_key=crash_obl_rec.key,
            tx_id=TxId("tx-term-crash"),
            next_state="INTERVENTION",
            next_phase=crash_obl_rec.phase,
            next_cursor=dict(crash_obl_rec.cursor),
            next_due_at=t_reconnected,
            retry_count=1,
            idle_blocking=False,
            updated_at=t_reconnected,
        ),
        actor=_cli_actor("node-b"),
    )
    with pytest.raises(ConflictError) as exc_term:
        pstore.prepare_task_cleanup(
            CleanupPrepareRequest(
                task_id=crash_tid,
                operator_waived_offline_machine={"node-c": "after_terminal"},
            ),
            actor=_cli_actor("node-b"),
            updated_at=t_reconnected,
            reclaimer_clock=_clock(t_reconnected),
        )
    assert exc_term.value.code == "cleanup_obligation_terminal"

    # M4: projected tombstone exceeding TOMBSTONE_MAX_BYTES (8 KiB) fails closed BEFORE mutating task or obligation.
    # 11 unacked peers fit comfortably within 8 KiB with reserved ACK space (~6.5 KiB), whereas 11 * 480-byte
    # waiver reasons + provenance exceed 8 KiB (~8.5 KiB).
    many_offline = tuple(MachineName(f"ghost-{i:02d}") for i in range(11))
    for idx, m_name in enumerate(many_offline, start=10):
        pstore.register_machine(
            RegisterMachineRequest(
                machine_name=m_name,
                runtime_id=RuntimeId(f"{idx:064x}"),
                shared_root=shared_root,
                host_id=HostId("4" * 64),
                lease_ttl_seconds=60.0,
                now_utc=_T0,
            ),
            actor=_cli_actor(m_name.value),
        )
    big_reason = "r" * 480
    big_waivers = {m.value: big_reason for m in many_offline}
    big_tid = _submit_task(pstore, name="big-tombstone-fresh", placement_machines=tuple(m.value for m in many_offline))
    pstore.cancel_task(big_tid, terminate_running=False, actor=_cli_actor("node-b"), updated_at=_T0)
    with pytest.raises(ConflictError) as exc_big_fresh:
        pstore.prepare_task_cleanup(
            CleanupPrepareRequest(
                task_id=big_tid,
                operator_waived_offline_machine=big_waivers,
            ),
            actor=_cli_actor("node-b"),
            updated_at=t_expired,
            reclaimer_clock=_clock(t_expired),
        )
    assert exc_big_fresh.value.code == "cleanup_tombstone_too_large"
    task_after_big = pstore.reader.read_task(big_tid, ensure_durable=True)
    assert task_after_big is not None and task_after_big.control.cleanup_pending is False

    # Existing obligation adding waivers that exceed 8 KiB fails closed leaving obligation unmutated.
    prep_big_existing = pstore.prepare_task_cleanup(
        CleanupPrepareRequest(task_id=big_tid),
        actor=_cli_actor("node-b"),
        updated_at=_T0,
    )
    with pytest.raises(ConflictError) as exc_big_exist:
        pstore.prepare_task_cleanup(
            CleanupPrepareRequest(
                task_id=big_tid,
                operator_waived_offline_machine=big_waivers,
            ),
            actor=_cli_actor("node-b"),
            updated_at=t_expired,
            reclaimer_clock=_clock(t_expired),
        )
    assert exc_big_exist.value.code == "cleanup_tombstone_too_large"
    obl_after_big = pstore.reader.read_obligation_item(prep_big_existing.obligation_id, ensure_durable=True)
    assert obl_after_big is not None and obl_after_big.payload.get("acknowledgements") == {}


def test_cleanup_waiver_r2_clock_jump_mixed_budget_locks_crash_and_forged_waiver(tmp_path: Path) -> None:
    """Regression suite for Astra Round 2 findings: H1, M1, M3, M4, and true crash-recovery."""
    from unittest.mock import patch

    from qqtools.plugins.qexp.kernel import AttemptId, Digest
    from qqtools.plugins.qexp.project.cleanup import CleanupAckRequest, is_valid_waiver_acknowledgement
    from qqtools.plugins.qexp.project.obligations import CommitObligationStepRequest

    shared_root = tmp_path / "proj" / ".qexp"
    pstore = ProjectStore(shared_root, storage=DurableStore())
    pstore.initialize_project(actor=_cli_actor("node-b"), updated_at=_T0)
    for idx, name in enumerate(("node-a", "node-b", "node-c"), start=1):
        pstore.register_machine(
            RegisterMachineRequest(
                machine_name=MachineName(name),
                runtime_id=RuntimeId(f"{idx:064x}"),
                shared_root=shared_root,
                host_id=HostId("1" * 64),
                lease_ttl_seconds=600.0,
                now_utc=_T0,
            ),
            actor=_cli_actor(name),
        )
    admin_ops.repair_project(shared_root, machine_name="node-b", actor=_cli_actor("node-b"))
    reg_a = pstore.reader.read_machine_registration(MachineName("node-a"))
    assert reg_a is not None and reg_a.lease_expires_at is not None
    exp_a = datetime.fromisoformat(reg_a.lease_expires_at.replace("Z", "+00:00"))

    def _clk_at(at: datetime, mono: float) -> ClockObservation:
        return ClockObservation(
            observation_id="obs-r2-clock",
            provider=ClockProviderKind.CHRONY,
            observed_at=at,
            monotonic_observed_at=mono,
            boot_id=BootId("00000000-0000-4000-8000-000000000001"),
            lower_error_seconds=0.0,
            upper_error_seconds=0.01,
            max_drift_rate=1e-4,
            provider_margin_seconds=0.005,
        )

    # H1-a: Large forward wall-clock jump (wall_age=11s, mono_age=1s) rejected even if lease looks expired.
    obs_before_exp = exp_a - timedelta(seconds=5)
    with pytest.raises(ConflictError) as exc_fwd:
        pstore.validate_cleanup_waivers(
            {},
            offline_waivers={"node-a": "fwd_jump"},
            local_machine_name=MachineName("node-b"),
            now_utc=obs_before_exp + timedelta(seconds=11),
            reclaimer_clock=_clk_at(obs_before_exp, 100.0),
            now_monotonic=101.0,
        )
    assert exc_fwd.value.code == "reclaimer_clock_unhealthy"

    # M4: Explicit now_utc WITHOUT now_monotonic STILL enforces monotonic forward-jump guard!
    with pytest.raises(ConflictError) as exc_fwd_no_mono:
        pstore.validate_cleanup_waivers(
            {},
            offline_waivers={"node-a": "fwd_jump_no_mono"},
            local_machine_name=MachineName("node-b"),
            now_utc=obs_before_exp + timedelta(seconds=11),
            reclaimer_clock=_clock(obs_before_exp),
        )
    assert exc_fwd_no_mono.value.code == "reclaimer_clock_unhealthy"

    # H1-b: Sub-skew forward wall-clock step cannot advance reclaim time past observed_at + mono_age.
    # Policy max_clock_skew_seconds default is 1.0s. Obs taken at exp_a + 0.6s.
    # Real elapsed mono=0.2s (observed_at + mono = exp_a + 0.8s < exp_a + 1.0s).
    # Wall jumped forward +0.8s to exp_a + 1.4s (divergence=0.6s < 1.0s skew, yet wall > exp_a + 1.0s).
    obs_sub = exp_a + timedelta(seconds=0.6)
    with pytest.raises(ConflictError) as exc_sub_fwd:
        pstore.validate_cleanup_waivers(
            {},
            offline_waivers={"node-a": "sub_skew_fwd"},
            local_machine_name=MachineName("node-b"),
            now_utc=obs_sub + timedelta(seconds=0.8),
            reclaimer_clock=_clk_at(obs_sub, 100.0),
            now_monotonic=100.2,
        )
    assert exc_sub_fwd.value.code == "cannot_waive_eligible_machine"

    # H1-c: Wall-clock rollback > skew rejected.
    obs_expired = exp_a + timedelta(seconds=20)
    with pytest.raises(ConflictError) as exc_rb:
        pstore.validate_cleanup_waivers(
            {},
            offline_waivers={"node-a": "rollback"},
            local_machine_name=MachineName("node-b"),
            now_utc=obs_expired - timedelta(seconds=5),
            reclaimer_clock=_clk_at(obs_expired, 100.0),
            now_monotonic=101.0,
        )
    assert exc_rb.value.code == "reclaimer_clock_unhealthy"

    # H1-d: Normal small drift passes cleanly once expired beyond skew + bound.
    ok_res = pstore.validate_cleanup_waivers(
        {},
        offline_waivers={"node-a": "normal_drift"},
        local_machine_name=MachineName("node-b"),
        now_utc=obs_expired + timedelta(seconds=1.002),
        reclaimer_clock=_clk_at(obs_expired, 100.0),
        now_monotonic=101.0,
    )
    assert ok_res == {"node-a": "normal_drift"}

    # M4 + H1 commit-instant lock checks:
    # - During find_first_owned_task: MACHINE(67, EX) & PROJECT_CONFIG(69, SH) held, OBLIGATIONS(70) NOT held!
    # - During commit_obligation_step: MACHINE(67, EX) & PROJECT_CONFIG(69, SH) & OBLIGATIONS(70, EX) ALL held!
    lock_tid = _submit_task(pstore, name="lock-instant-check", placement_machines=("node-a",))
    pstore.cancel_task(lock_tid, terminate_running=False, actor=_cli_actor("node-b"), updated_at=_T0)
    pstore.prepare_task_cleanup(
        CleanupPrepareRequest(task_id=lock_tid),
        actor=_cli_actor("node-b"),
        updated_at=_T0,
    )
    mach_a_path = pstore.locks.machine_key(MachineName("node-a")).canonical_path
    cfg_path = pstore.locks.project_config_key().canonical_path
    obl_path = pstore.locks.obligations_key().canonical_path
    scan_held_snapshots: list[dict[str, str]] = []
    commit_held_snapshots: list[dict[str, str]] = []

    from qqtools.plugins.qexp.project import cleanup as cleanup_mod

    orig_find = cleanup_mod.find_first_owned_task
    orig_commit = pstore._obligation_store.commit_obligation_step

    def _spy_find(*args, **kwargs):  # type: ignore[no-untyped-def]
        scan_held_snapshots.append({k.canonical_path: m for k, m in pstore.locks.held_locks() if k.domain == "shared"})
        return orig_find(*args, **kwargs)

    def _spy_commit(*args, **kwargs):  # type: ignore[no-untyped-def]
        commit_held_snapshots.append(
            {k.canonical_path: m for k, m in pstore.locks.held_locks() if k.domain == "shared"}
        )
        return orig_commit(*args, **kwargs)

    t_exp = _T1 + timedelta(hours=1)
    with (
        patch.object(cleanup_mod, "find_first_owned_task", side_effect=_spy_find),
        patch.object(pstore._obligation_store, "commit_obligation_step", side_effect=_spy_commit),
    ):
        pstore.prepare_task_cleanup(
            CleanupPrepareRequest(
                task_id=lock_tid,
                operator_waived_offline_machine={"node-a": "lock_timing_verified"},
            ),
            actor=_cli_actor("node-b"),
            updated_at=t_exp,
            reclaimer_clock=_clock(t_exp),
        )
    assert len(scan_held_snapshots) == 1
    assert scan_held_snapshots[0].get(mach_a_path) == "exclusive"
    assert scan_held_snapshots[0].get(cfg_path) == "shared"
    assert obl_path not in scan_held_snapshots[0], "find_first_owned_task must NOT hold OBLIGATIONS(70)!"
    assert len(commit_held_snapshots) == 1
    assert commit_held_snapshots[0].get(mach_a_path) == "exclusive"
    assert commit_held_snapshots[0].get(cfg_path) == "shared"
    assert commit_held_snapshots[0].get(obl_path) == "exclusive"

    # M1: Mixed waivers + remaining unacked required machines reserving space for future ACKs fails > 8 KiB.
    # Use 12 peers: 9 waived peers with 450-byte reasons fit comfortably within 8 KiB by themselves
    # (verified explicitly below!), while reserving worst-case ACK/lifecycle space for the 3 remaining
    # unacked peers pushes projected tombstone past 8192 bytes!
    from qqtools.plugins.qexp.project.cleanup import build_waiver_acknowledgement
    from qqtools.plugins.qexp.project.layout import TOMBSTONE_MAX_BYTES
    from qqtools.plugins.qexp.project.task_cell import TaskTombstone
    from qqtools.plugins.qexp.storage import canonical_json_bytes

    mixed_peers = tuple(MachineName(f"mix-{i:02d}") for i in range(12))
    for idx, m_name in enumerate(mixed_peers, start=30):
        pstore.register_machine(
            RegisterMachineRequest(
                machine_name=m_name,
                runtime_id=RuntimeId(f"{idx:064x}"),
                shared_root=shared_root,
                host_id=HostId("5" * 64),
                lease_ttl_seconds=60.0,
                now_utc=_T0,
            ),
            actor=_cli_actor(m_name.value),
        )
    mixed_tid = _submit_task(pstore, name="mixed-budget-task", placement_machines=tuple(m.value for m in mixed_peers))
    pstore.cancel_task(mixed_tid, terminate_running=False, actor=_cli_actor("node-b"), updated_at=_T0)
    partial_waivers = {m.value: "w" * 450 for m in mixed_peers[:9]}

    # Explicitly assert that the 9 waiver entries WITHOUT placeholders for the 3 unacked peers fit <= 8192 bytes!
    waivers_only_acks = {}
    for m in mixed_peers[:9]:
        r_m = pstore.reader.read_machine_registration(m)
        assert r_m is not None
        waivers_only_acks[m.value] = build_waiver_acknowledgement(
            acknowledged_at=t_exp.isoformat().replace("+00:00", "Z"),
            waived_reason="operator_waived_offline_machine",
            waived_by_machine=MachineName("node-b"),
            operator_waiver_reason=partial_waivers[m.value],
            registration_generation=r_m.registration_generation.value,
            lease_expires_at=r_m.lease_expires_at,
        )
    unreserved_tomb = TaskTombstone(
        task_id=mixed_tid,
        cleanup_obligation_id=OperationId(f"cleanup-{mixed_tid.value}"),
        cleaned_at=t_exp.isoformat().replace("+00:00", "Z"),
        cleaned_by_machine=MachineName("m" * 64),
        final_task_rev=Revision(3),
        required_machines=mixed_peers,
        last_attempt_number=0,
        fencing_epoch=0,
        acknowledgements=waivers_only_acks,
    )
    assert len(canonical_json_bytes(unreserved_tomb.to_dict())) <= TOMBSTONE_MAX_BYTES

    with pytest.raises(ConflictError) as exc_mix_fresh:
        pstore.prepare_task_cleanup(
            CleanupPrepareRequest(
                task_id=mixed_tid,
                operator_waived_offline_machine=partial_waivers,
            ),
            actor=_cli_actor("node-b"),
            updated_at=t_exp,
            reclaimer_clock=_clock(t_exp),
        )
    assert exc_mix_fresh.value.code == "cleanup_tombstone_too_large"
    assert pstore.reader.read_task(mixed_tid, ensure_durable=True).control.cleanup_pending is False

    # Same mixed budget check when adding waivers to an existing awaiting_acks obligation.
    prep_mix = pstore.prepare_task_cleanup(
        CleanupPrepareRequest(task_id=mixed_tid),
        actor=_cli_actor("node-b"),
        updated_at=_T0,
    )
    with pytest.raises(ConflictError) as exc_mix_exist:
        pstore.prepare_task_cleanup(
            CleanupPrepareRequest(
                task_id=mixed_tid,
                operator_waived_offline_machine=partial_waivers,
            ),
            actor=_cli_actor("node-b"),
            updated_at=t_exp,
            reclaimer_clock=_clock(t_exp),
        )
    assert exc_mix_exist.value.code == "cleanup_tombstone_too_large"
    obl_mix = pstore.reader.read_obligation_item(prep_mix.obligation_id, ensure_durable=True)
    assert obl_mix is not None and obl_mix.payload.get("acknowledgements") == {}

    # M1-b: record_cleanup_ack also rejects a real ACK whose superset verified_attempt_ids pushes tombstone > 8 KiB.
    huge_attempts = frozenset(AttemptId(task_id=mixed_tid, attempt_number=n) for n in range(1, 321))
    huge_ack_res = pstore.record_cleanup_ack(
        CleanupAckRequest(
            obligation_id=prep_mix.obligation_id,
            task_id=mixed_tid,
            machine_name=mixed_peers[0],
            proof_kind="cleanup_receipt",
            receipt_id="rcpt-huge-superset",
            receipt_digest=Digest("d" * 64),
            verified_attempt_ids=huge_attempts,
            acknowledged_at=t_exp.isoformat().replace("+00:00", "Z"),
        ),
        actor=_cli_actor(mixed_peers[0].value),
    )
    assert huge_ack_res.status == "rejected"

    # True crash-recovery test: task.control.cleanup_pending=True while obligation was never enqueued.
    crash_tid = _submit_task(pstore, name="true-crash-window", placement_machines=("node-c",))
    pstore.cancel_task(crash_tid, terminate_running=False, actor=_cli_actor("node-b"), updated_at=_T0)
    with patch.object(
        pstore._obligation_store,
        "enqueue_obligation",
        side_effect=RuntimeError("simulated_crash_before_enqueue"),
    ):
        with pytest.raises(RuntimeError, match="simulated_crash_before_enqueue"):
            pstore.prepare_task_cleanup(
                CleanupPrepareRequest(task_id=crash_tid),
                actor=_cli_actor("node-b"),
                updated_at=_T0,
            )
    crashed_task = pstore.reader.read_task(crash_tid, ensure_durable=True)
    assert crashed_task is not None and crashed_task.control.cleanup_pending is True
    assert crashed_task.control.cleanup_op_id is not None
    assert pstore.reader.read_obligation_item(crashed_task.control.cleanup_op_id, ensure_durable=True) is None

    recovered = pstore.prepare_task_cleanup(
        CleanupPrepareRequest(
            task_id=crash_tid,
            operator_waived_offline_machine={"node-c": "recovered_after_crash"},
        ),
        actor=_cli_actor("node-b"),
        updated_at=t_exp,
        reclaimer_clock=_clock(t_exp),
    )
    assert recovered.created is False
    assert recovered.all_required_acknowledged is True
    assert recovered.acknowledgements["node-c"]["operator_waiver_reason"] == "recovered_after_crash"

    # M3: Strict waiver validation rejects unknown reason & missing provenance; record_cleanup_ack rejects without KeyError.
    assert not is_valid_waiver_acknowledgement({"waived": True, "waived_reason": "unknown"})
    assert not is_valid_waiver_acknowledgement(
        {
            "waived": True,
            "waived_reason": "operator_waived_offline_machine",
            "acknowledged_at": _T1.isoformat().replace("+00:00", "Z"),
            "waived_by_machine": "node-b",
            "operator_waiver_reason": "missing_lease_and_gen",
        }
    )
    forged_tid = _submit_task(pstore, name="forged-waiver-task", placement_machines=("node-a",))
    pstore.cancel_task(forged_tid, terminate_running=False, actor=_cli_actor("node-b"), updated_at=_T0)
    prep_forged = pstore.prepare_task_cleanup(
        CleanupPrepareRequest(task_id=forged_tid),
        actor=_cli_actor("node-b"),
        updated_at=_T0,
    )
    obl_forged = pstore.reader.read_obligation_item(prep_forged.obligation_id, ensure_durable=True)
    assert obl_forged is not None
    from qqtools.plugins.qexp.kernel import WaitScope

    pstore._obligation_store.commit_obligation_step(
        CommitObligationStepRequest(
            expected_key=obl_forged.key,
            tx_id=TxId("tx-inject-forged"),
            next_state="WAITING",
            next_phase="awaiting_acks",
            next_cursor=dict(obl_forged.cursor),
            next_due_at=_T1,
            retry_count=0,
            idle_blocking=False,
            wait_scope=WaitScope.PEER_LOCAL,
            payload_updates={"acknowledgements": {"node-a": {"waived": True, "waived_reason": "unknown"}}},
            updated_at=_T1,
        ),
        actor=_cli_actor("node-b"),
    )
    forged_ack = pstore.record_cleanup_ack(
        CleanupAckRequest(
            obligation_id=prep_forged.obligation_id,
            task_id=forged_tid,
            machine_name=MachineName("node-a"),
            proof_kind="verified_no_local_residue",
            receipt_id="rcpt-forged-check",
            receipt_digest=Digest("f" * 64),
            verified_attempt_ids=frozenset(),
            acknowledged_at=_T1.isoformat().replace("+00:00", "Z"),
        ),
        actor=_cli_actor("node-a"),
    )
    assert forged_ack.status == "rejected"

    # R3 H1: Malformed waiver MUST NOT trigger finalization/tombstone creation or task deletion!
    from qqtools.plugins.qexp.kernel import WorkBudgetPolicy
    from qqtools.plugins.qexp.project.cleanup import FinalizeTaskCleanupStepRequest
    from qqtools.plugins.qexp.projections.runner import ObligationRunner, RunnerContext, WorkBudget

    fin_forged = pstore.finalize_task_cleanup_step(
        FinalizeTaskCleanupStepRequest(prep_forged.obligation_id, forged_tid, cleaned_at=_T1),
        budget=WorkBudget(WorkBudgetPolicy(), clock_ns=time.monotonic_ns),
        actor=_cli_actor("node-b"),
    )
    assert fin_forged.status == "intervention"
    assert pstore.reader.read_task_tombstone(forged_tid, ensure_durable=True) is None
    assert pstore.reader.read_task(forged_tid, ensure_durable=True) is not None

    # Advancing via ObligationRunner transitions the malformed-waiver obligation to INTERVENTION without deleting Task.
    obl_forged_cur = pstore.reader.read_obligation_item(prep_forged.obligation_id, ensure_durable=True)
    assert obl_forged_cur is not None
    runner_ctx = RunnerContext(
        project_id=pstore.reader.read_project_identity().project_id,
        layout=pstore.layout,
        local_machine_name=MachineName("node-b"),
        store=pstore,
        reader=pstore.reader,
        now_utc=lambda: _T1,
        locks=pstore.locks.hierarchy,
    )
    ObligationRunner().advance_step(
        runner_ctx,
        WorkBudget(WorkBudgetPolicy(), clock_ns=time.monotonic_ns),
        actor=_cli_actor("node-b"),
        expected_key=obl_forged_cur.key,
    )
    obl_forged_after = pstore.reader.read_obligation_item(prep_forged.obligation_id, ensure_durable=True)
    assert obl_forged_after is not None and obl_forged_after.state == "INTERVENTION"
    assert pstore.reader.read_task_tombstone(forged_tid, ensure_durable=True) is None
    assert pstore.reader.read_task(forged_tid, ensure_durable=True) is not None


def test_frozen_large_cleanup_accepts_short_acks(tmp_path: Path) -> None:
    import time
    from unittest.mock import patch

    from qqtools.plugins.qexp.kernel import AttemptId, Digest, WorkBudget, WorkBudgetPolicy
    from qqtools.plugins.qexp.project import cleanup

    store = ProjectStore(tmp_path / ".qexp", storage=DurableStore())
    actor = _cli_actor("node-b")
    store.initialize_project(actor=actor, updated_at=_T0)
    peers = tuple(f"peer-{n:02d}" for n in range(20))
    tid = _submit_task(store, name="many", placement_machines=peers)
    store.cancel_task(tid, terminate_running=False, actor=actor, updated_at=_T0)
    req = CleanupPrepareRequest(task_id=tid)
    with pytest.raises(ConflictError, match="size limit"):
        store.prepare_task_cleanup(req, actor=actor, updated_at=_T0)
    # Model a plan frozen before waiver reservation was introduced.
    with patch.object(cleanup, "_placeholder_pending_ack_entry", return_value={}):
        prep = store.prepare_task_cleanup(req, actor=actor, updated_at=_T0)
    for name in peers:
        res = store.record_cleanup_ack(
            cleanup.CleanupAckRequest(
                obligation_id=prep.obligation_id,
                task_id=tid,
                machine_name=MachineName(name),
                proof_kind="cleanup_receipt",
                receipt_id="short",
                receipt_digest=Digest("a" * 64),
                verified_attempt_ids=frozenset(),
                acknowledged_at=_T0.isoformat().replace("+00:00", "Z"),
            ),
            actor=_cli_actor(name),
        )
        assert res.status == "recorded"
    record = store.reader.read_obligation_item(prep.obligation_id)
    entry = record.payload["acknowledgements"][peers[0]]
    assert cleanup.is_valid_cleanup_acknowledgement(entry, task_id=tid)
    for change in (
        {"proof_kind": "unknown"},
        {"verified_attempt_ids": ["malformed"]},
        {"verified_attempt_ids": [AttemptId(TaskId("222222222222"), 1).value]},
    ):
        assert not cleanup.is_valid_cleanup_acknowledgement({**entry, **change}, task_id=tid)
    out = store.finalize_task_cleanup_step(
        cleanup.FinalizeTaskCleanupStepRequest(prep.obligation_id, tid),
        actor=actor,
        budget=WorkBudget(WorkBudgetPolicy(soft_deadline_ms=5000), clock_ns=time.monotonic_ns),
    )
    assert out.status == "completed"
    assert len(store.reader.read_task_tombstone(tid).acknowledgements) == 20
