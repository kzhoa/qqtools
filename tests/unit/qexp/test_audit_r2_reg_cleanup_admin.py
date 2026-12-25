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
    pstore = ProjectStore(proj, storage=DurableStore(), require_class_a_for_multiwriter=False)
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
    pstore = ProjectStore(shared_root, storage=DurableStore(), require_class_a_for_multiwriter=False)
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

    # Prepared by node-b for a task placed on node-a: BOTH must be in required_machines.
    prep = pstore.prepare_task_cleanup(
        CleanupPrepareRequest(task_id=tid),
        actor=_cli_actor("node-b"),
        updated_at=_T0,
    )
    assert prep.required_machines == (MachineName("node-a"), MachineName("node-b"))
    assert prep.all_required_acknowledged is False

    # Waiver validation rejects local machine, eligible machine, reserved machine, and unresolved claim owner.
    with pytest.raises(ConflictError) as exc_local:
        admin_ops.validate_clean_waivers(
            shared_root,
            waive_unregistered_machines=("unregistered-local",),
            machine_name="unregistered-local",
            require_class_a_for_multiwriter=False,
        )
    assert exc_local.value.code == "cannot_waive_local_machine"

    with pytest.raises(ConflictError) as exc_elig:
        admin_ops.validate_clean_waivers(
            shared_root,
            waive_unregistered_machines=("node-a",),
            machine_name="node-b",
            require_class_a_for_multiwriter=False,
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
            require_class_a_for_multiwriter=False,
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
    pstore = ProjectStore(shared_root, storage=DurableStore(), require_class_a_for_multiwriter=False)
    pstore.initialize_project(actor=_cli_actor("node-a"), updated_at=_T0)
    prereq = _submit_task(pstore, name="prereq", placement_machines=("node-a",))
    _dep = _submit_task(pstore, name="child", placement_machines=("node-a",), depends_on=(prereq,))
    pstore.cancel_task(prereq, terminate_running=False, actor=_cli_actor("node-a"), updated_at=_T0)

    elig = admin_ops.assess_cleanup_eligibility(shared_root, task_ids=(prereq,), require_class_a_for_multiwriter=False)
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
    pstore = ProjectStore(shared_root, storage=DurableStore(), require_class_a_for_multiwriter=False)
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
    tid2 = _submit_task(pstore, name="waive-peer", placement_machines=("node-b",))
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
    pstore = ProjectStore(shared_root, storage=DurableStore(), require_class_a_for_multiwriter=False)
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
        require_class_a_for_multiwriter=False,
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
        require_class_a_for_multiwriter=False,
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
    pstore = ProjectStore(shared_root, storage=DurableStore(), require_class_a_for_multiwriter=False)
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
            require_class_a_for_multiwriter=False,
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
        require_class_a_for_multiwriter=False,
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
            require_class_a_for_multiwriter=False,
        )
    assert exc_fc.value.code == "task_cell_indeterminate"
    assert read_calls == [first_tid, mid_tid, last_tid]
