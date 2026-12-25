"""Integration tests for P34 adoption disclosure and safe remediation hints."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.app.cli.output.hints import build_next_hints
from qqtools.plugins.qexp.app.cli.output.registry import OutputKind, RenderContext
from qqtools.plugins.qexp.app.cli.output.views_lifecycle import render_project_register, render_project_up
from qqtools.plugins.qexp.app.commands import setup_lifecycle
from qqtools.plugins.qexp.app.commands.models import AdoptionDisclosure, ProjectRegistrationResult
from qqtools.plugins.qexp.machine import MachineIdentity, MachinePaths
from qqtools.plugins.qexp.project import ProjectStore, RegistrationRenewRequest
from qqtools.plugins.qexp.project.submission import SubmissionItemInput

_T1 = datetime.now(timezone.utc) - timedelta(seconds=10)
_T0 = _T1 - timedelta(seconds=10)
_T_EXPIRED = datetime(2020, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
_MACHINE = kernel.MachineName("gpu-01")
_BOOT_ID = kernel.BootId("12345678-1234-5678-1234-567812345678")
_PID_NS = 4026531836
_PLAIN_120 = RenderContext(color=False, unicode=False, terminal_width=120, is_tty=False)


def _agent_actor(runtime_id: kernel.RuntimeId, reg_gen: kernel.Incarnation) -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.LIVE_AGENT,
        machine_name=_MACHINE,
        runtime_id=runtime_id,
        executor_epoch=kernel.Epoch(1),
        registration_generation=reg_gen,
    )


def _cli_actor() -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=_MACHINE)


def _runner_actor() -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(kernel.PrincipalKind.RUNNER, machine_name=_MACHINE)


def _tid(seed: int) -> kernel.TaskId:
    return kernel.TaskId.from_entropy(seed.to_bytes(8, "big"))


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


def _expire_reg(
    pstore: ProjectStore,
    ident_old: object,
    binding: object,
) -> None:
    reg_store = pstore._registration_store  # noqa: SLF001
    with reg_store._locked(_MACHINE, write=True, global_reg=False):  # noqa: SLF001
        head = reg_store._cell(_MACHINE).read_latest(ensure_durable=True)  # noqa: SLF001
        assert isinstance(head, storage.CellReadPresent)
        payload = dict(head.snapshot.payload)
        payload["last_renewed_at"] = "2020-01-01T00:00:00Z"
        payload["lease_expires_at"] = "2020-01-01T00:00:10Z"
        payload["updated_at"] = "2020-01-01T00:00:00Z"
        reg_store._publish(_MACHINE, head.snapshot.rev, payload)  # noqa: SLF001


def _open_store(shared_root: Path, rt_old: Path) -> tuple[ProjectStore, object]:
    pstore = ProjectStore(
        shared_root,
        storage=storage.DurableStore(),
        require_class_a_for_multiwriter=False,
        now_fn=lambda: _T1,
    )
    ident_old = MachineIdentity(MachinePaths.resolve(rt_old, allow_volatile_for_test=True)).load_readonly()
    assert ident_old is not None
    return pstore, ident_old


def _submit_claim_task(
    store: ProjectStore,
    tid: kernel.TaskId,
    *,
    tag: str,
    project_id: kernel.ProjectId,
    runtime_id: kernel.RuntimeId,
    reg_gen: kernel.Incarnation,
    host_id: kernel.HostId,
    pid: int,
    sync_running: bool,
) -> kernel.AttemptId:
    cli = _cli_actor()
    agent = _agent_actor(runtime_id, reg_gen)
    runner = _runner_actor()
    item = SubmissionItemInput(
        task_id=tid,
        name=f"job-{tag}",
        command=("python3", "-c", "print('ok')"),
        working_directory="/tmp",
        placement=kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(_MACHINE,)),
    )
    prepared = store.prepare_submission(
        project.SubmissionRequest(
            items=(item,),
            idempotency_key=f"idem-{tag}",
            operation_id=kernel.OperationId(f"op-{tag}"),
        ),
        actor=cli,
        updated_at=_T0,
    )
    res = store.continue_submission(
        prepared.operation_id,
        kernel.ExpectedRevision(prepared.prepared_rev),
        actor=cli,
        updated_at=_T0,
    )
    assert res.status == "committed"

    acq_id = kernel.AcquisitionId(f"acq-{tag}")
    launch_id = kernel.LaunchId(f"launch-{tag}")
    claim = store.commit_claim(
        project.CommitClaimRequest(
            task_id=tid,
            tx_id=kernel.TxId(f"tx-claim-{tag}"),
            machine_name=_MACHINE,
            acquisition_id=acq_id,
            assigned_gpus=(0,),
            authority_mode=kernel.AuthorityMode.BOUNDED_LEASE,
            clock_observation=_clock(_T1, f"obs-claim-{tag}"),
            lease_ttl_seconds=600.0,
            updated_at=_T1,
        ),
        actor=agent,
    )
    assert claim.status == "committed" and claim.active_claim is not None
    aid = claim.active_claim.attempt_id
    ftok = claim.active_claim.fencing_token
    if not sync_running:
        return aid

    auth = store.authorize_launch(
        project.AuthorizeLaunchRequest(
            task_id=tid,
            tx_id=kernel.TxId(f"tx-auth-{tag}"),
            attempt_id=aid,
            fencing_token=ftok,
            machine_name=_MACHINE,
            acquisition_id=acq_id,
            launch_id=launch_id,
            launch_handoff_timeout_seconds=120.0,
            caller_clock=_clock(_T1, f"obs-auth-{tag}"),
            updated_at=_T1,
        ),
        actor=agent,
    )
    assert auth.status == "authorized"
    claimant = kernel.LaunchClaimant(
        runtime_id=runtime_id,
        project_id=project_id,
        binding_gen=reg_gen,
        acquisition_id=acq_id,
        attempt_id=aid,
        fencing_token=ftok,
        launch_id=launch_id,
        runner_nonce=kernel.Nonce(f"{pid:032x}"),
        host_id=host_id,
        boot_id=_BOOT_ID,
        pid_ns=_PID_NS,
        wrapper_pid=pid,
        wrapper_start_ticks=pid * 10,
    )
    consumed = store.consume_launch(claimant, actor=runner, updated_at=_T1)
    assert consumed.status is kernel.ConsumeLaunchStatus.FIRST_GRANTED
    proc_id = kernel.ProcessIdentity(
        host_id=host_id,
        boot_id=_BOOT_ID,
        pid_ns=_PID_NS,
        wrapper_pid=pid,
        wrapper_start_ticks=pid * 10,
        process_group_id=pid,
        process_group_start_ticks=pid * 10,
    )
    synced = store.sync_running_attempt(
        project.SyncRunningRequest(
            task_id=tid,
            attempt_id=aid,
            fencing_token=ftok,
            process_identity=proc_id,
            launch_claimant=claimant,
            tx_id=kernel.TxId(f"tx-run-{tag}"),
            running_at=_T1,
        ),
        actor=agent,
    )
    assert synced.status == "committed"
    return aid


def _setup_two_runtimes_and_project(tmp_path: Path) -> tuple[Path, Path, Path, object]:
    rt_a = tmp_path / "rt-a"
    rt_b = tmp_path / "rt-b"
    proj_dir = tmp_path / "proj"
    shared = proj_dir / ".qexp"
    setup_lifecycle.init_agent_runtime(rt_a, machine_name=_MACHINE, allow_volatile_for_test=True)
    setup_lifecycle.init_agent_runtime(rt_b, machine_name=_MACHINE, allow_volatile_for_test=True)
    setup_lifecycle.init_project(shared, machine_name=_MACHINE)
    binding_a = setup_lifecycle.register_project(
        rt_a, shared, enabled=True, machine_name=_MACHINE, allow_volatile_for_test=True
    )
    return rt_a, rt_b, shared, binding_a


def test_adoption_disclosure_invariant_enforced() -> None:
    with pytest.raises(ValueError, match="active_claims_status"):
        AdoptionDisclosure(adopted=True, active_claims_verified=False, active_claims_status="verified")
    with pytest.raises(ValueError, match="active_claims_status"):
        AdoptionDisclosure(adopted=True, active_claims_verified=True, active_claims_status="unknown")


def test_adoption_verified_zero_claims(tmp_path: Path) -> None:
    rt_a, rt_b, shared, binding_a = _setup_two_runtimes_and_project(tmp_path)
    pstore, ident_a = _open_store(shared, rt_a)
    _expire_reg(pstore, ident_a, binding_a)

    res = setup_lifecycle.register_project_detailed(
        rt_b, shared, enabled=True, machine_name=_MACHINE, allow_supersede=True, allow_volatile_for_test=True
    )
    assert isinstance(res, ProjectRegistrationResult)
    assert res.adoption is not None
    assert res.adoption.adopted is True
    assert res.adoption.active_claims_verified is True
    assert res.adoption.active_claims_status == "verified"
    assert res.adoption.active_claims == ()
    payload = res.to_dict()
    assert payload["adopted"] is True
    assert payload["adopted_active_claims_verified"] is True
    assert payload["adopted_active_claims_status"] == "verified"
    assert payload["adopted_active_claims"] == []
    assert payload["adoption"]["active_claims"] == []


def test_adoption_discloses_running_holder_bound_and_renders_register_and_up(tmp_path: Path) -> None:
    rt_a, rt_b, shared, binding_a = _setup_two_runtimes_and_project(tmp_path)
    pstore, ident_a = _open_store(shared, rt_a)
    tid = _tid(101)
    aid = _submit_claim_task(
        pstore,
        tid,
        tag="run1",
        project_id=getattr(binding_a, "project_id"),
        runtime_id=getattr(ident_a, "runtime_id"),
        reg_gen=getattr(binding_a, "binding_generation"),
        host_id=getattr(ident_a, "host_id"),
        pid=4242,
        sync_running=True,
    )
    _expire_reg(pstore, ident_a, binding_a)

    res = setup_lifecycle.register_project_detailed(
        rt_b, shared, enabled=True, machine_name=_MACHINE, allow_supersede=True, allow_volatile_for_test=True
    )
    assert res.adoption is not None
    assert res.adoption.active_claims_verified is True
    assert res.adoption.active_claims_status == "verified"
    assert len(res.adoption.active_claims) == 1
    claim_info = res.adoption.active_claims[0]
    assert claim_info["task_id"] == tid.value
    assert claim_info["attempt_id"] == aid.value
    assert claim_info["supersede_eligible"] is True
    assert claim_info["supersede_command"] == (
        f"qexp cancel {tid.value} --supersede-attempt {aid.value} --project {shared.parent}"
    )

    reg_rendered = render_project_register(res.to_dict(), _PLAIN_120)
    assert tid.value in reg_rendered
    assert aid.value in reg_rendered
    assert "--supersede-attempt" in reg_rendered

    # Also verify render_project_up renders nested adoption cues cleanly.
    up_payload = {
        "outcome": "ready",
        "plan": {
            "project": {
                "shared_root": str(shared),
                "project_root": str(shared.parent),
                "project_id": getattr(binding_a, "project_id").value,
                "machine_name": _MACHINE.value,
            },
            "runtime_root": str(rt_b),
            "steps": ["register_project", "start_agent"],
            "warnings": [],
        },
        "completed_steps": ["register_project", "start_agent"],
        "agent_started": True,
        "agent_status": "started",
        "warnings": [],
        "adoption": res.adoption.to_dict(),
    }
    up_rendered = render_project_up(up_payload, _PLAIN_120)
    assert tid.value in up_rendered
    assert aid.value in up_rendered
    assert "--supersede-attempt" in up_rendered


def test_adoption_prelaunch_claimed_task_disclosed_without_supersede_command(tmp_path: Path) -> None:
    rt_a, rt_b, shared, binding_a = _setup_two_runtimes_and_project(tmp_path)
    pstore, ident_a = _open_store(shared, rt_a)
    tid = _tid(202)
    _submit_claim_task(
        pstore,
        tid,
        tag="pre1",
        project_id=getattr(binding_a, "project_id"),
        runtime_id=getattr(ident_a, "runtime_id"),
        reg_gen=getattr(binding_a, "binding_generation"),
        host_id=getattr(ident_a, "host_id"),
        pid=5151,
        sync_running=False,
    )
    _expire_reg(pstore, ident_a, binding_a)

    res = setup_lifecycle.register_project_detailed(
        rt_b, shared, enabled=True, machine_name=_MACHINE, allow_supersede=True, allow_volatile_for_test=True
    )
    assert res.adoption is not None
    assert res.adoption.active_claims_verified is True
    assert len(res.adoption.active_claims) == 1
    claim_info = res.adoption.active_claims[0]
    assert claim_info["task_id"] == tid.value
    assert claim_info["attempt_id"] is None
    assert claim_info["supersede_eligible"] is False
    assert claim_info["supersede_command"] is None

    rendered = render_project_register(res.to_dict(), _PLAIN_120)
    assert tid.value in rendered
    assert "--supersede-attempt" not in rendered


def test_adoption_corrupt_task_reports_unknown_never_zero_claims(tmp_path: Path) -> None:
    rt_a, rt_b, shared, binding_a = _setup_two_runtimes_and_project(tmp_path)
    pstore, ident_a = _open_store(shared, rt_a)
    corrupt_tid = _tid(303)
    _submit_claim_task(
        pstore,
        corrupt_tid,
        tag="corrupt1",
        project_id=getattr(binding_a, "project_id"),
        runtime_id=getattr(ident_a, "runtime_id"),
        reg_gen=getattr(binding_a, "binding_generation"),
        host_id=getattr(ident_a, "host_id"),
        pid=7171,
        sync_running=False,
    )
    _expire_reg(pstore, ident_a, binding_a)
    bad_dir = pstore.layout.task_dir(corrupt_tid)
    json_files = sorted(bad_dir.glob("*.json"))
    assert json_files
    for jf in json_files:
        jf.write_text("{not valid json", encoding="utf-8")

    res = setup_lifecycle.register_project_detailed(
        rt_b, shared, enabled=True, machine_name=_MACHINE, allow_supersede=True, allow_volatile_for_test=True
    )
    assert res.adoption is not None
    assert res.adoption.active_claims_verified is False
    assert res.adoption.active_claims_status == "unknown"
    assert res.adoption.warnings

    rendered = render_project_register(res.to_dict(), _PLAIN_120)
    assert "could not be fully verified" in rendered
    assert "0 active claim" not in rendered


def test_execute_up_allow_supersede_attaches_adoption_without_mutating_task(tmp_path: Path) -> None:
    rt_a, rt_b, shared, binding_a = _setup_two_runtimes_and_project(tmp_path)
    pstore, ident_a = _open_store(shared, rt_a)
    tid = _tid(404)
    aid = _submit_claim_task(
        pstore,
        tid,
        tag="up1",
        project_id=getattr(binding_a, "project_id"),
        runtime_id=getattr(ident_a, "runtime_id"),
        reg_gen=getattr(binding_a, "binding_generation"),
        host_id=getattr(ident_a, "host_id"),
        pid=6161,
        sync_running=True,
    )
    _expire_reg(pstore, ident_a, binding_a)
    before = pstore.reader.read_task(tid, ensure_durable=False)
    assert before is not None and before.rev is not None

    up_res = setup_lifecycle.execute_up(
        rt_b,
        shared,
        machine_name=_MACHINE,
        allow_supersede=True,
        allow_volatile_for_test=True,
        activate_cb=lambda _rt: {"outcome": "started"},
    )
    assert up_res.outcome == "ready"
    assert up_res.adoption is not None
    assert up_res.adoption.adopted is True
    assert up_res.adoption.active_claims_verified is True
    assert len(up_res.adoption.active_claims) == 1
    assert up_res.adoption.active_claims[0]["attempt_id"] == aid.value

    after = pstore.reader.read_task(tid, ensure_durable=False)
    assert after is not None and after.rev == before.rev
    assert after.active_claim == before.active_claim

    up_rendered = render_project_up(up_res.to_dict(), _PLAIN_120)
    assert tid.value in up_rendered
    assert aid.value in up_rendered
    assert "--supersede-attempt" in up_rendered


def test_hints_unsupervised_cancel_requires_verified_evidence() -> None:
    # Verified unsupervised attempt emits safe copyable supersede command.
    hints_ok = build_next_hints(
        OutputKind.BATCH_MUTATION,
        {
            "action": "cancel",
            "task_id": "t-123",
            "unsupervised_claim": True,
            "unsupervised_attempt_id": "t-123:a1",
            "supersede_eligible": True,
        },
        project_path="/proj",
    )
    assert any("--supersede-attempt t-123:a1" in h for h in hints_ok)

    # Explicitly ineligible must NOT emit --supersede-attempt.
    hints_ineligible = build_next_hints(
        OutputKind.BATCH_MUTATION,
        {
            "action": "cancel",
            "task_id": "t-123",
            "unsupervised_claim": True,
            "unsupervised_attempt_id": "t-123:a1",
            "supersede_eligible": False,
        },
        project_path="/proj",
    )
    assert all("--supersede-attempt" not in h for h in hints_ineligible)

    # Explicit None unsupervised_attempt_id must NOT fall back to generic attempt_id.
    hints_unverified_aid = build_next_hints(
        OutputKind.BATCH_MUTATION,
        {
            "action": "cancel",
            "task_id": "t-123",
            "unsupervised_claim": True,
            "unsupervised_attempt_id": None,
            "attempt_id": "t-123:unverified",
        },
        project_path="/proj",
    )
    assert all("--supersede-attempt" not in h for h in hints_unverified_aid)

    # Missing unsupervised flag must NOT emit --supersede-attempt.
    hints_not_unsup = build_next_hints(
        OutputKind.BATCH_MUTATION,
        {
            "action": "cancel",
            "task_id": "t-123",
            "attempt_id": "t-123:a1",
        },
        project_path="/proj",
    )
    assert all("--supersede-attempt" not in h for h in hints_not_unsup)

    # Absent unsupervised_attempt_id key must NOT fall back to generic attempt_id.
    hints_absent_key = build_next_hints(
        OutputKind.BATCH_MUTATION,
        {
            "action": "cancel",
            "task_id": "t-123",
            "unsupervised_claim": True,
            "attempt_id": "t-123:generic",
        },
        project_path="/proj",
    )
    assert all("--supersede-attempt" not in h for h in hints_absent_key)

    # Blank attempt_id / task_id must NOT emit --supersede-attempt.
    hints_blank = build_next_hints(
        OutputKind.BATCH_MUTATION,
        {
            "action": "cancel",
            "task_id": "   ",
            "unsupervised_claim": True,
            "unsupervised_attempt_id": "t-123:a1",
        },
        project_path="/proj",
    )
    assert all("--supersede-attempt" not in h for h in hints_blank)


def test_adoption_disclosure_strict_bool_and_nested_thaw() -> None:
    with pytest.raises(TypeError, match="active_claims_verified must be a bool"):
        AdoptionDisclosure(adopted=True, active_claims_verified=1, active_claims_status="verified")  # type: ignore[arg-type]

    disc = AdoptionDisclosure(
        adopted=True,
        active_claims=({"task_id": "t-1", "meta": {"nested": [1, 2]}},),
    )
    with pytest.raises(TypeError):
        disc.active_claims[0]["task_id"] = "mutated"  # type: ignore[index]
    payload = disc.to_payload_fields()
    assert payload["adopted_active_claims"][0]["meta"] == {"nested": [1, 2]}
    # Thawed mapping is JSON-serializable plain dict.
    import json

    assert json.loads(json.dumps(payload))["adopted_active_claims"][0]["task_id"] == "t-1"


def test_views_lifecycle_requires_explicit_supersede_eligible_and_status_only_unknown() -> None:
    # Missing or None supersede_eligible must NOT emit --supersede-attempt.
    for extra in ({}, {"supersede_eligible": None}, {"supersede_eligible": False}):
        out = render_project_register(
            {
                "shared_root": "/shared/demo/.qexp",
                "project_id": "proj-1",
                "machine_name": "g3",
                "enabled": True,
                "status": "registered",
                "adopted_active_claims": [{"task_id": "task-1", "attempt_id": "att-1", **extra}],
            },
            _PLAIN_120,
        )
        assert "task-1" in out
        assert "--supersede-attempt" not in out

    # Status-only unknown payload (no `adopted` or `adopted_active_claims_verified`) still warns.
    unknown_out = render_project_register(
        {
            "shared_root": "/shared/demo/.qexp",
            "project_id": "proj-1",
            "machine_name": "g3",
            "enabled": True,
            "status": "registered",
            "adopted_active_claims_status": "unknown",
        },
        _PLAIN_120,
    )
    assert "could not be fully verified" in unknown_out
    assert "unknown" in unknown_out


def test_adoption_scan_cap_malformed_entry_missing_aggregate_and_passthrough(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt_a, rt_b, shared, binding_a = _setup_two_runtimes_and_project(tmp_path)
    pstore, ident_a = _open_store(shared, rt_a)
    _expire_reg(pstore, ident_a, binding_a)

    # 1. Malformed directory name inside tasks/ -> unknown.
    stray = pstore.layout.tasks_dir / "not-a-valid-task-id!!!"
    stray.mkdir(parents=True, exist_ok=True)
    disc_stray = setup_lifecycle._scan_adoption_active_claims(
        pstore,
        machine_name=_MACHINE,
        previous_runtime_id=getattr(ident_a, "runtime_id").value,
        previous_registration_generation=getattr(binding_a, "binding_generation").value,
        new_registration_generation="gen-new",
        project_root=shared.parent,
    )
    assert disc_stray.active_claims_verified is False
    assert disc_stray.active_claims_status == "unknown"
    stray.rmdir()

    # 2. Scan cap (max_tasks=1 with 2 task dirs) -> unknown.
    t1, t2 = _tid(501), _tid(502)
    (pstore.layout.tasks_dir / t1.value).mkdir(parents=True, exist_ok=True)
    (pstore.layout.tasks_dir / t2.value).mkdir(parents=True, exist_ok=True)
    disc_cap = setup_lifecycle._scan_adoption_active_claims(
        pstore,
        machine_name=_MACHINE,
        previous_runtime_id=getattr(ident_a, "runtime_id").value,
        previous_registration_generation=getattr(binding_a, "binding_generation").value,
        new_registration_generation="gen-new",
        project_root=shared.parent,
        max_tasks=1,
    )
    assert disc_cap.active_claims_verified is False
    assert disc_cap.active_claims_status == "unknown"
    assert "capped" in disc_cap.warnings[0]

    # 3. read_task returning None for a listed task directory -> unknown.
    disc_missing = setup_lifecycle._scan_adoption_active_claims(
        pstore,
        machine_name=_MACHINE,
        previous_runtime_id=getattr(ident_a, "runtime_id").value,
        previous_registration_generation=getattr(binding_a, "binding_generation").value,
        new_registration_generation="gen-new",
        project_root=shared.parent,
        max_tasks=10,
    )
    assert disc_missing.active_claims_verified is False
    assert disc_missing.active_claims_status == "unknown"
    assert "missing" in disc_missing.warnings[0]

    # 4. PASSTHROUGH_ERRORS (ReadOnlyViolationError) must propagate, never be swallowed.
    def _boom(_tid_arg: object, *, ensure_durable: bool = False) -> None:
        raise storage.ReadOnlyViolationError("read_only_violation", "must propagate")

    monkeypatch.setattr(pstore.reader, "read_task", _boom)
    with pytest.raises(storage.ReadOnlyViolationError):
        setup_lifecycle._scan_adoption_active_claims(
            pstore,
            machine_name=_MACHINE,
            previous_runtime_id=getattr(ident_a, "runtime_id").value,
            previous_registration_generation=getattr(binding_a, "binding_generation").value,
            new_registration_generation="gen-new",
            project_root=shared.parent,
        )


def test_execute_up_single_registration_path_with_existing_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt_a, _rt_b, shared, binding_a = _setup_two_runtimes_and_project(tmp_path)
    pstore, ident_a = _open_store(shared, rt_a)
    _expire_reg(pstore, ident_a, binding_a)

    # Retire the shared registration while rt_a still holds a local binding.
    pstore.retire_machine(
        project.RetireMachineRequest(
            machine_name=_MACHINE,
            expected_generation=getattr(binding_a, "binding_generation"),
            reason="maintenance",
            now_utc=_T1,
        ),
        actor=_cli_actor(),
        reclaimer_clock=_clock(_T1, "obs-retire"),
    )

    calls: list[dict[str, object]] = []
    real_detailed = setup_lifecycle.register_project_detailed

    def _spy(*args: object, **kwargs: object) -> ProjectRegistrationResult:
        calls.append({"args": args, "kwargs": kwargs})
        return real_detailed(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(setup_lifecycle, "register_project_detailed", _spy)
    up_res = setup_lifecycle.execute_up(
        rt_a,
        shared,
        machine_name=_MACHINE,
        allow_supersede=True,
        allow_volatile_for_test=True,
        activate_cb=lambda _rt: {"outcome": "started"},
    )
    assert up_res.outcome == "ready"
    assert len(calls) == 1
    assert up_res.plan.register_project is True
    assert "register_project" in up_res.plan.steps
    assert up_res.plan.steps[0] == "register_project"
    if "start_agent" in up_res.plan.steps:
        assert up_res.plan.steps.index("register_project") < up_res.plan.steps.index("start_agent")
    assert up_res.adoption is not None
    assert up_res.adoption.adopted is True
    assert up_res.adoption.active_claims_verified is True


def test_adoption_predecessor_rev_mismatch_marks_unknown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rt_a, rt_b, shared, binding_a = _setup_two_runtimes_and_project(tmp_path)
    pstore, ident_a = _open_store(shared, rt_a)
    _expire_reg(pstore, ident_a, binding_a)

    # Simulate a concurrent registration committing between read and register_machine by bumping rev.
    real_reg = ProjectStore.register_machine

    def _bumped_reg(self: ProjectStore, req: object, **kwargs: object) -> object:
        import dataclasses

        rec = real_reg(self, req, **kwargs)  # type: ignore[arg-type]
        return dataclasses.replace(rec, rev=kernel.Revision(rec.rev.value + 5))

    monkeypatch.setattr(ProjectStore, "register_machine", _bumped_reg)
    res = setup_lifecycle.register_project_detailed(
        rt_b, shared, enabled=True, machine_name=_MACHINE, allow_supersede=True, allow_volatile_for_test=True
    )
    assert res.adoption is not None
    assert res.adoption.active_claims_verified is False
    assert res.adoption.active_claims_status == "unknown"
    assert "concurrently" in res.adoption.warnings[0]


def test_adoption_whitespace_ids_leading_hyphen_and_scandir_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Whitespace-only task_id / attempt_id rejected in views_lifecycle.
    for bad in (
        {"task_id": "   ", "attempt_id": "att-1", "supersede_eligible": True},
        {"task_id": "task-1", "attempt_id": "   ", "supersede_eligible": True},
    ):
        out = render_project_register(
            {
                "shared_root": "/shared/demo/.qexp",
                "project_id": "proj-1",
                "machine_name": "g3",
                "enabled": True,
                "status": "registered",
                "adopted_active_claims": [bad],
            },
            _PLAIN_120,
        )
        assert "--supersede-attempt" not in out

    # 2. Leading-hyphen attempt_id and task_id formatted safely across setup_lifecycle, views_lifecycle, hints.
    cmd = setup_lifecycle._format_supersede_command("-t1", "-a1", "/proj")
    assert cmd == "qexp cancel --supersede-attempt=-a1 --project /proj -- -t1"
    view_out = render_project_register(
        {
            "shared_root": "/proj/.qexp",
            "project_id": "proj-1",
            "machine_name": "g3",
            "enabled": True,
            "status": "registered",
            "adopted_active_claims": [{"task_id": "-t1", "attempt_id": "-a1", "supersede_eligible": True}],
        },
        _PLAIN_120,
    )
    assert "--supersede-attempt=-a1" in view_out
    assert "-- -t1" in view_out
    hints = build_next_hints(
        OutputKind.BATCH_MUTATION,
        {
            "action": "cancel",
            "task_id": "-t1",
            "unsupervised_claim": True,
            "unsupervised_attempt_id": "-a1",
            "supersede_eligible": True,
        },
        project_path="/proj",
    )
    assert any("--supersede-attempt=-a1" in h and "-- -t1" in h for h in hints)

    # 3. Bounded os.scandir consumes at most max_tasks + 1 entries.
    rt_a, _rt_b, shared, binding_a = _setup_two_runtimes_and_project(tmp_path)
    pstore, ident_a = _open_store(shared, rt_a)
    consumed = 0

    class _FakeEntry:
        def __init__(self, name: str) -> None:
            self.name = name

    class _FakeScandir:
        def __init__(self, total: int) -> None:
            self._total = total

        def __enter__(self) -> object:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def __iter__(self) -> object:
            nonlocal consumed
            for i in range(self._total):
                consumed += 1
                yield _FakeEntry(_tid(900 + i).value)

    monkeypatch.setattr(setup_lifecycle.os, "scandir", lambda _path: _FakeScandir(100))
    disc = setup_lifecycle._scan_adoption_active_claims(
        pstore,
        machine_name=_MACHINE,
        previous_runtime_id=getattr(ident_a, "runtime_id").value,
        previous_registration_generation=getattr(binding_a, "binding_generation").value,
        new_registration_generation="gen-new",
        project_root=shared.parent,
        max_tasks=2,
    )
    assert consumed == 3
    assert disc.active_claims_verified is False
    assert disc.active_claims_status == "unknown"
