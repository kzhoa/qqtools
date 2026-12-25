"""End-to-end integration tests for P34 read-only claim ownership assessment.

Covers ``show``, ``why``, ``ps``, and ``doctor`` using real ``ProjectStore``
task claims, machine registrations, and ``QueryFacade`` read-only guards.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.app.cli.output.components import StyleContext
from qqtools.plugins.qexp.app.cli.output.registry import RenderContext
from qqtools.plugins.qexp.app.cli.output.views_task import _unsupervised_cue
from qqtools.plugins.qexp.app.queries import CoverageState, QueryFacade
from qqtools.plugins.qexp.app.queries.doctor import inspect_project_doctor
from qqtools.plugins.qexp.app.queries.models import OwnershipObservationView
from qqtools.plugins.qexp.app.queries.summary import _PS_ENRICH_BUDGET, build_ps_summary
from qqtools.plugins.qexp.app.queries.tasks import build_task_why, inspect_task
from qqtools.plugins.qexp.project.submission import SubmissionItemInput
from qqtools.plugins.qexp.projections.observation import ObservationIndex

_T0 = datetime(2026, 12, 22, 8, 0, 0, tzinfo=timezone.utc)
_T1 = _T0 + timedelta(seconds=10)
_T2 = _T0 + timedelta(seconds=20)
_T_OLD = datetime(2020, 1, 1, 0, 0, 0, tzinfo=timezone.utc)

_PROJECT_ID = kernel.ProjectId("proj-p34-test")
_MACHINE_A = kernel.MachineName("gpu-01")
_MACHINE_B = kernel.MachineName("gpu-02")
_RT_1 = kernel.RuntimeId("c" * 64)
_RT_2 = kernel.RuntimeId("d" * 64)
_GEN_1 = kernel.Incarnation("a" * 32)
_GEN_2 = kernel.Incarnation("b" * 32)
_HOST_ID = kernel.HostId("host-gpu-01")
_BOOT_ID = kernel.BootId("12345678-1234-5678-1234-567812345678")
_PID_NS = 4026531836


def _agent_actor(
    machine: kernel.MachineName = _MACHINE_A,
    runtime_id: kernel.RuntimeId = _RT_1,
    reg_gen: kernel.Incarnation = _GEN_1,
) -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.LIVE_AGENT,
        machine_name=machine,
        runtime_id=runtime_id,
        executor_epoch=kernel.Epoch(1),
        registration_generation=reg_gen,
    )


def _cli_actor(machine: kernel.MachineName = _MACHINE_A) -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=machine)


def _runner_actor(machine: kernel.MachineName = _MACHINE_A) -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(kernel.PrincipalKind.RUNNER, machine_name=machine)


def _tid(seed: int) -> kernel.TaskId:
    return kernel.TaskId.from_entropy(seed.to_bytes(8, "big"))


def _clock(ts: datetime, obs_id: str = "obs-1") -> kernel.ClockObservation:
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


def _submit_and_start(
    store: project.ProjectStore,
    tid: kernel.TaskId,
    *,
    tag: str,
    pid: int,
    machine: kernel.MachineName = _MACHINE_A,
    runtime_id: kernel.RuntimeId = _RT_1,
    reg_gen: kernel.Incarnation = _GEN_1,
    host_id: kernel.HostId = _HOST_ID,
    claim_at: datetime = _T1,
) -> kernel.AttemptId:
    cli = _cli_actor(machine)
    agent = _agent_actor(machine, runtime_id, reg_gen)
    runner = _runner_actor(machine)
    item = SubmissionItemInput(
        task_id=tid,
        name=f"job-{tag}",
        command=("python3", "-c", "print('ok')"),
        working_directory="/tmp",
        placement=kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(machine,)),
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
            machine_name=machine,
            acquisition_id=acq_id,
            assigned_gpus=(0,),
            authority_mode=kernel.AuthorityMode.BOUNDED_LEASE,
            clock_observation=_clock(claim_at, f"obs-claim-{tag}"),
            lease_ttl_seconds=600.0,
            updated_at=claim_at,
        ),
        actor=agent,
    )
    assert claim.status == "committed" and claim.active_claim is not None
    aid = claim.active_claim.attempt_id
    ftok = claim.active_claim.fencing_token
    auth = store.authorize_launch(
        project.AuthorizeLaunchRequest(
            task_id=tid,
            tx_id=kernel.TxId(f"tx-auth-{tag}"),
            attempt_id=aid,
            fencing_token=ftok,
            machine_name=machine,
            acquisition_id=acq_id,
            launch_id=launch_id,
            launch_handoff_timeout_seconds=120.0,
            caller_clock=_clock(claim_at, f"obs-auth-{tag}"),
            updated_at=claim_at,
        ),
        actor=agent,
    )
    assert auth.status == "authorized"
    claimant = kernel.LaunchClaimant(
        runtime_id=runtime_id,
        project_id=_PROJECT_ID,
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
    consumed = store.consume_launch(claimant, actor=runner, updated_at=claim_at)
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
            running_at=claim_at,
        ),
        actor=agent,
    )
    assert synced.status == "committed"
    return aid


def _rebuild_obs(store: project.ProjectStore, dstore: storage.DurableStore) -> None:
    obs_index = ObservationIndex(
        store.layout, project_id=_PROJECT_ID, storage=dstore, locks=store.locks, project_store=store
    )
    actor = _agent_actor()
    for idx in range(project.OBSERVATION_SHARD_COUNT):
        obs_index.rebuild_shard(f"{idx:02x}", actor=actor, updated_at=_T2)


def _new_project(
    tmp_path: Path,
    *,
    reg_now: datetime = _T0,
    extra_machine: bool = False,
) -> tuple[project.ProjectStore, storage.DurableStore, QueryFacade, Path]:
    dstore = storage.DurableStore()
    root = tmp_path / "shared" / ".qexp"
    store = project.ProjectStore(root, storage=dstore, require_class_a_for_multiwriter=False, now_fn=lambda: _T1)
    agent = _agent_actor()
    store.initialize_project(actor=agent, project_id=_PROJECT_ID, updated_at=_T0)
    store.register_machine(
        project.RegisterMachineRequest(
            machine_name=_MACHINE_A,
            runtime_id=_RT_1,
            shared_root=root,
            host_id=_HOST_ID,
            registration_generation=_GEN_1,
            now_utc=reg_now,
        ),
        actor=agent,
    )
    if extra_machine:
        store.register_machine(
            project.RegisterMachineRequest(
                machine_name=_MACHINE_B,
                runtime_id=_RT_2,
                shared_root=root,
                host_id=kernel.HostId("host-gpu-02"),
                registration_generation=_GEN_2,
                now_utc=reg_now,
            ),
            actor=_agent_actor(_MACHINE_B, _RT_2, _GEN_2),
        )
    facade = QueryFacade(shared_root=root, store=dstore)
    return store, dstore, facade, root


def _has_supersede_hint(hints: tuple[Any, ...], tid: kernel.TaskId, aid: kernel.AttemptId) -> bool:
    suffix = f" {tid.value} --supersede-attempt {aid.value}"
    return any(
        (cmd := (h.command or "")) == f"qexp cancel{suffix}"
        or (cmd.startswith("qexp cancel -p ") and cmd.endswith(suffix))
        for h in hints
    )


def _any_supersede_hint(hints: tuple[Any, ...]) -> bool:
    return any("--supersede-attempt" in (h.command or "") for h in hints)


def _query_all_readonly(facade: QueryFacade, tid: kernel.TaskId) -> tuple[Any, Any, Any, Any]:
    with storage.read_only_guard(process_wide=True):
        show = inspect_task(facade, tid, enable_pull=False)
        why = build_task_why(facade, tid)
        ps = build_ps_summary(facade)
        doc = inspect_project_doctor(facade)
    return show, why, ps, doc


def test_supervised_and_offline_registration_stay_supervised(tmp_path: Path) -> None:
    """Matching eligible registration stays ``supervised`` even with an old heartbeat/registration timestamp."""
    store, dstore, facade, _ = _new_project(tmp_path, reg_now=_T_OLD)
    tid = _tid(101)
    aid = _submit_and_start(store, tid, tag="sup1", pid=1001)
    _rebuild_obs(store, dstore)

    show, why, ps, doc = _query_all_readonly(facade, tid)

    assert show.ownership_observation is not None
    assert show.ownership_observation.state == "supervised"
    assert show.ownership_observation.unsupervised is False
    assert show.ownership_observation.attempt_id == aid.value
    assert not _any_supersede_hint(show.hints)

    assert why.ownership_observation is not None
    assert why.ownership_observation.state == "supervised"
    assert why.ownership_observation.unsupervised is False
    assert not _any_supersede_hint(why.hints)

    row = next(r for r in ps.active_sample if r["task_id"] == tid.value)
    assert row["ownership_observation"]["state"] == "supervised"
    assert row["ownership_observation"]["unsupervised"] is False
    assert not row.get("unsupervised_claim")
    assert not _any_supersede_hint(ps.hints)

    check = next(c for c in doc.checks if c.name == "claim_ownership")
    assert check.status == "pass"
    assert not _any_supersede_hint(doc.hints)


def _write_registration_override(
    store: project.ProjectStore,
    machine: kernel.MachineName,
    *,
    status: str,
    runtime_id: kernel.RuntimeId = _RT_1,
    reg_gen: kernel.Incarnation = _GEN_1,
    retired_at: str | None = None,
    retirement_reason: str | None = None,
    superseded_by: kernel.Incarnation | None = None,
) -> None:
    """Force a registration snapshot state for testing read-only query classification."""
    from qqtools.plugins.qexp.project.registration import _payload

    rs = store._registration_store
    with rs._locked(machine, write=True, global_reg=True):
        cur = rs._read_cell(machine, durable=True)
        assert cur is not None
        payload = _payload(
            cur,
            _cli_actor(machine),
            kernel.format_utc_seconds(_T2),
            status=status,
            runtime_id=runtime_id,
            registration_generation=reg_gen,
            retired_at=retired_at,
            retirement_reason=retirement_reason,
            superseded_by_generation=superseded_by,
            lease_expires_at=None if status != "eligible" else cur.lease_expires_at,
        )
        rs._publish(machine, cur.rev.value, payload)


def test_superseded_registration_emits_unsupervised_and_exact_hint(tmp_path: Path) -> None:
    """Superseded registration (status or new runtime/generation) marks active claims ``unsupervised``."""
    store, dstore, facade, _ = _new_project(tmp_path)
    tid = _tid(102)
    aid = _submit_and_start(store, tid, tag="sup2", pid=1002)
    _rebuild_obs(store, dstore)

    # Case 1: eligible registration replaced with a new runtime_id / generation
    _write_registration_override(store, _MACHINE_A, status="eligible", runtime_id=_RT_2, reg_gen=_GEN_2)

    show, why, ps, doc = _query_all_readonly(facade, tid)

    assert show.ownership_observation is not None
    assert show.ownership_observation.state == "unsupervised"
    assert show.ownership_observation.unsupervised is True
    assert show.ownership_observation.attempt_id == aid.value
    assert _has_supersede_hint(show.hints, tid, aid)

    assert why.ownership_observation is not None
    assert why.ownership_observation.state == "unsupervised"
    assert why.ownership_observation.unsupervised is True
    assert "unsupervised" in why.summary.lower()
    assert _has_supersede_hint(why.hints, tid, aid)

    row = next(r for r in ps.active_sample if r["task_id"] == tid.value)
    assert row["ownership_observation"]["state"] == "unsupervised"
    assert row["unsupervised_claim"] is True
    assert row["unsupervised_attempt_id"] == aid.value
    assert _has_supersede_hint(ps.hints, tid, aid)

    cue_show = _unsupervised_cue(show, RenderContext(), StyleContext(color=False))
    assert cue_show is not None
    assert f"cancel {tid.value} --supersede-attempt {aid.value}" in cue_show

    cue_why = _unsupervised_cue(why, RenderContext(), StyleContext(color=False))
    assert cue_why is not None
    assert f"cancel {tid.value} --supersede-attempt {aid.value}" in cue_why

    cue = _unsupervised_cue(row, RenderContext(), StyleContext(color=False))
    assert cue is not None
    assert f"cancel {tid.value} --supersede-attempt {aid.value}" in cue

    check = next(c for c in doc.checks if c.name == "unsupervised_running_attempt")
    assert check.status == "warn"
    assert _has_supersede_hint(doc.hints, tid, aid)

    # Case 2: status == "superseded"
    _write_registration_override(store, _MACHINE_A, status="superseded", superseded_by=_GEN_2)
    show_s, why_s, ps_s, doc_s = _query_all_readonly(facade, tid)
    assert show_s.ownership_observation is not None
    assert show_s.ownership_observation.state == "unsupervised"
    assert show_s.ownership_observation.registration_status == "superseded"
    assert _has_supersede_hint(show_s.hints, tid, aid)
    assert why_s.ownership_observation is not None
    assert why_s.ownership_observation.state == "unsupervised"
    assert _has_supersede_hint(why_s.hints, tid, aid)
    row_s = next(r for r in ps_s.active_sample if r["task_id"] == tid.value)
    assert row_s["unsupervised_claim"] is True
    assert _has_supersede_hint(doc_s.hints, tid, aid)


def test_retired_registration_emits_unsupervised_and_exact_hint(tmp_path: Path) -> None:
    """A retired machine registration marks active claims ``unsupervised`` across all 4 queries."""
    store, dstore, facade, _ = _new_project(tmp_path)
    tid = _tid(103)
    aid = _submit_and_start(store, tid, tag="ret1", pid=1003)
    _rebuild_obs(store, dstore)

    _write_registration_override(
        store,
        _MACHINE_A,
        status="retired",
        retired_at=kernel.format_utc_seconds(_T2),
        retirement_reason="decommissioned",
    )

    show, why, ps, doc = _query_all_readonly(facade, tid)

    for obs in (show.ownership_observation, why.ownership_observation):
        assert obs is not None
        assert obs.state == "unsupervised"
        assert obs.unsupervised is True
        assert obs.registration_status == "retired"
    assert _has_supersede_hint(show.hints, tid, aid)
    assert _has_supersede_hint(why.hints, tid, aid)

    row = next(r for r in ps.active_sample if r["task_id"] == tid.value)
    assert row["ownership_observation"]["state"] == "unsupervised"
    assert row["ownership_observation"]["registration_status"] == "retired"
    assert row["unsupervised_claim"] is True
    assert row["unsupervised_attempt_id"] == aid.value
    assert _has_supersede_hint(ps.hints, tid, aid)

    check = next(c for c in doc.checks if c.name == "unsupervised_running_attempt")
    assert check.status == "warn"
    assert _has_supersede_hint(doc.hints, tid, aid)


def test_missing_or_corrupt_registration_is_unknown_never_unsupervised(tmp_path: Path) -> None:
    """Missing or corrupt registration yields ``unknown`` and NEVER emits ``--supersede-attempt``."""
    store, dstore, facade, _ = _new_project(tmp_path)
    tid = _tid(104)
    _submit_and_start(store, tid, tag="unk1", pid=1004)
    _rebuild_obs(store, dstore)

    reg_cell = store.layout.machine_registration_dir(_MACHINE_A)
    backup = tmp_path / "reg_backup"
    reg_cell.rename(backup)

    # Case 1: missing registration cell
    show, why, ps, doc = _query_all_readonly(facade, tid)
    assert show.ownership_observation is not None
    assert show.ownership_observation.state == "unknown"
    assert show.ownership_observation.unsupervised is False
    assert not _any_supersede_hint(show.hints)

    assert why.ownership_observation is not None
    assert why.ownership_observation.state == "unknown"
    assert why.ownership_observation.unsupervised is False
    assert not _any_supersede_hint(why.hints)

    row = next(r for r in ps.active_sample if r["task_id"] == tid.value)
    assert row["ownership_observation"]["state"] == "unknown"
    assert not row.get("unsupervised_claim")
    assert not _any_supersede_hint(ps.hints)

    check = next(c for c in doc.checks if c.name == "claim_ownership")
    assert check.status == "warn"
    assert not _any_supersede_hint(doc.hints)

    # Case 2: corrupt registration JSON
    reg_cell.mkdir(parents=True, exist_ok=True)
    for src in backup.iterdir():
        if src.is_file():
            (reg_cell / src.name).write_text("{corrupt json", encoding="utf-8")

    show_c, why_c, ps_c, doc_c = _query_all_readonly(facade, tid)
    assert show_c.ownership_observation is not None
    assert show_c.ownership_observation.state == "unknown"
    assert show_c.ownership_observation.unsupervised is False
    assert not _any_supersede_hint(show_c.hints)

    assert why_c.ownership_observation is not None
    assert why_c.ownership_observation.state == "unknown"
    assert not _any_supersede_hint(why_c.hints)

    row_c = next(r for r in ps_c.active_sample if r["task_id"] == tid.value)
    assert row_c["ownership_observation"]["state"] == "unknown"
    assert not row_c.get("unsupervised_claim")
    assert not _any_supersede_hint(ps_c.hints)

    check_c = next(c for c in doc_c.checks if c.name == "claim_ownership")
    assert check_c.status == "warn"
    assert not _any_supersede_hint(doc_c.hints)


def test_ps_caches_registration_reads_and_bounds_enrichment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``ps`` reads each machine registration at most once per turn and respects ``_PS_ENRICH_BUDGET``."""
    store, dstore, facade, _ = _new_project(tmp_path, extra_machine=True)
    for idx in range(_PS_ENRICH_BUDGET + 2):
        machine = _MACHINE_A if idx % 2 == 0 else _MACHINE_B
        rt = _RT_1 if idx % 2 == 0 else _RT_2
        gen = _GEN_1 if idx % 2 == 0 else _GEN_2
        host = _HOST_ID if idx % 2 == 0 else kernel.HostId("host-gpu-02")
        _submit_and_start(
            store,
            _tid(200 + idx),
            tag=f"bulk{idx}",
            pid=2000 + idx,
            machine=machine,
            runtime_id=rt,
            reg_gen=gen,
            host_id=host,
        )
    _rebuild_obs(store, dstore)

    seen_calls: list[str] = []
    orig_read = project.ProjectTruthReader.read_machine_registration

    def _counting_read(self: project.ProjectTruthReader, machine_name: kernel.MachineName, **kw: Any) -> Any:
        seen_calls.append(machine_name.value)
        return orig_read(self, machine_name, **kw)

    monkeypatch.setattr(project.ProjectTruthReader, "read_machine_registration", _counting_read)

    with storage.read_only_guard(process_wide=True):
        ps = build_ps_summary(facade, active_limit=_PS_ENRICH_BUDGET + 5)

    assert len(ps.active_sample) == _PS_ENRICH_BUDGET + 2
    assert len(seen_calls) == 2
    assert set(seen_calls) == {_MACHINE_A.value, _MACHINE_B.value}
    enriched_count = sum(1 for r in ps.active_sample if "ownership_observation" in r)
    assert enriched_count == _PS_ENRICH_BUDGET

    seen_calls.clear()
    with storage.read_only_guard(process_wide=True):
        doc = inspect_project_doctor(facade)
    # 2 from list_eligible_machine_names() in _check_project_internals + 2 from cached _check_active_claim_ownership
    assert len(seen_calls) == 4
    assert seen_calls.count(_MACHINE_A.value) == 2
    assert seen_calls.count(_MACHINE_B.value) == 2
    assert next(c for c in doc.checks if c.name == "claim_ownership").status == "pass"


def test_read_only_and_io_boundary_violations_propagate_uncaught(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``ReadOnlyViolationError`` and ``IoBoundaryViolationError`` must propagate uncaught."""
    store, dstore, facade, _ = _new_project(tmp_path)
    tid = _tid(301)
    _submit_and_start(store, tid, tag="rov1", pid=3001)
    _rebuild_obs(store, dstore)

    for exc_cls, code in (
        (storage.ReadOnlyViolationError, "read_only_violation"),
        (storage.IoBoundaryViolationError, "io_boundary_violation"),
        (storage.LockOrderViolationError, "lock_order_violation"),
        (storage.MutationFenceError, "mutation_fence_error"),
    ):

        def _boom(
            self: project.ProjectTruthReader,
            machine_name: kernel.MachineName,
            _cls: type[Exception] = exc_cls,
            _code: str = code,
            **kw: Any,
        ) -> Any:
            raise _cls(_code, "simulated guard violation")

        monkeypatch.setattr(project.ProjectTruthReader, "read_machine_registration", _boom)

        with pytest.raises(exc_cls):
            inspect_task(facade, tid, enable_pull=False)
        with pytest.raises(exc_cls):
            build_task_why(facade, tid)
        with pytest.raises(exc_cls):
            build_ps_summary(facade)
        with pytest.raises(exc_cls):
            inspect_project_doctor(facade)

    # Also verify LockOrderViolationError and MutationFenceError propagate on ps task reads (not just registration).
    for exc_cls, code in (
        (storage.LockOrderViolationError, "lock_order_violation"),
        (storage.MutationFenceError, "mutation_fence_error"),
    ):

        def _boom_task(
            self: project.ProjectTruthReader,
            task_id: kernel.TaskId,
            _cls: type[Exception] = exc_cls,
            _code: str = code,
            **kw: Any,
        ) -> Any:
            raise _cls(_code, "simulated task-read guard violation")

        monkeypatch.setattr(project.ProjectTruthReader, "read_task", _boom_task)
        with pytest.raises(exc_cls):
            build_ps_summary(facade)


def test_prelaunch_and_mixed_doctor_ownership_edges(tmp_path: Path) -> None:
    """Pre-launch claims do not emit supersede hints; doctor reports mixed unsupervised + unknown."""
    store, dstore, facade, _ = _new_project(tmp_path, extra_machine=True)
    # 1. Pre-launch BOUNDED_LEASE claim on gpu-01 -> ownership_observation is None
    tid_bl = _tid(401)
    cli = _cli_actor(_MACHINE_A)
    agent_a = _agent_actor(_MACHINE_A, _RT_1, _GEN_1)
    prep = store.prepare_submission(
        project.SubmissionRequest(
            items=(
                SubmissionItemInput(
                    task_id=tid_bl,
                    name="job-bl",
                    command=("python3", "-c", "print('ok')"),
                    working_directory="/tmp",
                    placement=kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(_MACHINE_A,)),
                ),
            ),
            idempotency_key="idem-bl",
            operation_id=kernel.OperationId("op-bl"),
        ),
        actor=cli,
        updated_at=_T0,
    )
    assert (
        store.continue_submission(
            prep.operation_id, kernel.ExpectedRevision(prep.prepared_rev), actor=cli, updated_at=_T0
        ).status
        == "committed"
    )
    bl_claim = store.commit_claim(
        project.CommitClaimRequest(
            task_id=tid_bl,
            tx_id=kernel.TxId("tx-claim-bl"),
            machine_name=_MACHINE_A,
            acquisition_id=kernel.AcquisitionId("acq-bl"),
            assigned_gpus=(0,),
            authority_mode=kernel.AuthorityMode.BOUNDED_LEASE,
            clock_observation=_clock(_T1, "obs-claim-bl"),
            lease_ttl_seconds=600.0,
            updated_at=_T1,
        ),
        actor=agent_a,
    )
    assert bl_claim.status == "committed"

    # 2. Active HOLDER_BOUND on gpu-01 (will be retired -> unsupervised)
    tid_unsup = _tid(402)
    aid_unsup = _submit_and_start(store, tid_unsup, tag="mix-a", pid=4002, machine=_MACHINE_A)
    # 3. Active HOLDER_BOUND on gpu-02 (registration removed -> unknown)
    tid_unk = _tid(403)
    _submit_and_start(
        store,
        tid_unk,
        tag="mix-b",
        pid=4003,
        machine=_MACHINE_B,
        runtime_id=_RT_2,
        reg_gen=_GEN_2,
        host_id=kernel.HostId("host-gpu-02"),
    )
    _rebuild_obs(store, dstore)

    show_bl = inspect_task(facade, tid_bl, enable_pull=False)
    assert show_bl.ownership_observation is None
    assert not _any_supersede_hint(show_bl.hints)

    _write_registration_override(
        store,
        _MACHINE_A,
        status="retired",
        retired_at=kernel.format_utc_seconds(_T2),
        retirement_reason="decommissioned",
    )
    store.layout.machine_registration_dir(_MACHINE_B).rename(tmp_path / "reg_b_removed")

    with storage.read_only_guard(process_wide=True):
        doc = inspect_project_doctor(facade)
    names = {c.name: c.status for c in doc.checks}
    assert names.get("unsupervised_running_attempt") == "warn"
    assert names.get("claim_ownership") == "warn"
    assert doc.coverage.state is CoverageState.UNVERIFIED
    assert _has_supersede_hint(doc.hints, tid_unsup, aid_unsup)

    # OwnershipObservationView invariant enforcement
    with pytest.raises(kernel.ValidationError):
        OwnershipObservationView(state="invalid", unsupervised=False, task_id=tid_bl.value)
    with pytest.raises(kernel.ValidationError):
        OwnershipObservationView(state="supervised", unsupervised=True, task_id=tid_bl.value)

    # Progress parity check: cached ps progress matches observe_task_progress (source="push", protocol_version=3)
    from qqtools.plugins.qexp.app.progress.reader import observe_task_progress

    ps_mix = build_ps_summary(facade)
    row_unsup = next(r for r in ps_mix.active_sample if r["task_id"] == tid_unsup.value)
    expected_prog = observe_task_progress(
        store.layout,
        store.reader.read_task(tid_unsup, ensure_durable=False),
        store=dstore,
        enable_pull=False,
    )
    assert row_unsup["progress"]["source"] == expected_prog["source"] == "push"
    assert row_unsup["progress"]["protocol_version"] == expected_prog["protocol_version"] == 3
    assert row_unsup["progress"]["observation_state"] == expected_prog["observation_state"]

    # Pre-launch HOLDER_BOUND with missing current_attempt -> unknown, attempt_id=None, no cue
    from dataclasses import replace

    from qqtools.plugins.qexp.app.queries._task_io import assess_claim_ownership

    task_unsup = store.reader.read_task(tid_unsup, ensure_durable=False)
    assert task_unsup is not None and task_unsup.current_attempt is not None
    task_no_att = replace(task_unsup, current_attempt=None)
    obs_no_att = assess_claim_ownership(store.reader, task_no_att)
    assert obs_no_att is not None
    assert obs_no_att.state == "unknown"
    assert obs_no_att.unsupervised is False
    assert obs_no_att.attempt_id is None
    assert (
        _unsupervised_cue(
            {"task_id": tid_unsup.value, "ownership_observation": obs_no_att},
            RenderContext(),
            StyleContext(color=False),
        )
        is None
    )

    task_claimed = replace(task_unsup, current_attempt=replace(task_unsup.current_attempt, phase="claimed"))
    assert assess_claim_ownership(store.reader, task_claimed) is None

    # Runtime-only mismatch (eligible + same generation, different runtime_id) parity with observe_task_progress:
    _write_registration_override(store, _MACHINE_A, status="eligible", runtime_id=_RT_2, reg_gen=_GEN_1)
    ps_rt = build_ps_summary(facade)
    row_rt = next(r for r in ps_rt.active_sample if r["task_id"] == tid_unsup.value)
    assert row_rt["ownership_observation"]["state"] == "unsupervised"
    expected_rt_prog = observe_task_progress(
        store.layout,
        store.reader.read_task(tid_unsup, ensure_durable=False),
        store=dstore,
        enable_pull=False,
    )
    assert row_rt["progress"]["observation_state"] == expected_rt_prog["observation_state"]
    assert row_rt["progress"]["source"] == expected_rt_prog["source"] == "push"
    assert row_rt["progress"]["protocol_version"] == expected_rt_prog["protocol_version"] == 3
    assert row_rt["progress"]["reason"]["code"] == expected_rt_prog["reason"]
    assert row_rt["progress"]["reason"]["code"] != "registration_superseded"
