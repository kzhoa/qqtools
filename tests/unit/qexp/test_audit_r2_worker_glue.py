"""Focused regression tests for Wave 2 Round-2 worker & obligation-runner glue fixes.

Covers:
- RT #1: Unavailable GPU discovery must NOT disable CPU dispatch.
- RT #2: Primary-only emptiness probe must NOT establish general scheduler quiescence.
- RT #5: Bounded-lease auth & renewal pass None cleanly on clock loss and fail closed.
- RT #6: Worker-role & GPU-limit epoch forwarding into CommitClaimRequest.
- RT #7: Forward Gather maintenance_hint on ObserveCandidatesResponsePayload.
- RT #10: Idempotent ack_release_due with release_due_effect_id.
- RT #11: Durable local_eligibility_path in worker & PEER_LOCAL deferral + tail probe in ObligationRunner.
- RT #14: Unconsumed supersession observation picks up archive_attempt_ref/digest & unconsumed_closed.
- RT #17: Distinct candidate-group vs Gather-target-group GPU usage in CommitClaimRequest.
- RT #21: Forward verified signal to CommitTerminalRequest / CommitHistoricalTerminalRequest.
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp import isolation as iso
from qqtools.plugins.qexp import kernel as k
from qqtools.plugins.qexp import project as p
from qqtools.plugins.qexp import projections as pj
from qqtools.plugins.qexp import storage as s
from qqtools.plugins.qexp.app.commands import setup_lifecycle
from qqtools.plugins.qexp.app.commands.group_ops import create_group
from qqtools.plugins.qexp.entry import worker as worker_entry
from qqtools.plugins.qexp.project.gather import ArmGatherRequest
from qqtools.plugins.qexp.project.group_cell import GroupWorkerEntry
from qqtools.plugins.qexp.project.submission import SubmissionItemInput, SubmissionRequest
from qqtools.plugins.qexp.projections.runner import (
    LocalEligibilityStore,
    ObligationRunner,
    RunnerContext,
    WaitScope,
    WorkBudget,
)
from qqtools.plugins.qexp.projections.sink import ProjectionSinkImpl

_M1 = k.MachineName("box1")
_M2 = k.MachineName("box2")
_BOOT = k.BootId("11111111-1111-4111-8111-111111111111")
_T0 = datetime(2026, 12, 22, 10, 0, 0, tzinfo=timezone.utc)


def _init_project(
    root: Path,
    *machines: k.MachineName,
) -> tuple[p.ProjectStore, k.VerifiedActor]:
    res = setup_lifecycle.init_project(root / "shared", project_id="proj-r2-glue")
    durable = s.DurableStore()
    forwarder = worker_entry._ForwardingSink()
    store = p.ProjectStore(res.shared_root, storage=durable, projection_sink=forwarder)
    cli = k.VerifiedActor.for_principal(
        k.PrincipalKind.CLI,
        machine_name=machines[0] if machines else _M1,
    )
    forwarder.attach(ProjectionSinkImpl(store, default_actor=cli, storage=durable, locks=store.locks))
    for idx, mach in enumerate(machines or (_M1,), start=1):
        store.register_machine(
            p.RegisterMachineRequest(
                machine_name=mach,
                runtime_id=k.RuntimeId(str(idx) * 64),
                shared_root=res.shared_root,
                host_id=k.HostId(f"host-{idx}"),
                registration_generation=k.Incarnation(f"gen-{idx}"),
            ),
            actor=cli,
        )
    return store, cli


def _call_ctx(
    store: p.ProjectStore,
    mach: k.MachineName,
    *,
    runtime_root: Path | None = None,
    reg_gen: str = "gen-1",
    runtime_digit: str = "1",
) -> worker_entry._CallCtx:
    bk = iso.BindingKey(
        k.RuntimeId(runtime_digit * 64),
        k.ProjectId("proj-r2-glue"),
        k.Incarnation(reg_gen),
    )
    actor = k.VerifiedActor.for_principal(
        k.PrincipalKind.LIVE_AGENT,
        machine_name=mach,
        runtime_id=k.RuntimeId(runtime_digit * 64),
        executor_epoch=k.Epoch(1),
        registration_generation=k.Incarnation(reg_gen),
        capabilities=(
            k.PrincipalCapabilities.OBSERVE
            | k.PrincipalCapabilities.MUTATE_REGISTRATION
            | k.PrincipalCapabilities.ADVANCE_OBLIGATION
            | k.PrincipalCapabilities.CLAIM_AND_RENEW
            | k.PrincipalCapabilities.PUBLISH_EXECUTION_STATE
            | k.PrincipalCapabilities.SPAWN_RUNNER
            | k.PrincipalCapabilities.SEND_SIGNAL
            | k.PrincipalCapabilities.MUTATE_CAPACITY
            | k.PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP
            | k.PrincipalCapabilities.CLEANUP_RECEIPT
        ),
    )
    return worker_entry._CallCtx(
        binding_key=bk,
        machine_name=mach,
        registration_generation=k.Incarnation(reg_gen),
        binding_state="enabled",
        actor=actor,
        mutation_fence=None,  # type: ignore[arg-type]
        durable=s.DurableStore(),
        store=store,
        runtime_root=runtime_root,
    )


def _envelope(
    ctx: worker_entry._CallCtx, op: iso.OperationKind, payload: object, tx_suffix: str
) -> iso.RequestEnvelope:
    return iso.RequestEnvelope(
        protocol_version=2,
        runtime_id=ctx.binding_key.runtime_id,
        executor_epoch=k.Epoch(1),
        request_id=k.RequestId(f"req-{tx_suffix}"),
        tx_id=k.TxId(f"tx-{tx_suffix}"),
        operation_kind=op,
        binding_key=ctx.binding_key,
        canonical_shared_root=str(ctx.store.layout.shared_root),
        registry_revision=k.Revision(1),
        delegator_principal="live_agent",
        binding_enabled=True,
        source_revisions={},
        deadline_mono=time.monotonic() + 30.0,
        payload=payload,
    )


def _budget() -> k.WorkBudget:
    return k.WorkBudget(k.WorkBudgetPolicy(), clock_ns=time.monotonic_ns)


def _submit_task(
    store: p.ProjectStore,
    cli: k.VerifiedActor,
    task_id: str,
    *,
    lane: k.Lane = k.Lane.GPU,
    gpus: int = 1,
    cpus: int = 1,
    group_name: str | None = None,
) -> None:
    eff_place = (
        k.TaskPlacement(k.PlacementMode.GROUP)
        if group_name is not None
        else k.TaskPlacement(k.PlacementMode.MACHINES, (_M1,))
    )
    prep = store.prepare_submission(
        SubmissionRequest(
            operation_id=k.OperationId(f"op-{task_id}"),
            idempotency_key=f"idem-{task_id}",
            target_group=None if group_name is None else k.GroupName(group_name),
            items=(
                SubmissionItemInput(
                    task_id=k.TaskId(task_id),
                    name=f"name-{task_id}",
                    command=("echo", task_id),
                    working_directory="/tmp",
                    lane=lane,
                    requested_gpus=gpus if lane is k.Lane.GPU else None,
                    requested_cpus=cpus if lane is k.Lane.CPU else None,
                    placement=eff_place,
                ),
            ),
        ),
        actor=cli,
        updated_at=_T0,
    )
    res = store.continue_submission(
        prep.operation_id,
        k.ExpectedRevision(prep.prepared_rev),
        actor=cli,
        updated_at=_T0,
    )
    assert res.status in {"committed", "already_committed"}


def _publish_snapshot(
    ctx: worker_entry._CallCtx,
    *,
    usable_gpus: int,
    free_gpus: int,
    usable_cpus: int,
    free_cpus: int,
    gpu_discovery_status: str = "ok",
    seq: int = 1,
) -> None:
    visible = tuple(range(usable_gpus))
    free_ids = tuple(range(usable_gpus - free_gpus, usable_gpus))
    reserved = tuple(range(usable_gpus - free_gpus))
    payload = iso.PublishMachineSnapshotRequestPayload(
        machine_name=ctx.machine_name,
        instance_id=k.InstanceId("a" * 32),
        snapshot_seq=k.Revision(seq),
        stop_snapshot=False,
        observed_at=_T0.isoformat().replace("+00:00", "Z"),
        usable_gpu_count=usable_gpus,
        free_gpu_count=free_gpus,
        usable_cpu_count=usable_cpus,
        free_cpu_count=free_cpus,
        drain_active=False,
        visible_gpu_ids=visible,
        reserved_gpu_ids=reserved,
        free_gpu_ids=free_ids,
        gpu_discovery_status=gpu_discovery_status,
    )
    res = worker_entry._handle_machine_snapshot(
        ctx, _envelope(ctx, iso.OperationKind.PUBLISH_MACHINE_SNAPSHOT, payload, f"snap-{seq}"), _budget()
    )
    assert res.effect_status is k.EffectStatus.COMMITTED


def _claim_and_auth_cpu(
    ctx: worker_entry._CallCtx,
    task_id: str,
    *,
    tag: str,
    expected_rev: int = 1,
    launch_id: str | None = None,
) -> tuple[k.AttemptId, k.FencingToken]:
    claim_res = worker_entry._handle_commit_claim(
        ctx,
        _envelope(
            ctx,
            iso.OperationKind.COMMIT_CLAIM,
            iso.CommitClaimRequestPayload(
                task_id=k.TaskId(task_id),
                acquisition_id=k.AcquisitionId(f"acq-{tag}"),
                machine_name=ctx.machine_name,
                lane="cpu",
                expected_task_rev=k.ExpectedRevision(k.Revision(expected_rev)),
                claim_digest=k.Digest("d" * 64),
                cpu_count=1,
            ),
            f"claim-{tag}",
        ),
        _budget(),
    )
    assert claim_res.payload.decision is k.TxDecisionStatus.COMMITTED
    aid = claim_res.payload.attempt_id
    ft = claim_res.payload.fencing_token
    assert aid is not None and ft is not None
    auth_res = worker_entry._handle_authorize_launch(
        ctx,
        _envelope(
            ctx,
            iso.OperationKind.AUTHORIZE_LAUNCH,
            iso.AuthorizeLaunchRequestPayload(
                task_id=k.TaskId(task_id),
                attempt_id=aid,
                fencing_token=ft,
                acquisition_id=k.AcquisitionId(f"acq-{tag}"),
                launch_id=k.LaunchId(launch_id or f"launch-{tag}"),
                expected_task_rev=k.ExpectedRevision(k.Revision(expected_rev + 1)),
                authorization_digest=k.Digest("4" * 64),
            ),
            f"auth-{tag}",
        ),
        _budget(),
    )
    assert auth_res.payload.decision is k.TxDecisionStatus.COMMITTED
    return aid, ft


def _healthy_clock(*, observed_at: datetime | None = None, mono: float | None = None) -> k.ClockObservation:
    return k.ClockObservation(
        observation_id="obs-1",
        provider=k.ClockProviderKind.CHRONY,
        observed_at=observed_at or datetime.now(timezone.utc),
        monotonic_observed_at=time.monotonic() if mono is None else mono,
        boot_id=_BOOT,
        lower_error_seconds=0.0,
        upper_error_seconds=0.01,
        max_drift_rate=0.0002,
        provider_margin_seconds=0.05,
    )


# ---------------------------------------------------------------------------
# RT #1: Unavailable GPU discovery must NOT disable CPU dispatch
# ---------------------------------------------------------------------------


def test_rt1_unavailable_gpu_discovery_allows_cpu_dispatch_and_blocks_gpu(tmp_path: Path) -> None:
    store, cli = _init_project(tmp_path, _M1)
    ctx = _call_ctx(store, _M1, runtime_root=tmp_path / "rt")
    _publish_snapshot(
        ctx,
        usable_gpus=0,
        free_gpus=0,
        usable_cpus=4,
        free_cpus=4,
        gpu_discovery_status="unavailable",
    )
    mv = worker_entry._build_machine_view(ctx)
    assert mv is not None
    assert mv.capacity_known is True
    assert mv.gpu_capacity_known is False
    assert mv.is_lane_capacity_known("cpu") is True
    assert mv.is_lane_capacity_known("gpu") is False

    _submit_task(store, cli, "000000000001", lane=k.Lane.CPU, gpus=0, cpus=1)
    _submit_task(store, cli, "000000000002", lane=k.Lane.GPU, gpus=1, cpus=1)

    cpu_res = worker_entry._handle_observe_candidates(
        ctx,
        _envelope(
            ctx,
            iso.OperationKind.OBSERVE_CANDIDATES,
            iso.ObserveCandidatesRequestPayload(round_id=1, lane="cpu", admission_role="primary"),
            "obs-cpu",
        ),
        _budget(),
    )
    assert cpu_res.payload.verdict is k.ProofVerdict.VERIFIED
    assert cpu_res.payload.candidate_task_ids == (k.TaskId("000000000001"),)

    gpu_res = worker_entry._handle_observe_candidates(
        ctx,
        _envelope(
            ctx,
            iso.OperationKind.OBSERVE_CANDIDATES,
            iso.ObserveCandidatesRequestPayload(round_id=2, lane="gpu", admission_role="primary"),
            "obs-gpu",
        ),
        _budget(),
    )
    assert gpu_res.payload.verdict is k.ProofVerdict.UNVERIFIED
    assert gpu_res.payload.candidate_task_ids == ()


# ---------------------------------------------------------------------------
# RT #2: Primary-only emptiness probe must NOT establish general quiescence
# ---------------------------------------------------------------------------


def test_rt2_primary_demand_probe_does_not_mark_quiescent(tmp_path: Path) -> None:
    store, _ = _init_project(tmp_path, _M1)
    ctx = _call_ctx(store, _M1, runtime_root=tmp_path / "rt")
    _publish_snapshot(ctx, usable_gpus=1, free_gpus=1, usable_cpus=4, free_cpus=4)

    res = worker_entry._handle_observe_scope(
        ctx,
        _envelope(
            ctx,
            iso.OperationKind.OBSERVE_SCOPE_STATE,
            iso.ObserveScopeStateRequestPayload(scope_kind="primary_demand", scope_keys=("gpu",)),
            "obs-pd",
        ),
        _budget(),
    )
    assert res.payload.scope_kind == "primary_demand"
    assert res.payload.verdict is k.ProofVerdict.VERIFIED
    assert res.payload.has_demand is False
    assert res.payload.quiescent is None


# ---------------------------------------------------------------------------
# RT #5: Bounded-lease auth & renewal fail closed on clock loss
# ---------------------------------------------------------------------------


def test_rt5_bounded_lease_auth_and_renewal_fail_closed_on_clock_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, cli = _init_project(tmp_path, _M1)
    ctx = _call_ctx(store, _M1, runtime_root=tmp_path / "rt")
    _publish_snapshot(ctx, usable_gpus=1, free_gpus=1, usable_cpus=4, free_cpus=4)
    _submit_task(store, cli, "000000000003", lane=k.Lane.GPU, gpus=1, cpus=1)

    # Initial claim with healthy clock -> BOUNDED_LEASE
    healthy = _healthy_clock()
    monkeypatch.setattr(
        worker_entry,
        "_probe_clock_capability",
        lambda _policy: k.ClockCapability(
            status=k.ClockCapabilityStatus.HEALTHY,
            observation=healthy,
            reason=None,
        ),
    )
    claim_res = worker_entry._handle_commit_claim(
        ctx,
        _envelope(
            ctx,
            iso.OperationKind.COMMIT_CLAIM,
            iso.CommitClaimRequestPayload(
                task_id=k.TaskId("000000000003"),
                acquisition_id=k.AcquisitionId("acq-bounded"),
                machine_name=_M1,
                lane="gpu",
                expected_task_rev=k.ExpectedRevision(k.Revision(1)),
                claim_digest=k.Digest("a" * 64),
                gpu_ids=(0,),
                cpu_count=0,
            ),
            "claim-b",
        ),
        _budget(),
    )
    assert claim_res.payload.decision is k.TxDecisionStatus.COMMITTED
    attempt_id = claim_res.payload.attempt_id
    fencing_token = claim_res.payload.fencing_token
    assert attempt_id is not None and fencing_token is not None

    # Simulate clock loss (exception in probe) -> _sample_optional_clock_observation returns None cleanly
    monkeypatch.setattr(
        worker_entry,
        "_probe_clock_capability",
        lambda _policy: (_ for _ in ()).throw(OSError("chrony socket gone")),
    )
    assert worker_entry._sample_optional_clock_observation(store.reader.read_lease_policy()) is None

    # Authorize launch must fail closed with missing_clock_observation
    auth_res = worker_entry._handle_authorize_launch(
        ctx,
        _envelope(
            ctx,
            iso.OperationKind.AUTHORIZE_LAUNCH,
            iso.AuthorizeLaunchRequestPayload(
                task_id=k.TaskId("000000000003"),
                attempt_id=attempt_id,
                fencing_token=fencing_token,
                acquisition_id=k.AcquisitionId("acq-bounded"),
                launch_id=k.LaunchId("launch-1"),
                expected_task_rev=k.ExpectedRevision(k.Revision(2)),
                authorization_digest=k.Digest("1" * 64),
            ),
            "auth-loss",
        ),
        _budget(),
    )
    assert auth_res.effect_status is k.EffectStatus.PROVEN_NO_EFFECT
    assert auth_res.payload.decision is k.TxDecisionStatus.SEALED_REJECTED
    assert auth_res.reason is not None and auth_res.reason.code == "missing_clock_observation"

    # Renew lease must also fail closed with missing_clock_observation
    renew_res = worker_entry._handle_sync_running(
        ctx,
        _envelope(
            ctx,
            iso.OperationKind.SYNC_RUNNING_ATTEMPT,
            iso.SyncRunningAttemptRequestPayload(
                sync_kind="renew_lease",
                task_id=k.TaskId("000000000003"),
                attempt_id=attempt_id,
                fencing_token=fencing_token,
            ),
            "renew-loss",
        ),
        _budget(),
    )
    assert renew_res.effect_status is k.EffectStatus.PROVEN_NO_EFFECT
    assert renew_res.payload.accepted is False
    assert renew_res.reason is not None and renew_res.reason.code == "missing_clock_observation"

    # Holder-bound claim still authorizes even when clock is unavailable
    _submit_task(store, cli, "000000000004", lane=k.Lane.CPU, gpus=0, cpus=1)
    monkeypatch.setattr(
        worker_entry,
        "_probe_clock_capability",
        lambda _policy: k.ClockCapability(
            status=k.ClockCapabilityStatus.UNAVAILABLE,
            observation=None,
            reason="unavailable",
        ),
    )
    hb_claim = worker_entry._handle_commit_claim(
        ctx,
        _envelope(
            ctx,
            iso.OperationKind.COMMIT_CLAIM,
            iso.CommitClaimRequestPayload(
                task_id=k.TaskId("000000000004"),
                acquisition_id=k.AcquisitionId("acq-holder"),
                machine_name=_M1,
                lane="cpu",
                expected_task_rev=k.ExpectedRevision(k.Revision(1)),
                claim_digest=k.Digest("b" * 64),
                cpu_count=1,
            ),
            "claim-hb",
        ),
        _budget(),
    )
    assert hb_claim.payload.decision is k.TxDecisionStatus.COMMITTED
    hb_auth = worker_entry._handle_authorize_launch(
        ctx,
        _envelope(
            ctx,
            iso.OperationKind.AUTHORIZE_LAUNCH,
            iso.AuthorizeLaunchRequestPayload(
                task_id=k.TaskId("000000000004"),
                attempt_id=hb_claim.payload.attempt_id,  # type: ignore[arg-type]
                fencing_token=hb_claim.payload.fencing_token,  # type: ignore[arg-type]
                acquisition_id=k.AcquisitionId("acq-holder"),
                launch_id=k.LaunchId("launch-hb"),
                expected_task_rev=k.ExpectedRevision(k.Revision(2)),
                authorization_digest=k.Digest("2" * 64),
            ),
            "auth-hb",
        ),
        _budget(),
    )
    assert hb_auth.payload.decision is k.TxDecisionStatus.COMMITTED


# ---------------------------------------------------------------------------
# RT #6: Worker-role & GPU-limit epoch forwarding into CommitClaimRequest
# ---------------------------------------------------------------------------


def test_rt5_optional_clock_does_not_swallow_storage_or_validation_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    policy = k.LeasePolicy()

    def _raise_lock_order(*_args: object, **_kwargs: object) -> None:
        raise s.LockOrderViolationError("lock order violation")

    monkeypatch.setattr(s, "probe_clock_providers", _raise_lock_order)
    with pytest.raises(s.LockOrderViolationError):
        worker_entry._sample_optional_clock_observation(policy)

    def _raise_validation(*_args: object, **_kwargs: object) -> None:
        raise k.ValidationError("bad_policy", "unexpected validation bug")

    monkeypatch.setattr(s, "probe_clock_providers", _raise_validation)
    with pytest.raises(k.ValidationError):
        worker_entry._sample_optional_clock_observation(policy)


def test_rt6_commit_claim_forwards_worker_epochs_and_rejects_stale(tmp_path: Path) -> None:
    store, cli = _init_project(tmp_path, _M1)
    ctx = _call_ctx(store, _M1, runtime_root=tmp_path / "rt")
    _publish_snapshot(ctx, usable_gpus=2, free_gpus=2, usable_cpus=4, free_cpus=4)

    create_group(
        store.layout.shared_root,
        k.GroupName("grp-a"),
        workers={
            _M1.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=2, state_epoch=2)
        },
        actor=cli,
        store=store,
    )
    _submit_task(store, cli, "000000000005", lane=k.Lane.GPU, gpus=1, cpus=1, group_name="grp-a")

    def _claim(tag: str, *, ws_epoch: int, worker_epoch: int) -> iso.HandlerResult[iso.CommitClaimResponsePayload]:
        return worker_entry._handle_commit_claim(
            ctx,
            _envelope(
                ctx,
                iso.OperationKind.COMMIT_CLAIM,
                iso.CommitClaimRequestPayload(
                    task_id=k.TaskId("000000000005"),
                    acquisition_id=k.AcquisitionId(f"acq-{tag}"),
                    machine_name=_M1,
                    lane="gpu",
                    expected_task_rev=k.ExpectedRevision(k.Revision(1)),
                    claim_digest=k.Digest("c" * 64),
                    gpu_ids=(0,),
                    cpu_count=0,
                    admitted_as_borrow=False,
                    expected_group_worker_set_epoch=ws_epoch,
                    expected_worker_state_epoch=worker_epoch,
                ),
                f"claim-{tag}",
            ),
            _budget(),
        )

    # Matching role (primary), stale worker_set_epoch only -> CAS_CONFLICT
    stale_ws = _claim("stale-ws", ws_epoch=999, worker_epoch=2)
    assert stale_ws.effect_status is k.EffectStatus.PROVEN_NO_EFFECT
    assert stale_ws.payload.decision is k.TxDecisionStatus.SEALED_REJECTED
    assert stale_ws.reason is not None and stale_ws.reason.code == "cas_conflict"

    # Matching role (primary), stale worker_state_epoch only -> CAS_CONFLICT
    stale_worker = _claim("stale-worker", ws_epoch=1, worker_epoch=1)
    assert stale_worker.effect_status is k.EffectStatus.PROVEN_NO_EFFECT
    assert stale_worker.payload.decision is k.TxDecisionStatus.SEALED_REJECTED
    assert stale_worker.reason is not None and stale_worker.reason.code == "cas_conflict"

    # Matching role AND matching epochs -> COMMITTED control
    ok = _claim("ok-ep", ws_epoch=1, worker_epoch=2)
    assert ok.effect_status is k.EffectStatus.COMMITTED
    assert ok.payload.decision is k.TxDecisionStatus.COMMITTED


# ---------------------------------------------------------------------------
# RT #7: Forward Gather maintenance_hint on ObserveCandidatesResponsePayload
# ---------------------------------------------------------------------------


def test_rt7_observe_candidates_forwards_gather_maintenance_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, _ = _init_project(tmp_path, _M1)
    ctx = _call_ctx(store, _M1, runtime_root=tmp_path / "rt")
    _publish_snapshot(ctx, usable_gpus=2, free_gpus=2, usable_cpus=4, free_cpus=4)

    hint = k.ReasonRef("scheduler", "gather_target_released_infeasible")
    gd = k.GatherPolicyDecision(
        state=k.GatherPolicyState.PERMANENTLY_INFEASIBLE,
        primary_demand=k.PrimaryDemandState.NO_PRIMARY_DEMAND,
        quiescence=k.QuiescenceState.QUIESCENT,
        barrier_active=False,
        target_runnable=False,
        c_structural=2,
        c_ext=0,
        u_usable=2,
        requested_gpus=2,
        group_gpu_usage=0,
        group_gpu_limit=2,
        target_task_id=k.TaskId("000000000006"),
        maintenance_hint=hint,
    )
    fake_sel = pj.SelectionResult(
        outcome=k.Unresolved(hint),
        coverage_proof=None,
        coverage=pj.CoverageEnvelope(pj.CoverageState.VERIFIED, k.ProofVerdict.UNVERIFIED, hint),
        gather_decision=gd,
        maintenance_hint={"gather": hint.qualified},
    )
    monkeypatch.setattr(pj.QueueEngine, "select_next", lambda *args, **kwargs: fake_sel)

    res = worker_entry._handle_observe_candidates(
        ctx,
        _envelope(
            ctx,
            iso.OperationKind.OBSERVE_CANDIDATES,
            iso.ObserveCandidatesRequestPayload(round_id=1, lane="gpu", admission_role="primary"),
            "obs-hint",
        ),
        _budget(),
    )
    assert res.payload.gather_maintenance_task_id == "000000000006"
    assert res.payload.gather_maintenance_reason == hint.qualified


# ---------------------------------------------------------------------------
# RT #10 & RT #14: Idempotent ack_release_due + unconsumed supersede observation
# ---------------------------------------------------------------------------


def test_rt10_and_rt14_idempotent_ack_release_due_and_unconsumed_supersede_obs(tmp_path: Path) -> None:
    store, cli = _init_project(tmp_path, _M1)
    ctx = _call_ctx(store, _M1, runtime_root=tmp_path / "rt")
    _publish_snapshot(ctx, usable_gpus=1, free_gpus=1, usable_cpus=4, free_cpus=4)
    _submit_task(store, cli, "000000000007", lane=k.Lane.CPU, gpus=0, cpus=1)

    aid, ft = _claim_and_auth_cpu(ctx, "000000000007", tag="sup")

    # Supersede unconsumed starting attempt back to queued
    store.supersede_active_attempt(
        p.SupersedeRequest(
            task_id=k.TaskId("000000000007"),
            expected_attempt_id=aid,
            expected_fencing_token=ft,
            tx_id=k.TxId("tx-sup-1"),
            target_phase="queued",
            reason="supersede_unconsumed_test",
        ),
        actor=cli,
    )

    # First observe finds pending release_due
    obs1 = worker_entry._handle_observe_scope(
        ctx,
        _envelope(
            ctx,
            iso.OperationKind.OBSERVE_SCOPE_STATE,
            iso.ObserveScopeStateRequestPayload(
                scope_kind="attempt",
                task_id=k.TaskId("000000000007"),
                attempt_id=aid,
            ),
            "obs-sup-1",
        ),
        _budget(),
    )
    assert "release_due" in obs1.payload.summary_entries
    eff_id = (
        p.TaskCellStore(store.layout, storage=ctx.durable, locks=store.locks)
        .iter_pending_releases(k.TaskId("000000000007"), ensure_durable=True)[0]
        .effect_id
    )

    # RT #10 negative: contradictory release_due_effect_id for matching attempt must reject
    ack_bad_eff = worker_entry._handle_terminal_attempt(
        ctx,
        _envelope(
            ctx,
            iso.OperationKind.COMMIT_TERMINAL_ATTEMPT,
            iso.CommitTerminalAttemptRequestPayload(
                mode="ack_release_due",
                task_id=k.TaskId("000000000007"),
                attempt_id=aid,
                fencing_token=ft,
                acquisition_id=k.AcquisitionId("acq-sup"),
                transition_digest=k.Digest("a" * 64),
                release_due_effect_id=k.OperationId("rel-wrong-id"),
            ),
            "ack-bad-eff",
        ),
        _budget(),
    )
    assert ack_bad_eff.effect_status is k.EffectStatus.PROVEN_NO_EFFECT
    assert ack_bad_eff.payload.decision is k.TxDecisionStatus.SEALED_REJECTED
    assert ack_bad_eff.reason is not None and ack_bad_eff.reason.code == "cas_conflict"

    # RT #10 negative: wrong attempt/fencing supplying another attempt's pending effect_id must reject
    wrong_aid = k.AttemptId(k.TaskId("000000000007"), 99)
    ack_cross_attempt = worker_entry._handle_terminal_attempt(
        ctx,
        _envelope(
            ctx,
            iso.OperationKind.COMMIT_TERMINAL_ATTEMPT,
            iso.CommitTerminalAttemptRequestPayload(
                mode="ack_release_due",
                task_id=k.TaskId("000000000007"),
                attempt_id=wrong_aid,
                fencing_token=k.FencingToken(ft.value + 99),
                acquisition_id=k.AcquisitionId("acq-other"),
                transition_digest=k.Digest("b" * 64),
                release_due_effect_id=eff_id,
            ),
            "ack-cross-attempt",
        ),
        _budget(),
    )
    assert ack_cross_attempt.effect_status is k.EffectStatus.PROVEN_NO_EFFECT
    assert ack_cross_attempt.payload.decision is k.TxDecisionStatus.SEALED_REJECTED
    assert ack_cross_attempt.reason is not None and ack_cross_attempt.reason.code == "cas_conflict"

    # First ack_release_due commits
    ack1 = worker_entry._handle_terminal_attempt(
        ctx,
        _envelope(
            ctx,
            iso.OperationKind.COMMIT_TERMINAL_ATTEMPT,
            iso.CommitTerminalAttemptRequestPayload(
                mode="ack_release_due",
                task_id=k.TaskId("000000000007"),
                attempt_id=aid,
                fencing_token=ft,
                acquisition_id=k.AcquisitionId("acq-sup"),
                transition_digest=k.Digest("5" * 64),
                release_due_effect_id=eff_id,
            ),
            "ack-1",
        ),
        _budget(),
    )
    assert ack1.payload.decision is k.TxDecisionStatus.COMMITTED
    assert ack1.payload.release_due_acked is True

    # RT #10: Second ack_release_due with release_due_effect_id is idempotent even though release is gone
    ack2 = worker_entry._handle_terminal_attempt(
        ctx,
        _envelope(
            ctx,
            iso.OperationKind.COMMIT_TERMINAL_ATTEMPT,
            iso.CommitTerminalAttemptRequestPayload(
                mode="ack_release_due",
                task_id=k.TaskId("000000000007"),
                attempt_id=aid,
                fencing_token=ft,
                acquisition_id=k.AcquisitionId("acq-sup"),
                transition_digest=k.Digest("6" * 64),
                release_due_effect_id=eff_id,
            ),
            "ack-2",
        ),
        _budget(),
    )
    assert ack2.effect_status is k.EffectStatus.COMMITTED
    assert ack2.payload.decision is k.TxDecisionStatus.COMMITTED
    assert ack2.payload.release_due_acked is True

    # Post-ack cross-attempt replay MUST still be rejected (Batch 4 #1)
    ack_cross_post = worker_entry._handle_terminal_attempt(
        ctx,
        _envelope(
            ctx,
            iso.OperationKind.COMMIT_TERMINAL_ATTEMPT,
            iso.CommitTerminalAttemptRequestPayload(
                mode="ack_release_due",
                task_id=k.TaskId("000000000007"),
                attempt_id=wrong_aid,
                fencing_token=k.FencingToken(ft.value + 99),
                acquisition_id=k.AcquisitionId("acq-other"),
                transition_digest=k.Digest("c" * 64),
                release_due_effect_id=eff_id,
            ),
            "ack-cross-attempt-post",
        ),
        _budget(),
    )
    assert ack_cross_post.effect_status is k.EffectStatus.PROVEN_NO_EFFECT
    assert ack_cross_post.payload.decision is k.TxDecisionStatus.SEALED_REJECTED
    assert ack_cross_post.reason is not None and ack_cross_post.reason.code == "cas_conflict"

    # Without release_due_effect_id when already acked, returns SEALED_REJECTED
    ack_no_id = worker_entry._handle_terminal_attempt(
        ctx,
        _envelope(
            ctx,
            iso.OperationKind.COMMIT_TERMINAL_ATTEMPT,
            iso.CommitTerminalAttemptRequestPayload(
                mode="ack_release_due",
                task_id=k.TaskId("000000000007"),
                attempt_id=aid,
                fencing_token=ft,
                acquisition_id=k.AcquisitionId("acq-sup"),
                transition_digest=k.Digest("7" * 64),
            ),
            "ack-no-id",
        ),
        _budget(),
    )
    assert ack_no_id.payload.decision is k.TxDecisionStatus.SEALED_REJECTED
    assert ack_no_id.payload.release_due_acked is False

    # RT #14: ObserveAttempt after ack_release_due still reports unconsumed_closed & archive proof
    obs2 = worker_entry._handle_observe_scope(
        ctx,
        _envelope(
            ctx,
            iso.OperationKind.OBSERVE_SCOPE_STATE,
            iso.ObserveScopeStateRequestPayload(
                scope_kind="attempt",
                task_id=k.TaskId("000000000007"),
                attempt_id=aid,
            ),
            "obs-sup-2",
        ),
        _budget(),
    )
    entries = obs2.payload.summary_entries
    assert entries.get("shared_settled") == "true"
    assert entries.get("shared_proof_kind") == "unconsumed_closed"
    assert entries.get("launch_consumed") == "false"
    assert "shared_proof_ref" in entries
    assert "shared_proof_digest" in entries


# ---------------------------------------------------------------------------
# RT #11: Durable local_eligibility_path + PEER_LOCAL deferral & tail probe
# ---------------------------------------------------------------------------


def _seed_cleanup_obligation(
    store: p.ProjectStore,
    cli: k.VerifiedActor,
    *,
    obl_id: str,
    task_id: str,
    required_machines: tuple[str, ...],
    acknowledgements: dict[str, dict[str, object]] | None = None,
    state: str = "PENDING",
    wait_scope: k.WaitScope | None = None,
    idle_blocking: bool = True,
    due_at: datetime = _T0,
) -> k.OperationId:
    tid = k.TaskId(task_id)
    _submit_task(store, cli, task_id, lane=k.Lane.CPU, gpus=0, cpus=1)
    store.cancel_task(tid, terminate_running=False, actor=cli, updated_at=_T0)
    prep_actor = (
        k.VerifiedActor.for_principal(k.PrincipalKind.CLI, machine_name=k.MachineName(required_machines[0]))
        if required_machines
        else cli
    )
    prep = store.prepare_task_cleanup(
        p.CleanupPrepareRequest(
            task_id=tid,
            participating_machines=tuple(k.MachineName(m) for m in required_machines),
            expected_attempt_ids_by_machine={},
            due_at=due_at,
        ),
        actor=prep_actor,
        updated_at=_T0,
    )
    oid = prep.obligation_id
    if state != "PENDING" or wait_scope is not None or acknowledgements is not None:
        item = store.reader.read_obligation_item(oid, ensure_durable=True)
        assert item is not None
        store.commit_obligation_step(
            p.CommitObligationStepRequest(
                expected_key=item.key,
                tx_id=k.TxId(f"tx-seed-{obl_id}"),
                next_state=state,  # type: ignore[arg-type]
                next_phase="awaiting_acks",
                next_cursor=dict(item.cursor),
                next_due_at=k.format_utc_seconds(due_at),
                retry_count=0,
                payload_updates=None if acknowledgements is None else {"acknowledgements": acknowledgements},
                idle_blocking=idle_blocking,
                wait_scope=wait_scope,
                updated_at=_T0,
            ),
            actor=cli,
        )
    return oid


def test_rt11_worker_supplies_durable_eligibility_and_avoids_peer_starvation(tmp_path: Path) -> None:
    store, cli = _init_project(tmp_path, _M1, _M2)
    rt_root = tmp_path / "rt-m1"
    ctx = _call_ctx(store, _M1, runtime_root=rt_root)

    # Obl 1: needs M2 only (M1 already acked) -> WAITING/PEER_LOCAL
    oid_peer = _seed_cleanup_obligation(
        store,
        cli,
        obl_id="obl-peer-only",
        task_id="000000000008",
        required_machines=("box2",),
        state="WAITING",
        wait_scope=k.WaitScope.PEER_LOCAL,
        idle_blocking=False,
        due_at=_T0 - timedelta(seconds=10),
    )
    peer_item = store.reader.read_obligation_item(oid_peer, ensure_durable=True)
    assert peer_item is not None
    if "box1" in peer_item.payload.get("required_machines", ()):
        acks = dict(peer_item.payload.get("acknowledgements", {}))
        acks["box1"] = {
            "proof_kind": "verified_no_local_residue",
            "receipt_id": "rcpt-m1",
            "receipt_digest": "a" * 64,
            "verified_attempt_ids": [],
            "acknowledged_at": k.format_utc_seconds(_T0),
        }
        store.commit_obligation_step(
            p.CommitObligationStepRequest(
                expected_key=peer_item.key,
                tx_id=k.TxId("tx-ack-m1-peer"),
                next_state="WAITING",
                next_phase="awaiting_acks",
                next_cursor=dict(peer_item.cursor),
                next_due_at=k.format_utc_seconds(_T0 - timedelta(seconds=10)),
                retry_count=0,
                idle_blocking=False,
                wait_scope=k.WaitScope.PEER_LOCAL,
                payload_updates={"acknowledgements": acks},
                updated_at=_T0,
            ),
            actor=cli,
        )
    # Obl 2: needs local M1 (PENDING, newer)
    oid_local = _seed_cleanup_obligation(
        store,
        cli,
        obl_id="obl-local-m1",
        task_id="000000000009",
        required_machines=("box1",),
        state="PENDING",
        idle_blocking=True,
        due_at=_T0 - timedelta(seconds=5),
    )

    # Step 1 via worker handler: selects oid_peer, gets WAITING/PEER_LOCAL, persists deferral
    step1 = worker_entry._handle_advance_obligation(
        ctx,
        _envelope(
            ctx,
            iso.OperationKind.ADVANCE_OBLIGATION_STEP,
            iso.AdvanceObligationStepRequestPayload(
                obligation_id=None,
                obligation_kind=None,
                generation=None,
                phase=None,
            ),
            "obl-1",
        ),
        _budget(),
    )
    assert step1.payload.obligation_id == oid_peer
    assert step1.payload.wait_scope is WaitScope.PEER_LOCAL
    assert step1.payload.more is True
    assert step1.payload.idle_blocking is True

    elig_file = rt_root / "maintenance-cursors" / "outbox-eligibility-proj-r2-glue.json"
    assert elig_file.is_file()

    # Step 2 via worker handler: skips deferred oid_peer and selects oid_local!
    step2 = worker_entry._handle_advance_obligation(
        ctx,
        _envelope(
            ctx,
            iso.OperationKind.ADVANCE_OBLIGATION_STEP,
            iso.AdvanceObligationStepRequestPayload(
                obligation_id=None,
                obligation_kind=None,
                generation=None,
                phase=None,
            ),
            "obl-2",
        ),
        _budget(),
    )
    assert step2.payload.obligation_id == oid_local
    assert step2.payload.local_cleanup_intent is not None
    assert step2.payload.local_cleanup_intent.required_local_machine == _M1


def test_rt11_probe_tail_distinguishes_peer_only_vs_locally_actionable_peer_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, cli = _init_project(tmp_path, _M1, _M2)
    rt_root = tmp_path / "rt-m1"
    elig_path = rt_root / "maintenance-cursors" / "outbox-eligibility-proj-r2-glue.json"

    # RunnerContext now accepts PosixPath directly without explicit LocalEligibilityStore workaround.
    rctx = RunnerContext(
        project_id=k.ProjectId("proj-r2-glue"),
        layout=store.layout,
        local_machine_name=_M1,
        store=store,
        reader=store.reader,
        now_utc=lambda: _T0,
        local_eligibility_path=elig_path,
        locks=store.locks.hierarchy,
    )

    # Peer-only WAITING/PEER_LOCAL cleanup slot (M1 already acked) -> non-blocking for M1.
    _seed_cleanup_obligation(
        store,
        cli,
        obl_id="obl-1",
        task_id="000000000010",
        required_machines=("box2",),
        acknowledgements={"box1": {"acknowledged_at": _T0.isoformat().replace("+00:00", "Z"), "removed": []}},
        state="WAITING",
        wait_scope=k.WaitScope.PEER_LOCAL,
        idle_blocking=False,
        due_at=_T0 + timedelta(seconds=15),
    )
    proof_peer_only = ObligationRunner().probe_outbox_tail(rctx)
    assert proof_peer_only.idle_blocking is False
    assert proof_peer_only.more is False

    # Already-acknowledged local machine -> still non-blocking for M1.
    _seed_cleanup_obligation(
        store,
        cli,
        obl_id="obl-ack",
        task_id="000000000019",
        required_machines=("box1", "box2"),
        acknowledgements={"box1": {"acknowledged_at": _T0.isoformat().replace("+00:00", "Z"), "removed": []}},
        state="WAITING",
        wait_scope=k.WaitScope.PEER_LOCAL,
        idle_blocking=False,
        due_at=_T0 + timedelta(seconds=15),
    )
    proof_acked = ObligationRunner().probe_outbox_tail(rctx)
    assert proof_acked.idle_blocking is False

    # Locally actionable WAITING/PEER_LOCAL cleanup slot awaiting M1 -> blocking!
    _seed_cleanup_obligation(
        store,
        cli,
        obl_id="obl-2",
        task_id="000000000011",
        required_machines=("box1", "box2"),
        state="WAITING",
        wait_scope=k.WaitScope.PEER_LOCAL,
        idle_blocking=False,
        due_at=_T0 + timedelta(seconds=15),
    )
    report = ObligationRunner().advance_step(rctx, _budget(), actor=cli)
    assert report.tail_proof.more is False
    assert report.tail_proof.idle_blocking is True
    assert report.wait_scope is WaitScope.RETRY_BACKOFF

    # Unreadable/missing item record fails closed (blocking), never silently False.
    orig_read_item = store._obligation_store._read_item_unlocked
    monkeypatch.setattr(store._obligation_store, "_read_item_unlocked", lambda *_a, **_kw: None)
    proof_missing = ObligationRunner().probe_outbox_tail(rctx)
    assert proof_missing.idle_blocking is True
    monkeypatch.setattr(store._obligation_store, "_read_item_unlocked", orig_read_item)


def test_rt11_confirm_outbox_tail_supports_indexed_outbox(tmp_path: Path) -> None:
    store, cli = _init_project(tmp_path, _M1, _M2)
    # Seed enough peer-only WAITING/PEER_LOCAL obligations to exercise indexed outbox traversal.
    # Force inline limit down to 0 so even 1 page uses pages_index_ref (non-inline path).
    import qqtools.plugins.qexp.project.obligations as obl_mod

    orig_limit = obl_mod.OBLIGATION_OUTBOX_INLINE_MAX_PAGES
    try:
        obl_mod.OBLIGATION_OUTBOX_INLINE_MAX_PAGES = 0  # type: ignore[misc]
        _seed_cleanup_obligation(
            store,
            cli,
            obl_id="obl-idx-peer",
            task_id="000000000020",
            required_machines=("box2",),
            acknowledgements={"box1": {"acknowledged_at": _T0.isoformat().replace("+00:00", "Z"), "removed": []}},
            state="WAITING",
            wait_scope=k.WaitScope.PEER_LOCAL,
            idle_blocking=False,
            due_at=_T0 + timedelta(seconds=15),
        )
        outbox = store.reader.read_obligation_outbox(ensure_durable=False)
        assert outbox.pages == () and outbox.pages_index_ref is not None
        peer_proof = store.confirm_outbox_tail(
            now_utc=_T0,
            checked_slot=None,
            local_machine_name=_M1,
        )
        assert peer_proof.idle_blocking is False

        _seed_cleanup_obligation(
            store,
            cli,
            obl_id="obl-idx-local",
            task_id="000000000021",
            required_machines=("box1", "box2"),
            state="WAITING",
            wait_scope=k.WaitScope.PEER_LOCAL,
            idle_blocking=False,
            due_at=_T0 + timedelta(seconds=15),
        )
        local_proof = store.confirm_outbox_tail(
            now_utc=_T0,
            checked_slot=None,
            local_machine_name=_M1,
        )
        assert local_proof.idle_blocking is True
        assert local_proof.more is False
        assert local_proof.active_slot_count == 2
    finally:
        obl_mod.OBLIGATION_OUTBOX_INLINE_MAX_PAGES = orig_limit  # type: ignore[misc]


# ---------------------------------------------------------------------------
# RT #17: Distinct candidate-group vs Gather-target-group GPU usage
# ---------------------------------------------------------------------------


def test_rt17_gather_competitor_uses_distinct_candidate_and_gather_group_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, cli = _init_project(tmp_path, _M1)
    ctx = _call_ctx(store, _M1, runtime_root=tmp_path / "rt")

    create_group(
        store.layout.shared_root,
        k.GroupName("grp-a"),
        workers={
            _M1.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=2, state_epoch=1)
        },
        actor=cli,
        store=store,
    )
    create_group(
        store.layout.shared_root,
        k.GroupName("grp-b"),
        workers={
            _M1.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=1, state_epoch=1)
        },
        actor=cli,
        store=store,
    )
    # Group A has 1 running GPU task; Group A's 2-GPU gather target is armed; Group B has 0 usage & 1-GPU competitor.
    _submit_task(store, cli, "000000000012", lane=k.Lane.GPU, gpus=1, cpus=1, group_name="grp-a")
    _submit_task(store, cli, "000000000013", lane=k.Lane.GPU, gpus=2, cpus=1, group_name="grp-a")
    _submit_task(store, cli, "000000000014", lane=k.Lane.GPU, gpus=1, cpus=1, group_name="grp-b")

    # Claim 000000000012 on GPU 0 so group_gpu_usage["grp-a"] == 1
    _publish_snapshot(ctx, usable_gpus=4, free_gpus=4, usable_cpus=4, free_cpus=4, seq=1)
    run_claim = worker_entry._handle_commit_claim(
        ctx,
        _envelope(
            ctx,
            iso.OperationKind.COMMIT_CLAIM,
            iso.CommitClaimRequestPayload(
                task_id=k.TaskId("000000000012"),
                acquisition_id=k.AcquisitionId("acq-a-run"),
                machine_name=_M1,
                lane="gpu",
                expected_task_rev=k.ExpectedRevision(k.Revision(1)),
                claim_digest=k.Digest("e" * 64),
                gpu_ids=(0,),
                cpu_count=0,
            ),
            "claim-a-run",
        ),
        _budget(),
    )
    assert run_claim.payload.decision is k.TxDecisionStatus.COMMITTED
    # Arm gather on 000000000013 (requires 2 GPUs, group grp-a)
    store.arm_gather(
        ArmGatherRequest(
            machine_name=_M1,
            task_id=k.TaskId("000000000013"),
            gather_id=k.GatherId("g-1"),
        ),
        actor=cli,
    )
    # Now 3 GPUs free (1, 2, 3), 1 GPU (0) reserved by 000000000012
    _publish_snapshot(ctx, usable_gpus=4, free_gpus=3, usable_cpus=4, free_cpus=4, seq=2)

    # Competitor 000000000014 in grp-b (usage=0, limit=1): verify worker forwards distinct
    # candidate group_gpu_usage (0) vs gather_target_group_gpu_usage (1) & gather_target_group_name ("grp-a").
    captured_reqs: list[p.CommitClaimRequest] = []
    orig_commit_claim = store.commit_claim

    def _capture_commit_claim(req: p.CommitClaimRequest, **kwargs: object) -> object:
        captured_reqs.append(req)
        return orig_commit_claim(req, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(store, "commit_claim", _capture_commit_claim)
    comp_claim = worker_entry._handle_commit_claim(
        ctx,
        _envelope(
            ctx,
            iso.OperationKind.COMMIT_CLAIM,
            iso.CommitClaimRequestPayload(
                task_id=k.TaskId("000000000014"),
                acquisition_id=k.AcquisitionId("acq-b-comp"),
                machine_name=_M1,
                lane="gpu",
                expected_task_rev=k.ExpectedRevision(k.Revision(1)),
                claim_digest=k.Digest("f" * 64),
                gpu_ids=(1,),
                cpu_count=0,
            ),
            "claim-b-comp",
        ),
        _budget(),
    )
    assert comp_claim.payload.decision is k.TxDecisionStatus.COMMITTED
    assert len(captured_reqs) == 1
    assert captured_reqs[0].group_gpu_usage == 0
    assert captured_reqs[0].gather_target_group_name == "grp-a"
    assert captured_reqs[0].gather_target_group_gpu_usage is None
    assert captured_reqs[0].machine_view is not None
    assert captured_reqs[0].machine_view.group_gpu_usage[k.GroupName("grp-a")] == 1


def test_rt17_unknown_group_usage_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store, cli = _init_project(tmp_path, _M1)
    ctx = _call_ctx(store, _M1, runtime_root=tmp_path / "rt")
    create_group(
        store.layout.shared_root,
        k.GroupName("grp-u"),
        workers={
            _M1.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=1, state_epoch=1)
        },
        actor=cli,
        store=store,
    )
    _submit_task(store, cli, "000000000022", lane=k.Lane.GPU, gpus=1, cpus=1, group_name="grp-u")
    # Has reserved GPUs (usable=2, free=1) so _build_machine_view calls _compute_machine_group_gpu_usage.
    _publish_snapshot(ctx, usable_gpus=2, free_gpus=1, usable_cpus=4, free_cpus=4)
    monkeypatch.setattr(worker_entry, "_compute_machine_group_gpu_usage", lambda _ctx: ({}, False))

    res = worker_entry._handle_commit_claim(
        ctx,
        _envelope(
            ctx,
            iso.OperationKind.COMMIT_CLAIM,
            iso.CommitClaimRequestPayload(
                task_id=k.TaskId("000000000022"),
                acquisition_id=k.AcquisitionId("acq-u"),
                machine_name=_M1,
                lane="gpu",
                expected_task_rev=k.ExpectedRevision(k.Revision(1)),
                claim_digest=k.Digest("9" * 64),
                gpu_ids=(1,),
                cpu_count=0,
            ),
            "claim-u",
        ),
        _budget(),
    )
    assert res.effect_status is k.EffectStatus.PROVEN_NO_EFFECT
    assert res.payload.decision is k.TxDecisionStatus.SEALED_REJECTED
    assert res.reason is not None and res.reason.code == "group_usage_unknown"

    # (a) Missing machine_view=None on grouped GPU claim with limit also fails closed (Batch 4 #5)
    monkeypatch.setattr(worker_entry, "_build_machine_view", lambda _ctx: None)
    res_none = worker_entry._handle_commit_claim(
        ctx,
        _envelope(
            ctx,
            iso.OperationKind.COMMIT_CLAIM,
            iso.CommitClaimRequestPayload(
                task_id=k.TaskId("000000000022"),
                acquisition_id=k.AcquisitionId("acq-u-none"),
                machine_name=_M1,
                lane="gpu",
                expected_task_rev=k.ExpectedRevision(k.Revision(1)),
                claim_digest=k.Digest("a" * 64),
                gpu_ids=(1,),
                cpu_count=0,
            ),
            "claim-u-none",
        ),
        _budget(),
    )
    assert res_none.effect_status is k.EffectStatus.PROVEN_NO_EFFECT
    assert res_none.payload.decision is k.TxDecisionStatus.SEALED_REJECTED
    assert res_none.reason is not None and res_none.reason.code == "group_usage_unknown"

    # (b) Already-committed tx replay succeeds even if group_usage_known later becomes False
    monkeypatch.undo()
    monkeypatch.setattr(worker_entry, "_compute_machine_group_gpu_usage", lambda _ctx: ({}, True))
    ok_env = _envelope(
        ctx,
        iso.OperationKind.COMMIT_CLAIM,
        iso.CommitClaimRequestPayload(
            task_id=k.TaskId("000000000022"),
            acquisition_id=k.AcquisitionId("acq-u-ok"),
            machine_name=_M1,
            lane="gpu",
            expected_task_rev=k.ExpectedRevision(k.Revision(1)),
            claim_digest=k.Digest("b" * 64),
            gpu_ids=(1,),
            cpu_count=0,
        ),
        "claim-u-ok",
    )
    res_ok = worker_entry._handle_commit_claim(ctx, ok_env, _budget())
    assert res_ok.effect_status is k.EffectStatus.COMMITTED
    assert res_ok.payload.decision is k.TxDecisionStatus.COMMITTED

    monkeypatch.setattr(worker_entry, "_compute_machine_group_gpu_usage", lambda _ctx: ({}, False))
    res_replay = worker_entry._handle_commit_claim(ctx, ok_env, _budget())
    assert res_replay.effect_status is k.EffectStatus.COMMITTED
    assert res_replay.payload.decision is k.TxDecisionStatus.COMMITTED


# ---------------------------------------------------------------------------
# RT #21: Forward verified signal to CommitTerminalRequest
# ---------------------------------------------------------------------------


def test_rt21_commit_terminal_forwards_signal(tmp_path: Path) -> None:
    store, cli = _init_project(tmp_path, _M1)
    ctx = _call_ctx(store, _M1, runtime_root=tmp_path / "rt")
    _publish_snapshot(ctx, usable_gpus=1, free_gpus=1, usable_cpus=4, free_cpus=4)
    _submit_task(store, cli, "000000000015", lane=k.Lane.CPU, gpus=0, cpus=1)

    aid, ft = _claim_and_auth_cpu(ctx, "000000000015", tag="sig")

    term_res = worker_entry._handle_terminal_attempt(
        ctx,
        _envelope(
            ctx,
            iso.OperationKind.COMMIT_TERMINAL_ATTEMPT,
            iso.CommitTerminalAttemptRequestPayload(
                mode="active_terminal",
                task_id=k.TaskId("000000000015"),
                attempt_id=aid,
                fencing_token=ft,
                transition_digest=k.Digest("8" * 64),
                exit_code=-15,
                signal=15,
                terminal_status="failed",
                terminated_at=_T0.isoformat().replace("+00:00", "Z"),
            ),
            "term-sig",
        ),
        _budget(),
    )
    assert term_res.payload.decision is k.TxDecisionStatus.COMMITTED
    term_rec = store.reader.find_terminal_decision_for_attempt(k.TaskId("000000000015"), aid, ensure_durable=True)
    assert term_rec is not None
    archive_ref = term_rec.summary.get("archive_attempt_ref")
    assert isinstance(archive_ref, str)
    archived = ctx.durable.read_json_limited(
        store.layout.shared_root / archive_ref,
        max_bytes=65_536,
        record_type="attempt_archive",
    )
    assert archived.get("signal") == 15
    assert archived.get("exit_code") == -15


def test_rt21_commit_terminal_historical_forwards_signal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store, _ = _init_project(tmp_path, _M1)
    ctx = _call_ctx(store, _M1, runtime_root=tmp_path / "rt")
    captured: list[p.CommitHistoricalTerminalRequest] = []

    def _capture(req: p.CommitHistoricalTerminalRequest, **_kwargs: object) -> object:
        captured.append(req)
        from types import SimpleNamespace

        return SimpleNamespace(status="committed", task=None, reason=None)

    monkeypatch.setattr(store, "commit_historical_terminal", _capture)
    term_res = worker_entry._handle_terminal_attempt(
        ctx,
        _envelope(
            ctx,
            iso.OperationKind.COMMIT_TERMINAL_ATTEMPT,
            iso.CommitTerminalAttemptRequestPayload(
                mode="historical_terminal",
                task_id=k.TaskId("000000000023"),
                attempt_id=k.AttemptId(k.TaskId("000000000023"), 1),
                fencing_token=k.FencingToken(1),
                transition_digest=k.Digest("7" * 64),
                exit_code=-9,
                signal=9,
                terminal_status="failed",
                terminated_at=_T0.isoformat().replace("+00:00", "Z"),
            ),
            "term-hsig",
        ),
        _budget(),
    )
    assert term_res.payload.decision is k.TxDecisionStatus.COMMITTED
    assert len(captured) == 1
    assert captured[0].signal == 9
    assert captured[0].exit_code == -9


# ---------------------------------------------------------------------------
# Batch 4 R2 final sign-off regressions
# ---------------------------------------------------------------------------


def test_b4_r2_drain_status_and_missing_conflict_forward_local_machine_name(tmp_path: Path) -> None:
    store, cli = _init_project(tmp_path, _M1, _M2)
    ctx_m1 = _call_ctx(store, _M1, runtime_root=tmp_path / "rt1")
    ctx_m2 = _call_ctx(store, _M2, runtime_root=tmp_path / "rt2")

    # Seed a WAITING/PEER_LOCAL obligation that requires cleanup on box1 only (box2 already acked).
    _seed_cleanup_obligation(
        store,
        cli,
        obl_id="obl-b4-local",
        task_id="000000000031",
        required_machines=("box1",),
        acknowledgements={"box2": {"acknowledged_at": _T0.isoformat().replace("+00:00", "Z"), "removed": []}},
        state="WAITING",
        wait_scope=k.WaitScope.PEER_LOCAL,
        idle_blocking=False,
        due_at=_T0 + timedelta(seconds=15),
    )

    # drain_status on box1 must report non-quiescent / idle_blocking=true.
    drain_m1 = worker_entry._handle_observe_scope(
        ctx_m1,
        _envelope(
            ctx_m1,
            iso.OperationKind.OBSERVE_SCOPE_STATE,
            iso.ObserveScopeStateRequestPayload(scope_kind="drain_status"),
            "drain-m1",
        ),
        _budget(),
    )
    assert drain_m1.payload.quiescent is False
    assert drain_m1.payload.has_demand is True
    assert drain_m1.payload.summary_entries["idle_blocking"] == "true"

    # drain_status on box2 (no local cleanup required) may report quiescent.
    drain_m2 = worker_entry._handle_observe_scope(
        ctx_m2,
        _envelope(
            ctx_m2,
            iso.OperationKind.OBSERVE_SCOPE_STATE,
            iso.ObserveScopeStateRequestPayload(scope_kind="drain_status"),
            "drain-m2",
        ),
        _budget(),
    )
    assert drain_m2.payload.quiescent is True
    assert drain_m2.payload.summary_entries["idle_blocking"] == "false"

    # Missing-obligation conflict on box1 must report idle_blocking=True.
    conflict_m1 = worker_entry._handle_advance_obligation(
        ctx_m1,
        _envelope(
            ctx_m1,
            iso.OperationKind.ADVANCE_OBLIGATION_STEP,
            iso.AdvanceObligationStepRequestPayload(
                obligation_id=k.OperationId("obl-does-not-exist"),
                obligation_kind="cleanup",
                generation=None,
                phase=None,
            ),
            "adv-miss-m1",
        ),
        _budget(),
    )
    assert conflict_m1.effect_status is k.EffectStatus.PROVEN_NO_EFFECT
    assert conflict_m1.reason == p.project_reason(p.ProjectReasonCode.OBLIGATION_CONFLICT)
    assert conflict_m1.payload.idle_blocking is True

    # Same missing-obligation conflict on box2 must report idle_blocking=False.
    conflict_m2 = worker_entry._handle_advance_obligation(
        ctx_m2,
        _envelope(
            ctx_m2,
            iso.OperationKind.ADVANCE_OBLIGATION_STEP,
            iso.AdvanceObligationStepRequestPayload(
                obligation_id=k.OperationId("obl-does-not-exist"),
                obligation_kind="cleanup",
                generation=None,
                phase=None,
            ),
            "adv-miss-m2",
        ),
        _budget(),
    )
    assert conflict_m2.effect_status is k.EffectStatus.PROVEN_NO_EFFECT
    assert conflict_m2.payload.idle_blocking is False


def test_b4_r2_advance_obligation_recovers_gather_slot_from_empty_outbox(tmp_path: Path) -> None:
    store, cli = _init_project(tmp_path, _M1)
    ctx = _call_ctx(store, _M1, runtime_root=tmp_path / "rt")
    _submit_task(store, cli, "000000000030", lane=k.Lane.GPU, gpus=2, cpus=1)

    def _crash_after_arming(stage: str) -> None:
        if stage == "after_arming":
            raise RuntimeError("simulated crash after ARMING")

    with pytest.raises(RuntimeError, match="simulated crash after ARMING"):
        store._services().gather_store.arm_gather(
            ArmGatherRequest(
                machine_name=_M1,
                task_id=k.TaskId("000000000030"),
                gather_id=k.GatherId("g-rec-1"),
            ),
            actor=cli,
            failpoint=_crash_after_arming,
        )
    # Cancel the task while the slot is crashed in ARMING so recovery rolls it back to IDLE.
    store.cancel_task(k.TaskId("000000000030"), terminate_running=False, actor=cli, updated_at=_T0)
    assert store.reader.read_gather_slot(_M1, ensure_durable=True).phase == "ARMING"

    # Confirm the outbox is empty.
    outbox = store.reader.read_obligation_outbox(ensure_durable=True)
    assert outbox.pages == () and outbox.pages_index_ref is None

    # Mismatched gather_maintenance_task_id must NOT recover/modify the slot.
    miss = worker_entry._handle_advance_obligation(
        ctx,
        _envelope(
            ctx,
            iso.OperationKind.ADVANCE_OBLIGATION_STEP,
            iso.AdvanceObligationStepRequestPayload(
                obligation_id=None,
                obligation_kind=None,
                generation=None,
                phase=None,
                gather_maintenance_task_id="000000000099",
            ),
            "adv-gth-miss",
        ),
        _budget(),
    )
    assert miss.reason is None
    assert miss.payload.progress_scope is k.ProgressScope.OUTBOX_DRAINED
    assert store.reader.read_gather_slot(_M1, ensure_durable=True).phase == "ARMING"

    # Matching gather_maintenance_task_id must reconcile the slot to IDLE from an empty outbox.
    hit = worker_entry._handle_advance_obligation(
        ctx,
        _envelope(
            ctx,
            iso.OperationKind.ADVANCE_OBLIGATION_STEP,
            iso.AdvanceObligationStepRequestPayload(
                obligation_id=None,
                obligation_kind=None,
                generation=None,
                phase=None,
                gather_maintenance_task_id="000000000030",
            ),
            "adv-gth-hit",
        ),
        _budget(),
    )
    assert hit.effect_status is k.EffectStatus.COMMITTED
    assert hit.payload.progress_scope is k.ProgressScope.OBLIGATION_COMPLETE
    assert hit.reason == k.ReasonRef("projections", "gather_recovery_rolled_back_to_idle")
    assert store.reader.read_gather_slot(_M1, ensure_durable=True).phase == "IDLE"


def test_b6_attempt_summary_entries_emits_next_attempt_number(tmp_path: Path) -> None:
    """Batch 6: _attempt_summary_entries emits authoritative next_attempt_number when task exists."""
    store, cli = _init_project(tmp_path, _M1)
    ctx = _call_ctx(store, _M1, runtime_root=tmp_path / "rt")
    tid = k.TaskId("000000000031")
    _submit_task(store, cli, tid.value, lane=k.Lane.CPU, gpus=0, cpus=1)
    entries = worker_entry._attempt_summary_entries(
        ctx,
        iso.ObserveScopeStateRequestPayload("attempt", task_id=tid),
    )
    assert entries["next_attempt_number"] == "1"


def test_b4_r4_active_structurally_infeasible_gather_recovers_from_empty_outbox(tmp_path: Path) -> None:
    """Batch 4 R4: ACTIVE Gather target requiring more GPUs than structural capacity recovers to IDLE."""
    store, cli = _init_project(tmp_path, _M1)
    ctx = _call_ctx(store, _M1, runtime_root=tmp_path / "rt")
    tid = k.TaskId("000000000032")
    _submit_task(store, cli, tid.value, lane=k.Lane.GPU, gpus=2, cpus=1)

    # Machine has 2 visible GPUs when arming the Gather slot to ACTIVE.
    _publish_snapshot(ctx, usable_gpus=2, free_gpus=2, usable_cpus=4, free_cpus=4, seq=1)
    store._services().gather_store.arm_gather(
        ArmGatherRequest(
            machine_name=_M1,
            task_id=tid,
            gather_id=k.GatherId("g-rec-infeasible"),
        ),
        actor=cli,
    )
    assert store.reader.read_gather_slot(_M1, ensure_durable=True).phase == "ACTIVE"

    # Drop structural capacity to 1 visible GPU so the ACTIVE 2-GPU target is permanently infeasible.
    _publish_snapshot(ctx, usable_gpus=1, free_gpus=1, usable_cpus=4, free_cpus=4, seq=2)
    outbox = store.reader.read_obligation_outbox(ensure_durable=True)
    assert outbox.pages == () and outbox.pages_index_ref is None

    # If budget is exhausted before fenced reconciliation runs, worker must report BUDGET_EXHAUSTED
    # with more=True and leave the ACTIVE slot untouched.
    exhausted_budget = k.WorkBudget(k.WorkBudgetPolicy(operations_limit=1), clock_ns=time.monotonic_ns)
    res = exhausted_budget.reserve(max_operations=1, allow_first_overrun=False)
    assert res is not None
    res.commit(actual_operations=1)
    zero_reason, zero_exhausted = worker_entry._maybe_reconcile_gather_maintenance(
        ctx,
        exhausted_budget,
        target_task_id=tid.value,
    )
    assert zero_reason is None
    assert zero_exhausted is True
    assert store.reader.read_gather_slot(_M1, ensure_durable=True).phase == "ACTIVE"

    exhausted_resp = worker_entry._handle_advance_obligation(
        ctx,
        _envelope(
            ctx,
            iso.OperationKind.ADVANCE_OBLIGATION_STEP,
            iso.AdvanceObligationStepRequestPayload(
                obligation_id=None,
                obligation_kind=None,
                generation=None,
                phase=None,
                gather_maintenance_task_id=tid.value,
            ),
            "adv-gth-infeasible-exhausted",
        ),
        exhausted_budget,
    )
    assert exhausted_resp.effect_status is k.EffectStatus.PROVEN_NO_EFFECT
    assert exhausted_resp.payload.wait_scope is k.WaitScope.BUDGET_EXHAUSTED
    assert exhausted_resp.payload.more is True
    assert store.reader.read_gather_slot(_M1, ensure_durable=True).phase == "ACTIVE"

    # With budget available, reconciliation passes machine_view and releases the ACTIVE slot to IDLE.
    hit = worker_entry._handle_advance_obligation(
        ctx,
        _envelope(
            ctx,
            iso.OperationKind.ADVANCE_OBLIGATION_STEP,
            iso.AdvanceObligationStepRequestPayload(
                obligation_id=None,
                obligation_kind=None,
                generation=None,
                phase=None,
                gather_maintenance_task_id=tid.value,
            ),
            "adv-gth-infeasible-hit",
        ),
        _budget(),
    )
    assert hit.effect_status is k.EffectStatus.COMMITTED
    assert hit.payload.progress_scope is k.ProgressScope.OBLIGATION_COMPLETE
    assert hit.reason == k.ReasonRef("projections", "gather_recovery_released_to_idle")
    assert store.reader.read_gather_slot(_M1, ensure_durable=True).phase == "IDLE"


def test_late_real_cleanup_ack_after_offline_waiver_retires_cleanly_in_worker(tmp_path: Path) -> None:
    """H2 end-to-end: reconnecting peer submitting a real cleanup ACK after offline waiver settles cleanly."""
    from qqtools.plugins.qexp.app.commands import admin_ops

    res = setup_lifecycle.init_project(tmp_path / "shared", project_id="proj-r2-glue")
    durable = s.DurableStore()
    forwarder = worker_entry._ForwardingSink()
    store = p.ProjectStore(res.shared_root, storage=durable, projection_sink=forwarder)
    cli_m2 = k.VerifiedActor.for_principal(k.PrincipalKind.CLI, machine_name=_M2)
    forwarder.attach(ProjectionSinkImpl(store, default_actor=cli_m2, storage=durable, locks=store.locks))
    t_past = _T0 - timedelta(hours=2)
    store.register_machine(
        p.RegisterMachineRequest(
            machine_name=_M1,
            runtime_id=k.RuntimeId("1" * 64),
            shared_root=res.shared_root,
            host_id=k.HostId("host-1"),
            registration_generation=k.Incarnation("gen-1"),
            lease_ttl_seconds=60.0,
            now_utc=t_past,
        ),
        actor=cli_m2,
    )
    store.register_machine(
        p.RegisterMachineRequest(
            machine_name=_M2,
            runtime_id=k.RuntimeId("2" * 64),
            shared_root=res.shared_root,
            host_id=k.HostId("host-2"),
            registration_generation=k.Incarnation("gen-2"),
            lease_ttl_seconds=3600.0,
            now_utc=_T0,
        ),
        actor=cli_m2,
    )
    _submit_task(store, cli_m2, "333333333333", lane=k.Lane.CPU, cpus=1)
    store.cancel_task(k.TaskId("333333333333"), terminate_running=False, actor=cli_m2, updated_at=_T0)
    admin_ops.repair_project(res.shared_root, machine_name=_M2.value, actor=cli_m2)

    prep = store.prepare_task_cleanup(
        p.CleanupPrepareRequest(task_id=k.TaskId("333333333333")),
        actor=cli_m2,
        updated_at=_T0,
    )
    clk = k.ClockObservation(
        observation_id="clk-waive-m1",
        provider=k.ClockProviderKind.CHRONY,
        observed_at=_T0,
        monotonic_observed_at=100.0,
        boot_id=_BOOT,
        lower_error_seconds=0.0,
        upper_error_seconds=0.01,
        max_drift_rate=1e-4,
        provider_margin_seconds=0.005,
    )
    store.prepare_task_cleanup(
        p.CleanupPrepareRequest(
            task_id=k.TaskId("333333333333"),
            operator_waived_offline_machine={_M1.value: "box1_offline"},
        ),
        actor=cli_m2,
        updated_at=_T0,
        reclaimer_clock=clk,
        now_monotonic=100.0,
    )
    obl_ready = store.reader.read_obligation_item(prep.obligation_id, ensure_durable=True)
    assert obl_ready is not None and obl_ready.phase == "ready_to_finalize"

    ctx_m1 = _call_ctx(store, _M1, runtime_root=tmp_path / "rt-m1", reg_gen="gen-1", runtime_digit="1")
    wire_ack = iso.LocalCleanupAckEvidence(
        proof_kind="verified_no_local_residue",
        receipt_id="rcpt-m1-late",
        receipt_digest=k.Digest("b" * 64),
        cleaned_acquisition_ids=(),
        verified_attempt_ids=(),
        completed_at=_T0.isoformat().replace("+00:00", "Z"),
    )
    ack_payload = iso.AdvanceObligationStepRequestPayload(
        obligation_id=prep.obligation_id,
        obligation_kind="task_cleanup",
        generation=obl_ready.generation,
        phase="awaiting_acks",
        completed_local_cleanup_acks=(wire_ack,),
    )

    # Stage 1: obligation is ready_to_finalize with waiver -> worker returns COMMITTED so dispatch retires pending ack.
    resp_ready = worker_entry._handle_advance_obligation(
        ctx_m1,
        _envelope(ctx_m1, iso.OperationKind.ADVANCE_OBLIGATION_STEP, ack_payload, "late-ack-ready"),
        _budget(),
    )
    assert resp_ready.effect_status is k.EffectStatus.COMMITTED
    obl_after_ready = store.reader.read_obligation_item(prep.obligation_id, ensure_durable=True)
    assert obl_after_ready is not None
    assert obl_after_ready.payload["acknowledgements"][_M1.value]["waived_reason"] == "operator_waived_offline_machine"

    # Stage 2: obligation is COMPLETED -> worker still returns COMMITTED via durable waiver check.
    drain = admin_ops.clean_project(
        res.shared_root,
        task_ids=(k.TaskId("333333333333"),),
        machine_name=_M2.value,
        prepare_only=False,
        max_steps=16,
        actor=cli_m2,
    )
    assert drain["obligations_drained"] is True
    obl_done = store.reader.read_obligation_item(prep.obligation_id, ensure_durable=True)
    assert obl_done is not None and obl_done.state == "COMPLETED"
    resp_done = worker_entry._handle_advance_obligation(
        ctx_m1,
        _envelope(ctx_m1, iso.OperationKind.ADVANCE_OBLIGATION_STEP, ack_payload, "late-ack-done"),
        _budget(),
    )
    assert resp_done.effect_status is k.EffectStatus.COMMITTED

    # Stage 3: obligation item GC'd after completion -> worker verifies durable TaskTombstone and returns COMMITTED.
    obl_dir = store.layout.obligation_item_dir(prep.obligation_id)
    for child in list(obl_dir.iterdir()):
        child.unlink()
    assert store.reader.read_obligation_item(prep.obligation_id, ensure_durable=True) is None
    resp_gcd = worker_entry._handle_advance_obligation(
        ctx_m1,
        _envelope(ctx_m1, iso.OperationKind.ADVANCE_OBLIGATION_STEP, ack_payload, "late-ack-gcd"),
        _budget(),
    )
    assert resp_gcd.effect_status is k.EffectStatus.COMMITTED
    assert resp_gcd.payload.progress_scope is k.ProgressScope.OBLIGATION_COMPLETE


def test_worker_rejects_forged_or_non_completed_terminal_waivers_and_recovers_custom_op_id(tmp_path: Path) -> None:
    """M3 + L1: worker rejects unknown/incomplete waivers and INTERVENTION/SUPERSEDED, and recovers custom op ID."""
    from qqtools.plugins.qexp.app.commands import admin_ops
    from qqtools.plugins.qexp.project.obligations import CommitObligationStepRequest

    res = setup_lifecycle.init_project(tmp_path / "shared", project_id="proj-r2-glue")
    durable = s.DurableStore()
    forwarder = worker_entry._ForwardingSink()
    store = p.ProjectStore(res.shared_root, storage=durable, projection_sink=forwarder)
    cli_m2 = k.VerifiedActor.for_principal(k.PrincipalKind.CLI, machine_name=_M2)
    forwarder.attach(ProjectionSinkImpl(store, default_actor=cli_m2, storage=durable, locks=store.locks))
    t_past = _T0 - timedelta(hours=2)
    store.register_machine(
        p.RegisterMachineRequest(
            machine_name=_M1,
            runtime_id=k.RuntimeId("1" * 64),
            shared_root=res.shared_root,
            host_id=k.HostId("host-1"),
            registration_generation=k.Incarnation("gen-1"),
            lease_ttl_seconds=60.0,
            now_utc=t_past,
        ),
        actor=cli_m2,
    )
    store.register_machine(
        p.RegisterMachineRequest(
            machine_name=_M2,
            runtime_id=k.RuntimeId("2" * 64),
            shared_root=res.shared_root,
            host_id=k.HostId("host-2"),
            registration_generation=k.Incarnation("gen-2"),
            lease_ttl_seconds=3600.0,
            now_utc=_T0,
        ),
        actor=cli_m2,
    )
    clk = k.ClockObservation(
        observation_id="clk-m3-l1",
        provider=k.ClockProviderKind.CHRONY,
        observed_at=_T0,
        monotonic_observed_at=100.0,
        boot_id=_BOOT,
        lower_error_seconds=0.0,
        upper_error_seconds=0.01,
        max_drift_rate=1e-4,
        provider_margin_seconds=0.005,
    )
    ctx_m1 = _call_ctx(store, _M1, runtime_root=tmp_path / "rt-m1", reg_gen="gen-1", runtime_digit="1")
    wire_ack = iso.LocalCleanupAckEvidence(
        proof_kind="verified_no_local_residue",
        receipt_id="rcpt-m1-neg",
        receipt_digest=k.Digest("c" * 64),
        cleaned_acquisition_ids=(),
        verified_attempt_ids=(),
        completed_at=_T0.isoformat().replace("+00:00", "Z"),
    )

    def _make_domain_ack(obl_id: k.OperationId, tid: k.TaskId, rev: k.Revision) -> pj.LocalCleanupAckEvidence:
        return pj.LocalCleanupAckEvidence.from_wire_fields(
            obligation_id=obl_id,
            task_id=tid,
            cleanup_revision=rev,
            machine_name=_M1,
            proof_kind=wire_ack.proof_kind,
            receipt_id=wire_ack.receipt_id,
            receipt_digest=wire_ack.receipt_digest,
            cleaned_acquisition_ids=wire_ack.cleaned_acquisition_ids,
            verified_attempt_ids=wire_ack.verified_attempt_ids,
            completed_at=wire_ack.completed_at,
            expected_attempt_ids=(),
        )

    # M3-a & M3-b: forged unknown waiver reason and incomplete provenance rejected by _acks_durably_persisted.
    for idx, (tid_str, bad_entry) in enumerate(
        (
            ("444444444444", {"waived": True, "waived_reason": "unknown"}),
            (
                "555555555555",
                {
                    "waived": True,
                    "waived_reason": "operator_waived_offline_machine",
                    "acknowledged_at": _T0.isoformat().replace("+00:00", "Z"),
                    "waived_by_machine": _M2.value,
                },
            ),
        )
    ):
        _submit_task(store, cli_m2, tid_str, lane=k.Lane.CPU, cpus=1)
        tid = k.TaskId(tid_str)
        store.cancel_task(tid, terminate_running=False, actor=cli_m2, updated_at=_T0)
        admin_ops.repair_project(res.shared_root, machine_name=_M2.value, actor=cli_m2)
        prep = store.prepare_task_cleanup(p.CleanupPrepareRequest(task_id=tid), actor=cli_m2, updated_at=_T0)
        obl = store.reader.read_obligation_item(prep.obligation_id, ensure_durable=True)
        assert obl is not None
        store._obligation_store.commit_obligation_step(
            CommitObligationStepRequest(
                expected_key=obl.key,
                tx_id=k.TxId(f"tx-bad-waiver-{idx}"),
                next_state="WAITING",
                next_phase="awaiting_acks",
                next_cursor=dict(obl.cursor),
                next_due_at=_T0,
                retry_count=0,
                idle_blocking=False,
                wait_scope=k.WaitScope.PEER_LOCAL,
                payload_updates={"acknowledgements": {_M1.value: bad_entry}},
                updated_at=_T0,
            ),
            actor=cli_m2,
        )
        assert (
            worker_entry._acks_durably_persisted(
                ctx_m1, prep.obligation_id, (_make_domain_ack(prep.obligation_id, tid, prep.final_task_rev),)
            )
            is False
        )

    # M3-c & M3-d: INTERVENTION and SUPERSEDED obligations with valid waiver rejected by _acks_durably_persisted.
    for idx, (tid_str, term_state) in enumerate((("666666666666", "INTERVENTION"), ("777777777777", "SUPERSEDED"))):
        _submit_task(store, cli_m2, tid_str, lane=k.Lane.CPU, cpus=1)
        tid = k.TaskId(tid_str)
        store.cancel_task(tid, terminate_running=False, actor=cli_m2, updated_at=_T0)
        admin_ops.repair_project(res.shared_root, machine_name=_M2.value, actor=cli_m2)
        prep = store.prepare_task_cleanup(
            p.CleanupPrepareRequest(
                task_id=tid,
                operator_waived_offline_machine={_M1.value: f"waived_before_{term_state}"},
            ),
            actor=cli_m2,
            updated_at=_T0,
            reclaimer_clock=clk,
            now_monotonic=100.0,
        )
        obl = store.reader.read_obligation_item(prep.obligation_id, ensure_durable=True)
        assert obl is not None
        store._obligation_store.commit_obligation_step(
            CommitObligationStepRequest(
                expected_key=obl.key,
                tx_id=k.TxId(f"tx-term-state-{idx}"),
                next_state=term_state,  # type: ignore[arg-type]
                next_phase=obl.phase,
                next_cursor=dict(obl.cursor),
                next_due_at=_T0,
                retry_count=1,
                idle_blocking=False,
                retirement_proof={"reason": term_state} if term_state == "SUPERSEDED" else None,
                updated_at=_T0,
            ),
            actor=cli_m2,
        )
        assert (
            worker_entry._acks_durably_persisted(
                ctx_m1, prep.obligation_id, (_make_domain_ack(prep.obligation_id, tid, prep.final_task_rev),)
            )
            is False
        )

    # L1: Post-GC recovery for custom obligation_id with empty verified_attempt_ids=() via retirement archive.
    custom_tid = k.TaskId("888888888888")
    custom_obl_id = k.OperationId("custom-clean-op-99")
    _submit_task(store, cli_m2, custom_tid.value, lane=k.Lane.CPU, cpus=1)
    store.cancel_task(custom_tid, terminate_running=False, actor=cli_m2, updated_at=_T0)
    admin_ops.repair_project(res.shared_root, machine_name=_M2.value, actor=cli_m2)
    store.prepare_task_cleanup(
        p.CleanupPrepareRequest(
            task_id=custom_tid,
            obligation_id=custom_obl_id,
            operator_waived_offline_machine={_M1.value: "custom_op_offline"},
        ),
        actor=cli_m2,
        updated_at=_T0,
        reclaimer_clock=clk,
        now_monotonic=100.0,
    )
    obl_custom = store.reader.read_obligation_item(custom_obl_id, ensure_durable=True)
    assert obl_custom is not None
    # Advance custom obligation to completion via runner so TaskTombstone records cleanup_obligation_id="custom-clean-op-99".
    runner_ctx = pj.RunnerContext(
        project_id=k.ProjectId("proj-r2-glue"),
        layout=store.layout,
        local_machine_name=_M2,
        store=store,
        reader=store.reader,
        now_utc=lambda: _T0,
        locks=store.locks.hierarchy,
    )
    # GC requires a completed retirement, which can follow the tombstone by several slices.
    for _ in range(16):
        obl_cur = store.reader.read_obligation_item(custom_obl_id, ensure_durable=True)
        assert obl_cur is not None
        if obl_cur.state == "COMPLETED":
            break
        setup_budget = k.WorkBudget(k.WorkBudgetPolicy(), clock_ns=lambda: 0)
        pj.ObligationRunner().advance_step(runner_ctx, setup_budget, actor=cli_m2, expected_key=obl_cur.key)
    archive = store.reader.read_retired_obligation(custom_obl_id, generation=obl_custom.generation)
    assert archive is not None and archive["state"] == "COMPLETED"
    assert archive["target_id"] == custom_tid.value
    assert store.reader.read_task_tombstone(custom_tid, ensure_durable=True) is not None
    # Simulate post-completion GC by removing obligation item files.
    for child in list(store.layout.obligation_item_dir(custom_obl_id).iterdir()):
        child.unlink()
    assert store.reader.read_obligation_item(custom_obl_id, ensure_durable=True) is None

    custom_ack_payload = iso.AdvanceObligationStepRequestPayload(
        obligation_id=custom_obl_id,
        obligation_kind="task_cleanup",
        generation=obl_custom.generation,
        phase="awaiting_acks",
        completed_local_cleanup_acks=(wire_ack,),
    )
    resp_custom = worker_entry._handle_advance_obligation(
        ctx_m1,
        _envelope(ctx_m1, iso.OperationKind.ADVANCE_OBLIGATION_STEP, custom_ack_payload, "late-ack-custom-gc"),
        _budget(),
    )
    assert resp_custom.effect_status is k.EffectStatus.COMMITTED
    assert resp_custom.payload.progress_scope is k.ProgressScope.OBLIGATION_COMPLETE

    # R3 M3-a: O(1) exact tombstone lookup via cleanup_task_id continuation (as emitted by DispatchCoordinator).
    hint_payload = iso.AdvanceObligationStepRequestPayload(
        obligation_id=custom_obl_id,
        obligation_kind="task_cleanup",
        generation=obl_custom.generation,
        phase="awaiting_acks",
        completed_local_cleanup_acks=(wire_ack,),
        outbox_continuation=s.canonical_json_bytes({"cleanup_task_id": custom_tid.value}).decode("utf-8"),
    )
    resp_hint = worker_entry._handle_advance_obligation(
        ctx_m1,
        _envelope(ctx_m1, iso.OperationKind.ADVANCE_OBLIGATION_STEP, hint_payload, "late-ack-custom-hint"),
        k.WorkBudget(
            k.WorkBudgetPolicy(operations_limit=1, items_limit=1, initial_batch_size=1),
            clock_ns=time.monotonic_ns,
        ),
    )
    assert resp_hint.effect_status is k.EffectStatus.COMMITTED

    # No hint and no attempts. Resolve through the real retirement archive, even with a tight budget.
    import os
    from unittest.mock import patch

    with patch("os.scandir", wraps=os.scandir) as scan:
        from dataclasses import replace

        def one_read(payload, label):
            return worker_entry._handle_advance_obligation(
                ctx_m1,
                _envelope(ctx_m1, iso.OperationKind.ADVANCE_OBLIGATION_STEP, payload, label),
                k.WorkBudget(
                    k.WorkBudgetPolicy(operations_limit=1, items_limit=1, initial_batch_size=1),
                    clock_ns=time.monotonic_ns,
                ),
            )

        first = one_read(custom_ack_payload, "late-archive")
        assert first.payload.wait_scope is k.WaitScope.BUDGET_EXHAUSTED
        assert first.payload.outbox_continuation == hint_payload.outbox_continuation
        late = one_read(
            replace(custom_ack_payload, outbox_continuation=first.payload.outbox_continuation), "late-tombstone"
        )
    assert all(call.args[0] != store.layout.tombstones_dir for call in scan.call_args_list)
    assert late.effect_status is k.EffectStatus.COMMITTED
    assert late.payload.progress_scope is k.ProgressScope.OBLIGATION_COMPLETE
