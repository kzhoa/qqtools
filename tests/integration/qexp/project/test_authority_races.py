"""Cross-module authority and registration race integration tests (W6-A: A-6, A-9, N03, P32, R78)."""

from __future__ import annotations

import multiprocessing
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel
from qqtools.plugins.qexp.project.execution_claim import AuthorizeLaunchRequest, CommitClaimRequest
from qqtools.plugins.qexp.project.execution_lifecycle import (
    CommitTerminalRequest,
    ExpirePrelaunchRequest,
    SyncRunningRequest,
)
from qqtools.plugins.qexp.project.group_control import WorkerRemovalStepRequest
from qqtools.plugins.qexp.project.layout import ready_owner_scope_key
from qqtools.plugins.qexp.project.obligations import CommitObligationStepRequest
from qqtools.plugins.qexp.project.registration import RegisterMachineRequest, RetireMachineRequest
from qqtools.plugins.qexp.project.scope_fence import ScopeFenceStore
from qqtools.plugins.qexp.project.store import ProjectStore
from qqtools.plugins.qexp.project.submission import SubmissionItemInput, SubmissionRequest
from qqtools.plugins.qexp.project.task_cell import TaskAggregate, TaskCellStore, TaskSchedulingState, TaskSpecRef
from qqtools.plugins.qexp.project.tx import ProjectTx
from qqtools.plugins.qexp.storage import DurableStore, StrictJsonCodec, canonical_json_digest

_T0 = datetime(2026, 12, 24, 10, 0, 0, tzinfo=timezone.utc)
_T0_STR = "2026-12-24T10:00:00Z"
_PROJECT_ID = kernel.ProjectId("proj-w6a-races")
_MACHINE_A = kernel.MachineName("gpu-a")
_MACHINE_B = kernel.MachineName("gpu-b")
_GROUP = kernel.GroupName("grp-w6a")
_RT_1 = kernel.RuntimeId("1" * 64)
_RT_2 = kernel.RuntimeId("2" * 64)
_GEN_1 = kernel.Incarnation("a" * 32)
_GEN_2 = kernel.Incarnation("b" * 32)
_GEN_B = kernel.Incarnation("c" * 32)
_HOST_A = kernel.HostId("host-gpu-a")
_BOOT_A = kernel.BootId("11111111-2222-4333-8444-555555555555")
_CODEC = StrictJsonCodec(max_depth=16)


def _cli_actor(machine: kernel.MachineName = _MACHINE_A) -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=machine)


def _agent_actor(
    *,
    machine: kernel.MachineName = _MACHINE_A,
    runtime_id: kernel.RuntimeId = _RT_1,
    generation: kernel.Incarnation = _GEN_1,
) -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.LIVE_AGENT,
        machine_name=machine,
        runtime_id=runtime_id,
        executor_epoch=kernel.Epoch(1),
        registration_generation=generation,
    )


def _runner_actor(machine: kernel.MachineName = _MACHINE_A) -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(kernel.PrincipalKind.RUNNER, machine_name=machine)


def _clock(obs_id: str = "obs-01", *, at: datetime = _T0, mono: float | None = None) -> kernel.ClockObservation:
    return kernel.ClockObservation(
        observation_id=obs_id,
        provider=kernel.ClockProviderKind.CHRONY,
        observed_at=at,
        monotonic_observed_at=time.monotonic() if mono is None else mono,
        boot_id=_BOOT_A,
        lower_error_seconds=-0.001,
        upper_error_seconds=0.001,
        max_drift_rate=1e-6,
        provider_margin_seconds=0.001,
    )


def _process_identity(pid: int = 4242) -> kernel.ProcessIdentity:
    return kernel.ProcessIdentity(
        host_id=_HOST_A,
        boot_id=_BOOT_A,
        pid_ns=4026531836,
        wrapper_pid=pid,
        wrapper_start_ticks=123456,
        process_group_id=pid,
        process_group_start_ticks=123456,
    )


def _task_id(seed: int) -> kernel.TaskId:
    return kernel.TaskId.from_entropy(seed.to_bytes(8, "big"))


def _make_store(shared_root: Path) -> ProjectStore:
    durable = DurableStore(codec=_CODEC)
    return ProjectStore(shared_root, storage=durable, require_class_a_for_multiwriter=False)


def _init_project(
    tmp_path: Path,
    *,
    register_a: bool = True,
    register_b: bool = False,
    lease_ttl_seconds: float | None = 60.0,
    reg_now_utc: datetime = _T0,
) -> tuple[Path, ProjectStore]:
    shared_root = tmp_path / ".qexp"
    store = _make_store(shared_root)
    store.initialize_project(actor=_cli_actor(), project_id=_PROJECT_ID)
    if register_a:
        store.register_machine(
            RegisterMachineRequest(
                machine_name=_MACHINE_A,
                runtime_id=_RT_1,
                shared_root=shared_root,
                host_id=_HOST_A,
                registration_generation=_GEN_1,
                lease_ttl_seconds=lease_ttl_seconds,
                now_utc=reg_now_utc,
            ),
            actor=_cli_actor(_MACHINE_A),
        )
    if register_b:
        store.register_machine(
            RegisterMachineRequest(
                machine_name=_MACHINE_B,
                runtime_id=_RT_2,
                shared_root=shared_root,
                registration_generation=_GEN_B,
                lease_ttl_seconds=lease_ttl_seconds,
                now_utc=reg_now_utc,
            ),
            actor=_cli_actor(_MACHINE_B),
        )
    return shared_root, store


def _seed_queued_task(
    store: ProjectStore,
    task_id: kernel.TaskId,
    *,
    machine: kernel.MachineName = _MACHINE_A,
    group_name: kernel.GroupName | None = None,
    requested_gpus: int = 1,
    created_at: str = _T0_STR,
) -> TaskAggregate:
    durable = DurableStore(codec=_CODEC)
    cell_store = TaskCellStore(store.layout, storage=durable, locks=store.locks)
    fences = ScopeFenceStore(store.layout, project_id=_PROJECT_ID, storage=durable, locks=store.locks)
    tx = ProjectTx(
        store.layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=store.locks,
        scope_fences=fences,
        require_class_a_for_multiwriter=False,
    )
    agg = TaskAggregate(
        task_id=task_id,
        name=f"task-{task_id.value}",
        group_name=group_name,
        created_at=created_at,
        updated_at=created_at,
        phase="queued",
        phase_changed_at=created_at,
        spec_ref=TaskSpecRef(
            lane=kernel.Lane.GPU if requested_gpus > 0 else kernel.Lane.CPU,
            requested_gpus=requested_gpus,
            requested_cpus=None if requested_gpus > 0 else 2,
            working_directory="/work",
            spec_digest=kernel.Digest(canonical_json_digest({"cmd": ["python", "train.py"], "id": task_id.value})),
        ),
        placement=kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(machine,)),
        scheduling=TaskSchedulingState(queue_rank=1),
        next_attempt_number=1,
    )
    res = cell_store.publish_task_via_tx(
        tx,
        task_id,
        expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
        tx_id=kernel.TxId(f"seed-{task_id.value}"),
        build_update=lambda _cur: (agg, lambda: None, ()),
        actor=_cli_actor(machine),
        updated_at=created_at,
        scope_touches=(),
    )
    assert res.outcome == "won" and res.task is not None
    _ = ready_owner_scope_key(agg.placement, group_name=group_name)
    return res.task


def _worker_claim(
    shared_root_str: str,
    task_id_str: str,
    tx_id_str: str,
    barrier: Any,
    out_q: Any,
    claim_at_iso: str,
) -> None:
    try:
        store = _make_store(Path(shared_root_str))
        actor = _agent_actor(machine=_MACHINE_A, runtime_id=_RT_1, generation=_GEN_1)
        barrier.wait(timeout=10.0)
        outcome = store.commit_claim(
            CommitClaimRequest(
                task_id=kernel.TaskId(task_id_str),
                tx_id=kernel.TxId(tx_id_str),
                machine_name=_MACHINE_A,
                acquisition_id=kernel.AcquisitionId("acq-race-1"),
                assigned_gpus=(0,),
                assigned_cpus=0,
                authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
                updated_at=claim_at_iso,
            ),
            actor=actor,
        )
        reason_code = None if outcome.reason is None else outcome.reason.code
        out_q.put(("claim", "ok", outcome.status, outcome.active_claim is not None, reason_code))
    except Exception as exc:  # noqa: BLE001
        code = getattr(exc, "code", type(exc).__name__)
        out_q.put(("claim", "err", type(exc).__name__, str(code)))


def _worker_retire(
    shared_root_str: str,
    barrier: Any,
    out_q: Any,
    retire_at: datetime,
) -> None:
    try:
        store = _make_store(Path(shared_root_str))
        clk = _clock("obs-retire", at=retire_at)
        barrier.wait(timeout=10.0)
        rec = store.retire_machine(
            RetireMachineRequest(
                machine_name=_MACHINE_A,
                expected_generation=_GEN_1,
                reason="race_retire",
                now_utc=retire_at,
                now_monotonic=clk.monotonic_observed_at,
            ),
            reclaimer_clock=clk,
            actor=_cli_actor(_MACHINE_A),
        )
        out_q.put(("retire", "ok", rec.status, rec.registration_generation.value))
    except Exception as exc:  # noqa: BLE001
        code = getattr(exc, "code", type(exc).__name__)
        out_q.put(("retire", "err", type(exc).__name__, str(code)))


def _worker_supersede(
    shared_root_str: str,
    barrier: Any,
    out_q: Any,
    supersede_at: datetime,
) -> None:
    try:
        store = _make_store(Path(shared_root_str))
        barrier.wait(timeout=10.0)
        rec = store.register_machine(
            RegisterMachineRequest(
                machine_name=_MACHINE_A,
                runtime_id=_RT_2,
                shared_root=Path(shared_root_str),
                host_id=_HOST_A,
                registration_generation=_GEN_2,
                supersede_existing=True,
                lease_ttl_seconds=120.0,
                now_utc=supersede_at,
            ),
            actor=_cli_actor(_MACHINE_A),
        )
        out_q.put(("supersede", "ok", rec.status, rec.registration_generation.value))
    except Exception as exc:  # noqa: BLE001
        code = getattr(exc, "code", type(exc).__name__)
        out_q.put(("supersede", "err", type(exc).__name__, str(code)))


def _budget(items_limit: int = 1, operations_limit: int = 64) -> kernel.WorkBudget:
    ticks = [0]

    def _clock_ns() -> int:
        ticks[0] += 1_000
        return ticks[0]

    return kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=items_limit,
            operations_limit=operations_limit,
            soft_deadline_ms=60_000,
            initial_batch_size=1,
        ),
        clock_ns=_clock_ns,
    )


# ---------------------------------------------------------------------------
# 1. Multi-process barrier races: commit_claim vs retire_machine / supersede
# ---------------------------------------------------------------------------


def test_multiprocess_race_commit_claim_vs_retire_machine(tmp_path: Path) -> None:
    shared_root, store = _init_project(tmp_path, lease_ttl_seconds=10.0, reg_now_utc=_T0)
    tid = _task_id(101)
    _seed_queued_task(store, tid, created_at=_T0_STR)
    race_at = _T0 + timedelta(seconds=120)
    race_at_iso = kernel.format_utc_seconds(race_at)

    ctx = multiprocessing.get_context("fork")
    barrier = ctx.Barrier(2)
    out_q: Any = ctx.Queue()

    p_claim = ctx.Process(
        target=_worker_claim, args=(str(shared_root), tid.value, "tx-race-claim-1", barrier, out_q, race_at_iso)
    )
    p_retire = ctx.Process(target=_worker_retire, args=(str(shared_root), barrier, out_q, race_at))
    try:
        p_claim.start()
        p_retire.start()
        p_claim.join(timeout=10.0)
        p_retire.join(timeout=10.0)
        assert p_claim.exitcode == 0
        assert p_retire.exitcode == 0
        results = dict((item[0], item[1:]) for item in (out_q.get(timeout=2.0), out_q.get(timeout=2.0)))
    finally:
        for proc in (p_claim, p_retire):
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2.0)
        out_q.close()
        out_q.join_thread()

    claim_res = results["claim"]
    retire_res = results["retire"]

    reg = store.reader.read_machine_registration(_MACHINE_A)
    task = store.reader.read_task(tid)
    assert reg is not None and task is not None

    # Strict mutual exclusion: NEVER an active claim under a retired registration.
    assert not (reg.status == "retired" and task.active_claim is not None), (
        f"Invariant violated: active claim exists under retired registration! claim={claim_res}, retire={retire_res}"
    )

    if claim_res[0] == "ok" and claim_res[1] == "committed":
        # Claim won the race -> retire MUST have failed with an explicit ownership conflict.
        assert retire_res[0] == "err", f"Expected retire to fail when claim won: {retire_res}"
        assert retire_res[2] in {"machine_has_active_tasks", "ownership_inventory_changed"}, retire_res
        assert reg.status == "eligible"
        assert task.active_claim is not None
        assert task.active_claim.registration_generation == _GEN_1
    else:
        # Retire won the race -> claim MUST have failed with exact registration/conflict code.
        assert retire_res[0] == "ok" and retire_res[1] == "retired", retire_res
        assert reg.status == "retired"
        assert task.active_claim is None
        assert claim_res == ("ok", "rejected", False, "registration_ineligible"), claim_res

    store.locks.assert_stack_empty()


def test_multiprocess_race_commit_claim_vs_register_supersede(tmp_path: Path) -> None:
    shared_root, store = _init_project(tmp_path, lease_ttl_seconds=10.0, reg_now_utc=_T0)
    tid = _task_id(102)
    _seed_queued_task(store, tid, created_at=_T0_STR)
    race_at = _T0 + timedelta(seconds=120)
    race_at_iso = kernel.format_utc_seconds(race_at)

    ctx = multiprocessing.get_context("fork")
    barrier = ctx.Barrier(2)
    out_q: Any = ctx.Queue()

    p_claim = ctx.Process(
        target=_worker_claim, args=(str(shared_root), tid.value, "tx-race-sup-1", barrier, out_q, race_at_iso)
    )
    p_sup = ctx.Process(target=_worker_supersede, args=(str(shared_root), barrier, out_q, race_at))
    try:
        p_claim.start()
        p_sup.start()
        p_claim.join(timeout=10.0)
        p_sup.join(timeout=10.0)
        assert p_claim.exitcode == 0
        assert p_sup.exitcode == 0
        results = dict((item[0], item[1:]) for item in (out_q.get(timeout=2.0), out_q.get(timeout=2.0)))
    finally:
        for proc in (p_claim, p_sup):
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2.0)
        out_q.close()
        out_q.join_thread()

    claim_res = results["claim"]
    sup_res = results["supersede"]

    assert sup_res[0] == "ok" and sup_res[1] == "eligible" and sup_res[2] == _GEN_2.value
    reg = store.reader.read_machine_registration(_MACHINE_A)
    assert reg is not None and reg.registration_generation == _GEN_2

    task = store.reader.read_task(tid)
    assert task is not None
    if task.active_claim is not None:
        # Claim committed before supersession: it MUST preserve _GEN_1 (never silently rewritten to _GEN_2).
        assert claim_res == ("ok", "committed", True, None)
        assert task.active_claim.registration_generation == _GEN_1
        assert task.active_claim.runtime_id == _RT_1
        # Even after winning the pre-supersession claim, gen1 MUST be blocked from authorize_launch.
        post_sup_auth = store.authorize_launch(
            AuthorizeLaunchRequest(
                task_id=tid,
                tx_id=kernel.TxId("tx-gen1-auth-after-race-sup"),
                attempt_id=task.active_claim.attempt_id,
                fencing_token=task.active_claim.fencing_token,
                machine_name=_MACHINE_A,
                acquisition_id=task.active_claim.acquisition_id,
                launch_id=kernel.LaunchId("lch-race-sup-stale"),
                updated_at=race_at_iso,
            ),
            actor=_agent_actor(machine=_MACHINE_A, runtime_id=_RT_1, generation=_GEN_1),
        )
        assert post_sup_auth.status == "rejected"
        assert post_sup_auth.reason is not None and post_sup_auth.reason.code == "registration_ineligible"
    else:
        assert claim_res == ("ok", "rejected", False, "registration_ineligible"), claim_res

    # After supersession, any new gen1 claim on a fresh task MUST fail cleanly, while gen2 succeeds.
    tid_after = _task_id(103)
    _seed_queued_task(store, tid_after, created_at=race_at_iso)
    stale_claim = store.commit_claim(
        CommitClaimRequest(
            task_id=tid_after,
            tx_id=kernel.TxId("tx-stale-gen1-after-sup"),
            machine_name=_MACHINE_A,
            acquisition_id=kernel.AcquisitionId("acq-stale-1"),
            assigned_gpus=(0,),
            assigned_cpus=0,
            authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
            updated_at=race_at_iso,
        ),
        actor=_agent_actor(machine=_MACHINE_A, runtime_id=_RT_1, generation=_GEN_1),
    )
    assert stale_claim.status == "rejected"
    assert stale_claim.reason is not None and stale_claim.reason.code == "registration_ineligible"
    assert store.reader.read_task(tid_after).active_claim is None  # type: ignore[union-attr]

    gen2_claim = store.commit_claim(
        CommitClaimRequest(
            task_id=tid_after,
            tx_id=kernel.TxId("tx-new-gen2-after-sup"),
            machine_name=_MACHINE_A,
            acquisition_id=kernel.AcquisitionId("acq-gen2-1"),
            assigned_gpus=(0,),
            assigned_cpus=0,
            authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
            updated_at=race_at_iso,
        ),
        actor=_agent_actor(machine=_MACHINE_A, runtime_id=_RT_2, generation=_GEN_2),
    )
    assert gen2_claim.status == "committed"
    assert gen2_claim.active_claim is not None
    assert gen2_claim.active_claim.registration_generation == _GEN_2


# ---------------------------------------------------------------------------
# 2. Supersession fencing across lifecycle & HOLDER_BOUND prelaunch expiry
# ---------------------------------------------------------------------------


def test_supersession_fences_stale_generation_across_lifecycle(tmp_path: Path) -> None:
    shared_root, store = _init_project(tmp_path, lease_ttl_seconds=10.0, reg_now_utc=_T0)
    tid = _task_id(201)
    _seed_queued_task(store, tid, created_at=_T0_STR)
    gen1_actor = _agent_actor(machine=_MACHINE_A, runtime_id=_RT_1, generation=_GEN_1)
    gen2_actor = _agent_actor(machine=_MACHINE_A, runtime_id=_RT_2, generation=_GEN_2)

    claim_out = store.commit_claim(
        CommitClaimRequest(
            task_id=tid,
            tx_id=kernel.TxId("tx-lc-claim"),
            machine_name=_MACHINE_A,
            acquisition_id=kernel.AcquisitionId("acq-lc-1"),
            assigned_gpus=(0,),
            assigned_cpus=0,
            authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
            updated_at=_T0_STR,
        ),
        actor=gen1_actor,
    )
    assert claim_out.status == "committed" and claim_out.active_claim is not None
    aid = claim_out.active_claim.attempt_id
    tok = claim_out.active_claim.fencing_token

    # Supersede gen1 with gen2 once lease expires.
    sup_at = _T0 + timedelta(seconds=120)
    sup_at_iso = kernel.format_utc_seconds(sup_at)
    store.register_machine(
        RegisterMachineRequest(
            machine_name=_MACHINE_A,
            runtime_id=_RT_2,
            shared_root=shared_root,
            host_id=_HOST_A,
            registration_generation=_GEN_2,
            supersede_existing=True,
            lease_ttl_seconds=120.0,
            now_utc=sup_at,
        ),
        actor=_cli_actor(_MACHINE_A),
    )

    # Finding A regression: stale gen1 calling authorize_launch on its OWN earlier claim
    # after gen2 superseded gen1 MUST be rejected with registration_ineligible.
    stale_own_auth = store.authorize_launch(
        AuthorizeLaunchRequest(
            task_id=tid,
            tx_id=kernel.TxId("tx-stale-auth-own-claim"),
            attempt_id=aid,
            fencing_token=tok,
            machine_name=_MACHINE_A,
            acquisition_id=kernel.AcquisitionId("acq-lc-1"),
            launch_id=kernel.LaunchId("lch-stale-own"),
            updated_at=sup_at_iso,
        ),
        actor=gen1_actor,
    )
    assert stale_own_auth.status == "rejected"
    assert stale_own_auth.reason is not None and stale_own_auth.reason.code == "registration_ineligible"
    t1_check = store.reader.read_task(tid)
    assert t1_check is not None and t1_check.current_attempt is not None
    assert t1_check.current_attempt.phase == "claimed"

    # Stale gen1 commit_claim on a fresh task is rejected.
    tid2 = _task_id(202)
    _seed_queued_task(store, tid2, created_at=sup_at_iso)
    stale_claim = store.commit_claim(
        CommitClaimRequest(
            task_id=tid2,
            tx_id=kernel.TxId("tx-gen1-stale-claim"),
            machine_name=_MACHINE_A,
            acquisition_id=kernel.AcquisitionId("acq-gen1-stale"),
            assigned_gpus=(0,),
            assigned_cpus=0,
            authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
            updated_at=sup_at_iso,
        ),
        actor=gen1_actor,
    )
    assert stale_claim.status == "rejected"
    assert stale_claim.reason is not None and stale_claim.reason.code == "registration_ineligible"

    # New gen2 is permitted on the fresh task.
    gen2_claim = store.commit_claim(
        CommitClaimRequest(
            task_id=tid2,
            tx_id=kernel.TxId("tx-gen2-claim"),
            machine_name=_MACHINE_A,
            acquisition_id=kernel.AcquisitionId("acq-gen2-2"),
            assigned_gpus=(0,),
            assigned_cpus=0,
            authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
            updated_at=sup_at_iso,
        ),
        actor=gen2_actor,
    )
    assert gen2_claim.status == "committed" and gen2_claim.active_claim is not None
    assert gen2_claim.active_claim.registration_generation == _GEN_2
    aid2 = gen2_claim.active_claim.attempt_id
    tok2 = gen2_claim.active_claim.fencing_token

    # Stale gen1 cannot authorize_launch, sync_running_attempt, or commit_terminal on gen2's claim.
    stale_auth = store.authorize_launch(
        AuthorizeLaunchRequest(
            task_id=tid2,
            tx_id=kernel.TxId("tx-stale-auth-on-gen2"),
            attempt_id=aid2,
            fencing_token=tok2,
            machine_name=_MACHINE_A,
            acquisition_id=kernel.AcquisitionId("acq-gen2-2"),
            launch_id=kernel.LaunchId("lch-stale-1"),
            updated_at=sup_at_iso,
        ),
        actor=gen1_actor,
    )
    assert stale_auth.status == "rejected"

    with pytest.raises(kernel.ConflictError) as exc_sync:
        store.sync_running_attempt(
            SyncRunningRequest(
                task_id=tid2,
                attempt_id=aid2,
                fencing_token=tok2,
                process_identity=_process_identity(1001),
                tx_id=kernel.TxId("tx-stale-sync-on-gen2"),
                running_at=sup_at_iso,
            ),
            actor=gen1_actor,
        )
    assert exc_sync.value.code == "claim_holder_mismatch"

    # Also test post-consume sync_running_attempt with mismatched process_identity fails closed.
    gen2_auth = store.authorize_launch(
        AuthorizeLaunchRequest(
            task_id=tid2,
            tx_id=kernel.TxId("tx-gen2-auth-2"),
            attempt_id=aid2,
            fencing_token=tok2,
            machine_name=_MACHINE_A,
            acquisition_id=kernel.AcquisitionId("acq-gen2-2"),
            launch_id=kernel.LaunchId("lch-gen2-2"),
            updated_at=sup_at_iso,
        ),
        actor=gen2_actor,
    )
    assert gen2_auth.status == "authorized"
    claimant = kernel.LaunchClaimant(
        runtime_id=_RT_2,
        project_id=_PROJECT_ID,
        binding_gen=_GEN_2,
        acquisition_id=kernel.AcquisitionId("acq-gen2-2"),
        attempt_id=aid2,
        fencing_token=tok2,
        launch_id=kernel.LaunchId("lch-gen2-2"),
        runner_nonce=kernel.Nonce("a" * 32),
        host_id=_HOST_A,
        boot_id=_BOOT_A,
        pid_ns=4026531836,
        wrapper_pid=2002,
        wrapper_start_ticks=654321,
    )
    consumed = store.consume_launch(claimant, actor=_runner_actor(_MACHINE_A), updated_at=sup_at_iso)
    assert consumed.status is kernel.ConsumeLaunchStatus.FIRST_GRANTED
    with pytest.raises(kernel.ConflictError) as exc_sync_post:
        store.sync_running_attempt(
            SyncRunningRequest(
                task_id=tid2,
                attempt_id=aid2,
                fencing_token=tok2,
                process_identity=_process_identity(1001),
                tx_id=kernel.TxId("tx-stale-sync-after-consume"),
                running_at=sup_at_iso,
            ),
            actor=gen1_actor,
        )
    assert exc_sync_post.value.code == "claim_holder_mismatch"
    with pytest.raises(kernel.ConflictError) as exc_sync_claimant:
        store.sync_running_attempt(
            SyncRunningRequest(
                task_id=tid2,
                attempt_id=aid2,
                fencing_token=tok2,
                process_identity=_process_identity(1001),
                tx_id=kernel.TxId("tx-gen2-sync-wrong-claimant"),
                running_at=sup_at_iso,
            ),
            actor=gen2_actor,
        )
    assert exc_sync_claimant.value.code == "process_identity_claimant_mismatch"

    # Finding B regression: stale LIVE_AGENT gen1 supplying gen2's EXACT (task_id, attempt_id, fencing_token)
    # MUST be rejected with ConflictError("claim_holder_mismatch"), leaving gen2's task running.
    with pytest.raises(kernel.ConflictError) as exc_holder:
        store.commit_terminal(
            CommitTerminalRequest(
                task_id=tid2,
                attempt_id=aid2,
                fencing_token=tok2,
                terminal_phase="succeeded",
                tx_id=kernel.TxId("tx-stale-term-on-gen2-exact-token"),
                completed_at=sup_at_iso,
                exit_code=0,
            ),
            actor=gen1_actor,
        )
    assert exc_holder.value.code == "claim_holder_mismatch"
    t2_after = store.reader.read_task(tid2)
    assert t2_after is not None and t2_after.phase == "running" and t2_after.active_claim is not None

    # Gen1's earlier claim (tid) remains strictly pinned to _GEN_1 (never mutated to _GEN_2).
    t1_after = store.reader.read_task(tid)
    assert t1_after is not None and t1_after.active_claim is not None
    assert t1_after.active_claim.registration_generation == _GEN_1
    assert aid == t1_after.active_claim.attempt_id and tok == t1_after.active_claim.fencing_token


def test_holder_bound_prelaunch_expiry_enforces_exact_holder_and_unlaunched(tmp_path: Path) -> None:
    _, store = _init_project(tmp_path, lease_ttl_seconds=120.0, reg_now_utc=_T0)
    tid = _task_id(203)
    _seed_queued_task(store, tid, created_at=_T0_STR)
    holder_actor = _agent_actor(machine=_MACHINE_A, runtime_id=_RT_1, generation=_GEN_1)
    wrong_rt_actor = _agent_actor(machine=_MACHINE_A, runtime_id=_RT_2, generation=_GEN_1)
    wrong_gen_actor = _agent_actor(machine=_MACHINE_A, runtime_id=_RT_1, generation=_GEN_2)

    claim_out = store.commit_claim(
        CommitClaimRequest(
            task_id=tid,
            tx_id=kernel.TxId("tx-hb-claim"),
            machine_name=_MACHINE_A,
            acquisition_id=kernel.AcquisitionId("acq-hb-1"),
            assigned_gpus=(0,),
            assigned_cpus=0,
            authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
            updated_at=_T0_STR,
        ),
        actor=holder_actor,
    )
    assert claim_out.active_claim is not None
    aid = claim_out.active_claim.attempt_id
    tok = claim_out.active_claim.fencing_token
    clk = _clock("obs-hb", at=_T0)

    # Mismatched runtime_id rejected.
    with pytest.raises(kernel.ConflictError) as exc_rt:
        store.expire_prelaunch_claim(
            ExpirePrelaunchRequest(
                task_id=tid,
                attempt_id=aid,
                fencing_token=tok,
                tx_id=kernel.TxId("tx-hb-exp-wrong-rt"),
                expired_at=_T0_STR,
            ),
            reclaimer_clock=clk,
            actor=wrong_rt_actor,
        )
    assert exc_rt.value.code == "claim_already_holder_bound"

    # Mismatched registration_generation rejected.
    with pytest.raises(kernel.ConflictError) as exc_gen:
        store.expire_prelaunch_claim(
            ExpirePrelaunchRequest(
                task_id=tid,
                attempt_id=aid,
                fencing_token=tok,
                tx_id=kernel.TxId("tx-hb-exp-wrong-gen"),
                expired_at=_T0_STR,
            ),
            reclaimer_clock=clk,
            actor=wrong_gen_actor,
        )
    assert exc_gen.value.code == "claim_already_holder_bound"

    # Exact same holder with launch_id is None succeeds.
    exp_out = store.expire_prelaunch_claim(
        ExpirePrelaunchRequest(
            task_id=tid,
            attempt_id=aid,
            fencing_token=tok,
            tx_id=kernel.TxId("tx-hb-exp-ok"),
            expired_at=_T0_STR,
            reason="authorize_launch_rejected",
        ),
        reclaimer_clock=clk,
        actor=holder_actor,
    )
    assert exp_out.status in {"expired", "committed", "requeued"}
    requeued = store.reader.read_task(tid)
    assert requeued is not None and requeued.active_claim is None and requeued.phase == "queued"

    # Once launch is authorized (launch_id is not None), even the exact same holder CANNOT expire it.
    claim2 = store.commit_claim(
        CommitClaimRequest(
            task_id=tid,
            tx_id=kernel.TxId("tx-hb-claim-2"),
            machine_name=_MACHINE_A,
            acquisition_id=kernel.AcquisitionId("acq-hb-2"),
            assigned_gpus=(0,),
            assigned_cpus=0,
            authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
            updated_at=_T0_STR,
        ),
        actor=holder_actor,
    )
    assert claim2.active_claim is not None
    aid2 = claim2.active_claim.attempt_id
    tok2 = claim2.active_claim.fencing_token
    auth_out = store.authorize_launch(
        AuthorizeLaunchRequest(
            task_id=tid,
            tx_id=kernel.TxId("tx-hb-auth-2"),
            attempt_id=aid2,
            fencing_token=tok2,
            machine_name=_MACHINE_A,
            acquisition_id=kernel.AcquisitionId("acq-hb-2"),
            launch_id=kernel.LaunchId("lch-hb-2"),
            updated_at=_T0_STR,
        ),
        actor=holder_actor,
    )
    assert auth_out.status in {"authorized", "committed"}
    with pytest.raises(kernel.ConflictError) as exc_launched:
        store.expire_prelaunch_claim(
            ExpirePrelaunchRequest(
                task_id=tid,
                attempt_id=aid2,
                fencing_token=tok2,
                tx_id=kernel.TxId("tx-hb-exp-after-launch"),
                expired_at=_T0_STR,
            ),
            reclaimer_clock=clk,
            actor=holder_actor,
        )
    assert exc_launched.value.code == "claim_already_holder_bound"


# ---------------------------------------------------------------------------
# 3. Crash-replay idempotency & terminal immutability (A-6, A-9)
# ---------------------------------------------------------------------------


def test_crash_replay_idempotency_and_terminal_immutability(tmp_path: Path) -> None:
    shared_root, store = _init_project(tmp_path, lease_ttl_seconds=120.0, reg_now_utc=_T0)
    tid = _task_id(301)
    _seed_queued_task(store, tid, created_at=_T0_STR)
    actor = _agent_actor(machine=_MACHINE_A, runtime_id=_RT_1, generation=_GEN_1)

    claim_req = CommitClaimRequest(
        task_id=tid,
        tx_id=kernel.TxId("tx-idem-claim"),
        machine_name=_MACHINE_A,
        acquisition_id=kernel.AcquisitionId("acq-idem-1"),
        assigned_gpus=(0,),
        assigned_cpus=0,
        authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
        updated_at=_T0_STR,
    )
    c1 = store.commit_claim(claim_req, actor=actor)
    c2 = _make_store(shared_root).commit_claim(claim_req, actor=actor)
    assert c1.status == "committed" and c1.active_claim is not None
    assert c2.status == "replayed"
    assert c2.active_claim is not None
    assert c2.active_claim.attempt_id == c1.active_claim.attempt_id
    assert c2.active_claim.fencing_token == c1.active_claim.fencing_token

    # Conflicting tx_id on already-claimed task must fail closed.
    conflict_claim = store.commit_claim(
        CommitClaimRequest(
            task_id=tid,
            tx_id=kernel.TxId("tx-idem-claim-conflict"),
            machine_name=_MACHINE_A,
            acquisition_id=kernel.AcquisitionId("acq-idem-conflict"),
            assigned_gpus=(0,),
            assigned_cpus=0,
            authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
            updated_at=_T0_STR,
        ),
        actor=actor,
    )
    assert conflict_claim.status in {"rejected", "conflict"}

    aid = c1.active_claim.attempt_id
    tok = c1.active_claim.fencing_token

    auth_req = AuthorizeLaunchRequest(
        task_id=tid,
        tx_id=kernel.TxId("tx-idem-auth"),
        attempt_id=aid,
        fencing_token=tok,
        machine_name=_MACHINE_A,
        acquisition_id=kernel.AcquisitionId("acq-idem-1"),
        launch_id=kernel.LaunchId("lch-idem-1"),
        updated_at=_T0_STR,
    )
    a1 = store.authorize_launch(auth_req, actor=actor)
    a2 = _make_store(shared_root).authorize_launch(auth_req, actor=actor)
    assert a1.status in {"authorized", "committed"}
    assert a2.status == "replayed"

    # Commit terminal and replay identical tx_id.
    term_req = CommitTerminalRequest(
        task_id=tid,
        attempt_id=aid,
        fencing_token=tok,
        terminal_phase="succeeded",
        tx_id=kernel.TxId("tx-idem-term"),
        completed_at=_T0_STR,
        exit_code=0,
    )
    t1 = store.commit_terminal(term_req, actor=actor)
    t2 = _make_store(shared_root).commit_terminal(term_req, actor=actor)
    assert t1.status in {"committed", "succeeded"}
    assert t2.status == "replayed"

    final_task = store.reader.read_task(tid)
    assert final_task is not None
    assert final_task.phase == "succeeded"
    assert final_task.active_claim is None

    # Terminal task cannot be mutated with a conflicting terminal phase or stale fencing token.
    with pytest.raises((kernel.ConflictError, kernel.AuthorityStaleError)):
        store.commit_terminal(
            CommitTerminalRequest(
                task_id=tid,
                attempt_id=aid,
                fencing_token=tok,
                terminal_phase="failed",
                tx_id=kernel.TxId("tx-idem-term-mutate"),
                completed_at=_T0_STR,
                exit_code=1,
            ),
            actor=actor,
        )
    resurf = store.commit_claim(
        CommitClaimRequest(
            task_id=tid,
            tx_id=kernel.TxId("tx-resurface-after-term"),
            machine_name=_MACHINE_A,
            acquisition_id=kernel.AcquisitionId("acq-resurface"),
            assigned_gpus=(0,),
            assigned_cpus=0,
            authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
            updated_at=_T0_STR,
        ),
        actor=actor,
    )
    assert resurf.status in {"rejected", "conflict"}
    after = store.reader.read_task(tid)
    assert after is not None and after.phase == "succeeded" and after.active_claim is None


# ---------------------------------------------------------------------------
# 4. Group removal cursor & rescan under concurrent submission/cancellation
# ---------------------------------------------------------------------------


def test_group_removal_cursor_rescan_under_concurrent_submission(tmp_path: Path) -> None:
    _, store = _init_project(tmp_path, register_a=True, register_b=True, lease_ttl_seconds=120.0, reg_now_utc=_T0)
    cli = _cli_actor(_MACHINE_A)

    def _submit(
        names: list[str],
        *,
        create_group: bool,
        idem_key: str,
        offset_s: int,
        machines: tuple[kernel.MachineName, ...] = (_MACHINE_A, _MACHINE_B),
    ) -> tuple[kernel.TaskId, ...]:
        req = SubmissionRequest(
            items=tuple(
                SubmissionItemInput(
                    command=("echo", name),
                    working_directory="/work",
                    lane=kernel.Lane.GPU,
                    requested_gpus=1,
                    name=name,
                    placement=kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=machines),
                )
                for name in names
            ),
            target_group=_GROUP,
            create_group=create_group,
            worker_delta=(
                {
                    _MACHINE_A.value: {"state": "active", "gpu_limit_gpus": 2},
                    _MACHINE_B.value: {"state": "active", "gpu_limit_gpus": 2},
                }
                if create_group
                else {}
            ),
            idempotency_key=idem_key,
        )
        prep = store.prepare_submission(req, actor=cli, updated_at=_T0 + timedelta(seconds=offset_s))
        cont = store.continue_submission(
            prep.operation_id,
            kernel.ExpectedRevision(prep.prepared_rev),
            actor=cli,
            updated_at=_T0 + timedelta(seconds=offset_s + 1),
        )
        return cont.task_ids

    initial_ids = _submit(["grp-0", "grp-1", "grp-2"], create_group=True, idem_key="idem-grp-init", offset_s=0)
    assert len(initial_ids) == 3

    started = store.begin_worker_removal(
        _GROUP,
        _MACHINE_A,
        terminate_running=False,
        actor=cli,
        tx_id=kernel.TxId("tx-begin-rem-a"),
        updated_at=_T0 + timedelta(seconds=5),
    )
    assert started.obligation_id is not None

    # Step with a tight budget (items_limit=1) -> yields a signed continuation cursor.
    first_step = store.complete_worker_removal_step(
        WorkerRemovalStepRequest(
            obligation_id=started.obligation_id,
            group_name=_GROUP,
            machine_name=_MACHINE_A,
            expected_worker_state_epoch=started.expected_worker_state_epoch,
            terminate_running=False,
            cursor={},
            updated_at=_T0 + timedelta(seconds=10),
        ),
        budget=_budget(items_limit=1),
        actor=cli,
    )
    assert first_step.status == "progressed"
    assert first_step.next_cursor
    # Un-persisted non-initial cursor must be rejected against initial ObligationRecord cursor.
    with pytest.raises(kernel.ConflictError) as exc_cursor:
        store.complete_worker_removal_step(
            WorkerRemovalStepRequest(
                obligation_id=started.obligation_id,
                group_name=_GROUP,
                machine_name=_MACHINE_A,
                expected_worker_state_epoch=started.expected_worker_state_epoch,
                terminate_running=False,
                cursor=dict(first_step.next_cursor),
                updated_at=_T0 + timedelta(seconds=11),
            ),
            budget=_budget(items_limit=1),
            actor=cli,
        )
    assert exc_cursor.value.code == "stale_or_mismatched_cursor"

    # New submission targeting draining machine A MUST be rejected.
    with pytest.raises(kernel.ConflictError) as exc_draining:
        _submit(["grp-bad-a"], create_group=False, idem_key="idem-grp-bad-a", offset_s=12)
    assert exc_draining.value.code == "placement_machine_not_in_group"

    # Concurrent submission targeting active machine B succeeds while removal converges.
    late_ids = _submit(
        ["grp-late-b"],
        create_group=False,
        idem_key="idem-grp-late-b",
        offset_s=12,
        machines=(_MACHINE_B,),
    )
    assert len(late_ids) == 1

    # Persist each signed partial cursor via commit_obligation_step and resume on a fresh ProjectStore
    # instance until the worker removal converges cleanly to "completed".
    cur_step = first_step
    final_step = first_step
    for hop in range(5):
        obl_item = store.reader.read_obligation_item(started.obligation_id)
        assert obl_item is not None
        persisted = store.commit_obligation_step(
            CommitObligationStepRequest(
                expected_key=obl_item.key,
                tx_id=kernel.TxId(f"tx-commit-rem-cursor-{hop}"),
                next_state="PENDING",
                next_phase=cur_step.next_phase,
                next_cursor=dict(cur_step.next_cursor),
                next_due_at=kernel.format_utc_seconds(_T0 + timedelta(seconds=13 + hop)),
                idle_blocking=cur_step.idle_blocking,
                wait_scope=cur_step.wait_scope,
                payload_updates=dict(cur_step.payload_updates) if cur_step.payload_updates else None,
                updated_at=_T0 + timedelta(seconds=13 + hop),
            ),
            actor=cli,
        )
        assert persisted.status == "committed"
        resumed_store = _make_store(store.layout.shared_root)
        final_step = resumed_store.complete_worker_removal_step(
            WorkerRemovalStepRequest(
                obligation_id=started.obligation_id,
                group_name=_GROUP,
                machine_name=_MACHINE_A,
                expected_worker_state_epoch=started.expected_worker_state_epoch,
                terminate_running=False,
                cursor=dict(cur_step.next_cursor),
                updated_at=_T0 + timedelta(seconds=14 + hop),
            ),
            budget=_budget(items_limit=32),
            actor=cli,
        )
        cur_step = final_step
        if final_step.status == "completed":
            break
    assert final_step.status == "completed"
    grp_after = store.reader.read_group(_GROUP)
    assert grp_after is not None
    assert grp_after.worker_set[_MACHINE_A.value].state == "removing"
    assert grp_after.worker_set[_MACHINE_B.value].state == "active"
    store.locks.assert_stack_empty()
