"""Integration tests for ``qexp_v2.project.cleanup`` (card G1-P18)."""

from __future__ import annotations

import hashlib
import os
import secrets
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, storage
from qqtools.plugins.qexp.project import cleanup as cleanup_mod
from qqtools.plugins.qexp.project.blobs import ClosedAuditProof, ProjectBlobStore, format_blob_ref
from qqtools.plugins.qexp.project.cleanup import (
    CleanupAckOutcome,
    CleanupAckRequest,
    CleanupPrepared,
    CleanupPrepareRequest,
    CleanupProofKind,
    CleanupService,
    FinalizeTaskCleanupStepRequest,
)
from qqtools.plugins.qexp.project.dependency_graph import DependencyGraphStore
from qqtools.plugins.qexp.project.events import (
    DependencyGraphUpdatedEvent,
    DomainEvent,
    ProjectReasonCode,
    TaskCleanedEvent,
)
from qqtools.plugins.qexp.project.format import initialize_shared_root
from qqtools.plugins.qexp.project.layout import (
    ProjectLayout,
    dependency_shard_scope_key,
    observation_shard_scope_key,
    ready_owner_scope_key,
)
from qqtools.plugins.qexp.project.locks import LockSpec, ProjectLockManager
from qqtools.plugins.qexp.project.obligations import CommitObligationStepRequest, ObligationStore
from qqtools.plugins.qexp.project.registration import RegisterMachineRequest, RegistrationStore, RetireMachineRequest
from qqtools.plugins.qexp.project.scope_fence import ScopeFenceStore
from qqtools.plugins.qexp.project.task_cell import (
    DetachedAttemptEntry,
    DetachedAttemptsState,
    PageChainRoot,
    PendingReleasesState,
    ReleaseDueRecord,
    TaskActiveClaim,
    TaskActor,
    TaskAggregate,
    TaskArchiveRef,
    TaskCellStore,
    TaskCurrentAttempt,
    TaskSchedulingState,
    TaskSpecRef,
    TxDecisionRecord,
)
from qqtools.plugins.qexp.project.tx import ProjectTx

_UTC = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
_UTC_STR = "2026-12-21T12:00:00Z"


class _RecordingSink:
    def __init__(self, locks: ProjectLockManager) -> None:
        self._locks = locks
        self.events: list[DomainEvent] = []
        self.held_during_emit: list[tuple[Any, ...]] = []

    def on_committed_events(self, events: tuple[DomainEvent, ...]) -> None:
        self.held_during_emit.append(self._locks.held_locks())
        self.events.extend(events)


class _SpyLockManager(ProjectLockManager):
    def __init__(self, layout: ProjectLayout) -> None:
        super().__init__(layout)
        self.acquire_log: list[tuple[tuple[int, str, str], ...]] = []

    @contextmanager
    def acquire_specs(self, specs: Any) -> Any:
        with super().acquire_specs(specs) as acqs:
            if acqs:
                self.acquire_log.append(tuple((a.key.rank, a.key.canonical_path, a.mode) for a in acqs))
            yield acqs


def _tid(label: str) -> kernel.TaskId:
    return kernel.TaskId.from_entropy(hashlib.sha256(label.encode("utf-8")).digest())


def _rt(label: str) -> kernel.RuntimeId:
    return kernel.RuntimeId(hashlib.sha256(label.encode("utf-8")).hexdigest())


def _cli_actor(machine: str = "gpu-01") -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=kernel.MachineName(machine))


def _live_agent_actor(machine: str = "gpu-01") -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.LIVE_AGENT,
        machine_name=kernel.MachineName(machine),
        runtime_id=_rt("rt-agent-01"),
        executor_epoch=kernel.Epoch(1),
        registration_generation=kernel.Incarnation("a" * 32),
    )


def _worker_live_actor(machine: str = "gpu-01") -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.WORKER,
        delegator=kernel.PrincipalKind.LIVE_AGENT,
        machine_name=kernel.MachineName(machine),
        runtime_id=_rt("rt-agent-01"),
        executor_epoch=kernel.Epoch(1),
        registration_generation=kernel.Incarnation("a" * 32),
    )


def _drain_actor(machine: str = "gpu-01") -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI_DRAIN, machine_name=kernel.MachineName(machine))


def _runner_actor(machine: str = "gpu-01") -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(kernel.PrincipalKind.RUNNER, machine_name=kernel.MachineName(machine))


def _clock_obs(obs_id: str = "obs-1") -> kernel.ClockObservation:
    return kernel.ClockObservation(
        observation_id=obs_id,
        provider=kernel.ClockProviderKind.CHRONY,
        observed_at=_UTC,
        monotonic_observed_at=time.monotonic(),
        boot_id=kernel.BootId("00000000-0000-4000-8000-000000000001"),
        lower_error_seconds=-0.01,
        upper_error_seconds=0.01,
        max_drift_rate=1e-4,
        provider_margin_seconds=0.005,
    )


def _make_budget(*, items_limit: int = 64, ops_limit: int = 256) -> kernel.WorkBudget:
    ticks = [0]

    def _clock_ns() -> int:
        ticks[0] += 1_000
        return ticks[0]

    return kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=items_limit,
            operations_limit=ops_limit,
            bytes_limit=1024 * 1024,
            soft_deadline_ms=60_000,
            initial_batch_size=min(4, items_limit),
        ),
        clock_ns=_clock_ns,
    )


def _digest(label: str) -> kernel.Digest:
    return kernel.Digest(storage.canonical_json_digest({"label": label}))


def _init_env(tmp_path: Path, *, spy_locks: bool = False) -> dict[str, Any]:
    store = storage.DurableStore()
    root = tmp_path / "proj" / ".qexp"
    identity = initialize_shared_root(root, storage=store, created_at=_UTC)
    layout = ProjectLayout(root)
    locks: ProjectLockManager = _SpyLockManager(layout) if spy_locks else ProjectLockManager(layout)
    sink = _RecordingSink(locks)
    scope_fences = ScopeFenceStore(layout, project_id=identity.project_id, storage=store, locks=locks)
    blobs = ProjectBlobStore(layout, storage=store, locks=locks)
    tx = ProjectTx(
        layout,
        project_id=identity.project_id,
        storage=store,
        locks=locks,
        scope_fences=scope_fences,
        projection_sink=sink,
        require_class_a_for_multiwriter=False,
    )
    tasks = TaskCellStore(layout, storage=store, locks=locks, blob_store=blobs)
    regs = RegistrationStore(layout, storage=store, locks=locks)
    obligations = ObligationStore(layout, storage=store, locks=locks)
    deps = DependencyGraphStore(
        layout,
        project_id=identity.project_id,
        storage_store=store,
        locks=locks,
        task_store=tasks,
        project_tx=tx,
    )
    service = CleanupService(
        layout,
        project_id=identity.project_id,
        storage=store,
        locks=locks,
        scope_fences=scope_fences,
        blob_store=blobs,
        task_store=tasks,
        registration_store=regs,
        obligation_store=obligations,
        dependency_graph=deps,
        project_tx=tx,
        projection_sink=sink,
        require_class_a_for_multiwriter=False,
    )
    return {
        "root": root,
        "layout": layout,
        "identity": identity,
        "store": store,
        "locks": locks,
        "sink": sink,
        "scope_fences": scope_fences,
        "blobs": blobs,
        "tx": tx,
        "tasks": tasks,
        "regs": regs,
        "obligations": obligations,
        "deps": deps,
        "service": service,
    }


def _register_machine(
    env: dict[str, Any],
    machine: str,
    *,
    runtime_id: str | None = None,
    gen: str | None = None,
    status: str = "eligible",
) -> kernel.Incarnation:
    actor = _cli_actor(machine)
    rt = _rt(runtime_id or f"rt-{machine}")
    inc = kernel.Incarnation(gen or secrets.token_hex(16))
    mn = kernel.MachineName(machine)
    regs: RegistrationStore = env["regs"]
    regs.register_machine(
        RegisterMachineRequest(
            machine_name=mn,
            runtime_id=rt,
            shared_root=env["layout"].shared_root,
            registration_generation=inc,
            lease_ttl_seconds=10.0 if status == "retired" else None,
            now_utc=_UTC - timedelta(seconds=60) if status == "retired" else _UTC,
        ),
        actor=actor,
    )
    if status == "retired":
        regs.retire_machine(
            RetireMachineRequest(machine_name=mn, expected_generation=inc, reason="decommissioned", now_utc=_UTC),
            reclaimer_clock=_clock_obs(),
            actor=actor,
        )
    elif status == "superseded":
        regs.supersede_registration(
            mn,
            expected_generation=inc,
            superseded_by_generation=kernel.Incarnation(secrets.token_hex(16)),
            now_utc=_UTC,
            actor=actor,
        )
    return inc


def _make_claim(task_id: kernel.TaskId, attempt_number: int = 1, machine: str = "gpu-01") -> TaskActiveClaim:
    return TaskActiveClaim(
        attempt_id=kernel.AttemptId(task_id=task_id, attempt_number=attempt_number),
        attempt_number=attempt_number,
        fencing_token=kernel.FencingToken(attempt_number),
        machine_name=kernel.MachineName(machine),
        runtime_id=_rt(f"rt-{machine}"),
        registration_generation=kernel.Incarnation("b" * 32),
        acquisition_id=kernel.AcquisitionId(f"acq-{task_id.value}-{attempt_number}"),
        assigned_gpus=(0,),
        assigned_cpus=0,
        authority_mode=kernel.AuthorityMode.BOUNDED_LEASE,
    )


def _make_attempt(task_id: kernel.TaskId, attempt_number: int = 1) -> TaskCurrentAttempt:
    return TaskCurrentAttempt(
        attempt_id=kernel.AttemptId(task_id=task_id, attempt_number=attempt_number),
        attempt_number=attempt_number,
        phase="running",
    )


def _make_detached(task_id: kernel.TaskId, attempt_number: int = 1, machine: str = "gpu-01") -> DetachedAttemptEntry:
    return DetachedAttemptEntry(
        attempt_id=kernel.AttemptId(task_id=task_id, attempt_number=attempt_number),
        attempt_number=attempt_number,
        fencing_token=kernel.FencingToken(attempt_number),
        machine_name=kernel.MachineName(machine),
        acquisition_id=kernel.AcquisitionId(f"acq-det-{attempt_number}"),
        launch_id=None,
        superseded_tx_id=kernel.TxId(f"sup-{attempt_number}"),
        superseded_at=_UTC_STR,
    )


def _make_release(task_id: kernel.TaskId, idx: int = 1) -> ReleaseDueRecord:
    return ReleaseDueRecord(
        effect_id=f"rel-{idx}",
        acquisition_id=kernel.AcquisitionId(f"acq-rel-{idx}"),
        machine_name=kernel.MachineName("gpu-01"),
        attempt_id=kernel.AttemptId(task_id=task_id, attempt_number=1),
        fencing_token=kernel.FencingToken(1),
        reason="unconsumed_superseded",
        source_tx_id=kernel.TxId(f"src-rel-{idx}"),
        source_rev=1,
        payload_digest=_digest(f"rel-{idx}"),
    )


def _create_task(
    env: dict[str, Any],
    task_id_str: str,
    *,
    phase: str = "succeeded",
    group_name: str | None = None,
    machines: tuple[str, ...] = ("gpu-01",),
    active_claim: TaskActiveClaim | None = None,
    current_attempt: TaskCurrentAttempt | None = None,
    detached: tuple[DetachedAttemptEntry, ...] = (),
    releases: tuple[ReleaseDueRecord, ...] = (),
    last_archive_ref: TaskArchiveRef | None = None,
    next_attempt_number: int = 2,
    fencing_epoch: int = 1,
) -> TaskAggregate:
    tid = _tid(task_id_str)
    spec_payload = {"command": ["echo", "ok"]}
    spec_ref = TaskSpecRef(
        lane=kernel.Lane.GPU,
        requested_gpus=1,
        requested_cpus=None,
        working_directory="/tmp",
        spec_digest=kernel.Digest(storage.canonical_json_digest(spec_payload)),
        inline_spec=spec_payload,
    )
    placement = (
        kernel.TaskPlacement(mode=kernel.PlacementMode.GROUP, machines=())
        if group_name is not None
        else kernel.TaskPlacement(
            mode=kernel.PlacementMode.MACHINES,
            machines=tuple(kernel.MachineName(m) for m in machines),
        )
    )
    actor = _cli_actor()
    agg = TaskAggregate(
        task_id=tid,
        name=f"task-{task_id_str}",
        created_at=_UTC_STR,
        updated_at=_UTC_STR,
        phase=phase,  # type: ignore[arg-type]
        phase_changed_at=_UTC_STR,
        spec_ref=spec_ref,
        placement=placement,
        scheduling=TaskSchedulingState(queue_rank=1),
        actor=TaskActor.from_verified(actor),
        group_name=None if group_name is None else kernel.GroupName(group_name),
        group_seq=1 if group_name is not None else None,
        submission_op_id=kernel.OperationId(f"sub-{tid.value}"),
        fencing_epoch=fencing_epoch,
        next_attempt_number=next_attempt_number,
        active_claim=active_claim,
        current_attempt=current_attempt,
        last_archive_ref=last_archive_ref,
        detached_live_attempts=DetachedAttemptsState(hot=detached),
        pending_releases=PendingReleasesState(hot=releases),
    )
    tx_id = kernel.TxId(f"init-{tid.value}")
    res = env["tasks"].publish_task_via_tx(
        env["tx"],
        tid,
        expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
        tx_id=tx_id,
        build_update=lambda _cur: (agg, lambda: None, ()),
        actor=actor,
        updated_at=_UTC_STR,
    )
    assert res.outcome == "won" and res.task is not None
    return res.task


def _write_task_archives(env: dict[str, Any], task_id: kernel.TaskId) -> TaskArchiveRef:
    tasks: TaskCellStore = env["tasks"]
    # Archive 1: flat claim shape (from execution_claim.py) + attempt without top-level machine_name.
    c1_payload = {
        "task_id": task_id.value,
        "attempt_id": kernel.AttemptId(task_id=task_id, attempt_number=1).value,
        "fencing_token": 1,
        "machine_name": "gpu-01",
    }
    a1_payload = {
        "task_id": task_id.value,
        "attempt_id": kernel.AttemptId(task_id=task_id, attempt_number=1).value,
        "attempt_number": 1,
        "fencing_token": 1,
    }
    c1 = tasks.write_claim_archive(task_id, 1, kernel.TxId("tx-c1"), c1_payload)
    a1 = tasks.write_attempt_archive(task_id, 1, kernel.TxId("tx-c1"), a1_payload)
    # Archive 2: nested claim shape (from execution_lifecycle.py) on retired gpu-02.
    tasks.write_claim_archive(
        task_id,
        2,
        kernel.TxId("tx-c2"),
        {
            "task_id": task_id.value,
            "claim": {
                "machine_name": "gpu-02",
                "attempt_id": kernel.AttemptId(task_id=task_id, attempt_number=2).value,
                "fencing_token": 2,
            },
        },
    )
    # Archive 3: attempt on unregistered gpu-03.
    tasks.write_attempt_archive(
        task_id,
        3,
        kernel.TxId("tx-c3"),
        {
            "task_id": task_id.value,
            "attempt_id": kernel.AttemptId(task_id=task_id, attempt_number=3).value,
            "attempt_number": 3,
            "fencing_token": 3,
            "machine_name": "gpu-03",
        },
    )
    attempt_ref = f"attempts/{task_id.value}/{a1.name}"
    claim_ref = f"claims/archive/{task_id.value}/{c1.name}"
    pair_digest = kernel.Digest(
        storage.canonical_json_digest(
            {
                "attempt_ref": attempt_ref,
                "claim_ref": claim_ref,
                "attempt_digest": storage.canonical_json_digest(a1_payload),
                "claim_digest": storage.canonical_json_digest(c1_payload),
            }
        )
    )
    return TaskArchiveRef(attempt_ref=attempt_ref, claim_ref=claim_ref, digest=pair_digest)


def _write_logs_and_progress(env: dict[str, Any], task_id: kernel.TaskId) -> None:
    layout: ProjectLayout = env["layout"]
    log_dir = layout.task_logs_dir(task_id)
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / f"{task_id.value}-attempt-1.log").write_text("train log\n", encoding="utf-8")
    prog_dir = layout.task_progress_dir(task_id)
    prog_dir.mkdir(parents=True, exist_ok=True)
    (prog_dir / f"{task_id.value}-attempt-1.json").write_text('{"step": 10}\n', encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Exports & prepare_task_cleanup
# ---------------------------------------------------------------------------


def test_exports_are_clean_and_no_private_symbols() -> None:
    expected = {
        "CleanupProofKind",
        "CleanupPrepareRequest",
        "CleanupPrepared",
        "CleanupAckRequest",
        "CleanupAckOutcome",
        "FinalizeTaskCleanupStepRequest",
        "CleanupService",
    }
    assert expected.issubset(set(cleanup_mod.__all__))
    assert all(not name.startswith("_") for name in cleanup_mod.__all__)
    assert CleanupProofKind is not None


def test_prepare_blocks_non_terminal_live_and_dependent_tasks(tmp_path: Path) -> None:
    env = _init_env(tmp_path)
    service: CleanupService = env["service"]
    actor = _cli_actor()

    for bad_phase in ("queued", "running", "blocked"):
        t = _create_task(env, f"t-phase-{bad_phase}", phase=bad_phase)
        with pytest.raises(kernel.ConflictError, match="not terminal"):
            service.prepare_task_cleanup(CleanupPrepareRequest(task_id=t.task_id), actor=actor)

    t_claim = _create_task(env, "t-claim", active_claim=_make_claim(_tid("t-claim")))
    with pytest.raises(kernel.ConflictError, match="active claim"):
        service.prepare_task_cleanup(CleanupPrepareRequest(task_id=t_claim.task_id), actor=actor)

    t_att = _create_task(env, "t-att", current_attempt=_make_attempt(_tid("t-att")))
    with pytest.raises(kernel.ConflictError, match="current attempt"):
        service.prepare_task_cleanup(CleanupPrepareRequest(task_id=t_att.task_id), actor=actor)

    t_det = _create_task(env, "t-det", detached=(_make_detached(_tid("t-det")),))
    with pytest.raises(kernel.ConflictError, match="detached"):
        service.prepare_task_cleanup(CleanupPrepareRequest(task_id=t_det.task_id), actor=actor)

    t_rel = _create_task(env, "t-rel", releases=(_make_release(_tid("t-rel")),))
    with pytest.raises(kernel.ConflictError, match="pending release"):
        service.prepare_task_cleanup(CleanupPrepareRequest(task_id=t_rel.task_id), actor=actor)

    # Terminal direct dependent STILL blocks cleanup of its prerequisite!
    prereq = _create_task(env, "t-prereq", phase="succeeded")
    child = _create_task(env, "t-child", phase="succeeded")
    env["deps"].register_submission_edges(
        {child.task_id: (prereq.task_id,)},
        tx_id=kernel.TxId("sub-edge-1"),
        actor=actor,
    )
    with pytest.raises(kernel.ConflictError, match="direct dependents"):
        service.prepare_task_cleanup(CleanupPrepareRequest(task_id=prereq.task_id), actor=actor)


def test_prepare_exemptions_guarded_waiver_and_idempotency(tmp_path: Path) -> None:
    env = _init_env(tmp_path)
    service: CleanupService = env["service"]
    actor = _cli_actor()

    _register_machine(env, "gpu-01", status="eligible")
    _register_machine(env, "gpu-02", status="retired")
    _register_machine(env, "gpu-04", status="superseded")

    tid = _tid("t-exempt")
    arch_ref = _write_task_archives(env, tid)
    _create_task(env, "t-exempt", phase="succeeded", last_archive_ref=arch_ref, next_attempt_number=4, fencing_epoch=3)

    # Empty waiver reason rejected.
    with pytest.raises(kernel.ValidationError, match="waiver_reason|Waiver"):
        CleanupPrepareRequest(
            task_id=tid,
            operator_waived_unregistered_machine={"gpu-03": "   "},
        )

    # Waiving live eligible machine is ALWAYS rejected!
    with pytest.raises(kernel.ConflictError, match="eligible"):
        service.prepare_task_cleanup(
            CleanupPrepareRequest(
                task_id=tid,
                operator_waived_unregistered_machine={"gpu-01": "trying to bypass live peer"},
            ),
            actor=actor,
        )

    # Without waiver, unregistered gpu-03 stays in required_machines (while retired/superseded auto-exempt).
    tid_unwaived = _tid("t-unwaived")
    _create_task(env, "t-unwaived", phase="failed")
    prep_unwaived = service.prepare_task_cleanup(
        CleanupPrepareRequest(
            task_id=tid_unwaived,
            participating_machines=(
                kernel.MachineName("gpu-01"),
                kernel.MachineName("gpu-02"),
                kernel.MachineName("gpu-03"),
                kernel.MachineName("gpu-04"),
            ),
        ),
        actor=actor,
    )
    assert prep_unwaived.required_machines == (
        kernel.MachineName("gpu-01"),
        kernel.MachineName("gpu-02"),
        kernel.MachineName("gpu-03"),
        kernel.MachineName("gpu-04"),
    )
    assert prep_unwaived.acknowledgements["gpu-02"]["waived"] is True
    assert prep_unwaived.acknowledgements["gpu-02"]["waived_reason"] == "machine_retired"
    assert prep_unwaived.acknowledgements["gpu-04"]["waived"] is True
    assert prep_unwaived.acknowledgements["gpu-04"]["waived_reason"] == "machine_superseded"
    assert "gpu-03" not in prep_unwaived.acknowledgements

    # With guarded waiver, gpu-03 stays in required_machines and receives L1 waiver acknowledgement.
    prep = service.prepare_task_cleanup(
        CleanupPrepareRequest(
            task_id=tid,
            participating_machines=(kernel.MachineName("gpu-04"),),
            operator_waived_unregistered_machine={"gpu-03": "host decommissioned prior to registry"},
        ),
        actor=actor,
        updated_at=_UTC_STR,
    )
    assert isinstance(prep, CleanupPrepared)
    assert prep.created is True
    assert prep.required_machines == (
        kernel.MachineName("gpu-01"),
        kernel.MachineName("gpu-02"),
        kernel.MachineName("gpu-03"),
        kernel.MachineName("gpu-04"),
    )
    assert prep.expected_attempt_ids_by_machine["gpu-01"] == frozenset(
        {kernel.AttemptId(task_id=tid, attempt_number=1)}
    )
    assert prep.acknowledgements["gpu-02"]["waived"] is True
    assert prep.acknowledgements["gpu-02"]["waived_reason"] == "machine_retired"
    assert prep.acknowledgements["gpu-04"]["waived"] is True
    assert prep.acknowledgements["gpu-04"]["waived_reason"] == "machine_superseded"
    assert prep.acknowledgements["gpu-03"]["waived"] is True
    assert prep.acknowledgements["gpu-03"]["waived_reason"] == "operator_waived_unregistered_machine"
    assert prep.acknowledgements["gpu-03"]["operator_waiver_reason"] == "host decommissioned prior to registry"

    task_after = env["tasks"].read_task(tid)
    assert task_after is not None
    assert task_after.control.cleanup_pending is True
    assert task_after.control.cleanup_op_id == prep.obligation_id
    assert task_after.rev == prep.final_task_rev
    assert any(d.op_kind == "prepare_task_cleanup" for d in task_after.tx_decisions.hot.values())

    # Idempotent replay returns existing obligation with created=False.
    replay = service.prepare_task_cleanup(CleanupPrepareRequest(task_id=tid), actor=actor)
    assert replay.created is False
    assert replay.obligation_id == prep.obligation_id

    # Capability check rejects RUNNER and CLI_DRAIN.
    with pytest.raises(kernel.CapabilityDeniedError):
        service.prepare_task_cleanup(CleanupPrepareRequest(task_id=tid), actor=_runner_actor())
    with pytest.raises(kernel.CapabilityDeniedError):
        service.prepare_task_cleanup(CleanupPrepareRequest(task_id=tid), actor=_drain_actor())


# ---------------------------------------------------------------------------
# 2. record_cleanup_ack (AD-02)
# ---------------------------------------------------------------------------


def test_record_cleanup_ack_ad02_validation_and_idempotency(tmp_path: Path) -> None:
    env = _init_env(tmp_path)
    service: CleanupService = env["service"]
    cli = _cli_actor()
    _register_machine(env, "gpu-01", status="eligible")
    _register_machine(env, "gpu-02", status="eligible")

    tid = _tid("t-ack")
    a1 = kernel.AttemptId(task_id=tid, attempt_number=1)
    a2 = kernel.AttemptId(task_id=tid, attempt_number=2)
    _create_task(env, "t-ack", phase="cancelled")

    prep = service.prepare_task_cleanup(
        CleanupPrepareRequest(
            task_id=tid,
            participating_machines=(kernel.MachineName("gpu-01"), kernel.MachineName("gpu-02")),
            expected_attempt_ids_by_machine={
                "gpu-01": frozenset({a1, a2}),
                "gpu-02": frozenset({a1}),
            },
        ),
        actor=cli,
        updated_at=_UTC_STR,
    )

    # Hard reject "none_present", unknown proof_kind, blank receipt_id, invalid digest.
    for bad_kind in ("none_present", "magic_proof", ""):
        with pytest.raises(kernel.ValidationError, match="proof_kind"):
            CleanupAckRequest(
                obligation_id=prep.obligation_id,
                task_id=tid,
                machine_name=kernel.MachineName("gpu-01"),
                proof_kind=bad_kind,  # type: ignore[arg-type]
                receipt_id="rcpt-1",
                receipt_digest=_digest("r1"),
                verified_attempt_ids=frozenset({a1, a2}),
                acknowledged_at=_UTC_STR,
            )

    with pytest.raises(kernel.ValidationError, match="receipt_id"):
        CleanupAckRequest(
            obligation_id=prep.obligation_id,
            task_id=tid,
            machine_name=kernel.MachineName("gpu-01"),
            proof_kind="cleanup_receipt",
            receipt_id="   ",
            receipt_digest=_digest("r1"),
            verified_attempt_ids=frozenset({a1, a2}),
            acknowledged_at=_UTC_STR,
        )

    with pytest.raises(kernel.ValidationError):
        kernel.Digest("not-64-hex")

    # Bypass __post_init__ to prove record_cleanup_ack itself refuses none_present.
    bypass_req = CleanupAckRequest(
        obligation_id=prep.obligation_id,
        task_id=tid,
        machine_name=kernel.MachineName("gpu-01"),
        proof_kind="cleanup_receipt",
        receipt_id="rcpt-bypass",
        receipt_digest=_digest("bypass"),
        verified_attempt_ids=frozenset({a1, a2}),
        acknowledged_at=_UTC_STR,
    )
    object.__setattr__(bypass_req, "proof_kind", "none_present")
    bypass_out = service.record_cleanup_ack(bypass_req, actor=_worker_live_actor())
    assert bypass_out.status == "rejected"
    assert bypass_out.reason is not None

    # Incomplete verified_attempt_ids rejected.
    incomplete = service.record_cleanup_ack(
        CleanupAckRequest(
            obligation_id=prep.obligation_id,
            task_id=tid,
            machine_name=kernel.MachineName("gpu-01"),
            proof_kind="cleanup_receipt",
            receipt_id="rcpt-incomplete",
            receipt_digest=_digest("incomplete"),
            verified_attempt_ids=frozenset({a1}),
            acknowledged_at=_UTC_STR,
        ),
        actor=_worker_live_actor(),
    )
    assert incomplete.status == "rejected"
    assert incomplete.reason == ProjectReasonCode.VALIDATION_FAILED.to_reason_ref()

    # Valid cleanup_receipt on gpu-01 via WORKER(LIVE_AGENT).
    ack1 = CleanupAckRequest(
        obligation_id=prep.obligation_id,
        task_id=tid,
        machine_name=kernel.MachineName("gpu-01"),
        proof_kind="cleanup_receipt",
        receipt_id="rcpt-gpu-01",
        receipt_digest=_digest("gpu-01"),
        verified_attempt_ids=frozenset({a1, a2}),
        acknowledged_at=_UTC_STR,
    )
    out1 = service.record_cleanup_ack(ack1, actor=_worker_live_actor("gpu-01"))
    assert out1 == CleanupAckOutcome("recorded", prep.obligation_id, kernel.MachineName("gpu-01"), False)

    # Idempotent replay returns already_recorded with zero mutation.
    obl_before = env["obligations"].read_obligation_item(prep.obligation_id)
    out1_replay = service.record_cleanup_ack(ack1, actor=_worker_live_actor("gpu-01"))
    obl_after = env["obligations"].read_obligation_item(prep.obligation_id)
    assert out1_replay == CleanupAckOutcome("already_recorded", prep.obligation_id, kernel.MachineName("gpu-01"), False)
    assert obl_before is not None and obl_after is not None and obl_after.rev == obl_before.rev

    # Conflicting replay rejected.
    conflict = service.record_cleanup_ack(
        CleanupAckRequest(
            obligation_id=prep.obligation_id,
            task_id=tid,
            machine_name=kernel.MachineName("gpu-01"),
            proof_kind="cleanup_receipt",
            receipt_id="rcpt-gpu-01-DIFFERENT",
            receipt_digest=_digest("gpu-01-diff"),
            verified_attempt_ids=frozenset({a1, a2}),
            acknowledged_at=_UTC_STR,
        ),
        actor=_live_agent_actor("gpu-01"),
    )
    assert conflict.status == "rejected"
    assert conflict.reason == ProjectReasonCode.OBLIGATION_CONFLICT.to_reason_ref()

    # Valid verified_no_local_residue on gpu-02 via CLI_DRAIN completes all required acks.
    ack2 = CleanupAckRequest(
        obligation_id=prep.obligation_id,
        task_id=tid,
        machine_name=kernel.MachineName("gpu-02"),
        proof_kind="verified_no_local_residue",
        receipt_id="rcpt-gpu-02-zero",
        receipt_digest=_digest("gpu-02"),
        verified_attempt_ids=frozenset({a1}),
        acknowledged_at=_UTC_STR,
    )
    out2 = service.record_cleanup_ack(ack2, actor=_drain_actor("gpu-02"))
    assert out2 == CleanupAckOutcome("recorded", prep.obligation_id, kernel.MachineName("gpu-02"), True)
    obl_ready = env["obligations"].read_obligation_item(prep.obligation_id)
    assert obl_ready is not None
    assert obl_ready.phase == "ready_to_finalize"
    assert obl_ready.state == "PENDING"

    # RUNNER denied.
    with pytest.raises(kernel.CapabilityDeniedError):
        service.record_cleanup_ack(ack2, actor=_runner_actor())


# ---------------------------------------------------------------------------
# 3. finalize_task_cleanup_step (B6 tombstone-first, ScopeFence, lock order)
# ---------------------------------------------------------------------------


def test_finalize_waits_then_tombstone_first_crash_resume_and_locks(tmp_path: Path) -> None:
    env = _init_env(tmp_path, spy_locks=True)
    service: CleanupService = env["service"]
    layout: ProjectLayout = env["layout"]
    locks: _SpyLockManager = env["locks"]
    sink: _RecordingSink = env["sink"]
    cli = _cli_actor()
    _register_machine(env, "gpu-01", status="eligible")

    prereq = _create_task(env, "t-fin-prereq", phase="succeeded")
    tid = _tid("t-fin")
    arch_ref = _write_task_archives(env, tid)
    _write_logs_and_progress(env, tid)
    _create_task(env, "t-fin", phase="succeeded", last_archive_ref=arch_ref, next_attempt_number=4, fencing_epoch=2)
    env["deps"].register_submission_edges(
        {tid: (prereq.task_id,)},
        tx_id=kernel.TxId("sub-fin-edge"),
        actor=cli,
    )

    prep = service.prepare_task_cleanup(
        CleanupPrepareRequest(
            task_id=tid,
            participating_machines=(kernel.MachineName("gpu-01"),),
            operator_waived_unregistered_machine={"gpu-03": "decommissioned"},
        ),
        actor=cli,
        updated_at=_UTC_STR,
    )
    # gpu-02 wasn't registered so register retired? Wait, archive created gpu-02 unregistered so waive it.
    if kernel.MachineName("gpu-02") in prep.required_machines:
        ack_g2 = service.record_cleanup_ack(
            CleanupAckRequest(
                obligation_id=prep.obligation_id,
                task_id=tid,
                machine_name=kernel.MachineName("gpu-02"),
                proof_kind="verified_no_local_residue",
                receipt_id="rcpt-g2",
                receipt_digest=_digest("g2"),
                verified_attempt_ids=prep.expected_attempt_ids_by_machine.get("gpu-02", frozenset()),
                acknowledged_at=_UTC_STR,
            ),
            actor=_drain_actor("gpu-02"),
        )
        assert ack_g2.status == "recorded"

    # Before gpu-01 acknowledges: waiting WITHOUT tombstone or deletions.
    wait_res = service.finalize_task_cleanup_step(
        FinalizeTaskCleanupStepRequest(obligation_id=prep.obligation_id, task_id=tid),
        budget=_make_budget(),
        actor=cli,
    )
    assert wait_res.status == "waiting"
    assert wait_res.wait_scope == kernel.WaitScope.PEER_LOCAL
    assert wait_res.idle_blocking is False
    assert not env["tasks"].has_tombstone(tid)
    assert layout.task_dir(tid).exists()

    # Now ack gpu-01.
    ack_res = service.record_cleanup_ack(
        CleanupAckRequest(
            obligation_id=prep.obligation_id,
            task_id=tid,
            machine_name=kernel.MachineName("gpu-01"),
            proof_kind="cleanup_receipt",
            receipt_id="rcpt-g1",
            receipt_digest=_digest("g1"),
            verified_attempt_ids=prep.expected_attempt_ids_by_machine["gpu-01"],
            acknowledged_at=_UTC_STR,
        ),
        actor=_worker_live_actor("gpu-01"),
    )
    assert ack_res.all_required_acknowledged is True

    # Crash right after immutable tombstone write!
    class _CrashAfterTombstone(RuntimeError):
        pass

    def _boom(stage: str) -> None:
        if stage == "after_tombstone":
            raise _CrashAfterTombstone(stage)

    with pytest.raises(_CrashAfterTombstone):
        service.finalize_task_cleanup_step(
            FinalizeTaskCleanupStepRequest(obligation_id=prep.obligation_id, task_id=tid, cleaned_at=_UTC_STR),
            budget=_make_budget(),
            actor=cli,
            failpoint=_boom,
        )
    # Tombstone MUST exist while task directories remain untouched.
    tombstone = env["tasks"].read_tombstone(tid, ensure_durable=True)
    assert tombstone is not None
    assert tombstone.final_task_rev == prep.final_task_rev
    assert layout.task_dir(tid).exists()
    assert layout.attempt_archive_dir(tid).exists()
    assert layout.task_progress_dir(tid).exists()

    # Clear lock spy & sink before resuming across bounded WorkBudget slices.
    locks.acquire_log.clear()
    sink.events.clear()
    sink.held_during_emit.clear()
    task_lock_path = layout.task_lock_file(tid)
    assert task_lock_path.exists()

    # Resume with tight budget=2 items so multiple calls are required!
    step_results = []
    for _ in range(30):
        res = service.finalize_task_cleanup_step(
            FinalizeTaskCleanupStepRequest(obligation_id=prep.obligation_id, task_id=tid, cleaned_at=_UTC_STR),
            budget=_make_budget(items_limit=2, ops_limit=4),
            actor=_drain_actor(),
        )
        step_results.append(res)
        if res.status == "completed":
            break
    assert step_results[0].status == "progressed"
    assert step_results[-1].status == "completed"

    # All 5 task directories gone; tombstone and lock files preserved!
    assert env["tasks"].has_tombstone(tid)
    for d in (
        layout.attempt_archive_dir(tid),
        layout.task_claim_archive_dir(tid),
        layout.task_logs_dir(tid),
        layout.task_progress_dir(tid),
        layout.task_dir(tid),
    ):
        assert not d.exists()
    assert task_lock_path.exists()
    assert layout.progress_lock_file(tid).exists()

    # Outgoing edge removed from dependency graph.
    assert not env["deps"].has_live_dependents(prereq.task_id)

    # ScopeFence intents on ready:<owner>, obs:<shard>, dep:<shard> carry permanent_delete=True, min_source_rev=final_task_rev.
    owner_scope = ready_owner_scope_key(
        kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(kernel.MachineName("gpu-01"),))
    )
    obs_scope = observation_shard_scope_key(tid)
    dep_scope = dependency_shard_scope_key(tid)
    for sk in (owner_scope, obs_scope, dep_scope):
        intents = env["scope_fences"].iter_pending_intents(sk)
        matching = [i for i in intents if i.subject_id == tid.value and i.op_kind == "task_cleanup"]
        assert matching, f"Missing task_cleanup intent in scope {sk.value}"
        assert all(i.permanent_delete is True for i in matching)
        assert all(i.min_source_rev == prep.final_task_rev.value for i in matching)

    # Lock spy confirms progress-v3/<id>/ cleaned strictly under 10(SH) -> 50(EX) -> 75(EX)!
    progress_acqs = [entry for entry in locks.acquire_log if any(rank == 75 for rank, _path, _mode in entry)]
    assert progress_acqs
    for entry in progress_acqs:
        assert [(rank, mode) for rank, _path, mode in entry] == [
            (10, "shared"),
            (50, "exclusive"),
            (75, "exclusive"),
        ]

    # TaskCleanedEvent emitted post-lock (zero held locks) with final_task_rev!
    cleaned_events = [e for e in sink.events if isinstance(e, TaskCleanedEvent)]
    assert len(cleaned_events) == 1
    assert cleaned_events[0].task_id == tid
    assert cleaned_events[0].final_task_rev == prep.final_task_rev
    assert all(held == () for held in sink.held_during_emit)
    assert any(isinstance(e, DependencyGraphUpdatedEvent) for e in sink.events)


# ---------------------------------------------------------------------------
# 4. Closed GC primitives
# ---------------------------------------------------------------------------


def test_gc_unreferenced_blob_delegates_ab01_and_checks_cap(tmp_path: Path) -> None:
    env = _init_env(tmp_path)
    service: CleanupService = env["service"]
    blobs: ProjectBlobStore = env["blobs"]
    layout: ProjectLayout = env["layout"]
    cli = _cli_actor()

    ref = blobs.put_json({"hello": "orphan"})
    blob_ref_str = format_blob_ref(ref.sha256)
    st = blobs.stat_blob(blob_ref_str)
    assert st is not None
    sub_stamp = storage.directory_stamp(layout.submissions_dir)
    proof = ClosedAuditProof(
        audit_id="audit-1",
        captured_at=_UTC_STR,
        submissions_dir_stamp=sub_stamp,
        unreferenced_digests=frozenset({kernel.Digest(ref.sha256)}),
    )

    with pytest.raises(kernel.CapabilityDeniedError):
        service.gc_unreferenced_blob(
            blob_ref_str,
            audit_proof=proof,
            expected_stat=st,
            expected_submissions_dir_stamp=sub_stamp,
            actor=_runner_actor(),
        )

    # Stale stat refused (zero deletion).
    refused = service.gc_unreferenced_blob(
        blob_ref_str,
        audit_proof=proof,
        expected_stat=(st.st_dev, st.st_ino, st.st_ctime_ns + 1),
        expected_submissions_dir_stamp=sub_stamp,
        actor=cli,
    )
    assert refused is False
    assert layout.blob_file(ref.sha256).exists()

    # Changed submissions_dir_stamp refused (AB-01).
    stale_stamp = storage.DirectoryStamp(sub_stamp.dev, sub_stamp.ino, sub_stamp.ctime_ns + 1)
    refused_stamp = service.gc_unreferenced_blob(
        blob_ref_str,
        audit_proof=proof,
        expected_stat=st,
        expected_submissions_dir_stamp=stale_stamp,
        actor=cli,
    )
    assert refused_stamp is False
    assert layout.blob_file(ref.sha256).exists()

    # Valid proof deletes blob.
    deleted = service.gc_unreferenced_blob(
        blob_ref_str,
        audit_proof=proof,
        expected_stat=st,
        expected_submissions_dir_stamp=sub_stamp,
        actor=cli,
    )
    assert deleted is True
    assert not layout.blob_file(ref.sha256).exists()


def test_gc_orphan_task_artifact_protects_winning_refs_and_rejects_traversal(tmp_path: Path) -> None:
    env = _init_env(tmp_path)
    service: CleanupService = env["service"]
    tasks: TaskCellStore = env["tasks"]
    layout: ProjectLayout = env["layout"]
    cli = _cli_actor()

    tid = _tid("t-gc-art")
    base = _create_task(env, "t-gc-art", phase="running")

    # Spill 5 detached attempts and 5 pending releases so both detached/ and releases/ have winning-referenced pages.
    det_items = tuple(_make_detached(tid, n) for n in range(1, 6))
    rel_items = tuple(_make_release(tid, n) for n in range(1, 6))
    updated, pre_commit = tasks.prepare_overflows(
        base,
        tx_id=kernel.TxId("tx-det-rel-spill"),
        add_detached=det_items,
        add_releases=rel_items,
        updated_at=_UTC_STR,
    )
    res = tasks.publish_task_via_tx(
        env["tx"],
        tid,
        expected_rev=kernel.ExpectedRevision(base.rev),  # type: ignore[arg-type]
        tx_id=kernel.TxId("tx-det-rel-spill"),
        build_update=lambda _cur: (updated, pre_commit, ()),
        actor=cli,
        updated_at=_UTC_STR,
    )
    assert res.outcome == "won" and res.task is not None
    win_det_root = res.task.detached_live_attempts.detached_attempts_root
    win_rel_root = res.task.pending_releases.pending_releases_root
    assert win_det_root is not None and win_rel_root is not None

    # Winning-referenced detached & release pages MUST NOT be deleted!
    assert service.gc_orphan_task_artifact(tid, f"tasks/{tid.value}/{win_det_root.page_ref}", actor=cli) is False
    assert (layout.task_dir(tid) / win_det_root.page_ref).exists()
    assert service.gc_orphan_task_artifact(tid, f"tasks/{tid.value}/{win_rel_root.page_ref}", actor=cli) is False
    assert (layout.task_dir(tid) / win_rel_root.page_ref).exists()

    # Spill tx_decisions past 32 items to verify cold_index_root + indexed cold decision protection!
    cur_task = res.task
    evicted_tx_id: kernel.TxId | None = None
    for idx in range(1, 35):
        tx_id = kernel.TxId(f"dec-fill-{idx:03d}")
        target_rev = cur_task.rev.value + 1  # type: ignore[union-attr]
        rec = TxDecisionRecord(
            tx_id=tx_id,
            subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
            op_kind="noop",
            outcome="committed",
            commit_nonce=secrets.token_hex(16),
            input_digest=_digest(f"dec-{idx}"),
            rev=target_rev,
        )
        nxt, pre = tasks.prepare_overflows(cur_task, tx_id=tx_id, add_decisions=(rec,), updated_at=_UTC_STR)
        pub = tasks.publish_task_via_tx(
            env["tx"],
            tid,
            expected_rev=kernel.ExpectedRevision(cur_task.rev),  # type: ignore[arg-type]
            tx_id=tx_id,
            build_update=lambda _c, _nxt=nxt, _pre=pre: (_nxt, _pre, ()),
            actor=cli,
            updated_at=_UTC_STR,
        )
        assert pub.outcome == "won" and pub.task is not None
        if idx == 33:
            evicted_tx_id = kernel.TxId("dec-fill-001")
        cur_task = pub.task
    assert evicted_tx_id is not None
    assert cur_task.tx_decisions.cold_index_root is not None
    cold_idx_ref = f"tasks/{tid.value}/{cur_task.tx_decisions.cold_index_root.page_ref}"
    cold_dec_ref = f"tasks/{tid.value}/decisions/{evicted_tx_id.value}.json"
    assert service.gc_orphan_task_artifact(tid, cold_idx_ref, actor=cli) is False
    assert service.gc_orphan_task_artifact(tid, cold_dec_ref, actor=cli) is False
    assert layout.task_decision_file(tid, evicted_tx_id).exists()

    # Unreferenced orphan files under detached/ and decisions/ ARE deleted!
    orphan_file = layout.task_detached_dir(tid) / "p999999.deadbeefdeadbeef.11111111.json"
    orphan_file.write_text("{}", encoding="utf-8")
    assert service.gc_orphan_task_artifact(tid, f"tasks/{tid.value}/detached/{orphan_file.name}", actor=cli) is True
    assert not orphan_file.exists()

    orphan_dec = layout.task_decisions_dir(tid) / "orphan-dec.json"
    orphan_dec.write_text("{}", encoding="utf-8")
    assert service.gc_orphan_task_artifact(tid, f"tasks/{tid.value}/decisions/{orphan_dec.name}", actor=cli) is True
    assert not orphan_dec.exists()

    # Traversal, wrong task, absolute path, and symlink rejected.
    for bad_ref in (
        f"tasks/{tid.value}/detached/../v0000000001.json",
        f"/tasks/{tid.value}/detached/x.json",
        "tasks/other-task/detached/x.json",
        f"tasks/{tid.value}/v0000000001.json",
    ):
        with pytest.raises(kernel.ValidationError):
            service.gc_orphan_task_artifact(tid, bad_ref, actor=cli)

    sym_path = layout.task_detached_dir(tid) / "sym.json"
    sym_path.symlink_to(layout.identity_file)
    with pytest.raises(storage.SymlinkRejectedError):
        service.gc_orphan_task_artifact(tid, f"tasks/{tid.value}/detached/sym.json", actor=cli)


def test_compact_authority_cell_and_gc_closed_tmp_generation(tmp_path: Path) -> None:
    env = _init_env(tmp_path)
    service: CleanupService = env["service"]
    layout: ProjectLayout = env["layout"]
    cli = _cli_actor()

    # Missing lock file returns 0 cleanly.
    assert (
        service.compact_authority_cell(
            "task",
            _tid("t-never-existed").value,
            budget=_make_budget(),
            actor=cli,
        )
        == 0
    )

    with pytest.raises(kernel.ValidationError):
        service.compact_authority_cell("unknown_kind", "x", budget=_make_budget(), actor=cli)

    # Advance a scope cell past no_compact_depth (128) to rev 133 and compact with budget=2.
    sk = kernel.ScopeKey("obs:00")
    staging = storage.StagingArea(layout.tmp_dir, "test", "gen1")
    scope_cell = storage.VersionedCasCell(
        layout.scope_dir(sk),
        staging,
        max_bytes=layout.SCOPE_FENCE_MAX_BYTES,
        lock_key=env["locks"].scope_key(sk),
    )
    prev_rev = 0
    inc: str | None = None
    with env["locks"].acquire_specs(
        (
            LockSpec(env["locks"].schema_key(), "shared", create=False),
            LockSpec(env["locks"].scope_key(sk), "exclusive"),
        )
    ):
        for i in range(1, 134):
            out = scope_cell.cas_publish(
                prev_rev,
                {"step": i},
                tx_id=f"tx-s-{i}",
                commit_nonce=secrets.token_hex(16),
                causal_chain_verifier=lambda hr, _t, n, _r=i: scope_cell.verify_hash_chain_membership(hr, _r, n),
                expected_incarnation=inc,
            )
            assert isinstance(out, storage.Won)
            prev_rev = out.proof.rev
            inc = out.proof.cell_incarnation

    swept_first = service.compact_authority_cell(
        "scope",
        sk.value,
        budget=_make_budget(items_limit=2, ops_limit=10),
        actor=cli,
    )
    assert swept_first == 2
    swept_rest = service.compact_authority_cell(
        "scope",
        sk.value,
        budget=_make_budget(items_limit=200, ops_limit=400),
        actor=cli,
    )
    assert swept_rest == 129
    assert scope_cell.read_version(133).snapshot.rev == 133  # type: ignore[union-attr]

    # gc_closed_tmp_generation removes files within budget and deletes empty generation dir.
    rt_old = _rt("rt-old")
    gen_dir = layout.tmp_dir / rt_old.value / "gen-01"
    gen_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(5):
        (gen_dir / f"part-{idx}.tmp").write_bytes(b"tmp")

    removed_1 = service.gc_closed_tmp_generation(
        rt_old,
        "gen-01",
        budget=_make_budget(items_limit=2, ops_limit=10),
        actor=cli,
    )
    assert removed_1 == 2
    assert gen_dir.exists()

    removed_2 = service.gc_closed_tmp_generation(
        rt_old,
        "gen-01",
        budget=_make_budget(items_limit=10, ops_limit=20),
        actor=cli,
    )
    assert removed_2 == 3
    assert not gen_dir.exists()

    # Traversal and symlink rejected.
    with pytest.raises(kernel.ValidationError):
        service.gc_closed_tmp_generation("../escape", "gen-01", budget=_make_budget(), actor=cli)
    sym_gen = layout.tmp_dir / "rt-sym" / "gen-sym"
    sym_gen.parent.mkdir(parents=True, exist_ok=True)
    sym_gen.symlink_to(tmp_path)
    with pytest.raises(storage.SymlinkRejectedError):
        service.gc_closed_tmp_generation("rt-sym", "gen-sym", budget=_make_budget(), actor=cli)


# ---------------------------------------------------------------------------
# 5. Astra R1 regression coverage (P1 #3–#7, P2 #8–#9)
# ---------------------------------------------------------------------------


def test_prepare_crash_after_task_cas_recovers_frozen_plan_blob(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _init_env(tmp_path)
    service: CleanupService = env["service"]
    obligations: ObligationStore = env["obligations"]
    cli = _cli_actor()
    _register_machine(env, "gpu-01", status="eligible")
    _register_machine(env, "gpu-02", status="eligible")

    tid = _tid("t-r1-p3")
    a1 = kernel.AttemptId(task_id=tid, attempt_number=1)
    a2 = kernel.AttemptId(task_id=tid, attempt_number=2)
    _create_task(env, "t-r1-p3", phase="succeeded")

    orig_enqueue = obligations.enqueue_obligation

    class _CrashBeforeEnqueue(RuntimeError):
        pass

    def _boom_enqueue(**_kwargs: Any) -> Any:
        raise _CrashBeforeEnqueue("simulated crash before enqueue")

    monkeypatch.setattr(obligations, "enqueue_obligation", _boom_enqueue)
    with pytest.raises(_CrashBeforeEnqueue):
        service.prepare_task_cleanup(
            CleanupPrepareRequest(
                task_id=tid,
                participating_machines=(kernel.MachineName("gpu-01"), kernel.MachineName("gpu-02")),
                expected_attempt_ids_by_machine={"gpu-01": frozenset({a1}), "gpu-02": frozenset({a2})},
            ),
            actor=cli,
            updated_at=_UTC_STR,
        )

    # Task CAS committed cleanup_pending + plan_blob_ref, obligation not yet enqueued.
    task_mid = env["tasks"].read_task(tid)
    assert task_mid is not None and task_mid.control.cleanup_pending is True
    prep_dec = next(d for d in task_mid.tx_decisions.hot.values() if d.op_kind == "prepare_task_cleanup")
    assert "plan_blob_ref" in prep_dec.summary and "plan_digest" in prep_dec.summary
    assert obligations.read_obligation_item(task_mid.control.cleanup_op_id) is None  # type: ignore[arg-type]

    # Retry WITHOUT supplemental machines/attempt IDs: must recover the FULL frozen plan!
    monkeypatch.setattr(obligations, "enqueue_obligation", orig_enqueue)

    # Incompatible retry adding an unknown machine must fail with ConflictError.
    with pytest.raises(kernel.ConflictError, match="frozen cleanup plan"):
        service.prepare_task_cleanup(
            CleanupPrepareRequest(
                task_id=tid,
                participating_machines=(kernel.MachineName("gpu-09"),),
            ),
            actor=cli,
            updated_at=_UTC_STR,
        )

    # Incompatible retry trying to waive a frozen required machine must fail.
    with pytest.raises(kernel.ConflictError, match="frozen cleanup plan"):
        service.prepare_task_cleanup(
            CleanupPrepareRequest(
                task_id=tid,
                operator_waived_unregistered_machine={"gpu-02": "late waiver attempt"},
            ),
            actor=cli,
            updated_at=_UTC_STR,
        )

    recovered = service.prepare_task_cleanup(
        CleanupPrepareRequest(task_id=tid),
        actor=cli,
        updated_at=_UTC_STR,
    )
    assert recovered.required_machines == (kernel.MachineName("gpu-01"), kernel.MachineName("gpu-02"))
    assert recovered.expected_attempt_ids_by_machine == {
        "gpu-01": frozenset({a1}),
        "gpu-02": frozenset({a2}),
    }

    # P2 (#3): incompatible requests AFTER obligation is already enqueued MUST also fail with ConflictError!
    with pytest.raises(kernel.ConflictError, match="frozen cleanup plan"):
        service.prepare_task_cleanup(
            CleanupPrepareRequest(
                task_id=tid,
                participating_machines=(kernel.MachineName("gpu-09"),),
            ),
            actor=cli,
            updated_at=_UTC_STR,
        )
    with pytest.raises(kernel.ConflictError, match="frozen cleanup plan"):
        service.prepare_task_cleanup(
            CleanupPrepareRequest(
                task_id=tid,
                expected_attempt_ids_by_machine={
                    "gpu-01": frozenset({kernel.AttemptId(task_id=tid, attempt_number=9)})
                },
            ),
            actor=cli,
            updated_at=_UTC_STR,
        )
    with pytest.raises(kernel.ConflictError, match="frozen cleanup plan"):
        service.prepare_task_cleanup(
            CleanupPrepareRequest(
                task_id=tid,
                operator_waived_unregistered_machine={"gpu-02": "waive after enqueue"},
            ),
            actor=cli,
            updated_at=_UTC_STR,
        )

    # Finalization MUST still wait for both gpu-01 and gpu-02 proofs.
    wait_res = service.finalize_task_cleanup_step(
        FinalizeTaskCleanupStepRequest(obligation_id=recovered.obligation_id, task_id=tid),
        budget=_make_budget(),
        actor=cli,
    )
    assert wait_res.status == "waiting"
    assert not env["tasks"].has_tombstone(tid)


def test_prepare_revalidates_waived_machine_under_machine_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = _init_env(tmp_path)
    service: CleanupService = env["service"]
    locks: ProjectLockManager = env["locks"]
    cli = _cli_actor()

    tid = _tid("t-r1-p4")
    base = _create_task(env, "t-r1-p4", phase="succeeded")
    assert base.rev is not None

    orig_acquire = locks.acquire_specs
    injected = False

    @contextmanager
    def _race_register(specs: Any) -> Any:
        nonlocal injected
        if not injected and any(s.key.rank == 67 for s in specs):
            injected = True
            _register_machine(env, "gpu-03", status="eligible")
        with orig_acquire(specs) as acqs:
            yield acqs

    monkeypatch.setattr(locks, "acquire_specs", _race_register)
    with pytest.raises(kernel.ConflictError, match="eligible"):
        service.prepare_task_cleanup(
            CleanupPrepareRequest(
                task_id=tid,
                participating_machines=(kernel.MachineName("gpu-03"),),
                operator_waived_unregistered_machine={"gpu-03": "thought it was unregistered"},
            ),
            actor=cli,
            updated_at=_UTC_STR,
        )

    assert injected is True
    task_after = env["tasks"].read_task(tid)
    assert task_after is not None
    assert task_after.rev == base.rev
    assert task_after.control.cleanup_pending is False


def test_record_cleanup_ack_binds_actor_machine_name(tmp_path: Path) -> None:
    env = _init_env(tmp_path)
    service: CleanupService = env["service"]
    cli = _cli_actor("gpu-01")
    _register_machine(env, "gpu-01", status="eligible")
    _register_machine(env, "gpu-02", status="eligible")

    tid = _tid("t-r1-p5")
    a1 = kernel.AttemptId(task_id=tid, attempt_number=1)
    _create_task(env, "t-r1-p5", phase="succeeded")

    prep = service.prepare_task_cleanup(
        CleanupPrepareRequest(
            task_id=tid,
            participating_machines=(kernel.MachineName("gpu-01"), kernel.MachineName("gpu-02")),
            expected_attempt_ids_by_machine={"gpu-01": frozenset({a1}), "gpu-02": frozenset({a1})},
        ),
        actor=cli,
        updated_at=_UTC_STR,
    )
    obl_before = env["obligations"].read_obligation_item(prep.obligation_id)
    assert obl_before is not None

    # Submit gpu-02's structurally valid ack using gpu-01's actor -> MUST be rejected!
    spoof_req = CleanupAckRequest(
        obligation_id=prep.obligation_id,
        task_id=tid,
        machine_name=kernel.MachineName("gpu-02"),
        proof_kind="cleanup_receipt",
        receipt_id="rcpt-spoof",
        receipt_digest=_digest("spoof"),
        verified_attempt_ids=frozenset({a1}),
        acknowledged_at=_UTC_STR,
    )
    for bad_actor in (_worker_live_actor("gpu-01"), _drain_actor("gpu-01"), _cli_actor("gpu-01")):
        out = service.record_cleanup_ack(spoof_req, actor=bad_actor)
        assert out.status == "rejected"
        assert out.all_required_acknowledged is False
        assert out.reason == ProjectReasonCode.INVARIANT_VIOLATION.to_reason_ref()

    obl_after = env["obligations"].read_obligation_item(prep.obligation_id)
    assert obl_after is not None and obl_after.rev == obl_before.rev
    assert dict(obl_after.payload.get("acknowledgements", {})) == {}

    # Finalization continues waiting for gpu-02 (even after gpu-01 acks legitimately).
    ack1 = service.record_cleanup_ack(
        CleanupAckRequest(
            obligation_id=prep.obligation_id,
            task_id=tid,
            machine_name=kernel.MachineName("gpu-01"),
            proof_kind="cleanup_receipt",
            receipt_id="rcpt-g1-ok",
            receipt_digest=_digest("g1-ok"),
            verified_attempt_ids=frozenset({a1}),
            acknowledged_at=_UTC_STR,
        ),
        actor=_worker_live_actor("gpu-01"),
    )
    assert ack1.status == "recorded" and ack1.all_required_acknowledged is False
    wait_res = service.finalize_task_cleanup_step(
        FinalizeTaskCleanupStepRequest(obligation_id=prep.obligation_id, task_id=tid),
        budget=_make_budget(),
        actor=cli,
    )
    assert wait_res.status == "waiting"
    assert not env["tasks"].has_tombstone(tid)


def test_finalize_derives_final_task_rev_after_post_prepare_seal(tmp_path: Path) -> None:
    env = _init_env(tmp_path)
    service: CleanupService = env["service"]
    tasks: TaskCellStore = env["tasks"]
    sink: _RecordingSink = env["sink"]
    cli = _cli_actor("gpu-01")
    _register_machine(env, "gpu-01", status="eligible")

    tid = _tid("t-r1-p6")
    _create_task(env, "t-r1-p6", phase="succeeded")
    prep = service.prepare_task_cleanup(
        CleanupPrepareRequest(task_id=tid, participating_machines=(kernel.MachineName("gpu-01"),)),
        actor=cli,
        updated_at=_UTC_STR,
    )
    prep_rev = prep.final_task_rev

    # Simulate reconcile.py sealing another tx_id onto Task AFTER prepare_task_cleanup.
    task_now = tasks.read_task(tid, ensure_durable=True)
    assert task_now is not None and task_now.rev == prep_rev
    seal_tx = kernel.TxId("seal-late-tx-1")
    sealed_rev = prep_rev.value + 1
    seal_dec = TxDecisionRecord(
        tx_id=seal_tx,
        subject_kind=kernel.TxSubjectKind.TERMINAL_ATTEMPT,
        op_kind="resolve_or_seal_tx",
        outcome="sealed_rejected",
        commit_nonce=secrets.token_hex(16),
        input_digest=_digest("sealed"),
        rev=sealed_rev,
    )
    sealed_head, seal_pre = tasks.prepare_overflows(
        task_now,
        tx_id=seal_tx,
        add_decisions=(seal_dec,),
        updated_at=_UTC_STR,
    )
    pub = tasks.publish_task_via_tx(
        env["tx"],
        tid,
        expected_rev=kernel.ExpectedRevision(prep_rev),
        tx_id=seal_tx,
        build_update=lambda _c: (sealed_head, seal_pre, ()),
        actor=cli,
        updated_at=_UTC_STR,
    )
    assert pub.outcome == "won" and pub.winner_rev == kernel.Revision(sealed_rev)

    # Acknowledge gpu-01 and finalize.
    service.record_cleanup_ack(
        CleanupAckRequest(
            obligation_id=prep.obligation_id,
            task_id=tid,
            machine_name=kernel.MachineName("gpu-01"),
            proof_kind="verified_no_local_residue",
            receipt_id="rcpt-g1-seal",
            receipt_digest=_digest("g1-seal"),
            verified_attempt_ids=frozenset(),
            acknowledged_at=_UTC_STR,
        ),
        actor=_drain_actor("gpu-01"),
    )
    sink.events.clear()
    fin = service.finalize_task_cleanup_step(
        FinalizeTaskCleanupStepRequest(obligation_id=prep.obligation_id, task_id=tid, cleaned_at=_UTC_STR),
        budget=_make_budget(),
        actor=cli,
    )
    assert fin.status == "completed"

    tombstone = tasks.read_tombstone(tid, ensure_durable=True)
    assert tombstone is not None and tombstone.final_task_rev == kernel.Revision(sealed_rev)
    for sk in (
        ready_owner_scope_key(
            kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(kernel.MachineName("gpu-01"),))
        ),
        observation_shard_scope_key(tid),
        dependency_shard_scope_key(tid),
    ):
        matching = [
            i for i in env["scope_fences"].iter_pending_intents(sk) if i.subject_id == tid.value and i.permanent_delete
        ]
        assert matching and all(i.min_source_rev == sealed_rev for i in matching)
    cleaned_events = [e for e in sink.events if isinstance(e, TaskCleanedEvent)]
    assert len(cleaned_events) == 1
    assert cleaned_events[0].final_task_rev == kernel.Revision(sealed_rev)


def test_mutation_fence_enforced_per_delete_in_finalize_and_tmp_gc(tmp_path: Path) -> None:
    env = _init_env(tmp_path)
    service: CleanupService = env["service"]
    layout: ProjectLayout = env["layout"]
    cli = _cli_actor("gpu-01")
    _register_machine(env, "gpu-01", status="eligible")

    # 1. gc_closed_tmp_generation stops after 1st delete when MutationFence raises on 2nd write.
    rt = _rt("rt-fence")
    gen_dir = layout.tmp_dir / rt.value / "gen-fence"
    gen_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(5):
        (gen_dir / f"f-{idx}.tmp").write_bytes(b"x")

    tmp_writes = 0

    def _fail_second_tmp() -> None:
        nonlocal tmp_writes
        tmp_writes += 1
        if tmp_writes >= 2:
            raise storage.MutationFenceError("fenced on second tmp delete")

    with pytest.raises(storage.MutationFenceError, match="second tmp delete"):
        service.gc_closed_tmp_generation(
            rt,
            "gen-fence",
            budget=_make_budget(items_limit=20, ops_limit=40),
            actor=cli,
            fence=storage.MutationFence(root=layout.shared_root, before_write=_fail_second_tmp),
        )
    assert len(list(gen_dir.iterdir())) == 4
    assert gen_dir.exists()

    # 2. finalize_task_cleanup_step enforces MutationFence per unlink inside task artifact dirs.
    tid = _tid("t-r1-p7")
    log_dir = layout.task_logs_dir(tid)
    log_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(4):
        (log_dir / f"log-{idx}.log").write_text("line\n", encoding="utf-8")
    _create_task(env, "t-r1-p7", phase="succeeded")
    prep = service.prepare_task_cleanup(
        CleanupPrepareRequest(task_id=tid, participating_machines=(kernel.MachineName("gpu-01"),)),
        actor=cli,
        updated_at=_UTC_STR,
    )
    service.record_cleanup_ack(
        CleanupAckRequest(
            obligation_id=prep.obligation_id,
            task_id=tid,
            machine_name=kernel.MachineName("gpu-01"),
            proof_kind="verified_no_local_residue",
            receipt_id="rcpt-p7",
            receipt_digest=_digest("p7"),
            verified_attempt_ids=frozenset(),
            acknowledged_at=_UTC_STR,
        ),
        actor=_drain_actor("gpu-01"),
    )
    # Push tombstone + ScopeFences cleanly and delete 1 log file (3 remain), then commit the cursor.
    step1 = service.finalize_task_cleanup_step(
        FinalizeTaskCleanupStepRequest(obligation_id=prep.obligation_id, task_id=tid, cleaned_at=_UTC_STR),
        budget=_make_budget(items_limit=1, ops_limit=2),
        actor=cli,
    )
    assert step1.status == "progressed"
    assert len(list(log_dir.iterdir())) == 3
    obl_cur = env["obligations"].read_obligation_item(prep.obligation_id, ensure_durable=True)
    assert obl_cur is not None and step1.next_cursor is not None
    env["obligations"].commit_obligation_step(
        CommitObligationStepRequest(
            expected_key=obl_cur.key,
            tx_id=kernel.TxId("tx-p7-cur"),
            next_state="PENDING",
            next_phase=step1.next_phase or "cleaning_artifacts",
            next_cursor=step1.next_cursor,
            next_due_at=_UTC_STR,
            updated_at=_UTC_STR,
        ),
        actor=cli,
    )

    # Pure MutationFence (zero store monkeypatching):
    # calls 1..3 are exclusive lock acquisitions (DEPENDENCY_GRAPH(30) + TASK(50) tombstone check & logs dir),
    # call 4 is the 1st log unlink (allowed), call 5 is the 2nd log unlink (fenced).
    log_fence_calls = 0

    def _fail_second_log() -> None:
        nonlocal log_fence_calls
        log_fence_calls += 1
        if log_fence_calls >= 5:
            raise storage.MutationFenceError("fenced on second artifact delete")

    with pytest.raises(storage.MutationFenceError, match="second artifact delete"):
        service.finalize_task_cleanup_step(
            FinalizeTaskCleanupStepRequest(obligation_id=prep.obligation_id, task_id=tid, cleaned_at=_UTC_STR),
            budget=_make_budget(items_limit=20, ops_limit=40),
            actor=cli,
            fence=storage.MutationFence(root=layout.shared_root, before_write=_fail_second_log),
        )
    assert log_fence_calls == 5
    assert len(list(log_dir.iterdir())) == 2
    assert layout.task_dir(tid).exists()


def test_prepare_fails_closed_on_missing_or_unresolvable_archives(tmp_path: Path) -> None:
    env = _init_env(tmp_path)
    service: CleanupService = env["service"]
    layout: ProjectLayout = env["layout"]
    cli = _cli_actor("gpu-01")

    # Case 1: claim archive removed while attempt archive lacks machine_name (relies on fencing_token).
    tid1 = _tid("t-r1-p8a")
    arch1 = _write_task_archives(env, tid1)
    _create_task(env, "t-r1-p8a", phase="succeeded", last_archive_ref=arch1)
    (layout.shared_root / arch1.claim_ref).unlink()
    with pytest.raises(kernel.FailClosedError):
        service.prepare_task_cleanup(CleanupPrepareRequest(task_id=tid1), actor=cli)

    # Case 2: missing last_archive_ref target fails closed even without unresolvable attempt archives.
    tid2 = _tid("t-r1-p8b")
    missing_ref = TaskArchiveRef(
        attempt_ref=f"attempts/{tid2.value}/1.deadbeef.json",
        claim_ref=f"claims/archive/{tid2.value}/1.deadbeef.json",
        digest=_digest("missing-arch"),
    )
    _create_task(env, "t-r1-p8b", phase="succeeded", last_archive_ref=missing_ref)
    with pytest.raises(kernel.FailClosedError, match="missing"):
        service.prepare_task_cleanup(CleanupPrepareRequest(task_id=tid2), actor=cli)

    # Case 3 (R2 P1 #8): cross-task attempt_id in attempt archive fails closed.
    tid3 = _tid("t-r2-cross")
    other_tid = _tid("t-r2-other")
    _create_task(env, "t-r2-cross", phase="succeeded")
    env["tasks"].write_attempt_archive(
        tid3,
        1,
        kernel.TxId("tx-cross"),
        {
            "task_id": tid3.value,
            "attempt_id": kernel.AttemptId(task_id=other_tid, attempt_number=1).value,
            "fencing_token": 1,
            "machine_name": "gpu-01",
        },
    )
    with pytest.raises(kernel.FailClosedError, match="Cross-task"):
        service.prepare_task_cleanup(CleanupPrepareRequest(task_id=tid3), actor=cli)

    # Case 4 (R2 P1 #8): attempt archive with machine_name but missing attempt_id AND attempt_number fails closed.
    tid4 = _tid("t-r2-no-att")
    _create_task(env, "t-r2-no-att", phase="succeeded")
    env["tasks"].write_attempt_archive(
        tid4,
        1,
        kernel.TxId("tx-no-att"),
        {
            "task_id": tid4.value,
            "fencing_token": 1,
            "machine_name": "gpu-01",
        },
    )
    with pytest.raises(kernel.FailClosedError, match="lacks attempt_id"):
        service.prepare_task_cleanup(CleanupPrepareRequest(task_id=tid4), actor=cli)

    # Case 5 (R2 P1 #8): attempt archive machine_name conflicting with claim archive fencing_token mapping.
    tid5 = _tid("t-r2-conflict")
    _create_task(env, "t-r2-conflict", phase="succeeded")
    env["tasks"].write_claim_archive(
        tid5,
        1,
        kernel.TxId("tx-cf"),
        {
            "task_id": tid5.value,
            "attempt_id": kernel.AttemptId(task_id=tid5, attempt_number=1).value,
            "fencing_token": 1,
            "machine_name": "gpu-01",
        },
    )
    env["tasks"].write_attempt_archive(
        tid5,
        1,
        kernel.TxId("tx-cf"),
        {
            "task_id": tid5.value,
            "attempt_id": kernel.AttemptId(task_id=tid5, attempt_number=1).value,
            "attempt_number": 1,
            "fencing_token": 1,
            "machine_name": "gpu-02",
        },
    )
    with pytest.raises(kernel.FailClosedError, match="Conflicting machines"):
        service.prepare_task_cleanup(CleanupPrepareRequest(task_id=tid5), actor=cli)

    # Case 6 (R2 P1 #8): tampered last_archive_ref.digest fails closed.
    tid6 = _tid("t-r2-digest")
    good_ref = _write_task_archives(env, tid6)
    bad_ref = TaskArchiveRef(
        attempt_ref=good_ref.attempt_ref,
        claim_ref=good_ref.claim_ref,
        digest=_digest("tampered-pair-digest"),
    )
    _create_task(env, "t-r2-digest", phase="succeeded", last_archive_ref=bad_ref)
    with pytest.raises(kernel.FailClosedError, match="digest mismatch"):
        service.prepare_task_cleanup(CleanupPrepareRequest(task_id=tid6), actor=cli)


def test_scandir_enumeration_is_bounded_by_work_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = _init_env(tmp_path)
    service: CleanupService = env["service"]
    layout: ProjectLayout = env["layout"]
    cli = _cli_actor("gpu-01")
    _register_machine(env, "gpu-01", status="eligible")

    # 1. gc_closed_tmp_generation with 50 files and items_limit=3 yields <= 3 entries.
    rt = _rt("rt-bounded")
    gen_dir = layout.tmp_dir / rt.value / "gen-50"
    gen_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(50):
        (gen_dir / f"part-{idx:02d}.tmp").write_bytes(b"b")

    real_scandir = os.scandir
    yielded_counts: list[int] = []

    @contextmanager
    def _counting_scandir(target: Any) -> Any:
        with real_scandir(target) as it:
            count = 0

            def _gen() -> Any:
                nonlocal count
                for entry in it:
                    count += 1
                    yield entry

            try:
                yield _gen()
            finally:
                yielded_counts.append(count)

    monkeypatch.setattr(cleanup_mod.os, "scandir", _counting_scandir)
    removed = service.gc_closed_tmp_generation(
        rt,
        "gen-50",
        budget=_make_budget(items_limit=3, ops_limit=10),
        actor=cli,
    )
    assert removed == 3
    assert yielded_counts == [3]
    assert len(list(gen_dir.iterdir())) == 47
    assert gen_dir.exists()

    # 2. finalize_task_cleanup_step with 50 log files and items_limit=3 yields <= 3 entries.
    tid = _tid("t-r1-p9")
    log_dir = layout.task_logs_dir(tid)
    log_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(50):
        (log_dir / f"l-{idx:02d}.log").write_text("x\n", encoding="utf-8")
    _create_task(env, "t-r1-p9", phase="succeeded")
    monkeypatch.setattr(cleanup_mod.os, "scandir", real_scandir)
    prep = service.prepare_task_cleanup(
        CleanupPrepareRequest(task_id=tid, participating_machines=(kernel.MachineName("gpu-01"),)),
        actor=cli,
        updated_at=_UTC_STR,
    )
    service.record_cleanup_ack(
        CleanupAckRequest(
            obligation_id=prep.obligation_id,
            task_id=tid,
            machine_name=kernel.MachineName("gpu-01"),
            proof_kind="verified_no_local_residue",
            receipt_id="rcpt-p9",
            receipt_digest=_digest("p9"),
            verified_attempt_ids=frozenset(),
            acknowledged_at=_UTC_STR,
        ),
        actor=_drain_actor("gpu-01"),
    )

    yielded_counts.clear()
    monkeypatch.setattr(cleanup_mod.os, "scandir", _counting_scandir)
    step = service.finalize_task_cleanup_step(
        FinalizeTaskCleanupStepRequest(obligation_id=prep.obligation_id, task_id=tid, cleaned_at=_UTC_STR),
        budget=_make_budget(items_limit=3, ops_limit=10),
        actor=cli,
    )
    assert step.status == "progressed"
    assert yielded_counts and all(c <= 3 for c in yielded_counts)
    assert len(list(log_dir.iterdir())) == 47
    assert log_dir.exists()

    # 3. (R3 P2 #9) Deep 3-level nested directory tree with a FIXED (items_limit=3, ops_limit=3)
    #    budget on EVERY step: persists resumable active_subpath cursor, never livelocks,
    #    keeps aggregate scandir yields <= 3 on every step, and removes the entire tree.
    tid_nest = _tid("t-r3-nest")
    nest_root = layout.task_logs_dir(tid_nest)
    leaf_dir = nest_root / "a" / "b" / "c"
    leaf_dir.mkdir(parents=True, exist_ok=True)
    (leaf_dir / "file.log").write_text("deep\n", encoding="utf-8")
    (nest_root / "a" / "sibling.log").write_text("sib\n", encoding="utf-8")
    monkeypatch.setattr(cleanup_mod.os, "scandir", real_scandir)
    _create_task(env, "t-r3-nest", phase="succeeded")
    prep_n = service.prepare_task_cleanup(
        CleanupPrepareRequest(task_id=tid_nest, participating_machines=(kernel.MachineName("gpu-01"),)),
        actor=cli,
        updated_at=_UTC_STR,
    )
    service.record_cleanup_ack(
        CleanupAckRequest(
            obligation_id=prep_n.obligation_id,
            task_id=tid_nest,
            machine_name=kernel.MachineName("gpu-01"),
            proof_kind="verified_no_local_residue",
            receipt_id="rcpt-nest",
            receipt_digest=_digest("nest"),
            verified_attempt_ids=frozenset(),
            acknowledged_at=_UTC_STR,
        ),
        actor=_drain_actor("gpu-01"),
    )

    nest_prefix = os.fspath(nest_root)
    nest_yielded: list[int] = []

    @contextmanager
    def _counting_nest_scandir(target: Any) -> Any:
        target_path = os.readlink(f"/proc/self/fd/{target}") if type(target) is int else os.fspath(target)
        track = target_path == nest_prefix or target_path.startswith(f"{nest_prefix}/")
        with real_scandir(target) as it:
            count = 0

            def _gen() -> Any:
                nonlocal count
                for entry in it:
                    count += 1
                    yield entry

            try:
                yield _gen()
            finally:
                if track:
                    nest_yielded.append(count)

    # First verify traversal subpath cursor rejects "..".
    with pytest.raises(kernel.ValidationError, match="active_subpath"):
        cleanup_mod._validate_subpath_components(["a", "..", "b"])  # noqa: SLF001

    saw_nested_cursor = False
    final_status = None
    for step_idx in range(25):
        nest_yielded.clear()
        monkeypatch.setattr(cleanup_mod.os, "scandir", _counting_nest_scandir)
        res_n = service.finalize_task_cleanup_step(
            FinalizeTaskCleanupStepRequest(obligation_id=prep_n.obligation_id, task_id=tid_nest, cleaned_at=_UTC_STR),
            budget=_make_budget(items_limit=3, ops_limit=3),
            actor=cli,
        )
        assert sum(nest_yielded) <= 3, f"step {step_idx} exceeded budget: {nest_yielded}"
        monkeypatch.setattr(cleanup_mod.os, "scandir", real_scandir)
        final_status = res_n.status
        assert res_n.next_cursor is not None
        if res_n.next_cursor.get("active_dir") == "logs" and res_n.next_cursor.get("active_subpath"):
            saw_nested_cursor = True
        if final_status == "completed":
            break
        obl_n = env["obligations"].read_obligation_item(prep_n.obligation_id, ensure_durable=True)
        assert obl_n is not None
        commit_out = env["obligations"].commit_obligation_step(
            CommitObligationStepRequest(
                expected_key=obl_n.key,
                tx_id=kernel.TxId(f"tx-nest-{step_idx}"),
                next_state="PENDING",
                next_phase=res_n.next_phase or "cleaning_artifacts",
                next_cursor=res_n.next_cursor,
                next_due_at=_UTC_STR,
                updated_at=_UTC_STR,
            ),
            actor=cli,
        )
        assert commit_out.status == "committed"

    assert saw_nested_cursor is True
    assert final_status == "completed"
    assert not nest_root.exists()
    assert not layout.task_dir(tid_nest).exists()


def test_gc_orphan_task_artifact_budget_exhaustion_fails_closed(tmp_path: Path) -> None:
    env = _init_env(tmp_path)
    service: CleanupService = env["service"]
    layout: ProjectLayout = env["layout"]
    tasks: TaskCellStore = env["tasks"]
    cli = _cli_actor()

    tid = _tid("t-gc-budget")
    cur_task = _create_task(env, "t-gc-budget", phase="succeeded")
    # Spill tx_decisions past 32 items via real prepare_overflows so cold_index_root is genuinely populated.
    for idx in range(1, 34):
        tx_id = kernel.TxId(f"dec-b-{idx:03d}")
        rec = TxDecisionRecord(
            tx_id=tx_id,
            subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
            op_kind="noop",
            outcome="committed",
            commit_nonce=secrets.token_hex(16),
            input_digest=_digest(f"dec-b-{idx}"),
            rev=cur_task.rev.value + 1,  # type: ignore[union-attr]
        )
        nxt, pre = tasks.prepare_overflows(cur_task, tx_id=tx_id, add_decisions=(rec,), updated_at=_UTC_STR)
        pub = tasks.publish_task_via_tx(
            env["tx"],
            tid,
            expected_rev=kernel.ExpectedRevision(cur_task.rev),  # type: ignore[arg-type]
            tx_id=tx_id,
            build_update=lambda _c, _nxt=nxt, _pre=pre: (_nxt, _pre, ()),
            actor=cli,
            updated_at=_UTC_STR,
        )
        assert pub.outcome == "won" and pub.task is not None
        cur_task = pub.task
    assert cur_task.tx_decisions.cold_index_root is not None

    orphan = layout.task_decisions_dir(tid) / "tx-orphan.json"
    orphan.write_text('{"orphan":true}', encoding="utf-8")

    # Pre-exhaust budget ops so _charge_page() raises FailClosedError("budget_exhausted") with valid ReasonRef.
    exhausted = _make_budget(items_limit=1, ops_limit=1)
    r = exhausted.reserve(max_operations=1)
    assert r is not None
    exhausted.commit(r, actual_operations=1)
    scan_cursor: dict[str, object] = {}
    with pytest.raises(kernel.FailClosedError) as exc_info:
        service.gc_orphan_task_artifact(
            tid,
            f"tasks/{tid.value}/decisions/tx-orphan.json",
            actor=cli,
            budget=exhausted,
            scan_cursor=scan_cursor,
        )
    assert exc_info.value.code == "budget_exhausted"
    assert exc_info.value.reason == kernel.ReasonRef("projections", "budget_exhausted")
    assert scan_cursor["task_rev"] == cur_task.rev.value  # type: ignore[union-attr]
    assert scan_cursor["target_rel"] == "decisions/tx-orphan.json"
    assert scan_cursor["stage"] == "decisions"
    assert scan_cursor["next_ref"] == cur_task.tx_decisions.cold_index_root.page_ref
    assert scan_cursor["next_digest"] == cur_task.tx_decisions.cold_index_root.digest.value
    assert orphan.exists()

    # Resuming with scan_cursor deletes the actual unreferenced orphan.
    assert (
        service.gc_orphan_task_artifact(
            tid,
            f"tasks/{tid.value}/decisions/tx-orphan.json",
            actor=cli,
            budget=_make_budget(items_limit=4, ops_limit=40),
            scan_cursor=scan_cursor,
        )
        is True
    )
    assert not orphan.exists()

    # Resuming with scan_cursor on a referenced cold decision artifact MUST protect it!
    kept_tx = kernel.TxId("dec-b-001")
    kept_path = layout.task_decision_file(tid, kept_tx)
    assert kept_path.exists()
    kept_cursor: dict[str, object] = {
        "task_rev": cur_task.rev.value,  # type: ignore[union-attr]
        "target_rel": f"decisions/{kept_tx.value}.json",
        "stage": "decisions",
        "next_ref": cur_task.tx_decisions.cold_index_root.page_ref,
        "next_digest": cur_task.tx_decisions.cold_index_root.digest.value,
    }
    assert (
        service.gc_orphan_task_artifact(
            tid,
            f"tasks/{tid.value}/decisions/{kept_tx.value}.json",
            actor=cli,
            budget=_make_budget(items_limit=4, ops_limit=40),
            scan_cursor=kept_cursor,
        )
        is False
    )
    assert kept_path.exists()

    # Tampering with a resumed cold decision index page fails closed on digest mismatch and preserves the file.
    cold_page_path = layout.task_dir(tid) / cur_task.tx_decisions.cold_index_root.page_ref
    cold_page_path.write_bytes(storage.canonical_json_bytes({"items": [], "prev_page": None}))
    with pytest.raises((storage.StorageError, kernel.FailClosedError)):
        service.gc_orphan_task_artifact(
            tid,
            f"tasks/{tid.value}/decisions/{kept_tx.value}.json",
            actor=cli,
            budget=_make_budget(items_limit=4, ops_limit=40),
            scan_cursor=kept_cursor,
        )
    assert kept_path.exists()
