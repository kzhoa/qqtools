"""Integration tests for ``qqtools.plugins.qexp.entry.worker`` (Card G3-E02)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.entry.worker import (
    REGISTRY_FILENAME,
    REGISTRY_SCHEMA_VERSION,
    ResolvedBinding,
    StorageBindingAuthorityGuard,
    _parse_args,
    build_worker_registry,
)
from qqtools.plugins.qexp.isolation import (
    OPERATION_CONTRACTS,
    PROTOCOL_VERSION,
    AdvanceObligationStepRequestPayload,
    AdvanceObligationStepResponsePayload,
    AuthorizeLaunchRequestPayload,
    BindingKey,
    CommitClaimRequestPayload,
    CommitTerminalAttemptRequestPayload,
    CommitTerminalAttemptResponsePayload,
    EpochFenceStore,
    LocalCleanupAckEvidence,
    ObserveCandidatesRequestPayload,
    ObserveCandidatesResponsePayload,
    ObservedTaskState,
    ObserveScopeStateRequestPayload,
    ObserveScopeStateResponsePayload,
    OneShotIsolatedPort,
    OperationKind,
    PooledWorkerPort,
    PortEvent,
    PortRequest,
    PublishMachineSnapshotRequestPayload,
    PublishMachineSnapshotResponsePayload,
    PublishProgressRequestPayload,
    PublishProgressResponsePayload,
    ReconcileTxRequestPayload,
    ReconcileTxResponsePayload,
    RequestEnvelope,
    ValidateAndRenewRegistrationRequestPayload,
    ValidateAndRenewRegistrationResponsePayload,
)
from qqtools.plugins.qexp.isolation.worker import BindingAuthorityFenced, WorkerMutationFence
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AttemptId,
    AuthorityMode,
    AuthorityStatus,
    BootId,
    Digest,
    EffectStatus,
    Epoch,
    ExpectedRevision,
    FencingToken,
    Generation,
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
    PrincipalKind,
    ProgressScope,
    ProjectId,
    ProofVerdict,
    RequestId,
    Revision,
    RuntimeId,
    ScopeKey,
    TaskId,
    TaskPlacement,
    TxDecisionStatus,
    TxId,
    TxSubjectKind,
    VerifiedActor,
    WorkBudget,
    WorkBudgetPolicy,
    effective_capabilities,
)
from qqtools.plugins.qexp.project import (
    REQUIRED_CLASS_A_CHECKS,
    CommitScopeRebuildRequest,
    MountQualificationRecord,
    ObligationRecord,
    ObligationStore,
    PageChainRoot,
    PendingReleasesState,
    ProjectStore,
    RegisterMachineRequest,
    ReleaseDueRecord,
    ScopeFenceStore,
    TaskActiveClaim,
    TaskAggregate,
    TaskCellStore,
    TaskCurrentAttempt,
    TaskSchedulingState,
    TaskSpecRef,
    write_task_lease,
)
from qqtools.plugins.qexp.project.lease import TaskLeaseRecord
from qqtools.plugins.qexp.project.tx import ProjectTx
from qqtools.plugins.qexp.storage import (
    DurableStore,
    MutationFenceError,
    StrictJsonCodec,
    assert_lock_stack_empty,
    canonical_json_bytes,
    canonical_json_digest,
    sha256_bytes,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "src"

_NOW_UTC = "2026-12-22T08:00:00Z"
_MACHINE = MachineName("node-worker-test")
_PROJECT_ID = ProjectId("proj-entry-worker")
_RUNTIME_ID = RuntimeId("c" * 64)
_OTHER_RUNTIME_ID = RuntimeId("d" * 64)
_BINDING_GEN = Incarnation("inc-0001")
_STALE_GEN = Incarnation("inc-9999")
_INSTANCE_ID = InstanceId("0123456789abcdef0123456789abcdef")
_CODEC = StrictJsonCodec(max_depth=16)

_AGENT_CAPS = effective_capabilities(PrincipalKind.WORKER, delegator=PrincipalKind.LIVE_AGENT)
_CLI_CAPS = effective_capabilities(PrincipalKind.WORKER, delegator=PrincipalKind.CLI)
_CLI_ACTOR = VerifiedActor.for_principal(PrincipalKind.CLI, machine_name=_MACHINE)
_AGENT_ACTOR = VerifiedActor.for_principal(
    PrincipalKind.LIVE_AGENT,
    machine_name=_MACHINE,
    runtime_id=_RUNTIME_ID,
    executor_epoch=Epoch(1),
    registration_generation=_BINDING_GEN,
)

_FORBIDDEN_MODULE_PREFIXES: tuple[str, ...] = (
    "qqtools.plugins.qexp.agent",
    "qqtools.plugins.qexp.machine",
    "qqtools.plugins.qexp.execution",
    "qqtools.plugins.qexp.app.cli",
    "qqtools.plugins.qexp.app.queries",
    "qqtools.plugins.qexp.app.commands",
    "qqtools.plugins.qexp.app.progress.pull_log",
    "qqtools.plugins.qexp.app.notifications.cleanup",
    "rich",
    "qqtools.plugins.qexp_v2",
)


@pytest.fixture
def work_dir() -> Iterator[Path]:
    with tempfile.TemporaryDirectory(prefix="qexp-v2-entry-worker-", dir="/tmp") as raw_dir:
        yield Path(raw_dir)


def _worker_env() -> dict[str, str]:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_ROOT}{os.pathsep}{existing}" if existing else os.fspath(SRC_ROOT)
    return env


def _binding_key(
    *,
    runtime_id: RuntimeId = _RUNTIME_ID,
    project_id: ProjectId = _PROJECT_ID,
    binding_gen: Incarnation = _BINDING_GEN,
) -> BindingKey:
    return BindingKey(runtime_id=runtime_id, project_id=project_id, binding_gen=binding_gen)


def _write_registry(
    runtime_root: Path,
    shared_root: Path,
    *,
    revision: int = 1,
    enabled: bool = True,
    runtime_id: RuntimeId = _RUNTIME_ID,
    binding_gen: Incarnation = _BINDING_GEN,
    include_binding: bool = True,
    active_recoveries: dict[str, dict[str, str]] | None = None,
    schema_version: int = REGISTRY_SCHEMA_VERSION,
) -> Path:
    runtime_root.mkdir(parents=True, exist_ok=True)
    bindings: list[dict[str, Any]] = []
    if include_binding:
        bindings.append(
            {
                "project_id": _PROJECT_ID.value,
                "shared_root": os.fspath(shared_root),
                "machine_name": _MACHINE.value,
                "enabled": enabled,
                "binding_generation": binding_gen.value,
                "runtime_id": runtime_id.value,
                "runtime_root": os.fspath(runtime_root),
                "recovery_operation_id": None,
                "recovery_previous_generation": None,
                "recovery_confirmed_at": None,
            }
        )
    doc = {
        "schema_version": schema_version,
        "revision": revision,
        "bindings": bindings,
        "active_recoveries": {} if active_recoveries is None else active_recoveries,
    }
    path = runtime_root / REGISTRY_FILENAME
    path.write_text(json.dumps(doc, sort_keys=True), encoding="utf-8")
    return path


def _init_project(
    runtime_root: Path,
    shared_root: Path,
    *,
    seed_running_task: bool = False,
    enabled: bool = True,
) -> tuple[ProjectStore, TaskAggregate | None]:
    durable = DurableStore(codec=_CODEC)
    store = ProjectStore(shared_root, storage=durable, require_class_a_for_multiwriter=True)
    store.initialize_project(actor=_CLI_ACTOR, project_id=_PROJECT_ID)
    store.write_mount_qualification(
        MountQualificationRecord(
            qualified=True,
            qualification_mode="two_endpoint",
            class_a_qualified=True,
            canonical_shared_root=os.fspath(shared_root),
            qualified_at=_NOW_UTC,
            endpoints=("node-a", "node-b"),
            report_digest=Digest("b" * 64),
            checks=tuple((name, True) for name in sorted(REQUIRED_CLASS_A_CHECKS)),
        ),
        actor=_CLI_ACTOR,
    )
    store.register_machine(
        RegisterMachineRequest(
            machine_name=_MACHINE,
            runtime_id=_RUNTIME_ID,
            shared_root=shared_root,
            registration_generation=_BINDING_GEN,
        ),
        actor=_CLI_ACTOR,
    )
    _write_registry(runtime_root, shared_root, revision=1, enabled=enabled)
    EpochFenceStore(runtime_root).publish(Epoch(1), active=True, mode="normal")
    if not seed_running_task:
        return store, None

    tid = TaskId.from_entropy((42).to_bytes(8, "big"))
    aid = AttemptId(task_id=tid, attempt_number=1)
    launch_id = LaunchId("lnch-entry-001")
    claimant = LaunchClaimant(
        runtime_id=_RUNTIME_ID,
        project_id=_PROJECT_ID,
        binding_gen=_BINDING_GEN,
        acquisition_id=AcquisitionId("acq-entry-001"),
        attempt_id=aid,
        fencing_token=FencingToken(1),
        launch_id=launch_id,
        runner_nonce=Nonce("a" * 32),
        host_id=HostId("host-entry-test"),
        boot_id=BootId("b91644b8-1f86-451c-8192-a70d52b17407"),
        pid_ns=4026531836,
        wrapper_pid=12345,
        wrapper_start_ticks=67890,
    )
    agg = TaskAggregate(
        task_id=tid,
        name="entry-worker-train",
        created_at=_NOW_UTC,
        updated_at=_NOW_UTC,
        phase="running",
        phase_changed_at=_NOW_UTC,
        spec_ref=TaskSpecRef(
            lane=Lane.GPU,
            requested_gpus=1,
            requested_cpus=None,
            working_directory="/work",
            spec_digest=Digest(canonical_json_digest({"cmd": ["train"]})),
        ),
        placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(_MACHINE,)),
        scheduling=TaskSchedulingState(queue_rank=1),
        active_claim=TaskActiveClaim(
            attempt_id=aid,
            attempt_number=1,
            fencing_token=FencingToken(1),
            machine_name=_MACHINE,
            runtime_id=_RUNTIME_ID,
            registration_generation=_BINDING_GEN,
            acquisition_id=AcquisitionId("acq-entry-001"),
            assigned_gpus=(0,),
            assigned_cpus=4,
            authority_mode=AuthorityMode.HOLDER_BOUND,
        ),
        current_attempt=TaskCurrentAttempt(
            attempt_id=aid,
            attempt_number=1,
            phase="running",
            launch_id=launch_id,
            launch_consumed=True,
            launch_claimant=claimant,
        ),
    )
    cell_store = TaskCellStore(store.layout, storage=durable, locks=store.locks)
    fences = ScopeFenceStore(store.layout, project_id=_PROJECT_ID, storage=durable, locks=store.locks)
    tx = ProjectTx(
        store.layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=store.locks,
        scope_fences=fences,
        require_class_a_for_multiwriter=True,
    )

    def _build(_cur: TaskAggregate | None) -> tuple[TaskAggregate, Any, tuple[Any, ...]]:
        def _noop() -> None:
            return None

        return agg, _noop, ()

    res = cell_store.publish_task_via_tx(
        tx,
        tid,
        expected_rev=ExpectedRevision(Revision(0)),
        tx_id=TxId(f"seed-{tid.value}"),
        build_update=_build,
        actor=_AGENT_ACTOR,
        updated_at=_NOW_UTC,
    )
    assert res.outcome == "won" and res.task is not None
    return store, res.task


def _make_port_request(
    req_num: int,
    op_kind: OperationKind,
    payload: Any,
    shared_root: Path,
    *,
    binding_key: BindingKey | None = None,
    delegator: PrincipalKind = PrincipalKind.LIVE_AGENT,
    binding_enabled: bool = True,
    registry_revision: int = 1,
) -> PortRequest[Any]:
    caps = _AGENT_CAPS if delegator is PrincipalKind.LIVE_AGENT else _CLI_CAPS
    return PortRequest(
        request_id=RequestId(f"req-{req_num:08d}"),
        tx_id=TxId(f"tx-{req_num:08d}"),
        operation_kind=op_kind,
        binding_key=_binding_key() if binding_key is None else binding_key,
        canonical_shared_root=os.fspath(shared_root),
        registry_revision=Revision(registry_revision),
        delegator_principal=delegator,  # type: ignore[arg-type]
        actor_capabilities=caps,
        binding_enabled=binding_enabled,
        source_revisions={},
        payload=payload,
    )


def _make_envelope(
    op_kind: OperationKind,
    payload: Any,
    shared_root: Path,
    *,
    binding_key: BindingKey | None = None,
    runtime_id: RuntimeId = _RUNTIME_ID,
    registry_revision: int = 1,
    binding_enabled: bool = True,
) -> RequestEnvelope[Any]:
    return RequestEnvelope(
        protocol_version=PROTOCOL_VERSION,
        runtime_id=runtime_id,
        executor_epoch=Epoch(1),
        request_id=RequestId("req-guard-1"),
        tx_id=TxId("tx-guard-1"),
        operation_kind=op_kind,
        binding_key=_binding_key() if binding_key is None else binding_key,
        canonical_shared_root=os.fspath(shared_root),
        registry_revision=Revision(registry_revision),
        delegator_principal=PrincipalKind.LIVE_AGENT,
        binding_enabled=binding_enabled,
        source_revisions={},
        deadline_remaining_ms=5000,
        payload=payload,
    )


def _poll_one(port: PooledWorkerPort, request_id: RequestId, *, timeout_s: float = 5.0) -> PortEvent[Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        events = port.poll()
        for ev in events:
            if ev.request_id == request_id:
                return ev
        time.sleep(0.01)
    raise AssertionError(f"Timed out waiting for worker response to {request_id.value!r}")


def _progress_payload(
    task_id: TaskId, attempt_id: AttemptId, *, seq: int, current: int
) -> PublishProgressRequestPayload:
    body = {
        "protocol_version": 3,
        "update_id": f"upd-{seq}",
        "activity": {"stage": "train", "current": current, "total": 10, "unit": "step", "message": "ok"},
        "overall": None,
        "metrics": {"loss": 0.5 / current},
        "completeness": {"complete": True, "omitted_metrics": 0, "reasons": []},
    }
    raw_json = _CODEC.encode_canonical_bytes(body).decode("utf-8")
    return PublishProgressRequestPayload(
        task_id=task_id,
        attempt_id=attempt_id,
        fencing_token=FencingToken(1),
        producer_context_id="ctx-entry-worker",
        progress_seq=seq,
        payload_json=raw_json,
        payload_digest=Digest(_CODEC.digest(body)),
    )


# ---------------------------------------------------------------------------
# 1. Fresh python -I import isolation probe
# ---------------------------------------------------------------------------


def test_entry_worker_isolated_import_probe(work_dir: Path) -> None:
    rt = work_dir / "rt"
    shared = work_dir / "shared"
    _, task = _init_project(rt, shared, seed_running_task=True, enabled=True)
    assert task is not None and task.current_attempt is not None
    prog = _progress_payload(task.task_id, task.current_attempt.attempt_id, seq=1, current=2)
    probe = (
        "import sys, time\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {os.fspath(SRC_ROOT)!r})\n"
        "from qqtools.plugins.qexp.entry.worker import StorageBindingAuthorityGuard, build_worker_registry\n"
        "from qqtools.plugins.qexp.isolation import (\n"
        "    BindingKey, EpochFenceStore, ObserveScopeStateRequestPayload,\n"
        "    OperationKind, PROTOCOL_VERSION, PublishProgressRequestPayload, RequestEnvelope,\n"
        ")\n"
        "from qqtools.plugins.qexp.isolation.worker import WorkerMutationFence\n"
        "from qqtools.plugins.qexp.kernel import (\n"
        "    AttemptId, Digest, Epoch, FencingToken, Incarnation, MachineName, PrincipalKind,\n"
        "    ProjectId, RequestId, Revision, RuntimeId, TaskId, TxId, VerifiedActor,\n"
        "    WorkBudget, WorkBudgetPolicy, effective_capabilities,\n"
        ")\n"
        f"rt, shared = Path({os.fspath(rt)!r}), {os.fspath(shared)!r}\n"
        "guard = StorageBindingAuthorityGuard(rt)\n"
        "reg = build_worker_registry(rt, authority_guard=guard)\n"
        "bk = BindingKey(RuntimeId('c'*64), ProjectId('proj-entry-worker'), Incarnation('inc-0001'))\n"
        "env = RequestEnvelope(\n"
        "    PROTOCOL_VERSION, RuntimeId('c'*64), Epoch(1), RequestId('req-probe'), TxId('tx-probe'),\n"
        "    OperationKind.OBSERVE_SCOPE_STATE, bk, shared, Revision(1), PrincipalKind.CLI, True,\n"
        "    {}, 5000, ObserveScopeStateRequestPayload('drain_status'),\n"
        ")\n"
        "actor = VerifiedActor.for_principal(\n"
        "    PrincipalKind.WORKER, machine_name=MachineName('node-worker-test'), delegator=PrincipalKind.CLI,\n"
        "    capabilities=effective_capabilities(PrincipalKind.WORKER, delegator=PrincipalKind.CLI),\n"
        "    runtime_id=RuntimeId('c'*64), executor_epoch=Epoch(1), registration_generation=Incarnation('inc-0001'),\n"
        ")\n"
        "fence = WorkerMutationFence(EpochFenceStore(rt), env, authority_guard=guard)\n"
        "reg.get(OperationKind.OBSERVE_SCOPE_STATE)(env, actor, fence, WorkBudget(WorkBudgetPolicy(), clock_ns=time.monotonic_ns))\n"
        f"prog_pl = PublishProgressRequestPayload(\n"
        f"    task_id=TaskId({prog.task_id.value!r}),\n"
        f"    attempt_id=AttemptId.parse({prog.attempt_id.value!r}),\n"
        f"    fencing_token=FencingToken({prog.fencing_token.value!r}),\n"
        f"    producer_context_id={prog.producer_context_id!r},\n"
        f"    progress_seq={prog.progress_seq!r},\n"
        f"    payload_json={prog.payload_json!r},\n"
        f"    payload_digest=Digest({prog.payload_digest.value!r}),\n"
        ")\n"
        "env_p = RequestEnvelope(\n"
        "    PROTOCOL_VERSION, RuntimeId('c'*64), Epoch(1), RequestId('req-probe-p'), TxId('tx-probe-p'),\n"
        "    OperationKind.PUBLISH_PROGRESS, bk, shared, Revision(1), PrincipalKind.LIVE_AGENT, True,\n"
        "    {}, 5000, prog_pl,\n"
        ")\n"
        "actor_p = VerifiedActor.for_principal(\n"
        "    PrincipalKind.WORKER, machine_name=MachineName('node-worker-test'), delegator=PrincipalKind.LIVE_AGENT,\n"
        "    capabilities=effective_capabilities(PrincipalKind.WORKER, delegator=PrincipalKind.LIVE_AGENT),\n"
        "    runtime_id=RuntimeId('c'*64), executor_epoch=Epoch(1), registration_generation=Incarnation('inc-0001'),\n"
        ")\n"
        "fence_p = WorkerMutationFence(EpochFenceStore(rt), env_p, authority_guard=guard)\n"
        "res_p = reg.get(OperationKind.PUBLISH_PROGRESS)(env_p, actor_p, fence_p, WorkBudget(WorkBudgetPolicy(), clock_ns=time.monotonic_ns))\n"
        "assert res_p.payload.accepted_progress_seq == 1\n"
        f"forbidden = {_FORBIDDEN_MODULE_PREFIXES!r}\n"
        "hits = []\n"
        "for name in sorted(sys.modules):\n"
        "    for prefix in forbidden:\n"
        "        if name == prefix or name.startswith(prefix + '.'):\n"
        "            hits.append(name)\n"
        "            break\n"
        "if hits:\n"
        "    raise SystemExit('FORBIDDEN:' + ','.join(hits))\n"
    )
    proc = subprocess.run([sys.executable, "-I", "-c", probe], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"


# ---------------------------------------------------------------------------
# 2. Exhaustive 12-family HandlerRegistry freeze & CLI parser validation
# ---------------------------------------------------------------------------


def test_build_worker_registry_covers_all_12_operation_kinds(work_dir: Path) -> None:
    frozen = build_worker_registry(work_dir / "rt")
    assert len(frozen) == 12
    assert set(frozen.handlers.keys()) == set(OperationKind) == set(OPERATION_CONTRACTS)
    for kind in OperationKind:
        assert kind in frozen
        assert callable(frozen.get(kind))


def test_entry_worker_cli_arg_validation(work_dir: Path) -> None:
    rt = os.fspath(work_dir / "rt")
    args_oneshot = _parse_args(["--runtime-root", rt, "--mode", "oneshot", "--channel-fd", "3"])
    assert args_oneshot.mode == "oneshot" and args_oneshot.slot_fd is None
    args_pool = _parse_args(
        ["--runtime-root", rt, "--mode", "pool", "--channel-fd", "3", "--slot-fd", "4", "--slot-index", "2"]
    )
    assert args_pool.mode == "pool" and args_pool.slot_fd == 4 and args_pool.slot_index == 2
    with pytest.raises(SystemExit):
        _parse_args(["--runtime-root", rt, "--mode", "pool", "--channel-fd", "3"])
    with pytest.raises(SystemExit):
        _parse_args(["--runtime-root", rt, "--mode", "oneshot", "--channel-fd", "3", "--slot-fd", "4"])


# ---------------------------------------------------------------------------
# 3. Pure-storage StorageBindingAuthorityGuard tests
# ---------------------------------------------------------------------------


def test_storage_binding_authority_guard_resolve_and_fence_cases(work_dir: Path) -> None:
    rt = work_dir / "rt"
    shared = work_dir / "shared"
    shared.mkdir(parents=True)
    guard = StorageBindingAuthorityGuard(rt)
    bk = _binding_key()

    # Missing registry fails closed.
    with pytest.raises(BindingAuthorityFenced):
        guard.resolve_binding(bk)

    # Valid enabled binding resolves cleanly as 4-tuple.
    _write_registry(rt, shared, revision=2, enabled=True)
    resolved = guard.resolve_binding(bk)
    assert isinstance(resolved, ResolvedBinding)
    root_path, mach, reg_gen, state = resolved
    assert (root_path, mach, reg_gen, state) == (shared, _MACHINE, _BINDING_GEN, "enabled")

    # Disabled binding allows ALLOW_DISABLED_ACTIVE_WORK and DRAIN_CONVERGENCE_OBLIGATIONS, fences ENABLED_ONLY & non-drain.
    _write_registry(rt, shared, revision=3, enabled=False)
    assert guard.resolve_binding(bk).binding_state == "disabled"
    with pytest.raises(BindingAuthorityFenced):
        guard.verify_before_write(
            _make_envelope(
                OperationKind.OBSERVE_CANDIDATES,
                ObserveCandidatesRequestPayload("gpu", "primary", OperationId("op-1")),
                shared,
            )
        )
    with pytest.raises(BindingAuthorityFenced):
        guard.verify_before_write(
            _make_envelope(
                OperationKind.ADVANCE_OBLIGATION_STEP,
                AdvanceObligationStepRequestPayload(None, "closed_gc", None, None),
                shared,
            )
        )
    guard.verify_before_write(
        _make_envelope(
            OperationKind.ADVANCE_OBLIGATION_STEP,
            AdvanceObligationStepRequestPayload(None, "terminal_cleanup", None, None),
            shared,
            binding_enabled=False,
        )
    )
    guard.verify_before_write(
        _make_envelope(
            OperationKind.OBSERVE_SCOPE_STATE,
            ObserveScopeStateRequestPayload("drain_status"),
            shared,
            binding_enabled=False,
        )
    )
    with pytest.raises(BindingAuthorityFenced):
        guard.verify_before_write(
            _make_envelope(
                OperationKind.OBSERVE_SCOPE_STATE,
                ObserveScopeStateRequestPayload("drain_status", require_enabled_binding=True),
                shared,
            )
        )

    # Revision regression is fenced.
    with pytest.raises(BindingAuthorityFenced):
        guard.verify_before_write(
            _make_envelope(
                OperationKind.OBSERVE_SCOPE_STATE,
                ObserveScopeStateRequestPayload("drain_status"),
                shared,
                registry_revision=99,
            )
        )

    # Active recovery fences ordinary writes while permitting validate/observe/recovery_rebind_convergence.
    _write_registry(
        rt,
        shared,
        revision=4,
        enabled=True,
        active_recoveries={_PROJECT_ID.value: {"operation_id": "rec-1", "phase": "rebind"}},
    )
    assert guard.resolve_binding(bk).binding_state == "recovering"
    with pytest.raises(BindingAuthorityFenced):
        guard.verify_before_write(
            _make_envelope(
                OperationKind.COMMIT_CLAIM,
                CommitClaimRequestPayload(
                    TaskId.from_entropy((1).to_bytes(8, "big")),
                    AcquisitionId("acq-1"),
                    _MACHINE,
                    "gpu",
                    ExpectedRevision(Revision(1)),
                    Digest("a" * 64),
                ),
                shared,
            )
        )
    guard.verify_before_write(
        _make_envelope(
            OperationKind.ADVANCE_OBLIGATION_STEP,
            AdvanceObligationStepRequestPayload(None, "recovery_rebind_convergence", None, None),
            shared,
        )
    )

    # Mismatched runtime_id, binding_gen, shared_root, retired (missing), wrong schema, corrupt JSON, symlink.
    _write_registry(rt, shared, revision=5, enabled=True)
    with pytest.raises(BindingAuthorityFenced):
        guard.resolve_binding(_binding_key(runtime_id=_OTHER_RUNTIME_ID))
    with pytest.raises(BindingAuthorityFenced):
        guard.resolve_binding(_binding_key(binding_gen=_STALE_GEN))
    with pytest.raises(BindingAuthorityFenced):
        guard.verify_before_write(
            _make_envelope(
                OperationKind.OBSERVE_SCOPE_STATE,
                ObserveScopeStateRequestPayload("drain_status"),
                work_dir / "other-shared",
            )
        )
    _write_registry(rt, shared, revision=6, include_binding=False)
    with pytest.raises(BindingAuthorityFenced):
        guard.resolve_binding(bk)
    _write_registry(rt, shared, revision=7, schema_version=99)
    with pytest.raises(BindingAuthorityFenced):
        guard.resolve_binding(bk)
    reg_path = rt / REGISTRY_FILENAME
    reg_path.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(BindingAuthorityFenced):
        guard.resolve_binding(bk)
    real_copy = rt / "real-registry.json"
    real_copy.write_text("{}", encoding="utf-8")
    reg_path.unlink()
    reg_path.symlink_to(real_copy)
    with pytest.raises(BindingAuthorityFenced):
        guard.resolve_binding(bk)


# ---------------------------------------------------------------------------
# 4. Real subprocess E2E via OneShotIsolatedPort
# ---------------------------------------------------------------------------


def test_oneshot_worker_registration_observe_obligation_and_fencing(work_dir: Path) -> None:
    rt = work_dir / "rt"
    shared = work_dir / "shared"
    _init_project(rt, shared, seed_running_task=False, enabled=True)
    port = OneShotIsolatedPort(
        rt,
        runtime_id=_RUNTIME_ID,
        worker_module="qqtools.plugins.qexp.entry.worker",
        worker_env=_worker_env(),
    )

    # #1 validate (read-only) & renew (mutating)
    ev_val = port.execute(
        _make_port_request(
            1,
            OperationKind.VALIDATE_AND_RENEW_REGISTRATION,
            ValidateAndRenewRegistrationRequestPayload("validate", _MACHINE, _BINDING_GEN),
            shared,
            delegator=PrincipalKind.CLI,
        ),
        timeout_seconds=10.0,
    )
    assert ev_val.authority_status is AuthorityStatus.CURRENT
    assert ev_val.effect_status is EffectStatus.PROVEN_NO_EFFECT
    assert isinstance(ev_val.payload, ValidateAndRenewRegistrationResponsePayload)
    assert ev_val.payload.eligible is True

    ev_ren = port.execute(
        _make_port_request(
            2,
            OperationKind.VALIDATE_AND_RENEW_REGISTRATION,
            ValidateAndRenewRegistrationRequestPayload("renew", _MACHINE, _BINDING_GEN),
            shared,
        ),
        timeout_seconds=10.0,
    )
    assert ev_ren.authority_status is AuthorityStatus.CURRENT
    assert ev_ren.effect_status is EffectStatus.COMMITTED
    assert isinstance(ev_ren.payload, ValidateAndRenewRegistrationResponsePayload)
    assert ev_ren.payload.eligible is True

    # #3 ObserveScopeState (fresh init VERIFIED, dirty scope_fence honest INCOMPLETE, VERIFIED after rebuild)
    ev_sf_init = port.execute(
        _make_port_request(
            3,
            OperationKind.OBSERVE_SCOPE_STATE,
            ObserveScopeStateRequestPayload("scope_fence"),
            shared,
            delegator=PrincipalKind.CLI,
        ),
        timeout_seconds=10.0,
    )
    assert ev_sf_init.authority_status is AuthorityStatus.CURRENT
    assert ev_sf_init.effect_status is EffectStatus.PROVEN_NO_EFFECT
    assert isinstance(ev_sf_init.payload, ObserveScopeStateResponsePayload)
    assert ev_sf_init.payload.verdict is ProofVerdict.VERIFIED
    assert ev_sf_init.payload.scope_vector_digest is not None

    init_store = ProjectStore(shared, storage=DurableStore(codec=_CODEC), require_class_a_for_multiwriter=True)
    cat_snap = init_store.reader.read_scope_fence(ScopeKey("ready:catalog"))
    assert cat_snap is not None
    with (
        init_store.locks.shared(init_store.locks.schema_key(), create=False),
        init_store.locks.exclusive(init_store.locks.scope_key(ScopeKey("ready:catalog"))),
    ):
        init_store.commit_scope_rebuild(
            CommitScopeRebuildRequest(
                scope_key=ScopeKey("ready:catalog"),
                expected_rev=ExpectedRevision(cat_snap.rev),
                tx_id=TxId("dirty-ready-cat"),
                covered_rev=cat_snap.rev.value,
                domain_meta={"owner_keys_digest": canonical_json_digest([])},
                updated_at=_NOW_UTC,
            ),
            actor=_AGENT_ACTOR,
        )
    ev_sf_dirty = port.execute(
        _make_port_request(
            103,
            OperationKind.OBSERVE_SCOPE_STATE,
            ObserveScopeStateRequestPayload("scope_fence"),
            shared,
            delegator=PrincipalKind.CLI,
        ),
        timeout_seconds=10.0,
    )
    assert ev_sf_dirty.authority_status is AuthorityStatus.CURRENT
    assert ev_sf_dirty.effect_status is EffectStatus.PROVEN_NO_EFFECT
    assert isinstance(ev_sf_dirty.payload, ObserveScopeStateResponsePayload)
    assert ev_sf_dirty.payload.verdict is ProofVerdict.INCOMPLETE
    assert ev_sf_dirty.payload.scope_vector_digest is not None

    cat_snap = init_store.reader.read_scope_fence(ScopeKey("ready:catalog"))
    assert cat_snap is not None
    with (
        init_store.locks.shared(init_store.locks.schema_key(), create=False),
        init_store.locks.exclusive(init_store.locks.scope_key(ScopeKey("ready:catalog"))),
    ):
        init_store.commit_scope_rebuild(
            CommitScopeRebuildRequest(
                scope_key=ScopeKey("ready:catalog"),
                expected_rev=ExpectedRevision(cat_snap.rev),
                tx_id=TxId("rebuild-ready-cat"),
                covered_rev=cat_snap.rev.value + 1,
                domain_meta={"owner_keys_digest": canonical_json_digest([])},
                updated_at=_NOW_UTC,
            ),
            actor=_AGENT_ACTOR,
        )
    ev_sf = port.execute(
        _make_port_request(
            8,
            OperationKind.OBSERVE_SCOPE_STATE,
            ObserveScopeStateRequestPayload("scope_fence"),
            shared,
            delegator=PrincipalKind.CLI,
        ),
        timeout_seconds=10.0,
    )
    assert ev_sf.authority_status is AuthorityStatus.CURRENT
    assert ev_sf.effect_status is EffectStatus.PROVEN_NO_EFFECT
    assert isinstance(ev_sf.payload, ObserveScopeStateResponsePayload)
    assert ev_sf.payload.verdict is ProofVerdict.VERIFIED
    assert ev_sf.payload.scope_vector_digest is not None

    ev_drain = port.execute(
        _make_port_request(
            4,
            OperationKind.OBSERVE_SCOPE_STATE,
            ObserveScopeStateRequestPayload("drain_status"),
            shared,
            delegator=PrincipalKind.CLI,
        ),
        timeout_seconds=10.0,
    )
    assert isinstance(ev_drain.payload, ObserveScopeStateResponsePayload)
    assert ev_drain.payload.verdict is ProofVerdict.VERIFIED
    assert ev_drain.payload.quiescent is True
    assert ev_drain.payload.summary_entries["more"] == "false"

    # #11 AdvanceObligationStep on empty outbox
    ev_adv = port.execute(
        _make_port_request(
            5,
            OperationKind.ADVANCE_OBLIGATION_STEP,
            AdvanceObligationStepRequestPayload(None, None, None, None),
            shared,
        ),
        timeout_seconds=10.0,
    )
    assert ev_adv.authority_status is AuthorityStatus.CURRENT
    assert isinstance(ev_adv.payload, AdvanceObligationStepResponsePayload)
    assert ev_adv.payload.progress_scope is ProgressScope.OUTBOX_DRAINED
    assert ev_adv.payload.more is False and ev_adv.payload.idle_blocking is False

    # Disabled binding fences require_enabled_binding=True inside real worker subprocess
    _write_registry(rt, shared, revision=2, enabled=False)
    ev_fenced_dis = port.execute(
        _make_port_request(
            6,
            OperationKind.OBSERVE_SCOPE_STATE,
            ObserveScopeStateRequestPayload("drain_status", require_enabled_binding=True),
            shared,
            binding_enabled=True,
            registry_revision=2,
        ),
        timeout_seconds=10.0,
    )
    assert ev_fenced_dis.authority_status is AuthorityStatus.STALE_FENCED
    assert ev_fenced_dis.effect_status is EffectStatus.PROVEN_NO_EFFECT

    # Retired (removed) binding fences worker subprocess cleanly
    _write_registry(rt, shared, revision=3, include_binding=False)
    ev_fenced_ret = port.execute(
        _make_port_request(
            7,
            OperationKind.OBSERVE_SCOPE_STATE,
            ObserveScopeStateRequestPayload("drain_status"),
            shared,
            registry_revision=3,
        ),
        timeout_seconds=10.0,
    )
    assert ev_fenced_ret.authority_status is AuthorityStatus.STALE_FENCED
    assert ev_fenced_ret.effect_status is EffectStatus.PROVEN_NO_EFFECT
    assert_lock_stack_empty()


# ---------------------------------------------------------------------------
# 5. Real subprocess E2E via PooledWorkerPort (warm slot reuse + progress-v3 + terminal)
# ---------------------------------------------------------------------------


def test_pooled_worker_snapshot_observe_progress_v3_and_terminal(work_dir: Path) -> None:
    rt = work_dir / "rt"
    shared = work_dir / "shared"
    store, task = _init_project(rt, shared, seed_running_task=True, enabled=True)
    assert task is not None and task.current_attempt is not None
    attempt_id = task.current_attempt.attempt_id

    port = PooledWorkerPort(
        rt,
        runtime_id=_RUNTIME_ID,
        owner_instance_id=_INSTANCE_ID,
        worker_env=_worker_env(),
    )
    try:
        port.begin_epoch()

        # #2 PublishMachineSnapshot
        r_snap = _make_port_request(
            10,
            OperationKind.PUBLISH_MACHINE_SNAPSHOT,
            PublishMachineSnapshotRequestPayload(
                machine_name=_MACHINE,
                instance_id=_INSTANCE_ID,
                snapshot_seq=Revision(1),
                stop_snapshot=False,
                observed_at=_NOW_UTC,
                usable_gpu_count=2,
                free_gpu_count=1,
                usable_cpu_count=8,
                free_cpu_count=6,
                drain_active=False,
            ),
            shared,
        )
        port.submit(r_snap)
        ev_snap = _poll_one(port, r_snap.request_id)
        assert ev_snap.authority_status is AuthorityStatus.CURRENT
        assert ev_snap.effect_status is EffectStatus.COMMITTED
        assert isinstance(ev_snap.payload, PublishMachineSnapshotResponsePayload)
        assert ev_snap.payload.accepted_snapshot_seq == Revision(1)

        # #3 ObserveScopeState(scope_kind="attempt")
        r_obs = _make_port_request(
            11,
            OperationKind.OBSERVE_SCOPE_STATE,
            ObserveScopeStateRequestPayload("attempt", task_id=task.task_id, attempt_id=attempt_id),
            shared,
        )
        port.submit(r_obs)
        ev_obs = _poll_one(port, r_obs.request_id)
        assert ev_obs.authority_status is AuthorityStatus.CURRENT
        assert isinstance(ev_obs.payload, ObserveScopeStateResponsePayload)
        assert ev_obs.payload.verdict is ProofVerdict.VERIFIED
        entries = ev_obs.payload.summary_entries
        assert entries["task_phase"] == "running"
        assert entries["attempt_status"] == "running"
        assert entries["launch_consumed"] == "true"
        assert "fencing_token" not in entries
        assert json.loads(entries["winner_claimant"])["fencing_token"] == 1
        assert entries["acquisition_id"] == "acq-entry-001"
        assert entries["binding_gen"] == _BINDING_GEN.value

        # #12 PublishProgress -> writes progress-v3/<task_id>/<attempt_id>.json under SHARED:75
        r_prog1 = _make_port_request(
            12,
            OperationKind.PUBLISH_PROGRESS,
            _progress_payload(task.task_id, attempt_id, seq=1, current=3),
            shared,
        )
        port.submit(r_prog1)
        ev_prog1 = _poll_one(port, r_prog1.request_id)
        assert ev_prog1.authority_status is AuthorityStatus.CURRENT
        assert ev_prog1.effect_status is EffectStatus.COMMITTED
        assert isinstance(ev_prog1.payload, PublishProgressResponsePayload)
        assert ev_prog1.payload.accepted_progress_seq == 1
        assert ev_prog1.payload.superseded is False

        snap_path = shared / "progress-v3" / task.task_id.value / f"{attempt_id.value}.json"
        lock_path = shared / "locks" / "progress" / f"{task.task_id.value}.lock"
        assert snap_path.is_file()
        assert lock_path.is_file()
        snap_doc = json.loads(snap_path.read_text(encoding="utf-8"))
        assert snap_doc["protocol_version"] == 3
        assert snap_doc["progress_seq"] == 1
        assert snap_doc["registration_generation"] == _BINDING_GEN.value
        assert snap_doc["progress"]["activity"]["current"] == 3

        # Stale/equal progress_seq is superseded with PROVEN_NO_EFFECT.
        r_prog_stale = _make_port_request(
            13,
            OperationKind.PUBLISH_PROGRESS,
            _progress_payload(task.task_id, attempt_id, seq=1, current=4),
            shared,
        )
        port.submit(r_prog_stale)
        ev_stale = _poll_one(port, r_prog_stale.request_id)
        assert ev_stale.authority_status is AuthorityStatus.CURRENT
        assert ev_stale.effect_status is EffectStatus.PROVEN_NO_EFFECT
        assert isinstance(ev_stale.payload, PublishProgressResponsePayload)
        assert ev_stale.payload.superseded is True

        # #10 CommitTerminalAttempt(mode="active_terminal") commits terminal phase through CompositeProjectionSink.
        r_term = _make_port_request(
            14,
            OperationKind.COMMIT_TERMINAL_ATTEMPT,
            CommitTerminalAttemptRequestPayload(
                mode="active_terminal",
                task_id=task.task_id,
                attempt_id=attempt_id,
                fencing_token=FencingToken(1),
                transition_digest=Digest("d" * 64),
                acquisition_id=AcquisitionId("acq-entry-001"),
                exit_code=0,
                terminal_status="succeeded",
                terminated_at=_NOW_UTC,
            ),
            shared,
        )
        port.submit(r_term)
        ev_term = _poll_one(port, r_term.request_id)
        assert ev_term.authority_status is AuthorityStatus.CURRENT
        assert ev_term.effect_status is EffectStatus.COMMITTED
        assert isinstance(ev_term.payload, CommitTerminalAttemptResponsePayload)
        assert ev_term.payload.decision is TxDecisionStatus.COMMITTED

        final_task = store.reader.read_task(task.task_id, ensure_durable=True)
        assert final_task is not None and final_task.phase == "succeeded"
        assert ev_snap.worker_slot == ev_obs.worker_slot == ev_prog1.worker_slot == ev_term.worker_slot
    finally:
        port.close()
        assert_lock_stack_empty()


# ---------------------------------------------------------------------------
# 6. R1 Regression tests for Findings #1, #2, #4, #5, #6, #7, #8, #9, #10
# ---------------------------------------------------------------------------


def _worker_actor(*, delegator: PrincipalKind = PrincipalKind.LIVE_AGENT) -> VerifiedActor:
    caps = _AGENT_CAPS if delegator is PrincipalKind.LIVE_AGENT else _CLI_CAPS
    return VerifiedActor.for_principal(
        PrincipalKind.WORKER,
        machine_name=_MACHINE,
        delegator=delegator,
        capabilities=caps,
        runtime_id=_RUNTIME_ID,
        executor_epoch=Epoch(1),
        registration_generation=_BINDING_GEN,
    )


def _call_handler(
    rt: Path,
    shared: Path,
    op_kind: OperationKind,
    payload: Any,
    *,
    tx_id: str = "tx-r1-001",
    delegator: PrincipalKind = PrincipalKind.LIVE_AGENT,
    budget: WorkBudget | None = None,
) -> Any:
    guard = StorageBindingAuthorityGuard(rt)
    reg = build_worker_registry(rt, authority_guard=guard)
    env = RequestEnvelope(
        protocol_version=PROTOCOL_VERSION,
        runtime_id=_RUNTIME_ID,
        executor_epoch=Epoch(1),
        request_id=RequestId("req-r1-001"),
        tx_id=TxId(tx_id),
        operation_kind=op_kind,
        binding_key=_binding_key(),
        canonical_shared_root=os.fspath(shared),
        registry_revision=Revision(1),
        delegator_principal=delegator,  # type: ignore[arg-type]
        binding_enabled=True,
        source_revisions={},
        deadline_remaining_ms=5000,
        payload=payload,
    )
    fence = WorkerMutationFence(EpochFenceStore(rt), env, authority_guard=guard)
    use_budget = (
        WorkBudget(WorkBudgetPolicy(soft_deadline_ms=5000), clock_ns=time.monotonic_ns) if budget is None else budget
    )
    return reg.get(op_kind)(env, _worker_actor(delegator=delegator), fence, use_budget)


def _seed_queued_task(store: ProjectStore, seed: int, *, rank: int, requested_gpus: int = 1) -> TaskAggregate:
    durable = DurableStore(codec=_CODEC)
    tid = TaskId.from_entropy(seed.to_bytes(8, "big"))
    agg = TaskAggregate(
        task_id=tid,
        name=f"queued-{seed}",
        created_at=_NOW_UTC,
        updated_at=_NOW_UTC,
        phase="queued",
        phase_changed_at=_NOW_UTC,
        spec_ref=TaskSpecRef(
            lane=Lane.GPU,
            requested_gpus=requested_gpus,
            requested_cpus=None,
            working_directory="/work",
            spec_digest=Digest(canonical_json_digest({"cmd": ["job", seed]})),
        ),
        placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(_MACHINE,)),
        scheduling=TaskSchedulingState(queue_rank=rank),
    )
    cell = TaskCellStore(store.layout, storage=durable, locks=store.locks)
    fences = ScopeFenceStore(store.layout, project_id=_PROJECT_ID, storage=durable, locks=store.locks)
    tx = ProjectTx(
        store.layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=store.locks,
        scope_fences=fences,
        require_class_a_for_multiwriter=True,
    )

    def _build(_cur: TaskAggregate | None) -> tuple[TaskAggregate, Any, tuple[Any, ...]]:
        def _noop() -> None:
            return None

        return agg, _noop, ()

    res = cell.publish_task_via_tx(
        tx,
        tid,
        expected_rev=ExpectedRevision(Revision(0)),
        tx_id=TxId(f"seed-q-{tid.value}"),
        build_update=_build,
        actor=_AGENT_ACTOR,
        updated_at=_NOW_UTC,
    )
    assert res.outcome == "won" and res.task is not None
    return res.task


def test_r1_finding_1_unpinned_cleanup_ack_never_reports_committed_on_budget_exhausted(work_dir: Path) -> None:
    rt = work_dir / "rt"
    shared = work_dir / "shared"
    store, task = _init_project(rt, shared, seed_running_task=True, enabled=True)
    assert task is not None and task.current_attempt is not None
    aid = task.current_attempt.attempt_id

    ob_store = ObligationStore(store.layout, storage=DurableStore(codec=_CODEC), locks=store.locks)
    ob_id = OperationId("cleanup-r1-001")
    enq = ob_store.enqueue_obligation(
        obligation_id=ob_id,
        obligation_kind="task_cleanup",
        target_id=task.task_id.value,
        tx_id=TxId("tx-enq-cleanup-r1-001"),
        actor=_AGENT_ACTOR,
        generation=Generation(1),
        state="WAITING",
        phase="awaiting_acks",
        cursor={"stage": "awaiting_acks", "fences_pushed": False, "remaining_dirs": []},
        due_at=_NOW_UTC,
        draining_eligible=True,
        payload={
            "task_id": task.task_id.value,
            "cleanup_revision": 1,
            "required_machines": [_MACHINE.value],
            "exempted_machines": {},
            "acknowledgements": {},
            "expected_attempt_ids_by_machine": {_MACHINE.value: [aid.value]},
        },
        created_at=_NOW_UTC,
    )
    assert enq.status == "committed"

    wire_ack = LocalCleanupAckEvidence(
        proof_kind="verified_no_local_residue",
        receipt_id="rcpt-r1-001",
        receipt_digest=Digest("e" * 64),
        cleaned_acquisition_ids=(AcquisitionId("acq-entry-001"),),
        verified_attempt_ids=(aid,),
        completed_at=_NOW_UTC,
    )
    ticks = iter((0, 10_000_000_000, 20_000_000_000))
    expired_budget = WorkBudget(
        WorkBudgetPolicy(
            items_limit=1,
            operations_limit=1,
            soft_deadline_ms=1,
            minimum_batch_size=1,
            initial_batch_size=1,
        ),
        clock_ns=lambda: next(ticks, 30_000_000_000),
    )
    res = _call_handler(
        rt,
        shared,
        OperationKind.ADVANCE_OBLIGATION_STEP,
        AdvanceObligationStepRequestPayload(
            obligation_id=ob_id,
            obligation_kind="task_cleanup",
            generation=None,
            phase=None,
            completed_local_cleanup_acks=(wire_ack,),
        ),
        budget=expired_budget,
    )
    assert res.effect_status is EffectStatus.PROVEN_NO_EFFECT
    assert isinstance(res.payload, AdvanceObligationStepResponsePayload)
    assert res.payload.progress_scope is ProgressScope.NONE


def test_r1_finding_2_post_commit_writes_fenced_by_epoch_flip(
    work_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from qqtools.plugins.qexp.projections import ProjectionSinkImpl

    rt = work_dir / "rt"
    shared = work_dir / "shared"
    store, task = _init_project(rt, shared, seed_running_task=True, enabled=True)
    assert task is not None and task.current_attempt is not None
    epoch_store = EpochFenceStore(rt)
    orig_on_events = ProjectionSinkImpl.on_committed_events
    fence_errors: list[MutationFenceError] = []

    def _flip_and_write(self: Any, events: tuple[Any, ...]) -> None:
        epoch_store.publish(Epoch(2), active=True, mode="normal")
        from qqtools.plugins.qexp.storage import atomic_replace_bytes

        try:
            atomic_replace_bytes(shared / "hints" / "post-commit-probe.bin", b"should-be-fenced")
        except MutationFenceError as exc:
            fence_errors.append(exc)
            raise
        orig_on_events(self, events)

    hint_path = shared / "hints" / "activity.json"
    before_hint = hint_path.read_bytes() if hint_path.exists() else None
    monkeypatch.setattr(ProjectionSinkImpl, "on_committed_events", _flip_and_write)
    with caplog.at_level("ERROR"):
        _call_handler(
            rt,
            shared,
            OperationKind.COMMIT_TERMINAL_ATTEMPT,
            CommitTerminalAttemptRequestPayload(
                mode="active_terminal",
                task_id=task.task_id,
                attempt_id=task.current_attempt.attempt_id,
                fencing_token=FencingToken(1),
                transition_digest=Digest("f" * 64),
                acquisition_id=AcquisitionId("acq-entry-001"),
                exit_code=0,
                terminal_status="succeeded",
                terminated_at=_NOW_UTC,
            ),
        )
    assert len(fence_errors) == 1
    assert "executor epoch mismatch" in str(fence_errors[0])
    assert "ProjectionSink failed" in caplog.text
    assert "Activity hint update failed" in caplog.text
    assert not (shared / "hints" / "post-commit-probe.bin").exists()
    after_hint = hint_path.read_bytes() if hint_path.exists() else None
    assert after_hint == before_hint
    assert b"tx-r1-001" not in (after_hint or b"")


def test_r1_finding_4_candidates_pagination_uses_next_continuation(work_dir: Path) -> None:
    from qqtools.plugins.qexp.project import TaskUpsertedEvent, ready_owner_scope_key
    from qqtools.plugins.qexp.projections import ProjectionSinkImpl
    from qqtools.plugins.qexp.projections.ready.index import ReadyIndex

    rt = work_dir / "rt"
    shared = work_dir / "shared"
    store, _ = _init_project(rt, shared, seed_running_task=False, enabled=True)
    t1 = _seed_queued_task(store, 101, rank=1, requested_gpus=4)
    t2 = _seed_queued_task(store, 102, rank=2, requested_gpus=4)
    t3 = _seed_queued_task(store, 103, rank=3, requested_gpus=1)
    durable = DurableStore(codec=_CODEC)
    owner_scope = ready_owner_scope_key(t1.placement, group_name=t1.group_name)
    sink = ProjectionSinkImpl(store, default_actor=_AGENT_ACTOR, storage=durable, locks=store.locks)
    sink.on_committed_events(
        (
            TaskUpsertedEvent(t1.task_id, t1.rev or Revision(1), TxId("tx-p1"), owner_scope, owner_scope, False, t1),
            TaskUpsertedEvent(t2.task_id, t2.rev or Revision(1), TxId("tx-p2"), owner_scope, owner_scope, False, t2),
            TaskUpsertedEvent(t3.task_id, t3.rev or Revision(1), TxId("tx-p3"), owner_scope, owner_scope, False, t3),
        )
    )
    ReadyIndex(
        store.layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=store.locks,
        reader=store.reader,
        project_store=store,
    ).rebuild_owner(owner_scope, actor=_AGENT_ACTOR, updated_at=_NOW_UTC)
    for scope in (ScopeKey("ready:catalog"), owner_scope):
        cur = store.reader.read_scope_fence(scope, ensure_durable=True)
        if cur is None:
            continue
        with (
            store.locks.shared(store.locks.schema_key(), create=False),
            store.locks.exclusive(store.locks.scope_key(scope)),
        ):
            cur = store.reader.read_scope_fence(scope, ensure_durable=True)
            assert cur is not None
            extra_meta = (
                {"owner_keys_digest": canonical_json_digest([owner_scope.value])}
                if scope.value == "ready:catalog"
                else cur.domain_meta
            )
            store.commit_scope_rebuild(
                CommitScopeRebuildRequest(
                    scope_key=scope,
                    expected_rev=ExpectedRevision(cur.rev),
                    tx_id=TxId(f"clean-{scope.value.replace(':', '-')}"),
                    covered_rev=cur.rev.value + 1,
                    scope_incarnation=cur.scope_incarnation,
                    clear_tx_ids=tuple(it.tx_id for it in cur.pending.values()),
                    view_root=cur.view_root,
                    view_root_digest=cur.view_root_digest,
                    domain_meta=extra_meta,
                    updated_at=_NOW_UTC,
                ),
                actor=_AGENT_ACTOR,
            )
    _call_handler(
        rt,
        shared,
        OperationKind.PUBLISH_MACHINE_SNAPSHOT,
        PublishMachineSnapshotRequestPayload(
            machine_name=_MACHINE,
            instance_id=_INSTANCE_ID,
            snapshot_seq=Revision(1),
            stop_snapshot=False,
            observed_at=_NOW_UTC,
            usable_gpu_count=2,
            free_gpu_count=2,
            usable_cpu_count=8,
            free_cpu_count=8,
        ),
    )
    res1 = _call_handler(
        rt,
        shared,
        OperationKind.OBSERVE_CANDIDATES,
        ObserveCandidatesRequestPayload("gpu", "primary", OperationId("rnd-1"), max_candidates=1),
    )
    assert isinstance(res1.payload, ObserveCandidatesResponsePayload)
    assert res1.payload.verdict is ProofVerdict.INCOMPLETE
    assert res1.payload.more is True
    assert res1.payload.continuation_cursor is not None

    res2 = _call_handler(
        rt,
        shared,
        OperationKind.OBSERVE_CANDIDATES,
        ObserveCandidatesRequestPayload(
            "gpu",
            "primary",
            OperationId("rnd-2"),
            max_candidates=16,
            continuation_cursor=res1.payload.continuation_cursor,
        ),
    )
    assert isinstance(res2.payload, ObserveCandidatesResponsePayload)
    assert res2.payload.verdict is ProofVerdict.VERIFIED
    assert res2.payload.candidate_task_ids == (t3.task_id,)


def test_r1_finding_5_claim_and_launch_expected_rev_and_claim_digest_roundtrip(work_dir: Path) -> None:
    rt = work_dir / "rt"
    shared = work_dir / "shared"
    store, _ = _init_project(rt, shared, seed_running_task=False, enabled=True)
    task = _seed_queued_task(store, 201, rank=1)
    assert task.rev is not None
    claim_digest = Digest("1" * 64)
    acq_id = AcquisitionId("acq-r1-claim")

    stale_claim = _call_handler(
        rt,
        shared,
        OperationKind.COMMIT_CLAIM,
        CommitClaimRequestPayload(
            task_id=task.task_id,
            acquisition_id=acq_id,
            machine_name=_MACHINE,
            lane="gpu",
            expected_task_rev=ExpectedRevision(Revision(task.rev.value + 5)),
            claim_digest=claim_digest,
            gpu_ids=(0,),
            cpu_count=0,
        ),
        tx_id="tx-stale-claim",
    )
    assert stale_claim.effect_status is EffectStatus.PROVEN_NO_EFFECT
    assert stale_claim.payload.decision is TxDecisionStatus.SEALED_REJECTED

    ok_claim = _call_handler(
        rt,
        shared,
        OperationKind.COMMIT_CLAIM,
        CommitClaimRequestPayload(
            task_id=task.task_id,
            acquisition_id=acq_id,
            machine_name=_MACHINE,
            lane="gpu",
            expected_task_rev=ExpectedRevision(task.rev),
            claim_digest=claim_digest,
            gpu_ids=(0,),
            cpu_count=0,
        ),
        tx_id="tx-ok-claim",
    )
    assert ok_claim.effect_status is EffectStatus.COMMITTED
    assert ok_claim.payload.attempt_id is not None and ok_claim.payload.fencing_token is not None

    rec_res = _call_handler(
        rt,
        shared,
        OperationKind.RECONCILE_TX,
        ReconcileTxRequestPayload(
            mode="execution_reconcile",
            subject_kind=TxSubjectKind.COMMIT_CLAIM,
            task_id=task.task_id,
            original_tx_id=TxId("tx-ok-claim"),
            input_digest=claim_digest,
            acquisition_id=acq_id,
        ),
        tx_id="tx-rec-claim",
    )
    assert isinstance(rec_res.payload, ReconcileTxResponsePayload)
    assert rec_res.payload.input_digest == claim_digest
    assert rec_res.payload.decision is TxDecisionStatus.COMMITTED

    stale_auth = _call_handler(
        rt,
        shared,
        OperationKind.AUTHORIZE_LAUNCH,
        AuthorizeLaunchRequestPayload(
            task_id=task.task_id,
            attempt_id=ok_claim.payload.attempt_id,
            fencing_token=ok_claim.payload.fencing_token,
            launch_id=LaunchId("lnch-r1-stale"),
            acquisition_id=acq_id,
            expected_task_rev=ExpectedRevision(Revision(ok_claim.payload.task_rev.value + 9)),
            authorization_digest=Digest("2" * 64),
        ),
        tx_id="tx-stale-auth",
    )
    assert stale_auth.effect_status is EffectStatus.PROVEN_NO_EFFECT
    assert stale_auth.payload.decision is TxDecisionStatus.SEALED_REJECTED


def test_r1_findings_6_7_8_cold_release_proof_dispatch_fencing_and_renewed_lease(work_dir: Path) -> None:
    from dataclasses import replace

    from qqtools.plugins.qexp.agent.dispatch import DispatchCoordinator, _ClaimRef
    from qqtools.plugins.qexp.execution.proofs import ProofCheckVerdict, verify_release_due_proof
    from qqtools.plugins.qexp.machine.responsibilities import (
        LocalResponsibilityRecord,
        LocalResponsibilityState,
        ResponsibilityExecution,
        ResponsibilityIdentity,
        ResponsibilityResources,
        ResponsibilitySendGate,
        ResponsibilitySettlement,
    )

    rt = work_dir / "rt"
    shared = work_dir / "shared"
    store, task = _init_project(rt, shared, seed_running_task=True, enabled=True)
    assert task is not None and task.current_attempt is not None and task.active_claim is not None
    durable = DurableStore(codec=_CODEC)
    tid = task.task_id
    aid2 = task.current_attempt.attempt_id

    renewed_exp = "2026-12-22T09:30:00Z"
    renewed_at = "2026-12-22T08:15:00Z"
    with (
        store.locks.shared(store.locks.schema_key(), create=False),
        store.locks.exclusive(store.locks.task_key(tid)),
    ):
        write_task_lease(
            store.layout,
            storage=durable,
            locks=store.locks,
            record=TaskLeaseRecord(
                task_id=tid,
                attempt_id=aid2,
                fencing_token=FencingToken(1),
                machine_name=_MACHINE,
                lease_seq=2,
                renewed_at=renewed_at,
                lease_expires_at=renewed_exp,
                clock_observation_id="obs-renew-1",
                clock_error_bound_seconds=0.1,
            ),
        )

    aid_cold = AttemptId(task_id=tid, attempt_number=9)
    cold_rel = ReleaseDueRecord(
        effect_id="rel-cold-009",
        acquisition_id=AcquisitionId("acq-cold-009"),
        machine_name=_MACHINE,
        attempt_id=aid_cold,
        fencing_token=FencingToken(9),
        reason="superseded_cold",
        source_tx_id=TxId("tx-sup-cold"),
        source_rev=1,
        payload_digest=Digest("9" * 64),
    )
    rel_page_rel = "releases/p000000.abcdef0123456789.00000001.json"
    rel_page_path = store.layout.task_dir(tid) / rel_page_rel
    rel_page_path.parent.mkdir(parents=True, exist_ok=True)
    rel_page_doc = {
        "schema_format": 7,
        "kind": "pending_releases_page",
        "task_id": tid.value,
        "page_index": 0,
        "prev_page": None,
        "items": [cold_rel.to_dict()],
    }
    rel_page_bytes = canonical_json_bytes(rel_page_doc, record_type="pending_releases_page")
    rel_page_path.write_bytes(rel_page_bytes)
    rel_root = PageChainRoot(
        page_ref=rel_page_rel,
        page_index=0,
        total_live=1,
        digest=Digest(sha256_bytes(rel_page_bytes)),
    )
    patched = replace(task, pending_releases=PendingReleasesState(hot=(), pending_releases_root=rel_root))
    cell = TaskCellStore(store.layout, storage=durable, locks=store.locks)
    fences = ScopeFenceStore(store.layout, project_id=_PROJECT_ID, storage=durable, locks=store.locks)
    tx = ProjectTx(
        store.layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=store.locks,
        scope_fences=fences,
        require_class_a_for_multiwriter=True,
    )

    def _update(_cur: TaskAggregate | None) -> tuple[TaskAggregate, Any, tuple[Any, ...]]:
        def _noop() -> None:
            return None

        return patched, _noop, ()

    upd = cell.publish_task_via_tx(
        tx,
        tid,
        expected_rev=ExpectedRevision(task.rev or Revision(1)),
        tx_id=TxId("tx-add-cold-rel"),
        build_update=_update,
        actor=_AGENT_ACTOR,
        updated_at=_NOW_UTC,
    )
    assert upd.outcome == "won"

    res_active = _call_handler(
        rt,
        shared,
        OperationKind.OBSERVE_SCOPE_STATE,
        ObserveScopeStateRequestPayload("attempt", task_id=tid, attempt_id=aid2),
    )
    from datetime import timedelta

    from qqtools.plugins.qexp.kernel import format_utc_seconds, parse_utc_strict

    entries_active = res_active.payload.summary_entries
    lease_policy = store.reader.read_lease_policy()
    expected_renew_dt = min(
        parse_utc_strict(renewed_at) + timedelta(seconds=lease_policy.renew_interval_seconds),
        parse_utc_strict(renewed_exp),
    )
    assert entries_active["lease_expires_at"] == renewed_exp
    assert entries_active["lease_renew_at"] == format_utc_seconds(expected_renew_dt)
    assert parse_utc_strict(entries_active["lease_renew_at"]) > parse_utc_strict(renewed_at)
    assert "release_due" not in entries_active
    assert "fencing_token" not in entries_active
    dummy_coord = object.__new__(DispatchCoordinator)
    claim_ref = _ClaimRef(
        acquisition_id=AcquisitionId("acq-entry-001"),
        task_id=tid,
        tx_id=TxId("tx-claim-check"),
        claim_digest=Digest("a" * 64),
        binding_key=_binding_key(),
        expected_attempt_id=aid2,
    )
    assert dummy_coord._extract_claim_fencing(entries_active, claim_ref) == (aid2, FencingToken(1))

    res_cold = _call_handler(
        rt,
        shared,
        OperationKind.OBSERVE_SCOPE_STATE,
        ObserveScopeStateRequestPayload("attempt", task_id=tid, attempt_id=aid_cold),
    )
    rel_json = json.loads(res_cold.payload.summary_entries["release_due"])
    rec_resp = LocalResponsibilityRecord(
        schema_version=2,
        acquisition_id=AcquisitionId("acq-cold-009"),
        rev=1,
        state=LocalResponsibilityState.EXIT_AWAITING_SHARED,
        capacity_held=False,
        identity=ResponsibilityIdentity(
            runtime_id=_RUNTIME_ID,
            project_id=_PROJECT_ID,
            shared_root=os.fspath(shared),
            machine_name=_MACHINE,
            binding_generation=_BINDING_GEN,
            task_id=tid,
            group_name=None,
            attempt_id=aid_cold,
            attempt_number=9,
            fencing_token=FencingToken(9),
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
        send_gate=ResponsibilitySendGate(
            tx_id=TxId("tx-sup-cold"),
            executor_epoch=Epoch(1),
            request_id=RequestId("req-cold-009"),
            committed_at=_NOW_UTC,
        ),
        execution=ResponsibilityExecution(
            local_exited_at=_NOW_UTC,
            local_exit_proof={"exit_code": 0},
        ),
        settlement=ResponsibilitySettlement(release_due_effect_id="rel-cold-009"),
        cleanup_receipt=None,
        created_at=_NOW_UTC,
        updated_at=_NOW_UTC,
    )
    proof_res = verify_release_due_proof(rec_resp, rel_json)
    assert proof_res.verdict is ProofCheckVerdict.REPAIRABLE

    _call_handler(
        rt,
        shared,
        OperationKind.COMMIT_TERMINAL_ATTEMPT,
        CommitTerminalAttemptRequestPayload(
            mode="active_terminal",
            task_id=tid,
            attempt_id=aid2,
            fencing_token=FencingToken(1),
            transition_digest=Digest("c" * 64),
            acquisition_id=AcquisitionId("acq-entry-001"),
            exit_code=0,
            terminal_status="succeeded",
            terminated_at=_NOW_UTC,
        ),
    )
    res_term = _call_handler(
        rt,
        shared,
        OperationKind.OBSERVE_SCOPE_STATE,
        ObserveScopeStateRequestPayload("attempt", task_id=tid, attempt_id=aid2),
    )
    t_entries = res_term.payload.summary_entries
    assert t_entries["shared_settled"] == "true"
    assert t_entries["shared_outcome"] == "succeeded"
    assert t_entries["shared_proof_kind"] == "terminal_attempt"
    assert t_entries["shared_proof_ref"] and len(t_entries["shared_proof_digest"]) == 64


def test_r1_finding_9_malformed_registry_cases_fenced(work_dir: Path) -> None:
    rt = work_dir / "rt"
    shared = work_dir / "shared"
    shared.mkdir(parents=True)
    guard = StorageBindingAuthorityGuard(rt)
    bk = _binding_key()
    reg_path = rt / REGISTRY_FILENAME

    def _base_doc() -> dict[str, Any]:
        return {
            "schema_version": REGISTRY_SCHEMA_VERSION,
            "revision": 1,
            "bindings": [
                {
                    "project_id": _PROJECT_ID.value,
                    "shared_root": os.fspath(shared),
                    "machine_name": _MACHINE.value,
                    "enabled": True,
                    "binding_generation": _BINDING_GEN.value,
                    "runtime_id": _RUNTIME_ID.value,
                    "runtime_root": os.fspath(rt),
                    "recovery_operation_id": None,
                    "recovery_previous_generation": None,
                    "recovery_confirmed_at": None,
                }
            ],
            "active_recoveries": {},
        }

    rt.mkdir(parents=True, exist_ok=True)
    doc = _base_doc()
    doc["active_recoveries"] = {_PROJECT_ID.value: {"operation_id": "op-1", "phase": "bad\nphase"}}
    reg_path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(BindingAuthorityFenced):
        guard.resolve_binding(bk)

    doc = _base_doc()
    doc["confirmed_recoveries"] = {
        "op-conf-1": {
            "operation_id": "op-conf-1",
            "project_id": _PROJECT_ID.value,
            "successor_generation": _BINDING_GEN.value,
            "confirmed_at": _NOW_UTC,
            "registry_revision": 0,
            "receipt_digest": "a" * 64,
        }
    }
    reg_path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(BindingAuthorityFenced):
        guard.resolve_binding(bk)

    doc = _base_doc()
    doc["bindings"][0]["recovery_previous_generation"] = "bad generation!"
    reg_path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(BindingAuthorityFenced):
        guard.resolve_binding(bk)

    doc = _base_doc()
    doc["bindings"][0]["runtime_root"] = os.fspath(work_dir / "other-rt")
    reg_path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(BindingAuthorityFenced):
        guard.resolve_binding(bk)

    doc = _base_doc()
    dup = dict(doc["bindings"][0])
    dup["project_id"] = "proj-dup"
    doc["bindings"].append(dup)
    reg_path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(BindingAuthorityFenced):
        guard.resolve_binding(bk)


def test_r1_finding_10_renew_expected_revision_uses_value(work_dir: Path) -> None:
    rt = work_dir / "rt"
    shared = work_dir / "shared"
    _init_project(rt, shared, seed_running_task=False, enabled=True)
    res = _call_handler(
        rt,
        shared,
        OperationKind.VALIDATE_AND_RENEW_REGISTRATION,
        ValidateAndRenewRegistrationRequestPayload(
            action="renew",
            machine_name=_MACHINE,
            expected_registration_gen=_BINDING_GEN,
            expected_revision=ExpectedRevision(Revision(99)),
        ),
    )
    assert res.effect_status is EffectStatus.PROVEN_NO_EFFECT
    assert res.payload.eligible is False


# ---------------------------------------------------------------------------
# 7. R2 Regression tests for Slice B R2 Findings #1, #2, #5, #6
# ---------------------------------------------------------------------------


def test_r2_finding_1_claim_replay_rejects_mismatched_acquisition_and_reconstructs_from_decision(
    work_dir: Path,
) -> None:
    from dataclasses import replace

    from qqtools.plugins.qexp.kernel import ConflictError

    rt = work_dir / "rt"
    shared = work_dir / "shared"
    store, _ = _init_project(rt, shared, seed_running_task=False, enabled=True)
    task = _seed_queued_task(store, 301, rank=1)
    assert task.rev is not None
    claim_digest = Digest("3" * 64)
    first = _call_handler(
        rt,
        shared,
        OperationKind.COMMIT_CLAIM,
        CommitClaimRequestPayload(
            task_id=task.task_id,
            acquisition_id=AcquisitionId("acq-r2-orig"),
            machine_name=_MACHINE,
            lane="gpu",
            expected_task_rev=ExpectedRevision(task.rev),
            claim_digest=claim_digest,
            gpu_ids=(0,),
            cpu_count=0,
        ),
        tx_id="tx-r2-claim-1",
    )
    assert first.effect_status is EffectStatus.COMMITTED
    orig_attempt = first.payload.attempt_id
    orig_token = first.payload.fencing_token
    assert orig_attempt is not None and orig_token is not None

    with pytest.raises(ConflictError):
        _call_handler(
            rt,
            shared,
            OperationKind.COMMIT_CLAIM,
            CommitClaimRequestPayload(
                task_id=task.task_id,
                acquisition_id=AcquisitionId("acq-r2-other"),
                machine_name=_MACHINE,
                lane="gpu",
                expected_task_rev=ExpectedRevision(task.rev),
                claim_digest=claim_digest,
                gpu_ids=(0,),
                cpu_count=0,
            ),
            tx_id="tx-r2-claim-1",
        )

    durable = DurableStore(codec=_CODEC)
    cur = store.reader.read_task(task.task_id, ensure_durable=True)
    assert cur is not None and cur.active_claim is not None and cur.current_attempt is not None
    new_aid = AttemptId(task_id=task.task_id, attempt_number=2)
    moved = replace(
        cur,
        active_claim=replace(
            cur.active_claim,
            attempt_id=new_aid,
            attempt_number=2,
            fencing_token=FencingToken(2),
            acquisition_id=AcquisitionId("acq-r2-newer"),
        ),
        current_attempt=replace(cur.current_attempt, attempt_id=new_aid, attempt_number=2),
    )
    cell = TaskCellStore(store.layout, storage=durable, locks=store.locks)
    fences = ScopeFenceStore(store.layout, project_id=_PROJECT_ID, storage=durable, locks=store.locks)
    tx = ProjectTx(
        store.layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=store.locks,
        scope_fences=fences,
        require_class_a_for_multiwriter=True,
    )
    upd = cell.publish_task_via_tx(
        tx,
        task.task_id,
        expected_rev=ExpectedRevision(cur.rev or Revision(1)),
        tx_id=TxId("tx-r2-move-claim"),
        build_update=lambda _c: (moved, lambda: None, ()),
        actor=_AGENT_ACTOR,
        updated_at=_NOW_UTC,
    )
    assert upd.outcome == "won"

    replayed = _call_handler(
        rt,
        shared,
        OperationKind.COMMIT_CLAIM,
        CommitClaimRequestPayload(
            task_id=task.task_id,
            acquisition_id=AcquisitionId("acq-r2-orig"),
            machine_name=_MACHINE,
            lane="gpu",
            expected_task_rev=ExpectedRevision(task.rev),
            claim_digest=claim_digest,
            gpu_ids=(0,),
            cpu_count=0,
        ),
        tx_id="tx-r2-claim-1",
    )
    assert replayed.effect_status is EffectStatus.COMMITTED
    assert replayed.payload.attempt_id == orig_attempt
    assert replayed.payload.fencing_token == orig_token


def test_r2_finding_2_historical_terminal_observable_from_decision(work_dir: Path) -> None:
    from dataclasses import replace

    from qqtools.plugins.qexp.project import CommitHistoricalTerminalRequest
    from qqtools.plugins.qexp.project.task_cell import DetachedAttemptEntry, DetachedAttemptsState

    rt = work_dir / "rt"
    shared = work_dir / "shared"
    store, task = _init_project(rt, shared, seed_running_task=True, enabled=True)
    assert task is not None
    tid = task.task_id
    det_aid = AttemptId(task_id=tid, attempt_number=7)
    det_entry = DetachedAttemptEntry(
        attempt_id=det_aid,
        attempt_number=7,
        fencing_token=FencingToken(7),
        machine_name=_MACHINE,
        acquisition_id=AcquisitionId("acq-r2-hist-7"),
        launch_id=LaunchId("lnch-r2-hist-7"),
        superseded_tx_id=TxId("tx-sup-r2-7"),
        superseded_at=_NOW_UTC,
    )
    patched = replace(task, detached_live_attempts=DetachedAttemptsState(hot=(det_entry,)))
    durable = DurableStore(codec=_CODEC)
    cell = TaskCellStore(store.layout, storage=durable, locks=store.locks)
    fences = ScopeFenceStore(store.layout, project_id=_PROJECT_ID, storage=durable, locks=store.locks)
    tx = ProjectTx(
        store.layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=store.locks,
        scope_fences=fences,
        require_class_a_for_multiwriter=True,
    )
    upd = cell.publish_task_via_tx(
        tx,
        tid,
        expected_rev=ExpectedRevision(task.rev or Revision(1)),
        tx_id=TxId("tx-add-det-7"),
        build_update=lambda _c: (patched, lambda: None, ()),
        actor=_AGENT_ACTOR,
        updated_at=_NOW_UTC,
    )
    assert upd.outcome == "won"

    hist_out = store.commit_historical_terminal(
        CommitHistoricalTerminalRequest(
            task_id=tid,
            attempt_id=det_aid,
            fencing_token=FencingToken(7),
            terminal_phase="failed",
            tx_id=TxId("tx-hist-term-7"),
            completed_at=_NOW_UTC,
            exit_code=1,
        ),
        actor=_AGENT_ACTOR,
    )
    assert hist_out.status == "committed"

    obs = _call_handler(
        rt,
        shared,
        OperationKind.OBSERVE_SCOPE_STATE,
        ObserveScopeStateRequestPayload("attempt", task_id=tid, attempt_id=det_aid),
    )
    entries = obs.payload.summary_entries
    assert entries["shared_settled"] == "true"
    assert entries["shared_outcome"] == "failed"
    assert entries["shared_proof_kind"] == "terminal_attempt"
    assert entries["shared_proof_ref"].startswith(f"attempts/{tid.value}/7.final.")
    assert len(entries["shared_proof_digest"]) == 64


def test_r2_finding_5_partial_obligation_precondition_never_overwritten(work_dir: Path) -> None:
    rt = work_dir / "rt"
    shared = work_dir / "shared"
    store, task = _init_project(rt, shared, seed_running_task=True, enabled=True)
    assert task is not None and task.current_attempt is not None
    aid = task.current_attempt.attempt_id

    ob_store = ObligationStore(store.layout, storage=DurableStore(codec=_CODEC), locks=store.locks)
    ob_id = OperationId("cleanup-r2-gen2")
    enq = ob_store.enqueue_obligation(
        obligation_id=ob_id,
        obligation_kind="task_cleanup",
        target_id=task.task_id.value,
        tx_id=TxId("tx-enq-r2-gen2"),
        actor=_AGENT_ACTOR,
        generation=Generation(2),
        state="WAITING",
        phase="awaiting_acks",
        cursor={"stage": "awaiting_acks", "fences_pushed": False, "remaining_dirs": []},
        due_at=_NOW_UTC,
        draining_eligible=True,
        payload={
            "task_id": task.task_id.value,
            "cleanup_revision": 1,
            "required_machines": [_MACHINE.value],
            "exempted_machines": {},
            "acknowledgements": {},
            "expected_attempt_ids_by_machine": {_MACHINE.value: [aid.value]},
        },
        created_at=_NOW_UTC,
    )
    assert enq.status == "committed"

    wire_ack = LocalCleanupAckEvidence(
        proof_kind="verified_no_local_residue",
        receipt_id="rcpt-r2-stale",
        receipt_digest=Digest("4" * 64),
        cleaned_acquisition_ids=(AcquisitionId("acq-entry-001"),),
        verified_attempt_ids=(aid,),
        completed_at=_NOW_UTC,
    )
    res = _call_handler(
        rt,
        shared,
        OperationKind.ADVANCE_OBLIGATION_STEP,
        AdvanceObligationStepRequestPayload(
            obligation_id=ob_id,
            obligation_kind="task_cleanup",
            generation=Generation(1),
            phase=None,
            completed_local_cleanup_acks=(wire_ack,),
        ),
    )
    assert res.effect_status is EffectStatus.PROVEN_NO_EFFECT
    after = store.reader.read_obligation_item(ob_id, ensure_durable=True)
    assert after is not None and after.generation == Generation(2)
    assert after.payload["acknowledgements"] == {}


def test_r2_finding_6_durable_ack_replay_ignores_refreshed_completed_at(work_dir: Path) -> None:
    rt = work_dir / "rt"
    shared = work_dir / "shared"
    store, task = _init_project(rt, shared, seed_running_task=True, enabled=True)
    assert task is not None and task.current_attempt is not None
    aid = task.current_attempt.attempt_id

    ob_store = ObligationStore(store.layout, storage=DurableStore(codec=_CODEC), locks=store.locks)
    ob_id = OperationId("cleanup-r2-replay")
    enq = ob_store.enqueue_obligation(
        obligation_id=ob_id,
        obligation_kind="task_cleanup",
        target_id=task.task_id.value,
        tx_id=TxId("tx-enq-r2-replay"),
        actor=_AGENT_ACTOR,
        generation=Generation(1),
        state="WAITING",
        phase="awaiting_acks",
        cursor={"stage": "awaiting_acks", "fences_pushed": False, "remaining_dirs": []},
        due_at=_NOW_UTC,
        draining_eligible=True,
        payload={
            "task_id": task.task_id.value,
            "cleanup_revision": 1,
            "required_machines": [_MACHINE.value, "peer-waiting"],
            "exempted_machines": {},
            "acknowledgements": {
                _MACHINE.value: {
                    "proof_kind": "verified_no_local_residue",
                    "receipt_id": "rcpt-r2-001",
                    "receipt_digest": "5" * 64,
                    "verified_attempt_ids": [aid.value],
                    "acknowledged_at": "2026-12-22T08:00:00Z",
                }
            },
            "expected_attempt_ids_by_machine": {_MACHINE.value: [aid.value], "peer-waiting": []},
        },
        created_at=_NOW_UTC,
    )
    assert enq.status == "committed"

    wire_ack = LocalCleanupAckEvidence(
        proof_kind="verified_no_local_residue",
        receipt_id="rcpt-r2-001",
        receipt_digest=Digest("5" * 64),
        cleaned_acquisition_ids=(AcquisitionId("acq-entry-001"),),
        verified_attempt_ids=(aid,),
        completed_at="2026-12-22T08:45:00Z",
    )
    res = _call_handler(
        rt,
        shared,
        OperationKind.ADVANCE_OBLIGATION_STEP,
        AdvanceObligationStepRequestPayload(
            obligation_id=ob_id,
            obligation_kind="task_cleanup",
            generation=Generation(1),
            phase="awaiting_acks",
            completed_local_cleanup_acks=(wire_ack,),
        ),
    )
    assert res.effect_status is EffectStatus.COMMITTED


# ---------------------------------------------------------------------------
# 8. R3 Regression tests for Astra R3 Findings #1 and #2
# ---------------------------------------------------------------------------


def test_r3_finding_1_cancelled_supersede_prefers_historical_terminal_over_last_archive_ref(work_dir: Path) -> None:
    from dataclasses import replace

    from qqtools.plugins.qexp.project import CommitHistoricalTerminalRequest
    from qqtools.plugins.qexp.project.task_cell import DetachedAttemptEntry, DetachedAttemptsState, TaskArchiveRef

    rt = work_dir / "rt"
    shared = work_dir / "shared"
    store, task = _init_project(rt, shared, seed_running_task=True, enabled=True)
    assert task is not None and task.current_attempt is not None
    tid = task.task_id
    aid1 = task.current_attempt.attempt_id

    cancel_archive_rel = f"attempts/{tid.value}/1.cancel0000000001.json"
    cancel_claim_rel = f"claims/archive/{tid.value}/1.cancel0000000001.json"
    cancel_ref = TaskArchiveRef(
        attempt_ref=cancel_archive_rel,
        claim_ref=cancel_claim_rel,
        digest=Digest("a" * 64),
    )
    det_entry = DetachedAttemptEntry(
        attempt_id=aid1,
        attempt_number=1,
        fencing_token=FencingToken(1),
        machine_name=_MACHINE,
        acquisition_id=AcquisitionId("acq-entry-001"),
        launch_id=LaunchId("lnch-entry-001"),
        superseded_tx_id=TxId("tx-cancel-sup-1"),
        superseded_at=_NOW_UTC,
    )
    cancelled_task = replace(
        task,
        phase="cancelled",
        active_claim=None,
        current_attempt=None,
        last_archive_ref=cancel_ref,
        detached_live_attempts=DetachedAttemptsState(hot=(det_entry,)),
    )
    durable = DurableStore(codec=_CODEC)
    cell = TaskCellStore(store.layout, storage=durable, locks=store.locks)
    fences = ScopeFenceStore(store.layout, project_id=_PROJECT_ID, storage=durable, locks=store.locks)
    tx = ProjectTx(
        store.layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=store.locks,
        scope_fences=fences,
        require_class_a_for_multiwriter=True,
    )
    upd = cell.publish_task_via_tx(
        tx,
        tid,
        expected_rev=ExpectedRevision(task.rev or Revision(1)),
        tx_id=TxId("tx-cancel-sup-1"),
        build_update=lambda _c: (cancelled_task, lambda: None, ()),
        actor=_AGENT_ACTOR,
        updated_at=_NOW_UTC,
    )
    assert upd.outcome == "won"

    hist_out = store.commit_historical_terminal(
        CommitHistoricalTerminalRequest(
            task_id=tid,
            attempt_id=aid1,
            fencing_token=FencingToken(1),
            terminal_phase="failed",
            tx_id=TxId("tx-hist-r3-1"),
            completed_at=_NOW_UTC,
            exit_code=2,
        ),
        actor=_AGENT_ACTOR,
    )
    assert hist_out.status == "committed"

    obs = _call_handler(
        rt,
        shared,
        OperationKind.OBSERVE_SCOPE_STATE,
        ObserveScopeStateRequestPayload("attempt", task_id=tid, attempt_id=aid1),
    )
    entries = obs.payload.summary_entries
    assert entries["shared_settled"] == "true"
    assert entries["shared_outcome"] == "failed"
    assert entries["shared_proof_kind"] == "terminal_attempt"
    assert entries["shared_proof_ref"].startswith(f"attempts/{tid.value}/1.final.")
    assert entries["shared_proof_ref"] != cancel_archive_rel
    final_bytes = (shared / entries["shared_proof_ref"]).read_bytes()
    assert entries["shared_proof_digest"] == sha256_bytes(final_bytes)


def test_r3_finding_2_durable_ack_replay_succeeds_after_obligation_terminal(work_dir: Path) -> None:
    from qqtools.plugins.qexp.project.obligations import CommitObligationStepRequest

    rt = work_dir / "rt"
    shared = work_dir / "shared"
    store, task = _init_project(rt, shared, seed_running_task=True, enabled=True)
    assert task is not None and task.current_attempt is not None
    aid = task.current_attempt.attempt_id

    ob_store = ObligationStore(store.layout, storage=DurableStore(codec=_CODEC), locks=store.locks)
    ob_id = OperationId("cleanup-r3-terminal")
    enq = ob_store.enqueue_obligation(
        obligation_id=ob_id,
        obligation_kind="task_cleanup",
        target_id=task.task_id.value,
        tx_id=TxId("tx-enq-r3-term"),
        actor=_AGENT_ACTOR,
        generation=Generation(1),
        state="WAITING",
        phase="awaiting_acks",
        cursor={"stage": "awaiting_acks", "fences_pushed": False, "remaining_dirs": []},
        due_at=_NOW_UTC,
        draining_eligible=True,
        payload={
            "task_id": task.task_id.value,
            "cleanup_revision": 1,
            "required_machines": [_MACHINE.value],
            "exempted_machines": {},
            "acknowledgements": {
                _MACHINE.value: {
                    "proof_kind": "verified_no_local_residue",
                    "receipt_id": "rcpt-r3-001",
                    "receipt_digest": "6" * 64,
                    "verified_attempt_ids": [aid.value],
                    "acknowledged_at": "2026-12-22T08:00:00Z",
                }
            },
            "expected_attempt_ids_by_machine": {_MACHINE.value: [aid.value]},
        },
        created_at=_NOW_UTC,
    )
    assert enq.status == "committed" and enq.record is not None

    done = ob_store.commit_obligation_step(
        CommitObligationStepRequest(
            expected_key=enq.record.key,
            tx_id=TxId("tx-complete-r3-term"),
            next_state="COMPLETED",
            next_phase="completed",
            next_cursor={"stage": "completed", "fences_pushed": True, "remaining_dirs": []},
            next_due_at=_NOW_UTC,
            retirement_proof={"cleaned": True},
            updated_at=_NOW_UTC,
        ),
        actor=_AGENT_ACTOR,
    )
    assert done.status == "committed"

    wire_ack = LocalCleanupAckEvidence(
        proof_kind="verified_no_local_residue",
        receipt_id="rcpt-r3-001",
        receipt_digest=Digest("6" * 64),
        cleaned_acquisition_ids=(AcquisitionId("acq-entry-001"),),
        verified_attempt_ids=(aid,),
        completed_at="2026-12-22T08:52:00Z",
    )
    for req_gen, req_phase in ((Generation(1), "awaiting_acks"), (None, None)):
        res = _call_handler(
            rt,
            shared,
            OperationKind.ADVANCE_OBLIGATION_STEP,
            AdvanceObligationStepRequestPayload(
                obligation_id=ob_id,
                obligation_kind="task_cleanup",
                generation=req_gen,
                phase=req_phase,
                completed_local_cleanup_acks=(wire_ack,),
            ),
        )
        assert res.effect_status is EffectStatus.COMMITTED

    stale = _call_handler(
        rt,
        shared,
        OperationKind.ADVANCE_OBLIGATION_STEP,
        AdvanceObligationStepRequestPayload(
            obligation_id=ob_id,
            obligation_kind="task_cleanup",
            generation=Generation(2),
            phase=None,
            completed_local_cleanup_acks=(wire_ack,),
        ),
    )
    assert stale.effect_status is EffectStatus.PROVEN_NO_EFFECT


def test_r4_corrupt_cold_decision_index_fails_closed(work_dir: Path) -> None:
    from qqtools.plugins.qexp.kernel import FailClosedError
    from qqtools.plugins.qexp.project.task_cell import TaskArchiveRef, TxDecisionRecord

    rt = work_dir / "rt"
    shared = work_dir / "shared"
    store, task = _init_project(rt, shared, seed_running_task=True, enabled=True)
    assert task is not None and task.current_attempt is not None
    tid = task.task_id
    aid1 = task.current_attempt.attempt_id

    durable = DurableStore(codec=_CODEC)
    cell = TaskCellStore(store.layout, storage=durable, locks=store.locks)
    fences = ScopeFenceStore(store.layout, project_id=_PROJECT_ID, storage=durable, locks=store.locks)
    tx = ProjectTx(
        store.layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=store.locks,
        scope_fences=fences,
        require_class_a_for_multiwriter=True,
    )
    cur = task
    cancel_ref = TaskArchiveRef(
        attempt_ref=f"attempts/{tid.value}/1.cancel0000000001.json",
        claim_ref=f"claims/archive/{tid.value}/1.cancel0000000001.json",
        digest=Digest("a" * 64),
    )
    for idx in range(40):
        rec = TxDecisionRecord(
            tx_id=TxId(f"tx-r4-fill-{idx:03d}"),
            subject_kind=TxSubjectKind.COMMIT_CLAIM,
            op_kind="commit_claim",
            outcome="committed",
            commit_nonce=f"{idx:032x}",
            input_digest=Digest(f"{idx:064x}"),
            rev=(cur.rev.value if cur.rev is not None else 1) + 1,
            summary={"idx": idx},
        )
        tx_id = TxId(f"tx-r4-fill-{idx:03d}")
        cur_snap = cur

        def _build(
            live: TaskAggregate | None,
            *,
            _rec: TxDecisionRecord = rec,
            _tx_id: TxId = tx_id,
            _fallback: TaskAggregate = cur_snap,
        ) -> tuple[TaskAggregate, Any, tuple[Any, ...]]:
            base_agg = _fallback if live is None else live
            bounded, pre_commit = cell.prepare_overflows(
                base_agg,
                tx_id=_tx_id,
                add_decisions=(_rec,),
                phase="cancelled",
                active_claim=None,
                current_attempt=None,
                last_archive_ref=cancel_ref,
                updated_at=_NOW_UTC,
            )
            return bounded, pre_commit, ()

        upd = cell.publish_task_via_tx(
            tx,
            tid,
            expected_rev=ExpectedRevision(cur.rev or Revision(1)),
            tx_id=tx_id,
            build_update=_build,
            actor=_AGENT_ACTOR,
            updated_at=_NOW_UTC,
        )
        assert upd.outcome == "won" and upd.task is not None
        cur = upd.task
        if cur.tx_decisions.cold_count > 0:
            break
    cold_root = cur.tx_decisions.cold_index_root
    assert cold_root is not None

    idx_path = store.layout.task_dir(tid) / cold_root.page_ref
    idx_path.write_text('{"corrupt": true}', encoding="utf-8")

    with pytest.raises(FailClosedError):
        _call_handler(
            rt,
            shared,
            OperationKind.OBSERVE_SCOPE_STATE,
            ObserveScopeStateRequestPayload("attempt", task_id=tid, attempt_id=aid1),
        )


# ---------------------------------------------------------------------------
# 5. Schema-parity contract: StorageBindingAuthorityGuard vs ProjectRegistry
# ---------------------------------------------------------------------------


def test_storage_binding_authority_guard_schema_parity_with_project_registry(work_dir: Path) -> None:
    """Verify ``StorageBindingAuthorityGuard`` parses every real ``ProjectRegistry`` lifecycle state."""
    from types import MappingProxyType

    from qqtools.plugins.qexp.entry import worker as worker_mod
    from qqtools.plugins.qexp.machine import (
        MACHINE_SCHEMA_VERSION,
        ActiveRecoveryFence,
        ConfirmedRecoveryRecord,
        LocalRegistryLockRank,
        MachinePaths,
        ProjectBinding,
        ProjectRegistry,
        RegistrySnapshot,
    )
    from qqtools.plugins.qexp.machine import registry as reg_mod
    from qqtools.plugins.qexp.storage import LockHierarchy, LockKey

    # 1. Constant & key-set parity between machine/registry.py and entry/worker.py.
    assert worker_mod.REGISTRY_SCHEMA_VERSION == MACHINE_SCHEMA_VERSION
    assert worker_mod.REGISTRY_MAX_BYTES == reg_mod.REGISTRY_MAX_BYTES
    assert worker_mod.MAX_CONFIRMED_RECOVERIES == reg_mod.MAX_CONFIRMED_RECOVERIES
    assert worker_mod._REGISTRY_REQUIRED_KEYS == reg_mod._REGISTRY_KEYS
    assert worker_mod._REGISTRY_OPTIONAL_KEYS == reg_mod._REGISTRY_OPTIONAL_KEYS
    assert worker_mod._BINDING_KEYS == reg_mod._BINDING_KEYS
    assert worker_mod._ACTIVE_RECOVERY_KEYS == reg_mod._FENCE_KEYS
    assert worker_mod._CONFIRMED_RECOVERY_KEYS == reg_mod._CONFIRMED_RECOVERY_KEYS

    rt = work_dir / "parity-rt"
    shared = work_dir / "parity-shared"
    shared.mkdir(parents=True)
    paths = MachinePaths.resolve(rt, allow_volatile_for_test=True)
    from qqtools.plugins.qexp.machine import MachineIdentity

    ident = MachineIdentity(paths).load_or_initialize(seed="parity-rt", now_iso="2026-12-22T09:00:00Z")
    rt_id = ident.runtime_id
    assert paths.projects_registry_file.name == REGISTRY_FILENAME
    registry = ProjectRegistry(paths)
    guard = StorageBindingAuthorityGuard(paths.root)

    # 2. Direct RegistrySnapshot.to_dict() serialization parity (including confirmed_recoveries).
    op_id = OperationId("rec-parity-001")
    successor_gen = Incarnation("inc-0002")
    confirmed_ts = "2026-12-22T09:00:00Z"
    sample_binding = ProjectBinding(
        project_id=_PROJECT_ID,
        shared_root=os.fspath(shared),
        machine_name=_MACHINE,
        enabled=True,
        binding_generation=successor_gen,
        runtime_id=_RUNTIME_ID,
        runtime_root=os.fspath(paths.root),
        recovery_operation_id=op_id,
        recovery_previous_generation=_BINDING_GEN,
        recovery_confirmed_at=confirmed_ts,
    )
    sample_confirmed = ConfirmedRecoveryRecord(
        operation_id=op_id,
        project_id=_PROJECT_ID,
        successor_generation=successor_gen,
        confirmed_at=confirmed_ts,
        registry_revision=Revision(4),
        receipt_digest=Digest("e" * 64),
    )
    sample_snapshot = RegistrySnapshot(
        revision=Revision(4),
        bindings=(sample_binding,),
        active_recoveries=MappingProxyType(
            {_PROJECT_ID: ActiveRecoveryFence(operation_id=op_id, phase="install_successor")}
        ),
        confirmed_recoveries=MappingProxyType({op_id: sample_confirmed}),
    )
    serialized = sample_snapshot.to_dict()
    assert set(serialized.keys()) == set(worker_mod._REGISTRY_REQUIRED_KEYS | worker_mod._REGISTRY_OPTIONAL_KEYS)
    assert isinstance(serialized["bindings"], list) and len(serialized["bindings"]) == 1
    assert set(serialized["bindings"][0].keys()) == set(worker_mod._BINDING_KEYS)
    assert set(serialized["active_recoveries"][_PROJECT_ID.value].keys()) == set(worker_mod._ACTIVE_RECOVERY_KEYS)
    assert set(serialized["confirmed_recoveries"][op_id.value].keys()) == set(worker_mod._CONFIRMED_RECOVERY_KEYS)

    # 3. Real ProjectRegistry writes across all binding lifecycle states.
    # State A: enabled
    initial_binding = ProjectBinding(
        project_id=_PROJECT_ID,
        shared_root=os.fspath(shared),
        machine_name=_MACHINE,
        enabled=True,
        binding_generation=_BINDING_GEN,
        runtime_id=rt_id,
        runtime_root=os.fspath(paths.root),
    )
    snap_enabled = registry.upsert_binding(initial_binding, blocking=True)
    assert isinstance(snap_enabled, RegistrySnapshot)
    bk_initial = _binding_key(runtime_id=rt_id, binding_gen=_BINDING_GEN)
    resolved_enabled = guard.resolve_binding(bk_initial)
    assert resolved_enabled == ResolvedBinding(shared, _MACHINE, _BINDING_GEN, "enabled")
    guard.verify_before_write(
        _make_envelope(
            OperationKind.OBSERVE_CANDIDATES,
            ObserveCandidatesRequestPayload("gpu", "primary", OperationId("op-parity-en")),
            shared,
            binding_key=bk_initial,
            runtime_id=rt_id,
            registry_revision=snap_enabled.revision.value,
        )
    )

    # State B: disabled
    disabled_result = registry.set_enabled(
        _PROJECT_ID,
        False,
        expected_machine_name=_MACHINE,
        expected_revision=ExpectedRevision(snap_enabled.revision),
        blocking=True,
    )
    assert isinstance(disabled_result, tuple)
    snap_disabled, _ = disabled_result
    assert isinstance(snap_disabled, RegistrySnapshot)
    assert guard.resolve_binding(bk_initial) == ResolvedBinding(shared, _MACHINE, _BINDING_GEN, "disabled")
    with pytest.raises(BindingAuthorityFenced):
        guard.verify_before_write(
            _make_envelope(
                OperationKind.OBSERVE_CANDIDATES,
                ObserveCandidatesRequestPayload("gpu", "primary", OperationId("op-parity-dis")),
                shared,
                binding_key=bk_initial,
                runtime_id=rt_id,
                registry_revision=snap_disabled.revision.value,
            )
        )
    with pytest.raises(BindingAuthorityFenced):
        guard.verify_before_write(
            _make_envelope(
                OperationKind.ADVANCE_OBLIGATION_STEP,
                AdvanceObligationStepRequestPayload(None, "closed_gc", None, None),
                shared,
                binding_key=bk_initial,
                runtime_id=rt_id,
                registry_revision=snap_disabled.revision.value,
                binding_enabled=False,
            )
        )
    guard.verify_before_write(
        _make_envelope(
            OperationKind.ADVANCE_OBLIGATION_STEP,
            AdvanceObligationStepRequestPayload(None, "terminal_cleanup", None, None),
            shared,
            binding_key=bk_initial,
            runtime_id=rt_id,
            registry_revision=snap_disabled.revision.value,
            binding_enabled=False,
        )
    )

    # State C: recovering (active recovery fence installed via real ProjectRegistry)
    disabled_binding = snap_disabled.bindings[0]
    snap_recovering = registry.commit_recovery_transition(
        operation_id=op_id,
        project_id=_PROJECT_ID,
        expected_revision=ExpectedRevision(snap_disabled.revision),
        expected_old=disabled_binding,
        next_binding=disabled_binding,
        next_fence=ActiveRecoveryFence(operation_id=op_id, phase="install_successor"),
        blocking=True,
    )
    assert isinstance(snap_recovering, RegistrySnapshot)
    assert guard.resolve_binding(bk_initial) == ResolvedBinding(shared, _MACHINE, _BINDING_GEN, "recovering")
    with pytest.raises(BindingAuthorityFenced):
        guard.verify_before_write(
            _make_envelope(
                OperationKind.COMMIT_CLAIM,
                CommitClaimRequestPayload(
                    TaskId.from_entropy((7).to_bytes(8, "big")),
                    AcquisitionId("acq-parity-1"),
                    _MACHINE,
                    "gpu",
                    ExpectedRevision(Revision(1)),
                    Digest("a" * 64),
                ),
                shared,
                binding_key=bk_initial,
                runtime_id=rt_id,
                registry_revision=snap_recovering.revision.value,
            )
        )
    guard.verify_before_write(
        _make_envelope(
            OperationKind.ADVANCE_OBLIGATION_STEP,
            AdvanceObligationStepRequestPayload(None, "recovery_rebind_convergence", None, None),
            shared,
            binding_key=bk_initial,
            runtime_id=rt_id,
            registry_revision=snap_recovering.revision.value,
            binding_enabled=False,
        )
    )
    guard.verify_before_write(
        _make_envelope(
            OperationKind.OBSERVE_SCOPE_STATE,
            ObserveScopeStateRequestPayload("drain_status"),
            shared,
            binding_key=bk_initial,
            runtime_id=rt_id,
            registry_revision=snap_recovering.revision.value,
            binding_enabled=False,
        )
    )

    # State D: confirmed recovery (successor generation enabled, fence cleared, confirmed_recoveries persisted)
    next_rev = Revision(snap_recovering.revision.value + 1)
    successor_binding = ProjectBinding(
        project_id=_PROJECT_ID,
        shared_root=os.fspath(shared),
        machine_name=_MACHINE,
        enabled=True,
        binding_generation=successor_gen,
        runtime_id=rt_id,
        runtime_root=os.fspath(paths.root),
        recovery_operation_id=op_id,
        recovery_previous_generation=_BINDING_GEN,
        recovery_confirmed_at=confirmed_ts,
    )
    confirmed_rec = ConfirmedRecoveryRecord(
        operation_id=op_id,
        project_id=_PROJECT_ID,
        successor_generation=successor_gen,
        confirmed_at=confirmed_ts,
        registry_revision=next_rev,
        receipt_digest=Digest("f" * 64),
    )
    lock_key = LockKey("local", int(LocalRegistryLockRank.REGISTRY), paths.registry_lock)
    with LockHierarchy().exclusive(lock_key, blocking=True, create=True) as acq:
        assert acq.acquired
        snap_confirmed = registry.commit_recovery_transition_locked(
            operation_id=op_id,
            project_id=_PROJECT_ID,
            expected_revision=ExpectedRevision(snap_recovering.revision),
            expected_old=snap_recovering.bindings[0],
            next_binding=successor_binding,
            next_fence=None,
            confirmed_recovery=confirmed_rec,
        )
    assert snap_confirmed.revision == next_rev
    raw_on_disk = json.loads(paths.projects_registry_file.read_text(encoding="utf-8"))
    assert op_id.value in raw_on_disk["confirmed_recoveries"]
    assert raw_on_disk["bindings"][0]["recovery_operation_id"] == op_id.value
    assert raw_on_disk["bindings"][0]["recovery_previous_generation"] == _BINDING_GEN.value
    assert raw_on_disk["bindings"][0]["recovery_confirmed_at"] == confirmed_ts

    # Guard accepts successor generation as enabled and fences retired predecessor generation.
    bk_successor = _binding_key(runtime_id=rt_id, binding_gen=successor_gen)
    assert guard.resolve_binding(bk_successor) == ResolvedBinding(shared, _MACHINE, successor_gen, "enabled")
    with pytest.raises(BindingAuthorityFenced):
        guard.resolve_binding(bk_initial)
    guard.verify_before_write(
        _make_envelope(
            OperationKind.OBSERVE_CANDIDATES,
            ObserveCandidatesRequestPayload("gpu", "primary", OperationId("op-parity-conf")),
            shared,
            binding_key=bk_successor,
            runtime_id=rt_id,
            registry_revision=snap_confirmed.revision.value,
        )
    )
    with pytest.raises(BindingAuthorityFenced):
        guard.verify_before_write(
            _make_envelope(
                OperationKind.OBSERVE_SCOPE_STATE,
                ObserveScopeStateRequestPayload("drain_status"),
                shared,
                binding_key=bk_successor,
                runtime_id=rt_id,
                registry_revision=snap_confirmed.revision.value + 1,
            )
        )
    assert_lock_stack_empty()


def test_worker_observe_scope_group_bounded_pagination_and_handler_results(work_dir: Path) -> None:
    from qqtools.plugins.qexp.isolation import HandlerResult
    from qqtools.plugins.qexp.projections.coverage import MonotonicDelta, ProjectionReasonCode
    from qqtools.plugins.qexp.projections.observation import ObservationIndex, ObservationRow, observation_shard_hex

    rt_root = work_dir / "rt-grp-obs"
    shared = work_dir / "shared-grp-obs" / ".qexp"
    store, _ = _init_project(rt_root, shared, seed_running_task=False, enabled=True)
    EpochFenceStore(rt_root).publish(Epoch(1), active=True)

    obs = ObservationIndex(
        store.layout,
        project_id=_PROJECT_ID,
        storage=DurableStore(codec=_CODEC),
        locks=store.locks,
        reader=store.reader,
        project_store=store,
    )
    for idx in range(16):
        obs.bootstrap_shard_if_missing(f"{idx:02x}", actor=_CLI_ACTOR)

    tids = sorted((TaskId.from_entropy((1000 + i).to_bytes(8, "big")) for i in range(5)), key=lambda t: t.value)
    by_shard: dict[str, list[ObservationRow]] = {}
    for idx, tid in enumerate(tids):
        row = ObservationRow(
            task_id=tid.value,
            source_task_rev=1,
            tombstone_bit=0,
            submission_op_id=None,
            name=f"w-job-{idx}",
            group_name="grp-worker",
            phase="succeeded" if idx < 3 else "queued",
            paused=False,
            phase_changed_at=_NOW_UTC,
            lane="gpu",
            requested_gpus=1,
            requested_cpus=None,
            queue_rank=idx if idx >= 3 else None,
            claim_machine=None,
            current_attempt_id=None,
            created_at=_NOW_UTC,
        )
        by_shard.setdefault(observation_shard_hex(tid.value), []).append(row)
    for hx, rows in sorted(by_shard.items()):
        scope = ScopeKey(f"obs:{hx}")
        tx = TxId(f"tx-wgrp-{hx}")
        from qqtools.plugins.qexp.project import BumpScopeFencesRequest, ScopeTouch

        store.bump_scope_fences(
            BumpScopeFencesRequest(
                touches=(
                    ScopeTouch(
                        scope_key=scope,
                        entity_kind="task",
                        subject_id=rows[0].task_id,
                        min_source_rev=1,
                        op_kind="upsert",
                    ),
                ),
                tx_id=tx,
            ),
            actor=_CLI_ACTOR,
        )
        deltas = tuple(MonotonicDelta(tx, r.task_id, (1,), "upsert", 0, r.to_dict()) for r in rows)
        assert obs.apply_task_deltas(scope, tx, deltas, actor=_CLI_ACTOR) == "published"

    guard = StorageBindingAuthorityGuard(rt_root)
    registry = build_worker_registry(rt_root, authority_guard=guard)
    handler = registry.get(OperationKind.OBSERVE_SCOPE_STATE)
    epoch_store = EpochFenceStore(rt_root)
    prod_policy = WorkBudgetPolicy(
        items_limit=512, operations_limit=640, bytes_limit=8 * 1024 * 1024, soft_deadline_ms=2000
    )

    def _call(payload: ObserveScopeStateRequestPayload, *, budget: WorkBudget | None = None) -> HandlerResult[Any]:
        env = _make_envelope(OperationKind.OBSERVE_SCOPE_STATE, payload, shared)
        fence = WorkerMutationFence(epoch_store, env, authority_guard=guard)
        eff_budget = WorkBudget(prod_policy, clock_ns=time.monotonic_ns) if budget is None else budget
        res = handler(env, _AGENT_ACTOR, fence, eff_budget)
        assert isinstance(res, HandlerResult)
        assert res.effect_status is EffectStatus.PROVEN_NO_EFFECT
        return res

    # 1. Invalid group name returns explicit HandlerResult(UNVERIFIED).
    bad_grp = _call(ObserveScopeStateRequestPayload("attempt", scope_keys=("group:bad group!",)))
    assert bad_grp.payload is not None and bad_grp.payload.verdict is ProofVerdict.UNVERIFIED

    # 2. Continuation without expected_vector_digest returns explicit HandlerResult(UNVERIFIED).
    no_dig = _call(
        ObserveScopeStateRequestPayload(
            "attempt", scope_keys=("group:grp-worker",), continuation_cursor="opaque-cur", max_entries=2
        )
    )
    assert no_dig.payload is not None and no_dig.payload.verdict is ProofVerdict.UNVERIFIED

    # 3. Single-page bounded pagination across max_entries=2 collects all 5 tasks in strict TaskId order.
    collected: list[ObservedTaskState] = []
    pinned_digest: Digest | None = None
    cursor: str | None = None
    pages = 0
    while True:
        res = _call(
            ObserveScopeStateRequestPayload(
                "attempt",
                scope_keys=("group:grp-worker",),
                expected_vector_digest=pinned_digest,
                continuation_cursor=cursor,
                max_entries=2,
            )
        )
        pages += 1
        assert res.reason is None
        pl = res.payload
        assert isinstance(pl, ObserveScopeStateResponsePayload)
        assert pl.verdict is ProofVerdict.VERIFIED
        assert pl.scope_vector_digest is not None
        assert set(pl.summary_entries.keys()) == {"group_name", "coverage_state"}
        assert pl.summary_entries["coverage_state"] == "verified"
        if pinned_digest is None:
            pinned_digest = pl.scope_vector_digest
        else:
            assert pl.scope_vector_digest == pinned_digest
        collected.extend(pl.task_states)
        if not pl.more:
            assert pl.continuation_cursor is None
            break
        assert pl.continuation_cursor is not None and pl.continuation_cursor != cursor
        cursor = pl.continuation_cursor
    assert pages == 3
    assert [st.task_id for st in collected] == tids
    assert [st.phase for st in collected] == ["succeeded", "succeeded", "succeeded", "queued", "queued"]

    # 4. Stale expected_vector_digest with valid cursor returns STALE with VECTOR_CHANGED reason.
    stale_res = _call(
        ObserveScopeStateRequestPayload(
            "attempt",
            scope_keys=("group:grp-worker",),
            expected_vector_digest=Digest("0" * 64),
            continuation_cursor=cursor,
            max_entries=2,
        )
    )
    assert stale_res.payload is not None and stale_res.payload.verdict is ProofVerdict.STALE
    assert stale_res.reason == ProjectionReasonCode.VECTOR_CHANGED.to_ref()

    # 5. Deterministic 0-progress WorkBudget exhaustion returns INCOMPLETE + BUDGET_EXHAUSTED.
    tiny_budget = WorkBudget(
        WorkBudgetPolicy(
            items_limit=1, operations_limit=2, bytes_limit=4096, soft_deadline_ms=1000, initial_batch_size=1
        ),
        clock_ns=time.monotonic_ns,
    )
    ex_res = _call(
        ObserveScopeStateRequestPayload("attempt", scope_keys=("group:grp-worker",), max_entries=50),
        budget=tiny_budget,
    )
    assert ex_res.reason == ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref()
    assert ex_res.payload is not None
    assert ex_res.payload.verdict is ProofVerdict.INCOMPLETE
    assert ex_res.payload.more is True
    assert ex_res.payload.task_states == ()
    assert_lock_stack_empty()
