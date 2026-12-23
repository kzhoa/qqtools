"""End-to-end integration tests for ``app/queries/{agent_health,doctor}.py`` (G3-Q04)."""

from __future__ import annotations

import fcntl
import json
import os
import secrets
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.agent.telemetry import (
    FAULTS_FILENAME,
    HEALTH_FILENAME,
    INSTANCE_FILENAME,
    FaultStore,
    build_instance_payload,
)
from qqtools.plugins.qexp.app.queries.agent_health import (
    inspect_agent_status,
    inspect_diagnostics,
    inspect_machine_status,
    inspect_reservations,
)
from qqtools.plugins.qexp.app.queries.doctor import (
    inspect_binding,
    inspect_machine_doctor,
    inspect_operation,
    inspect_prelaunch_evidence,
    inspect_project_doctor,
    inspect_ready_index,
    inspect_upgrade_status,
    verify_integrity,
)
from qqtools.plugins.qexp.app.queries.facade import QueryFacade
from qqtools.plugins.qexp.app.queries.models import CoverageState
from qqtools.plugins.qexp.execution.evidence import (
    IntentPendingRecord,
    LaunchAbortedRecord,
    LaunchIntentRecord,
    write_intent_pending,
    write_launch_aborted,
    write_launch_intent,
)
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AttemptId,
    BootId,
    Digest,
    ExpectedRevision,
    FencingToken,
    HostId,
    Incarnation,
    InstanceId,
    LaunchClaimant,
    LaunchId,
    MachineName,
    Nonce,
    OperationId,
    PrincipalCapabilities,
    PrincipalKind,
    ProjectId,
    ProofVerdict,
    ReasonRef,
    Revision,
    ScopeKey,
    TaskId,
    TxId,
    ValidationError,
    VerifiedActor,
)
from qqtools.plugins.qexp.machine import (
    AgentConfig,
    AgentLifecycleStore,
    CapacityLedger,
    IdleJobConfig,
    LifecycleOwner,
    LocalResponsibilityRecord,
    LocalResponsibilityState,
    MachineConfigStore,
    MachineIdentity,
    MachinePaths,
    ProjectBinding,
    ProjectRegistry,
    ResponsibilityExecution,
    ResponsibilityIdentity,
    ResponsibilityResources,
    ResponsibilitySendGate,
    ResponsibilitySettlement,
    verify_canonical_shared_root,
)
from qqtools.plugins.qexp.project import (
    DEPENDENCY_SHARD_COUNT,
    OBSERVATION_SHARD_COUNT,
    CommitScopeRebuildRequest,
    ProjectLayout,
    ProjectStore,
    RegisterMachineRequest,
    ScopeFenceStore,
    initialize_shared_root,
)
from qqtools.plugins.qexp.projections.coverage.vector import ProjectionReasonCode
from qqtools.plugins.qexp.projections.dependencies.index import DependencyIndex
from qqtools.plugins.qexp.projections.observation.index import ObservationIndex
from qqtools.plugins.qexp.storage import (
    DurableStore,
    IoBoundaryViolationError,
    LockHierarchy,
    LockKey,
    ReadOnlyViolationError,
    atomic_replace_json,
    canonical_json_digest,
    ensure_directory,
    forbid_root_io_guard,
    os_env,
)
from qqtools.plugins.qexp.storage.locks import ensure_lock_file

_NOW_UTC = "2026-12-22T09:00:00Z"


def _new_task_id() -> TaskId:
    return TaskId.from_entropy(secrets.token_bytes(16))


def _actor(
    caps: PrincipalCapabilities = PrincipalCapabilities.MUTATE_REGISTRATION,
    machine_name: MachineName | None = None,
) -> VerifiedActor:
    return VerifiedActor(
        principal=PrincipalKind.LIVE_AGENT,
        capabilities=caps,
        machine_name=machine_name or MachineName("node-a"),
    )


def _snapshot_tree(root: Path) -> dict[str, tuple[int, int, int]]:
    """Capture ``{rel_path: (ino, size, mtime_ns)}`` without modifying anything."""
    out: dict[str, tuple[int, int, int]] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        filenames.sort()
        base = Path(dirpath)
        for name in (*dirnames, *filenames):
            p = base / name
            st = os.lstat(p)
            out[str(p.relative_to(root))] = (st.st_ino, st.st_size, st.st_mtime_ns)
    return out


def _chmod_tree_readonly(root: Path) -> list[tuple[Path, int]]:
    """Remove write bits recursively; return original modes for restoration."""
    saved: list[tuple[Path, int]] = []
    for dirpath, dirnames, filenames in os.walk(root, topdown=False):
        base = Path(dirpath)
        for name in filenames:
            p = base / name
            mode = os.lstat(p).st_mode & 0o7777
            saved.append((p, mode))
            os.chmod(p, mode & ~0o222)
        mode = os.lstat(base).st_mode & 0o7777
        saved.append((base, mode))
        os.chmod(base, mode & ~0o222)
    return saved


def _restore_modes(saved: list[tuple[Path, int]]) -> None:
    for path, mode in reversed(saved):
        try:
            os.chmod(path, mode)
        except OSError:
            pass


def _write_telemetry_files(
    paths: MachinePaths,
    *,
    runtime_id: str,
    instance_id: str,
    health_seq: int = 5,
    faults_seq: int = 5,
    faults_instance_id: str | None = None,
    health_state: str = "healthy",
    interval_seconds: float = 5.0,
    last_completed_mono: float = 100.0,
    overflow_count: int = 0,
    faults_coverage: str = "complete",
    active_faults: list[dict[str, Any]] | None = None,
    history_ring: list[dict[str, Any]] | None = None,
    boot_id: str,
    pid: int,
    start_ticks: int,
    gpu_probe: dict[str, Any] | None = None,
) -> None:
    ensure_directory(paths.diagnostics_dir, mode=0o755)
    inst_payload = build_instance_payload(
        runtime_id=runtime_id,
        instance_id=instance_id,
        sample_seq=health_seq,
        startup_sequence=1,
        agent_version="2.0.0",
        boot_id=boot_id,
        pid=pid,
        start_ticks=start_ticks,
        started_at=_NOW_UTC,
        phase="active",
        admitted=True,
        configured_agent_mode="daemon",
        observed_agent_mode="daemon",
        policy_revision_requested=1,
        policy_revision_acknowledged=1,
        registry_revision=1,
        ready=True,
        waiting_for_first_registration=False,
        persisted_at=_NOW_UTC,
    )
    atomic_replace_json(paths.diagnostics_dir / INSTANCE_FILENAME, inst_payload, max_bytes=32_768)

    health_payload: dict[str, Any] = {
        "schema_version": 2,
        "kind": "control_plane_health",
        "runtime_id": runtime_id,
        "instance_id": instance_id,
        "sample_seq": health_seq,
        "state": health_state,
        "interval_seconds": interval_seconds,
        "effective_stale_after_seconds": 3.0 * interval_seconds,
        "process": {
            "boot_id": boot_id,
            "pid": pid,
            "start_ticks": start_ticks,
            "clock_domain": "CLOCK_MONOTONIC",
        },
        "heartbeat": {"state": "healthy"},
        "authority": {"state": "healthy"},
        "reactor": {"state": health_state, "last_completed_mono": last_completed_mono},
        "gpu_probe": gpu_probe or {"status": "available", "per_gpu_external_mib": {"0": 0}},
        "persisted_at": _NOW_UTC,
    }
    atomic_replace_json(paths.diagnostics_dir / HEALTH_FILENAME, health_payload, max_bytes=65_536)

    faults_payload: dict[str, Any] = {
        "schema_version": 2,
        "kind": "agent_faults",
        "runtime_id": runtime_id,
        "instance_id": faults_instance_id if faults_instance_id is not None else instance_id,
        "sample_seq": faults_seq,
        "coverage": faults_coverage,
        "overflow_count": overflow_count,
        "history_evicted_count": 0,
        "roster_cursor": None,
        "active": active_faults if active_faults is not None else [],
        "history_ring": history_ring if history_ring is not None else [],
        "persisted_at": _NOW_UTC,
    }
    atomic_replace_json(paths.diagnostics_dir / FAULTS_FILENAME, faults_payload, max_bytes=131_072)


def _setup_machine_and_project(tmp_path: Path) -> dict[str, Any]:
    """Create a real local ``MachineRuntime`` and a real Format-7 shared project."""
    runtime_root = tmp_path / "machine-rt"
    shared_root = tmp_path / "shared-proj"
    paths = MachinePaths.resolve(runtime_root, allow_volatile_for_test=True)
    ensure_directory(paths.root, mode=0o755)
    ensure_directory(paths.locks_dir, mode=0o755)
    ensure_directory(paths.responsibilities_dir, mode=0o755)

    ident = MachineIdentity(paths).load_or_initialize(now_iso=_NOW_UTC)
    my_pid = os.getpid()
    proc = os_env.observe_process_identity(my_pid)
    assert proc.stat is not None
    boot_id = os_env.read_boot_id()
    instance_id = InstanceId(secrets.token_hex(16))

    lc_store = AgentLifecycleStore(paths)
    lc_store.initialize_fresh(runtime_id=ident.runtime_id, registry_revision=Revision(0), now_iso=_NOW_UTC)
    lc_store.enter_starting(
        runtime_id=ident.runtime_id,
        owner=LifecycleOwner(instance_id, BootId(boot_id), my_pid, proc.stat.start_time_ticks),
        registry_revision=Revision(0),
        now_iso=_NOW_UTC,
    )

    def _activate(rec: Any) -> Any:
        from dataclasses import replace

        return replace(rec, state="ACTIVE", updated_at=_NOW_UTC)

    lc_store.locked_update(_activate)

    machine_name = MachineName("node-a")
    cfg_store = MachineConfigStore(paths)
    cfg_store.save_config(
        AgentConfig(2, Revision(1), machine_name, "daemon", 5.0, _NOW_UTC),
        blocking=True,
    )

    ledger = CapacityLedger(paths, runtime_id=ident.runtime_id, runtime_generation=1)
    ledger.initialize_preemptible_lease_slot(
        runtime_generation=1,
        capabilities=PrincipalCapabilities.MUTATE_CAPACITY,
        blocking=True,
    )
    ensure_lock_file(paths.scheduler_lock, mode=0o644)
    ensure_lock_file(paths.config_lock, mode=0o644)
    ensure_lock_file(paths.registry_lock, mode=0o644)
    ensure_lock_file(paths.local_admission_lock, mode=0o644)
    ensure_lock_file(paths.agent_lifecycle_lock, mode=0o644)

    store = DurableStore()
    proj_ident = initialize_shared_root(shared_root, storage=store)
    layout = ProjectLayout(shared_root)
    proj_store = ProjectStore(shared_root, storage=store)
    binding_gen = Incarnation(secrets.token_hex(16))
    proj_store.register_machine(
        RegisterMachineRequest(
            machine_name=machine_name,
            runtime_id=ident.runtime_id,
            shared_root=shared_root,
            host_id=ident.host_id,
            registration_generation=binding_gen,
        ),
        actor=_actor(),
    )

    verified_root = verify_canonical_shared_root(shared_root)
    ProjectRegistry(paths).upsert_binding(
        ProjectBinding(
            project_id=proj_ident.project_id,
            shared_root=verified_root.path,
            machine_name=machine_name,
            enabled=True,
            binding_generation=binding_gen,
            runtime_id=ident.runtime_id,
            runtime_root=str(paths.root),
        ),
        blocking=True,
    )

    _write_telemetry_files(
        paths,
        runtime_id=ident.runtime_id.value,
        instance_id=instance_id.value,
        boot_id=boot_id,
        pid=my_pid,
        start_ticks=proc.stat.start_time_ticks,
        last_completed_mono=100.0,
    )

    return {
        "paths": paths,
        "runtime_root": runtime_root,
        "shared_root": shared_root,
        "layout": layout,
        "proj_store": proj_store,
        "ident": ident,
        "proj_ident": proj_ident,
        "machine_name": machine_name,
        "binding_gen": binding_gen,
        "instance_id": instance_id,
        "boot_id": boot_id,
        "pid": my_pid,
        "start_ticks": proc.stat.start_time_ticks,
        "ledger": ledger,
    }


def _rebuild_clean_scopes(env: dict[str, Any]) -> None:
    """Publish clean ``ScopeFence`` roots and all observation/dependency shards."""
    proj_store: ProjectStore = env["proj_store"]
    layout: ProjectLayout = env["layout"]
    pid: ProjectId = env["proj_ident"].project_id
    durable = DurableStore()
    fences = ScopeFenceStore(layout, project_id=pid, storage=durable, locks=proj_store.locks)
    actor = VerifiedActor(
        principal=PrincipalKind.CLI,
        capabilities=PrincipalCapabilities.ADVANCE_OBLIGATION,
        machine_name=env["machine_name"],
    )
    dep_graph_snap = proj_store.reader.read_dependency_graph(ensure_durable=True)
    for sk, meta in (
        (ScopeKey("ready:catalog"), {"owner_keys_digest": canonical_json_digest([])}),
        (ScopeKey("dep:graph"), {"covered_graph_rev": dep_graph_snap.graph_rev}),
    ):
        with (
            proj_store.locks.shared(proj_store.locks.schema_key(), create=False),
            proj_store.locks.exclusive(proj_store.locks.scope_key(sk)),
        ):
            fences.commit_scope_rebuild(
                CommitScopeRebuildRequest(
                    scope_key=sk,
                    expected_rev=ExpectedRevision(Revision(0)),
                    tx_id=TxId(f"tx-clean-{sk.value.replace(':', '-')}"),
                    covered_rev=1,
                    domain_meta=meta,
                    clear_tx_ids=(),
                    updated_at=_NOW_UTC,
                ),
                actor=actor,
            )
    now_dt = datetime.fromisoformat(_NOW_UTC.replace("Z", "+00:00"))
    obs_idx = ObservationIndex(layout, project_id=pid, storage=durable, project_store=proj_store)
    dep_idx = DependencyIndex(layout, project_id=pid, storage=durable, project_store=proj_store)
    for i in range(OBSERVATION_SHARD_COUNT):
        obs_idx.rebuild_shard(f"{i:02x}", actor=actor, updated_at=now_dt)
    for i in range(DEPENDENCY_SHARD_COUNT):
        dep_idx.rebuild_shard(f"{i:02x}", actor=actor, updated_at=now_dt)


def _write_responsibility(
    paths: MachinePaths,
    *,
    runtime_id: Any,
    project_id: ProjectId,
    shared_root: Path,
    machine_name: MachineName,
    binding_gen: Incarnation,
    task_id: TaskId,
    attempt_id: AttemptId | None = None,
    state: LocalResponsibilityState = LocalResponsibilityState.RESERVED_UNSENT,
    lane: str = "gpu",
    gpu_ids: tuple[int, ...] | None = (0,),
    cpu_slots: int | None = None,
) -> AcquisitionId:
    acq_id = AcquisitionId(secrets.token_hex(16))
    execution = (
        ResponsibilityExecution(
            launch_unverifiable_intent_digest=Digest("a" * 64),
            launch_unverifiable_reason=ReasonRef("execution", "runner_ambiguous"),
        )
        if state is LocalResponsibilityState.LAUNCH_UNVERIFIABLE
        else ResponsibilityExecution()
    )
    rec = LocalResponsibilityRecord(
        schema_version=2,
        acquisition_id=acq_id,
        rev=1,
        state=state,
        capacity_held=state
        not in (
            LocalResponsibilityState.EXIT_AWAITING_SHARED,
            LocalResponsibilityState.SHARED_SETTLED,
            LocalResponsibilityState.CLEANUP_RECEIPT_ISSUED,
        ),
        identity=ResponsibilityIdentity(
            runtime_id=runtime_id,
            project_id=project_id,
            shared_root=str(shared_root),
            machine_name=machine_name,
            binding_generation=binding_gen,
            task_id=task_id,
            group_name=None,
            attempt_id=attempt_id,
            attempt_number=1 if attempt_id is not None else None,
            fencing_token=FencingToken(1) if attempt_id is not None else None,
        ),
        resources=ResponsibilityResources(
            lane=lane,  # type: ignore[arg-type]
            gpu_ids=gpu_ids,
            cpu_slots=cpu_slots,
            admission_role="primary",
            admitted_as_borrow=False,
            borrow_grant_id=None,
            gpu_limit_gpus=None,
            group_worker_set_epoch=None,
            worker_state_epoch=None,
        ),
        send_gate=ResponsibilitySendGate(),
        execution=execution,
        settlement=ResponsibilitySettlement(),
        cleanup_receipt=None,
        created_at=_NOW_UTC,
        updated_at=_NOW_UTC,
    )
    atomic_replace_json(paths.responsibility_file(acq_id), rec.to_dict(), max_bytes=16_384)
    return acq_id


def _make_claimant(
    env: dict[str, Any], project_id: ProjectId, attempt_id: AttemptId, acq_id: AcquisitionId
) -> LaunchClaimant:
    return LaunchClaimant(
        runtime_id=env["ident"].runtime_id,
        project_id=project_id,
        binding_gen=env["binding_gen"],
        acquisition_id=acq_id,
        attempt_id=attempt_id,
        fencing_token=FencingToken(1),
        launch_id=LaunchId(secrets.token_hex(16)),
        runner_nonce=Nonce(secrets.token_hex(16)),
        host_id=env["ident"].host_id,
        boot_id=BootId(env["boot_id"]),
        pid_ns=os_env.read_pid_namespace_inode(),
        wrapper_pid=env["pid"],
        wrapper_start_ticks=env["start_ticks"],
    )


def test_machine_status_is_strictly_local_under_shared_io_guard(tmp_path: Path) -> None:
    env = _setup_machine_and_project(tmp_path)
    facade = QueryFacade(env["runtime_root"], shared_root=env["shared_root"], process_wide_guard=True)

    with forbid_root_io_guard([env["shared_root"]], reason="no_shared_io_for_status", process_wide=True):
        view = inspect_machine_status(facade, allow_volatile_for_test=True, now_mono=105.0)

    assert view.healthy is True
    assert view.agent_running is True
    assert view.lifecycle_state == "ACTIVE"
    assert view.telemetry_coverage == "complete"
    assert view.summary_health_state == "healthy"
    assert view.progress_evidence_stale is False
    assert view.coverage.state is CoverageState.VERIFIED
    assert view.to_dict()["healthy"] is True


def test_machine_status_surfaces_idle_conflict_from_lease_and_config(tmp_path: Path) -> None:
    env = _setup_machine_and_project(tmp_path)
    paths: MachinePaths = env["paths"]
    # Write idle-job/config.json enabled=True while agent_mode is daemon, then flip config to on_demand directly
    # to simulate an out-of-band conflict; also drop a bogus "running" status.json to prove it is never authority.
    ensure_directory(paths.idle_job_dir, mode=0o755)
    idle_cfg = IdleJobConfig(enabled=True, command="echo hi", gpu_ids=(0,))
    atomic_replace_json(paths.idle_job_config_file, idle_cfg.to_dict(), max_bytes=16_384)
    atomic_replace_json(
        paths.idle_job_status_file,
        {
            "schema_version": 2,
            "startup_sequence": 1,
            "sample_seq": 1,
            "idle_job_status": {
                "version": 1,
                "state": "running",
                "reason": "active",
                "configured_gpu_ids": [0],
                "resolved_gpu_ids": [0],
                "process": None,
                "started_at": None,
                "last_exit_reason": None,
                "next_retry_at": None,
                "log_path": None,
                "config_revision": 1,
                "supervision_active": True,
                "runtime_id": env["ident"].runtime_id.value,
                "failure_count": 0,
            },
        },
        max_bytes=65_536,
    )
    # Write legacy marker to verify machine/idle_config flags it as blocked.
    (paths.idle_job_dir / "ownership.json").write_text("{}", encoding="utf-8")

    facade = QueryFacade(env["runtime_root"], process_wide_guard=True)
    view = inspect_machine_status(facade, allow_volatile_for_test=True, now_mono=105.0)
    assert view.idle_summary is not None
    assert view.idle_summary.capability_status == "blocked"
    assert view.idle_summary.training_admission_impact == "may_block"
    assert view.healthy is False
    assert any(r.code == "legacy_idle_layout_detected" for r in view.idle_summary.blocking_reasons)


def test_agent_status_partial_overflow_and_progress_stale(tmp_path: Path) -> None:
    env = _setup_machine_and_project(tmp_path)
    paths: MachinePaths = env["paths"]
    facade = QueryFacade(env["runtime_root"], process_wide_guard=True)

    # 1. Cross-generation (instance_id, sample_seq) mismatch -> partial coverage, never healthy.
    _write_telemetry_files(
        paths,
        runtime_id=env["ident"].runtime_id.value,
        instance_id=env["instance_id"].value,
        health_seq=10,
        faults_seq=9,
        boot_id=env["boot_id"],
        pid=env["pid"],
        start_ticks=env["start_ticks"],
    )
    agent_partial = inspect_agent_status(facade, allow_volatile_for_test=True, now_mono=105.0)
    assert agent_partial.telemetry_coverage == "partial"
    assert agent_partial.coverage.state is CoverageState.PARTIAL
    assert agent_partial.summary_health_state != "healthy"
    machine_partial = inspect_machine_status(facade, allow_volatile_for_test=True, now_mono=105.0)
    assert machine_partial.healthy is False

    # 2. overflow_count > 0 -> NEVER healthy, full_rescan_required=True.
    fault_store = FaultStore()
    rec = fault_store.record(
        code="heartbeat_repeated_failure", subject_key="node-a", source_revision=1, observed_at=_NOW_UTC
    )
    assert rec is not None
    _write_telemetry_files(
        paths,
        runtime_id=env["ident"].runtime_id.value,
        instance_id=env["instance_id"].value,
        health_seq=11,
        faults_seq=11,
        overflow_count=3,
        faults_coverage="full_rescan_required",
        active_faults=[rec.to_dict()],
        history_ring=[{"id": "h1"}, {"id": "h2"}],
        boot_id=env["boot_id"],
        pid=env["pid"],
        start_ticks=env["start_ticks"],
    )
    agent_ovf = inspect_agent_status(facade, allow_volatile_for_test=True, now_mono=105.0)
    assert agent_ovf.overflow_count == 3
    assert agent_ovf.summary_health_state != "healthy"
    assert agent_ovf.coverage.full_rescan_required is True
    assert inspect_machine_status(facade, allow_volatile_for_test=True, now_mono=105.0).healthy is False

    diag_active = inspect_diagnostics(facade, mode="active", allow_volatile_for_test=True, now_mono=105.0)
    assert diag_active.overflow_count == 3
    assert diag_active.full_rescan_required is True
    assert diag_active.summary_health_state != "healthy"
    assert len(diag_active.items) == 1

    diag_hist = inspect_diagnostics(facade, mode="history", limit=1, cursor="0", allow_volatile_for_test=True)
    assert len(diag_hist.items) == 1
    assert diag_hist.next_cursor == "1"
    with pytest.raises(ValidationError):
        inspect_diagnostics(facade, mode="bogus")  # type: ignore[arg-type]

    # 3. progress_evidence_stale == True -> keeps running/alive with advisory warning (never stopped).
    _write_telemetry_files(
        paths,
        runtime_id=env["ident"].runtime_id.value,
        instance_id=env["instance_id"].value,
        health_seq=12,
        faults_seq=12,
        interval_seconds=5.0,
        last_completed_mono=10.0,
        boot_id=env["boot_id"],
        pid=env["pid"],
        start_ticks=env["start_ticks"],
    )
    stale_view = inspect_agent_status(facade, allow_volatile_for_test=True, now_mono=100.0)
    assert stale_view.progress_evidence_stale is True
    assert stale_view.process_alive is True
    assert stale_view.lifecycle_state == "ACTIVE"
    assert stale_view.summary_health_state != "stopped"
    assert any("progress_evidence_stale" in w for w in stale_view.warnings)


def test_reservations_normal_corrupt_and_contended(tmp_path: Path) -> None:
    env = _setup_machine_and_project(tmp_path)
    paths: MachinePaths = env["paths"]
    facade = QueryFacade(env["runtime_root"], process_wide_guard=True)

    _write_responsibility(
        paths,
        runtime_id=env["ident"].runtime_id,
        project_id=env["proj_ident"].project_id,
        shared_root=env["shared_root"],
        machine_name=env["machine_name"],
        binding_gen=env["binding_gen"],
        task_id=_new_task_id(),
        lane="gpu",
        gpu_ids=(0, 1),
    )
    _write_responsibility(
        paths,
        runtime_id=env["ident"].runtime_id,
        project_id=env["proj_ident"].project_id,
        shared_root=env["shared_root"],
        machine_name=env["machine_name"],
        binding_gen=env["binding_gen"],
        task_id=_new_task_id(),
        lane="cpu",
        gpu_ids=None,
        cpu_slots=4,
    )
    res = inspect_reservations(facade, allow_volatile_for_test=True)
    assert res.held_gpu_ids == (0, 1)
    assert res.held_cpu_slots == 4
    assert res.hot_count == 2
    assert res.total_entries == 2
    assert res.census_complete is True
    assert res.coverage.state is CoverageState.VERIFIED
    assert res.to_dict()["held_cpu_slots"] == 4

    # Hold local_admission.lock exclusively on a separate open fd (simulating another process)
    # -> non-blocking read_census reports BUSY_LOCK_YIELD honestly.
    fd = os.open(paths.local_admission_lock, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        contended = inspect_reservations(facade, allow_volatile_for_test=True)
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
    assert contended.coverage.state is CoverageState.UNVERIFIED
    assert contended.census_complete is False

    # Corrupt file -> capacity_uncertain=True, UNVERIFIED.
    (paths.responsibilities_dir / ("a" * 32 + ".json")).write_text("{bad json", encoding="utf-8")
    corrupt = inspect_reservations(facade, allow_volatile_for_test=True)
    assert corrupt.capacity_uncertain is True
    assert corrupt.coverage.state is CoverageState.UNVERIFIED


def test_doctor_verify_binding_operation_ready_upgrade_and_missing_lock(tmp_path: Path) -> None:
    env = _setup_machine_and_project(tmp_path)
    layout: ProjectLayout = env["layout"]
    facade = QueryFacade(env["runtime_root"], shared_root=env["shared_root"], process_wide_guard=True)

    mdoc = inspect_machine_doctor(facade, allow_volatile_for_test=True, now_mono=105.0)
    assert mdoc.healthy is True
    assert mdoc.coverage.state is CoverageState.VERIFIED
    assert mdoc.to_dict()["healthy"] is True

    # Before scope fences are initialized, project doctor honestly reports UNVERIFIED (never lies as healthy).
    pdoc_uninit = inspect_project_doctor(facade, allow_volatile_for_test=True)
    assert pdoc_uninit.healthy is False
    assert pdoc_uninit.coverage.state is CoverageState.UNVERIFIED

    _rebuild_clean_scopes(env)

    pdoc = inspect_project_doctor(facade, allow_volatile_for_test=True)
    assert pdoc.healthy is True
    assert pdoc.schema_format == 7
    assert pdoc.coverage.state is CoverageState.VERIFIED

    integ = verify_integrity(facade)
    assert integ.verified is True
    assert integ.coverage.state is CoverageState.VERIFIED

    binding = inspect_binding(facade, project_id=env["proj_ident"].project_id, allow_volatile_for_test=True)
    assert binding.consistent is True
    assert binding.coverage.state is CoverageState.VERIFIED

    op_missing = inspect_operation(facade, OperationId("op-does-not-exist"))
    assert op_missing.status == "not_found"
    assert op_missing.coverage.state is CoverageState.VERIFIED

    ridx = inspect_ready_index(facade)
    assert ridx.catalog_present is True
    assert ridx.dirty_scopes == ()

    up_ok = inspect_upgrade_status(facade)
    assert up_ok.active_upgrade is False
    assert up_ok.schema_format == 7
    assert up_ok.status == "no_active_upgrade"
    assert up_ok.coverage.state is CoverageState.VERIFIED

    # Legacy Format-6 shared root -> fail-closed offline migration hint (zero project/upgrade.py).
    legacy_root = tmp_path / "legacy-f6"
    ensure_directory(legacy_root / "schema", mode=0o755)
    (legacy_root / "schema" / "version.json").write_text(
        json.dumps({"name": "qexp-runtime", "format": 6, "minimum_reader_format": 6, "created_at": _NOW_UTC}),
        encoding="utf-8",
    )
    up_legacy = inspect_upgrade_status(facade, shared_root=legacy_root)
    assert up_legacy.active_upgrade is False
    assert up_legacy.schema_format == 6
    assert up_legacy.status == "unsupported_format"
    assert up_legacy.coverage.state is CoverageState.UNVERIFIED
    assert "offline migration" in up_legacy.message.lower()

    # Delete a pre-created lock file -> UNVERIFIED + FENCE_LOCK_MISSING, lock file is NEVER recreated!
    catalog_lock = (
        layout.scope_lock_file(layout.ready_catalog_scope_key())
        if hasattr(layout, "ready_catalog_scope_key")
        else layout.locks_dir / "scopes" / "ready" / "catalog.lock"
    )
    assert catalog_lock.exists()
    catalog_lock.unlink()
    pdoc_missing = inspect_project_doctor(facade, allow_volatile_for_test=True)
    assert pdoc_missing.healthy is False
    assert pdoc_missing.coverage.state is CoverageState.UNVERIFIED
    assert pdoc_missing.reason == ProjectionReasonCode.FENCE_LOCK_MISSING.to_ref()
    assert not catalog_lock.exists()
    integ_missing = verify_integrity(facade)
    assert integ_missing.coverage.state is CoverageState.UNVERIFIED
    assert not catalog_lock.exists()


def test_prelaunch_evidence_states(tmp_path: Path) -> None:
    env = _setup_machine_and_project(tmp_path)
    paths: MachinePaths = env["paths"]
    pid = env["proj_ident"].project_id
    facade = QueryFacade(env["runtime_root"], process_wide_guard=True)

    # 1. intent_pending.json
    tid_pend = _new_task_id()
    att_pend = AttemptId(tid_pend, 1)
    acq_pend = AcquisitionId(secrets.token_hex(16))
    write_intent_pending(
        paths.root,
        IntentPendingRecord(
            task_id=tid_pend,
            attempt_number=1,
            claimant=_make_claimant(env, pid, att_pend, acq_pend),
            created_at=_NOW_UTC,
        ),
    )
    obs_pend = inspect_prelaunch_evidence(facade, project_id=pid, attempt_id=att_pend, allow_volatile_for_test=True)
    assert obs_pend.status == "intent_pending"
    assert obs_pend.intent_pending is True
    assert obs_pend.coverage.state is CoverageState.VERIFIED

    # 2. launch_aborted.json COMPENSATED_CLOSED and REVOKED
    for abort_status in ("COMPENSATED_CLOSED", "REVOKED"):
        tid_ab = _new_task_id()
        att_ab = AttemptId(tid_ab, 1)
        acq_ab = AcquisitionId(secrets.token_hex(16))
        write_launch_aborted(
            paths.root,
            LaunchAbortedRecord(
                status=abort_status,  # type: ignore[arg-type]
                project_id=pid,
                task_id=tid_ab,
                attempt_id=att_ab,
                acquisition_id=acq_ab,
                fencing_token=FencingToken(1),
                launch_id=LaunchId(secrets.token_hex(16)),
                runner_nonce=Nonce(secrets.token_hex(16)),
                cause="test_abort",
                revocation_proof={"kind": "test"},
                sealed_by_instance_id=env["instance_id"],
                created_at=_NOW_UTC,
            ),
        )
        obs_ab = inspect_prelaunch_evidence(facade, project_id=pid, attempt_id=att_ab, allow_volatile_for_test=True)
        assert obs_ab.status == f"aborted:{abort_status}"
        assert obs_ab.launch_aborted_status == abort_status
        assert obs_ab.coverage.state is CoverageState.VERIFIED

    # 3. LAUNCH_UNVERIFIABLE local responsibility
    tid_unv = _new_task_id()
    att_unv = AttemptId(tid_unv, 1)
    _write_responsibility(
        paths,
        runtime_id=env["ident"].runtime_id,
        project_id=pid,
        shared_root=env["shared_root"],
        machine_name=env["machine_name"],
        binding_gen=env["binding_gen"],
        task_id=tid_unv,
        attempt_id=att_unv,
        state=LocalResponsibilityState.LAUNCH_UNVERIFIABLE,
    )
    obs_unv = inspect_prelaunch_evidence(facade, project_id=pid, attempt_id=att_unv, allow_volatile_for_test=True)
    assert obs_unv.status == "LAUNCH_UNVERIFIABLE"
    assert obs_unv.responsibility_state == "LAUNCH_UNVERIFIABLE"

    # 4. Corrupt evidence file -> CORRUPT verdict
    att_bad = AttemptId(_new_task_id(), 1)
    bad_dir = paths.attempt_evidence_dir(pid, att_bad)
    ensure_directory(bad_dir, mode=0o755)
    (bad_dir / "intent_pending.json").write_text("{corrupt", encoding="utf-8")
    obs_bad = inspect_prelaunch_evidence(facade, project_id=pid, attempt_id=att_bad, allow_volatile_for_test=True)
    assert obs_bad.status == "corrupt"
    assert obs_bad.coverage.state is CoverageState.UNVERIFIED
    assert obs_bad.coverage.verdict is ProofVerdict.CORRUPT


def test_readonly_chmod_zero_writes_all_public_functions(tmp_path: Path) -> None:
    env = _setup_machine_and_project(tmp_path)
    _rebuild_clean_scopes(env)
    facade = QueryFacade(env["runtime_root"], shared_root=env["shared_root"], process_wide_guard=True)
    att = AttemptId(_new_task_id(), 1)
    before_rt = _snapshot_tree(env["runtime_root"])
    before_sh = _snapshot_tree(env["shared_root"])

    saved_rt = _chmod_tree_readonly(env["runtime_root"])
    saved_sh = _chmod_tree_readonly(env["shared_root"])
    try:
        views = [
            inspect_machine_status(facade, allow_volatile_for_test=True, now_mono=105.0),
            inspect_agent_status(facade, allow_volatile_for_test=True, now_mono=105.0),
            inspect_diagnostics(facade, mode="active", allow_volatile_for_test=True, now_mono=105.0),
            inspect_diagnostics(facade, mode="history", allow_volatile_for_test=True, now_mono=105.0),
            inspect_reservations(facade, allow_volatile_for_test=True),
            inspect_machine_doctor(facade, allow_volatile_for_test=True, now_mono=105.0),
            inspect_project_doctor(facade, allow_volatile_for_test=True),
            verify_integrity(facade),
            inspect_binding(facade, project_id=env["proj_ident"].project_id, allow_volatile_for_test=True),
            inspect_operation(facade, OperationId("op-ro-missing")),
            inspect_ready_index(facade),
            inspect_upgrade_status(facade),
            inspect_prelaunch_evidence(
                facade, project_id=env["proj_ident"].project_id, attempt_id=att, allow_volatile_for_test=True
            ),
        ]
        for view in views:
            assert isinstance(view.to_dict(), dict)
    finally:
        _restore_modes(saved_sh)
        _restore_modes(saved_rt)

    assert _snapshot_tree(env["runtime_root"]) == before_rt
    assert _snapshot_tree(env["shared_root"]) == before_sh


def test_guard_errors_never_swallowed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = _setup_machine_and_project(tmp_path)
    _rebuild_clean_scopes(env)
    facade = QueryFacade(env["runtime_root"], shared_root=env["shared_root"], process_wide_guard=True)

    for err in (ReadOnlyViolationError("guard_trip"), IoBoundaryViolationError("guard_trip", "test")):
        err_cls = type(err)

        def _boom(*_a: Any, _exc: Exception = err, **_kw: Any) -> Any:
            raise _exc

        monkeypatch.setattr(facade.store, "read_json_limited", _boom)
        with pytest.raises(err_cls):
            inspect_operation(facade, OperationId("op-guard-test"))
        with pytest.raises(err_cls):
            inspect_project_doctor(facade, allow_volatile_for_test=True)
        monkeypatch.setattr(
            "qqtools.plugins.qexp.app.queries.doctor.resolve_policy",
            _boom,
        )
        with pytest.raises(err_cls):
            inspect_machine_doctor(facade, allow_volatile_for_test=True)
        monkeypatch.undo()


def test_r1_health_and_doctor_strictness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = _setup_machine_and_project(tmp_path)
    _rebuild_clean_scopes(env)
    paths: MachinePaths = env["paths"]
    facade = QueryFacade(env["runtime_root"], shared_root=env["shared_root"], process_wide_guard=True)

    # P1 #3: unknown telemetry state MUST NOT be reported healthy.
    _write_telemetry_files(
        paths,
        runtime_id=env["ident"].runtime_id.value,
        instance_id=env["instance_id"].value,
        health_seq=20,
        faults_seq=20,
        health_state="unknown",
        boot_id=env["boot_id"],
        pid=env["pid"],
        start_ticks=env["start_ticks"],
    )
    assert inspect_machine_status(facade, allow_volatile_for_test=True, now_mono=105.0).healthy is False
    assert inspect_machine_doctor(facade, allow_volatile_for_test=True, now_mono=105.0).healthy is False

    # P1 #3: ACTIVE lifecycle owner with inconclusive process probe (unknown) MUST NOT be healthy.
    _write_telemetry_files(
        paths,
        runtime_id=env["ident"].runtime_id.value,
        instance_id=env["instance_id"].value,
        health_seq=21,
        faults_seq=21,
        health_state="healthy",
        boot_id=env["boot_id"],
        pid=env["pid"],
        start_ticks=env["start_ticks"],
    )
    monkeypatch.setattr(
        os_env,
        "observe_exact_process",
        lambda *_a, **_kw: os_env.ExactProcessStatus(state="unknown", stat=None, reason="eaccess"),
    )
    st_unknown = inspect_machine_status(facade, allow_volatile_for_test=True, now_mono=105.0)
    assert st_unknown.agent_running is None
    assert st_unknown.healthy is False
    monkeypatch.undo()

    # P1 #2: overflow_count > 0 fails machine doctor telemetry check; missing scheduler.lock -> UNVERIFIED.
    _write_telemetry_files(
        paths,
        runtime_id=env["ident"].runtime_id.value,
        instance_id=env["instance_id"].value,
        health_seq=22,
        faults_seq=22,
        overflow_count=2,
        faults_coverage="full_rescan_required",
        boot_id=env["boot_id"],
        pid=env["pid"],
        start_ticks=env["start_ticks"],
    )
    mdoc_ovf = inspect_machine_doctor(facade, allow_volatile_for_test=True, now_mono=105.0)
    assert mdoc_ovf.healthy is False
    assert next(c for c in mdoc_ovf.checks if c.name == "telemetry").status == "fail"

    _write_telemetry_files(
        paths,
        runtime_id=env["ident"].runtime_id.value,
        instance_id=env["instance_id"].value,
        health_seq=23,
        faults_seq=23,
        health_state="healthy",
        boot_id=env["boot_id"],
        pid=env["pid"],
        start_ticks=env["start_ticks"],
    )
    paths.scheduler_lock.unlink()
    mdoc_lock = inspect_machine_doctor(facade, allow_volatile_for_test=True, now_mono=105.0)
    assert mdoc_lock.healthy is False
    assert mdoc_lock.coverage.state is CoverageState.UNVERIFIED
    assert not paths.scheduler_lock.exists()

    # P1 #5: missing local_admission.lock -> reservations UNVERIFIED (zero lock recreation).
    paths.local_admission_lock.unlink()
    res_miss = inspect_reservations(facade, allow_volatile_for_test=True)
    assert res_miss.coverage.state is CoverageState.UNVERIFIED
    assert res_miss.census_complete is False
    assert not paths.local_admission_lock.exists()


def test_r1_format_operation_locks_and_prelaunch_contradictions(tmp_path: Path) -> None:
    env = _setup_machine_and_project(tmp_path)
    _rebuild_clean_scopes(env)
    paths: MachinePaths = env["paths"]
    layout: ProjectLayout = env["layout"]
    pid: ProjectId = env["proj_ident"].project_id
    facade = QueryFacade(env["runtime_root"], shared_root=env["shared_root"], process_wide_guard=True)

    # P1 #7: real non-waiting obligation (wait_scope=None) serializes cleanly.
    from qqtools.plugins.qexp.project.obligations import ObligationStore

    proj_store: ProjectStore = env["proj_store"]
    ob_store = ObligationStore(layout, storage=DurableStore(), locks=proj_store.locks)
    ob_id = OperationId("op-nowait-1")
    ob_actor = VerifiedActor(
        principal=PrincipalKind.CLI,
        capabilities=PrincipalCapabilities.ADVANCE_OBLIGATION,
        machine_name=env["machine_name"],
    )
    ob_store.enqueue_obligation(
        obligation_id=ob_id,
        obligation_kind="closed_gc",
        target_id="gc-target-1",
        tx_id=TxId("tx-ob-nowait-1"),
        actor=ob_actor,
        wait_scope=None,
        created_at=_NOW_UTC,
    )
    op_ob = inspect_operation(facade, ob_id)
    assert op_ob.kind == "obligation"
    assert op_ob.detail is not None and op_ob.detail["wait_scope"] is None
    assert op_ob.coverage.state is CoverageState.VERIFIED

    # P1 #8: missing obligations.lock -> UNVERIFIED + FENCE_LOCK_MISSING (never not_found / VERIFIED).
    ob_lock = proj_store.locks.obligations_key().path
    ob_lock.unlink()
    op_lock_miss = inspect_operation(facade, OperationId("op-missing-check"))
    assert op_lock_miss.status == "unavailable"
    assert op_lock_miss.coverage.state is CoverageState.UNVERIFIED
    assert op_lock_miss.reason == ProjectionReasonCode.FENCE_LOCK_MISSING.to_ref()
    assert not ob_lock.exists()

    # P1 #4: partial {"format": 7} fails closed across upgrade/doctor/operation/ready_index.
    partial_root = tmp_path / "partial-f7"
    ensure_directory(partial_root / "schema", mode=0o755)
    ensure_directory(partial_root / "locks", mode=0o755)
    ensure_lock_file(partial_root / "locks" / "schema.lock", mode=0o644)
    (partial_root / "schema" / "version.json").write_text(json.dumps({"format": 7}), encoding="utf-8")
    assert inspect_upgrade_status(facade, shared_root=partial_root).status == "corrupt_schema"
    assert inspect_project_doctor(facade, shared_root=partial_root).healthy is False
    assert (
        inspect_operation(facade, OperationId("op-any"), shared_root=partial_root).coverage.state
        is CoverageState.UNVERIFIED
    )
    assert inspect_ready_index(facade, shared_root=partial_root).coverage.state is CoverageState.UNVERIFIED

    # P1 #9: canonical string attempt_id accepted via AttemptId.parse.
    tid_str = _new_task_id()
    att_str = AttemptId(tid_str, 1)
    obs_str = inspect_prelaunch_evidence(
        facade, project_id=pid.value, attempt_id=att_str.value, allow_volatile_for_test=True
    )
    assert obs_str.attempt_id == att_str.value
    assert obs_str.status == "none"

    # P1 #10: malformed exit.json -> corrupt; simultaneous launch_aborted.json + intent.json -> inconsistent.
    att_bad_exit = AttemptId(_new_task_id(), 1)
    bad_dir = paths.attempt_evidence_dir(pid, att_bad_exit)
    ensure_directory(bad_dir, mode=0o755)
    (bad_dir / "exit.json").write_text(
        json.dumps({"schema_version": 2, "kind": "exit", "project_id": pid.value, "attempt_id": att_bad_exit.value}),
        encoding="utf-8",
    )
    obs_exit = inspect_prelaunch_evidence(facade, project_id=pid, attempt_id=att_bad_exit, allow_volatile_for_test=True)
    assert obs_exit.status == "corrupt"
    assert obs_exit.coverage.verdict is ProofVerdict.CORRUPT

    tid_con = _new_task_id()
    att_con = AttemptId(tid_con, 1)
    acq_con = AcquisitionId(secrets.token_hex(16))
    write_launch_aborted(
        paths.root,
        LaunchAbortedRecord(
            status="REVOKED",
            project_id=pid,
            task_id=tid_con,
            attempt_id=att_con,
            acquisition_id=acq_con,
            fencing_token=FencingToken(1),
            launch_id=LaunchId(secrets.token_hex(16)),
            runner_nonce=Nonce(secrets.token_hex(16)),
            cause="test_abort",
            revocation_proof={"kind": "test"},
            sealed_by_instance_id=env["instance_id"],
            created_at=_NOW_UTC,
        ),
    )
    write_launch_intent(
        paths.root,
        LaunchIntentRecord(
            claimant=_make_claimant(env, pid, att_con, acq_con),
            task_id=tid_con,
            attempt_number=1,
            assigned_gpus=(0,),
            is_cpu_only=False,
            command=("python3", "-c", "pass"),
            working_directory="/tmp",
            consume_winner_proof={"cell_incarnation": "a" * 32, "rev": 1, "tx_id": "tx-1", "commit_nonce": "b" * 32},
            created_at=_NOW_UTC,
        ),
    )
    obs_con = inspect_prelaunch_evidence(facade, project_id=pid, attempt_id=att_con, allow_volatile_for_test=True)
    assert obs_con.status == "inconsistent"
    assert obs_con.coverage.state is CoverageState.UNVERIFIED
    assert obs_con.coverage.verdict is ProofVerdict.CORRUPT


def test_r2_evidence_strict_validation_and_require_lock(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.machine import BusyLockYield

    env = _setup_machine_and_project(tmp_path)
    _rebuild_clean_scopes(env)
    paths: MachinePaths = env["paths"]
    pid: ProjectId = env["proj_ident"].project_id
    facade = QueryFacade(env["runtime_root"], shared_root=env["shared_root"], process_wide_guard=True)

    # Valid base exit.json payload to mutate for each corrupt case.
    def _write_raw(att: AttemptId, filename: str, data: dict[str, Any]) -> None:
        ev_dir = paths.attempt_evidence_dir(pid, att)
        ensure_directory(ev_dir, mode=0o755)
        (ev_dir / filename).write_text(json.dumps(data), encoding="utf-8")

    base_pi = {
        "host_id": env["ident"].host_id.value,
        "boot_id": env["boot_id"],
        "pid_ns": os_env.read_pid_namespace_inode(),
        "wrapper_pid": None,
        "wrapper_start_ticks": None,
        "process_group_id": env["pid"],
        "process_group_start_ticks": env["start_ticks"],
    }

    # 1. exit.json with observed_exit_code=None -> corrupt/CORRUPT
    tid_1 = _new_task_id()
    att_1 = AttemptId(tid_1, 1)
    exit_payload: dict[str, Any] = {
        "schema_version": 2,
        "kind": "exit",
        "project_id": pid.value,
        "task_id": tid_1.value,
        "attempt_id": att_1.value,
        "attempt_number": 1,
        "acquisition_id": secrets.token_hex(16),
        "fencing_token": 1,
        "launch_id": secrets.token_hex(16),
        "runner_nonce": secrets.token_hex(16),
        "process_identity": base_pi,
        "observed_exit_code": None,
        "signal": None,
        "observed_at": _NOW_UTC,
    }
    _write_raw(att_1, "exit.json", exit_payload)
    obs_1 = inspect_prelaunch_evidence(facade, project_id=pid, attempt_id=att_1, allow_volatile_for_test=True)
    assert obs_1.status == "corrupt"
    assert obs_1.coverage.state is CoverageState.UNVERIFIED
    assert obs_1.coverage.verdict is ProofVerdict.CORRUPT

    # 2. exit.json with process_identity={} -> corrupt/CORRUPT
    tid_2 = _new_task_id()
    att_2 = AttemptId(tid_2, 1)
    _write_raw(
        att_2,
        "exit.json",
        {
            **exit_payload,
            "task_id": tid_2.value,
            "attempt_id": att_2.value,
            "observed_exit_code": 0,
            "process_identity": {},
        },
    )
    obs_2 = inspect_prelaunch_evidence(facade, project_id=pid, attempt_id=att_2, allow_volatile_for_test=True)
    assert obs_2.status == "corrupt"
    assert obs_2.coverage.state is CoverageState.UNVERIFIED
    assert obs_2.coverage.verdict is ProofVerdict.CORRUPT

    # 3. launch_aborted.json with array-valued status -> corrupt/CORRUPT (no TypeError)
    tid_3 = _new_task_id()
    att_3 = AttemptId(tid_3, 1)
    _write_raw(
        att_3,
        "launch_aborted.json",
        {
            "schema_version": 2,
            "kind": "launch_aborted",
            "status": ["REVOKED"],
            "project_id": pid.value,
            "task_id": tid_3.value,
            "attempt_id": att_3.value,
            "acquisition_id": secrets.token_hex(16),
            "fencing_token": 1,
            "launch_id": secrets.token_hex(16),
            "runner_nonce": secrets.token_hex(16),
            "cause": "test",
            "revocation_proof": None,
            "sealed_by_instance_id": env["instance_id"].value,
            "created_at": _NOW_UTC,
        },
    )
    obs_3 = inspect_prelaunch_evidence(facade, project_id=pid, attempt_id=att_3, allow_volatile_for_test=True)
    assert obs_3.status == "corrupt"
    assert obs_3.coverage.state is CoverageState.UNVERIFIED
    assert obs_3.coverage.verdict is ProofVerdict.CORRUPT

    # 4. read_census(..., require_lock=True) when local_admission.lock is missing -> BusyLockYield("local_admission_missing")
    paths.local_admission_lock.unlink()
    ledger = CapacityLedger(paths)
    res_req = ledger.read_census(blocking=False, require_lock=True)
    assert isinstance(res_req, BusyLockYield)
    assert res_req.lock_name == "local_admission_missing"
    assert not paths.local_admission_lock.exists()
    # Default require_lock=False preserves existing behavior.
    res_def = ledger.read_census(blocking=False)
    assert not isinstance(res_def, BusyLockYield)

    # 5. Missing schema.lock -> inspect_operation returns UNVERIFIED + FENCE_LOCK_MISSING.
    schema_lock = env["layout"].schema_lock_file
    schema_lock.unlink()
    op_sch = inspect_operation(facade, OperationId("op-no-schema-lock"))
    assert op_sch.status == "unavailable"
    assert op_sch.coverage.state is CoverageState.UNVERIFIED
    assert op_sch.reason == ProjectionReasonCode.FENCE_LOCK_MISSING.to_ref()
    assert not schema_lock.exists()


def test_r3_evidence_field_invariants(tmp_path: Path) -> None:
    env = _setup_machine_and_project(tmp_path)
    paths: MachinePaths = env["paths"]
    pid: ProjectId = env["proj_ident"].project_id
    facade = QueryFacade(env["runtime_root"], process_wide_guard=True)

    def _write_raw(att: AttemptId, filename: str, data: dict[str, Any]) -> None:
        ev_dir = paths.attempt_evidence_dir(pid, att)
        ensure_directory(ev_dir, mode=0o755)
        (ev_dir / filename).write_text(json.dumps(data), encoding="utf-8")

    # 1. Negative exit.signal=-1 -> corrupt/CORRUPT
    tid_sig = _new_task_id()
    att_sig = AttemptId(tid_sig, 1)
    _write_raw(
        att_sig,
        "exit.json",
        {
            "schema_version": 2,
            "kind": "exit",
            "project_id": pid.value,
            "task_id": tid_sig.value,
            "attempt_id": att_sig.value,
            "attempt_number": 1,
            "acquisition_id": secrets.token_hex(16),
            "fencing_token": 1,
            "launch_id": secrets.token_hex(16),
            "runner_nonce": secrets.token_hex(16),
            "process_identity": {
                "host_id": env["ident"].host_id.value,
                "boot_id": env["boot_id"],
                "pid_ns": os_env.read_pid_namespace_inode(),
                "wrapper_pid": None,
                "wrapper_start_ticks": None,
                "process_group_id": env["pid"],
                "process_group_start_ticks": env["start_ticks"],
            },
            "observed_exit_code": 1,
            "signal": -1,
            "observed_at": _NOW_UTC,
        },
    )
    obs_sig = inspect_prelaunch_evidence(facade, project_id=pid, attempt_id=att_sig, allow_volatile_for_test=True)
    assert obs_sig.status == "corrupt"
    assert obs_sig.coverage.state is CoverageState.UNVERIFIED
    assert obs_sig.coverage.verdict is ProofVerdict.CORRUPT

    def _base_intent(tid: TaskId, att: AttemptId, acq: AcquisitionId, **overrides: Any) -> dict[str, Any]:
        base: dict[str, Any] = {
            "schema_version": 2,
            "kind": "intent",
            "claimant": _make_claimant(env, pid, att, acq).to_mapping(),
            "task_id": tid.value,
            "attempt_number": 1,
            "assigned_gpus": [0],
            "is_cpu_only": False,
            "command": ["python3", "-c", "pass"],
            "working_directory": "/tmp",
            "consume_winner_proof": {
                "cell_incarnation": "a" * 32,
                "rev": 1,
                "tx_id": "tx-1",
                "commit_nonce": "b" * 32,
            },
            "created_at": _NOW_UTC,
        }
        base.update(overrides)
        return base

    # 2. Duplicate assigned_gpus=[0, 0], 3. is_cpu_only=True with non-empty GPUs, 4. empty consume_winner_proof={}
    for overrides in (
        {"assigned_gpus": [0, 0]},
        {"is_cpu_only": True, "assigned_gpus": [0]},
        {"consume_winner_proof": {}},
    ):
        tid_i = _new_task_id()
        att_i = AttemptId(tid_i, 1)
        _write_raw(att_i, "intent.json", _base_intent(tid_i, att_i, AcquisitionId(secrets.token_hex(16)), **overrides))
        obs_i = inspect_prelaunch_evidence(facade, project_id=pid, attempt_id=att_i, allow_volatile_for_test=True)
        assert obs_i.status == "corrupt", f"expected corrupt for {overrides}"
        assert obs_i.coverage.state is CoverageState.UNVERIFIED
        assert obs_i.coverage.verdict is ProofVerdict.CORRUPT

    # 5. Positive case: empty string argument in command[1:] is valid per execution/evidence.py:222.
    tid_ok = _new_task_id()
    att_ok = AttemptId(tid_ok, 1)
    _write_raw(
        att_ok,
        "intent.json",
        _base_intent(tid_ok, att_ok, AcquisitionId(secrets.token_hex(16)), command=["python3", "-c", ""]),
    )
    obs_ok = inspect_prelaunch_evidence(facade, project_id=pid, attempt_id=att_ok, allow_volatile_for_test=True)
    assert obs_ok.status == "launch_intent"
    assert obs_ok.coverage.state is CoverageState.VERIFIED
