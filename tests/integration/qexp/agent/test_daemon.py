"""Integration tests for Wave 2 Card G2-AG07 (``agent/daemon.py`` + ``agent/__init__.py``)."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from qqtools.plugins.qexp.agent import telemetry
from qqtools.plugins.qexp.agent.daemon import (
    AgentDaemon,
    AgentDaemonConfig,
    AgentRunResult,
    LocalSchedulerAuthorityLockRank,
)
from qqtools.plugins.qexp.agent.idle_controller import IdleController
from qqtools.plugins.qexp.agent.local_lanes import LocalCommitCompletion, LocalCommitLane, LocalCommitOp
from qqtools.plugins.qexp.agent.local_probes import GpuProbeSnapshot
from qqtools.plugins.qexp.agent.state import IdleCommitKey, LocalCommitKind, PrimaryEmptinessProof, QuiescenceLane
from qqtools.plugins.qexp.agent.sync_adapter import AgentExecutionSyncSink, AgentResponsibilitySink, BindingContext
from qqtools.plugins.qexp.agent.working_set import ALL_QUIESCENCE_LANES, IdleExitProof
from qqtools.plugins.qexp.execution import AttemptSupervisor, ProbeVerdict, probe_process_group
from qqtools.plugins.qexp.isolation import (
    BindingKey,
    OperationKind,
    PoolHealthSnapshot,
    PortEvent,
    PortRequest,
    StopEpochSummary,
    SubmitReceipt,
)
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AuthorityStatus,
    BootId,
    Digest,
    EffectStatus,
    Epoch,
    ExpectedRevision,
    HostId,
    Incarnation,
    InstanceId,
    MachineName,
    OperationId,
    PrincipalCapabilities,
    ProjectId,
    RequestId,
    Revision,
    TxId,
    ValidationError,
)
from qqtools.plugins.qexp.machine import (
    AgentConfig,
    AgentLifecycleStore,
    CapacityLedger,
    ExternalVramObserver,
    GpuPolicyRecord,
    GpuPolicyStore,
    GpuPolicyView,
    HandoffFenceSnapshot,
    IdleInstanceId,
    IdleJobConfig,
    LifecycleHandoffRecord,
    LifecycleHandover,
    LifecycleOwner,
    MachineConfigStore,
    MachineIdentity,
    MachinePaths,
    ProjectBinding,
    ProjectRegistry,
    compute_gpu_policy_fingerprint,
)
from qqtools.plugins.qexp.storage import (
    DurableStore,
    LockHierarchy,
    LockKey,
    atomic_replace_json,
    os_env,
    probe_lock_held,
    read_json_limited,
)

_INST_1 = InstanceId("1" * 32)
_INST_2 = InstanceId("2" * 32)
_MACH = MachineName("node-daemon-test")
_NOW_UTC = "2026-12-22T02:00:00Z"
_CAPS = PrincipalCapabilities.MUTATE_CAPACITY
_PROTOCOL_VERSION = 2


class _RecordingPort:
    """Minimal ``ProjectPort`` recording shutdown call order without background workers."""

    def __init__(
        self,
        *,
        record_lock_path: Path | None = None,
        on_drain: Callable[[], None] | None = None,
        events_to_emit: list[PortEvent[Any]] | None = None,
    ) -> None:
        self.calls: list[str] = []
        self.lock_states_at_call: list[tuple[str, str]] = []
        self._record_lock_path = record_lock_path
        self._on_drain = on_drain
        self._events_to_emit = list(events_to_emit) if events_to_emit else []
        self.submitted_requests: list[PortRequest[Any]] = []
        self._epoch = Epoch(0)

    def _rec(self, name: str) -> None:
        self.calls.append(name)
        if self._record_lock_path is not None:
            self.lock_states_at_call.append((name, probe_lock_held(self._record_lock_path)))

    @property
    def current_epoch(self) -> Epoch | None:
        return None if self._epoch.value == 0 else self._epoch

    def begin_epoch(self) -> Epoch:
        self._epoch = Epoch(self._epoch.value + 1)
        self._rec("begin_epoch")
        return self._epoch

    def fence_epoch(self) -> tuple[PortEvent[Any], ...]:
        self._rec("fence_epoch")
        return ()

    def submit(self, request: PortRequest[Any], *, gate_token: Any = None) -> SubmitReceipt:
        self.submitted_requests.append(request)
        return SubmitReceipt(
            request_id=request.request_id,
            tx_id=request.tx_id,
            operation_kind=request.operation_kind,
            binding_key=request.binding_key,
            executor_epoch=self._epoch,
            worker_slot=0,
            accepted_at_mono=time.monotonic(),
        )

    def poll(self, *, now_mono: float | None = None, max_events: int = 64) -> tuple[PortEvent[Any], ...]:
        batch = tuple(self._events_to_emit[:max_events])
        del self._events_to_emit[:max_events]
        return batch

    def poll_interests(self) -> tuple[tuple[int, int], ...]:
        return ()

    def in_flight_bindings(self) -> frozenset[BindingKey]:
        return frozenset()

    def has_unfinished_work(self) -> bool:
        return False

    def health_snapshot(self, *, now_mono: float | None = None) -> PoolHealthSnapshot:
        return PoolHealthSnapshot(
            protocol_version=_PROTOCOL_VERSION,
            executor_epoch=self.current_epoch,
            epoch_active=False,
            epoch_mode="normal",
            capacity=4,
            supported_hang_limit=2,
            active_worker_count=0,
            idle_worker_count=0,
            overdue_worker_count=0,
            foreign_occupied_slot_count=0,
            unreaped_worker_count=0,
            buffered_event_count=0,
            free_slot_count=4,
            envelope="healthy",
            oldest_overdue_mono=None,
            blocking_project_ids=(),
            slot_states=(),
        )

    def drain_normal_epoch(self, *, grace_seconds: float = 0.5) -> tuple[PortEvent[Any], ...]:
        self._rec("drain_normal_epoch")
        if self._on_drain is not None:
            self._on_drain()
        return ()

    def begin_stop_epoch(self, *, budget_seconds: float = 2.0) -> Epoch:
        self._rec("begin_stop_epoch")
        self._epoch = Epoch(self._epoch.value + 1)
        return self._epoch

    def end_stop_epoch(self) -> StopEpochSummary:
        self._rec("end_stop_epoch")
        return StopEpochSummary(self._epoch, 2.0, 0.01, (), (), (), False)

    def close(self) -> PoolHealthSnapshot:
        self._rec("close")
        return self.health_snapshot()


def _make_runtime(tmp_path: Path, *, agent_mode: str = "on_demand", loop_interval_s: float = 0.1) -> dict[str, Any]:
    paths = MachinePaths.resolve(tmp_path / "runtime", allow_volatile_for_test=True)
    paths.ensure_layout()
    ident = MachineIdentity(paths)
    ident_rec = ident.load_or_initialize(seed="daemon-test-seed", now_iso=_NOW_UTC)
    lifecycle = AgentLifecycleStore(paths)
    lifecycle.initialize_fresh(runtime_id=ident_rec.runtime_id, registry_revision=Revision(0), now_iso=_NOW_UTC)
    cfg_store = MachineConfigStore(paths)
    cfg_store.save_config(
        AgentConfig(
            schema_version=2,
            revision=Revision(1),
            machine_name=_MACH,
            agent_mode=agent_mode,  # type: ignore[arg-type]
            loop_interval_s=loop_interval_s,
            updated_at=_NOW_UTC,
        ),
        expected_revision=None,
    )
    registry = ProjectRegistry(paths)
    capacity = CapacityLedger(paths)
    gpu_store = GpuPolicyStore(paths)
    ext_vram = ExternalVramObserver(paths, cfg_store, capacity)
    return {
        "paths": paths,
        "identity": ident,
        "runtime_id": ident_rec.runtime_id,
        "config_store": cfg_store,
        "registry": registry,
        "lifecycle": lifecycle,
        "capacity": capacity,
        "gpu_store": gpu_store,
        "ext_vram": ext_vram,
    }


def _make_daemon(
    rt: dict[str, Any],
    *,
    instance_id: InstanceId = _INST_1,
    port: _RecordingPort | None = None,
    install_signal_handlers: bool = False,
    shutdown_port_budget_s: float = 3.0,
    normal_drain_budget_s: float = 0.5,
    stop_epoch_budget_s: float = 2.0,
    idle_shutdown_cleanup_allowance_s: float = 2.0,
    local_commit_stop_timeout_s: float = 0.5,
    telemetry_close_timeout_s: float = 0.5,
    commit_lane: LocalCommitLane | None = None,
    supervisor: AttemptSupervisor | None = None,
    idle_controller: IdleController | None = None,
    idle_controller_factory: Any = None,
    log_path: str | Path | None = None,
    periodic_hooks: tuple[Any, ...] = (),
    clock_mono: Callable[[], float] | None = None,
) -> tuple[AgentDaemon, _RecordingPort]:
    actual_port = port or _RecordingPort(record_lock_path=rt["paths"].scheduler_lock)
    cfg = AgentDaemonConfig(
        runtime_root=rt["paths"].root,
        loop_interval_s=0.1,
        instance_id=instance_id,
        shutdown_port_budget_s=shutdown_port_budget_s,
        normal_drain_budget_s=normal_drain_budget_s,
        stop_epoch_budget_s=stop_epoch_budget_s,
        idle_shutdown_cleanup_allowance_s=idle_shutdown_cleanup_allowance_s,
        local_commit_stop_timeout_s=local_commit_stop_timeout_s,
        telemetry_close_timeout_s=telemetry_close_timeout_s,
        log_path=log_path,
        install_signal_handlers=install_signal_handlers,
        periodic_hooks=periodic_hooks,
    )
    daemon = AgentDaemon(
        cfg,
        paths=rt["paths"],
        identity=rt["identity"],
        config_store=rt["config_store"],
        registry=rt["registry"],
        lifecycle_store=rt["lifecycle"],
        capacity=rt["capacity"],
        gpu_policy_store=rt["gpu_store"],
        external_vram=rt["ext_vram"],
        port=actual_port,
        supervisor=supervisor,
        commit_lane=commit_lane,
        idle_controller=idle_controller,
        idle_controller_factory=idle_controller_factory,
        clock_mono=time.monotonic if clock_mono is None else clock_mono,
    )
    return daemon, actual_port


def _exit_proof(
    *,
    instance_id: InstanceId | None,
    registry_revision: Revision,
    local_wake_turn: int,
    executor_epoch: Epoch,
) -> IdleExitProof:
    return IdleExitProof(
        cold_census_complete=True,
        no_pending_local_cleanups=True,
        no_handoff_in_flight=True,
        no_in_flight_local_commits=True,
        no_unfinished_port_work=True,
        no_active_preemptible_lease=True,
        all_enabled_bindings_quiescent=True,
        no_pending_wake_or_registry_drift=True,
        can_exit=True,
        blocking_reasons=(),
        registry_revision=registry_revision,
        local_wake_turn=local_wake_turn,
        instance_id=instance_id,
        executor_epoch=executor_epoch,
        proven_at_mono=1.0,
    )


def _setup_real_idle_guardian(
    tmp_path: Path,
    *,
    command: str,
    stop_timeout_seconds: float,
) -> tuple[dict[str, Any], LocalCommitLane, IdleController, Any]:
    rt = _make_runtime(tmp_path, agent_mode="daemon", loop_interval_s=0.1)
    paths: MachinePaths = rt["paths"]
    gpu_rec = GpuPolicyRecord(2, Revision(1), "explicit", (0,), _NOW_UTC)
    atomic_replace_json(paths.gpu_policy_file, gpu_rec.to_dict(), max_bytes=65_536, mode=0o644)
    fp = compute_gpu_policy_fingerprint(gpu_rec)
    view = GpuPolicyView(
        mode="explicit",
        revision=Revision(1),
        source="persisted",
        policy_fingerprint=fp,
        configured_gpu_ids=(0,),
        discovered_gpu_ids=(0,),
        visible_gpu_ids=(0,),
        undiscovered_configured_gpu_ids=(),
        reserved_gpu_ids=(),
        unreserved_gpu_ids=(0,),
        draining_gpu_ids=(),
        visible_status="available",
        visible_reason=None,
    )
    # The guardian fixture owns a synthetic GPU. Keep host discovery and NVML out of its shutdown budget.
    from qqtools.plugins.qexp.machine.gpu_policy import GpuDiscovery

    rt["gpu_store"] = GpuPolicyStore(paths, discover_fn=lambda: GpuDiscovery((0,), "available"))
    from unittest.mock import Mock

    rt["ext_vram"] = ExternalVramObserver(
        paths, rt["config_store"], rt["capacity"], nvml_provider=Mock(sample_gpus=lambda _ids: {})
    )
    gpu_probe = GpuProbeSnapshot(
        "available", time.monotonic(), _NOW_UTC, (0,), (), (), (), "skip_busy", Revision(1), gpu_view=view
    )
    idle_cfg = IdleJobConfig(
        schema_version=2,
        revision=Revision(1),
        enabled=True,
        command=command,
        gpu_ids=(0,),
        idle_delay_seconds=0,
        stop_timeout_seconds=stop_timeout_seconds,
    )
    saved_idle_cfg = rt["config_store"].set_idle_job_config(idle_cfg, expected_revision=None)
    assert isinstance(saved_idle_cfg, IdleJobConfig)
    boot_id = BootId(os_env.read_boot_id())
    pid = os.getpid()
    ticks = os_env.observe_process_identity(pid).stat.start_time_ticks
    pid_ns = os_env.read_pid_namespace_inode()
    host_id = HostId(os_env.read_host_machine_id())
    lane = LocalCommitLane(rt["capacity"], slow_threshold_s=1.0)
    ctrl = IdleController(
        paths,
        rt["capacity"],
        lane,
        runtime_id=rt["runtime_id"],
        instance_id=_INST_1,
        executor_epoch=Epoch(1),
        registry_revision=Revision(0),
        host_id=host_id,
        boot_id=boot_id,
        pid_ns=pid_ns,
        pid=pid,
        start_ticks=ticks,
        startup_sequence=1,
        handoff_check=lambda: HandoffFenceSnapshot(0, 0),
        agent_mode="daemon",
        capabilities=_CAPS,
        go_permit_ttl_s=20.0,
    )
    rt["capacity"].run_cold_start_census(blocking=True)
    rt["capacity"].initialize_preemptible_lease_slot(runtime_generation=1, capabilities=_CAPS, blocking=True)

    deadline = time.monotonic() + 20.0
    guardian_pi = None
    last_st = None
    try:
        while time.monotonic() < deadline:
            for comp in lane.drain_completions():
                ctrl.ingest_completion(comp)
            last_st = ctrl.tick(
                training_signal="quiet",
                config=saved_idle_cfg,
                gpu_probe=gpu_probe,
                agent_config_revision=Revision(1),
                agent_mode="daemon",
                now_mono=time.monotonic(),
                now_wall=time.time(),
            )
            if last_st.phase == "running" and last_st.active_process_identity is not None:
                guardian_pi = last_st.active_process_identity
                break
            time.sleep(0.02)
        assert guardian_pi is not None, f"guardian did not reach running: last_state={last_st!r}"
        assert probe_process_group(guardian_pi).verdict is ProbeVerdict.ALIVE
    except BaseException:
        ctrl.begin_shutdown()
        cleanup_end = time.monotonic() + 5.0
        while ctrl.has_active_lease() and time.monotonic() < cleanup_end:
            for comp in lane.drain_completions():
                ctrl.ingest_completion(comp)
            ctrl.tick(
                training_signal="busy",
                config=saved_idle_cfg,
                gpu_probe=gpu_probe,
                now_mono=time.monotonic(),
                now_wall=time.time(),
            )
            time.sleep(0.02)
        lane.stop(join_timeout_s=2.0)
        raise
    return rt, lane, ctrl, guardian_pi


def test_config_validation_path_log_and_shutdown_budget_ceilings(tmp_path: Path) -> None:
    log_file = tmp_path / "agent.log"
    cfg = AgentDaemonConfig(runtime_root=tmp_path / "rt", log_path=log_file)
    assert cfg.log_path_obj == log_file
    assert cfg.log_path_str == os.fspath(log_file)

    with pytest.raises(ValidationError):
        AgentDaemonConfig(runtime_root=tmp_path / "rt", shutdown_port_budget_s=3.5)
    with pytest.raises(ValidationError):
        AgentDaemonConfig(runtime_root=tmp_path / "rt", shutdown_port_budget_s=1.0, normal_drain_budget_s=1.5)
    with pytest.raises(ValidationError):
        AgentDaemonConfig(runtime_root=tmp_path / "rt", shutdown_port_budget_s=1.0, stop_epoch_budget_s=1.5)
    with pytest.raises(ValidationError):
        AgentDaemonConfig(
            runtime_root=tmp_path / "rt",
            shutdown_port_budget_s=2.0,
            normal_drain_budget_s=0.6,
            stop_epoch_budget_s=1.5,
        )


def test_rank10_exclusivity_monotonic_sequence_and_atomic_handshake_guards(tmp_path: Path) -> None:
    rt = _make_runtime(tmp_path)
    started = threading.Event()
    stop_event = threading.Event()
    results: list[AgentRunResult] = []

    d1, p1 = _make_daemon(rt, instance_id=_INST_1, periodic_hooks=(lambda _now: started.set(),))
    t1 = threading.Thread(target=lambda: results.append(d1.run(stop_event=stop_event)))
    t1.start()
    assert started.wait(timeout=5.0)
    assert probe_lock_held(rt["paths"].scheduler_lock) == "held"
    active_rec = rt["lifecycle"].read_lifecycle_readonly()
    assert active_rec.state == "ACTIVE"
    seq1 = active_rec.startup_sequence
    assert seq1 == 2
    assert rt["paths"].preemptible_lease_file.is_file()

    # Second daemon cannot acquire Rank 10 while the first holds it.
    d2_blocked, p2_blocked = _make_daemon(rt, instance_id=_INST_2)
    r_blocked = d2_blocked.run(max_ticks=1)
    assert r_blocked.admitted is False
    assert r_blocked.stop_reason == "scheduler_lock_held"
    assert p2_blocked.calls == []

    stop_event.set()
    t1.join(timeout=5.0)
    assert not t1.is_alive()
    assert results[0].admitted is True
    assert results[0].startup_sequence == seq1
    assert p1.calls == ["begin_epoch", "drain_normal_epoch", "begin_stop_epoch", "end_stop_epoch", "close"]
    assert "fence_epoch" not in p1.calls
    assert probe_lock_held(rt["paths"].scheduler_lock) == "free"
    lc_after_1 = rt["lifecycle"].read_lifecycle_readonly()
    assert lc_after_1.state == "STOPPED"
    assert lc_after_1.owner_exited is True
    assert lc_after_1.startup_sequence == seq1
    inst1 = read_json_limited(rt["paths"].diagnostics_instance_file, max_bytes=32_768, record_type="agent_instance")
    assert inst1["instance_id"] == _INST_1.value
    assert inst1["phase"] == "stopped"

    # Restart after release strictly increments startup_sequence to seq1 + 1 AND advances persisted sample_seq.
    d2, _ = _make_daemon(rt, instance_id=_INST_2)
    r2 = d2.run(max_ticks=1)
    assert r2.admitted is True
    assert r2.startup_sequence == seq1 + 1
    assert "terminal_instance_flush" not in r2.cleanup_steps
    inst2 = read_json_limited(rt["paths"].diagnostics_instance_file, max_bytes=32_768, record_type="agent_instance")
    assert inst2["instance_id"] == _INST_2.value
    assert inst2["startup_sequence"] == seq1 + 1
    assert inst2["phase"] == "stopped"
    assert inst2["sample_seq"] > inst1["sample_seq"]

    # Foreign STARTING reservation must be refused without mutating lifecycle.json.
    boot_id = BootId(os_env.read_boot_id())
    pid = os.getpid()
    ticks = os_env.observe_process_identity(pid).stat.start_time_ticks
    reserved = rt["lifecycle"].enter_starting(
        runtime_id=rt["runtime_id"],
        owner=LifecycleOwner(_INST_1, boot_id, pid, ticks),
        registry_revision=Revision(0),
        now_iso=_NOW_UTC,
    )
    d3, _ = _make_daemon(rt, instance_id=_INST_2)
    r3 = d3.run(max_ticks=1)
    assert r3.admitted is False
    assert r3.stop_reason == "lifecycle_owner_mismatch"
    assert rt["lifecycle"].read_lifecycle_readonly() == reserved

    # Active EXITING handover must be refused without overwriting handover.
    handover = LifecycleHandover(
        activator_principal="cli:test",
        activation_request_id=RequestId("b" * 32),
        activator_boot_id=boot_id,
        activator_pid=pid,
        activator_start_ticks=ticks,
        claimed_at=_NOW_UTC,
    )
    exiting_rec = rt["lifecycle"].locked_update(
        lambda cur: LifecycleHandoffRecord(
            schema_version=2,
            state="EXITING",
            runtime_id=cur.runtime_id,
            startup_sequence=cur.startup_sequence,
            registry_revision=cur.registry_revision,
            exiting_from_wake_turn=cur.local_wake_turn,
            owner=cur.owner,
            owner_exited=False,
            handover=handover,
            updated_at=_NOW_UTC,
            local_wake_turn=cur.local_wake_turn,
        ),
        blocking=True,
    )
    d4, _ = _make_daemon(rt, instance_id=_INST_2)
    r4 = d4.run(max_ticks=1)
    assert r4.admitted is False
    assert r4.stop_reason == "lifecycle_handover_active"
    assert rt["lifecycle"].read_lifecycle_readonly() == exiting_rec

    # STOPPED record with a live handover must also be refused without mutating lifecycle.json.
    stopped_live_handover = rt["lifecycle"].locked_update(
        lambda cur: LifecycleHandoffRecord(
            schema_version=2,
            state="STOPPED",
            runtime_id=cur.runtime_id,
            startup_sequence=cur.startup_sequence,
            registry_revision=cur.registry_revision,
            exiting_from_wake_turn=None,
            owner=cur.owner,
            owner_exited=True,
            handover=handover,
            updated_at=_NOW_UTC,
            local_wake_turn=cur.local_wake_turn,
        ),
        blocking=True,
    )
    d5, _ = _make_daemon(rt, instance_id=_INST_2)
    r5 = d5.run(max_ticks=1)
    assert r5.admitted is False
    assert r5.stop_reason == "lifecycle_handover_active"
    assert rt["lifecycle"].read_lifecycle_readonly() == stopped_live_handover

    # STOPPED record with a provably stale handover (mismatched start_ticks on same boot_id) may proceed.
    stale_handover = LifecycleHandover(
        activator_principal="cli:stale",
        activation_request_id=RequestId("c" * 32),
        activator_boot_id=boot_id,
        activator_pid=pid,
        activator_start_ticks=ticks + 12345,
        claimed_at=_NOW_UTC,
    )
    rt["lifecycle"].locked_update(
        lambda cur: LifecycleHandoffRecord(
            schema_version=2,
            state="STOPPED",
            runtime_id=cur.runtime_id,
            startup_sequence=cur.startup_sequence,
            registry_revision=cur.registry_revision,
            exiting_from_wake_turn=None,
            owner=cur.owner,
            owner_exited=True,
            handover=stale_handover,
            updated_at=_NOW_UTC,
            local_wake_turn=cur.local_wake_turn,
        ),
        blocking=True,
    )
    # Symlinked or unreadable droppable telemetry must never block daemon startup.
    rt["paths"].diagnostics_dir.mkdir(parents=True, exist_ok=True)
    bad_link_target = tmp_path / "telemetry_symlink_target.json"
    bad_link_target.write_text('{"sample_seq": 999}', encoding="utf-8")
    if rt["paths"].diagnostics_telemetry_file.exists() or rt["paths"].diagnostics_telemetry_file.is_symlink():
        rt["paths"].diagnostics_telemetry_file.unlink()
    rt["paths"].diagnostics_telemetry_file.symlink_to(bad_link_target)

    d6, _ = _make_daemon(rt, instance_id=_INST_2)
    r6 = d6.run(max_ticks=1)
    assert r6.admitted is True
    assert r6.primary_exception is None
    assert r6.ticks_executed == 1
    assert rt["lifecycle"].read_lifecycle_readonly().handover is None
    rt["paths"].diagnostics_telemetry_file.unlink()

    # Failed terminal instance publication must report publish_failed (not clean flush).
    orig_build = telemetry.build_instance_payload

    def _fail_stopped(*args: Any, **kwargs: Any) -> dict[str, Any]:
        if kwargs.get("phase") == "stopped":
            raise RuntimeError("oversized_terminal_payload")
        return orig_build(*args, **kwargs)

    d7_stop = threading.Event()

    def _wait_active_persisted(_now: float) -> None:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if rt["paths"].diagnostics_instance_file.is_file():
                snap = read_json_limited(
                    rt["paths"].diagnostics_instance_file, max_bytes=32_768, record_type="agent_instance"
                )
                if snap.get("instance_id") == _INST_1.value and snap.get("phase") == "active":
                    d7_stop.set()
                    return
            time.sleep(0.01)
        d7_stop.set()

    d7, _ = _make_daemon(rt, instance_id=_INST_1, periodic_hooks=(_wait_active_persisted,))
    with patch.object(telemetry, "build_instance_payload", side_effect=_fail_stopped):
        r7 = d7.run(stop_event=d7_stop, max_ticks=5)
    assert r7.admitted is True
    assert r7.primary_exception is None
    assert r7.cleanup_steps.get("terminal_instance_flush") == "publish_failed"
    inst7 = read_json_limited(rt["paths"].diagnostics_instance_file, max_bytes=32_768, record_type="agent_instance")
    assert inst7["instance_id"] == _INST_1.value
    assert inst7["phase"] == "active"


def test_try_commit_idle_exit_rank15_bump_wake_turn_race_and_handover_preservation(tmp_path: Path) -> None:
    rt = _make_runtime(tmp_path)
    proj_id = ProjectId("proj-wake-01")
    shared_dir = tmp_path / "shared" / proj_id.value / ".qexp"
    shared_dir.mkdir(parents=True)
    binding = ProjectBinding(
        proj_id, str(shared_dir), _MACH, True, Incarnation("gen-1"), rt["runtime_id"], str(rt["paths"].root)
    )
    reg_snap = rt["registry"].upsert_binding(binding)
    reg_rev = reg_snap.revision
    binding_key = BindingKey(rt["runtime_id"], proj_id, binding.binding_generation)
    digest = Digest("d" * 64)
    boot_id = BootId(os_env.read_boot_id())
    pid = os.getpid()
    ticks = os_env.observe_process_identity(pid).stat.start_time_ticks
    handover = LifecycleHandover(
        activator_principal="cli:test",
        activation_request_id=RequestId("a" * 32),
        activator_boot_id=boot_id,
        activator_pid=pid,
        activator_start_ticks=ticks,
        claimed_at=_NOW_UTC,
    )

    daemon, _ = _make_daemon(rt, instance_id=_INST_1)
    lock_key = LockKey("local", int(LocalSchedulerAuthorityLockRank.SCHEDULER_AUTHORITY), rt["paths"].scheduler_lock)
    with LockHierarchy().exclusive(lock_key, blocking=False, create=True) as acq:
        assert acq.acquired
        active = daemon._advance_lifecycle_to_active(
            runtime_id=rt["runtime_id"],
            owner=LifecycleOwner(_INST_1, boot_id, pid, ticks),
            registry_revision=reg_rev,
        )
        assert isinstance(active, LifecycleHandoffRecord) and active.state == "ACTIVE"
        daemon._startup_sequence = active.startup_sequence
        daemon._lifecycle_activated = True
        reactor = daemon._assemble_runtime(
            rt["runtime_id"],
            HostId(os_env.read_host_machine_id()),
            boot_id,
            pid,
            ticks,
            Epoch(1),
            active.startup_sequence,
            active.local_wake_turn,
            rt["config_store"].load_readonly(),
            reg_snap,
            daemon._open_signal_pipe(),
        )
        assert daemon.state is not None
        assert daemon._handles.working_set is not None
        ws = daemon._handles.working_set
        now_mono = time.monotonic()
        ws.sync_registry_bindings(reg_snap.bindings, registry_revision=reg_rev, now_mono=now_mono)
        entry = ws.get_binding_state(proj_id)
        assert entry is not None
        entry.scope_vector_digest = digest
        entry.outbox_tail_confirmed = True
        entry.pending_obligations_blocking_idle = False
        entry.initially_reconciled = True
        entry.primary_emptiness_proof = PrimaryEmptinessProof(binding_key, reg_rev, 0, digest, now_mono)
        for lane in ALL_QUIESCENCE_LANES:
            ws.mark_lane_state(proj_id, lane, "quiescent", now_mono=now_mono)
        assert ws.try_transition_dormant(
            proj_id,
            local_wake_turn=0,
            scope_vector_digest=digest,
            now_mono=now_mono,
            outbox_more=False,
            idle_blocking=False,
            binding_gen=binding.binding_generation,
            registry_revision=reg_rev,
        )
        assert ws.has_valid_proof(proj_id) is True
        daemon.state.idle_since_mono = now_mono - 10.0

        # Reject missing proof.instance_id.
        proof_no_inst = _exit_proof(
            instance_id=None, registry_revision=reg_rev, local_wake_turn=0, executor_epoch=Epoch(1)
        )
        assert daemon.try_commit_idle_exit(proof_no_inst) is False

        # Held Rank 15 lock -> LOCK_NB BusyLockYield aborts cleanly back to ACTIVE.
        holder_ready = threading.Event()
        holder_release = threading.Event()

        def _hold_lifecycle_lock() -> None:
            lc_key = LockKey("local", 15, rt["paths"].agent_lifecycle_lock)
            with LockHierarchy().exclusive(lc_key, blocking=True, create=True):
                holder_ready.set()
                holder_release.wait(timeout=5.0)

        holder = threading.Thread(target=_hold_lifecycle_lock)
        holder.start()
        assert holder_ready.wait(timeout=5.0)
        proof_ok = _exit_proof(
            instance_id=_INST_1, registry_revision=reg_rev, local_wake_turn=0, executor_epoch=Epoch(1)
        )
        t0 = time.monotonic()
        assert daemon.try_commit_idle_exit(proof_ok) is False
        assert (time.monotonic() - t0) < 0.5
        holder_release.set()
        holder.join(timeout=5.0)
        assert rt["lifecycle"].read_lifecycle_readonly().state == "ACTIVE"

        # Held Rank 30 REGISTRY exclusive lock -> Rank 10 -> 15 -> 30 LOCK_NB yields False (no TOCTOU).
        reg_holder_ready = threading.Event()
        reg_holder_release = threading.Event()

        def _hold_registry_lock() -> None:
            reg_key = LockKey("local", 30, rt["paths"].registry_lock)
            with LockHierarchy().exclusive(reg_key, blocking=True, create=True):
                reg_holder_ready.set()
                reg_holder_release.wait(timeout=5.0)

        reg_holder = threading.Thread(target=_hold_registry_lock)
        reg_holder.start()
        assert reg_holder_ready.wait(timeout=5.0)
        t_reg = time.monotonic()
        assert daemon.try_commit_idle_exit(proof_ok) is False
        assert (time.monotonic() - t_reg) < 0.5
        reg_holder_release.set()
        reg_holder.join(timeout=5.0)
        assert rt["lifecycle"].read_lifecycle_readonly().state == "ACTIVE"

        # Real Rank 15 bump_wake_turn() (0 -> 1) aborts stale proof and clears ALL binding proof inputs.
        bumped = rt["lifecycle"].bump_wake_turn(now_iso=_NOW_UTC, blocking=True)
        assert isinstance(bumped, LifecycleHandoffRecord) and bumped.local_wake_turn == 1
        assert daemon.try_commit_idle_exit(proof_ok) is False
        assert daemon.state.local_wake_turn == 1
        assert daemon.state.idle_since_mono is None
        assert entry.scope_vector_digest is None
        assert entry.outbox_tail_confirmed is False
        assert entry.pending_obligations_blocking_idle is True
        assert entry.primary_emptiness_proof is None
        assert all(entry.lane_states[ln].state == "unknown" for ln in ALL_QUIESCENCE_LANES)
        assert ws.has_valid_proof(proj_id) is False
        assert rt["lifecycle"].read_lifecycle_readonly().state == "ACTIVE"

        # Next reactor tick must NOT re-enter dormancy or approve exit with stale proofs.
        tick_out = reactor.run_once(now_mono=time.monotonic())
        assert tick_out.idle_exit_committed is False
        assert ws.has_valid_proof(proj_id) is False
        assert entry.scope_vector_digest is None
        assert entry.primary_emptiness_proof is None
        assert all(
            entry.lane_states[ln].state != "quiescent" for ln in (QuiescenceLane.SCHEDULER, QuiescenceLane.OBLIGATIONS)
        )

        # Registry revision drift while ACTIVE: live ProjectRegistry advances rev 1 -> 2 while lifecycle.json stays 1.
        proj2 = ProjectId("proj-wake-02")
        shared2 = tmp_path / "shared" / proj2.value / ".qexp"
        shared2.mkdir(parents=True)
        reg_snap2 = rt["registry"].upsert_binding(
            ProjectBinding(
                proj2, str(shared2), _MACH, True, Incarnation("gen-2"), rt["runtime_id"], str(rt["paths"].root)
            )
        )
        reg_rev2 = reg_snap2.revision
        assert reg_rev2.value == reg_rev.value + 1

        # Stale rev=1 proof MUST be rejected once live ProjectRegistry has moved to rev=2.
        proof_stale_rev = _exit_proof(
            instance_id=_INST_1,
            registry_revision=reg_rev,
            local_wake_turn=1,
            executor_epoch=Epoch(1),
        )
        assert daemon.try_commit_idle_exit(proof_stale_rev) is False
        assert rt["lifecycle"].read_lifecycle_readonly().state == "ACTIVE"

        # After reactor refreshes state to reg_rev2, a matching rev=2 proof succeeds even though lifecycle.json
        # still held startup rev=1, updating EXITING.registry_revision to reg_rev2!
        reactor.run_once(now_mono=time.monotonic())
        assert daemon.state.registry_revision == reg_rev2
        proof_match = _exit_proof(
            instance_id=_INST_1, registry_revision=reg_rev2, local_wake_turn=1, executor_epoch=Epoch(1)
        )
        assert daemon.try_commit_idle_exit(proof_match) is True
        exiting = rt["lifecycle"].read_lifecycle_readonly()
        assert exiting.state == "EXITING"
        assert exiting.registry_revision == reg_rev2
        assert exiting.owner_exited is False
        assert exiting.exiting_from_wake_turn == 1
        assert exiting.local_wake_turn == 1

        rt["lifecycle"].locked_update(
            lambda cur: LifecycleHandoffRecord(
                schema_version=2,
                state="EXITING",
                runtime_id=cur.runtime_id,
                startup_sequence=cur.startup_sequence,
                registry_revision=cur.registry_revision,
                exiting_from_wake_turn=cur.exiting_from_wake_turn,
                owner=cur.owner,
                owner_exited=False,
                handover=handover,
                updated_at=_NOW_UTC,
                local_wake_turn=cur.local_wake_turn,
            ),
            blocking=True,
        )
        res = daemon._finish_after_shutdown(primary_exc=None, ticks=0, saved_handlers={})

    final_lc = rt["lifecycle"].read_lifecycle_readonly()
    assert final_lc.state == "STOPPED"
    assert final_lc.owner_exited is True
    assert final_lc.local_wake_turn == 1
    assert final_lc.handover == handover
    assert res.idle_exit_committed is True
    assert res.stop_reason == "idle_exit"


def test_signals_stay_installed_during_shutdown_and_stalled_lane_finishes_under_3s(tmp_path: Path) -> None:
    rt = _make_runtime(tmp_path, agent_mode="daemon", loop_interval_s=0.1)
    lane = LocalCommitLane(rt["capacity"], slow_threshold_s=0.1)
    gate_started = threading.Event()
    gate_release = threading.Event()

    def _stall(_ledger: CapacityLedger) -> None:
        gate_started.set()
        gate_release.wait(timeout=20.0)

    lane.submit(
        AcquisitionId("acq-stall-0001"),
        None,
        op_id=OperationId("op-stall-0001"),
        owner_instance_id=_INST_1,
        executor_epoch=Epoch(1),
        registry_revision=Revision(0),
        binding_key=None,
        op=LocalCommitOp(LocalCommitKind.APPLY_TRANSITION, _stall),
        now_mono=time.monotonic(),
    )
    assert gate_started.wait(timeout=5.0)

    second_sig_sent = [False]

    def _send_second_sigterm() -> None:
        if not second_sig_sent[0]:
            second_sig_sent[0] = True
            os.kill(os.getpid(), signal.SIGTERM)

    port = _RecordingPort(record_lock_path=rt["paths"].scheduler_lock, on_drain=_send_second_sigterm)
    sig_phase = [0]

    def _drive_signals(_now: float) -> None:
        sig_phase[0] += 1
        if sig_phase[0] == 1:
            os.kill(os.getpid(), signal.SIGHUP)
        elif sig_phase[0] == 2:
            os.kill(os.getpid(), signal.SIGTERM)

    daemon, _ = _make_daemon(
        rt,
        instance_id=_INST_1,
        port=port,
        install_signal_handlers=True,
        shutdown_port_budget_s=3.0,
        local_commit_stop_timeout_s=0.5,
        commit_lane=lane,
        periodic_hooks=(_drive_signals,),
    )
    t_start = time.monotonic()
    result = daemon.run()
    elapsed = time.monotonic() - t_start
    gate_release.set()

    assert result.admitted is True
    assert second_sig_sent[0] is True
    assert result.sighup_count >= 1
    assert result.handled_signal == int(signal.SIGTERM)
    assert result.stop_reason == "signal_term"
    assert result.cleanup_steps["commit_lane_stop"] == "detached_timeout"
    assert result.cleanup_steps["lifecycle_stopped"] == "ok"
    assert result.shutdown_duration_seconds <= 3.0
    assert elapsed <= 5.0
    assert port.calls == ["begin_epoch", "drain_normal_epoch", "begin_stop_epoch", "end_stop_epoch", "close"]
    assert "fence_epoch" not in port.calls
    assert all(state == "held" for _, state in port.lock_states_at_call)
    lc = rt["lifecycle"].read_lifecycle_readonly()
    assert lc.state == "STOPPED"
    assert lc.owner_exited is True
    assert probe_lock_held(rt["paths"].scheduler_lock) == "free"

    # Held Rank 15 lock during shutdown must timeout cleanly instead of blocking indefinitely.
    rt2 = _make_runtime(tmp_path / "busy_lc", agent_mode="daemon", loop_interval_s=0.1)
    lc_ready = threading.Event()
    lc_release = threading.Event()

    def _hold_lc() -> None:
        lc_key = LockKey("local", 15, rt2["paths"].agent_lifecycle_lock)
        with LockHierarchy().exclusive(lc_key, blocking=True, create=True):
            lc_ready.set()
            lc_release.wait(timeout=5.0)

    def _lock_lc_on_drain() -> None:
        holder.start()
        assert lc_ready.wait(timeout=5.0)

    holder = threading.Thread(target=_hold_lc)
    port2 = _RecordingPort(record_lock_path=rt2["paths"].scheduler_lock, on_drain=_lock_lc_on_drain)
    daemon2, _ = _make_daemon(
        rt2,
        instance_id=_INST_1,
        port=port2,
        shutdown_port_budget_s=1.0,
        normal_drain_budget_s=0.2,
        stop_epoch_budget_s=0.5,
    )
    res2 = daemon2.run(max_ticks=1)
    lc_release.set()
    holder.join(timeout=5.0)
    assert res2.cleanup_steps["lifecycle_stopped"] == "busy_lock_timeout"
    assert res2.shutdown_duration_seconds <= 1.5
    assert probe_lock_held(rt2["paths"].scheduler_lock) == "free"
    inst2 = read_json_limited(rt2["paths"].diagnostics_instance_file, max_bytes=32_768, record_type="agent_instance")
    assert inst2["cleanup_steps"]["lifecycle_stopped"] == "busy_lock_timeout"
    assert inst2["cleanup_outcome"] == "degraded"


def test_shutdown_holds_rank10_mid_idle_cleanup_and_honors_stop_timeout_allowance(tmp_path: Path) -> None:
    # Part A: Real idle_guardian exits cleanly; Rank 10 remains held both at begin_shutdown and mid-cleanup tick().
    rt, lane, ctrl, guardian_pi = _setup_real_idle_guardian(
        tmp_path / "clean",
        command=f"{sys.executable} -c 'import time; time.sleep(30)'",
        stop_timeout_seconds=1.0,
    )
    paths: MachinePaths = rt["paths"]
    lock_states_at_begin: list[str] = []
    lock_states_mid_cleanup: list[str] = []
    in_shutdown = [False]
    orig_begin = ctrl.begin_shutdown
    orig_tick = ctrl.tick

    def _spy_begin(*, now_mono: float | None = None) -> None:
        in_shutdown[0] = True
        lock_states_at_begin.append(probe_lock_held(paths.scheduler_lock))
        orig_begin(now_mono=now_mono)

    def _spy_tick(**kwargs: Any) -> Any:
        if in_shutdown[0]:
            lock_states_mid_cleanup.append(probe_lock_held(paths.scheduler_lock))
        return orig_tick(**kwargs)

    ctrl.begin_shutdown = _spy_begin  # type: ignore[method-assign]
    ctrl.tick = _spy_tick  # type: ignore[method-assign]
    daemon, _ = _make_daemon(
        rt,
        instance_id=_INST_1,
        commit_lane=lane,
        idle_controller=ctrl,
        idle_shutdown_cleanup_allowance_s=2.0,
    )
    res = daemon.run(max_ticks=1)
    assert lock_states_at_begin == ["held"]
    assert lock_states_mid_cleanup and all(s == "held" for s in lock_states_mid_cleanup)
    assert res.idle_cleanup_complete is True
    assert res.idle_cleanup_blocked_reason is None
    assert not ctrl.has_active_lease()
    assert probe_process_group(guardian_pi).verdict is ProbeVerdict.ABSENT
    assert probe_lock_held(paths.scheduler_lock) == "free"
    inst1 = read_json_limited(paths.diagnostics_instance_file, max_bytes=32_768, record_type="agent_instance")
    assert inst1["cleanup_steps"]["lifecycle_stopped"] == "ok"
    assert inst1["cleanup_outcome"] == "ok", inst1["cleanup_steps"]

    # Part B: Real guardian trapping SIGTERM + stalled LocalCommitLane preventing lease release.
    rt2, lane2, ctrl2, guardian_pi2 = _setup_real_idle_guardian(
        tmp_path / "timeout",
        command=f"{sys.executable} -c 'import signal, time; signal.signal(signal.SIGTERM, lambda *_: None); time.sleep(30)'",
        stop_timeout_seconds=0.3,
    )
    gate_started = threading.Event()
    gate_release = threading.Event()

    def _stall_lane(_ledger: CapacityLedger) -> None:
        gate_started.set()
        gate_release.wait(timeout=20.0)

    def _stall_after_run() -> None:
        lane2.submit(
            IdleCommitKey(IdleInstanceId("idle-stall-01")),
            None,
            op_id=OperationId("op-idle-stall"),
            owner_instance_id=_INST_1,
            executor_epoch=Epoch(1),
            registry_revision=Revision(0),
            binding_key=None,
            op=LocalCommitOp(LocalCommitKind.REQUEST_PREEMPTIBLE_STOP, _stall_lane),
            now_mono=time.monotonic(),
        )
        assert gate_started.wait(timeout=5.0)

    daemon2, _ = _make_daemon(
        rt2,
        instance_id=_INST_1,
        commit_lane=lane2,
        idle_controller=ctrl2,
        idle_shutdown_cleanup_allowance_s=0.2,
        local_commit_stop_timeout_s=0.15,
        periodic_hooks=(lambda _now: _stall_after_run(),),
    )
    t_before = time.monotonic()
    res2 = daemon2.run(max_ticks=1)
    elapsed2 = time.monotonic() - t_before
    gate_release.set()
    assert res2.idle_cleanup_complete is False
    assert res2.idle_cleanup_blocked_reason is not None
    assert res2.idle_cleanup_blocked_reason.startswith("idle_cleanup_timeout:")
    # Must honor stop_timeout_seconds (0.3s) + idle_shutdown_cleanup_allowance_s (0.2s).
    assert elapsed2 >= 0.45
    assert probe_lock_held(rt2["paths"].scheduler_lock) == "free"
    assert probe_process_group(guardian_pi2).verdict is not ProbeVerdict.ALIVE
    inst2 = read_json_limited(rt2["paths"].diagnostics_instance_file, max_bytes=32_768, record_type="agent_instance")
    assert inst2["cleanup_steps"]["idle_cleanup"].startswith("idle_cleanup_timeout:")
    assert inst2["cleanup_steps"]["lifecycle_stopped"] == "ok"
    assert inst2["cleanup_outcome"] == "degraded"


def test_daemon_auto_wires_supervisor_sync_and_responsibility_sinks(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.execution import ObserveAttemptRequest
    from qqtools.plugins.qexp.isolation import ObserveScopeStateResponsePayload
    from qqtools.plugins.qexp.kernel import AttemptId, FencingToken, ProofVerdict, TaskId, TxId
    from qqtools.plugins.qexp.machine import (
        MarkClaimCommitted,
        ProvisionalReserveRequest,
        ReservedProvisional,
        SendGateCommitted,
    )

    rt = _make_runtime(tmp_path, agent_mode="daemon", loop_interval_s=0.1)
    proj_id = ProjectId("proj-sup-01")
    shared_dir = tmp_path / "shared" / proj_id.value / ".qexp"
    shared_dir.mkdir(parents=True)
    binding = ProjectBinding(
        proj_id, str(shared_dir), _MACH, True, Incarnation("gen-1"), rt["runtime_id"], str(rt["paths"].root)
    )
    reg_snap = rt["registry"].upsert_binding(binding)
    binding_key = BindingKey(rt["runtime_id"], proj_id, binding.binding_generation)
    port = _RecordingPort(record_lock_path=rt["paths"].scheduler_lock)
    lane = LocalCommitLane(rt["capacity"], slow_threshold_s=1.0)
    sync_sink = AgentExecutionSyncSink(
        port,
        binding_resolver=lambda _pid: BindingContext(binding_key, str(shared_dir), reg_snap.revision, True),
    )
    # Intentionally seed resp_sink with an obsolete epoch & revision to prove startup authority sync!
    resp_sink = AgentResponsibilitySink(
        rt["capacity"],
        lane,
        owner_instance_id=_INST_1,
        executor_epoch=Epoch(99),
        registry_revision=Revision(0),
    )
    seen_auth: list[tuple[Epoch, Revision]] = []
    consumed_sync_results: list[Any] = []
    consumed_transitions: list[Any] = []
    orig_update_auth = resp_sink.update_authority
    orig_poll_results = sync_sink.poll_results
    orig_poll_transitions = resp_sink.poll_completed_transitions

    def _spy_auth(*, executor_epoch: Epoch, registry_revision: Revision) -> None:
        seen_auth.append((executor_epoch, registry_revision))
        orig_update_auth(executor_epoch=executor_epoch, registry_revision=registry_revision)

    def _spy_poll_results(*, max_items: int = 64) -> Any:
        batch = orig_poll_results(max_items=max_items)
        consumed_sync_results.extend(batch)
        return batch

    def _spy_poll_transitions() -> Any:
        batch = orig_poll_transitions()
        consumed_transitions.extend(batch)
        return batch

    resp_sink.update_authority = _spy_auth  # type: ignore[method-assign]
    sync_sink.poll_results = _spy_poll_results  # type: ignore[method-assign]
    resp_sink.poll_completed_transitions = _spy_poll_transitions  # type: ignore[method-assign]

    # Seed a real MAY_HAVE_SENT responsibility so resp_sink.submit_transition(MarkClaimCommitted) genuinely commits!
    acq_id = AcquisitionId("acq-sup-route-1")
    task_id = TaskId("000000000001")
    attempt_id = AttemptId(task_id, 1)
    rt["capacity"].run_cold_start_census(blocking=True)
    rt["capacity"].initialize_preemptible_lease_slot(runtime_generation=1, capabilities=_CAPS, blocking=True)
    res_prov = rt["capacity"].reserve_provisional(
        ProvisionalReserveRequest(
            project_id=proj_id,
            shared_root=shared_dir,
            machine_name=_MACH,
            binding_generation=binding.binding_generation,
            task_id=task_id,
            group_name=None,
            lane="gpu",
            gpu_ids=(0,),
            cpu_slots=None,
            admission_role="primary",
            admitted_as_borrow=False,
            gpu_limit_gpus=None,
            group_worker_set_epoch=None,
            worker_state_epoch=None,
            expected_registry_revision=reg_snap.revision,
            acquisition_id=acq_id,
        ),
        capabilities=_CAPS,
        blocking=True,
    )
    assert isinstance(res_prov, ReservedProvisional)
    gate_res = rt["capacity"].commit_send_gate(
        acq_id,
        ExpectedRevision(Revision(res_prov.record.rev)),
        capabilities=_CAPS,
        tx_id=TxId("1" * 32),
        epoch=Epoch(1),
        request_id=RequestId("2" * 32),
        blocking=True,
    )
    assert isinstance(gate_res, SendGateCommitted)

    supervisor = AttemptSupervisor(
        machine_root=rt["paths"].root,
        instance_id=_INST_1,
        capabilities=_CAPS,
        responsibilities=resp_sink,
        sync_sink=sync_sink,
        locks=LockHierarchy(),
        storage=DurableStore(),
    )
    hook_calls = [0]
    submitted_req_id: list[RequestId] = []
    startup_auth_at_tick1: list[tuple[Epoch, Revision]] = []

    def _drive_real_sink_roundtrip(_now: float) -> None:
        hook_calls[0] += 1
        if hook_calls[0] == 1:
            startup_auth_at_tick1.append((resp_sink._executor_epoch, resp_sink._registry_revision))
            # Submit a real sink-owned ObserveAttemptRequest and queue its matching PortEvent.
            ticket = sync_sink.submit_observe_attempt(
                ObserveAttemptRequest(proj_id, task_id, attempt_id, acq_id, FencingToken(1))
            )
            submitted_req_id.append(ticket.request_id)
            port._events_to_emit.append(
                PortEvent(
                    request_id=ticket.request_id,
                    tx_id=TxId("f" * 32),
                    operation_kind=OperationKind.OBSERVE_SCOPE_STATE,
                    binding_key=binding_key,
                    executor_epoch=Epoch(1),
                    registry_revision=reg_snap.revision,
                    authority_status=AuthorityStatus.CURRENT,
                    effect_status=EffectStatus.COMMITTED,
                    reason=None,
                    payload=ObserveScopeStateResponsePayload(
                        scope_kind="attempt",
                        verdict=ProofVerdict.VERIFIED,
                        scope_vector_digest=Digest("d" * 64),
                    ),
                    worker_slot=0,
                    latency_ms=1.0,
                )
            )
            # Submit a real sink-owned MarkClaimCommitted transition and wait for LocalCommitLane completion.
            resp_sink.submit_transition(
                acq_id,
                ExpectedRevision(Revision(gate_res.record.rev)),
                MarkClaimCommitted(attempt_id, 1, FencingToken(1), TxId("1" * 32)),
                capabilities=_CAPS,
                op_id=OperationId("op-sup-route-1"),
            )
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                with lane._cond:
                    if lane._completions:
                        break
                time.sleep(0.005)
            rt["registry"].upsert_binding(
                ProjectBinding(
                    proj_id,
                    str(shared_dir),
                    _MACH,
                    False,
                    Incarnation("gen-1"),
                    rt["runtime_id"],
                    str(rt["paths"].root),
                )
            )
        else:
            sync_sink.poll_results()
            resp_sink.poll_completed_transitions()

    daemon, _ = _make_daemon(
        rt,
        instance_id=_INST_1,
        port=port,
        commit_lane=lane,
        supervisor=supervisor,
        periodic_hooks=(_drive_real_sink_roundtrip,),
    )
    res = daemon.run(max_ticks=4)
    sync_sink.poll_results()
    resp_sink.poll_completed_transitions()
    assert res.admitted is True
    # Startup synced resp_sink from obsolete (Epoch(99), rev=0) to minted (Epoch(1), rev=1) before tick 1.
    assert startup_auth_at_tick1 == [(Epoch(1), reg_snap.revision)]
    assert any(rev == Revision(reg_snap.revision.value + 1) for _, rev in seen_auth)
    # Real sink consumption (not just spy invocation before rejection!).
    assert submitted_req_id and any(r.request_id == submitted_req_id[0] for r in consumed_sync_results)
    assert any(
        c.op_id == OperationId("op-sup-route-1")
        and not c.stale_completion
        and c.record is not None
        and c.record.state.value == "AUTH_PENDING"
        for c in consumed_transitions
    )


def test_partial_assembly_failure_cleans_up_all_created_threads_without_leaks(tmp_path: Path) -> None:
    rt = _make_runtime(tmp_path, agent_mode="daemon", loop_interval_s=0.1)
    before_threads = {t.name for t in threading.enumerate() if t.name.startswith("qexp-")}

    def _boom(_seq: int, _lane: LocalCommitLane) -> IdleController:
        raise RuntimeError("idle_factory_boom")

    daemon, _ = _make_daemon(rt, instance_id=_INST_1, idle_controller_factory=_boom)
    res = daemon.run(max_ticks=1)

    assert res.admitted is True
    assert res.primary_exception == "RuntimeError: idle_factory_boom"
    assert res.cleanup_steps["commit_lane_stop"] == "stopped"
    assert res.cleanup_steps["gpu_probe_close"] == "stopped"
    assert res.cleanup_steps["idle_read_close"] == "stopped"
    assert res.cleanup_steps["telemetry_close"] == "stopped"
    assert res.cleanup_steps["lifecycle_stopped"] == "ok"
    assert rt["lifecycle"].read_lifecycle_readonly().state == "STOPPED"
    assert probe_lock_held(rt["paths"].scheduler_lock) == "free"

    after_threads = {t.name for t in threading.enumerate() if t.name.startswith("qexp-")}
    assert after_threads == before_threads


def test_agent_init_pep562_lazy_isolation_probe() -> None:
    repo_src = os.path.normpath(os.path.join(os.path.abspath(__file__), "..", "..", "..", "..", "..", "src"))
    env = dict(os.environ)
    env["PYTHONPATH"] = repo_src

    code_telemetry = (
        "import sys; sys.path.insert(0, %r); "
        "from qqtools.plugins.qexp.agent import TelemetryReader, classify_lane_health; "
        "assert TelemetryReader is not None and classify_lane_health is not None; "
        "forbidden = ["
        "'qqtools.plugins.qexp.agent.daemon', "
        "'qqtools.plugins.qexp.agent.reactor', "
        "'qqtools.plugins.qexp.agent.dispatch', "
        "'qqtools.plugins.qexp.agent.idle_controller', "
        "'qqtools.plugins.qexp.agent.progress_mailbox', "
        "'qqtools.plugins.qexp.agent.working_set', "
        "'qqtools.plugins.qexp.agent.sync_adapter', "
        "'qqtools.plugins.qexp.agent.local_probes', "
        "'qqtools.plugins.qexp.agent.local_lanes', "
        "'qqtools.plugins.qexp.machine', "
        "'qqtools.plugins.qexp.isolation', "
        "'qqtools.plugins.qexp.execution', "
        "'qqtools.plugins.qexp.project', "
        "'qqtools.plugins.qexp.app'"
        "]; "
        "leaked = [m for m in sys.modules if any(m == f or m.startswith(f + '.') for f in forbidden)]; "
        "assert not leaked, f'leaked modules: {leaked}'"
    ) % (repo_src,)
    proc1 = subprocess.run([sys.executable, "-I", "-c", code_telemetry], env=env, capture_output=True, text=True)
    assert proc1.returncode == 0, proc1.stderr or proc1.stdout

    code_daemon = (
        "import sys; sys.path.insert(0, %r); "
        "from qqtools.plugins.qexp.agent import AgentDaemon, LocalSchedulerAuthorityLockRank, daemon; "
        "assert AgentDaemon is daemon.AgentDaemon; "
        "assert int(LocalSchedulerAuthorityLockRank.SCHEDULER_AUTHORITY) == 10; "
        "forbidden = ['qqtools.plugins.qexp.app', 'qqtools.plugins.qexp.project']; "
        "leaked = [m for m in sys.modules if any(m == f or m.startswith(f + '.') for f in forbidden)]; "
        "assert not leaked, f'leaked modules: {leaked}'"
    ) % (repo_src,)
    proc2 = subprocess.run([sys.executable, "-I", "-c", code_daemon], env=env, capture_output=True, text=True)
    assert proc2.returncode == 0, proc2.stderr or proc2.stdout


def test_port_submit_failure_reason_always_valid_reason_ref() -> None:
    from qqtools.plugins.qexp.agent.daemon import _port_submit_failure_reason
    from qqtools.plugins.qexp.isolation import ContractViolationError

    _VeryLong = type("VeryLong" + "CamelCaseException" * 5, (Exception,), {})
    _Underscored = type("__Leading__Trailing__", (Exception,), {})
    _SymbolsOnly = type("___", (Exception,), {})

    assert _port_submit_failure_reason(ContractViolationError("slot_busy")).qualified == (
        "agent:port_submit_contractviolationerror"
    )
    assert _port_submit_failure_reason(TimeoutError("expired")).qualified == "agent:port_submit_timeouterror"
    long_ref = _port_submit_failure_reason(_VeryLong("boom"))
    assert long_ref.namespace == "agent" and len(long_ref.code) == 64
    assert _port_submit_failure_reason(_Underscored("boom")).qualified == "agent:port_submit_leading_trailing"
    assert _port_submit_failure_reason(_SymbolsOnly("boom")).qualified == "agent:deferred_port_submit_failed"


def test_daemon_supervisor_live_cancel_auto_retries_after_repeated_submit_failures(tmp_path: Path) -> None:
    """End-to-end: real AttemptSupervisor auto-retries ObserveAttempt & CommitTerminationSignal after submit errors."""
    from qqtools.plugins.qexp.execution import (
        LaunchIntentRecord,
        RegistrationRecord,
        SharedCommitmentState,
        current_process_identity_parts,
        list_termination_decisions,
        write_launch_intent,
        write_registration,
    )
    from qqtools.plugins.qexp.isolation import (
        CommitTerminationSignalResponsePayload,
        ContractViolationError,
        ObserveScopeStateResponsePayload,
        PublishMachineSnapshotResponsePayload,
        ValidateAndRenewRegistrationResponsePayload,
    )
    from qqtools.plugins.qexp.kernel import (
        AttemptId,
        FencingToken,
        LaunchClaimant,
        LaunchId,
        Nonce,
        PrincipalKind,
        ProcessIdentity,
        ProofVerdict,
        TaskId,
        TxDecisionStatus,
        effective_capabilities,
    )
    from qqtools.plugins.qexp.machine import (
        MarkClaimCommitted,
        MarkLaunchAuthorized,
        MarkLive,
        ProvisionalReserveRequest,
        ReservedProvisional,
        SendGateCommitted,
        TransitionApplied,
    )

    rt = _make_runtime(tmp_path, agent_mode="daemon", loop_interval_s=5.0)
    proj_id = ProjectId("proj-live-cancel-retry")
    shared_dir = tmp_path / "shared" / proj_id.value / ".qexp"
    shared_dir.mkdir(parents=True)
    binding = ProjectBinding(
        proj_id, str(shared_dir), _MACH, True, Incarnation("gen-1"), rt["runtime_id"], str(rt["paths"].root)
    )
    reg_snap = rt["registry"].upsert_binding(binding)
    binding_key = BindingKey(rt["runtime_id"], proj_id, binding.binding_generation)

    # Seed a real LIVE responsibility + local launch_intent/registration evidence using a live OS identity.
    caps = effective_capabilities(PrincipalKind.LIVE_AGENT)
    host_id, boot_id, pid_ns, cur_pid, cur_ticks = current_process_identity_parts()
    pgid = os.getpgrp()
    pgid_obs = os_env.observe_process_identity(pgid)
    assert pgid_obs.stat is not None
    proc_id = ProcessIdentity(
        host_id=host_id,
        boot_id=boot_id,
        pid_ns=pid_ns,
        wrapper_pid=cur_pid,
        wrapper_start_ticks=cur_ticks,
        process_group_id=pgid,
        process_group_start_ticks=pgid_obs.stat.start_time_ticks,
    )
    acq_id = AcquisitionId("acq-live-cancel-1")
    task_id = TaskId("000000000099")
    attempt_id = AttemptId(task_id, 1)
    launch_id = LaunchId("launch-live-cancel-1")
    nonce = Nonce("a" * 32)
    claimant = LaunchClaimant(
        runtime_id=rt["runtime_id"],
        project_id=proj_id,
        binding_gen=binding.binding_generation,
        acquisition_id=acq_id,
        attempt_id=attempt_id,
        fencing_token=FencingToken(1),
        launch_id=launch_id,
        runner_nonce=nonce,
        host_id=host_id,
        boot_id=boot_id,
        pid_ns=pid_ns,
        wrapper_pid=cur_pid,
        wrapper_start_ticks=cur_ticks,
    )
    write_launch_intent(
        rt["paths"].root,
        LaunchIntentRecord(
            task_id=task_id,
            attempt_number=1,
            claimant=claimant,
            command=("true",),
            working_directory=str(tmp_path),
            assigned_gpus=(0,),
            is_cpu_only=False,
            consume_winner_proof={
                "cell_incarnation": "inc-live-cancel-1",
                "commit_nonce": "b" * 32,
                "rev": 1,
                "tx_id": "1" * 32,
            },
            created_at=_NOW_UTC,
        ),
    )
    write_registration(
        rt["paths"].root,
        RegistrationRecord(
            project_id=proj_id,
            task_id=task_id,
            attempt_id=attempt_id,
            attempt_number=1,
            acquisition_id=acq_id,
            fencing_token=FencingToken(1),
            launch_id=launch_id,
            runner_nonce=nonce,
            machine_name=_MACH,
            process_identity=proc_id,
            assigned_gpus=(0,),
            is_cpu_only=False,
            command=("true",),
            working_directory=str(tmp_path),
            process_created_at=_NOW_UTC,
            created_at=_NOW_UTC,
        ),
    )

    cap = rt["capacity"]
    cap.run_cold_start_census(blocking=True)
    cap.initialize_preemptible_lease_slot(runtime_generation=1, capabilities=caps, blocking=True)
    r0 = cap.reserve_provisional(
        ProvisionalReserveRequest(
            project_id=proj_id,
            shared_root=shared_dir,
            machine_name=_MACH,
            binding_generation=binding.binding_generation,
            task_id=task_id,
            group_name=None,
            lane="gpu",
            gpu_ids=(0,),
            cpu_slots=None,
            admission_role="primary",
            admitted_as_borrow=False,
            gpu_limit_gpus=None,
            group_worker_set_epoch=None,
            worker_state_epoch=None,
            expected_registry_revision=reg_snap.revision,
            acquisition_id=acq_id,
        ),
        capabilities=caps,
        blocking=True,
    )
    assert isinstance(r0, ReservedProvisional)
    r1 = cap.commit_send_gate(
        acq_id,
        ExpectedRevision(Revision(r0.record.rev)),
        capabilities=caps,
        tx_id=TxId("1" * 32),
        epoch=Epoch(1),
        request_id=RequestId("2" * 32),
        blocking=True,
    )
    assert isinstance(r1, SendGateCommitted)
    r2 = cap.apply_transition(
        acq_id,
        ExpectedRevision(Revision(r1.record.rev)),
        MarkClaimCommitted(attempt_id, 1, FencingToken(1), TxId("1" * 32)),
        capabilities=caps,
        blocking=True,
    )
    assert isinstance(r2, TransitionApplied)
    r3 = cap.apply_transition(
        acq_id,
        ExpectedRevision(Revision(r2.record.rev)),
        MarkLaunchAuthorized(launch_id, True),
        capabilities=caps,
        blocking=True,
    )
    assert isinstance(r3, TransitionApplied)
    r4 = cap.apply_transition(
        acq_id,
        ExpectedRevision(Revision(r3.record.rev)),
        MarkLive(proc_id, _NOW_UTC),
        capabilities=caps,
        blocking=True,
    )
    assert isinstance(r4, TransitionApplied)

    # Fail twice on attempt ObserveScopeState and twice on CommitTerminationSignal before succeeding.
    failures_remaining: dict[OperationKind, list[Exception]] = {
        OperationKind.OBSERVE_SCOPE_STATE: [
            ContractViolationError("slot_wait_timeout_1"),
            TimeoutError("slot_wait_timeout_2"),
        ],
        OperationKind.COMMIT_TERMINATION_SIGNAL: [
            TimeoutError("term_submit_timeout_1"),
            OSError("term_submit_oserr_2"),
        ],
    }

    def _ok_payload(request: PortRequest[Any]) -> Any:
        op = request.operation_kind
        if op is OperationKind.VALIDATE_AND_RENEW_REGISTRATION:
            return ValidateAndRenewRegistrationResponsePayload(
                "renew", _MACH, binding.binding_generation, Revision(1), True, None
            )
        if op is OperationKind.PUBLISH_MACHINE_SNAPSHOT:
            return PublishMachineSnapshotResponsePayload(_MACH, Revision(1))
        if op is OperationKind.OBSERVE_SCOPE_STATE:
            sk = getattr(request.payload, "scope_kind", "attempt")
            if sk == "attempt":
                return ObserveScopeStateResponsePayload(
                    scope_kind="attempt",
                    verdict=ProofVerdict.VERIFIED,
                    summary_entries={
                        "attempt_status": "running",
                        "terminate_running": "true",
                        "shared_settled": "false",
                        "observed_at": _NOW_UTC,
                    },
                )
            return ObserveScopeStateResponsePayload(
                scope_kind=sk, verdict=ProofVerdict.VERIFIED, scope_vector_digest=Digest("c" * 64)
            )
        if op is OperationKind.COMMIT_TERMINATION_SIGNAL:
            pl = request.payload
            return CommitTerminationSignalResponsePayload(
                pl.task_id, pl.attempt_id, pl.decision_id, TxDecisionStatus.COMMITTED
            )
        return None

    class _FlakyCancelPort(_RecordingPort):
        def submit(self, request: PortRequest[Any], *, gate_token: Any = None) -> SubmitReceipt:
            op = request.operation_kind
            is_attempt_obs = (
                op is OperationKind.OBSERVE_SCOPE_STATE and getattr(request.payload, "scope_kind", None) == "attempt"
            )
            if (is_attempt_obs or op is OperationKind.COMMIT_TERMINATION_SIGNAL) and failures_remaining.get(op):
                raise failures_remaining[op].pop(0)
            receipt = super().submit(request, gate_token=gate_token)
            self._events_to_emit.append(
                PortEvent(
                    request_id=request.request_id,
                    tx_id=request.tx_id,
                    operation_kind=request.operation_kind,
                    binding_key=request.binding_key,
                    executor_epoch=self._epoch,
                    registry_revision=request.registry_revision,
                    authority_status=AuthorityStatus.CURRENT,
                    effect_status=EffectStatus.COMMITTED,
                    reason=None,
                    payload=_ok_payload(request),
                    worker_slot=0,
                    latency_ms=1.0,
                )
            )
            return receipt

    port = _FlakyCancelPort(record_lock_path=rt["paths"].scheduler_lock)
    lane = LocalCommitLane(rt["capacity"], slow_threshold_s=1.0)
    sync_sink = AgentExecutionSyncSink(
        port,
        binding_resolver=lambda _pid: BindingContext(binding_key, str(shared_dir), reg_snap.revision, True),
    )
    resp_sink = AgentResponsibilitySink(
        rt["capacity"],
        lane,
        owner_instance_id=_INST_1,
        executor_epoch=Epoch(1),
        registry_revision=reg_snap.revision,
    )
    consumed_sync: list[Any] = []
    orig_poll = sync_sink.poll_results

    def _spy_poll(*, max_items: int = 64) -> Any:
        batch = orig_poll(max_items=max_items)
        consumed_sync.extend(batch)
        return batch

    sync_sink.poll_results = _spy_poll  # type: ignore[method-assign]

    now_box = [100.0]

    supervisor = AttemptSupervisor(
        machine_root=rt["paths"].root,
        instance_id=_INST_1,
        capabilities=caps,
        responsibilities=resp_sink,
        sync_sink=sync_sink,
        locks=LockHierarchy(),
        storage=DurableStore(),
        monotonic_fn=lambda: now_box[0],
    )

    def _advance_clock(_now: float) -> None:
        # Advance >1.0s (past 0.5s/1.0s arbiter backoffs) while staying under supervisor's 5.0s observation TTL.
        now_box[0] += 1.2

    # Stub OS signaling and guard os.killpg so pytest's process group can never receive a real signal.
    from qqtools.plugins.qexp.execution import termination as _term

    real_step_signal = _term.step_termination_signal
    signaled: list[tuple[int, int]] = []

    def _safe_step_signal(*args: Any, **kwargs: Any) -> Any:
        kwargs["signal_fn"] = lambda pg, s: (signaled.append((pg, s)), "delivered")[1]
        return real_step_signal(*args, **kwargs)

    real_killpg = os.killpg

    def _guard_killpg(pg: int, sig: int) -> None:
        if sig == 0:
            real_killpg(pg, 0)
            return
        raise AssertionError(f"unexpected real os.killpg({pg}, {sig})")

    with (
        patch("os.killpg", side_effect=_guard_killpg),
        patch("qqtools.plugins.qexp.execution.termination.step_termination_signal", side_effect=_safe_step_signal),
        patch(
            "qqtools.plugins.qexp.agent.reactor.AgentReactor._poll_wait",
            lambda _self, _timeout_s: (time.sleep(0.005), [])[1],
        ),
    ):
        daemon, _ = _make_daemon(
            rt,
            instance_id=_INST_1,
            port=port,
            commit_lane=lane,
            supervisor=supervisor,
            periodic_hooks=(_advance_clock,),
            clock_mono=lambda: now_box[0],
        )
        res = daemon.run(max_ticks=30)

    assert res.admitted is True
    assert failures_remaining[OperationKind.OBSERVE_SCOPE_STATE] == []
    assert failures_remaining[OperationKind.COMMIT_TERMINATION_SIGNAL] == []
    unknown_reasons = {
        r.reason.qualified for r in consumed_sync if r.effect_status is EffectStatus.UNKNOWN and r.reason
    }
    assert {
        "agent:port_submit_contractviolationerror",
        "agent:port_submit_timeouterror",
        "agent:port_submit_oserror",
    } <= unknown_reasons
    assert not sync_sink.inflight_keys()
    assert not supervisor._pending_sync
    rec_after = cap.get_responsibility(acq_id)
    assert rec_after is not None and rec_after.state.value == "TERMINATING"
    decisions = list_termination_decisions(rt["paths"].root, proj_id, attempt_id, storage=DurableStore())
    assert len(decisions) == 1
    assert decisions[0].shared_commitment is SharedCommitmentState.COMMITTED
    assert any(sig == int(signal.SIGTERM) for _, sig in signaled)
