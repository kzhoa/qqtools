"""Regression tests for Wave-1 capacity, GPU policy, external VRAM, and Idle Job audit fixes."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from qqtools.plugins.qexp.agent.idle_controller import IdleController
from qqtools.plugins.qexp.agent.local_probes import GpuProbeRequest, GpuProbeSlot, GpuProbeSnapshot
from qqtools.plugins.qexp.execution.idle_guardian import main as guardian_main
from qqtools.plugins.qexp.kernel import (
    BootId,
    Epoch,
    GroupName,
    HostId,
    Incarnation,
    InstanceId,
    MachineName,
    PrincipalCapabilities,
    ProjectId,
    Revision,
    RuntimeId,
    TaskId,
)
from qqtools.plugins.qexp.machine import (
    AgentConfig,
    AgentLifecycleStore,
    CapacityLedger,
    ExternalVramObserver,
    GpuDiscovery,
    GpuPolicyRecord,
    GpuPolicyStore,
    GpuReservationContext,
    HandoffFenceSnapshot,
    IdleJobConfig,
    LeaseOwnerIdentity,
    MachineConfigError,
    MachineConfigStore,
    MachineIdentity,
    MachinePaths,
    NvmlGpuSample,
    NvmlProcessMemory,
    PreemptiblePrepareCommitted,
    ProvisionalReserveRequest,
    ReservedProvisional,
    ReserveRejected,
    ResponsibilityTransitionError,
    build_gpu_policy_record,
)
from qqtools.plugins.qexp.storage import canonical_json_digest


def _init_machine_runtime(tmp_path: Path, *, name: str = "node-a") -> tuple[MachinePaths, CapacityLedger, RuntimeId]:
    paths = MachinePaths(tmp_path / "runtime", allow_volatile_for_test=True)
    paths.ensure_layout()
    rid = RuntimeId("a" * 64)
    AgentLifecycleStore(paths).initialize_fresh(
        runtime_id=rid,
        registry_revision=Revision(0),
        now_iso="2026-01-01T00:00:00Z",
    )
    MachineConfigStore(paths).save_config(
        AgentConfig(
            schema_version=2,
            revision=Revision(1),
            machine_name=MachineName(name),
            agent_mode="daemon",
            loop_interval_s=5.0,
            updated_at="2026-01-01T00:00:00Z",
        )
    )
    ledger = CapacityLedger(paths, runtime_id=rid)
    ledger.initialize_preemptible_lease_slot(capabilities=PrincipalCapabilities.MUTATE_CAPACITY)
    ledger.run_cold_start_census()
    return paths, ledger, rid


def _make_owner() -> LeaseOwnerIdentity:
    from qqtools.plugins.qexp.storage import os_env

    return LeaseOwnerIdentity(
        pid=os.getpid(),
        start_ticks=os_env.observe_process_identity(os.getpid()).stat.start_time_ticks,
        boot_id=BootId(os_env.read_boot_id()),
        pid_ns=os_env.read_pid_namespace_inode(),
        host_id=os_env.read_host_machine_id(),
    )


def _make_idle_controller(
    paths: MachinePaths,
    ledger: CapacityLedger,
    rid: RuntimeId,
    *,
    ops: list[object] | None = None,
) -> IdleController:
    owner = _make_owner()
    lane = SimpleNamespace(
        admit_new_work=lambda *a, **kw: (
            (ops.append(kw["op"]) if ops is not None else None) or SimpleNamespace(enqueued=True)
        ),
        continue_existing_work=lambda *a, **kw: (
            (ops.append(kw["op"]) if ops is not None else None) or SimpleNamespace(enqueued=True)
        ),
        drain_results=lambda: (),
    )
    return IdleController(
        paths,
        ledger,
        lane,  # type: ignore[arg-type]
        runtime_id=rid,
        instance_id=InstanceId("1" * 32),
        executor_epoch=Epoch(1),
        registry_revision=Revision(1),
        host_id=HostId(owner.host_id),
        boot_id=owner.boot_id,
        pid_ns=owner.pid_ns,
        pid=owner.pid,
        start_ticks=owner.start_ticks,
        startup_sequence=1,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=1, pending_count=0),
        runtime_generation=1,
        agent_mode="daemon",
        agent_config_revision=Revision(1),
        capabilities=PrincipalCapabilities.MUTATE_CAPACITY,
    )


def _gpu_reserve_req(
    *,
    task_id: str,
    gpu_ids: tuple[int, ...],
    group_name: str | None = "g1",
    gpu_limit_gpus: int | None = None,
    gpu_context: GpuReservationContext | None = None,
) -> ProvisionalReserveRequest:
    return ProvisionalReserveRequest(
        project_id=ProjectId("proj-a"),
        shared_root=Path("/tmp/shared"),
        machine_name=MachineName("node-a"),
        binding_generation=Incarnation("inc-1"),
        task_id=TaskId(task_id),
        group_name=None if group_name is None else GroupName(group_name),
        lane="gpu",
        gpu_ids=gpu_ids,
        cpu_slots=None,
        admission_role="primary",
        admitted_as_borrow=False,
        gpu_limit_gpus=gpu_limit_gpus,
        group_worker_set_epoch=1,
        worker_state_epoch=1,
        expected_registry_revision=Revision(1),
        gpu_context=gpu_context,
    )


# ---------------------------------------------------------------------------
# A1 #6: GPU policy removal enforced under local_admission.lock
# ---------------------------------------------------------------------------


def test_a1_6_gpu_policy_removal_enforced_under_admission_lock(tmp_path: Path) -> None:
    paths, ledger, _ = _init_machine_runtime(tmp_path)
    store = GpuPolicyStore(paths, discover_fn=lambda: GpuDiscovery((0, 1), "available"), env={})

    # Pre-lock discovery sees both GPUs 0 and 1.
    pre_lock_ctx = store.discover_context()

    # Reserve GPU 1 before policy removal: must be preserved after removal.
    res_old = ledger.reserve_provisional(
        _gpu_reserve_req(task_id="000000000001", gpu_ids=(1,), gpu_context=pre_lock_ctx),
        capabilities=PrincipalCapabilities.MUTATE_CAPACITY,
        blocking=True,
    )
    assert isinstance(res_old, ReservedProvisional)

    # Admin removes GPU 1 from policy (only GPU 0 remains visible).
    ledger.set_gpu_policy((0,), mode="explicit", now_iso="2026-01-01T00:01:00Z")

    # Using the stale pre_lock_ctx to reserve GPU 1 must be rejected under lock!
    res_removed = ledger.reserve_provisional(
        _gpu_reserve_req(task_id="000000000002", gpu_ids=(1,), gpu_context=pre_lock_ctx),
        capabilities=PrincipalCapabilities.MUTATE_CAPACITY,
        blocking=True,
    )
    assert isinstance(res_removed, ReserveRejected)
    assert res_removed.reason.code == "gpu_not_visible"

    # Reserving GPU 0 with pre_lock_ctx still succeeds, and old reservation on GPU 1 remains held.
    res_ok = ledger.reserve_provisional(
        _gpu_reserve_req(task_id="000000000003", gpu_ids=(0,), gpu_context=pre_lock_ctx),
        capabilities=PrincipalCapabilities.MUTATE_CAPACITY,
        blocking=True,
    )
    assert isinstance(res_ok, ReservedProvisional)
    assert ledger.observe_readonly().held_gpu_ids == frozenset({0, 1})


# ---------------------------------------------------------------------------
# A1 #8: Per-(project_id, group_name) held GPU limit check
# ---------------------------------------------------------------------------


def test_a1_8_per_project_group_gpu_limit_isolation(tmp_path: Path) -> None:
    _, ledger, _ = _init_machine_runtime(tmp_path)

    # Group A in proj_00000001 reserves GPU 0 with group limit 1.
    r_a1 = ledger.reserve_provisional(
        _gpu_reserve_req(task_id="000000000001", gpu_ids=(0,), group_name="group_a", gpu_limit_gpus=1),
        capabilities=PrincipalCapabilities.MUTATE_CAPACITY,
        blocking=True,
    )
    assert isinstance(r_a1, ReservedProvisional)

    # Group B in the SAME project with group limit 1 must NOT be blocked by Group A.
    r_b1 = ledger.reserve_provisional(
        _gpu_reserve_req(task_id="000000000002", gpu_ids=(1,), group_name="group_b", gpu_limit_gpus=1),
        capabilities=PrincipalCapabilities.MUTATE_CAPACITY,
        blocking=True,
    )
    assert isinstance(r_b1, ReservedProvisional)

    # Group A requesting a second GPU with limit 1 must be rejected.
    r_a2 = ledger.reserve_provisional(
        _gpu_reserve_req(task_id="000000000003", gpu_ids=(2,), group_name="group_a", gpu_limit_gpus=1),
        capabilities=PrincipalCapabilities.MUTATE_CAPACITY,
        blocking=True,
    )
    assert isinstance(r_a2, ReserveRejected)
    assert r_a2.reason.code == "gpu_limit_exceeded"


# ---------------------------------------------------------------------------
# A1 #10: Idle Job CUDA_VISIBLE_DEVICES propagation & policy-removal preemption
# ---------------------------------------------------------------------------


def test_a1_10_idle_guardian_propagates_cuda_visible_devices(tmp_path: Path) -> None:
    inst_dir = tmp_path / "idle-inst"
    inst_dir.mkdir(parents=True)
    out_file = tmp_path / "cuda_env.txt"
    ready_r, ready_w = os.pipe()
    go_r, go_w = os.pipe()
    os.set_inheritable(ready_w, True)
    os.set_inheritable(go_r, True)

    # Send GO immediately after guardian starts waiting.
    os.write(go_w, b"G")
    os.close(go_w)

    rc = guardian_main(
        [
            "--instance-dir",
            str(inst_dir),
            "--working-directory",
            str(inst_dir),
            "--expected-parent-pid",
            str(os.getppid()),
            "--ready-fd",
            str(ready_w),
            "--go-fd",
            str(go_r),
            "--timeout-seconds",
            "5.0",
            "--stop-timeout-seconds",
            "2.0",
            "--cuda-visible-devices",
            "1,3",
            "--",
            sys.executable,
            "-c",
            f"import os; from pathlib import Path; Path({str(out_file)!r}).write_text(os.environ.get('CUDA_VISIBLE_DEVICES', ''))",
        ]
    )
    os.close(ready_r)
    assert rc == 0
    assert out_file.read_text(encoding="utf-8") == "1,3"


def test_a1_10_idle_controller_preempts_when_selected_gpu_leaves_policy(tmp_path: Path) -> None:
    paths, ledger, rid = _init_machine_runtime(tmp_path)
    cfg = IdleJobConfig(
        schema_version=2,
        revision=Revision(1),
        enabled=True,
        command="sleep 30",
        gpu_ids=(-1,),
        idle_delay_seconds=0.0,
        stop_timeout_seconds=2.0,
    )
    MachineConfigStore(paths).set_idle_job_config(cfg)

    store = GpuPolicyStore(paths, discover_fn=lambda: GpuDiscovery((0, 1), "available"), env={})
    ctx1, view1 = store.discover_and_resolve()
    snap1 = GpuProbeSnapshot(
        status="available",
        observed_mono=10.0,
        observed_at="2026-01-01T00:00:00Z",
        visible_gpu_ids=(0, 1),
        draining_gpu_ids=(),
        external_busy_gpu_ids=(),
        idle_excluded_gpu_ids=(),
        external_vram_policy="prefer-clean",
        policy_revision=view1.revision,
        gpu_context=ctx1,
        gpu_view=view1,
    )

    submitted: list[object] = []
    ctrl = _make_idle_controller(paths, ledger, rid, ops=submitted)

    # First tick triggers _try_begin with auto-selected GPU (1,).
    st1 = ctrl.tick(training_signal="quiet", config=cfg, gpu_probe=snap1, now_mono=10.0, now_wall=100.0)
    assert st1.phase == "preparing"
    assert st1.resolved_gpu_ids == (1,)

    # Policy removes GPU 1 (or marks it draining): controller must initiate preemption.
    ledger.set_gpu_policy((0,), mode="explicit", now_iso="2026-01-01T00:01:00Z")
    ctx2, view2 = store.discover_and_resolve()
    snap2 = GpuProbeSnapshot(
        status="available",
        observed_mono=11.0,
        observed_at="2026-01-01T00:01:00Z",
        visible_gpu_ids=(0,),
        draining_gpu_ids=(),
        external_busy_gpu_ids=(),
        idle_excluded_gpu_ids=(),
        external_vram_policy="prefer-clean",
        policy_revision=view2.revision,
        gpu_context=ctx2,
        gpu_view=view2,
    )
    st2 = ctrl.tick(training_signal="quiet", config=cfg, gpu_probe=snap2, now_mono=11.0, now_wall=101.0)
    assert st2.phase == "stopping"
    assert ctrl._run is not None and ctrl._run.stop_reason is not None
    assert ctrl._run.stop_reason.code == "gpu_policy_changed"


# ---------------------------------------------------------------------------
# A1 #11: Default automatic GPU policy allows Idle Job startup
# ---------------------------------------------------------------------------


def test_a1_11_implicit_auto_gpu_policy_allows_idle_job_start(tmp_path: Path) -> None:
    paths, ledger, rid = _init_machine_runtime(tmp_path)
    assert not paths.gpu_policy_file.exists()

    cfg = IdleJobConfig(
        schema_version=2,
        revision=Revision(1),
        enabled=True,
        command="sleep 10",
        gpu_ids=(-1,),
        idle_delay_seconds=0.0,
        stop_timeout_seconds=2.0,
    )
    MachineConfigStore(paths).set_idle_job_config(cfg)

    store = GpuPolicyStore(paths, discover_fn=lambda: GpuDiscovery((0, 1), "available"), env={})
    ctx, view = store.discover_and_resolve()
    assert view.revision is None
    assert view.policy_fingerprint is None

    snap = GpuProbeSnapshot(
        status="available",
        observed_mono=10.0,
        observed_at="2026-01-01T00:00:00Z",
        visible_gpu_ids=(0, 1),
        draining_gpu_ids=(),
        external_busy_gpu_ids=(),
        idle_excluded_gpu_ids=(),
        external_vram_policy="prefer-clean",
        policy_revision=view.revision,
        gpu_context=ctx,
        gpu_view=view,
    )

    ops: list[object] = []
    ctrl = _make_idle_controller(paths, ledger, rid, ops=ops)

    st = ctrl.tick(training_signal="quiet", config=cfg, gpu_probe=snap, now_mono=10.0, now_wall=100.0)
    assert st.phase == "preparing"
    assert len(ops) == 1
    outcome = ops[0].fn(ledger)  # type: ignore[attr-defined]
    assert isinstance(outcome, PreemptiblePrepareCommitted)


# ---------------------------------------------------------------------------
# A1 #12: Expired Idle Job retry deadlines cleared before branch dispatch
# ---------------------------------------------------------------------------


def test_a1_12_expired_retry_deadline_cleared_when_disabled_or_busy(tmp_path: Path) -> None:
    paths, ledger, rid = _init_machine_runtime(tmp_path)
    ctrl = _make_idle_controller(paths, ledger, rid)

    # Set retry deadline at 20.0; before expiry it stays set.
    ctrl._retry_mono = 20.0
    ctrl._retry_utc = "2026-01-01T00:00:20Z"
    st_before = ctrl.tick(training_signal="busy", config=None, gpu_probe=None, now_mono=19.0, now_wall=19.0)
    assert st_before.next_retry_mono == 20.0

    # Once expired, even with config=None (disabled) or busy demand, it must be cleared.
    st_expired = ctrl.tick(training_signal="busy", config=None, gpu_probe=None, now_mono=20.0, now_wall=20.0)
    assert st_expired.next_retry_mono is None
    assert st_expired.next_retry_at_utc is None


# ---------------------------------------------------------------------------
# A1 #17: External VRAM policy & threshold persistence + probes + ctl
# ---------------------------------------------------------------------------


def test_a1_17_external_vram_config_roundtrip_and_probe(tmp_path: Path) -> None:
    paths, ledger, rid = _init_machine_runtime(tmp_path)

    # Backward-compatible 6-key AgentConfig.from_dict defaults.
    legacy = AgentConfig.from_dict(
        {
            "schema_version": 2,
            "revision": 1,
            "machine_name": "node-a",
            "agent_mode": "daemon",
            "loop_interval_s": 5.0,
            "updated_at": "2026-01-01T00:00:00Z",
        }
    )
    assert legacy.external_vram_policy == "prefer-clean"
    assert legacy.external_vram_threshold_mib == 1024

    # Invalid policy or non-positive threshold rejected.
    with pytest.raises(MachineConfigError) as exc_pol:
        AgentConfig(2, Revision(1), MachineName("node-a"), "daemon", external_vram_policy="invalid")  # type: ignore[arg-type]
    assert exc_pol.value.code == "invalid_external_vram_policy"

    with pytest.raises(MachineConfigError) as exc_thr:
        AgentConfig(2, Revision(1), MachineName("node-a"), "daemon", external_vram_threshold_mib=0)
    assert exc_thr.value.code == "invalid_external_vram_threshold_mib"

    # machine_ctl roundtrip
    from qqtools.plugins.qexp.app.commands import machine_ctl
    from qqtools.plugins.qexp.app.commands.models import OperationalError

    res = machine_ctl.set_agent_config(
        paths.root,
        external_vram_policy="skip-busy",
        external_vram_threshold_mib=2048,
        allow_volatile_for_test=True,
    )
    assert res.changed is True
    assert res.new_value["external_vram_policy"] == "skip-busy"
    assert res.new_value["external_vram_threshold_mib"] == 2048
    loaded = machine_ctl.show_agent_config(paths.root, allow_volatile_for_test=True)
    assert loaded is not None
    assert loaded.external_vram_policy == "skip-busy"
    assert loaded.external_vram_threshold_mib == 2048

    with pytest.raises(OperationalError):
        machine_ctl.set_agent_config(paths.root, external_vram_threshold_mib=0, allow_volatile_for_test=True)

    # GpuProbeSlot honors passed policy and threshold.
    nvml = SimpleNamespace(
        sample_gpus=lambda gpu_ids: {
            0: NvmlGpuSample(0, 1500, (NvmlProcessMemory(99999, 1500, "compute"),)),
            1: NvmlGpuSample(1, 2500, (NvmlProcessMemory(99998, 2500, "compute"),)),
        }
    )
    observer = ExternalVramObserver(paths, MachineConfigStore(paths), ledger, nvml_provider=nvml)
    store = GpuPolicyStore(paths, discover_fn=lambda: GpuDiscovery((0, 1), "available"), env={})
    slot = GpuProbeSlot(store, observer)
    try:
        assert slot.submit(
            GpuProbeRequest(
                runtime_id=rid,
                external_vram_policy="skip-busy",
                external_vram_threshold_mib=2048,
            )
        )
        snap = None
        for _ in range(50):
            snap = slot.drain_latest(now_mono=time.monotonic(), max_age_s=60.0)
            if snap is not None:
                break
            time.sleep(0.01)
        assert snap is not None
        assert snap.external_vram_policy == "skip-busy"
        assert snap.external_vram_threshold_mib == 2048
        assert snap.external_busy_gpu_ids == (1,)
    finally:
        slot.close()


# ---------------------------------------------------------------------------
# A1 #20: CPU lane capacity reduction below held slots rejected
# ---------------------------------------------------------------------------


def test_a1_20_cpu_capacity_reduction_below_held_rejected(tmp_path: Path) -> None:
    _, ledger, _ = _init_machine_runtime(tmp_path)
    ledger.set_cpu_lane_capacity(4)
    res = ledger.reserve_provisional(
        ProvisionalReserveRequest(
            project_id=ProjectId("proj-a"),
            shared_root=Path("/tmp/shared"),
            machine_name=MachineName("node-a"),
            binding_generation=Incarnation("inc-1"),
            task_id=TaskId("000000000010"),
            group_name=None,
            lane="cpu",
            gpu_ids=None,
            cpu_slots=2,
            admission_role="primary",
            admitted_as_borrow=False,
            gpu_limit_gpus=None,
            group_worker_set_epoch=None,
            worker_state_epoch=None,
            expected_registry_revision=Revision(1),
        ),
        capabilities=PrincipalCapabilities.MUTATE_CAPACITY,
        blocking=True,
    )
    assert isinstance(res, ReservedProvisional)

    with pytest.raises(ResponsibilityTransitionError) as exc_info:
        ledger.set_cpu_lane_capacity(1)
    assert exc_info.value.code == "cpu_capacity_below_held"

    updated = ledger.set_cpu_lane_capacity(2)
    assert updated.capacity == 2


# ---------------------------------------------------------------------------
# A2 #6 & A2 #29: machine_ctl UNSET contract & Idle Job human view
# ---------------------------------------------------------------------------


def test_a2_6_and_a2_29_idle_job_working_dir_unset_and_view_rendering(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.app.cli.output.registry import RenderContext
    from qqtools.plugins.qexp.app.cli.output.views_health import render_idle_job
    from qqtools.plugins.qexp.app.commands import machine_ctl
    from qqtools.plugins.qexp.app.commands.models import UNSET

    paths, _, _ = _init_machine_runtime(tmp_path)
    machine_ctl.set_idle_job_config(
        paths.root,
        enabled=True,
        command="python idle.py",
        working_directory="/work/idle",
        stop_timeout_seconds=15.0,
        allow_volatile_for_test=True,
    )

    # Updating idle_delay_seconds with working_directory=UNSET preserves /work/idle.
    r2 = machine_ctl.set_idle_job_config(
        paths.root,
        idle_delay_seconds=300,
        working_directory=UNSET,
        allow_volatile_for_test=True,
    )
    assert r2.new_value["working_directory"] == "/work/idle"

    # Passing working_directory=None explicitly clears it.
    r3 = machine_ctl.set_idle_job_config(
        paths.root,
        working_directory=None,
        allow_volatile_for_test=True,
    )
    assert r3.new_value["working_directory"] is None

    # A2 #29: render_idle_job renders string command and stop_timeout_seconds (with stop_grace_seconds fallback).
    ctx = RenderContext(terminal_width=100, color=False, unicode=False)
    rendered = render_idle_job(
        {
            "config": {
                "enabled": True,
                "command": "python idle.py",
                "gpu_ids": [0, 1],
                "idle_delay_seconds": 300,
                "stop_timeout_seconds": 15.0,
                "working_directory": "/work/idle",
            }
        },
        ctx,
    )
    assert "python idle.py" in rendered
    assert "15.0" in rendered

    rendered_fallback = render_idle_job(
        {"config": {"enabled": True, "command": ["echo", "hi"], "stop_grace_seconds": 9.0}},
        ctx,
    )
    assert "echo hi" in rendered_fallback
    assert "9.0" in rendered_fallback
