"""Integration tests for ``qexp_v2.machine.external_vram``."""

from __future__ import annotations

import fcntl
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Mapping, Sequence

import pytest

from qqtools.plugins.qexp.kernel import (
    BootId,
    Digest,
    ExternalVramPolicy,
    HostId,
    InstanceId,
    ProcessIdentity,
    Revision,
    RuntimeId,
)
from qqtools.plugins.qexp.machine.capacity import (
    CapacityLedger,
    LeaseOwnerIdentity,
    PreemptibleLease,
    PreemptibleLeaseObservation,
    PreemptibleLeaseSlot,
    PreemptibleStopRecord,
)
from qqtools.plugins.qexp.machine.config import MachineConfigStore
from qqtools.plugins.qexp.machine.external_vram import (
    DEFAULT_EXTERNAL_VRAM_THRESHOLD_MIB,
    DefaultNvmlProvider,
    ExternalVramObserver,
    NvmlGpuSample,
    NvmlProcessMemory,
    rank_candidate_gpus_by_vram_policy,
    verified_preemptible_lease_pids,
)
from qqtools.plugins.qexp.machine.paths import IdleInstanceId, MachinePaths
from qqtools.plugins.qexp.machine.responsibilities import ExternalVramSnapshot
from qqtools.plugins.qexp.storage import (
    ExactProcessStatus,
    ProcessIdentityResult,
    ProcessScope,
    ProcessStatSnapshot,
    atomic_replace_json,
    observe_lock_contention,
    os_env,
    read_only_guard,
)

_RID = RuntimeId("a" * 64)
_OTHER_RID = RuntimeId("b" * 64)
_OWNER_INST = InstanceId("1" * 32)
_IDLE_ID = IdleInstanceId("idle-001")
_DIGEST = Digest("c" * 64)
_TS = "2026-12-21T09:00:00Z"
_GIB_MIB = 1024
_IDLE_VRAM_MIB = 18 * _GIB_MIB
_JUPYTER_VRAM_MIB = 8 * _GIB_MIB
_TOTAL_VRAM_MIB = _IDLE_VRAM_MIB + _JUPYTER_VRAM_MIB
_EXT_PID = 424242


class _FakeNvmlProvider:
    def __init__(
        self,
        samples: Mapping[int, NvmlGpuSample] | None = None,
        *,
        on_sample: object | None = None,
        exc: BaseException | None = None,
    ) -> None:
        self._samples = samples
        self._on_sample = on_sample
        self._exc = exc
        self.calls: list[tuple[int, ...]] = []

    def sample_gpus(self, gpu_ids: Sequence[int]) -> Mapping[int, NvmlGpuSample] | None:
        self.calls.append(tuple(gpu_ids))
        if callable(self._on_sample):
            self._on_sample()
        if self._exc is not None:
            raise self._exc
        return self._samples


def _make_runtime(tmp_path: Path) -> tuple[MachinePaths, MachineConfigStore, CapacityLedger]:
    paths = MachinePaths.resolve(tmp_path / "rt", allow_volatile_for_test=True)
    paths.ensure_layout()
    cfg = MachineConfigStore(paths)
    ledger = CapacityLedger(paths, runtime_id=_RID, runtime_generation=1)
    return paths, cfg, ledger


def _current_scope() -> ProcessScope:
    return os_env.current_process_scope()


def _make_slot(
    *,
    scope: ProcessScope,
    phase: str = "RUNNING",
    pgid: int = 1000,
    pg_ticks: int = 500,
    resolved_gpu_ids: tuple[int, ...] = (3,),
    runtime_id: RuntimeId = _RID,
    runtime_generation: int = 1,
    record_rev: int = 3,
    with_identity: bool = True,
    origin_phase: str = "RUNNING",
    owner_scope: ProcessScope | None = None,
    proc_scope: ProcessScope | None = None,
) -> PreemptibleLeaseSlot:
    o_scope = scope if owner_scope is None else owner_scope
    p_scope = scope if proc_scope is None else proc_scope
    owner = LeaseOwnerIdentity(
        host_id=o_scope.host_id,
        boot_id=BootId(o_scope.boot_id),
        pid_ns=o_scope.pid_ns_inode,
        pid=os.getpid(),
        start_ticks=100,
    )
    proc_id = (
        ProcessIdentity(
            host_id=HostId(p_scope.host_id),
            boot_id=BootId(p_scope.boot_id),
            pid_ns=p_scope.pid_ns_inode,
            wrapper_pid=None,
            wrapper_start_ticks=None,
            process_group_id=pgid,
            process_group_start_ticks=pg_ticks,
        )
        if with_identity
        else None
    )
    stop = (
        PreemptibleStopRecord(
            reason="training_demand",
            requester="agent",
            requested_at=_TS,
            grace_deadline_mono=100.0,
            grace_deadline_boot_id=BootId(scope.boot_id),
            origin_phase=origin_phase,  # type: ignore[arg-type]
        )
        if phase == "STOPPING"
        else None
    )
    lease = PreemptibleLease(
        lease_kind="idle_job",
        idle_instance_id=_IDLE_ID,
        owner_instance_id=_OWNER_INST,
        owner_identity=owner,
        phase=phase,  # type: ignore[arg-type]
        created_at=_TS,
        updated_at=_TS,
        resolved_gpu_ids=resolved_gpu_ids,
        idle_config_revision=Revision(1),
        agent_config_revision=Revision(1),
        gpu_policy_revision=Revision(1),
        gpu_policy_fingerprint=_DIGEST,
        demand_revision_at_prepare=Revision(0),
        handoff_membership_rev=0,
        config_digest=_DIGEST,
        stop_timeout_seconds=10.0,
        process_identity=proc_id,
        command_started_at=_TS if phase == "RUNNING" or (phase == "STOPPING" and origin_phase == "RUNNING") else None,
        command_witness_digest=(
            _DIGEST if phase == "RUNNING" or (phase == "STOPPING" and origin_phase == "RUNNING") else None
        ),
        stop=stop,
    )
    return PreemptibleLeaseSlot(
        schema_version=2,
        runtime_id=runtime_id,
        runtime_generation=runtime_generation,
        record_rev=Revision(record_rev),
        demand_revision=Revision(0),
        lease=lease,
        retry_receipt=None,
    )


def _write_slot(paths: MachinePaths, slot: PreemptibleLeaseSlot) -> None:
    atomic_replace_json(paths.preemptible_lease_file, slot.to_dict(), max_bytes=16_384, mode=0o644)


def _spawn_pg_with_child() -> tuple[subprocess.Popen[bytes], int, int, int, int]:
    """Spawn a real session/PGID leader with one live child in the same PGID."""
    script = "import subprocess, sys, time; c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); print(c.pid, flush=True); time.sleep(60)"
    leader = subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        start_new_session=True,
    )
    assert leader.stdout is not None
    child_pid = int(leader.stdout.readline().decode("ascii").strip())
    leader_stat = os_env.observe_process_identity(leader.pid)
    child_stat = os_env.observe_process_identity(child_pid)
    assert leader_stat.stat is not None and child_stat.stat is not None
    return leader, leader.pid, leader_stat.stat.start_time_ticks, child_pid, child_stat.stat.start_time_ticks


def _terminate_pg(leader: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(leader.pid, 9)
    except ProcessLookupError:
        pass
    leader.wait(timeout=5)


@pytest.mark.parametrize(
    ("phase", "origin_phase"),
    [("ARMED", "RUNNING"), ("RUNNING", "RUNNING"), ("STOPPING", "ARMED"), ("STOPPING", "RUNNING")],
)
def test_colocated_verified_idle_subtracts_only_idle_pids_and_dedups(
    tmp_path: Path,
    phase: str,
    origin_phase: str,
) -> None:
    paths, cfg, ledger = _make_runtime(tmp_path)
    scope = _current_scope()
    leader, l_pid, l_ticks, child_pid, _ = _spawn_pg_with_child()
    try:
        slot = _make_slot(
            scope=scope,
            phase=phase,
            origin_phase=origin_phase,
            pgid=l_pid,
            pg_ticks=l_ticks,
            resolved_gpu_ids=(3,),
        )
        _write_slot(paths, slot)
        # Idle child and external Jupyter both appear in compute and graphics lists.
        samples = {
            0: NvmlGpuSample(0, 0, ()),
            3: NvmlGpuSample(
                3,
                _TOTAL_VRAM_MIB,
                (
                    NvmlProcessMemory(child_pid, _IDLE_VRAM_MIB, "compute"),
                    NvmlProcessMemory(child_pid, _IDLE_VRAM_MIB, "graphics"),
                    NvmlProcessMemory(_EXT_PID, _JUPYTER_VRAM_MIB, "compute"),
                    NvmlProcessMemory(_EXT_PID, _JUPYTER_VRAM_MIB, "graphics"),
                ),
            ),
        }
        provider = _FakeNvmlProvider(samples)
        observer = ExternalVramObserver(paths, cfg, ledger, nvml_provider=provider)
        snap = observer.probe([0, 1, 3], reserved_gpu_ids=[1], runtime_id=_RID)

        assert provider.calls == [(0, 3)]
        assert snap.status == "ok"
        assert snap.accounting_mode == "process_level"
        assert snap.per_gpu_external_mib == {0: 0, 3: _JUPYTER_VRAM_MIB}
        assert snap.excluded_idle_gpu_ids == (3,)
        assert dict(snap.excluded_reasons) == {}
    finally:
        _terminate_pg(leader)


def test_fail_closed_cases_keep_full_external_vram(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths, cfg, ledger = _make_runtime(tmp_path)
    scope = _current_scope()
    leader, l_pid, l_ticks, child_pid, _ = _spawn_pg_with_child()
    try:
        samples = {
            3: NvmlGpuSample(
                3,
                _TOTAL_VRAM_MIB,
                (
                    NvmlProcessMemory(child_pid, _IDLE_VRAM_MIB, "compute"),
                    NvmlProcessMemory(_EXT_PID, _JUPYTER_VRAM_MIB, "compute"),
                ),
            )
        }
        observer = ExternalVramObserver(paths, cfg, ledger, nvml_provider=_FakeNvmlProvider(samples))

        def assert_no_exclusion() -> None:
            snap = observer.probe([3], reserved_gpu_ids=(), runtime_id=_RID)
            assert snap.per_gpu_external_mib == {3: _TOTAL_VRAM_MIB}
            assert snap.excluded_idle_gpu_ids == ()
            assert snap.accounting_mode == "process_level"
            assert snap.status == "ok"

        # 1. Missing preemptible-lease.json
        assert_no_exclusion()

        # 2. PREPARING
        _write_slot(paths, _make_slot(scope=scope, phase="PREPARING", with_identity=False))
        assert_no_exclusion()

        # 3. Identity-less STOPPING
        _write_slot(paths, _make_slot(scope=scope, phase="STOPPING", origin_phase="PREPARING", with_identity=False))
        assert_no_exclusion()

        # 4. Corrupt preemptible-lease.json
        paths.preemptible_lease_file.write_text("{not valid json", encoding="utf-8")
        assert_no_exclusion()

        # 5. runtime_id mismatch
        _write_slot(paths, _make_slot(scope=scope, runtime_id=_OTHER_RID, pgid=l_pid, pg_ticks=l_ticks))
        assert_no_exclusion()

        # 6. Cross-host / cross-boot / cross-pid_ns mismatch
        for bad_scope in (
            ProcessScope("other-host", scope.boot_id, scope.pid_ns_inode),
            ProcessScope(scope.host_id, "00000000-0000-4000-8000-000000000001", scope.pid_ns_inode),
            ProcessScope(scope.host_id, scope.boot_id, scope.pid_ns_inode + 99),
        ):
            _write_slot(
                paths,
                _make_slot(scope=scope, owner_scope=bad_scope, proc_scope=bad_scope, pgid=l_pid, pg_ticks=l_ticks),
            )
            assert_no_exclusion()

        # 7. PID reuse (leader start_time_ticks mismatch)
        _write_slot(paths, _make_slot(scope=scope, pgid=l_pid, pg_ticks=l_ticks + 123))
        assert_no_exclusion()

        # 8. Dead/missing leader with residual live PGID member
        _write_slot(paths, _make_slot(scope=scope, pgid=l_pid, pg_ticks=l_ticks))
        monkeypatch.setattr(
            os_env,
            "observe_exact_process",
            lambda *args, **kwargs: ExactProcessStatus(state="exited_absent"),
        )
        assert_no_exclusion()

        # 9. Zombie leader with residual live PGID member
        zombie = ProcessStatSnapshot(pid=l_pid, state_char="Z", ppid=1, pgrp=l_pid, start_time_ticks=l_ticks)
        monkeypatch.setattr(
            os_env,
            "observe_exact_process",
            lambda *args, **kwargs: ExactProcessStatus(state="exited_zombie", stat=zombie),
        )
        assert_no_exclusion()
    finally:
        _terminate_pg(leader)


def test_mid_probe_generation_change_and_pid_reuse_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths, cfg, ledger = _make_runtime(tmp_path)
    scope = _current_scope()
    leader, l_pid, l_ticks, child_pid, c_ticks = _spawn_pg_with_child()
    try:
        # Case A: lease record_rev changes mid-probe -> empty exclusion
        slot_v1 = _make_slot(scope=scope, pgid=l_pid, pg_ticks=l_ticks, record_rev=3)
        slot_v2 = _make_slot(scope=scope, pgid=l_pid, pg_ticks=l_ticks, record_rev=4)
        _write_slot(paths, slot_v1)

        def mutate_lease() -> None:
            _write_slot(paths, slot_v2)

        samples = {
            3: NvmlGpuSample(
                3,
                _TOTAL_VRAM_MIB,
                (
                    NvmlProcessMemory(child_pid, _IDLE_VRAM_MIB, "compute"),
                    NvmlProcessMemory(_EXT_PID, _JUPYTER_VRAM_MIB, "compute"),
                ),
            )
        }
        observer = ExternalVramObserver(
            paths, cfg, ledger, nvml_provider=_FakeNvmlProvider(samples, on_sample=mutate_lease)
        )
        snap = observer.probe([3], reserved_gpu_ids=(), runtime_id=_RID)
        assert snap.per_gpu_external_mib == {3: _TOTAL_VRAM_MIB}
        assert snap.excluded_idle_gpu_ids == ()

        # Case B: child PID start_time_ticks reused mid-probe -> child not excluded
        _write_slot(paths, slot_v1)
        real_observe = os_env.observe_process_identity
        reused = {"active": False}

        def fake_observe(pid: int) -> ProcessIdentityResult:
            res = real_observe(pid)
            if reused["active"] and pid == child_pid and res.stat is not None:
                return ProcessIdentityResult(
                    state="present",
                    stat=ProcessStatSnapshot(pid, res.stat.state_char, res.stat.ppid, res.stat.pgrp, c_ticks + 999),
                )
            return res

        monkeypatch.setattr(os_env, "observe_process_identity", fake_observe)
        observer_reuse = ExternalVramObserver(
            paths,
            cfg,
            ledger,
            nvml_provider=_FakeNvmlProvider(samples, on_sample=lambda: reused.__setitem__("active", True)),
        )
        snap_reuse = observer_reuse.probe([3], reserved_gpu_ids=(), runtime_id=_RID)
        assert snap_reuse.per_gpu_external_mib == {3: _TOTAL_VRAM_MIB}
        assert snap_reuse.excluded_idle_gpu_ids == ()

        # Case C: matches_bound_generation == False -> fail closed
        bad_obs = PreemptibleLeaseObservation(
            present=True, valid=True, slot=slot_v1, reason=None, matches_bound_generation=False
        )
        monkeypatch.setattr(ledger, "observe_preemptible_lease_readonly", lambda: bad_obs)
        assert verified_preemptible_lease_pids(ledger, runtime_id=_RID).pids == frozenset()
    finally:
        _terminate_pg(leader)


def test_device_fallback_and_unavailable_accounting(tmp_path: Path) -> None:
    paths, cfg, ledger = _make_runtime(tmp_path)
    scope = _current_scope()
    leader, l_pid, l_ticks, child_pid, _ = _spawn_pg_with_child()
    try:
        _write_slot(paths, _make_slot(scope=scope, pgid=l_pid, pg_ticks=l_ticks, resolved_gpu_ids=(3,)))
        samples = {
            0: NvmlGpuSample(0, 4096, None),
            1: NvmlGpuSample(1, 2048, (NvmlProcessMemory(_EXT_PID, None, "compute"),)),
            3: NvmlGpuSample(3, _TOTAL_VRAM_MIB, (NvmlProcessMemory(child_pid, None, "compute"),)),
        }
        observer = ExternalVramObserver(paths, cfg, ledger, nvml_provider=_FakeNvmlProvider(samples))
        snap = observer.probe([0, 1, 3], reserved_gpu_ids=(), runtime_id=_RID)

        assert snap.accounting_mode == "device_fallback"
        assert snap.status == "ok"
        assert snap.per_gpu_external_mib == {0: 4096, 1: 2048, 3: _TOTAL_VRAM_MIB}
        assert dict(snap.excluded_reasons) == {3: "idle_job_device_fallback"}
        assert snap.excluded_idle_gpu_ids == ()

        # Partial reading when one GPU is missing from provider output
        partial_obs = ExternalVramObserver(
            paths,
            cfg,
            ledger,
            nvml_provider=_FakeNvmlProvider({0: NvmlGpuSample(0, 512, (NvmlProcessMemory(_EXT_PID, 512, "compute"),))}),
        )
        partial_snap = partial_obs.probe([0, 3], reserved_gpu_ids=(), runtime_id=_RID)
        assert partial_snap.status == "partial"
        assert partial_snap.per_gpu_external_mib == {0: 512}

        # Unavailable when provider returns None or raises
        for bad_provider in (_FakeNvmlProvider(None), _FakeNvmlProvider(exc=RuntimeError("nvml boom"))):
            unavail = ExternalVramObserver(paths, cfg, ledger, nvml_provider=bad_provider).probe(
                [0, 3], reserved_gpu_ids=(), runtime_id=_RID
            )
            assert unavail.accounting_mode == "unavailable"
            assert unavail.status == "unavailable"
            assert dict(unavail.per_gpu_external_mib) == {}
    finally:
        _terminate_pg(leader)


def test_default_nvml_provider_lazy_degradation_and_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = DefaultNvmlProvider()
    monkeypatch.setitem(sys.modules, "pynvml", None)  # type: ignore[arg-type]
    assert provider.sample_gpus([0]) is None
    assert provider.sample_gpus([]) == {}

    fake_pynvml = types.ModuleType("pynvml")
    shutdown_called = {"count": 0}
    fake_pynvml.NVML_VALUE_NOT_AVAILABLE = 0xFFFFFFFFFFFFFFFF  # type: ignore[attr-defined]
    fake_pynvml.nvmlInit = lambda: None  # type: ignore[attr-defined]
    fake_pynvml.nvmlShutdown = lambda: shutdown_called.__setitem__("count", shutdown_called["count"] + 1)  # type: ignore[attr-defined]
    fake_pynvml.nvmlDeviceGetHandleByIndex = lambda idx: idx  # type: ignore[attr-defined]
    fake_pynvml.nvmlDeviceGetMemoryInfo = lambda idx: types.SimpleNamespace(used=2048 * 1024 * 1024)  # type: ignore[attr-defined]
    fake_pynvml.nvmlDeviceGetComputeRunningProcesses = lambda idx: [  # type: ignore[attr-defined]
        types.SimpleNamespace(pid=111, usedGpuMemory=512 * 1024 * 1024),
        types.SimpleNamespace(pid=222, usedGpuMemory=0xFFFFFFFFFFFFFFFF),
    ]
    fake_pynvml.nvmlDeviceGetGraphicsRunningProcesses = lambda idx: []  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pynvml", fake_pynvml)

    samples = provider.sample_gpus([0])
    assert samples is not None
    assert samples[0].device_used_mib == 2048
    assert samples[0].processes == (
        NvmlProcessMemory(111, 512, "compute"),
        NvmlProcessMemory(222, None, "compute"),
    )
    assert shutdown_called["count"] == 1


def test_rank_candidate_gpus_by_vram_policy() -> None:
    snap = ExternalVramSnapshot(
        per_gpu_external_mib={0: 10_000, 1: 512, 2: 0, 3: 1024},
        accounting_mode="process_level",
        status="ok",
    )
    assert DEFAULT_EXTERNAL_VRAM_THRESHOLD_MIB == 1024
    assert rank_candidate_gpus_by_vram_policy(
        [0, 1, 2, 3], snap, policy=ExternalVramPolicy.PREFER_CLEAN, threshold_mib=1024
    ) == ((2, 1, 3, 0), ())
    assert rank_candidate_gpus_by_vram_policy([0, 1, 2, 3], snap, policy="skip-busy", threshold_mib=1024) == (
        (1, 2),
        (0, 3),
    )
    assert rank_candidate_gpus_by_vram_policy([0, 1, 2, 3], snap, policy="ignore", threshold_mib=1024) == (
        (0, 1, 2, 3),
        (),
    )
    assert rank_candidate_gpus_by_vram_policy([0, 1, 2, 3], snap, policy="skip-busy", threshold_mib=0) == (
        (2,),
        (0, 1, 3),
    )
    unavail = ExternalVramSnapshot({}, "unavailable", status="unavailable")
    assert rank_candidate_gpus_by_vram_policy([3, 1, 0], unavail, policy="skip-busy") == ((3, 1, 0), ())


def test_readonly_guard_and_zero_local_admission_lock(tmp_path: Path) -> None:
    paths, cfg, ledger = _make_runtime(tmp_path)
    scope = _current_scope()
    leader, l_pid, l_ticks, child_pid, _ = _spawn_pg_with_child()
    try:
        _write_slot(paths, _make_slot(scope=scope, pgid=l_pid, pg_ticks=l_ticks, resolved_gpu_ids=(3,)))
        before_files = {p.relative_to(paths.root) for p in paths.root.rglob("*")}
        samples = {
            3: NvmlGpuSample(
                3,
                _TOTAL_VRAM_MIB,
                (
                    NvmlProcessMemory(child_pid, _IDLE_VRAM_MIB, "compute"),
                    NvmlProcessMemory(_EXT_PID, _JUPYTER_VRAM_MIB, "compute"),
                ),
            )
        }
        observer = ExternalVramObserver(paths, cfg, ledger, nvml_provider=_FakeNvmlProvider(samples))
        lock_events: list[object] = []

        # Hold local_admission.lock exclusively externally while running probe under read_only_guard().
        paths.local_admission_lock.touch()
        fd = os.open(paths.local_admission_lock, os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with observe_lock_contention(lock_events.append), read_only_guard("external_vram_test"):
                snap = observer.probe([3], reserved_gpu_ids=(), runtime_id=_RID)
                verified = verified_preemptible_lease_pids(ledger, runtime_id=_RID)
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

        after_files = {p.relative_to(paths.root) for p in paths.root.rglob("*")}
        assert snap.per_gpu_external_mib == {3: _JUPYTER_VRAM_MIB}
        assert verified.has_verified_lease
        assert lock_events == []
        assert after_files - before_files == {Path("locks/local_admission.lock")}
        assert not list(paths.agent_dir.glob("gpu-*.json"))
    finally:
        _terminate_pg(leader)


def test_unknown_runtime_generation_fails_closed_for_vram_subtraction(tmp_path: Path) -> None:
    """P1-4: matches_bound_generation=None must fail closed and subtract zero VRAM."""
    paths = MachinePaths.resolve(tmp_path / "unbound_rt", allow_volatile_for_test=True)
    paths.ensure_layout()
    cfg = MachineConfigStore(paths)
    # Ledger with no runtime_id and no identity.json yields matches_bound_generation=None.
    unbound_ledger = CapacityLedger(paths)
    scope = _current_scope()
    leader, l_pid, l_ticks, child_pid, _ = _spawn_pg_with_child()
    try:
        _write_slot(paths, _make_slot(scope=scope, pgid=l_pid, pg_ticks=l_ticks, resolved_gpu_ids=(3,)))
        obs = unbound_ledger.observe_preemptible_lease_readonly()
        assert obs.present and obs.valid and obs.matches_bound_generation is None

        samples = {
            3: NvmlGpuSample(
                3,
                _TOTAL_VRAM_MIB,
                (
                    NvmlProcessMemory(child_pid, _IDLE_VRAM_MIB, "compute"),
                    NvmlProcessMemory(_EXT_PID, _JUPYTER_VRAM_MIB, "compute"),
                ),
            )
        }
        observer = ExternalVramObserver(paths, cfg, unbound_ledger, nvml_provider=_FakeNvmlProvider(samples))
        snap = observer.probe([3], reserved_gpu_ids=(), runtime_id=_RID)
        assert snap.per_gpu_external_mib == {3: _TOTAL_VRAM_MIB}
        assert snap.excluded_idle_gpu_ids == ()
        assert not verified_preemptible_lease_pids(unbound_ledger, runtime_id=_RID).has_verified_lease
    finally:
        _terminate_pg(leader)
