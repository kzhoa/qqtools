"""Real ``idle_guardian`` subprocess integration tests for ``qexp_v2.agent.idle_controller``."""

from __future__ import annotations

import os
import select
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

from qqtools.plugins.qexp.agent.idle_controller import IDLE_LOG_RETENTION_LIMIT, IdleController
from qqtools.plugins.qexp.agent.local_lanes import LocalCommitCompletion, LocalCommitLane, TelemetryWriter
from qqtools.plugins.qexp.agent.local_probes import GpuProbeSnapshot
from qqtools.plugins.qexp.agent.state import IdleCommitKey, LocalCommitKind
from qqtools.plugins.qexp.execution import (
    IDLE_EXIT_RECEIPT_MAX_BYTES,
    IdleExitReceipt,
    ProbeVerdict,
    probe_process_group,
)
from qqtools.plugins.qexp.kernel import (
    BootId,
    Digest,
    Epoch,
    HostId,
    InstanceId,
    MachineName,
    OperationId,
    PrincipalCapabilities,
    ProcessIdentity,
    Revision,
    RuntimeId,
    format_utc_seconds,
)
from qqtools.plugins.qexp.machine import (
    AgentConfig,
    AgentLifecycleStore,
    CapacityLedger,
    GpuPolicyRecord,
    GpuPolicyStore,
    GpuPolicyView,
    HandoffFenceSnapshot,
    IdleInstanceId,
    IdleJobConfig,
    LeaseOwnerIdentity,
    LocalConfigLockRank,
    MachineConfigStore,
    MachineIdentity,
    MachinePaths,
    PreemptibleLease,
    PreemptibleLeaseObservation,
    PreemptibleLeaseSlot,
    PreemptiblePrepareCommitted,
    compute_gpu_policy_fingerprint,
    read_idle_job_status_readonly,
)
from qqtools.plugins.qexp.storage import LockHierarchy, LockKey, atomic_replace_json, canonical_json_digest, os_env

_CAPS = PrincipalCapabilities.MUTATE_CAPACITY
_MACHINE = MachineName("m1")
_INSTANCE_ID = InstanceId("1" * 32)
_INSTANCE_ID_2 = InstanceId("2" * 32)


@dataclass
class _Harness:
    paths: MachinePaths
    runtime_id: RuntimeId
    host_id: HostId
    boot_id: BootId
    pid_ns: int
    pid: int
    start_ticks: int
    ledger: CapacityLedger
    lane: LocalCommitLane
    writer: TelemetryWriter
    gpu_probe: GpuProbeSnapshot
    config_store: MachineConfigStore
    agent_cfg: AgentConfig
    controller: IdleController
    seen_seqs: list[int]

    def drain_and_tick(
        self,
        *,
        training_signal: str = "quiet",
        config: IdleJobConfig | None = None,
        now_mono: float | None = None,
        now_wall: float | None = None,
        demand_detail: dict[str, object] | None = None,
        admission_allowed: bool = True,
    ):
        for comp in self.lane.drain_completions():
            self.controller.ingest_completion(comp)
        st = self.controller.tick(
            training_signal=training_signal,  # type: ignore[arg-type]
            config=config,
            gpu_probe=self.gpu_probe,
            agent_config_revision=self.agent_cfg.revision,
            agent_mode=self.agent_cfg.agent_mode,
            demand_detail=demand_detail,
            admission_allowed=admission_allowed,
            now_mono=now_mono,
            now_wall=now_wall,
        )
        if st.last_status_seq and (not self.seen_seqs or self.seen_seqs[-1] != st.last_status_seq):
            self.seen_seqs.append(st.last_status_seq)
        return st

    def wait_until(
        self,
        predicate: Callable[[object], bool],
        *,
        config: IdleJobConfig | None,
        training_signal: str = "quiet",
        timeout_s: float = 10.0,
        now_mono: float | None = None,
    ):
        deadline = time.monotonic() + timeout_s
        last = None
        while time.monotonic() < deadline:
            last = self.drain_and_tick(
                training_signal=training_signal,
                config=config,
                now_mono=now_mono,
            )
            if predicate(last):
                return last
            time.sleep(0.02)
        raise AssertionError(f"timed out after {timeout_s}s; last_state={last!r}")

    def close(self) -> None:
        self.controller.close()
        self.lane.stop(join_timeout_s=1.0)
        self.writer.close(timeout_s=1.0)


def _build_harness(
    tmp_path: Path,
    *,
    startup_sequence: int = 1,
    backoff_base_s: float = 5.0,
    go_permit_ttl_s: float = 10.0,
    clock_mono: Callable[[], float] = time.monotonic,
) -> _Harness:
    paths = MachinePaths.resolve(tmp_path / "machine", allow_volatile_for_test=True)
    paths.ensure_layout()
    ident = MachineIdentity(paths)
    record = ident.load_or_initialize()
    runtime_id = record.runtime_id
    scope = os_env.current_process_scope()
    obs = os_env.observe_process_identity(os.getpid())
    assert obs.stat is not None
    host_id, boot_id, pid_ns = HostId(scope.host_id), BootId(scope.boot_id), scope.pid_ns_inode
    pid, start_ticks = os.getpid(), obs.stat.start_time_ticks

    lifecycle = AgentLifecycleStore(paths)
    lifecycle.initialize_fresh(
        runtime_id=runtime_id,
        registry_revision=Revision(0),
        now_iso=format_utc_seconds(datetime.now(timezone.utc)),
    )
    cfg_store = MachineConfigStore(paths)
    agent_cfg = cfg_store.save_config(
        AgentConfig(
            schema_version=2,
            revision=Revision(1),
            machine_name=_MACHINE,
            agent_mode="daemon",
            loop_interval_s=5.0,
            updated_at=format_utc_seconds(datetime.now(timezone.utc)),
        ),
        expected_revision=None,
    )
    assert isinstance(agent_cfg, AgentConfig)
    gpu_rec = GpuPolicyRecord(
        schema_version=2,
        revision=Revision(1),
        mode="explicit",
        configured_gpu_ids=(0,),
        updated_at=format_utc_seconds(datetime.now(timezone.utc)),
    )
    atomic_replace_json(paths.gpu_policy_file, gpu_rec.to_dict(), max_bytes=65_536, mode=0o644)
    gpu_fp = compute_gpu_policy_fingerprint(gpu_rec)
    gpu_view = GpuPolicyView(
        mode="explicit",
        revision=Revision(1),
        source="persisted",
        policy_fingerprint=gpu_fp,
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
    gpu_probe = GpuProbeSnapshot(
        status="available",
        observed_mono=time.monotonic(),
        observed_at=format_utc_seconds(datetime.now(timezone.utc)),
        visible_gpu_ids=(0,),
        draining_gpu_ids=(),
        external_busy_gpu_ids=(),
        idle_excluded_gpu_ids=(),
        external_vram_policy="prefer-clean",
        policy_revision=Revision(1),
        gpu_view=gpu_view,
    )
    _ = GpuPolicyStore(paths)
    ledger = CapacityLedger(paths, runtime_id=runtime_id, runtime_generation=1)
    ledger.initialize_preemptible_lease_slot(runtime_generation=1, capabilities=_CAPS, blocking=True)
    ledger.run_cold_start_census(blocking=True)

    lane = LocalCommitLane(ledger, slow_threshold_s=5.0)
    writer = TelemetryWriter(paths)
    controller = IdleController(
        paths,
        ledger,
        lane,
        runtime_id=runtime_id,
        instance_id=_INSTANCE_ID,
        executor_epoch=Epoch(1),
        registry_revision=Revision(1),
        host_id=host_id,
        boot_id=boot_id,
        pid_ns=pid_ns,
        pid=pid,
        start_ticks=start_ticks,
        startup_sequence=startup_sequence,
        agent_mode="daemon",
        agent_config_revision=agent_cfg.revision,
        capabilities=_CAPS,
        handoff_check=lambda: HandoffFenceSnapshot(pending_count=0, membership_rev=0),
        telemetry_writer=writer,
        go_permit_ttl_s=go_permit_ttl_s,
        backoff_base_s=backoff_base_s,
        clock_mono=clock_mono,
    )
    return _Harness(
        paths=paths,
        runtime_id=runtime_id,
        host_id=host_id,
        boot_id=boot_id,
        pid_ns=pid_ns,
        pid=pid,
        start_ticks=start_ticks,
        ledger=ledger,
        lane=lane,
        writer=writer,
        gpu_probe=gpu_probe,
        config_store=cfg_store,
        agent_cfg=agent_cfg,
        controller=controller,
        seen_seqs=[],
    )


def _persist_idle_config(h: _Harness, cmd: str, *, delay: int = 0, stop_timeout: int = 2) -> IdleJobConfig:
    cfg = IdleJobConfig(
        schema_version=2,
        revision=Revision(1),
        enabled=True,
        command=cmd,
        gpu_ids=(0,),
        idle_delay_seconds=delay,
        stop_timeout_seconds=stop_timeout,
    )
    saved = h.config_store.set_idle_job_config(cfg, expected_revision=None)
    assert isinstance(saved, IdleJobConfig)
    return saved


def _wait_status_file(paths: MachinePaths, pred: Callable[[object], bool], *, timeout_s: float = 3.0):
    deadline = time.monotonic() + timeout_s
    last = None
    while time.monotonic() < deadline:
        obs = read_idle_job_status_readonly(paths, agent_instance_id=_INSTANCE_ID)
        last = obs
        if obs.present and obs.valid and pred(obs):
            return obs
        time.sleep(0.02)
    raise AssertionError(f"status.json condition not met; last={last!r}")


def _wait_file_exists(path: Path, *, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.exists():
            return
        time.sleep(0.02)
    raise AssertionError(f"file did not appear: {path}")


def test_quiescence_reset_running_witness_and_training_preemption(tmp_path: Path) -> None:
    h = _build_harness(tmp_path)
    sentinel = tmp_path / "idle-ran"
    cmd = f"{sys.executable} -c \"from pathlib import Path; import time; Path({str(sentinel)!r}).write_text('ok'); time.sleep(60)\""
    cfg = _persist_idle_config(h, cmd, delay=5, stop_timeout=2)
    try:
        t0 = 100.0
        st = h.drain_and_tick(training_signal="quiet", config=cfg, now_mono=t0)
        assert st.phase == "waiting" and st.reason == "idle_delay"
        st = h.drain_and_tick(training_signal="quiet", config=cfg, now_mono=t0 + 3.0)
        assert st.phase == "waiting" and st.idle_elapsed_seconds == pytest.approx(3.0)

        # Demand interrupts countdown and records last_reset continuity.
        st = h.drain_and_tick(training_signal="busy", config=cfg, now_mono=t0 + 3.5)
        assert st.phase == "waiting" and st.reason == "busy" and st.idle_since_mono is None

        # Fresh countdown reaches delay and launches real idle_guardian -> ARMED -> RUNNING.
        h.drain_and_tick(training_signal="quiet", config=cfg, now_mono=t0 + 4.0)
        st = h.drain_and_tick(training_signal="quiet", config=cfg, now_mono=t0 + 8.9)
        assert st.phase == "waiting" and st.reason == "idle_delay"

        st = h.wait_until(lambda s: s.phase == "running", config=cfg, now_mono=t0 + 9.0)
        assert st.idle_instance_id is not None
        assert st.command_started_at is not None
        assert st.active_process_identity is not None
        _wait_file_exists(sentinel)
        assert sentinel.read_text() == "ok"

        obs = h.ledger.observe_preemptible_lease_readonly()
        assert obs.valid and obs.slot is not None and obs.slot.lease is not None
        assert obs.slot.lease.phase == "RUNNING"
        assert obs.slot.lease.command_witness_digest is not None
        pi = obs.slot.lease.process_identity
        assert pi is not None

        # Training demand preempts immediately -> SIGTERM -> PGID ABSENT -> v2 receipt release.
        st = h.wait_until(
            lambda s: not h.controller.has_active_lease(),
            config=cfg,
            training_signal="busy",
            now_mono=t0 + 10.0,
        )
        assert st.failure_count == 0
        assert st.next_retry_mono is None
        assert probe_process_group(pi).verdict is ProbeVerdict.ABSENT

        released = h.ledger.observe_preemptible_lease_readonly()
        assert released.valid and released.slot is not None
        assert released.slot.lease is None
        assert released.slot.retry_receipt is not None
        assert released.slot.retry_receipt.failure_count == 0
        assert released.slot.retry_receipt.next_retry_at is None
        assert list(h.paths.diagnostics_dir.iterdir()) == []

        status_obs = _wait_status_file(
            h.paths,
            lambda o: (
                o.interval_detail is not None
                and o.interval_detail.get("last_reset") is not None
                and o.interval_detail.get("last_stop") is not None
            ),
        )
        assert status_obs.sample_seq == h.seen_seqs[-1]
    finally:
        h.close()


def test_revocation_before_go_creates_no_sentinel_and_releases_unstarted_sealed(tmp_path: Path) -> None:
    h = _build_harness(tmp_path)
    sentinel = tmp_path / "must-not-exist"
    cmd = f"{sys.executable} -c \"from pathlib import Path; Path({str(sentinel)!r}).write_text('boom')\""
    cfg = _persist_idle_config(h, cmd, delay=0, stop_timeout=2)
    locks = LockHierarchy()
    cfg_key = LockKey("local", int(LocalConfigLockRank.CONFIG), h.paths.config_lock)
    try:
        # Step to spawning (begin committed, guardian spawned).
        st = h.wait_until(lambda s: s.phase == "spawning", config=cfg, now_mono=100.0)
        assert st.idle_instance_id is not None

        # Hold Rank 20 CONFIG lock while guardian finishes ready so activate yields BusyLockYield.
        with locks.exclusive(cfg_key, blocking=True, create=True) as acq:
            assert acq.acquired
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                st = h.drain_and_tick(training_signal="quiet", config=cfg, now_mono=100.0)
                if st.reason == "awaiting_go_commit":
                    break
                time.sleep(0.01)
            assert st.reason == "awaiting_go_commit"
            # Revoke before b"G" ever writes.
            h.controller.request_preemption("agent:training_demand", now_mono=100.1)

        st = h.wait_until(
            lambda s: not h.controller.has_active_lease(),
            config=cfg,
            training_signal="busy",
            now_mono=100.2,
        )
        assert not sentinel.exists()
        obs = h.ledger.observe_preemptible_lease_readonly()
        assert obs.valid and obs.slot is not None and obs.slot.lease is None
        assert obs.slot.retry_receipt is not None
        assert obs.slot.retry_receipt.outcome == "unstarted_sealed"
        assert obs.slot.retry_receipt.exit_code is None
        assert obs.slot.retry_receipt.terminal_receipt_digest is not None
        assert st.failure_count == 0
    finally:
        h.close()


def test_nonzero_exit_consumes_receipt_and_enforces_retry_backoff(tmp_path: Path) -> None:
    h = _build_harness(tmp_path, backoff_base_s=10.0)
    cmd = f'{sys.executable} -c "import sys; sys.exit(7)"'
    cfg = _persist_idle_config(h, cmd, delay=0, stop_timeout=2)
    try:
        st = h.wait_until(
            lambda s: s.phase == "backoff" and not h.controller.has_active_lease(),
            config=cfg,
            training_signal="quiet",
            now_mono=100.0,
        )
        assert st.failure_count == 1
        assert st.last_exit_reason == "exit_code_7"
        assert st.next_retry_mono == pytest.approx(110.0)
        assert st.next_retry_at_utc is not None

        obs = h.ledger.observe_preemptible_lease_readonly()
        assert obs.valid and obs.slot is not None and obs.slot.lease is None
        assert obs.slot.retry_receipt is not None
        assert obs.slot.retry_receipt.outcome == "failed"
        assert obs.slot.retry_receipt.exit_code == 7
        assert obs.slot.retry_receipt.failure_count == 1
        assert obs.slot.retry_receipt.next_retry_at is not None

        # Backoff suppresses relaunch before deadline.
        st = h.drain_and_tick(training_signal="quiet", config=cfg, now_mono=105.0)
        assert st.phase == "backoff" and not h.controller.has_active_lease()

        # Once deadline passes, controller exits backoff and launches again.
        st = h.drain_and_tick(training_signal="quiet", config=cfg, now_mono=110.5)
        assert st.phase in ("preparing", "spawning") and h.controller.has_active_lease()
    finally:
        h.close()


@pytest.mark.parametrize("mode", ["live", "exited"])
def test_cold_start_crash_takeover(tmp_path: Path, mode: str) -> None:
    h = _build_harness(tmp_path)
    idle_id = IdleInstanceId(f"idle-takeover-{mode}")
    inst_dir = h.paths.idle_job_instance_dir(idle_id)
    inst_dir.mkdir(parents=True, exist_ok=True)
    cfg = _persist_idle_config(h, f'{sys.executable} -c "import time; time.sleep(60)"', delay=0, stop_timeout=2)
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        obs_pi = os_env.observe_process_identity(proc.pid)
        assert obs_pi.stat is not None
        pi = ProcessIdentity(
            h.host_id,
            h.boot_id,
            h.pid_ns,
            None,
            None,
            proc.pid,
            obs_pi.stat.start_time_ticks,
        )
        now_utc = format_utc_seconds(datetime.now(timezone.utc))
        if mode == "exited":
            proc.send_signal(signal.SIGTERM)
            proc.wait(timeout=5.0)
            rcpt = IdleExitReceipt(True, 0, None, "command_exited", now_utc, now_utc)
            atomic_replace_json(
                h.paths.idle_job_exit_receipt_file(idle_id),
                rcpt.to_dict(),
                max_bytes=IDLE_EXIT_RECEIPT_MAX_BYTES,
                mode=0o644,
            )

        owner = LeaseOwnerIdentity(h.host_id.value, h.boot_id, h.pid_ns, 999_999, 1)
        witness = Digest(canonical_json_digest({"kind": "command_started", "started_at": now_utc}))
        lease = PreemptibleLease(
            lease_kind="idle_job",
            idle_instance_id=idle_id,
            owner_instance_id=_INSTANCE_ID_2,
            owner_identity=owner,
            phase="RUNNING",
            created_at=now_utc,
            updated_at=now_utc,
            resolved_gpu_ids=(0,),
            idle_config_revision=cfg.revision,
            agent_config_revision=h.agent_cfg.revision,
            gpu_policy_revision=Revision(1),
            gpu_policy_fingerprint=h.gpu_probe.gpu_view.policy_fingerprint,  # type: ignore[union-attr]
            demand_revision_at_prepare=Revision(0),
            handoff_membership_rev=0,
            config_digest=cfg.config_digest,
            stop_timeout_seconds=2.0,
            process_identity=pi,
            command_started_at=now_utc,
            command_witness_digest=witness,
        )
        slot = PreemptibleLeaseSlot(2, h.runtime_id, 1, Revision(4), Revision(1), lease, None)
        atomic_replace_json(h.paths.preemptible_lease_file, slot.to_dict(), max_bytes=16_384, mode=0o644)

        first = h.drain_and_tick(training_signal="quiet", config=cfg, now_mono=100.0)
        assert first.adopted_on_cold_start is True
        assert first.idle_instance_id == idle_id
        assert first.phase == "stopping"

        h.wait_until(
            lambda _s: (
                (o := h.ledger.observe_preemptible_lease_readonly()).slot is not None
                and o.slot.lease is None
                and o.slot.retry_receipt is not None
            ),
            config=cfg,
            training_signal="busy",
            now_mono=100.1,
        )
        if mode == "live":
            proc.wait(timeout=5.0)
        assert probe_process_group(pi).verdict is ProbeVerdict.ABSENT

        released = h.ledger.observe_preemptible_lease_readonly()
        assert released.valid and released.slot is not None and released.slot.lease is None
        assert released.slot.retry_receipt is not None
        assert released.slot.retry_receipt.idle_instance_id == idle_id
        if mode == "exited":
            assert released.slot.retry_receipt.outcome == "succeeded"
            assert released.slot.retry_receipt.exit_code == 0
        else:
            assert released.slot.retry_receipt.outcome == "unknown"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)
        h.close()


def test_instance_dir_retention_keeps_five_newest_and_protects_active(tmp_path: Path) -> None:
    h = _build_harness(tmp_path)
    cfg = _persist_idle_config(h, f'{sys.executable} -c "import time; time.sleep(60)"', delay=0, stop_timeout=2)
    try:
        base_ts = 1_700_000_000.0
        completed_dirs: list[Path] = []
        for idx in range(7):
            d = h.paths.idle_job_instance_dir(IdleInstanceId(f"idle-old-{idx}"))
            d.mkdir(parents=True, exist_ok=True)
            (d / "command.log").write_text(f"log-{idx}")
            os.utime(d, (base_ts + idx * 10, base_ts + idx * 10))
            completed_dirs.append(d)

        # Create a symlink that must be ignored and leave its target intact.
        outside = tmp_path / "outside-target"
        outside.mkdir()
        (outside / "keep.txt").write_text("safe")
        (h.paths.idle_job_instances_dir / "idle-symlink").symlink_to(outside)

        # Drive a real active instance and age its dir mtime to oldest so protection is proven.
        st = h.wait_until(lambda s: s.phase == "running", config=cfg, now_mono=100.0)
        assert st.idle_instance_id is not None
        active_dir = h.paths.idle_job_instance_dir(st.idle_instance_id)
        os.utime(active_dir, (base_ts - 100, base_ts - 100))

        removed = h.controller.prune_completed_instance_dirs()
        assert len(removed) == 7 - IDLE_LOG_RETENTION_LIMIT
        assert set(removed) == {"idle-old-0", "idle-old-1"}
        for idx in range(2, 7):
            assert completed_dirs[idx].exists()
        assert active_dir.exists()
        assert (outside / "keep.txt").read_text() == "safe"

        h.wait_until(lambda s: not h.controller.has_active_lease(), config=cfg, training_signal="busy", now_mono=101.0)
    finally:
        h.close()


def test_monotonic_idle_status_across_restart_and_diagnostics_invariant(tmp_path: Path) -> None:
    h1 = _build_harness(tmp_path, startup_sequence=1)
    cfg = _persist_idle_config(h1, f'{sys.executable} -c "import time; time.sleep(60)"', delay=0, stop_timeout=2)
    try:
        h1.drain_and_tick(
            training_signal="unknown",
            config=cfg,
            demand_detail={"code": "dispatch_cycle_incomplete", "project_count": 0, "projects": []},
            now_mono=100.0,
        )
        h1.wait_until(lambda s: s.phase == "running", config=cfg, now_mono=101.0)
        h1.wait_until(
            lambda s: not h1.controller.has_active_lease(), config=cfg, training_signal="busy", now_mono=102.0
        )
        assert len(h1.seen_seqs) >= 3
        assert h1.seen_seqs == sorted(set(h1.seen_seqs))
        obs1 = _wait_status_file(h1.paths, lambda o: o.sample_seq == h1.seen_seqs[-1])
        assert obs1.startup_sequence == 1
        assert list(h1.paths.diagnostics_dir.iterdir()) == []
        first_max = obs1.sample_seq
        assert first_max is not None
    finally:
        h1.close()

    # Restart with startup_sequence=2; status_seq must jump strictly above prior sequence.
    lane2 = LocalCommitLane(h1.ledger, slow_threshold_s=5.0)
    writer2 = TelemetryWriter(h1.paths)
    ctrl2 = IdleController(
        h1.paths,
        h1.ledger,
        lane2,
        runtime_id=h1.runtime_id,
        instance_id=_INSTANCE_ID_2,
        executor_epoch=Epoch(2),
        registry_revision=Revision(2),
        host_id=h1.host_id,
        boot_id=h1.boot_id,
        pid_ns=h1.pid_ns,
        pid=h1.pid,
        start_ticks=h1.start_ticks,
        startup_sequence=2,
        agent_mode="daemon",
        agent_config_revision=h1.agent_cfg.revision,
        capabilities=_CAPS,
        handoff_check=lambda: HandoffFenceSnapshot(pending_count=0, membership_rev=0),
        telemetry_writer=writer2,
    )
    try:
        st2 = ctrl2.tick(
            training_signal="quiet",
            config=cfg,
            gpu_probe=h1.gpu_probe,
            now_mono=200.0,
        )
        assert st2.last_status_seq > first_max
        assert st2.last_status_seq >= 2_000_000_001
        obs2 = _wait_status_file(h1.paths, lambda o: o.sample_seq == st2.last_status_seq)
        assert obs2.startup_sequence == 2
        assert list(h1.paths.diagnostics_dir.iterdir()) == []
    finally:
        ctrl2.close()
        lane2.stop(join_timeout_s=1.0)
        writer2.close(timeout_s=1.0)


def _make_lease(
    h: _Harness, cfg: IdleJobConfig, idle_id: IdleInstanceId, *, phase: str = "PREPARING"
) -> PreemptibleLease:
    now_utc = format_utc_seconds(datetime.now(timezone.utc))
    owner = LeaseOwnerIdentity(h.host_id.value, h.boot_id, h.pid_ns, h.pid, h.start_ticks)
    pi = (
        ProcessIdentity(h.host_id, h.boot_id, h.pid_ns, None, None, h.pid, h.start_ticks)
        if phase in ("ARMED", "RUNNING")
        else None
    )
    wit = (
        Digest(canonical_json_digest({"kind": "command_started", "started_at": now_utc}))
        if phase == "RUNNING"
        else None
    )
    return PreemptibleLease(
        lease_kind="idle_job",
        idle_instance_id=idle_id,
        owner_instance_id=_INSTANCE_ID,
        owner_identity=owner,
        phase=phase,  # type: ignore[arg-type]
        created_at=now_utc,
        updated_at=now_utc,
        resolved_gpu_ids=(0,),
        idle_config_revision=cfg.revision,
        agent_config_revision=h.agent_cfg.revision,
        gpu_policy_revision=Revision(1),
        gpu_policy_fingerprint=h.gpu_probe.gpu_view.policy_fingerprint,  # type: ignore[union-attr]
        demand_revision_at_prepare=Revision(0),
        handoff_membership_rev=0,
        config_digest=cfg.config_digest,
        stop_timeout_seconds=2.0,
        process_identity=pi,
        command_started_at=now_utc if phase == "RUNNING" else None,
        command_witness_digest=wit,
    )


def test_stale_completion_rejected_and_generation_advance_fences_pending(tmp_path: Path) -> None:
    h = _build_harness(tmp_path)
    sentinel = tmp_path / "should-not-exist"
    cfg = _persist_idle_config(
        h, f"{sys.executable} -c \"import time; open({str(sentinel)!r}, 'w').write('x'); time.sleep(30)\"", delay=0
    )
    try:
        # Step 1: submit BEGIN under epoch=1, reg_rev=1 without draining completion.
        st1 = h.controller.tick(
            training_signal="quiet",
            config=cfg,
            gpu_probe=h.gpu_probe,
            executor_epoch=Epoch(1),
            registry_revision=Revision(1),
            now_mono=100.0,
        )
        assert st1.phase == "preparing" and st1.idle_instance_id is not None
        assert h.controller._pend is not None  # noqa: SLF001
        oid, key = h.controller._pend  # noqa: SLF001
        assert isinstance(key, IdleCommitKey)

        obs = h.ledger.observe_preemptible_lease_readonly()
        assert obs.slot is not None
        fake_slot = PreemptibleLeaseSlot(
            2,
            h.runtime_id,
            1,
            Revision(obs.slot.record_rev.value + 1),
            obs.slot.demand_revision,
            _make_lease(h, cfg, key.idle_instance_id),
            None,
        )
        fake_payload = PreemptiblePrepareCommitted(slot=fake_slot)  # type: ignore[call-arg]

        # Step 2: stale executor_epoch completion and stale registry_revision completion must be ignored.
        for bad_ep, bad_rr in ((Epoch(0), Revision(1)), (Epoch(1), Revision(0))):
            stale = LocalCommitCompletion(
                commit_key=key,
                expected_rev=obs.slot.record_rev,
                op_id=oid,
                owner_instance_id=_INSTANCE_ID,
                executor_epoch=bad_ep,
                registry_revision=bad_rr,
                binding_key=None,
                kind=LocalCommitKind.BEGIN_PREEMPTIBLE_LEASE,
                outcome="committed",
                new_rev=fake_slot.record_rev,
                payload=fake_payload,
            )
            assert h.controller.ingest_completion(stale) is True
            assert h.controller._pend == (oid, key)  # noqa: SLF001
            assert h.controller._run is not None and h.controller._run.proc is None  # noqa: SLF001
            assert h.controller._run.lease is None  # noqa: SLF001

        # Step 3: advancing executor_epoch fences the old pending op cleanly; late old-epoch completion is ignored.
        deadline = time.monotonic() + 5.0
        while not h.lane.drain_completions() and time.monotonic() < deadline:
            time.sleep(0.01)
        st2 = h.controller.tick(
            training_signal="busy",
            config=cfg,
            gpu_probe=h.gpu_probe,
            executor_epoch=Epoch(2),
            registry_revision=Revision(1),
            now_mono=101.0,
        )
        assert st2.phase == "stopping"
        assert h.controller._pend is not None and h.controller._pend[0] != oid  # noqa: SLF001
        late = LocalCommitCompletion(
            commit_key=key,
            expected_rev=obs.slot.record_rev,
            op_id=oid,
            owner_instance_id=_INSTANCE_ID,
            executor_epoch=Epoch(1),
            registry_revision=Revision(1),
            binding_key=None,
            kind=LocalCommitKind.BEGIN_PREEMPTIBLE_LEASE,
            outcome="committed",
            new_rev=fake_slot.record_rev,
            payload=fake_payload,
        )
        assert h.controller.ingest_completion(late) is True
        assert h.controller._run is not None and h.controller._run.proc is None  # noqa: SLF001
        assert not sentinel.exists()
        h.wait_until(lambda s: not h.controller.has_active_lease(), config=cfg, training_signal="busy", now_mono=101.5)
        assert not sentinel.exists()

        # Step 4: advancing registry_revision while a lease is RUNNING rejects stale release/confirm completions.
        h.wait_until(lambda s: s.phase == "running", config=cfg, now_mono=102.0)
        assert h.controller._run is not None and h.controller._run.idle_id is not None  # noqa: SLF001
        active_id = h.controller._run.idle_id  # noqa: SLF001
        stale_release = LocalCommitCompletion(
            commit_key=IdleCommitKey(active_id),
            expected_rev=None,
            op_id=OperationId("idle-stale-rel"),
            owner_instance_id=_INSTANCE_ID,
            executor_epoch=Epoch(2),
            registry_revision=Revision(1),
            binding_key=None,
            kind=LocalCommitKind.RELEASE_PREEMPTIBLE_LEASE,
            outcome="committed",
            new_rev=None,
        )
        h.controller.tick(
            training_signal="quiet",
            config=cfg,
            gpu_probe=h.gpu_probe,
            executor_epoch=Epoch(2),
            registry_revision=Revision(2),
            now_mono=103.0,
        )
        assert h.controller.ingest_completion(stale_release) is True
        assert h.controller.has_active_lease()
        h.wait_until(lambda s: not h.controller.has_active_lease(), config=cfg, training_signal="busy", now_mono=104.0)
    finally:
        h.close()


@pytest.mark.parametrize(
    ("case", "expected_reason"),
    [
        ("unverified_none", "ownership_unverified"),
        ("foreign_runtime_id", "foreign_ownership"),
        ("foreign_runtime_gen_verified", "foreign_ownership"),
    ],
)
def test_cold_start_fails_closed_on_unverified_or_foreign_ownership(
    tmp_path: Path, case: str, expected_reason: str
) -> None:
    h = _build_harness(tmp_path)
    cfg = _persist_idle_config(h, f'{sys.executable} -c "import time; time.sleep(60)"', delay=0, stop_timeout=2)
    idle_id = IdleInstanceId(f"idle-foreign-{case[:8]}")
    try:
        lease = _make_lease(h, cfg, idle_id, phase="RUNNING")
        if case == "unverified_none":
            slot = PreemptibleLeaseSlot(2, h.runtime_id, 1, Revision(4), Revision(1), lease, None)
            obs = PreemptibleLeaseObservation(True, True, slot, None, matches_bound_generation=None)
        elif case == "foreign_runtime_id":
            slot = PreemptibleLeaseSlot(2, RuntimeId("f" * 64), 1, Revision(4), Revision(1), lease, None)
            obs = PreemptibleLeaseObservation(True, True, slot, None, matches_bound_generation=True)
        else:
            slot = PreemptibleLeaseSlot(2, h.runtime_id, 2, Revision(4), Revision(1), lease, None)
            obs = PreemptibleLeaseObservation(True, True, slot, None, matches_bound_generation=True)

        with patch.object(h.ledger, "observe_preemptible_lease_readonly", return_value=obs):
            st = h.controller.tick(training_signal="quiet", config=cfg, gpu_probe=h.gpu_probe, now_mono=100.0)
        assert st.phase == "blocked"
        assert st.blocked_error == expected_reason
        assert st.adopted_on_cold_start is False
        assert not h.controller.has_active_lease()
    finally:
        h.close()


@pytest.mark.parametrize("case", ["unverified_none", "foreign_runtime_gen", "foreign_lease_instance"])
def test_reload_slot_fails_closed_on_unverified_or_foreign_ownership(tmp_path: Path, case: str) -> None:
    h = _build_harness(tmp_path)
    cfg = _persist_idle_config(h, f'{sys.executable} -c "import time; time.sleep(60)"', delay=0, stop_timeout=2)
    try:
        st = h.wait_until(lambda s: s.phase == "running", config=cfg, now_mono=100.0)
        assert st.idle_instance_id is not None and st.active_process_identity is not None
        active_id, pi = st.idle_instance_id, st.active_process_identity
        other_id = IdleInstanceId("idle-other-instance")
        if case == "unverified_none":
            slot = PreemptibleLeaseSlot(
                2, h.runtime_id, 1, Revision(9), Revision(1), _make_lease(h, cfg, active_id, phase="RUNNING"), None
            )
            obs = PreemptibleLeaseObservation(True, True, slot, None, matches_bound_generation=None)
            expected = "ownership_unverified"
        elif case == "foreign_runtime_gen":
            slot = PreemptibleLeaseSlot(
                2, h.runtime_id, 2, Revision(9), Revision(1), _make_lease(h, cfg, active_id, phase="RUNNING"), None
            )
            obs = PreemptibleLeaseObservation(True, True, slot, None, matches_bound_generation=True)
            expected = "foreign_ownership"
        else:
            slot = PreemptibleLeaseSlot(
                2, h.runtime_id, 1, Revision(9), Revision(1), _make_lease(h, cfg, other_id, phase="RUNNING"), None
            )
            obs = PreemptibleLeaseObservation(True, True, slot, None, matches_bound_generation=True)
            expected = "foreign_lease_instance"

        real_before = h.ledger.observe_preemptible_lease_readonly()
        assert real_before.slot is not None and real_before.slot.lease is not None
        with patch.object(h.ledger, "observe_preemptible_lease_readonly", return_value=obs):
            h.controller._reload_slot(need_lease=True, err="release_rejected")  # noqa: SLF001
        assert not h.controller.has_active_lease()
        st2 = h.controller.tick(training_signal="quiet", config=cfg, gpu_probe=h.gpu_probe, now_mono=101.0)
        assert st2.phase == "blocked"
        assert st2.blocked_error == expected
        assert not h.controller.has_active_lease()
        # Controller itself must drain and reap our spawned local guardian PGID without mutating the lease on disk.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            h.controller.tick(training_signal="quiet", config=cfg, gpu_probe=h.gpu_probe, now_mono=101.1)
            if probe_process_group(pi).verdict is ProbeVerdict.ABSENT and not h.controller._orphans:  # noqa: SLF001
                break
            time.sleep(0.02)
        assert probe_process_group(pi).verdict is ProbeVerdict.ABSENT
        assert not h.controller._orphans  # noqa: SLF001
        real_after = h.ledger.observe_preemptible_lease_readonly()
        assert real_after.slot is not None and real_after.slot.record_rev == real_before.slot.record_rev
        assert real_after.slot.lease is not None and real_after.slot.lease.idle_instance_id == active_id
    finally:
        h.close()


@pytest.mark.parametrize("advance", ["epoch", "registry_revision"])
def test_generation_advance_after_begin_commits_stops_and_releases_preparing_lease(
    tmp_path: Path, advance: str
) -> None:
    h = _build_harness(tmp_path)
    sentinel = tmp_path / "should-not-exist"
    cfg = _persist_idle_config(h, f"{sys.executable} -c \"open({str(sentinel)!r}, 'w').write('x')\"", delay=0)
    try:
        st1 = h.controller.tick(
            training_signal="quiet",
            config=cfg,
            gpu_probe=h.gpu_probe,
            executor_epoch=Epoch(1),
            registry_revision=Revision(1),
            now_mono=100.0,
        )
        assert st1.phase == "preparing" and st1.idle_instance_id is not None
        assert h.controller._pend is not None  # noqa: SLF001
        oid = h.controller._pend[0]  # noqa: SLF001

        # Wait until BEGIN commits on disk, without passing its completion to ingest_completion (_ACT_SENT is False).
        deadline = time.monotonic() + 5.0
        while not h.lane.drain_completions() and time.monotonic() < deadline:
            time.sleep(0.01)
        obs = h.ledger.observe_preemptible_lease_readonly()
        assert obs.slot is not None and obs.slot.lease is not None and obs.slot.lease.phase == "PREPARING"

        new_ep = Epoch(2) if advance == "epoch" else Epoch(1)
        new_rr = Revision(2) if advance == "registry_revision" else Revision(1)
        # Keep training_signal="quiet": controller must still stop and release the orphaned PREPARING lease.
        st2 = h.controller.tick(
            training_signal="quiet",
            config=cfg,
            gpu_probe=h.gpu_probe,
            executor_epoch=new_ep,
            registry_revision=new_rr,
            now_mono=101.0,
        )
        assert st2.phase == "stopping"
        assert st2.reason == "generation_changed"
        assert h.controller._pend is not None and h.controller._pend[0] != oid  # noqa: SLF001

        h.wait_until(
            lambda _s: (o := h.ledger.observe_preemptible_lease_readonly()).slot is not None and o.slot.lease is None,
            config=cfg,
            training_signal="quiet",
            now_mono=101.5,
        )
        assert not sentinel.exists()
        # Note: after release with quiet signal and delay=0, verify the old PREPARING lease itself released cleanly.
        released = h.ledger.observe_preemptible_lease_readonly()
        assert released.slot is not None and released.slot.retry_receipt is not None
        assert released.slot.retry_receipt.idle_instance_id == st1.idle_instance_id
        assert released.slot.retry_receipt.outcome == "unstarted_sealed"
    finally:
        h.close()


def test_orphaned_preparing_lease_without_proc_latches_stop_and_releases(tmp_path: Path) -> None:
    h = _build_harness(tmp_path)
    cfg = _persist_idle_config(h, f'{sys.executable} -c "import time; time.sleep(60)"', delay=0)
    try:
        st1 = h.controller.tick(training_signal="quiet", config=cfg, gpu_probe=h.gpu_probe, now_mono=100.0)
        assert st1.phase == "preparing" and st1.idle_instance_id is not None
        # Drain BEGIN completion, sync the PREPARING lease directly without spawning a local guardian process.
        deadline = time.monotonic() + 5.0
        while not h.lane.drain_completions() and time.monotonic() < deadline:
            time.sleep(0.01)
        h.controller._pend = None  # noqa: SLF001
        h.controller._reload_slot()  # noqa: SLF001
        assert h.controller._run is not None and h.controller._run.proc is None  # noqa: SLF001
        assert h.controller._run.lease is not None and h.controller._run.lease.phase == "PREPARING"  # noqa: SLF001

        h.drain_and_tick(training_signal="quiet", config=cfg, now_mono=101.0)
        st2 = h.drain_and_tick(training_signal="quiet", config=cfg, now_mono=101.1)
        assert st2.phase == "stopping"
        assert st2.reason == "preparing_orphaned"
        h.wait_until(
            lambda _s: (o := h.ledger.observe_preemptible_lease_readonly()).slot is not None and o.slot.lease is None,
            config=cfg,
            training_signal="quiet",
            now_mono=101.5,
        )
        released = h.ledger.observe_preemptible_lease_readonly()
        assert released.slot is not None and released.slot.retry_receipt is not None
        assert released.slot.retry_receipt.idle_instance_id == st1.idle_instance_id
        assert released.slot.retry_receipt.outcome == "unstarted_sealed"
    finally:
        h.close()


def test_injected_monotonic_clock_drives_go_deadline_and_kill_escalation(tmp_path: Path) -> None:
    clock = [time.monotonic()]
    h = _build_harness(tmp_path, go_permit_ttl_s=2.0, clock_mono=lambda: clock[0])
    # Part 1: go_permit_ttl_s expiration driven solely by injected clock_mono.
    cfg_exp = _persist_idle_config(h, f'{sys.executable} -c "import time; time.sleep(60)"', delay=0, stop_timeout=2)
    try:
        # Wait until guardian spawns and writes its ready payload, before ACTIVATE runs.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            for comp in h.lane.drain_completions():
                h.controller.ingest_completion(comp)
            h.controller.tick(
                training_signal="quiet",
                config=cfg_exp,
                gpu_probe=h.gpu_probe,
                admission_allowed=True,
                now_mono=clock[0],
            )
            r = h.controller._run  # noqa: SLF001
            if r is not None and r.ready_fd is not None:
                break
            time.sleep(0.01)
        r = h.controller._run  # noqa: SLF001
        assert r is not None and r.ready_fd is not None
        poller = select.poll()
        poller.register(r.ready_fd, select.POLLIN)
        assert poller.poll(5_000)
        h.controller._drain_pipe(r)  # noqa: SLF001
        assert r.ready_pi is not None
        clock[0] += 2.5
        h.drain_and_tick(training_signal="quiet", config=cfg_exp, now_mono=clock[0], admission_allowed=True)
        st = h.drain_and_tick(training_signal="quiet", config=cfg_exp, now_mono=clock[0], admission_allowed=True)
        assert st.phase == "stopping"
        assert st.reason == "go_permit_expired"
        h.wait_until(
            lambda s: not h.controller.has_active_lease(), config=cfg_exp, training_signal="busy", now_mono=clock[0]
        )

        # Part 2: stop_timeout -> SIGKILL escalation driven solely by injected clock_mono.
        cfg_sig = _persist_idle_config(
            h,
            f'{sys.executable} -c "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"',
            delay=0,
            stop_timeout=30,
        )
        st_run = h.wait_until(lambda s: s.phase == "running", config=cfg_sig, now_mono=clock[0])
        assert st_run.active_process_identity is not None
        pi = st_run.active_process_identity
        signals: list[int] = []
        orig_sig = os_env.signal_process_group

        def spy_sig(pgid: int, sig: int) -> None:
            signals.append(sig)
            orig_sig(pgid, sig)

        with patch.object(os_env, "signal_process_group", side_effect=spy_sig):
            h.wait_until(
                lambda _s: signal.SIGTERM in signals, config=cfg_sig, training_signal="busy", now_mono=clock[0]
            )
            clock[0] += 30.5
            h.drain_and_tick(training_signal="busy", config=cfg_sig, now_mono=clock[0])
            assert signal.SIGKILL in signals
            h.wait_until(
                lambda s: not h.controller.has_active_lease(),
                config=cfg_sig,
                training_signal="busy",
                now_mono=clock[0],
            )
        assert probe_process_group(pi).verdict is ProbeVerdict.ABSENT
    finally:
        h.close()


def test_preemption_during_pre_ready_window_drains_guardian_and_releases(tmp_path: Path) -> None:
    """Preemption after guardian spawn but before ready ProcessIdentity drains the child and releases."""
    clock = [time.monotonic()]
    h = _build_harness(tmp_path, clock_mono=lambda: clock[0])
    try:
        sentinel = tmp_path / "pre_ready_sentinel.txt"
        cmd = f"{sys.executable} -c \"from pathlib import Path; Path({str(sentinel)!r}).write_text('ran')\""
        cfg = _persist_idle_config(h, cmd, delay=0, stop_timeout=1)
        # Hold the spawned guardian in a quiet pre-ready state by substituting a child that never writes ready.
        orig_popen = subprocess.Popen
        spawned: list[subprocess.Popen[bytes]] = []

        def fake_guardian_popen(cmd_arg: object, *args: object, **kwargs: object) -> subprocess.Popen[bytes]:
            del cmd_arg
            proc = orig_popen([sys.executable, "-c", "import time; time.sleep(60)"], *args, **kwargs)  # type: ignore[arg-type]
            spawned.append(proc)
            return proc

        with patch("qqtools.plugins.qexp.agent.idle_controller.subprocess.Popen", side_effect=fake_guardian_popen):
            for _ in range(50):
                h.drain_and_tick(training_signal="quiet", config=cfg, now_mono=clock[0], admission_allowed=True)
                if spawned:
                    break
                time.sleep(0.01)
        assert len(spawned) == 1
        r = h.controller._run  # noqa: SLF001
        assert r is not None and r.proc is spawned[0]
        assert r.ready_pi is None and (r.lease is None or r.lease.process_identity is None)

        # Request preemption while ProcessIdentity is still None.
        h.controller.request_preemption("agent:training_demand", now_mono=clock[0])
        h.wait_until(
            lambda _s: not h.controller.has_active_lease(),
            config=cfg,
            training_signal="busy",
            now_mono=clock[0],
        )
        assert spawned[0].poll() is not None
        assert not sentinel.exists()
        obs = h.ledger.observe_preemptible_lease_readonly()
        assert obs.slot is not None and obs.slot.lease is None
        assert obs.slot.retry_receipt is not None and obs.slot.retry_receipt.outcome == "unstarted_sealed"
    finally:
        h.close()
