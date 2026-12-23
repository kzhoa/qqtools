"""Integration tests for ``qexp_v2.machine.replacement``."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import pytest

from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    BootId,
    Digest,
    ExpectedRevision,
    HostId,
    Incarnation,
    InstanceId,
    MachineName,
    OperationId,
    ProcessIdentity,
    ProjectId,
    Revision,
    TaskId,
)
from qqtools.plugins.qexp.machine.capacity import (
    CapacityLedger,
    LeaseOwnerIdentity,
    PreemptibleLease,
    PreemptibleLeaseSlot,
    PreemptibleStopRecord,
)
from qqtools.plugins.qexp.machine.config import MachineConfigStore
from qqtools.plugins.qexp.machine.errors import MachineIdentityError, RecoveryMutationBlocked
from qqtools.plugins.qexp.machine.identity import MachineIdentity, compute_runtime_id
from qqtools.plugins.qexp.machine.lifecycle import AgentLifecycleStore, LifecycleOwner
from qqtools.plugins.qexp.machine.paths import IdleInstanceId, MachinePaths
from qqtools.plugins.qexp.machine.registry import ActiveRecoveryFence, ProjectBinding, ProjectRegistry
from qqtools.plugins.qexp.machine.replacement import (
    IdentityReplacementStore,
    ReplacementArchiveManifest,
    ReplacementTransaction,
    diagnose_machine_identity,
)
from qqtools.plugins.qexp.machine.responsibilities import (
    LocalResponsibilityRecord,
    LocalResponsibilityState,
    ResponsibilityExecution,
    ResponsibilityIdentity,
    ResponsibilityResources,
    ResponsibilitySendGate,
    ResponsibilitySettlement,
)
from qqtools.plugins.qexp.storage import (
    LockHierarchy,
    LockKey,
    SlotLeasePool,
    read_boot_id,
    read_host_machine_id,
    read_only_guard,
    read_pid_namespace_inode,
)

_UTC = "2026-12-21T09:00:00Z"


def _host_id() -> HostId:
    return HostId(read_host_machine_id())


def _paths(tmp_path: Path, name: str = "runtime") -> MachinePaths:
    return MachinePaths(tmp_path / name, allow_volatile_for_test=True)


def _install_healthy(paths: MachinePaths, *, seed: str = "1" * 64, machine_name: str = "gpu-01") -> str:
    store = IdentityReplacementStore(paths)
    outcome = store.replace_identity(
        machine_name=MachineName(machine_name),
        seed=seed,
        transaction_id=OperationId(f"init-{seed[:8]}"),
    )
    assert not outcome.resumed
    return outcome.new_runtime_id.value


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _make_lease(runtime_id: str, phase: str) -> PreemptibleLease:
    host_id = _host_id()
    boot_id = BootId(read_boot_id())
    pid_ns = read_pid_namespace_inode()
    owner = LeaseOwnerIdentity(host_id.value, boot_id, pid_ns, os.getpid(), 1)
    pi = ProcessIdentity(host_id, boot_id, pid_ns, None, None, 12345, 1)
    digest = Digest("a" * 64)
    stop = None
    proc = None
    started_at = None
    witness = None
    if phase in {"ARMED", "RUNNING"}:
        proc = pi
    if phase == "RUNNING":
        started_at = _UTC
        witness = digest
    if phase == "STOPPING":
        proc = pi
        stop = PreemptibleStopRecord("machine:test", "test", _UTC, None, boot_id, "ARMED")
    return PreemptibleLease(
        lease_kind="idle_job",
        idle_instance_id=IdleInstanceId("idle-01"),
        owner_instance_id=InstanceId("b" * 32),
        owner_identity=owner,
        phase=phase,  # type: ignore[arg-type]
        created_at=_UTC,
        updated_at=_UTC,
        resolved_gpu_ids=(0,),
        idle_config_revision=Revision(1),
        agent_config_revision=Revision(1),
        gpu_policy_revision=Revision(1),
        gpu_policy_fingerprint=digest,
        demand_revision_at_prepare=Revision(0),
        handoff_membership_rev=0,
        config_digest=digest,
        stop_timeout_seconds=10.0,
        process_identity=proc,
        command_started_at=started_at,
        command_witness_digest=witness,
        stop=stop,
    )


def _write_slot(paths: MachinePaths, runtime_id: str, *, lease: PreemptibleLease | None, demand_rev: int = 0) -> None:
    rid = compute_runtime_id("1" * 64, _host_id()) if runtime_id == "old" else None
    from qqtools.plugins.qexp.kernel import RuntimeId

    slot = PreemptibleLeaseSlot(
        schema_version=2,
        runtime_id=rid if rid is not None else RuntimeId(runtime_id),
        runtime_generation=1,
        record_rev=Revision(1),
        demand_revision=Revision(demand_rev),
        lease=lease,
        retry_receipt=None,
    )
    _write_json(paths.preemptible_lease_file, slot.to_dict())


def _write_stale_idle_status(paths: MachinePaths, runtime_id: str) -> None:
    payload = {
        "schema_version": 2,
        "startup_sequence": 1,
        "sample_seq": 1,
        "runtime_id": runtime_id,
        "idle_job_status": {
            "version": 1,
            "state": "running",
            "reason": "active",
            "configured_gpu_ids": [-1],
            "resolved_gpu_ids": [0],
            "process": {"pid": 999999},
            "started_at": _UTC,
            "last_exit_reason": None,
            "next_retry_at": None,
            "log_path": None,
            "config_revision": 1,
            "supervision_active": True,
            "runtime_id": runtime_id,
            "failure_count": 0,
        },
    }
    _write_json(paths.idle_job_status_file, payload)


def _write_responsibility(paths: MachinePaths, runtime_id: str) -> None:
    from qqtools.plugins.qexp.kernel import RuntimeId

    acq = AcquisitionId("c" * 32)
    rec = LocalResponsibilityRecord(
        2,
        acq,
        1,
        LocalResponsibilityState.RESERVED_UNSENT,
        True,
        ResponsibilityIdentity(
            RuntimeId(runtime_id),
            ProjectId("proj-01"),
            str(paths.root.parent / "shared" / ".qexp"),
            MachineName("gpu-01"),
            Incarnation("gen-1"),
            TaskId("0123456789ab"),
            None,
            None,
            None,
            None,
        ),
        ResponsibilityResources("gpu", (0,), None, "primary", False, None, None, None, None),
        ResponsibilitySendGate(),
        ResponsibilityExecution(),
        ResponsibilitySettlement(),
        None,
        _UTC,
        _UTC,
    )
    _write_json(paths.responsibility_file(acq), rec.to_dict())


def _lock_inodes(paths: MachinePaths) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    for name in ("scheduler.lock", "agent_lifecycle.lock", "config.lock", "registry.lock", "local_admission.lock"):
        st = os.lstat(paths.locks_dir / name)
        out[name] = (st.st_dev, st.st_ino)
    return out


def test_diagnose_machine_identity_readonly_across_states(tmp_path: Path) -> None:
    # Fresh (root does not exist at all).
    fresh_paths = _paths(tmp_path, "fresh")
    with read_only_guard("test_diagnose_fresh"):
        diag = diagnose_machine_identity(fresh_paths)
    assert diag.status == "fresh"
    assert diag.identity is None
    assert diag.generation is None
    assert not diag.replacement_in_progress
    assert not diag.scheduler_held
    assert diag.blockers == ()
    assert not fresh_paths.root.exists()

    # Healthy runtime.
    healthy_paths = _paths(tmp_path, "healthy")
    _install_healthy(healthy_paths)
    before_locks = _lock_inodes(healthy_paths)
    with read_only_guard("test_diagnose_healthy"):
        diag = diagnose_machine_identity(healthy_paths)
    assert diag.status == "healthy"
    assert diag.identity is not None
    assert diag.generation is not None
    assert diag.blockers == ()
    assert _lock_inodes(healthy_paths) == before_locks

    # Host mismatch.
    mismatch_paths = _paths(tmp_path, "mismatch")
    _install_healthy(mismatch_paths)
    other_host = HostId("other-host-id-0001")
    other_seed = "2" * 64
    other_rid = compute_runtime_id(other_seed, other_host)
    _write_json(
        mismatch_paths.identity_file,
        {
            "schema_version": 2,
            "seed": other_seed,
            "runtime_id": other_rid.value,
            "host_id": other_host.value,
            "created_at": _UTC,
        },
    )
    _write_json(
        mismatch_paths.current_generation_file,
        {
            "schema_version": 2,
            "runtime_id": other_rid.value,
            "previous_runtime_id": None,
            "published_at": _UTC,
        },
    )
    _write_slot(mismatch_paths, other_rid.value, lease=None)
    life_payload = json.loads(mismatch_paths.agent_lifecycle_file.read_text(encoding="utf-8"))
    life_payload["runtime_id"] = other_rid.value
    _write_json(mismatch_paths.agent_lifecycle_file, life_payload)
    with read_only_guard("test_diagnose_mismatch"):
        diag = diagnose_machine_identity(mismatch_paths)
    assert diag.status == "host_mismatch"
    assert diag.identity is not None
    assert diag.identity.host_id == other_host

    # Corrupt identity.json.
    corrupt_paths = _paths(tmp_path, "corrupt")
    _install_healthy(corrupt_paths)
    corrupt_paths.identity_file.write_text("{not-json", encoding="utf-8")
    with read_only_guard("test_diagnose_corrupt"):
        diag = diagnose_machine_identity(corrupt_paths)
    assert diag.status == "corrupt"
    assert "identity_corrupt" in diag.issues

    # Incomplete replacement transaction.
    incomplete_paths = _paths(tmp_path, "incomplete")
    _install_healthy(incomplete_paths)
    new_seed = "3" * 64
    new_rid = compute_runtime_id(new_seed, _host_id())
    tx = ReplacementTransaction(
        schema_version=2,
        transaction_id=OperationId("tx-incomplete-01"),
        stage="staged",
        old_runtime_id=compute_runtime_id("1" * 64, _host_id()),
        new_runtime_id=new_rid,
        new_seed=new_seed,
        host_id=_host_id(),
        machine_name=MachineName("gpu-01"),
        agent_mode="daemon",
        loop_interval_s=2.0,
        archive_dir_name="old-new",
        started_at=_UTC,
        updated_at=_UTC,
    )
    _write_json(incomplete_paths.replacement_transaction_file, tx.to_dict())
    with read_only_guard("test_diagnose_incomplete"):
        diag = diagnose_machine_identity(incomplete_paths)
    assert diag.status == "incomplete_replacement"
    assert diag.replacement_in_progress
    assert diag.replacement_stage == "staged"


@pytest.mark.parametrize("phase", ["PREPARING", "ARMED", "RUNNING", "STOPPING"])
def test_active_preemptible_lease_blocks_replacement(tmp_path: Path, phase: str) -> None:
    paths = _paths(tmp_path)
    old_rid = _install_healthy(paths)
    _write_slot(paths, old_rid, lease=_make_lease(old_rid, phase))
    before = paths.identity_file.read_bytes()

    with pytest.raises(MachineIdentityError, match="preemptible_lease_active"):
        IdentityReplacementStore(paths).replace_identity(machine_name=MachineName("gpu-02"), seed="9" * 64)
    assert paths.identity_file.read_bytes() == before
    assert not paths.replacement_transaction_file.exists()


def test_replacement_blockers_fail_closed_without_mutation(tmp_path: Path) -> None:
    # 1. Live scheduler.lock (held on another thread so LOCK_NB contends cleanly).
    p_sched = _paths(tmp_path, "sched")
    _install_healthy(p_sched)
    before = p_sched.identity_file.read_bytes()
    ready = threading.Event()
    release = threading.Event()
    holder_error: list[BaseException] = []

    def _hold_scheduler() -> None:
        try:
            locks = LockHierarchy()
            k10 = LockKey("local", 10, p_sched.scheduler_lock)
            with locks.exclusive(k10, blocking=True, create=True):
                ready.set()
                release.wait(timeout=5.0)
        except BaseException as exc:  # pragma: no cover
            holder_error.append(exc)
            ready.set()

    thread = threading.Thread(target=_hold_scheduler, daemon=True)
    thread.start()
    assert ready.wait(timeout=5.0)
    try:
        assert not holder_error
        with read_only_guard("test_diag_sched"):
            assert diagnose_machine_identity(p_sched).scheduler_held
        with pytest.raises(MachineIdentityError, match="scheduler"):
            IdentityReplacementStore(p_sched).replace_identity(seed="4" * 64)
    finally:
        release.set()
        thread.join(timeout=5.0)
    assert not holder_error
    assert p_sched.identity_file.read_bytes() == before

    # 1b. Live agent owner in lifecycle.json blocks replacement even when scheduler.lock is free.
    p_owner = _paths(tmp_path, "owner_alive")
    rid_owner = _install_healthy(p_owner)
    stat_fields = Path("/proc/self/stat").read_text(encoding="utf-8").rsplit(")", 1)[1].split()
    start_ticks = int(stat_fields[19])
    life_store = AgentLifecycleStore(p_owner)
    life_store.enter_starting(
        runtime_id=compute_runtime_id("1" * 64, _host_id()),
        owner=LifecycleOwner(InstanceId("d" * 32), BootId(read_boot_id()), os.getpid(), start_ticks),
        registry_revision=Revision(1),
        now_iso=_UTC,
    )
    with pytest.raises(MachineIdentityError, match="lifecycle_owner_alive") as exc_info:
        IdentityReplacementStore(p_owner).replace_identity(seed="4" * 64)
    assert exc_info.value.code == "agent_owner_alive"
    assert MachineIdentity(p_owner).load_readonly().runtime_id.value == rid_owner  # type: ignore[union-attr]

    # 2. Responsibility record present.
    p_resp = _paths(tmp_path, "resp")
    rid_resp = _install_healthy(p_resp)
    _write_responsibility(p_resp, rid_resp)
    with pytest.raises(MachineIdentityError, match="responsibilities_present"):
        IdentityReplacementStore(p_resp).replace_identity(seed="4" * 64)
    assert MachineIdentity(p_resp).load_readonly().runtime_id.value == rid_resp  # type: ignore[union-attr]

    # 2b. Corrupt responsibility file blocks fail-closed.
    p_bad_resp = _paths(tmp_path, "bad_resp")
    rid_bad_resp = _install_healthy(p_bad_resp)
    p_bad_resp.responsibilities_dir.mkdir(parents=True, exist_ok=True)
    (p_bad_resp.responsibilities_dir / f"{'d' * 32}.json").write_text("{corrupt", encoding="utf-8")
    with pytest.raises(MachineIdentityError, match="responsibilities_corrupt"):
        IdentityReplacementStore(p_bad_resp).replace_identity(seed="4" * 64)
    assert MachineIdentity(p_bad_resp).load_readonly().runtime_id.value == rid_bad_resp  # type: ignore[union-attr]

    # 3. Corrupt preemptible-lease.json.
    p_corrupt_lease = _paths(tmp_path, "corrupt_lease")
    rid_lease = _install_healthy(p_corrupt_lease)
    p_corrupt_lease.preemptible_lease_file.write_text("{bad", encoding="utf-8")
    with pytest.raises(MachineIdentityError, match="preemptible_lease_corrupt"):
        IdentityReplacementStore(p_corrupt_lease).replace_identity(seed="4" * 64)
    assert MachineIdentity(p_corrupt_lease).load_readonly().runtime_id.value == rid_lease  # type: ignore[union-attr]

    # 4. Active recovery fence in projects-registry.json.
    p_rec = _paths(tmp_path, "recovery")
    rid_rec = _install_healthy(p_rec)
    shared = tmp_path / "shared" / ".qexp"
    shared.mkdir(parents=True)
    reg = ProjectRegistry(p_rec)
    pid = ProjectId("proj-rec-01")
    op_id = OperationId("op-rec-01")
    binding = ProjectBinding(
        project_id=pid,
        shared_root=str(shared),
        machine_name=MachineName("gpu-01"),
        enabled=False,
        binding_generation=Incarnation("gen-1"),
        runtime_id=compute_runtime_id("1" * 64, _host_id()),
        runtime_root=str(p_rec.root),
    )
    snap0 = reg.upsert_binding(binding)
    assert not isinstance(snap0, type(None))
    reg.commit_recovery_transition(
        operation_id=op_id,
        project_id=pid,
        expected_revision=ExpectedRevision(snap0.revision),  # type: ignore[union-attr]
        expected_old=binding,
        next_binding=binding,
        next_fence=ActiveRecoveryFence(operation_id=op_id, phase="awaiting_precheck"),
        blocking=True,
    )
    with pytest.raises(RecoveryMutationBlocked):
        IdentityReplacementStore(p_rec).replace_identity(seed="4" * 64)
    assert MachineIdentity(p_rec).load_readonly().runtime_id.value == rid_rec  # type: ignore[union-attr]

    # 5. Legacy idle marker.
    p_legacy = _paths(tmp_path, "legacy")
    rid_legacy = _install_healthy(p_legacy)
    _write_json(p_legacy.idle_job_dir / "ownership.json", {"legacy": True})
    assert diagnose_machine_identity(p_legacy).status == "legacy_or_conflict"
    with pytest.raises(MachineIdentityError, match="legacy"):
        IdentityReplacementStore(p_legacy).replace_identity(seed="4" * 64)
    assert MachineIdentity(p_legacy).load_readonly().runtime_id.value == rid_legacy  # type: ignore[union-attr]

    # 6. Corrupt idle-job/status.json.
    p_bad_status = _paths(tmp_path, "bad_status")
    rid_bad_status = _install_healthy(p_bad_status)
    p_bad_status.idle_job_dir.mkdir(parents=True, exist_ok=True)
    p_bad_status.idle_job_status_file.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(MachineIdentityError, match="idle_status_corrupt"):
        IdentityReplacementStore(p_bad_status).replace_identity(seed="4" * 64)
    assert MachineIdentity(p_bad_status).load_readonly().runtime_id.value == rid_bad_status  # type: ignore[union-attr]


def test_non_blocking_cases_and_lock_inode_preservation(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    old_rid = _install_healthy(paths)
    _write_slot(paths, old_rid, lease=None, demand_rev=7)
    _write_stale_idle_status(paths, old_rid)
    before_inodes = _lock_inodes(paths)

    assert diagnose_machine_identity(paths).status == "healthy"
    outcome = IdentityReplacementStore(paths).replace_identity(
        machine_name=MachineName("gpu-02"),
        seed="5" * 64,
        transaction_id=OperationId("replace-ok-01"),
    )
    assert not outcome.resumed
    assert outcome.old_runtime_id is not None and outcome.old_runtime_id.value == old_rid
    assert outcome.new_runtime_id == compute_runtime_id("5" * 64, _host_id())
    assert outcome.archive_dir is not None
    assert _lock_inodes(paths) == before_inodes
    assert not paths.replacement_transaction_file.exists()
    assert MachineConfigStore(paths).load_readonly().machine_name == MachineName("gpu-02")  # type: ignore[union-attr]
    manifest = ReplacementArchiveManifest.from_dict(
        json.loads((outcome.archive_dir / "manifest.json").read_text(encoding="utf-8"))
    )
    assert "identity.json" in manifest.archived_entries
    assert "locks" not in manifest.archived_entries
    assert "archives" not in manifest.archived_entries
    assert "notifications" not in manifest.archived_entries
    assert "replacement-transaction.json" not in manifest.archived_entries
    assert diagnose_machine_identity(paths).status == "healthy"


@pytest.mark.parametrize("crash_phase", ["staged", "archived", "published"])
def test_three_stage_crash_resume(tmp_path: Path, crash_phase: str) -> None:
    paths = _paths(tmp_path, f"resume-{crash_phase}")
    old_rid = _install_healthy(paths)
    before_inodes = _lock_inodes(paths)
    new_seed = "7" * 64
    tx_id = OperationId(f"tx-crash-{crash_phase}")
    new_rid = compute_runtime_id(new_seed, _host_id())
    old_ledger = CapacityLedger(paths)
    old_ledger.observe_preemptible_lease_readonly()
    store = IdentityReplacementStore(paths, ledger=old_ledger)

    def _boom(phase: str) -> None:
        if phase == crash_phase:
            raise RuntimeError(f"injected crash at {phase}")

    with pytest.raises(RuntimeError, match=f"injected crash at {crash_phase}"):
        store.replace_identity(
            machine_name=MachineName("gpu-09"),
            seed=new_seed,
            transaction_id=tx_id,
            on_phase=_boom,
        )

    assert paths.replacement_transaction_file.is_file()
    with read_only_guard("test_diag_after_crash"):
        diag = diagnose_machine_identity(paths)
    assert diag.status == "incomplete_replacement"
    assert diag.replacement_in_progress
    assert diag.replacement_stage == crash_phase

    # Resume using a fresh store (and also works with the same store holding an old ledger).
    resumed = store.replace_identity(
        machine_name=MachineName("gpu-09"),
        seed=new_seed,
        transaction_id=tx_id,
    )
    assert resumed.resumed
    assert resumed.transaction_id == tx_id
    assert resumed.old_runtime_id is not None and resumed.old_runtime_id.value == old_rid
    assert resumed.new_runtime_id == new_rid
    assert resumed.archive_dir is not None
    assert (resumed.archive_dir / "manifest.json").is_file()
    assert not paths.replacement_transaction_file.exists()
    assert _lock_inodes(paths) == before_inodes
    assert diagnose_machine_identity(paths).status == "healthy"
    assert AgentLifecycleStore(paths).read_lifecycle_readonly().runtime_id == new_rid  # type: ignore[union-attr]
    assert CapacityLedger(paths).observe_preemptible_lease_readonly().slot.runtime_id == new_rid  # type: ignore[union-attr]


def test_worker_slots_block_and_preserve_inodes_while_epoch_archives(tmp_path: Path) -> None:
    paths = _paths(tmp_path, "slots")
    _install_healthy(paths)
    pool = SlotLeasePool(paths.isolation_dir, capacity=4, prefix="worker-slot")
    paths.isolation_dir.mkdir(parents=True, exist_ok=True)
    slot_inodes_before: dict[str, tuple[int, int]] = {}
    for idx in range(4):
        slot_path = paths.isolation_dir / f"worker-slot-{idx}.lock"
        slot_path.touch(exist_ok=True)
        os.chmod(slot_path, 0o600)
        st = os.lstat(slot_path)
        slot_inodes_before[slot_path.name] = (st.st_dev, st.st_ino)
    _write_json(paths.isolation_epoch_file, {"epoch": 7})

    # (a) Open inherited FD holding worker-slot-0.lock blocks replacement and shows in diagnosis.
    acquired = pool.try_acquire_inheritable(owner_tag=b"worker-live")
    assert acquired is not None
    slot_idx, slot_fd = acquired
    try:
        assert slot_idx == 0
        with read_only_guard("test_diag_worker_slot"):
            diag = diagnose_machine_identity(paths)
        assert any(reason.code == "worker_slot_active" for reason in diag.blockers)
        assert "worker_slot_held:worker-slot-0.lock" in diag.issues
        with pytest.raises(MachineIdentityError, match="worker_slot_held:worker-slot-0.lock") as exc_info:
            IdentityReplacementStore(paths).replace_identity(seed="8" * 64)
        assert exc_info.value.code == "worker_slot_active"
    finally:
        os.close(slot_fd)

    # (b) Corrupt/symlink worker-slot-1.lock fails closed.
    slot1 = paths.isolation_dir / "worker-slot-1.lock"
    slot1.unlink()
    slot1.symlink_to(paths.isolation_epoch_file)
    with read_only_guard("test_diag_corrupt_slot"):
        corrupt_diag = diagnose_machine_identity(paths)
    assert corrupt_diag.status == "corrupt"
    assert any(reason.code == "worker_slot_corrupt" for reason in corrupt_diag.blockers)
    with pytest.raises(MachineIdentityError, match="worker_slot_corrupt:worker-slot-1.lock"):
        IdentityReplacementStore(paths).replace_identity(seed="8" * 64)
    slot1.unlink()
    slot1.touch()
    os.chmod(slot1, 0o600)
    st1 = os.lstat(slot1)
    slot_inodes_before["worker-slot-1.lock"] = (st1.st_dev, st1.st_ino)

    # (c) Successful replacement preserves all 4 worker-slot inodes and archives isolation/epoch.json.
    outcome = IdentityReplacementStore(paths).replace_identity(
        machine_name=MachineName("gpu-03"),
        seed="8" * 64,
        transaction_id=OperationId("tx-slots-ok"),
    )
    assert outcome.archive_dir is not None
    assert not paths.isolation_epoch_file.exists()
    assert (outcome.archive_dir / "isolation" / "epoch.json").is_file()
    for name, before_ino in slot_inodes_before.items():
        st = os.lstat(paths.isolation_dir / name)
        assert (st.st_dev, st.st_ino) == before_ino
    manifest = ReplacementArchiveManifest.from_dict(
        json.loads((outcome.archive_dir / "manifest.json").read_text(encoding="utf-8"))
    )
    assert "isolation/epoch.json" in manifest.archived_entries
    assert "isolation" not in manifest.archived_entries


def test_constructor_rejects_mismatched_injected_store_roots(tmp_path: Path) -> None:
    paths_a = _paths(tmp_path, "machine-a")
    paths_b = _paths(tmp_path, "machine-b")
    rid_a = _install_healthy(paths_a, seed="1" * 64, machine_name="gpu-a")
    _install_healthy(paths_b, seed="2" * 64, machine_name="gpu-b")
    _write_responsibility(paths_a, rid_a)
    _write_slot(paths_a, rid_a, lease=_make_lease(rid_a, "RUNNING"))
    before_identity = paths_a.identity_file.read_bytes()

    for kwargs in (
        {"identity": MachineIdentity(paths_b)},
        {"lifecycle": AgentLifecycleStore(paths_b)},
        {"config": MachineConfigStore(paths_b)},
        {"registry": ProjectRegistry(paths_b)},
        {"ledger": CapacityLedger(paths_b)},
    ):
        with pytest.raises(MachineIdentityError, match="does not match") as exc_info:
            IdentityReplacementStore(paths_a, **kwargs)
        assert exc_info.value.code == "runtime_root_mismatch"

    assert paths_a.identity_file.read_bytes() == before_identity
    assert not paths_a.replacement_transaction_file.exists()


@pytest.mark.parametrize("crash_phase", ["staged", "archived"])
def test_resume_preserves_agent_mode_and_interval_and_rejects_conflicts(tmp_path: Path, crash_phase: str) -> None:
    paths = _paths(tmp_path, f"mode-{crash_phase}")
    _install_healthy(paths, seed="1" * 64, machine_name="gpu-01")
    new_seed = "a" * 64
    tx_id = OperationId(f"tx-mode-{crash_phase}")

    def _boom(phase: str) -> None:
        if phase == crash_phase:
            raise RuntimeError(f"boom:{phase}")

    with pytest.raises(RuntimeError, match=f"boom:{crash_phase}"):
        IdentityReplacementStore(paths).replace_identity(
            machine_name=MachineName("gpu-on-demand"),
            agent_mode="on_demand",
            loop_interval_s=30.0,
            seed=new_seed,
            transaction_id=tx_id,
            on_phase=_boom,
        )

    persisted_tx = ReplacementTransaction.from_dict(
        json.loads(paths.replacement_transaction_file.read_text(encoding="utf-8"))
    )
    assert persisted_tx.agent_mode == "on_demand"
    assert persisted_tx.loop_interval_s == 30.0

    # Conflicting explicit arguments must be rejected without advancing or removing tx.
    for conflict_kwargs in (
        {"agent_mode": "daemon"},
        {"loop_interval_s": 5.0},
        {"machine_name": MachineName("gpu-other")},
        {"seed": "b" * 64},
        {"transaction_id": OperationId("tx-other")},
    ):
        with pytest.raises(MachineIdentityError) as exc_info:
            IdentityReplacementStore(paths).replace_identity(**conflict_kwargs)
        assert exc_info.value.code == "replacement_argument_conflict"
    assert paths.replacement_transaction_file.is_file()

    # Resuming with defaults preserves persisted on_demand + 30.0.
    resumed = IdentityReplacementStore(paths).replace_identity()
    assert resumed.resumed
    cfg = MachineConfigStore(paths).load_readonly()
    assert cfg is not None
    assert cfg.machine_name == MachineName("gpu-on-demand")
    assert cfg.agent_mode == "on_demand"
    assert cfg.loop_interval_s == 30.0
    assert diagnose_machine_identity(paths).status == "healthy"


def test_crash_between_publish_helpers_resumes_with_persisted_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _paths(tmp_path, "mid-publish")
    _install_healthy(paths, seed="1" * 64, machine_name="gpu-01")
    new_seed = "c" * 64
    new_rid = compute_runtime_id(new_seed, _host_id())

    # Inject crash right after config.json is written, before registry/lifecycle/lease slot.
    config_store = MachineConfigStore(paths)
    real_write_cfg = config_store.write_replacement_config_locked

    def _crash_after_cfg(cfg, *, runtime_id):
        real_write_cfg(cfg, runtime_id=runtime_id)
        raise RuntimeError("crash_after_config")

    monkeypatch.setattr(config_store, "write_replacement_config_locked", _crash_after_cfg)
    with pytest.raises(RuntimeError, match="crash_after_config"):
        IdentityReplacementStore(paths, config=config_store).replace_identity(
            machine_name=MachineName("gpu-mid"),
            agent_mode="on_demand",
            loop_interval_s=30.0,
            seed=new_seed,
            transaction_id=OperationId("tx-mid-pub"),
        )
    assert paths.identity_file.is_file()
    assert paths.config_file.is_file()
    assert not paths.agent_lifecycle_file.exists()
    assert not paths.preemptible_lease_file.exists()
    assert paths.replacement_transaction_file.is_file()

    resumed = IdentityReplacementStore(paths).replace_identity()
    assert resumed.resumed
    assert resumed.new_runtime_id == new_rid
    cfg = MachineConfigStore(paths).load_readonly()
    assert cfg is not None
    assert cfg.machine_name == MachineName("gpu-mid")
    assert cfg.agent_mode == "on_demand"
    assert cfg.loop_interval_s == 30.0
    assert diagnose_machine_identity(paths).status == "healthy"


def test_unchanged_runtime_id_rejected_before_mutation(tmp_path: Path) -> None:
    paths = _paths(tmp_path, "unchanged")
    same_seed = "1" * 64
    rid = _install_healthy(paths, seed=same_seed, machine_name="gpu-01")
    before_identity = paths.identity_file.read_bytes()
    before_gen = paths.current_generation_file.read_bytes()
    before_cfg = paths.config_file.read_bytes()

    with pytest.raises(MachineIdentityError) as exc_info:
        IdentityReplacementStore(paths).replace_identity(seed=same_seed, machine_name=MachineName("gpu-02"))
    assert exc_info.value.code == "unchanged_runtime_id"
    assert paths.identity_file.read_bytes() == before_identity
    assert paths.current_generation_file.read_bytes() == before_gen
    assert paths.config_file.read_bytes() == before_cfg
    assert not paths.replacement_transaction_file.exists()

    with pytest.raises(MachineIdentityError) as tx_exc:
        ReplacementTransaction(
            schema_version=2,
            transaction_id=OperationId("tx-same"),
            stage="staged",
            old_runtime_id=compute_runtime_id(same_seed, _host_id()),
            new_runtime_id=compute_runtime_id(same_seed, _host_id()),
            new_seed=same_seed,
            host_id=_host_id(),
            machine_name=MachineName("gpu-01"),
            agent_mode="daemon",
            loop_interval_s=2.0,
            archive_dir_name="same-same",
            started_at=_UTC,
            updated_at=_UTC,
        )
    assert tx_exc.value.code == "unchanged_runtime_id"
    assert MachineIdentity(paths).load_readonly().runtime_id.value == rid  # type: ignore[union-attr]


def test_r2_03_surviving_generation_blocks_unchanged_and_conflicting_runtime_id(tmp_path: Path) -> None:
    same_seed = "1" * 64
    fresh_seed = "f" * 64
    # (a) identity.json deleted while current-generation.json + lifecycle + valid empty lease remain.
    p_missing = _paths(tmp_path, "missing-id")
    rid_missing = _install_healthy(p_missing, seed=same_seed, machine_name="gpu-01")
    p_missing.identity_file.unlink()
    before_gen = p_missing.current_generation_file.read_bytes()
    with pytest.raises(MachineIdentityError) as exc_info:
        IdentityReplacementStore(p_missing).replace_identity(seed=same_seed, machine_name=MachineName("gpu-02"))
    assert exc_info.value.code == "unchanged_runtime_id"
    assert p_missing.current_generation_file.read_bytes() == before_gen
    assert not p_missing.replacement_transaction_file.exists()

    # (b) identity.json corrupt while current-generation.json remains: same seed rejected, fresh seed succeeds.
    p_corrupt = _paths(tmp_path, "corrupt-id")
    _install_healthy(p_corrupt, seed=same_seed, machine_name="gpu-01")
    p_corrupt.identity_file.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(MachineIdentityError) as corrupt_exc:
        IdentityReplacementStore(p_corrupt).replace_identity(seed=same_seed, machine_name=MachineName("gpu-02"))
    assert corrupt_exc.value.code == "unchanged_runtime_id"
    assert not p_corrupt.replacement_transaction_file.exists()

    outcome = IdentityReplacementStore(p_corrupt).replace_identity(
        seed=fresh_seed, machine_name=MachineName("gpu-02"), transaction_id=OperationId("tx-fresh-after-corrupt")
    )
    assert outcome.old_runtime_id is not None and outcome.old_runtime_id.value == rid_missing
    assert outcome.new_runtime_id == compute_runtime_id(fresh_seed, _host_id())
    assert diagnose_machine_identity(p_corrupt).status == "healthy"

    # (c) conflicting current-generation.json vs agent/lifecycle.json fails closed.
    p_conflict = _paths(tmp_path, "conflict-id")
    _install_healthy(p_conflict, seed=same_seed, machine_name="gpu-01")
    other_rid = compute_runtime_id("9" * 64, _host_id())
    life_payload = json.loads(p_conflict.agent_lifecycle_file.read_text(encoding="utf-8"))
    life_payload["runtime_id"] = other_rid.value
    _write_json(p_conflict.agent_lifecycle_file, life_payload)
    with read_only_guard("test_diag_conflicting_rids"):
        diag = diagnose_machine_identity(p_conflict)
    assert diag.status == "legacy_or_conflict"
    assert any(reason.code == "conflicting_runtime_identity" for reason in diag.blockers)
    with pytest.raises(MachineIdentityError) as conflict_exc:
        IdentityReplacementStore(p_conflict).replace_identity(seed=fresh_seed, machine_name=MachineName("gpu-02"))
    assert conflict_exc.value.code == "conflicting_runtime_identity"
    assert not p_conflict.replacement_transaction_file.exists()


def test_r2_04_hardlinked_worker_slot_fails_closed(tmp_path: Path) -> None:
    paths = _paths(tmp_path, "hardlink-slot")
    _install_healthy(paths)
    paths.isolation_dir.mkdir(parents=True, exist_ok=True)
    slot2 = paths.isolation_dir / "worker-slot-2.lock"
    slot2.touch()
    os.chmod(slot2, 0o600)
    hardlink = tmp_path / "slot2-hardlink"
    os.link(slot2, hardlink)

    with read_only_guard("test_diag_hardlink_slot"):
        diag = diagnose_machine_identity(paths)
    assert diag.status == "corrupt"
    assert any(reason.code == "worker_slot_corrupt" for reason in diag.blockers)
    assert "worker_slot_corrupt:worker-slot-2.lock" in diag.issues

    with pytest.raises(MachineIdentityError, match="worker_slot_corrupt:worker-slot-2.lock") as exc_info:
        IdentityReplacementStore(paths).replace_identity(seed="8" * 64)
    assert exc_info.value.code == "worker_slot_corrupt"
    assert not paths.replacement_transaction_file.exists()
