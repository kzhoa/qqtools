"""Integration tests for lock-held internal helpers in ``qexp_v2.machine``."""

from __future__ import annotations

import json
from dataclasses import replace as dataclass_replace
from pathlib import Path
from types import MappingProxyType

import pytest

from qqtools.plugins.qexp.kernel import (
    ExpectedRevision,
    HostId,
    Incarnation,
    MachineName,
    OperationId,
    PrincipalCapabilities,
    ProjectId,
    Revision,
)
from qqtools.plugins.qexp.machine.capacity import CapacityLedger, LocalAdmissionLockRank
from qqtools.plugins.qexp.machine.config import AgentConfig, LocalConfigLockRank, MachineConfigStore
from qqtools.plugins.qexp.machine.errors import (
    LifecycleStateCorruptError,
    MachineConfigError,
    MachineIdentityError,
    RecoveryMutationBlocked,
    RegistryError,
)
from qqtools.plugins.qexp.machine.identity import MachineIdentity, compute_runtime_id, lifecycle_bootstrap_marker_path
from qqtools.plugins.qexp.machine.lifecycle import AgentLifecycleStore, LocalLifecycleLockRank
from qqtools.plugins.qexp.machine.paths import MachinePaths
from qqtools.plugins.qexp.machine.registry import (
    ActiveRecoveryFence,
    LocalRegistryLockRank,
    ProjectBinding,
    ProjectRegistry,
    RegistrySnapshot,
    VerifiedCanonicalSharedRoot,
    verify_canonical_shared_root,
)
from qqtools.plugins.qexp.storage import (
    LockHierarchy,
    LockKey,
    LockOrderViolationError,
    forbid_root_io_guard,
    read_host_machine_id,
)

_UTC = "2026-12-21T08:30:00Z"


def _write_replacement_tx(paths: MachinePaths, *, stage: str, new_runtime_id: str) -> None:
    paths.root.mkdir(parents=True, exist_ok=True)
    paths.replacement_transaction_file.write_text(
        json.dumps({"schema_version": 2, "stage": stage, "new_runtime_id": new_runtime_id}),
        encoding="utf-8",
    )


def test_locked_helpers_reject_unlocked_callers(tmp_path: Path) -> None:
    paths = MachinePaths(tmp_path / "runtime", allow_volatile_for_test=True)
    identity_store = MachineIdentity(paths)
    lifecycle_store = AgentLifecycleStore(paths)
    config_store = MachineConfigStore(paths)
    registry = ProjectRegistry(paths)
    ledger = CapacityLedger(paths)

    seed = "a" * 64
    host_id = HostId(read_host_machine_id())
    rid = compute_runtime_id(seed, host_id)
    pid = ProjectId("proj-0001")
    shared_root = str((tmp_path / "shared" / ".qexp").resolve())
    binding = ProjectBinding(
        project_id=pid,
        shared_root=shared_root,
        machine_name=MachineName("gpu-01"),
        enabled=True,
        binding_generation=Incarnation("gen-1"),
        runtime_id=rid,
        runtime_root=str(paths.root),
    )

    with pytest.raises(LockOrderViolationError):
        identity_store.publish_replacement_identity_locked(
            seed=seed,
            host_id=host_id,
            runtime_id=rid,
            previous_runtime_id=None,
            published_at=_UTC,
        )
    with pytest.raises(LockOrderViolationError):
        lifecycle_store.initialize_for_replacement_locked(
            runtime_id=rid,
            registry_revision=Revision(1),
            now_iso=_UTC,
        )
    with pytest.raises(LockOrderViolationError):
        config_store.write_replacement_config_locked(
            AgentConfig(
                schema_version=2,
                revision=Revision(1),
                machine_name=MachineName("gpu-01"),
                agent_mode="daemon",
                updated_at=_UTC,
            ),
            runtime_id=rid,
        )
    with pytest.raises(LockOrderViolationError):
        registry.write_replacement_snapshot_locked(
            RegistrySnapshot(revision=Revision(1), bindings=(), active_recoveries=MappingProxyType({})),
            runtime_id=rid,
        )
    with pytest.raises(LockOrderViolationError):
        registry.commit_recovery_transition_locked(
            operation_id=OperationId("op-rec-01"),
            project_id=pid,
            expected_revision=ExpectedRevision(Revision(1)),
            expected_old=binding,
            next_binding=binding,
            next_fence=None,
        )
    with pytest.raises(LockOrderViolationError):
        ledger.binding_blockers_locked(pid)
    with pytest.raises(LockOrderViolationError):
        ledger.initialize_preemptible_lease_slot_locked(
            capabilities=PrincipalCapabilities.MUTATE_CAPACITY,
        )


def test_replacement_locked_helpers_enforce_archived_tx_and_reject_stale_artifacts(tmp_path: Path) -> None:
    paths = MachinePaths(tmp_path / "runtime", allow_volatile_for_test=True)
    paths.root.mkdir(parents=True)
    identity_store = MachineIdentity(paths)
    lifecycle_store = AgentLifecycleStore(paths)
    config_store = MachineConfigStore(paths)
    registry = ProjectRegistry(paths)

    seed = "e" * 64
    host_id = HostId(read_host_machine_id())
    rid = compute_runtime_id(seed, host_id)
    other_rid = compute_runtime_id("f" * 64, host_id)
    cfg = AgentConfig(
        schema_version=2,
        revision=Revision(1),
        machine_name=MachineName("gpu-01"),
        agent_mode="daemon",
        updated_at=_UTC,
    )
    empty_snap = RegistrySnapshot(revision=Revision(1), bindings=(), active_recoveries=MappingProxyType({}))

    locks = LockHierarchy()
    k15 = LockKey("local", int(LocalLifecycleLockRank.AGENT_LIFECYCLE), paths.agent_lifecycle_lock)
    k20 = LockKey("local", int(LocalConfigLockRank.CONFIG), paths.config_lock)
    k30 = LockKey("local", int(LocalRegistryLockRank.REGISTRY), paths.registry_lock)

    with locks.exclusive(k15, create=True), locks.exclusive(k20, create=True), locks.exclusive(k30, create=True):
        # Missing replacement transaction rejected across all replacement entrypoints.
        with pytest.raises(MachineIdentityError, match="Replacement transaction"):
            identity_store.publish_replacement_identity_locked(
                seed=seed,
                host_id=host_id,
                runtime_id=rid,
                previous_runtime_id=None,
                published_at=_UTC,
            )
        with pytest.raises(LifecycleStateCorruptError, match="Replacement transaction"):
            lifecycle_store.initialize_for_replacement_locked(
                runtime_id=rid,
                registry_revision=Revision(1),
                now_iso=_UTC,
            )
        with pytest.raises(MachineConfigError, match="Replacement transaction"):
            config_store.write_replacement_config_locked(cfg, runtime_id=rid)
        with pytest.raises(RegistryError, match="Replacement transaction"):
            registry.write_replacement_snapshot_locked(empty_snap, runtime_id=rid)

        # Float schema_version (2.0) rejected strictly.
        paths.replacement_transaction_file.write_text(
            json.dumps({"schema_version": 2.0, "stage": "archived", "new_runtime_id": rid.value}),
            encoding="utf-8",
        )
        with pytest.raises(MachineIdentityError, match="schema_version must be integer"):
            identity_store.publish_replacement_identity_locked(
                seed=seed,
                host_id=host_id,
                runtime_id=rid,
                previous_runtime_id=None,
                published_at=_UTC,
            )

        # Wrong stage ('staged' instead of 'archived') rejected.
        _write_replacement_tx(paths, stage="staged", new_runtime_id=rid.value)
        with pytest.raises(MachineIdentityError, match="stage must be 'archived'"):
            identity_store.publish_replacement_identity_locked(
                seed=seed,
                host_id=host_id,
                runtime_id=rid,
                previous_runtime_id=None,
                published_at=_UTC,
            )

        # Mismatched target runtime_id rejected.
        _write_replacement_tx(paths, stage="archived", new_runtime_id=other_rid.value)
        with pytest.raises(MachineIdentityError, match="new_runtime_id"):
            identity_store.publish_replacement_identity_locked(
                seed=seed,
                host_id=host_id,
                runtime_id=rid,
                previous_runtime_id=None,
                published_at=_UTC,
            )

        # Stale .bootstrap-pending marker rejected even with archived tx.
        _write_replacement_tx(paths, stage="archived", new_runtime_id=rid.value)
        marker = lifecycle_bootstrap_marker_path(paths)
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text('{"schema_version":2}', encoding="utf-8")
        with pytest.raises(MachineIdentityError, match="Stale .bootstrap-pending"):
            identity_store.publish_replacement_identity_locked(
                seed=seed,
                host_id=host_id,
                runtime_id=rid,
                previous_runtime_id=None,
                published_at=_UTC,
            )
        with pytest.raises(LifecycleStateCorruptError, match="Stale .bootstrap-pending"):
            lifecycle_store.initialize_for_replacement_locked(
                runtime_id=rid,
                registry_revision=Revision(1),
                now_iso=_UTC,
            )
        marker.unlink()

        # Unarchived previous-generation preemptible-lease.json rejected.
        paths.preemptible_lease_file.write_text(
            json.dumps({"schema_version": 2, "runtime_id": other_rid.value}),
            encoding="utf-8",
        )
        with pytest.raises(MachineIdentityError, match="different runtime_id"):
            identity_store.publish_replacement_identity_locked(
                seed=seed,
                host_id=host_id,
                runtime_id=rid,
                previous_runtime_id=None,
                published_at=_UTC,
            )
        with pytest.raises(LifecycleStateCorruptError, match="different runtime_id"):
            lifecycle_store.initialize_for_replacement_locked(
                runtime_id=rid,
                registry_revision=Revision(1),
                now_iso=_UTC,
            )
        paths.preemptible_lease_file.unlink()


def test_replacement_chain_supports_crash_resume_at_lifecycle_and_slot_boundaries(tmp_path: Path) -> None:
    paths = MachinePaths(tmp_path / "runtime", allow_volatile_for_test=True)
    paths.root.mkdir(parents=True)
    paths.archives_dir.mkdir(parents=True)

    identity_store = MachineIdentity(paths)
    lifecycle_store = AgentLifecycleStore(paths)
    config_store = MachineConfigStore(paths)
    registry = ProjectRegistry(paths)
    ledger = CapacityLedger(paths)

    seed = "b" * 64
    host_id = HostId(read_host_machine_id())
    rid = compute_runtime_id(seed, host_id)
    prev_rid = compute_runtime_id("c" * 64, host_id)
    _write_replacement_tx(paths, stage="archived", new_runtime_id=rid.value)

    locks = LockHierarchy()
    k15 = LockKey("local", int(LocalLifecycleLockRank.AGENT_LIFECYCLE), paths.agent_lifecycle_lock)
    k20 = LockKey("local", int(LocalConfigLockRank.CONFIG), paths.config_lock)
    k30 = LockKey("local", int(LocalRegistryLockRank.REGISTRY), paths.registry_lock)
    k40 = LockKey("local", int(LocalAdmissionLockRank.LOCAL_ADMISSION), paths.local_admission_lock)

    def _run_chain(*, stop_before_slot: bool = False) -> None:
        with (
            locks.exclusive(k15, create=True),
            locks.exclusive(k20, create=True),
            locks.exclusive(k30, create=True),
            locks.exclusive(k40, create=True),
        ):
            rec, gen = identity_store.publish_replacement_identity_locked(
                seed=seed,
                host_id=host_id,
                runtime_id=rid,
                previous_runtime_id=prev_rid,
                published_at=_UTC,
            )
            assert rec.runtime_id == rid
            assert gen.previous_runtime_id == prev_rid

            cfg = config_store.write_replacement_config_locked(
                AgentConfig(
                    schema_version=2,
                    revision=Revision(1),
                    machine_name=MachineName("gpu-02"),
                    agent_mode="daemon",
                    updated_at=_UTC,
                ),
                runtime_id=rid,
            )
            assert cfg.machine_name == MachineName("gpu-02")

            snap = registry.write_replacement_snapshot_locked(
                RegistrySnapshot(revision=Revision(1), bindings=(), active_recoveries=MappingProxyType({})),
                runtime_id=rid,
            )
            assert snap.revision == Revision(1)

            life = lifecycle_store.initialize_for_replacement_locked(
                runtime_id=rid,
                registry_revision=snap.revision,
                now_iso=_UTC,
            )
            assert life.state == "STOPPED"
            assert life.startup_sequence == 1

            if stop_before_slot:
                return

            slot = ledger.initialize_preemptible_lease_slot_locked(
                capabilities=PrincipalCapabilities.MUTATE_CAPACITY,
            )
            assert slot.runtime_id == rid
            assert slot.runtime_generation == 1
            assert slot.lease is None

    # Crash right after lifecycle.json is written (before preemptible-lease.json exists).
    _run_chain(stop_before_slot=True)
    assert paths.agent_lifecycle_file.is_file()
    assert not paths.preemptible_lease_file.exists()

    # Full replay resumes idempotently and finishes creating preemptible-lease.json.
    _run_chain(stop_before_slot=False)
    assert paths.preemptible_lease_file.is_file()
    assert identity_store.read_preemptible_lease_bootstrap_readonly() is None

    # Replaying again when slot already exists is also idempotent.
    _run_chain(stop_before_slot=False)
    locks.assert_stack_empty()

    # Non-initial lifecycle (different registry_revision) is still rejected.
    with locks.exclusive(k15, create=True):
        with pytest.raises(LifecycleStateCorruptError, match="non-initial state"):
            lifecycle_store.initialize_for_replacement_locked(
                runtime_id=rid,
                registry_revision=Revision(2),
                now_iso=_UTC,
            )

    # Deleting preemptible-lease.json after bootstrap marker was consumed must fail closed
    # (never re-mint bootstrap marker or recreate slot even while tx remains 'archived').
    paths.preemptible_lease_file.unlink()
    assert identity_store.read_preemptible_lease_bootstrap_readonly() is None
    with pytest.raises(LifecycleStateCorruptError, match="refusing to re-mint bootstrap marker"):
        _run_chain(stop_before_slot=False)
    assert not paths.preemptible_lease_file.exists()
    assert identity_store.read_preemptible_lease_bootstrap_readonly() is None


def test_replacement_snapshot_blocks_active_recoveries_and_requires_verified_roots(tmp_path: Path) -> None:
    paths = MachinePaths(tmp_path / "runtime", allow_volatile_for_test=True)
    shared_root_path = tmp_path / "shared" / ".qexp"
    shared_root_path.mkdir(parents=True)

    registry = ProjectRegistry(paths)
    pid = ProjectId("proj-fence-01")
    op_id = OperationId("op-fence-01")
    ident = MachineIdentity(paths).load_or_initialize()
    rid = ident.runtime_id

    binding = ProjectBinding(
        project_id=pid,
        shared_root=str(shared_root_path),
        machine_name=MachineName("gpu-01"),
        enabled=False,
        binding_generation=Incarnation("gen-1"),
        runtime_id=rid,
        runtime_root=str(paths.root),
    )
    snap0 = registry.upsert_binding(binding)
    _write_replacement_tx(paths, stage="archived", new_runtime_id=rid.value)
    assert isinstance(snap0, RegistrySnapshot)
    fence = ActiveRecoveryFence(operation_id=op_id, phase="awaiting_precheck")
    fenced_snap = registry.commit_recovery_transition(
        operation_id=op_id,
        project_id=pid,
        expected_revision=ExpectedRevision(snap0.revision),
        expected_old=binding,
        next_binding=binding,
        next_fence=fence,
        blocking=True,
    )
    assert isinstance(fenced_snap, RegistrySnapshot)
    before_bytes = paths.projects_registry_file.read_bytes()

    locks = LockHierarchy()
    k30 = LockKey("local", int(LocalRegistryLockRank.REGISTRY), paths.registry_lock)
    with locks.exclusive(k30, create=True):
        # Cannot wipe out active_recoveries on disk; file remains untouched.
        with pytest.raises(RecoveryMutationBlocked):
            registry.write_replacement_snapshot_locked(
                RegistrySnapshot(revision=Revision(1), bindings=(), active_recoveries=MappingProxyType({})),
                runtime_id=rid,
            )
        assert paths.projects_registry_file.read_bytes() == before_bytes

        # Replacement snapshot carrying active_recoveries is also forbidden.
        with pytest.raises(RegistryError, match="must not carry active_recoveries"):
            registry.write_replacement_snapshot_locked(
                RegistrySnapshot(
                    revision=Revision(1),
                    bindings=(),
                    active_recoveries=MappingProxyType({pid: fence}),
                ),
                runtime_id=rid,
            )

    # Clear recovery fence, then verify shared_root token enforcement on replacement snapshot.
    cleared = registry.commit_recovery_transition(
        operation_id=op_id,
        project_id=pid,
        expected_revision=ExpectedRevision(fenced_snap.revision),
        expected_old=binding,
        next_binding=binding,
        next_fence=None,
        blocking=True,
    )
    assert isinstance(cleared, RegistrySnapshot)

    verified_token = verify_canonical_shared_root(shared_root_path)
    with pytest.raises(RegistryError, match="verify_canonical_shared_root"):
        VerifiedCanonicalSharedRoot(str(shared_root_path), _seal=object())
    # Token cannot be rebound via dataclasses.replace() or normal attribute mutation.
    with pytest.raises(TypeError):
        dataclass_replace(verified_token, path="/tmp/rebound")  # type: ignore[type-var]
    with pytest.raises(AttributeError):
        verified_token.path = "/tmp/rebound"  # type: ignore[misc]
    # Even low-level _path tampering breaks the bound-seal path check at replacement & recovery sites.
    tampered_token = verify_canonical_shared_root(shared_root_path)
    object.__setattr__(tampered_token, "_path", str(tmp_path / "tampered" / ".qexp"))
    tampered_binding = ProjectBinding(
        project_id=pid,
        shared_root=str(tmp_path / "tampered" / ".qexp"),
        machine_name=MachineName("gpu-01"),
        enabled=False,
        binding_generation=Incarnation("gen-1"),
        runtime_id=rid,
        runtime_root=str(paths.root),
    )

    with locks.exclusive(k30, create=True):
        with pytest.raises(RegistryError, match="VerifiedCanonicalSharedRoot"):
            registry.write_replacement_snapshot_locked(
                RegistrySnapshot(revision=Revision(1), bindings=(binding,), active_recoveries=MappingProxyType({})),
                runtime_id=rid,
            )
        with pytest.raises(RegistryError, match="VerifiedCanonicalSharedRoot"):
            registry.write_replacement_snapshot_locked(
                RegistrySnapshot(
                    revision=Revision(1), bindings=(tampered_binding,), active_recoveries=MappingProxyType({})
                ),
                runtime_id=rid,
                verified_shared_roots={pid: tampered_token},
            )
        written = registry.write_replacement_snapshot_locked(
            RegistrySnapshot(revision=Revision(1), bindings=(binding,), active_recoveries=MappingProxyType({})),
            runtime_id=rid,
            verified_shared_roots={pid: verified_token},
        )
        assert written.bindings == (binding,)


def test_recovery_chain_under_30_40_enforces_verified_changed_root_and_zero_shared_io(tmp_path: Path) -> None:
    paths = MachinePaths(tmp_path / "runtime", allow_volatile_for_test=True)
    shared_root_a = tmp_path / "shared-a" / ".qexp"
    shared_root_b = tmp_path / "shared-b" / ".qexp"
    shared_root_a.mkdir(parents=True)
    shared_root_b.mkdir(parents=True)
    symlink_root = tmp_path / "shared-link"
    symlink_root.symlink_to(shared_root_b)

    with pytest.raises(RegistryError, match="symlink component"):
        verify_canonical_shared_root(symlink_root)
    verified_b = verify_canonical_shared_root(shared_root_b)
    tampered_b = verify_canonical_shared_root(shared_root_b)
    object.__setattr__(tampered_b, "_path", str(symlink_root))

    registry = ProjectRegistry(paths)
    ledger = CapacityLedger(paths)
    pid = ProjectId("proj-rec-01")
    op_id = OperationId("op-rec-01")
    rid = MachineIdentity(paths).load_or_initialize().runtime_id

    initial_binding = ProjectBinding(
        project_id=pid,
        shared_root=str(shared_root_a),
        machine_name=MachineName("gpu-01"),
        enabled=False,
        binding_generation=Incarnation("gen-1"),
        runtime_id=rid,
        runtime_root=str(paths.root),
    )
    snap0 = registry.upsert_binding(initial_binding)
    assert isinstance(snap0, RegistrySnapshot)

    changed_binding = ProjectBinding(
        project_id=pid,
        shared_root=str(shared_root_b),
        machine_name=MachineName("gpu-01"),
        enabled=False,
        binding_generation=Incarnation("gen-2"),
        runtime_id=rid,
        runtime_root=str(paths.root),
    )
    symlink_binding = ProjectBinding(
        project_id=pid,
        shared_root=str(symlink_root),
        machine_name=MachineName("gpu-01"),
        enabled=False,
        binding_generation=Incarnation("gen-2"),
        runtime_id=rid,
        runtime_root=str(paths.root),
    )
    fence = ActiveRecoveryFence(operation_id=op_id, phase="awaiting_precheck")

    locks = LockHierarchy()
    k30 = LockKey("local", int(LocalRegistryLockRank.REGISTRY), paths.registry_lock)
    k40 = LockKey("local", int(LocalAdmissionLockRank.LOCAL_ADMISSION), paths.local_admission_lock)

    with forbid_root_io_guard([shared_root_a, shared_root_b], reason="test_recovery_locked_no_shared_io"):
        with locks.exclusive(k30, create=True), locks.exclusive(k40, blocking=False, create=True) as acq40:
            assert acq40.acquired
            assert ledger.binding_blockers_locked(pid) == ()

            # Unverified changed root (including symlink) rejected without touching shared FS.
            with pytest.raises(RegistryError, match="VerifiedCanonicalSharedRoot"):
                registry.commit_recovery_transition_locked(
                    operation_id=op_id,
                    project_id=pid,
                    expected_revision=ExpectedRevision(snap0.revision),
                    expected_old=initial_binding,
                    next_binding=symlink_binding,
                    next_fence=fence,
                )
            with pytest.raises(RegistryError, match="VerifiedCanonicalSharedRoot"):
                registry.commit_recovery_transition_locked(
                    operation_id=op_id,
                    project_id=pid,
                    expected_revision=ExpectedRevision(snap0.revision),
                    expected_old=initial_binding,
                    next_binding=changed_binding,
                    next_fence=fence,
                )

            # Matching pre-verified token cannot be tampered to authorize another path.
            with pytest.raises(RegistryError, match="VerifiedCanonicalSharedRoot"):
                registry.commit_recovery_transition_locked(
                    operation_id=op_id,
                    project_id=pid,
                    expected_revision=ExpectedRevision(snap0.revision),
                    expected_old=initial_binding,
                    next_binding=symlink_binding,
                    next_fence=fence,
                    verified_shared_root=tampered_b,
                )

            # Matching pre-verified token succeeds with zero shared FS I/O inside local locks.
            snap1 = registry.commit_recovery_transition_locked(
                operation_id=op_id,
                project_id=pid,
                expected_revision=ExpectedRevision(snap0.revision),
                expected_old=initial_binding,
                next_binding=changed_binding,
                next_fence=fence,
                verified_shared_root=verified_b,
            )
            assert snap1.revision == snap0.revision.next()
            assert snap1.active_recoveries[pid] == fence

    locks.assert_stack_empty()
