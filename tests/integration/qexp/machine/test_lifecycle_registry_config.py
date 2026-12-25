"""Integration tests for ``qexp_v2.machine`` lifecycle, registry (ST-09), and config stores."""

from __future__ import annotations

import errno
import fcntl
import json
import os
import threading
from pathlib import Path
from types import MappingProxyType

import pytest

from qqtools.plugins.qexp.kernel import (
    BootId,
    ExpectedRevision,
    HostId,
    Incarnation,
    InstanceId,
    MachineName,
    OperationId,
    ProjectId,
    ReasonRef,
    RequestId,
    Revision,
    RuntimeId,
)
from qqtools.plugins.qexp.machine.config import AgentConfig, LocalConfigLockRank, MachineConfigStore
from qqtools.plugins.qexp.machine.errors import (
    BusyLockYield,
    LifecycleStateCorruptError,
    MachineConfigError,
    MachineIdentityError,
    MachineReasonCode,
    RecoveryMutationBlocked,
    RegistryError,
)
from qqtools.plugins.qexp.machine.identity import MachineIdentity, compute_runtime_id, lifecycle_bootstrap_marker_path
from qqtools.plugins.qexp.machine.lifecycle import (
    AgentLifecycleStore,
    LifecycleHandoffRecord,
    LifecycleHandover,
    LifecycleOwner,
    LocalLifecycleLockRank,
)
from qqtools.plugins.qexp.machine.paths import MACHINE_SCHEMA_VERSION, MachinePaths
from qqtools.plugins.qexp.machine.registry import (
    ActiveRecoveryFence,
    LocalRegistryLockRank,
    ProjectBinding,
    ProjectRegistry,
    RegistrySnapshot,
    validate_canonical_shared_root,
)
from qqtools.plugins.qexp.storage import (
    LockHierarchy,
    LockKey,
    LockMode,
    observe_lock_contention,
    os_env,
    read_host_machine_id,
    read_only_guard,
)

NOW = "2026-12-21T00:00:00Z"
LATER = "2026-12-21T00:05:00Z"
RUNTIME_ID = RuntimeId("a" * 64)
BOOT_ID = BootId("550e8400-e29b-41d4-a716-446655440000")
INST_1 = InstanceId("1" * 32)
INST_2 = InstanceId("2" * 32)
INST_3 = InstanceId("3" * 32)
GEN_1 = Incarnation("gen-1")
GEN_2 = Incarnation("gen-2")
PROJ_A = ProjectId("proj-a")
PROJ_B = ProjectId("proj-b")
NODE_A = MachineName("node-a")
NODE_B = MachineName("node-b")
OP_1 = OperationId("op-rec-1")
OP_2 = OperationId("op-rec-2")


def _host_local_persistent(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_classify(path: str | Path, *, mountinfo_text: str | None = None) -> os_env.MountClassification:
        return os_env.MountClassification(
            fstype="ext4",
            mount_point="/",
            locality="local_persistent",
            is_overlay=False,
        )

    monkeypatch.setattr(os_env, "classify_filesystem_mount", _fake_classify)


def _make_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str = "runtime") -> MachinePaths:
    _host_local_persistent(monkeypatch)
    root = tmp_path / name
    return MachinePaths.resolve(root)


def _make_owner(instance_id: InstanceId = INST_1, pid: int = 1234, start_ticks: int = 5678) -> LifecycleOwner:
    return LifecycleOwner(instance_id=instance_id, boot_id=BOOT_ID, pid=pid, start_ticks=start_ticks)


def _make_binding(
    project_id: ProjectId,
    shared_root: str | Path,
    *,
    runtime_root: Path,
    machine_name: MachineName = NODE_A,
    enabled: bool = True,
    binding_generation: Incarnation = GEN_1,
    runtime_id: RuntimeId = RUNTIME_ID,
    recovery_operation_id: OperationId | None = None,
    recovery_previous_generation: Incarnation | None = None,
    recovery_confirmed_at: str | None = None,
) -> ProjectBinding:
    return ProjectBinding(
        project_id=project_id,
        shared_root=os.fspath(shared_root),
        machine_name=machine_name,
        enabled=enabled,
        binding_generation=binding_generation,
        runtime_id=runtime_id,
        runtime_root=os.fspath(runtime_root),
        recovery_operation_id=recovery_operation_id,
        recovery_previous_generation=recovery_previous_generation,
        recovery_confirmed_at=recovery_confirmed_at,
    )


def _hold_flock_in_background(lock_path: Path) -> tuple[threading.Event, threading.Event, threading.Thread]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    acquired = threading.Event()
    release = threading.Event()

    def _worker() -> None:
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            acquired.set()
            release.wait(timeout=5.0)
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    assert acquired.wait(timeout=2.0)
    return acquired, release, thread


def test_lock_rank_enum_values() -> None:
    assert int(LocalLifecycleLockRank.AGENT_LIFECYCLE) == 15
    assert int(LocalConfigLockRank.CONFIG) == 20
    assert int(LocalRegistryLockRank.REGISTRY) == 30
    assert LocalLifecycleLockRank.AGENT_LIFECYCLE < LocalConfigLockRank.CONFIG < LocalRegistryLockRank.REGISTRY


# ---------------------------------------------------------------------------
# AgentLifecycleStore
# ---------------------------------------------------------------------------


def test_lifecycle_fresh_init_monotonic_and_readonly_guard(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths = _make_paths(monkeypatch, tmp_path, "life-fresh")
    store = AgentLifecycleStore(paths)

    with read_only_guard("test_fresh_lifecycle"):
        assert store.read_lifecycle_readonly() is None
    assert not paths.root.exists()

    init = store.initialize_fresh(runtime_id=RUNTIME_ID, registry_revision=Revision(0), now_iso=NOW)
    assert isinstance(init, LifecycleHandoffRecord)
    assert init.schema_version == MACHINE_SCHEMA_VERSION
    assert init.state == "STOPPED"
    assert init.startup_sequence == 1
    assert init.owner is None
    assert init.exiting_from_wake_turn is None

    with pytest.raises(LifecycleStateCorruptError):
        store.initialize_fresh(runtime_id=RUNTIME_ID, registry_revision=Revision(0), now_iso=NOW)

    start_1 = store.enter_starting(
        runtime_id=RUNTIME_ID,
        owner=_make_owner(INST_1, pid=101),
        registry_revision=Revision(1),
        now_iso=NOW,
    )
    assert isinstance(start_1, LifecycleHandoffRecord)
    assert start_1.state == "STARTING"
    assert start_1.startup_sequence == 2
    assert start_1.owner == _make_owner(INST_1, pid=101)

    start_2 = store.enter_starting(
        runtime_id=RUNTIME_ID,
        owner=_make_owner(INST_2, pid=102),
        registry_revision=Revision(2),
        now_iso=LATER,
    )
    assert isinstance(start_2, LifecycleHandoffRecord)
    assert start_2.startup_sequence == 3

    active = store.locked_update(
        lambda cur: (
            LifecycleHandoffRecord(
                schema_version=2,
                state="ACTIVE",
                runtime_id=RUNTIME_ID,
                startup_sequence=cur.startup_sequence,
                registry_revision=Revision(2),
                exiting_from_wake_turn=None,
                owner=_make_owner(INST_2, pid=102),
                owner_exited=False,
                handover=None,
                updated_at=LATER,
            )
            if cur is not None
            else None
        )
    )
    assert isinstance(active, LifecycleHandoffRecord)
    assert active.state == "ACTIVE"
    assert active.startup_sequence == 3

    handover = LifecycleHandover(
        activator_principal="cli",
        activation_request_id=RequestId("req-1"),
        activator_boot_id=BOOT_ID,
        activator_pid=999,
        activator_start_ticks=42,
        claimed_at=LATER,
    )
    exiting = store.locked_update(
        lambda cur: (
            LifecycleHandoffRecord(
                schema_version=2,
                state="EXITING",
                runtime_id=RUNTIME_ID,
                startup_sequence=cur.startup_sequence,
                registry_revision=Revision(2),
                exiting_from_wake_turn=7,
                owner=cur.owner,
                owner_exited=False,
                handover=handover,
                updated_at=LATER,
            )
            if cur is not None
            else None
        )
    )
    assert isinstance(exiting, LifecycleHandoffRecord)
    assert exiting.state == "EXITING"
    assert exiting.exiting_from_wake_turn == 7
    assert exiting.handover == handover

    with pytest.raises(LifecycleStateCorruptError, match="monotonically non-decreasing"):
        store.locked_update(
            lambda cur: (
                LifecycleHandoffRecord(
                    schema_version=2,
                    state="STOPPED",
                    runtime_id=RUNTIME_ID,
                    startup_sequence=cur.startup_sequence - 1,
                    registry_revision=Revision(2),
                    exiting_from_wake_turn=None,
                    owner=None,
                    owner_exited=True,
                    handover=None,
                    updated_at=LATER,
                )
                if cur is not None
                else None
            )
        )

    assert store.locked_update(lambda _cur: None) is None

    with read_only_guard("test_readonly_lifecycle"):
        loaded = store.read_lifecycle_readonly()
    assert loaded == exiting


def test_lifecycle_enter_starting_on_fresh_starts_at_one(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths = _make_paths(monkeypatch, tmp_path, "life-direct-start")
    store = AgentLifecycleStore(paths)
    rec = store.enter_starting(
        runtime_id=RUNTIME_ID,
        owner=_make_owner(INST_1),
        registry_revision=Revision(0),
        now_iso=NOW,
    )
    assert isinstance(rec, LifecycleHandoffRecord)
    assert rec.startup_sequence == 1

    rec2 = store.enter_starting(
        runtime_id=RUNTIME_ID,
        owner=_make_owner(INST_3),
        registry_revision=Revision(0),
        now_iso=LATER,
    )
    assert isinstance(rec2, LifecycleHandoffRecord)
    assert rec2.startup_sequence == 2


def test_lifecycle_non_fresh_missing_corrupt_and_symlink_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths = _make_paths(monkeypatch, tmp_path, "life-nonfresh")
    MachineIdentity(paths).load_or_initialize(now_iso=NOW)
    assert paths.identity_file.exists()
    assert not paths.agent_lifecycle_file.exists()

    store = AgentLifecycleStore(paths)
    with pytest.raises(LifecycleStateCorruptError):
        store.read_lifecycle_readonly()
    with pytest.raises(LifecycleStateCorruptError):
        store.enter_starting(
            runtime_id=RUNTIME_ID,
            owner=_make_owner(INST_1),
            registry_revision=Revision(0),
            now_iso=NOW,
        )

    # Corrupt JSON
    paths.agent_dir.mkdir(parents=True, exist_ok=True)
    paths.agent_lifecycle_file.write_text("{bad json", encoding="utf-8")
    with pytest.raises(LifecycleStateCorruptError):
        store.read_lifecycle_readonly()

    # startup_sequence < 1
    bad_payload = {
        "schema_version": 2,
        "state": "STOPPED",
        "runtime_id": RUNTIME_ID.value,
        "startup_sequence": 0,
        "registry_revision": 0,
        "exiting_from_wake_turn": None,
        "local_wake_turn": 0,
        "owner": None,
        "owner_exited": False,
        "handover": None,
        "updated_at": NOW,
    }
    paths.agent_lifecycle_file.write_text(json.dumps(bad_payload), encoding="utf-8")
    with pytest.raises(LifecycleStateCorruptError):
        store.read_lifecycle_readonly()

    # Unknown key
    extra_payload = dict(bad_payload, startup_sequence=1, unexpected=True)
    paths.agent_lifecycle_file.write_text(json.dumps(extra_payload), encoding="utf-8")
    with pytest.raises(LifecycleStateCorruptError):
        store.read_lifecycle_readonly()

    # Invalid state invariants (EXITING without wake turn; ACTIVE without owner)
    with pytest.raises(LifecycleStateCorruptError):
        LifecycleHandoffRecord(
            schema_version=2,
            state="EXITING",
            runtime_id=RUNTIME_ID,
            startup_sequence=1,
            registry_revision=Revision(0),
            exiting_from_wake_turn=None,
            owner=_make_owner(),
            owner_exited=False,
            handover=None,
            updated_at=NOW,
        )
    with pytest.raises(LifecycleStateCorruptError):
        LifecycleHandoffRecord(
            schema_version=2,
            state="ACTIVE",
            runtime_id=RUNTIME_ID,
            startup_sequence=1,
            registry_revision=Revision(0),
            exiting_from_wake_turn=None,
            owner=None,
            owner_exited=False,
            handover=None,
            updated_at=NOW,
        )

    # Symlink rejection
    target = tmp_path / "external_lifecycle.json"
    valid_payload = dict(bad_payload, startup_sequence=1)
    target.write_text(json.dumps(valid_payload), encoding="utf-8")
    paths.agent_lifecycle_file.unlink()
    paths.agent_lifecycle_file.symlink_to(target)
    with pytest.raises(LifecycleStateCorruptError):
        store.read_lifecycle_readonly()


def test_lifecycle_nonblocking_yields_busy(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    paths = _make_paths(monkeypatch, tmp_path, "life-busy")
    store = AgentLifecycleStore(paths)
    _, release, thread = _hold_flock_in_background(paths.agent_lifecycle_lock)
    try:
        result = store.initialize_fresh(
            runtime_id=RUNTIME_ID,
            registry_revision=Revision(0),
            now_iso=NOW,
            blocking=False,
        )
        assert isinstance(result, BusyLockYield)
        assert result.lock_name == "agent_lifecycle"
    finally:
        release.set()
        thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# ProjectRegistry (ST-09 closure)
# ---------------------------------------------------------------------------


def test_registry_st09_rejects_symlinks_and_uncanonical_shared_roots(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths = _make_paths(monkeypatch, tmp_path, "reg-st09")
    rid = MachineIdentity(paths).load_or_initialize().runtime_id
    registry = ProjectRegistry(paths)

    real_parent = tmp_path / "real-parent"
    real_qexp = real_parent / "proj" / ".qexp"
    real_qexp.mkdir(parents=True)

    # Symlinked leaf
    leaf_container = tmp_path / "leaf-proj"
    leaf_container.mkdir()
    symlink_leaf = leaf_container / ".qexp"
    symlink_leaf.symlink_to(real_qexp)

    # Symlinked intermediate parent directory
    symlink_parent = tmp_path / "link-parent"
    symlink_parent.symlink_to(real_parent)
    through_symlink_parent = symlink_parent / "proj" / ".qexp"

    bad_roots = [
        symlink_leaf,
        through_symlink_parent,
        "relative/proj/.qexp",
        f"{real_parent}/proj/../proj/.qexp",
        f"{real_parent}/./proj/.qexp",
        f"{real_parent}/proj/.qexp/",
        f"{real_parent}//proj/.qexp",
    ]
    for bad in bad_roots:
        with pytest.raises(RegistryError) as exc_info:
            validate_canonical_shared_root(bad)
        assert exc_info.value.reason == MachineReasonCode.UNCANONICAL_SHARED_ROOT.to_reason_ref()

    # upsert_binding must reject symlinked leaf and symlinked intermediate parent.
    with pytest.raises(RegistryError) as leaf_exc:
        registry.upsert_binding(_make_binding(PROJ_A, symlink_leaf, runtime_root=paths.root))
    assert leaf_exc.value.reason == MachineReasonCode.UNCANONICAL_SHARED_ROOT.to_reason_ref()

    with pytest.raises(RegistryError) as parent_exc:
        registry.upsert_binding(_make_binding(PROJ_A, through_symlink_parent, runtime_root=paths.root))
    assert parent_exc.value.reason == MachineReasonCode.UNCANONICAL_SHARED_ROOT.to_reason_ref()

    # Canonical zero-symlink root succeeds.
    snap = registry.upsert_binding(_make_binding(PROJ_A, real_qexp, runtime_root=paths.root, runtime_id=rid))
    assert isinstance(snap, RegistrySnapshot)
    assert snap.revision == Revision(1)
    assert snap.bindings[0].shared_root == os.fspath(real_qexp)
    assert not (paths.root / "inventory.json").exists()
    assert paths.projects_registry_file.exists()


def test_registry_crud_uniqueness_recovery_fence_and_readonly_guard(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths = _make_paths(monkeypatch, tmp_path, "reg-crud")
    registry = ProjectRegistry(paths)

    with read_only_guard("test_empty_registry"):
        empty = registry.load_snapshot()
        assert empty.revision == Revision(0)
        assert empty.bindings == ()
        assert registry.load_uncached().revision == Revision(0)
    assert not paths.root.exists()

    root_a = tmp_path / "pa" / ".qexp"
    root_b = tmp_path / "pb" / ".qexp"
    root_a.mkdir(parents=True)
    root_b.mkdir(parents=True)

    rid = MachineIdentity(paths).load_or_initialize().runtime_id
    binding_a = _make_binding(PROJ_A, root_a, runtime_root=paths.root, runtime_id=rid)
    binding_b = _make_binding(PROJ_B, root_b, runtime_root=paths.root, runtime_id=rid)

    snap1 = registry.upsert_binding(binding_b)
    assert isinstance(snap1, RegistrySnapshot)
    assert snap1.revision == Revision(1)

    snap2 = registry.upsert_binding(binding_a, expected_revision=ExpectedRevision(Revision(1)))
    assert isinstance(snap2, RegistrySnapshot)
    assert snap2.revision == Revision(2)
    assert [b.project_id for b in snap2.bindings] == [PROJ_A, PROJ_B]

    # Duplicate shared_root under a different project_id fails.
    with pytest.raises(RegistryError, match="already bound"):
        registry.upsert_binding(_make_binding(ProjectId("proj-c"), root_a, runtime_root=paths.root, runtime_id=rid))

    # resolve_selector by project_id and canonical path (including relative path with cwd).
    assert registry.resolve_selector(snap2, "proj-a") == binding_a
    assert registry.resolve_selector(snap2, root_b) == binding_b
    assert registry.resolve_selector(snap2, "pb/.qexp", cwd=tmp_path) == binding_b

    # set_enabled checks machine_name and expected_revision.
    with pytest.raises(RegistryError) as mismatch:
        registry.set_enabled(PROJ_A, False, expected_machine_name=NODE_B)
    assert mismatch.value.reason == MachineReasonCode.NAME_MISMATCH.to_reason_ref()

    with pytest.raises(RegistryError) as cas_err:
        registry.set_enabled(
            PROJ_A,
            False,
            expected_machine_name=NODE_A,
            expected_revision=ExpectedRevision(Revision(1)),
        )
    assert cas_err.value.reason == MachineReasonCode.CAS_CONFLICT.to_reason_ref()

    set_res = registry.set_enabled(PROJ_A, False, expected_machine_name=NODE_A)
    assert isinstance(set_res, tuple)
    snap3, disabled_a = set_res
    assert snap3.revision == Revision(3)
    assert disabled_a.enabled is False

    # Enter active recovery fence atomically via commit_recovery_transition.
    fenced_a = _make_binding(
        PROJ_A,
        root_a,
        runtime_root=paths.root,
        enabled=False,
        binding_generation=GEN_1,
        recovery_operation_id=OP_1,
    )
    snap4 = registry.commit_recovery_transition(
        operation_id=OP_1,
        project_id=PROJ_A,
        expected_revision=ExpectedRevision(Revision(3)),
        expected_old=disabled_a,
        next_binding=fenced_a,
        next_fence=ActiveRecoveryFence(operation_id=OP_1, phase="prepared"),
    )
    assert isinstance(snap4, RegistrySnapshot)
    assert snap4.revision == Revision(4)
    assert isinstance(snap4.active_recoveries, MappingProxyType)
    assert snap4.active_recoveries[PROJ_A].operation_id == OP_1

    # Ordinary mutations are blocked while recovery fence is active.
    with pytest.raises(RecoveryMutationBlocked):
        registry.upsert_binding(disabled_a)
    with pytest.raises(RecoveryMutationBlocked):
        registry.set_enabled(PROJ_A, True, expected_machine_name=NODE_A)
    with pytest.raises(RecoveryMutationBlocked):
        registry.remove_binding(PROJ_A)

    # Foreign operation_id cannot hijack active fence.
    with pytest.raises(RecoveryMutationBlocked):
        registry.commit_recovery_transition(
            operation_id=OP_2,
            project_id=PROJ_A,
            expected_revision=ExpectedRevision(Revision(4)),
            expected_old=fenced_a,
            next_binding=disabled_a,
            next_fence=None,
        )

    # Clear fence and advance generation atomically.
    recovered_a = _make_binding(
        PROJ_A,
        root_a,
        runtime_root=paths.root,
        enabled=True,
        binding_generation=GEN_2,
        recovery_operation_id=OP_1,
        recovery_previous_generation=GEN_1,
        recovery_confirmed_at=LATER,
    )
    snap5 = registry.commit_recovery_transition(
        operation_id=OP_1,
        project_id=PROJ_A,
        expected_revision=ExpectedRevision(Revision(4)),
        expected_old=fenced_a,
        next_binding=recovered_a,
        next_fence=None,
    )
    assert isinstance(snap5, RegistrySnapshot)
    assert snap5.revision == Revision(5)
    assert PROJ_A not in snap5.active_recoveries

    # Blocker probe blocks remove_binding.
    with pytest.raises(RegistryError, match="Cannot remove project"):
        registry.remove_binding(
            PROJ_A,
            blocker_probe=lambda _pid: (ReasonRef(namespace="machine", code="capacity_uncertain"),),
        )

    # remove_binding succeeds cleanly once blockers clear.
    removed = registry.remove_binding(PROJ_A)
    assert isinstance(removed, tuple)
    snap6, removed_binding = removed
    assert snap6.revision == Revision(6)
    assert removed_binding == recovered_a
    assert [b.project_id for b in snap6.bindings] == [PROJ_B]

    # Zero writes under read_only_guard (cached & uncached).
    with read_only_guard("test_registry_readonly"):
        assert registry.load_snapshot() == snap6
        assert registry.load_uncached() == snap6

    # Verify zero inventory.json anywhere in runtime root.
    assert not list(paths.root.rglob("inventory.json"))


def test_registry_nonblocking_yields_busy(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    paths = _make_paths(monkeypatch, tmp_path, "reg-busy")
    registry = ProjectRegistry(paths)
    shared = tmp_path / "p" / ".qexp"
    shared.mkdir(parents=True)
    _, release, thread = _hold_flock_in_background(paths.registry_lock)
    try:
        res = registry.upsert_binding(_make_binding(PROJ_A, shared, runtime_root=paths.root), blocking=False)
        assert isinstance(res, BusyLockYield)
        assert res.lock_name == "registry"
    finally:
        release.set()
        thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# MachineConfigStore
# ---------------------------------------------------------------------------


def test_config_mutual_exclusion_and_rename_lock_order(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths = _make_paths(monkeypatch, tmp_path, "cfg-store")
    store = MachineConfigStore(paths)
    registry = ProjectRegistry(paths)

    with read_only_guard("test_empty_config"):
        assert store.load_readonly() is None
    assert not paths.root.exists()

    rid = MachineIdentity(paths).load_or_initialize().runtime_id
    # Initialize idle-job/config.json with enabled=True.
    store.set_idle_job_config(enabled=True, command="python3 worker.py", gpu_ids=(0,))

    # Reject saving on_demand while idle job is enabled.
    with pytest.raises(MachineConfigError, match="idle-job"):
        store.save_config(
            AgentConfig(
                schema_version=2, revision=Revision(1), machine_name=NODE_A, agent_mode="on_demand", updated_at=NOW
            )
        )

    # Saving daemon mode succeeds.
    saved = store.save_config(
        AgentConfig(schema_version=2, revision=Revision(1), machine_name=NODE_A, agent_mode="daemon", updated_at=NOW)
    )
    assert isinstance(saved, AgentConfig)
    assert saved.revision == Revision(1)
    assert saved.agent_mode == "daemon"

    # Reject switching to on_demand while idle job is enabled.
    with pytest.raises(MachineConfigError, match="idle-job"):
        store.set_agent_mode("on_demand", now_iso=LATER)

    # Disable idle job -> switching to on_demand now succeeds.
    store.set_idle_job_config(enabled=False)
    on_demand = store.set_agent_mode(
        "on_demand",
        expected_revision=ExpectedRevision(Revision(1)),
        now_iso=LATER,
    )
    assert isinstance(on_demand, AgentConfig)
    assert on_demand.agent_mode == "on_demand"
    assert on_demand.revision == Revision(2)

    # Reverse direction: enabling idle job while agent_mode == 'on_demand' is rejected.
    with pytest.raises(MachineConfigError, match="on_demand"):
        store.set_idle_job_enabled_guard(True)
    assert store.set_idle_job_enabled_guard(False) is None

    # Populate a binding under NODE_B: renaming to a different name (node_c) conflicts,
    # while renaming to NODE_B (matching all bindings) succeeds and acquires CONFIG(20) -> REGISTRY(30).
    shared_b = tmp_path / "proj-b" / ".qexp"
    shared_b.mkdir(parents=True)
    registry.upsert_binding(
        _make_binding(PROJ_B, shared_b, runtime_root=paths.root, machine_name=NODE_B, runtime_id=rid)
    )

    node_c = MachineName("node-c")
    with pytest.raises(MachineConfigError) as rename_conflict:
        store.rename_machine(node_c, registry=registry, now_iso=LATER)
    assert rename_conflict.value.reason == MachineReasonCode.NAME_MISMATCH.to_reason_ref()

    # Rename to matching binding name acquires CONFIG(20) -> REGISTRY(30) in strict ascending order.
    acquired_order: list[tuple[str, int, str]] = []

    class _OrderRecorder:
        def on_wait_start(self, key: LockKey, mode: LockMode) -> None:
            acquired_order.append((key.domain, key.rank, key.path.name))

        def on_wait_end(self, key: LockKey, mode: LockMode, acquired: bool, waited_ns: int) -> None:
            pass

    with observe_lock_contention(_OrderRecorder()):
        renamed = store.rename_machine(
            NODE_B,
            registry=registry,
            expected_revision=ExpectedRevision(Revision(2)),
            now_iso=LATER,
        )
    assert isinstance(renamed, AgentConfig)
    assert renamed.machine_name == NODE_B
    assert renamed.revision == Revision(3)
    assert acquired_order == [
        ("local", 20, "config.lock"),
        ("local", 30, "registry.lock"),
    ]

    with read_only_guard("test_config_readonly"):
        assert store.load_readonly() == renamed


def test_config_nonblocking_yields_busy(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    paths = _make_paths(monkeypatch, tmp_path, "cfg-busy")
    store = MachineConfigStore(paths)
    _, release, thread = _hold_flock_in_background(paths.config_lock)
    try:
        res = store.save_config(
            AgentConfig(
                schema_version=2, revision=Revision(1), machine_name=NODE_A, agent_mode="daemon", updated_at=NOW
            ),
            blocking=False,
        )
        assert isinstance(res, BusyLockYield)
        assert res.lock_name == "config"
    finally:
        release.set()
        thread.join(timeout=2.0)


def test_unused_lock_hierarchy_smoke(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # Ensure holding CONFIG(20) allows acquiring REGISTRY(30) cleanly on the same hierarchy.
    paths = _make_paths(monkeypatch, tmp_path, "lock-smoke")
    hierarchy = LockHierarchy()
    with hierarchy.exclusive(
        LockKey("local", int(LocalConfigLockRank.CONFIG), paths.config_lock),
        create=True,
    ) as cfg_acq:
        assert cfg_acq.acquired
        with hierarchy.exclusive(
            LockKey("local", int(LocalRegistryLockRank.REGISTRY), paths.registry_lock),
            create=True,
        ) as reg_acq:
            assert reg_acq.acquired


@pytest.mark.parametrize(
    "marker_relpath",
    [
        "responsibilities/acq1.json",
        "evidence/proj-a/0123456789ab-a1/exit.json",
        "projects-registry.json",
        "config.json",
        "gpu-policy.json",
        "cpu-policy.json",
        "replacement-transaction.json",
        "project-recovery/ops/op-1.json",
        "idle-job/config.json",
        "archives/old.json",
        "current-generation.json",
        "agent/.bootstrap-pending",
    ],
)
def test_lifecycle_initialize_fresh_and_enter_starting_reject_non_fresh_markers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    marker_relpath: str,
) -> None:
    paths = _make_paths(monkeypatch, tmp_path, "life-nonfresh-marker")
    marker = paths.root / marker_relpath
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("{}", encoding="utf-8")

    store = AgentLifecycleStore(paths)
    with pytest.raises(LifecycleStateCorruptError):
        store.initialize_fresh(runtime_id=RUNTIME_ID, registry_revision=Revision(0), now_iso=NOW)
    assert not paths.agent_lifecycle_file.exists()

    with pytest.raises(LifecycleStateCorruptError):
        store.enter_starting(
            runtime_id=RUNTIME_ID,
            owner=_make_owner(INST_1),
            registry_revision=Revision(0),
            now_iso=NOW,
        )
    assert not paths.agent_lifecycle_file.exists()

    with pytest.raises(LifecycleStateCorruptError):
        store.locked_update(
            lambda _cur: LifecycleHandoffRecord(
                schema_version=2,
                state="STOPPED",
                runtime_id=RUNTIME_ID,
                startup_sequence=1,
                registry_revision=Revision(0),
                exiting_from_wake_turn=None,
                owner=None,
                owner_exited=False,
                handover=None,
                updated_at=NOW,
            )
        )
    assert not paths.agent_lifecycle_file.exists()


def test_lifecycle_identity_coordination_and_startup_sequence_invariants(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths = _make_paths(monkeypatch, tmp_path, "life-identity-seq")
    paths.ensure_layout()
    ident = MachineIdentity(paths).load_or_initialize(now_iso=NOW, seed="seed-life")
    other_rid = RuntimeId("b" * 64)
    assert ident.runtime_id != other_rid

    store = AgentLifecycleStore(paths)
    # Mismatched runtime_id rejected by initialize_fresh and enter_starting.
    with pytest.raises(LifecycleStateCorruptError, match="runtime_id"):
        store.initialize_fresh(runtime_id=other_rid, registry_revision=Revision(0), now_iso=NOW)
    assert not paths.agent_lifecycle_file.exists()

    with pytest.raises(LifecycleStateCorruptError) as start_non_fresh_err:
        store.enter_starting(
            runtime_id=other_rid,
            owner=_make_owner(INST_1),
            registry_revision=Revision(0),
            now_iso=NOW,
        )
    assert start_non_fresh_err.value.code == "lifecycle_runtime_not_fresh"
    assert not paths.agent_lifecycle_file.exists()

    # Matching runtime_id succeeds on fresh layout dirs.
    init = store.initialize_fresh(runtime_id=ident.runtime_id, registry_revision=Revision(0), now_iso=NOW)
    assert isinstance(init, LifecycleHandoffRecord)
    assert init.runtime_id == ident.runtime_id
    assert init.startup_sequence == 1
    before_bytes = paths.agent_lifecycle_file.read_bytes()

    # enter_starting rejects mismatched runtime_id without modifying persisted record.
    with pytest.raises(LifecycleStateCorruptError, match="runtime_id"):
        store.enter_starting(
            runtime_id=other_rid,
            owner=_make_owner(INST_1),
            registry_revision=Revision(0),
            now_iso=LATER,
        )
    assert paths.agent_lifecycle_file.read_bytes() == before_bytes

    # locked_update rejects mismatched runtime_id.
    with pytest.raises(LifecycleStateCorruptError, match="runtime_id"):
        store.locked_update(
            lambda cur: (
                LifecycleHandoffRecord(
                    schema_version=2,
                    state="STARTING",
                    runtime_id=other_rid,
                    startup_sequence=cur.startup_sequence + 1,
                    registry_revision=cur.registry_revision,
                    exiting_from_wake_turn=None,
                    owner=_make_owner(INST_1),
                    owner_exited=False,
                    handover=None,
                    updated_at=LATER,
                )
                if cur is not None
                else None
            )
        )
    assert paths.agent_lifecycle_file.read_bytes() == before_bytes

    # locked_update entering STARTING rejects unchanged sequence and +2 jump.
    for bad_seq in (1, 3):
        with pytest.raises(LifecycleStateCorruptError, match="exactly 1"):
            store.locked_update(
                lambda cur, seq=bad_seq: (
                    LifecycleHandoffRecord(
                        schema_version=2,
                        state="STARTING",
                        runtime_id=ident.runtime_id,
                        startup_sequence=seq,
                        registry_revision=cur.registry_revision,
                        exiting_from_wake_turn=None,
                        owner=_make_owner(INST_1),
                        owner_exited=False,
                        handover=None,
                        updated_at=LATER,
                    )
                    if cur is not None
                    else None
                )
            )
        assert paths.agent_lifecycle_file.read_bytes() == before_bytes

    # Valid +1 transition STOPPED(1) -> STARTING(2) succeeds.
    starting = store.locked_update(
        lambda cur: (
            LifecycleHandoffRecord(
                schema_version=2,
                state="STARTING",
                runtime_id=ident.runtime_id,
                startup_sequence=cur.startup_sequence + 1,
                registry_revision=cur.registry_revision,
                exiting_from_wake_turn=None,
                owner=_make_owner(INST_1),
                owner_exited=False,
                handover=None,
                updated_at=LATER,
            )
            if cur is not None
            else None
        )
    )
    assert isinstance(starting, LifecycleHandoffRecord)
    assert starting.state == "STARTING"
    assert starting.startup_sequence == 2
    starting_bytes = paths.agent_lifecycle_file.read_bytes()

    # Non-STARTING transition STARTING(2) -> ACTIVE(3) jump is rejected.
    with pytest.raises(LifecycleStateCorruptError, match="must preserve startup_sequence"):
        store.locked_update(
            lambda cur: (
                LifecycleHandoffRecord(
                    schema_version=2,
                    state="ACTIVE",
                    runtime_id=ident.runtime_id,
                    startup_sequence=cur.startup_sequence + 1,
                    registry_revision=cur.registry_revision,
                    exiting_from_wake_turn=None,
                    owner=cur.owner,
                    owner_exited=False,
                    handover=None,
                    updated_at=LATER,
                )
                if cur is not None
                else None
            )
        )
    assert paths.agent_lifecycle_file.read_bytes() == starting_bytes

    # New owner while in STARTING requires exact +1.
    for bad_seq in (2, 4):
        with pytest.raises(LifecycleStateCorruptError, match="exactly 1"):
            store.locked_update(
                lambda cur, seq=bad_seq: (
                    LifecycleHandoffRecord(
                        schema_version=2,
                        state="STARTING",
                        runtime_id=ident.runtime_id,
                        startup_sequence=seq,
                        registry_revision=cur.registry_revision,
                        exiting_from_wake_turn=None,
                        owner=_make_owner(INST_2),
                        owner_exited=False,
                        handover=None,
                        updated_at=LATER,
                    )
                    if cur is not None
                    else None
                )
            )
        assert paths.agent_lifecycle_file.read_bytes() == starting_bytes

    # Ordinary enter_starting must refuse missing lifecycle.json even with matching identity.json.
    fresh_with_id = _make_paths(monkeypatch, tmp_path, "life-fresh-id-start")
    fresh_ident = MachineIdentity(fresh_with_id).load_or_initialize(now_iso=NOW, seed="seed-start")
    with pytest.raises(LifecycleStateCorruptError) as start_err:
        AgentLifecycleStore(fresh_with_id).enter_starting(
            runtime_id=fresh_ident.runtime_id,
            owner=_make_owner(INST_1),
            registry_revision=Revision(0),
            now_iso=NOW,
        )
    assert start_err.value.code == "lifecycle_runtime_not_fresh"
    assert not fresh_with_id.agent_lifecycle_file.exists()


def test_lifecycle_loss_on_identity_only_runtime_fails_closed_all_writers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths = _make_paths(monkeypatch, tmp_path, "life-m3-loss")
    identity_store = MachineIdentity(paths)
    ident = identity_store.load_or_initialize(now_iso=NOW, seed="seed-m3")
    marker = lifecycle_bootstrap_marker_path(paths)
    assert marker.is_file()

    store = AgentLifecycleStore(paths)
    init = store.initialize_fresh(runtime_id=ident.runtime_id, registry_revision=Revision(0), now_iso=NOW)
    assert isinstance(init, LifecycleHandoffRecord)
    assert init.state == "STOPPED"
    assert init.startup_sequence == 1
    assert not marker.exists()

    started = store.enter_starting(
        runtime_id=ident.runtime_id,
        owner=_make_owner(INST_1, pid=201),
        registry_revision=Revision(0),
        now_iso=LATER,
    )
    assert isinstance(started, LifecycleHandoffRecord)
    assert started.state == "STARTING"
    assert started.startup_sequence == 2

    # Simulate loss of agent/lifecycle.json leaving ONLY identity.json + current-generation.json.
    paths.agent_lifecycle_file.unlink()
    assert paths.identity_file.is_file()
    assert paths.current_generation_file.is_file()
    assert not marker.exists()

    for _attempt in range(2):
        with pytest.raises(LifecycleStateCorruptError):
            store.read_lifecycle_readonly()
        with pytest.raises(LifecycleStateCorruptError) as init_err:
            store.initialize_fresh(runtime_id=ident.runtime_id, registry_revision=Revision(0), now_iso=LATER)
        assert init_err.value.code == "lifecycle_bootstrap_missing"
        assert not paths.agent_lifecycle_file.exists()

        with pytest.raises(LifecycleStateCorruptError) as start_err:
            store.enter_starting(
                runtime_id=ident.runtime_id,
                owner=_make_owner(INST_2, pid=202),
                registry_revision=Revision(0),
                now_iso=LATER,
            )
        assert start_err.value.code == "lifecycle_runtime_not_fresh"
        assert not paths.agent_lifecycle_file.exists()

        with pytest.raises(LifecycleStateCorruptError):
            store.locked_update(
                lambda _cur: LifecycleHandoffRecord(
                    schema_version=2,
                    state="STARTING",
                    runtime_id=ident.runtime_id,
                    startup_sequence=1,
                    registry_revision=Revision(0),
                    exiting_from_wake_turn=None,
                    owner=_make_owner(INST_2, pid=202),
                    owner_exited=False,
                    handover=None,
                    updated_at=LATER,
                )
            )
        assert not paths.agent_lifecycle_file.exists()

        # Reloading existing identity must never recreate the one-shot bootstrap marker.
        assert identity_store.load_or_initialize(now_iso=LATER, seed="ignored-seed") == ident
        assert not marker.exists()


def test_lifecycle_interrupted_bootstrap_and_initial_locked_update_sequence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Case A: crash after load_or_initialize() wrote identity + .bootstrap-pending, before initialize_fresh().
    paths_a = _make_paths(monkeypatch, tmp_path, "life-boot-a")
    ident_a = MachineIdentity(paths_a).load_or_initialize(now_iso=NOW, seed="seed-boot-a")
    marker_a = lifecycle_bootstrap_marker_path(paths_a)
    assert marker_a.is_file()
    store_a = AgentLifecycleStore(paths_a)

    with pytest.raises(LifecycleStateCorruptError):
        store_a.read_lifecycle_readonly()
    with pytest.raises(LifecycleStateCorruptError):
        store_a.enter_starting(
            runtime_id=ident_a.runtime_id,
            owner=_make_owner(INST_1),
            registry_revision=Revision(0),
            now_iso=NOW,
        )
    with pytest.raises(LifecycleStateCorruptError):
        store_a.locked_update(lambda _cur: None)
    with pytest.raises(LifecycleStateCorruptError, match="runtime_id"):
        store_a.initialize_fresh(runtime_id=RuntimeId("c" * 64), registry_revision=Revision(0), now_iso=NOW)
    assert marker_a.is_file()

    # Completing initialize_fresh() with matching runtime_id writes STOPPED(1) and consumes marker.
    init_a = store_a.initialize_fresh(runtime_id=ident_a.runtime_id, registry_revision=Revision(0), now_iso=NOW)
    assert isinstance(init_a, LifecycleHandoffRecord)
    assert init_a.startup_sequence == 1
    assert not marker_a.exists()
    start_a = store_a.enter_starting(
        runtime_id=ident_a.runtime_id,
        owner=_make_owner(INST_1),
        registry_revision=Revision(0),
        now_iso=LATER,
    )
    assert isinstance(start_a, LifecycleHandoffRecord)
    assert start_a.startup_sequence == 2

    # Case B: crash after initialize_fresh() wrote lifecycle.json(STOPPED, 1) before unlinking .bootstrap-pending.
    paths_b = _make_paths(monkeypatch, tmp_path, "life-boot-b")
    ident_b = MachineIdentity(paths_b).load_or_initialize(now_iso=NOW, seed="seed-boot-b")
    marker_b = lifecycle_bootstrap_marker_path(paths_b)
    saved_marker_bytes = marker_b.read_bytes()
    store_b = AgentLifecycleStore(paths_b)
    init_b = store_b.initialize_fresh(runtime_id=ident_b.runtime_id, registry_revision=Revision(0), now_iso=NOW)
    assert isinstance(init_b, LifecycleHandoffRecord)
    # Restore marker to simulate crash before unlink completed.
    marker_b.write_bytes(saved_marker_bytes)

    assert store_b.read_lifecycle_readonly() == init_b
    with pytest.raises(LifecycleStateCorruptError) as already_err:
        store_b.initialize_fresh(runtime_id=ident_b.runtime_id, registry_revision=Revision(0), now_iso=NOW)
    assert already_err.value.code == "lifecycle_already_exists"

    # Mismatched leftover marker fails closed without advancing lifecycle.json.
    before_b = paths_b.agent_lifecycle_file.read_bytes()
    other_seed = "seed-boot-other"
    other_rid = compute_runtime_id(other_seed, HostId(read_host_machine_id()))
    marker_b.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "seed": other_seed,
                "runtime_id": other_rid.value,
                "created_at": NOW,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(LifecycleStateCorruptError, match="runtime_id"):
        store_b.enter_starting(
            runtime_id=ident_b.runtime_id,
            owner=_make_owner(INST_1),
            registry_revision=Revision(0),
            now_iso=LATER,
        )
    assert paths_b.agent_lifecycle_file.read_bytes() == before_b

    # Symlink leftover marker fails closed without modifying lifecycle.json.
    symlink_target = tmp_path / "external-marker.json"
    symlink_target.write_bytes(saved_marker_bytes)
    marker_b.unlink()
    marker_b.symlink_to(symlink_target)
    with pytest.raises(LifecycleStateCorruptError) as sym_err:
        store_b.enter_starting(
            runtime_id=ident_b.runtime_id,
            owner=_make_owner(INST_1),
            registry_revision=Revision(0),
            now_iso=LATER,
        )
    assert sym_err.value.code == "lifecycle_bootstrap_invalid"
    assert paths_b.agent_lifecycle_file.read_bytes() == before_b

    # Restoring valid matching marker lets enter_starting consume it and advance cleanly 1 -> 2.
    marker_b.unlink()
    marker_b.write_bytes(saved_marker_bytes)
    start_b = store_b.enter_starting(
        runtime_id=ident_b.runtime_id,
        owner=_make_owner(INST_1),
        registry_revision=Revision(0),
        now_iso=LATER,
    )
    assert isinstance(start_b, LifecycleHandoffRecord)
    assert start_b.startup_sequence == 2
    assert not marker_b.exists()

    # Leftover matching marker is also consumed by locked_update.
    marker_b.write_bytes(saved_marker_bytes)
    active_b = store_b.locked_update(
        lambda cur: (
            LifecycleHandoffRecord(
                schema_version=2,
                state="ACTIVE",
                runtime_id=ident_b.runtime_id,
                startup_sequence=cur.startup_sequence,
                registry_revision=cur.registry_revision,
                exiting_from_wake_turn=None,
                owner=cur.owner,
                owner_exited=False,
                handover=None,
                updated_at=LATER,
            )
            if cur is not None
            else None
        )
    )
    assert isinstance(active_b, LifecycleHandoffRecord)
    assert active_b.state == "ACTIVE"
    assert active_b.startup_sequence == 2
    assert not marker_b.exists()

    # Case C: crash after identity.json created, before .bootstrap-pending existed.
    paths_c = _make_paths(monkeypatch, tmp_path, "life-boot-c")
    ident_c = MachineIdentity(paths_c).load_or_initialize(now_iso=NOW, seed="seed-boot-c")
    lifecycle_bootstrap_marker_path(paths_c).unlink()
    store_c = AgentLifecycleStore(paths_c)
    with pytest.raises(LifecycleStateCorruptError):
        store_c.read_lifecycle_readonly()
    with pytest.raises(LifecycleStateCorruptError) as miss_err:
        store_c.initialize_fresh(runtime_id=ident_c.runtime_id, registry_revision=Revision(0), now_iso=NOW)
    assert miss_err.value.code == "lifecycle_bootstrap_missing"
    with pytest.raises(LifecycleStateCorruptError):
        store_c.enter_starting(
            runtime_id=ident_c.runtime_id,
            owner=_make_owner(INST_1),
            registry_revision=Revision(0),
            now_iso=NOW,
        )
    with pytest.raises(LifecycleStateCorruptError):
        store_c.locked_update(lambda _cur: None)

    # Case D: initial locked_update on a genuinely fresh empty runtime enforces startup_sequence == 1.
    paths_d = _make_paths(monkeypatch, tmp_path, "life-fresh-locked")
    store_d = AgentLifecycleStore(paths_d)
    for bad_initial_seq in (2, 5):
        with pytest.raises(LifecycleStateCorruptError, match="startup_sequence=1"):
            store_d.locked_update(
                lambda _cur, seq=bad_initial_seq: LifecycleHandoffRecord(
                    schema_version=2,
                    state="STOPPED",
                    runtime_id=RUNTIME_ID,
                    startup_sequence=seq,
                    registry_revision=Revision(0),
                    exiting_from_wake_turn=None,
                    owner=None,
                    owner_exited=False,
                    handover=None,
                    updated_at=NOW,
                )
            )
        assert not paths_d.agent_lifecycle_file.exists()

    first_d = store_d.locked_update(
        lambda _cur: LifecycleHandoffRecord(
            schema_version=2,
            state="STOPPED",
            runtime_id=RUNTIME_ID,
            startup_sequence=1,
            registry_revision=Revision(0),
            exiting_from_wake_turn=None,
            owner=None,
            owner_exited=False,
            handover=None,
            updated_at=NOW,
        )
    )
    assert isinstance(first_d, LifecycleHandoffRecord)
    assert first_d.startup_sequence == 1


def test_save_config_machine_name_change_requires_registry_and_serializes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths = _make_paths(monkeypatch, tmp_path, "cfg-save-rename")
    rid = MachineIdentity(paths).load_or_initialize().runtime_id
    store = MachineConfigStore(paths)
    registry = ProjectRegistry(paths)

    initial = store.save_config(
        AgentConfig(schema_version=2, revision=Revision(1), machine_name=NODE_A, agent_mode="daemon", updated_at=NOW)
    )
    assert isinstance(initial, AgentConfig)
    initial_bytes = paths.config_file.read_bytes()

    shared_b = tmp_path / "proj-b" / ".qexp"
    shared_b.mkdir(parents=True)
    registry.upsert_binding(
        _make_binding(PROJ_B, shared_b, runtime_root=paths.root, machine_name=NODE_B, runtime_id=rid)
    )

    # Changing machine_name via save_config without registry is rejected.
    with pytest.raises(MachineConfigError) as no_reg_err:
        store.save_config(
            AgentConfig(
                schema_version=2, revision=Revision(2), machine_name=NODE_B, agent_mode="daemon", updated_at=LATER
            )
        )
    assert no_reg_err.value.code == "machine_name_change_requires_rename_machine"
    assert paths.config_file.read_bytes() == initial_bytes
    assert store.load_readonly() == initial

    # Changing machine_name via save_config with registry detects binding mismatch (binding is under NODE_B).
    node_c = MachineName("node-c")
    with pytest.raises(MachineConfigError) as collision_err:
        store.save_config(
            AgentConfig(
                schema_version=2, revision=Revision(2), machine_name=node_c, agent_mode="daemon", updated_at=LATER
            ),
            registry=registry,
        )
    assert collision_err.value.reason == MachineReasonCode.NAME_MISMATCH.to_reason_ref()
    assert paths.config_file.read_bytes() == initial_bytes
    assert store.load_readonly() == initial

    # Busy registry.lock with blocking=False returns BusyLockYield for both save_config and rename_machine.
    _, release, thread = _hold_flock_in_background(paths.registry_lock)
    try:
        save_yield = store.save_config(
            AgentConfig(
                schema_version=2, revision=Revision(2), machine_name=node_c, agent_mode="daemon", updated_at=LATER
            ),
            registry=registry,
            blocking=False,
        )
        assert isinstance(save_yield, BusyLockYield)
        assert save_yield.lock_name == "registry"
        assert paths.config_file.read_bytes() == initial_bytes

        rename_yield = store.rename_machine(node_c, registry=registry, now_iso=LATER, blocking=False)
        assert isinstance(rename_yield, BusyLockYield)
        assert rename_yield.lock_name == "registry"
        assert paths.config_file.read_bytes() == initial_bytes
    finally:
        release.set()
        thread.join(timeout=2.0)

    # Non-conflicting rename through save_config (matching NODE_B binding) acquires CONFIG(20) -> REGISTRY(30).
    acquired_order: list[tuple[str, int, str]] = []

    class _OrderRecorder:
        def on_wait_start(self, key: LockKey, mode: LockMode) -> None:
            acquired_order.append((key.domain, key.rank, key.path.name))

        def on_wait_end(self, key: LockKey, mode: LockMode, acquired: bool, waited_ns: int) -> None:
            pass

    with observe_lock_contention(_OrderRecorder()):
        renamed = store.save_config(
            AgentConfig(
                schema_version=2, revision=Revision(2), machine_name=NODE_B, agent_mode="daemon", updated_at=LATER
            ),
            registry=registry,
            expected_revision=ExpectedRevision(Revision(1)),
        )
    assert isinstance(renamed, AgentConfig)
    assert renamed.machine_name == NODE_B
    assert renamed.revision == Revision(2)
    assert acquired_order == [
        ("local", 20, "config.lock"),
        ("local", 30, "registry.lock"),
    ]

    # Same machine_name update works without registry and without acquiring registry.lock.
    acquired_order.clear()
    with observe_lock_contention(_OrderRecorder()):
        updated = store.save_config(
            AgentConfig(
                schema_version=2,
                revision=Revision(3),
                machine_name=NODE_B,
                agent_mode="daemon",
                loop_interval_s=10.0,
                updated_at=LATER,
            )
        )
    assert isinstance(updated, AgentConfig)
    assert updated.revision == Revision(3)
    assert updated.loop_interval_s == 10.0
    assert acquired_order == [("local", 20, "config.lock")]


def test_config_save_and_rename_reject_foreign_registry_and_handle_busy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths_a = _make_paths(monkeypatch, tmp_path, "cfg-root-a")
    paths_b = _make_paths(monkeypatch, tmp_path, "cfg-root-b")
    rid_a = MachineIdentity(paths_a).load_or_initialize().runtime_id
    store_a = MachineConfigStore(paths_a)
    reg_a = ProjectRegistry(paths_a)
    reg_b = ProjectRegistry(paths_b)

    initial = store_a.save_config(
        AgentConfig(schema_version=2, revision=Revision(1), machine_name=NODE_A, agent_mode="daemon", updated_at=NOW)
    )
    assert isinstance(initial, AgentConfig)
    initial_bytes = paths_a.config_file.read_bytes()

    shared_b = tmp_path / "proj-foreign-b" / ".qexp"
    shared_b.mkdir(parents=True)
    reg_a.upsert_binding(
        _make_binding(PROJ_B, shared_b, runtime_root=paths_a.root, machine_name=NODE_B, runtime_id=rid_a)
    )

    # Matching registry detects binding mismatch (binding is under NODE_B) when setting a different name on both APIs.
    node_c = MachineName("node-c")
    with pytest.raises(MachineConfigError) as save_collision:
        store_a.save_config(
            AgentConfig(
                schema_version=2, revision=Revision(2), machine_name=node_c, agent_mode="daemon", updated_at=LATER
            ),
            registry=reg_a,
        )
    assert save_collision.value.reason == MachineReasonCode.NAME_MISMATCH.to_reason_ref()
    assert paths_a.config_file.read_bytes() == initial_bytes
    assert store_a.load_readonly() == initial

    with pytest.raises(MachineConfigError) as rename_collision:
        store_a.rename_machine(node_c, registry=reg_a, now_iso=LATER)
    assert rename_collision.value.reason == MachineReasonCode.NAME_MISMATCH.to_reason_ref()
    assert paths_a.config_file.read_bytes() == initial_bytes
    assert store_a.load_readonly() == initial

    # Foreign registry (root B) is rejected before lock/write for both rename and same-name calls.
    for target_name in (NODE_B, NODE_A):
        with pytest.raises(MachineConfigError) as foreign_save:
            store_a.save_config(
                AgentConfig(
                    schema_version=2,
                    revision=Revision(2),
                    machine_name=target_name,
                    agent_mode="daemon",
                    updated_at=LATER,
                ),
                registry=reg_b,
            )
        assert foreign_save.value.code == "registry_runtime_root_mismatch"
        assert paths_a.config_file.read_bytes() == initial_bytes
        assert store_a.load_readonly() == initial

        with pytest.raises(MachineConfigError) as foreign_rename:
            store_a.rename_machine(target_name, registry=reg_b, now_iso=LATER)
        assert foreign_rename.value.code == "registry_runtime_root_mismatch"
        assert paths_a.config_file.read_bytes() == initial_bytes
        assert store_a.load_readonly() == initial

    # Even if foreign registry.lock is held, mismatch is rejected before acquiring locks.
    _, release_b, thread_b = _hold_flock_in_background(paths_b.registry_lock)
    try:
        with pytest.raises(MachineConfigError) as foreign_busy_save:
            store_a.save_config(
                AgentConfig(
                    schema_version=2,
                    revision=Revision(2),
                    machine_name=NODE_B,
                    agent_mode="daemon",
                    updated_at=LATER,
                ),
                registry=reg_b,
                blocking=False,
            )
        assert foreign_busy_save.value.code == "registry_runtime_root_mismatch"
        with pytest.raises(MachineConfigError) as foreign_busy_rename:
            store_a.rename_machine(NODE_B, registry=reg_b, now_iso=LATER, blocking=False)
        assert foreign_busy_rename.value.code == "registry_runtime_root_mismatch"
        assert paths_a.config_file.read_bytes() == initial_bytes
        assert store_a.load_readonly() == initial
    finally:
        release_b.set()
        thread_b.join(timeout=2.0)

    # Matching busy registry yields BusyLockYield("registry") with config untouched.
    _, release_a, thread_a = _hold_flock_in_background(paths_a.registry_lock)
    try:
        save_yield = store_a.save_config(
            AgentConfig(
                schema_version=2, revision=Revision(2), machine_name=node_c, agent_mode="daemon", updated_at=LATER
            ),
            registry=reg_a,
            blocking=False,
        )
        assert isinstance(save_yield, BusyLockYield)
        assert save_yield.lock_name == "registry"
        assert paths_a.config_file.read_bytes() == initial_bytes
        assert store_a.load_readonly() == initial

        rename_yield = store_a.rename_machine(node_c, registry=reg_a, now_iso=LATER, blocking=False)
        assert isinstance(rename_yield, BusyLockYield)
        assert rename_yield.lock_name == "registry"
        assert paths_a.config_file.read_bytes() == initial_bytes
        assert store_a.load_readonly() == initial
    finally:
        release_a.set()
        thread_a.join(timeout=2.0)

    # Matching free registry succeeds for non-conflicting rename to NODE_B (matches binding).
    renamed = store_a.rename_machine(
        NODE_B,
        registry=reg_a,
        expected_revision=ExpectedRevision(Revision(1)),
        now_iso=LATER,
    )
    assert isinstance(renamed, AgentConfig)
    assert renamed.machine_name == NODE_B
    assert renamed.revision == Revision(2)

    # Subsequent save_config with the matching binding name succeeds cleanly.
    saved = store_a.save_config(
        AgentConfig(schema_version=2, revision=Revision(3), machine_name=NODE_B, agent_mode="daemon", updated_at=LATER),
        registry=reg_a,
        expected_revision=ExpectedRevision(Revision(2)),
    )
    assert isinstance(saved, AgentConfig)
    assert saved.machine_name == NODE_B
    assert saved.revision == Revision(3)


@pytest.mark.parametrize(
    "boundary",
    [
        "before_marker",
        "before_identity",
        "before_generation",
        "after_generation_before_return",
    ],
)
def test_m3a_resumable_first_install_all_boundaries_then_loss_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    boundary: str,
) -> None:
    import qqtools.plugins.qexp.machine.identity as identity_mod

    paths = _make_paths(monkeypatch, tmp_path, f"life-m3a-{boundary}")
    identity_store = MachineIdentity(paths)
    store = AgentLifecycleStore(paths)
    marker = lifecycle_bootstrap_marker_path(paths)
    seed = f"m3a-seed-{boundary}"
    expected_rid = compute_runtime_id(seed, HostId(read_host_machine_id()))

    real_create = identity_mod.create_if_absent_json

    def _faulting_create(path: Path, value: object, **kwargs: object) -> os.stat_result:
        name = Path(path).name
        if boundary == "before_marker" and name == ".bootstrap-pending":
            raise OSError(errno.EIO, "injected before marker")
        if boundary == "before_identity" and name == "identity.json":
            raise OSError(errno.EIO, "injected before identity")
        if boundary == "before_generation" and name == "current-generation.json":
            raise OSError(errno.EIO, "injected before generation")
        result = real_create(path, value, **kwargs)  # type: ignore[arg-type]
        if boundary == "after_generation_before_return" and name == "current-generation.json":
            raise OSError(errno.EIO, "injected after generation before return")
        return result

    monkeypatch.setattr(identity_mod, "create_if_absent_json", _faulting_create)
    with pytest.raises(OSError, match="injected"):
        identity_store.load_or_initialize(now_iso=NOW, seed=seed)

    # While partial install is incomplete, lifecycle writers must fail closed.
    if boundary in {"before_identity", "before_generation"}:
        with pytest.raises(LifecycleStateCorruptError):
            store.read_lifecycle_readonly()
        with pytest.raises(LifecycleStateCorruptError):
            store.initialize_fresh(runtime_id=expected_rid, registry_revision=Revision(0), now_iso=NOW)
        with pytest.raises(LifecycleStateCorruptError):
            store.enter_starting(
                runtime_id=expected_rid,
                owner=_make_owner(INST_1),
                registry_revision=Revision(0),
                now_iso=NOW,
            )
        with pytest.raises(LifecycleStateCorruptError):
            store.locked_update(lambda _cur: None)
        assert not paths.agent_lifecycle_file.exists()

    monkeypatch.setattr(identity_mod, "create_if_absent_json", real_create)
    retry_seed = seed if boundary == "before_marker" else "retry-ignored-seed"
    retry_time = NOW if boundary == "before_marker" else LATER
    rec = identity_store.load_or_initialize(now_iso=retry_time, seed=retry_seed)
    assert rec.runtime_id == expected_rid
    assert marker.is_file()

    init = store.initialize_fresh(runtime_id=rec.runtime_id, registry_revision=Revision(0), now_iso=NOW)
    assert isinstance(init, LifecycleHandoffRecord)
    assert init.state == "STOPPED"
    assert init.startup_sequence == 1
    assert not marker.exists()

    started = store.enter_starting(
        runtime_id=rec.runtime_id,
        owner=_make_owner(INST_1, pid=301),
        registry_revision=Revision(0),
        now_iso=LATER,
    )
    assert isinstance(started, LifecycleHandoffRecord)
    assert started.startup_sequence == 2

    # Deleting agent/lifecycle.json after installation completed must still fail closed for ALL operations.
    paths.agent_lifecycle_file.unlink()
    with pytest.raises(LifecycleStateCorruptError):
        store.read_lifecycle_readonly()
    with pytest.raises(LifecycleStateCorruptError) as init_err:
        store.initialize_fresh(runtime_id=rec.runtime_id, registry_revision=Revision(0), now_iso=LATER)
    assert init_err.value.code == "lifecycle_bootstrap_missing"
    with pytest.raises(LifecycleStateCorruptError) as start_err:
        store.enter_starting(
            runtime_id=rec.runtime_id,
            owner=_make_owner(INST_2, pid=302),
            registry_revision=Revision(0),
            now_iso=LATER,
        )
    assert start_err.value.code == "lifecycle_runtime_not_fresh"
    with pytest.raises(LifecycleStateCorruptError):
        store.locked_update(
            lambda _cur: LifecycleHandoffRecord(
                schema_version=2,
                state="STARTING",
                runtime_id=rec.runtime_id,
                startup_sequence=1,
                registry_revision=Revision(0),
                exiting_from_wake_turn=None,
                owner=_make_owner(INST_2, pid=302),
                owner_exited=False,
                handover=None,
                updated_at=LATER,
            )
        )
    assert not paths.agent_lifecycle_file.exists()
    assert identity_store.load_or_initialize(now_iso=LATER, seed="never-recreate") == rec
    assert not marker.exists()


@pytest.mark.parametrize("winner", ["identity_first", "lifecycle_first"])
def test_m3b_concurrent_load_or_initialize_and_enter_starting_both_orders(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    winner: str,
) -> None:
    import qqtools.plugins.qexp.machine.identity as identity_mod
    import qqtools.plugins.qexp.machine.lifecycle as lifecycle_mod

    paths = _make_paths(monkeypatch, tmp_path, f"life-m3b-{winner}")
    identity_store = MachineIdentity(paths)
    store = AgentLifecycleStore(paths)
    other_rid = RuntimeId("e" * 64)

    winner_paused = threading.Event()
    release_winner = threading.Event()
    loser_waiting = threading.Event()
    loser_wait_end = threading.Event()
    observed_loser_keys: list[tuple[str, int, str]] = []
    errors: dict[str, BaseException] = {}
    results: dict[str, object] = {}

    class _LoserObserver:
        def on_wait_start(self, key: LockKey, mode: LockMode) -> None:
            observed_loser_keys.append((key.domain, key.rank, key.path.name))
            if key.path == paths.agent_lifecycle_lock:
                loser_waiting.set()

        def on_wait_end(self, key: LockKey, mode: LockMode, acquired: bool, waited_ns: int) -> None:
            if key.path == paths.agent_lifecycle_lock and acquired:
                loser_wait_end.set()

    real_create = identity_mod.create_if_absent_json
    real_replace = lifecycle_mod.atomic_replace_json

    if winner == "identity_first":

        def _paused_create(path: Path, value: object, **kwargs: object) -> os.stat_result:
            if Path(path) == lifecycle_bootstrap_marker_path(paths):
                winner_paused.set()
                assert release_winner.wait(timeout=5.0)
            return real_create(path, value, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(identity_mod, "create_if_absent_json", _paused_create)
    else:

        def _paused_replace(path: Path, value: object, **kwargs: object) -> os.stat_result | None:
            if Path(path) == paths.agent_lifecycle_file:
                winner_paused.set()
                assert release_winner.wait(timeout=5.0)
            return real_replace(path, value, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(lifecycle_mod, "atomic_replace_json", _paused_replace)

    def _run_identity(*, is_loser: bool) -> None:
        try:
            if is_loser:
                with observe_lock_contention(_LoserObserver()):
                    results["identity"] = identity_store.load_or_initialize(now_iso=NOW, seed="seed-m3b")
            else:
                results["identity"] = identity_store.load_or_initialize(now_iso=NOW, seed="seed-m3b")
        except BaseException as exc:
            errors["identity"] = exc

    def _run_lifecycle(*, is_loser: bool) -> None:
        try:
            if is_loser:
                with observe_lock_contention(_LoserObserver()):
                    results["lifecycle"] = store.enter_starting(
                        runtime_id=other_rid,
                        owner=_make_owner(INST_1, pid=401),
                        registry_revision=Revision(0),
                        now_iso=NOW,
                    )
            else:
                results["lifecycle"] = store.enter_starting(
                    runtime_id=other_rid,
                    owner=_make_owner(INST_1, pid=401),
                    registry_revision=Revision(0),
                    now_iso=NOW,
                )
        except BaseException as exc:
            errors["lifecycle"] = exc

    if winner == "identity_first":
        winner_thread = threading.Thread(target=_run_identity, kwargs={"is_loser": False})
        loser_thread = threading.Thread(target=_run_lifecycle, kwargs={"is_loser": True})
    else:
        winner_thread = threading.Thread(target=_run_lifecycle, kwargs={"is_loser": False})
        loser_thread = threading.Thread(target=_run_identity, kwargs={"is_loser": True})

    winner_thread.start()
    assert winner_paused.wait(timeout=5.0)
    loser_thread.start()
    assert loser_waiting.wait(timeout=5.0)
    # Loser must still be blocked on Rank 15 while winner holds it.
    assert not loser_wait_end.is_set()
    release_winner.set()
    winner_thread.join(timeout=5.0)
    loser_thread.join(timeout=5.0)
    assert not winner_thread.is_alive()
    assert not loser_thread.is_alive()
    assert loser_wait_end.is_set()
    assert observed_loser_keys == [("local", 15, "agent_lifecycle.lock")]

    monkeypatch.setattr(identity_mod, "create_if_absent_json", real_create)
    monkeypatch.setattr(lifecycle_mod, "atomic_replace_json", real_replace)

    if winner == "identity_first":
        assert "identity" not in errors
        assert isinstance(errors.get("lifecycle"), LifecycleStateCorruptError)
        assert errors["lifecycle"].code == "lifecycle_runtime_not_fresh"
        assert not paths.agent_lifecycle_file.exists()

        ident = identity_store.load_readonly()
        assert ident is not None
        init = store.initialize_fresh(runtime_id=ident.runtime_id, registry_revision=Revision(0), now_iso=NOW)
        assert isinstance(init, LifecycleHandoffRecord)
        assert init.runtime_id == ident.runtime_id
        assert init.startup_sequence == 1
        started = store.enter_starting(
            runtime_id=ident.runtime_id,
            owner=_make_owner(INST_2, pid=402),
            registry_revision=Revision(0),
            now_iso=LATER,
        )
        assert isinstance(started, LifecycleHandoffRecord)
        assert started.runtime_id == ident.runtime_id
        assert started.startup_sequence == 2
    else:
        assert "lifecycle" not in errors
        assert isinstance(errors.get("identity"), MachineIdentityError)
        assert errors["identity"].code == "identity_missing_with_data"
        assert not paths.identity_file.exists()
        assert not paths.current_generation_file.exists()
        assert not lifecycle_bootstrap_marker_path(paths).exists()

        existing = store.read_lifecycle_readonly()
        assert existing is not None
        assert existing.runtime_id == other_rid
        assert existing.startup_sequence == 1
        started = store.enter_starting(
            runtime_id=other_rid,
            owner=_make_owner(INST_2, pid=402),
            registry_revision=Revision(0),
            now_iso=LATER,
        )
        assert isinstance(started, LifecycleHandoffRecord)
        assert started.runtime_id == other_rid
        assert started.startup_sequence == 2


def test_m3c_existing_lifecycle_rejects_identity_or_generation_loss_and_conflict(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths = _make_paths(monkeypatch, tmp_path, "life-m3c-continuity")
    identity_store = MachineIdentity(paths)
    store = AgentLifecycleStore(paths)
    marker = lifecycle_bootstrap_marker_path(paths)

    host_id = HostId(read_host_machine_id())
    rec = identity_store.load_or_initialize(now_iso=NOW, seed="m3c-seed")
    marker_bytes = marker.read_bytes()
    init = store.initialize_fresh(runtime_id=rec.runtime_id, registry_revision=Revision(0), now_iso=NOW)
    assert isinstance(init, LifecycleHandoffRecord)
    assert init.state == "STOPPED"
    assert init.startup_sequence == 1
    assert not marker.exists()

    lifecycle_bytes = paths.agent_lifecycle_file.read_bytes()
    id_bytes = paths.identity_file.read_bytes()
    gen_bytes = paths.current_generation_file.read_bytes()
    other_seed = "m3c-other-seed"
    other_rid = compute_runtime_id(other_seed, host_id)
    ext_gen = tmp_path / "external-generation.json"
    ext_gen.write_bytes(gen_bytes)

    def _restore_valid() -> None:
        if os.path.lexists(paths.identity_file):
            paths.identity_file.unlink()
        if os.path.lexists(paths.current_generation_file):
            paths.current_generation_file.unlink()
        if os.path.lexists(marker):
            marker.unlink()
        paths.identity_file.write_bytes(id_bytes)
        paths.current_generation_file.write_bytes(gen_bytes)

    def _assert_blocked(*, with_marker: bool) -> None:
        if with_marker:
            marker.write_bytes(marker_bytes)
        with pytest.raises(LifecycleStateCorruptError) as start_exc:
            store.enter_starting(
                runtime_id=rec.runtime_id,
                owner=_make_owner(INST_1, pid=501),
                registry_revision=Revision(0),
                now_iso=LATER,
            )
        assert start_exc.value.code == "lifecycle_identity_invalid"

        mutator_called = False

        def _mutator(cur: LifecycleHandoffRecord | None) -> LifecycleHandoffRecord | None:
            nonlocal mutator_called
            mutator_called = True
            assert cur is not None
            return LifecycleHandoffRecord(
                schema_version=2,
                state="ACTIVE",
                runtime_id=cur.runtime_id,
                startup_sequence=cur.startup_sequence,
                registry_revision=cur.registry_revision,
                exiting_from_wake_turn=None,
                owner=_make_owner(INST_1, pid=501),
                owner_exited=False,
                handover=None,
                updated_at=LATER,
            )

        with pytest.raises(LifecycleStateCorruptError) as update_exc:
            store.locked_update(_mutator)
        assert update_exc.value.code == "lifecycle_identity_invalid"
        assert mutator_called is False
        assert paths.agent_lifecycle_file.read_bytes() == lifecycle_bytes
        if with_marker:
            assert marker.read_bytes() == marker_bytes
        else:
            assert not os.path.lexists(marker)

    for with_marker in (False, True):
        # Missing current-generation.json
        _restore_valid()
        paths.current_generation_file.unlink()
        _assert_blocked(with_marker=with_marker)

        # Conflicting current-generation.json (different valid runtime_id)
        _restore_valid()
        paths.current_generation_file.write_text(
            json.dumps(
                {
                    "schema_version": MACHINE_SCHEMA_VERSION,
                    "runtime_id": other_rid.value,
                    "previous_runtime_id": None,
                    "published_at": LATER,
                }
            ),
            encoding="utf-8",
        )
        _assert_blocked(with_marker=with_marker)

        # Symlinked current-generation.json
        _restore_valid()
        paths.current_generation_file.unlink()
        paths.current_generation_file.symlink_to(ext_gen)
        _assert_blocked(with_marker=with_marker)

        # Missing identity.json while current-generation.json remains
        _restore_valid()
        paths.identity_file.unlink()
        _assert_blocked(with_marker=with_marker)

        # Conflicting identity.json (valid record for current host with different runtime_id)
        _restore_valid()
        paths.identity_file.write_text(
            json.dumps(
                {
                    "schema_version": MACHINE_SCHEMA_VERSION,
                    "seed": other_seed,
                    "runtime_id": other_rid.value,
                    "host_id": host_id.value,
                    "created_at": LATER,
                }
            ),
            encoding="utf-8",
        )
        _assert_blocked(with_marker=with_marker)

    # Positive control: once identity and generation match again, startup and update succeed.
    _restore_valid()
    started = store.enter_starting(
        runtime_id=rec.runtime_id,
        owner=_make_owner(INST_1, pid=501),
        registry_revision=Revision(0),
        now_iso=LATER,
    )
    assert isinstance(started, LifecycleHandoffRecord)
    assert started.state == "STARTING"
    assert started.startup_sequence == 2

    active = store.locked_update(
        lambda cur: (
            LifecycleHandoffRecord(
                schema_version=2,
                state="ACTIVE",
                runtime_id=cur.runtime_id,
                startup_sequence=cur.startup_sequence,
                registry_revision=cur.registry_revision,
                exiting_from_wake_turn=None,
                owner=cur.owner,
                owner_exited=False,
                handover=None,
                updated_at=LATER,
            )
            if cur is not None
            else None
        )
    )
    assert isinstance(active, LifecycleHandoffRecord)
    assert active.state == "ACTIVE"
    assert active.startup_sequence == 2

    # Positive control: lifecycle-only root (no identity.json, no current-generation.json) still works.
    life_only_paths = _make_paths(monkeypatch, tmp_path, "life-m3c-only")
    life_only = AgentLifecycleStore(life_only_paths)
    lo_init = life_only.initialize_fresh(runtime_id=RUNTIME_ID, registry_revision=Revision(0), now_iso=NOW)
    assert isinstance(lo_init, LifecycleHandoffRecord)
    assert lo_init.state == "STOPPED"
    assert lo_init.startup_sequence == 1
    lo_start = life_only.enter_starting(
        runtime_id=RUNTIME_ID,
        owner=_make_owner(INST_2, pid=502),
        registry_revision=Revision(0),
        now_iso=LATER,
    )
    assert isinstance(lo_start, LifecycleHandoffRecord)
    assert lo_start.state == "STARTING"
    assert lo_start.startup_sequence == 2
    lo_active = life_only.locked_update(
        lambda cur: (
            LifecycleHandoffRecord(
                schema_version=2,
                state="ACTIVE",
                runtime_id=cur.runtime_id,
                startup_sequence=cur.startup_sequence,
                registry_revision=cur.registry_revision,
                exiting_from_wake_turn=None,
                owner=cur.owner,
                owner_exited=False,
                handover=None,
                updated_at=LATER,
            )
            if cur is not None
            else None
        )
    )
    assert isinstance(lo_active, LifecycleHandoffRecord)
    assert lo_active.state == "ACTIVE"
    assert lo_active.startup_sequence == 2


def test_lifecycle_local_wake_turn_monotonicity_and_bump(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    paths = _make_paths(monkeypatch, tmp_path, "life-wake-turn")
    store = AgentLifecycleStore(paths)
    init = store.initialize_fresh(runtime_id=RUNTIME_ID, registry_revision=Revision(1), now_iso=NOW)
    assert isinstance(init, LifecycleHandoffRecord)
    assert init.local_wake_turn == 0

    b1 = store.bump_wake_turn(now_iso=LATER)
    assert isinstance(b1, LifecycleHandoffRecord)
    assert b1.local_wake_turn == 1
    assert b1.startup_sequence == 1

    starting = store.enter_starting(
        runtime_id=RUNTIME_ID,
        owner=_make_owner(INST_1, pid=601),
        registry_revision=Revision(1),
        now_iso=LATER,
    )
    assert isinstance(starting, LifecycleHandoffRecord)
    assert starting.local_wake_turn == 1
    assert starting.startup_sequence == 2

    b2 = store.bump_wake_turn(now_iso=LATER)
    assert isinstance(b2, LifecycleHandoffRecord)
    assert b2.local_wake_turn == 2

    with pytest.raises(LifecycleStateCorruptError, match="local_wake_turn must be monotonically non-decreasing"):
        store.locked_update(
            lambda cur: (
                LifecycleHandoffRecord(
                    schema_version=2,
                    state="ACTIVE",
                    runtime_id=cur.runtime_id,
                    startup_sequence=cur.startup_sequence,
                    registry_revision=cur.registry_revision,
                    exiting_from_wake_turn=None,
                    owner=cur.owner,
                    owner_exited=False,
                    handover=None,
                    updated_at=LATER,
                    local_wake_turn=1,
                )
                if cur is not None
                else None
            )
        )
