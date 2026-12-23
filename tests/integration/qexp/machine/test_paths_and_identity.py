"""Integration tests for ``qexp_v2.machine`` errors, paths, volume checks, and identity."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import stat
from pathlib import Path

import pytest

from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AttemptId,
    AuthorityDomain,
    FailClosedError,
    HostId,
    InstanceId,
    ProjectId,
    QexpError,
    ReasonRef,
    TaskId,
    ValidationError,
)
from qqtools.plugins.qexp.machine import (
    DEFAULT_MACHINE_RUNTIME_ROOT,
    MACHINE_REASON_NAMESPACE,
    MACHINE_RUNTIME_ROOT_ENV,
    MACHINE_SCHEMA_VERSION,
    PREEMPTIBLE_LEASE_BOOTSTRAP_MARKER_NAME,
    BusyLockYield,
    CurrentGenerationRecord,
    IdleInstanceId,
    LifecycleStateCorruptError,
    MachineConfigError,
    MachineError,
    MachineIdentity,
    MachineIdentityError,
    MachineIdentityRecord,
    MachinePaths,
    MachineReasonCode,
    MachineVolumeError,
    RecoveryMutationBlocked,
    RegistryError,
    ResponsibilityTransitionError,
    compute_runtime_id,
    detect_legacy_idle_markers,
    preemptible_lease_bootstrap_marker_path,
    verify_local_persistent_volume,
)
from qqtools.plugins.qexp.storage import ReadOnlyViolationError, os_env, read_only_guard


def _mountinfo(mount_point: str, fstype: str) -> str:
    return f"100 1 8:1 / {mount_point} rw,relatime - {fstype} /dev/sda1 rw\n"


def _host_local_persistent(monkeypatch: pytest.MonkeyPatch, fstype: str = "ext4") -> None:
    def _fake_classify(path: str | Path, *, mountinfo_text: str | None = None) -> os_env.MountClassification:
        return os_env.MountClassification(
            fstype=fstype,
            mount_point="/",
            locality="local_persistent",
            is_overlay=(fstype == "overlay"),
        )

    monkeypatch.setattr(os_env, "classify_filesystem_mount", _fake_classify)


def test_reason_codes_and_error_hierarchy() -> None:
    assert MACHINE_REASON_NAMESPACE == "machine"
    expected_codes = {
        "busy_lock_yield",
        "volume_shared_or_unknown",
        "volume_volatile",
        "uncanonical_shared_root",
        "lifecycle_state_corrupt",
        "census_incomplete",
        "backpressure_cap_exceeded",
        "capacity_uncertain",
        "waiting_for_idle_exit",
        "borrow_grant_invalid",
        "borrow_grant_consumed",
        "idle_go_owner_mismatch",
        "idle_go_config_changed",
        "idle_go_handoff_changed",
        "idle_go_permit_expired",
        "idle_go_demand_changed",
        "idle_go_stop_pending",
        "idle_go_lane_occupied",
        "name_mismatch",
        "recovery_active",
        "cas_conflict",
    }
    assert len(MachineReasonCode) == 21
    assert {code.value for code in MachineReasonCode} == expected_codes
    for code in MachineReasonCode:
        ref = code.to_reason_ref()
        assert ref == ReasonRef(namespace="machine", code=code.value)

    yielded = BusyLockYield(lock_name="local_admission")
    assert yielded.lock_name == "local_admission"
    assert yielded.reason == MachineReasonCode.BUSY_LOCK_YIELD.to_reason_ref()
    with pytest.raises(ValueError):
        BusyLockYield(lock_name="")

    for cls in (
        MachineVolumeError,
        MachineIdentityError,
        RegistryError,
        ResponsibilityTransitionError,
        MachineConfigError,
    ):
        assert issubclass(cls, MachineError)
        assert issubclass(cls, QexpError)
        err = cls("test_code", "test message")
        assert err.domain == AuthorityDomain.MACHINE
    assert issubclass(RecoveryMutationBlocked, RegistryError)

    life_err = LifecycleStateCorruptError("missing", "lifecycle missing")
    assert isinstance(life_err, FailClosedError)
    assert life_err.domain == AuthorityDomain.MACHINE
    assert life_err.reason == MachineReasonCode.LIFECYCLE_STATE_CORRUPT.to_reason_ref()


def test_idle_instance_id_validation_and_distinctness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _host_local_persistent(monkeypatch)
    valid = IdleInstanceId("idle-01_run")
    assert valid.value == "idle-01_run"
    assert IdleInstanceId("a").value == "a"
    assert len(IdleInstanceId("a" * 64).value) == 64

    agent_instance = InstanceId("a" * 32)
    assert not isinstance(agent_instance, IdleInstanceId)
    assert not isinstance(valid, InstanceId)

    for bad in ("", "a" * 65, "-bad", "_bad", "Upper", "a/b", "a\\b", "a..b", "a.b", "a\x00b", "a b"):
        with pytest.raises(ValidationError):
            IdleInstanceId(bad)

    paths = MachinePaths.resolve(tmp_path / "machine")
    assert paths.idle_job_instance_dir(valid) == paths.root / "idle-job" / "instances" / "idle-01_run"
    assert (
        paths.idle_job_exit_receipt_file(valid)
        == paths.root / "idle-job" / "instances" / "idle-01_run" / "exit-receipt.json"
    )
    for removed in (
        "idle_job_ownership_file",
        "idle_job_demand_file",
        "idle_job_state_file",
        "idle_job_instance_lock",
    ):
        assert not hasattr(paths, removed)

    with pytest.raises(ValidationError):
        paths.idle_job_instance_dir(agent_instance)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        paths.idle_job_exit_receipt_file("idle-01_run")  # type: ignore[arg-type]


@pytest.mark.parametrize("fstype", ["ext4", "xfs", "btrfs", "overlay"])
def test_verify_volume_accepts_local_persistent(tmp_path: Path, fstype: str) -> None:
    root = tmp_path / "runtime"
    root.mkdir()
    classification = verify_local_persistent_volume(root, mountinfo_text=_mountinfo("/", fstype))
    assert classification.locality == "local_persistent"
    assert classification.fstype == fstype


@pytest.mark.parametrize("fstype", ["tmpfs", "ramfs"])
def test_verify_volume_volatile_policy(tmp_path: Path, fstype: str) -> None:
    root = tmp_path / "runtime"
    root.mkdir()
    mountinfo = _mountinfo("/", fstype)

    with pytest.raises(MachineVolumeError) as exc_info:
        verify_local_persistent_volume(root, mountinfo_text=mountinfo)
    assert exc_info.value.reason == MachineReasonCode.VOLUME_VOLATILE.to_reason_ref()

    classification = verify_local_persistent_volume(
        root,
        allow_volatile_for_test=True,
        mountinfo_text=mountinfo,
    )
    assert classification.locality == "local_volatile"


@pytest.mark.parametrize("fstype", ["nfs", "nfs4", "lustre", "cifs", "fuse.sshfs", "unknown_fs"])
def test_verify_volume_rejects_remote_or_unknown_even_with_volatile_flag(tmp_path: Path, fstype: str) -> None:
    root = tmp_path / "runtime"
    root.mkdir()
    mountinfo = _mountinfo("/", fstype)

    for allow_volatile in (False, True):
        with pytest.raises(MachineVolumeError) as exc_info:
            verify_local_persistent_volume(
                root,
                allow_volatile_for_test=allow_volatile,
                mountinfo_text=mountinfo,
            )
        assert exc_info.value.reason == MachineReasonCode.VOLUME_SHARED_OR_UNKNOWN.to_reason_ref()


def test_verify_volume_rejects_qexp_marker_symlink_and_nondir(tmp_path: Path) -> None:
    mountinfo = _mountinfo("/", "ext4")

    # Path named .qexp or beneath .qexp
    with pytest.raises(MachineVolumeError) as exc_info:
        verify_local_persistent_volume(tmp_path / "proj" / ".qexp", mountinfo_text=mountinfo)
    assert exc_info.value.reason == MachineReasonCode.VOLUME_SHARED_OR_UNKNOWN.to_reason_ref()

    with pytest.raises(MachineVolumeError):
        verify_local_persistent_volume(tmp_path / "proj" / ".qexp" / "sub", mountinfo_text=mountinfo)

    # Path containing schema/version.json
    project_like = tmp_path / "project_like"
    (project_like / "schema").mkdir(parents=True)
    (project_like / "schema" / "version.json").write_text("{}", encoding="utf-8")
    with pytest.raises(MachineVolumeError):
        verify_local_persistent_volume(project_like, mountinfo_text=mountinfo)

    # Symlink at root and symlink at parent component
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    link_root = tmp_path / "link_root"
    link_root.symlink_to(real_dir)
    with pytest.raises(MachineVolumeError):
        verify_local_persistent_volume(link_root, mountinfo_text=mountinfo)
    with pytest.raises(MachineVolumeError):
        verify_local_persistent_volume(link_root / "nested", mountinfo_text=mountinfo)

    # Non-directory at root
    reg_file = tmp_path / "not_a_dir"
    reg_file.write_text("x", encoding="utf-8")
    with pytest.raises(MachineVolumeError):
        verify_local_persistent_volume(reg_file, mountinfo_text=mountinfo)


def test_machine_paths_resolve_env_and_layout_properties(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _host_local_persistent(monkeypatch)
    custom = tmp_path / "custom-rt"
    paths = MachinePaths.resolve(env={MACHINE_RUNTIME_ROOT_ENV: str(custom)})
    assert paths.root == custom

    home = tmp_path / "home"
    default_paths = MachinePaths.resolve(env={"HOME": str(home)})
    assert default_paths.root == home / DEFAULT_MACHINE_RUNTIME_ROOT.removeprefix("~/")

    pid = ProjectId("proj_1")
    tid = TaskId("0123456789ab")
    aid = AttemptId(tid, 2)
    acq = AcquisitionId("acq_abc")

    assert paths.identity_file == custom / "identity.json"
    assert paths.current_generation_file == custom / "current-generation.json"
    assert paths.replacement_transaction_file == custom / "replacement-transaction.json"
    assert paths.config_file == custom / "config.json"
    assert paths.gpu_policy_file == custom / "gpu-policy.json"
    assert paths.cpu_policy_file == custom / "cpu-policy.json"
    assert paths.projects_registry_file == custom / "projects-registry.json"
    assert paths.scheduler_lock == custom / "locks" / "scheduler.lock"
    assert paths.agent_lifecycle_lock == custom / "locks" / "agent_lifecycle.lock"
    assert paths.config_lock == custom / "locks" / "config.lock"
    assert paths.registry_lock == custom / "locks" / "registry.lock"
    assert paths.local_admission_lock == custom / "locks" / "local_admission.lock"
    assert paths.maintenance_local_eligibility_lock == custom / "locks" / "maintenance-local-eligibility.lock"
    assert paths.launch_lock(pid, aid) == custom / "locks" / f"launch-{pid.value}-{aid.value}.lock"
    assert paths.attempt_control_lock(pid, aid) == custom / "locks" / f"attempt-control-{pid.value}-{aid.value}.lock"
    assert paths.isolation_epoch_file == custom / "isolation" / "epoch.json"
    assert paths.responsibility_file(acq) == custom / "responsibilities" / f"{acq.value}.json"
    assert paths.project_recovery_dir == custom / "project-recovery"
    assert paths.preemptible_lease_file == custom / "preemptible-lease.json"
    assert paths.idle_job_config_file == custom / "idle-job" / "config.json"
    assert paths.idle_job_status_file == custom / "idle-job" / "status.json"
    assert paths.attempt_evidence_dir(pid, aid) == custom / "evidence" / pid.value / aid.value
    assert paths.agent_lifecycle_file == custom / "agent" / "lifecycle.json"
    assert paths.diagnostics_instance_file == custom / "diagnostics" / "instance.json"
    assert paths.diagnostics_health_file == custom / "diagnostics" / "control-plane-health.json"
    assert paths.diagnostics_faults_file == custom / "diagnostics" / "faults.json"
    assert paths.notifications_dir == custom / "notifications"
    assert paths.archives_dir == custom / "archives"

    paths.ensure_layout()
    assert paths.locks_dir.is_dir()
    assert paths.responsibilities_dir.is_dir()
    assert (paths.project_recovery_dir / "ops").is_dir()
    assert (paths.project_recovery_dir / "receipts").is_dir()
    assert stat.S_IMODE(paths.notifications_dir.stat().st_mode) == 0o700


def test_readonly_guard_zero_writes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _host_local_persistent(monkeypatch)
    root = tmp_path / "fresh-readonly"

    with read_only_guard("test_readonly"):
        paths = MachinePaths.resolve(root)
        identity = MachineIdentity(paths)
        assert identity.load_readonly() is None
        assert identity.load_current_generation_readonly() is None
        assert identity.has_authoritative_data() is False
        identity.require_fresh_runtime()
        with pytest.raises(ReadOnlyViolationError):
            paths.ensure_layout()
        with pytest.raises(ReadOnlyViolationError):
            identity.load_or_initialize(now_iso="2026-12-21T00:00:00Z", seed="seed-ro")

    assert not root.exists()


def test_identity_deterministic_initialization_and_host_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _host_local_persistent(monkeypatch)
    host_a = "host-alpha-001"
    monkeypatch.setattr(os_env, "read_host_machine_id", lambda: host_a)
    # Re-patch symbol imported into machine.identity as well.
    import qqtools.plugins.qexp.machine.identity as identity_mod

    monkeypatch.setattr(identity_mod, "read_host_machine_id", lambda: host_a)

    expected = hashlib.sha256(b"my-seed\x00host-alpha-001").hexdigest()
    assert compute_runtime_id("my-seed", HostId(host_a)).value == expected

    paths = MachinePaths.resolve(tmp_path / "machine")
    identity = MachineIdentity(paths)
    rec = identity.load_or_initialize(now_iso="2026-12-21T00:05:00Z", seed="my-seed")
    assert isinstance(rec, MachineIdentityRecord)
    assert rec.schema_version == MACHINE_SCHEMA_VERSION
    assert rec.runtime_id.value == expected
    assert rec.host_id == HostId(host_a)
    assert rec.created_at == "2026-12-21T00:05:00Z"

    gen = identity.load_current_generation_readonly()
    assert isinstance(gen, CurrentGenerationRecord)
    assert gen.schema_version == MACHINE_SCHEMA_VERSION
    assert gen.runtime_id == rec.runtime_id
    assert gen.previous_runtime_id is None
    assert gen.published_at == "2026-12-21T00:05:00Z"

    # Idempotent reload
    assert identity.load_or_initialize(now_iso="2026-12-22T00:00:00Z", seed="other") == rec
    with pytest.raises(MachineIdentityError):
        identity.require_fresh_runtime()

    # Read-only load succeeds under read_only_guard
    with read_only_guard("test_reload"):
        assert identity.load_readonly() == rec

    # Host mismatch detection (e.g. copied runtime root to another host)
    monkeypatch.setattr(identity_mod, "read_host_machine_id", lambda: "host-beta-002")
    with pytest.raises(MachineIdentityError) as exc_info:
        identity.load_readonly()
    assert exc_info.value.code == "host_id_mismatch"


def test_identity_rejects_corrupt_unknown_keys_tampered_and_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _host_local_persistent(monkeypatch)
    import qqtools.plugins.qexp.machine.identity as identity_mod

    monkeypatch.setattr(identity_mod, "read_host_machine_id", lambda: "host-alpha-001")

    paths = MachinePaths.resolve(tmp_path / "machine")
    paths.root.mkdir()
    identity = MachineIdentity(paths)
    good_rid = compute_runtime_id("seed-1", HostId("host-alpha-001")).value
    base_payload = {
        "schema_version": 2,
        "seed": "seed-1",
        "runtime_id": good_rid,
        "host_id": "host-alpha-001",
        "created_at": "2026-12-21T00:05:00Z",
    }

    # Unknown key
    paths.identity_file.write_text(json.dumps({**base_payload, "extra": 1}), encoding="utf-8")
    with pytest.raises(MachineIdentityError):
        identity.load_readonly()

    # Wrong schema_version (including bool-as-int)
    for bad_ver in (1, True):
        paths.identity_file.write_text(json.dumps({**base_payload, "schema_version": bad_ver}), encoding="utf-8")
        with pytest.raises(MachineIdentityError):
            identity.load_readonly()

    # Tampered runtime_id
    paths.identity_file.write_text(json.dumps({**base_payload, "runtime_id": "0" * 64}), encoding="utf-8")
    with pytest.raises(MachineIdentityError):
        identity.load_readonly()

    # Duplicate key / corrupt JSON
    paths.identity_file.write_text(
        '{"schema_version":2,"schema_version":2,"seed":"s","runtime_id":"'
        + good_rid
        + '","host_id":"host-alpha-001","created_at":"2026-12-21T00:05:00Z"}',
        encoding="utf-8",
    )
    with pytest.raises(MachineIdentityError):
        identity.load_readonly()

    paths.identity_file.write_text("{not-json", encoding="utf-8")
    with pytest.raises(MachineIdentityError):
        identity.load_readonly()

    # Symlink identity.json
    real_id = tmp_path / "real-identity.json"
    real_id.write_text(json.dumps(base_payload), encoding="utf-8")
    paths.identity_file.unlink()
    paths.identity_file.symlink_to(real_id)
    with pytest.raises(MachineIdentityError):
        identity.load_readonly()


@pytest.mark.parametrize(
    "marker_relpath",
    [
        "projects-registry.json",
        "config.json",
        "responsibilities/acq1.json",
        "agent/lifecycle.json",
        "agent/.bootstrap-pending",
        "current-generation.json",
        "preemptible-lease.json",
        "idle-job/ownership.json",
    ],
)
def test_identity_missing_with_authoritative_data_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    marker_relpath: str,
) -> None:
    _host_local_persistent(monkeypatch)
    paths = MachinePaths.resolve(tmp_path / "machine")
    marker = paths.root / marker_relpath
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("{}", encoding="utf-8")

    identity = MachineIdentity(paths)
    assert identity.has_authoritative_data() is True
    assert identity.load_readonly() is None

    with pytest.raises(MachineIdentityError) as exc_info:
        identity.load_or_initialize(now_iso="2026-12-21T00:05:00Z", seed="should-not-mint")
    expected_code = (
        "missing_identity_keys" if marker_relpath == "agent/.bootstrap-pending" else "identity_missing_with_data"
    )
    assert exc_info.value.code == expected_code
    assert not paths.identity_file.exists()


def test_empty_responsibilities_dir_is_not_authoritative_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _host_local_persistent(monkeypatch)
    paths = MachinePaths.resolve(tmp_path / "machine")
    paths.responsibilities_dir.mkdir(parents=True)

    identity = MachineIdentity(paths)
    assert identity.has_authoritative_data() is False
    rec = identity.load_or_initialize(now_iso="2026-12-21T00:05:00Z", seed="fresh-seed")
    assert rec.seed == "fresh-seed"


def test_machine_paths_direct_and_resolve_enforce_identical_volume_gates(tmp_path: Path) -> None:
    ext4_info = _mountinfo("/", "ext4")
    tmpfs_info = _mountinfo("/", "tmpfs")
    nfs_info = _mountinfo("/", "nfs4")
    unknown_info = _mountinfo("/", "unknown_fs")

    # Forbidden .qexp path (direct and resolve)
    qexp_path = tmp_path / ".qexp" / "rt"
    for fn in (
        lambda: MachinePaths(qexp_path, mountinfo_text=ext4_info),
        lambda: MachinePaths.resolve(qexp_path, mountinfo_text=ext4_info),
        lambda: MachinePaths(qexp_path, allow_volatile_for_test=True, mountinfo_text=tmpfs_info),
        lambda: MachinePaths.resolve(qexp_path, allow_volatile_for_test=True, mountinfo_text=tmpfs_info),
    ):
        with pytest.raises(MachineVolumeError) as exc_info:
            fn()
        assert exc_info.value.code == "qexp_root_rejected"
    assert not qexp_path.exists()

    # Symlink component (direct and resolve)
    real_dir = tmp_path / "real_rt"
    real_dir.mkdir()
    link_dir = tmp_path / "link_rt"
    link_dir.symlink_to(real_dir)
    for target in (link_dir, link_dir / "nested"):
        for fn in (
            lambda p=target: MachinePaths(p, mountinfo_text=ext4_info),
            lambda p=target: MachinePaths.resolve(p, mountinfo_text=ext4_info),
            lambda p=target: MachinePaths(p, allow_volatile_for_test=True, mountinfo_text=tmpfs_info),
        ):
            with pytest.raises(MachineVolumeError) as exc_info:
                fn()
            assert exc_info.value.code == "symlink_rejected"

    # Remote and unknown filesystems rejected even when allow_volatile_for_test=True
    rt_dir = tmp_path / "rt"
    rt_dir.mkdir()
    for info in (nfs_info, unknown_info):
        for allow_volatile in (False, True):
            for fn in (
                lambda mi=info, av=allow_volatile: MachinePaths(rt_dir, allow_volatile_for_test=av, mountinfo_text=mi),
                lambda mi=info, av=allow_volatile: MachinePaths.resolve(
                    rt_dir, allow_volatile_for_test=av, mountinfo_text=mi
                ),
            ):
                with pytest.raises(MachineVolumeError) as exc_info:
                    fn()
                assert exc_info.value.reason == MachineReasonCode.VOLUME_SHARED_OR_UNKNOWN.to_reason_ref()

    # Volatile filesystem rejected by default and accepted only with allow_volatile_for_test=True
    for fn in (
        lambda: MachinePaths(rt_dir, mountinfo_text=tmpfs_info),
        lambda: MachinePaths.resolve(rt_dir, mountinfo_text=tmpfs_info),
    ):
        with pytest.raises(MachineVolumeError) as exc_info:
            fn()
        assert exc_info.value.reason == MachineReasonCode.VOLUME_VOLATILE.to_reason_ref()

    direct_ok = MachinePaths(rt_dir, allow_volatile_for_test=True, mountinfo_text=tmpfs_info)
    resolve_ok = MachinePaths.resolve(rt_dir, allow_volatile_for_test=True, mountinfo_text=tmpfs_info)
    assert direct_ok == resolve_ok
    assert hash(direct_ok) == hash(resolve_ok)
    assert direct_ok.root == rt_dir


@pytest.mark.parametrize(
    "marker_relpath",
    [
        "replacement-transaction.json",
        "gpu-policy.json",
        "cpu-policy.json",
        "evidence/proj-1/0123456789ab-a1/exit.json",
        "project-recovery/state.json",
        "project-recovery/ops/op-1.json",
        "project-recovery/receipts/rcpt-1.json",
        "idle-job/config.json",
        "idle-job/demand.json",
        "idle-job/state.json",
        "idle-job/status.json",
        "idle-job/instances/idle-1/intent.json",
        "archives/old.json",
    ],
)
def test_identity_fails_closed_on_extended_authority_inventory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    marker_relpath: str,
) -> None:
    _host_local_persistent(monkeypatch)
    paths = MachinePaths.resolve(tmp_path / "machine")
    marker = paths.root / marker_relpath
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("{}", encoding="utf-8")

    identity = MachineIdentity(paths)
    assert identity.has_authoritative_data() is True
    with pytest.raises(MachineIdentityError) as exc_info:
        identity.load_or_initialize(now_iso="2026-12-21T00:05:00Z", seed="should-not-mint")
    assert exc_info.value.code == "identity_missing_with_data"
    assert not paths.identity_file.exists()
    assert not paths.current_generation_file.exists()


@pytest.mark.parametrize(
    "link_relpath",
    [
        "replacement-transaction.json",
        "gpu-policy.json",
        "cpu-policy.json",
        "current-generation.json",
        "evidence/dangling-proj",
        "project-recovery/ops/dangling",
        "idle-job/instances/dangling",
        "archives/dangling",
        "agent",
        "agent/.bootstrap-pending",
        "idle-job",
    ],
)
def test_identity_fails_closed_on_dangling_symlinks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    link_relpath: str,
) -> None:
    _host_local_persistent(monkeypatch)
    paths = MachinePaths.resolve(tmp_path / "machine")
    link_path = paths.root / link_relpath
    link_path.parent.mkdir(parents=True, exist_ok=True)
    link_path.symlink_to(tmp_path / "does-not-exist")

    identity = MachineIdentity(paths)
    assert identity.has_authoritative_data() is True
    with pytest.raises(MachineIdentityError) as exc_info:
        identity.load_or_initialize(now_iso="2026-12-21T00:05:00Z", seed="should-not-mint")
    expected_code = (
        "lifecycle_bootstrap_corrupt" if link_relpath == "agent/.bootstrap-pending" else "identity_missing_with_data"
    )
    assert exc_info.value.code == expected_code
    assert not os.path.lexists(paths.identity_file)
    if link_relpath == "current-generation.json":
        assert os.path.islink(paths.current_generation_file)
        assert os.readlink(paths.current_generation_file) == os.fspath(tmp_path / "does-not-exist")
    else:
        assert not os.path.lexists(paths.current_generation_file)


def test_identity_fails_closed_on_unreadable_subdir_and_allows_empty_layout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _host_local_persistent(monkeypatch)
    paths = MachinePaths.resolve(tmp_path / "machine")
    paths.ensure_layout()

    identity = MachineIdentity(paths)
    assert identity.has_authoritative_data() is False

    real_scandir = os.scandir

    def _deny_evidence(path: os.PathLike[str] | str) -> object:
        if Path(path) == paths.evidence_dir:
            raise PermissionError(errno.EACCES, "Permission denied", os.fspath(path))
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", _deny_evidence)
    assert identity.has_authoritative_data() is True
    with pytest.raises(MachineIdentityError) as exc_info:
        identity.load_or_initialize(now_iso="2026-12-21T00:05:00Z", seed="should-not-mint")
    assert exc_info.value.code == "identity_missing_with_data"
    assert not paths.identity_file.exists()
    assert not paths.current_generation_file.exists()

    # Once readable again, empty layout directories remain harmless.
    monkeypatch.setattr(os, "scandir", real_scandir)
    assert identity.has_authoritative_data() is False
    rec = identity.load_or_initialize(now_iso="2026-12-21T00:05:00Z", seed="fresh-layout-seed")
    assert rec.seed == "fresh-layout-seed"


def test_identity_creates_one_shot_bootstrap_marker_only_on_fresh_install(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _host_local_persistent(monkeypatch)
    from qqtools.plugins.qexp.machine.identity import lifecycle_bootstrap_marker_path

    paths = MachinePaths.resolve(tmp_path / "machine-bootstrap")
    identity = MachineIdentity(paths)
    marker = lifecycle_bootstrap_marker_path(paths)

    assert not marker.exists()
    rec = identity.load_or_initialize(now_iso="2026-12-21T00:05:00Z", seed="boot-seed")
    assert marker.is_file()
    payload = json.loads(marker.read_text(encoding="utf-8"))
    assert payload == {
        "schema_version": MACHINE_SCHEMA_VERSION,
        "seed": rec.seed,
        "runtime_id": rec.runtime_id.value,
        "created_at": rec.created_at,
    }
    parsed = identity.read_lifecycle_bootstrap_readonly()
    assert parsed is not None
    assert parsed[0] == rec.runtime_id

    # Once consumed/removed, reload of an existing identity must NEVER recreate the bootstrap marker.
    marker.unlink()
    reloaded = identity.load_or_initialize(now_iso="2026-12-22T00:00:00Z", seed="other-seed")
    assert reloaded == rec
    assert not marker.exists()
    assert identity.read_lifecycle_bootstrap_readonly() is None

    # Missing current-generation.json without bootstrap marker fails closed and never recreates files.
    saved_gen_bytes = paths.current_generation_file.read_bytes()
    paths.current_generation_file.unlink()
    with pytest.raises(MachineIdentityError) as missing_gen_exc:
        identity.load_or_initialize(now_iso="2026-12-22T00:00:00Z", seed="other-seed")
    assert missing_gen_exc.value.code == "current_generation_missing"
    assert not marker.exists()
    assert not paths.current_generation_file.exists()
    paths.current_generation_file.write_bytes(saved_gen_bytes)

    # Corrupt, wrong-schema, host/runtime mismatch, and symlinked markers fail closed.
    marker.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(MachineIdentityError) as exc_info:
        identity.read_lifecycle_bootstrap_readonly()
    assert exc_info.value.code == "lifecycle_bootstrap_corrupt"

    marker.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "seed": rec.seed,
                "runtime_id": rec.runtime_id.value,
                "created_at": rec.created_at,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(MachineIdentityError):
        identity.read_lifecycle_bootstrap_readonly()

    marker.write_text(
        json.dumps(
            {
                "schema_version": MACHINE_SCHEMA_VERSION,
                "seed": "tampered-seed",
                "runtime_id": rec.runtime_id.value,
                "created_at": rec.created_at,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(MachineIdentityError) as mismatch_exc:
        identity.read_lifecycle_bootstrap_readonly()
    assert mismatch_exc.value.code == "runtime_id_mismatch"

    real_file = tmp_path / "real-marker.json"
    real_file.write_text(json.dumps(payload), encoding="utf-8")
    marker.unlink()
    marker.symlink_to(real_file)
    with pytest.raises(MachineIdentityError) as sym_exc:
        identity.read_lifecycle_bootstrap_readonly()
    assert sym_exc.value.code == "lifecycle_bootstrap_corrupt"


@pytest.mark.parametrize(
    "boundary",
    [
        "before_marker",
        "before_identity",
        "before_generation",
        "after_generation_before_return",
    ],
)
def test_identity_bootstrap_first_publication_resumes_all_boundaries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    boundary: str,
) -> None:
    _host_local_persistent(monkeypatch)
    import qqtools.plugins.qexp.machine.identity as identity_mod
    from qqtools.plugins.qexp.machine.identity import lifecycle_bootstrap_marker_path

    host_id = "host-m3a-001"
    monkeypatch.setattr(identity_mod, "read_host_machine_id", lambda: host_id)
    paths = MachinePaths.resolve(tmp_path / f"rt-{boundary}")
    identity = MachineIdentity(paths)
    marker = lifecycle_bootstrap_marker_path(paths)
    seed = f"seed-{boundary}"
    expected_rid = compute_runtime_id(seed, HostId(host_id))
    created_at = "2026-12-21T00:05:00Z"
    later_at = "2026-12-22T01:00:00Z"

    real_create = identity_mod.create_if_absent_json
    published_order: list[str] = []

    def _faulting_create(path: Path, value: object, **kwargs: object) -> os.stat_result:
        name = Path(path).name
        if boundary == "before_marker" and name == ".bootstrap-pending":
            raise OSError(errno.EIO, "injected before marker")
        if boundary == "before_identity" and name == "identity.json":
            raise OSError(errno.EIO, "injected before identity")
        if boundary == "before_generation" and name == "current-generation.json":
            raise OSError(errno.EIO, "injected before generation")
        result = real_create(path, value, **kwargs)  # type: ignore[arg-type]
        published_order.append(name)
        if boundary == "after_generation_before_return" and name == "current-generation.json":
            raise OSError(errno.EIO, "injected after generation before return")
        return result

    monkeypatch.setattr(identity_mod, "create_if_absent_json", _faulting_create)
    with pytest.raises(OSError, match="injected"):
        identity.load_or_initialize(now_iso=created_at, seed=seed)

    if boundary == "before_marker":
        assert published_order == []
        assert not marker.exists()
        assert not paths.identity_file.exists()
        assert not paths.current_generation_file.exists()
    elif boundary == "before_identity":
        assert published_order == [".bootstrap-pending"]
        assert marker.is_file()
        assert not paths.identity_file.exists()
        assert not paths.current_generation_file.exists()
    elif boundary == "before_generation":
        assert published_order == [".bootstrap-pending", "identity.json"]
        assert marker.is_file()
        assert paths.identity_file.is_file()
        assert not paths.current_generation_file.exists()
    else:
        assert published_order == [".bootstrap-pending", "identity.json", "current-generation.json"]
        assert marker.is_file()
        assert paths.identity_file.is_file()
        assert paths.current_generation_file.is_file()

    # Restore I/O and retry. Once the marker exists, retry ignores caller seed/timestamp and preserves intent.
    monkeypatch.setattr(identity_mod, "create_if_absent_json", real_create)
    retry_seed = seed if boundary == "before_marker" else "different-retry-seed"
    retry_time = created_at if boundary == "before_marker" else later_at
    rec = identity.load_or_initialize(now_iso=retry_time, seed=retry_seed)
    assert rec.runtime_id == expected_rid
    assert rec.seed == seed
    assert rec.created_at == created_at
    assert marker.is_file()
    assert paths.identity_file.is_file()
    assert paths.current_generation_file.is_file()

    gen = identity.load_current_generation_readonly()
    assert gen == CurrentGenerationRecord(
        schema_version=MACHINE_SCHEMA_VERSION,
        runtime_id=expected_rid,
        previous_runtime_id=None,
        published_at=created_at,
    )


def test_identity_bootstrap_conflicts_and_host_mismatch_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _host_local_persistent(monkeypatch)
    import qqtools.plugins.qexp.machine.identity as identity_mod
    from qqtools.plugins.qexp.machine.identity import lifecycle_bootstrap_marker_path

    host_a = "host-m3a-a"
    host_b = "host-m3a-b"
    monkeypatch.setattr(identity_mod, "read_host_machine_id", lambda: host_a)

    paths = MachinePaths.resolve(tmp_path / "rt-bootstrap-host")
    paths.agent_dir.mkdir(parents=True)
    marker = lifecycle_bootstrap_marker_path(paths)
    identity = MachineIdentity(paths)
    rid_a = compute_runtime_id("seed-a", HostId(host_a))
    marker.write_text(
        json.dumps(
            {
                "schema_version": MACHINE_SCHEMA_VERSION,
                "seed": "seed-a",
                "runtime_id": rid_a.value,
                "created_at": "2026-12-21T00:05:00Z",
            }
        ),
        encoding="utf-8",
    )

    # Host mismatch on bootstrap marker fails closed before exposing identity.json.
    monkeypatch.setattr(identity_mod, "read_host_machine_id", lambda: host_b)
    with pytest.raises(MachineIdentityError) as host_exc:
        identity.load_or_initialize(now_iso="2026-12-22T00:00:00Z", seed="seed-b")
    assert host_exc.value.code == "runtime_id_mismatch"
    assert not paths.identity_file.exists()
    assert not paths.current_generation_file.exists()

    # Conflicting identity.json alongside bootstrap marker fails closed.
    monkeypatch.setattr(identity_mod, "read_host_machine_id", lambda: host_a)
    other_rid = compute_runtime_id("seed-other", HostId(host_a))
    paths.identity_file.write_text(
        json.dumps(
            {
                "schema_version": MACHINE_SCHEMA_VERSION,
                "seed": "seed-other",
                "runtime_id": other_rid.value,
                "host_id": host_a,
                "created_at": "2026-12-21T00:05:00Z",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(MachineIdentityError) as conflict_exc:
        identity.load_or_initialize(now_iso="2026-12-22T00:00:00Z", seed="seed-other")
    assert conflict_exc.value.code == "lifecycle_bootstrap_conflict"
    assert not paths.current_generation_file.exists()

    # Matching identity.json + current-generation.json + agent/lifecycle.json + leftover marker returns cleanly.
    paths.identity_file.write_text(
        json.dumps(
            {
                "schema_version": MACHINE_SCHEMA_VERSION,
                "seed": "seed-a",
                "runtime_id": rid_a.value,
                "host_id": host_a,
                "created_at": "2026-12-21T00:05:00Z",
            }
        ),
        encoding="utf-8",
    )
    paths.current_generation_file.write_text(
        json.dumps(
            {
                "schema_version": MACHINE_SCHEMA_VERSION,
                "runtime_id": rid_a.value,
                "previous_runtime_id": None,
                "published_at": "2026-12-21T00:05:00Z",
            }
        ),
        encoding="utf-8",
    )
    paths.agent_lifecycle_file.write_text("{}", encoding="utf-8")
    resumed = identity.load_or_initialize(now_iso="2026-12-22T00:00:00Z", seed="ignored")
    assert resumed.runtime_id == rid_a
    assert marker.is_file()

    # Deleting identity.json while agent/lifecycle.json and leftover marker exist fails closed.
    paths.identity_file.unlink()
    with pytest.raises(MachineIdentityError) as missing_exc:
        identity.load_or_initialize(now_iso="2026-12-22T00:00:00Z", seed="ignored")
    assert missing_exc.value.code == "identity_missing_with_data"
    assert not paths.identity_file.exists()


@pytest.mark.parametrize("gen_mode", ["matching", "conflicting", "corrupt", "symlink"])
def test_m3d_bootstrap_recovery_rejects_surviving_generation_without_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gen_mode: str,
) -> None:
    _host_local_persistent(monkeypatch)
    import qqtools.plugins.qexp.machine.identity as identity_mod
    from qqtools.plugins.qexp.machine.identity import lifecycle_bootstrap_marker_path

    host_id = "host-m3d-001"
    monkeypatch.setattr(identity_mod, "read_host_machine_id", lambda: host_id)
    paths = MachinePaths.resolve(tmp_path / f"rt-m3d-{gen_mode}")
    identity = MachineIdentity(paths)
    marker = lifecycle_bootstrap_marker_path(paths)

    rec = identity.load_or_initialize(now_iso="2026-12-21T00:05:00Z", seed="m3d-seed")
    assert marker.is_file()
    marker_bytes = marker.read_bytes()

    # Simulate loss of identity.json while .bootstrap-pending and current-generation.json survive.
    paths.identity_file.unlink()
    link_target: Path | None = None
    if gen_mode == "conflicting":
        other_rid = compute_runtime_id("m3d-other-seed", HostId(host_id))
        paths.current_generation_file.write_text(
            json.dumps(
                {
                    "schema_version": MACHINE_SCHEMA_VERSION,
                    "runtime_id": other_rid.value,
                    "previous_runtime_id": None,
                    "published_at": "2026-12-21T00:06:00Z",
                }
            ),
            encoding="utf-8",
        )
    elif gen_mode == "corrupt":
        paths.current_generation_file.write_text("{not-json", encoding="utf-8")
    elif gen_mode == "symlink":
        link_target = tmp_path / "external-generation.json"
        link_target.write_bytes(paths.current_generation_file.read_bytes())
        paths.current_generation_file.unlink()
        paths.current_generation_file.symlink_to(link_target)
    else:
        assert gen_mode == "matching"
        assert rec.runtime_id.value in paths.current_generation_file.read_text(encoding="utf-8")

    expected_gen_bytes = None if link_target is not None else paths.current_generation_file.read_bytes()

    with pytest.raises(MachineIdentityError) as exc_info:
        identity.load_or_initialize(now_iso="2026-12-22T00:00:00Z", seed="ignored-seed")
    assert exc_info.value.code == "identity_missing_with_data"
    assert not os.path.lexists(paths.identity_file)
    assert identity.load_readonly() is None
    assert marker.read_bytes() == marker_bytes
    if link_target is not None:
        assert os.path.islink(paths.current_generation_file)
        assert os.readlink(paths.current_generation_file) == os.fspath(link_target)
    else:
        assert paths.current_generation_file.read_bytes() == expected_gen_bytes


@pytest.mark.parametrize("legacy_leaf", ["ownership.json", "demand.json", "state.json"])
@pytest.mark.parametrize("as_symlink", [False, True])
def test_p0_identity_rejects_legacy_idle_markers_on_existing_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    legacy_leaf: str,
    as_symlink: bool,
) -> None:
    _host_local_persistent(monkeypatch)
    paths = MachinePaths.resolve(tmp_path / f"rt-legacy-{legacy_leaf}-{as_symlink}")
    identity = MachineIdentity(paths)
    rec = identity.load_or_initialize(now_iso="2026-12-21T00:05:00Z", seed="legacy-seed")

    paths.idle_job_dir.mkdir(parents=True, exist_ok=True)
    # Normal status.json must NOT be flagged as a legacy marker.
    paths.idle_job_status_file.write_text('{"state":"idle"}', encoding="utf-8")
    assert detect_legacy_idle_markers(paths) == ()
    assert identity.load_or_initialize(now_iso="2026-12-21T00:06:00Z", seed="ignored") == rec

    legacy_path = paths.idle_job_dir / legacy_leaf
    if as_symlink:
        legacy_path.symlink_to(tmp_path / "dangling-legacy-target.json")
    else:
        legacy_path.write_text("{}", encoding="utf-8")

    assert detect_legacy_idle_markers(paths) == (f"idle-job/{legacy_leaf}",)
    with pytest.raises(MachineIdentityError) as exc_info:
        identity.load_or_initialize(now_iso="2026-12-21T00:07:00Z", seed="ignored")
    assert exc_info.value.code == "legacy_idle_layout_detected"
    assert os.path.lexists(legacy_path)
    if not as_symlink:
        assert legacy_path.read_text(encoding="utf-8") == "{}"


def test_p0_preemptible_lease_bootstrap_marker_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _host_local_persistent(monkeypatch)
    paths = MachinePaths.resolve(tmp_path / "rt-pl-bootstrap")
    marker = preemptible_lease_bootstrap_marker_path(paths)
    assert marker == paths.agent_dir / PREEMPTIBLE_LEASE_BOOTSTRAP_MARKER_NAME
    identity = MachineIdentity(paths)
    assert identity.read_preemptible_lease_bootstrap_readonly() is None

    rid = compute_runtime_id("pl-seed", HostId("host-alpha-001"))
    paths.agent_dir.mkdir(parents=True, exist_ok=True)
    payload = {"schema_version": 1, "runtime_id": rid.value, "runtime_generation": 1}
    marker.write_text(json.dumps(payload), encoding="utf-8")
    assert identity.has_authoritative_data() is True

    parsed = identity.read_preemptible_lease_bootstrap_readonly()
    assert parsed is not None
    assert parsed[0] == rid
    assert parsed[1] == 1

    # Wrong schema_version, bad generation, unknown key, and symlink all fail closed.
    for bad in (
        {"schema_version": 2, "runtime_id": rid.value, "runtime_generation": 1},
        {"schema_version": 1, "runtime_id": rid.value, "runtime_generation": 0},
        {"schema_version": 1, "runtime_id": rid.value, "runtime_generation": True},
        {"schema_version": 1, "runtime_id": rid.value, "runtime_generation": 1, "extra": 1},
    ):
        marker.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(MachineIdentityError) as exc_info:
            identity.read_preemptible_lease_bootstrap_readonly()
        assert exc_info.value.code == "preemptible_lease_bootstrap_corrupt"

    real_file = tmp_path / "real-pl-marker.json"
    real_file.write_text(json.dumps(payload), encoding="utf-8")
    marker.unlink()
    marker.symlink_to(real_file)
    with pytest.raises(MachineIdentityError) as sym_exc:
        identity.read_preemptible_lease_bootstrap_readonly()
    assert sym_exc.value.code == "preemptible_lease_bootstrap_corrupt"


def test_r2_f4_lease_bootstrap_marker_blocks_identity_recovery_republication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2 Finding 4: surviving lease bootstrap marker proves a later install stage and blocks identity republication."""
    from qqtools.plugins.qexp.machine.identity import lifecycle_bootstrap_marker_path

    _host_local_persistent(monkeypatch)
    # Case A: .bootstrap-pending + .preemptible-lease-bootstrap.json survive while identity.json is missing.
    paths_a = MachinePaths.resolve(tmp_path / "rt-r2-f4-no-ident")
    ident_a = MachineIdentity(paths_a)
    rec_a = ident_a.load_or_initialize(now_iso="2026-12-21T00:08:00Z", seed="r2-f4-seed-a")
    assert lifecycle_bootstrap_marker_path(paths_a).is_file()
    pl_marker_a = preemptible_lease_bootstrap_marker_path(paths_a)
    pl_marker_a.write_text(
        json.dumps({"schema_version": 1, "runtime_id": rec_a.runtime_id.value, "runtime_generation": 1}),
        encoding="utf-8",
    )
    paths_a.identity_file.unlink()
    paths_a.current_generation_file.unlink()

    with pytest.raises(MachineIdentityError) as exc_a:
        ident_a.load_or_initialize(now_iso="2026-12-21T00:08:01Z")
    assert exc_a.value.code == "identity_missing_with_data"
    assert not paths_a.identity_file.exists()
    assert not paths_a.current_generation_file.exists()

    # Case B: .bootstrap-pending + identity.json + .preemptible-lease-bootstrap.json survive, generation missing.
    paths_b = MachinePaths.resolve(tmp_path / "rt-r2-f4-no-gen")
    ident_b = MachineIdentity(paths_b)
    rec_b = ident_b.load_or_initialize(now_iso="2026-12-21T00:08:00Z", seed="r2-f4-seed-b")
    pl_marker_b = preemptible_lease_bootstrap_marker_path(paths_b)
    pl_marker_b.write_text(
        json.dumps({"schema_version": 1, "runtime_id": rec_b.runtime_id.value, "runtime_generation": 1}),
        encoding="utf-8",
    )
    paths_b.current_generation_file.unlink()

    with pytest.raises(MachineIdentityError) as exc_b:
        ident_b.load_or_initialize(now_iso="2026-12-21T00:08:01Z")
    assert exc_b.value.code == "current_generation_missing"
    assert not paths_b.current_generation_file.exists()
