"""Integration tests for ``qexp_v2.project.{lease,config}``."""

from __future__ import annotations

import ast
import os
from datetime import datetime, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp.kernel import (
    AttemptId,
    BootId,
    ClockObservation,
    ClockProviderKind,
    ConflictError,
    Digest,
    FailClosedError,
    FencingToken,
    LeasePolicy,
    MachineName,
    TaskId,
    ValidationError,
)
from qqtools.plugins.qexp.project import config as config_mod
from qqtools.plugins.qexp.project import lease as lease_mod
from qqtools.plugins.qexp.project.config import (
    REQUIRED_CLASS_A_CHECKS,
    LaunchHandoffPolicy,
    MountQualificationRecord,
    ProgressPolicy,
    ProjectConfigStore,
    SharedProjectConfigLockRank,
)
from qqtools.plugins.qexp.project.format import initialize_shared_root
from qqtools.plugins.qexp.project.layout import ProjectLayout
from qqtools.plugins.qexp.project.lease import (
    LeasePolicyStore,
    TaskLeaseRecord,
    archive_clock_observation,
    read_task_lease,
    write_task_lease,
)
from qqtools.plugins.qexp.project.locks import SHARED_LOCK_RANKS, ProjectLockManager
from qqtools.plugins.qexp.storage import (
    CellDurabilityError,
    DurableStore,
    LockOrderViolationError,
    MountQualificationReport,
    MutationFence,
    MutationFenceError,
    QualificationCheckResult,
    RecordSizeError,
    StrictJsonError,
    canonical_json_digest,
    read_only_guard,
)

_UTC = datetime(2026, 12, 21, 9, 0, 0, tzinfo=timezone.utc)
_BOOT = BootId("11111111-2222-3333-4444-555555555555")
_MACHINE_A = MachineName("gpu-01")
_MACHINE_B = MachineName("gpu-02")
_TASK = TaskId("0123456789ab")
_ATTEMPT_1 = AttemptId(_TASK, 1)
_ATTEMPT_2 = AttemptId(_TASK, 2)
_TOKEN_1 = FencingToken(1)
_DIGEST = Digest("a" * 64)


def _valid_checks() -> tuple[QualificationCheckResult, ...]:
    return (
        QualificationCheckResult("atomic_link_excl", True, 64, "ok"),
        QualificationCheckResult("fsync_durability_path", True, 1, "ok"),
        QualificationCheckResult("flock_cross_endpoint_mutex", True, 16, "ok"),
        QualificationCheckResult("flock_handoff_visibility", True, 32, "ok"),
        QualificationCheckResult("class_a_exclusive_isolation", True, 32, "ok"),
    )


def _make_obs(
    obs_id: str = "obs-001",
    *,
    observed_at: datetime = _UTC,
    upper_error_seconds: float = 0.002,
) -> ClockObservation:
    return ClockObservation(
        observation_id=obs_id,
        provider=ClockProviderKind.CHRONY,
        observed_at=observed_at,
        monotonic_observed_at=100.0,
        boot_id=_BOOT,
        lower_error_seconds=-0.001,
        upper_error_seconds=upper_error_seconds,
        max_drift_rate=1e-4,
        provider_margin_seconds=0.0005,
    )


def _make_lease(
    *,
    attempt_id: AttemptId = _ATTEMPT_1,
    machine_name: MachineName = _MACHINE_A,
    lease_seq: int = 1,
    renewed_at: str = "2026-12-21T09:00:00Z",
    lease_expires_at: str = "2026-12-21T09:02:00Z",
    obs_id: str = "obs-001",
) -> TaskLeaseRecord:
    return TaskLeaseRecord(
        task_id=_TASK,
        attempt_id=attempt_id,
        fencing_token=_TOKEN_1,
        machine_name=machine_name,
        lease_seq=lease_seq,
        renewed_at=renewed_at,
        lease_expires_at=lease_expires_at,
        clock_observation_id=obs_id,
        clock_error_bound_seconds=0.002,
    )


def test_lock_rank_ownership_and_no_intenum_in_lease() -> None:
    assert SharedProjectConfigLockRank.PROJECT_CONFIG.value == 69
    assert list(SharedProjectConfigLockRank) == [SharedProjectConfigLockRank.PROJECT_CONFIG]
    assert SHARED_LOCK_RANKS["PROJECT_CONFIG"] == 69

    lease_source = Path(lease_mod.__file__).read_text(encoding="utf-8")
    tree = ast.parse(lease_source)
    int_enum_classes = [
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef)
        and any(isinstance(base, ast.Name) and base.id == "IntEnum" for base in node.bases)
    ]
    assert int_enum_classes == []

    # Verify config.py declares only SharedProjectConfigLockRank.
    config_source = Path(config_mod.__file__).read_text(encoding="utf-8")
    config_tree = ast.parse(config_source)
    config_enums = [
        node.name
        for node in ast.walk(config_tree)
        if isinstance(node, ast.ClassDef)
        and any(isinstance(base, ast.Name) and base.id == "IntEnum" for base in node.bases)
    ]
    assert config_enums == ["SharedProjectConfigLockRank"]


def test_rank_69_lock_protection_and_reentrancy_handling(tmp_path: Path) -> None:
    store = DurableStore()
    root = tmp_path / "proj" / ".qexp"
    initialize_shared_root(root, storage=store, created_at=_UTC)
    layout = ProjectLayout(root)
    locks = ProjectLockManager(layout)
    cfg_store = ProjectConfigStore(layout, storage=store, locks=locks)
    lease_store = LeasePolicyStore(layout, storage=store, locks=locks)

    # Round-trip saves and reads for policies.
    handoff = LaunchHandoffPolicy(
        handoff_timeout_seconds=15.0,
        max_handoff_timeout_seconds=120.0,
        updated_at="2026-12-21T09:05:00Z",
    )
    progress = ProgressPolicy(
        enabled=False,
        sample_interval_seconds=2.5,
        max_payload_bytes=8192,
        live_progress_mode="disabled",
        updated_at="2026-12-21T09:05:00Z",
    )
    lease_policy = LeasePolicy(ttl_seconds=90, renew_interval_seconds=8.0)

    assert cfg_store.save_launch_handoff_policy(handoff) == handoff
    assert cfg_store.read_launch_handoff_policy() == handoff
    with pytest.raises(ValidationError) as exc_info:
        cfg_store.save_progress_policy(
            ProgressPolicy(
                enabled=False,
                sample_interval_seconds=2.5,
                max_payload_bytes=4096,
                live_progress_mode="disabled",
                updated_at="2026-12-21T09:05:00Z",
            )
        )
    assert exc_info.value.code == "unsupported_progress_payload_limit"
    assert cfg_store.save_progress_policy(progress) == progress
    assert cfg_store.read_progress_policy() == progress
    assert lease_store.save_lease_policy(lease_policy) == lease_policy
    assert lease_store.read_lease_policy() == lease_policy

    # Target-only lock (rank 69 without SCHEMA(10)) MUST fail closed with LockOrderViolationError.
    with locks.shared(locks.project_config_key(), create=False):
        with pytest.raises(LockOrderViolationError):
            cfg_store.read_launch_handoff_policy()
        with pytest.raises(LockOrderViolationError):
            lease_store.read_lease_policy()
        with pytest.raises(LockOrderViolationError):
            cfg_store.save_progress_policy(progress)
        with pytest.raises(LockOrderViolationError):
            lease_store.save_lease_policy(lease_policy)

    # Holding 10(SH) -> 69(SH) allows reads but forbids writes (no SH -> EX upgrade).
    with locks.shared(locks.schema_key(), create=False), locks.shared(locks.project_config_key(), create=False):
        assert cfg_store.read_launch_handoff_policy() == handoff
        assert lease_store.read_lease_policy() == lease_policy
        with pytest.raises(LockOrderViolationError):
            cfg_store.save_progress_policy(progress)
        with pytest.raises(LockOrderViolationError):
            lease_store.save_lease_policy(lease_policy)

    # Holding SCHEMA(10, SH) alone acquires PROJECT_CONFIG(69) cleanly for both reads and writes.
    with locks.shared(locks.schema_key(), create=False):
        assert cfg_store.read_progress_policy() == progress
        assert cfg_store.save_progress_policy(progress) == progress
        assert lease_store.read_lease_policy() == lease_policy
        assert lease_store.save_lease_policy(lease_policy) == lease_policy

    # Holding 10(SH) -> 69(EX) already must work cleanly without double-acquiring.
    with locks.shared(locks.schema_key(), create=False), locks.exclusive(locks.project_config_key(), create=False):
        cfg_store.save_launch_handoff_policy(handoff)
        lease_store.save_lease_policy(lease_policy)
        assert cfg_store.read_progress_policy() == progress

    # MutationFence blocks writes cleanly.
    def _deny() -> None:
        raise RuntimeError("fenced")

    fence = MutationFence(root=root, before_write=_deny)
    with pytest.raises(MutationFenceError, match="fenced"):
        cfg_store.save_launch_handoff_policy(handoff, mutation_fence=fence)
    with pytest.raises(MutationFenceError, match="fenced"):
        lease_store.save_lease_policy(lease_policy, mutation_fence=fence)

    # Wrong schema_format fails closed rather than silently defaulting.
    store.atomic_replace_json(
        layout.launch_handoff_policy_file,
        {**handoff.to_dict(), "schema_format": 6},
        max_bytes=8192,
    )
    with pytest.raises(FailClosedError, match="Format-7"):
        cfg_store.read_launch_handoff_policy()

    locks.assert_stack_empty()


def test_read_only_guard_zero_writes_and_missing_locks(tmp_path: Path) -> None:
    store = DurableStore()
    root = tmp_path / "ro" / ".qexp"
    initialize_shared_root(root, storage=store, created_at=_UTC)
    layout = ProjectLayout(root)
    locks = ProjectLockManager(layout)
    cfg_store = ProjectConfigStore(layout, storage=store, locks=locks)
    lease_store = LeasePolicyStore(layout, storage=store, locks=locks)

    with read_only_guard("test_ro"):
        assert cfg_store.read_launch_handoff_policy() == LaunchHandoffPolicy()
        assert cfg_store.read_progress_policy() == ProgressPolicy()
        assert cfg_store.read_mount_qualification() is None
        assert lease_store.read_lease_policy() == LeasePolicy()
        assert read_task_lease(layout, storage=store, task_id=_TASK, fencing_token=_TOKEN_1) is None

    # Removing project-config.lock on an initialized project fails closed under read_only_guard without recreating it.
    layout.project_config_lock_file.unlink()
    with read_only_guard("test_ro_missing_lock"):
        with pytest.raises(FailClosedError) as exc_handoff:
            cfg_store.read_launch_handoff_policy()
        assert exc_handoff.value.code == "project_config_lock_unavailable"
        with pytest.raises(FailClosedError) as exc_prog:
            cfg_store.read_progress_policy()
        assert exc_prog.value.code == "project_config_lock_unavailable"
        with pytest.raises(FailClosedError) as exc_qual:
            cfg_store.read_mount_qualification()
        assert exc_qual.value.code == "project_config_lock_unavailable"
        with pytest.raises(FailClosedError) as exc_lease:
            lease_store.read_lease_policy()
        assert exc_lease.value.code == "lease_policy_lock_unavailable"
    assert not layout.project_config_lock_file.exists()

    # On an uninitialized root (no schema_version_file and no lock), reads return defaults with zero writes.
    uninit_layout = ProjectLayout(tmp_path / "uninit" / ".qexp")
    uninit_locks = ProjectLockManager(uninit_layout)
    uninit_cfg = ProjectConfigStore(uninit_layout, storage=store, locks=uninit_locks)
    uninit_lease = LeasePolicyStore(uninit_layout, storage=store, locks=uninit_locks)
    with read_only_guard("test_ro_uninit"):
        assert uninit_cfg.read_launch_handoff_policy() == LaunchHandoffPolicy()
        assert uninit_cfg.read_progress_policy() == ProgressPolicy()
        assert uninit_cfg.read_mount_qualification() is None
        assert uninit_lease.read_lease_policy() == LeasePolicy()
    assert not uninit_layout.project_config_lock_file.exists()
    locks.assert_stack_empty()
    uninit_locks.assert_stack_empty()


def test_require_multiwriter_qualified_fail_closed(tmp_path: Path) -> None:
    store = DurableStore()
    root = tmp_path / "qual" / ".qexp"
    initialize_shared_root(root, storage=store, created_at=_UTC)
    layout = ProjectLayout(root)
    cfg_store = ProjectConfigStore(layout, storage=store)
    canonical_root = os.fspath(layout.shared_root)
    all_passing = {name: True for name in REQUIRED_CLASS_A_CHECKS}

    assert REQUIRED_CLASS_A_CHECKS == frozenset(
        {
            "atomic_link_excl",
            "fsync_durability_path",
            "flock_cross_endpoint_mutex",
            "flock_handoff_visibility",
            "class_a_exclusive_isolation",
        }
    )

    # 1. Missing certificate.
    with pytest.raises(FailClosedError) as exc_info:
        cfg_store.require_multiwriter_qualified()
    assert exc_info.value.code == "mount_unqualified"

    # 2. Single-host simulation report constructs as unqualified and fails closed.
    sim_report = MountQualificationReport(
        probe_run_id="sim-1",
        target_root=canonical_root,
        fstype="ext4",
        locality="local_persistent",
        endpoint_a_host="host-a",
        endpoint_b_host="host-b",
        single_host_simulation=True,
        checks=_valid_checks(),
        class_a_qualified=False,
        link_is_server_durable=True,
        failure_reasons=("single_host_simulation_cannot_certify_cross_host",),
    )
    cfg_store.write_mount_qualification(MountQualificationRecord.from_report(sim_report, qualified_at=_UTC))
    with pytest.raises(FailClosedError) as exc_info:
        cfg_store.require_multiwriter_qualified()
    assert exc_info.value.code == "mount_unqualified"

    # 3. Incomplete, missing-isolation, unknown-check, failing, and contradictory positive records are rejected.
    with pytest.raises(ValidationError, match="missing required checks"):
        MountQualificationRecord(
            qualified=True,
            qualification_mode="two_endpoint",
            class_a_qualified=True,
            canonical_shared_root=canonical_root,
            qualified_at="2026-12-21T09:00:00Z",
            endpoints=("host-a", "host-b"),
            report_digest=_DIGEST,
            checks={"atomic_link_excl": True},
        )

    missing_isolation = {name: True for name in REQUIRED_CLASS_A_CHECKS if name != "class_a_exclusive_isolation"}
    with pytest.raises(ValidationError, match="class_a_exclusive_isolation"):
        MountQualificationRecord(
            qualified=True,
            qualification_mode="two_endpoint",
            class_a_qualified=True,
            canonical_shared_root=canonical_root,
            qualified_at="2026-12-21T09:00:00Z",
            endpoints=("host-a", "host-b"),
            report_digest=_DIGEST,
            checks=missing_isolation,
        )

    with pytest.raises(ValidationError, match="unknown checks"):
        MountQualificationRecord(
            qualified=True,
            qualification_mode="two_endpoint",
            class_a_qualified=True,
            canonical_shared_root=canonical_root,
            qualified_at="2026-12-21T09:00:00Z",
            endpoints=("host-a", "host-b"),
            report_digest=_DIGEST,
            checks={**all_passing, "bogus_probe": True},
        )

    with pytest.raises(ValidationError, match="failed checks"):
        MountQualificationRecord(
            qualified=True,
            qualification_mode="two_endpoint",
            class_a_qualified=True,
            canonical_shared_root=canonical_root,
            qualified_at="2026-12-21T09:00:00Z",
            endpoints=("host-a", "host-b"),
            report_digest=_DIGEST,
            checks={**all_passing, "flock_cross_endpoint_mutex": False},
        )

    with pytest.raises(ValidationError, match="qualified=True requires class_a_qualified=True"):
        MountQualificationRecord(
            qualified=True,
            qualification_mode="two_endpoint",
            class_a_qualified=False,
            canonical_shared_root=canonical_root,
            qualified_at="2026-12-21T09:00:00Z",
            endpoints=("host-a", "host-b"),
            report_digest=_DIGEST,
            checks=all_passing,
        )

    with pytest.raises(ValidationError, match="unsupported qualification_mode"):
        MountQualificationRecord(
            qualified=False,
            qualification_mode="single_host_simulation",
            class_a_qualified=True,
            canonical_shared_root=canonical_root,
            qualified_at="2026-12-21T09:00:00Z",
            endpoints=("host-a", "host-b"),
            report_digest=_DIGEST,
            checks=all_passing,
        )

    with pytest.raises(ValidationError, match="two distinct endpoints"):
        MountQualificationRecord(
            qualified=True,
            qualification_mode="two_endpoint",
            class_a_qualified=True,
            canonical_shared_root=canonical_root,
            qualified_at="2026-12-21T09:00:00Z",
            endpoints=("host-a", "host-a"),
            report_digest=_DIGEST,
            checks=all_passing,
        )

    # 4. Mismatched canonical_shared_root on a valid positive record fails closed.
    wrong_root = MountQualificationRecord(
        qualified=True,
        qualification_mode="two_endpoint",
        class_a_qualified=True,
        canonical_shared_root=os.fspath(tmp_path / "other" / ".qexp"),
        qualified_at="2026-12-21T09:00:00Z",
        endpoints=("host-a", "host-b"),
        report_digest=_DIGEST,
        checks=all_passing,
    )
    cfg_store.write_mount_qualification(wrong_root)
    with pytest.raises(FailClosedError) as exc_info:
        cfg_store.require_multiwriter_qualified()
    assert exc_info.value.code == "mount_unqualified"

    # 5. Valid two-endpoint Class A report succeeds, and redirecting it to another root is rejected.
    good_report = MountQualificationReport(
        probe_run_id="prod-1",
        target_root=canonical_root,
        fstype="nfs4",
        locality="remote_or_unknown",
        endpoint_a_host="host-a",
        endpoint_b_host="host-b",
        single_host_simulation=False,
        checks=_valid_checks(),
        class_a_qualified=True,
        link_is_server_durable=True,
        failure_reasons=(),
    )
    with pytest.raises(ValidationError) as exc_info:
        MountQualificationRecord.from_report(
            good_report,
            qualified_at=_UTC,
            canonical_shared_root=tmp_path / "other" / ".qexp",
        )
    assert exc_info.value.code == "qualification_root_mismatch"

    saved = cfg_store.write_mount_qualification(
        MountQualificationRecord.from_report(good_report, qualified_at=_UTC, canonical_shared_root=f"{canonical_root}/")
    )
    assert cfg_store.require_multiwriter_qualified() == saved
    assert saved.qualification_mode == "two_endpoint"
    assert saved.class_a_qualified is True


def test_archive_clock_observation_immutability_idempotency_conflict_and_size(tmp_path: Path) -> None:
    store = DurableStore()
    root = tmp_path / "obs" / ".qexp"
    initialize_shared_root(root, storage=store, created_at=_UTC)
    layout = ProjectLayout(root)

    obs = _make_obs("obs-001")
    target = archive_clock_observation(
        layout, storage=store, machine_name=_MACHINE_A, observation_id="obs-001", observation=obs
    )
    assert target == layout.machine_clock_observations_dir(_MACHINE_A) / "obs-001.json"
    ino_before = os.stat(target).st_ino

    # Identical retry is idempotent, preserves inode, and confirms durability via ensure_file_and_parent_durable.
    durable_calls: list[tuple[Path, str | None, int]] = []
    real_ensure_durable = store.ensure_file_and_parent_durable

    def _spy_durable(
        path: Path,
        *,
        expected_sha256: str | None = None,
        max_bytes: int,
        link_is_server_durable: bool = False,
    ) -> os.stat_result:
        durable_calls.append((path, expected_sha256, max_bytes))
        return real_ensure_durable(
            path,
            expected_sha256=expected_sha256,
            max_bytes=max_bytes,
            link_is_server_durable=link_is_server_durable,
        )

    store.ensure_file_and_parent_durable = _spy_durable  # type: ignore[method-assign]
    expected_digest = canonical_json_digest(
        store.read_json_limited(target, max_bytes=4096, record_type="clock_observation")
    )
    target_again = archive_clock_observation(
        layout, storage=store, machine_name=_MACHINE_A, observation_id="obs-001", observation=obs
    )
    assert target_again == target
    assert os.stat(target).st_ino == ino_before
    assert durable_calls == [(target, expected_digest, 4096)]

    # If durability confirmation fails on AlreadyExistsError retry, fail closed.
    def _fail_durable(
        path: Path,
        *,
        expected_sha256: str | None = None,
        max_bytes: int,
        link_is_server_durable: bool = False,
    ) -> os.stat_result:
        raise CellDurabilityError(f"fsync failed: {path}")

    store.ensure_file_and_parent_durable = _fail_durable  # type: ignore[method-assign]
    with pytest.raises(CellDurabilityError, match="fsync failed"):
        archive_clock_observation(
            layout, storage=store, machine_name=_MACHINE_A, observation_id="obs-001", observation=obs
        )
    store.ensure_file_and_parent_durable = real_ensure_durable  # type: ignore[method-assign]

    # Mismatched content raises ConflictError.
    with pytest.raises(ConflictError) as exc_info:
        archive_clock_observation(
            layout,
            storage=store,
            machine_name=_MACHINE_A,
            observation_id="obs-001",
            observation=_make_obs("obs-001", upper_error_seconds=0.05),
        )
    assert exc_info.value.code == "clock_observation_conflict"

    # Microsecond difference is also detected as conflict.
    with pytest.raises(ConflictError):
        archive_clock_observation(
            layout,
            storage=store,
            machine_name=_MACHINE_A,
            observation_id="obs-001",
            observation=_make_obs("obs-001", observed_at=_UTC.replace(microsecond=123456)),
        )

    # Mismatched observation_id parameter rejected.
    with pytest.raises(ValidationError):
        archive_clock_observation(
            layout, storage=store, machine_name=_MACHINE_A, observation_id="other-id", observation=obs
        )

    # Byte limit enforced.
    huge_obs = _make_obs("obs-huge")
    huge_obs = ClockObservation(
        observation_id="obs-huge",
        provider=huge_obs.provider,
        observed_at=huge_obs.observed_at,
        monotonic_observed_at=float("1" + "0" * 300),
        boot_id=_BOOT,
        lower_error_seconds=-float("1" + "0" * 300),
        upper_error_seconds=float("1" + "0" * 300),
        max_drift_rate=1e-4,
        provider_margin_seconds=0.001,
    )
    # Force oversized JSON via monkeypatched constant check on a huge file read/write is unnecessary;
    # confirm our helper uses CLOCK_OBSERVATION_MAX_BYTES by patching layout constant in module.
    old_limit = lease_mod.CLOCK_OBSERVATION_MAX_BYTES
    try:
        lease_mod.CLOCK_OBSERVATION_MAX_BYTES = 32  # type: ignore[misc]
        with pytest.raises(RecordSizeError):
            archive_clock_observation(
                layout, storage=store, machine_name=_MACHINE_A, observation_id="obs-huge", observation=huge_obs
            )
    finally:
        lease_mod.CLOCK_OBSERVATION_MAX_BYTES = old_limit  # type: ignore[misc]
    assert not (layout.machine_clock_observations_dir(_MACHINE_A) / "obs-huge.json").exists()


def test_task_lease_monotonic_identity_size_and_never_touches_task_cell(tmp_path: Path) -> None:
    store = DurableStore()
    root = tmp_path / "leases" / ".qexp"
    initialize_shared_root(root, storage=store, created_at=_UTC)
    layout = ProjectLayout(root)
    locks = ProjectLockManager(layout)

    # Seed a task cell file and snapshot its inode + bytes.
    task_dir = layout.task_dir(_TASK)
    task_dir.mkdir(parents=True)
    cell_file = task_dir / "v0000000001.json"
    sentinel_bytes = b'{"sentinel":"untouched"}'
    cell_file.write_bytes(sentinel_bytes)
    cell_stat_before = os.stat(cell_file)

    lease_v1 = _make_lease(lease_seq=1)
    assert write_task_lease(layout, storage=store, locks=locks, record=lease_v1) == lease_v1
    assert read_task_lease(layout, storage=store, task_id=_TASK, fencing_token=_TOKEN_1) == lease_v1

    # Non-monotonic lease_seq (equal or lower) rejected.
    with pytest.raises(ConflictError) as exc_info:
        write_task_lease(layout, storage=store, locks=locks, record=_make_lease(lease_seq=1))
    assert exc_info.value.code == "lease_seq_not_monotonic"

    lease_v3 = _make_lease(lease_seq=3, lease_expires_at="2026-12-21T09:04:00Z")
    assert write_task_lease(layout, storage=store, locks=locks, record=lease_v3) == lease_v3
    with pytest.raises(ConflictError):
        write_task_lease(layout, storage=store, locks=locks, record=_make_lease(lease_seq=2))

    # Identity mismatch (attempt_id or machine_name) rejected.
    with pytest.raises(ConflictError) as exc_info:
        write_task_lease(layout, storage=store, locks=locks, record=_make_lease(attempt_id=_ATTEMPT_2, lease_seq=4))
    assert exc_info.value.code == "lease_identity_mismatch"
    with pytest.raises(ConflictError) as exc_info:
        write_task_lease(layout, storage=store, locks=locks, record=_make_lease(machine_name=_MACHINE_B, lease_seq=4))
    assert exc_info.value.code == "lease_identity_mismatch"

    # Pre-held TASK(50, EX) without SCHEMA(10) MUST fail closed.
    with locks.exclusive(locks.task_key(_TASK), create=False):
        with pytest.raises(LockOrderViolationError):
            write_task_lease(layout, storage=store, locks=locks, record=_make_lease(lease_seq=4))

    # Schema-only lock acquires TASK(50, EX) properly.
    lease_v4 = _make_lease(lease_seq=4, lease_expires_at="2026-12-21T09:05:00Z")
    with locks.shared(locks.schema_key(), create=False):
        write_task_lease(layout, storage=store, locks=locks, record=lease_v4)
    assert read_task_lease(layout, storage=store, task_id=_TASK, fencing_token=_TOKEN_1) == lease_v4

    # Pre-held 10(SH) + 50(EX) works without re-entrancy violation.
    lease_v5 = _make_lease(lease_seq=5, lease_expires_at="2026-12-21T09:06:00Z")
    with locks.shared(locks.schema_key(), create=False), locks.exclusive(locks.task_key(_TASK), create=False):
        write_task_lease(layout, storage=store, locks=locks, record=lease_v5)
    assert read_task_lease(layout, storage=store, task_id=_TASK, fencing_token=_TOKEN_1) == lease_v5

    # Denying MutationFence on an unused dynamic task lock creates zero lock files and zero lease files.
    unused_task = TaskId("fedcba987654")
    unused_attempt = AttemptId(unused_task, 1)
    unused_lease = TaskLeaseRecord(
        task_id=unused_task,
        attempt_id=unused_attempt,
        fencing_token=_TOKEN_1,
        machine_name=_MACHINE_A,
        lease_seq=1,
        renewed_at="2026-12-21T09:00:00Z",
        lease_expires_at="2026-12-21T09:02:00Z",
        clock_observation_id="obs-001",
        clock_error_bound_seconds=0.002,
    )

    def _deny() -> None:
        raise RuntimeError("fenced_before_lock")

    with pytest.raises(MutationFenceError, match="fenced_before_lock"):
        write_task_lease(
            layout,
            storage=store,
            locks=locks,
            record=unused_lease,
            mutation_fence=MutationFence(root=root, before_write=_deny),
        )
    assert not layout.task_lock_file(unused_task).exists()
    assert not layout.task_lease_file(unused_task, _TOKEN_1).exists()

    # Verify task cell v*.json was NEVER modified or duplicated.
    assert sorted(p.name for p in task_dir.iterdir()) == ["lease.1.json", "v0000000001.json"]
    cell_stat_after = os.stat(cell_file)
    assert (cell_stat_after.st_ino, cell_stat_after.st_mtime_ns, cell_file.read_bytes()) == (
        cell_stat_before.st_ino,
        cell_stat_before.st_mtime_ns,
        sentinel_bytes,
    )

    # Size limit (<= 2 KiB) enforced before write.
    huge_attempt = AttemptId(_TASK, int("1" + "0" * 2100))
    oversized = TaskLeaseRecord(
        task_id=_TASK,
        attempt_id=huge_attempt,
        fencing_token=FencingToken(2),
        machine_name=_MACHINE_A,
        lease_seq=1,
        renewed_at="2026-12-21T09:00:00Z",
        lease_expires_at="2026-12-21T09:02:00Z",
        clock_observation_id="obs-001",
        clock_error_bound_seconds=0.002,
    )
    with pytest.raises(RecordSizeError):
        write_task_lease(layout, storage=store, locks=locks, record=oversized)
    assert not layout.task_lease_file(_TASK, FencingToken(2)).exists()

    # Corrupt JSON / duplicate keys fail closed; bool-as-int rejected.
    with pytest.raises(ValidationError):
        TaskLeaseRecord.from_dict({**lease_v4.to_dict(), "lease": {**lease_v4.to_dict()["lease"], "lease_seq": True}})
    layout.task_lease_file(_TASK, FencingToken(3)).write_text(
        '{"lease":{"a":1,"a":2}}',
        encoding="utf-8",
    )
    with pytest.raises(StrictJsonError):
        read_task_lease(layout, storage=store, task_id=_TASK, fencing_token=FencingToken(3))

    locks.assert_stack_empty()
