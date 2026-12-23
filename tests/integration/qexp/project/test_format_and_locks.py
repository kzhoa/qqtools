"""Integration tests for ``qexp_v2.project.{layout,format,locks}``."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp.kernel import (
    AttemptId,
    ConflictError,
    FailClosedError,
    ProjectId,
    ScopeKey,
    TaskId,
    ValidationError,
)
from qqtools.plugins.qexp.project.format import (
    FORMAT_VERSION,
    initialize_shared_root,
    read_project_identity,
    validate_project_schema,
)
from qqtools.plugins.qexp.project.layout import ProjectLayout, validate_safe_attempt_log_path
from qqtools.plugins.qexp.project.locks import LockSpec, ProjectLockManager
from qqtools.plugins.qexp.storage import (
    DurableStore,
    InvalidFileTypeError,
    LockKey,
    LockOrderViolationError,
    SymlinkRejectedError,
    ensure_lock_file,
    read_only_guard,
)

_TASK_A = TaskId("0123456789ab")
_ATTEMPT_A1 = AttemptId(_TASK_A, 1)
_UTC = datetime(2026, 12, 21, 6, 40, 0, tzinfo=timezone.utc)


def test_initialize_shared_root_creates_format7_and_is_idempotent(tmp_path: Path) -> None:
    store = DurableStore()
    root = tmp_path / "proj" / ".qexp"
    layout = ProjectLayout(root)

    identity = initialize_shared_root(root, storage=store, created_at=_UTC)
    assert identity.format == FORMAT_VERSION == 7
    assert identity.canonical_shared_root == os.path.realpath(os.fspath(root))
    assert not layout.initializing_sentinel_file.exists()
    assert layout.schema_lock_file.is_file()
    assert all(lock_file.is_file() for lock_file in layout.precreated_lock_files())
    assert layout.schema_version_file.is_file()
    assert layout.identity_file.is_file()
    assert layout.notifications_dir.is_dir()
    assert layout.progress_dir.is_dir()
    assert layout.observation_scopes_dir.is_dir()
    assert layout.dependency_scopes_dir.is_dir()

    schema = validate_project_schema(root, storage=store)
    assert schema.format == 7
    assert schema.minimum_reader_format == 7

    read_id = read_project_identity(root, storage=store)
    assert read_id == identity

    # Idempotent re-initialization returns the exact same identity, restores missing fixed locks,
    # and preserves existing lock file inodes.
    schema_ino = os.stat(layout.schema_lock_file).st_ino
    catalog_lock = layout.scope_lock_file(ScopeKey("ready:catalog"))
    catalog_ino = os.stat(catalog_lock).st_ino
    layout.obligations_lock_file.unlink()
    assert initialize_shared_root(root, storage=store, created_at=_UTC) == identity
    assert layout.obligations_lock_file.is_file()
    assert os.stat(layout.schema_lock_file).st_ino == schema_ino
    assert os.stat(catalog_lock).st_ino == catalog_ino

    # Conflicting explicit project_id is rejected.
    with pytest.raises(ConflictError):
        initialize_shared_root(root, storage=store, project_id=ProjectId("different-id-1"))


def test_initialize_shared_root_rejects_symlinks_and_partial_data(tmp_path: Path) -> None:
    store = DurableStore()

    real_root = tmp_path / "real-proj" / ".qexp"
    real_root.mkdir(parents=True)

    # Leaf symlink root rejected.
    leaf_link = tmp_path / "leaf-link"
    leaf_link.symlink_to(real_root)
    with pytest.raises(SymlinkRejectedError):
        initialize_shared_root(leaf_link, storage=store)

    # Ancestor symlink rejected.
    parent_link = tmp_path / "parent-link"
    parent_link.symlink_to(tmp_path / "real-proj")
    with pytest.raises(SymlinkRejectedError):
        initialize_shared_root(parent_link / ".qexp", storage=store)

    # AA-03 bypass via symlink/../real must be rejected BEFORE collapsing '..'.
    with pytest.raises(SymlinkRejectedError):
        initialize_shared_root(parent_link / ".." / "real-proj" / ".qexp", storage=store)

    # Pure parent traversal '..' is also rejected.
    with pytest.raises(ValidationError) as exc_info:
        initialize_shared_root(tmp_path / "real-proj" / ".." / "real-proj" / ".qexp", storage=store)
    assert exc_info.value.code == "path_traversal_rejected"

    # Existing non-lock data without schema rejected.
    dirty_root = tmp_path / "dirty" / ".qexp"
    (dirty_root / "tasks").mkdir(parents=True)
    with pytest.raises(FailClosedError) as exc_info:
        initialize_shared_root(dirty_root, storage=store)
    assert exc_info.value.code == "uninitialized_project_data"

    # Unexpected entries inside locks/ without schema are also rejected.
    dirty_locks_root = tmp_path / "dirty-locks" / ".qexp"
    (dirty_locks_root / "locks").mkdir(parents=True)
    (dirty_locks_root / "locks" / "unrelated-data").write_text("x", encoding="utf-8")
    with pytest.raises(FailClosedError) as exc_info:
        initialize_shared_root(dirty_locks_root, storage=store)
    assert exc_info.value.code == "uninitialized_project_data"


def test_sentinel_blocks_reads_and_resumes_on_reinit(tmp_path: Path) -> None:
    store = DurableStore()
    root = tmp_path / "resume" / ".qexp"
    layout = ProjectLayout(root)
    store.ensure_directory(root)
    ensure_lock_file(layout.schema_lock_file)
    store.atomic_replace_json(
        layout.initializing_sentinel_file,
        {
            "format": 7,
            "project_id": "resume-proj-001",
            "canonical_shared_root": os.fspath(root),
            "created_at": "2026-12-21T06:40:00Z",
        },
        max_bytes=2048,
    )

    with pytest.raises(FailClosedError) as exc_info:
        validate_project_schema(root, storage=store)
    assert exc_info.value.code == "project_initialization_incomplete"
    with pytest.raises(FailClosedError) as exc_info:
        read_project_identity(root, storage=store)
    assert exc_info.value.code == "project_initialization_incomplete"

    identity = initialize_shared_root(root, storage=store)
    assert identity.project_id == ProjectId("resume-proj-001")
    assert not layout.initializing_sentinel_file.exists()
    assert validate_project_schema(root, storage=store).format == 7


def test_sentinel_recovery_rejects_corrupt_mismatched_and_conflicting_state(tmp_path: Path) -> None:
    store = DurableStore()

    # Corrupt/incomplete sentinel fails closed (not silently overwritten).
    corrupt_root = tmp_path / "corrupt-sentinel" / ".qexp"
    corrupt_layout = ProjectLayout(corrupt_root)
    store.ensure_directory(corrupt_root)
    store.atomic_replace_json(corrupt_layout.initializing_sentinel_file, {"format": 7}, max_bytes=2048)
    with pytest.raises(FailClosedError) as exc_info:
        initialize_shared_root(corrupt_root, storage=store)
    assert exc_info.value.code == "corrupt_project_format"

    # Mismatched canonical_shared_root in sentinel fails closed.
    mismatch_root = tmp_path / "mismatch-sentinel" / ".qexp"
    mismatch_layout = ProjectLayout(mismatch_root)
    store.ensure_directory(mismatch_root)
    store.atomic_replace_json(
        mismatch_layout.initializing_sentinel_file,
        {
            "format": 7,
            "project_id": "mismatch-proj-01",
            "canonical_shared_root": os.fspath(tmp_path / "other" / ".qexp"),
            "created_at": "2026-12-21T06:40:00Z",
        },
        max_bytes=2048,
    )
    with pytest.raises(ConflictError) as exc_info:
        initialize_shared_root(mismatch_root, storage=store)
    assert exc_info.value.code == "project_root_mismatch"

    # Sentinel conflicting with existing project/identity.json must NOT overwrite it.
    conflict_root = tmp_path / "conflict-sentinel" / ".qexp"
    conflict_layout = ProjectLayout(conflict_root)
    original = initialize_shared_root(conflict_root, storage=store, project_id="orig-project-001", created_at=_UTC)
    store.atomic_replace_json(
        conflict_layout.initializing_sentinel_file,
        {
            "format": 7,
            "project_id": "evil-project-999",
            "canonical_shared_root": os.fspath(conflict_root),
            "created_at": "2026-12-21T06:40:00Z",
        },
        max_bytes=2048,
    )
    with pytest.raises(ConflictError) as exc_info:
        initialize_shared_root(conflict_root, storage=store)
    assert exc_info.value.code == "project_id_mismatch"
    conflict_layout.initializing_sentinel_file.unlink()
    assert read_project_identity(conflict_root, storage=store) == original

    # Sentinel with conflicting created_at must NOT overwrite existing project/identity.json.
    store.atomic_replace_json(
        conflict_layout.initializing_sentinel_file,
        {
            "format": 7,
            "project_id": original.project_id.value,
            "canonical_shared_root": os.fspath(conflict_root),
            "created_at": "2026-12-22T00:00:00Z",
        },
        max_bytes=2048,
    )
    with pytest.raises(ConflictError) as exc_info:
        initialize_shared_root(conflict_root, storage=store)
    assert exc_info.value.code == "project_identity_mismatch"
    conflict_layout.initializing_sentinel_file.unlink()
    assert read_project_identity(conflict_root, storage=store) == original


def test_read_only_guard_zero_lock_creation(tmp_path: Path) -> None:
    store = DurableStore()
    root = tmp_path / "ro" / ".qexp"
    layout = ProjectLayout(root)
    initialize_shared_root(root, storage=store, created_at=_UTC)

    with read_only_guard("test_ro"):
        schema = validate_project_schema(root, storage=store)
        identity = read_project_identity(root, storage=store)
        assert schema.format == 7
        assert identity.format == 7

        mgr = ProjectLockManager(layout)
        # Pre-created fixed locks are readable under read_only_guard() with create=False.
        with mgr.shared(mgr.obligations_key(), create=False) as obl_acq:
            assert obl_acq.acquired
        with mgr.shared(mgr.scope_key(ScopeKey("ready:catalog")), create=False) as cat_acq:
            assert cat_acq.acquired
        with mgr.shared(mgr.scope_key(ScopeKey("obs:00")), create=False) as obs_acq:
            assert obs_acq.acquired

        missing_scope_key = mgr.scope_key(ScopeKey("ready:group.missing"))
        with mgr.shared(missing_scope_key, create=False) as acq:
            assert not acq.acquired
            assert acq.is_missing
        assert not missing_scope_key.path.exists()

    # Remove schema.lock and verify readers fail closed without recreating it.
    layout.schema_lock_file.unlink()
    with read_only_guard("test_ro_no_lock"):
        with pytest.raises(FailClosedError) as exc_info:
            validate_project_schema(root, storage=store)
        assert exc_info.value.code == "schema_lock_unavailable"
        with pytest.raises(FailClosedError) as exc_info:
            read_project_identity(root, storage=store)
        assert exc_info.value.code == "schema_lock_unavailable"
    assert not layout.schema_lock_file.exists()


def test_validate_project_schema_rejects_wrong_format(tmp_path: Path) -> None:
    store = DurableStore()
    root = tmp_path / "badfmt" / ".qexp"
    layout = ProjectLayout(root)
    initialize_shared_root(root, storage=store, created_at=_UTC)

    store.atomic_replace_json(
        layout.schema_version_file,
        {
            "name": "qexp-runtime",
            "format": 6,
            "minimum_reader_format": 6,
            "created_at": "2026-12-21T06:40:00Z",
        },
        max_bytes=4096,
    )
    with pytest.raises(FailClosedError, match="Unsupported project format"):
        validate_project_schema(root, storage=store)


def test_validate_safe_attempt_log_path_symlink_and_type_checks(tmp_path: Path) -> None:
    root = tmp_path / "logs-proj" / ".qexp"
    layout = ProjectLayout(root)
    log_path = layout.attempt_log_file(_TASK_A, _ATTEMPT_A1)

    # Non-existent logs/ tree is allowed.
    assert validate_safe_attempt_log_path(root, _TASK_A, _ATTEMPT_A1) == log_path

    # Symlinked log file rejected.
    log_path.parent.mkdir(parents=True)
    target = tmp_path / "elsewhere.log"
    target.write_text("hi", encoding="utf-8")
    log_path.symlink_to(target)
    with pytest.raises(SymlinkRejectedError):
        validate_safe_attempt_log_path(root, _TASK_A, _ATTEMPT_A1)

    # Regular file accepted.
    log_path.unlink()
    log_path.write_text("ok", encoding="utf-8")
    assert validate_safe_attempt_log_path(root, _TASK_A, _ATTEMPT_A1) == log_path

    # Directory in place of log file rejected.
    log_path.unlink()
    log_path.mkdir()
    with pytest.raises(InvalidFileTypeError):
        validate_safe_attempt_log_path(root, _TASK_A, _ATTEMPT_A1)


def test_project_lock_manager_ordering_rollback_and_domain_isolation(tmp_path: Path) -> None:
    store = DurableStore()
    root = tmp_path / "locks-proj" / ".qexp"
    layout = ProjectLayout(root)
    initialize_shared_root(root, storage=store, created_at=_UTC)

    mgr = ProjectLockManager(layout)
    specs = [
        LockSpec(mgr.scope_key(ScopeKey("ready:group.aaa")), mode="exclusive"),
        LockSpec(mgr.scope_key(ScopeKey("obs:00")), mode="exclusive"),
        LockSpec(mgr.scope_key(ScopeKey("dep:00")), mode="exclusive"),
        LockSpec(mgr.scope_key(ScopeKey("ready:catalog")), mode="exclusive"),
        LockSpec(mgr.scope_key(ScopeKey("dep:graph")), mode="exclusive"),
        LockSpec(mgr.obligations_key(), mode="shared", create=False),
        LockSpec(mgr.task_key(_TASK_A), mode="exclusive"),
        LockSpec(mgr.schema_key(), mode="shared", create=False),
    ]

    with mgr.acquire_specs(specs) as acqs:
        assert all(a.acquired for a in acqs)
        assert [a.key.rank for a in acqs] == [10, 50, 70, 80, 80, 81, 81, 81]
        mgr.assert_held(mgr.schema_key(), min_mode="shared")
        mgr.assert_held(mgr.task_key(_TASK_A), min_mode="exclusive")
        assert mgr.is_shared_held()

        # Cross-domain nesting forbidden while holding shared locks.
        local_key = LockKey(domain="local", rank=10, path=tmp_path / "local.lock")
        with pytest.raises(LockOrderViolationError, match="cross_domain_lock_forbidden"):
            with mgr.hierarchy.exclusive(local_key, create=True):
                pass

    mgr.assert_stack_empty()

    # assert_held fails after release.
    with pytest.raises(LockOrderViolationError, match="required lock not held"):
        mgr.assert_held(mgr.schema_key())

    # Rollback on partial failure (create=False on missing lock releases earlier locks).
    missing_key = mgr.scope_key(ScopeKey("ready:group.missing"))
    with mgr.acquire_specs(
        [
            LockSpec(mgr.schema_key(), mode="shared", create=False),
            LockSpec(missing_key, mode="shared", create=False),
        ]
    ) as acqs:
        assert len(acqs) == 2
        assert acqs[0].acquired is True
        assert acqs[1].acquired is False
        assert acqs[1].is_missing is True
        mgr.assert_stack_empty()

    # Runtime EX-only rank enforcement and RANK_AUTHORITY(65) leaf restriction.
    with pytest.raises(LockOrderViolationError, match="shared_mode_forbidden_for_rank"):
        with mgr.shared(mgr.task_key(_TASK_A), create=False):
            pass

    with mgr.exclusive(mgr.rank_authority_key()):
        with pytest.raises(LockOrderViolationError, match="rank_authority_leaf_violation"):
            with mgr.exclusive(mgr.scope_key(ScopeKey("ready:catalog"))):
                pass
    mgr.assert_stack_empty()

    # Pre-constructed rank-70..90 context managers must still fail at __enter__ when rank 65 is held.
    pre_obligation_ctx = mgr.exclusive(mgr.obligations_key())
    pre_catalog_ctx = mgr.shared(mgr.scope_key(ScopeKey("ready:catalog")), create=False)
    with mgr.exclusive(mgr.rank_authority_key()):
        with pytest.raises(LockOrderViolationError, match="rank_authority_leaf_violation"):
            with pre_obligation_ctx:
                pass
        with pytest.raises(LockOrderViolationError, match="rank_authority_leaf_violation"):
            with pre_catalog_ctx:
                pass
    mgr.assert_stack_empty()
