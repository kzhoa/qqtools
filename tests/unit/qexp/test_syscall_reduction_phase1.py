"""Unit and syscall-count tests for qexp syscall reduction Phase 1."""

from __future__ import annotations

import ast
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.infrastructure import filesystem
from qqtools.plugins.qexp.machine_config import init_shared_root
from qqtools.plugins.qexp.runtime import locks, store
from qqtools.plugins.qexp.runtime.observation import projection
from qqtools.plugins.qexp.runtime.paths import ready_state_path, task_path
from qqtools.plugins.qexp.runtime.ready import state as ready_state
from qqtools.plugins.qexp.runtime.records import TaskRecord, TaskSpec
from qqtools.plugins.qexp.runtime.tasks import save_task

QEXP_SRC_ROOT = Path(__file__).resolve().parents[3] / "src/qqtools/plugins/qexp"


def _make_task(task_id: str = "task-p1-1", *, phase: str = "queued") -> TaskRecord:
    task = TaskRecord.new(
        task_id=task_id,
        machine="gpu-1",
        spec=TaskSpec(command=["echo", "ok"], working_directory="/tmp", requested_gpus=1),
    )
    task.state["projection"] = phase
    return task


def test_atomic_replace_skips_trailing_exists_stat_and_supports_verify_inode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "dir" / "record.json"
    target.parent.mkdir(parents=True)

    exists_calls: list[str] = []
    real_exists = store.os.path.exists

    def spy_exists(p: object) -> bool:
        exists_calls.append(str(p))
        return real_exists(p)

    lstat_calls: list[str] = []
    real_lstat = store.os.lstat

    def spy_lstat(p: object, *args, **kwargs):
        lstat_calls.append(str(p))
        return real_lstat(p, *args, **kwargs)

    monkeypatch.setattr(store.os.path, "exists", spy_exists)
    monkeypatch.setattr(store.os, "lstat", spy_lstat)

    stat_result = store.atomic_replace(target, {"ok": 1})
    assert stat_result is not None
    assert exists_calls == []
    assert lstat_calls == [str(target)]

    lstat_calls.clear()
    exists_calls.clear()
    no_stat = store.atomic_replace(target, {"ok": 2}, verify_inode=False)
    assert no_stat is None
    assert exists_calls == []
    assert lstat_calls == []

    advisory_target = tmp_path / "dir" / "advisory.json"
    real_fs_exists = filesystem.os.path.exists
    fs_exists_calls: list[str] = []

    def spy_fs_exists(p: object) -> bool:
        fs_exists_calls.append(str(p))
        return real_fs_exists(p)

    monkeypatch.setattr(filesystem.os.path, "exists", spy_fs_exists)
    store.atomic_replace_advisory(advisory_target, {"advisory": True})
    assert fs_exists_calls == []

    with pytest.raises(ValueError, match="on_persisted_bytes requires verify_inode=True"):
        store.atomic_replace(target, {"bad": True}, on_persisted_bytes=lambda _b: None, verify_inode=False)


def test_eafp_mkdir_on_missing_parent_enforces_mutation_fence(tmp_path: Path) -> None:
    root = tmp_path / "shared"
    nested = root / "a" / "b" / "record.json"
    lock_file = root / "locks" / "item.lock"

    fence_checks: list[str] = []
    with store.fenced_mutations(root, lambda: fence_checks.append("checked")):
        res = store.atomic_replace(nested, {"created": True})
    assert res is not None
    assert nested.exists()
    # Initial check, EAFP mkdir check, and pre-replace check.
    assert len(fence_checks) == 3

    fence_checks.clear()
    revoked = False

    def fail_on_mkdir() -> None:
        nonlocal revoked
        if not revoked:
            revoked = True
            return
        raise RuntimeError("fenced before mkdir")

    fenced_target = root / "missing_dir" / "x.json"
    with store.fenced_mutations(root, fail_on_mkdir):
        with pytest.raises(RuntimeError, match="fenced before mkdir"):
            store.atomic_replace(fenced_target, {"nope": True})
    assert not fenced_target.parent.exists()

    with locks.exclusive(lock_file) as acquired:
        assert acquired is True
    assert lock_file.exists()


def test_ast_verify_inode_false_callers_discard_return_value() -> None:
    violations: list[str] = []
    for path in sorted(QEXP_SRC_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        parents: dict[int, ast.AST] = {}
        for parent in ast.walk(tree):
            for child in ast.iter_child_nodes(parent):
                parents[id(child)] = parent
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            has_opt_out = any(
                kw.arg == "verify_inode" and isinstance(kw.value, ast.Constant) and kw.value.value is False
                for kw in node.keywords
            )
            if not has_opt_out:
                continue
            parent = parents.get(id(node))
            if not isinstance(parent, ast.Expr):
                rel = path.relative_to(QEXP_SRC_ROOT)
                violations.append(f"{rel}:{node.lineno}: parent is {type(parent).__name__}")
    assert violations == []


def test_locked_save_task_deduplicates_schema_and_task_reads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = _make_task("task-reads-1", phase="queued")

    schema_path = cfg.shared_root / "schema" / "version.json"
    ready_state_file = ready_state_path(cfg.shared_root)
    t_path = task_path(cfg.shared_root, task.task_id)

    counts = {"schema": 0, "ready_state": 0, "task": 0}
    real_read_json = store.read_json
    real_read_json_bytes_limited = store.read_json_bytes_limited

    def spy_read_json(path: Path):
        if path == schema_path:
            counts["schema"] += 1
        elif path == ready_state_file:
            counts["ready_state"] += 1
        elif path == t_path:
            counts["task"] += 1
        return real_read_json(path)

    def spy_read_json_bytes_limited(path: Path, **kwargs):
        if path == schema_path:
            counts["schema"] += 1
        return real_read_json_bytes_limited(path, **kwargs)

    monkeypatch.setattr(store, "read_json", spy_read_json)
    monkeypatch.setattr(locks, "read_json", spy_read_json)
    monkeypatch.setattr(ready_state, "read_json", spy_read_json)
    monkeypatch.setattr(projection, "read_json", spy_read_json)
    monkeypatch.setattr(store, "read_json_bytes_limited", spy_read_json_bytes_limited)

    def forbid_resolve(self: Path, *args, **kwargs):
        raise AssertionError(f"RootConfig path should not call .resolve(): {self}")

    monkeypatch.setattr(Path, "resolve", forbid_resolve)

    with locks.schema_writer_lock(cfg, require_narrow=True):
        save_task(cfg, task)

    assert counts["schema"] == 2
    assert counts["ready_state"] == 1
    assert counts["task"] == 1

    counts = {"schema": 0, "ready_state": 0, "task": 0}
    task.state["projection"] = "claimed"
    task.meta["revision"] += 1
    with locks.schema_writer_lock(cfg, require_narrow=True):
        save_task(cfg, task)

    assert counts["schema"] == 2
    assert counts["ready_state"] == 1
    assert counts["task"] == 1


def test_corrupt_task_truth_fails_closed_before_write_truth(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = _make_task("task-corrupt-1", phase="queued")
    t_path = task_path(cfg.shared_root, task.task_id)
    t_path.write_text("{not-json", encoding="utf-8")

    with pytest.raises(ValueError):
        save_task(cfg, task)
    assert t_path.read_text(encoding="utf-8") == "{not-json"


def test_nested_schema_writer_lock_narrow_and_ready_state_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    member_state_path = cfg.shared_root / "indexes" / "ready" / "group-members" / "state.json"
    member_state_path.unlink()

    with locks.schema_writer_lock(cfg, require_narrow=False):
        held = locks._schema_writer_roots.get()
        assert held[cfg.shared_root]["narrow_validated"] is False
        assert held[cfg.shared_root]["exclusive"] is True
        with pytest.raises(RuntimeError, match="group ready-member"):
            with locks.schema_writer_lock(cfg, require_narrow=True):
                pass
        with locks.schema_writer_lock(cfg, blocking=False, require_narrow=True) as acquired:
            assert acquired is False

    assert locks._schema_writer_roots.get() == {}

    # allow_absent=True or non-current writer_capability must never skip validation
    with locks.schema_writer_lock(cfg, require_narrow=False):
        with pytest.raises(ready_state.ReadyWriterError):
            ready_state.assert_ready_writer_compatible(cfg, writer_capability="legacy-v1")
        with monkeypatch.context() as patch:
            patch.setattr(ready_state, "read_state_record", lambda _c: (_ for _ in ()).throw(FileNotFoundError()))
            with pytest.raises(ready_state.ReadyWriterError):
                ready_state.assert_ready_writer_compatible(cfg, allow_absent=True)

    # Non-RootConfig test doubles still resolve shared_root safely
    target = tmp_path / "real_qexp"
    target.mkdir()
    (target / "schema").mkdir()
    alias = tmp_path / "alias_qexp"
    alias.symlink_to(target, target_is_directory=True)
    alias_cfg = SimpleNamespace(shared_root=alias)
    real_cfg = SimpleNamespace(shared_root=target)
    # Smoke-check _canonical_shared_root fallback for non-RootConfig vs RootConfig
    assert locks._canonical_shared_root(alias_cfg) == locks._canonical_shared_root(real_cfg)
    rc = RootConfig.from_canonical_paths(cfg.shared_root, cfg.project_root, cfg.machine_name, cfg.runtime_root)
    assert locks._canonical_shared_root(rc) is rc.shared_root
    # Nested schema_writer_lock recognizes RootConfig.from_canonical_paths re-entry without deadlocking.
    with locks.schema_writer_lock(cfg, require_narrow=False):
        with locks.schema_writer_lock(rc, blocking=False, require_narrow=False) as reentered:
            assert reentered is True


def test_ready_state_absent_and_writer_capability_transitions_require_exclusive_schema_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qqtools.plugins.qexp.runtime.ready import rebuild

    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    state_file = ready_state_path(cfg.shared_root)
    doc = store.read_json(state_file)
    doc["ready_index"]["state"] = "absent"
    doc["ready_index"]["writer_capability"] = None
    store.atomic_replace(state_file, doc)

    schema_locks_taken: list[bool] = []
    real_schema_lock = rebuild.schema_lock

    def spy_schema_lock(root: Path, *, blocking: bool = True):
        schema_locks_taken.append(True)
        return real_schema_lock(root, blocking=blocking)

    monkeypatch.setattr(rebuild, "schema_lock", spy_schema_lock)
    status = rebuild.begin_ready_index_build(cfg, bounded_initialization=True)
    assert schema_locks_taken == [True]
    assert status["state"] == "building"
    assert status["writer_capability"] == ready_state.CURRENT_READY_WRITER_CAPABILITY
