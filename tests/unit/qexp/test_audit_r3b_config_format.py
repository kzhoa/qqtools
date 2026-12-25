from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from qqtools.plugins.qexp.kernel import FailClosedError, Incarnation, MachineName, ProjectId, Revision, RuntimeId
from qqtools.plugins.qexp.machine import (
    AgentConfig,
    MachineConfigError,
    MachineConfigStore,
    MachinePaths,
    ProjectBinding,
    ProjectRegistry,
)
from qqtools.plugins.qexp.project.format import SCHEMA_NAME, initialize_shared_root
from qqtools.plugins.qexp.storage import DurableStore, os_env


def _snapshot_tree(root: Path) -> dict[str, bytes | None]:
    snapshot: dict[str, bytes | None] = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        snapshot[rel] = None if path.is_dir() else path.read_bytes()
    return snapshot


def test_initialize_shared_root_rejects_legacy_format6_without_creating_lock(tmp_path: Path) -> None:
    root = tmp_path / "legacy-proj" / ".qexp"
    schema_dir = root / "schema"
    schema_dir.mkdir(parents=True)
    (schema_dir / "version.json").write_text(
        json.dumps(
            {
                "name": SCHEMA_NAME,
                "format": 6,
                "minimum_reader_format": 6,
                "created_at": "2026-01-01T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    before = _snapshot_tree(root)
    assert "locks" not in before

    with pytest.raises(FailClosedError) as exc_info:
        initialize_shared_root(root, storage=DurableStore())

    assert exc_info.value.code == "unsupported_project_format"
    assert _snapshot_tree(root) == before
    assert not (root / "locks").exists()


def test_initialize_shared_root_rejects_nonempty_uninitialized_root_without_creating_lock(tmp_path: Path) -> None:
    root = tmp_path / "dirty-proj" / ".qexp"
    data_dir = root / "tasks"
    data_dir.mkdir(parents=True)
    (data_dir / "sentinel.txt").write_text("existing", encoding="utf-8")
    before = _snapshot_tree(root)
    assert "locks" not in before

    with pytest.raises(FailClosedError) as exc_info:
        initialize_shared_root(root, storage=DurableStore())

    assert exc_info.value.code == "uninitialized_project_data"
    assert _snapshot_tree(root) == before
    assert not (root / "locks").exists()


def _make_runtime_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str) -> MachinePaths:
    def _fake_classify(path: str | Path, *, mountinfo_text: str | None = None) -> os_env.MountClassification:
        return os_env.MountClassification(
            fstype="ext4",
            mount_point="/",
            locality="local_persistent",
            is_overlay=False,
        )

    monkeypatch.setattr(os_env, "classify_filesystem_mount", _fake_classify)
    return MachinePaths.resolve(tmp_path / name)


def test_rename_machine_conflict_predicate_matches_single_name_invariant(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths = _make_runtime_paths(monkeypatch, tmp_path, "rt-rename")
    from qqtools.plugins.qexp.machine import MachineIdentity

    ident = MachineIdentity(paths).load_or_initialize()
    store = MachineConfigStore(paths)
    registry = ProjectRegistry(paths)
    node_a = MachineName("node-a")
    node_b = MachineName("node-b")
    now = "2026-01-01T00:00:00Z"

    initial = store.save_config(
        AgentConfig(schema_version=2, revision=Revision(1), machine_name=node_a, agent_mode="daemon", updated_at=now)
    )
    assert isinstance(initial, AgentConfig)

    # Zero bindings: renaming succeeds freely.
    renamed_empty = store.rename_machine(node_b, registry=registry, now_iso=now)
    assert isinstance(renamed_empty, AgentConfig)
    assert renamed_empty.machine_name == node_b

    # Add a binding under node-a.
    shared_a = tmp_path / "proj-a" / ".qexp"
    shared_a.mkdir(parents=True)
    registry.upsert_binding(
        ProjectBinding(
            project_id=ProjectId("proj-a"),
            shared_root=os.fspath(shared_a),
            machine_name=node_a,
            enabled=True,
            binding_generation=Incarnation("gen-1"),
            runtime_id=ident.runtime_id,
            runtime_root=os.fspath(paths.root),
        )
    )

    # With binding under node-a, renaming to node-c (different name) fails with name_mismatch.
    node_c = MachineName("node-c")
    with pytest.raises(MachineConfigError) as err:
        store.rename_machine(node_c, registry=registry, now_iso=now)
    assert err.value.code == "name_mismatch"
    assert err.value.details == {"conflicting_projects": ("proj-a",)}

    # Renaming to node-a (matching all bindings) succeeds.
    renamed_match = store.rename_machine(node_a, registry=registry, now_iso=now)
    assert isinstance(renamed_match, AgentConfig)
    assert renamed_match.machine_name == node_a


def test_initialize_shared_root_rejects_legacy_format6_with_sentinel_without_creating_lock(tmp_path: Path) -> None:
    root = tmp_path / "legacy-sentinel-proj" / ".qexp"
    schema_dir = root / "schema"
    schema_dir.mkdir(parents=True)
    (schema_dir / "version.json").write_text(
        json.dumps(
            {
                "name": SCHEMA_NAME,
                "format": 6,
                "minimum_reader_format": 6,
                "created_at": "2026-01-01T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    (root / ".initializing-project.json").write_text(
        json.dumps(
            {
                "format": 7,
                "project_id": "legacy-sentinel-001",
                "canonical_shared_root": os.fspath(root),
                "created_at": "2026-01-01T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    before = _snapshot_tree(root)
    assert "locks" not in before

    with pytest.raises(FailClosedError) as exc_info:
        initialize_shared_root(root, storage=DurableStore())

    assert exc_info.value.code == "unsupported_project_format"
    assert _snapshot_tree(root) == before
    assert not (root / "locks").exists()


def test_initialize_shared_root_precheck_sentinel_vanished_falls_through_to_schema_check(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import qqtools.plugins.qexp.project.format as fmt_mod

    root = tmp_path / "vanished-sentinel" / ".qexp"
    schema_dir = root / "schema"
    schema_dir.mkdir(parents=True)
    (schema_dir / "version.json").write_text(
        json.dumps(
            {
                "name": SCHEMA_NAME,
                "format": 6,
                "minimum_reader_format": 6,
                "created_at": "2026-01-01T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    before = _snapshot_tree(root)

    # Simulate sentinel disappearing between _sentinel_exists() and _validate_sentinel_and_existing().
    sentinel_calls = 0

    def _sentinel_vanishes(_layout: object) -> bool:
        nonlocal sentinel_calls
        sentinel_calls += 1
        return sentinel_calls == 1

    monkeypatch.setattr(fmt_mod, "_sentinel_exists", _sentinel_vanishes)

    def _raise_missing(*_args: object, **_kwargs: object) -> None:
        raise FileNotFoundError("sentinel removed concurrently")

    monkeypatch.setattr(fmt_mod, "_validate_sentinel_and_existing", _raise_missing)

    with pytest.raises(FailClosedError) as exc_info:
        initialize_shared_root(root, storage=DurableStore())

    assert exc_info.value.code == "unsupported_project_format"
    assert _snapshot_tree(root) == before
    assert not (root / "locks").exists()


def test_initialize_shared_root_precheck_checks_sentinel_before_schema_on_uninitialized_race(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import qqtools.plugins.qexp.project.format as fmt_mod

    root = tmp_path / "race-proj" / ".qexp"
    (root / "tasks").mkdir(parents=True)
    schema_path = root / "schema" / "version.json"

    # Simulate: initially neither sentinel nor schema exists; after os.listdir, sentinel is present.
    # If schema_version_file.exists() were checked BEFORE _sentinel_exists() during the post-list
    # guard, checking schema first simulates the sentinel being removed right after, causing a false
    # uninitialized_project_data error. Sentinel-first short-circuits before schema is checked.
    sentinel_present = False
    listed = False
    precheck_done = False
    real_exists = Path.exists
    real_unexpected = fmt_mod._unexpected_uninitialized_entries
    real_ensure_lock = fmt_mod.ensure_lock_file

    def _wrapped_unexpected(canonical_root: Path, layout: object) -> list[str]:
        nonlocal listed, sentinel_present
        res = real_unexpected(canonical_root, layout)
        listed = True
        sentinel_present = True
        return res

    def _sentinel_check(_layout: object) -> bool:
        return sentinel_present

    def _schema_check(self: Path) -> bool:
        nonlocal sentinel_present
        if listed and not precheck_done and self == schema_path:
            sentinel_present = False
        return real_exists(self)

    def _wrapped_ensure_lock(path: Path, mode: int = 0o644) -> None:
        nonlocal precheck_done
        precheck_done = True
        real_ensure_lock(path, mode=mode)

    monkeypatch.setattr(fmt_mod, "_unexpected_uninitialized_entries", _wrapped_unexpected)
    monkeypatch.setattr(fmt_mod, "_sentinel_exists", _sentinel_check)
    monkeypatch.setattr(Path, "exists", _schema_check)
    monkeypatch.setattr(fmt_mod, "ensure_lock_file", _wrapped_ensure_lock)

    # Falls through precheck into locked path (where sentinel file doesn't actually exist on disk),
    # proving precheck did NOT spuriously raise uninitialized_project_data.
    with pytest.raises(FileNotFoundError):
        initialize_shared_root(root, storage=DurableStore())
    assert listed
    assert precheck_done
    assert sentinel_present is True


def test_initialize_shared_root_precheck_sentinel_vanished_on_dirty_root_without_schema(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import qqtools.plugins.qexp.project.format as fmt_mod

    root = tmp_path / "vanished-dirty" / ".qexp"
    (root / "tasks").mkdir(parents=True)
    before = _snapshot_tree(root)

    sentinel_calls = 0

    def _sentinel_vanishes(_layout: object) -> bool:
        nonlocal sentinel_calls
        sentinel_calls += 1
        return sentinel_calls == 1

    def _raise_missing(*_args: object, **_kwargs: object) -> None:
        raise FileNotFoundError("sentinel removed concurrently")

    monkeypatch.setattr(fmt_mod, "_sentinel_exists", _sentinel_vanishes)
    monkeypatch.setattr(fmt_mod, "_validate_sentinel_and_existing", _raise_missing)

    with pytest.raises(FailClosedError) as exc_info:
        initialize_shared_root(root, storage=DurableStore())

    assert exc_info.value.code == "uninitialized_project_data"
    assert _snapshot_tree(root) == before
    assert not (root / "locks").exists()
