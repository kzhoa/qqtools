"""Unit tests for v1-to-v2 machine-local inventory migration (QQTOOLS-COMPAT-0035)."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from qqtools.plugins.qexp.agent.bindings import RECOVERY_REGISTRY_VERSION, REGISTRY_VERSION, ProjectBinding
from qqtools.plugins.qexp.agent.config import set_agent_config
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.inventory import INVENTORY_VERSION, ProjectInventoryEntry, decode_inventory
from qqtools.plugins.qexp.agent.inventory_migration import (
    BACKUP_DIR_NAME,
    INVENTORY_ROSTER_LIMIT,
    LEGACY_REGISTRATION_INTENT,
    inspect_v1_inventory_migration,
    migrate_v1_inventory_locked,
)
from qqtools.plugins.qexp.agent.roster_issue import roster_issues
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.runtime.store import AtomicReplaceError, atomic_replace, read_json


def _make_runtime(tmp_path: Path, *, name: str = "g1") -> MachineRuntime:
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, name, agent_mode="daemon")
    return runtime


def _write_v1_inventory(runtime: MachineRuntime, *, revision: int = 3, entries: list[dict]) -> bytes:
    payload = {
        "inventory": {
            "version": 1,
            "revision": revision,
            "entries": entries,
        }
    }
    atomic_replace(runtime.paths["inventory"], payload)
    return runtime.paths["inventory"].read_bytes()


def _write_registry(
    runtime: MachineRuntime,
    bindings: list[ProjectBinding],
    *,
    version: int = REGISTRY_VERSION,
    revision: int = 2,
) -> None:
    atomic_replace(
        runtime.paths["registry"],
        {
            "registry": {
                "version": version,
                "revision": revision,
                "bindings": [b.to_dict() for b in bindings],
            }
        },
    )


def _binding(
    runtime: MachineRuntime,
    project_id: str,
    shared_root: Path,
    *,
    machine_name: str = "g1",
    enabled: bool = True,
    generation: str = "gen-1",
    runtime_id: str | None = None,
    runtime_root: str | None = None,
    recovery_operation_id: str | None = None,
    recovery_generation: str | None = None,
    recovery_confirmed_at: str | None = None,
) -> ProjectBinding:
    return ProjectBinding(
        project_id=project_id,
        shared_root=shared_root,
        machine_name=machine_name,
        enabled=enabled,
        registration_generation=generation,
        runtime_instance_id=runtime_id if runtime_id is not None else runtime.observe_instance_id(),
        runtime_root=runtime_root if runtime_root is not None else str(runtime.root),
        recovery_operation_id=recovery_operation_id,
        recovery_generation=recovery_generation,
        recovery_confirmed_at=recovery_confirmed_at,
        _canonical_paths=True,
    )


def _migrate_under_locks(
    runtime: MachineRuntime,
    *,
    repair_enablement_mismatch: bool = False,
    expected_source_sha256: str | None = None,
):
    with runtime.agent_lifecycle_guard():
        with runtime.config_guard():
            with runtime.inventory_guard():
                with runtime.registry_guard():
                    return migrate_v1_inventory_locked(
                        runtime,
                        repair_enablement_mismatch=repair_enablement_mismatch,
                        expected_source_sha256=expected_source_sha256,
                    )


def test_decode_inventory_remains_strict_v2_only(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="malformed or unsupported"):
        decode_inventory({"inventory": {"version": 1, "revision": 0, "entries": []}})


def test_eligible_v1_entries_convert_losslessly_with_private_backup(tmp_path: Path) -> None:
    runtime = _make_runtime(tmp_path, name="g1")
    root_a = tmp_path / "proj-a" / ".qexp"
    root_b = tmp_path / "proj-b" / ".qexp"
    root_c = tmp_path / "proj-c" / ".qexp"
    root_d = tmp_path / "proj-d" / ".qexp"

    _write_registry(
        runtime,
        [
            _binding(runtime, "proj-a", root_a, enabled=True),
            _binding(runtime, "proj-b", root_b, enabled=False),
        ],
    )
    raw_bytes = _write_v1_inventory(
        runtime,
        revision=7,
        entries=[
            # Omitted legacy keys -> provably ("default", None)
            {"project_id": "proj-a", "shared_root": str(root_a), "enabled": True},
            # Explicit matching agent.name -> provably equivalent
            {
                "project_id": "proj-b",
                "shared_root": str(root_b),
                "enabled": False,
                "name_source": "explicit",
                "name_override": "g1",
            },
            # Inventory-only default entry (never registered, path does not even exist on disk)
            {
                "project_id": "proj-c",
                "shared_root": str(root_c),
                "enabled": True,
                "name_source": "default",
                "name_override": None,
            },
            # Inventory-only disabled explicit matching entry
            {
                "project_id": "proj-d",
                "shared_root": str(root_d),
                "enabled": False,
                "name_source": "explicit",
                "name_override": "g1",
            },
        ],
    )
    registry_before = runtime.paths["registry"].read_bytes()

    plan = inspect_v1_inventory_migration(runtime)
    assert plan.status == "eligible"
    assert plan.eligible is True
    assert plan.source_revision == 7
    assert plan.target_revision == 8

    outcome = _migrate_under_locks(runtime)
    assert outcome.status == "migrated"
    assert outcome.previous_revision == 7
    assert outcome.inventory_revision == 8
    assert outcome.entry_count == 4
    assert outcome.backup_path is not None
    assert outcome.backup_path.parent == runtime.root / BACKUP_DIR_NAME
    assert outcome.backup_path.read_bytes() == raw_bytes
    assert stat.S_IMODE(outcome.backup_path.lstat().st_mode) & 0o777 == 0o600
    assert stat.S_IMODE(outcome.backup_path.parent.lstat().st_mode) & 0o777 == 0o700
    assert runtime.paths["registry"].read_bytes() == registry_before

    rev, decoded = decode_inventory(read_json(runtime.paths["inventory"]))
    assert rev == 8
    assert decoded == [
        ProjectInventoryEntry("proj-a", root_a, True, _canonical_paths=True),
        ProjectInventoryEntry("proj-b", root_b, False, _canonical_paths=True),
        ProjectInventoryEntry("proj-c", root_c, True, _canonical_paths=True),
        ProjectInventoryEntry("proj-d", root_d, False, _canonical_paths=True),
    ]
    # Second migration run is a strict no-op without bumping revision or creating extra backups.
    second = _migrate_under_locks(runtime)
    assert second.status == "not_needed"
    assert second.inventory_revision == 8
    assert list((runtime.root / BACKUP_DIR_NAME).iterdir()) == [outcome.backup_path]


def test_empty_v1_inventory_converts_cleanly(tmp_path: Path) -> None:
    runtime = _make_runtime(tmp_path)
    _write_registry(runtime, [])
    raw_bytes = _write_v1_inventory(runtime, revision=0, entries=[])

    outcome = _migrate_under_locks(runtime)
    assert outcome.status == "migrated"
    assert outcome.previous_revision == 0
    assert outcome.inventory_revision == 1
    assert outcome.entry_count == 0
    assert outcome.backup_path is not None
    assert outcome.backup_path.read_bytes() == raw_bytes
    assert decode_inventory(read_json(runtime.paths["inventory"])) == (1, [])


@pytest.mark.parametrize(
    ("entry_patch", "expected_code"),
    [
        ({"name_source": "unresolved", "name_override": None}, "unresolved_name"),
        ({"name_source": "unresolved", "name_override": "g1"}, "unresolved_name"),
        ({"name_source": "default", "name_override": "g1"}, "invalid_name_combination"),
        ({"name_source": "default", "name_override": "other"}, "invalid_name_combination"),
        ({"name_source": "explicit", "name_override": None}, "invalid_name_combination"),
        ({"name_source": "explicit", "name_override": "g2"}, "name_conflict"),
        ({"name_source": "bogus", "name_override": None}, "malformed_v1_record"),
        ({"extra_unknown_key": 123}, "malformed_v1_record"),
        ({"enabled": "yes"}, "malformed_v1_record"),
    ],
)
def test_legacy_naming_and_schema_rejections_including_last_entry(
    tmp_path: Path, entry_patch: dict, expected_code: str
) -> None:
    runtime = _make_runtime(tmp_path, name="g1")
    root_a = tmp_path / "proj-a" / ".qexp"
    root_b = tmp_path / "proj-b" / ".qexp"
    _write_registry(runtime, [])
    bad_entry = {"project_id": "proj-b", "shared_root": str(root_b), "enabled": True, **entry_patch}
    raw_bytes = _write_v1_inventory(
        runtime,
        revision=2,
        entries=[
            {"project_id": "proj-a", "shared_root": str(root_a), "enabled": True},
            bad_entry,
        ],
    )

    plan = inspect_v1_inventory_migration(runtime)
    assert plan.status == "blocked"
    assert plan.eligible is False
    assert plan.blocker_code == expected_code

    outcome = _migrate_under_locks(runtime)
    assert outcome.status == "blocked"
    assert outcome.blocker_code == expected_code
    assert runtime.paths["inventory"].read_bytes() == raw_bytes
    assert not (runtime.root / BACKUP_DIR_NAME).exists()


@pytest.mark.parametrize(
    "header_override",
    [
        {"version": True, "revision": 0, "entries": []},
        {"version": 1, "revision": True, "entries": []},
        {"version": 1, "revision": False, "entries": []},
        {"version": 1, "revision": -1, "entries": []},
        {"version": 1, "revision": 0, "entries": [], "extra": 1},
    ],
)
def test_rejects_bool_version_revision_and_unknown_envelope_keys(tmp_path: Path, header_override: dict) -> None:
    runtime = _make_runtime(tmp_path)
    _write_registry(runtime, [])
    atomic_replace(runtime.paths["inventory"], {"inventory": header_override})
    before = runtime.paths["inventory"].read_bytes()

    outcome = _migrate_under_locks(runtime)
    assert outcome.status == "blocked"
    assert runtime.paths["inventory"].read_bytes() == before


def test_rejects_future_version_without_routing_to_v1_writer(tmp_path: Path) -> None:
    runtime = _make_runtime(tmp_path)
    _write_registry(runtime, [])
    atomic_replace(runtime.paths["inventory"], {"inventory": {"version": 99, "revision": 0, "entries": []}})
    before = runtime.paths["inventory"].read_bytes()

    plan = inspect_v1_inventory_migration(runtime)
    assert plan.status == "unsupported_version"
    assert plan.version == 99
    outcome = _migrate_under_locks(runtime)
    assert outcome.status == "blocked"
    assert runtime.paths["inventory"].read_bytes() == before


def test_blocks_on_pending_transactions_and_v3_recovery_state(tmp_path: Path) -> None:
    runtime = _make_runtime(tmp_path)
    root_a = tmp_path / "proj-a" / ".qexp"
    _write_registry(runtime, [_binding(runtime, "proj-a", root_a)])
    raw_bytes = _write_v1_inventory(
        runtime,
        revision=1,
        entries=[{"project_id": "proj-a", "shared_root": str(root_a), "enabled": True}],
    )

    for tx_path, expected_code in (
        (runtime.root / LEGACY_REGISTRATION_INTENT, "pending_legacy_replacement"),
        (runtime.paths["registration_transaction"], "pending_registration_transaction"),
        (runtime.paths["replacement_transaction"], "pending_replacement_transaction"),
    ):
        tx_path.write_text("{}", encoding="utf-8")
        try:
            outcome = _migrate_under_locks(runtime)
            assert outcome.status == "blocked"
            assert outcome.blocker_code == expected_code
            assert runtime.paths["inventory"].read_bytes() == raw_bytes
        finally:
            tx_path.unlink()

    # Active v3 recovery binding state
    op_id = "0" * 32
    _write_registry(
        runtime,
        [
            _binding(
                runtime,
                "proj-a",
                root_a,
                enabled=False,
                generation="gen-2",
                recovery_operation_id=op_id,
                recovery_generation="gen-1",
            )
        ],
        version=RECOVERY_REGISTRY_VERSION,
    )
    raw_bytes_disabled = _write_v1_inventory(
        runtime,
        revision=1,
        entries=[{"project_id": "proj-a", "shared_root": str(root_a), "enabled": False}],
    )
    outcome = _migrate_under_locks(runtime)
    assert outcome.status == "blocked"
    assert outcome.blocker_code == "active_recovery_operation"
    assert runtime.paths["inventory"].read_bytes() == raw_bytes_disabled

    # Unrecognized / v1-shaped file in project-recovery/ must also block without modifying it
    _write_registry(runtime, [_binding(runtime, "proj-a", root_a, enabled=False)], version=REGISTRY_VERSION)
    recovery_dir = runtime.root / "project-recovery"
    recovery_dir.mkdir()
    rogue = recovery_dir / "current-legacy.json"
    rogue.write_text('{"project_recovery": {"version": 0}}', encoding="utf-8")
    outcome_dir = _migrate_under_locks(runtime)
    assert outcome_dir.status == "blocked"
    assert outcome_dir.blocker_code == "active_recovery_operation"
    assert rogue.read_text(encoding="utf-8") == '{"project_recovery": {"version": 0}}'


def test_local_registry_checks_never_probe_shared_project_root(tmp_path: Path, monkeypatch) -> None:
    runtime = _make_runtime(tmp_path, name="g1")
    root_a = tmp_path / "shared-mount" / "proj-a" / ".qexp"
    _write_registry(runtime, [_binding(runtime, "proj-a", root_a, enabled=True)])
    _write_v1_inventory(
        runtime,
        revision=1,
        entries=[{"project_id": "proj-a", "shared_root": str(root_a), "enabled": True}],
    )

    real_open = os.open
    real_stat = os.stat
    real_lstat = os.lstat

    def forbid_shared(fn):
        def wrapper(path, *args, **kwargs):
            if isinstance(path, (str, Path)) and Path(os.path.abspath(os.fspath(path))).is_relative_to(
                tmp_path / "shared-mount"
            ):
                raise AssertionError(f"Unexpected shared filesystem probe: {path}")
            return fn(path, *args, **kwargs)

        return wrapper

    monkeypatch.setattr(os, "open", forbid_shared(real_open))
    monkeypatch.setattr(os, "stat", forbid_shared(real_stat))
    monkeypatch.setattr(os, "lstat", forbid_shared(real_lstat))

    outcome = _migrate_under_locks(runtime)
    assert outcome.status == "migrated"


def test_blocks_local_identity_generation_and_duplicate_and_enablement_mismatches(tmp_path: Path) -> None:
    runtime = _make_runtime(tmp_path, name="g1")
    root_a = tmp_path / "proj-a" / ".qexp"
    root_b = tmp_path / "proj-b" / ".qexp"

    # Wrong runtime_instance_id
    _write_registry(runtime, [_binding(runtime, "proj-a", root_a, runtime_id="other-id")])
    _write_v1_inventory(runtime, entries=[{"project_id": "proj-a", "shared_root": str(root_a), "enabled": True}])
    assert _migrate_under_locks(runtime).blocker_code == "binding_identity_changed"

    # Missing registration_generation (ProjectBinding rejects empty generation; test via raw JSON)
    atomic_replace(
        runtime.paths["registry"],
        {
            "registry": {
                "version": 2,
                "revision": 1,
                "bindings": [
                    {
                        "project_id": "proj-a",
                        "shared_root": str(root_a),
                        "machine_name": "g1",
                        "enabled": True,
                        "registration_generation": None,
                        "runtime_instance_id": runtime.observe_instance_id(),
                        "runtime_root": str(runtime.root),
                    }
                ],
            }
        },
    )
    assert _migrate_under_locks(runtime).blocker_code == "binding_identity_changed"

    # Binding machine_name mismatch overrides matching explicit override
    _write_registry(runtime, [_binding(runtime, "proj-a", root_a, machine_name="g-old")])
    _write_v1_inventory(
        runtime,
        entries=[
            {
                "project_id": "proj-a",
                "shared_root": str(root_a),
                "enabled": True,
                "name_source": "explicit",
                "name_override": "g1",
            }
        ],
    )
    assert _migrate_under_locks(runtime).blocker_code == "binding_name_mismatch"

    # Duplicate identity in v1
    _write_registry(runtime, [])
    _write_v1_inventory(
        runtime,
        entries=[
            {"project_id": "proj-a", "shared_root": str(root_a), "enabled": True},
            {"project_id": "proj-a", "shared_root": str(root_b), "enabled": True},
        ],
    )
    assert _migrate_under_locks(runtime).blocker_code == "duplicate_identity"

    # Enablement mismatch: automatic L1 refuses, guarded repair recovers from authoritative registry
    _write_registry(runtime, [_binding(runtime, "proj-a", root_a, enabled=False)])
    raw_before = _write_v1_inventory(
        runtime,
        revision=5,
        entries=[{"project_id": "proj-a", "shared_root": str(root_a), "enabled": True}],
    )
    plan = inspect_v1_inventory_migration(runtime)
    assert plan.status == "enablement_mismatch"
    assert plan.repairable_enablement_mismatch is True
    assert _migrate_under_locks(runtime).status == "blocked"
    assert runtime.paths["inventory"].read_bytes() == raw_before

    repaired = _migrate_under_locks(runtime, repair_enablement_mismatch=True)
    assert repaired.status == "migrated"
    assert repaired.inventory_revision == 6
    rev, entries = decode_inventory(read_json(runtime.paths["inventory"]))
    assert rev == 6 and entries[0].enabled is False


def test_enforces_symlink_and_size_limit_before_reading_or_backup(tmp_path: Path) -> None:
    runtime = _make_runtime(tmp_path)
    _write_registry(runtime, [])
    target = tmp_path / "real-v1.json"
    target.write_text('{"inventory": {"version": 1, "revision": 0, "entries": []}}', encoding="utf-8")
    runtime.paths["inventory"].unlink(missing_ok=True)
    runtime.paths["inventory"].symlink_to(target)

    plan = inspect_v1_inventory_migration(runtime)
    assert plan.status == "unreadable"
    assert not (runtime.root / BACKUP_DIR_NAME).exists()

    runtime.paths["inventory"].unlink()
    runtime.paths["inventory"].write_bytes(b" " * (INVENTORY_ROSTER_LIMIT + 1))
    plan_big = inspect_v1_inventory_migration(runtime)
    assert plan_big.status == "unreadable"
    assert not (runtime.root / BACKUP_DIR_NAME).exists()


def test_backup_failure_reuse_and_atomic_replace_stage_recovery(tmp_path: Path, monkeypatch) -> None:
    import qqtools.plugins.qexp.agent.inventory_migration as mig

    runtime = _make_runtime(tmp_path)
    root_a = tmp_path / "proj-a" / ".qexp"
    _write_registry(runtime, [_binding(runtime, "proj-a", root_a)])
    raw_bytes = _write_v1_inventory(
        runtime,
        revision=2,
        entries=[{"project_id": "proj-a", "shared_root": str(root_a), "enabled": True}],
    )

    # 1. Backup failure leaves v1 untouched
    with monkeypatch.context() as m:
        m.setattr(mig, "_ensure_private_backup", lambda *a, **kw: (_ for _ in ()).throw(OSError("ENOSPC")))
        failed_backup = _migrate_under_locks(runtime)
        assert failed_backup.status == "failed"
        assert failed_backup.outcome_detail == "backup_failed"
        assert runtime.paths["inventory"].read_bytes() == raw_bytes

    # 2. pre_replace leaves v1 untouched; retry reuses exact verified backup
    real_atomic_replace = mig.atomic_replace
    with monkeypatch.context() as m:
        m.setattr(
            mig,
            "atomic_replace",
            lambda *a, **kw: (_ for _ in ()).throw(AtomicReplaceError("pre_replace", OSError("disk full"))),
        )
        pre = _migrate_under_locks(runtime)
        assert pre.status == "failed"
        assert pre.outcome_detail == "not_replaced"
        assert pre.backup_path is not None and pre.backup_path.read_bytes() == raw_bytes
        assert runtime.paths["inventory"].read_bytes() == raw_bytes

    # 3. replace_unknown where v1 remained on disk -> not_replaced
    with monkeypatch.context() as m:
        m.setattr(
            mig,
            "atomic_replace",
            lambda *a, **kw: (_ for _ in ()).throw(AtomicReplaceError("replace_unknown", OSError("io error"))),
        )
        unk = _migrate_under_locks(runtime)
        assert unk.status == "failed"
        assert unk.outcome_detail == "not_replaced"
        assert runtime.paths["inventory"].read_bytes() == raw_bytes

    # 3b. replace_unknown where expected v2 DID land on disk -> fsyncs parent dir and verifies cleanly
    runtime_unk_v2 = _make_runtime(tmp_path / "r_unk_v2")
    _write_registry(runtime_unk_v2, [_binding(runtime_unk_v2, "proj-a", root_a)])
    _write_v1_inventory(
        runtime_unk_v2,
        revision=6,
        entries=[{"project_id": "proj-a", "shared_root": str(root_a), "enabled": True}],
    )
    unk_v2_fsync_calls: list[Path] = []
    real_fsync_dir = mig.fsync_directory

    def fail_replace_unknown_with_v2(path: Path, value: dict, **kwargs):
        real_atomic_replace(path, value, **kwargs)
        raise AtomicReplaceError("replace_unknown", OSError("uncertain replace"))

    def record_unk_fsync(path: Path, **kwargs):
        unk_v2_fsync_calls.append(path)
        return real_fsync_dir(path, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(mig, "atomic_replace", fail_replace_unknown_with_v2)
        m.setattr(mig, "fsync_directory", record_unk_fsync)
        unk_v2 = _migrate_under_locks(runtime_unk_v2)
        assert unk_v2.status == "migrated"
        assert unk_v2.inventory_revision == 7
        assert runtime_unk_v2.paths["inventory"].parent in unk_v2_fsync_calls
        assert decode_inventory(read_json(runtime_unk_v2.paths["inventory"]))[0] == 7

    # 4. post_replace dir-fsync failure -> rereads v2 AND calls fsync_directory
    fsync_calls: list[Path] = []

    def fail_post_replace(path: Path, value: dict, **kwargs):
        real_atomic_replace(path, value, **kwargs)
        raise AtomicReplaceError("post_replace", OSError("dir sync failed"))

    def record_fsync(path: Path, **kwargs):
        fsync_calls.append(path)
        return real_fsync_dir(path, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(mig, "atomic_replace", fail_post_replace)
        m.setattr(mig, "fsync_directory", record_fsync)
        post = _migrate_under_locks(runtime)
        assert post.status == "migrated"
        assert post.inventory_revision == 3
        assert runtime.paths["inventory"].parent in fsync_calls

    # 5. If post_replace dir-fsync STILL fails on reread -> durability_unknown, retry sees v2 without double bump
    runtime2 = _make_runtime(tmp_path / "r2")
    _write_registry(runtime2, [_binding(runtime2, "proj-a", root_a)])
    _write_v1_inventory(
        runtime2,
        revision=4,
        entries=[{"project_id": "proj-a", "shared_root": str(root_a), "enabled": True}],
    )
    backup_dir = runtime2.root / BACKUP_DIR_NAME
    backup_dir.mkdir(mode=0o700)
    plan = inspect_v1_inventory_migration(runtime2)
    mig._ensure_private_backup(runtime2.root, plan.backup_path, plan.raw_bytes)
    with monkeypatch.context() as m:
        m.setattr(mig, "atomic_replace", fail_post_replace)
        m.setattr(
            mig,
            "fsync_directory",
            lambda p, **kw: real_fsync_dir(p, **kw) if p == backup_dir else (_ for _ in ()).throw(OSError("EIO")),
        )
        dur_fail = _migrate_under_locks(runtime2)
        assert dur_fail.status == "failed"
        assert dur_fail.outcome_detail == "durability_unknown"
        assert dur_fail.backup_path is not None

    retry = _migrate_under_locks(runtime2)
    assert retry.status == "not_needed"
    assert decode_inventory(read_json(runtime2.paths["inventory"]))[0] == 5

    # 6. Post-write validation failure -> retains backup and does not restore stale v1
    runtime3 = _make_runtime(tmp_path / "r3")
    _write_registry(runtime3, [_binding(runtime3, "proj-a", root_a)])
    _write_v1_inventory(
        runtime3,
        revision=1,
        entries=[{"project_id": "proj-a", "shared_root": str(root_a), "enabled": True}],
    )
    with monkeypatch.context() as m:
        m.setattr(
            mig,
            "atomic_replace",
            lambda path, value, **kw: real_atomic_replace(
                path,
                {"inventory": {"version": 2, "revision": 999, "entries": []}},
            ),
        )
        bad_post = _migrate_under_locks(runtime3)
        assert bad_post.status == "failed"
        assert bad_post.outcome_detail == "post_write_validation_failed"
        assert bad_post.backup_path is not None and bad_post.backup_path.is_file()
        assert json.loads(runtime3.paths["inventory"].read_text())["inventory"]["revision"] == 999


def test_enforces_lock_order_and_requires_all_guards(tmp_path: Path) -> None:
    runtime = _make_runtime(tmp_path)
    _write_registry(runtime, [])
    _write_v1_inventory(runtime, revision=0, entries=[])

    with pytest.raises(RuntimeError, match="config_guard"):
        with runtime.inventory_guard():
            with runtime.registry_guard():
                migrate_v1_inventory_locked(runtime)

    # Verify set_agent_config rename uses config_guard -> registry_guard cleanly without conflict
    set_agent_config(runtime, name="g-renamed")
    assert inspect_v1_inventory_migration(runtime).agent_name == "g-renamed"


def test_roster_issues_distinguishes_eligible_repairable_and_blocked_read_only(tmp_path: Path) -> None:
    runtime = _make_runtime(tmp_path, name="g1")
    root_a = tmp_path / "proj-a" / ".qexp"
    _write_registry(runtime, [_binding(runtime, "proj-a", root_a, enabled=True)])

    # Eligible
    raw = _write_v1_inventory(
        runtime,
        revision=1,
        entries=[{"project_id": "proj-a", "shared_root": str(root_a), "enabled": True}],
    )
    issues = roster_issues(runtime)
    assert len(issues) == 1
    assert issues[0]["code"] == "unsupported_version"
    assert issues[0]["migration_eligible"] is True
    assert issues[0]["migration_status"] == "eligible"
    assert "agent restart" in issues[0]["guidance"]
    assert runtime.paths["inventory"].read_bytes() == raw

    # Repairable enablement mismatch
    _write_v1_inventory(
        runtime,
        revision=1,
        entries=[{"project_id": "proj-a", "shared_root": str(root_a), "enabled": False}],
    )
    issues = roster_issues(runtime)
    assert issues[0]["code"] == "unsupported_version"
    assert issues[0]["migration_eligible"] is False
    assert issues[0]["migration_status"] == "repairable"
    assert "doctor --fix" in issues[0]["guidance"]

    # Blocked name conflict
    _write_v1_inventory(
        runtime,
        revision=1,
        entries=[
            {
                "project_id": "proj-a",
                "shared_root": str(root_a),
                "enabled": True,
                "name_source": "explicit",
                "name_override": "other-host",
            }
        ],
    )
    issues = roster_issues(runtime)
    assert issues[0]["code"] == "unsupported_version"
    assert issues[0]["migration_eligible"] is False
    assert issues[0]["migration_status"] == "blocked"
    assert issues[0]["migration_blocker"] == "name_conflict"
    assert "other-host" in issues[0]["message"]
    assert "Restarting will not resolve this conflict" in issues[0]["guidance"]
