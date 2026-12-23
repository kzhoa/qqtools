"""Integration tests for ``machine/config.py`` idle-job wiring and ``machine/__init__.py`` facade."""

from __future__ import annotations

import ast
import fcntl
import importlib
import json
import os
import threading
from pathlib import Path

import pytest

import qqtools.plugins.qexp.machine as machine
from qqtools.plugins.qexp.kernel import ExpectedRevision, Incarnation, MachineName, Revision, RuntimeId
from qqtools.plugins.qexp.machine import (
    IDLE_CONFIG_MAX_BYTES,
    AgentConfig,
    AgentLifecycleStore,
    BusyLockYield,
    CapacityLedger,
    ExternalVramObserver,
    GpuPolicyStore,
    IdentityReplacementStore,
    IdleJobConfig,
    LocalConfigLockRank,
    MachineConfigError,
    MachineConfigStore,
    MachineIdentity,
    MachinePaths,
    MachineReasonCode,
    ProjectRegistry,
    RecoveryStore,
    diagnose_machine_identity,
)
from qqtools.plugins.qexp.storage import LockHierarchy, LockKey, os_env, read_only_guard

NOW = "2026-12-21T00:00:00Z"
LATER = "2026-12-21T00:05:00Z"
NODE_A = MachineName("node-a")
RUNTIME_ID = RuntimeId("a" * 64)
GEN_1 = Incarnation("gen-1")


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
    return MachinePaths.resolve(tmp_path / name)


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


def _init_daemon_config(store: MachineConfigStore, mode: str = "daemon") -> AgentConfig:
    saved = store.save_config(
        AgentConfig(
            schema_version=2,
            revision=Revision(1),
            machine_name=NODE_A,
            agent_mode=mode,  # type: ignore[arg-type]
            updated_at=NOW,
        )
    )
    assert isinstance(saved, AgentConfig)
    return saved


def _sample_idle_config(*, enabled: bool = True, revision: int = 1, command: str = "python idle.py") -> IdleJobConfig:
    return IdleJobConfig(
        schema_version=2,
        revision=Revision(revision),
        enabled=enabled,
        command=command,
        gpu_ids=(0, 2),
        idle_delay_seconds=120,
        stop_timeout_seconds=15,
        working_directory="/tmp/idle-work",
    )


# ---------------------------------------------------------------------------
# 1. Bidirectional mutual exclusion under Rank 20 CONFIG
# ---------------------------------------------------------------------------


def test_bidirectional_mutual_exclusion_on_demand_and_idle_enabled(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths = _make_paths(monkeypatch, tmp_path, "mutex-bidir")
    store = MachineConfigStore(paths)
    _init_daemon_config(store, mode="on_demand")

    # Enabling via keyword args rejected without creating idle-job/config.json.
    with pytest.raises(MachineConfigError) as kw_exc:
        store.set_idle_job_config(enabled=True, command="python idle.py", gpu_ids=(0,))
    assert kw_exc.value.code == "idle_job_conflict"
    assert not paths.idle_job_config_file.exists()

    # Enabling via full IdleJobConfig object also rejected without creating file.
    with pytest.raises(MachineConfigError) as obj_exc:
        store.set_idle_job_config(_sample_idle_config(enabled=True))
    assert obj_exc.value.code == "idle_job_conflict"
    assert not paths.idle_job_config_file.exists()

    # Storing a disabled idle-job config while on_demand is allowed.
    disabled = store.set_idle_job_config(_sample_idle_config(enabled=False))
    assert isinstance(disabled, IdleJobConfig)
    assert disabled.enabled is False
    assert disabled.revision == Revision(1)

    # Re-enabling while still on_demand fails and leaves existing file untouched.
    before_bytes = paths.idle_job_config_file.read_bytes()
    with pytest.raises(MachineConfigError) as reenable_exc:
        store.set_idle_job_config(enabled=True)
    assert reenable_exc.value.code == "idle_job_conflict"
    assert paths.idle_job_config_file.read_bytes() == before_bytes

    # Switching to daemon allows enabling idle job.
    daemon_cfg = store.set_agent_mode("daemon", now_iso=LATER)
    assert isinstance(daemon_cfg, AgentConfig)
    assert daemon_cfg.agent_mode == "daemon"

    enabled = store.set_idle_job_config(enabled=True)
    assert isinstance(enabled, IdleJobConfig)
    assert enabled.enabled is True
    assert enabled.revision == Revision(2)
    assert enabled.command == "python idle.py"
    assert enabled.gpu_ids == (0, 2)

    # Reverse direction: set_agent_mode("on_demand") and save_config(on_demand) both reject.
    with pytest.raises(MachineConfigError) as mode_exc:
        store.set_agent_mode("on_demand", now_iso=LATER)
    assert mode_exc.value.code == "idle_job_conflict"

    with pytest.raises(MachineConfigError) as save_exc:
        store.save_config(
            AgentConfig(
                schema_version=2,
                revision=Revision(3),
                machine_name=NODE_A,
                agent_mode="on_demand",
                updated_at=LATER,
            )
        )
    assert save_exc.value.code == "idle_job_conflict"

    # write_replacement_config_locked also rejects on_demand when idle job is enabled.
    paths.root.mkdir(parents=True, exist_ok=True)
    tx_payload = {
        "schema_version": 2,
        "tx_id": "tx-1",
        "stage": "archived",
        "old_runtime_id": "b" * 64,
        "new_runtime_id": RUNTIME_ID.value,
        "archive_dir": "archives/old-new",
        "started_at": NOW,
        "updated_at": NOW,
    }
    paths.replacement_transaction_file.write_text(json.dumps(tx_payload), encoding="utf-8")
    hierarchy = LockHierarchy()
    with hierarchy.exclusive(LockKey("local", int(LocalConfigLockRank.CONFIG), paths.config_lock), create=True):
        with pytest.raises(MachineConfigError) as rep_exc:
            store.write_replacement_config_locked(
                AgentConfig(
                    schema_version=2,
                    revision=Revision(1),
                    machine_name=NODE_A,
                    agent_mode="on_demand",
                    updated_at=NOW,
                ),
                runtime_id=RUNTIME_ID,
            )
    assert rep_exc.value.code == "idle_job_conflict"


# ---------------------------------------------------------------------------
# 2. Disabling preserves fields, bumps revision, leaves preemptible-lease.json untouched
# ---------------------------------------------------------------------------


def test_disable_preserves_fields_bumps_revision_and_keeps_preemptible_lease_untouched(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths = _make_paths(monkeypatch, tmp_path, "mutex-disable")
    store = MachineConfigStore(paths)
    _init_daemon_config(store, mode="daemon")

    enabled = store.set_idle_job_config(
        enabled=True,
        command="python -m my_idle --batch 8",
        gpu_ids=[1, 3],
        idle_delay_seconds=90,
        stop_timeout_seconds=25,
        working_directory="/srv/idle",
        now_iso=NOW,
    )
    assert isinstance(enabled, IdleJobConfig)
    assert enabled.schema_version == 2
    assert enabled.revision == Revision(1)
    assert enabled.gpu_ids == (1, 3)

    # Plant an active preemptible-lease.json sentinel to verify config store never clears/modifies it.
    lease_payload = {
        "schema_version": 2,
        "runtime_id": RUNTIME_ID.value,
        "runtime_generation": GEN_1.value,
        "record_rev": 7,
        "demand_revision": 4,
        "lease": {
            "phase": "STOPPING",
            "idle_instance_id": "idle-abc",
            "resolved_gpu_ids": [3],
        },
        "retry_receipt": None,
    }
    paths.preemptible_lease_file.write_text(json.dumps(lease_payload), encoding="utf-8")
    lease_bytes_before = paths.preemptible_lease_file.read_bytes()

    # Disable without passing overrides -> preserves command, gpu_ids, delays, working_directory.
    disabled = store.set_idle_job_config(
        enabled=False,
        expected_revision=ExpectedRevision(Revision(1)),
        now_iso=LATER,
    )
    assert isinstance(disabled, IdleJobConfig)
    assert disabled.enabled is False
    assert disabled.revision == Revision(2)
    assert disabled.command == enabled.command
    assert disabled.gpu_ids == enabled.gpu_ids
    assert disabled.idle_delay_seconds == enabled.idle_delay_seconds
    assert disabled.stop_timeout_seconds == enabled.stop_timeout_seconds
    assert disabled.working_directory == enabled.working_directory

    # Switching agent_mode to on_demand now succeeds.
    on_demand = store.set_agent_mode("on_demand", now_iso=LATER)
    assert isinstance(on_demand, AgentConfig)
    assert on_demand.agent_mode == "on_demand"

    # preemptible-lease.json is byte-for-byte untouched.
    assert paths.preemptible_lease_file.read_bytes() == lease_bytes_before

    # Explicit working_directory=None clears it while keeping command/gpu_ids/delays and bumping revision.
    cleared_wd = store.set_idle_job_config(enabled=False, working_directory=None)
    assert isinstance(cleared_wd, IdleJobConfig)
    assert cleared_wd.revision == Revision(3)
    assert cleared_wd.working_directory is None
    assert cleared_wd.command == enabled.command
    assert cleared_wd.gpu_ids == enabled.gpu_ids

    with read_only_guard("test_idle_config_ro"):
        loaded = store.load_idle_job_config_readonly()
    assert loaded == cleared_wd


# ---------------------------------------------------------------------------
# 3. Invalid commands rejected cleanly without writing idle-job/config.json
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bad_command", "expected_code"),
    [
        ("python idle.py; rm -rf /", "shell_operator_forbidden"),
        ("python idle.py && echo done", "shell_operator_forbidden"),
        ("python idle.py | cat", "shell_operator_forbidden"),
        ("env -S 'python idle.py'", "env_split_string_forbidden"),
        ("CUDA_VISIBLE_DEVICES=0 python idle.py", "cuda_visible_devices_override"),
        ("python -c 'print(1)'\necho 2", "multiline_idle_command"),
        ("python 'unterminated", "invalid_idle_command_quoting"),
        ("", "empty_idle_command"),
    ],
)
def test_invalid_idle_command_rejected_without_writing_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    bad_command: str,
    expected_code: str,
) -> None:
    paths = _make_paths(monkeypatch, tmp_path, f"invalid-cmd-{expected_code}")
    store = MachineConfigStore(paths)
    _init_daemon_config(store, mode="daemon")

    with pytest.raises(MachineConfigError) as exc_info:
        store.set_idle_job_config(enabled=True, command=bad_command, gpu_ids=(0,))
    assert exc_info.value.code == expected_code
    assert not paths.idle_job_config_file.exists()


def test_set_idle_job_config_rejects_mixed_object_and_overrides(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths = _make_paths(monkeypatch, tmp_path, "mixed-args")
    store = MachineConfigStore(paths)
    with pytest.raises(MachineConfigError) as exc_info:
        store.set_idle_job_config(_sample_idle_config(), enabled=False)
    assert exc_info.value.code == "invalid_idle_job_config"
    assert not paths.idle_job_config_file.exists()


# ---------------------------------------------------------------------------
# 4. Corrupt idle-job/config.json fails closed for set_agent_mode("on_demand")
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case",
    [
        "malformed_json",
        "partial_schema_missing_keys",
        "wrong_schema_version",
        "unknown_key",
        "invalid_command",
        "oversize",
        "symlink",
    ],
)
def test_corrupt_idle_job_config_fails_closed_on_agent_mode_on_demand(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    case: str,
) -> None:
    paths = _make_paths(monkeypatch, tmp_path, f"corrupt-{case}")
    store = MachineConfigStore(paths)
    _init_daemon_config(store, mode="daemon")
    paths.idle_job_dir.mkdir(parents=True, exist_ok=True)

    if case == "malformed_json":
        paths.idle_job_config_file.write_text("{not valid json", encoding="utf-8")
    elif case == "partial_schema_missing_keys":
        paths.idle_job_config_file.write_text(json.dumps({"schema_version": 2, "enabled": False}), encoding="utf-8")
    elif case == "wrong_schema_version":
        payload = _sample_idle_config(enabled=False).to_dict()
        payload["schema_version"] = 1
        paths.idle_job_config_file.write_text(json.dumps(payload), encoding="utf-8")
    elif case == "unknown_key":
        payload = _sample_idle_config(enabled=False).to_dict()
        payload["extra"] = True
        paths.idle_job_config_file.write_text(json.dumps(payload), encoding="utf-8")
    elif case == "invalid_command":
        payload = _sample_idle_config(enabled=False).to_dict()
        payload["command"] = "python a.py; echo b"
        paths.idle_job_config_file.write_text(json.dumps(payload), encoding="utf-8")
    elif case == "oversize":
        paths.idle_job_config_file.write_bytes(b"{" + b" " * IDLE_CONFIG_MAX_BYTES + b"}")
    elif case == "symlink":
        target = tmp_path / "ext_idle_cfg.json"
        target.write_text(json.dumps(_sample_idle_config(enabled=False).to_dict()), encoding="utf-8")
        os.symlink(target, paths.idle_job_config_file)

    with pytest.raises(MachineConfigError):
        store.set_agent_mode("on_demand", now_iso=LATER)

    with pytest.raises(MachineConfigError):
        store.save_config(
            AgentConfig(
                schema_version=2,
                revision=Revision(2),
                machine_name=NODE_A,
                agent_mode="on_demand",
                updated_at=LATER,
            )
        )


# ---------------------------------------------------------------------------
# 5. expected_revision CAS check & BusyLockYield when config.lock is held
# ---------------------------------------------------------------------------


def test_set_idle_job_config_cas_and_busy_lock_yield(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths = _make_paths(monkeypatch, tmp_path, "idle-cas-busy")
    store = MachineConfigStore(paths)
    _init_daemon_config(store, mode="daemon")

    # Initial CAS expecting revision 1 when file does not exist (actual 0) fails.
    with pytest.raises(MachineConfigError) as missing_cas:
        store.set_idle_job_config(
            enabled=True,
            command="python idle.py",
            expected_revision=ExpectedRevision(Revision(1)),
        )
    assert missing_cas.value.reason == MachineReasonCode.CAS_CONFLICT.to_reason_ref()
    assert not paths.idle_job_config_file.exists()

    # Matching expected_revision=0 succeeds.
    created = store.set_idle_job_config(
        enabled=True,
        command="python idle.py",
        expected_revision=ExpectedRevision(Revision(0)),
    )
    assert isinstance(created, IdleJobConfig)
    assert created.revision == Revision(1)

    # Stale CAS fails without overwriting.
    with pytest.raises(MachineConfigError) as stale_cas:
        store.set_idle_job_config(
            enabled=False,
            expected_revision=ExpectedRevision(Revision(0)),
        )
    assert stale_cas.value.reason == MachineReasonCode.CAS_CONFLICT.to_reason_ref()
    assert store.load_idle_job_config_readonly() == created

    # Nonblocking call yields BusyLockYield when config.lock is held.
    _, release, thread = _hold_flock_in_background(paths.config_lock)
    try:
        busy = store.set_idle_job_config(enabled=False, blocking=False)
        assert isinstance(busy, BusyLockYield)
        assert busy.lock_name == "config"
    finally:
        release.set()
        thread.join(timeout=2.0)

    # Invalid now_iso rejected.
    with pytest.raises(MachineConfigError) as ts_exc:
        store.set_idle_job_config(enabled=False, now_iso="not-a-timestamp")
    assert ts_exc.value.code == "invalid_config_timestamp"


# ---------------------------------------------------------------------------
# 6. machine.__all__ completeness, zero private exports, and DAG hygiene
# ---------------------------------------------------------------------------


def test_machine_facade_completeness_and_all_14_modules_clean() -> None:
    expected_modules = (
        "errors",
        "paths",
        "identity",
        "lifecycle",
        "registry",
        "responsibilities",
        "idle_config",
        "config",
        "gpu_policy",
        "capacity",
        "external_vram",
        "recovery",
        "replacement",
    )
    facade_all = machine.__all__
    assert len(facade_all) == len(set(facade_all))
    assert not [name for name in facade_all if name.startswith("_")]

    for mod_name in expected_modules:
        mod = importlib.import_module(f"qqtools.plugins.qexp.machine.{mod_name}")
        for symbol in mod.__all__:
            assert symbol in facade_all, f"{mod_name}.{symbol} missing from machine.__all__"
            assert getattr(machine, symbol) == getattr(mod, symbol)

    for required in (
        GpuPolicyStore,
        ExternalVramObserver,
        RecoveryStore,
        IdentityReplacementStore,
        diagnose_machine_identity,
        IdleJobConfig,
        CapacityLedger,
        AgentLifecycleStore,
        ProjectRegistry,
        MachineConfigStore,
        MachineIdentity,
        MachinePaths,
    ):
        assert required.__name__ in facade_all
        assert getattr(machine, required.__name__) is required


def test_machine_config_dag_and_banned_apis() -> None:
    config_path = Path(machine.__file__).parent / "config.py"
    source = config_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    forbidden_rel_imports = {"capacity", "gpu_policy", "external_vram", "recovery", "replacement"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module in forbidden_rel_imports:
            raise AssertionError(f"Forbidden import from .{node.module} in machine/config.py")
        if isinstance(node, ast.ImportFrom) and node.module and "qqtools.plugins.qexp." in node.module:
            raise AssertionError(f"Forbidden legacy import {node.module} in machine/config.py")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if (
                node.func.attr in {"loads", "dumps"}
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "json"
            ):
                raise AssertionError(f"Forbidden bare json.{node.func.attr} in machine/config.py")
            if node.func.attr == "flock" and isinstance(node.func.value, ast.Name) and node.func.value.id == "fcntl":
                raise AssertionError("Forbidden bare fcntl.flock in machine/config.py")
            if node.func.attr == "resolve" and isinstance(node.func.value, ast.Name) and node.func.value.id == "Path":
                raise AssertionError("Forbidden Path.resolve in machine/config.py")
