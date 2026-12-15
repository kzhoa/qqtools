"""Retention checks using real machine-local instance evidence."""

import os
from pathlib import Path

import pytest

from qqtools.plugins.qexp.agent import idle_job_effects
from qqtools.plugins.qexp.agent.idle_job_process import current_boot_id, observe_idle_job_process
from qqtools.plugins.qexp.infrastructure.process import process_start_time_ticks
from qqtools.plugins.qexp.runtime.resources.idle_job import idle_job_guard, write_idle_job_ownership
from qqtools.plugins.qexp.runtime.store import atomic_replace

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]

RUNTIME_ID = "retention-runtime"
PREVIOUS_BOOT = "98765432-1000-4000-8000-765432100031"


def _terminal_instance(root: Path, number: int, *, boot_id: str = PREVIOUS_BOOT, runtime_id: str = RUNTIME_ID) -> Path:
    """Write a sealed launch failure with a timestamp ordered by number."""
    instance_id = f"{number:032x}"
    path = root / "idle-job" / "instances" / instance_id
    path.mkdir(parents=True)
    identity = {"version": 1, "runtime_id": runtime_id, "boot_id": boot_id, "instance_id": instance_id}
    intent = {
        **identity,
        "command": ["unused"],
        "working_directory": str(root),
        "gpu_ids": [],
        "stop_timeout_seconds": 0.2,
        "parent_pid": os.getpid(),
        "parent_start_ticks": 0,
    }
    terminal = {
        **identity,
        "returncode": None,
        "reason": "launch_failed",
        "exited_at": f"2025-01-01T00:00:{number:02}Z",
    }
    atomic_replace(path / "intent.json", {"idle_job_intent": intent})
    atomic_replace(path / "exit.json", {"idle_job_exit": terminal})
    return path


def _prune(root: Path) -> None:
    with idle_job_guard(root) as acquired:
        assert acquired
        idle_job_effects.prune_terminal_idle_job_instances(root, RUNTIME_ID)


def test_retains_newest_five_by_exit_time_across_boots(tmp_path):
    instances = {
        number: _terminal_instance(tmp_path, number, boot_id=current_boot_id() if number % 2 else PREVIOUS_BOOT)
        for number in (8, 3, 7, 2, 9, 4, 1, 6, 5)
    }

    _prune(tmp_path)

    assert {number for number, path in instances.items() if path.exists()} == {5, 6, 7, 8, 9}


def test_preserves_unsafe_and_unverified_instances(tmp_path):
    outside_root = tmp_path / "outside"
    outside = _terminal_instance(outside_root, 3)
    root = tmp_path / "machine"
    verified = [_terminal_instance(root, number) for number in range(10, 17)]
    missing_exit = _terminal_instance(root, 1)
    (missing_exit / "exit.json").unlink()
    corrupt = _terminal_instance(root, 2)
    (corrupt / "exit.json").write_text("{")
    symlink = verified[0].parent / outside.name
    symlink.symlink_to(outside, target_is_directory=True)
    unsafe_contents = _terminal_instance(root, 4)
    (unsafe_contents / "command.log").symlink_to(outside / "intent.json")
    nested = _terminal_instance(root, 5)
    (nested / "unexpected").mkdir()
    foreign = _terminal_instance(root, 6, runtime_id="foreign-runtime")
    boot_id = current_boot_id()
    live = _terminal_instance(root, 7, boot_id=boot_id)
    pid = os.getpid()
    ticks = process_start_time_ticks(pid)
    assert ticks is not None
    atomic_replace(
        live / "supervisor.json",
        {
            "idle_job_supervisor": {
                "version": 1,
                "runtime_id": RUNTIME_ID,
                "boot_id": boot_id,
                "instance_id": live.name,
                "pid": pid,
                "start_time_ticks": ticks,
            }
        },
    )
    assert observe_idle_job_process(live).presence == "present"

    _prune(root)

    assert not any(path.exists() for path in verified[:2])
    assert all(path.is_dir() for path in verified[2:])
    assert all(path.is_dir() for path in (missing_exit, corrupt, nested, unsafe_contents, foreign, live))
    assert symlink.is_symlink() and (outside / "intent.json").is_file()
    assert (unsafe_contents / "command.log").is_symlink()


@pytest.mark.parametrize("symlink_level", ["idle-job", "instances"])
def test_preserves_history_behind_a_symlinked_parent(tmp_path, symlink_level):
    outside = tmp_path / "outside"
    verified = [_terminal_instance(outside, number) for number in range(1, 8)]
    root = tmp_path / "machine"
    idle_root = root / "idle-job"
    root.mkdir()
    if symlink_level == "idle-job":
        idle_root.symlink_to(outside / "idle-job", target_is_directory=True)
    else:
        idle_root.mkdir()
        (idle_root / "instances").symlink_to(verified[0].parent, target_is_directory=True)

    _prune(root)

    assert all(path.is_dir() for path in verified)


def test_defers_pruning_until_durable_ownership_is_released(tmp_path):
    boot_id = current_boot_id()
    owned = _terminal_instance(tmp_path, 1, boot_id=boot_id)
    verified = [_terminal_instance(tmp_path, number) for number in range(2, 8)]
    with idle_job_guard(tmp_path) as acquired:
        assert acquired
        write_idle_job_ownership(
            tmp_path,
            {
                "version": 2,
                "runtime_id": RUNTIME_ID,
                "boot_id": boot_id,
                "instance_id": owned.name,
                "phase": "stopping",
                "config_revision": 1,
                "gpu_ids": [],
                "parent_pid": os.getpid(),
                "parent_start_ticks": 0,
                "created_at": "2025-01-01T00:00:01Z",
            },
        )

    _prune(tmp_path)

    assert all(path.is_dir() for path in (owned, *verified))


def test_failed_deletion_preserves_that_instance_and_continues(tmp_path, monkeypatch):
    oldest, second, *newest = [_terminal_instance(tmp_path, number) for number in range(1, 8)]
    original_rmtree = idle_job_effects.shutil.rmtree
    attempted = []

    def fail_oldest(path):
        attempted.append(path)
        if path == oldest:
            raise PermissionError("injected deletion failure")
        original_rmtree(path)

    with monkeypatch.context() as scoped:
        scoped.setattr(idle_job_effects.shutil, "rmtree", fail_oldest)
        _prune(tmp_path)

    assert attempted == [oldest, second]
    assert oldest.is_dir()
    assert not second.exists()
    assert all(path.is_dir() for path in newest)
