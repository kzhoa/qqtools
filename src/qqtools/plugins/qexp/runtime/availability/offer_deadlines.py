"""Durable offer-deadline projection maintenance."""

from __future__ import annotations

import errno
import os
import stat
from contextlib import ExitStack, nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ...config_types import RootConfig
from ..directory_capture import read_directory_entry
from ..locks import task_lock
from ..paths import shared_paths, task_path
from ..project_activation import project_activation_transaction
from ..records import TaskRecord, validate_identifier
from ..store import atomic_replace, check_mutation_fence, iter_json, read_json, read_json_limited
from .offer_deadline_scan import iter_due_deadline_paths as iter_due_deadline_paths

_MAX_REBUILD_TASK_BYTES = 1_048_576


def _deadline_index_path(cfg: RootConfig, task_id: str) -> Path:
    return shared_paths(cfg.shared_root)["offer_deadlines"] / f"{task_id}.json"


def _deadline_bucket(value: str) -> str:
    deadline = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return deadline.astimezone(timezone.utc).strftime("%Y%m%d%H")


def earliest_active_offer_deadline(cfg: RootConfig) -> str | None:
    """Return a conservative UTC lower bound for the earliest active offer deadline, or None if empty."""
    active_root = shared_paths(cfg.shared_root)["offer_deadlines_active"]
    if not active_root.is_dir():
        return None
    earliest_bucket: str | None = None
    try:
        with os.scandir(active_root) as machines:
            for machine_entry in machines:
                if not machine_entry.is_dir(follow_symlinks=False):
                    continue
                with os.scandir(machine_entry.path) as buckets:
                    for bucket_entry in buckets:
                        name = bucket_entry.name
                        if len(name) != 10 or not name.isdigit() or not bucket_entry.is_dir(follow_symlinks=False):
                            continue
                        with os.scandir(bucket_entry.path) as entries:
                            if any(
                                item.name.endswith(".json") and item.is_file(follow_symlinks=False) for item in entries
                            ):
                                if earliest_bucket is None or name < earliest_bucket:
                                    earliest_bucket = name
    except FileNotFoundError:
        return None
    if earliest_bucket is None:
        return None
    parsed = datetime.strptime(earliest_bucket, "%Y%m%d%H").replace(tzinfo=timezone.utc)
    return parsed.isoformat().replace("+00:00", "Z")


def task_should_have_deadline_index(task: TaskRecord) -> bool:
    """Return whether a Task should be indexed under offer-deadlines."""
    return bool(
        task.state.get("projection") == "queued"
        and task.placement_runtime.get("queue_scope") == "home"
        and task.placement_policy.get("sharing_mode") == "spillover"
        and task.placement_runtime.get("offer_eligible_at")
        and task.placement_runtime.get("offer_clock_evidence")
    )


def _active_deadline_path(cfg: RootConfig, task: TaskRecord) -> Path:
    bucket = _deadline_bucket(task.placement_runtime["offer_eligible_at"])
    return (
        shared_paths(cfg.shared_root)["offer_deadlines_active"]
        / task.placement_policy["home_machine"]
        / bucket
        / f"{task.task_id}.json"
    )


def is_expected_active_deadline_path(cfg: RootConfig, task: TaskRecord, active_path: Path) -> bool:
    """Return whether ``active_path`` is the current active deadline entry for ``task``."""
    return task_should_have_deadline_index(task) and active_path == _active_deadline_path(cfg, task)


def _sync_directory_fd(descriptor: int, _path: Path) -> None:
    os.fsync(descriptor)


def _sync_directory(path: Path) -> None:
    check_mutation_fence(path)
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        check_mutation_fence(path)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _sync_directory_chain(directory: Path, root: Path) -> None:
    directory.relative_to(root)
    current = directory
    while True:
        _sync_directory(current)
        if current == root:
            return
        current = current.parent


def _unlink_deadline_record(cfg: RootConfig, stable: Path) -> None:
    """Remove the locator and its matching active record using pinned directories."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW
    with ExitStack() as stack:

        def open_directory(name: str | Path, parent: int | None = None) -> int:
            fd = os.open(name, flags, dir_fd=parent)
            stack.callback(os.close, fd)
            return fd

        directory = open_directory(cfg.shared_root)
        for part in stable.parent.relative_to(cfg.shared_root).parts:
            directory = open_directory(part, directory)
        try:
            mode = os.stat(stable.name, dir_fd=directory, follow_symlinks=False).st_mode
        except FileNotFoundError:
            return
        if stat.S_ISLNK(mode):
            relative = Path(os.readlink(stable.name, dir_fd=directory))
            if (
                len(relative.parts) != 4
                or relative.parts[0] != "active"
                or ".." in relative.parts
                or relative.name != stable.name
            ):
                raise ValueError("deadline locator does not identify its matching active record")
            target = stable.parent / relative
            try:
                active = open_directory("active", directory)
                home = open_directory(relative.parts[1], active)
                bucket = open_directory(relative.parts[2], home)
                check_mutation_fence(target)
                os.unlink(stable.name, dir_fd=bucket)
            except FileNotFoundError:
                pass
            else:
                check_mutation_fence(target.parent)
                _sync_directory_fd(bucket, target.parent)
                for path, parent in ((target.parent, home), (target.parent.parent, active)):
                    check_mutation_fence(path)
                    try:
                        os.rmdir(path.name, dir_fd=parent)
                    except OSError as exc:
                        if exc.errno not in {errno.ENOENT, errno.ENOTEMPTY, errno.EEXIST}:
                            raise
                    _sync_directory_fd(parent, path.parent)
        elif not stat.S_ISREG(mode):
            raise ValueError("invalid deadline locator")
        check_mutation_fence(stable)
        os.unlink(stable.name, dir_fd=directory)
        _sync_directory_chain(stable.parent, cfg.shared_root)


def remove_deadline_index(cfg: RootConfig, task_id: str, *, _publish_activation: bool = True) -> None:
    validate_identifier(task_id, "deadline index task_id")
    if task_id in {".", ".."}:
        raise ValueError("deadline index task_id must be a safe path component.")
    stable = _deadline_index_path(cfg, task_id)
    if stable.exists() or stable.is_symlink():
        descriptor = None
        if _publish_activation:
            from ..maintenance_outbox import activate_work, prepare_target_work, retire_work, update_work

            descriptor = prepare_target_work(
                cfg,
                kind="deadline_index",
                target_id=task_id,
                phase="remove",
            )
        activation = (
            project_activation_transaction(cfg, "offer_deadline_update") if _publish_activation else nullcontext()
        )
        with activation:
            if descriptor is not None:
                descriptor = update_work(
                    cfg,
                    kind="deadline_index",
                    target_id=task_id,
                    work_generation=descriptor["identity"]["work_generation"],
                    state="prepared",
                    cursor={"activation_mode": "business"},
                    publish_activation=False,
                )
            _unlink_deadline_record(cfg, stable)
        if descriptor is not None:
            handoff = activate_work(cfg, descriptor, publish_activation=False)
            retire_work(
                cfg,
                kind="deadline_index",
                target_id=task_id,
                work_generation=handoff["identity"]["work_generation"],
                proof={"source": "deadline_index_removed", "task_id": task_id},
            )


def _parse_active_deadline_path(cfg: RootConfig, active_path: Path) -> tuple[Path, str]:
    active_root = shared_paths(cfg.shared_root)["offer_deadlines_active"]
    try:
        relative = active_path.relative_to(active_root)
    except ValueError as exc:
        raise ValueError("active deadline path must stay under offer_deadlines_active") from exc
    if len(relative.parts) != 3 or ".." in relative.parts or not relative.name.endswith(".json"):
        raise ValueError("active deadline path does not identify a valid active record")
    task_id = validate_identifier(active_path.stem, "deadline index task_id")
    if task_id in {".", ".."}:
        raise ValueError("deadline index task_id must be a safe path component.")
    return relative, task_id


def _flat_locator_targets(cfg: RootConfig, task_id: str, active_path: Path) -> bool:
    """Return whether the flat deadline locator currently references ``active_path``."""
    stable = _deadline_index_path(cfg, task_id)
    try:
        mode = os.lstat(stable).st_mode
    except FileNotFoundError:
        return False
    if not stat.S_ISLNK(mode):
        return False
    relative = Path(os.readlink(stable))
    if (
        len(relative.parts) != 4
        or relative.parts[0] != "active"
        or ".." in relative.parts
        or relative.name != stable.name
    ):
        return False
    return (stable.parent / relative) == active_path


def _unlink_active_deadline_path(cfg: RootConfig, active_path: Path) -> bool:
    """Remove one orphaned active deadline record using pinned directories."""
    active_root = shared_paths(cfg.shared_root)["offer_deadlines_active"]
    relative, _ = _parse_active_deadline_path(cfg, active_path)
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW
    with ExitStack() as stack:

        def open_directory(name: str | Path, parent: int | None = None) -> int:
            fd = os.open(name, flags, dir_fd=parent)
            stack.callback(os.close, fd)
            return fd

        try:
            directory = open_directory(cfg.shared_root)
            for part in active_root.relative_to(cfg.shared_root).parts:
                directory = open_directory(part, directory)
            home = open_directory(relative.parts[0], directory)
            bucket = open_directory(relative.parts[1], home)
            mode = os.stat(relative.name, dir_fd=bucket, follow_symlinks=False).st_mode
        except FileNotFoundError:
            return False
        if not stat.S_ISREG(mode):
            raise ValueError("invalid active deadline record")
        check_mutation_fence(active_path)
        try:
            os.unlink(relative.name, dir_fd=bucket)
        except FileNotFoundError:
            return False
        check_mutation_fence(active_path.parent)
        _sync_directory_fd(bucket, active_path.parent)
        for path, parent in ((active_path.parent, home), (active_path.parent.parent, directory)):
            check_mutation_fence(path)
            try:
                os.rmdir(path.name, dir_fd=parent)
            except OSError as exc:
                if exc.errno not in {errno.ENOENT, errno.ENOTEMPTY, errno.EEXIST}:
                    raise
            _sync_directory_fd(parent, path.parent)
        return True


def _remove_orphan_active_deadline_locked(cfg: RootConfig, task_id: str, active_path: Path) -> bool:
    """Unlink ``active_path`` under ``task_lock`` only if unreferenced by the flat locator."""
    if not active_path.exists() and not active_path.is_symlink():
        return False
    with project_activation_transaction(cfg, "offer_deadline_update"):
        if _flat_locator_targets(cfg, task_id, active_path):
            return False
        return _unlink_active_deadline_path(cfg, active_path)


def remove_orphan_active_deadline(cfg: RootConfig, active_path: Path) -> bool:
    """Serialize under ``task_lock`` and remove ``active_path`` only if obsolete and unreferenced."""
    _, task_id = _parse_active_deadline_path(cfg, active_path)
    with task_lock(cfg.shared_root, task_id):
        try:
            task = TaskRecord.from_dict(read_json(task_path(cfg.shared_root, task_id)))
        except FileNotFoundError:
            return _remove_orphan_active_deadline_locked(cfg, task_id, active_path)
        if is_expected_active_deadline_path(cfg, task, active_path):
            return False
        return _remove_orphan_active_deadline_locked(cfg, task_id, active_path)


def reconcile_active_deadline_entry(cfg: RootConfig, active_path: Path) -> TaskRecord | None:
    """Reconcile one scanned active deadline entry atomically under ``task_lock``."""
    _, task_id = _parse_active_deadline_path(cfg, active_path)
    with task_lock(cfg.shared_root, task_id):
        try:
            task = TaskRecord.from_dict(read_json(task_path(cfg.shared_root, task_id)))
        except FileNotFoundError:
            remove_deadline_index(cfg, task_id)
            _remove_orphan_active_deadline_locked(cfg, task_id, active_path)
            return None
        sync_deadline_index(cfg, task)
        if not is_expected_active_deadline_path(cfg, task, active_path):
            _remove_orphan_active_deadline_locked(cfg, task_id, active_path)
        return task


def sync_deadline_index(cfg: RootConfig, task: TaskRecord) -> None:
    path = _deadline_index_path(cfg, task.task_id)
    if task_should_have_deadline_index(task):
        desired = {
            "offer_deadline": {
                "task_id": task.task_id,
                "group_name": task.group_name,
                "home_machine": task.placement_policy["home_machine"],
                "offer_eligible_at": task.placement_runtime["offer_eligible_at"],
                "operation_id": task.placement_runtime.get("availability_operation_id"),
                "updated_at": task.meta["updated_at"],
            }
        }
        active = _active_deadline_path(cfg, task)
        if path.exists():
            try:
                if read_json(path) == desired:
                    return
            except (KeyError, TypeError, ValueError):
                pass
        from ..maintenance_outbox import activate_work, prepare_target_work, retire_work, update_work

        descriptor = prepare_target_work(
            cfg,
            kind="deadline_index",
            target_id=task.task_id,
            phase="sync",
        )
        with project_activation_transaction(cfg, "offer_deadline_update"):
            descriptor = update_work(
                cfg,
                kind="deadline_index",
                target_id=task.task_id,
                work_generation=descriptor["identity"]["work_generation"],
                state="prepared",
                cursor={"activation_mode": "business"},
                publish_activation=False,
            )
            remove_deadline_index(cfg, task.task_id, _publish_activation=False)
            atomic_replace(active, desired)
            try:
                check_mutation_fence(path)
                path.symlink_to(active.relative_to(path.parent))
            except FileExistsError:
                pass
            _sync_directory_chain(active.parent, cfg.shared_root)
            _sync_directory_chain(path.parent, cfg.shared_root)
        handoff = activate_work(cfg, descriptor, publish_activation=False)
        retire_work(
            cfg,
            kind="deadline_index",
            target_id=task.task_id,
            work_generation=handoff["identity"]["work_generation"],
            proof={"source": "deadline_index_synced", "task_id": task.task_id},
        )
        return
    if path.exists() or path.is_symlink():
        from ..maintenance_outbox import activate_work, prepare_target_work, retire_work

        descriptor = prepare_target_work(
            cfg,
            kind="deadline_index",
            target_id=task.task_id,
            phase="remove",
        )
        remove_deadline_index(cfg, task.task_id, _publish_activation=False)
        handoff = activate_work(cfg, descriptor)
        retire_work(
            cfg,
            kind="deadline_index",
            target_id=task.task_id,
            work_generation=handoff["identity"]["work_generation"],
            proof={"source": "deadline_index_removed", "task_id": task.task_id},
        )


def reconcile_deadline_index(cfg: RootConfig, task_id: str, *, blocking: bool = True) -> tuple[bool, bool]:
    """Synchronize one deadline index from Task truth under its authority lock."""
    validate_identifier(task_id, "deadline index task_id")
    if task_id in {".", ".."}:
        raise ValueError("deadline index task_id must be a safe path component.")
    with task_lock(cfg.shared_root, task_id, blocking=blocking) as has_task_lock:
        if not has_task_lock:
            return False, False
        stable = _deadline_index_path(cfg, task_id)
        before = stable.exists() or stable.is_symlink()
        try:
            task = TaskRecord.from_dict(
                read_json_limited(
                    task_path(cfg.shared_root, task_id),
                    max_bytes=_MAX_REBUILD_TASK_BYTES,
                    record_type="deadline_rebuild_task",
                )
            )
        except FileNotFoundError:
            remove_deadline_index(cfg, task_id)
        else:
            if task.task_id != task_id:
                raise ValueError("deadline rebuild Task identity does not match its filename.")
            sync_deadline_index(cfg, task)
        after = stable.exists() or stable.is_symlink()
        return True, before != after or after


def rebuild_deadline_indexes(cfg: RootConfig) -> int:
    rebuilt = 0
    indexed: set[str] = set()
    for task_file in iter_json(shared_paths(cfg.shared_root)["tasks"]):
        task_id = validate_identifier(task_file.stem, "deadline rebuild task_id")
        indexed.add(task_id)
        _, changed = reconcile_deadline_index(cfg, task_id)
        rebuilt += int(changed)
    paths = shared_paths(cfg.shared_root)
    for index_file in paths["offer_deadlines"].glob("*.json"):
        if index_file == paths["offer_deadlines_migration"] or index_file.stem in indexed:
            continue
        if index_file.is_symlink() or index_file.is_file():
            _, changed = reconcile_deadline_index(cfg, index_file.stem)
            rebuilt += int(changed)
    return rebuilt


def advance_deadline_index_rebuild_step(
    cfg: RootConfig,
    *,
    cursor: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Advance one Task or flat-index entry in a resumable full rebuild."""
    current = {"side": "tasks", "offset": 0} if cursor is None else dict(cursor)
    if (
        set(current) != {"side", "offset"}
        or current.get("side") not in {"tasks", "indexes", "complete"}
        or type(current.get("offset")) is not int
        or current["offset"] < 0
    ):
        raise ValueError("deadline-index rebuild cursor is invalid.")
    if current["side"] == "complete":
        return {"state": "completed", "cursor": current, "processed": 0, "rebuilt": 0}

    paths = shared_paths(cfg.shared_root)
    source_name = "tasks" if current["side"] == "tasks" else "offer_deadlines"
    source = paths[source_name]
    name, next_offset = read_directory_entry(source, current["offset"])
    if name is None:
        if current["side"] == "tasks":
            return {
                "state": "building",
                "cursor": {"side": "indexes", "offset": 0},
                "processed": 0,
                "rebuilt": 0,
                "transitioned": True,
            }
        return {
            "state": "completed",
            "cursor": {"side": "complete", "offset": 0},
            "processed": 0,
            "rebuilt": 0,
            "transitioned": True,
        }

    next_cursor = {"side": current["side"], "offset": next_offset}
    if current["side"] == "tasks":
        if not name.endswith(".json"):
            return {"state": "building", "cursor": next_cursor, "processed": 0, "rebuilt": 0, "examined": True}
        task_id = validate_identifier(Path(name).stem, "deadline rebuild task_id")
        acquired, changed = reconcile_deadline_index(cfg, task_id, blocking=False)
        if not acquired:
            return {"state": "waiting", "cursor": current, "processed": 0, "rebuilt": 0, "task_id": task_id}
        return {
            "state": "building",
            "cursor": next_cursor,
            "processed": 1,
            "rebuilt": int(changed),
            "task_id": task_id,
        }

    if name == "layout-v1.json" or not name.endswith(".json"):
        return {"state": "building", "cursor": next_cursor, "processed": 0, "rebuilt": 0, "examined": True}
    index_path = source / name
    if index_path.is_dir():
        return {"state": "building", "cursor": next_cursor, "processed": 0, "rebuilt": 0, "examined": True}
    task_id = validate_identifier(index_path.stem, "deadline rebuild task_id")
    acquired, changed = reconcile_deadline_index(cfg, task_id, blocking=False)
    if not acquired:
        return {"state": "waiting", "cursor": current, "processed": 0, "rebuilt": 0, "task_id": task_id}
    return {
        "state": "building",
        "cursor": next_cursor,
        "processed": 1,
        "rebuilt": int(changed),
        "task_id": task_id,
    }
