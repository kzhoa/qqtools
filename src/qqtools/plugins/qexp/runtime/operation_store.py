"""Type-specific active durable-operation storage."""

from __future__ import annotations

import stat
from pathlib import Path
from typing import Any, Iterator, Literal

from .directory_capture import read_directory_entry
from .paths import local_paths, shared_paths
from .records import TaskRecord
from .store import atomic_replace, read_json

ActiveOperationKind = Literal["availability", "group_control", "cleanup"]


def is_cleanup_blocked(task: TaskRecord) -> bool:
    return bool(task.control.get("cleanup_operation_id") or task.control.get("cleanup_state"))


def has_cleanup_operation(cfg: object, task_id: str) -> bool:
    return operation_exists(cfg, "cleanup", task_id)


def _active_key(kind: ActiveOperationKind) -> str:
    return f"{kind}_active"


def active_operation_path(
    cfg: object,
    kind: ActiveOperationKind,
    operation_key: str,
) -> Path:
    return shared_paths(cfg.shared_root)[_active_key(kind)] / f"{operation_key}.json"


def archived_operation_path(
    cfg: object,
    kind: ActiveOperationKind,
    operation_key: str,
) -> Path:
    return shared_paths(cfg.shared_root)[kind] / f"{operation_key}.json"


def locate_operation_path(
    cfg: object,
    kind: ActiveOperationKind,
    operation_key: str,
) -> Path:
    active = active_operation_path(cfg, kind, operation_key)
    return active if active.exists() else archived_operation_path(cfg, kind, operation_key)


def operation_exists(
    cfg: object,
    kind: ActiveOperationKind,
    operation_key: str,
) -> bool:
    return (
        active_operation_path(cfg, kind, operation_key).exists()
        or archived_operation_path(cfg, kind, operation_key).exists()
    )


def write_active_operation(
    cfg: object,
    kind: ActiveOperationKind,
    operation_key: str,
    value: dict,
    *,
    checkpoint: bool = False,
) -> Path:
    # Prepare the descriptor first so an interrupted write stays discoverable.
    from .maintenance_outbox import activate_work, prepare_work

    section = "availability_operation" if kind == "availability" else kind
    control = value.get(section, {}) if isinstance(value, dict) else {}
    operation_id = control.get("operation_id") if isinstance(control, dict) else None
    if not isinstance(operation_id, str) or not operation_id:
        operation_id = operation_key
    descriptor_kind = "group_cancel" if kind == "group_control" else kind
    if kind == "group_control" and isinstance(control, dict) and control.get("group_name"):
        from .group_control_coverage import prepare_control

        prepare_control(cfg.shared_root, control["group_name"], operation_id)
    descriptor = None
    if not _operation_is_terminal(kind, value):
        descriptor = prepare_work(
            cfg,
            kind=descriptor_kind,
            target_id=operation_id,
            work_generation=operation_id,
            phase="operation",
            cursor={"operation_key": operation_key},
        )
        if descriptor["state"] in {"completed", "intervention", "superseded"}:
            raise RuntimeError("terminal operation maintenance identity cannot be reopened.")
    path = active_operation_path(cfg, kind, operation_key)
    atomic_replace(path, value)
    stable = archived_operation_path(cfg, kind, operation_key)
    if not stable.exists() and not stable.is_symlink():
        try:
            stable.symlink_to(Path("active") / path.name)
        except FileExistsError:
            pass
    if descriptor is not None and (not checkpoint or descriptor["state"] == "prepared"):
        activate_work(cfg, descriptor)
    return path


def archive_operation(
    cfg: object,
    kind: ActiveOperationKind,
    operation_key: str,
    value: dict,
) -> Path:
    """Publish terminal history before removing the active truth path."""
    archived = archived_operation_path(cfg, kind, operation_key)
    section = "availability_operation" if kind == "availability" else kind
    control = value.get(section, {}) if isinstance(value, dict) else {}
    operation_id = control.get("operation_id") if isinstance(control, dict) else None
    if not isinstance(operation_id, str) or not operation_id:
        operation_id = operation_key
    descriptor_kind = "group_cancel" if kind == "group_control" else kind
    from .maintenance_outbox import prepare_work, retire_work

    terminal = _operation_is_terminal(kind, value)

    prepare_work(
        cfg,
        kind=descriptor_kind,
        target_id=operation_id,
        work_generation=operation_id,
        phase="operation",
        cursor={"operation_key": operation_key},
    )
    atomic_replace(archived, value)
    active_operation_path(cfg, kind, operation_key).unlink(missing_ok=True)
    retire_work(
        cfg,
        kind=descriptor_kind,
        target_id=operation_id,
        work_generation=operation_id,
        state="completed" if terminal else "intervention",
        proof={
            "source": "archived_operation",
            "operation_key": operation_key,
            "state": _operation_state(kind, value),
        },
    )
    if terminal and kind == "group_control" and control.get("group_name"):
        from .group_control_coverage import finish_control

        finish_control(cfg.shared_root, control["group_name"], operation_id)
    return archived


def iter_active_operation_paths(
    cfg: object,
    kind: ActiveOperationKind,
    *,
    limit: int = 64,
    cursor: dict[str, Any] | None = None,
    strict_active_files: bool = False,
) -> Iterator[Path]:
    """Stream a bounded page of active operations and checkpoint the directory cursor."""
    if type(limit) is not int or limit <= 0:
        raise ValueError("active operation limit must be a positive integer.")
    active = shared_paths(cfg.shared_root)[_active_key(kind)]
    if cursor is None:
        cursor_path = local_paths(cfg.runtime_root)["maintenance_cursors"] / f"{kind}.json"
        try:
            cursor_record = read_json(cursor_path).get("active_operation_cursor", {})
        except (FileNotFoundError, OSError, TypeError, ValueError):
            cursor_record = {}
    else:
        cursor_record = cursor
    if not isinstance(cursor_record, dict) or cursor_record.get("kind") not in {None, kind}:
        cursor_record = {}
    active_offset = cursor_record.get("active_offset", 0)
    cycle = cursor_record.get("cycle", 0)
    if type(active_offset) is not int or active_offset < 0:
        active_offset = 0
    if type(cycle) is not int or cycle < 0:
        cycle = 0

    def save_cursor() -> None:
        value = {
            "kind": kind,
            "active_offset": active_offset,
            "cycle": cycle,
        }
        if cursor is None:
            atomic_replace(cursor_path, {"active_operation_cursor": value})
        else:
            cursor.clear()
            cursor.update(value)

    for index in range(limit):
        if active.is_dir():
            name, next_offset = read_directory_entry(active, active_offset)
        else:
            name = None
        if name is None:
            restart = cursor is None and index == 0 and active_offset != 0
            active_offset = 0
            cycle += 1
            save_cursor()
            if restart:
                name, next_offset = read_directory_entry(active, 0) if active.is_dir() else (None, 0)
            if name is None:
                break

        active_offset = next_offset
        save_cursor()
        if not name.endswith(".json"):
            continue
        path = active / name
        if strict_active_files and not stat.S_ISREG(path.lstat().st_mode):
            raise ValueError("active operation must be a regular non-symlink file")
        if path.is_file():
            yield path


def _operation_state(kind: ActiveOperationKind, record: dict) -> object:
    key = "availability_operation" if kind == "availability" else kind
    value = record.get(key, {})
    return value.get("state") if isinstance(value, dict) else None


def _terminal_states(kind: ActiveOperationKind) -> frozenset[str]:
    if kind == "availability":
        return frozenset({"completed"})
    return frozenset({"completed"})


def _operation_is_terminal(kind: ActiveOperationKind, record: dict) -> bool:
    state = _operation_state(kind, record)
    if state in _terminal_states(kind):
        return True
    payload = record.get(kind, {})
    if not isinstance(payload, dict):
        return False
    if (
        kind == "group_control"
        and payload.get("operation_type") == "worker_remove"
        and state == "blocked"
        and payload.get("blocked_reason") == "legacy_worker_incarnation_unknown"
    ):
        return True
    if kind == "group_control" and record.get(kind, {}).get("operation_type") == "worker_remove_v2":
        return state == "superseded"
    return False
