"""Per-(MachineRuntime, Project) local `@last` submission pointer."""

from __future__ import annotations

from pathlib import Path

from ..config_types import RootConfig
from ..runtime.locks import exclusive
from ..runtime.observation.projection import is_committed
from ..runtime.paths import task_path
from ..runtime.records import TASK_ID_PATTERN, utc_now
from ..runtime.store import atomic_replace, read_json
from ..runtime.tasks import load_task


class TargetUnavailableError(LookupError):
    """Raised when `@last` is unset, unreadable, or points to a missing Task."""

    def __init__(self, message: str, *, code: str = "target_unavailable") -> None:
        super().__init__(message)
        self.code = code


def _validate_project_id(project_id: str) -> str:
    if (
        not isinstance(project_id, str)
        or not project_id
        or "/" in project_id
        or "\\" in project_id
        or ".." in project_id
    ):
        raise ValueError("project_id is invalid.")
    return project_id


def pointer_path(runtime_root: Path, project_id: str) -> Path:
    """Return the local `@last` pointer file for one (MachineRuntime, Project) pair."""
    safe_pid = _validate_project_id(project_id)
    root = Path(runtime_root).expanduser().resolve()
    return root / "local" / "last-submitted" / f"{safe_pid}.json"


def _pointer_lock_path(runtime_root: Path, project_id: str) -> Path:
    safe_pid = _validate_project_id(project_id)
    root = Path(runtime_root).expanduser().resolve()
    return root / "locks" / f"last-submitted-{safe_pid}.lock"


def record_last_task(runtime_root: Path, project_id: str, task_id: str) -> str | None:
    """Serialize and atomically update the local `@last` pointer for one Project.

    Returns a non-empty warning string on I/O failure rather than failing a
    committed submission.
    """
    try:
        lock = _pointer_lock_path(runtime_root, project_id)
        path = pointer_path(runtime_root, project_id)
        lock.parent.mkdir(parents=True, exist_ok=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "project_id": project_id,
            "task_id": task_id,
            "updated_at": utc_now(),
        }
        with exclusive(lock):
            atomic_replace(path, payload)
    except (OSError, ValueError) as exc:
        return f"warning: failed to record local @last pointer for Task {task_id!r}: {exc}"
    return None


def read_last_task_id(runtime_root: Path, cfg: RootConfig, *, project_id: str) -> str:
    """Resolve local `@last` for the active Project, verifying the Task exists."""
    path = pointer_path(runtime_root, project_id)
    if not path.is_file():
        raise TargetUnavailableError("no local @last submission is recorded for this MachineRuntime and Project.")
    try:
        data = read_json(path)
    except (OSError, ValueError, TypeError) as exc:
        raise TargetUnavailableError(f"local @last pointer is unreadable: {exc}") from exc
    if not isinstance(data, dict) or data.get("project_id") != project_id:
        raise TargetUnavailableError("local @last pointer does not match the selected Project.")
    task_id = data.get("task_id")
    if not isinstance(task_id, str) or not task_id:
        raise TargetUnavailableError("local @last pointer has no Task ID.")
    if TASK_ID_PATTERN.fullmatch(task_id) is None:
        raise TargetUnavailableError("local @last pointer has an invalid Task ID.")
    target = task_path(cfg.shared_root, task_id)
    if target.is_symlink() or not target.is_file():
        raise TargetUnavailableError(
            f"local @last Task {task_id!r} no longer exists in this Project (it may have been cleaned)."
        )
    try:
        if not is_committed(cfg, load_task(cfg, task_id)):
            raise TargetUnavailableError("local @last Task is not committed.")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        raise TargetUnavailableError("local @last Task cannot be verified.") from exc
    return task_id


__all__ = [
    "TargetUnavailableError",
    "pointer_path",
    "read_last_task_id",
    "record_last_task",
]
