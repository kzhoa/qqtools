"""Bounded recording of Group-scoped Task authority changes."""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from typing import Any, Callable, Iterator

from ...config_types import RootConfig
from ..group_activity import record_group_task_activity
from ..group_namespace import is_group_authority_isolated
from ..paths import attempt_path
from ..records import AttemptRecord, TaskRecord
from ..tasks import load_task
from .discovery import publish_group_locator_for_transition
from .rechecks import GroupRechecks


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _task_digest(task: TaskRecord) -> str:
    return _sha256(_canonical_json(task.to_dict()))


def _read_attempt(
    cfg: RootConfig,
    task: TaskRecord,
    attempt_number: int | None,
) -> tuple[AttemptRecord | None, str | None]:
    """Read one Attempt and hash its exact persisted JSON bytes."""
    if attempt_number is None:
        return None, None
    if type(attempt_number) is not int or attempt_number < 1:
        raise ValueError("attempt number must be a positive integer or null")
    path = attempt_path(cfg.shared_root, task.task_id, attempt_number)
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return None, None
    value = json.loads(raw.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Attempt record must contain a JSON object")
    return AttemptRecord.from_dict_for_task(value, task=task), _sha256(raw)


def _current_attempt_number(task: TaskRecord) -> int | None:
    value = task.attempt_control.get("current_attempt_number")
    if value is None:
        return None
    if type(value) is not int or value < 1:
        raise ValueError("Task current_attempt_number must be a positive integer or null")
    return value


def _before_evidence(
    cfg: RootConfig,
    persisted_task: TaskRecord,
    details: dict[str, Any],
) -> dict[str, Any]:
    attempt_number = _current_attempt_number(persisted_task)
    _attempt, attempt_digest = _read_attempt(cfg, persisted_task, attempt_number)
    return {
        "task_before": _task_digest(persisted_task),
        "attempt_before": attempt_digest,
        "task_revision_before": persisted_task.meta["revision"],
        "ready_generation_before": persisted_task.ready_generation,
        "attempt_number": attempt_number,
        "details": dict(details),
    }


def _invalidate_after_io_error(journal: GroupRechecks, mutation_fence: Callable[[], None] | None = None) -> None:
    """Invalidate a partially published ticket, allowing its original error."""
    journal.invalidate(before_write=mutation_fence)


@contextmanager
def record_task_change(
    cfg: RootConfig,
    task: TaskRecord,
    owner: str,
    *,
    details: dict[str, Any] | None = None,
    mutation_fence: Callable[[], None] | None = None,
) -> Iterator[None]:
    """Record one Group Task change before the caller applies its authority effect.

    The caller must hold the schema, Group, and Task locks for the entire
    context.  The passed Task is used only for event identity; evidence comes
    from a fresh persisted Task read.
    """
    if task.group_name is None:
        yield
        return
    persisted_task = load_task(cfg, task.task_id)
    cleanup_id = (details or {}).get("cleanup_operation_id") if owner == "cleanup" else None
    with (
        record_group_task_activity(cfg, persisted_task, cleanup_id=cleanup_id, mutation_fence=mutation_fence),
        _record_group_recheck(cfg, persisted_task, owner, details=details, mutation_fence=mutation_fence),
    ):
        yield


@contextmanager
def _record_group_recheck(
    cfg: RootConfig,
    task: TaskRecord,
    owner: str,
    *,
    details: dict[str, Any] | None,
    mutation_fence: Callable[[], None] | None,
) -> Iterator[None]:
    if task.group_name is None or not is_group_authority_isolated(cfg.shared_root):
        yield
        return

    publish_group_locator_for_transition(
        cfg,
        task.group_name,
        "control",
        "task_change",
        before_write=mutation_fence,
    )

    journal = GroupRechecks(cfg.shared_root, task.group_name)
    if journal.snapshot() is None:
        yield
        return

    # The recheck ticket becomes eligible for metadata reclamation once its
    # settlement closes; publish maintenance work before beginning that ticket.
    publish_group_locator_for_transition(
        cfg,
        task.group_name,
        "maintenance",
        "metadata_cleanup",
        before_write=mutation_fence,
    )

    evidence = _before_evidence(cfg, task, {} if details is None else details)
    try:
        ticket = journal.begin(
            task.task_id,
            task.submission_operation_id,
            task.group_membership_sequence,
            owner,
            evidence,
            before_write=mutation_fence,
        )
    except OSError:
        _invalidate_after_io_error(journal, mutation_fence)
        ticket = None

    if ticket is None:
        yield
        return

    try:
        yield
    except BaseException:
        raise
    try:
        journal.resolve(ticket, before_write=mutation_fence)
    except OSError:
        _invalidate_after_io_error(journal, mutation_fence)
        return
