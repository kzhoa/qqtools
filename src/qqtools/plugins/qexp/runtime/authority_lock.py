"""Shared authority lock order without scheduler dependencies."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager

from ..config_types import RootConfig
from .dependencies import dependency_locks, resolve_dependency_lock_set
from .locks import gather_slot_locks, schema_writer_lock, sorted_group_task_locks
from .records import TaskRecord
from .tasks import load_task


@contextmanager
def authority_locks(
    cfg: RootConfig,
    task: TaskRecord,
    *,
    extra_task_ids: Iterable[str] = (),
    extra_group_names: Iterable[str] = (),
    gather_machines: Iterable[str] = (),
) -> Iterator[None]:
    """Acquire the only permitted shared authority order."""
    extra_tasks = tuple(t for t in extra_task_ids if t)
    extra_groups = tuple(g for g in extra_group_names if g)
    machines = tuple(m for m in gather_machines if m)
    with schema_writer_lock(cfg, require_narrow=True):
        if not extra_tasks and not extra_groups:
            with dependency_locks(cfg, task):
                if machines:
                    with gather_slot_locks(cfg.shared_root, machines):
                        yield
                else:
                    yield
        else:
            groups, task_ids = resolve_dependency_lock_set(cfg, task)
            merged_groups = sorted({*groups, *extra_groups})
            merged_tasks = sorted({*task_ids, *extra_tasks})
            with sorted_group_task_locks(cfg.shared_root, merged_groups, merged_tasks):
                reread = load_task(cfg, task.task_id)
                if reread.depends_on_task_ids != task.depends_on_task_ids:
                    raise RuntimeError("Task dependency identity changed while dependency locks were acquired.")
                if machines:
                    with gather_slot_locks(cfg.shared_root, machines):
                        yield
                else:
                    yield
