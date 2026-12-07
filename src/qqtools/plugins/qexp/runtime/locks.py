"""Short-lived filesystem locks with the schema-defined lock order."""

from __future__ import annotations

import errno
import fcntl
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Iterable, Iterator

from .paths import lock_path, shared_paths
from .store import read_json
from .work_budget import diagnostic_span

GROUP_READY_MEMBERS_CAPABILITY = "group-ready-members-v1"
_schema_writer_roots: ContextVar[frozenset[Path]] = ContextVar("qexp_schema_writer_roots", default=frozenset())


def is_schema_narrow_protocol_active(cfg: object) -> bool:
    """Return whether the root selected the group-member narrow writer protocol."""
    schema_path = shared_paths(cfg.shared_root)["schema"] / "version.json"
    state_path = shared_paths(cfg.shared_root)["ready"] / "group-members" / "state.json"
    try:
        schema = read_json(schema_path).get("schema")
        state = read_json(state_path).get("group_ready_members")
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        return False
    if not isinstance(schema, dict) or not isinstance(state, dict):
        return False
    capabilities = schema.get("required_capabilities", [])
    return (
        isinstance(capabilities, list)
        and GROUP_READY_MEMBERS_CAPABILITY in capabilities
        and state.get("schema_version") == 1
        and state.get("required_capability") == GROUP_READY_MEMBERS_CAPABILITY
        and state.get("state") == "active"
        and type(state.get("revision")) is int
        and state["revision"] >= 0
    )


@contextmanager
def exclusive(path: Path, *, blocking: bool = True) -> Iterator[bool]:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+")
    has_lock = False
    try:
        flags = fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB
        try:
            with diagnostic_span("locks.acquire"):
                fcntl.flock(handle.fileno(), flags)
        except OSError as exc:
            if not blocking and exc.errno in {errno.EACCES, errno.EAGAIN}:
                yield False
                return
            raise
        has_lock = True
        yield True
    finally:
        if has_lock:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


@contextmanager
def shared(path: Path, *, blocking: bool = True, create: bool = True) -> Iterator[bool]:
    """Hold a shared filesystem lock, optionally observing an existing lock only."""
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = path.open("a+")
    else:
        try:
            handle = path.open("r")
        except FileNotFoundError:
            yield False
            return
    has_lock = False
    try:
        flags = fcntl.LOCK_SH if blocking else fcntl.LOCK_SH | fcntl.LOCK_NB
        try:
            with diagnostic_span("locks.acquire"):
                fcntl.flock(handle.fileno(), flags)
        except OSError as exc:
            if not blocking and exc.errno in {errno.EACCES, errno.EAGAIN}:
                yield False
                return
            raise
        has_lock = True
        yield True
    finally:
        if has_lock:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


@contextmanager
def schema_lock(root: Path, *, blocking: bool = True) -> Iterator[bool]:
    with exclusive(lock_path(root, "schema"), blocking=blocking) as acquired:
        yield acquired


@contextmanager
def schema_reader_lock(root: Path, *, blocking: bool = True) -> Iterator[bool]:
    """Hold the shared side of the schema fencing lock."""
    with shared(lock_path(root, "schema"), blocking=blocking) as acquired:
        yield acquired


def _assert_writer_capabilities(cfg: object, *, require_narrow: bool) -> None:
    """Validate all writer gates while holding the schema fence, before side effects."""
    from ..layout import is_group_ready_members_root
    from .ready.state import assert_ready_writer_compatible

    try:
        # This reads and validates the full required-capability set, not only
        # the capability used to select shared versus exclusive locking.
        is_group_ready_members_root(cfg, require_current_writer=True)
    except FileNotFoundError:
        if not require_narrow:
            # The broad primitive also fences initialization of an empty root.
            return
        raise RuntimeError("qexp root has no schema capability record; ordinary mutation is disabled.") from None
    assert_ready_writer_compatible(cfg, require_schema_gate=require_narrow)


@contextmanager
def schema_writer_lock(cfg: object, *, blocking: bool = True, require_narrow: bool = False) -> Iterator[bool]:
    """Fence an authoritative writer against schema/capability mutation."""
    if require_narrow and not is_schema_narrow_protocol_active(cfg):
        if not blocking:
            yield False
            return
        try:
            schema_path = shared_paths(cfg.shared_root)["schema"] / "version.json"
            schema = read_json(schema_path).get("schema", {})
            capabilities = schema.get("required_capabilities", [])
        except (FileNotFoundError, KeyError, OSError, TypeError, ValueError):
            capabilities = []
        if isinstance(capabilities, list) and GROUP_READY_MEMBERS_CAPABILITY in capabilities:
            state_path = shared_paths(cfg.shared_root)["ready"] / "group-members" / "state.json"
            try:
                state = read_json(state_path).get("group_ready_members", {}).get("state")
            except (FileNotFoundError, KeyError, OSError, TypeError, ValueError):
                state = None
            if state == "degraded":
                raise RuntimeError("group-ready-members projection is degraded; ordinary mutation is disabled.")
            raise RuntimeError("group-ready-members projection is not active; ordinary mutation is disabled.")
        raise RuntimeError(
            "qexp root requires an active group-ready-members-v1 protocol; "
            "upgrade the root with a supported release before ordinary mutation."
        )
    root = cfg.shared_root.resolve()
    held_roots = _schema_writer_roots.get()
    if root in held_roots:
        yield True
        return
    if is_schema_narrow_protocol_active(cfg):
        with schema_reader_lock(cfg.shared_root, blocking=blocking) as acquired:
            if acquired and is_schema_narrow_protocol_active(cfg):
                _assert_writer_capabilities(cfg, require_narrow=require_narrow)
                token = _schema_writer_roots.set(held_roots | {root})
                try:
                    yield True
                finally:
                    _schema_writer_roots.reset(token)
                return
    with schema_lock(cfg.shared_root, blocking=blocking) as acquired:
        if not acquired:
            yield False
            return
        if require_narrow and not is_schema_narrow_protocol_active(cfg):
            if not blocking:
                yield False
                return
            raise RuntimeError(
                "group-ready-members projection changed before writer admission; ordinary mutation is disabled."
            )
        _assert_writer_capabilities(cfg, require_narrow=require_narrow)
        token = _schema_writer_roots.set(held_roots | {root})
        try:
            yield True
        finally:
            _schema_writer_roots.reset(token)


@contextmanager
def group_lock(root: Path, name: str, *, blocking: bool = True) -> Iterator[bool]:
    with exclusive(lock_path(root, "groups", name), blocking=blocking) as acquired:
        yield acquired


@contextmanager
def sorted_group_locks(
    root: Path,
    names: Iterable[str],
    *,
    blocking: bool = True,
) -> Iterator[bool]:
    """Acquire distinct Group locks in the global name order.

    The helper deliberately owns only the Group portion of the order. Callers
    acquire the schema and Project dependency fences before entering it and
    Task locks after it.
    """
    ordered = sorted({name for name in names if name is not None})
    with ExitStack() as stack:
        for name in ordered:
            acquired = stack.enter_context(group_lock(root, name, blocking=blocking))
            if not acquired:
                yield False
                return
        yield True


@contextmanager
def dependency_lock(root: Path, *, blocking: bool = True) -> Iterator[bool]:
    """Fence Project-wide dependency and reverse-projection mutations."""
    with exclusive(lock_path(root, "dependency"), blocking=blocking) as acquired:
        yield acquired


# Keep the longer spelling available to callers that describe the lock by its
# purpose rather than the on-disk name.
project_dependency_lock = dependency_lock


@contextmanager
def sorted_group_task_locks(
    root: Path,
    group_names: Iterable[str],
    task_ids: Iterable[str],
    *,
    blocking: bool = True,
) -> Iterator[bool]:
    """Acquire sorted Group locks followed by sorted Task locks.

    The Project dependency fence is intentionally not acquired here. This
    keeps claim-time locking usable without the mutation fence and makes lock
    order visible at the call site.
    """
    with sorted_group_locks(root, group_names, blocking=blocking) as groups_acquired:
        if not groups_acquired:
            yield False
            return
        ordered_tasks = sorted(set(task_ids))
        with ExitStack() as stack:
            for task_id in ordered_tasks:
                acquired = stack.enter_context(task_lock(root, task_id, blocking=blocking))
                if not acquired:
                    yield False
                    return
            yield True


@contextmanager
def group_writer_lock(cfg: object, name: str, *, blocking: bool = True) -> Iterator[bool]:
    """Acquire the schema and Group portions of the authoritative writer order."""
    with schema_writer_lock(cfg, blocking=blocking, require_narrow=True) as has_schema_lock:
        if not has_schema_lock:
            yield False
            return
        with group_lock(cfg.shared_root, name, blocking=blocking) as has_group_lock:
            yield has_group_lock


@contextmanager
def group_record_writer_lock(cfg: object, name: str, *, blocking: bool = True) -> Iterator[bool]:
    from .group_working_set_migration import require_active_index

    with group_writer_lock(cfg, name, blocking=blocking) as acquired:
        if acquired:
            require_active_index(cfg.shared_root)
        yield acquired


@contextmanager
def task_lock(root: Path, task_id: str, *, blocking: bool = True) -> Iterator[bool]:
    with exclusive(lock_path(root, "tasks", task_id), blocking=blocking) as acquired:
        yield acquired


@contextmanager
def task_writer_lock(
    cfg: object,
    task_id: str,
    group_name: str | None,
    *,
    blocking: bool = True,
    require_narrow: bool = True,
) -> Iterator[bool]:
    """Acquire schema, optional Group, and Task writer fences in global order."""
    with schema_writer_lock(cfg, blocking=blocking, require_narrow=require_narrow) as has_schema_lock:
        if not has_schema_lock:
            yield False
            return
        with ExitStack() as stack:
            if group_name:
                has_group_lock = stack.enter_context(group_lock(cfg.shared_root, group_name, blocking=blocking))
                if not has_group_lock:
                    yield False
                    return
            with task_lock(cfg.shared_root, task_id, blocking=blocking) as has_task_lock:
                yield has_task_lock


@contextmanager
def task_locks(root: Path, task_ids: list[str]) -> Iterator[None]:
    """Acquire Task identity fences in the required global order."""
    unique_ids = sorted(set(task_ids))
    if len(unique_ids) != len(task_ids):
        raise ValueError("submission task IDs must be unique.")
    with ExitStack() as stack:
        for task_id in unique_ids:
            stack.enter_context(task_lock(root, task_id))
        yield


@contextmanager
def idempotency_lock(root: Path, digest: str, *, blocking: bool = True) -> Iterator[bool]:
    """Serialize one idempotency key without serializing unrelated submissions."""
    with exclusive(lock_path(root, "idempotency", digest), blocking=blocking) as acquired:
        yield acquired


@contextmanager
def machine_lock(root: Path, machine_name: str, *, blocking: bool = True) -> Iterator[bool]:
    with exclusive(lock_path(root, "machines", machine_name), blocking=blocking) as acquired:
        yield acquired
