"""Short-lived filesystem locks with the schema-defined lock order."""

from __future__ import annotations

import errno
import fcntl
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Iterable, Iterator

from .paths import lock_path, shared_paths
from .project_format import PROJECT_FORMAT_VERSION, RANKED_QUEUE_CAPABILITY, is_supported_required_capabilities
from .store import read_json
from .work_budget import diagnostic_span
from .worker_lock_wait import acquire_observed_lock

GROUP_READY_MEMBERS_CAPABILITY = "group-ready-members-v1"
_schema_writer_roots: ContextVar[dict[Path, dict[str, bool]]] = ContextVar("qexp_schema_writer_roots", default={})


def _canonical_shared_root(cfg: object) -> Path:
    from ..config_types import RootConfig

    return cfg.shared_root if isinstance(cfg, RootConfig) else cfg.shared_root.resolve()


def is_schema_writer_lock_held(cfg: object) -> bool:
    """Return whether the current execution context holds schema_writer_lock for cfg."""
    return _canonical_shared_root(cfg) in _schema_writer_roots.get()


def is_ranked_queue_held(cfg: object) -> bool | None:
    """Return cached ranked-queue state when schema_writer_lock is held, else None."""
    entry = _schema_writer_roots.get().get(_canonical_shared_root(cfg))
    if entry is None:
        return None
    return bool(entry.get("ranked_queue", False))


def _group_ready_members_narrow_active(cfg: object) -> bool:
    state_path = shared_paths(cfg.shared_root)["ready"] / "group-members" / "state.json"
    try:
        state = read_json(state_path).get("group_ready_members")
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        return False
    if not isinstance(state, dict):
        return False
    return (
        state.get("schema_version") == 1
        and state.get("required_capability") == GROUP_READY_MEMBERS_CAPABILITY
        and state.get("state") == "active"
        and type(state.get("revision")) is int
        and state["revision"] >= 0
    )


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
    return (
        schema.get("version") == PROJECT_FORMAT_VERSION
        and is_supported_required_capabilities(schema.get("required_capabilities", []))
        and state.get("schema_version") == 1
        and state.get("required_capability") == GROUP_READY_MEMBERS_CAPABILITY
        and state.get("state") == "active"
        and type(state.get("revision")) is int
        and state["revision"] >= 0
    )


_DEFAULT_IS_SCHEMA_NARROW_PROTOCOL_ACTIVE = is_schema_narrow_protocol_active


def _schema_is_ranked_queue(schema: object) -> bool:
    if not isinstance(schema, dict):
        return False
    caps = schema.get("required_capabilities", [])
    return isinstance(caps, list) and RANKED_QUEUE_CAPABILITY in caps


def _narrow_protocol_active(cfg: object, *, schema: object | None = None) -> bool:
    if schema is not None and _schema_is_ranked_queue(schema):
        return True
    if is_schema_narrow_protocol_active is _DEFAULT_IS_SCHEMA_NARROW_PROTOCOL_ACTIVE:
        return _group_ready_members_narrow_active(cfg)
    return is_schema_narrow_protocol_active(cfg)


def _probe_narrow_protocol(cfg: object) -> bool:
    from .project_format import validate_project_format

    schema = validate_project_format(cfg)
    return _narrow_protocol_active(cfg, schema=schema)


@contextmanager
def exclusive(path: Path, *, blocking: bool = True) -> Iterator[bool]:
    try:
        handle = path.open("a+")
    except FileNotFoundError:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = path.open("a+")
    has_lock = False
    try:
        flags = fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB
        try:
            with diagnostic_span("locks.acquire"):
                acquire_observed_lock(path, handle.fileno(), flags)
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
        try:
            handle = path.open("a+")
        except FileNotFoundError:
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
                acquire_observed_lock(path, handle.fileno(), flags)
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


@contextmanager
def schema_writer_lock(cfg: object, *, blocking: bool = True, require_narrow: bool = False) -> Iterator[bool]:
    """Fence an authoritative writer against schema/capability mutation."""
    from .project_format import validate_project_format
    from .ready.state import assert_ready_writer_compatible

    root = _canonical_shared_root(cfg)
    held_roots = _schema_writer_roots.get()
    held_entry = held_roots.get(root)
    if held_entry is not None:
        if not require_narrow or held_entry["narrow_validated"]:
            yield True
            return
        if not held_entry.get("ranked_queue", False) and not _narrow_protocol_active(cfg):
            if not blocking:
                yield False
                return
            from .ready.group_members import assert_group_ready_members_writable

            assert_group_ready_members_writable(cfg)
            raise RuntimeError("group-ready-members projection is not active; ordinary mutation is disabled.")
        updated = {
            **held_roots,
            root: {
                "narrow_validated": True,
                "exclusive": held_entry["exclusive"],
                "ranked_queue": held_entry.get("ranked_queue", False),
            },
        }
        token = _schema_writer_roots.set(updated)
        try:
            yield True
        finally:
            _schema_writer_roots.reset(token)
        return

    narrow_active = _probe_narrow_protocol(cfg)
    if require_narrow and not narrow_active:
        if not blocking:
            yield False
            return
        from .ready.group_members import assert_group_ready_members_writable

        assert_group_ready_members_writable(cfg)
        raise RuntimeError("group-ready-members projection is not active; ordinary mutation is disabled.")

    if narrow_active:
        with schema_reader_lock(cfg.shared_root, blocking=blocking) as acquired:
            if not acquired:
                yield False
                return
            schema = validate_project_format(cfg)
            ranked = _schema_is_ranked_queue(schema)
            if _narrow_protocol_active(cfg, schema=schema):
                if not ranked:
                    assert_ready_writer_compatible(cfg, require_schema_gate=False)
                updated = {**held_roots, root: {"narrow_validated": True, "exclusive": False, "ranked_queue": ranked}}
                token = _schema_writer_roots.set(updated)
                try:
                    yield True
                finally:
                    _schema_writer_roots.reset(token)
                return

    with schema_lock(cfg.shared_root, blocking=blocking) as acquired:
        if not acquired:
            yield False
            return
        schema = validate_project_format(cfg)
        ranked = _schema_is_ranked_queue(schema)
        if require_narrow and not _narrow_protocol_active(cfg, schema=schema):
            if not blocking:
                yield False
                return
            raise RuntimeError(
                "group-ready-members projection changed before writer admission; ordinary mutation is disabled."
            )
        if not ranked:
            assert_ready_writer_compatible(cfg, require_schema_gate=False)
        updated = {
            **held_roots,
            root: {"narrow_validated": bool(require_narrow), "exclusive": True, "ranked_queue": ranked},
        }
        token = _schema_writer_roots.set(updated)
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
    from .group_working_set import require_active_index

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


@contextmanager
def rank_authority_lock(root: Path, *, blocking: bool = True) -> Iterator[bool]:
    """Leaf lock guarding scheduling/rank-authority.json (never nested with ready_v3 locks)."""
    with exclusive(lock_path(root, "rank_authority"), blocking=blocking) as acquired:
        yield acquired


@contextmanager
def ready_v3_catalog_lock(root: Path, *, blocking: bool = True) -> Iterator[bool]:
    """Leaf-domain catalog lock guarding ready_v3/state.json and ready_v3/owners.json."""
    with exclusive(lock_path(root, "ready_v3_catalog"), blocking=blocking) as acquired:
        yield acquired


@contextmanager
def ready_v3_owner_lock(root: Path, owner_key: str, *, blocking: bool = True) -> Iterator[bool]:
    """Leaf-domain owner lock guarding one ready_v3 owner's manifest.json and subsets.json."""
    with exclusive(lock_path(root, "ready_v3_owner", owner_key), blocking=blocking) as acquired:
        yield acquired


@contextmanager
def sorted_ready_v3_owner_locks(root: Path, owner_keys: Iterable[str], *, blocking: bool = True) -> Iterator[bool]:
    ordered = sorted({key for key in owner_keys if key})
    with ExitStack() as stack:
        for key in ordered:
            acquired = stack.enter_context(ready_v3_owner_lock(root, key, blocking=blocking))
            if not acquired:
                yield False
                return
        yield True


@contextmanager
def ready_v3_bucket_lock(root: Path, bucket_key: str, *, blocking: bool = True) -> Iterator[bool]:
    """Leaf-domain bucket lock guarding one ready_v3 bucket's pages."""
    with exclusive(lock_path(root, "ready_v3_bucket", bucket_key), blocking=blocking) as acquired:
        yield acquired


@contextmanager
def sorted_ready_v3_bucket_locks(root: Path, bucket_keys: Iterable[str], *, blocking: bool = True) -> Iterator[bool]:
    ordered = sorted({key for key in bucket_keys if key})
    with ExitStack() as stack:
        for key in ordered:
            acquired = stack.enter_context(ready_v3_bucket_lock(root, key, blocking=blocking))
            if not acquired:
                yield False
                return
        yield True
