"""Cursor-backed traversal of durable ready routes."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from ..locks import exclusive
from ..paths import shared_paths
from ..records import validate_identifier
from ..store import atomic_replace, read_json
from ..work_budget import SliceBudget
from . import primary_candidates, routes, state
from .diagnostics import ReadyDiagnostic, diagnostic, exception_fields, storage_diagnostic
from .records import ReadyMarkerRef, ReadyScope


@dataclass(frozen=True, slots=True)
class ReadyCursor:
    project_id: str
    machine_name: str
    queue_scope: ReadyScope
    catalog_page: int | None
    partition: str | None
    after_name: str | None
    revision: int


@dataclass(frozen=True, slots=True)
class ReadyPeek:
    """One lazily discovered ready marker and the cursor after it."""

    reference: ReadyMarkerRef | None
    cursor: ReadyCursor
    wrapped: bool = False
    exhausted: bool = False
    unresolved: bool = False
    diagnostic: ReadyDiagnostic | None = None
    examined_slot: bool = False
    # Last safe position before classification or end-of-route verification.
    resume_before: ReadyCursor | None = None


_CATALOG_FIELDS = frozenset({"schema_version", "route", "page", "partitions", "successor", "revision"})
_PARTITION_FIELDS = frozenset(
    {"schema_version", "route", "partition", "catalog_page", "slots", "sealed", "successor", "revision"}
)
_NO_INVALID_PARTITION = object()
_READY_MARKER_READ_ATTEMPTS = 3
_READY_MARKER_RETRY_DELAY_SECONDS = 0.01
_LOGGER = logging.getLogger(__name__)


class _CatalogValidationError(ValueError):
    """Carry field-level catalog differences to the persisted diagnostic."""

    def __init__(
        self,
        *,
        missing_fields: list[str] | None = None,
        unexpected_fields: list[str] | None = None,
        mismatch_fields: list[str] | None = None,
        invalid_partition: object = _NO_INVALID_PARTITION,
    ) -> None:
        self.missing_fields = sorted(set(missing_fields or []))
        self.unexpected_fields = sorted(set(unexpected_fields or []))
        self.mismatch_fields = sorted(set(mismatch_fields or []))
        self.invalid_partition = invalid_partition
        super().__init__("ready catalog validation failed")


class _PartitionValidationError(ValueError):
    """Carry field-level partition differences to the persisted diagnostic."""

    def __init__(
        self,
        *,
        missing_fields: list[str] | None = None,
        unexpected_fields: list[str] | None = None,
        mismatch_fields: list[str] | None = None,
    ) -> None:
        self.missing_fields = sorted(set(missing_fields or []))
        self.unexpected_fields = sorted(set(unexpected_fields or []))
        self.mismatch_fields = sorted(set(mismatch_fields or []))
        super().__init__("ready partition validation failed")


def _read_and_validate_catalog(
    page_path: Path,
    route_key: str,
    page_number: int,
    *,
    read_json_fn: Callable[[Path], dict[str, Any]] | None = None,
) -> tuple[list[str], int | None]:
    """Read one catalog and return its validated partition names and successor."""
    value = (read_json if read_json_fn is None else read_json_fn)(page_path)
    if not isinstance(value, dict):
        raise _CatalogValidationError(mismatch_fields=["ready_catalog"])
    if "ready_catalog" not in value:
        raise _CatalogValidationError(
            missing_fields=["ready_catalog"],
            unexpected_fields=sorted(set(value)),
        )
    catalog = value["ready_catalog"]
    if not isinstance(catalog, dict):
        raise _CatalogValidationError(mismatch_fields=["ready_catalog"])

    missing_fields = sorted(_CATALOG_FIELDS - set(catalog))
    unexpected_fields = sorted((set(value) - {"ready_catalog"}) | (set(catalog) - _CATALOG_FIELDS))
    mismatch_fields: list[str] = []
    invalid_partition: object = _NO_INVALID_PARTITION
    if "schema_version" in catalog and (
        type(catalog["schema_version"]) is not int or catalog["schema_version"] != state.READY_PROTOCOL_VERSION
    ):
        mismatch_fields.append("schema_version")
    if "route" in catalog and catalog["route"] != route_key:
        mismatch_fields.append("route")
    if "page" in catalog and (type(catalog["page"]) is not int or catalog["page"] != page_number):
        mismatch_fields.append("page")
    if "revision" in catalog and (type(catalog["revision"]) is not int or catalog["revision"] < 0):
        mismatch_fields.append("revision")

    partitions = catalog.get("partitions")
    if "partitions" in catalog:
        if not isinstance(partitions, list):
            mismatch_fields.append("partitions")
        elif len(partitions) > routes.READY_CATALOG_PAGE_SIZE:
            mismatch_fields.append("partitions")
        elif any(not isinstance(partition, str) or _invalid_identifier(partition) for partition in partitions):
            mismatch_fields.append("partition")
            invalid_partition = next(
                partition
                for partition in partitions
                if not isinstance(partition, str) or _invalid_identifier(partition)
            )

    successor = catalog.get("successor")
    if "successor" in catalog and successor is not None and (type(successor) is not int or successor < 0):
        mismatch_fields.append("successor")

    if missing_fields or unexpected_fields or mismatch_fields:
        raise _CatalogValidationError(
            missing_fields=missing_fields,
            unexpected_fields=unexpected_fields,
            mismatch_fields=mismatch_fields,
            invalid_partition=invalid_partition,
        )
    return partitions, successor


def _invalid_identifier(value: str) -> bool:
    try:
        validate_identifier(value, "ready partition")
    except (TypeError, ValueError):
        return True
    return False


def _catalog_diagnostic(
    route_key: str,
    page_number: int,
    stage: str,
    exception: BaseException,
) -> ReadyDiagnostic:
    """Build a catalog diagnostic without exposing validation exception text."""
    invalid_partition = getattr(exception, "invalid_partition", _NO_INVALID_PARTITION)
    protocol_exception = ValueError() if isinstance(exception, _CatalogValidationError) else exception
    if invalid_partition is not _NO_INVALID_PARTITION:
        return storage_diagnostic(
            "partition_invalid",
            route=route_key,
            location=invalid_partition,
            stage=stage,
            exception=protocol_exception,
            unexpected_fields=getattr(exception, "unexpected_fields", None),
            missing_fields=getattr(exception, "missing_fields", None),
            mismatch_fields=getattr(exception, "mismatch_fields", None),
        )
    return storage_diagnostic(
        "catalog_invalid",
        route=route_key,
        location=page_number,
        stage=stage,
        exception=protocol_exception,
        unexpected_fields=getattr(exception, "unexpected_fields", None),
        missing_fields=getattr(exception, "missing_fields", None),
        mismatch_fields=getattr(exception, "mismatch_fields", None),
    )


def _read_and_validate_partition(
    partition_path: Path,
    route_key: str,
    page_number: int,
    partition_name: str,
    *,
    read_json_fn: Callable[[Path], dict[str, Any]] | None = None,
) -> list[str]:
    """Read one partition and return its validated marker slots."""
    value = (read_json if read_json_fn is None else read_json_fn)(partition_path)
    if not isinstance(value, dict):
        raise _PartitionValidationError(mismatch_fields=["ready_partition"])
    if "ready_partition" not in value:
        raise _PartitionValidationError(
            missing_fields=["ready_partition"],
            unexpected_fields=sorted(set(value)),
        )
    partition = value["ready_partition"]
    if not isinstance(partition, dict):
        raise _PartitionValidationError(mismatch_fields=["ready_partition"])

    missing_fields = sorted(_PARTITION_FIELDS - set(partition))
    unexpected_fields = sorted((set(value) - {"ready_partition"}) | (set(partition) - _PARTITION_FIELDS))
    mismatch_fields: list[str] = []
    if "schema_version" in partition and (
        type(partition["schema_version"]) is not int or partition["schema_version"] != state.READY_PROTOCOL_VERSION
    ):
        mismatch_fields.append("schema_version")
    if "route" in partition and partition["route"] != route_key:
        mismatch_fields.append("route")
    if "partition" in partition and partition["partition"] != partition_name:
        mismatch_fields.append("partition")
    if "catalog_page" in partition and (
        type(partition["catalog_page"]) is not int or partition["catalog_page"] != page_number
    ):
        mismatch_fields.append("catalog_page")
    slots = partition.get("slots")
    if "slots" in partition and (
        not isinstance(slots, list)
        or len(slots) > routes.READY_PARTITION_SLOTS
        or not all(isinstance(name, str) for name in slots)
    ):
        mismatch_fields.append("slots")
    if "sealed" in partition and type(partition["sealed"]) is not bool:
        mismatch_fields.append("sealed")
    successor = partition.get("successor")
    if (
        "successor" in partition
        and successor is not None
        and (not isinstance(successor, str) or _invalid_identifier(successor))
    ):
        mismatch_fields.append("successor")
    if "revision" in partition and (type(partition["revision"]) is not int or partition["revision"] < 0):
        mismatch_fields.append("revision")

    if missing_fields or unexpected_fields or mismatch_fields:
        raise _PartitionValidationError(
            missing_fields=missing_fields,
            unexpected_fields=unexpected_fields,
            mismatch_fields=mismatch_fields,
        )
    return slots


def _next_slot_index(slots: Sequence[str], after_name: str | None) -> int:
    """Return the next slot index after ``after_name``, falling back to ``0``."""
    if after_name is None:
        return 0
    try:
        return slots.index(after_name) + 1
    except ValueError:
        return 0


def _partition_diagnostic(
    route_key: str,
    partition_name: str,
    exception: BaseException,
) -> ReadyDiagnostic:
    """Build a partition diagnostic without exposing validation exception text."""
    protocol_exception = ValueError() if isinstance(exception, _PartitionValidationError) else exception
    return storage_diagnostic(
        "partition_invalid",
        route=route_key,
        location=partition_name,
        stage="partition_schema",
        exception=protocol_exception,
        unexpected_fields=getattr(exception, "unexpected_fields", None),
        missing_fields=getattr(exception, "missing_fields", None),
        mismatch_fields=getattr(exception, "mismatch_fields", None),
    )


def _cursor_path(root: Path, project_id: str, machine_name: str, scope: ReadyScope) -> Path:
    validate_identifier(project_id, "project_id")
    validate_identifier(machine_name, "machine_name")
    return shared_paths(root)["ready_cursors"] / f"{project_id}.{machine_name}.{scope}.json"


def _cursor_lock_path(root: Path, project_id: str, machine_name: str, scope: ReadyScope) -> Path:
    validate_identifier(project_id, "project_id")
    validate_identifier(machine_name, "machine_name")
    return shared_paths(root)["ready_locks"] / f"cursor.{project_id}.{machine_name}.{scope}.lock"


def _default_cursor(project_id: str, machine_name: str, scope: ReadyScope) -> ReadyCursor:
    return ReadyCursor(project_id, machine_name, scope, 0, None, None, 0)


def load_ready_cursor(
    cfg: object,
    project_id: str,
    queue_scope: ReadyScope,
    *,
    read_json_fn: Callable[[Path], dict[str, Any]] | None = None,
) -> ReadyCursor:
    """Load advisory candidate progress, falling back conservatively on damage."""
    path = _cursor_path(cfg.shared_root, project_id, cfg.machine_name, queue_scope)
    if not path.exists():
        return _default_cursor(project_id, cfg.machine_name, queue_scope)
    try:
        record = (read_json if read_json_fn is None else read_json_fn)(path)["cursor"]
        if set(record) != {
            "schema_version",
            "project_id",
            "machine_name",
            "queue_scope",
            "catalog_page",
            "partition",
            "after_name",
            "revision",
        }:
            raise ValueError("ready cursor schema is invalid.")
        if (
            record["schema_version"] != state.READY_PROTOCOL_VERSION
            or record["project_id"] != project_id
            or record["machine_name"] != cfg.machine_name
            or record["queue_scope"] != queue_scope
            or not isinstance(record["revision"], int)
            or record["revision"] < 0
        ):
            raise ValueError("ready cursor identity is invalid.")
        page = record["catalog_page"]
        if page is not None:
            page = int(page)
        return ReadyCursor(
            project_id,
            cfg.machine_name,
            queue_scope,
            page,
            record["partition"],
            record["after_name"],
            # Normalize revisions accepted by the legacy integer check for the commit fence.
            int(record["revision"]),
        )
    except (KeyError, OSError, TypeError, ValueError):
        return _default_cursor(project_id, cfg.machine_name, queue_scope)


def _write_ready_cursor_locked(
    cfg: object,
    cursor: ReadyCursor,
    *,
    before_replace: Callable[[object], None] | None = None,
) -> None:
    result = atomic_replace(
        _cursor_path(cfg.shared_root, cursor.project_id, cursor.machine_name, cursor.queue_scope),
        {
            "cursor": {
                "schema_version": state.READY_PROTOCOL_VERSION,
                "project_id": cursor.project_id,
                "machine_name": cursor.machine_name,
                "queue_scope": cursor.queue_scope,
                "catalog_page": (None if cursor.catalog_page is None else str(cursor.catalog_page)),
                "partition": cursor.partition,
                "after_name": cursor.after_name,
                "revision": cursor.revision,
            }
        },
        before_replace=before_replace,
    )
    if result is None:
        raise OSError("ready cursor durability could not be established.")


def compare_and_commit_ready_cursor(
    cfg: object,
    namespace: str,
    queue_scope: ReadyScope,
    observed: ReadyCursor,
    next_cursor: ReadyCursor,
    *,
    mutation_guard: Callable[[], None],
) -> Literal["committed", "already_applied", "stale"]:
    """Commit one cursor advance only while its exact observed revision is current."""
    validate_identifier(namespace, "cursor namespace")
    if queue_scope not in {"home", "shared"}:
        raise ValueError("ready cursor scope must be home or shared.")
    for cursor in (observed, next_cursor):
        if (
            cursor.project_id != namespace
            or cursor.machine_name != cfg.machine_name
            or cursor.queue_scope != queue_scope
            or type(cursor.revision) is not int
            or cursor.revision < 0
        ):
            raise ValueError("ready cursor identity does not match its commit route.")
    if next_cursor.revision < observed.revision:
        raise ValueError("next ready cursor revision precedes the observed revision.")
    position_changed = any(
        getattr(next_cursor, field) != getattr(observed, field) for field in ("catalog_page", "partition", "after_name")
    )
    if position_changed and next_cursor.revision <= observed.revision:
        raise ValueError("ready cursor position changed without advancing its revision.")

    lock_path = _cursor_lock_path(cfg.shared_root, namespace, cfg.machine_name, queue_scope)
    with exclusive(lock_path):
        current = load_ready_cursor(cfg, namespace, queue_scope)
        if current == next_cursor:
            return "already_applied"
        if current != observed:
            return "stale"
        _write_ready_cursor_locked(
            cfg,
            next_cursor,
            before_replace=lambda _temporary_stat: mutation_guard(),
        )
        return "committed"


def _reference_from_slot(
    cfg: object,
    scope: ReadyScope,
    catalog_page: int,
    partition: str,
    marker_name: str,
    *,
    read_json_fn: Callable[[Path], dict[str, Any]] | None = None,
) -> tuple[ReadyMarkerRef | None, ReadyDiagnostic | None]:
    stem = marker_name[:-5] if marker_name.endswith(".json") else marker_name
    task_id, separator, generation_value = stem.rpartition(".")
    try:
        validate_identifier(task_id, "slot task_id")
        generation = int(generation_value) if separator else -1
    except (TypeError, ValueError):
        return None, None
    if generation <= 0 or marker_name != f"{task_id}.{generation}.json":
        return None, None
    try:
        reference = routes.reference_for_generation(cfg, task_id, generation, read_json_fn=read_json_fn)
    except OSError as exc:
        return None, diagnostic(
            "marker_unavailable",
            stage="marker_read",
            task_id=task_id,
            generation=generation,
            **exception_fields(exc),
        )
    except (KeyError, TypeError, ValueError):
        return None, None
    if reference is None:
        return None, None
    marker_path = routes.marker_path(cfg.shared_root, reference)
    reader = read_json if read_json_fn is None else read_json_fn
    last_exception: BaseException | None = None
    for attempt in range(_READY_MARKER_READ_ATTEMPTS):
        try:
            value = reader(marker_path)
            marker = value.get("ready_marker")
            if not isinstance(marker, dict):
                return reference, None
            return reference, None
        except (FileNotFoundError, OSError) as exc:
            last_exception = exc
            if attempt + 1 < _READY_MARKER_READ_ATTEMPTS:
                time.sleep(_READY_MARKER_RETRY_DELAY_SECONDS)
        except (KeyError, TypeError, ValueError):
            return reference, None
    if last_exception is None:
        return None, None
    return None, diagnostic(
        "marker_unavailable",
        stage="marker_read",
        task_id=task_id,
        generation=generation,
        **exception_fields(last_exception),
    )


def _is_partition_referenced_under_route_lock(
    cfg: object,
    route_key: str,
    page_path: Path,
    page_number: int,
    partition_name: str,
) -> bool:
    """Return whether a partition remains referenced after a route-stable recheck."""
    lock_path = shared_paths(cfg.shared_root)["ready_locks"] / f"{route_key}.lock"
    with exclusive(lock_path):
        try:
            partitions, _successor = _read_and_validate_catalog(page_path, route_key, page_number)
            return partition_name in partitions
        except (FileNotFoundError, KeyError, OSError, TypeError, ValueError):
            return True


class _ProjectionReplaced(Exception):
    pass


class ReadyTraversalBatch:
    """Examine one ready route lazily for the duration of a caller's work slice.

    Each next() processes one traversal step and keeps at most one validated
    catalog and partition in memory. Callers bound the number of steps and
    commit once at the end of the slice. Candidate classification still reads
    authoritative records independently of the batch.
    """

    def __init__(self, cfg: object, project_id: str, queue_scope: ReadyScope) -> None:
        self._cfg = cfg
        self._project_id = project_id
        self._queue_scope = queue_scope
        self._route_key = routes.route_key(queue_scope, cfg.machine_name)
        self._observed: ReadyCursor | None = None
        self._cursor: ReadyCursor | None = None
        self._catalog: tuple[int, list[str], int | None] | None = None
        self._partition: tuple[int, str, list[str]] | None = None
        self._is_closed = False
        self._is_initial_catalog_absent = False
        self._catalog_root = shared_paths(cfg.shared_root)["ready_catalogs"]
        self._observed_root: os.stat_result | None = None

    def next(self, excluded_identities: set[str] | None = None) -> ReadyPeek:
        """Advance one step and return the candidate and wrap signal.

        Args:
            excluded_identities: Marker identities already visited in this slice.

        Returns:
            The position reached, the candidate if available, and whether a slot was examined.

        Raises:
            RuntimeError: The batch is closed.
        """
        if self._is_closed:
            raise RuntimeError("ready traversal batch is closed.")
        cursor = self._cursor
        if cursor is None:
            try:
                self._observed_root = self._catalog_root.stat()
            except OSError:
                # Actual page access provides the storage diagnostic. Without a witness, suppress the commit.
                pass
            cursor = self._observed = load_ready_cursor(self._cfg, self._project_id, self._queue_scope)
        step = self._step(cursor, excluded_identities)
        self._cursor = step.cursor
        if step.wrapped and step.cursor.after_name is None:
            self._catalog = None
            self._partition = None
        return step

    def commit(self) -> None:
        """Close the batch and try to persist examined progress once.

        Concurrent cursor changes take precedence. An unused batch, unchanged
        cursor, or repeated commit requires no storage operation.

        Raises:
            OSError: The cursor commit encountered a storage failure.
        """
        if self._is_closed:
            return
        self._is_closed = True
        if (
            self._observed_root is None
            or self._observed is None
            or self._cursor is None
            or self._cursor == self._observed
        ):
            return

        def require_same_projection() -> None:
            # Repair archives the catalogs before moving the cursor directory.
            # The temporary cursor is already in its target directory at this fence.
            try:
                current_root = self._catalog_root.stat()
            except FileNotFoundError:
                raise _ProjectionReplaced from None
            if not os.path.samestat(current_root, self._observed_root):
                raise _ProjectionReplaced

        try:
            compare_and_commit_ready_cursor(
                self._cfg,
                self._project_id,
                self._queue_scope,
                self._observed,
                self._cursor,
                mutation_guard=require_same_projection,
            )
        except _ProjectionReplaced:
            return

    def _step(self, cursor: ReadyCursor, excluded_identities: set[str] | None) -> ReadyPeek:
        cfg = self._cfg
        page_number = cursor.catalog_page or 0
        if page_number == 0 and self._is_initial_catalog_absent:
            return ReadyPeek(None, cursor)
        page_path = routes.catalog_path(cfg.shared_root, self._route_key, page_number)
        if self._catalog is not None and self._catalog[0] == page_number:
            _, partitions, successor = self._catalog
        else:
            try:
                page_path.stat()
            except FileNotFoundError:
                if page_number == 0:
                    self._is_initial_catalog_absent = True
                    return ReadyPeek(None, cursor)
                return ReadyPeek(
                    None,
                    replace(cursor, catalog_page=0, partition=None, after_name=None, revision=cursor.revision + 1),
                    wrapped=True,
                )
            except OSError as exc:
                state.mark_ready_index_degraded(
                    cfg,
                    storage_diagnostic(
                        "catalog_invalid",
                        route=self._route_key,
                        location=page_number,
                        stage="catalog_read",
                        exception=exc,
                    ),
                )
                return ReadyPeek(None, cursor)
            try:
                partitions, successor = _read_and_validate_catalog(page_path, self._route_key, page_number)
            except (KeyError, OSError, TypeError, ValueError) as exc:
                state.mark_ready_index_degraded(
                    cfg,
                    _catalog_diagnostic(self._route_key, page_number, "catalog_schema", exc),
                )
                return ReadyPeek(None, cursor)
            self._catalog = (page_number, partitions, successor)

        if partitions:
            partition_index = partitions.index(cursor.partition) if cursor.partition in partitions else 0
            partition_name = partitions[partition_index]
            after_name = cursor.after_name if cursor.partition == partition_name else None
            names = self._partition_names(page_path, page_number, partition_name)
            if names is None:
                return ReadyPeek(None, cursor)
            slot_index = _next_slot_index(names, after_name)
            if slot_index < len(names):
                return self._examine_slot(cursor, page_number, partition_name, names[slot_index], excluded_identities)
            if partition_index + 1 < len(partitions):
                return ReadyPeek(
                    None,
                    replace(
                        cursor,
                        catalog_page=page_number,
                        partition=partitions[partition_index + 1],
                        after_name=None,
                        revision=cursor.revision + 1,
                    ),
                )

        return ReadyPeek(
            None,
            replace(cursor, catalog_page=successor or 0, partition=None, after_name=None, revision=cursor.revision + 1),
            wrapped=successor is None,
        )

    def _partition_names(self, page_path: Path, page_number: int, partition_name: str) -> list[str] | None:
        if self._partition is not None and self._partition[:2] == (page_number, partition_name):
            return self._partition[2]
        cfg = self._cfg
        partition_path = routes.partition_record_path(
            cfg.shared_root, self._queue_scope, cfg.machine_name, partition_name
        )
        try:
            names = _read_and_validate_partition(partition_path, self._route_key, page_number, partition_name)
        except FileNotFoundError as exc:
            if not _is_partition_referenced_under_route_lock(
                cfg, self._route_key, page_path, page_number, partition_name
            ):
                self._catalog = None
                return []
            state.mark_ready_index_degraded(
                cfg,
                storage_diagnostic(
                    "partition_missing",
                    route=self._route_key,
                    location=partition_name,
                    stage="partition_read",
                    exception=exc,
                ),
            )
            return None
        except (KeyError, OSError, TypeError, ValueError) as exc:
            state.mark_ready_index_degraded(cfg, _partition_diagnostic(self._route_key, partition_name, exc))
            return None
        self._partition = (page_number, partition_name, names)
        return names

    def _examine_slot(
        self,
        cursor: ReadyCursor,
        page_number: int,
        partition_name: str,
        marker_name: str,
        excluded_identities: set[str] | None,
    ) -> ReadyPeek:
        reference, marker_diagnostic = _reference_from_slot(
            self._cfg, self._queue_scope, page_number, partition_name, marker_name
        )
        if marker_diagnostic is not None:
            task_id, generation, _suffix = marker_name.rsplit(".", 2)
            _LOGGER.warning(
                "ready marker unresolved task_id=%s generation=%s fields=%s",
                task_id,
                generation,
                marker_diagnostic.as_dict(),
            )
        progress = replace(
            cursor,
            catalog_page=page_number,
            partition=partition_name,
            after_name=marker_name,
            revision=cursor.revision + 1,
        )
        if reference is not None and excluded_identities is not None and reference.identity in excluded_identities:
            return ReadyPeek(None, progress, wrapped=True, examined_slot=True)
        return ReadyPeek(reference, progress, examined_slot=True)


def next_ready_marker(
    cfg: object,
    project_id: str,
    queue_scope: ReadyScope,
    excluded_identities: set[str] | None = None,
) -> tuple[ReadyMarkerRef | None, bool]:
    """Examine one traversal step and attempt its advisory cursor commit."""
    batch = ReadyTraversalBatch(cfg, project_id, queue_scope)
    result = batch.next(excluded_identities)
    batch.commit()
    return result.reference, result.wrapped


def peek_ready_marker(
    cfg: object,
    project_id: str,
    queue_scope: ReadyScope,
    cursor: ReadyCursor | None,
    budget: SliceBudget,
    *,
    read_only: bool = False,
    resumable: bool = False,
    read_json_fn: Callable[[Path], dict[str, Any]] | None = None,
) -> ReadyPeek:
    """Read at most one candidate through a caller-owned, bounded cursor.

    Catalogs and partitions are followed by their durable successor links.  No
    directory-wide glob or complete reference list is built, and every file
    read is preceded by an operation-budget check.
    """
    current = cursor or _default_cursor(project_id, cfg.machine_name, queue_scope)
    route_key = routes.route_key(queue_scope, cfg.machine_name)
    page_number = current.catalog_page or 0
    partition_name = current.partition
    after_name = current.after_name
    progress_cursor = current
    while True:
        page_path = routes.catalog_path(cfg.shared_root, route_key, page_number)
        if not budget.can_start_operation(check_deadline=not resumable):
            return ReadyPeek(None, progress_cursor, exhausted=True)
        budget.consume_operation()
        try:
            page_path.stat()
        except FileNotFoundError:
            if page_number != 0:
                page_number = 0
                partition_name = None
                after_name = None
                continue
            return ReadyPeek(None, current)
        except OSError as exc:
            if not read_only:
                state.mark_ready_index_degraded(
                    cfg,
                    storage_diagnostic(
                        "catalog_invalid",
                        route=route_key,
                        location=page_number,
                        stage="catalog_read",
                        exception=exc,
                    ),
                )
            return ReadyPeek(None, current, unresolved=True)
        if not budget.can_start_operation(check_deadline=not resumable):
            return ReadyPeek(None, progress_cursor, exhausted=True)
        budget.consume_operation()
        try:
            partitions, successor = _read_and_validate_catalog(
                page_path, route_key, page_number, read_json_fn=read_json_fn
            )
        except FileNotFoundError as exc:
            if not read_only:
                state.mark_ready_index_degraded(
                    cfg,
                    storage_diagnostic(
                        "catalog_invalid",
                        route=route_key,
                        location=page_number,
                        stage="catalog_read",
                        exception=exc,
                    ),
                )
            return ReadyPeek(None, current, unresolved=True)
        except (KeyError, OSError, TypeError, ValueError) as exc:
            if not read_only:
                state.mark_ready_index_degraded(
                    cfg,
                    _catalog_diagnostic(route_key, page_number, "catalog_schema", exc),
                )
            return ReadyPeek(None, current, unresolved=True)

        if partition_name in partitions:
            partition_index = partitions.index(partition_name)
        else:
            partition_index = 0
            partition_name = None
            after_name = None
        while partition_index < len(partitions):
            partition_name = partitions[partition_index]
            partition_path = routes.partition_record_path(
                cfg.shared_root, queue_scope, cfg.machine_name, partition_name
            )
            if not budget.can_start_operation(check_deadline=not resumable):
                return ReadyPeek(None, progress_cursor, exhausted=True)
            budget.consume_operation()
            try:
                names = _read_and_validate_partition(
                    partition_path, route_key, page_number, partition_name, read_json_fn=read_json_fn
                )
            except FileNotFoundError as exc:
                if read_only:
                    return ReadyPeek(None, current, unresolved=True)
                if not budget.can_start_operation(check_deadline=not resumable):
                    return ReadyPeek(None, progress_cursor, exhausted=True)
                budget.consume_operation()
                if _is_partition_referenced_under_route_lock(cfg, route_key, page_path, page_number, partition_name):
                    state.mark_ready_index_degraded(
                        cfg,
                        storage_diagnostic(
                            "partition_missing",
                            route=route_key,
                            location=partition_name,
                            stage="partition_read",
                            exception=exc,
                        ),
                    )
                    return ReadyPeek(None, current, unresolved=True)
                names = []
            except (KeyError, OSError, TypeError, ValueError) as exc:
                if not read_only:
                    state.mark_ready_index_degraded(cfg, _partition_diagnostic(route_key, partition_name, exc))
                return ReadyPeek(None, current, unresolved=True)
            for marker_name in names[_next_slot_index(names, after_name) :]:
                if not budget.can_start_operation(check_deadline=not resumable):
                    return ReadyPeek(None, progress_cursor, exhausted=True)
                budget.consume_operation()
                reference, marker_diagnostic = _reference_from_slot(
                    cfg, queue_scope, page_number, partition_name, marker_name, read_json_fn=read_json_fn
                )
                if reference is None:
                    unresolved_cursor = ReadyCursor(
                        project_id,
                        cfg.machine_name,
                        queue_scope,
                        page_number,
                        partition_name,
                        marker_name,
                        current.revision + 1,
                    )
                    return ReadyPeek(
                        None,
                        unresolved_cursor,
                        unresolved=True,
                        diagnostic=marker_diagnostic,
                    )
                next_cursor = ReadyCursor(
                    project_id,
                    cfg.machine_name,
                    queue_scope,
                    page_number,
                    partition_name,
                    marker_name,
                    current.revision + 1,
                )
                return ReadyPeek(
                    reference, next_cursor, resume_before=cursor if progress_cursor == current else progress_cursor
                )
            partition_index += 1
            after_name = None
            if partition_index < len(partitions):
                progress_cursor = replace(
                    current,
                    catalog_page=page_number,
                    partition=partitions[partition_index],
                    after_name=None,
                    revision=current.revision + 1,
                )
                if not budget.can_start_operation():
                    return ReadyPeek(None, progress_cursor, exhausted=True)

        if successor is not None:
            progress_cursor = ReadyCursor(
                project_id,
                cfg.machine_name,
                queue_scope,
                successor,
                None,
                None,
                current.revision + 1,
            )
            if not budget.can_start_operation():
                return ReadyPeek(None, progress_cursor, exhausted=True)
            page_number = successor
            partition_name = None
            after_name = None
            continue
        return ReadyPeek(
            None,
            ReadyCursor(project_id, cfg.machine_name, queue_scope, 0, None, None, current.revision + 1),
            wrapped=True,
            resume_before=progress_cursor,
        )


def _initial_primary_catalog_unallocated(shared_root: Path, route_key: str) -> bool:
    """Return whether route page 0 has never allocated a partition or catalog page."""
    alloc_path = routes.allocator_path(shared_root, route_key)
    try:
        control = read_json(alloc_path)["ready_allocator"]
    except FileNotFoundError:
        return True
    except (OSError, KeyError, TypeError, ValueError):
        return False
    return (
        isinstance(control, dict)
        and control.get("current_catalog_page") == 0
        and control.get("current_partition") is None
        and control.get("next_partition") == 1
        and control.get("primary_state", "active") == "active"
    )


def peek_primary_ready_marker(
    cfg: object,
    project_id: str,
    queue_scope: ReadyScope,
    cursor: ReadyCursor | None,
    budget: SliceBudget,
) -> ReadyPeek:
    """Read one primary-only candidate without touching borrow markers."""
    current = cursor or _default_cursor(project_id, cfg.machine_name, queue_scope)
    if not primary_candidates.is_projection_active(cfg):
        return ReadyPeek(None, current, unresolved=True)
    route_key = routes.route_key(queue_scope, cfg.machine_name)
    primary_route = primary_candidates.route_key(queue_scope, cfg.machine_name)
    page_number = current.catalog_page or 0
    partition_name = current.partition
    after_name = current.after_name
    progress_cursor = current
    while True:
        page_path = routes.catalog_path(cfg.shared_root, route_key, page_number)
        if not budget.can_start_operation(check_deadline=False):
            return ReadyPeek(None, progress_cursor, exhausted=True)
        budget.consume_operation()
        try:
            catalog = read_json(page_path)["ready_catalog"]
            partitions = catalog["partitions"]
            successor = catalog.get("successor")
            if not isinstance(partitions, list) or not all(isinstance(item, str) for item in partitions):
                raise ValueError("primary catalog is invalid.")
        except FileNotFoundError:
            if page_number == 0 and _initial_primary_catalog_unallocated(cfg.shared_root, route_key):
                return ReadyPeek(None, current)
            return ReadyPeek(None, current, unresolved=True)
        except (KeyError, TypeError, ValueError):
            return ReadyPeek(None, current, unresolved=True)
        partition_index = partitions.index(partition_name) if partition_name in partitions else 0
        if partition_name not in partitions:
            after_name = None
        while partition_index < len(partitions):
            partition_name = partitions[partition_index]
            if not budget.can_start_operation(check_deadline=False):
                return ReadyPeek(None, progress_cursor, exhausted=True)
            budget.consume_operation()
            try:
                slots = read_json(
                    routes.partition_record_path(cfg.shared_root, queue_scope, cfg.machine_name, partition_name)
                )["ready_partition"]["slots"]
                if not isinstance(slots, list) or not all(isinstance(item, str) for item in slots):
                    raise ValueError("primary partition is invalid.")
            except (FileNotFoundError, KeyError, TypeError, ValueError):
                return ReadyPeek(None, current, unresolved=True)
            for marker_name in slots[_next_slot_index(slots, after_name) :]:
                if not budget.can_start_operation(check_deadline=False):
                    return ReadyPeek(None, progress_cursor, exhausted=True)
                slot_cursor = ReadyCursor(
                    project_id,
                    cfg.machine_name,
                    queue_scope,
                    page_number,
                    partition_name,
                    marker_name,
                    current.revision + 1,
                )
                budget.consume_operation()
                candidate_path = primary_candidates.candidate_path(
                    cfg, primary_route, marker_name.removesuffix(".json")
                )
                try:
                    candidate = read_json(candidate_path)["primary_ready_candidate"]
                    required = {
                        "schema_version",
                        "task_id",
                        "generation",
                        "queue_scope",
                        "home_machine",
                        "partition",
                        "catalog_page",
                        "marker_name",
                    }
                    if (
                        set(candidate) != required
                        or candidate.get("schema_version") != primary_candidates.PRIMARY_READY_PROTOCOL_VERSION
                        or candidate.get("queue_scope") != queue_scope
                        or not isinstance(candidate.get("task_id"), str)
                        or not candidate["task_id"]
                        or type(candidate.get("generation")) is not int
                        or candidate["generation"] <= 0
                        or not isinstance(candidate.get("home_machine"), str)
                        or not isinstance(candidate.get("partition"), str)
                        or type(candidate.get("catalog_page")) is not int
                        or candidate["catalog_page"] < 0
                        or candidate.get("marker_name") != marker_name
                    ):
                        raise ValueError("primary candidate is invalid.")
                    reference = ReadyMarkerRef(
                        candidate["task_id"],
                        candidate["generation"],
                        queue_scope,
                        candidate["home_machine"],
                        candidate["partition"],
                        candidate["catalog_page"],
                        candidate["marker_name"],
                    )
                except FileNotFoundError:
                    progress_cursor = slot_cursor
                    if not budget.can_start_operation():
                        return ReadyPeek(None, progress_cursor, exhausted=True)
                    continue
                except (KeyError, TypeError, ValueError, OSError):
                    return ReadyPeek(None, current, unresolved=True)
                return ReadyPeek(
                    reference, slot_cursor, resume_before=cursor if progress_cursor == current else progress_cursor
                )
            partition_index += 1
            after_name = None
            if partition_index < len(partitions):
                progress_cursor = replace(
                    current,
                    catalog_page=page_number,
                    partition=partitions[partition_index],
                    after_name=None,
                    revision=current.revision + 1,
                )
                if not budget.can_start_operation():
                    return ReadyPeek(None, progress_cursor, exhausted=True)
        if successor is None:
            return ReadyPeek(
                None,
                ReadyCursor(
                    project_id,
                    cfg.machine_name,
                    queue_scope,
                    0,
                    None,
                    None,
                    current.revision + 1,
                ),
                wrapped=True,
                resume_before=progress_cursor,
            )
        page_number, partition_name, after_name = successor, None, None
        progress_cursor = replace(
            current, catalog_page=successor, partition=None, after_name=None, revision=current.revision + 1
        )
        if not budget.can_start_operation():
            return ReadyPeek(None, progress_cursor, exhausted=True)


def ready_index_revision(cfg: object, queue_scope: ReadyScope) -> str:
    """Return a read-only revision fingerprint for one machine route."""
    route_key = routes.route_key(queue_scope, cfg.machine_name)
    catalog_root = shared_paths(cfg.shared_root)["ready_catalogs"] / route_key
    parts: list[object] = [state.read_ready_index_status(cfg).get("revision")]
    for page_path in sorted(catalog_root.glob("*.json")):
        catalog = read_json(page_path)["ready_catalog"]
        parts.append((catalog["page"], catalog["revision"], tuple(catalog["partitions"])))
        for partition_name in catalog["partitions"]:
            partition_path = routes.partition_record_path(
                cfg.shared_root, queue_scope, cfg.machine_name, partition_name
            )
            partition = read_json(partition_path)["ready_partition"]
            parts.append((partition_name, partition["revision"], tuple(partition["slots"])))
    return repr(parts)


def iter_ready_marker_refs(cfg: object, queue_scope: ReadyScope) -> list[ReadyMarkerRef]:
    """Enumerate ready markers without advancing any dispatch cursor."""
    route_key = routes.route_key(queue_scope, cfg.machine_name)
    catalog_root = shared_paths(cfg.shared_root)["ready_catalogs"] / route_key
    references: list[ReadyMarkerRef] = []
    for page_path in sorted(catalog_root.glob("*.json")):
        catalog = read_json(page_path)["ready_catalog"]
        page_number = catalog["page"]
        for partition_name in catalog["partitions"]:
            partition_path = routes.partition_record_path(
                cfg.shared_root, queue_scope, cfg.machine_name, partition_name
            )
            partition = read_json(partition_path)["ready_partition"]
            for marker_name in partition["slots"]:
                reference, _diagnostic = _reference_from_slot(
                    cfg, queue_scope, page_number, partition_name, marker_name
                )
                if reference is None:
                    continue
                references.append(reference)
    return references
