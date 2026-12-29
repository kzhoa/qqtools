"""Dual-bounded immutable submission pages, manifest CAS cell, and idempotency bindings.

Owns ``SharedIdempotencyLockRank.IDEMPOTENCY = 20`` exclusively. Delegates page
packing, writing, and reading to ``storage.journal`` and canonical digests to
``storage.canonical_json_digest``.
"""

from __future__ import annotations

import hashlib
import re
import secrets
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import IntEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal, NoReturn

from ..kernel import (
    ConflictError,
    Digest,
    FailClosedError,
    GroupName,
    Incarnation,
    Lane,
    MachineName,
    OperationId,
    PlacementMode,
    Revision,
    TaskId,
    TaskPlacement,
    TxId,
    ValidationError,
    VerifiedActor,
    format_utc_seconds,
    is_valid_utc_timestamp,
    require_bounded_utf8,
    require_strict_bool,
    require_strict_int,
)
from ..storage import (
    AlreadyExistsError,
    CellReadEmpty,
    CellReadIndeterminate,
    CellReadPresent,
    CellSnapshot,
    DurableStore,
    Lost,
    MutationFence,
    PageBudget,
    RecordSizeError,
    StagingArea,
    StorageError,
    StrictJsonError,
    Unknown,
    VersionedCasCell,
    Won,
    canonical_json_bytes,
    canonical_json_digest,
    encoded_json_size,
    fenced_mutations,
    pack_pages,
    read_immutable_page,
    require_mapping_exact_keys,
    sha256_bytes,
    write_immutable_page,
)
from ._common import ACTOR_KEYS as _ACTOR_KEYS
from ._common import CAS_ENVELOPE_OVERHEAD_BYTES as _CAS_ENVELOPE_OVERHEAD_BYTES
from ._common import empty_mapping as _empty_mapping
from ._common import fail_closed as _fail
from ._common import freeze_json as _freeze_json
from ._common import normalize_utc as _normalize_utc
from ._common import require_type as _req_type
from ._common import thaw_json as _thaw_json
from .blobs import ProjectBlobStore, format_blob_ref, parse_blob_ref
from .events import ProjectReasonCode, project_reason
from .format import FORMAT_VERSION
from .layout import IDEMPOTENCY_MAX_BYTES, SUBMISSION_MANIFEST_MAX_BYTES, SUBMISSION_PAGE_MAX_BYTES, ProjectLayout
from .locks import ProjectLockManager
from .task_cell import TASK_DEPENDS_ON_MAX_BYTES, TASK_DEPENDS_ON_MAX_ITEMS, TASK_SPEC_INLINE_MAX_BYTES, TaskSpecRef

MAX_SUBMISSION_PAGE_ITEMS: Final[int] = 64
MAX_SUBMISSION_PAGE_BYTES: Final[int] = SUBMISSION_PAGE_MAX_BYTES
MAX_SUBMISSION_DIRECT_PAGES: Final[int] = 64

SubmissionManifestState = Literal["PREPARED", "COMMITTED", "ABORTED"]
SubmissionPositionIntent = Literal["back", "front"]

_MANIFEST_KIND: Final[str] = "submission_manifest"
_PAGE_KIND: Final[str] = "submission_page"
_INDEX_KIND: Final[str] = "submission_page_index"
_IDEMPOTENCY_KIND: Final[str] = "submission_idempotency"
_DEPENDS_BLOB_KIND: Final[str] = "task_depends_on"
_DEPENDS_BLOB_KEYS: Final[frozenset[str]] = frozenset({"schema_format", "kind", "task_id", "depends_on_task_ids"})
_INDEX_ROOT_REF: Final[str] = "pages/index.json"
_MAX_INDEX_DEPTH: Final[int] = 8
_VALID_MANIFEST_STATES: Final[frozenset[str]] = frozenset({"PREPARED", "COMMITTED", "ABORTED"})
_TERMINAL_MANIFEST_STATES: Final[frozenset[str]] = frozenset({"COMMITTED", "ABORTED"})
_VALID_POSITION_INTENTS: Final[frozenset[str]] = frozenset({"back", "front"})
_PAGE_REF_RE: Final[re.Pattern[str]] = re.compile(r"^pages/p([0-9]{6})\.json\Z", re.ASCII)
_INDEX_SHARD_REF_RE: Final[re.Pattern[str]] = re.compile(r"^pages/index\.l([0-9]+)\.p([0-9]{6})\.json\Z", re.ASCII)
_PLAN_ITEM_KEYS: Final[frozenset[str]] = frozenset(
    {
        "task_id",
        "name",
        "group_seq_offset",
        "placement",
        "spec_ref",
        "depends_on_task_ids",
        "depends_on_blob_ref",
        "rank_offset",
    }
)
_PLAN_ITEM_OPTIONAL_KEYS: Final[frozenset[str]] = frozenset({"expedited"})
_PAGE_REF_KEYS: Final[frozenset[str]] = frozenset({"page_index", "ref", "item_count", "digest"})
_INDEX_SHARD_REF_KEYS: Final[frozenset[str]] = frozenset({"shard_index", "ref", "item_count", "digest"})
_PAGE_ENVELOPE_KEYS: Final[frozenset[str]] = frozenset({"schema_format", "kind", "op_id", "page_index", "items"})
_INDEX_ENVELOPE_KEYS: Final[frozenset[str]] = frozenset(
    {"schema_format", "kind", "op_id", "total_pages", "plan_root_digest", "level", "items", "item_count"}
)
_MANIFEST_PAYLOAD_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_format",
        "kind",
        "operation_id",
        "idempotency_key",
        "raw_request_digest",
        "semantic_digest",
        "state",
        "prepared_rev",
        "target_group",
        "create_group",
        "worker_delta",
        "position_intent",
        "total_tasks",
        "page_count",
        "plan_root_digest",
        "pages",
        "pages_index_ref",
        "pages_index_digest",
        "allocated_rank_range",
        "group_seq_range",
        "dependency_graph_rev",
        "committed_at",
        "aborted_reason",
        "updated_at",
        "actor",
    }
)
_MANIFEST_OPTIONAL_PAYLOAD_KEYS: Final[frozenset[str]] = frozenset(
    {"resolved_group_live_progress", "expected_active_workers"}
)
_IDEMPOTENCY_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_format",
        "kind",
        "key_digest",
        "operation_id",
        "semantic_digest",
        "raw_request_digest",
        "created_at",
    }
)
_RANK_RANGE_KEYS: Final[frozenset[str]] = frozenset({"start", "end"})
_GROUP_SEQ_RANGE_KEYS: Final[frozenset[str]] = frozenset({"seq_start", "seq_end"})


class SharedIdempotencyLockRank(IntEnum):
    """Shared lock rank owned exclusively by ``project/submission_pages.py``."""

    IDEMPOTENCY = 20


def _req_keys(data: object, expected: frozenset[str], record_type: str) -> Mapping[str, Any]:
    try:
        return require_mapping_exact_keys(data, expected, record_type=record_type)
    except StrictJsonError as exc:
        _fail("corrupt_submission_record", str(exc))


def _coerce_op_id(value: OperationId | str) -> OperationId:
    return value if type(value) is OperationId else OperationId(value)


def _coerce_digest(value: Digest | str) -> Digest:
    return value if type(value) is Digest else Digest(value)


def _coerce_task_id(value: TaskId | str) -> TaskId:
    return value if type(value) is TaskId else TaskId(value)


def _coerce_group_name(value: GroupName | str | None) -> GroupName | None:
    if value is None:
        return None
    return value if type(value) is GroupName else GroupName(value)


def _freeze_worker_delta(value: object) -> Mapping[str, Mapping[str, Any]]:
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise ValidationError("invalid_worker_delta", "worker_delta must be a Mapping.")
    result: dict[str, Mapping[str, Any]] = {}
    for machine, entry in sorted(value.items()):
        if type(machine) is not str or not machine:
            raise ValidationError("invalid_worker_delta", f"Invalid machine key in worker_delta: {machine!r}.")
        if not isinstance(entry, Mapping):
            raise ValidationError("invalid_worker_delta", f"worker_delta[{machine!r}] must be a Mapping.")
        frozen_entry = _freeze_json(entry, f"worker_delta.{machine}")
        canonical_json_bytes(_thaw_json(frozen_entry), record_type="worker_delta")
        result[machine] = frozen_entry
    return MappingProxyType(result)


def _freeze_actor(value: VerifiedActor | Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    if value is None:
        return None
    if type(value) is VerifiedActor:
        return MappingProxyType(
            {
                "principal": value.principal.value,
                "machine_name": value.machine_name.value,
                "runtime_id": None if value.runtime_id is None else value.runtime_id.value,
            }
        )
    if isinstance(value, Mapping):
        mapping = _req_keys(value, _ACTOR_KEYS, "submission_actor")
        principal = require_bounded_utf8(mapping["principal"], "actor.principal", max_bytes=64)
        machine_name = require_bounded_utf8(mapping["machine_name"], "actor.machine_name", max_bytes=128)
        raw_rt = mapping["runtime_id"]
        runtime_id = None if raw_rt is None else require_bounded_utf8(raw_rt, "actor.runtime_id", max_bytes=128)
        return MappingProxyType({"principal": principal, "machine_name": machine_name, "runtime_id": runtime_id})
    raise ValidationError("invalid_actor", f"Expected VerifiedActor, Mapping, or None, got {type(value).__name__}.")


def _validate_int_range(value: object, keys: frozenset[str], name: str, *, min_start: int | None = None) -> Any:
    if value is None:
        return None
    mapping = _req_keys(value, keys, name)
    k_start, k_end = ("start", "end") if "start" in keys else ("seq_start", "seq_end")
    start = require_strict_int(mapping[k_start], f"{name}.{k_start}", min_value=min_start)
    end = require_strict_int(mapping[k_end], f"{name}.{k_end}", min_value=start)
    return MappingProxyType({k_start: start, k_end: end})


def _validate_page_ref_str(raw: object) -> tuple[str, int]:
    if type(raw) is not str or ".." in raw:
        raise ValidationError("invalid_submission_page_ref", f"Unsafe submission page ref: {raw!r}.")
    match = _PAGE_REF_RE.fullmatch(raw)
    if match is None:
        raise ValidationError("invalid_submission_page_ref", f"Expected 'pages/p<6d>.json', got {raw!r}.")
    return raw, int(match.group(1))


def _validate_index_ref_str(raw: object) -> str:
    if type(raw) is not str or ".." in raw:
        raise ValidationError("invalid_index_ref", f"Unsafe submission index ref: {raw!r}.")
    if raw == _INDEX_ROOT_REF or _INDEX_SHARD_REF_RE.fullmatch(raw) is not None:
        return raw
    raise ValidationError("invalid_index_ref", f"Invalid submission index ref: {raw!r}.")


def submission_page_ref_path(page_index: int) -> str:
    """Return the canonical relative path ``pages/p<idx:06d>.json`` for ``page_index``."""
    idx = require_strict_int(page_index, "page_index", min_value=0)
    if idx > 999_999:
        raise ValidationError("invalid_page_index", f"page_index exceeds 6-digit limit: {idx}.")
    return f"pages/p{idx:06d}.json"


def _index_shard_ref_path(level: int, shard_index: int) -> str:
    return f"pages/index.l{level}.p{shard_index:06d}.json"


def compute_idempotency_key_digest(idempotency_key: str) -> Digest:
    """Return the canonical SHA-256 ``Digest`` of ``idempotency_key``."""
    checked = require_bounded_utf8(idempotency_key, "idempotency_key", max_bytes=512, allow_empty=False)
    return Digest(canonical_json_digest(checked))


def compute_plan_root_digest(page_refs: Sequence[SubmissionPageRef]) -> Digest:
    """Compute the canonical SHA-256 digest over ordered page digests."""
    if isinstance(page_refs, (str, bytes, bytearray)) or not isinstance(page_refs, Sequence):
        raise ValidationError("invalid_page_refs", "page_refs must be a sequence of SubmissionPageRef.")
    ordered = sorted(page_refs, key=lambda ref: ref.page_index)
    for expected_idx, ref in enumerate(ordered):
        _req_type("page_ref", ref, SubmissionPageRef)
        if ref.page_index != expected_idx:
            raise ValidationError(
                "invalid_page_refs",
                f"page_refs indices must be contiguous starting at 0; expected {expected_idx}, got {ref.page_index}.",
            )
    return Digest(canonical_json_digest([ref.digest.value for ref in ordered]))


def _encode_placement(placement: TaskPlacement) -> dict[str, Any]:
    return {
        "mode": placement.mode.value,
        "machines": [m.value for m in placement.machines],
    }


def _decode_placement(data: object) -> TaskPlacement:
    mapping = _req_keys(data, frozenset({"mode", "machines"}), "task_placement")
    raw_machines = mapping["machines"]
    if type(raw_machines) is not list:
        raise ValidationError("invalid_placement_machines", "placement.machines must be a JSON array.")
    return TaskPlacement(
        mode=PlacementMode(mapping["mode"]),
        machines=tuple(MachineName(item) for item in raw_machines),
    )


def _validate_depends_ids(
    values: Sequence[TaskId],
    task_id: TaskId,
    *,
    sort_unique: bool = False,
) -> tuple[TaskId, ...]:
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
        raise ValidationError("invalid_depends_on", "depends_on_task_ids must be a sequence of TaskId.")
    coerced = [_coerce_task_id(item) for item in values]
    for item in coerced:
        if item == task_id:
            raise ValidationError("self_dependency", f"Task {task_id.value!r} cannot depend on itself.")
    if sort_unique:
        return tuple(sorted(set(coerced)))
    for prev, curr in zip(coerced, coerced[1:], strict=False):
        if prev >= curr:
            raise ValidationError("invalid_depends_on", "depends_on_task_ids must be sorted and unique.")
    return tuple(coerced)


@dataclass(frozen=True, slots=True)
class SubmissionTaskPlanItem:
    """One bounded task entry persisted inside an immutable submission page."""

    task_id: TaskId
    name: str
    group_seq_offset: int | None
    placement: TaskPlacement
    spec_ref: TaskSpecRef
    depends_on_task_ids: tuple[TaskId, ...] = ()
    depends_on_blob_ref: str | None = None
    rank_offset: int = 0
    expedited: bool = False

    def __post_init__(self) -> None:
        _req_type("task_id", self.task_id, TaskId)
        require_bounded_utf8(self.name, "name", max_bytes=256, allow_empty=False)
        if self.group_seq_offset is not None:
            require_strict_int(self.group_seq_offset, "group_seq_offset", min_value=0)
        _req_type("placement", self.placement, TaskPlacement)
        _req_type("spec_ref", self.spec_ref, TaskSpecRef)
        deps = _validate_depends_ids(self.depends_on_task_ids, self.task_id)
        if self.depends_on_blob_ref is not None:
            parse_blob_ref(self.depends_on_blob_ref)
            if deps:
                raise ValidationError(
                    "invalid_depends_on",
                    "depends_on_task_ids and depends_on_blob_ref are mutually exclusive.",
                )
        if len(deps) > TASK_DEPENDS_ON_MAX_ITEMS:
            raise RecordSizeError("depends_on_task_ids.items", len(deps), TASK_DEPENDS_ON_MAX_ITEMS)
        dep_bytes = encoded_json_size([tid.value for tid in deps])
        if dep_bytes > TASK_DEPENDS_ON_MAX_BYTES:
            raise RecordSizeError("depends_on_task_ids.bytes", dep_bytes, TASK_DEPENDS_ON_MAX_BYTES)
        object.__setattr__(self, "depends_on_task_ids", deps)
        require_strict_int(self.rank_offset, "rank_offset", min_value=0)
        require_strict_bool(self.expedited, "expedited")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "task_id": self.task_id.value,
            "name": self.name,
            "group_seq_offset": self.group_seq_offset,
            "placement": _encode_placement(self.placement),
            "spec_ref": self.spec_ref.to_dict(),
            "depends_on_task_ids": [tid.value for tid in self.depends_on_task_ids],
            "depends_on_blob_ref": self.depends_on_blob_ref,
            "rank_offset": self.rank_offset,
        }
        if self.expedited:
            payload["expedited"] = True
        return payload

    @classmethod
    def from_dict(cls, data: object) -> SubmissionTaskPlanItem:
        try:
            mapping = require_mapping_exact_keys(
                data,
                _PLAN_ITEM_KEYS,
                optional=_PLAN_ITEM_OPTIONAL_KEYS,
                record_type="submission_plan_item",
            )
        except StrictJsonError as exc:
            _fail("corrupt_submission_record", str(exc))
        try:
            task_id = TaskId(mapping["task_id"])
            raw_deps = mapping["depends_on_task_ids"]
            if type(raw_deps) is not list:
                raise ValidationError("invalid_depends_on", "depends_on_task_ids must be a JSON array.")
            return cls(
                task_id=task_id,
                name=mapping["name"],
                group_seq_offset=mapping["group_seq_offset"],
                placement=_decode_placement(mapping["placement"]),
                spec_ref=TaskSpecRef.from_dict(mapping["spec_ref"]),
                depends_on_task_ids=tuple(TaskId(item) for item in raw_deps),
                depends_on_blob_ref=mapping["depends_on_blob_ref"],
                rank_offset=mapping["rank_offset"],
                expedited=mapping.get("expedited", False),
            )
        except FailClosedError:
            raise
        except (ValidationError, RecordSizeError, ValueError, TypeError) as exc:
            _fail("corrupt_submission_plan_item", str(exc))


@dataclass(frozen=True, slots=True)
class SubmissionPageRef:
    """Bounded pointer to one immutable submission page under ``pages/``."""

    page_index: int
    ref: str
    item_count: int
    digest: Digest

    def __post_init__(self) -> None:
        idx = require_strict_int(self.page_index, "page_index", min_value=0)
        ref_str, ref_idx = _validate_page_ref_str(self.ref)
        if ref_idx != idx:
            raise ValidationError(
                "page_index_ref_mismatch",
                f"page_index {idx} does not match ref {ref_str!r}.",
            )
        require_strict_int(self.item_count, "item_count", min_value=1)
        if self.item_count > MAX_SUBMISSION_PAGE_ITEMS:
            raise RecordSizeError("submission_page_items", self.item_count, MAX_SUBMISSION_PAGE_ITEMS)
        _req_type("digest", self.digest, Digest)

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_index": self.page_index,
            "ref": self.ref,
            "item_count": self.item_count,
            "digest": self.digest.value,
        }

    @classmethod
    def from_dict(cls, data: object) -> SubmissionPageRef:
        mapping = _req_keys(data, _PAGE_REF_KEYS, "submission_page_ref")
        try:
            return cls(
                page_index=mapping["page_index"],
                ref=mapping["ref"],
                item_count=mapping["item_count"],
                digest=Digest(mapping["digest"]),
            )
        except FailClosedError:
            raise
        except (ValidationError, RecordSizeError, ValueError, TypeError) as exc:
            _fail("corrupt_submission_page_ref", str(exc))


@dataclass(frozen=True, slots=True)
class SubmissionPage:
    """Decoded immutable submission page satisfying both item and byte budgets."""

    op_id: OperationId
    page_index: int
    items: tuple[SubmissionTaskPlanItem, ...]
    digest: Digest | None = None
    byte_size: int | None = None
    schema_format: int = FORMAT_VERSION

    def __post_init__(self) -> None:
        if require_strict_int(self.schema_format, "schema_format") != FORMAT_VERSION:
            raise ValidationError("unsupported_project_format", f"Expected Format-{FORMAT_VERSION}.")
        _req_type("op_id", self.op_id, OperationId)
        require_strict_int(self.page_index, "page_index", min_value=0)
        if isinstance(self.items, (str, bytes, bytearray)) or not isinstance(self.items, Sequence):
            raise ValidationError("invalid_submission_page_items", "items must be a sequence.")
        items_tuple = tuple(self.items)
        if any(type(item) is not SubmissionTaskPlanItem for item in items_tuple):
            raise ValidationError("invalid_submission_page_items", "items entries must be SubmissionTaskPlanItem.")
        if not items_tuple:
            raise ValidationError("empty_submission_page", "SubmissionPage.items must be non-empty.")
        if len(items_tuple) > MAX_SUBMISSION_PAGE_ITEMS:
            raise RecordSizeError("submission_page_items", len(items_tuple), MAX_SUBMISSION_PAGE_ITEMS)
        object.__setattr__(self, "items", items_tuple)
        _req_type("digest", self.digest, Digest, optional=True)
        if self.byte_size is not None:
            size = require_strict_int(self.byte_size, "byte_size", min_value=1)
            if size > MAX_SUBMISSION_PAGE_BYTES:
                raise RecordSizeError("submission_page", size, MAX_SUBMISSION_PAGE_BYTES)

    def to_envelope(self) -> dict[str, Any]:
        return {
            "schema_format": self.schema_format,
            "kind": _PAGE_KIND,
            "op_id": self.op_id.value,
            "page_index": self.page_index,
            "items": [item.to_dict() for item in self.items],
        }

    @classmethod
    def from_envelope(
        cls,
        data: object,
        *,
        expected_op_id: OperationId | None = None,
        expected_page_index: int | None = None,
        digest: Digest | None = None,
        byte_size: int | None = None,
    ) -> SubmissionPage:
        mapping = _req_keys(data, _PAGE_ENVELOPE_KEYS, "submission_page")
        if mapping["schema_format"] != FORMAT_VERSION or mapping["kind"] != _PAGE_KIND:
            _fail(
                "corrupt_submission_page",
                f"Expected Format-{FORMAT_VERSION} kind={_PAGE_KIND!r}.",
                ProjectReasonCode.SCHEMA_VERSION_MISMATCH,
            )
        raw_items = mapping["items"]
        if type(raw_items) is not list:
            _fail("corrupt_submission_page", "Submission page items must be a JSON array.")
        try:
            page = cls(
                op_id=OperationId(mapping["op_id"]),
                page_index=mapping["page_index"],
                items=tuple(SubmissionTaskPlanItem.from_dict(item) for item in raw_items),
                digest=digest,
                byte_size=byte_size,
                schema_format=mapping["schema_format"],
            )
        except FailClosedError:
            raise
        except (ValidationError, RecordSizeError, ValueError, TypeError) as exc:
            _fail("corrupt_submission_page", str(exc))
        if expected_op_id is not None and page.op_id != expected_op_id:
            _fail(
                "submission_page_mismatch",
                f"Page op_id {page.op_id.value!r} != expected {expected_op_id.value!r}.",
            )
        if expected_page_index is not None and page.page_index != expected_page_index:
            _fail(
                "submission_page_mismatch",
                f"Page index {page.page_index} != expected {expected_page_index}.",
            )
        return page


@dataclass(frozen=True, slots=True)
class SubmissionPageIndex:
    """Resolved secondary index tree rooted at ``pages/index.json`` for ``> 64`` pages."""

    op_id: OperationId
    total_pages: int
    page_refs: tuple[SubmissionPageRef, ...]
    plan_root_digest: Digest
    index_digest: Digest
    index_ref: str = _INDEX_ROOT_REF
    shard_count: int = 0
    schema_format: int = FORMAT_VERSION

    def __post_init__(self) -> None:
        if require_strict_int(self.schema_format, "schema_format") != FORMAT_VERSION:
            raise ValidationError("unsupported_project_format", f"Expected Format-{FORMAT_VERSION}.")
        _req_type("op_id", self.op_id, OperationId)
        total = require_strict_int(self.total_pages, "total_pages", min_value=1)
        refs = tuple(self.page_refs)
        if len(refs) != total:
            raise ValidationError("index_page_count_mismatch", f"len(page_refs)={len(refs)} != total_pages={total}.")
        computed_root = compute_plan_root_digest(refs)
        _req_type("plan_root_digest", self.plan_root_digest, Digest)
        if self.plan_root_digest != computed_root:
            raise ValidationError(
                "plan_root_digest_mismatch",
                f"Expected {computed_root.value}, got {self.plan_root_digest.value}.",
            )
        _req_type("index_digest", self.index_digest, Digest)
        if self.index_ref != _INDEX_ROOT_REF:
            raise ValidationError("invalid_index_ref", f"Root index_ref must be {_INDEX_ROOT_REF!r}.")
        require_strict_int(self.shard_count, "shard_count", min_value=0)
        object.__setattr__(self, "page_refs", refs)


@dataclass(frozen=True, slots=True)
class SubmissionManifest:
    """Authoritative ``operations/submissions/<op_id>/manifest/`` CAS cell state."""

    operation_id: OperationId
    idempotency_key: str
    raw_request_digest: Digest
    semantic_digest: Digest
    state: SubmissionManifestState
    prepared_rev: int
    target_group: GroupName | None
    create_group: bool
    worker_delta: Mapping[str, Mapping[str, Any]] = field(default_factory=_empty_mapping)
    expected_active_workers: tuple[str, ...] | None = None
    position_intent: SubmissionPositionIntent = "back"
    total_tasks: int = 0
    page_count: int = 0
    plan_root_digest: Digest = field(default_factory=lambda: Digest(canonical_json_digest([])))
    pages: tuple[SubmissionPageRef, ...] = ()
    pages_index_ref: str | None = None
    pages_index_digest: Digest | None = None
    allocated_rank_range: Mapping[str, int] | None = None
    group_seq_range: Mapping[str, int] | None = None
    resolved_group_live_progress: bool | None = None
    dependency_graph_rev: int | None = None
    committed_at: str | None = None
    aborted_reason: str | None = None
    updated_at: str | None = None
    actor: Mapping[str, Any] | None = None
    rev: Revision | None = None
    cell_incarnation: Incarnation | None = None

    def __post_init__(self) -> None:
        _req_type("operation_id", self.operation_id, OperationId)
        require_bounded_utf8(self.idempotency_key, "idempotency_key", max_bytes=512, allow_empty=False)
        _req_type("raw_request_digest", self.raw_request_digest, Digest)
        _req_type("semantic_digest", self.semantic_digest, Digest)
        if type(self.state) is not str or self.state not in _VALID_MANIFEST_STATES:
            raise ValidationError("invalid_manifest_state", f"Invalid state: {self.state!r}.")
        require_strict_int(self.prepared_rev, "prepared_rev", min_value=1)
        _req_type("target_group", self.target_group, GroupName, optional=True)
        require_strict_bool(self.create_group, "create_group")
        object.__setattr__(self, "worker_delta", _freeze_worker_delta(self.worker_delta))
        if self.expected_active_workers is not None:
            if isinstance(self.expected_active_workers, (str, bytes, bytearray)) or not isinstance(
                self.expected_active_workers, Sequence
            ):
                raise ValidationError("invalid_workers", "expected_active_workers must be a sequence of machine names.")
            norm_expected = tuple(sorted({MachineName(str(m)).value for m in self.expected_active_workers}))
            if not norm_expected:
                raise ValidationError("invalid_workers", "expected_active_workers must not be empty.")
            object.__setattr__(self, "expected_active_workers", norm_expected)
        if type(self.position_intent) is not str or self.position_intent not in _VALID_POSITION_INTENTS:
            raise ValidationError("invalid_position_intent", f"Invalid position_intent: {self.position_intent!r}.")
        total_tasks = require_strict_int(self.total_tasks, "total_tasks", min_value=0)
        page_count = require_strict_int(self.page_count, "page_count", min_value=0)
        _req_type("plan_root_digest", self.plan_root_digest, Digest)

        if isinstance(self.pages, (str, bytes, bytearray)) or not isinstance(self.pages, Sequence):
            raise ValidationError("invalid_pages", "pages must be a sequence of SubmissionPageRef.")
        pages_tuple = tuple(self.pages)
        if any(type(ref) is not SubmissionPageRef for ref in pages_tuple):
            raise ValidationError("invalid_pages", "pages entries must be SubmissionPageRef.")
        if page_count <= MAX_SUBMISSION_DIRECT_PAGES:
            if len(pages_tuple) != page_count:
                raise ValidationError(
                    "manifest_page_count_mismatch",
                    f"Inline len(pages)={len(pages_tuple)} != page_count={page_count}.",
                )
            if self.pages_index_ref is not None or self.pages_index_digest is not None:
                raise ValidationError(
                    "manifest_unexpected_index",
                    f"pages_index_ref must be None when page_count <= {MAX_SUBMISSION_DIRECT_PAGES}.",
                )
            if compute_plan_root_digest(pages_tuple) != self.plan_root_digest:
                raise ValidationError("plan_root_digest_mismatch", "Inline pages digest mismatch.")
            if sum(ref.item_count for ref in pages_tuple) != total_tasks:
                raise ValidationError("manifest_task_count_mismatch", "Inline page item sums disagree with total.")
        else:
            if pages_tuple:
                raise ValidationError(
                    "manifest_inline_pages_overflow",
                    f"Direct pages must be empty when page_count > {MAX_SUBMISSION_DIRECT_PAGES}.",
                )
            if self.pages_index_ref != _INDEX_ROOT_REF or type(self.pages_index_digest) is not Digest:
                raise ValidationError(
                    "manifest_missing_index",
                    f"page_count > {MAX_SUBMISSION_DIRECT_PAGES} requires pages_index_ref={_INDEX_ROOT_REF!r} "
                    "and pages_index_digest.",
                )
        object.__setattr__(self, "pages", pages_tuple)

        object.__setattr__(
            self,
            "allocated_rank_range",
            _validate_int_range(self.allocated_rank_range, _RANK_RANGE_KEYS, "allocated_rank_range"),
        )
        object.__setattr__(
            self,
            "group_seq_range",
            _validate_int_range(self.group_seq_range, _GROUP_SEQ_RANGE_KEYS, "group_seq_range", min_start=1),
        )
        if self.resolved_group_live_progress is not None:
            require_strict_bool(self.resolved_group_live_progress, "resolved_group_live_progress")
        if self.dependency_graph_rev is not None:
            require_strict_int(self.dependency_graph_rev, "dependency_graph_rev", min_value=0)
        if self.committed_at is not None and not is_valid_utc_timestamp(self.committed_at):
            raise ValidationError("invalid_committed_at", f"committed_at must be strict UTC: {self.committed_at!r}.")
        if self.aborted_reason is not None:
            require_bounded_utf8(self.aborted_reason, "aborted_reason", max_bytes=256, allow_empty=False)
        if self.state == "PREPARED" and (self.committed_at is not None or self.aborted_reason is not None):
            raise ValidationError("invalid_manifest_state", "PREPARED manifest cannot set committed_at/aborted_reason.")
        if self.state == "COMMITTED" and (self.committed_at is None or self.aborted_reason is not None):
            raise ValidationError(
                "invalid_manifest_state",
                "COMMITTED manifest requires committed_at and aborted_reason=None.",
            )
        if self.state == "ABORTED" and self.committed_at is not None:
            raise ValidationError("invalid_manifest_state", "ABORTED manifest cannot set committed_at.")
        if self.updated_at is not None and not is_valid_utc_timestamp(self.updated_at):
            raise ValidationError("invalid_updated_at", f"updated_at must be strict UTC: {self.updated_at!r}.")
        if self.actor is not None:
            object.__setattr__(self, "actor", _freeze_actor(self.actor))
        _req_type("rev", self.rev, Revision, optional=True)
        _req_type("cell_incarnation", self.cell_incarnation, Incarnation, optional=True)

        encoded_size = len(canonical_json_bytes(self.to_payload(), record_type="submission_manifest"))
        if encoded_size > SUBMISSION_MANIFEST_MAX_BYTES - _CAS_ENVELOPE_OVERHEAD_BYTES:
            raise RecordSizeError(
                "submission_manifest",
                encoded_size + _CAS_ENVELOPE_OVERHEAD_BYTES,
                SUBMISSION_MANIFEST_MAX_BYTES,
            )

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_format": FORMAT_VERSION,
            "kind": _MANIFEST_KIND,
            "operation_id": self.operation_id.value,
            "idempotency_key": self.idempotency_key,
            "raw_request_digest": self.raw_request_digest.value,
            "semantic_digest": self.semantic_digest.value,
            "state": self.state,
            "prepared_rev": self.prepared_rev,
            "target_group": None if self.target_group is None else self.target_group.value,
            "create_group": self.create_group,
            "worker_delta": _thaw_json(self.worker_delta),
            "position_intent": self.position_intent,
            "total_tasks": self.total_tasks,
            "page_count": self.page_count,
            "plan_root_digest": self.plan_root_digest.value,
            "pages": [ref.to_dict() for ref in self.pages],
            "pages_index_ref": self.pages_index_ref,
            "pages_index_digest": None if self.pages_index_digest is None else self.pages_index_digest.value,
            "allocated_rank_range": None if self.allocated_rank_range is None else dict(self.allocated_rank_range),
            "group_seq_range": None if self.group_seq_range is None else dict(self.group_seq_range),
            "dependency_graph_rev": self.dependency_graph_rev,
            "committed_at": self.committed_at,
            "aborted_reason": self.aborted_reason,
            "updated_at": self.updated_at,
            "actor": None if self.actor is None else dict(self.actor),
        }
        if self.resolved_group_live_progress is not None:
            payload["resolved_group_live_progress"] = self.resolved_group_live_progress
        if self.expected_active_workers is not None:
            payload["expected_active_workers"] = list(self.expected_active_workers)
        return payload

    @classmethod
    def from_cell_snapshot(cls, snapshot: CellSnapshot) -> SubmissionManifest:
        if not isinstance(snapshot.payload, Mapping):
            _fail("corrupt_submission_manifest", "submission_manifest must be a JSON object.")
        extra_keys = set(snapshot.payload.keys()) - (_MANIFEST_PAYLOAD_KEYS | _MANIFEST_OPTIONAL_PAYLOAD_KEYS)
        missing_keys = _MANIFEST_PAYLOAD_KEYS - set(snapshot.payload.keys())
        if extra_keys or missing_keys:
            _fail(
                "corrupt_submission_manifest",
                f"submission_manifest key mismatch (missing={sorted(missing_keys)}, extra={sorted(extra_keys)}).",
            )
        mapping = snapshot.payload
        if mapping["schema_format"] != FORMAT_VERSION or mapping["kind"] != _MANIFEST_KIND:
            _fail(
                "corrupt_submission_manifest",
                f"Expected Format-{FORMAT_VERSION} kind={_MANIFEST_KIND!r}.",
                ProjectReasonCode.SCHEMA_VERSION_MISMATCH,
            )
        raw_pages = mapping["pages"]
        if type(raw_pages) not in (list, tuple):
            _fail("corrupt_submission_manifest", "manifest pages must be a JSON array.")
        try:
            return cls(
                operation_id=OperationId(mapping["operation_id"]),
                idempotency_key=mapping["idempotency_key"],
                raw_request_digest=Digest(mapping["raw_request_digest"]),
                semantic_digest=Digest(mapping["semantic_digest"]),
                state=mapping["state"],
                prepared_rev=mapping["prepared_rev"],
                target_group=None if mapping["target_group"] is None else GroupName(mapping["target_group"]),
                create_group=mapping["create_group"],
                worker_delta=mapping["worker_delta"],
                expected_active_workers=mapping.get("expected_active_workers"),
                position_intent=mapping["position_intent"],
                total_tasks=mapping["total_tasks"],
                page_count=mapping["page_count"],
                plan_root_digest=Digest(mapping["plan_root_digest"]),
                pages=tuple(SubmissionPageRef.from_dict(ref) for ref in raw_pages),
                pages_index_ref=mapping["pages_index_ref"],
                pages_index_digest=(
                    None if mapping["pages_index_digest"] is None else Digest(mapping["pages_index_digest"])
                ),
                allocated_rank_range=mapping["allocated_rank_range"],
                group_seq_range=mapping["group_seq_range"],
                resolved_group_live_progress=mapping.get("resolved_group_live_progress"),
                dependency_graph_rev=mapping["dependency_graph_rev"],
                committed_at=mapping["committed_at"],
                aborted_reason=mapping["aborted_reason"],
                updated_at=mapping["updated_at"],
                actor=mapping["actor"],
                rev=Revision(snapshot.rev),
                cell_incarnation=Incarnation(snapshot.cell_incarnation),
            )
        except FailClosedError:
            raise
        except (ValidationError, RecordSizeError, ValueError, TypeError) as exc:
            _fail("corrupt_submission_manifest", str(exc))


@dataclass(frozen=True, slots=True)
class IdempotencyBinding:
    """Create-If-Absent record at ``idempotency/submissions/<key_digest>.json`` (``<= 2 KiB``)."""

    key_digest: Digest
    operation_id: OperationId
    semantic_digest: Digest
    raw_request_digest: Digest
    created_at: str
    schema_format: int = FORMAT_VERSION

    def __post_init__(self) -> None:
        if require_strict_int(self.schema_format, "schema_format") != FORMAT_VERSION:
            raise ValidationError("unsupported_project_format", f"Expected Format-{FORMAT_VERSION}.")
        _req_type("key_digest", self.key_digest, Digest)
        _req_type("operation_id", self.operation_id, OperationId)
        _req_type("semantic_digest", self.semantic_digest, Digest)
        _req_type("raw_request_digest", self.raw_request_digest, Digest)
        if not is_valid_utc_timestamp(self.created_at):
            raise ValidationError("invalid_created_at", f"created_at must be strict UTC: {self.created_at!r}.")
        canonical_json_bytes(self.to_dict(), max_bytes=IDEMPOTENCY_MAX_BYTES, record_type="idempotency_binding")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_format": self.schema_format,
            "kind": _IDEMPOTENCY_KIND,
            "key_digest": self.key_digest.value,
            "operation_id": self.operation_id.value,
            "semantic_digest": self.semantic_digest.value,
            "raw_request_digest": self.raw_request_digest.value,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: object) -> IdempotencyBinding:
        mapping = _req_keys(data, _IDEMPOTENCY_KEYS, "idempotency_binding")
        if mapping["schema_format"] != FORMAT_VERSION or mapping["kind"] != _IDEMPOTENCY_KIND:
            _fail(
                "corrupt_idempotency_binding",
                f"Expected Format-{FORMAT_VERSION} kind={_IDEMPOTENCY_KIND!r}.",
                ProjectReasonCode.SCHEMA_VERSION_MISMATCH,
            )
        try:
            return cls(
                key_digest=Digest(mapping["key_digest"]),
                operation_id=OperationId(mapping["operation_id"]),
                semantic_digest=Digest(mapping["semantic_digest"]),
                raw_request_digest=Digest(mapping["raw_request_digest"]),
                created_at=mapping["created_at"],
                schema_format=mapping["schema_format"],
            )
        except FailClosedError:
            raise
        except (ValidationError, RecordSizeError, ValueError, TypeError) as exc:
            _fail("corrupt_idempotency_binding", str(exc))


def compute_submission_semantic_digest(
    *,
    target_group: GroupName | str | None,
    create_group: bool,
    worker_delta: Mapping[str, Mapping[str, Any]] | None,
    position_intent: SubmissionPositionIntent,
    items: Sequence[SubmissionTaskPlanItem],
) -> Digest:
    """Compute the canonical SHA-256 semantic digest for a normalized submission plan."""
    group = _coerce_group_name(target_group)
    require_strict_bool(create_group, "create_group")
    if type(position_intent) is not str or position_intent not in _VALID_POSITION_INTENTS:
        raise ValidationError("invalid_position_intent", f"Invalid position_intent: {position_intent!r}.")
    frozen_delta = _freeze_worker_delta(worker_delta)
    if isinstance(items, (str, bytes, bytearray)) or not isinstance(items, Sequence):
        raise ValidationError("invalid_submission_items", "items must be a sequence of SubmissionTaskPlanItem.")
    item_payloads: list[dict[str, Any]] = []
    for item in items:
        _req_type("item", item, SubmissionTaskPlanItem)
        item_payloads.append(item.to_dict())
    return Digest(
        canonical_json_digest(
            {
                "target_group": None if group is None else group.value,
                "create_group": create_group,
                "worker_delta": _thaw_json(frozen_delta),
                "position_intent": position_intent,
                "items": item_payloads,
            }
        )
    )


@dataclass(frozen=True, slots=True)
class ItemSpillPlan:
    """Pure, zero-I/O spill and layout decision for one submission plan item."""

    plan_item: SubmissionTaskPlanItem
    spec_blob_payload: Mapping[str, Any] | None = None
    depends_blob_payload: Mapping[str, Any] | None = None

    @property
    def spill_count(self) -> int:
        return int(self.spec_blob_payload is not None) + int(self.depends_blob_payload is not None)


def _plan_spec_ref_spill(
    raw_spec: TaskSpecRef | Mapping[str, Any],
) -> tuple[TaskSpecRef, Mapping[str, Any] | None]:
    if type(raw_spec) is TaskSpecRef:
        return raw_spec, None
    if not isinstance(raw_spec, Mapping):
        raise ValidationError("invalid_spec_ref", f"Expected TaskSpecRef or Mapping, got {type(raw_spec).__name__}.")
    raw_lane = raw_spec.get("lane")
    lane = raw_lane if type(raw_lane) is Lane else Lane(raw_lane)
    requested_gpus = raw_spec.get("requested_gpus")
    requested_cpus = raw_spec.get("requested_cpus")
    working_directory = raw_spec.get("working_directory")
    inline_spec = raw_spec.get("inline_spec")
    blob_ref = raw_spec.get("blob_ref")
    raw_digest = raw_spec.get("spec_digest")

    if inline_spec is not None and blob_ref is not None:
        raise ValidationError("invalid_spec_ref", "inline_spec and blob_ref are mutually exclusive.")
    if inline_spec is not None:
        if not isinstance(inline_spec, Mapping):
            raise ValidationError("invalid_inline_spec", "inline_spec must be a Mapping.")
        materialized = _thaw_json(_freeze_json(inline_spec, "inline_spec"))
        spec_digest = Digest(canonical_json_digest(materialized))
        if raw_digest is not None and _coerce_digest(raw_digest) != spec_digest:
            raise ValidationError("spec_digest_mismatch", "Provided spec_digest does not match inline_spec.")
        if encoded_json_size(materialized) > TASK_SPEC_INLINE_MAX_BYTES:
            return (
                TaskSpecRef(
                    lane=lane,
                    requested_gpus=requested_gpus,  # type: ignore[arg-type]
                    requested_cpus=requested_cpus,  # type: ignore[arg-type]
                    working_directory=working_directory,  # type: ignore[arg-type]
                    spec_digest=spec_digest,
                    inline_spec=None,
                    blob_ref=format_blob_ref(spec_digest),
                ),
                materialized,
            )
        return (
            TaskSpecRef(
                lane=lane,
                requested_gpus=requested_gpus,  # type: ignore[arg-type]
                requested_cpus=requested_cpus,  # type: ignore[arg-type]
                working_directory=working_directory,  # type: ignore[arg-type]
                spec_digest=spec_digest,
                inline_spec=materialized,
                blob_ref=None,
            ),
            None,
        )

    if blob_ref is None:
        raise ValidationError("invalid_spec_ref", "Either inline_spec or blob_ref must be provided.")
    parsed_digest = parse_blob_ref(blob_ref)
    spec_digest = parsed_digest if raw_digest is None else _coerce_digest(raw_digest)
    return (
        TaskSpecRef(
            lane=lane,
            requested_gpus=requested_gpus,  # type: ignore[arg-type]
            requested_cpus=requested_cpus,  # type: ignore[arg-type]
            working_directory=working_directory,  # type: ignore[arg-type]
            spec_digest=spec_digest,
            inline_spec=None,
            blob_ref=format_blob_ref(parsed_digest),
        ),
        None,
    )


def plan_item_spills(
    *,
    task_id: TaskId,
    name: str,
    group_seq_offset: int | None,
    placement: TaskPlacement,
    spec_ref: TaskSpecRef | Mapping[str, Any],
    depends_on_task_ids: Sequence[TaskId | str] = (),
    depends_on_blob_ref: str | None = None,
    rank_offset: int = 0,
    expedited: bool = False,
    max_single_item_bytes: int | None = None,
) -> ItemSpillPlan:
    """Compute the exact spill/layout decision for one plan item without touching disk."""
    checked_task_id = _coerce_task_id(task_id)
    require_strict_bool(expedited, "expedited")
    checked_placement = placement if type(placement) is TaskPlacement else _decode_placement(placement)
    resolved_spec_ref, spec_blob_payload = _plan_spec_ref_spill(spec_ref)
    sorted_deps = _validate_depends_ids(depends_on_task_ids, checked_task_id, sort_unique=True)
    depends_blob_payload: dict[str, Any] | None = None
    resolved_depends_blob_ref = depends_on_blob_ref

    if resolved_depends_blob_ref is not None:
        parsed_dep_digest = parse_blob_ref(resolved_depends_blob_ref)
        if sorted_deps:
            raise ValidationError(
                "invalid_depends_on",
                "depends_on_task_ids and depends_on_blob_ref are mutually exclusive.",
            )
        resolved_depends_blob_ref = format_blob_ref(parsed_dep_digest)
    elif len(sorted_deps) > TASK_DEPENDS_ON_MAX_ITEMS or (
        encoded_json_size([tid.value for tid in sorted_deps]) > TASK_DEPENDS_ON_MAX_BYTES
    ):
        depends_blob_payload = {
            "schema_format": FORMAT_VERSION,
            "kind": _DEPENDS_BLOB_KIND,
            "task_id": checked_task_id.value,
            "depends_on_task_ids": [tid.value for tid in sorted_deps],
        }
        resolved_depends_blob_ref = format_blob_ref(canonical_json_digest(depends_blob_payload))
        sorted_deps = ()

    plan_item = SubmissionTaskPlanItem(
        task_id=checked_task_id,
        name=name,
        group_seq_offset=group_seq_offset,
        placement=checked_placement,
        spec_ref=resolved_spec_ref,
        depends_on_task_ids=sorted_deps,
        depends_on_blob_ref=resolved_depends_blob_ref,
        rank_offset=rank_offset,
        expedited=expedited,
    )
    if max_single_item_bytes is not None and encoded_json_size(plan_item.to_dict()) > max_single_item_bytes:
        if plan_item.spec_ref.inline_spec is not None:
            spec_blob_payload = _thaw_json(plan_item.spec_ref.inline_spec)
            resolved_spec_ref = TaskSpecRef(
                lane=plan_item.spec_ref.lane,
                requested_gpus=plan_item.spec_ref.requested_gpus,
                requested_cpus=plan_item.spec_ref.requested_cpus,
                working_directory=plan_item.spec_ref.working_directory,
                spec_digest=plan_item.spec_ref.spec_digest,
                inline_spec=None,
                blob_ref=format_blob_ref(plan_item.spec_ref.spec_digest),
            )
        if plan_item.depends_on_task_ids:
            depends_blob_payload = {
                "schema_format": FORMAT_VERSION,
                "kind": _DEPENDS_BLOB_KIND,
                "task_id": checked_task_id.value,
                "depends_on_task_ids": [tid.value for tid in plan_item.depends_on_task_ids],
            }
            resolved_depends_blob_ref = format_blob_ref(canonical_json_digest(depends_blob_payload))
            sorted_deps = ()
        plan_item = SubmissionTaskPlanItem(
            task_id=checked_task_id,
            name=name,
            group_seq_offset=group_seq_offset,
            placement=checked_placement,
            spec_ref=resolved_spec_ref,
            depends_on_task_ids=sorted_deps,
            depends_on_blob_ref=resolved_depends_blob_ref,
            rank_offset=rank_offset,
            expedited=expedited,
        )

    return ItemSpillPlan(
        plan_item=plan_item,
        spec_blob_payload=spec_blob_payload,
        depends_blob_payload=depends_blob_payload,
    )


class SubmissionPagesStore:
    """Store managing immutable submission pages, index trees, manifests, and idempotency keys."""

    def __init__(
        self,
        layout: ProjectLayout | Path,
        *,
        storage: DurableStore,
        locks: ProjectLockManager | None = None,
        staging: StagingArea | None = None,
        blob_store: ProjectBlobStore | None = None,
    ) -> None:
        self._layout: ProjectLayout = layout if type(layout) is ProjectLayout else ProjectLayout(layout)
        if not isinstance(storage, DurableStore):
            raise ValidationError("invalid_storage", f"storage must be DurableStore, got {type(storage).__name__}.")
        self._storage: DurableStore = storage
        self._locks: ProjectLockManager = locks if locks is not None else ProjectLockManager(self._layout)
        self._staging: StagingArea = (
            staging if staging is not None else StagingArea(self._layout.tmp_dir, "project", "submission-pages")
        )
        self._blob_store: ProjectBlobStore = (
            blob_store
            if blob_store is not None
            else ProjectBlobStore(self._layout, storage=self._storage, locks=self._locks)
        )

    @property
    def layout(self) -> ProjectLayout:
        return self._layout

    @property
    def blob_store(self) -> ProjectBlobStore:
        return self._blob_store

    def manifest_cell(self, op_id: OperationId | str) -> VersionedCasCell:
        """Return the ``VersionedCasCell`` backing ``operations/submissions/<op_id>/manifest/``."""
        oid = _coerce_op_id(op_id)
        return VersionedCasCell(
            self._layout.submission_manifest_dir(oid),
            self._staging,
            max_bytes=SUBMISSION_MANIFEST_MAX_BYTES,
        )

    def _is_held(self, canonical_path: str) -> str | None:
        for held_key, mode in self._locks.held_locks():
            if held_key.domain == "shared" and held_key.canonical_path == canonical_path:
                return mode
        return None

    @contextmanager
    def _schema_read_lock(self) -> Iterator[None]:
        schema_key = self._locks.schema_key()
        if self._is_held(schema_key.canonical_path) is not None:
            yield
            return
        with self._locks.shared(schema_key, create=False) as acq:
            if not acq.acquired:
                _fail(
                    "schema_lock_unavailable",
                    f"Cannot acquire shared schema lock ({acq.reason}): {schema_key.path}",
                    ProjectReasonCode.LOCK_CONTENDED,
                )
            yield

    @contextmanager
    def _idempotency_write_lock(self, key_digest: Digest) -> Iterator[None]:
        schema_key = self._locks.schema_key()
        idem_key = self._locks.idempotency_key(key_digest)
        with ExitStack() as stack:
            if self._is_held(schema_key.canonical_path) is None:
                acq = stack.enter_context(self._locks.shared(schema_key, create=False))
                if not acq.acquired:
                    _fail(
                        "schema_lock_unavailable",
                        f"Cannot acquire shared schema lock ({acq.reason}): {schema_key.path}",
                        ProjectReasonCode.LOCK_CONTENDED,
                    )
            if self._is_held(idem_key.canonical_path) is None:
                acq_idem = stack.enter_context(self._locks.exclusive(idem_key, create=True))
                if not acq_idem.acquired:
                    _fail(
                        "idempotency_lock_unavailable",
                        f"Cannot acquire idempotency lock ({acq_idem.reason}): {idem_key.path}",
                        ProjectReasonCode.LOCK_CONTENDED,
                    )
            else:
                self._locks.assert_held(idem_key, min_mode="exclusive")
            yield

    # --- Blob overflow normalization ---

    def _verify_and_refresh_spec_blob(self, spec_ref: TaskSpecRef) -> None:
        if spec_ref.blob_ref is None:
            return
        try:
            payload = self._blob_store.read_json(spec_ref.blob_ref, expected_digest=spec_ref.spec_digest)
        except FileNotFoundError as exc:
            raise FailClosedError(
                "referenced_blob_missing",
                f"Referenced spec blob is missing: {spec_ref.blob_ref}",
                reason=project_reason(ProjectReasonCode.INVARIANT_VIOLATION),
            ) from exc
        self._blob_store.put_json(payload)

    def _verify_and_refresh_depends_blob(self, depends_blob_ref: str, *, task_id: TaskId) -> None:
        blob_digest = parse_blob_ref(depends_blob_ref)
        try:
            payload = self._blob_store.read_json(depends_blob_ref, expected_digest=blob_digest)
        except FileNotFoundError as exc:
            raise FailClosedError(
                "referenced_blob_missing",
                f"Referenced depends blob is missing: {depends_blob_ref}",
                reason=project_reason(ProjectReasonCode.INVARIANT_VIOLATION),
            ) from exc
        mapping = _req_keys(payload, _DEPENDS_BLOB_KEYS, "task_depends_on_blob")
        if mapping["schema_format"] != FORMAT_VERSION or mapping["kind"] != _DEPENDS_BLOB_KIND:
            _fail(
                "corrupt_depends_blob",
                f"Expected Format-{FORMAT_VERSION} kind={_DEPENDS_BLOB_KIND!r} in {depends_blob_ref}.",
                ProjectReasonCode.SCHEMA_VERSION_MISMATCH,
            )
        if mapping["task_id"] != task_id.value:
            _fail(
                "depends_blob_task_mismatch",
                f"Depends blob {depends_blob_ref} targets task_id={mapping['task_id']!r}, expected {task_id.value!r}.",
            )
        raw_deps = mapping["depends_on_task_ids"]
        if type(raw_deps) not in (list, tuple):
            _fail("corrupt_depends_blob", f"depends_on_task_ids in {depends_blob_ref} must be a JSON array.")
        try:
            _validate_depends_ids(raw_deps, task_id, sort_unique=False)
        except ValidationError as exc:
            raise FailClosedError(
                "corrupt_depends_blob",
                f"Invalid depends_on_task_ids in {depends_blob_ref}: {exc}",
                reason=project_reason(ProjectReasonCode.INVARIANT_VIOLATION),
            ) from exc
        self._blob_store.put_json(payload)

    def _verify_and_refresh_item_blobs(self, item: SubmissionTaskPlanItem) -> SubmissionTaskPlanItem:
        self._verify_and_refresh_spec_blob(item.spec_ref)
        if item.depends_on_blob_ref is not None:
            self._verify_and_refresh_depends_blob(item.depends_on_blob_ref, task_id=item.task_id)
        return item

    def _normalize_plan_item(self, raw_item: SubmissionTaskPlanItem | Mapping[str, Any]) -> SubmissionTaskPlanItem:
        if type(raw_item) is SubmissionTaskPlanItem:
            return self._verify_and_refresh_item_blobs(raw_item)
        if not isinstance(raw_item, Mapping):
            raise ValidationError(
                "invalid_submission_plan_item",
                f"Expected SubmissionTaskPlanItem or Mapping, got {type(raw_item).__name__}.",
            )
        spill_plan = plan_item_spills(
            task_id=raw_item["task_id"],
            name=raw_item["name"],
            group_seq_offset=raw_item.get("group_seq_offset"),
            placement=raw_item["placement"],
            spec_ref=raw_item["spec_ref"],
            depends_on_task_ids=raw_item.get("depends_on_task_ids", ()),
            depends_on_blob_ref=raw_item.get("depends_on_blob_ref"),
            rank_offset=raw_item.get("rank_offset", 0),
            expedited=raw_item.get("expedited", False),
        )
        item = spill_plan.plan_item
        if spill_plan.spec_blob_payload is not None:
            self._blob_store.put_json(spill_plan.spec_blob_payload)
        elif item.spec_ref.blob_ref is not None:
            self._verify_and_refresh_spec_blob(item.spec_ref)
        if spill_plan.depends_blob_payload is not None:
            self._blob_store.put_json(spill_plan.depends_blob_payload)
        elif item.depends_on_blob_ref is not None:
            self._verify_and_refresh_depends_blob(item.depends_on_blob_ref, task_id=item.task_id)
        return item

    def _force_spill_item_dict(self, item_dict: Mapping[str, Any]) -> Mapping[str, Any]:
        """Spill remaining inline spec/depends payloads to ``BlobStore`` so a page item fits."""
        item = SubmissionTaskPlanItem.from_dict(item_dict)
        spill_plan = plan_item_spills(
            task_id=item.task_id,
            name=item.name,
            group_seq_offset=item.group_seq_offset,
            placement=item.placement,
            spec_ref=item.spec_ref,
            depends_on_task_ids=item.depends_on_task_ids,
            depends_on_blob_ref=item.depends_on_blob_ref,
            rank_offset=item.rank_offset,
            expedited=item.expedited,
            max_single_item_bytes=0,
        )
        if spill_plan.spec_blob_payload is not None:
            self._blob_store.put_json(spill_plan.spec_blob_payload)
        if spill_plan.depends_blob_payload is not None:
            self._blob_store.put_json(spill_plan.depends_blob_payload)
        return spill_plan.plan_item.to_dict()

    # --- Immutable page & index writing ---

    def _page_header_overhead(self, op_id: OperationId) -> int:
        empty_env = {
            "schema_format": FORMAT_VERSION,
            "kind": _PAGE_KIND,
            "op_id": op_id.value,
            "page_index": 999_999,
            "items": [],
        }
        return len(canonical_json_bytes(empty_env, record_type="submission_page_header"))

    def _index_header_overhead(self, op_id: OperationId, total_pages: int, plan_root_digest: Digest) -> int:
        empty_env = {
            "schema_format": FORMAT_VERSION,
            "kind": _INDEX_KIND,
            "op_id": op_id.value,
            "total_pages": total_pages,
            "plan_root_digest": plan_root_digest.value,
            "level": _MAX_INDEX_DEPTH,
            "items": [],
            "item_count": MAX_SUBMISSION_PAGE_ITEMS,
        }
        return len(canonical_json_bytes(empty_env, record_type="submission_index_header"))

    def _write_page_index_tree(
        self,
        op_id: OperationId,
        page_refs: tuple[SubmissionPageRef, ...],
        plan_root_digest: Digest,
        *,
        budget: PageBudget,
        pages_dir: Path,
        staging_dir: Path,
    ) -> tuple[str, Digest]:
        total_pages = len(page_refs)
        overhead = self._index_header_overhead(op_id, total_pages, plan_root_digest)
        current_items: list[dict[str, Any]] = [ref.to_dict() for ref in page_refs]
        level = 0
        while True:
            if level > _MAX_INDEX_DEPTH:
                _fail("submission_index_too_deep", f"Submission page index exceeded max depth {_MAX_INDEX_DEPTH}.")
            slices = pack_pages(current_items, budget=budget, header_overhead_bytes=overhead)
            if len(slices) == 1:
                envelope = {
                    "schema_format": FORMAT_VERSION,
                    "kind": _INDEX_KIND,
                    "op_id": op_id.value,
                    "total_pages": total_pages,
                    "plan_root_digest": plan_root_digest.value,
                    "level": level,
                    "items": list(slices[0].items),
                    "item_count": len(slices[0].items),
                }
                digest_ref = write_immutable_page(
                    pages_dir / "index.json",
                    envelope,
                    budget=budget,
                    staging_dir=staging_dir,
                )
                return _INDEX_ROOT_REF, Digest(digest_ref.sha256)

            next_items: list[dict[str, Any]] = []
            for page_slice in slices:
                shard_ref = _index_shard_ref_path(level, page_slice.page_index)
                shard_envelope = {
                    "schema_format": FORMAT_VERSION,
                    "kind": _INDEX_KIND,
                    "op_id": op_id.value,
                    "total_pages": total_pages,
                    "plan_root_digest": plan_root_digest.value,
                    "level": level,
                    "items": list(page_slice.items),
                    "item_count": len(page_slice.items),
                }
                shard_digest = write_immutable_page(
                    self._layout.submission_dir(op_id) / shard_ref,
                    shard_envelope,
                    budget=budget,
                    staging_dir=staging_dir,
                )
                next_items.append(
                    {
                        "shard_index": page_slice.page_index,
                        "ref": shard_ref,
                        "item_count": shard_digest.item_count,
                        "digest": shard_digest.sha256,
                    }
                )
            current_items = next_items
            level += 1

    # --- Public write helpers ---

    def prepare_pages_and_manifest(
        self,
        *,
        operation_id: OperationId | str,
        idempotency_key: str,
        raw_request_digest: Digest | str,
        items: Sequence[SubmissionTaskPlanItem | Mapping[str, Any]],
        target_group: GroupName | str | None = None,
        create_group: bool = False,
        worker_delta: Mapping[str, Mapping[str, Any]] | None = None,
        expected_active_workers: Sequence[str] | None = None,
        position_intent: SubmissionPositionIntent = "back",
        allocated_rank_range: Mapping[str, int] | None = None,
        group_seq_range: Mapping[str, int] | None = None,
        dependency_graph_rev: int | None = None,
        actor: VerifiedActor | None = None,
        updated_at: datetime | str | None = None,
        mutation_fence: MutationFence | None = None,
        ensure_durable: bool = True,
    ) -> SubmissionManifest:
        """Normalize items (spilling oversized blobs), write immutable pages, and publish PREPARED manifest."""
        op_id = _coerce_op_id(operation_id)
        require_bounded_utf8(idempotency_key, "idempotency_key", max_bytes=512, allow_empty=False)
        raw_req_digest = _coerce_digest(raw_request_digest)
        group = _coerce_group_name(target_group)
        require_strict_bool(create_group, "create_group")
        require_strict_bool(ensure_durable, "ensure_durable")
        if isinstance(items, (str, bytes, bytearray)) or not isinstance(items, Sequence):
            raise ValidationError("invalid_submission_items", "items must be a sequence.")
        resolved_updated_at = _normalize_utc(updated_at)
        prepare_tx_id = TxId(f"sub-prepare-{hashlib.sha256(op_id.value.encode('utf-8')).hexdigest()[:32]}")

        budget = PageBudget(max_items=MAX_SUBMISSION_PAGE_ITEMS, max_bytes=MAX_SUBMISSION_PAGE_BYTES)
        pages_dir = self._layout.submission_pages_dir(op_id)
        staging_dir = self._staging.generation_dir()

        with fenced_mutations(mutation_fence), self._schema_read_lock():
            self._storage.ensure_directory(self._layout.tmp_dir, mode=0o755)
            self._storage.ensure_directory(staging_dir, mode=0o755)

            normalized_items = tuple(self._normalize_plan_item(item) for item in items)
            item_dicts = [item.to_dict() for item in normalized_items]
            slices = pack_pages(
                item_dicts,
                budget=budget,
                header_overhead_bytes=self._page_header_overhead(op_id),
                blob_spiller=self._force_spill_item_dict,
            )
            final_items: list[SubmissionTaskPlanItem] = []
            page_refs: list[SubmissionPageRef] = []

            if slices:
                self._storage.ensure_directory(pages_dir, mode=0o755)
            for page_slice in slices:
                ref_path = submission_page_ref_path(page_slice.page_index)
                page_envelope = {
                    "schema_format": FORMAT_VERSION,
                    "kind": _PAGE_KIND,
                    "op_id": op_id.value,
                    "page_index": page_slice.page_index,
                    "items": list(page_slice.items),
                }
                page_digest = write_immutable_page(
                    self._layout.submission_dir(op_id) / ref_path,
                    page_envelope,
                    budget=budget,
                    staging_dir=staging_dir,
                )
                page_refs.append(
                    SubmissionPageRef(
                        page_index=page_slice.page_index,
                        ref=ref_path,
                        item_count=page_digest.item_count,
                        digest=Digest(page_digest.sha256),
                    )
                )
                final_items.extend(SubmissionTaskPlanItem.from_dict(raw) for raw in page_slice.items)

            page_refs_tuple = tuple(page_refs)
            plan_root_digest = compute_plan_root_digest(page_refs_tuple)
            semantic_digest = compute_submission_semantic_digest(
                target_group=group,
                create_group=create_group,
                worker_delta=worker_delta,
                position_intent=position_intent,
                items=final_items,
            )

            pages_index_ref: str | None = None
            pages_index_digest: Digest | None = None
            inline_pages: tuple[SubmissionPageRef, ...] = page_refs_tuple
            if len(page_refs_tuple) > MAX_SUBMISSION_DIRECT_PAGES:
                inline_pages = ()
                pages_index_ref, pages_index_digest = self._write_page_index_tree(
                    op_id,
                    page_refs_tuple,
                    plan_root_digest,
                    budget=budget,
                    pages_dir=pages_dir,
                    staging_dir=staging_dir,
                )

            manifest = SubmissionManifest(
                operation_id=op_id,
                idempotency_key=idempotency_key,
                raw_request_digest=raw_req_digest,
                semantic_digest=semantic_digest,
                state="PREPARED",
                prepared_rev=1,
                target_group=group,
                create_group=create_group,
                worker_delta=_freeze_worker_delta(worker_delta),
                expected_active_workers=None if expected_active_workers is None else tuple(expected_active_workers),
                position_intent=position_intent,
                total_tasks=len(final_items),
                page_count=len(page_refs_tuple),
                plan_root_digest=plan_root_digest,
                pages=inline_pages,
                pages_index_ref=pages_index_ref,
                pages_index_digest=pages_index_digest,
                allocated_rank_range=allocated_rank_range,
                group_seq_range=group_seq_range,
                dependency_graph_rev=dependency_graph_rev,
                updated_at=resolved_updated_at,
                actor=_freeze_actor(actor),
            )

            cell = self.manifest_cell(op_id)
            commit_nonce = secrets.token_hex(16)
            outcome = cell.cas_publish(
                0,
                manifest.to_payload(),
                tx_id=prepare_tx_id.value,
                commit_nonce=commit_nonce,
                causal_chain_verifier=lambda head_rev, _tx, nonce: cell.verify_hash_chain_membership(
                    head_rev, 1, nonce
                ),
            )
            if isinstance(outcome, Won):
                read_back = cell.read_version(outcome.proof.rev, ensure_durable=ensure_durable)
                if not isinstance(read_back, CellReadPresent):
                    reason = read_back.reason if isinstance(read_back, CellReadIndeterminate) else "missing_after_won"
                    _fail("submission_manifest_indeterminate", reason, ProjectReasonCode.DURABILITY_UNKNOWN)
                return SubmissionManifest.from_cell_snapshot(read_back.snapshot)
            if isinstance(outcome, Lost):
                raise ConflictError(
                    "submission_manifest_exists",
                    f"Submission manifest {op_id.value!r} already exists at rev {outcome.winner_rev}.",
                    reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
                )
            assert isinstance(outcome, Unknown)
            _fail(
                "submission_manifest_cas_unknown",
                f"{outcome.stage}: {outcome.reason}",
                ProjectReasonCode.TX_INDETERMINATE,
            )

    def transition_manifest_state(
        self,
        op_id: OperationId | str,
        *,
        expected_rev: Revision | int,
        target_state: SubmissionManifestState,
        tx_id: TxId | str,
        committed_at: datetime | str | None = None,
        aborted_reason: str | None = None,
        allocated_rank_range: Mapping[str, int] | None = None,
        group_seq_range: Mapping[str, int] | None = None,
        resolved_group_live_progress: bool | None = None,
        dependency_graph_rev: int | None = None,
        actor: VerifiedActor | None = None,
        updated_at: datetime | str | None = None,
        mutation_fence: MutationFence | None = None,
        ensure_durable: bool = True,
    ) -> SubmissionManifest:
        """CAS-transition a ``PREPARED`` manifest to ``COMMITTED`` or ``ABORTED``."""
        oid = _coerce_op_id(op_id)
        exp_rev_int = (
            expected_rev.value
            if type(expected_rev) is Revision
            else require_strict_int(expected_rev, "expected_rev", min_value=1)
        )
        if type(target_state) is not str or target_state not in _TERMINAL_MANIFEST_STATES:
            raise ValidationError(
                "invalid_manifest_transition",
                f"target_state must be 'COMMITTED' or 'ABORTED', got {target_state!r}.",
            )
        checked_tx_id = tx_id if type(tx_id) is TxId else TxId(tx_id)
        resolved_updated_at = _normalize_utc(updated_at)
        resolved_committed_at: str | None = None
        resolved_aborted_reason: str | None = None
        if target_state == "COMMITTED":
            resolved_committed_at = _normalize_utc(committed_at or resolved_updated_at, "committed_at")
            if aborted_reason is not None:
                raise ValidationError("invalid_manifest_transition", "COMMITTED cannot set aborted_reason.")
        else:
            if committed_at is not None:
                raise ValidationError("invalid_manifest_transition", "ABORTED cannot set committed_at.")
            resolved_aborted_reason = (
                require_bounded_utf8(aborted_reason, "aborted_reason", max_bytes=256, allow_empty=False)
                if aborted_reason is not None
                else None
            )

        cell = self.manifest_cell(oid)
        with fenced_mutations(mutation_fence), self._schema_read_lock():
            current_read = cell.read_latest(ensure_durable=ensure_durable)
            if isinstance(current_read, CellReadEmpty):
                _fail(
                    "submission_manifest_not_found",
                    f"Manifest not found: {oid.value!r}.",
                    ProjectReasonCode.TASK_NOT_FOUND,
                )
            if isinstance(current_read, CellReadIndeterminate):
                _fail("submission_manifest_indeterminate", current_read.reason, ProjectReasonCode.DURABILITY_UNKNOWN)
            assert isinstance(current_read, CellReadPresent)
            current = SubmissionManifest.from_cell_snapshot(current_read.snapshot)
            if current_read.snapshot.rev != exp_rev_int:
                raise ConflictError(
                    "submission_manifest_stale_rev",
                    f"Manifest {oid.value!r} is at rev {current_read.snapshot.rev}, expected {exp_rev_int}.",
                    reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
                )
            if current.state in _TERMINAL_MANIFEST_STATES:
                raise ConflictError(
                    "submission_manifest_terminal",
                    f"Manifest {oid.value!r} is already terminal ({current.state}); cannot transition to {target_state}.",
                    reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
                )
            next_manifest = SubmissionManifest(
                operation_id=current.operation_id,
                idempotency_key=current.idempotency_key,
                raw_request_digest=current.raw_request_digest,
                semantic_digest=current.semantic_digest,
                state=target_state,
                prepared_rev=current.prepared_rev,
                target_group=current.target_group,
                create_group=current.create_group,
                worker_delta=current.worker_delta,
                expected_active_workers=current.expected_active_workers,
                position_intent=current.position_intent,
                total_tasks=current.total_tasks,
                page_count=current.page_count,
                plan_root_digest=current.plan_root_digest,
                pages=current.pages,
                pages_index_ref=current.pages_index_ref,
                pages_index_digest=current.pages_index_digest,
                allocated_rank_range=(
                    current.allocated_rank_range if allocated_rank_range is None else allocated_rank_range
                ),
                group_seq_range=current.group_seq_range if group_seq_range is None else group_seq_range,
                resolved_group_live_progress=(
                    current.resolved_group_live_progress
                    if resolved_group_live_progress is None
                    else resolved_group_live_progress
                ),
                dependency_graph_rev=(
                    current.dependency_graph_rev if dependency_graph_rev is None else dependency_graph_rev
                ),
                committed_at=resolved_committed_at,
                aborted_reason=resolved_aborted_reason,
                updated_at=resolved_updated_at,
                actor=current.actor if actor is None else _freeze_actor(actor),
            )
            target_rev = exp_rev_int + 1
            outcome = cell.cas_publish(
                exp_rev_int,
                next_manifest.to_payload(),
                tx_id=checked_tx_id.value,
                commit_nonce=secrets.token_hex(16),
                causal_chain_verifier=lambda head_rev, _tx, nonce: cell.verify_hash_chain_membership(
                    head_rev, target_rev, nonce
                ),
                base_snapshot=current_read.snapshot,
            )
            if isinstance(outcome, Won):
                read_back = cell.read_version(outcome.proof.rev, ensure_durable=ensure_durable)
                if not isinstance(read_back, CellReadPresent):
                    reason = read_back.reason if isinstance(read_back, CellReadIndeterminate) else "missing_after_won"
                    _fail("submission_manifest_indeterminate", reason, ProjectReasonCode.DURABILITY_UNKNOWN)
                return SubmissionManifest.from_cell_snapshot(read_back.snapshot)
            if isinstance(outcome, Lost):
                raise ConflictError(
                    "submission_manifest_cas_lost",
                    f"Lost manifest CAS at rev {exp_rev_int} to winner rev {outcome.winner_rev}.",
                    reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
                )
            assert isinstance(outcome, Unknown)
            _fail(
                "submission_manifest_cas_unknown",
                f"{outcome.stage}: {outcome.reason}",
                ProjectReasonCode.TX_INDETERMINATE,
            )

    def bind_idempotency_key(
        self,
        key_digest: Digest | str,
        *,
        operation_id: OperationId | str,
        semantic_digest: Digest | str,
        raw_request_digest: Digest | str,
        created_at: datetime | str | None = None,
        mutation_fence: MutationFence | None = None,
    ) -> IdempotencyBinding:
        """Create-If-Absent bind ``key_digest -> operation_id`` under ``SCHEMA(10, SH) -> IDEMPOTENCY(20, EX)``.

        Reuses and returns the existing binding if ``semantic_digest`` matches;
        raises ``ConflictError`` if ``semantic_digest`` differs for the same key.
        """
        kd = _coerce_digest(key_digest)
        oid = _coerce_op_id(operation_id)
        sem = _coerce_digest(semantic_digest)
        raw_dig = _coerce_digest(raw_request_digest)
        ts = _normalize_utc(created_at, "created_at")
        candidate = IdempotencyBinding(
            key_digest=kd,
            operation_id=oid,
            semantic_digest=sem,
            raw_request_digest=raw_dig,
            created_at=ts,
        )
        target_path = self._layout.idempotency_file(kd)
        staging_dir = self._staging.generation_dir()

        with fenced_mutations(mutation_fence), self._idempotency_write_lock(kd):
            self._storage.ensure_directory(self._layout.idempotency_dir, mode=0o755)
            self._storage.ensure_directory(self._layout.tmp_dir, mode=0o755)
            self._storage.ensure_directory(staging_dir, mode=0o755)
            try:
                self._storage.create_if_absent_json(
                    target_path,
                    candidate.to_dict(),
                    max_bytes=IDEMPOTENCY_MAX_BYTES,
                    staging_dir=staging_dir,
                )
                return candidate
            except AlreadyExistsError:
                existing = self._read_idempotency_unlocked(kd, ensure_durable=True)
                if existing is None:
                    _fail(
                        "idempotency_binding_missing",
                        f"Idempotency binding disappeared after EEXIST: {target_path}",
                        ProjectReasonCode.TX_INDETERMINATE,
                    )
                if existing.semantic_digest != sem:
                    raise ConflictError(
                        "idempotency_key_conflict",
                        f"Idempotency key {kd.value} already bound to a different semantic_digest.",
                        reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
                    )
                return existing

    # --- Read-only APIs (zero writes, zero lock creation) ---

    def _read_idempotency_unlocked(self, key_digest: Digest, *, ensure_durable: bool) -> IdempotencyBinding | None:
        path = self._layout.idempotency_file(key_digest)
        try:
            raw = self._storage.read_json_limited(
                path,
                max_bytes=IDEMPOTENCY_MAX_BYTES,
                record_type="idempotency_binding",
            )
        except FileNotFoundError:
            return None
        except StorageError as exc:
            _fail("corrupt_idempotency_binding", str(exc))
        binding = IdempotencyBinding.from_dict(raw)
        if binding.key_digest != key_digest:
            _fail(
                "corrupt_idempotency_binding",
                f"Binding key_digest {binding.key_digest.value} != path digest {key_digest.value}.",
            )
        if ensure_durable:
            raw_bytes = canonical_json_bytes(raw, max_bytes=IDEMPOTENCY_MAX_BYTES, record_type="idempotency_binding")
            try:
                self._storage.ensure_file_and_parent_durable(
                    path,
                    expected_sha256=sha256_bytes(raw_bytes),
                    max_bytes=IDEMPOTENCY_MAX_BYTES,
                )
            except (StorageError, OSError) as exc:
                _fail("idempotency_durability_unknown", str(exc), ProjectReasonCode.DURABILITY_UNKNOWN)
        return binding

    def read_idempotency_binding(
        self,
        key_digest: Digest | str,
        *,
        ensure_durable: bool = False,
    ) -> IdempotencyBinding | None:
        """Read ``idempotency/submissions/<key_digest>.json`` safely under ``read_only_guard()``."""
        kd = _coerce_digest(key_digest)
        require_strict_bool(ensure_durable, "ensure_durable")
        with self._schema_read_lock():
            return self._read_idempotency_unlocked(kd, ensure_durable=ensure_durable)

    def read_manifest(
        self,
        op_id: OperationId | str,
        *,
        ensure_durable: bool = False,
    ) -> SubmissionManifest | None:
        """Read the latest ``SubmissionManifest`` safely under ``read_only_guard()``."""
        oid = _coerce_op_id(op_id)
        require_strict_bool(ensure_durable, "ensure_durable")
        with self._schema_read_lock():
            res = self.manifest_cell(oid).read_latest(ensure_durable=ensure_durable)
            if isinstance(res, CellReadEmpty):
                return None
            if isinstance(res, CellReadIndeterminate):
                _fail("submission_manifest_indeterminate", res.reason, ProjectReasonCode.DURABILITY_UNKNOWN)
            assert isinstance(res, CellReadPresent)
            manifest = SubmissionManifest.from_cell_snapshot(res.snapshot)
            if manifest.operation_id != oid:
                _fail(
                    "submission_manifest_mismatch",
                    f"Manifest operation_id {manifest.operation_id.value!r} != {oid.value!r}.",
                )
            return manifest

    def read_page(
        self,
        op_id: OperationId | str,
        page_ref: SubmissionPageRef | str | int,
        *,
        expected_digest: Digest | str | None = None,
        expected_page_index: int | None = None,
        expected_item_count: int | None = None,
        ensure_durable: bool = False,
    ) -> SubmissionPage:
        """Read, SHA-256 verify, and decode one immutable submission page (read-only safe)."""
        oid = _coerce_op_id(op_id)
        require_strict_bool(ensure_durable, "ensure_durable")
        exp_sha: str | None = None if expected_digest is None else _coerce_digest(expected_digest).value
        exp_idx = expected_page_index
        exp_count = expected_item_count

        if type(page_ref) is SubmissionPageRef:
            rel_ref = page_ref.ref
            exp_idx = page_ref.page_index if exp_idx is None else exp_idx
            exp_count = page_ref.item_count if exp_count is None else exp_count
            exp_sha = page_ref.digest.value if exp_sha is None else exp_sha
        elif type(page_ref) is int:
            rel_ref = submission_page_ref_path(page_ref)
            exp_idx = page_ref if exp_idx is None else exp_idx
        elif type(page_ref) is str:
            rel_ref, parsed_idx = _validate_page_ref_str(page_ref)
            exp_idx = parsed_idx if exp_idx is None else exp_idx
        else:
            raise ValidationError(
                "invalid_submission_page_ref",
                f"Expected SubmissionPageRef, str, or int, got {type(page_ref).__name__}.",
            )

        page_path = self._layout.submission_dir(oid) / rel_ref
        try:
            decoded = read_immutable_page(
                page_path,
                max_bytes=MAX_SUBMISSION_PAGE_BYTES,
                expected_sha256=exp_sha,
                ensure_durable=ensure_durable,
            )
        except (StorageError, OSError) as exc:
            _fail("corrupt_submission_page", str(exc))

        encoded = canonical_json_bytes(decoded, max_bytes=MAX_SUBMISSION_PAGE_BYTES, record_type="submission_page")
        page = SubmissionPage.from_envelope(
            decoded,
            expected_op_id=oid,
            expected_page_index=exp_idx,
            digest=Digest(canonical_json_digest(decoded)),
            byte_size=len(encoded),
        )
        if exp_count is not None and len(page.items) != exp_count:
            _fail(
                "submission_page_mismatch",
                f"Page {rel_ref} item count {len(page.items)} != expected {exp_count}.",
            )
        return page

    def read_index_node(
        self,
        op_id: OperationId | str,
        rel_ref: str = _INDEX_ROOT_REF,
        *,
        expected_digest: Digest | str | None = None,
        expected_level: int | None = None,
        expected_total_pages: int | None = None,
        expected_plan_root_digest: Digest | str | None = None,
        expected_item_count: int | None = None,
        ensure_durable: bool = False,
    ) -> dict[str, Any]:
        """Read and verify one secondary submission page-index node (read-only safe)."""
        oid = _coerce_op_id(op_id)
        checked_ref = _validate_index_ref_str(rel_ref)
        require_strict_bool(ensure_durable, "ensure_durable")
        exp_sha = None if expected_digest is None else _coerce_digest(expected_digest).value
        sub_dir = self._layout.submission_dir(oid)
        try:
            node = read_immutable_page(
                sub_dir / checked_ref,
                max_bytes=MAX_SUBMISSION_PAGE_BYTES,
                expected_sha256=exp_sha,
                ensure_durable=ensure_durable,
            )
        except (StorageError, OSError) as exc:
            _fail("corrupt_submission_index", str(exc))
        mapping = _req_keys(node, _INDEX_ENVELOPE_KEYS, "submission_page_index")
        if mapping["schema_format"] != FORMAT_VERSION or mapping["kind"] != _INDEX_KIND:
            _fail(
                "corrupt_submission_index",
                f"Expected Format-{FORMAT_VERSION} kind={_INDEX_KIND!r}.",
                ProjectReasonCode.SCHEMA_VERSION_MISMATCH,
            )
        if mapping["op_id"] != oid.value:
            _fail("submission_index_mismatch", f"Index op_id {mapping['op_id']!r} != {oid.value!r}.")
        raw_items = mapping["items"]
        if type(raw_items) is not list or len(raw_items) != mapping["item_count"]:
            _fail("corrupt_submission_index", "Index items/item_count mismatch.")
        total_pages = require_strict_int(mapping["total_pages"], "total_pages", min_value=1)
        plan_root_digest = Digest(mapping["plan_root_digest"])
        level = require_strict_int(mapping["level"], "level", min_value=0)
        if level > _MAX_INDEX_DEPTH:
            _fail("corrupt_submission_index", f"Index depth {level} exceeds {_MAX_INDEX_DEPTH}.")
        if expected_level is not None and level != expected_level:
            _fail("submission_index_mismatch", f"Index level {level} != expected {expected_level}.")
        if expected_total_pages is not None and total_pages != expected_total_pages:
            _fail(
                "submission_index_mismatch",
                f"Index total_pages {total_pages} != expected {expected_total_pages}.",
            )
        if expected_plan_root_digest is not None and plan_root_digest != _coerce_digest(expected_plan_root_digest):
            _fail(
                "submission_index_mismatch",
                f"Index plan_root_digest {plan_root_digest.value} != expected.",
            )
        if expected_item_count is not None and mapping["item_count"] != expected_item_count:
            _fail(
                "submission_index_mismatch",
                f"Index item_count {mapping['item_count']} != expected {expected_item_count}.",
            )
        encoded = canonical_json_bytes(node, max_bytes=MAX_SUBMISSION_PAGE_BYTES, record_type="submission_page_index")
        return {
            **mapping,
            "digest": canonical_json_digest(node),
            "byte_size": len(encoded),
        }

    def read_page_index(
        self,
        op_id: OperationId | str,
        *,
        expected_digest: Digest | str | None = None,
        expected_plan_root_digest: Digest | str | None = None,
        expected_total_pages: int | None = None,
        ensure_durable: bool = False,
    ) -> SubmissionPageIndex:
        """Read and verify the secondary ``pages/index.json`` tree (read-only safe)."""
        oid = _coerce_op_id(op_id)
        require_strict_bool(ensure_durable, "ensure_durable")

        root_node = self.read_index_node(
            oid,
            _INDEX_ROOT_REF,
            expected_digest=expected_digest,
            expected_total_pages=expected_total_pages,
            expected_plan_root_digest=expected_plan_root_digest,
            ensure_durable=ensure_durable,
        )
        total_pages = root_node["total_pages"]
        plan_root_digest = Digest(root_node["plan_root_digest"])
        root_level = root_node["level"]
        root_digest = Digest(root_node["digest"])

        visited_refs: set[str] = {_INDEX_ROOT_REF}
        shard_count = 0
        leaf_refs: list[SubmissionPageRef] = []

        def _walk(node: Mapping[str, Any], expected_level: int) -> None:
            nonlocal shard_count
            if expected_level == 0:
                for raw_ref in node["items"]:
                    leaf_refs.append(SubmissionPageRef.from_dict(raw_ref))
                return
            for shard_idx, raw_shard in enumerate(node["items"]):
                shard_map = _req_keys(raw_shard, _INDEX_SHARD_REF_KEYS, "submission_index_shard_ref")
                if shard_map["shard_index"] != shard_idx:
                    _fail("corrupt_submission_index", "Index shard_index sequence mismatch.")
                s_ref = _validate_index_ref_str(shard_map["ref"])
                if s_ref in visited_refs:
                    _fail("corrupt_submission_index", f"Cycle detected in submission index: {s_ref!r}.")
                visited_refs.add(s_ref)
                child_node = self.read_index_node(
                    oid,
                    s_ref,
                    expected_digest=Digest(shard_map["digest"]),
                    expected_level=expected_level - 1,
                    expected_total_pages=total_pages,
                    expected_plan_root_digest=plan_root_digest,
                    expected_item_count=shard_map["item_count"],
                    ensure_durable=ensure_durable,
                )
                shard_count += 1
                _walk(child_node, expected_level - 1)

        _walk(root_node, root_level)
        try:
            return SubmissionPageIndex(
                op_id=oid,
                total_pages=total_pages,
                page_refs=tuple(leaf_refs),
                plan_root_digest=plan_root_digest,
                index_digest=root_digest,
                index_ref=_INDEX_ROOT_REF,
                shard_count=shard_count,
            )
        except ValidationError as exc:
            _fail("corrupt_submission_index", str(exc))

    def iter_plan_items(
        self,
        op_id_or_manifest: OperationId | str | SubmissionManifest,
        *,
        ensure_durable: bool = False,
    ) -> Iterator[SubmissionTaskPlanItem]:
        """Yield all verified ``SubmissionTaskPlanItem`` entries in page order (read-only safe)."""
        require_strict_bool(ensure_durable, "ensure_durable")
        if type(op_id_or_manifest) is SubmissionManifest:
            manifest = op_id_or_manifest
        else:
            loaded = self.read_manifest(op_id_or_manifest, ensure_durable=ensure_durable)
            if loaded is None:
                _fail(
                    "submission_manifest_not_found",
                    f"Submission manifest not found: {op_id_or_manifest!r}.",
                    ProjectReasonCode.TASK_NOT_FOUND,
                )
            manifest = loaded

        if manifest.page_count == 0:
            if manifest.total_tasks != 0:
                _fail("corrupt_submission_manifest", "page_count == 0 disagrees with non-zero total_tasks.")
            return

        if manifest.pages_index_ref is not None:
            index = self.read_page_index(
                manifest.operation_id,
                expected_digest=manifest.pages_index_digest,
                expected_plan_root_digest=manifest.plan_root_digest,
                expected_total_pages=manifest.page_count,
                ensure_durable=ensure_durable,
            )
            page_refs = index.page_refs
        else:
            page_refs = manifest.pages

        if compute_plan_root_digest(page_refs) != manifest.plan_root_digest:
            _fail("plan_root_digest_mismatch", f"Plan root digest mismatch for {manifest.operation_id.value!r}.")

        yielded = 0
        for ref in page_refs:
            page = self.read_page(manifest.operation_id, ref, ensure_durable=ensure_durable)
            yielded += len(page.items)
            yield from page.items

        if yielded != manifest.total_tasks:
            _fail(
                "manifest_task_count_mismatch",
                f"Yielded {yielded} plan items != manifest total_tasks {manifest.total_tasks}.",
            )


__all__ = (
    "IDEMPOTENCY_MAX_BYTES",
    "MAX_SUBMISSION_DIRECT_PAGES",
    "MAX_SUBMISSION_PAGE_BYTES",
    "MAX_SUBMISSION_PAGE_ITEMS",
    "SUBMISSION_MANIFEST_MAX_BYTES",
    "IdempotencyBinding",
    "ItemSpillPlan",
    "SharedIdempotencyLockRank",
    "SubmissionManifest",
    "SubmissionManifestState",
    "SubmissionPage",
    "SubmissionPageIndex",
    "SubmissionPageRef",
    "SubmissionPagesStore",
    "SubmissionPositionIntent",
    "SubmissionTaskPlanItem",
    "compute_idempotency_key_digest",
    "compute_plan_root_digest",
    "compute_submission_semantic_digest",
    "plan_item_spills",
    "submission_page_ref_path",
)
