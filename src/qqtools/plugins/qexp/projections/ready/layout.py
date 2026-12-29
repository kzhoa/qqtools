"""Ready-bucket addressing, immutable entry/meta models, and pure helpers."""

from __future__ import annotations

import re
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

from ... import kernel, project
from ... import storage as _storage
from ..coverage import CowPageRef, CowPageStore, ProjectionReasonCode, ProjectionUnavailableError

MAX_SUBSETS_PER_OWNER: Final[int] = 64
READY_PAGE_MAX_ENTRIES: Final[int] = 512
READY_PAGE_MAX_BYTES: Final[int] = 57_344
READY_STALE_PREFIX_COMPACT_THRESHOLD: Final[int] = 16
_HEADER_RESERVE: Final[int] = 768

EligibilityKind = Literal["any", "machine", "subset"]
BucketLane = Literal["gpu", "cpu"]

_VALID_LANES: Final[frozenset[str]] = frozenset({"gpu", "cpu"})
_TOKEN_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}\Z", re.ASCII)
_ADDR_KEYS: Final[frozenset[str]] = frozenset({"owner_key", "eligibility_key", "lane", "width"})
_ENTRY_KEYS: Final[frozenset[str]] = frozenset(
    {"queue_rank", "task_id", "ready_generation", "source_task_rev", "tombstone_bit"}
)
_META_KEYS: Final[frozenset[str]] = frozenset(
    {"bucket_name", "address", "revision", "entry_count", "dead_prefix_count", "page_refs"}
)


def _corrupt(code: str, message: str, cause: BaseException | None = None) -> ProjectionUnavailableError:
    err = ProjectionUnavailableError(code, message, reason=ProjectionReasonCode.DIGEST_MISMATCH.to_ref())
    err.__cause__ = cause
    return err


def _validate_token(value: object, name: str) -> str:
    if type(value) is not str or _TOKEN_RE.fullmatch(value) is None or value in {".", ".."} or ".." in value:
        raise kernel.ValidationError(f"invalid_{name}", f"Invalid filesystem-safe {name}: {value!r}.")
    return value


def _validate_lane(value: object) -> BucketLane:
    raw = value.value if type(value) is kernel.Lane else value
    if type(raw) is not str or raw not in _VALID_LANES:
        raise kernel.ValidationError("invalid_bucket_lane", f"lane must be 'gpu' or 'cpu', got {value!r}.")
    return "gpu" if raw == "gpu" else "cpu"


def _validate_owner_key(value: object) -> str:
    owner = _validate_token(value, "owner_key")
    if owner == "standalone":
        return owner
    if owner.startswith("group."):
        kernel.GroupName(owner.removeprefix("group."))
        return owner
    if owner.startswith("machine."):
        kernel.MachineName(owner.removeprefix("machine."))
        return owner
    raise kernel.ValidationError("invalid_owner_key", f"Unsupported ready owner_key: {owner!r}.")


def _validate_eligibility_key(value: object) -> str:
    elig = _validate_token(value, "eligibility_key")
    if elig == "any":
        return elig
    if elig.startswith("m."):
        kernel.MachineName(elig.removeprefix("m."))
        return elig
    if elig.startswith("sub."):
        kernel.require_hex_token(elig.removeprefix("sub."), "subset_id", min_length=12, max_length=12)
        return elig
    raise kernel.ValidationError("invalid_eligibility_key", f"Unsupported eligibility_key: {elig!r}.")


def _normalize_machine_names(machines: Sequence[kernel.MachineName | str]) -> tuple[kernel.MachineName, ...]:
    unique: set[kernel.MachineName] = set()
    for item in machines:
        if type(item) is kernel.MachineName:
            unique.add(item)
        elif type(item) is str:
            unique.add(kernel.MachineName(item))
        else:
            raise kernel.ValidationError(
                "invalid_machine_name",
                f"Expected MachineName or str, got {type(item).__name__}.",
            )
    return tuple(sorted(unique))


def eligibility_key_for_machines(
    machines: Sequence[kernel.MachineName | str] | None,
) -> tuple[str, str | None, tuple[str, ...]]:
    """Derive ``(eligibility_key, subset_id, sorted_unique_machine_names)`` for a placement.

    Delegates subset ID calculation exclusively to ``kernel.machine_subset_id``.
    """
    if machines is None:
        return ("any", None, ())
    if isinstance(machines, (str, bytes, bytearray)) or not isinstance(machines, Sequence):
        raise kernel.ValidationError("invalid_machines", "machines must be a sequence or None.")
    normalized = _normalize_machine_names(machines)
    if not normalized:
        return ("any", None, ())
    if len(normalized) == 1:
        name = normalized[0].value
        return (f"m.{name}", None, (name,))
    subset_id = kernel.machine_subset_id(normalized)
    return (f"sub.{subset_id}", subset_id, tuple(machine.value for machine in normalized))


def owner_key_from_scope_key(scope_key: kernel.ScopeKey) -> str:
    """Return the validated leaf ``owner_key`` for a ``ready:<owner_key>`` ``ScopeKey``."""
    if type(scope_key) is not kernel.ScopeKey:
        raise kernel.ValidationError("invalid_scope_key", f"Expected ScopeKey, got {type(scope_key).__name__}.")
    raw = scope_key.value
    if not raw.startswith("ready:") or raw == "ready:catalog" or raw.startswith("ready:gather."):
        raise kernel.ValidationError("invalid_ready_owner_scope", f"Not a ready leaf owner scope: {raw!r}.")
    return _validate_owner_key(raw.removeprefix("ready:"))


def ready_owner_dir(layout: project.ProjectLayout, owner_key: str) -> Path:
    """Return ``<shared_root>/indexes/ready/owners/<owner_key>`` for a validated owner."""
    if not isinstance(layout, project.ProjectLayout):
        raise kernel.ValidationError("invalid_project_layout", f"Expected ProjectLayout, got {type(layout).__name__}.")
    return layout.ready_indexes_dir / "owners" / _validate_owner_key(owner_key)


@dataclass(frozen=True, slots=True)
class PersistedBucketAddress:
    """Canonical persisted ``(owner_key, eligibility_key, lane, width[, expedited])`` bucket address."""

    owner_key: str
    eligibility_key: str
    lane: BucketLane
    width: int
    expedited: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "owner_key", _validate_owner_key(self.owner_key))
        object.__setattr__(self, "eligibility_key", _validate_eligibility_key(self.eligibility_key))
        object.__setattr__(self, "lane", _validate_lane(self.lane))
        kernel.require_strict_int(self.width, "width", min_value=0)
        kernel.require_strict_bool(self.expedited, "expedited")

    @property
    def bucket_name(self) -> str:
        """Return deterministic filesystem-safe bucket prefix."""
        return bucket_name_for_address(self)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to canonical JSON-compatible mapping."""
        out: dict[str, Any] = {
            "owner_key": self.owner_key,
            "eligibility_key": self.eligibility_key,
            "lane": self.lane,
            "width": self.width,
        }
        if self.expedited:
            out["expedited"] = True
        return out

    @classmethod
    def from_dict(cls, raw: object) -> PersistedBucketAddress:
        """Strictly deserialize a persisted ``PersistedBucketAddress``."""
        try:
            parsed = _storage.require_mapping_exact_keys(
                raw, _ADDR_KEYS, optional={"expedited"}, record_type="ready_bucket_address"
            )
            return cls(
                owner_key=parsed["owner_key"],
                eligibility_key=parsed["eligibility_key"],
                lane=parsed["lane"],
                width=parsed["width"],
                expedited=parsed.get("expedited", False),
            )
        except (_storage.StrictJsonError, kernel.ValidationError) as exc:
            raise _corrupt("corrupt_ready_bucket_address", str(exc), exc) from exc


def bucket_name_for_address(addr: PersistedBucketAddress) -> str:
    """Return deterministic filesystem-safe bucket prefix ``<elig>.<lane>.w<width>[.expedited]``."""
    if type(addr) is not PersistedBucketAddress:
        raise kernel.ValidationError(
            "invalid_bucket_address", f"Expected PersistedBucketAddress, got {type(addr).__name__}."
        )
    base = f"{addr.eligibility_key}.{addr.lane}.w{addr.width}"
    return f"{base}.expedited" if addr.expedited else base


@dataclass(frozen=True, slots=True)
class BucketEntry:
    """Single queued task entry stored in a sorted ready bucket page."""

    queue_rank: int
    task_id: kernel.TaskId
    ready_generation: int
    source_task_rev: int
    tombstone_bit: Literal[0, 1] = 0

    def __post_init__(self) -> None:
        kernel.require_strict_int(self.queue_rank, "queue_rank")
        if type(self.task_id) is not kernel.TaskId:
            raise kernel.ValidationError("invalid_task_id", f"Expected TaskId, got {type(self.task_id).__name__}.")
        kernel.require_strict_int(self.ready_generation, "ready_generation", min_value=1)
        kernel.require_strict_int(self.source_task_rev, "source_task_rev", min_value=0)
        bit: Literal[0, 1] = (
            1 if kernel.require_strict_int(self.tombstone_bit, "tombstone_bit", min_value=0, max_value=1) else 0
        )
        object.__setattr__(self, "tombstone_bit", bit)

    @property
    def sort_key(self) -> tuple[int, str]:
        """Return strict bucket ordering key ``(queue_rank, task_id)``."""
        return (self.queue_rank, self.task_id.value)

    @property
    def monotonic_key(self) -> tuple[int, int]:
        """Return monotonic version key ``(source_task_rev, tombstone_bit)``."""
        return (self.source_task_rev, self.tombstone_bit)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to canonical JSON-compatible mapping."""
        return {
            "queue_rank": self.queue_rank,
            "task_id": self.task_id.value,
            "ready_generation": self.ready_generation,
            "source_task_rev": self.source_task_rev,
            "tombstone_bit": self.tombstone_bit,
        }

    @classmethod
    def from_dict(cls, raw: object) -> BucketEntry:
        """Strictly deserialize a persisted ``BucketEntry``."""
        try:
            parsed = _storage.require_mapping_exact_keys(raw, _ENTRY_KEYS, record_type="ready_bucket_entry")
            return cls(
                queue_rank=parsed["queue_rank"],
                task_id=kernel.TaskId(parsed["task_id"]),
                ready_generation=parsed["ready_generation"],
                source_task_rev=parsed["source_task_rev"],
                tombstone_bit=parsed["tombstone_bit"],
            )
        except (_storage.StrictJsonError, kernel.ValidationError) as exc:
            raise _corrupt("corrupt_ready_bucket_entry", str(exc), exc) from exc


@dataclass(frozen=True, slots=True)
class BucketMeta:
    """Persisted metadata and immutable page references for one ready bucket."""

    bucket_name: str
    address: PersistedBucketAddress
    revision: int
    entry_count: int
    dead_prefix_count: int
    page_refs: tuple[CowPageRef, ...]

    def __post_init__(self) -> None:
        if type(self.address) is not PersistedBucketAddress:
            raise kernel.ValidationError("invalid_bucket_address", "address must be a PersistedBucketAddress.")
        if self.bucket_name != self.address.bucket_name:
            raise kernel.ValidationError(
                "bucket_name_mismatch",
                f"bucket_name {self.bucket_name!r} != {self.address.bucket_name!r}.",
            )
        kernel.require_strict_int(self.revision, "revision", min_value=0)
        kernel.require_strict_int(self.entry_count, "entry_count", min_value=0)
        kernel.require_strict_int(self.dead_prefix_count, "dead_prefix_count", min_value=0)
        refs = tuple(self.page_refs)
        if any(type(ref) is not CowPageRef for ref in refs):
            raise kernel.ValidationError("invalid_page_refs", "page_refs must contain CowPageRef instances.")
        object.__setattr__(self, "page_refs", refs)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to canonical JSON-compatible mapping."""
        return {
            "bucket_name": self.bucket_name,
            "address": self.address.to_dict(),
            "revision": self.revision,
            "entry_count": self.entry_count,
            "dead_prefix_count": self.dead_prefix_count,
            "page_refs": [ref.to_dict() for ref in self.page_refs],
        }

    @classmethod
    def from_dict(cls, raw: object) -> BucketMeta:
        """Strictly deserialize a persisted ``BucketMeta``."""
        try:
            parsed = _storage.require_mapping_exact_keys(raw, _META_KEYS, record_type="ready_bucket_meta")
            if type(parsed["page_refs"]) not in (list, tuple):
                raise _corrupt("corrupt_ready_bucket_meta", "page_refs must be a JSON array.")
            return cls(
                bucket_name=parsed["bucket_name"],
                address=PersistedBucketAddress.from_dict(parsed["address"]),
                revision=parsed["revision"],
                entry_count=parsed["entry_count"],
                dead_prefix_count=parsed["dead_prefix_count"],
                page_refs=tuple(CowPageRef.from_dict(item) for item in parsed["page_refs"]),
            )
        except ProjectionUnavailableError:
            raise
        except (_storage.StrictJsonError, kernel.ValidationError, TypeError) as exc:
            raise _corrupt("corrupt_ready_bucket_meta", str(exc), exc) from exc


def compute_task_relative_position(
    target_rank: int,
    target_task_id: kernel.TaskId,
    ordered_entries: Sequence[BucketEntry],
) -> int | None:
    """Binary-search ``ordered_entries`` sorted by ``(queue_rank, task_id)``.

    Returns the 0-based position when found or exact rank insertion position in
    non-empty sequences, and ``None`` when ``ordered_entries`` is empty.
    """
    kernel.require_strict_int(target_rank, "target_rank")
    if type(target_task_id) is not kernel.TaskId:
        raise kernel.ValidationError("invalid_task_id", f"Expected TaskId, got {type(target_task_id).__name__}.")
    if not ordered_entries:
        return None
    target_key = (target_rank, target_task_id.value)
    return bisect_left(ordered_entries, target_key, key=lambda entry: entry.sort_key)


def pack_bucket_entry_chunks(
    entries: Sequence[BucketEntry],
    *,
    key_prefix: tuple[Any, ...] = (),
    already_sorted: bool = False,
) -> list[list[dict[str, Any]]]:
    """Pack sorted bucket entries into page-sized row chunks respecting Ready page bounds.

    ``key_prefix`` accounts for exact encoded key bounds (``()`` for legacy 2-tuple pages,
    ``(bucket_name,)`` for 3-tuple candidate pages).
    """
    ordered = entries if already_sorted else sorted(entries, key=lambda e: e.sort_key)
    chunks: list[list[dict[str, Any]]] = []
    prefix_list = list(key_prefix)
    for row in (e.to_dict() for e in ordered):
        cand = [*chunks[-1], row] if chunks else [row]
        lo = [*prefix_list, cand[0]["queue_rank"], cand[0]["task_id"]]
        hi = [*prefix_list, cand[-1]["queue_rank"], cand[-1]["task_id"]]
        size = len(_storage.canonical_json_bytes({"entries": cand, "min_key": lo, "max_key": hi}))
        if chunks and len(cand) <= READY_PAGE_MAX_ENTRIES and size + _HEADER_RESERVE <= READY_PAGE_MAX_BYTES:
            chunks[-1].append(row)
        else:
            chunks.append([row])
    return chunks


def write_bucket_pages(
    cow: CowPageStore, inc: str, addr: PersistedBucketAddress, brev: int, entries: Sequence[BucketEntry]
) -> BucketMeta:
    """Pack entries strictly sorted by ``(queue_rank, task_id)`` into immutable CoW pages."""
    ordered = sorted(entries, key=lambda e: e.sort_key)
    chunks = pack_bucket_entry_chunks(ordered, already_sorted=True)
    bhash = _storage.canonical_json_digest(addr.bucket_name)[:8]
    refs = []
    for i, c in enumerate(chunks):
        dig = _storage.canonical_json_digest((inc, addr.bucket_name, brev, i, c))[:8]
        rel = f"pages/bkt.{bhash}.p{i:04d}.r{brev:010d}.{dig}.json"
        lo_k, hi_k = (c[0]["queue_rank"], c[0]["task_id"]), (c[-1]["queue_rank"], c[-1]["task_id"])
        kw = dict(incarnation=inc, page_rev=brev, page_index=i, entries=c, min_key=lo_k, max_key=hi_k, rel_path=rel)
        refs.append(cow.write_page(**kw, max_bytes=READY_PAGE_MAX_BYTES))
    return BucketMeta(addr.bucket_name, addr, brev, len(ordered), 0, tuple(refs))


def bucket_priority_band(group_priority: kernel.GroupPriority | str, *, expedited: bool = False) -> int:
    """Return canonical scheduling priority band for a bucket stream."""
    return kernel.priority_band(group_priority, expedited=expedited)


def stream_priority_prefix(
    role_rank: int,
    group_priority: kernel.GroupPriority | str,
    *,
    expedited: bool = False,
) -> tuple[int, int]:
    """Return the ``(role_rank, priority_band)`` prefix key for a bucket stream."""
    return (
        kernel.require_strict_int(role_rank, "role_rank", min_value=0, max_value=1),
        bucket_priority_band(group_priority, expedited=expedited),
    )


def page_min_sort_key(ref: CowPageRef) -> tuple[int, str]:
    """Extract the intra-bucket ``(queue_rank, task_id)`` lower bound from a ``CowPageRef``."""
    return (int(ref.min_key[0]), str(ref.min_key[1]))


def page_max_sort_key(ref: CowPageRef) -> tuple[int, str]:
    """Extract the intra-bucket ``(queue_rank, task_id)`` upper bound from a ``CowPageRef``."""
    return (int(ref.max_key[0]), str(ref.max_key[1]))


__all__ = (
    "MAX_SUBSETS_PER_OWNER",
    "READY_PAGE_MAX_BYTES",
    "READY_PAGE_MAX_ENTRIES",
    "READY_STALE_PREFIX_COMPACT_THRESHOLD",
    "BucketEntry",
    "BucketLane",
    "BucketMeta",
    "EligibilityKind",
    "PersistedBucketAddress",
    "bucket_name_for_address",
    "bucket_priority_band",
    "compute_task_relative_position",
    "eligibility_key_for_machines",
    "owner_key_from_scope_key",
    "page_max_sort_key",
    "page_min_sort_key",
    "ready_owner_dir",
    "stream_priority_prefix",
)
