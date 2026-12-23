"""Compact 6-view CoW layout, row models, and timestamp/key codecs for ``qexp.projections.observation``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final, Literal

from ... import kernel, project
from ... import storage as _storage
from .. import coverage as _cov

OBSERVATION_LAYOUT_VERSION: Final[int] = 1
OBSERVATION_PAGE_MAX_BYTES: Final[int] = 49_152
OBSERVATION_PAGE_MAX_ENTRIES: Final[int] = 256
OBSERVATION_VIEW_TAGS: Final[tuple[str, ...]] = ("0", "1", "2", "3", "4", "5")
OBSERVATION_VIEW_MAX_ENTRIES: Final[Mapping[str, int]] = MappingProxyType(
    {
        "0": 256,
        "1": 512,
        "2": 512,
        "3": 512,
        "4": 768,
        "5": 768,
    }
)

VALID_PHASES: Final[frozenset[str]] = frozenset(("queued", "running", "succeeded", "failed", "cancelled", "blocked"))
ACTIVE_PHASES: Final[frozenset[str]] = frozenset(("queued", "running", "blocked"))
TERMINAL_PHASES: Final[frozenset[str]] = frozenset(("succeeded", "failed", "cancelled"))
NON_FAILED_TERMINAL_PHASES: Final[frozenset[str]] = frozenset(("succeeded", "cancelled"))
VALID_LANES: Final[frozenset[str]] = frozenset(("gpu", "cpu"))
ACTIVE_BUCKETS: Final[tuple[str, ...]] = ("blocked", "queued_active", "queued_paused", "running")
_ACTIVE_BUCKET_SET: Final[frozenset[str]] = frozenset(ACTIVE_BUCKETS)
_VIEW_TAG_SET: Final[frozenset[str]] = frozenset(OBSERVATION_VIEW_TAGS)

_MAX_ORDINAL_US: Final[int] = 999_999_999_999_999_999

_ROW_KEYS: Final[frozenset[str]] = frozenset(
    (
        "task_id",
        "source_task_rev",
        "tombstone_bit",
        "submission_op_id",
        "name",
        "group_name",
        "phase",
        "paused",
        "phase_changed_at",
        "lane",
        "requested_gpus",
        "requested_cpus",
        "queue_rank",
        "claim_machine",
        "current_attempt_id",
        "created_at",
    )
)
_GROUP_ROW_KEYS: Final[frozenset[str]] = frozenset(
    ("group_name", "task_id", "phase", "paused", "lane", "phase_changed_at")
)
_HISTORY_ROW_KEYS: Final[frozenset[str]] = frozenset(
    ("task_id", "phase", "paused", "group_name", "name", "lane", "phase_changed_at")
)
_ACTIVE_ROW_KEYS: Final[frozenset[str]] = frozenset(
    ("task_id", "phase", "paused", "group_name", "lane", "queue_rank", "phase_changed_at")
)
_NAME_ENTRY_KEYS: Final[frozenset[str]] = frozenset(("name", "task_id"))
_FLOOR_ENTRY_KEYS: Final[frozenset[str]] = frozenset(("task_id", "rev", "tombstone_bit"))


def _corrupt(code: str, message: str, cause: BaseException | None = None) -> _cov.ProjectionUnavailableError:
    err = _cov.ProjectionUnavailableError(code, message, reason=_cov.ProjectionReasonCode.DIGEST_MISMATCH.to_ref())
    err.__cause__ = cause
    return err


def encode_utc_us(ts: str) -> int:
    """Encode any valid ISO-8601 UTC timestamp (including pre-1970) to monotonic microseconds since 0001-01-01."""
    dt = kernel.parse_utc_strict(ts)
    days = dt.toordinal() - 1
    return ((days * 86_400 + dt.hour * 3_600 + dt.minute * 60 + dt.second) * 1_000_000) + dt.microsecond


def encode_inv_utc_us(ts: str) -> str:
    """Encode ``ts`` as a fixed-width 18-digit decimal string inverting chronological order."""
    return f"{_MAX_ORDINAL_US - encode_utc_us(ts):018d}"


def normalize_utc_micros(ts: str) -> str:
    """Normalize any valid UTC timestamp spelling to canonical ``YYYY-MM-DDTHH:MM:SS.ffffffZ``."""
    dt = kernel.parse_utc_strict(ts)
    return (
        f"{dt.year:04d}-{dt.month:02d}-{dt.day:02d}T{dt.hour:02d}:{dt.minute:02d}:{dt.second:02d}.{dt.microsecond:06d}Z"
    )


def active_bucket_for_row(phase: str, paused: bool) -> str | None:
    """Map an active task's ``(phase, paused)`` to its View ``'3'`` bucket, or ``None`` if terminal."""
    if phase == "blocked":
        return "blocked"
    if phase == "running":
        return "running"
    if phase == "queued":
        return "queued_paused" if paused else "queued_active"
    return None


def primary_key(task_id: str) -> tuple[str, str]:
    """Return View ``'0'`` primary sort key."""
    return ("0", task_id)


def group_key(group_name: str, task_id: str) -> tuple[str, str, str]:
    """Return View ``'1'`` ``by_group`` sort key (stable across phase transitions)."""
    return ("1", group_name, task_id)


def history_key(phase: str, phase_changed_at: str, task_id: str) -> tuple[str, str, str, str]:
    """Return View ``'2'`` ``by_history`` sort key (terminal tasks only)."""
    return ("2", phase, encode_inv_utc_us(phase_changed_at), task_id)


def active_key(bucket: str, task_id: str) -> tuple[str, str, str]:
    """Return View ``'3'`` ``by_active`` sort key."""
    return ("3", bucket, task_id)


def name_key(name: str, task_id: str) -> tuple[str, str, str]:
    """Return View ``'4'`` ``by_name`` sort key."""
    return ("4", name, task_id)


def floor_key(task_id: str) -> tuple[str, str]:
    """Return View ``'5'`` ``deletion_floors`` sort key."""
    return ("5", task_id)


def entry_key_for_view(view_tag: str, entry: Mapping[str, Any]) -> tuple[str, ...]:
    """Derive the exact CoW sort key for a validated entry dictionary in ``view_tag``."""
    if view_tag == "0":
        return primary_key(str(entry["task_id"]))
    if view_tag == "1":
        return group_key(str(entry["group_name"]), str(entry["task_id"]))
    if view_tag == "2":
        return history_key(str(entry["phase"]), str(entry["phase_changed_at"]), str(entry["task_id"]))
    if view_tag == "3":
        bucket = active_bucket_for_row(str(entry["phase"]), bool(entry["paused"]))
        if bucket is None:
            raise _corrupt("corrupt_observation_active_row", f"Non-active phase in View '3': {entry['phase']!r}.")
        return active_key(bucket, str(entry["task_id"]))
    if view_tag == "4":
        return name_key(str(entry["name"]), str(entry["task_id"]))
    if view_tag == "5":
        return floor_key(str(entry["task_id"]))
    raise kernel.ValidationError("invalid_observation_view", f"Unknown observation view tag: {view_tag!r}.")


def view_page_rel_path(view_tag: str, page_index: int, rev: int, digest: str) -> str:
    """Return canonical immutable CoW page relative path for ``view_tag``."""
    return f"pages/v{view_tag}.p{page_index:04d}.r{rev:010d}.{digest[:8]}.json"


def prefix_interval_matches(
    ref_min: tuple[Any, ...],
    ref_max: tuple[Any, ...],
    *,
    view_tag: str,
    prefix: str,
) -> bool:
    """Return True iff sorted key interval ``[ref_min, ref_max]`` can hold a ``view_tag`` key matching ``prefix``."""
    if not ref_min or not ref_max:
        return False
    if ref_max < (view_tag, prefix):
        return False
    min_tag = ref_min[0]
    if min_tag > view_tag:
        return False
    if min_tag < view_tag:
        return True
    if len(ref_min) < 2:
        return True
    first_val = str(ref_min[1])
    return first_val < prefix or first_val.startswith(prefix)


@dataclass(frozen=True, slots=True)
class ObservationRow:
    """Full task observation row stored in View ``'0'`` (primary) CoW pages."""

    task_id: str
    source_task_rev: int
    tombstone_bit: Literal[0, 1]
    submission_op_id: str | None
    name: str
    group_name: str | None
    phase: str
    paused: bool
    phase_changed_at: str
    lane: Literal["gpu", "cpu"]
    requested_gpus: int
    requested_cpus: int | None
    queue_rank: int | None
    claim_machine: str | None
    current_attempt_id: str | None
    created_at: str

    def __post_init__(self) -> None:
        kernel.TaskId(self.task_id)
        kernel.require_strict_int(self.source_task_rev, "source_task_rev", min_value=0)
        bit = kernel.require_strict_int(self.tombstone_bit, "tombstone_bit", min_value=0, max_value=1)
        object.__setattr__(self, "tombstone_bit", 1 if bit else 0)
        kernel.require_bounded_utf8(self.name, "name", max_bytes=256)
        for val, cls in (
            (self.submission_op_id, kernel.OperationId),
            (self.group_name, kernel.GroupName),
            (self.claim_machine, kernel.MachineName),
        ):
            if val is not None:
                cls(val)
        if type(self.phase) is not str or self.phase not in VALID_PHASES:
            raise kernel.ValidationError("invalid_task_phase", f"Invalid task phase: {self.phase!r}.")
        kernel.require_strict_bool(self.paused, "paused")
        for field_name, ts in (("phase_changed_at", self.phase_changed_at), ("created_at", self.created_at)):
            if not kernel.is_valid_utc_timestamp(ts):
                raise kernel.ValidationError(f"invalid_{field_name}", f"Invalid UTC: {ts!r}.")
        if type(self.lane) is not str or self.lane not in VALID_LANES:
            raise kernel.ValidationError("invalid_lane", f"Invalid lane: {self.lane!r}.")
        kernel.require_strict_int(self.requested_gpus, "requested_gpus", min_value=0)
        if self.requested_cpus is not None:
            kernel.require_strict_int(self.requested_cpus, "requested_cpus", min_value=1)
        if self.queue_rank is not None:
            kernel.require_strict_int(self.queue_rank, "queue_rank")
        if self.current_attempt_id is not None:
            kernel.AttemptId.parse(self.current_attempt_id)

    @property
    def monotonic_key(self) -> tuple[int, int]:
        return (self.source_task_rev, self.tombstone_bit)

    def to_dict(self) -> dict[str, Any]:
        return {field_name: getattr(self, field_name) for field_name in _ROW_KEYS}

    @classmethod
    def from_dict(cls, raw: object) -> ObservationRow:
        try:
            return cls(**_storage.require_mapping_exact_keys(raw, _ROW_KEYS, record_type="observation_row"))
        except (_storage.StrictJsonError, kernel.ValidationError, TypeError) as exc:
            raise _corrupt("corrupt_observation_row", str(exc), exc) from exc

    @classmethod
    def from_task_aggregate(cls, agg: project.TaskAggregate) -> ObservationRow:
        if not isinstance(agg, project.TaskAggregate):
            raise kernel.ValidationError("invalid_task_aggregate", f"Expected TaskAggregate, got {type(agg).__name__}.")
        return cls(
            task_id=agg.task_id.value,
            source_task_rev=0 if agg.rev is None else agg.rev.value,
            tombstone_bit=0,
            submission_op_id=None if agg.submission_op_id is None else agg.submission_op_id.value,
            name=agg.name,
            group_name=None if agg.group_name is None else agg.group_name.value,
            phase=agg.phase,
            paused=agg.scheduling.paused,
            phase_changed_at=agg.phase_changed_at,
            lane=agg.spec_ref.lane.value,
            requested_gpus=agg.spec_ref.requested_gpus,
            requested_cpus=agg.spec_ref.requested_cpus,
            queue_rank=agg.scheduling.queue_rank,
            claim_machine=None if agg.active_claim is None else agg.active_claim.machine_name.value,
            current_attempt_id=None if agg.current_attempt is None else agg.current_attempt.attempt_id.value,
            created_at=agg.created_at,
        )


@dataclass(frozen=True, slots=True)
class GroupMemberRow:
    """Compact covering row stored in View ``'1'`` (``by_group``) for grouped tasks."""

    group_name: str
    task_id: str
    phase: str
    paused: bool
    lane: Literal["gpu", "cpu"]
    phase_changed_at: str

    def __post_init__(self) -> None:
        kernel.GroupName(self.group_name)
        kernel.TaskId(self.task_id)
        if type(self.phase) is not str or self.phase not in VALID_PHASES:
            raise kernel.ValidationError("invalid_task_phase", f"Invalid task phase: {self.phase!r}.")
        kernel.require_strict_bool(self.paused, "paused")
        if type(self.lane) is not str or self.lane not in VALID_LANES:
            raise kernel.ValidationError("invalid_lane", f"Invalid lane: {self.lane!r}.")
        if not kernel.is_valid_utc_timestamp(self.phase_changed_at):
            raise kernel.ValidationError("invalid_phase_changed_at", f"Invalid UTC: {self.phase_changed_at!r}.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_name": self.group_name,
            "task_id": self.task_id,
            "phase": self.phase,
            "paused": self.paused,
            "lane": self.lane,
            "phase_changed_at": self.phase_changed_at,
        }

    @classmethod
    def from_dict(cls, raw: object) -> GroupMemberRow:
        try:
            return cls(**_storage.require_mapping_exact_keys(raw, _GROUP_ROW_KEYS, record_type="group_member_row"))
        except (_storage.StrictJsonError, kernel.ValidationError, TypeError) as exc:
            raise _corrupt("corrupt_group_member_row", str(exc), exc) from exc

    @classmethod
    def from_observation_dict(cls, row: Mapping[str, Any]) -> GroupMemberRow:
        return cls(
            group_name=row["group_name"],
            task_id=row["task_id"],
            phase=row["phase"],
            paused=row["paused"],
            lane=row["lane"],
            phase_changed_at=row["phase_changed_at"],
        )


@dataclass(frozen=True, slots=True)
class HistoryIndexRow:
    """Compact covering row stored in View ``'2'`` (``by_history``) for terminal tasks."""

    task_id: str
    phase: str
    paused: bool
    group_name: str | None
    name: str
    lane: Literal["gpu", "cpu"]
    phase_changed_at: str

    def __post_init__(self) -> None:
        kernel.TaskId(self.task_id)
        if type(self.phase) is not str or self.phase not in TERMINAL_PHASES:
            raise kernel.ValidationError("invalid_history_phase", f"Expected terminal phase, got {self.phase!r}.")
        kernel.require_strict_bool(self.paused, "paused")
        if self.group_name is not None:
            kernel.GroupName(self.group_name)
        kernel.require_bounded_utf8(self.name, "name", max_bytes=256)
        if type(self.lane) is not str or self.lane not in VALID_LANES:
            raise kernel.ValidationError("invalid_lane", f"Invalid lane: {self.lane!r}.")
        if not kernel.is_valid_utc_timestamp(self.phase_changed_at):
            raise kernel.ValidationError("invalid_phase_changed_at", f"Invalid UTC: {self.phase_changed_at!r}.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "phase": self.phase,
            "paused": self.paused,
            "group_name": self.group_name,
            "name": self.name,
            "lane": self.lane,
            "phase_changed_at": self.phase_changed_at,
        }

    @classmethod
    def from_dict(cls, raw: object) -> HistoryIndexRow:
        try:
            return cls(**_storage.require_mapping_exact_keys(raw, _HISTORY_ROW_KEYS, record_type="history_index_row"))
        except (_storage.StrictJsonError, kernel.ValidationError, TypeError) as exc:
            raise _corrupt("corrupt_history_index_row", str(exc), exc) from exc

    @classmethod
    def from_observation_dict(cls, row: Mapping[str, Any]) -> HistoryIndexRow:
        return cls(
            task_id=row["task_id"],
            phase=row["phase"],
            paused=row["paused"],
            group_name=row["group_name"],
            name=row["name"],
            lane=row["lane"],
            phase_changed_at=row["phase_changed_at"],
        )


@dataclass(frozen=True, slots=True)
class ActiveIndexRow:
    """Compact covering row stored in View ``'3'`` (``by_active``) for active tasks."""

    task_id: str
    phase: str
    paused: bool
    group_name: str | None
    lane: Literal["gpu", "cpu"]
    queue_rank: int | None
    phase_changed_at: str

    def __post_init__(self) -> None:
        kernel.TaskId(self.task_id)
        if type(self.phase) is not str or self.phase not in ACTIVE_PHASES:
            raise kernel.ValidationError("invalid_active_phase", f"Expected active phase, got {self.phase!r}.")
        kernel.require_strict_bool(self.paused, "paused")
        if self.group_name is not None:
            kernel.GroupName(self.group_name)
        if type(self.lane) is not str or self.lane not in VALID_LANES:
            raise kernel.ValidationError("invalid_lane", f"Invalid lane: {self.lane!r}.")
        if self.queue_rank is not None:
            kernel.require_strict_int(self.queue_rank, "queue_rank")
        if not kernel.is_valid_utc_timestamp(self.phase_changed_at):
            raise kernel.ValidationError("invalid_phase_changed_at", f"Invalid UTC: {self.phase_changed_at!r}.")

    @property
    def active_bucket(self) -> str:
        bucket = active_bucket_for_row(self.phase, self.paused)
        assert bucket is not None
        return bucket

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "phase": self.phase,
            "paused": self.paused,
            "group_name": self.group_name,
            "lane": self.lane,
            "queue_rank": self.queue_rank,
            "phase_changed_at": self.phase_changed_at,
        }

    @classmethod
    def from_dict(cls, raw: object) -> ActiveIndexRow:
        try:
            return cls(**_storage.require_mapping_exact_keys(raw, _ACTIVE_ROW_KEYS, record_type="active_index_row"))
        except (_storage.StrictJsonError, kernel.ValidationError, TypeError) as exc:
            raise _corrupt("corrupt_active_index_row", str(exc), exc) from exc

    @classmethod
    def from_observation_dict(cls, row: Mapping[str, Any]) -> ActiveIndexRow:
        return cls(
            task_id=row["task_id"],
            phase=row["phase"],
            paused=row["paused"],
            group_name=row["group_name"],
            lane=row["lane"],
            queue_rank=row["queue_rank"],
            phase_changed_at=row["phase_changed_at"],
        )


def encode_name_entry(name: str, task_id: str) -> dict[str, str]:
    """Encode a View ``'4'`` (``by_name``) entry."""
    kernel.require_bounded_utf8(name, "name", max_bytes=256)
    kernel.TaskId(task_id)
    return {"name": name, "task_id": task_id}


def decode_name_entry(raw: object) -> tuple[str, str]:
    """Strictly decode a View ``'4'`` entry into ``(name, task_id)``."""
    try:
        parsed = _storage.require_mapping_exact_keys(raw, _NAME_ENTRY_KEYS, record_type="name_index_entry")
        name = parsed["name"]
        task_id = parsed["task_id"]
        kernel.require_bounded_utf8(name, "name", max_bytes=256)
        kernel.TaskId(task_id)
        return name, task_id
    except (_storage.StrictJsonError, kernel.ValidationError, TypeError) as exc:
        raise _corrupt("corrupt_name_index_entry", str(exc), exc) from exc


def encode_floor_entry(task_id: str, floor: _cov.DeletionFloor) -> dict[str, Any]:
    """Encode a View ``'5'`` (``deletion_floors``) entry."""
    kernel.TaskId(task_id)
    if type(floor) is not _cov.DeletionFloor:
        raise kernel.ValidationError("invalid_deletion_floor", "Expected DeletionFloor.")
    return {"task_id": task_id, "rev": list(floor.rev), "tombstone_bit": floor.tombstone_bit}


def decode_floor_entry(raw: object) -> tuple[str, _cov.DeletionFloor]:
    """Strictly decode a View ``'5'`` entry into ``(task_id, DeletionFloor)``."""
    try:
        parsed = _storage.require_mapping_exact_keys(raw, _FLOOR_ENTRY_KEYS, record_type="floor_index_entry")
        tid = kernel.TaskId(parsed["task_id"]).value
        floor = _cov.DeletionFloor(rev=parsed["rev"], tombstone_bit=parsed["tombstone_bit"])
        return tid, floor
    except (_storage.StrictJsonError, kernel.ValidationError, TypeError) as exc:
        raise _corrupt("corrupt_floor_index_entry", str(exc), exc) from exc


def validate_observation_manifest_meta(
    manifest: Mapping[str, Any],
) -> tuple[int, dict[str, int], int, dict[str, int]]:
    """Validate ``obs_layout_version == 1`` metadata, returning ``(entry_count, phase_counts, paused, view_counts)``."""
    version = manifest.get("obs_layout_version")
    if type(version) is not int or version != OBSERVATION_LAYOUT_VERSION:
        raise _corrupt(
            "corrupt_observation_manifest",
            f"Unsupported observation layout version: {version!r} (expected {OBSERVATION_LAYOUT_VERSION}).",
        )
    try:
        entry_count = kernel.require_strict_int(manifest["entry_count"], "entry_count", min_value=0)
        paused = kernel.require_strict_int(manifest["paused_queued_count"], "paused_queued_count", min_value=0)
    except (KeyError, kernel.ValidationError) as exc:
        raise _corrupt("corrupt_observation_manifest", f"Invalid manifest counter: {exc}", exc) from exc

    raw_phases = manifest.get("phase_counts")
    if not isinstance(raw_phases, Mapping):
        raise _corrupt("corrupt_observation_manifest", "Manifest phase_counts must be a mapping.")
    phase_counts: dict[str, int] = {}
    for phase, value in raw_phases.items():
        if type(phase) is not str or phase not in VALID_PHASES:
            raise _corrupt("corrupt_observation_manifest", f"Invalid phase key: {phase!r}.")
        try:
            cnt = kernel.require_strict_int(value, f"phase_counts[{phase}]", min_value=0)
        except kernel.ValidationError as exc:
            raise _corrupt("corrupt_observation_manifest", str(exc), exc) from exc
        if cnt > 0:
            phase_counts[phase] = cnt

    raw_views = manifest.get("view_counts")
    if not isinstance(raw_views, Mapping) or set(raw_views) != _VIEW_TAG_SET:
        raise _corrupt("corrupt_observation_manifest", "Manifest view_counts must contain exact keys '0'..'5'.")
    view_counts: dict[str, int] = {}
    for tag in OBSERVATION_VIEW_TAGS:
        try:
            view_counts[tag] = kernel.require_strict_int(raw_views[tag], f"view_counts[{tag}]", min_value=0)
        except kernel.ValidationError as exc:
            raise _corrupt("corrupt_observation_manifest", str(exc), exc) from exc
    if view_counts["0"] != entry_count:
        raise _corrupt(
            "corrupt_observation_manifest",
            f"view_counts['0'] ({view_counts['0']}) != entry_count ({entry_count}).",
        )
    return entry_count, dict(sorted(phase_counts.items())), paused, view_counts


def build_observation_manifest_extra(
    *,
    entry_count: int,
    phase_counts: Mapping[str, int],
    paused_queued_count: int,
    view_counts: Mapping[str, int],
) -> dict[str, Any]:
    """Build canonical fixed-size observation manifest ``extra_fields``."""
    return {
        "obs_layout_version": OBSERVATION_LAYOUT_VERSION,
        "entry_count": entry_count,
        "phase_counts": {k: v for k, v in sorted(phase_counts.items()) if v > 0},
        "paused_queued_count": paused_queued_count,
        "view_counts": {tag: int(view_counts[tag]) for tag in OBSERVATION_VIEW_TAGS},
    }


__all__ = (
    "ACTIVE_BUCKETS",
    "ACTIVE_PHASES",
    "NON_FAILED_TERMINAL_PHASES",
    "OBSERVATION_LAYOUT_VERSION",
    "OBSERVATION_PAGE_MAX_BYTES",
    "OBSERVATION_PAGE_MAX_ENTRIES",
    "OBSERVATION_VIEW_MAX_ENTRIES",
    "OBSERVATION_VIEW_TAGS",
    "TERMINAL_PHASES",
    "VALID_LANES",
    "VALID_PHASES",
    "ActiveIndexRow",
    "GroupMemberRow",
    "HistoryIndexRow",
    "ObservationRow",
    "active_bucket_for_row",
    "active_key",
    "build_observation_manifest_extra",
    "decode_floor_entry",
    "decode_name_entry",
    "encode_floor_entry",
    "encode_inv_utc_us",
    "encode_name_entry",
    "encode_utc_us",
    "entry_key_for_view",
    "floor_key",
    "group_key",
    "history_key",
    "name_key",
    "normalize_utc_micros",
    "prefix_interval_matches",
    "primary_key",
    "validate_observation_manifest_meta",
    "view_page_rel_path",
)
