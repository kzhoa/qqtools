"""Format-7 ``Group`` aggregate cell store with object-local interval paging.

Owns ``SharedGroupLockRank.GROUP = 40`` exclusively.
"""

from __future__ import annotations

import hashlib
import re
import secrets
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from enum import IntEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal, NoReturn, TypeVar

from .. import kernel
from .. import storage as storage_mod
from ..kernel import CancellationBarrier
from ._common import normalize_utc as _utc
from ._common import require_type
from .format import FORMAT_VERSION
from .layout import GROUP_INTERVAL_PAGE_MAX_BYTES, GROUP_MAX_BYTES, ProjectLayout
from .locks import ProjectLockManager
from .scope_fence import ScopeTouch

GroupDispatchStateLiteral = Literal["active", "paused"]
GroupWorkerStateLiteral = Literal["active", "draining", "removing"]
GroupSchedulingRoleLiteral = Literal["primary", "borrow"]
LiveProgressModeLiteral = Literal["off", "on", "auto", "disabled"]
GroupObservationPolicySourceLiteral = Literal["default", "configured"]

GROUP_SCHEMA_FORMAT: Final[int] = FORMAT_VERSION
GROUP_KIND: Final[str] = "group"
GROUP_INTERVAL_PAGE_SCHEMA_VERSION: Final[int] = 1
GROUP_HOT_INTERVALS_MAX_ITEMS: Final[int] = 32
GROUP_HOT_INTERVALS_MAX_BYTES: Final[int] = 4_096
GROUP_INTERVAL_PAGE_MAX_ITEMS: Final[int] = 128

_IV_HDR_BYTES: Final[int] = 512
_DISPATCH_STATES: Final = frozenset({"active", "paused"})
_WORKER_STATES: Final = frozenset({"active", "draining", "removing"})
_SCHED_ROLES: Final = frozenset({"primary", "borrow"})
_LIVE_MODES: Final = frozenset({"off", "on", "auto", "disabled"})
_OBS_SOURCES: Final = frozenset({"default", "configured"})
_PAGE_REF_RE: Final = re.compile(r"^intervals/[A-Za-z0-9._-]+\Z", re.ASCII)
_PREV_KEYS: Final = frozenset({"page_ref", "digest"})
_IV_KEYS: Final = frozenset({"hot", "intervals_root"})
_CELL_STUB: Final[dict[str, Any]] = dict(
    format=1,
    cell_incarnation="0" * 32,
    rev=9_999_999_999,
    prev_rev=9_999_999_998,
    prev_digest="0" * 64,
    commit_nonce="0" * 32,
    payload_sha256="0" * 64,
)
_PAYLOAD_KEYS: Final = frozenset(
    "schema_format kind name dispatch_state dispatch_epoch worker_set_epoch group_epoch_digest next_seq "
    "pending_submission member_intervals worker_set cancellation_barriers completed_high_watermark "
    "observation_policy updated_at actor".split()
)
_OPTIONAL_PAYLOAD_KEYS: Final = frozenset({"priority"})
_T = TypeVar("_T")


class SharedGroupLockRank(IntEnum):
    """Shared lock rank owned exclusively by ``project/group_cell.py``."""

    GROUP = 40


class _DictRecord:
    __slots__ = ()

    def to_dict(self) -> dict[str, Any]:
        return _plain(self)


def _fail(msg: str, code: str = "corrupt_group_cell", cause: BaseException | None = None) -> NoReturn:
    raise kernel.FailClosedError(code, msg) from cause


def _req(name: str, val: object, cls: type[Any], *, opt: bool = False) -> None:
    require_type(name, val, cls, optional=opt)


def _lit(name: str, val: object, allowed: frozenset[str]) -> str:
    if type(val) is not str or val not in allowed:
        raise kernel.ValidationError(f"invalid_{name}", f"Invalid {name}: {val!r}.")
    return val


def _keys(data: object, keys: frozenset[str], rec: str) -> Mapping[str, Any]:
    try:
        return storage_mod.require_mapping_exact_keys(data, keys, record_type=rec)
    except storage_mod.StrictJsonError as exc:
        _fail(str(exc), cause=exc)


def _seq(name: str, val: object, cls: type[_T]) -> tuple[_T, ...]:
    if isinstance(val, (str, bytes, bytearray)) or not isinstance(val, Sequence):
        raise kernel.ValidationError(f"invalid_{name}", f"{name} must be a sequence.")
    items = tuple(val)
    for item in items:
        _req(name, item, cls)
    return items  # type: ignore[return-value]


def _load(cls: type[_T], data: object, rec: str, code: str = "corrupt_group_cell", **conv: Callable[[Any], Any]) -> _T:
    p = _keys(data, frozenset(f.name for f in fields(cls)), rec)
    try:
        return cls(**{k: conv[k](v) if k in conv else v for k, v in p.items()})
    except kernel.FailClosedError:
        raise
    except (kernel.ValidationError, TypeError) as exc:
        _fail(str(exc), code=code, cause=exc)


def _ref(raw: object, err: type[Exception] = kernel.ValidationError) -> str:
    if type(raw) is not str or _PAGE_REF_RE.fullmatch(raw) is None or ".." in raw:
        raise err("invalid_interval_page_ref", f"Invalid interval page_ref: {raw!r}.")
    return raw


def _freeze(val: Any, name: str) -> Any:
    if val is None or type(val) in (bool, int, float, str):
        return val
    if isinstance(val, Mapping) and all(type(k) is str for k in val):
        return MappingProxyType({k: _freeze(v, name) for k, v in val.items()})
    if isinstance(val, (list, tuple)):
        return tuple(_freeze(v, name) for v in val)
    raise kernel.ValidationError(f"invalid_{name}", f"Unsupported value or key type in {name}.")


def _plain(val: Any) -> Any:
    if isinstance(val, (kernel.OperationId, kernel.Digest, kernel.GroupName)):
        return val.value
    if hasattr(val, "__dataclass_fields__"):
        return {f.name: _plain(getattr(val, f.name)) for f in fields(val)}
    if isinstance(val, Mapping):
        return {k: _plain(v) for k, v in val.items()}
    return [_plain(v) for v in val] if type(val) is tuple else val


def _workers(raw: object) -> MappingProxyType[str, GroupWorkerEntry]:
    if not isinstance(raw, Mapping):
        raise kernel.ValidationError("invalid_worker_set", "worker_set must be a Mapping.")
    out: dict[str, GroupWorkerEntry] = {}
    for m, w in sorted(raw.items()):
        kernel.MachineName(m)
        _req("worker_entry", w, GroupWorkerEntry)
        out[m] = w
    return MappingProxyType(out)


def _actor(actor: kernel.VerifiedActor | Mapping[str, Any] | None) -> dict[str, Any] | None:
    if actor is None:
        return None
    if type(actor) is kernel.VerifiedActor:
        rid = None if actor.runtime_id is None else actor.runtime_id.value
        return {"principal": actor.principal.value, "machine_name": actor.machine_name.value, "runtime_id": rid}
    if isinstance(actor, Mapping):
        return _plain(_freeze(actor, "actor"))
    raise kernel.ValidationError("invalid_actor", f"Invalid actor type: {type(actor).__name__}.")


def _gname(value: kernel.GroupName | str) -> kernel.GroupName:
    return value if type(value) is kernel.GroupName else kernel.GroupName(value)


def _bkey(b: CancellationBarrier) -> tuple[str, int, bool]:
    return (b.obligation_id.value, b.high_watermark, b.terminate_running)


def compact_cancellation_barriers(
    barriers: Sequence[CancellationBarrier], completed_high_watermark: int = 0
) -> tuple[tuple[CancellationBarrier, ...], int]:
    """Keep active barriers sorted deterministically and fold completed high watermarks."""
    wm = kernel.require_strict_int(completed_high_watermark, "completed_high_watermark", min_value=0)
    active: list[CancellationBarrier] = []
    for b in _seq("cancellation_barriers", barriers, CancellationBarrier):
        if b.state == "completed":
            wm = max(wm, b.high_watermark)
        else:
            active.append(b)
    return tuple(sorted(active, key=_bkey)), wm


def _normalize_group_priority(raw: object) -> kernel.GroupPriority:
    if type(raw) is kernel.GroupPriority:
        return raw
    if type(raw) is str:
        try:
            return kernel.GroupPriority(raw)
        except ValueError:
            pass
    raise kernel.ValidationError("invalid_group_priority", f"Invalid group priority: {raw!r}.")


def compute_group_epoch_digest(
    *,
    group_name: kernel.GroupName,
    dispatch_state: GroupDispatchStateLiteral,
    dispatch_epoch: int,
    worker_set_epoch: int,
    worker_set: Mapping[str, GroupWorkerEntry],
    cancellation_barriers: Sequence[CancellationBarrier] = (),
    priority: kernel.GroupPriority | str = kernel.GroupPriority.NORMAL,
) -> kernel.Digest:
    """Compute the deterministic 64-hex ``group_epoch_digest``."""
    _req("group_name", group_name, kernel.GroupName)
    _lit("dispatch_state", dispatch_state, _DISPATCH_STATES)
    d_ep = kernel.require_strict_int(dispatch_epoch, "dispatch_epoch", min_value=0)
    w_ep = kernel.require_strict_int(worker_set_epoch, "worker_set_epoch", min_value=0)
    norm_priority = _normalize_group_priority(priority)
    wk = ("state", "scheduling_role", "gpu_limit_gpus", "state_epoch")
    workers = {m: {k: getattr(w, k) for k in wk} for m, w in _workers(worker_set).items()}
    active = (
        b for b in _seq("cancellation_barriers", cancellation_barriers, CancellationBarrier) if b.state == "active"
    )
    bk = ("high_watermark", "terminate_running")
    bs = [{"obligation_id": b.obligation_id.value, **{k: getattr(b, k) for k in bk}} for b in sorted(active, key=_bkey)]
    doc = dict(
        group_name=group_name.value,
        dispatch_state=dispatch_state,
        dispatch_epoch=d_ep,
        worker_set_epoch=w_ep,
        workers=workers,
        active_cancellation_barriers=bs,
    )
    if norm_priority is not kernel.GroupPriority.NORMAL:
        doc["priority"] = norm_priority.value
    return kernel.Digest(storage_mod.canonical_json_digest(doc))


@dataclass(frozen=True, slots=True)
class GroupWorkerEntry(_DictRecord):
    """Validated per-machine worker entry inside a Format-7 ``Group`` cell."""

    state: GroupWorkerStateLiteral
    scheduling_role: GroupSchedulingRoleLiteral
    gpu_limit_gpus: int | None
    state_epoch: int
    removal_obligation_id: kernel.OperationId | None = None

    def __post_init__(self) -> None:
        _lit("worker_state", self.state, _WORKER_STATES)
        _lit("scheduling_role", self.scheduling_role, _SCHED_ROLES)
        if self.gpu_limit_gpus is not None:
            kernel.require_strict_int(self.gpu_limit_gpus, "gpu_limit_gpus", min_value=1)
        kernel.require_strict_int(self.state_epoch, "state_epoch", min_value=0)
        _req("removal_obligation_id", self.removal_obligation_id, kernel.OperationId, opt=True)

    @classmethod
    def from_dict(cls, data: object) -> GroupWorkerEntry:
        return _load(
            cls, data, "group.worker_set", removal_obligation_id=lambda v: None if v is None else kernel.OperationId(v)
        )


@dataclass(frozen=True, slots=True)
class GroupMemberInterval(_DictRecord):
    """Immutable sequence-interval reference pointing at a committed submission."""

    seq_start: int
    seq_end: int
    op_id: kernel.OperationId
    page_count: int
    plan_root_digest: kernel.Digest

    def __post_init__(self) -> None:
        start = kernel.require_strict_int(self.seq_start, "seq_start", min_value=1)
        kernel.require_strict_int(self.seq_end, "seq_end", min_value=start)
        _req("op_id", self.op_id, kernel.OperationId)
        kernel.require_strict_int(self.page_count, "page_count", min_value=1)
        _req("plan_root_digest", self.plan_root_digest, kernel.Digest)

    @classmethod
    def from_dict(cls, data: object) -> GroupMemberInterval:
        return _load(cls, data, "group.member_interval", op_id=kernel.OperationId, plan_root_digest=kernel.Digest)


@dataclass(frozen=True, slots=True)
class GroupIntervalPageRoot(_DictRecord):
    """Head pointer to the object-local linked chain of immutable interval pages."""

    page_ref: str
    digest: kernel.Digest
    page_count: int
    total_intervals: int

    def __post_init__(self) -> None:
        _ref(self.page_ref)
        _req("digest", self.digest, kernel.Digest)
        kernel.require_strict_int(self.page_count, "page_count", min_value=1)
        kernel.require_strict_int(self.total_intervals, "total_intervals", min_value=1)

    @classmethod
    def from_dict(cls, data: object) -> GroupIntervalPageRoot:
        return _load(
            cls, data, "group.intervals_root", page_ref=lambda r: _ref(r, kernel.FailClosedError), digest=kernel.Digest
        )


@dataclass(frozen=True, slots=True)
class GroupIntervalPage:
    """Object-local immutable page at ``groups/<name>/intervals/p<idx>.<tx_hash>.<rand>.json``."""

    group_name: kernel.GroupName
    prev_page: Mapping[str, str] | None
    items: tuple[GroupMemberInterval, ...]
    schema_version: int = GROUP_INTERVAL_PAGE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        ver = kernel.require_strict_int(self.schema_version, "schema_version", min_value=1)
        if ver != GROUP_INTERVAL_PAGE_SCHEMA_VERSION:
            raise kernel.ValidationError("invalid_interval_page_schema", f"Unsupported schema: {ver}.")
        _req("group_name", self.group_name, kernel.GroupName)
        if self.prev_page is not None:
            m = _keys(self.prev_page, _PREV_KEYS, "interval_page.prev_page")
            prev = {"page_ref": _ref(m["page_ref"]), "digest": kernel.Digest(m["digest"]).value}
            object.__setattr__(self, "prev_page", MappingProxyType(prev))
        items = _seq("interval_page_items", self.items, GroupMemberInterval)
        if len(items) > GROUP_INTERVAL_PAGE_MAX_ITEMS:
            raise kernel.ValidationError("interval_page_overflow", f"Exceeds {GROUP_INTERVAL_PAGE_MAX_ITEMS} items.")
        object.__setattr__(self, "items", items)

    def to_envelope(self) -> dict[str, Any]:
        return _plain(self)

    @classmethod
    def from_envelope(cls, data: object, *, expected_group_name: kernel.GroupName | None = None) -> GroupIntervalPage:
        def _items(raw: Any) -> tuple[GroupMemberInterval, ...]:
            if type(raw) is not list:
                _fail("interval_page items must be a list.", "corrupt_group_interval_page")
            return tuple(GroupMemberInterval.from_dict(i) for i in raw)

        pg = _load(
            cls, data, "group.interval_page", "corrupt_group_interval_page", group_name=kernel.GroupName, items=_items
        )
        if expected_group_name is not None and pg.group_name != expected_group_name:
            _fail(f"interval_page group mismatch: {pg.group_name.value!r}.", "corrupt_group_interval_page")
        return pg


@dataclass(frozen=True, slots=True)
class PendingSubmissionRef(_DictRecord):
    """In-flight submission reservation embedded in a Format-7 ``Group`` cell."""

    op_id: kernel.OperationId
    seq_start: int
    seq_end: int
    plan_root_digest: kernel.Digest
    worker_delta: Mapping[str, Mapping[str, Any]] = field(default_factory=lambda: MappingProxyType({}))
    created_group: bool = False
    resolved_group_live_progress: bool = False

    def __post_init__(self) -> None:
        _req("op_id", self.op_id, kernel.OperationId)
        start = kernel.require_strict_int(self.seq_start, "seq_start", min_value=1)
        kernel.require_strict_int(self.seq_end, "seq_end", min_value=start)
        _req("plan_root_digest", self.plan_root_digest, kernel.Digest)
        kernel.require_strict_bool(self.created_group, "created_group")
        kernel.require_strict_bool(self.resolved_group_live_progress, "resolved_group_live_progress")
        if not isinstance(self.worker_delta, Mapping):
            raise kernel.ValidationError("invalid_worker_delta", "worker_delta must be a Mapping.")
        delta: dict[str, Mapping[str, Any]] = {}
        for m, entry in sorted(self.worker_delta.items()):
            kernel.MachineName(m)
            if not isinstance(entry, Mapping):
                raise kernel.ValidationError("invalid_worker_delta", f"worker_delta[{m!r}] must be a Mapping.")
            delta[m] = _freeze(entry, "worker_delta")
        object.__setattr__(self, "worker_delta", MappingProxyType(delta))

    @classmethod
    def from_dict(cls, data: object) -> PendingSubmissionRef:
        try:
            p = storage_mod.require_mapping_exact_keys(
                data,
                frozenset({"op_id", "seq_start", "seq_end", "plan_root_digest", "worker_delta", "created_group"}),
                optional=frozenset({"resolved_group_live_progress"}),
                record_type="group.pending_submission",
            )
        except storage_mod.StrictJsonError as exc:
            _fail(str(exc), cause=exc)
        try:
            return cls(
                op_id=kernel.OperationId(p["op_id"]),
                seq_start=p["seq_start"],
                seq_end=p["seq_end"],
                plan_root_digest=kernel.Digest(p["plan_root_digest"]),
                worker_delta=p["worker_delta"],
                created_group=p["created_group"],
                resolved_group_live_progress=p.get("resolved_group_live_progress", False),
            )
        except kernel.FailClosedError:
            raise
        except (kernel.ValidationError, TypeError) as exc:
            _fail(str(exc), cause=exc)


@dataclass(frozen=True, slots=True)
class GroupObservationPolicy(_DictRecord):
    """Group-scoped observation policy persisted in the ``Group`` cell.

    Newly created / unconfigured Groups default to ``live_progress_mode="off"``
    with ``source="default"`` (effective ``False``). Explicit opt-in via
    ``group set --live-progress`` writes ``live_progress_mode="on"`` with
    ``source="configured"``; ``--no-live-progress`` writes ``"off"`` with
    ``source="configured"``. Persisted ``"auto"`` or ``"disabled"`` values from
    earlier Format-7 Group cells deterministically evaluate to ``False``.
    """

    live_progress_mode: LiveProgressModeLiteral = "off"
    source: GroupObservationPolicySourceLiteral = "default"

    def __post_init__(self) -> None:
        _lit("live_progress_mode", self.live_progress_mode, _LIVE_MODES)
        _lit("source", self.source, _OBS_SOURCES)

    @property
    def effective_live_progress(self) -> bool:
        """Return the deterministic effective live-progress boolean for new submissions."""
        return self.live_progress_mode == "on"

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"live_progress_mode": self.live_progress_mode}
        if self.source == "configured":
            payload["source"] = "configured"
        return payload

    @classmethod
    def from_dict(cls, data: object) -> GroupObservationPolicy:
        try:
            mapping = storage_mod.require_mapping_exact_keys(
                data,
                frozenset({"live_progress_mode"}),
                optional=frozenset({"source"}),
                record_type="group.observation_policy",
            )
        except storage_mod.StrictJsonError as exc:
            _fail(str(exc), cause=exc)
        mode = mapping["live_progress_mode"]
        raw_source = mapping.get("source")
        source = ("configured" if mode == "on" else "default") if raw_source is None else raw_source
        try:
            return cls(live_progress_mode=mode, source=source)
        except (kernel.ValidationError, TypeError) as exc:
            _fail(str(exc), cause=exc)


@dataclass(frozen=True, slots=True)
class GroupAggregate:
    """Validated Format-7 ``Group`` aggregate snapshot (encoded file ``<= 16 KiB``)."""

    rev: kernel.Revision
    cell_incarnation: kernel.Incarnation
    name: kernel.GroupName
    dispatch_state: GroupDispatchStateLiteral
    dispatch_epoch: int
    worker_set_epoch: int
    group_epoch_digest: kernel.Digest
    next_seq: int
    pending_submission: PendingSubmissionRef | None
    member_intervals_hot: tuple[GroupMemberInterval, ...]
    intervals_root: GroupIntervalPageRoot | None
    worker_set: Mapping[str, GroupWorkerEntry]
    cancellation_barriers: tuple[CancellationBarrier, ...]
    completed_high_watermark: int
    observation_policy: GroupObservationPolicy
    updated_at: str
    actor: Mapping[str, Any] | None
    priority: kernel.GroupPriority = kernel.GroupPriority.NORMAL

    def __post_init__(self) -> None:
        for k, v, c, opt in (
            ("rev", self.rev, kernel.Revision, False),
            ("cell_incarnation", self.cell_incarnation, kernel.Incarnation, False),
            ("name", self.name, kernel.GroupName, False),
            ("group_epoch_digest", self.group_epoch_digest, kernel.Digest, False),
            ("pending_submission", self.pending_submission, PendingSubmissionRef, True),
            ("intervals_root", self.intervals_root, GroupIntervalPageRoot, True),
            ("observation_policy", self.observation_policy, GroupObservationPolicy, False),
            ("priority", self.priority, kernel.GroupPriority, False),
        ):
            _req(k, v, c, opt=opt)
        if self.rev.value < 1:
            raise kernel.ValidationError("invalid_revision", "GroupAggregate.rev must be >= 1.")
        _lit("dispatch_state", self.dispatch_state, _DISPATCH_STATES)
        for k, lo in (("dispatch_epoch", 0), ("worker_set_epoch", 0), ("next_seq", 1), ("completed_high_watermark", 0)):
            kernel.require_strict_int(getattr(self, k), k, min_value=lo)
        if not kernel.is_valid_utc_timestamp(self.updated_at):
            raise kernel.ValidationError("invalid_updated_at", f"Invalid UTC timestamp: {self.updated_at!r}.")
        hot = _seq("member_intervals_hot", self.member_intervals_hot, GroupMemberInterval)
        if (
            len(hot) > GROUP_HOT_INTERVALS_MAX_ITEMS
            or storage_mod.encoded_json_size(_plain(hot)) > GROUP_HOT_INTERVALS_MAX_BYTES
        ):
            raise kernel.ValidationError("member_intervals_hot_overflow", "Hot member intervals exceed budget.")
        ws = _workers(self.worker_set)
        bs = _seq("cancellation_barriers", self.cancellation_barriers, CancellationBarrier)
        object.__setattr__(self, "member_intervals_hot", hot)
        object.__setattr__(self, "worker_set", ws)
        object.__setattr__(self, "cancellation_barriers", bs)
        if self.actor is not None:
            if not isinstance(self.actor, Mapping):
                raise kernel.ValidationError("invalid_actor", "actor must be a Mapping or None.")
            object.__setattr__(self, "actor", _freeze(self.actor, "actor"))
        exp = compute_group_epoch_digest(
            group_name=self.name,
            dispatch_state=self.dispatch_state,
            dispatch_epoch=self.dispatch_epoch,
            worker_set_epoch=self.worker_set_epoch,
            worker_set=ws,
            cancellation_barriers=bs,
            priority=self.priority,
        )
        if self.group_epoch_digest != exp:
            raise kernel.ValidationError(
                "group_epoch_digest_mismatch", f"Expected {exp.value}, got {self.group_epoch_digest.value}."
            )

    def to_payload(self) -> dict[str, Any]:
        raw = _plain(self)
        for k in ("rev", "cell_incarnation", "member_intervals_hot", "intervals_root"):
            raw.pop(k)
        if self.priority is kernel.GroupPriority.NORMAL:
            raw.pop("priority", None)
        else:
            raw["priority"] = self.priority.value
        iv = {"hot": _plain(self.member_intervals_hot), "intervals_root": _plain(self.intervals_root)}
        raw.update(
            schema_format=GROUP_SCHEMA_FORMAT,
            kind=GROUP_KIND,
            member_intervals=iv,
            observation_policy=self.observation_policy.to_dict(),
        )
        return raw

    @classmethod
    def from_cell_snapshot(cls, snap: storage_mod.CellSnapshot) -> GroupAggregate:
        try:
            p = storage_mod.require_mapping_exact_keys(
                snap.payload, _PAYLOAD_KEYS, optional=_OPTIONAL_PAYLOAD_KEYS, record_type="group.payload"
            )
        except storage_mod.StrictJsonError as exc:
            _fail(str(exc), cause=exc)
        if p["schema_format"] != GROUP_SCHEMA_FORMAT or p["kind"] != GROUP_KIND:
            _fail(f"Unsupported group header: format={p['schema_format']!r}, kind={p['kind']!r}.")
        iv = _keys(p["member_intervals"], _IV_KEYS, "group.member_intervals")
        hot_raw, bs_raw, ws_raw = iv["hot"], p["cancellation_barriers"], p["worker_set"]
        if type(hot_raw) not in (list, tuple) or type(bs_raw) not in (list, tuple) or not isinstance(ws_raw, Mapping):
            _fail("Invalid group member_intervals, cancellation_barriers, or worker_set type.")
        try:
            ps, rt = p["pending_submission"], iv["intervals_root"]
            if "priority" in p:
                raw_priority = p["priority"]
                if type(raw_priority) is not str:
                    raise kernel.ValidationError("invalid_group_priority", f"Invalid group priority: {raw_priority!r}.")
                priority = _normalize_group_priority(raw_priority)
            else:
                priority = kernel.GroupPriority.NORMAL
            kw: dict[str, Any] = {
                k: p[k]
                for k in (
                    "dispatch_state",
                    "dispatch_epoch",
                    "worker_set_epoch",
                    "next_seq",
                    "completed_high_watermark",
                    "updated_at",
                    "actor",
                )
            }
            kw.update(
                rev=kernel.Revision(snap.rev),
                cell_incarnation=kernel.Incarnation(snap.cell_incarnation),
                name=kernel.GroupName(p["name"]),
                group_epoch_digest=kernel.Digest(p["group_epoch_digest"]),
                pending_submission=None if ps is None else PendingSubmissionRef.from_dict(ps),
                member_intervals_hot=tuple(GroupMemberInterval.from_dict(i) for i in hot_raw),
                intervals_root=None if rt is None else GroupIntervalPageRoot.from_dict(rt),
                worker_set={m: GroupWorkerEntry.from_dict(w) for m, w in ws_raw.items()},
                cancellation_barriers=tuple(
                    _load(CancellationBarrier, r, "group.cancellation_barrier", obligation_id=kernel.OperationId)
                    for r in bs_raw
                ),
                observation_policy=GroupObservationPolicy.from_dict(p["observation_policy"]),
                priority=priority,
            )
            return cls(**kw)
        except kernel.FailClosedError:
            raise
        except (kernel.ValidationError, TypeError) as exc:
            _fail(str(exc), cause=exc)


class GroupCellStore:
    """Format-7 ``Group`` cell store backed by ``VersionedCasCell`` and ``storage.journal``."""

    def __init__(
        self,
        layout: ProjectLayout | Path,
        *,
        storage: storage_mod.DurableStore | None = None,
        locks: ProjectLockManager | None = None,
        staging: storage_mod.StagingArea | None = None,
    ) -> None:
        self._layout = layout if type(layout) is ProjectLayout else ProjectLayout(layout)
        self._storage = storage if storage is not None else storage_mod.DurableStore()
        self._locks = locks if locks is not None else ProjectLockManager(self._layout)
        self._staging = (
            staging if staging is not None else storage_mod.StagingArea(self._layout.tmp_dir, "project", "group-cell")
        )

    def cell(self, group_name: kernel.GroupName | str) -> storage_mod.VersionedCasCell:
        name = _gname(group_name)
        return storage_mod.VersionedCasCell(
            self._layout.group_dir(name), self._staging, max_bytes=GROUP_MAX_BYTES, lock_key=self._locks.group_key(name)
        )

    def _read_unlocked(self, name: kernel.GroupName, *, ensure_durable: bool) -> GroupAggregate | None:
        res = self.cell(name).read_latest(ensure_durable=ensure_durable)
        if isinstance(res, storage_mod.CellReadEmpty):
            return None
        if isinstance(res, storage_mod.CellReadIndeterminate):
            _fail(res.reason, "group_cell_indeterminate")
        group = GroupAggregate.from_cell_snapshot(res.snapshot)
        if group.name != name:
            _fail(f"Group name mismatch: expected {name.value!r}, got {group.name.value!r}.")
        return group

    def read_group(self, group_name: kernel.GroupName | str, *, ensure_durable: bool = False) -> GroupAggregate | None:
        """Read a ``Group`` aggregate under ``SCHEMA(10, SH, create=False)`` (never acquires ``GROUP(40)``)."""
        name, sp = _gname(group_name), self._locks.schema_key().canonical_path
        if any(k.domain == "shared" and k.canonical_path == sp for k, _ in self._locks.held_locks()):
            return self._read_unlocked(name, ensure_durable=ensure_durable)
        with self._locks.shared(self._locks.schema_key(), create=False) as acq:
            if acq.is_missing:
                return None
            if not acq.acquired:
                _fail(acq.reason, "schema_lock_unavailable")
            return self._read_unlocked(name, ensure_durable=ensure_durable)

    def read_interval_page(
        self,
        group_name: kernel.GroupName | str,
        page_ref: str,
        *,
        expected_digest: kernel.Digest | str | None = None,
        ensure_durable: bool = False,
    ) -> GroupIntervalPage:
        """Read and validate one object-local immutable interval page (read-only safe)."""
        name, ref, dig = _gname(group_name), _ref(page_ref), expected_digest
        sha = None if dig is None else (dig.value if type(dig) is kernel.Digest else kernel.Digest(dig).value)
        try:
            raw = storage_mod.read_immutable_page(
                self._layout.group_dir(name) / ref,
                max_bytes=GROUP_INTERVAL_PAGE_MAX_BYTES,
                expected_sha256=sha,
                ensure_durable=ensure_durable,
            )
        except (storage_mod.IoBoundaryViolationError, storage_mod.ReadOnlyViolationError):
            raise
        except (storage_mod.StorageError, OSError) as exc:
            _fail(str(exc), "corrupt_group_interval_page", exc)
        return GroupIntervalPage.from_envelope(raw, expected_group_name=name)

    def iter_member_intervals(
        self, group_or_name: GroupAggregate | kernel.GroupName | str, *, ensure_durable: bool = False
    ) -> tuple[GroupMemberInterval, ...]:
        """Return all cold-paged and hot member intervals ordered by ``(seq_start, seq_end)``."""
        group = (
            group_or_name
            if type(group_or_name) is GroupAggregate
            else self.read_group(group_or_name, ensure_durable=ensure_durable)
        )
        if group is None:
            return ()
        items: list[GroupMemberInterval] = []
        if (root := group.intervals_root) is not None:
            seen, pages, ref, sha = set(), 0, root.page_ref, root.digest.value
            while ref is not None:
                if ref in seen:
                    _fail(f"Interval page cycle in {group.name.value!r}.", "corrupt_group_interval_page")
                seen.add(ref)
                pg = self.read_interval_page(group.name, ref, expected_digest=sha, ensure_durable=ensure_durable)
                pages += 1
                items.extend(pg.items)
                ref, sha = (None, None) if pg.prev_page is None else (pg.prev_page["page_ref"], pg.prev_page["digest"])
            if pages != root.page_count or len(items) != root.total_intervals:
                _fail("Interval page chain count mismatch.", "corrupt_group_interval_page")
        items.extend(group.member_intervals_hot)
        return tuple(sorted(items, key=lambda iv: (iv.seq_start, iv.seq_end, iv.op_id.value)))

    def _write_interval_pages(
        self,
        name: kernel.GroupName,
        evicted: Sequence[GroupMemberInterval],
        tx_id: kernel.TxId,
        base: GroupIntervalPageRoot | None,
    ) -> GroupIntervalPageRoot:
        budget = storage_mod.PageBudget(
            max_items=GROUP_INTERVAL_PAGE_MAX_ITEMS, max_bytes=GROUP_INTERVAL_PAGE_MAX_BYTES
        )
        slices = storage_mod.pack_pages(_plain(tuple(evicted)), budget=budget, header_overhead_bytes=_IV_HDR_BYTES)
        iv_dir, stg_dir = self._layout.group_intervals_dir(name), self._staging.generation_dir()
        self._storage.ensure_directory(iv_dir, mode=0o755)
        self._storage.ensure_directory(stg_dir, mode=0o755)
        txh = hashlib.sha256(tx_id.value.encode("utf-8")).hexdigest()[:16]
        start, prev = (
            (0, None) if base is None else (base.page_count, {"page_ref": base.page_ref, "digest": base.digest.value})
        )
        for sl in slices:
            fn = f"p{start + sl.page_index:06d}.{txh}.{secrets.token_hex(4)}.json"
            env = dict(
                schema_version=GROUP_INTERVAL_PAGE_SCHEMA_VERSION,
                group_name=name.value,
                prev_page=prev,
                items=list(sl.items),
            )
            rec = storage_mod.write_immutable_page(iv_dir / fn, env, budget=budget, staging_dir=stg_dir)
            prev = {"page_ref": f"intervals/{fn}", "digest": rec.sha256}
        assert prev is not None
        total = (0 if base is None else base.total_intervals) + len(evicted)
        return GroupIntervalPageRoot(prev["page_ref"], kernel.Digest(prev["digest"]), start + len(slices), total)

    def prepare_group_write(
        self,
        *,
        group_name: kernel.GroupName | str,
        tx_id: kernel.TxId,
        dispatch_state: GroupDispatchStateLiteral = "active",
        dispatch_epoch: int = 0,
        worker_set_epoch: int = 0,
        next_seq: int = 1,
        pending_submission: PendingSubmissionRef | None = None,
        member_intervals_hot: Sequence[GroupMemberInterval] = (),
        intervals_root: GroupIntervalPageRoot | None = None,
        worker_set: Mapping[str, GroupWorkerEntry] | None = None,
        cancellation_barriers: Sequence[CancellationBarrier] = (),
        completed_high_watermark: int = 0,
        observation_policy: GroupObservationPolicy | None = None,
        priority: kernel.GroupPriority | str = kernel.GroupPriority.NORMAL,
        updated_at: datetime | str | None = None,
        actor: kernel.VerifiedActor | Mapping[str, Any] | None = None,
        mutation_fence: storage_mod.MutationFence | None = None,
    ) -> dict[str, Any]:
        """Spill excess hot intervals, compact completed barriers, and return a validated payload."""
        name = _gname(group_name)
        _req("tx_id", tx_id, kernel.TxId)
        _req("mutation_fence", mutation_fence, storage_mod.MutationFence, opt=True)
        norm_priority = _normalize_group_priority(priority)
        ws = _workers({} if worker_set is None else worker_set)
        pol = observation_policy if observation_policy is not None else GroupObservationPolicy()
        bs, wm = compact_cancellation_barriers(cancellation_barriers, completed_high_watermark)
        hot = sorted(
            _seq("member_intervals_hot", member_intervals_hot, GroupMemberInterval),
            key=lambda iv: (iv.seq_start, iv.seq_end, iv.op_id.value),
        )
        evicted: list[GroupMemberInterval] = []
        while hot and (
            len(hot) > GROUP_HOT_INTERVALS_MAX_ITEMS
            or storage_mod.encoded_json_size(_plain(tuple(hot))) > GROUP_HOT_INTERVALS_MAX_BYTES
        ):
            evicted.append(hot.pop(0))
        with storage_mod.fenced_mutations(mutation_fence):
            rt = self._write_interval_pages(name, evicted, tx_id, intervals_root) if evicted else intervals_root
        dig = compute_group_epoch_digest(
            group_name=name,
            dispatch_state=dispatch_state,
            dispatch_epoch=dispatch_epoch,
            worker_set_epoch=worker_set_epoch,
            worker_set=ws,
            cancellation_barriers=bs,
            priority=norm_priority,
        )
        agg = GroupAggregate(
            rev=kernel.Revision(1),
            cell_incarnation=kernel.Incarnation("0" * 32),
            name=name,
            dispatch_state=dispatch_state,
            dispatch_epoch=dispatch_epoch,
            worker_set_epoch=worker_set_epoch,
            group_epoch_digest=dig,
            next_seq=next_seq,
            pending_submission=pending_submission,
            member_intervals_hot=tuple(hot),
            intervals_root=rt,
            worker_set=ws,
            cancellation_barriers=bs,
            completed_high_watermark=wm,
            observation_policy=pol,
            updated_at=_utc(updated_at),
            actor=_actor(actor),
            priority=norm_priority,
        )
        payload = agg.to_payload()
        size = storage_mod.encoded_json_size({"cell": {**_CELL_STUB, "tx_id": tx_id.value}, "payload": payload})
        if size > GROUP_MAX_BYTES:
            raise kernel.ValidationError(
                "group_cell_too_large", f"Encoded group cell ({size} bytes) exceeds {GROUP_MAX_BYTES}."
            )
        return payload

    def append_member_interval(
        self,
        current: GroupAggregate,
        interval: GroupMemberInterval,
        *,
        tx_id: kernel.TxId,
        next_seq: int | None = None,
        updated_at: datetime | str | None = None,
        actor: kernel.VerifiedActor | Mapping[str, Any] | None = None,
        mutation_fence: storage_mod.MutationFence | None = None,
    ) -> dict[str, Any]:
        """Append one ``GroupMemberInterval`` onto ``current``, spilling oldest entries if needed."""
        _req("current", current, GroupAggregate)
        _req("interval", interval, GroupMemberInterval)
        skip = {"rev", "cell_incarnation", "name", "group_epoch_digest"}
        kw = {f.name: getattr(current, f.name) for f in fields(GroupAggregate) if f.name not in skip}
        kw.update(
            group_name=current.name,
            tx_id=tx_id,
            next_seq=max(current.next_seq, interval.seq_end + 1) if next_seq is None else next_seq,
            member_intervals_hot=(*current.member_intervals_hot, interval),
            updated_at=updated_at,
            actor=current.actor if actor is None else actor,
            mutation_fence=mutation_fence,
        )
        return self.prepare_group_write(**kw)

    @staticmethod
    def build_group_scope_touch(group: GroupAggregate, *, op_kind: str, min_source_rev: int) -> ScopeTouch:
        """Build the ``ready:group.<name>`` pre-write ``ScopeTouch`` carrying ``group_epoch_digest``."""
        _req("group", group, GroupAggregate)
        return ScopeTouch(
            scope_key=kernel.ScopeKey(f"ready:group.{group.name.value}"),
            entity_kind="group",
            subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
            subject_id=group.name.value,
            min_source_rev=kernel.require_strict_int(min_source_rev, "min_source_rev", min_value=0),
            op_kind=op_kind,
            domain_meta_updates={"group_epoch_digest": group.group_epoch_digest.value},
        )


__all__ = (
    "GROUP_HOT_INTERVALS_MAX_BYTES",
    "GROUP_HOT_INTERVALS_MAX_ITEMS",
    "GROUP_INTERVAL_PAGE_MAX_BYTES",
    "GROUP_INTERVAL_PAGE_MAX_ITEMS",
    "GROUP_INTERVAL_PAGE_SCHEMA_VERSION",
    "GROUP_KIND",
    "GROUP_MAX_BYTES",
    "GROUP_SCHEMA_FORMAT",
    "CancellationBarrier",
    "GroupAggregate",
    "GroupCellStore",
    "GroupDispatchStateLiteral",
    "GroupIntervalPage",
    "GroupIntervalPageRoot",
    "GroupMemberInterval",
    "GroupObservationPolicy",
    "GroupObservationPolicySourceLiteral",
    "GroupSchedulingRoleLiteral",
    "GroupWorkerEntry",
    "GroupWorkerStateLiteral",
    "LiveProgressModeLiteral",
    "PendingSubmissionRef",
    "SharedGroupLockRank",
    "compact_cancellation_barriers",
    "compute_group_epoch_digest",
)
