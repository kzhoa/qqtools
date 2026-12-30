"""Resumable 11-phase ``FullAuditCoordinator`` and zero-write ``ProjectAuditEngine``."""

from __future__ import annotations

import os
import secrets
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

from ... import kernel, project
from ... import storage as _storage
from .. import coverage as _cov
from .. import dependencies as _deps
from .. import observation as _obs
from .. import ready as _ready
from ..dependencies.index import DependencyRebuildCursor as _DependencyRebuildCursor
from ..observation import index as _obs_index
from ..observation.index import ObservationRebuildCursor as _ObservationRebuildCursor
from ..ready import index as _ready_index
from ..ready.index import ReadyRebuildCursor as _ReadyRebuildCursor
from .contracts import AuditFinding, AuditOutcome, AuditReport, AuditSeverity, RunnerContext, WorkBudget

FULL_AUDIT_PHASE_ORDER: Final[tuple[str, ...]] = (
    "format_identity",
    "registrations",
    "submissions",
    "groups",
    "tasks",
    "dependencies",
    "gathers",
    "obligations",
    "rank_authority",
    "projections",
    "final_verification",
)
AUDIT_CURSOR_SCHEMA_VERSION: Final[int] = 1
AUDIT_CURSOR_MAX_BYTES: Final[int] = 64 * 1024

_CURSOR_SAFE_BYTES: Final[int] = 60_000
_SCAN_BATCH_SIZE: Final[int] = 8
_SCAN_MAX_ENTRIES_INSPECTED: Final[int] = 8
_SCAN_BUFFER_BYTES: Final[int] = 8_192
_SCAN_RESERVE_BYTES: Final[int] = _SCAN_MAX_ENTRIES_INSPECTED * _SCAN_BUFFER_BYTES
_COOKIE_INT64_MIN: Final[int] = -(1 << 63)
_COOKIE_INT64_MAX: Final[int] = (1 << 63) - 1
_OPTIONAL_SCAN_DIRS: Final[frozenset[str]] = frozenset(("indexes/ready/owners",))
_MAX_FINDINGS: Final[int] = 128
_MAX_FINDINGS_BYTES: Final[int] = 24 * 1024
_MAX_DIRTY_SCOPES: Final[int] = 64
_MAX_RETRIED_IDS: Final[int] = 32

_INNER_META_INT_KEYS: Final[frozenset[str]] = frozenset(
    ("pg", "ent", "loaded", "pgs", "ridx", "exp", "exp_p", "exp_ip", "steps", "idx")
)
_SCAN_DIRS_BY_PHASE: Final[dict[str, str]] = {
    "registrations": "machines",
    "submissions": "operations/submissions",
    "groups": "groups",
    "tasks": "tasks",
    "gathers": "scheduling/gathers",
}
_PASSTHROUGH_ERRORS = (
    _storage.IoBoundaryViolationError,
    _storage.ReadOnlyViolationError,
    _storage.LockOrderViolationError,
    _storage.MutationFenceError,
)
_READ_ERRORS = (kernel.FailClosedError, kernel.ValidationError, _storage.StorageError, OSError)
_UNVERIFIED_FINDING_CODES: Final[frozenset[str]] = frozenset(
    (
        "projection_unverified",
        "projection_repair_incomplete",
        "schema_unavailable",
        "identity_unavailable",
        "directory_unreadable",
        "missing_directory",
        "lock_file_invalid",
    )
)
_COUNT_KEYS: Final[tuple[str, ...]] = (
    "err",
    "crit",
    "corrupt",
    "unver",
    "miss_lock",
    "omitted",
    "dirty_ovf",
    "retried",
)
_CURSOR_KEYS: Final[frozenset[str]] = frozenset(
    (
        "schema_version",
        "project_id",
        "audit_id",
        "capture_started_at",
        "capture_watermark",
        "phase_index",
        "last_key",
        "inner_key",
        "inner_meta",
        "pending_keys",
        "dir_stamps",
        "dir_changed",
        "dep_dig",
        "ob_dig",
        "counts",
        "observed_min_rank",
        "observed_max_rank",
        "observed_ranks_seen",
        "completed_phases",
        "findings",
        "dirty_scopes",
        "intervention_retried",
        "repaired_rank",
    )
)

_REASON_DIGEST_MISMATCH: Final[kernel.ReasonRef] = _cov.ProjectionReasonCode.DIGEST_MISMATCH.to_ref()
_REASON_FENCE_LOCK_MISSING: Final[kernel.ReasonRef] = _cov.ProjectionReasonCode.FENCE_LOCK_MISSING.to_ref()
_REASON_VECTOR_CHANGED: Final[kernel.ReasonRef] = _cov.ProjectionReasonCode.VECTOR_CHANGED.to_ref()
_REASON_INDEX_UNAVAILABLE: Final[kernel.ReasonRef] = _cov.ProjectionReasonCode.INDEX_UNAVAILABLE.to_ref()
_REASON_PENDING_WRITES: Final[kernel.ReasonRef] = _cov.ProjectionReasonCode.PENDING_WRITES.to_ref()
_REASON_INDEX_NOT_READY: Final[kernel.ReasonRef] = _cov.ProjectionReasonCode.INDEX_NOT_READY.to_ref()


def _format_utc(dt: datetime) -> str:
    if dt.microsecond == 0:
        return kernel.format_utc_seconds(dt)
    return f"{dt:%Y-%m-%dT%H:%M:%S.%f}Z"


def _capture_watermark(project_id: str, audit_id: str, capture_started_at: str) -> str:
    return _storage.canonical_json_digest(
        {"project_id": project_id, "audit_id": audit_id, "capture_started_at": capture_started_at}
    )


def _corrupt_error(code: str, message: str) -> kernel.FailClosedError:
    return kernel.FailClosedError(code, message, reason=_REASON_DIGEST_MISMATCH)


def _payload_digest(obj: Any) -> str:
    return _storage.canonical_json_digest(obj.to_payload())


def _dir_stamp(path: Path) -> list[int] | None:
    try:
        stamp = _storage.directory_stamp(path)
        return [stamp.dev, stamp.ino, stamp.ctime_ns]
    except FileNotFoundError:
        return None
    except _PASSTHROUGH_ERRORS:
        raise
    except (_storage.StorageError, OSError):
        return [-1]


def _stamp_from_raw(raw: Any) -> _storage.DirectoryStamp | None:
    if type(raw) is not list or len(raw) != 3:
        return None
    if not all(type(x) is int for x in raw):
        return None
    return _storage.DirectoryStamp(dev=raw[0], ino=raw[1], ctime_ns=raw[2])


def _chain_step(meta: dict[str, Any], ref: str, code: str, expected_pages: int | None = None) -> None:
    steps = int(meta.get("steps", 0)) + 1
    recent = list(meta.get("rec", ()))
    if ref in recent or (expected_pages is not None and steps > expected_pages):
        raise _corrupt_error(code, f"Cycle or page count exceeded ({steps}>{expected_pages}): {ref}.")
    meta["steps"] = steps
    meta["rec"] = (recent + [ref])[-16:]


def _validate_outbox_page_ref(raw: Any) -> str:
    if type(raw) is not str or not raw.startswith("pages/") or ".." in raw or "/" in raw[6:]:
        raise _corrupt_error("corrupt_obligation_outbox_index", f"Invalid outbox page ref: {raw!r}.")
    return raw


def _is_valid_rebuild_meta(
    raw: Any,
    *,
    expected_kind: str | None = None,
    expected_target: str | None = None,
) -> bool:
    if type(raw) is not dict or set(raw) != {"kind", "target", "cur"}:
        return False
    kind = raw["kind"]
    target = raw["target"]
    cur = raw["cur"]
    if type(kind) is not str or kind not in {"ready", "obs", "dep"}:
        return False
    if type(target) is not str or not target or type(cur) is not dict:
        return False
    if expected_kind is not None and kind != expected_kind:
        return False
    if expected_target is not None and target != expected_target:
        return False
    try:
        if kind == "ready":
            _ReadyRebuildCursor.from_dict(cur)
        elif kind == "obs":
            _ObservationRebuildCursor.from_dict(cur)
        else:
            _DependencyRebuildCursor.from_dict(cur)
    except (kernel.ValidationError, kernel.FailClosedError, _storage.StrictJsonError, KeyError, TypeError, ValueError):
        return False
    return True


def _is_valid_rb_pending_meta(
    raw: Any,
    *,
    expected_kind: str | None = None,
    expected_target: str | None = None,
) -> bool:
    if type(raw) is not dict or set(raw) != {"kind", "target"}:
        return False
    kind = raw["kind"]
    target = raw["target"]
    if type(kind) is not str or kind not in {"ready", "obs", "dep"}:
        return False
    if type(target) is not str or not target:
        return False
    if expected_kind is not None and kind != expected_kind:
        return False
    if expected_target is not None and target != expected_target:
        return False
    return True


def _validate_phase_state(
    phase_index: int,
    payload: Mapping[str, Any],
    inner_meta: Mapping[str, Any],
    check: Callable[[bool, str], None],
    lock_keys: tuple[str, ...],
) -> None:
    inner_key = payload["inner_key"]
    pending_keys = payload["pending_keys"]
    dir_stamps = payload["dir_stamps"]
    if phase_index == 11:
        check(not pending_keys and inner_key is None and not inner_meta, "terminal.")
        return

    phase = FULL_AUDIT_PHASE_ORDER[phase_index]
    more_val = inner_meta.get("more")
    bad_more = "more" in inner_meta and type(more_val) is not bool
    started = bool(pending_keys or more_val is False or more_val is True or "cookie" in inner_meta)
    done_empty = more_val is False and not pending_keys
    bad_cookie = (
        bad_more
        or ("cookie" in inner_meta and more_val is not True)
        or (more_val is True and "cookie" not in inner_meta)
    )

    if phase in _SCAN_DIRS_BY_PHASE:
        scan_dir_rel = _SCAN_DIRS_BY_PHASE[phase]
        check(
            inner_key is None
            and set(inner_meta) <= {"cookie", "more"}
            and not bad_cookie
            and not done_empty
            and (not started or scan_dir_rel in dir_stamps),
            "scan.",
        )
    elif phase == "projections":
        owners_rel = "indexes/ready/owners"
        scopes_rel = "scheduling/scopes"
        check(inner_key in {None, "cat", "o0", "o1", "obs", "dep"}, "proj key.")
        if inner_key in {None, "cat"}:
            check(not pending_keys and not inner_meta, "proj cat state.")
        elif inner_key in {"o0", "o1"}:
            target_rel = owners_rel if inner_key == "o0" else scopes_rel
            ok_rb = "rb" not in inner_meta or (
                bool(pending_keys)
                and _is_valid_rebuild_meta(
                    inner_meta["rb"],
                    expected_kind="ready",
                    expected_target=f"ready:{pending_keys[0]}",
                )
            )
            ok_rb_pending = "rb_pending" not in inner_meta or (
                bool(pending_keys)
                and _is_valid_rb_pending_meta(
                    inner_meta["rb_pending"],
                    expected_kind="ready",
                    expected_target=f"ready:{pending_keys[0]}",
                )
            )
            ok_owner = (
                set(inner_meta) <= {"cookie", "more", "rb", "rb_pending"}
                and ok_rb
                and ok_rb_pending
                and not bad_cookie
                and not done_empty
                and (not started or target_rel in dir_stamps)
            )
            check(ok_owner, "proj owner state.")
        else:
            shard_limit = project.DEPENDENCY_SHARD_COUNT if inner_key == "dep" else project.OBSERVATION_SHARD_COUNT
            shard_idx = int(inner_meta.get("idx", 0))
            ok_rb = "rb" not in inner_meta or _is_valid_rebuild_meta(
                inner_meta["rb"],
                expected_kind=inner_key,
                expected_target=f"{shard_idx:02x}",
            )
            ok_rb_pending = "rb_pending" not in inner_meta or _is_valid_rb_pending_meta(
                inner_meta["rb_pending"],
                expected_kind=inner_key,
                expected_target=f"{shard_idx:02x}",
            )
            check(
                owners_rel in dir_stamps
                and scopes_rel in dir_stamps
                and not pending_keys
                and set(inner_meta) <= {"idx", "rb", "rb_pending"}
                and ok_rb
                and ok_rb_pending
                and 0 <= shard_idx < shard_limit,
                "shard.",
            )
    elif phase == "dependencies":
        check(
            inner_key in {None, "shards"}
            and set(inner_meta) <= {"ref", "dig", "pg", "ent", "steps", "rec"}
            and not bad_more
            and (not (inner_key == "shards" or inner_meta or pending_keys) or payload["dep_dig"] is not None),
            "dep state.",
        )
    elif phase == "obligations" and payload["last_key"] is None:
        check(
            inner_key in {None, "inline", "index", "done"}
            and set(inner_meta)
            <= {
                "loaded",
                "pgs",
                "ridx",
                "exp",
                "exp_p",
                "exp_ip",
                "mode",
                "iref",
                "idig",
                "steps",
                "rec",
                "refs",
                "prev",
            }
            and not bad_more
            and (not (inner_key or inner_meta or pending_keys) or payload["ob_dig"] is not None),
            "ob state.",
        )
    elif phase == "obligations":
        ok_items = (
            inner_key is None
            and set(inner_meta) <= {"cookie", "more"}
            and not bad_cookie
            and not done_empty
            and (not started or "obligations/items" in dir_stamps)
        )
        check(ok_items, "ob item state.")
    elif phase == "format_identity":
        last_key = payload["last_key"]
        ok_last_key = last_key is None or last_key == "" or last_key in lock_keys
        expected_pending = [] if last_key is None else [k for k in lock_keys if k > last_key]
        check(
            inner_key is None
            and not inner_meta
            and ok_last_key
            and pending_keys == expected_pending
            and (last_key is None or bool(pending_keys)),
            "format state.",
        )
    elif phase == "final_verification":
        check(inner_key in {None, "pins"} and not inner_meta and not pending_keys, "final state.")
    else:
        check(inner_key is None and not inner_meta and not pending_keys, "phase state.")


def _decode_finding_reason(entry: Mapping[str, Any]) -> kernel.ReasonRef | None:
    raw = entry.get("reason")
    if raw is None:
        return None
    return kernel.ReasonRef(str(raw["namespace"]), str(raw["code"]))


def _decode_finding(entry: Mapping[str, Any]) -> AuditFinding:
    return AuditFinding(
        phase=str(entry["phase"]),
        severity=entry["severity"],
        code=str(entry["code"]),
        message=str(entry["message"]),
        target_id=entry.get("target_id"),
        reason=_decode_finding_reason(entry),
    )


class _AuditState:
    __slots__ = ("d", "findings", "dirty", "findings_bytes")

    def __init__(
        self,
        data: dict[str, Any],
        findings: list[AuditFinding] | None = None,
        dirty: set[kernel.ScopeKey] | None = None,
    ) -> None:
        self.d = data
        self.findings: list[AuditFinding] = findings or []
        self.dirty: set[kernel.ScopeKey] = dirty or set()
        self.findings_bytes = sum(len(_storage.canonical_json_bytes(asdict(f))) + 1 for f in self.findings)

    @classmethod
    def new(cls, project_id: str, audit_id: str, started_at: str) -> _AuditState:
        data: dict[str, Any] = {
            "schema_version": AUDIT_CURSOR_SCHEMA_VERSION,
            "project_id": project_id,
            "audit_id": audit_id,
            "capture_started_at": started_at,
            "capture_watermark": _capture_watermark(project_id, audit_id, started_at),
            "phase_index": 0,
            "last_key": None,
            "inner_key": None,
            "inner_meta": {},
            "pending_keys": [],
            "dir_stamps": {},
            "dir_changed": False,
            "dep_dig": None,
            "ob_dig": None,
            "counts": dict.fromkeys(_COUNT_KEYS, 0),
            "observed_min_rank": None,
            "observed_max_rank": None,
            "observed_ranks_seen": False,
            "completed_phases": [],
            "intervention_retried": [],
            "repaired_rank": False,
        }
        return cls(data)

    def add(
        self,
        phase: str,
        severity: AuditSeverity,
        code: str,
        message: str,
        target_id: str | None = None,
        reason: kernel.ReasonRef | None = None,
    ) -> None:
        counts = self.d["counts"]
        if severity == "critical":
            counts["crit"] += 1
        elif severity == "error":
            counts["err"] += 1
        counts["miss_lock"] += int(code == "missing_lock_file")
        counts["corrupt"] += int(
            code.endswith("_corrupt") or code.startswith("corrupt_") or reason == _REASON_DIGEST_MISMATCH
        )
        counts["unver"] += int(code in _UNVERIFIED_FINDING_CODES)
        finding = AuditFinding(phase, severity, code, message, target_id, reason)
        finding_size = len(_storage.canonical_json_bytes(asdict(finding))) + 1
        if len(self.findings) < _MAX_FINDINGS and self.findings_bytes + finding_size <= _MAX_FINDINGS_BYTES:
            self.findings.append(finding)
            self.findings_bytes += finding_size
        else:
            counts["omitted"] += 1

    def add_dirty(self, scope_key: kernel.ScopeKey) -> None:
        if scope_key not in self.dirty:
            if len(self.dirty) < _MAX_DIRTY_SCOPES:
                self.dirty.add(scope_key)
            else:
                self.d["counts"]["dirty_ovf"] += 1

    def reset(self) -> None:
        self.d["last_key"] = None
        self.d["inner_key"] = None
        self.d["inner_meta"].clear()
        self.d["pending_keys"].clear()

    def encode(self) -> str:
        data = self.d
        findings = self.findings

        def _dump() -> bytes:
            body = {
                **data,
                "findings": [asdict(f) for f in findings],
                "dirty_scopes": sorted(scope.value for scope in self.dirty),
            }
            return _storage.canonical_json_bytes({**body, "cursor_digest": _storage.canonical_json_digest(body)})

        raw = _dump()
        while len(raw) > _CURSOR_SAFE_BYTES and findings:
            findings.pop()
            data["counts"]["omitted"] += 1
            raw = _dump()
        if len(raw) > _CURSOR_SAFE_BYTES and data["intervention_retried"]:
            data["intervention_retried"].clear()
            raw = _dump()
        if len(raw) > _CURSOR_SAFE_BYTES and len(self.dirty) > 1:
            data["counts"]["dirty_ovf"] += len(self.dirty) - 1
            self.dirty = {kernel.ScopeKey("ready:catalog")}
            raw = _dump()
        for trim_key in ("pending_keys", "inner_meta", "dir_stamps"):
            if len(raw) > _CURSOR_SAFE_BYTES and data[trim_key]:
                data[trim_key].clear()
                if trim_key in ("pending_keys", "inner_meta"):
                    data["inner_meta"].clear()
                    data["inner_key"] = None
                    if data["phase_index"] == 0:
                        data["last_key"] = None
                data["dir_changed"] = True
                raw = _dump()
        return raw.decode("utf-8")

    @classmethod
    def decode(
        cls,
        text: str,
        expected_project_id: kernel.ProjectId,
        *,
        lock_keys: tuple[str, ...] = (),
    ) -> _AuditState:
        obj = _storage.decode_strict_json_object(text.encode("utf-8"), max_bytes=AUDIT_CURSOR_MAX_BYTES)
        payload = _storage.require_mapping_exact_keys(
            obj,
            _CURSOR_KEYS | {"cursor_digest"},
            record_type="audit_cursor",
        )
        body = {k: v for k, v in payload.items() if k != "cursor_digest"}
        if type(payload["cursor_digest"]) is not str or payload["cursor_digest"] != _storage.canonical_json_digest(
            body
        ):
            raise kernel.ConflictError("audit_cursor_digest_mismatch", "Cursor digest mismatch.")
        if kernel.require_strict_int(payload["schema_version"], "schema_version") != AUDIT_CURSOR_SCHEMA_VERSION:
            raise kernel.ValidationError("invalid_audit_cursor", "Unsupported cursor schema_version.")

        project_id = str(payload["project_id"])
        audit_id = str(payload["audit_id"])
        started_at = str(payload["capture_started_at"])
        if project_id != expected_project_id.value:
            raise kernel.ConflictError(
                "audit_cursor_project_mismatch",
                f"Cursor {project_id!r} != {expected_project_id.value!r}.",
            )
        kernel.parse_utc_strict(started_at)
        if str(payload["capture_watermark"]) != _capture_watermark(project_id, audit_id, started_at):
            raise kernel.ConflictError("audit_cursor_watermark_mismatch", "Watermark mismatch.")

        def _check(ok: bool, msg: str) -> None:
            if not ok:
                raise kernel.ValidationError("invalid_audit_cursor", msg)

        for str_or_none_key in ("last_key", "inner_key", "dep_dig", "ob_dig"):
            _check(
                payload[str_or_none_key] is None or type(payload[str_or_none_key]) is str,
                f"{str_or_none_key} must be str or None.",
            )
        for dict_key in ("counts", "inner_meta", "dir_stamps"):
            _check(type(payload[dict_key]) is dict, f"{dict_key} must be dict.")
        for stamp_key, stamp_val in payload["dir_stamps"].items():
            _check(type(stamp_key) is str and bool(stamp_key), "dir_stamps key invalid.")
            valid_stamp = (
                stamp_val is None
                or (
                    type(stamp_val) is list and len(stamp_val) == 1 and type(stamp_val[0]) is int and stamp_val[0] == -1
                )
                or (type(stamp_val) is list and len(stamp_val) == 3 and all(type(x) is int for x in stamp_val))
            )
            _check(valid_stamp, f"dir_stamps[{stamp_key!r}] invalid.")
        _check(set(payload["counts"]) == set(_COUNT_KEYS), "counts keys mismatch.")
        for list_key in ("pending_keys", "completed_phases", "intervention_retried", "findings", "dirty_scopes"):
            _check(type(payload[list_key]) is list, f"{list_key} must be list.")

        data = {k: body[k] for k in _CURSOR_KEYS if k not in {"findings", "dirty_scopes"}}
        phase_index = kernel.require_strict_int(payload["phase_index"], "phase_index", min_value=0, max_value=11)
        data["phase_index"] = phase_index
        _check(payload["completed_phases"] == list(FULL_AUDIT_PHASE_ORDER[:phase_index]), "completed_phases mismatch.")
        _check(all(type(x) is str and bool(x) for x in payload["pending_keys"]), "pending_keys invalid.")
        _check(all(type(x) is str for x in payload["intervention_retried"]), "intervention_retried invalid.")

        inner_meta = dict(payload["inner_meta"])
        data["inner_meta"] = inner_meta
        for meta_key, meta_val in inner_meta.items():
            if meta_key in _INNER_META_INT_KEYS:
                kernel.require_strict_int(meta_val, f"inner_meta.{meta_key}", min_value=0)
            elif meta_key == "cookie":
                kernel.require_strict_int(
                    meta_val,
                    "inner_meta.cookie",
                    min_value=_COOKIE_INT64_MIN,
                    max_value=_COOKIE_INT64_MAX,
                )
            elif meta_key == "rec":
                _check(
                    type(meta_val) is list
                    and len(meta_val) <= 16
                    and all(type(x) is str and bool(x) for x in meta_val),
                    "rec invalid.",
                )
            elif meta_key == "refs":
                _check(type(meta_val) is list, "refs must be list.")

        _validate_phase_state(phase_index, payload, inner_meta, _check, lock_keys)
        data["counts"] = {
            count_key: kernel.require_strict_int(payload["counts"][count_key], count_key, min_value=0)
            for count_key in _COUNT_KEYS
        }
        for bool_key in ("dir_changed", "observed_ranks_seen", "repaired_rank"):
            data[bool_key] = kernel.require_strict_bool(payload[bool_key], bool_key)
        for rank_key in ("observed_min_rank", "observed_max_rank"):
            raw_rank = payload[rank_key]
            data[rank_key] = None if raw_rank is None else kernel.require_strict_int(raw_rank, rank_key)

        findings = [_decode_finding(item) for item in payload["findings"]]
        dirty_scopes = {kernel.ScopeKey(str(item)) for item in payload["dirty_scopes"]}
        return cls(data, findings, dirty_scopes)


@dataclass(frozen=True, slots=True)
class _AuditRunOptions:
    ctx: RunnerContext
    actor: kernel.VerifiedActor
    now_utc: datetime
    retry_intervention: bool
    repair_projections: bool
    repair_ranks: bool = True


@dataclass(frozen=True, slots=True)
class _PhaseEnv:
    state: _AuditState
    layout: project.ProjectLayout
    project_id: kernel.ProjectId
    reader: project.ProjectTruthReader
    durable: _storage.DurableStore
    locks: project.ProjectLockManager
    budget: WorkBudget | None
    options: _AuditRunOptions | None = None

    def admit_ops(
        self,
        max_ops: int,
        fn: Callable[[list[int]], Any] | Callable[[], Any],
        *,
        counted: bool = False,
        consume_item: bool = True,
    ) -> bool:
        ops = max(1, max_ops)
        used = [ops]
        if self.budget is None:
            if counted:
                fn(used)  # type: ignore[call-arg]
            else:
                fn()  # type: ignore[call-arg]
            return True
        reservation = self.budget.reserve(max_operations=ops, allow_first_overrun=False)
        if reservation is None:
            return False
        try:
            if counted:
                used[0] = 0
                fn(used)  # type: ignore[call-arg]
            else:
                fn()  # type: ignore[call-arg]
        finally:
            actual = min(ops, max(1, used[0])) if counted else ops
            reservation.commit(actual_operations=actual)
        if consume_item:
            self.budget.consume_item()
        return True

    def admit(self, fn: Callable[[], Any], *, consume_item: bool = True) -> bool:
        return self.admit_ops(1, fn, consume_item=consume_item)

    def safe(
        self,
        phase: str,
        code: str,
        severity: AuditSeverity,
        fn: Callable[[], Any],
        target_id: str | None = None,
    ) -> None:
        try:
            fn()
        except _PASSTHROUGH_ERRORS:
            raise
        except _READ_ERRORS as exc:
            reason = exc.reason if isinstance(exc, kernel.QexpError) else None
            self.state.add(phase, severity, code, str(exc), target_id, reason)

    def admit_safe(
        self,
        phase: str,
        code: str,
        fn: Callable[[], Any],
        target_id: str | None = None,
        *,
        ops: int = 1,
    ) -> bool:
        def _guarded() -> None:
            self.safe(phase, code, "error", fn, target_id)

        return self.admit_ops(ops, _guarded)

    def pin_check(self, key: str, digest: str, phase: str) -> bool:
        data = self.state.d
        if data[key] is None or data[key] == digest:
            data[key] = digest
            return True
        data["dir_changed"] = True
        self.state.add(phase, "error", "snapshot_changed_during_audit", f"{key} changed.", key, _REASON_VECTOR_CHANGED)
        return False

    def verify_dirs(self, phase: str, rels: tuple[str, ...] | None = None) -> None:
        stamps = self.state.d["dir_stamps"]
        targets = list(stamps) if rels is None else rels
        for rel in targets:
            if rel in stamps and _dir_stamp(self.layout.shared_root / rel) != stamps[rel]:
                self.state.d["dir_changed"] = True
                self.state.add(
                    phase,
                    "error",
                    "directory_changed_during_audit",
                    f"{rel} changed.",
                    rel,
                    _REASON_VECTOR_CHANGED,
                )

    def _refill(self, phase: str, directory: Path, rel: str, visited: list[int], bytes_read: list[int]) -> None:
        data = self.state.d
        meta = data["inner_meta"]
        cookie_raw = meta.get("cookie")
        cookie = None if cookie_raw is None else int(cookie_raw)

        expected_stamp: _storage.DirectoryStamp | None = None
        if rel in data["dir_stamps"]:
            raw_stamp = data["dir_stamps"][rel]
            if raw_stamp is not None:
                expected_stamp = _stamp_from_raw(raw_stamp)
                if expected_stamp is None:
                    data["dir_changed"] = True
                    meta.pop("cookie", None)
                    meta["more"] = False
                    self.state.add(
                        phase,
                        "error",
                        "directory_changed_during_audit",
                        f"{rel} has invalid recorded stamp.",
                        rel,
                        _REASON_VECTOR_CHANGED,
                    )
                    return

        try:
            page = _storage.scan_directory_resumable_page(
                directory,
                limit=_SCAN_BATCH_SIZE,
                resume_cookie=cookie,
                expected_stamp=expected_stamp,
                suffix="",
                select_dirs=True,
                max_entries_inspected=_SCAN_MAX_ENTRIES_INSPECTED,
                buffer_bytes=_SCAN_BUFFER_BYTES,
            )
        except FileNotFoundError:
            had_stamp = rel in data["dir_stamps"] and data["dir_stamps"][rel] is not None
            data["dir_stamps"][rel] = None
            meta.pop("cookie", None)
            meta["more"] = False
            if had_stamp:
                data["dir_changed"] = True
                self.state.add(
                    phase,
                    "error",
                    "directory_changed_during_audit",
                    f"{rel} disappeared.",
                    rel,
                    _REASON_VECTOR_CHANGED,
                )
            elif rel not in _OPTIONAL_SCAN_DIRS:
                self.state.add(
                    phase,
                    "error",
                    "missing_directory",
                    f"Missing mandatory directory {rel}.",
                    rel,
                    _REASON_INDEX_UNAVAILABLE,
                )
            return
        except _storage.SymlinkRejectedError as exc:
            visited[0] = max(visited[0], _SCAN_MAX_ENTRIES_INSPECTED)
            bytes_read[0] = max(bytes_read[0], _SCAN_BUFFER_BYTES)
            if rel not in data["dir_stamps"]:
                data["dir_stamps"][rel] = [-1]
            meta.pop("cookie", None)
            meta["more"] = False
            self.state.add(
                phase,
                "error",
                "symlink_rejected",
                str(exc),
                rel,
                _REASON_DIGEST_MISMATCH,
            )
            return
        except _PASSTHROUGH_ERRORS:
            raise
        except (_storage.StorageError, OSError) as exc:
            visited[0] = max(visited[0], _SCAN_MAX_ENTRIES_INSPECTED)
            bytes_read[0] = max(bytes_read[0], _SCAN_BUFFER_BYTES)
            if rel not in data["dir_stamps"]:
                data["dir_stamps"][rel] = [-1]
            meta.pop("cookie", None)
            meta["more"] = False
            self.state.add(
                phase,
                "error",
                "directory_unreadable",
                str(exc),
                directory.name,
                _REASON_INDEX_UNAVAILABLE,
            )
            return

        visited[0] = page.entries_visited
        bytes_read[0] = page.bytes_read

        if page.stamp_changed:
            if rel not in data["dir_stamps"]:
                data["dir_stamps"][rel] = [page.stamp.dev, page.stamp.ino, page.stamp.ctime_ns]
            data["dir_changed"] = True
            meta.pop("cookie", None)
            meta["more"] = False
            self.state.add(
                phase,
                "error",
                "directory_changed_during_audit",
                f"{rel} changed.",
                rel,
                _REASON_VECTOR_CHANGED,
            )
            return
        if rel not in data["dir_stamps"]:
            data["dir_stamps"][rel] = [page.stamp.dev, page.stamp.ino, page.stamp.ctime_ns]
        elif data["dir_stamps"][rel] is None:
            data["dir_changed"] = True
            meta.pop("cookie", None)
            meta["more"] = False
            self.state.add(
                phase,
                "error",
                "directory_changed_during_audit",
                f"{rel} changed.",
                rel,
                _REASON_VECTOR_CHANGED,
            )
            return

        names = [p.name for p in page.paths]
        if cookie is None and page.is_complete:
            names.sort()
        data["pending_keys"][:] = names
        if page.is_complete:
            meta.pop("cookie", None)
            meta["more"] = False
        else:
            meta["cookie"] = page.next_cookie
            meta["more"] = True

    def _admit_refill(self, phase: str, directory: Path, rel: str) -> bool:
        visited = [0]
        bytes_read = [0]
        if self.budget is None:
            self._refill(phase, directory, rel, visited, bytes_read)
            return True
        reservation = self.budget.reserve(
            max_operations=_SCAN_MAX_ENTRIES_INSPECTED,
            max_bytes=_SCAN_RESERVE_BYTES,
            allow_first_overrun=False,
        )
        if reservation is None:
            return False
        try:
            self._refill(phase, directory, rel, visited, bytes_read)
        finally:
            reservation.commit(
                actual_operations=max(1, visited[0]),
                actual_bytes=bytes_read[0],
            )
        self.budget.consume_item()
        return True

    def scan_dir(
        self,
        phase: str,
        directory: Path,
        handle: Callable[[str], bool | None],
        *,
        reset: bool = True,
    ) -> bool:
        data = self.state.d
        rel = str(directory.relative_to(self.layout.shared_root))
        pending_keys = data["pending_keys"]
        meta = data["inner_meta"]
        while True:
            if not pending_keys:
                if meta.get("more", True) is not False and not self._admit_refill(phase, directory, rel):
                    return False
                if not pending_keys and meta.get("more", False) is False:
                    self.verify_dirs(phase, (rel,))
                    if reset:
                        self.state.reset()
                    else:
                        meta.clear()
                    return True
            while pending_keys:
                entry_name = pending_keys[0]
                outcome = handle(entry_name)
                if outcome is False:
                    return False
                data["last_key"] = pending_keys.pop(0)

    def check_lock(self, phase: str, lock_path: Path, scope: kernel.ScopeKey | None = None) -> bool:
        try:
            lock_state = _storage.probe_lock_held(lock_path)
        except _PASSTHROUGH_ERRORS:
            raise
        except (_storage.StorageError, OSError) as exc:
            self.state.add(
                phase,
                "critical",
                "lock_file_invalid",
                f"Invalid {lock_path.name}: {exc}",
                lock_path.name,
                _REASON_FENCE_LOCK_MISSING,
            )
        else:
            if lock_state != "missing":
                return True
            self.state.add(
                phase,
                "critical",
                "missing_lock_file",
                f"Missing {lock_path.name}.",
                lock_path.name,
                _REASON_FENCE_LOCK_MISSING,
            )
        if scope is not None:
            self.state.add_dirty(scope)
        return False


def _phase_format(env: _PhaseEnv) -> bool:
    data = env.state.d
    layout = env.layout
    reader = env.reader
    phase = "format_identity"
    if data["last_key"] is None:

        def _check_identity() -> None:
            got = reader.read_project_identity().project_id
            if got != env.project_id:
                env.state.add(
                    phase,
                    "critical",
                    "project_id_mismatch",
                    f"Got {got.value!r}.",
                    got.value,
                    _REASON_DIGEST_MISMATCH,
                )

        def _check_header() -> None:
            if not env.check_lock(phase, layout.schema_lock_file):
                return
            env.safe(phase, "schema_unavailable", "critical", reader.read_project_schema, "schema")
            env.safe(phase, "identity_unavailable", "critical", _check_identity, "identity")
            for policy_fn in (
                reader.read_lease_policy,
                reader.read_launch_handoff_policy,
                reader.read_progress_policy,
            ):
                env.safe(phase, "policy_invalid", "error", policy_fn, "policy")

        if not env.admit_ops(6, _check_header):
            return False
        data["pending_keys"][:] = sorted(
            str(path.relative_to(layout.shared_root)) for path in layout.precreated_lock_files()
        )
        data["last_key"] = ""

    while data["pending_keys"]:
        lock_path = layout.shared_root / data["pending_keys"][0]

        def _check_precreated_lock(target_path: Path = lock_path) -> None:
            if target_path != layout.schema_lock_file:
                env.check_lock(phase, target_path)

        if not env.admit(_check_precreated_lock):
            return False
        data["last_key"] = data["pending_keys"].pop(0)

    env.state.reset()
    return True


def _compact_scope_cell(
    env: _PhaseEnv,
    scope_key: kernel.ScopeKey,
    *,
    fence: Any = None,
    fence_rev: int | None = None,
    probe_fence: bool = True,
    consume_if_zero: bool = False,
    error_phase: str = "projections",
    error_code: str = "scope_compaction_failed",
) -> bool:
    write_store = None if env.options is None else env.options.ctx.store
    if env.options is None or not env.options.repair_projections or write_store is None or env.budget is None:
        if consume_if_zero and env.budget is not None:
            env.budget.consume_item()
        return True
    if probe_fence:
        fence_holder: list[Any] = [None]
        probe_failed = [False]

        def _probe() -> None:
            try:
                fence_holder[0] = env.reader.read_scope_fence(scope_key, ensure_durable=False)
            except _PASSTHROUGH_ERRORS:
                raise
            except _READ_ERRORS as exc:
                probe_failed[0] = True
                reason = exc.reason if isinstance(exc, kernel.QexpError) else None
                env.state.add_dirty(scope_key)
                env.state.add(error_phase, "error", error_code, str(exc), scope_key.value, reason)

        if not env.admit(_probe, consume_item=False):
            return False
        if probe_failed[0]:
            if consume_if_zero:
                env.budget.consume_item()
            return True
        fence = fence_holder[0]
    rev_val = fence_rev if fence_rev is not None else (None if fence is None else fence.rev.value)
    if rev_val is None or rev_val <= kernel.ProtocolBounds.CAS_NO_REUSE_DEPTH_THRESHOLD:
        if consume_if_zero:
            env.budget.consume_item()
        return True
    compact_budget = env.budget.sub_budget()
    out: list[project.CompactionOutcome] = []
    try:
        write_store.compact_authority_cell(
            "scope",
            scope_key.value,
            budget=compact_budget,
            actor=env.options.actor,
            fence=env.options.ctx.mutation_fence,
            result_out=out,
            expected_scope_project_id=env.project_id,
        )
    except _PASSTHROUGH_ERRORS:
        raise
    except _READ_ERRORS as exc:
        reason = exc.reason if isinstance(exc, kernel.QexpError) else None
        env.state.add_dirty(scope_key)
        env.state.add(error_phase, "error", error_code, str(exc), scope_key.value, reason)
        if consume_if_zero and (not out or out[-1].swept_count == 0):
            rem_items, _ = env.budget.remaining_items_and_operations()
            if rem_items > 0:
                env.budget.consume_item()
        return True
    if not out:
        raise kernel.InvariantViolationError(
            "compact_outcome_missing",
            f"compact_authority_cell did not record CompactionOutcome for {scope_key.value}.",
        )
    outcome = out[-1]
    if outcome.budget_exhausted or (outcome.remaining_eligible is not None and outcome.remaining_eligible > 0):
        return False
    if outcome.swept_count == 0 and consume_if_zero:
        env.budget.consume_item()
    return True


def _phase_dependencies(env: _PhaseEnv) -> bool:
    data = env.state.d
    reader = env.reader
    phase = "dependencies"
    pending_keys = data["pending_keys"]
    meta = data["inner_meta"]

    if data["inner_key"] is None:
        dep_scope = kernel.ScopeKey("dep:graph")
        dep_fence_holder: list[Any] = [None]
        can_repair = env.options is not None and env.options.repair_projections and env.budget is not None

        def _has_dep_finding(code: str, target_id: str) -> bool:
            return any(f.phase == phase and f.code == code and f.target_id == target_id for f in env.state.findings)

        def _check_dep_header() -> None:
            if env.check_lock(phase, env.layout.scope_lock_file(dep_scope), dep_scope):
                try:
                    dep_fence_holder[0] = reader.read_scope_fence(dep_scope)
                except _PASSTHROUGH_ERRORS:
                    raise
                except _READ_ERRORS as exc:
                    if not _has_dep_finding("dependency_fence_corrupt", dep_scope.value):
                        reason = exc.reason if isinstance(exc, kernel.QexpError) else None
                        env.state.add(phase, "error", "dependency_fence_corrupt", str(exc), dep_scope.value, reason)

            try:
                graph = reader.read_dependency_graph()
                dig = _payload_digest(graph)
                if data["dep_dig"] is None:
                    data["dep_dig"] = dig
                    pending_keys[:] = sorted(graph.edge_shards)
                elif data["dep_dig"] != dig and not _has_dep_finding("snapshot_changed_during_audit", "dep_dig"):
                    if not env.pin_check("dep_dig", dig, phase):
                        pending_keys.clear()
            except _PASSTHROUGH_ERRORS:
                raise
            except _READ_ERRORS as exc:
                if not _has_dep_finding("dependency_graph_corrupt", "dependency-graph"):
                    reason = exc.reason if isinstance(exc, kernel.QexpError) else None
                    env.state.add(phase, "error", "dependency_graph_corrupt", str(exc), "dependency-graph", reason)

        if not env.admit_ops(3, _check_dep_header, consume_item=not can_repair):
            return False
        if can_repair and not _compact_scope_cell(
            env,
            dep_scope,
            fence=dep_fence_holder[0],
            probe_fence=False,
            consume_if_zero=True,
            error_phase=phase,
            error_code="dependency_fence_corrupt",
        ):
            return False
        data["inner_key"] = "shards"

    def _step_shard(shard: str) -> None:
        drop_all = True
        try:
            graph = reader.read_dependency_graph()
            if not env.pin_check("dep_dig", _payload_digest(graph), phase):
                meta.clear()
                pending_keys.clear()
                return
            drop_all = False
            shard_ref = graph.edge_shards.get(shard)
            if shard_ref is None:
                meta.clear()
                pending_keys.pop(0)
                return
            if not meta:
                ref_str, dig_str = shard_ref.ref, shard_ref.digest.value
            else:
                ref_str, dig_str = meta["ref"], meta["dig"]
            pages = int(meta.get("pg", 0))
            entries = int(meta.get("ent", 0))
            _chain_step(meta, ref_str, "corrupt_dependency_edge_page", shard_ref.page_count)
            page = reader.read_dependency_edge_page(ref_str, expected_digest=kernel.Digest(dig_str))
        except BaseException:
            meta.clear()
            if drop_all:
                pending_keys.clear()
            else:
                pending_keys.pop(0)
            raise

        pages += 1
        entries += len(page.items)
        if page.prev_page is not None:
            meta["ref"] = page.prev_page.ref
            meta["dig"] = page.prev_page.digest.value
            meta["pg"] = pages
            meta["ent"] = entries
            return
        meta.clear()
        pending_keys.pop(0)
        if pages != shard_ref.page_count or entries != shard_ref.entry_count:
            raise _corrupt_error("corrupt_dependency_edge_page", f"Edge shard {shard} count mismatch.")

    while pending_keys:
        shard_hex = pending_keys[0]

        def _run_shard(target_shard: str = shard_hex) -> None:
            _step_shard(target_shard)

        if not env.admit_safe(phase, "dependency_graph_corrupt", _run_shard, shard_hex, ops=2):
            return False

    env.state.reset()
    return True


def _outbox_step(env: _PhaseEnv) -> None:
    data = env.state.d
    layout = env.layout
    meta = data["inner_meta"]
    page_ref_cls = project.ObligationOutboxPageRef
    try:
        outbox = env.reader.read_obligation_outbox()
        if not env.pin_check("ob_dig", _payload_digest(outbox), "obligations"):
            data["inner_key"] = "done"
            return

        if data["inner_key"] == "index" and meta["mode"] == "idx":
            index_ref = _validate_outbox_page_ref(meta["iref"])
            _chain_step(meta, index_ref, "corrupt_obligation_outbox_index", int(meta["exp_ip"]))
            raw_index = _storage.read_immutable_page(
                layout.obligation_outbox_dir / index_ref,
                max_bytes=project.OBLIGATION_OUTBOX_MAX_BYTES,
                expected_sha256=str(meta["idig"]),
            )
            header = _storage.require_mapping_exact_keys(
                raw_index,
                {"schema_version", "prev_index_page", "items"},
                record_type="ob",
            )
            schema_ver = kernel.require_strict_int(header["schema_version"], "schema_version")
            if schema_ver != project.OBLIGATION_OUTBOX_INDEX_SCHEMA_VERSION or type(header["items"]) is not list:
                raise _corrupt_error("corrupt_obligation_outbox_index", f"Bad header: {index_ref}.")
            meta["refs"] = [page_ref_cls.from_dict(x).to_dict() for x in header["items"]]
            meta["ridx"] = 0
            meta["prev"] = header["prev_index_page"]
            meta["mode"] = "data"
            return

        refs = outbox.pages if data["inner_key"] == "inline" else [page_ref_cls.from_dict(x) for x in meta["refs"]]
        ref_idx = int(meta["ridx"])
        if ref_idx < len(refs):
            page_ref = refs[ref_idx]
            page = env.reader.read_obligation_outbox_page(page_ref.ref, expected_digest=page_ref.digest)
            if page.page_index != page_ref.page_index or len(page.items) != page_ref.slot_count:
                raise _corrupt_error("corrupt_obligation_outbox_page", f"Mismatch in {page_ref.ref}.")
            meta["loaded"] = int(meta["loaded"]) + len(page.items)
            meta["pgs"] = int(meta["pgs"]) + 1
            meta["ridx"] = ref_idx + 1

        if int(meta["ridx"]) >= len(refs):
            prev_raw = meta.get("prev")
            if prev_raw is not None:
                prev_map = _storage.require_mapping_exact_keys(prev_raw, {"ref", "digest"}, record_type="ob.prev")
                meta["iref"] = _validate_outbox_page_ref(prev_map["ref"])
                meta["idig"] = kernel.Digest(prev_map["digest"]).value
                meta["refs"] = []
                meta["ridx"] = 0
                meta["prev"] = None
                meta["mode"] = "idx"
                return
            data["inner_key"] = "done"
            pages_match = int(meta["pgs"]) == int(meta["exp_p"]) and (
                "exp_ip" not in meta or int(meta["pgs"]) == int(meta["exp_ip"])
            )
            if int(meta["loaded"]) != int(meta["exp"]) or not pages_match:
                raise _corrupt_error("corrupt_obligation_outbox", f"Loaded {meta['loaded']} != {meta['exp']}.")
    except BaseException:
        data["inner_key"] = "done"
        raise


def _phase_obligations(env: _PhaseEnv) -> bool:
    state = env.state
    data = state.d
    layout = env.layout
    if data["last_key"] is None:
        while data["inner_key"] != "done":
            if data["inner_key"] is None:

                def _check_outbox_header() -> None:
                    if not env.check_lock("obligations", layout.obligations_lock_file):
                        data["inner_key"] = "done"
                        return
                    outbox = env.reader.read_obligation_outbox()
                    data["ob_dig"] = _payload_digest(outbox)
                    pending_sync_path = layout.obligation_outbox_dir / project.OBLIGATION_PENDING_SYNC_FILENAME
                    if _storage.is_path_present(pending_sync_path):
                        state.add("obligations", "warning", "obligation_pending_sync", "pending-sync.json present.")
                    base_meta: dict[str, Any] = {
                        "loaded": 0,
                        "pgs": 0,
                        "ridx": 0,
                        "exp": outbox.active_slot_count,
                        "exp_p": outbox.page_count,
                    }
                    if outbox.active_slot_count == 0:
                        data["inner_key"] = "done"
                    elif outbox.pages_index_ref is None:
                        data["inner_key"] = "inline"
                        data["inner_meta"] = base_meta
                    else:
                        index_ref = outbox.pages_index_ref
                        data["inner_key"] = "index"
                        data["inner_meta"] = {
                            **base_meta,
                            "mode": "idx",
                            "iref": index_ref.ref,
                            "idig": index_ref.digest.value,
                            "steps": 0,
                            "rec": [],
                            "refs": [],
                            "prev": None,
                            "exp_ip": index_ref.page_count,
                        }

                if not env.admit_safe("obligations", "outbox_corrupt", _check_outbox_header, "outbox", ops=3):
                    return False
                data["inner_key"] = data["inner_key"] or "done"
            elif not env.admit_safe("obligations", "outbox_corrupt", lambda: _outbox_step(env), "outbox", ops=2):
                return False

        data["last_key"] = ""
        data["inner_key"] = None
        data["inner_meta"].clear()

    def _check_obligation_item(obligation_id: kernel.OperationId, used: list[int] | None = None) -> None:
        item = env.reader.read_obligation_item(obligation_id)
        if used is not None:
            used[0] += 1
        if item is None or item.state != "INTERVENTION":
            return
        if env.options is not None and env.options.retry_intervention and item.obligation_kind != "worker_remove":
            if used is not None:
                used[0] += 1
            _retry_int(env, obligation_id, item)
            return
        state.add(
            "obligations",
            "error",
            "obligation_intervention",
            f"{obligation_id.value} needs intervention.",
            obligation_id.value,
        )

    return _scan_parsed(
        env,
        "obligations",
        layout.obligation_items_dir,
        kernel.OperationId,
        "obligation_corrupt",
        _check_obligation_item,
        ops=2 if (env.options is not None and env.options.retry_intervention) else 1,
        counted=True,
    )


def _retry_int(env: _PhaseEnv, oid: kernel.OperationId, item: project.ObligationRecord) -> None:
    assert env.options is not None
    state = env.state
    data = state.d
    opts = env.options
    next_gen = item.generation.value + 1
    tail = f"-r{next_gen}-{_storage.canonical_json_digest({'orig': oid.value, 'gen': next_gen})[:12]}"
    prefix_len = max(1, kernel.ProtocolBounds.MAX_IDENTIFIER_LENGTH - len(tail))
    retry_id = kernel.OperationId(f"{oid.value[:prefix_len]}{tail}")
    store = project.ObligationStore(env.layout, storage=env.durable, locks=env.locks)
    result = store.enqueue_obligation(
        obligation_id=retry_id,
        obligation_kind=item.obligation_kind,
        target_id=item.target_id,
        actor=opts.actor,
        tx_id=kernel.TxId(f"tx-retry-{secrets.token_hex(8)}"),
        phase=item.phase,
        cursor=dict(item.cursor),
        payload=dict(item.payload),
        due_at=opts.now_utc,
        generation=kernel.Generation(next_gen),
        created_at=opts.now_utc,
        draining_eligible=item.draining_eligible,
        dedup_active_target=True,
        mutation_fence=opts.ctx.mutation_fence,
    )
    if result.status != "committed":
        state.add("obligations", "error", "obligation_intervention", f"{oid.value} needs intervention.", oid.value)
        return
    data["dir_changed"] = True
    data["counts"]["retried"] += 1
    if len(data["intervention_retried"]) < _MAX_RETRIED_IDS:
        data["intervention_retried"].append(retry_id.value)
    state.add("obligations", "info", "intervention_retried", f"Re-enqueued {retry_id.value}.", oid.value)


def _scan_parsed(
    env: _PhaseEnv,
    phase: str,
    directory: Path,
    id_cls: Any,
    error_code: str,
    handler: Callable[..., Any],
    *,
    ops: int = 1,
    counted: bool = False,
) -> bool:
    def _handle_name(name: str) -> bool:
        if counted:

            def _run_counted(used: list[int]) -> None:
                try:
                    ident = id_cls(name)
                except kernel.ValidationError as exc:
                    used[0] = 1
                    env.state.add(phase, "warning", f"invalid_{phase}_dir", str(exc), name)
                    return
                env.safe(phase, error_code, "error", lambda: handler(ident, used), name)

            return env.admit_ops(ops, _run_counted, counted=True)

        def _run_one() -> None:
            try:
                ident = id_cls(name)
            except kernel.ValidationError as exc:
                env.state.add(phase, "warning", f"invalid_{phase}_dir", str(exc), name)
                return
            env.safe(phase, error_code, "error", lambda: handler(ident), name)

        return env.admit_ops(ops, _run_one)

    return env.scan_dir(phase, directory, _handle_name)


def _phase_rank(env: _PhaseEnv) -> bool:
    def _check_rank_authority(used: list[int]) -> None:
        used[0] = 1
        bounds = env.reader.read_rank_authority()
        data = env.state.d
        if not data["observed_ranks_seen"]:
            return
        lo = data["observed_min_rank"]
        hi = data["observed_max_rank"]
        if not bounds.empty and lo >= bounds.min_rank and hi <= bounds.max_rank:
            return
        if env.options is None or not env.options.repair_ranks:
            env.state.add("rank_authority", "error", "rank_authority_out_of_bounds", f"[{lo}, {hi}] out of bounds.")
            return
        opts = env.options
        tx_id = kernel.TxId(f"tx-audit-rank-{secrets.token_hex(8)}")
        used[0] = 2
        opts.ctx.store.repair_rank_authority(
            actor=opts.actor,
            observed_ranks=(lo, hi),
            tx_id=tx_id,
            fence=opts.ctx.mutation_fence,
        )
        data["repaired_rank"] = True
        env.state.add("rank_authority", "info", "rank_authority_repaired", f"Widened [{lo}, {hi}].")

    def _guarded(used: list[int]) -> None:
        env.safe(
            "rank_authority", "rank_authority_corrupt", "error", lambda: _check_rank_authority(used), "rank-authority"
        )

    return env.admit_ops(2 if (env.options is not None and env.options.repair_ranks) else 1, _guarded, counted=True)


def _phase_projections(env: _PhaseEnv) -> bool:
    state = env.state
    data = state.d
    layout = env.layout
    verifier = _cov.CoverageVerifier(
        layout,
        project_id=env.project_id,
        reader=env.reader,
        storage=env.durable,
        locks=env.locks.hierarchy,
    )
    write_store = None if env.options is None else env.options.ctx.store
    ready_index = _ready.ReadyIndex(
        layout,
        project_id=env.project_id,
        storage=env.durable,
        locks=env.locks,
        reader=env.reader,
        project_store=write_store,
        verifier=verifier,
    )
    obs_index = _obs.ObservationIndex(
        layout,
        project_id=env.project_id,
        storage=env.durable,
        locks=env.locks,
        reader=env.reader,
        project_store=write_store,
        verifier=verifier,
    )
    dep_index = _deps.DependencyIndex(
        layout,
        project_id=env.project_id,
        storage=env.durable,
        locks=env.locks,
        reader=env.reader,
        project_store=write_store,
        verifier=verifier,
    )

    def _probe_health(kind: str, target: str) -> Any:
        if kind == "ready":
            return ready_index.check_health_readonly(kernel.ScopeKey(target))
        if kind == "obs":
            return obs_index.check_health_readonly(target)[0]
        return dep_index.check_health_readonly(target)[0]

    def _scope_key_for(kind: str, target: str) -> kernel.ScopeKey:
        return kernel.ScopeKey(target) if kind == "ready" else kernel.ScopeKey(f"{kind}:{target}")

    def _save_rb(kind: str, target: str, cur_obj: Any) -> None:
        data["inner_meta"]["rb"] = {"kind": kind, "target": target, "cur": cur_obj.to_dict()}
        data["inner_meta"].pop("rb_pending", None)

    def _is_rb_pending(kind: str, target: str) -> bool:
        if "rb_pending" not in data["inner_meta"]:
            return False
        raw = data["inner_meta"]["rb_pending"]
        if not _is_valid_rb_pending_meta(raw, expected_kind=kind, expected_target=target):
            raise kernel.ValidationError(
                "invalid_audit_cursor",
                f"Invalid pending rebuild marker for ({kind!r}, {target!r}).",
            )
        return True

    def _load_rb(kind: str, target: str) -> dict[str, Any] | None:
        if "rb" not in data["inner_meta"]:
            return None
        raw = data["inner_meta"]["rb"]
        if not _is_valid_rebuild_meta(raw, expected_kind=kind, expected_target=target):
            raise kernel.ValidationError(
                "invalid_audit_cursor",
                f"Invalid nested rebuild cursor for ({kind!r}, {target!r}).",
            )
        return raw["cur"]

    def _run_rebuild_resumable(kind: str, target: str, saved_cur: dict[str, Any] | None) -> bool | None:
        """Advance resumable projection rebuild under ``env.budget``.

        Returns ``None`` when resumable pause occurred (caller must yield cursor),
        ``True`` when rebuild published/completed, or ``False`` when rebuild ended
        in conflict or the budget policy itself is permanently smaller than
        ``MIN_REBUILD_STEP_OPS``.
        """
        assert env.options is not None and env.budget is not None
        opts = env.options
        budget = env.budget
        if kind == "ready":
            min_ops = _ready_index.MIN_REBUILD_STEP_OPS
            cur_cls: Any = _ReadyRebuildCursor
            done_statuses = ("complete",)
            conflict_statuses = ("conflict",)
            step_fn: Callable[[Any], Any] = lambda cur: ready_index.rebuild_owner_step(
                kernel.ScopeKey(target), actor=opts.actor, budget=budget, cursor=cur, updated_at=opts.now_utc
            )
        elif kind == "obs":
            min_ops = _obs_index.MIN_REBUILD_STEP_OPS
            cur_cls = _ObservationRebuildCursor
            done_statuses = ("completed",)
            conflict_statuses = ("conflict",)
            step_fn = lambda cur: obs_index.rebuild_shard_step(
                target, actor=opts.actor, budget=budget, cursor=cur, updated_at=opts.now_utc
            )
        else:
            min_ops = 1
            cur_cls = _DependencyRebuildCursor
            done_statuses = ("published",)
            conflict_statuses = ("stale", "conflict")
            step_fn = lambda cur: dep_index.rebuild_shard_step(
                target, actor=opts.actor, budget=budget, cursor=cur, updated_at=opts.now_utc
            )

        if budget.policy.operations_limit < min_ops:
            data["inner_meta"].pop("rb", None)
            data["inner_meta"].pop("rb_pending", None)
            return False

        cur: Any = None if saved_cur is None else cur_cls.from_dict(saved_cur)
        while True:
            prev = cur
            try:
                res = step_fn(cur)
            except _PASSTHROUGH_ERRORS:
                raise
            except _READ_ERRORS:
                data["inner_meta"].pop("rb", None)
                data["inner_meta"].pop("rb_pending", None)
                return False
            if res.status in done_statuses:
                data["inner_meta"].pop("rb", None)
                data["inner_meta"].pop("rb_pending", None)
                if kind == "ready" and "indexes/ready/owners" in data["dir_stamps"]:
                    data["dir_stamps"]["indexes/ready/owners"] = _dir_stamp(layout.ready_indexes_dir / "owners")
                scope_label = target if kind == "ready" else f"{kind}:{target}"
                state.add(
                    "projections",
                    "info",
                    "projection_rebuilt",
                    f"Rebuilt {scope_label}.",
                    scope_label,
                )
                return True
            if res.status in conflict_statuses:
                data["inner_meta"].pop("rb", None)
                data["inner_meta"].pop("rb_pending", None)
                return False
            if res.cursor is not None:
                _save_rb(kind, target, res.cursor)
            cur = res.cursor
            exhausted = (
                res.status == "budget_exhausted"
                or getattr(res, "exhaustion_reason", None) is not None
                or getattr(res, "exhausted_reason", None) is not None
                or budget.snapshot().exhaustion_reason is not None
            )
            if exhausted or cur is None or cur == prev:
                return None

    def _finish_after_rebuild(kind: str, target: str, rebuilt: bool, *, compact: bool = True) -> bool:
        if rebuilt and compact and not _compact_scope_cell(env, _scope_key_for(kind, target), probe_fence=True):
            return False
        holder: list[Any] = []
        if not env.admit(lambda: holder.append(_probe_health(kind, target))):
            return False
        health = holder[0]
        if not health.healthy:
            _record_unhealthy(health, "projection_repair_incomplete")
        return True

    def _record_unhealthy(health: Any, finding_code: str) -> None:
        state.add_dirty(health.scope_key)
        state.add(
            "projections",
            "error",
            finding_code,
            f"Unhealthy {health.scope_key.value}.",
            health.scope_key.value,
            health.coverage.reason,
        )

    def _check_catalog_step() -> bool:
        scope_key = kernel.ScopeKey("ready:catalog")
        can_repair = env.options is not None and env.options.repair_projections and env.budget is not None
        cat_status: list[tuple[Any, Any, Any]] = []

        def _probe_catalog() -> None:
            if env.check_lock("projections", layout.scope_lock_file(scope_key), scope_key):
                cat_status.append(verifier.capture_vector("ready", (), include_catalog=True))

        if not env.admit_ops(2, _probe_catalog, consume_item=not can_repair):
            return False
        cat_rev: int | None = None
        if cat_status:
            status, vector, dirty = cat_status[0]
            if vector is not None and vector.catalog_entry is not None:
                cat_rev = vector.catalog_entry.rev
            if can_repair and not _compact_scope_cell(
                env,
                scope_key,
                fence_rev=cat_rev,
                probe_fence=False,
                consume_if_zero=True,
            ):
                return False
            if status is not _cov.CoverageStatus.VERIFIED:
                for dirty_scope in dirty or (scope_key,):
                    state.add_dirty(dirty_scope)
                reason = (
                    _REASON_PENDING_WRITES
                    if status is _cov.CoverageStatus.PENDING_WRITES
                    else _REASON_INDEX_UNAVAILABLE
                )
                state.add(
                    "projections",
                    "error",
                    "projection_unverified",
                    f"ready:catalog={status.value}.",
                    "ready:catalog",
                    reason,
                )
        elif can_repair and env.budget is not None:
            env.budget.consume_item()
        return True

    def _process_projection(kind: str, target: str, *, compact: bool = True) -> bool:
        """Check, optionally resumably rebuild, and compact one projection scope.

        Returns ``False`` when budget is exhausted and the audit must yield its cursor.
        """
        saved_rb = _load_rb(kind, target)
        pending_rb = _is_rb_pending(kind, target)
        can_repair = env.options is not None and env.options.repair_projections and env.budget is not None
        should_compact = can_repair and compact
        scope_key = _scope_key_for(kind, target)
        if (saved_rb is not None or pending_rb) and can_repair:
            rebuilt = _run_rebuild_resumable(kind, target, saved_rb)
            if rebuilt is None:
                return False
            return _finish_after_rebuild(kind, target, rebuilt, compact=compact)

        holder: list[Any] = []
        fence_holder: list[Any] = [None]
        if should_compact:

            def _probe_and_fence(used: list[int]) -> None:
                used[0] = 1
                h = _probe_health(kind, target)
                holder.append(h)
                if h.healthy:
                    used[0] = 2
                    try:
                        fence_holder[0] = env.reader.read_scope_fence(scope_key, ensure_durable=False)
                    except _PASSTHROUGH_ERRORS:
                        raise
                    except _READ_ERRORS as exc:
                        reason = exc.reason if isinstance(exc, kernel.QexpError) else None
                        state.add_dirty(scope_key)
                        state.add("projections", "error", "scope_compaction_failed", str(exc), scope_key.value, reason)
                        fence_holder[0] = None

            if not env.admit_ops(2, _probe_and_fence, counted=True, consume_item=False):
                return False
        elif not env.admit(lambda: holder.append(_probe_health(kind, target))):
            return False
        health = holder[0]
        if health.healthy:
            if should_compact:
                return _compact_scope_cell(
                    env,
                    scope_key,
                    fence=fence_holder[0],
                    probe_fence=False,
                    consume_if_zero=True,
                )
            return True
        if should_compact and env.budget is not None:
            env.budget.consume_item()
        if can_repair:
            rebuilt = _run_rebuild_resumable(kind, target, None)
            if rebuilt is None:
                if "rb" not in data["inner_meta"]:
                    data["inner_meta"]["rb_pending"] = {"kind": kind, "target": target}
                return False
            if rebuilt is False:
                _record_unhealthy(health, "projection_repair_incomplete")
                return True
            return _finish_after_rebuild(kind, target, rebuilt, compact=compact)
        _record_unhealthy(health, "projection_unverified")
        return True

    def _make_ready_owner_checker(*, compact: bool) -> Callable[[str], bool]:
        can_repair = env.options is not None and env.options.repair_projections and env.budget is not None

        def _check_ready_owner(name: str) -> bool:
            if name == "catalog":
                return True
            if name.startswith("gather."):
                if not (compact and can_repair):
                    return True
                try:
                    scope_key = kernel.ScopeKey(f"ready:{name}")
                except kernel.ValidationError:
                    return env.admit(
                        lambda: state.add(
                            "projections", "warning", "invalid_ready_owner_dir", f"Bad owner {name!r}.", name
                        )
                    )
                return _compact_scope_cell(
                    env,
                    scope_key,
                    probe_fence=True,
                    consume_if_zero=True,
                    error_phase="projections",
                    error_code="gather_fence_corrupt",
                )
            try:
                scope_key = kernel.ScopeKey(f"ready:{name}")
            except kernel.ValidationError:
                return env.admit(
                    lambda: state.add("projections", "warning", "invalid_ready_owner_dir", f"Bad owner {name!r}.", name)
                )
            return _process_projection("ready", scope_key.value, compact=compact)

        return _check_ready_owner

    stage_index = {"cat": 0, "o0": 1, "o1": 2, "obs": 3, "dep": 4}.get(data["inner_key"] or "cat", 0)
    if stage_index == 0:
        if not _check_catalog_step():
            return False
        data["inner_key"] = "o0"
        stage_index = 1

    owner_stages = (
        (1, layout.ready_indexes_dir / "owners", "o1", False),
        (2, layout.scheduling_scopes_dir, "obs", True),
    )
    for expected_stage, scan_path, next_key, compact_owners in owner_stages:
        if stage_index == expected_stage:
            if not env.scan_dir(
                "projections", scan_path, _make_ready_owner_checker(compact=compact_owners), reset=False
            ):
                return False
            data["inner_key"] = next_key
            stage_index = expected_stage + 1

    shard_stages = (
        (3, "obs", "dep", project.OBSERVATION_SHARD_COUNT),
        (4, "dep", "done", project.DEPENDENCY_SHARD_COUNT),
    )
    for expected_stage, kind_tag, next_key, shard_count in shard_stages:
        if stage_index == expected_stage:
            shard_idx = int(data["inner_meta"].get("idx", 0))
            while shard_idx < shard_count:
                shard_hex = f"{shard_idx:02x}"
                if not _process_projection(kind_tag, shard_hex):
                    return False
                shard_idx += 1
                data["inner_meta"]["idx"] = shard_idx
            data["inner_meta"].clear()
            data["inner_key"] = next_key
            stage_index = expected_stage + 1

    state.reset()
    return True


_SPECIAL_PHASE_HANDLERS: Final[dict[str, Callable[[_PhaseEnv], bool]]] = {
    "format_identity": _phase_format,
    "dependencies": _phase_dependencies,
    "obligations": _phase_obligations,
    "rank_authority": _phase_rank,
    "projections": _phase_projections,
}


def _run_phase(phase: str, env: _PhaseEnv) -> bool:
    special = _SPECIAL_PHASE_HANDLERS.get(phase)
    if special is not None:
        return special(env)

    state = env.state
    data = state.d
    reader = env.reader
    layout = env.layout

    if phase == "final_verification":
        if data["inner_key"] is None:
            dir_ops = max(1, len(data["dir_stamps"]))
            if not env.admit_ops(dir_ops, lambda: env.verify_dirs(phase)):
                return False
            data["inner_key"] = "pins"

        def _verify_pins() -> None:
            pinned_checks = (
                ("dep_dig", "dependency_graph_corrupt", reader.read_dependency_graph, "dependency-graph"),
                ("ob_dig", "outbox_corrupt", reader.read_obligation_outbox, "outbox"),
            )
            for pin_key, err_code, read_fn, target_name in pinned_checks:
                if data[pin_key] is not None:

                    def _verify_pin(key: str = pin_key, fn: Callable[[], Any] = read_fn) -> None:
                        env.pin_check(key, _payload_digest(fn()), phase)

                    env.safe(phase, err_code, "error", _verify_pin, target_name)
            if data["observed_ranks_seen"] and not data["repaired_rank"]:
                env.safe(phase, "rank_authority_corrupt", "error", reader.read_rank_authority, "rank-authority")
            if state.dirty or data["counts"]["dirty_ovf"]:
                dirty_total = len(state.dirty) + data["counts"]["dirty_ovf"]
                state.add(phase, "error", "unresolved_dirty_scopes", f"{dirty_total} dirty scopes remain.")

        pin_ops = (
            int(data["dep_dig"] is not None)
            + int(data["ob_dig"] is not None)
            + int(data["observed_ranks_seen"] and not data["repaired_rank"])
        )
        if not env.admit_ops(max(1, pin_ops), _verify_pins):
            return False
        state.reset()
        return True

    if phase == "registrations":

        def _check_registration(machine: kernel.MachineName) -> None:
            reader.read_machine_record(machine)
            reader.read_machine_registration(machine)

        return _scan_parsed(
            env,
            phase,
            layout.machines_dir,
            kernel.MachineName,
            "registration_corrupt",
            _check_registration,
            ops=2,
        )

    if phase == "submissions":

        def _check_submission(op_id: kernel.OperationId) -> None:
            manifest = reader.read_submission_manifest(op_id)
            if manifest and manifest.state == "PREPARED":
                state.add(phase, "info", "submission_prepared", "Prepared.", op_id.value)

        return _scan_parsed(
            env,
            phase,
            layout.submissions_dir,
            kernel.OperationId,
            "submission_corrupt",
            _check_submission,
        )

    if phase == "groups":
        return _scan_parsed(env, phase, layout.groups_dir, kernel.GroupName, "group_corrupt", reader.read_group)

    if phase == "gathers":

        def _check_gather(machine: kernel.MachineName) -> None:
            if reader.read_gather_slot(machine).phase == "ARMING":
                state.add(phase, "warning", "gather_arming_stuck", f"{machine.value} ARMING.", machine.value)

        return _scan_parsed(
            env,
            phase,
            layout.gathers_dir,
            kernel.MachineName,
            "gather_corrupt",
            _check_gather,
        )

    def _check_task(task_id: kernel.TaskId) -> None:
        task = reader.read_task(task_id)
        if task is None:
            return
        if reader.read_task_tombstone(task_id) is not None:
            state.add(phase, "warning", "task_and_tombstone_both_present", "Task with tombstone.", task_id.value)
        queue_rank = task.scheduling.queue_rank
        if queue_rank is not None:
            lo = data["observed_min_rank"]
            hi = data["observed_max_rank"]
            data["observed_min_rank"] = queue_rank if lo is None else min(lo, queue_rank)
            data["observed_max_rank"] = queue_rank if hi is None else max(hi, queue_rank)
            data["observed_ranks_seen"] = True

    return _scan_parsed(env, phase, layout.tasks_dir, kernel.TaskId, "task_corrupt", _check_task, ops=2)


def _finalize(
    project_id: kernel.ProjectId,
    state: _AuditState,
    *,
    incomplete: bool,
    partial: bool | None = None,
    budget: WorkBudget | None = None,
    emit_cursor: bool = True,
) -> AuditReport:
    data = state.d
    dirty_scopes = tuple(sorted(state.dirty))
    counts = data["counts"]
    is_partial = incomplete if partial is None else partial
    omitted_count = counts["omitted"]
    overflow_count = counts["dirty_ovf"]
    done_all = tuple(data["completed_phases"]) == FULL_AUDIT_PHASE_ORDER

    if is_partial:
        cov_state = _cov.CoverageState.PARTIAL
        verdict = kernel.ProofVerdict.INCOMPLETE
        reason: kernel.ReasonRef | None = _REASON_INDEX_NOT_READY
    elif counts["corrupt"] > 0:
        cov_state = _cov.CoverageState.UNVERIFIED
        verdict = kernel.ProofVerdict.CORRUPT
        reason = _REASON_FENCE_LOCK_MISSING if counts["miss_lock"] else _REASON_DIGEST_MISMATCH
    elif counts["miss_lock"] or dirty_scopes or counts["unver"] or overflow_count:
        cov_state = _cov.CoverageState.UNVERIFIED
        verdict = kernel.ProofVerdict.UNVERIFIED
        reason = _REASON_FENCE_LOCK_MISSING if counts["miss_lock"] else _REASON_INDEX_UNAVAILABLE
    elif data["dir_changed"] or (not incomplete and not done_all):
        cov_state = _cov.CoverageState.INCOMPLETE
        verdict = kernel.ProofVerdict.INCOMPLETE
        reason = _REASON_VECTOR_CHANGED
    else:
        cov_state = _cov.CoverageState.VERIFIED
        verdict = kernel.ProofVerdict.VERIFIED
        reason = None

    envelope = _cov.CoverageEnvelope(
        cov_state,
        verdict,
        reason,
        dirty_scopes,
        omitted_count,
        overflow_count,
        overflow_count > 0,
    )
    has_bad_counts = any(counts[k] for k in ("err", "crit", "corrupt", "miss_lock", "dirty_ovf"))
    healthy = (
        not (incomplete or is_partial or dirty_scopes or data["dir_changed"] or has_bad_counts)
        and done_all
        and cov_state is _cov.CoverageState.VERIFIED
    )
    blocked_count = counts["err"] + counts["crit"]
    if not healthy and not is_partial and blocked_count == 0:
        blocked_count = max(1, len(dirty_scopes) + overflow_count)
    if not incomplete and healthy and blocked_count == 0:
        outcome: AuditOutcome = "completed"
    elif blocked_count > 0 or not incomplete:
        outcome = "blocked"
    else:
        outcome = "partial"
    phase_index = data["phase_index"]
    current_phase = (
        FULL_AUDIT_PHASE_ORDER[phase_index]
        if 0 <= phase_index < len(FULL_AUDIT_PHASE_ORDER)
        else FULL_AUDIT_PHASE_ORDER[-1]
    )
    next_cursor = state.encode() if (incomplete and emit_cursor) else None
    return AuditReport(
        project_id=project_id,
        healthy=healthy,
        coverage=envelope,
        findings=tuple(state.findings),
        phases_completed=tuple(data["completed_phases"]),
        incomplete=incomplete,
        next_cursor=next_cursor,
        audit_id=str(data["audit_id"]),
        current_phase=current_phase,
        blocked_count=blocked_count,
        findings_omitted=omitted_count,
        budget_state=None if budget is None else budget.snapshot(),
        next_due_at=None,
        outcome=outcome,
    )


class FullAuditCoordinator:
    """Resumable 11-phase ``admin repair`` driver sharing caller ``WorkBudget``."""

    def __init__(self, *, cursor_path: Path | None = None, durable: _storage.DurableStore | None = None) -> None:
        self._cursor_path = None if cursor_path is None else Path(cursor_path)
        self._durable = durable or _storage.DurableStore()

    def _save_cursor(self, state: _AuditState | None) -> None:
        if self._cursor_path is None:
            return
        if state is None:
            try:
                info = os.lstat(self._cursor_path)
            except FileNotFoundError:
                return
            self._durable.unlink_if_same_inode(self._cursor_path, info.st_dev, info.st_ino, sync_parent=True)
            return
        self._durable.ensure_directory(self._cursor_path.parent, mode=0o755)
        self._durable.atomic_replace_bytes(self._cursor_path, state.encode().encode("utf-8"))
        self._durable.fsync_directory(self._cursor_path.parent)

    def advance(
        self,
        ctx: RunnerContext,
        budget: WorkBudget,
        *,
        actor: kernel.VerifiedActor,
        cursor: str | None = None,
        retry_intervention: bool = False,
        repair_projections: bool = False,
        repair_ranks: bool = True,
    ) -> AuditReport:
        """Advance one bounded slice of the 11-phase audit and persist progress."""
        if type(ctx) is not RunnerContext or type(budget) is not WorkBudget or type(actor) is not kernel.VerifiedActor:
            raise kernel.ValidationError("invalid_audit_args", "Expected RunnerContext, WorkBudget, VerifiedActor.")
        actor.require(kernel.PrincipalCapabilities.ADVANCE_OBLIGATION, operation="full_audit")
        kernel.require_strict_bool(retry_intervention, "retry_intervention")
        kernel.require_strict_bool(repair_projections, "repair_projections")
        kernel.require_strict_bool(repair_ranks, "repair_ranks")
        ctx.store.locks.assert_stack_empty()
        if ctx.locks is not None and ctx.locks is not ctx.store.locks.hierarchy:
            ctx.locks.assert_stack_empty()
        now_dt = ctx.now_utc()
        if type(now_dt) is not datetime or now_dt.tzinfo is not timezone.utc:
            raise kernel.ValidationError("invalid_now_utc", "ctx.now_utc() must return a UTC-aware datetime.")

        raw_cursor = cursor
        if raw_cursor is None and self._cursor_path is not None:
            try:
                raw_cursor = self._durable.read_bytes_limited(
                    self._cursor_path, max_bytes=AUDIT_CURSOR_MAX_BYTES
                ).decode()
            except FileNotFoundError:
                pass

        project_id = ctx.project_id
        audit_id = f"audit-{secrets.token_hex(8)}"
        lock_keys = tuple(
            sorted(
                str(lock_path.relative_to(ctx.layout.shared_root)) for lock_path in ctx.layout.precreated_lock_files()
            )
        )
        if raw_cursor:
            state = _AuditState.decode(raw_cursor, project_id, lock_keys=lock_keys)
        else:
            state = _AuditState.new(project_id.value, audit_id, _format_utc(now_dt))

        data = state.d
        options = _AuditRunOptions(
            ctx=ctx,
            actor=actor,
            now_utc=now_dt,
            retry_intervention=retry_intervention,
            repair_projections=repair_projections,
            repair_ranks=repair_ranks,
        )
        env = _PhaseEnv(
            state=state,
            layout=ctx.layout,
            project_id=project_id,
            reader=ctx.reader,
            durable=self._durable,
            locks=ctx.store.locks,
            budget=budget,
            options=options,
        )
        while data["phase_index"] < len(FULL_AUDIT_PHASE_ORDER):
            phase = FULL_AUDIT_PHASE_ORDER[data["phase_index"]]
            if not _run_phase(phase, env):
                ctx.store.locks.assert_stack_empty()
                self._save_cursor(state)
                return _finalize(project_id, state, incomplete=True, budget=budget)
            ctx.store.locks.assert_stack_empty()
            if phase not in data["completed_phases"]:
                data["completed_phases"].append(phase)
            data["phase_index"] += 1
            state.reset()
        self._save_cursor(None)
        return _finalize(project_id, state, incomplete=False, budget=budget)


class ProjectAuditEngine:
    """Zero-write shared integrity checker compatible with ``storage.read_only_guard()``."""

    def verify_shared_integrity(
        self,
        src: RunnerContext | project.ProjectLayout | Path,
        *,
        project_id: kernel.ProjectId | str | None = None,
        reader: project.ProjectTruthReader | None = None,
        durable: _storage.DurableStore | None = None,
        locks: project.ProjectLockManager | None = None,
        include_projections: bool = True,
        budget: WorkBudget | None = None,
    ) -> AuditReport:
        """Verify Format-7 shared state with zero writes and zero lock-file creation."""
        kernel.require_strict_bool(include_projections, "include_projections")
        if budget is not None and type(budget) is not WorkBudget:
            raise kernel.ValidationError("invalid_budget", "budget must be WorkBudget or None.")
        with _storage.read_only_guard("project_audit_engine"):
            store = durable or _storage.DurableStore()
            if type(src) is RunnerContext:
                layout = src.layout
                resolved_project_id = src.project_id
                resolved_locks = locks or src.store.locks
                resolved_reader = reader or src.reader
            else:
                layout = src if isinstance(src, project.ProjectLayout) else project.ProjectLayout(src)
                resolved_locks = locks or project.ProjectLockManager(layout)
                resolved_reader = reader or project.ProjectTruthReader(layout, storage=store, locks=resolved_locks)
                try:
                    raw_id = resolved_reader.read_project_identity().project_id if project_id is None else project_id
                    resolved_project_id = raw_id if type(raw_id) is kernel.ProjectId else kernel.ProjectId(raw_id)
                except _PASSTHROUGH_ERRORS:
                    raise
                except _READ_ERRORS:
                    resolved_project_id = kernel.ProjectId("unknown")

            state = _AuditState.new(
                resolved_project_id.value, "readonly-verify", _format_utc(datetime.now(timezone.utc))
            )
            env = _PhaseEnv(
                state=state,
                layout=layout,
                project_id=resolved_project_id,
                reader=resolved_reader,
                durable=store,
                locks=resolved_locks,
                budget=budget,
                options=None,
            )
            incomplete = False
            for idx, phase in enumerate(FULL_AUDIT_PHASE_ORDER):
                state.d["phase_index"] = idx
                if phase != "projections" or include_projections:
                    if not _run_phase(phase, env):
                        incomplete = True
                        break
                    state.d["completed_phases"].append(phase)
            else:
                state.d["phase_index"] = len(FULL_AUDIT_PHASE_ORDER)
            return _finalize(
                resolved_project_id,
                state,
                incomplete=incomplete or (not include_projections),
                partial=incomplete or (not include_projections),
                budget=budget,
                emit_cursor=False,
            )


__all__ = (
    "AUDIT_CURSOR_MAX_BYTES",
    "AUDIT_CURSOR_SCHEMA_VERSION",
    "FULL_AUDIT_PHASE_ORDER",
    "FullAuditCoordinator",
    "ProjectAuditEngine",
)
