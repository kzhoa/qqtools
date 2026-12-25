"""Pure types, DTOs, scan cursor codec, and intent schema validation for Group control.

Tier 3D-0 module: 100% pure (zero ``os`` / filesystem I/O). Declares zero lock ranks and is
never imported by Tier 0-3C modules.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal, NoReturn

from .. import storage as storage_mod
from ..kernel import (
    AttemptId,
    Digest,
    FailClosedError,
    GroupName,
    MachineName,
    OperationId,
    ProgressScope,
    ScopeKey,
    TaskId,
    TxId,
    ValidationError,
    WaitScope,
    format_utc_seconds,
    is_valid_utc_timestamp,
    require_strict_bool,
    require_strict_int,
)
from ._common import empty_mapping as _empty_mapping
from ._common import fail_closed as _fail
from ._common import freeze_json as _freeze_json
from ._common import normalize_utc as _normalize_utc
from ._common import require_type as _require_type
from .events import ProjectReasonCode, project_reason
from .format import FORMAT_VERSION
from .group_cell import GroupAggregate, GroupMemberInterval, GroupWorkerEntry
from .obligations import ObligationBusinessStepResult
from .submission_pages import SubmissionPageRef

_MAX_CAS_RETRIES: Final[int] = 8
_OBLIGATION_INTENT_MAX_BYTES: Final[int] = 4_096
_OBLIGATION_INTENT_KIND: Final[str] = "obligation_ownership_intent"
_OBLIGATION_INTENT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_format",
        "kind",
        "obligation_id",
        "obligation_kind",
        "group_name",
        "machine_name",
        "terminate_running",
        "cursor_hmac_key",
        "created_at",
    }
)
_VALID_INTENT_OBLIGATION_KINDS: Final[frozenset[str]] = frozenset({"group_cancel", "worker_remove"})
_TERMINAL_TASK_PHASES: Final[frozenset[str]] = frozenset({"succeeded", "failed", "cancelled"})
_VALID_INTERVAL_SOURCES: Final[frozenset[str]] = frozenset({"hot", "cold"})
_SCAN_BASELINE_KEYS: Final[frozenset[str]] = frozenset(
    {
        "group_rev",
        "worker_set_epoch",
        "worker_state_epoch",
        "obligation_id",
        "next_seq",
        "completed_high_watermark",
        "pending_submission_op_id",
        "ready_scope_header",
    }
)
_SCOPE_HEADER_KEYS: Final[frozenset[str]] = frozenset(
    {
        "scope_key",
        "present",
        "scope_incarnation",
        "cell_incarnation",
        "rev",
    }
)

_CancelMemberOutcome = Literal["cancelled", "unchanged", "guard_failed", "claim_changed", "retry", "budget_exhausted"]


def _ensure_tx_error(code: str, message: str) -> NoReturn:
    _fail(code, message, ProjectReasonCode.TX_INDETERMINATE)


def _hash_tx_id(prefix: str, *parts: str) -> TxId:
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:24]
    return TxId(f"{prefix}-{digest}")


def _generate_tx_id(prefix: str) -> TxId:
    return TxId(f"{prefix}-{secrets.token_hex(12)}")


def _generate_obligation_id(prefix: str) -> OperationId:
    return OperationId(f"{prefix}-{secrets.token_hex(12)}")


def _worker_target_id(group_name: GroupName, machine_name: MachineName) -> str:
    return f"{group_name.value}:{machine_name.value}"


def _group_scope_key(group_name: GroupName) -> ScopeKey:
    return ScopeKey(f"ready:group.{group_name.value}")


def _group_copy_kwargs(current: GroupAggregate) -> dict[str, Any]:
    skip = {"rev", "cell_incarnation", "name", "group_epoch_digest"}
    return {f.name: getattr(current, f.name) for f in fields(GroupAggregate) if f.name not in skip}


@dataclass(frozen=True, slots=True)
class _ScanCursor:
    interval_source: Literal["hot", "cold"] = "hot"
    interval_page_ref: str | None = None
    interval_page_digest: str | None = None
    interval_index: int = 0
    interval_op_id: str | None = None
    resolved_interval: Mapping[str, Any] | None = None
    page_index: int = 0
    item_index: int = 0
    pending_task_id: str | None = None
    pending_task_seq: int | None = None
    pending_page_item_count: int = 0
    manifest_verified: bool = False
    manifest_index_ref: str | None = None
    manifest_index_digest: str | None = None
    resolved_page_ref: Mapping[str, Any] | None = None
    index_stack: tuple[Mapping[str, Any], ...] = ()
    index_leaves_seen: int = 0
    index_leaf_ref: str | None = None
    index_leaf_digest: str | None = None
    index_leaf_start_page: int = 0
    index_leaf_count: int = 0
    detached_page_ref: str | None = None
    detached_page_digest: str | None = None
    earliest_active: Mapping[str, Any] | None = None
    staged_task_rev: int | None = None
    staged_task_incarnation: str | None = None
    staged_owner_scope: str | None = None
    staged_claim_machine: str | None = None
    staged_claim_attempt_id: str | None = None
    staged_claim_fencing_token: int | None = None
    obligation_id: str | None = None
    group_name: str | None = None
    generation: int | None = None
    scan_baseline: Mapping[str, Any] | None = None
    cursor_mac: str | None = None

    def base_position(self) -> dict[str, Any]:
        return {
            "interval_source": self.interval_source,
            "interval_page_ref": self.interval_page_ref,
            "interval_page_digest": self.interval_page_digest,
            "interval_index": self.interval_index,
            "interval_op_id": self.interval_op_id,
            "page_index": self.page_index,
            "item_index": self.item_index,
        }

    def cleared_staged_plan(self) -> _ScanCursor:
        return replace(
            self,
            staged_task_rev=None,
            staged_task_incarnation=None,
            staged_owner_scope=None,
            staged_claim_machine=None,
            staged_claim_attempt_id=None,
            staged_claim_fencing_token=None,
        )

    def cleared_task_state(self) -> _ScanCursor:
        return replace(
            self.cleared_staged_plan(),
            pending_task_id=None,
            pending_task_seq=None,
            detached_page_ref=None,
            detached_page_digest=None,
        )

    def cleared_page_state(self) -> _ScanCursor:
        return replace(
            self.cleared_staged_plan(),
            resolved_page_ref=None,
            pending_task_id=None,
            pending_task_seq=None,
            pending_page_item_count=0,
            detached_page_ref=None,
            detached_page_digest=None,
        )

    def cleared_interval_state(self) -> _ScanCursor:
        return replace(
            self.cleared_staged_plan(),
            resolved_interval=None,
            manifest_verified=False,
            manifest_index_ref=None,
            manifest_index_digest=None,
            resolved_page_ref=None,
            pending_task_id=None,
            pending_task_seq=None,
            pending_page_item_count=0,
            index_stack=(),
            index_leaves_seen=0,
            index_leaf_ref=None,
            index_leaf_digest=None,
            index_leaf_start_page=0,
            index_leaf_count=0,
            detached_page_ref=None,
            detached_page_digest=None,
        )

    def bound(self, *, obligation_id: OperationId, group_name: GroupName, generation: int) -> _ScanCursor:
        return replace(
            self,
            obligation_id=obligation_id.value,
            group_name=group_name.value,
            generation=generation,
        )

    def to_dict(
        self,
        *,
        progress_scope: ProgressScope | None = None,
        mac_key: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            **self.base_position(),
            "resolved_interval": None if self.resolved_interval is None else dict(self.resolved_interval),
            "pending_task_id": self.pending_task_id,
            "pending_task_seq": self.pending_task_seq,
            "pending_page_item_count": self.pending_page_item_count,
            "manifest_verified": self.manifest_verified,
            "manifest_index_ref": self.manifest_index_ref,
            "manifest_index_digest": self.manifest_index_digest,
            "resolved_page_ref": None if self.resolved_page_ref is None else dict(self.resolved_page_ref),
            "index_stack": [dict(frame) for frame in self.index_stack],
            "index_leaves_seen": self.index_leaves_seen,
            "index_leaf_ref": self.index_leaf_ref,
            "index_leaf_digest": self.index_leaf_digest,
            "index_leaf_start_page": self.index_leaf_start_page,
            "index_leaf_count": self.index_leaf_count,
            "detached_page_ref": self.detached_page_ref,
            "detached_page_digest": self.detached_page_digest,
            "earliest_active": None if self.earliest_active is None else dict(self.earliest_active),
            "staged_task_rev": self.staged_task_rev,
            "staged_task_incarnation": self.staged_task_incarnation,
            "staged_owner_scope": self.staged_owner_scope,
            "staged_claim_machine": self.staged_claim_machine,
            "staged_claim_attempt_id": self.staged_claim_attempt_id,
            "staged_claim_fencing_token": self.staged_claim_fencing_token,
            "obligation_id": self.obligation_id,
            "group_name": self.group_name,
            "generation": self.generation,
        }
        if self.scan_baseline is not None:
            payload["scan_baseline"] = _plain_json_copy(self.scan_baseline)
        if mac_key is not None:
            payload["cursor_mac"] = _sign_cursor_dict(payload, mac_key)
        elif self.cursor_mac is not None:
            payload["cursor_mac"] = self.cursor_mac
        if progress_scope is not None:
            payload["progress_scope"] = progress_scope.value
        return payload


def _plain_json_copy(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _plain_json_copy(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_json_copy(v) for v in value]
    return value


def _build_ready_scope_header(
    scope_key: ScopeKey,
    snapshot: Any | None,
) -> Mapping[str, Any]:
    """Capture O(1) single-file header identity for ``ready:group.<name>`` (zero overflow reads)."""
    if snapshot is None:
        return MappingProxyType(
            {
                "scope_key": scope_key.value,
                "present": False,
                "scope_incarnation": None,
                "cell_incarnation": None,
                "rev": 0,
            }
        )
    return MappingProxyType(
        {
            "scope_key": scope_key.value,
            "present": True,
            "scope_incarnation": snapshot.scope_incarnation.value,
            "cell_incarnation": snapshot.cell_incarnation.value,
            "rev": int(snapshot.rev.value),
        }
    )


def _parse_ready_scope_header(raw: object) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValidationError("invalid_cursor", "cursor.scan_baseline.ready_scope_header must be a Mapping.")
    if set(raw.keys()) != _SCOPE_HEADER_KEYS:
        raise ValidationError(
            "invalid_cursor",
            f"cursor.scan_baseline.ready_scope_header must have exact keys {sorted(_SCOPE_HEADER_KEYS)}.",
        )
    raw_sk = raw["scope_key"]
    if type(raw_sk) is not str:
        raise ValidationError("invalid_cursor", "ready_scope_header.scope_key must be str.")
    sk = ScopeKey(raw_sk).value
    present = require_strict_bool(raw["present"], "ready_scope_header.present")
    rev = require_strict_int(raw["rev"], "ready_scope_header.rev", min_value=0)
    raw_si = raw["scope_incarnation"]
    raw_ci = raw["cell_incarnation"]
    if present:
        if type(raw_si) is not str or type(raw_ci) is not str or rev < 1:
            raise ValidationError("invalid_cursor", "Present ready_scope_header requires incarnations and rev >= 1.")
    elif raw_si is not None or raw_ci is not None or rev != 0:
        raise ValidationError("invalid_cursor", "Absent ready_scope_header requires null incarnations and rev == 0.")
    return MappingProxyType(
        {
            "scope_key": sk,
            "present": present,
            "scope_incarnation": raw_si,
            "cell_incarnation": raw_ci,
            "rev": rev,
        }
    )


def _build_worker_removal_scan_baseline(
    group: GroupAggregate,
    worker: GroupWorkerEntry,
    obligation_id: OperationId,
    ready_scope_key: ScopeKey,
    ready_scope_snapshot: Any | None,
) -> Mapping[str, Any]:
    """Capture fixed-size O(1) baseline evidence binding a worker-removal scan pass to Group and Ready header."""
    return MappingProxyType(
        {
            "group_rev": 0 if group.rev is None else int(group.rev.value),
            "worker_set_epoch": int(group.worker_set_epoch),
            "worker_state_epoch": int(worker.state_epoch),
            "obligation_id": obligation_id.value,
            "next_seq": int(group.next_seq),
            "completed_high_watermark": int(group.completed_high_watermark),
            "pending_submission_op_id": (
                None if group.pending_submission is None else group.pending_submission.op_id.value
            ),
            "ready_scope_header": _build_ready_scope_header(ready_scope_key, ready_scope_snapshot),
        }
    )


def _parse_scan_baseline(raw: object) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValidationError("invalid_cursor", "cursor.scan_baseline must be a Mapping or None.")
    if set(raw.keys()) != _SCAN_BASELINE_KEYS:
        raise ValidationError(
            "invalid_cursor",
            f"cursor.scan_baseline must have exact keys {sorted(_SCAN_BASELINE_KEYS)}.",
        )
    group_rev = require_strict_int(raw["group_rev"], "cursor.scan_baseline.group_rev", min_value=0)
    worker_set_epoch = require_strict_int(raw["worker_set_epoch"], "cursor.scan_baseline.worker_set_epoch", min_value=0)
    worker_state_epoch = require_strict_int(
        raw["worker_state_epoch"], "cursor.scan_baseline.worker_state_epoch", min_value=0
    )
    raw_obl = raw["obligation_id"]
    if type(raw_obl) is not str:
        raise ValidationError("invalid_cursor", "cursor.scan_baseline.obligation_id must be str.")
    obl_id = OperationId(raw_obl).value
    next_seq = require_strict_int(raw["next_seq"], "cursor.scan_baseline.next_seq", min_value=1)
    completed_hwm = require_strict_int(
        raw["completed_high_watermark"], "cursor.scan_baseline.completed_high_watermark", min_value=0
    )
    raw_pending = raw["pending_submission_op_id"]
    if raw_pending is not None:
        if type(raw_pending) is not str:
            raise ValidationError(
                "invalid_cursor", "cursor.scan_baseline.pending_submission_op_id must be str or None."
            )
        pending_op_id: str | None = OperationId(raw_pending).value
    else:
        pending_op_id = None
    header = _parse_ready_scope_header(raw["ready_scope_header"])
    return MappingProxyType(
        {
            "group_rev": group_rev,
            "worker_set_epoch": worker_set_epoch,
            "worker_state_epoch": worker_state_epoch,
            "obligation_id": obl_id,
            "next_seq": next_seq,
            "completed_high_watermark": completed_hwm,
            "pending_submission_op_id": pending_op_id,
            "ready_scope_header": header,
        }
    )


def _baseline_matches_group(
    baseline: Mapping[str, Any],
    group: GroupAggregate,
    worker: GroupWorkerEntry,
    obligation_id: OperationId,
) -> bool:
    """Return True iff authoritative Group & worker boundary fields still match ``baseline``."""
    pending_op_id = None if group.pending_submission is None else group.pending_submission.op_id.value
    group_rev = 0 if group.rev is None else int(group.rev.value)
    return (
        baseline.get("group_rev") == group_rev
        and baseline.get("worker_set_epoch") == group.worker_set_epoch
        and baseline.get("worker_state_epoch") == worker.state_epoch
        and baseline.get("obligation_id") == obligation_id.value
        and baseline.get("next_seq") == group.next_seq
        and baseline.get("completed_high_watermark") == group.completed_high_watermark
        and baseline.get("pending_submission_op_id") == pending_op_id
    )


def _sign_cursor_dict(doc: Mapping[str, Any], mac_key: str) -> str:
    body = {k: v for k, v in doc.items() if k not in {"cursor_mac", "progress_scope"}}
    return hmac.new(
        bytes.fromhex(mac_key),
        storage_mod.canonical_json_bytes(body, record_type="cursor_mac_body"),
        hashlib.sha256,
    ).hexdigest()


def _parse_base_position(cursor: Mapping[str, Any], *, prefix: str = "cursor") -> dict[str, Any]:
    source = cursor.get("interval_source", "hot")
    if type(source) is not str or source not in _VALID_INTERVAL_SOURCES:
        raise ValidationError("invalid_cursor", f"{prefix}.interval_source must be 'hot' or 'cold', got {source!r}.")
    page_ref = cursor.get("interval_page_ref")
    if page_ref is not None and type(page_ref) is not str:
        raise ValidationError("invalid_cursor", f"{prefix}.interval_page_ref must be str or None.")
    page_digest = cursor.get("interval_page_digest")
    if page_digest is not None:
        page_digest = Digest(page_digest).value
    if source == "cold" and page_ref is None:
        raise ValidationError("invalid_cursor", f"{prefix}.interval_source='cold' requires interval_page_ref.")
    interval_index = require_strict_int(cursor.get("interval_index", 0), f"{prefix}.interval_index", min_value=0)
    interval_op_id = cursor.get("interval_op_id")
    if interval_op_id is not None and type(interval_op_id) is not str:
        raise ValidationError("invalid_cursor", f"{prefix}.interval_op_id must be str or None.")
    page_index = require_strict_int(cursor.get("page_index", 0), f"{prefix}.page_index", min_value=0)
    item_index = require_strict_int(cursor.get("item_index", 0), f"{prefix}.item_index", min_value=0)
    return {
        "interval_source": source,
        "interval_page_ref": page_ref,
        "interval_page_digest": page_digest,
        "interval_index": interval_index,
        "interval_op_id": interval_op_id,
        "page_index": page_index,
        "item_index": item_index,
    }


def _parse_scan_cursor(cursor: Mapping[str, Any]) -> _ScanCursor:
    base = _parse_base_position(cursor)
    raw_res_iv = cursor.get("resolved_interval")
    resolved_interval: Mapping[str, Any] | None = None
    if raw_res_iv is not None:
        if not isinstance(raw_res_iv, Mapping):
            raise ValidationError("invalid_cursor", "cursor.resolved_interval must be a Mapping or None.")
        resolved_interval = _freeze_json(raw_res_iv, "cursor.resolved_interval")
    pending_task_id = cursor.get("pending_task_id")
    if pending_task_id is not None:
        pending_task_id = TaskId(pending_task_id).value
    pending_task_seq = cursor.get("pending_task_seq")
    if pending_task_seq is not None:
        pending_task_seq = require_strict_int(pending_task_seq, "cursor.pending_task_seq", min_value=1)
    pending_page_item_count = require_strict_int(
        cursor.get("pending_page_item_count", 0), "cursor.pending_page_item_count", min_value=0
    )
    manifest_verified = require_strict_bool(cursor.get("manifest_verified", False), "cursor.manifest_verified")
    manifest_index_ref = cursor.get("manifest_index_ref")
    if manifest_index_ref is not None and type(manifest_index_ref) is not str:
        raise ValidationError("invalid_cursor", "cursor.manifest_index_ref must be str or None.")
    manifest_index_digest = cursor.get("manifest_index_digest")
    if manifest_index_digest is not None:
        manifest_index_digest = Digest(manifest_index_digest).value
    raw_resolved = cursor.get("resolved_page_ref")
    resolved_page_ref: Mapping[str, Any] | None = None
    if raw_resolved is not None:
        validated_ref = SubmissionPageRef.from_dict(raw_resolved)
        resolved_page_ref = MappingProxyType(validated_ref.to_dict())
    raw_stack = cursor.get("index_stack", ())
    if isinstance(raw_stack, (str, bytes, bytearray)) or not isinstance(raw_stack, (list, tuple)):
        raise ValidationError("invalid_cursor", "cursor.index_stack must be a sequence.")
    index_stack = tuple(_freeze_json(frame, "cursor.index_stack") for frame in raw_stack)
    index_leaves_seen = require_strict_int(cursor.get("index_leaves_seen", 0), "cursor.index_leaves_seen", min_value=0)
    index_leaf_ref = cursor.get("index_leaf_ref")
    if index_leaf_ref is not None and type(index_leaf_ref) is not str:
        raise ValidationError("invalid_cursor", "cursor.index_leaf_ref must be str or None.")
    index_leaf_digest = cursor.get("index_leaf_digest")
    if index_leaf_digest is not None:
        index_leaf_digest = Digest(index_leaf_digest).value
    index_leaf_start_page = require_strict_int(
        cursor.get("index_leaf_start_page", 0), "cursor.index_leaf_start_page", min_value=0
    )
    index_leaf_count = require_strict_int(cursor.get("index_leaf_count", 0), "cursor.index_leaf_count", min_value=0)
    detached_page_ref = cursor.get("detached_page_ref")
    if detached_page_ref is not None and type(detached_page_ref) is not str:
        raise ValidationError("invalid_cursor", "cursor.detached_page_ref must be str or None.")
    detached_page_digest = cursor.get("detached_page_digest")
    if detached_page_digest is not None:
        detached_page_digest = Digest(detached_page_digest).value
    raw_earliest = cursor.get("earliest_active")
    earliest_active: Mapping[str, Any] | None = None
    if raw_earliest is not None:
        if not isinstance(raw_earliest, Mapping):
            raise ValidationError("invalid_cursor", "cursor.earliest_active must be a Mapping or None.")
        earliest_active = MappingProxyType(_parse_base_position(raw_earliest, prefix="cursor.earliest_active"))
    staged_task_rev = cursor.get("staged_task_rev")
    if staged_task_rev is not None:
        staged_task_rev = require_strict_int(staged_task_rev, "cursor.staged_task_rev", min_value=1)
    staged_task_incarnation = cursor.get("staged_task_incarnation")
    if staged_task_incarnation is not None and type(staged_task_incarnation) is not str:
        raise ValidationError("invalid_cursor", "cursor.staged_task_incarnation must be str or None.")
    staged_owner_scope = cursor.get("staged_owner_scope")
    if staged_owner_scope is not None and type(staged_owner_scope) is not str:
        raise ValidationError("invalid_cursor", "cursor.staged_owner_scope must be str or None.")
    staged_claim_machine = cursor.get("staged_claim_machine")
    if staged_claim_machine is not None:
        staged_claim_machine = MachineName(staged_claim_machine).value
    staged_claim_attempt_id = cursor.get("staged_claim_attempt_id")
    if staged_claim_attempt_id is not None:
        staged_claim_attempt_id = AttemptId.parse(staged_claim_attempt_id).value
    staged_claim_fencing_token = cursor.get("staged_claim_fencing_token")
    if staged_claim_fencing_token is not None:
        staged_claim_fencing_token = require_strict_int(
            staged_claim_fencing_token, "cursor.staged_claim_fencing_token", min_value=1
        )
    obligation_id = cursor.get("obligation_id")
    if obligation_id is not None and type(obligation_id) is not str:
        raise ValidationError("invalid_cursor", "cursor.obligation_id must be str or None.")
    group_name = cursor.get("group_name")
    if group_name is not None and type(group_name) is not str:
        raise ValidationError("invalid_cursor", "cursor.group_name must be str or None.")
    generation = cursor.get("generation")
    if generation is not None:
        generation = require_strict_int(generation, "cursor.generation", min_value=0)
    raw_baseline = cursor.get("scan_baseline")
    scan_baseline: Mapping[str, Any] | None = None
    if raw_baseline is not None:
        scan_baseline = _parse_scan_baseline(raw_baseline)
    cursor_mac = cursor.get("cursor_mac")
    if cursor_mac is not None and type(cursor_mac) is not str:
        raise ValidationError("invalid_cursor", "cursor.cursor_mac must be str or None.")
    return _ScanCursor(
        **base,
        resolved_interval=resolved_interval,
        pending_task_id=pending_task_id,
        pending_task_seq=pending_task_seq,
        pending_page_item_count=pending_page_item_count,
        manifest_verified=manifest_verified,
        manifest_index_ref=manifest_index_ref,
        manifest_index_digest=manifest_index_digest,
        resolved_page_ref=resolved_page_ref,
        index_stack=index_stack,
        index_leaves_seen=index_leaves_seen,
        index_leaf_ref=index_leaf_ref,
        index_leaf_digest=index_leaf_digest,
        index_leaf_start_page=index_leaf_start_page,
        index_leaf_count=index_leaf_count,
        detached_page_ref=detached_page_ref,
        detached_page_digest=detached_page_digest,
        earliest_active=earliest_active,
        staged_task_rev=staged_task_rev,
        staged_task_incarnation=staged_task_incarnation,
        staged_owner_scope=staged_owner_scope,
        staged_claim_machine=staged_claim_machine,
        staged_claim_attempt_id=staged_claim_attempt_id,
        staged_claim_fencing_token=staged_claim_fencing_token,
        obligation_id=obligation_id,
        group_name=group_name,
        generation=generation,
        scan_baseline=scan_baseline,
        cursor_mac=cursor_mac,
    )


def _cursor_semantic_digest(cursor: _ScanCursor) -> str:
    doc = cursor.to_dict()
    doc.pop("progress_scope", None)
    doc.pop("cursor_mac", None)
    return storage_mod.canonical_json_digest(doc)


def _is_initial_cursor(cursor: _ScanCursor) -> bool:
    default = _ScanCursor(
        obligation_id=cursor.obligation_id,
        group_name=cursor.group_name,
        generation=cursor.generation,
    )
    return _cursor_semantic_digest(cursor) == _cursor_semantic_digest(default)


def _noop_stale_result(
    cursor: _ScanCursor,
    *,
    reason: ProjectReasonCode = ProjectReasonCode.OBLIGATION_CONFLICT,
) -> ObligationBusinessStepResult:
    return ObligationBusinessStepResult(
        status="noop_stale",
        next_phase="done",
        next_cursor=cursor.to_dict(progress_scope=ProgressScope.NONE),
        reason=project_reason(reason),
    )


@dataclass(slots=True)
class _ScanStepState:
    cur: _ScanCursor
    processed: int = 0
    cursor_advanced: bool = False


def _make_step_yield_result(
    cursor: _ScanCursor,
    *,
    next_phase: Literal["scan_intervals", "drain_worker"],
    made_progress: bool,
    mac_key: str,
    wait_scope: WaitScope | None,
    reason: ProjectReasonCode | None = None,
) -> ObligationBusinessStepResult:
    return ObligationBusinessStepResult(
        status="progressed" if made_progress else "waiting",
        next_phase=next_phase,
        next_cursor=cursor.to_dict(
            progress_scope=ProgressScope.SHARED if made_progress else ProgressScope.NONE,
            mac_key=mac_key,
        ),
        wait_scope=None if made_progress else wait_scope,
        idle_blocking=True,
        reason=None if reason is None else project_reason(reason),
    )


def _validate_obligation_intent_doc(
    raw: object,
    *,
    path: Path,
) -> tuple[str, str, str, str | None, bool, str]:
    """Strictly validate an immutable ``obligations/intents/<id>.json`` payload."""
    try:
        validated = storage_mod.require_mapping_exact_keys(
            raw,
            _OBLIGATION_INTENT_KEYS,
            record_type="obligation_ownership_intent",
        )
    except storage_mod.StrictJsonError as exc:
        raise FailClosedError(
            "corrupt_obligation_intent",
            f"Malformed obligation ownership intent at {path}: {exc}",
            reason=project_reason(ProjectReasonCode.INVARIANT_VIOLATION),
        ) from exc
    if validated["kind"] != _OBLIGATION_INTENT_KIND or validated["schema_format"] != FORMAT_VERSION:
        _fail("corrupt_obligation_intent", f"Corrupt obligation ownership intent at {path}.")
    raw_obl_id = validated["obligation_id"]
    raw_kind = validated["obligation_kind"]
    raw_group = validated["group_name"]
    raw_machine = validated["machine_name"]
    term = validated["terminate_running"]
    hmac_key = validated["cursor_hmac_key"]
    raw_created_at = validated["created_at"]
    if type(raw_created_at) is not str or not is_valid_utc_timestamp(raw_created_at):
        _fail("corrupt_obligation_intent", f"Invalid created_at in obligation intent at {path}.")
    if type(raw_obl_id) is not str:
        _fail("corrupt_obligation_intent", f"Invalid obligation_id in obligation intent at {path}.")
    if type(raw_kind) is not str or raw_kind not in _VALID_INTENT_OBLIGATION_KINDS:
        _fail("corrupt_obligation_intent", f"Invalid obligation_kind in obligation intent at {path}.")
    if type(raw_group) is not str:
        _fail("corrupt_obligation_intent", f"Invalid group_name in obligation intent at {path}.")
    try:
        OperationId(raw_obl_id)
        GroupName(raw_group)
        if raw_kind == "worker_remove":
            if type(raw_machine) is not str:
                _fail("corrupt_obligation_intent", f"Missing machine_name in worker_remove intent at {path}.")
            MachineName(raw_machine)
        elif raw_machine is not None:
            _fail("corrupt_obligation_intent", f"Unexpected machine_name in group_cancel intent at {path}.")
    except ValidationError as exc:
        raise FailClosedError(
            "corrupt_obligation_intent",
            f"Malformed identifier in obligation intent at {path}: {exc}",
            reason=project_reason(ProjectReasonCode.INVARIANT_VIOLATION),
        ) from exc
    if type(term) is not bool:
        _fail("corrupt_obligation_intent", f"Obligation intent terminate_running must be bool at {path}.")
    if type(hmac_key) is not str or len(hmac_key) != 64:
        _fail("corrupt_obligation_intent", f"Invalid cursor_hmac_key in obligation intent at {path}.")
    try:
        bytes.fromhex(hmac_key)
    except ValueError as exc:
        raise FailClosedError(
            "corrupt_obligation_intent",
            f"Non-hex cursor_hmac_key in obligation intent at {path}: {exc}",
            reason=project_reason(ProjectReasonCode.INVARIANT_VIOLATION),
        ) from exc
    return raw_obl_id, raw_kind, raw_group, raw_machine, term, hmac_key


def _interval_to_cached_dict(
    interval: GroupMemberInterval,
    *,
    prev_cold_ref: str | None,
    prev_cold_digest: str | None,
    page_interval_count: int,
) -> Mapping[str, Any]:
    return MappingProxyType(
        {
            "op_id": interval.op_id.value,
            "seq_start": interval.seq_start,
            "seq_end": interval.seq_end,
            "page_count": interval.page_count,
            "plan_root_digest": interval.plan_root_digest.value,
            "prev_cold_ref": prev_cold_ref,
            "prev_cold_digest": prev_cold_digest,
            "page_interval_count": page_interval_count,
        }
    )


def _interval_from_cached_dict(cached: Mapping[str, Any]) -> tuple[GroupMemberInterval, str | None, str | None, int]:
    interval = GroupMemberInterval(
        seq_start=cached["seq_start"],
        seq_end=cached["seq_end"],
        op_id=OperationId(cached["op_id"]),
        page_count=cached["page_count"],
        plan_root_digest=Digest(cached["plan_root_digest"]),
    )
    prev_ref = cached.get("prev_cold_ref")
    prev_dig = cached.get("prev_cold_digest")
    page_iv_count = require_strict_int(
        cached["page_interval_count"], "resolved_interval.page_interval_count", min_value=1
    )
    return interval, prev_ref, prev_dig, page_iv_count


# ---------------------------------------------------------------------------
# Public obligation request and result records (re-exported by group_control)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GroupCancelStarted:
    """Result returned after opening a cancellation barrier and enqueuing ``group_cancel``."""

    group_name: GroupName
    obligation_id: OperationId
    high_watermark: int
    terminate_running: bool
    group: GroupAggregate
    tx_id: TxId
    replayed: bool = False

    def __post_init__(self) -> None:
        _require_type("group_name", self.group_name, GroupName)
        _require_type("obligation_id", self.obligation_id, OperationId)
        require_strict_int(self.high_watermark, "high_watermark", min_value=0)
        require_strict_bool(self.terminate_running, "terminate_running")
        _require_type("group", self.group, GroupAggregate)
        _require_type("tx_id", self.tx_id, TxId)
        require_strict_bool(self.replayed, "replayed")


@dataclass(frozen=True, slots=True)
class GroupCancelStepRequest:
    """Phase-2 request advancing a ``group_cancel`` obligation across ``member_intervals``."""

    group_name: GroupName
    obligation_id: OperationId
    cursor: Mapping[str, Any] = field(default_factory=_empty_mapping)
    tx_id: TxId | None = None
    updated_at: datetime | str | None = None

    def __post_init__(self) -> None:
        _require_type("group_name", self.group_name, GroupName)
        _require_type("obligation_id", self.obligation_id, OperationId)
        if not isinstance(self.cursor, Mapping):
            raise ValidationError("invalid_cursor", "cursor must be a Mapping.")
        object.__setattr__(self, "cursor", _freeze_json(self.cursor, "cursor"))
        _parse_scan_cursor(self.cursor)
        _require_type("tx_id", self.tx_id, TxId, optional=True)
        if self.updated_at is not None:
            object.__setattr__(self, "updated_at", _normalize_utc(self.updated_at))


@dataclass(frozen=True, slots=True)
class WorkerRemovalStarted:
    """Result returned after transitioning a worker to ``draining`` and enqueuing ``worker_remove``."""

    group_name: GroupName
    machine_name: MachineName
    obligation_id: OperationId
    expected_worker_state_epoch: int
    terminate_running: bool
    group: GroupAggregate
    tx_id: TxId
    replayed: bool = False

    def __post_init__(self) -> None:
        _require_type("group_name", self.group_name, GroupName)
        _require_type("machine_name", self.machine_name, MachineName)
        _require_type("obligation_id", self.obligation_id, OperationId)
        require_strict_int(self.expected_worker_state_epoch, "expected_worker_state_epoch", min_value=0)
        require_strict_bool(self.terminate_running, "terminate_running")
        _require_type("group", self.group, GroupAggregate)
        _require_type("tx_id", self.tx_id, TxId)
        require_strict_bool(self.replayed, "replayed")


@dataclass(frozen=True, slots=True)
class WorkerRemovalStepRequest:
    """Phase-2 request advancing a ``worker_remove`` obligation under epoch guards."""

    group_name: GroupName
    machine_name: MachineName
    obligation_id: OperationId
    expected_worker_state_epoch: int
    terminate_running: bool = False
    cursor: Mapping[str, Any] = field(default_factory=_empty_mapping)
    tx_id: TxId | None = None
    updated_at: datetime | str | None = None

    def __post_init__(self) -> None:
        _require_type("group_name", self.group_name, GroupName)
        _require_type("machine_name", self.machine_name, MachineName)
        _require_type("obligation_id", self.obligation_id, OperationId)
        require_strict_int(self.expected_worker_state_epoch, "expected_worker_state_epoch", min_value=0)
        require_strict_bool(self.terminate_running, "terminate_running")
        if not isinstance(self.cursor, Mapping):
            raise ValidationError("invalid_cursor", "cursor must be a Mapping.")
        object.__setattr__(self, "cursor", _freeze_json(self.cursor, "cursor"))
        _parse_scan_cursor(self.cursor)
        _require_type("tx_id", self.tx_id, TxId, optional=True)
        if self.updated_at is not None:
            object.__setattr__(self, "updated_at", _normalize_utc(self.updated_at))
