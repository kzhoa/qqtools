"""Transactional runtime, intent ownership store, cursor binding, and Group CAS helpers.

Tier 3D-1 module: disjoint sibling of ``_group_control_scan.py`` (zero imports between them).
Declares zero lock ranks and is never imported by Tier 0-3C modules.
"""

from __future__ import annotations

import hmac
import secrets
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from .. import storage as storage_mod
from ..kernel import (
    ConflictError,
    Digest,
    FailClosedError,
    Generation,
    GroupName,
    MachineName,
    OperationId,
    ProjectId,
    TxId,
    TxSubjectKind,
    VerifiedActor,
    require_strict_int,
)
from ._group_control_types import (
    _MAX_CAS_RETRIES,
    _OBLIGATION_INTENT_KIND,
    _OBLIGATION_INTENT_MAX_BYTES,
    _cursor_semantic_digest,
    _ensure_tx_error,
    _fail,
    _group_copy_kwargs,
    _group_scope_key,
    _hash_tx_id,
    _interval_from_cached_dict,
    _is_initial_cursor,
    _parse_scan_cursor,
    _ScanCursor,
    _sign_cursor_dict,
    _validate_obligation_intent_doc,
)
from .events import DomainEvent, GroupUpdatedEvent, ProjectReasonCode, project_reason
from .execution_lifecycle import ExecutionLifecycleService
from .format import FORMAT_VERSION
from .group_cell import GroupAggregate, GroupCellStore
from .layout import OBLIGATION_ITEM_MAX_BYTES, ProjectLayout
from .locks import LockSpec, ProjectLockManager
from .obligations import ObligationRecord, ObligationStore
from .scope_fence import ScopeFenceStore, ScopeTouch
from .submission import SubmissionService
from .submission_pages import SubmissionPagesStore
from .task_cell import TaskCellStore
from .tx import ProjectTx, TxCommitResult


@dataclass(frozen=True, slots=True)
class _GroupControlDeps:
    """Single shared set of injected stores and locks for Tier 3D group control."""

    layout: ProjectLayout
    project_id: ProjectId
    storage: storage_mod.DurableStore
    locks: ProjectLockManager
    scope_fences: ScopeFenceStore
    groups: GroupCellStore
    tasks: TaskCellStore
    obligations: ObligationStore
    pages: SubmissionPagesStore
    tx: ProjectTx
    submission: SubmissionService
    lifecycle: ExecutionLifecycleService


class _GroupControlRuntime:
    """Obligation intent store, lock-free/retired reads, cursor binding, and Group CAS runtime."""

    def __init__(self, deps: _GroupControlDeps) -> None:
        self.deps = deps

    # --- Lock-free authoritative ObligationRecord read (preserves zero-Rank-70 on no-ops) ---

    def read_obligation_record_lock_free(self, obligation_id: OperationId) -> ObligationRecord | None:
        staging = storage_mod.StagingArea(self.deps.layout.tmp_dir, "project", "group-control-obl-read")
        cell = storage_mod.VersionedCasCell(
            self.deps.layout.obligation_item_dir(obligation_id),
            staging,
            max_bytes=OBLIGATION_ITEM_MAX_BYTES,
        )
        res = cell.read_latest(ensure_durable=True)
        if isinstance(res, storage_mod.CellReadEmpty):
            return None
        if isinstance(res, storage_mod.CellReadIndeterminate):
            _ensure_tx_error("obligation_item_indeterminate", res.reason)
        return ObligationRecord.from_cell_snapshot(res.snapshot)

    def bind_and_validate_cursor(
        self,
        raw_cursor: Mapping[str, Any],
        *,
        obligation_id: OperationId,
        group_name: GroupName,
        expected_generation: int,
        group: GroupAggregate,
        obl_rec: ObligationRecord | None,
        mac_key: str | None,
    ) -> _ScanCursor:
        """Bind caller cursor strictly to HMAC-authenticated ``ObligationRecord.cursor`` and group generation."""
        parsed = _parse_scan_cursor(raw_cursor)
        auth_cursor: _ScanCursor | None = None
        if obl_rec is not None and obl_rec.cursor:
            auth_cursor = _parse_scan_cursor(obl_rec.cursor)
            # Require complete identity bindings on any non-empty persisted cursor.
            if auth_cursor.obligation_id is None or auth_cursor.group_name is None or auth_cursor.generation is None:
                raise ConflictError(
                    "cursor_binding_incomplete",
                    "Persisted ObligationRecord cursor is missing required binding fields.",
                    reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
                )
            if (
                auth_cursor.obligation_id != obligation_id.value
                or auth_cursor.group_name != group_name.value
                or auth_cursor.generation != expected_generation
            ):
                raise ConflictError(
                    "cursor_generation_mismatch",
                    "Authoritative ObligationRecord cursor binding disagrees with request.",
                )
            # Require HMAC-SHA256 authenticity check on any non-empty persisted cursor.
            if mac_key is None or auth_cursor.cursor_mac is None:
                raise ConflictError(
                    "invalid_cursor_mac",
                    "Persisted ObligationRecord cursor is missing required authenticity MAC.",
                    reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
                )
            expected_mac = _sign_cursor_dict(auth_cursor.to_dict(), mac_key)
            if not hmac.compare_digest(auth_cursor.cursor_mac, expected_mac):
                raise ConflictError(
                    "invalid_cursor_mac",
                    "Persisted ObligationRecord cursor failed HMAC authenticity verification.",
                    reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
                )

        if not raw_cursor:
            chosen = auth_cursor if (auth_cursor is not None and not _is_initial_cursor(auth_cursor)) else _ScanCursor()
        else:
            if parsed.obligation_id is not None and parsed.obligation_id != obligation_id.value:
                raise ConflictError(
                    "cursor_generation_mismatch",
                    f"Cursor obligation_id {parsed.obligation_id!r} != {obligation_id.value!r}.",
                )
            if parsed.group_name is not None and parsed.group_name != group_name.value:
                raise ConflictError(
                    "cursor_generation_mismatch",
                    f"Cursor group_name {parsed.group_name!r} != {group_name.value!r}.",
                )
            if parsed.generation is not None and parsed.generation != expected_generation:
                raise ConflictError(
                    "cursor_generation_mismatch",
                    f"Cursor generation {parsed.generation} != expected {expected_generation}.",
                )
            if auth_cursor is None or _is_initial_cursor(auth_cursor):
                if not _is_initial_cursor(parsed):
                    raise ConflictError(
                        "stale_or_mismatched_cursor",
                        "Non-initial cursor rejected against initial/absent ObligationRecord cursor.",
                        reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
                    )
                chosen = _ScanCursor()
            else:
                if parsed.obligation_id is None or parsed.group_name is None or parsed.generation is None:
                    raise ConflictError(
                        "cursor_binding_incomplete",
                        "Caller cursor is missing required binding fields.",
                        reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
                    )
                if _cursor_semantic_digest(parsed) != _cursor_semantic_digest(auth_cursor):
                    raise ConflictError(
                        "stale_or_mismatched_cursor",
                        "Caller cursor does not match authoritative ObligationRecord cursor.",
                        reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
                    )
                chosen = auth_cursor

        if not _is_initial_cursor(chosen):
            if chosen.resolved_interval is not None:
                cached_iv, _, _, _ = _interval_from_cached_dict(chosen.resolved_interval)
                if chosen.interval_op_id is not None and chosen.interval_op_id != cached_iv.op_id.value:
                    raise ConflictError(
                        "invalid_cursor_position",
                        "Persisted cursor interval_op_id disagrees with resolved_interval.",
                    )
            if chosen.resolved_page_ref is not None:
                ref_page_idx = chosen.resolved_page_ref.get("page_index")
                if ref_page_idx != chosen.page_index:
                    raise ConflictError(
                        "invalid_cursor_position",
                        f"Persisted resolved_page_ref.page_index {ref_page_idx!r} != {chosen.page_index}.",
                    )

        # Defensive position bounds validation (never skip hot intervals and complete!).
        if chosen.interval_source == "hot":
            hot_len = len(group.member_intervals_hot)
            if chosen.interval_index > hot_len:
                raise ConflictError(
                    "invalid_cursor_position",
                    f"Hot interval_index {chosen.interval_index} exceeds hot length {hot_len}.",
                )
            if chosen.interval_index == hot_len and hot_len > 0 and chosen.interval_op_id is None:
                raise ConflictError(
                    "invalid_cursor_position",
                    f"Hot interval_index {chosen.interval_index} lacks interval_op_id at boundary.",
                )
            if chosen.interval_op_id is not None:
                if chosen.interval_index < hot_len and (
                    group.member_intervals_hot[chosen.interval_index].op_id.value == chosen.interval_op_id
                ):
                    return chosen.bound(
                        obligation_id=obligation_id, group_name=group_name, generation=expected_generation
                    )
                # Hot tuple shifted (e.g. spilled into cold); restart cleanly from hot index 0.
                return _ScanCursor(earliest_active=chosen.earliest_active).bound(
                    obligation_id=obligation_id, group_name=group_name, generation=expected_generation
                )
        return chosen.bound(obligation_id=obligation_id, group_name=group_name, generation=expected_generation)

    # --- Durable replay / intent / pending-submission helpers ---

    def read_retired_obligation(
        self,
        obligation_id: OperationId,
        *,
        generation: Generation | int = 1,
    ) -> Mapping[str, Any] | None:
        gen_val = (
            generation.value
            if isinstance(generation, Generation)
            else require_strict_int(generation, "generation", min_value=1)
        )
        path = self.deps.layout.obligation_retired_dir / f"{obligation_id.value}.{gen_val}.json"
        try:
            raw = self.deps.storage.read_json_limited(
                path,
                max_bytes=OBLIGATION_ITEM_MAX_BYTES,
                record_type="obligation_retired",
            )
        except FileNotFoundError:
            return None
        if (
            raw.get("obligation_id") != obligation_id.value
            or type(raw.get("generation")) is not int
            or raw.get("generation") != gen_val
        ):
            _fail(
                "corrupt_obligation_retired",
                f"Retired obligation record at {path} disagrees with ({obligation_id.value!r}, gen={gen_val}).",
            )
        return raw

    def obligation_intent_path(self, obligation_id: OperationId) -> Path:
        return self.deps.layout.obligations_dir / "intents" / f"{obligation_id.value}.json"

    def read_obligation_intent(
        self,
        obligation_id: OperationId,
        *,
        ensure_durable: bool = False,
    ) -> tuple[str, str, str, str | None, bool, str] | None:
        path = self.obligation_intent_path(obligation_id)
        try:
            raw = self.deps.storage.read_json_limited(
                path,
                max_bytes=_OBLIGATION_INTENT_MAX_BYTES,
                record_type="obligation_ownership_intent",
            )
        except FileNotFoundError:
            return None
        except (storage_mod.StrictJsonError, storage_mod.RecordSizeError) as exc:
            raise FailClosedError(
                "corrupt_obligation_intent",
                f"Malformed obligation ownership intent at {path}: {exc}",
                reason=project_reason(ProjectReasonCode.INVARIANT_VIOLATION),
            ) from exc
        parsed = _validate_obligation_intent_doc(raw, path=path)
        if parsed[0] != obligation_id.value:
            _fail(
                "corrupt_obligation_intent",
                f"Obligation intent id {parsed[0]!r} does not match path id {obligation_id.value!r} at {path}.",
            )
        if ensure_durable:
            self.deps.storage.ensure_file_and_parent_durable(path, max_bytes=_OBLIGATION_INTENT_MAX_BYTES)
        return parsed

    def require_obligation_intent(
        self,
        obligation_id: OperationId,
        *,
        obligation_kind: Literal["group_cancel", "worker_remove"],
        group_name: GroupName,
        machine_name: MachineName | None,
        ensure_durable: bool = False,
    ) -> tuple[bool, str]:
        parsed = self.read_obligation_intent(obligation_id, ensure_durable=ensure_durable)
        if parsed is None:
            _fail(
                "missing_obligation_intent",
                f"Missing authoritative ownership intent for active obligation {obligation_id.value!r}.",
                ProjectReasonCode.INVARIANT_VIOLATION,
            )
        _, raw_kind, raw_group, raw_machine, auth_terminate, hmac_key = parsed
        expected_machine = None if machine_name is None else machine_name.value
        if raw_kind != obligation_kind or raw_group != group_name.value or raw_machine != expected_machine:
            _fail(
                "corrupt_obligation_intent",
                f"Obligation intent mismatch for {obligation_id.value!r}: "
                f"got ({raw_kind!r}, group={raw_group!r}, machine={raw_machine!r}), "
                f"expected ({obligation_kind!r}, group={group_name.value!r}, machine={expected_machine!r}).",
            )
        return auth_terminate, hmac_key

    def read_obligation_hmac_key(self, obligation_id: OperationId) -> str | None:
        parsed = self.read_obligation_intent(obligation_id)
        return None if parsed is None else parsed[5]

    def claim_obligation_intent(
        self,
        obligation_id: OperationId,
        *,
        obligation_kind: Literal["group_cancel", "worker_remove"],
        group_name: GroupName,
        machine_name: MachineName | None,
        terminate_running: bool,
        created_at: str,
        fence: storage_mod.MutationFence | None,
    ) -> str:
        """Atomically claim project-wide unique ownership of ``obligation_id`` and return its ``cursor_hmac_key``."""
        intents_dir = self.deps.layout.obligations_dir / "intents"
        path = self.obligation_intent_path(obligation_id)
        expected_machine = None if machine_name is None else machine_name.value
        hmac_key = secrets.token_hex(32)
        doc = {
            "schema_format": FORMAT_VERSION,
            "kind": _OBLIGATION_INTENT_KIND,
            "obligation_id": obligation_id.value,
            "obligation_kind": obligation_kind,
            "group_name": group_name.value,
            "machine_name": expected_machine,
            "terminate_running": terminate_running,
            "cursor_hmac_key": hmac_key,
            "created_at": created_at,
        }
        with storage_mod.fenced_mutations(fence):
            self.deps.storage.ensure_directory(intents_dir, mode=0o755)
            staging = storage_mod.StagingArea(self.deps.layout.tmp_dir, "project", "group-control-obl-intent")
            staging_dir = staging.generation_dir()
            self.deps.storage.ensure_directory(staging_dir, mode=0o755)
            try:
                self.deps.storage.create_if_absent_json(
                    path,
                    doc,
                    max_bytes=_OBLIGATION_INTENT_MAX_BYTES,
                    staging_dir=staging_dir,
                )
            except storage_mod.AlreadyExistsError:
                try:
                    raw = self.deps.storage.read_json_limited(
                        path,
                        max_bytes=_OBLIGATION_INTENT_MAX_BYTES,
                        record_type="obligation_ownership_intent",
                    )
                except (storage_mod.StrictJsonError, storage_mod.RecordSizeError) as exc:
                    raise FailClosedError(
                        "corrupt_obligation_intent",
                        f"Malformed obligation ownership intent at {path}: {exc}",
                        reason=project_reason(ProjectReasonCode.INVARIANT_VIOLATION),
                    ) from exc
                raw_obl_id, raw_kind, raw_group, raw_machine, raw_term, stored_key = _validate_obligation_intent_doc(
                    raw, path=path
                )
                if (
                    raw_obl_id != obligation_id.value
                    or raw_kind != obligation_kind
                    or raw_group != group_name.value
                    or raw_machine != expected_machine
                    or raw_term is not terminate_running
                ):
                    raise ConflictError(
                        "obligation_id_conflict",
                        f"Obligation id {obligation_id.value!r} is already claimed by "
                        f"({raw_kind!r}, group={raw_group!r}, machine={raw_machine!r}).",
                        reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
                    )
                self.deps.storage.ensure_file_and_parent_durable(path, max_bytes=_OBLIGATION_INTENT_MAX_BYTES)
                return stored_key
            self.deps.storage.ensure_file_and_parent_durable(path, max_bytes=_OBLIGATION_INTENT_MAX_BYTES)
        return hmac_key

    def escalate_obligation_intent_terminate(
        self,
        obligation_id: OperationId,
        *,
        group_name: GroupName,
        machine_name: MachineName,
        fence: storage_mod.MutationFence | None = None,
    ) -> tuple[bool, str]:
        """Monotonically escalate ``terminate_running`` from ``False`` to ``True`` while keeping ``cursor_hmac_key``."""
        path = self.obligation_intent_path(obligation_id)
        with storage_mod.fenced_mutations(fence):
            try:
                raw = self.deps.storage.read_json_limited(
                    path,
                    max_bytes=_OBLIGATION_INTENT_MAX_BYTES,
                    record_type="obligation_ownership_intent",
                )
            except FileNotFoundError:
                _fail(
                    "missing_obligation_intent",
                    f"Missing authoritative ownership intent for active obligation {obligation_id.value!r}.",
                    ProjectReasonCode.INVARIANT_VIOLATION,
                )
            except (storage_mod.StrictJsonError, storage_mod.RecordSizeError) as exc:
                raise FailClosedError(
                    "corrupt_obligation_intent",
                    f"Malformed obligation ownership intent at {path}: {exc}",
                    reason=project_reason(ProjectReasonCode.INVARIANT_VIOLATION),
                ) from exc
            raw_obl_id, raw_kind, raw_group, raw_machine, raw_term, stored_key = _validate_obligation_intent_doc(
                raw, path=path
            )
            if (
                raw_obl_id != obligation_id.value
                or raw_kind != "worker_remove"
                or raw_group != group_name.value
                or raw_machine != machine_name.value
            ):
                _fail(
                    "corrupt_obligation_intent",
                    f"Obligation intent mismatch for {obligation_id.value!r}: "
                    f"got ({raw_kind!r}, group={raw_group!r}, machine={raw_machine!r}), "
                    f"expected ('worker_remove', group={group_name.value!r}, machine={machine_name.value!r}).",
                )
            if raw_term is True:
                return False, stored_key
            updated_doc = dict(raw)
            updated_doc["terminate_running"] = True
            self.deps.storage.atomic_replace_json(
                path,
                updated_doc,
                max_bytes=_OBLIGATION_INTENT_MAX_BYTES,
            )
            self.deps.storage.ensure_file_and_parent_durable(path, max_bytes=_OBLIGATION_INTENT_MAX_BYTES)
            return True, stored_key

    def reconcile_committed_pending_if_present(
        self,
        group_name: GroupName,
        *,
        actor: VerifiedActor,
        updated_at: str,
        fence: storage_mod.MutationFence | None,
    ) -> bool:
        """Reconcile any ``COMMITTED`` or ``ABORTED`` ``Group.pending_submission`` (leaving ``PREPARED`` untouched)."""
        group = self.deps.groups.read_group(group_name, ensure_durable=True)
        if group is None or group.pending_submission is None:
            return False
        manifest = self.deps.pages.read_manifest(group.pending_submission.op_id, ensure_durable=True)
        if manifest is None:
            _ensure_tx_error(
                "pending_submission_manifest_missing",
                f"Manifest missing for pending submission {group.pending_submission.op_id.value!r}.",
            )
        if manifest.state == "PREPARED":
            return False
        self.deps.submission.reconcile_group_pending_submission(
            group_name,
            actor=actor,
            abort_if_prepared=False,
            updated_at=updated_at,
            mutation_fence=fence,
        )
        return True

    def pending_needs_reconcile_locked(self, current: GroupAggregate) -> bool:
        if current.pending_submission is None:
            return False
        manifest = self.deps.pages.read_manifest(current.pending_submission.op_id, ensure_durable=True)
        if manifest is None:
            _ensure_tx_error(
                "pending_submission_manifest_missing",
                f"Manifest missing for pending submission {current.pending_submission.op_id.value!r}.",
            )
        return manifest.state in {"COMMITTED", "ABORTED"}

    # --- Group Cell write helpers ---

    def publish_group_locked(
        self,
        current: GroupAggregate,
        *,
        tx_id: TxId,
        op_kind: str,
        updated_at: str,
        actor: VerifiedActor,
        fence: storage_mod.MutationFence | None,
        updates: Mapping[str, Any],
    ) -> tuple[GroupAggregate | None, list[DomainEvent]] | TxCommitResult[GroupAggregate | None]:
        """Mark ``ready:group.<name>`` ``ScopeFence`` with the new ``group_epoch_digest`` before Group CAS."""
        target_rev = current.rev.value + 1
        kw = _group_copy_kwargs(current)
        kw.update(updates)
        kw.update(
            group_name=current.name,
            tx_id=tx_id,
            updated_at=updated_at,
            actor=actor,
            mutation_fence=fence,
        )
        payload = self.deps.groups.prepare_group_write(**kw)
        new_digest = Digest(payload["group_epoch_digest"])
        touch = ScopeTouch(
            scope_key=_group_scope_key(current.name),
            entity_kind="group",
            subject_kind=TxSubjectKind.TASK_WORKLOAD_MUTATION,
            subject_id=current.name.value,
            min_source_rev=target_rev,
            op_kind=op_kind,
            domain_meta_updates={"group_epoch_digest": new_digest.value},
        )
        self.deps.scope_fences.mark_pending_pre_write(
            touch,
            tx_id=tx_id,
            updated_at=updated_at,
            actor=actor,
            mutation_fence=fence,
            bump_on_existing=True,
        )
        cell = self.deps.groups.cell(current.name)
        cas_outcome = cell.cas_publish(
            current.rev.value,
            payload,
            tx_id=tx_id.value,
            commit_nonce=secrets.token_hex(16),
            causal_chain_verifier=lambda head_rev, _tx, nonce: cell.verify_hash_chain_membership(
                head_rev, target_rev, nonce
            ),
            expected_incarnation=current.cell_incarnation.value,
        )
        if isinstance(cas_outcome, storage_mod.Lost):
            return TxCommitResult(outcome="lost", value=None)
        if isinstance(cas_outcome, storage_mod.Unknown):
            _ensure_tx_error(
                "group_cas_unknown",
                f"Group CAS indeterminate for {current.name.value!r}: {cas_outcome.reason}",
            )
        published = self.deps.groups.read_group(current.name, ensure_durable=True)
        if published is None:
            _ensure_tx_error(
                "group_missing_after_won",
                f"Group {current.name.value!r} disappeared after CAS Won.",
            )
        event = GroupUpdatedEvent(
            group_name=published.name,
            group_rev=published.rev,
            group_epoch_digest=published.group_epoch_digest,
            tx_id=tx_id,
        )
        return published, [event]

    def run_group_mutation(
        self,
        group_name: GroupName,
        *,
        base_tx_id: TxId,
        op_kind: str,
        actor: VerifiedActor,
        updated_at: str,
        fence: storage_mod.MutationFence | None,
        plan: Callable[[GroupAggregate], Mapping[str, Any] | None],
    ) -> GroupAggregate:
        group_scope = _group_scope_key(group_name)
        locks = (
            LockSpec(self.deps.locks.group_key(group_name), mode="exclusive"),
            LockSpec(self.deps.locks.scope_key(group_scope), mode="exclusive"),
        )
        for attempt in range(_MAX_CAS_RETRIES):
            self.reconcile_committed_pending_if_present(group_name, actor=actor, updated_at=updated_at, fence=fence)
            attempt_tx_id = base_tx_id if attempt == 0 else _hash_tx_id(op_kind, base_tx_id.value, str(attempt))
            retry_for_pending = False

            def _action(
                _tx_id: TxId = attempt_tx_id,
            ) -> tuple[GroupAggregate | None, list[DomainEvent]] | TxCommitResult[GroupAggregate | None]:
                nonlocal retry_for_pending
                current = self.deps.groups.read_group(group_name, ensure_durable=True)
                if current is None:
                    raise ConflictError("group_not_found", f"Group {group_name.value!r} does not exist.")
                if self.pending_needs_reconcile_locked(current):
                    retry_for_pending = True
                    return TxCommitResult(outcome="lost", value=None)
                updates = plan(current)
                if updates is None:
                    return current, []
                return self.publish_group_locked(
                    current,
                    tx_id=_tx_id,
                    op_kind=op_kind,
                    updated_at=updated_at,
                    actor=actor,
                    fence=fence,
                    updates=updates,
                )

            res = self.deps.tx.run_locked_tx(
                locks=locks,
                scope_touches=(),
                tx_id=attempt_tx_id,
                action=_action,
                actor=actor,
                updated_at=updated_at,
                mutation_fence=fence,
            )
            if retry_for_pending:
                continue
            if res.outcome == "won" and res.value is not None:
                return res.value
        raise ConflictError("group_cas_conflict", f"Exceeded CAS retries updating group {group_name.value!r}.")
