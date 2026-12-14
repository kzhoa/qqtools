"""Authoritative write-ahead ReadyIndex facade and read-only health inspection for ready_v3."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

from ...config_types import RootConfig
from ..paths import shared_paths, submission_path
from ..rank_authority import rank_authority_path, read_rank_authority
from ..records import TaskRecord
from ..store import read_json
from . import store as _store
from .layout import (
    COMPACTION_DEAD_THRESHOLD,
    MAX_SUBSETS_PER_OWNER,
    BucketAddress,
    bucket_address_for_task,
    parse_bucket_key,
    ready_v3_dirty_dir,
    ready_v3_dirty_marker_path,
    ready_v3_owner_manifest_path,
    ready_v3_owner_subsets_path,
    ready_v3_owners_path,
    ready_v3_state_path,
    task_is_ready_v3_indexable,
)
from .store import (
    BucketEntry,
    BucketMutation,
    ReadyV3StorageError,
    _compact_stale_prefixes_bounded,
    advance_ranked_ready_index_build,
    compact_bucket_stale_entries,
    compute_task_relative_position,
    delete_dirty_marker,
    list_dirty_markers,
    read_bucket_page,
    read_owner_manifest,
    read_owner_subsets,
    read_ready_v3_owners,
    read_ready_v3_state,
    rebuild_ready_v3,
    recover_dirty_markers,
    validate_and_stage_dirty_mutation,
)


@dataclass(frozen=True, slots=True)
class HealthFinding:
    """Structured read-only health finding for ready_v3 and rank authority."""

    code: str
    severity: Literal["error", "warning"]
    message: str
    path: str | None = None
    task_id: str | None = None
    details: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
        }
        if self.path is not None:
            payload["path"] = self.path
        if self.task_id is not None:
            payload["task_id"] = self.task_id
        if self.details is not None:
            payload["details"] = dict(self.details)
        return payload


def _verify_bucket_entry_published(cfg: object, bucket_key: str, expected: BucketEntry) -> bool:
    """Verify bucket membership without rejecting an in-flight dirty marker."""
    root = cfg.shared_root
    addr = parse_bucket_key(bucket_key)
    try:
        owners_doc = read_ready_v3_owners(cfg, require_present=True)
        owner_meta = owners_doc.get("entries", {}).get(addr.owner_key)
        if not isinstance(owner_meta, dict):
            return False
        manifest = read_owner_manifest(root, addr.owner_key, require_present=True)
        if int(manifest.get("revision", -1)) != owner_meta.get("revision"):
            return False
        bmeta = manifest.get("buckets", {}).get(addr.bucket_name)
        if not isinstance(bmeta, dict):
            return False
        page_count = int(bmeta["page_count"])
        bucket_rev = int(bmeta["revision"])
        raw_bounds = bmeta.get("page_bounds")
        target_key = (int(expected.queue_rank), expected.task_id)
        if isinstance(raw_bounds, (list, tuple)) and len(raw_bounds) == page_count:
            lo, hi = 0, page_count
            while lo < hi:
                mid = (lo + hi) // 2
                max_key = (int(raw_bounds[mid]["max_rank"]), str(raw_bounds[mid]["max_task_id"]))
                if max_key < target_key:
                    lo = mid + 1
                else:
                    hi = mid
            if lo >= page_count:
                return False
            entries = read_bucket_page(
                root,
                addr.owner_key,
                addr.bucket_name,
                lo,
                expected_revision=bucket_rev,
                expected_entry_count=int(raw_bounds[lo]["entry_count"]),
            )
            return any(
                e.task_id == expected.task_id
                and int(e.queue_rank) == int(expected.queue_rank)
                and int(e.ready_gen) == int(expected.ready_gen)
                for e in entries
            )
        for p_idx in range(page_count):
            entries = read_bucket_page(root, addr.owner_key, addr.bucket_name, p_idx, expected_revision=bucket_rev)
            if any(
                e.task_id == expected.task_id
                and int(e.queue_rank) == int(expected.queue_rank)
                and int(e.ready_gen) == int(expected.ready_gen)
                for e in entries
            ):
                return True
        return False
    except (ReadyV3StorageError, OSError, ValueError, TypeError, KeyError):
        return False


def _verify_task_absent_from_bucket(cfg: object, bucket_key: str, task_id: str) -> bool:
    """Verify *task_id* is no longer present in *bucket_key* after retirement/move."""
    root = cfg.shared_root
    addr = parse_bucket_key(bucket_key)
    try:
        owners_doc = read_ready_v3_owners(cfg, require_present=True)
        owner_meta = owners_doc.get("entries", {}).get(addr.owner_key)
        if not isinstance(owner_meta, dict):
            return True
        manifest = read_owner_manifest(root, addr.owner_key, require_present=True)
        if int(manifest.get("revision", -1)) != owner_meta.get("revision"):
            return False
        bmeta = manifest.get("buckets", {}).get(addr.bucket_name)
        if not isinstance(bmeta, dict):
            return True
        page_count = int(bmeta["page_count"])
        bucket_rev = int(bmeta["revision"])
        for p_idx in range(page_count):
            entries = read_bucket_page(root, addr.owner_key, addr.bucket_name, p_idx, expected_revision=bucket_rev)
            if any(e.task_id == task_id for e in entries):
                return False
        return True
    except (ReadyV3StorageError, OSError, ValueError, TypeError, KeyError):
        return False


class ReadyIndex:
    """Crash-safe write-ahead facade over the ready_v3 First-Fit sidecar index."""

    def __init__(self, cfg: RootConfig) -> None:
        self.cfg = cfg
        self.shared_root: Path = cfg.shared_root

    def _require_active_state(self, *, allow_degraded: bool = False) -> dict[str, Any]:
        state = read_ready_v3_state(self.cfg)
        if state is None:
            raise ReadyV3StorageError(
                f"Missing or corrupt ready_v3 state at {ready_v3_state_path(self.shared_root)}; rebuild required."
            )
        allowed = {"active", "degraded"} if allow_degraded else {"active"}
        if state.get("state") not in allowed:
            raise ReadyV3StorageError(f"ready_v3 state is {state.get('state')!r}, expected {sorted(allowed)!r}.")
        return state

    def prepare_locked(
        self,
        *,
        previous_task: TaskRecord | None = None,
        current_task: TaskRecord | None = None,
        task_ids: Iterable[str] | None = None,
        old_bucket_keys: Iterable[str] = (),
        new_buckets: Iterable[BucketAddress] = (),
        expected_ready_gen: Mapping[str, int] | None = None,
        op_id: str | None = None,
        submission_op_id: str | None = None,
        removals_by_bucket: dict[str, set[str]] | None = None,
        allow_subset_cap_overflow: bool = False,
        mutation_fence: Callable[[], None] | None = None,
    ) -> str:
        """Validate MAX_SUBSETS_PER_OWNER and persist write-ahead dirty marker BEFORE truth mutation."""
        self._require_active_state(allow_degraded=allow_subset_cap_overflow)
        if task_ids is None:
            if previous_task is None and current_task is None:
                raise ValueError("prepare_locked requires either task_ids or previous_task/current_task.")
            tid = current_task.task_id if current_task is not None else previous_task.task_id  # type: ignore[union-attr]
            derived_old = (
                bucket_address_for_task(previous_task).bucket_key
                if previous_task is not None and task_is_ready_v3_indexable(previous_task)
                else None
            )
            derived_new = (
                bucket_address_for_task(current_task)
                if current_task is not None and task_is_ready_v3_indexable(current_task)
                else None
            )
            resolved_task_ids: Iterable[str] = [tid]
            resolved_old_keys: Iterable[str] = [derived_old] if derived_old is not None else ()
            resolved_new_buckets: Iterable[BucketAddress] = [derived_new] if derived_new is not None else ()
            resolved_gen = (
                dict(expected_ready_gen)
                if expected_ready_gen is not None
                else {tid: int(current_task.ready_generation) if current_task is not None else 0}
            )
            resolved_removals = (
                removals_by_bucket
                if removals_by_bucket is not None
                else ({derived_old: {tid}} if derived_old is not None else None)
            )
        else:
            resolved_task_ids = list(task_ids)
            resolved_old_keys = list(old_bucket_keys)
            resolved_new_buckets = list(new_buckets)
            resolved_gen = dict(expected_ready_gen or {})
            resolved_removals = removals_by_bucket

        return validate_and_stage_dirty_mutation(
            self.cfg,
            task_ids=resolved_task_ids,
            old_bucket_keys=resolved_old_keys,
            new_buckets=resolved_new_buckets,
            expected_ready_gen=resolved_gen,
            op_id=op_id,
            submission_op_id=submission_op_id,
            removals_by_bucket=resolved_removals,
            allow_subset_cap_overflow=allow_subset_cap_overflow,
            mutation_fence=mutation_fence,
        )

    def publish_locked(
        self,
        *,
        previous_task: TaskRecord | None = None,
        current_task: TaskRecord | None = None,
        mutations: Sequence[BucketMutation] | None = None,
        op_id: str | None = None,
        delete_marker: bool = False,
        verify: bool = True,
        always_bump_index_revision: bool = True,
        allow_committed_recovery: bool = False,
        allow_subset_cap_overflow: bool = False,
        mutation_fence: Callable[[], None] | None = None,
    ) -> int:
        """Update buckets/manifests/catalog under normative leaf lock order, bump index_revision, and verify."""
        if mutations is not None:
            mutations_list = list(mutations)
        elif previous_task is not None or current_task is not None:
            old_bkey = (
                bucket_address_for_task(previous_task).bucket_key
                if previous_task is not None and task_is_ready_v3_indexable(previous_task)
                else None
            )
            new_addr = (
                bucket_address_for_task(current_task)
                if current_task is not None and task_is_ready_v3_indexable(current_task)
                else None
            )
            new_entry = (
                BucketEntry(
                    queue_rank=int(current_task.queue_rank),
                    task_id=current_task.task_id,
                    ready_gen=int(current_task.ready_generation),
                )
                if current_task is not None and new_addr is not None and current_task.queue_rank is not None
                else None
            )
            tid = current_task.task_id if current_task is not None else previous_task.task_id  # type: ignore[union-attr]
            mutations_list = [
                BucketMutation(
                    task_id=tid,
                    old_bucket_key=old_bkey,
                    new_bucket=new_addr,
                    new_entry=new_entry,
                )
            ]
        else:
            mutations_list = []

        if mutations_list:
            new_rev = _store._apply_mutations_under_leaf_locks(
                self.cfg,
                mutations_list,
                always_bump_index_revision=always_bump_index_revision,
                allow_committed_recovery=allow_committed_recovery,
                allow_subset_cap_overflow=allow_subset_cap_overflow,
                mutation_fence=mutation_fence,
            )
            if verify:
                for mut in mutations_list:
                    if mut.new_bucket is not None and mut.new_entry is not None:
                        if not _verify_bucket_entry_published(self.cfg, mut.new_bucket.bucket_key, mut.new_entry):
                            raise ReadyV3StorageError(
                                f"ready_v3 publish verification failed for Task {mut.task_id!r} "
                                f"in bucket {mut.new_bucket.bucket_key!r}."
                            )
                    if mut.old_bucket_key is not None and (
                        mut.new_bucket is None or mut.old_bucket_key != mut.new_bucket.bucket_key
                    ):
                        if not _verify_task_absent_from_bucket(self.cfg, mut.old_bucket_key, mut.task_id):
                            raise ReadyV3StorageError(
                                f"ready_v3 retirement verification failed for Task {mut.task_id!r} "
                                f"in bucket {mut.old_bucket_key!r}."
                            )
        else:
            state = read_ready_v3_state(self.cfg)
            new_rev = int(state["index_revision"]) if state is not None else 0

        if delete_marker and op_id is not None:
            self.clear_dirty(op_id, mutation_fence=mutation_fence)
        return new_rev

    def clear_dirty(self, op_id: str, *, mutation_fence: Callable[[], None] | None = None) -> None:
        """Delete ONLY this operation's own write-ahead dirty marker."""
        delete_dirty_marker(self.cfg, op_id, mutation_fence=mutation_fence)

    def prepare_submission(self, operation_id: str, tasks: Sequence[TaskRecord]) -> str:
        """Pre-check subset caps and persist write-ahead dirty marker for a ranked Submission."""
        indexable = [task for task in tasks if task_is_ready_v3_indexable(task)]
        return self.prepare_locked(
            task_ids=[task.task_id for task in tasks],
            old_bucket_keys=[],
            new_buckets=[bucket_address_for_task(task) for task in indexable],
            expected_ready_gen={task.task_id: int(task.ready_generation) for task in tasks},
            op_id=f"sub_{operation_id}",
            submission_op_id=operation_id,
        )

    def commit_submission(
        self,
        operation_id: str,
        tasks: Sequence[TaskRecord],
        *,
        op_id: str | None = None,
        verify: bool = True,
        mutation_fence: Callable[[], None] | None = None,
    ) -> int:
        """Publish committed Submission tasks to ready_v3 and clear only its own dirty marker."""
        sub_file = submission_path(self.shared_root, operation_id)
        if sub_file.exists():
            try:
                sdoc = read_json(sub_file)
            except (OSError, ValueError) as exc:
                raise ReadyV3StorageError(
                    f"Cannot commit ready_v3 for Submission {operation_id!r}: unreadable record: {exc}"
                ) from exc
            sub_op = (sdoc.get("submission") or sdoc.get("operation")) if isinstance(sdoc, dict) else None
            sub_state = sub_op.get("state") if isinstance(sub_op, dict) else None
            if sub_state != "committed":
                raise ReadyV3StorageError(
                    f"Cannot commit ready_v3 for Submission {operation_id!r} in state {sub_state!r}."
                )

        mutations: list[BucketMutation] = []
        for task in tasks:
            if task_is_ready_v3_indexable(task) and task.queue_rank is not None:
                addr = bucket_address_for_task(task)
                mutations.append(
                    BucketMutation(
                        task_id=task.task_id,
                        old_bucket_key=None,
                        new_bucket=addr,
                        new_entry=BucketEntry(
                            queue_rank=int(task.queue_rank),
                            task_id=task.task_id,
                            ready_gen=int(task.ready_generation),
                        ),
                    )
                )
        marker_id = op_id or f"sub_{operation_id}"
        if mutations:
            new_rev = self.publish_locked(
                mutations=mutations,
                verify=verify,
                allow_committed_recovery=True,
                mutation_fence=mutation_fence,
            )
        else:
            state = read_ready_v3_state(self.cfg)
            new_rev = int(state["index_revision"]) if state is not None else 0
        self.clear_dirty(marker_id, mutation_fence=mutation_fence)
        return new_rev

    def abort_submission(
        self,
        operation_id: str,
        tasks: Sequence[TaskRecord] = (),
        *,
        op_id: str | None = None,
        outcome_unknown: bool = False,
    ) -> int:
        """Roll back staged ready_v3 entries for a proven non-committed Submission.

        Preserves the durable-commit invariant: NEVER aborts, deletes, or clears dirty
        markers when ``outcome_unknown=True`` or when durable Submission truth is
        ``committed`` or unreadable.
        """
        if outcome_unknown:
            raise ReadyV3StorageError(
                f"Refusing to abort ready_v3 for Submission {operation_id!r} with OutcomeUnknown state."
            )
        sub_file = submission_path(self.shared_root, operation_id)
        if sub_file.exists():
            try:
                sdoc = read_json(sub_file)
            except (OSError, ValueError) as exc:
                raise ReadyV3StorageError(
                    f"Refusing to abort ready_v3 for Submission {operation_id!r}: unreadable record: {exc}"
                ) from exc
            sub_op = (sdoc.get("submission") or sdoc.get("operation")) if isinstance(sdoc, dict) else None
            sub_state = sub_op.get("state") if isinstance(sub_op, dict) else None
            if sub_state == "committed":
                raise ReadyV3StorageError(
                    f"Refusing to abort ready_v3 for already-committed Submission {operation_id!r}."
                )

        marker_id = op_id or f"sub_{operation_id}"
        mutations: list[BucketMutation] = []
        seen_pairs: set[tuple[str, str]] = set()
        for task in tasks:
            if task.placement is not None:
                bkey = bucket_address_for_task(task).bucket_key
                pair = (task.task_id, bkey)
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    mutations.append(
                        BucketMutation(task_id=task.task_id, old_bucket_key=bkey, new_bucket=None, new_entry=None)
                    )
        if not mutations:
            marker_path = ready_v3_dirty_marker_path(self.shared_root, marker_id)
            if marker_path.exists():
                try:
                    dirty = (read_json(marker_path)).get("dirty")
                except (OSError, ValueError):
                    dirty = None
                if isinstance(dirty, dict):
                    t_ids = [t for t in dirty.get("task_ids", ()) if isinstance(t, str)]
                    bkeys = sorted(
                        {
                            *(k for k in dirty.get("old_bucket_keys", ()) if isinstance(k, str) and k),
                            *(k for k in dirty.get("new_bucket_keys", ()) if isinstance(k, str) and k),
                        }
                    )
                    for tid in t_ids:
                        for bkey in bkeys:
                            pair = (tid, bkey)
                            if pair not in seen_pairs:
                                seen_pairs.add(pair)
                                mutations.append(
                                    BucketMutation(task_id=tid, old_bucket_key=bkey, new_bucket=None, new_entry=None)
                                )

        if mutations:
            new_rev = self.publish_locked(
                mutations=mutations,
                verify=True,
                allow_committed_recovery=True,
            )
        else:
            state = read_ready_v3_state(self.cfg)
            new_rev = int(state["index_revision"]) if state is not None else 0
        self.clear_dirty(marker_id)
        return new_rev

    def recover_dirty(
        self,
        *,
        max_markers: int = 16,
        mutation_fence: Callable[[], None] | None = None,
    ) -> int:
        """Reconcile interrupted write-ahead dirty markers from authoritative Task/Submission truth."""
        return recover_dirty_markers(self.cfg, max_markers=max_markers, mutation_fence=mutation_fence)

    def rebuild(
        self,
        *,
        hold_schema_lock: bool = True,
        mutation_fence: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        """Perform a full crash-safe rebuild of ready_v3 from authoritative Task records."""
        return rebuild_ready_v3(self.cfg, hold_schema_lock=hold_schema_lock, mutation_fence=mutation_fence)

    def advance_build(
        self,
        *,
        max_markers: int = 64,
        max_tasks: int = 64,
        mutation_fence: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        """Advance one bounded worker-side repair, compaction, or rebuild slice."""
        return advance_ranked_ready_index_build(
            self.cfg,
            max_markers=max_markers,
            max_tasks=max_tasks,
            mutation_fence=mutation_fence,
        )

    def compact_stale_prefix(
        self,
        bucket_key: str | None = None,
        stale_entries: Iterable[tuple[str, int]] = (),
        *,
        max_entries: int = 64,
        dead_threshold: int = COMPACTION_DEAD_THRESHOLD,
        mutation_fence: Callable[[], None] | None = None,
    ) -> int:
        """Compact verified stale entries from one bucket or run bounded stale-prefix compaction."""
        if bucket_key is not None:
            return compact_bucket_stale_entries(
                self.cfg,
                bucket_key,
                stale_entries,
                mutation_fence=mutation_fence,
            )
        return _compact_stale_prefixes_bounded(
            self.cfg,
            max_entries=max_entries,
            dead_threshold=dead_threshold,
            mutation_fence=mutation_fence,
        )

    def compute_task_relative_position(
        self,
        task: TaskRecord,
        *,
        max_page_reads: int = 256,
    ) -> int | str | None:
        """Compute 1-based relative queue position for a queued ranked Task."""
        return compute_task_relative_position(self.cfg, task, max_page_reads=max_page_reads)

    def inspect_health(self) -> list[HealthFinding]:
        """Strictly read-only health inspection of ready_v3 and scheduling/rank-authority.json."""
        findings: list[HealthFinding] = []
        root = self.shared_root

        # 1. Inspect ready_v3/state.json
        state_path = ready_v3_state_path(root)
        rv3_state: dict[str, Any] | None = None
        if not state_path.exists():
            findings.append(
                HealthFinding(
                    code="ready_v3_state_missing",
                    severity="error",
                    message=f"Missing ready_v3 state at {state_path}.",
                    path=str(state_path),
                )
            )
        else:
            rv3_state = read_ready_v3_state(self.cfg)
            if rv3_state is None:
                findings.append(
                    HealthFinding(
                        code="ready_v3_state_corrupt",
                        severity="error",
                        message=f"Corrupt or unreadable ready_v3 state at {state_path}.",
                        path=str(state_path),
                    )
                )
            elif rv3_state.get("state") != "active":
                findings.append(
                    HealthFinding(
                        code="ready_v3_unavailable",
                        severity="error",
                        message=f"ready_v3 state is {rv3_state.get('state')!r}, expected 'active'.",
                        path=str(state_path),
                        details={
                            "state": rv3_state.get("state"),
                            "degraded_reason": rv3_state.get("degraded_reason"),
                        },
                    )
                )

        # 2. Inspect dirty markers
        dirty_markers = list_dirty_markers(self.cfg)
        if dirty_markers:
            findings.append(
                HealthFinding(
                    code="ready_v3_dirty_markers",
                    severity="warning",
                    message=f"{len(dirty_markers)} unrecovered ready_v3 dirty marker(s).",
                    path=str(ready_v3_dirty_dir(root)),
                    details={"markers": [p.name for p in dirty_markers]},
                )
            )
            for marker_path in dirty_markers:
                try:
                    raw = read_json(marker_path)
                    dirty_body = raw.get("dirty") if isinstance(raw, dict) else None
                    if not isinstance(dirty_body, dict) or not isinstance(dirty_body.get("op_id"), str):
                        raise ValueError("missing dirty.op_id")
                except (OSError, ValueError) as exc:
                    findings.append(
                        HealthFinding(
                            code="ready_v3_dirty_marker_corrupt",
                            severity="error",
                            message=f"Corrupt ready_v3 dirty marker {marker_path.name}: {exc}",
                            path=str(marker_path),
                        )
                    )

        # 3. Inspect owners catalog, owner manifests, subsets, and bucket pages
        indexed_entries: dict[str, tuple[str, int, int]] = {}
        owners_ok = False
        owners_path = ready_v3_owners_path(root)
        try:
            owners_doc = read_ready_v3_owners(self.cfg, require_present=True)
            owners_ok = True
        except (ReadyV3StorageError, OSError, ValueError) as exc:
            findings.append(
                HealthFinding(
                    code="ready_v3_owners_corrupt",
                    severity="error",
                    message=str(exc),
                    path=str(owners_path),
                )
            )
            owners_doc = {"entries": {}}

        for owner_key, owner_meta in sorted(owners_doc.get("entries", {}).items()):
            manifest_path = ready_v3_owner_manifest_path(root, owner_key)
            try:
                manifest = read_owner_manifest(root, owner_key, require_present=True)
            except (ReadyV3StorageError, OSError, ValueError) as exc:
                code = "ready_v3_manifest_missing" if not manifest_path.exists() else "ready_v3_metadata_corrupt"
                findings.append(
                    HealthFinding(
                        code=code,
                        severity="error",
                        message=str(exc),
                        path=str(manifest_path),
                        details={"owner_key": owner_key},
                    )
                )
                continue

            exp_rev = owner_meta.get("revision") if isinstance(owner_meta, dict) else None
            if manifest.get("revision") != exp_rev:
                findings.append(
                    HealthFinding(
                        code="ready_v3_owner_revision_mismatch",
                        severity="error",
                        message=f"Owner {owner_key!r} manifest revision {manifest.get('revision')!r} != catalog revision {exp_rev!r}.",
                        path=str(manifest_path),
                        details={
                            "owner_key": owner_key,
                            "manifest_revision": manifest.get("revision"),
                            "catalog_revision": exp_rev,
                        },
                    )
                )

            subset_ids = [
                str(bm.get("eligibility_key", ""))[len("subset.") :]
                for bm in manifest.get("buckets", {}).values()
                if isinstance(bm, dict) and str(bm.get("eligibility_key", "")).startswith("subset.")
            ]
            if subset_ids:
                subsets_path = ready_v3_owner_subsets_path(root, owner_key)
                try:
                    subsets_doc = read_owner_subsets(root, owner_key, require_present=True)
                except (ReadyV3StorageError, OSError, ValueError) as exc:
                    findings.append(
                        HealthFinding(
                            code="ready_v3_subsets_corrupt",
                            severity="error",
                            message=str(exc),
                            path=str(subsets_path),
                            details={"owner_key": owner_key},
                        )
                    )
                else:
                    sub_entries = subsets_doc.get("entries", {})
                    if len(sub_entries) > MAX_SUBSETS_PER_OWNER:
                        findings.append(
                            HealthFinding(
                                code="ready_v3_subset_cap_exceeded",
                                severity="error",
                                message=f"Owner {owner_key!r} has {len(sub_entries)} subsets (> {MAX_SUBSETS_PER_OWNER}).",
                                path=str(subsets_path),
                                details={"owner_key": owner_key, "subset_count": len(sub_entries)},
                            )
                        )
                    missing_sids = sorted({sid for sid in subset_ids if sid not in sub_entries})
                    if missing_sids:
                        findings.append(
                            HealthFinding(
                                code="ready_v3_subset_missing",
                                severity="error",
                                message=f"Owner {owner_key!r} references missing subset(s): {', '.join(missing_sids)}.",
                                path=str(subsets_path),
                                details={"owner_key": owner_key, "missing_subsets": missing_sids},
                            )
                        )

            for bname, bmeta in sorted(manifest.get("buckets", {}).items()):
                if not isinstance(bmeta, dict):
                    findings.append(
                        HealthFinding(
                            code="ready_v3_metadata_corrupt",
                            severity="error",
                            message=f"Bucket metadata {owner_key}/{bname} is not an object.",
                            path=str(manifest_path),
                        )
                    )
                    continue
                p_count = bmeta.get("page_count")
                b_rev = bmeta.get("revision")
                if type(p_count) is not int or p_count < 0 or type(b_rev) is not int or b_rev < 0:
                    findings.append(
                        HealthFinding(
                            code="ready_v3_metadata_corrupt",
                            severity="error",
                            message=f"Bucket {owner_key}/{bname} has invalid page_count or revision.",
                            path=str(manifest_path),
                        )
                    )
                    continue
                bounds = bmeta.get("page_bounds")
                total_entries = 0
                bkey = f"{owner_key}/{bname}"
                for p_idx in range(p_count):
                    exp_cnt = (
                        int(bounds[p_idx]["entry_count"])
                        if isinstance(bounds, (list, tuple))
                        and p_idx < len(bounds)
                        and isinstance(bounds[p_idx], Mapping)
                        and "entry_count" in bounds[p_idx]
                        else None
                    )
                    try:
                        entries = read_bucket_page(
                            root,
                            owner_key,
                            bname,
                            p_idx,
                            expected_revision=b_rev if b_rev > 0 else None,
                            expected_entry_count=exp_cnt,
                        )
                    except (ReadyV3StorageError, OSError, ValueError) as exc:
                        findings.append(
                            HealthFinding(
                                code="ready_v3_page_missing",
                                severity="error",
                                message=str(exc),
                                path=str(manifest_path),
                                details={"bucket_key": bkey, "page_index": p_idx},
                            )
                        )
                        continue
                    total_entries += len(entries)
                    for entry in entries:
                        indexed_entries[entry.task_id] = (bkey, int(entry.queue_rank), int(entry.ready_gen))
                if (
                    "entry_count" in bmeta
                    and total_entries != bmeta.get("entry_count")
                    and not any(
                        f.code == "ready_v3_page_missing" and (f.details or {}).get("bucket_key") == bkey
                        for f in findings
                    )
                ):
                    findings.append(
                        HealthFinding(
                            code="ready_v3_metadata_corrupt",
                            severity="error",
                            message=f"Bucket {bkey} entry_count mismatch: manifest={bmeta.get('entry_count')!r}, pages={total_entries}.",
                            path=str(manifest_path),
                            details={"bucket_key": bkey},
                        )
                    )

        # 4. Inspect scheduling/rank-authority.json and cross-check Task/Submission rank bounds & membership
        ra_path = rank_authority_path(root)
        ra: dict[str, int] | None = None
        if not ra_path.exists():
            findings.append(
                HealthFinding(
                    code="rank_authority_missing",
                    severity="error",
                    message=f"Missing rank authority file at {ra_path}.",
                    path=str(ra_path),
                )
            )
        else:
            try:
                ra = read_rank_authority(self.cfg)
            except (OSError, ValueError) as exc:
                findings.append(
                    HealthFinding(
                        code="rank_authority_corrupt",
                        severity="error",
                        message=str(exc),
                        path=str(ra_path),
                    )
                )

        submission_states: dict[str, str | None] = {}
        subs_dir = shared_paths(root)["submissions"]
        if subs_dir.exists():
            for sub_file in sorted(subs_dir.iterdir()):
                if not sub_file.is_file() or not sub_file.name.endswith(".json"):
                    continue
                try:
                    sdoc = read_json(sub_file)
                except (OSError, ValueError) as exc:
                    findings.append(
                        HealthFinding(
                            code="submission_corrupt",
                            severity="error",
                            message=f"Unreadable submission {sub_file.name}: {exc}",
                            path=str(sub_file),
                        )
                    )
                    continue
                sub_op = (sdoc.get("submission") or sdoc.get("operation")) if isinstance(sdoc, dict) else None
                if not isinstance(sub_op, dict):
                    continue
                op_id = sub_op.get("operation_id")
                sub_state = sub_op.get("state")
                if isinstance(op_id, str):
                    submission_states[op_id] = sub_state if isinstance(sub_state, str) else None
                if ra is not None and sub_state in {"preparing", "committing", "committed"}:
                    plan = sub_op.get("commit_plan")
                    alloc = (
                        plan.get("allocated_ranks")
                        if isinstance(plan, dict) and plan.get("allocated_ranks") is not None
                        else sub_op.get("allocated_ranks")
                    )
                    if isinstance(alloc, (list, tuple)):
                        for rval in alloc:
                            if type(rval) is int and (rval < ra["min_rank"] or rval > ra["max_rank"]):
                                findings.append(
                                    HealthFinding(
                                        code="rank_authority_mismatch",
                                        severity="error",
                                        message=(
                                            f"Submission {sub_file.stem!r} allocated rank {rval} is outside "
                                            f"rank-authority bounds [{ra['min_rank']}, {ra['max_rank']}]."
                                        ),
                                        path=str(ra_path),
                                        details={
                                            "operation_id": op_id,
                                            "rank": rval,
                                            "min_rank": ra["min_rank"],
                                            "max_rank": ra["max_rank"],
                                        },
                                    )
                                )

        tasks_dir = shared_paths(root)["tasks"]
        can_check_membership = (
            rv3_state is not None
            and rv3_state.get("state") == "active"
            and owners_ok
            and not dirty_markers
            and not any(
                f.code in {"ready_v3_manifest_missing", "ready_v3_metadata_corrupt", "ready_v3_page_missing"}
                for f in findings
            )
        )
        if tasks_dir.exists():
            for tpath in sorted(tasks_dir.iterdir()):
                if not tpath.is_file() or not tpath.name.endswith(".json"):
                    continue
                try:
                    task = TaskRecord.from_dict(read_json(tpath))
                except (OSError, ValueError) as exc:
                    findings.append(
                        HealthFinding(
                            code="task_record_corrupt",
                            severity="error",
                            message=f"Unreadable or corrupt Task {tpath.name}: {exc}",
                            path=str(tpath),
                        )
                    )
                    continue
                if not task.is_ranked_queue or task.queue_rank is None:
                    continue
                if ra is not None and (task.queue_rank < ra["min_rank"] or task.queue_rank > ra["max_rank"]):
                    findings.append(
                        HealthFinding(
                            code="rank_authority_mismatch",
                            severity="error",
                            message=(
                                f"Task {task.task_id!r} queue_rank {task.queue_rank} is outside "
                                f"rank-authority bounds [{ra['min_rank']}, {ra['max_rank']}]."
                            ),
                            path=str(ra_path),
                            task_id=task.task_id,
                            details={
                                "queue_rank": task.queue_rank,
                                "min_rank": ra["min_rank"],
                                "max_rank": ra["max_rank"],
                            },
                        )
                    )
                if can_check_membership and task_is_ready_v3_indexable(task):
                    sub_id = task.submission_operation_id
                    if sub_id and submission_states.get(sub_id) not in {None, "committed"}:
                        continue
                    expected_bkey = bucket_address_for_task(task).bucket_key
                    indexed = indexed_entries.get(task.task_id)
                    if indexed is None:
                        findings.append(
                            HealthFinding(
                                code="ready_v3_task_missing",
                                severity="error",
                                message=f"Indexable queued Task {task.task_id!r} is missing from ready_v3.",
                                path=str(tpath),
                                task_id=task.task_id,
                                details={"expected_bucket_key": expected_bkey},
                            )
                        )
                    elif indexed != (expected_bkey, int(task.queue_rank), int(task.ready_generation)):
                        findings.append(
                            HealthFinding(
                                code="ready_v3_task_mismatch",
                                severity="error",
                                message=(
                                    f"Indexed entry for Task {task.task_id!r} ({indexed}) does not match "
                                    f"authoritative truth ({expected_bkey}, {task.queue_rank}, {task.ready_generation})."
                                ),
                                path=str(tpath),
                                task_id=task.task_id,
                                details={
                                    "indexed": list(indexed),
                                    "expected": [expected_bkey, int(task.queue_rank), int(task.ready_generation)],
                                },
                            )
                        )

        return findings


__all__ = [
    "HealthFinding",
    "ReadyIndex",
]
