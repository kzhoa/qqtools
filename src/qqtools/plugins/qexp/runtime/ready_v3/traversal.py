"""Bounded First-Fit traversal, watermark-invalidated continuation, and emptiness witness for ready_v3."""

from __future__ import annotations

import hashlib
import heapq
import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Callable

from ..project_activation import read_activation_watermark
from .layout import COMPACTION_DEAD_THRESHOLD
from .store import (
    BucketEntry,
    ReadyV3StorageError,
    compact_bucket_stale_entries,
    has_dirty_markers,
    read_bucket_page,
    read_owner_manifest,
    read_owner_subsets,
    read_ready_v3_owners,
    read_ready_v3_state,
)


@dataclass(frozen=True, slots=True)
class MatchedBucket:
    owner_key: str
    bucket_name: str
    bucket_key: str
    eligibility_key: str
    lane: str
    width: int
    revision: int
    page_count: int
    entry_count: int
    group_name: str | None
    page_bounds: tuple[tuple[int, str, int, str, int], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "owner_key": self.owner_key,
            "bucket_name": self.bucket_name,
            "bucket_key": self.bucket_key,
            "eligibility_key": self.eligibility_key,
            "lane": self.lane,
            "width": int(self.width),
            "revision": int(self.revision),
            "page_count": int(self.page_count),
            "entry_count": int(self.entry_count),
            "group_name": self.group_name,
            "page_bounds": [
                {
                    "min_rank": int(pb[0]),
                    "min_task_id": pb[1],
                    "max_rank": int(pb[2]),
                    "max_task_id": pb[3],
                    "entry_count": int(pb[4]),
                }
                for pb in self.page_bounds
            ],
        }

    @classmethod
    def from_dict(cls, data: object) -> "MatchedBucket":
        if not isinstance(data, Mapping):
            raise ValueError("matched bucket must be a JSON object.")
        owner_key = data.get("owner_key")
        bucket_name = data.get("bucket_name")
        bucket_key = data.get("bucket_key")
        eligibility_key = data.get("eligibility_key")
        lane = data.get("lane")
        width = data.get("width")
        revision = data.get("revision")
        page_count = data.get("page_count")
        entry_count = data.get("entry_count")
        group_name = data.get("group_name")
        if (
            not isinstance(owner_key, str)
            or not isinstance(bucket_name, str)
            or not isinstance(bucket_key, str)
            or not isinstance(eligibility_key, str)
            or lane not in {"gpu", "cpu"}
            or type(width) is not int
            or type(revision) is not int
            or type(page_count) is not int
            or type(entry_count) is not int
            or (group_name is not None and not isinstance(group_name, str))
        ):
            raise ValueError("matched bucket has invalid field types.")
        raw_bounds = data.get("page_bounds", ())
        parsed_bounds: list[tuple[int, str, int, str, int]] = []

        if isinstance(raw_bounds, (list, tuple)):
            for pb in raw_bounds:
                if isinstance(pb, Mapping):
                    parsed_bounds.append(
                        (
                            int(pb["min_rank"]),
                            str(pb["min_task_id"]),
                            int(pb["max_rank"]),
                            str(pb["max_task_id"]),
                            int(pb["entry_count"]),
                        )
                    )
        return cls(
            owner_key=owner_key,
            bucket_name=bucket_name,
            bucket_key=bucket_key,
            eligibility_key=eligibility_key,
            lane=lane,
            width=int(width),
            revision=int(revision),
            page_count=int(page_count),
            entry_count=int(entry_count),
            group_name=group_name,
            page_bounds=tuple(parsed_bounds),
        )


@dataclass(frozen=True, slots=True)
class RankedContinuation:
    """Watermark-pinned continuation cursor across bounded First-Fit slices."""

    index_revision: int
    rebuild_generation: int
    activation_epoch: str | None
    activation_sequence: int | None
    after_rank: int
    after_task_id: str
    groups_digest: str = ""
    binding_generation: str | None = None
    lane: str | None = None
    admission_role: str | None = None
    free_capacity: int | None = None
    group_usage_digest: str | None = None
    dependency_task_id: str | None = None
    dependency_after_index: int = 0
    discovery_after_owner: str | None = None
    discovery_done: bool = False
    discovered_buckets: tuple[MatchedBucket, ...] = ()
    resolved_heads: dict[str, tuple[int, int, int | None, str | None]] | None = None
    witness_phase: str | None = None
    witness_after_owner: str | None = None
    witness_parts: tuple[str, ...] = ()
    witness_digest: str | None = None
    witness_owners_digest: str | None = None
    cursor_active: bool = True
    discovery_truncated_rank: int | None = None
    discovery_truncated_task_id: str | None = None
    gather_dep_progress: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "scheduling_model": "ranked_queue_v1",
            "index_revision": int(self.index_revision),
            "rebuild_generation": int(self.rebuild_generation),
            "activation_epoch": self.activation_epoch,
            "activation_sequence": self.activation_sequence,
            "groups_digest": self.groups_digest,
            "after_rank": int(self.after_rank),
            "after_task_id": self.after_task_id,
        }
        if self.binding_generation is not None:
            out["binding_generation"] = self.binding_generation
        if self.lane is not None:
            out["lane"] = self.lane
        if self.admission_role is not None:
            out["admission_role"] = self.admission_role
        if self.free_capacity is not None:
            out["free_capacity"] = int(self.free_capacity)
        if self.group_usage_digest is not None:
            out["group_usage_digest"] = self.group_usage_digest
        if self.dependency_task_id is not None:
            out["dependency_task_id"] = self.dependency_task_id
            out["dependency_after_index"] = int(self.dependency_after_index)
        if self.discovery_after_owner is not None:
            out["discovery_after_owner"] = self.discovery_after_owner
        if self.discovery_done:
            out["discovery_done"] = True
        if self.discovered_buckets:
            out["discovered_buckets"] = [b.to_dict() for b in self.discovered_buckets]
        if self.resolved_heads is not None:
            out["resolved_heads"] = {k: list(v) for k, v in self.resolved_heads.items()}
        if self.witness_phase is not None:
            out["witness_phase"] = self.witness_phase
        if self.witness_after_owner is not None:
            out["witness_after_owner"] = self.witness_after_owner
        if self.witness_parts:
            out["witness_parts"] = list(self.witness_parts)
        if self.witness_digest is not None:
            out["witness_digest"] = self.witness_digest
        if self.witness_owners_digest is not None:
            out["witness_owners_digest"] = self.witness_owners_digest
        if not self.cursor_active:
            out["cursor_active"] = False
        if self.discovery_truncated_rank is not None:
            out["discovery_truncated_rank"] = int(self.discovery_truncated_rank)
            out["discovery_truncated_task_id"] = self.discovery_truncated_task_id or ""
        if self.gather_dep_progress is not None:
            out["gather_dep_progress"] = dict(self.gather_dep_progress)
        return out

    @classmethod
    def from_dict(cls, data: object) -> "RankedContinuation":
        if not isinstance(data, Mapping):
            raise ValueError("ranked continuation must be a JSON object.")
        required = {
            "scheduling_model",
            "index_revision",
            "rebuild_generation",
            "activation_epoch",
            "activation_sequence",
            "after_rank",
            "after_task_id",
        }
        optional = {
            "groups_digest",
            "binding_generation",
            "lane",
            "admission_role",
            "free_capacity",
            "group_usage_digest",
            "dependency_task_id",
            "dependency_after_index",
            "discovery_after_owner",
            "discovery_done",
            "discovered_buckets",
            "resolved_heads",
            "witness_phase",
            "witness_after_owner",
            "witness_parts",
            "witness_digest",
            "witness_owners_digest",
            "cursor_active",
            "discovery_truncated_rank",
            "discovery_truncated_task_id",
            "gather_dep_progress",
        }
        if (
            not required.issubset(data)
            or not set(data).issubset(required | optional)
            or data["scheduling_model"] != "ranked_queue_v1"
        ):
            raise ValueError("ranked continuation has invalid or cross-model fields.")
        if (
            type(data["index_revision"]) is not int
            or type(data["rebuild_generation"]) is not int
            or type(data["after_rank"]) is not int
            or not isinstance(data["after_task_id"], str)
            or not isinstance(data.get("groups_digest", ""), str)
        ):
            raise ValueError("ranked continuation field types are invalid.")
        binding_generation = data.get("binding_generation")
        if binding_generation is not None and not isinstance(binding_generation, str):
            raise ValueError("ranked continuation binding_generation must be a string or null.")
        lane = data.get("lane")
        if lane is not None and lane not in {"gpu", "cpu"}:
            raise ValueError("ranked continuation lane is invalid.")
        admission_role = data.get("admission_role")
        if admission_role is not None and admission_role not in {"primary", "borrow"}:
            raise ValueError("ranked continuation admission_role is invalid.")
        free_capacity = data.get("free_capacity")
        if free_capacity is not None and (type(free_capacity) is not int or free_capacity < 0):
            raise ValueError("ranked continuation free_capacity must be a non-negative integer or null.")
        group_usage_digest = data.get("group_usage_digest")
        if group_usage_digest is not None and not isinstance(group_usage_digest, str):
            raise ValueError("ranked continuation group_usage_digest must be a string or null.")
        dep_tid = data.get("dependency_task_id")
        if dep_tid is not None and not isinstance(dep_tid, str):
            raise ValueError("ranked continuation dependency_task_id must be a string or null.")
        dep_idx = data.get("dependency_after_index", 0)
        if type(dep_idx) is not int or dep_idx < 0:
            raise ValueError("ranked continuation dependency_after_index must be a non-negative integer.")
        discovery_after_owner = data.get("discovery_after_owner")
        if discovery_after_owner is not None and not isinstance(discovery_after_owner, str):
            raise ValueError("ranked continuation discovery_after_owner must be a string or null.")
        discovery_done = data.get("discovery_done", False)
        if type(discovery_done) is not bool:
            raise ValueError("ranked continuation discovery_done must be a boolean.")
        raw_buckets = data.get("discovered_buckets", ())
        if not isinstance(raw_buckets, (list, tuple)):
            raise ValueError("ranked continuation discovered_buckets must be a list.")
        discovered_buckets = tuple(MatchedBucket.from_dict(item) for item in raw_buckets)
        raw_heads = data.get("resolved_heads")
        resolved_heads: dict[str, tuple[int, int, int | None, str | None]] | None = None
        if raw_heads is not None:
            if not isinstance(raw_heads, Mapping):
                raise ValueError("ranked continuation resolved_heads must be an object or null.")
            resolved_heads = {}
            for bkey, item in raw_heads.items():
                if not isinstance(bkey, str) or not isinstance(item, (list, tuple)) or len(item) != 4:
                    raise ValueError("ranked continuation resolved_heads entry is invalid.")
                p_idx, off, hr, htid = item
                if (
                    type(p_idx) is not int
                    or p_idx < 0
                    or type(off) is not int
                    or off < 0
                    or (hr is not None and type(hr) is not int)
                    or (htid is not None and not isinstance(htid, str))
                ):
                    raise ValueError("ranked continuation resolved_heads item types are invalid.")
                resolved_heads[bkey] = (p_idx, off, hr, htid)
        witness_phase = data.get("witness_phase")
        if witness_phase is not None and witness_phase not in {"pre", "post"}:
            raise ValueError("ranked continuation witness_phase is invalid.")
        witness_after_owner = data.get("witness_after_owner")
        if witness_after_owner is not None and not isinstance(witness_after_owner, str):
            raise ValueError("ranked continuation witness_after_owner must be a string or null.")
        raw_parts = data.get("witness_parts", ())
        if not isinstance(raw_parts, (list, tuple)) or not all(isinstance(x, str) for x in raw_parts):
            raise ValueError("ranked continuation witness_parts must be a list of strings.")
        witness_parts = tuple(raw_parts)
        witness_digest = data.get("witness_digest")
        if witness_digest is not None and not isinstance(witness_digest, str):
            raise ValueError("ranked continuation witness_digest must be a string or null.")
        witness_owners_digest = data.get("witness_owners_digest")
        if witness_owners_digest is not None and not isinstance(witness_owners_digest, str):
            raise ValueError("ranked continuation witness_owners_digest must be a string or null.")
        cursor_active = data.get("cursor_active", True)
        if type(cursor_active) is not bool:
            raise ValueError("ranked continuation cursor_active must be a boolean.")
        trunc_rank = data.get("discovery_truncated_rank")
        if trunc_rank is not None and type(trunc_rank) is not int:
            raise ValueError("ranked continuation discovery_truncated_rank must be an integer or null.")
        trunc_tid = data.get("discovery_truncated_task_id")
        if trunc_tid is not None and not isinstance(trunc_tid, str):
            raise ValueError("ranked continuation discovery_truncated_task_id must be a string or null.")
        raw_gdp = data.get("gather_dep_progress")
        gather_dep_progress: dict[str, Any] | None = None
        if raw_gdp is not None:
            if not isinstance(raw_gdp, Mapping):
                raise ValueError("ranked continuation gather_dep_progress must be an object or null.")
            required_gdp = {
                "task_id",
                "task_revision",
                "ready_generation",
                "gather_id",
                "gather_generation",
                "dep_index",
            }
            if set(raw_gdp) != required_gdp:
                raise ValueError("ranked continuation gather_dep_progress has invalid fields.")
            if (
                not isinstance(raw_gdp["task_id"], str)
                or type(raw_gdp["task_revision"]) is not int
                or type(raw_gdp["ready_generation"]) is not int
                or not isinstance(raw_gdp["gather_id"], str)
                or type(raw_gdp["gather_generation"]) is not int
                or type(raw_gdp["dep_index"]) is not int
                or raw_gdp["dep_index"] < 0
            ):
                raise ValueError("ranked continuation gather_dep_progress field types are invalid.")
            gather_dep_progress = dict(raw_gdp)
        return cls(
            index_revision=data["index_revision"],
            rebuild_generation=data["rebuild_generation"],
            activation_epoch=data["activation_epoch"],
            activation_sequence=data["activation_sequence"],
            after_rank=data["after_rank"],
            after_task_id=data["after_task_id"],
            groups_digest=data.get("groups_digest", ""),
            binding_generation=binding_generation,
            lane=lane,
            admission_role=admission_role,
            free_capacity=free_capacity,
            group_usage_digest=group_usage_digest,
            dependency_task_id=dep_tid,
            dependency_after_index=dep_idx,
            discovery_after_owner=discovery_after_owner,
            discovery_done=discovery_done,
            discovered_buckets=discovered_buckets,
            resolved_heads=resolved_heads,
            witness_phase=witness_phase,
            witness_after_owner=witness_after_owner,
            witness_parts=witness_parts,
            witness_digest=witness_digest,
            witness_owners_digest=witness_owners_digest,
            cursor_active=cursor_active,
            discovery_truncated_rank=trunc_rank,
            discovery_truncated_task_id=trunc_tid,
            gather_dep_progress=gather_dep_progress,
        )


def compute_group_usage_digest(group_gpu_usage: Mapping[str, int] | None) -> str:
    """Compute a deterministic digest for caller Group GPU usage."""
    if not group_gpu_usage:
        return ""
    parts = [f"{k}:{int(v)}" for k, v in sorted(group_gpu_usage.items())]
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]


def advance_groups_digest(running_digest: str | None, group_part: str) -> str:
    """Fold one Group metadata part into a fixed-size 16-hex-char running digest."""
    prefix = "" if running_digest is None else f"{running_digest}|"
    return hashlib.sha256(f"{prefix}{group_part}".encode("utf-8")).hexdigest()[:16]


def _compute_groups_digest(
    cfg: object,
    owners_entries: dict[str, Any],
    *,
    budget: Any | None = None,
    after_owner: str | None = None,
    initial_digest: str | None = None,
    allow_checkpoint: bool = True,
    progress_out: dict[str, Any] | None = None,
    group_cache: dict[str, dict[str, Any]] | None = None,
) -> str | None:
    """Compute bounded sha256 digest of eligibility-changing Group metadata for all active group owners."""
    from ..group_namespace import read_group
    from ..records import normalize_group_record

    running_digest: str | None = initial_digest
    last_owner: str | None = after_owner
    if progress_out is not None:
        progress_out["last_owner"] = last_owner
        progress_out["digest"] = running_digest
    for owner_key, meta in sorted(owners_entries.items()):
        if not isinstance(meta, dict) or meta.get("owner_type") != "group":
            continue
        if after_owner is not None and owner_key <= after_owner:
            continue
        group_name = meta.get("group_name")
        if not isinstance(group_name, str) or not group_name:
            continue
        if (
            allow_checkpoint
            and progress_out is not None
            and last_owner != after_owner
            and getattr(budget, "at_checkpoint_limit", False)
        ):
            raise _ScanBudgetExceeded()
        _charge_operation(budget)
        try:
            gdoc = read_group(cfg.shared_root, group_name, should_request_repair=False)
        except (FileNotFoundError, OSError, ValueError, RuntimeError):
            # Missing or unreadable referenced Group fails closed (P0-8)
            return None
        if group_cache is not None and isinstance(gdoc, dict):
            try:
                group_cache[group_name] = normalize_group_record(gdoc)
            except (ValueError, TypeError, KeyError):
                group_cache.pop(group_name, None)
        group = gdoc.get("group") if isinstance(gdoc, dict) else None
        gmeta = gdoc.get("meta") if isinstance(gdoc, dict) else None
        if not isinstance(group, dict) or not isinstance(gmeta, dict):
            return None
        part = (
            f"{group_name}:{gmeta.get('revision', 0)}:{group.get('dispatch_state')}:"
            f"{group.get('dispatch_epoch', 0)}:{group.get('worker_set_epoch', 0)}"
        )
        running_digest = advance_groups_digest(running_digest, part)
        last_owner = owner_key
        if progress_out is not None:
            progress_out["last_owner"] = last_owner
            progress_out["digest"] = running_digest
    if running_digest is None:
        return hashlib.sha256(b"").hexdigest()[:16]
    return running_digest


def _compute_owners_digest(entries: Mapping[str, Any]) -> str:
    digest_payload = "|".join(f"{key}:{meta.get('revision', 0)}" for key, meta in sorted(entries.items())).encode(
        "utf-8"
    )
    return hashlib.sha256(digest_payload).hexdigest()[:16]


def capture_ready_v3_witness(cfg: object, *, allow_dirty: bool = False) -> dict[str, Any] | None:
    """Capture a bounded, complete snapshot witness of ready_v3 + Group metadata + activation state.

    Returns None if ready_v3 is absent, not active, has pending activation, or has dirty markers.
    """
    state = read_ready_v3_state(cfg)
    if state is None or state.get("state") != "active":
        return None
    if not allow_dirty and has_dirty_markers(cfg):
        return None
    watermark = read_activation_watermark(cfg.shared_root)
    if watermark is None:
        return None
    activation_epoch, activation_sequence = watermark
    try:
        owners_doc = read_ready_v3_owners(cfg, require_present=True)
    except (ReadyV3StorageError, OSError, ValueError):
        return None
    entries = owners_doc.get("entries", {})
    groups_digest = _compute_groups_digest(cfg, entries)
    if groups_digest is None:
        return None
    return {
        "scheduling_model": "ranked_queue_v1",
        "index_revision": int(state["index_revision"]),
        "rebuild_generation": int(state["rebuild_generation"]),
        "owners_revision": int(owners_doc["revision"]),
        "owners_digest": _compute_owners_digest(entries),
        "groups_digest": groups_digest,
        "activation_epoch": activation_epoch,
        "activation_sequence": activation_sequence,
    }


class _ScanBudgetExceeded(Exception):
    """Raised internally when SliceBudget operation/deadline limits trigger during traversal."""


def _charge_operation(budget: Any | None) -> None:
    if budget is None:
        return
    if not budget.can_start_operation():
        raise _ScanBudgetExceeded()
    budget.consume_operation()


def list_matching_buckets(
    cfg: object,
    *,
    machine_name: str,
    lane: str,
    max_width: int | None = None,
    group_predicate: Callable[[str], bool] | None = None,
    budget: Any | None = None,
    after_owner: str | None = None,
    prior_buckets: list[MatchedBucket] | None = None,
    progress_out: dict[str, Any] | None = None,
    owners_doc: Mapping[str, Any] | None = None,
) -> list[MatchedBucket]:
    """Return populated ready_v3 buckets eligible for *machine_name* on *lane*.

    Reads only owners.json + matching owner manifest.json (+ subsets.json when needed),
    performing zero syscalls for empty widths and supporting resumable owner cursors.
    """
    root = cfg.shared_root
    matched: list[MatchedBucket] = list(prior_buckets) if prior_buckets else []
    last_completed_owner: str | None = after_owner
    if progress_out is not None:
        progress_out["after_owner"] = last_completed_owner
        progress_out["buckets"] = list(matched)

    if owners_doc is None:
        _charge_operation(budget)
        owners_doc = read_ready_v3_owners(cfg, require_present=True)

    for owner_key, owner_meta in sorted(owners_doc.get("entries", {}).items()):
        if after_owner is not None and owner_key <= after_owner:
            continue
        if (
            progress_out is not None
            and last_completed_owner != after_owner
            and getattr(budget, "at_checkpoint_limit", False)
        ):
            raise _ScanBudgetExceeded()
        owner_type = owner_meta.get("owner_type")
        group_name: str | None = None
        if owner_type == "group":
            group_name = owner_meta.get("group_name")
            if not isinstance(group_name, str):
                last_completed_owner = owner_key
                if progress_out is not None:
                    progress_out["after_owner"] = last_completed_owner
                continue
            if group_predicate is not None and not group_predicate(group_name):
                last_completed_owner = owner_key
                if progress_out is not None:
                    progress_out["after_owner"] = last_completed_owner
                continue
        elif owner_type == "machine":
            if owner_meta.get("machine_name") != machine_name:
                last_completed_owner = owner_key
                if progress_out is not None:
                    progress_out["after_owner"] = last_completed_owner
                continue
        elif owner_type != "standalone":
            last_completed_owner = owner_key
            if progress_out is not None:
                progress_out["after_owner"] = last_completed_owner
            continue

        _charge_operation(budget)
        manifest = read_owner_manifest(root, owner_key, require_present=True)
        if int(manifest.get("revision", -1)) != owner_meta.get("revision"):
            raise ReadyV3StorageError(
                f"ready_v3 owner manifest revision mismatch for {owner_key!r}: "
                f"catalog={owner_meta.get('revision')!r}, manifest={manifest.get('revision')!r}"
            )
        buckets = manifest.get("buckets", {})
        if not buckets:
            last_completed_owner = owner_key
            if progress_out is not None:
                progress_out["after_owner"] = last_completed_owner
            continue

        subsets_entries: dict[str, Any] | None = None
        owner_matched: list[MatchedBucket] = []
        for bname, bmeta in sorted(buckets.items()):
            if bmeta.get("lane") != lane:
                continue
            width = int(bmeta["width"])
            if max_width is not None and width > max_width:
                continue
            elig = str(bmeta["eligibility_key"])
            if elig == "pool":
                if owner_type != "group":
                    continue
            elif elig.startswith("pin."):
                if elig[len("pin.") :] != machine_name:
                    continue
            elif elig.startswith("subset."):
                if subsets_entries is None:
                    _charge_operation(budget)
                    subsets_doc = read_owner_subsets(root, owner_key, require_present=True)
                    raw_entries = subsets_doc.get("entries")
                    if not isinstance(raw_entries, dict):
                        raise ReadyV3StorageError(f"ready_v3 invalid subsets.json entries for owner {owner_key!r}.")
                    subsets_entries = raw_entries
                sid = elig[len("subset.") :]
                raw_machines = subsets_entries.get(sid)
                if (
                    not isinstance(raw_machines, list)
                    or not raw_machines
                    or not all(isinstance(m, str) for m in raw_machines)
                ):
                    raise ReadyV3StorageError(
                        f"ready_v3 missing or invalid subset {sid!r} for live bucket {owner_key}/{bname}."
                    )
                if machine_name not in raw_machines:
                    continue
            else:
                continue

            raw_bounds = bmeta.get("page_bounds")
            parsed_bounds: list[tuple[int, str, int, str, int]] = []
            if isinstance(raw_bounds, (list, tuple)):
                for pb in raw_bounds:
                    if isinstance(pb, Mapping):
                        parsed_bounds.append(
                            (
                                int(pb["min_rank"]),
                                str(pb["min_task_id"]),
                                int(pb["max_rank"]),
                                str(pb["max_task_id"]),
                                int(pb["entry_count"]),
                            )
                        )
            owner_matched.append(
                MatchedBucket(
                    owner_key=owner_key,
                    bucket_name=bname,
                    bucket_key=f"{owner_key}/{bname}",
                    eligibility_key=elig,
                    lane=lane,
                    width=width,
                    revision=int(bmeta["revision"]),
                    page_count=int(bmeta["page_count"]),
                    entry_count=int(bmeta["entry_count"]),
                    group_name=group_name,
                    page_bounds=tuple(parsed_bounds),
                )
            )
        matched.extend(owner_matched)
        last_completed_owner = owner_key
        if progress_out is not None:
            progress_out["after_owner"] = last_completed_owner
            progress_out["buckets"] = list(matched)
    return matched


def _continuation_encoded_size(cont: RankedContinuation) -> int:
    return len(json.dumps(cont.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def _bucket_lower_bound(
    bucket: MatchedBucket,
    effective_after: tuple[int, str] | None,
    resolved_heads: Mapping[str, tuple[int, int, int | None, str | None]] | None = None,
) -> tuple[int, str] | None:
    """Return the lowest possible (queue_rank, task_id) > effective_after in *bucket*, or None if exhausted."""
    if resolved_heads is not None and bucket.bucket_key in resolved_heads:
        _, _, h_rank, h_tid = resolved_heads[bucket.bucket_key]
        if h_rank is None or h_tid is None:
            return None
        return (int(h_rank), h_tid)
    if len(bucket.page_bounds) == bucket.page_count and bucket.page_count > 0:
        if effective_after is None:
            pb0 = bucket.page_bounds[0]
            return (int(pb0[0]), pb0[1])
        lo, hi = 0, bucket.page_count
        while lo < hi:
            mid = (lo + hi) // 2
            max_key = (int(bucket.page_bounds[mid][2]), bucket.page_bounds[mid][3])
            if max_key <= effective_after:
                lo = mid + 1
            else:
                hi = mid
        if lo >= bucket.page_count:
            return None
        pb = bucket.page_bounds[lo]
        page_min = (int(pb[0]), pb[1])
        return page_min if page_min > effective_after else effective_after
    if effective_after is not None:
        return effective_after
    return (-(2**62), "")


def _trim_continuation_to_budget(cont: RankedContinuation, *, max_bytes: int) -> RankedContinuation:
    """Compact optional caches in *cont* so serialized JSON stays within *max_bytes* without resetting cursor."""
    if _continuation_encoded_size(cont) <= max_bytes:
        return cont

    effective_after = (int(cont.after_rank), cont.after_task_id) if cont.cursor_active else None
    bucket_lbs: dict[str, tuple[int, str] | None] = {
        b.bucket_key: _bucket_lower_bound(b, effective_after, cont.resolved_heads) for b in cont.discovered_buckets
    }

    trimmed = cont
    # Preserve lower-bound heads in resolved_heads when stripping page_bounds so
    # subsequent compaction rounds still know each bucket's rank ordering.
    lb_heads: dict[str, tuple[int, int, int | None, str | None]] = dict(cont.resolved_heads or {})
    for b in cont.discovered_buckets:
        if b.bucket_key not in lb_heads:
            lb = bucket_lbs.get(b.bucket_key)
            if lb is None:
                lb_heads[b.bucket_key] = (b.page_count, 0, None, None)
            elif lb[0] > -(2**62):
                lb_heads[b.bucket_key] = (0, 0, int(lb[0]), lb[1])

    if trimmed.discovered_buckets:
        stripped_buckets = tuple(replace(bucket, page_bounds=()) for bucket in trimmed.discovered_buckets)
        trimmed = replace(
            trimmed,
            discovered_buckets=stripped_buckets,
            resolved_heads=lb_heads or trimmed.resolved_heads,
        )
        if _continuation_encoded_size(trimmed) <= max_bytes:
            return trimmed
    if cont.discovered_buckets:
        active_buckets = [b for b in trimmed.discovered_buckets if bucket_lbs.get(b.bucket_key) is not None]
        active_buckets.sort(key=lambda b: (bucket_lbs[b.bucket_key] or (-(2**62), ""), b.bucket_key))

        prior_tb: tuple[int, str] | None = None
        if cont.discovery_truncated_rank is not None and cont.discovery_truncated_task_id is not None:
            prior_tb = (int(cont.discovery_truncated_rank), cont.discovery_truncated_task_id)

        def _candidate_with_k(k: int, *, include_heads: bool = True) -> RankedContinuation:
            kept = tuple(active_buckets[:k])
            if k < len(active_buckets):
                evicted_lb = bucket_lbs[active_buckets[k].bucket_key]
                if prior_tb is not None and evicted_lb is not None:
                    tb = min(prior_tb, evicted_lb)
                else:
                    tb = evicted_lb or prior_tb
            else:
                tb = prior_tb
            kept_heads: dict[str, tuple[int, int, int | None, str | None]] | None = None
            if include_heads and kept and lb_heads:
                kept_heads = {b.bucket_key: lb_heads[b.bucket_key] for b in kept if b.bucket_key in lb_heads} or None
            return replace(
                trimmed,
                discovered_buckets=kept,
                resolved_heads=kept_heads,
                discovery_done=trimmed.discovery_done if k > 0 else False,
                discovery_after_owner=trimmed.discovery_after_owner,
                discovery_truncated_rank=tb[0] if tb is not None else None,
                discovery_truncated_task_id=tb[1] if tb is not None else None,
            )

        best_cont = _candidate_with_k(0, include_heads=False)
        if _continuation_encoded_size(best_cont) <= max_bytes:
            lo, hi = 0, len(active_buckets)
            while lo <= hi:
                mid = (lo + hi) // 2
                cand = _candidate_with_k(mid, include_heads=True)
                if _continuation_encoded_size(cand) <= max_bytes:
                    best_cont = cand
                    lo = mid + 1
                else:
                    hi = mid - 1
            if len(best_cont.discovered_buckets) == 0 and active_buckets:
                # If 0 buckets fit with resolved_heads, try without resolved_heads.
                cand_no_heads = _candidate_with_k(1, include_heads=False)
                if _continuation_encoded_size(cand_no_heads) <= max_bytes:
                    best_cont = cand_no_heads
        trimmed = best_cont
        if _continuation_encoded_size(trimmed) <= max_bytes:
            return trimmed
    elif trimmed.resolved_heads is not None:
        trimmed = replace(trimmed, resolved_heads=None)
        if _continuation_encoded_size(trimmed) <= max_bytes:
            return trimmed
    if trimmed.witness_parts:
        trimmed = replace(trimmed, witness_parts=())
    return trimmed


@dataclass(frozen=True, slots=True)
class WitnessVerificationContinuation:
    """Resumable cursor for verifying a cached ready_v3 + Group witness under SliceBudget."""

    index_revision: int
    rebuild_generation: int
    owners_revision: int
    owners_digest: str
    activation_epoch: str
    activation_sequence: int
    target_groups_digest: str
    after_owner: str | None = None
    parts: tuple[str, ...] = ()
    digest: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "scheduling_model": "ranked_queue_v1",
            "index_revision": int(self.index_revision),
            "rebuild_generation": int(self.rebuild_generation),
            "owners_revision": int(self.owners_revision),
            "owners_digest": self.owners_digest,
            "activation_epoch": self.activation_epoch,
            "activation_sequence": int(self.activation_sequence),
            "target_groups_digest": self.target_groups_digest,
            "after_owner": self.after_owner,
            "parts": list(self.parts),
        }
        if self.digest is not None:
            out["digest"] = self.digest
        return out

    @classmethod
    def from_dict(cls, data: object) -> "WitnessVerificationContinuation":
        if not isinstance(data, Mapping):
            raise ValueError("witness verification continuation must be a JSON object.")
        if data.get("scheduling_model") != "ranked_queue_v1":
            raise ValueError("witness verification continuation has invalid scheduling_model.")
        parts = data.get("parts", ())
        if not isinstance(parts, (list, tuple)) or not all(isinstance(x, str) for x in parts):
            raise ValueError("witness verification continuation parts must be strings.")
        after_owner = data.get("after_owner")
        if after_owner is not None and not isinstance(after_owner, str):
            raise ValueError("witness verification continuation after_owner must be string or null.")
        digest = data.get("digest")
        if digest is not None and not isinstance(digest, str):
            raise ValueError("witness verification continuation digest must be string or null.")
        return cls(
            index_revision=int(data["index_revision"]),
            rebuild_generation=int(data["rebuild_generation"]),
            owners_revision=int(data["owners_revision"]),
            owners_digest=str(data["owners_digest"]),
            activation_epoch=str(data["activation_epoch"]),
            activation_sequence=int(data["activation_sequence"]),
            target_groups_digest=str(data["target_groups_digest"]),
            after_owner=after_owner,
            parts=tuple(parts),
            digest=digest,
        )


def verify_ready_v3_witness_step(
    cfg: object,
    target_witness: Mapping[str, Any],
    *,
    budget: Any | None = None,
    continuation: WitnessVerificationContinuation | None = None,
    max_continuation_bytes: int | None = None,
) -> dict[str, Any]:
    """Incrementally verify a cached ready_v3 witness, distinguishing budget exhaustion from staleness."""
    if target_witness.get("scheduling_model") != "ranked_queue_v1":
        return {"status": "stale", "continuation": None, "witness": None}
    state = read_ready_v3_state(cfg)
    if state is None or state.get("state") != "active" or has_dirty_markers(cfg):
        return {"status": "stale", "continuation": None, "witness": None}
    watermark = read_activation_watermark(cfg.shared_root)
    if watermark is None:
        return {"status": "stale", "continuation": None, "witness": None}
    activation_epoch, activation_sequence = watermark
    index_rev = int(state["index_revision"])
    rebuild_gen = int(state["rebuild_generation"])
    if (
        index_rev != target_witness.get("index_revision")
        or rebuild_gen != target_witness.get("rebuild_generation")
        or activation_epoch != target_witness.get("activation_epoch")
        or activation_sequence != target_witness.get("activation_sequence")
    ):
        return {"status": "stale", "continuation": None, "witness": None}

    def _bound_wcont(wcont: WitnessVerificationContinuation) -> WitnessVerificationContinuation:
        if max_continuation_bytes is None or max_continuation_bytes <= 0:
            return wcont
        encoded = json.dumps(wcont.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        if len(encoded) <= max_continuation_bytes:
            return wcont
        if wcont.parts:
            return replace(wcont, parts=())
        return wcont

    try:
        _charge_operation(budget)
        owners_doc = read_ready_v3_owners(cfg, require_present=True)
    except _ScanBudgetExceeded:
        fallback = continuation
        if (
            fallback is None
            or fallback.index_revision != index_rev
            or fallback.rebuild_generation != rebuild_gen
            or fallback.activation_epoch != activation_epoch
            or fallback.activation_sequence != activation_sequence
        ):
            fallback = WitnessVerificationContinuation(
                index_revision=index_rev,
                rebuild_generation=rebuild_gen,
                owners_revision=int(target_witness.get("owners_revision", 0)),
                owners_digest=str(target_witness.get("owners_digest", "")),
                activation_epoch=activation_epoch,
                activation_sequence=activation_sequence,
                target_groups_digest=str(target_witness.get("groups_digest", "")),
            )
        return {"status": "budget_reached", "continuation": _bound_wcont(fallback), "witness": None}
    except (ReadyV3StorageError, OSError, ValueError):
        return {"status": "stale", "continuation": None, "witness": None}

    owners_entries = owners_doc.get("entries", {})
    owners_rev = int(owners_doc["revision"])
    owners_digest = _compute_owners_digest(owners_entries)
    if owners_rev != target_witness.get("owners_revision") or owners_digest != target_witness.get("owners_digest"):
        return {"status": "stale", "continuation": None, "witness": None}

    target_groups_digest = str(target_witness.get("groups_digest", ""))
    after_owner: str | None = None
    initial_digest: str | None = None
    if (
        continuation is not None
        and continuation.index_revision == index_rev
        and continuation.rebuild_generation == rebuild_gen
        and continuation.owners_revision == owners_rev
        and continuation.owners_digest == owners_digest
        and continuation.activation_epoch == activation_epoch
        and continuation.activation_sequence == activation_sequence
        and continuation.target_groups_digest == target_groups_digest
    ):
        after_owner = continuation.after_owner
        initial_digest = continuation.digest

    w_prog: dict[str, Any] = {}
    try:
        groups_digest = _compute_groups_digest(
            cfg,
            owners_entries,
            budget=budget,
            after_owner=after_owner,
            initial_digest=initial_digest,
            progress_out=w_prog,
        )
    except _ScanBudgetExceeded:
        next_wcont = WitnessVerificationContinuation(
            index_revision=index_rev,
            rebuild_generation=rebuild_gen,
            owners_revision=owners_rev,
            owners_digest=owners_digest,
            activation_epoch=activation_epoch,
            activation_sequence=activation_sequence,
            target_groups_digest=target_groups_digest,
            after_owner=w_prog.get("last_owner"),
            digest=w_prog.get("digest"),
        )
        return {"status": "budget_reached", "continuation": _bound_wcont(next_wcont), "witness": None}

    if groups_digest is None or groups_digest != target_groups_digest:
        return {"status": "stale", "continuation": None, "witness": None}
    return {
        "status": "verified",
        "continuation": None,
        "witness": {
            "scheduling_model": "ranked_queue_v1",
            "index_revision": index_rev,
            "rebuild_generation": rebuild_gen,
            "owners_revision": owners_rev,
            "owners_digest": owners_digest,
            "groups_digest": groups_digest,
            "activation_epoch": activation_epoch,
            "activation_sequence": activation_sequence,
        },
    }


@dataclass(slots=True)
class _BucketCursor:
    bucket: MatchedBucket
    page_index: int
    entries: list[BucketEntry]
    offset: int
    loaded: bool = False
    has_exact_head: bool = False
    head_key: tuple[int, str] | None = None


def bounded_first_fit_scan(
    cfg: object,
    *,
    machine_name: str,
    lane: str,
    max_width: int | None,
    evaluator: Callable[[MatchedBucket, BucketEntry], str],
    continuation: RankedContinuation | None = None,
    group_predicate: Callable[[str], bool] | None = None,
    max_evaluations: int = 64,
    max_page_reads: int = 64,
    compact_stale: bool = True,
    mutation_fence: Callable[[], None] | None = None,
    budget: Any | None = None,
    dep_state: dict[str, Any] | None = None,
    max_continuation_bytes: int | None = None,
    group_cache: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Merge matching ready_v3 buckets in signed (queue_rank, task_id) order with bounded budget.

    Supports multi-slice resumable witness verification, owner-bucket discovery, and
    per-bucket head resolution so >=256 Group owners and >=65 overlapping-range buckets
    make strict forward progress under SliceBudget without livelock (P0-3, P1-8).
    """

    def _unresolved_result(evaluated_count: int = 0) -> dict[str, Any]:
        if dep_state is not None:
            dep_state["resume_task_id"] = None
            dep_state["resume_index"] = 0
        return {
            "status": "unresolved",
            "selected": None,
            "continuation": None,
            "witness": None,
            "compaction_needed": False,
            "evaluated": evaluated_count,
            "exhausted": False,
        }

    def _finalize_continuation(cont: RankedContinuation) -> RankedContinuation:
        if max_continuation_bytes is not None and max_continuation_bytes > 0:
            return _trim_continuation_to_budget(cont, max_bytes=max_continuation_bytes)
        return cont

    root = cfg.shared_root
    state = read_ready_v3_state(cfg)
    if state is None or state.get("state") != "active" or has_dirty_markers(cfg):
        return _unresolved_result()
    watermark = read_activation_watermark(root)
    if watermark is None:
        return _unresolved_result()
    activation_epoch, activation_sequence = watermark
    try:
        _charge_operation(budget)
        owners_doc = read_ready_v3_owners(cfg, require_present=True)
    except _ScanBudgetExceeded:
        fallback_cont = (
            continuation
            if continuation is not None
            else RankedContinuation(
                index_revision=int(state["index_revision"]),
                rebuild_generation=int(state["rebuild_generation"]),
                activation_epoch=activation_epoch,
                activation_sequence=activation_sequence,
                after_rank=0,
                after_task_id="",
                cursor_active=False,
            )
        )
        return {
            "status": "budget_reached",
            "selected": None,
            "continuation": _finalize_continuation(fallback_cont),
            "witness": None,
            "evaluated": 0,
            "exhausted": False,
        }
    except (ReadyV3StorageError, OSError, ValueError):
        return _unresolved_result()

    owners_entries = owners_doc.get("entries", {})
    owners_digest = _compute_owners_digest(owners_entries)
    index_rev = int(state["index_revision"])
    rebuild_gen = int(state["rebuild_generation"])
    base_witness = {
        "scheduling_model": "ranked_queue_v1",
        "index_revision": index_rev,
        "rebuild_generation": rebuild_gen,
        "owners_revision": int(owners_doc["revision"]),
        "owners_digest": owners_digest,
        "activation_epoch": activation_epoch,
        "activation_sequence": activation_sequence,
    }

    # Check structural watermark alignment of incoming continuation before Group witness work
    valid_continuation: RankedContinuation | None = None
    if continuation is not None:
        if (
            continuation.index_revision == index_rev
            and continuation.rebuild_generation == rebuild_gen
            and continuation.activation_epoch == activation_epoch
            and continuation.activation_sequence == activation_sequence
            and (continuation.witness_owners_digest is None or continuation.witness_owners_digest == owners_digest)
        ):
            valid_continuation = continuation
    if valid_continuation is None and dep_state is not None:
        dep_state["resume_task_id"] = None
        dep_state["resume_index"] = 0

    num_group_owners = sum(1 for m in owners_entries.values() if isinstance(m, dict) and m.get("owner_type") == "group")

    # Phase 4 resumption: complete interrupted post-witness verification before emitting "exhausted"
    if valid_continuation is not None and valid_continuation.witness_phase == "post":
        w_prog: dict[str, Any] = {}
        try:
            post_groups_digest = _compute_groups_digest(
                cfg,
                owners_entries,
                budget=budget,
                after_owner=valid_continuation.witness_after_owner,
                initial_digest=valid_continuation.witness_digest,
                progress_out=w_prog,
            )
        except _ScanBudgetExceeded:
            return {
                "status": "budget_reached",
                "selected": None,
                "continuation": _finalize_continuation(
                    RankedContinuation(
                        index_revision=index_rev,
                        rebuild_generation=rebuild_gen,
                        activation_epoch=activation_epoch,
                        activation_sequence=activation_sequence,
                        groups_digest=valid_continuation.groups_digest,
                        after_rank=valid_continuation.after_rank,
                        after_task_id=valid_continuation.after_task_id,
                        witness_phase="post",
                        witness_after_owner=w_prog.get("last_owner"),
                        witness_digest=w_prog.get("digest"),
                        witness_owners_digest=owners_digest,
                        cursor_active=valid_continuation.cursor_active,
                    )
                ),
                "witness": {**base_witness, "groups_digest": valid_continuation.groups_digest},
                "evaluated": 0,
                "exhausted": False,
            }
        if post_groups_digest is None or post_groups_digest != valid_continuation.groups_digest:
            return _unresolved_result()
        return {
            "status": "exhausted",
            "selected": None,
            "continuation": None,
            "witness": {**base_witness, "groups_digest": post_groups_digest},
            "evaluated": 0,
            "exhausted": True,
        }

    # Phase 1: Complete or resume pre-scan Group witness (or reuse pinned witness when large >=256 Groups)
    remaining_ops = 0
    if budget is not None:
        if hasattr(budget, "remaining_operations"):
            remaining_ops = int(budget.remaining_operations)
        elif hasattr(budget, "policy") and hasattr(budget, "operations_used"):
            remaining_ops = max(0, int(budget.policy.operation_hard_limit) - int(budget.operations_used))
    defer_group_reverify = bool(
        valid_continuation is not None
        and valid_continuation.witness_phase is None
        and valid_continuation.groups_digest
        and (
            valid_continuation.discovery_after_owner is not None
            or valid_continuation.discovery_done
            or (budget is not None and num_group_owners >= max(1, remaining_ops // 2))
        )
    )
    if defer_group_reverify:
        assert valid_continuation is not None
        pre_groups_digest = valid_continuation.groups_digest
    else:
        w_after = (
            valid_continuation.witness_after_owner
            if valid_continuation is not None and valid_continuation.witness_phase == "pre"
            else None
        )
        w_digest = (
            valid_continuation.witness_digest
            if valid_continuation is not None and valid_continuation.witness_phase == "pre"
            else None
        )
        w_prog = {}
        try:
            computed_groups_digest = _compute_groups_digest(
                cfg,
                owners_entries,
                budget=budget,
                after_owner=w_after,
                initial_digest=w_digest,
                # A new pre-scan cursor cannot retain the prior dependency position or
                # compare its original digest. Finish a recheck under the hard limit.
                allow_checkpoint=valid_continuation is None or not valid_continuation.groups_digest,
                progress_out=w_prog,
                group_cache=group_cache,
            )
        except _ScanBudgetExceeded:
            prior_cursor_active = bool(valid_continuation.cursor_active) if valid_continuation else False
            return {
                "status": "budget_reached",
                "selected": None,
                "continuation": _finalize_continuation(
                    RankedContinuation(
                        index_revision=index_rev,
                        rebuild_generation=rebuild_gen,
                        activation_epoch=activation_epoch,
                        activation_sequence=activation_sequence,
                        groups_digest="",
                        after_rank=valid_continuation.after_rank if valid_continuation else 0,
                        after_task_id=valid_continuation.after_task_id if valid_continuation else "",
                        witness_phase="pre",
                        witness_after_owner=w_prog.get("last_owner"),
                        witness_digest=w_prog.get("digest"),
                        witness_owners_digest=owners_digest,
                        cursor_active=prior_cursor_active,
                    )
                ),
                "witness": None,
                "evaluated": 0,
                "exhausted": False,
            }
        if computed_groups_digest is None:
            return _unresolved_result()
        if (
            valid_continuation is not None
            and valid_continuation.witness_phase is None
            and valid_continuation.groups_digest != computed_groups_digest
        ):
            valid_continuation = None
            if dep_state is not None:
                dep_state["resume_task_id"] = None
                dep_state["resume_index"] = 0
        pre_groups_digest = computed_groups_digest

    pre_witness = {**base_witness, "groups_digest": pre_groups_digest}
    effective_after: tuple[int, str] | None = None
    resumed_dep_id: str | None = None
    if valid_continuation is not None and valid_continuation.cursor_active:
        effective_after = (int(valid_continuation.after_rank), valid_continuation.after_task_id)
        resumed_dep_id = valid_continuation.dependency_task_id

    # Phase 2: Complete or resume matching bucket discovery across owners (P0-3 Trace A)
    multi_slice_discovery = False
    if valid_continuation is not None and valid_continuation.discovery_done:
        buckets = list(valid_continuation.discovered_buckets)
        multi_slice_discovery = True
    else:
        disc_after = valid_continuation.discovery_after_owner if valid_continuation is not None else None
        disc_prior = list(valid_continuation.discovered_buckets) if valid_continuation is not None else []
        if disc_after is not None:
            multi_slice_discovery = True
        disc_prog: dict[str, Any] = {}
        try:
            buckets = list_matching_buckets(
                cfg,
                machine_name=machine_name,
                lane=lane,
                max_width=max_width,
                group_predicate=group_predicate,
                budget=budget,
                after_owner=disc_after,
                prior_buckets=disc_prior,
                progress_out=disc_prog,
                owners_doc=owners_doc,
            )
        except _ScanBudgetExceeded:
            prior_cursor_active = bool(valid_continuation.cursor_active) if valid_continuation else False
            mid_cont = RankedContinuation(
                index_revision=index_rev,
                rebuild_generation=rebuild_gen,
                activation_epoch=activation_epoch,
                activation_sequence=activation_sequence,
                groups_digest=pre_groups_digest,
                after_rank=valid_continuation.after_rank if valid_continuation else 0,
                after_task_id=valid_continuation.after_task_id if valid_continuation else "",
                dependency_task_id=resumed_dep_id,
                dependency_after_index=valid_continuation.dependency_after_index if valid_continuation else 0,
                discovery_after_owner=disc_prog.get("after_owner"),
                discovery_done=False,
                discovered_buckets=tuple(disc_prog.get("buckets", ())),
                resolved_heads=valid_continuation.resolved_heads if valid_continuation else None,
                witness_owners_digest=owners_digest,
                cursor_active=prior_cursor_active,
                discovery_truncated_rank=(
                    valid_continuation.discovery_truncated_rank if valid_continuation is not None else None
                ),
                discovery_truncated_task_id=(
                    valid_continuation.discovery_truncated_task_id if valid_continuation is not None else None
                ),
            )
            return {
                "status": "budget_reached",
                "selected": None,
                "continuation": _finalize_continuation(mid_cont),
                "witness": pre_witness,
                "evaluated": 0,
                "exhausted": False,
            }
        except (ReadyV3StorageError, OSError, ValueError):
            return _unresolved_result()

    heap: list[tuple[int, str, bool, int]] = []
    cursors: list[_BucketCursor] = []
    page_reads = 0
    resolved_new_head = False
    page_budget_hit = False
    record_budget_hit = False
    storage_error = False

    def _entry_after_cursor(entry: BucketEntry) -> bool:
        if effective_after is None:
            return True
        sk = entry.sort_key()
        if sk > effective_after:
            return True
        return resumed_dep_id is not None and sk == effective_after and entry.task_id == resumed_dep_id

    def _read_page_checked(bucket: MatchedBucket, p_idx: int) -> list[BucketEntry] | None:
        nonlocal page_reads, page_budget_hit, storage_error
        if page_reads >= max_page_reads or (budget is not None and not budget.can_start_operation()):
            page_budget_hit = True
            return None
        exp_count = bucket.page_bounds[p_idx][4] if p_idx < len(bucket.page_bounds) else None
        try:
            page_reads += 1
            if budget is not None:
                budget.consume_operation()
            return read_bucket_page(
                root,
                bucket.owner_key,
                bucket.bucket_name,
                p_idx,
                expected_revision=bucket.revision,
                expected_entry_count=exp_count,
            )
        except (ReadyV3StorageError, OSError, ValueError):
            storage_error = True
            return None

    def _seek_start_page(bucket: MatchedBucket) -> int:
        if effective_after is None or len(bucket.page_bounds) != bucket.page_count:
            return 0
        lo, hi = 0, bucket.page_count
        while lo < hi:
            mid = (lo + hi) // 2
            max_key = (bucket.page_bounds[mid][2], bucket.page_bounds[mid][3])
            if max_key < effective_after or (resumed_dep_id is None and max_key == effective_after):
                lo = mid + 1
            else:
                hi = mid
        return lo

    def _push_next_page(idx: int) -> None:
        cur = cursors[idx]
        while cur.page_index < cur.bucket.page_count:
            if len(cur.bucket.page_bounds) == cur.bucket.page_count:
                pb = cur.bucket.page_bounds[cur.page_index]
                page_min = (pb[0], pb[1])
                if effective_after is not None and page_min <= effective_after:
                    lb_rank, lb_tid = effective_after
                else:
                    lb_rank, lb_tid = page_min
                cur.has_exact_head = False
                cur.head_key = None
                heapq.heappush(heap, (int(lb_rank), lb_tid, False, idx))
                return
            first_entries = _read_page_checked(cur.bucket, cur.page_index)
            if first_entries is None:
                if page_budget_hit:
                    cur.has_exact_head = False
                    cur.head_key = None
                    heapq.heappush(heap, (effective_after[0] if effective_after else -(2**62), "", False, idx))
                return
            cur.entries = first_entries
            cur.offset = 0
            cur.loaded = True
            while cur.offset < len(cur.entries) and not _entry_after_cursor(cur.entries[cur.offset]):
                cur.offset += 1
            if cur.offset < len(cur.entries):
                e = cur.entries[cur.offset]
                cur.has_exact_head = True
                cur.head_key = (int(e.queue_rank), e.task_id)
                heapq.heappush(heap, (int(e.queue_rank), e.task_id, True, idx))
                return
            cur.page_index += 1
            cur.loaded = False
            cur.entries = []
            cur.offset = 0
            cur.has_exact_head = True
            cur.head_key = None

    prior_resolved_heads = valid_continuation.resolved_heads if valid_continuation else None
    bucket_start_idx = len(buckets)
    for idx_in_buckets, bucket in enumerate(buckets):
        if bucket.page_count <= 0:
            continue
        prev_head = prior_resolved_heads.get(bucket.bucket_key) if prior_resolved_heads else None
        if prev_head is not None:
            p_idx, off, h_rank, h_tid = prev_head
            if h_rank is None or h_tid is None or p_idx >= bucket.page_count:
                cursors.append(
                    _BucketCursor(
                        bucket=bucket,
                        page_index=bucket.page_count,
                        entries=[],
                        offset=0,
                        loaded=False,
                        has_exact_head=True,
                        head_key=None,
                    )
                )
                continue
            cursor_idx = len(cursors)
            cursors.append(
                _BucketCursor(
                    bucket=bucket,
                    page_index=p_idx,
                    entries=[],
                    offset=off,
                    loaded=False,
                    has_exact_head=True,
                    head_key=(int(h_rank), h_tid),
                )
            )
            heapq.heappush(heap, (int(h_rank), h_tid, False, cursor_idx))
            continue

        start_page = _seek_start_page(bucket)
        if start_page >= bucket.page_count:
            cursors.append(
                _BucketCursor(
                    bucket=bucket,
                    page_index=bucket.page_count,
                    entries=[],
                    offset=0,
                    loaded=False,
                    has_exact_head=True,
                    head_key=None,
                )
            )
            continue
        if (
            len(bucket.page_bounds) != bucket.page_count
            and resolved_new_head
            and getattr(budget, "at_checkpoint_limit", False)
        ):
            page_budget_hit = True
            bucket_start_idx = idx_in_buckets
            break
        cursor_idx = len(cursors)
        cursors.append(_BucketCursor(bucket=bucket, page_index=start_page, entries=[], offset=0, loaded=False))
        _push_next_page(cursor_idx)
        if cursors[cursor_idx].has_exact_head:
            resolved_new_head = True
        if storage_error:
            return _unresolved_result()
        if page_budget_hit:
            bucket_start_idx = idx_in_buckets + 1
            break

    evaluated = 0
    selected_pair: tuple[MatchedBucket, BucketEntry] | None = None
    last_entry: BucketEntry | None = None
    dep_paused_entry: BucketEntry | None = None
    stale_by_bucket: dict[str, list[tuple[str, int]]] = {}
    unresolved = False
    truncated_bound: tuple[int, str] | None = None
    if (
        valid_continuation is not None
        and valid_continuation.discovery_truncated_rank is not None
        and valid_continuation.discovery_truncated_task_id is not None
    ):
        truncated_bound = (
            int(valid_continuation.discovery_truncated_rank),
            valid_continuation.discovery_truncated_task_id,
        )
    truncated_exhausted = False

    while heap and not page_budget_hit and not record_budget_hit and not storage_error:
        rank, tid, is_loaded, idx = heapq.heappop(heap)
        if truncated_bound is not None and (rank, tid) > truncated_bound:
            heapq.heappush(heap, (rank, tid, is_loaded, idx))
            truncated_exhausted = True
            break
        cur = cursors[idx]
        if not is_loaded:
            # Reloading a saved head only reconstructs the heap. Yield after fresh progress.
            resolving_head = not cur.has_exact_head
            if resolving_head and resolved_new_head and getattr(budget, "at_checkpoint_limit", False):
                heapq.heappush(heap, (rank, tid, False, idx))
                page_budget_hit = True
                break
            saved_offset = cur.offset
            loaded_entries = _read_page_checked(cur.bucket, cur.page_index)
            if loaded_entries is None:
                if page_budget_hit:
                    heapq.heappush(heap, (rank, tid, False, idx))
                elif storage_error:
                    unresolved = True
                break
            cur.entries = loaded_entries
            cur.offset = min(saved_offset, len(cur.entries))
            cur.loaded = True
            while cur.offset < len(cur.entries) and not _entry_after_cursor(cur.entries[cur.offset]):
                cur.offset += 1
            if cur.offset < len(cur.entries):
                nxt = cur.entries[cur.offset]
                cur.has_exact_head = True
                cur.head_key = (int(nxt.queue_rank), nxt.task_id)
                heapq.heappush(heap, (int(nxt.queue_rank), nxt.task_id, True, idx))
            else:
                cur.page_index += 1
                cur.loaded = False
                cur.entries = []
                cur.offset = 0
                cur.has_exact_head = True
                cur.head_key = None
                _push_next_page(idx)
            if resolving_head and cur.has_exact_head:
                resolved_new_head = True
            continue

        if evaluated >= max_evaluations or (budget is not None and not budget.can_start_record()):
            heapq.heappush(heap, (rank, tid, True, idx))
            record_budget_hit = True
            break

        entry = cur.entries[cur.offset]
        cur.offset += 1
        evaluated += 1
        if budget is not None:
            budget.consume_record()
        verdict = evaluator(cur.bucket, entry)
        if verdict == "select":
            selected_pair = (cur.bucket, entry)
            break
        if verdict == "budget_reached":
            # Undo offset advance so paused dependency resumes cleanly at *entry*
            cur.offset -= 1
            heapq.heappush(heap, (rank, tid, True, idx))
            dep_paused_entry = entry
            record_budget_hit = True
            break
        last_entry = entry
        if verdict == "stale":
            stale_by_bucket.setdefault(cur.bucket.bucket_key, []).append((entry.task_id, entry.ready_gen))
        elif verdict == "stop_unresolved":
            unresolved = True
            break
        if cur.offset < len(cur.entries):
            nxt = cur.entries[cur.offset]
            cur.has_exact_head = True
            cur.head_key = (int(nxt.queue_rank), nxt.task_id)
            heapq.heappush(heap, (int(nxt.queue_rank), nxt.task_id, True, idx))
        else:
            cur.page_index += 1
            cur.loaded = False
            cur.entries = []
            cur.offset = 0
            cur.has_exact_head = True
            cur.head_key = None
            _push_next_page(idx)

    if unresolved or storage_error:
        return _unresolved_result(evaluated)

    exhausted = (
        selected_pair is None
        and bucket_start_idx >= len(buckets)
        and not heap
        and not page_budget_hit
        and not record_budget_hit
        and not truncated_exhausted
        and truncated_bound is None
    )

    # Phase 4: Post-scan witness revalidation BEFORE compaction so compaction's index_revision bump
    # does not falsely invalidate an exhausted scan's pre/post witness match!
    post_witness: dict[str, Any] | None = None
    if exhausted:
        try:
            if getattr(budget, "at_checkpoint_limit", False):
                raise _ScanBudgetExceeded()
            # Must check fresh state, dirty, watermark, owners, AND bounded Groups digest
            end_state = read_ready_v3_state(cfg)
            end_watermark = read_activation_watermark(root)
            if (
                end_state is None
                or end_state.get("state") != "active"
                or has_dirty_markers(cfg)
                or end_watermark is None
                or int(end_state["index_revision"]) != index_rev
                or int(end_state["rebuild_generation"]) != rebuild_gen
                or end_watermark != (activation_epoch, activation_sequence)
            ):
                return _unresolved_result(evaluated)
            _charge_operation(budget)
            end_owners = read_ready_v3_owners(cfg, require_present=True)
        except _ScanBudgetExceeded:
            return {
                "status": "budget_reached",
                "selected": None,
                "continuation": _finalize_continuation(
                    RankedContinuation(
                        index_revision=index_rev,
                        rebuild_generation=rebuild_gen,
                        activation_epoch=activation_epoch,
                        activation_sequence=activation_sequence,
                        groups_digest=pre_groups_digest,
                        after_rank=int(last_entry.queue_rank) if last_entry else 0,
                        after_task_id=last_entry.task_id if last_entry else "",
                        witness_phase="post",
                        witness_after_owner=None,
                        witness_parts=(),
                        witness_owners_digest=owners_digest,
                        cursor_active=bool(last_entry is not None),
                    )
                ),
                "witness": pre_witness,
                "evaluated": evaluated,
                "exhausted": False,
            }
        except (ReadyV3StorageError, OSError, ValueError):
            return _unresolved_result(evaluated)
        if _compute_owners_digest(end_owners.get("entries", {})) != owners_digest or int(end_owners["revision"]) != int(
            owners_doc["revision"]
        ):
            return _unresolved_result(evaluated)

        w_prog = {}
        try:
            post_groups_digest = _compute_groups_digest(
                cfg,
                end_owners.get("entries", {}),
                budget=budget,
                progress_out=w_prog,
            )
        except _ScanBudgetExceeded:
            return {
                "status": "budget_reached",
                "selected": None,
                "continuation": _finalize_continuation(
                    RankedContinuation(
                        index_revision=index_rev,
                        rebuild_generation=rebuild_gen,
                        activation_epoch=activation_epoch,
                        activation_sequence=activation_sequence,
                        groups_digest=pre_groups_digest,
                        after_rank=int(last_entry.queue_rank) if last_entry else 0,
                        after_task_id=last_entry.task_id if last_entry else "",
                        witness_phase="post",
                        witness_after_owner=w_prog.get("last_owner"),
                        witness_digest=w_prog.get("digest"),
                        witness_owners_digest=owners_digest,
                        cursor_active=bool(last_entry is not None),
                    )
                ),
                "witness": pre_witness,
                "evaluated": evaluated,
                "exhausted": False,
            }
        if post_groups_digest is None or post_groups_digest != pre_groups_digest:
            return _unresolved_result(evaluated)
        post_witness = {**base_witness, "groups_digest": post_groups_digest}

    # Chained page compaction when dead entries exceed threshold (§5.1)
    compacted_buckets = 0
    compaction_needed = False
    if compact_stale:
        for bkey, stale_list in stale_by_bucket.items():
            if len(stale_list) > COMPACTION_DEAD_THRESHOLD:
                if compact_bucket_stale_entries(cfg, bkey, stale_list, mutation_fence=mutation_fence) > 0:
                    compacted_buckets += 1
    else:
        compaction_needed = any(len(stale_list) > COMPACTION_DEAD_THRESHOLD for stale_list in stale_by_bucket.values())

    if selected_pair is not None:
        return {
            "status": "selected",
            "selected": selected_pair,
            "continuation": None,
            "witness": pre_witness,
            "compaction_needed": compaction_needed,
            "evaluated": evaluated,
            "exhausted": False,
        }

    if exhausted:
        if compacted_buckets > 0:
            final_witness = capture_ready_v3_witness(cfg)
            if (
                final_witness is None
                or final_witness["index_revision"] != pre_witness["index_revision"] + compacted_buckets
                or final_witness["rebuild_generation"] != pre_witness["rebuild_generation"]
                or final_witness["groups_digest"] != pre_witness["groups_digest"]
                or final_witness["activation_epoch"] != pre_witness["activation_epoch"]
                or final_witness["activation_sequence"] != pre_witness["activation_sequence"]
            ):
                return _unresolved_result(evaluated)
        else:
            final_witness = post_witness
        return {
            "status": "exhausted",
            "selected": None,
            "continuation": None,
            "witness": final_witness,
            "compaction_needed": compaction_needed,
            "evaluated": evaluated,
            "exhausted": True,
        }

    # Preserve resolved per-bucket heads so >=65 overlapping buckets converge strictly without repeat livelock
    next_resolved_heads: dict[str, tuple[int, int, int | None, str | None]] = {}
    if prior_resolved_heads and bucket_start_idx < len(buckets):
        for rem_b in buckets[bucket_start_idx:]:
            if rem_b.bucket_key in prior_resolved_heads:
                next_resolved_heads[rem_b.bucket_key] = prior_resolved_heads[rem_b.bucket_key]
    for cur in cursors:
        bkey = cur.bucket.bucket_key
        if cur.page_index >= cur.bucket.page_count:
            next_resolved_heads[bkey] = (cur.bucket.page_count, 0, None, None)
        elif cur.loaded and cur.offset < len(cur.entries):
            e = cur.entries[cur.offset]
            next_resolved_heads[bkey] = (cur.page_index, cur.offset, int(e.queue_rank), e.task_id)
        elif cur.has_exact_head and cur.head_key is not None:
            next_resolved_heads[bkey] = (cur.page_index, cur.offset, int(cur.head_key[0]), cur.head_key[1])

    # If truncated discovery finished its kept prefix, start a fresh discovery pass past the advanced cursor.
    reset_for_next_truncated_pass = bool(
        (
            truncated_exhausted
            or (truncated_bound is not None and not heap and not page_budget_hit and not record_budget_hit)
        )
        and dep_paused_entry is None
    )
    if reset_for_next_truncated_pass:
        cache_buckets = ()
        cache_done = False
        next_resolved_heads = {}
        next_trunc_rank: int | None = None
        next_trunc_tid: str | None = None
    else:
        cache_buckets = tuple(buckets) if (multi_slice_discovery or page_budget_hit or num_group_owners > 64) else ()
        cache_done = bool(cache_buckets)
        next_trunc_rank = truncated_bound[0] if (truncated_bound is not None and cache_done) else None
        next_trunc_tid = truncated_bound[1] if (truncated_bound is not None and cache_done) else None

    if dep_paused_entry is not None and dep_state is not None:
        next_cont: RankedContinuation | None = RankedContinuation(
            index_revision=pre_witness["index_revision"],
            rebuild_generation=pre_witness["rebuild_generation"],
            activation_epoch=pre_witness["activation_epoch"],
            activation_sequence=pre_witness["activation_sequence"],
            groups_digest=pre_witness["groups_digest"],
            after_rank=int(dep_paused_entry.queue_rank),
            after_task_id=dep_paused_entry.task_id,
            dependency_task_id=dep_paused_entry.task_id,
            dependency_after_index=int(dep_state.get("paused_index", 0)),
            discovery_done=cache_done,
            discovered_buckets=cache_buckets,
            resolved_heads=next_resolved_heads or None,
            witness_owners_digest=owners_digest,
            cursor_active=True,
            discovery_truncated_rank=next_trunc_rank,
            discovery_truncated_task_id=next_trunc_tid,
        )
    elif last_entry is not None:
        next_cont = RankedContinuation(
            index_revision=pre_witness["index_revision"],
            rebuild_generation=pre_witness["rebuild_generation"],
            activation_epoch=pre_witness["activation_epoch"],
            activation_sequence=pre_witness["activation_sequence"],
            groups_digest=pre_witness["groups_digest"],
            after_rank=int(last_entry.queue_rank),
            after_task_id=last_entry.task_id,
            discovery_done=cache_done,
            discovered_buckets=cache_buckets,
            resolved_heads=next_resolved_heads or None,
            witness_owners_digest=owners_digest,
            cursor_active=True,
            discovery_truncated_rank=next_trunc_rank,
            discovery_truncated_task_id=next_trunc_tid,
        )
    else:
        prior_cursor_active = bool(valid_continuation.cursor_active) if valid_continuation else False
        next_cont = RankedContinuation(
            index_revision=pre_witness["index_revision"],
            rebuild_generation=pre_witness["rebuild_generation"],
            activation_epoch=pre_witness["activation_epoch"],
            activation_sequence=pre_witness["activation_sequence"],
            groups_digest=pre_witness["groups_digest"],
            after_rank=valid_continuation.after_rank if valid_continuation else 0,
            after_task_id=valid_continuation.after_task_id if valid_continuation else "",
            dependency_task_id=resumed_dep_id,
            dependency_after_index=valid_continuation.dependency_after_index if valid_continuation else 0,
            discovery_done=cache_done,
            discovered_buckets=cache_buckets,
            resolved_heads=next_resolved_heads or None,
            witness_owners_digest=owners_digest,
            cursor_active=prior_cursor_active,
            discovery_truncated_rank=next_trunc_rank,
            discovery_truncated_task_id=next_trunc_tid,
        )
    next_cont = _finalize_continuation(next_cont)
    return {
        "status": "budget_reached",
        "selected": None,
        "continuation": next_cont,
        "witness": pre_witness,
        "compaction_needed": compaction_needed,
        "evaluated": evaluated,
        "exhausted": False,
    }
