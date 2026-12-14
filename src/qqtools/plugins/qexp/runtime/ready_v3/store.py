"""Sidecar ready_v3 persistence, write-ahead dirty markers, compaction, rebuild, and crash recovery."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from ..locks import (
    ready_v3_catalog_lock,
    schema_lock,
    schema_writer_lock,
    sorted_ready_v3_bucket_locks,
    sorted_ready_v3_owner_locks,
    task_locks,
)
from ..paths import shared_paths, submission_path, task_path
from ..records import TaskRecord, new_id, utc_now
from ..store import atomic_replace, check_mutation_fence, fenced_mutations, read_json, sync_directory_fenced
from .layout import (
    COMPACTION_DEAD_THRESHOLD,
    MAX_PAGE_BYTES,
    MAX_PAGE_ENTRIES,
    MAX_SUBSETS_PER_OWNER,
    READY_V3_SCHEMA_VERSION,
    BucketAddress,
    bucket_address_for_task,
    bucket_lock_id,
    parse_bucket_key,
    ready_v3_bucket_page_path,
    ready_v3_build_path,
    ready_v3_compaction_cursor_path,
    ready_v3_dirty_dir,
    ready_v3_dirty_marker_path,
    ready_v3_owner_dir,
    ready_v3_owner_manifest_path,
    ready_v3_owner_subsets_path,
    ready_v3_owners_path,
    ready_v3_recovery_cursor_path,
    ready_v3_root,
    ready_v3_state_path,
    task_is_ready_v3_indexable,
)


class ReadyV3StorageError(RuntimeError):
    """Raised when active ready_v3 state, catalog, manifest, or page evidence is missing or corrupt."""


@dataclass(frozen=True, slots=True)
class BucketEntry:
    queue_rank: int
    task_id: str
    ready_gen: int

    def sort_key(self) -> tuple[int, str]:
        return (int(self.queue_rank), self.task_id)

    def to_dict(self) -> dict[str, Any]:
        return {"queue_rank": int(self.queue_rank), "task_id": self.task_id, "ready_gen": int(self.ready_gen)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BucketEntry":
        rank = data["queue_rank"]
        task_id = data["task_id"]
        ready_gen = data["ready_gen"]
        if type(rank) is not int or not isinstance(task_id, str) or type(ready_gen) is not int:
            raise ValueError(f"Invalid ready_v3 bucket entry: {data!r}")
        return cls(queue_rank=rank, task_id=task_id, ready_gen=ready_gen)


@dataclass(frozen=True, slots=True)
class BucketMutation:
    task_id: str
    old_bucket_key: str | None
    new_bucket: BucketAddress | None
    new_entry: BucketEntry | None


def read_ready_v3_state(cfg: object) -> dict[str, Any] | None:
    path = ready_v3_state_path(cfg.shared_root)
    if not path.exists():
        return None
    try:
        doc = read_json(path)
        body = doc.get("ready_v3") if isinstance(doc, dict) else None
        if not isinstance(body, dict):
            return None
        if body.get("schema_version") != READY_V3_SCHEMA_VERSION:
            return None
        if body.get("state") not in {"active", "dirty", "building", "rebuilding", "degraded"}:
            return None
        if type(body.get("index_revision")) is not int or type(body.get("rebuild_generation")) is not int:
            return None
        return body
    except (OSError, ValueError):
        return None


def read_ready_v3_owners(cfg: object, *, require_present: bool = False) -> dict[str, Any]:
    path = ready_v3_owners_path(cfg.shared_root)
    if not path.exists():
        if require_present:
            raise ReadyV3StorageError(f"Missing ready_v3 owners catalog at {path}")
        return {"schema_version": READY_V3_SCHEMA_VERSION, "revision": 0, "entries": {}}
    try:
        doc = read_json(path)
    except (OSError, ValueError) as exc:
        raise ReadyV3StorageError(f"Unreadable ready_v3 owners catalog at {path}: {exc}") from exc
    body = doc.get("owners") if isinstance(doc, dict) else None
    if not isinstance(body, dict) or not isinstance(body.get("entries"), dict):
        raise ReadyV3StorageError(f"Corrupt ready_v3 owners catalog at {path}")
    return body


def read_owner_manifest(root: Path, owner_key: str, *, require_present: bool = False) -> dict[str, Any]:
    path = ready_v3_owner_manifest_path(root, owner_key)
    if not path.exists():
        if require_present:
            raise ReadyV3StorageError(f"Missing ready_v3 owner manifest at {path}")
        return {"schema_version": READY_V3_SCHEMA_VERSION, "owner_key": owner_key, "revision": 0, "buckets": {}}
    try:
        doc = read_json(path)
    except (OSError, ValueError) as exc:
        raise ReadyV3StorageError(f"Unreadable ready_v3 owner manifest at {path}: {exc}") from exc
    body = doc.get("manifest") if isinstance(doc, dict) else None
    if not isinstance(body, dict) or not isinstance(body.get("buckets"), dict):
        raise ReadyV3StorageError(f"Corrupt ready_v3 owner manifest at {path}")
    return body


def read_owner_subsets(root: Path, owner_key: str, *, require_present: bool = False) -> dict[str, Any]:
    path = ready_v3_owner_subsets_path(root, owner_key)
    if not path.exists():
        if require_present:
            raise ReadyV3StorageError(f"Missing ready_v3 owner subsets at {path}")
        return {"schema_version": READY_V3_SCHEMA_VERSION, "revision": 0, "entries": {}}
    try:
        doc = read_json(path)
    except (OSError, ValueError) as exc:
        raise ReadyV3StorageError(f"Unreadable ready_v3 owner subsets at {path}: {exc}") from exc
    body = doc.get("subsets") if isinstance(doc, dict) else None
    if not isinstance(body, dict) or not isinstance(body.get("entries"), dict):
        raise ReadyV3StorageError(f"Corrupt ready_v3 owner subsets at {path}")
    return body


def read_bucket_page(
    root: Path,
    owner_key: str,
    bucket_name: str,
    page_index: int,
    *,
    expected_revision: int | None = None,
    expected_entry_count: int | None = None,
) -> list[BucketEntry]:
    if expected_revision is not None:
        path = ready_v3_bucket_page_path(root, owner_key, bucket_name, page_index, revision=expected_revision)
        if not path.exists():
            # Fallback to legacy unversioned filename only if revision-tagged file does not exist
            legacy_path = ready_v3_bucket_page_path(root, owner_key, bucket_name, page_index)
            if legacy_path.exists():
                path = legacy_path
            else:
                raise ReadyV3StorageError(f"Missing ready_v3 bucket page at {path}")
    else:
        path = ready_v3_bucket_page_path(root, owner_key, bucket_name, page_index)
        if not path.exists():
            raise ReadyV3StorageError(f"Missing ready_v3 bucket page at {path}")
    try:
        doc = read_json(path)
    except (OSError, ValueError) as exc:
        raise ReadyV3StorageError(f"Unreadable ready_v3 bucket page at {path}: {exc}") from exc
    body = doc.get("page") if isinstance(doc, dict) else None
    if not isinstance(body, dict) or not isinstance(body.get("entries"), list):
        raise ReadyV3StorageError(f"Corrupt ready_v3 bucket page at {path}")
    expected_bkey = f"{owner_key}/{bucket_name}"
    if body.get("bucket_key") != expected_bkey or body.get("page_index") != page_index:
        raise ReadyV3StorageError(f"Mismatched ready_v3 bucket page metadata at {path}")
    if expected_revision is not None and body.get("revision") != expected_revision:
        raise ReadyV3StorageError(
            f"Stale ready_v3 bucket page revision at {path}: expected {expected_revision}, got {body.get('revision')}"
        )
    entries = [BucketEntry.from_dict(item) for item in body["entries"]]
    if expected_entry_count is not None and len(entries) != expected_entry_count:
        raise ReadyV3StorageError(
            f"Mismatched ready_v3 page entry count at {path}: expected {expected_entry_count}, got {len(entries)}"
        )
    return entries


def _read_all_bucket_entries(
    root: Path,
    owner_key: str,
    bucket_name: str,
    page_count: int,
    *,
    expected_revision: int | None = None,
    page_bounds: list[dict[str, Any]] | None = None,
) -> list[BucketEntry]:
    entries: list[BucketEntry] = []
    for idx in range(max(page_count, 0)):
        exp_count = (
            int(page_bounds[idx]["entry_count"])
            if isinstance(page_bounds, list) and idx < len(page_bounds) and "entry_count" in page_bounds[idx]
            else None
        )
        entries.extend(
            read_bucket_page(
                root,
                owner_key,
                bucket_name,
                idx,
                expected_revision=expected_revision,
                expected_entry_count=exp_count,
            )
        )
    return entries


def _split_entries_into_pages(
    bucket_key: str,
    entries: list[BucketEntry],
    revision: int,
) -> list[dict[str, Any]]:
    """Split sorted BucketEntry items into byte-bounded (<64 KiB on disk) pages."""
    ordered = sorted(entries, key=lambda item: item.sort_key())
    if not ordered:
        return []
    pages: list[dict[str, Any]] = []
    current: list[dict[str, Any]] = []
    # Match atomic_replace's indent=2, sort_keys=True encoding with conservative header overhead
    base_overhead = 512
    current_bytes = base_overhead
    for entry in ordered:
        raw = entry.to_dict()
        entry_bytes = len(json.dumps(raw, indent=2, sort_keys=True).encode("utf-8")) + 16
        if current and (len(current) >= MAX_PAGE_ENTRIES or current_bytes + entry_bytes > MAX_PAGE_BYTES):
            pages.append(
                {
                    "page": {
                        "schema_version": READY_V3_SCHEMA_VERSION,
                        "bucket_key": bucket_key,
                        "page_index": len(pages),
                        "revision": revision,
                        "entries": current,
                    }
                }
            )
            current = [raw]
            current_bytes = base_overhead + entry_bytes
        else:
            current.append(raw)
            current_bytes += entry_bytes
    if current:
        pages.append(
            {
                "page": {
                    "schema_version": READY_V3_SCHEMA_VERSION,
                    "bucket_key": bucket_key,
                    "page_index": len(pages),
                    "revision": revision,
                    "entries": current,
                }
            }
        )
    return pages


def _write_bucket_pages(
    root: Path,
    owner_key: str,
    bucket_name: str,
    entries: list[BucketEntry],
    *,
    previous_page_count: int,
    revision: int,
) -> tuple[int, list[dict[str, Any]]]:
    """Write an immutable page generation tagged with `revision` without touching prior generation files.

    Old generation files MUST only be unlinked by the caller AFTER manifest.json is atomically replaced.
    """
    _ = previous_page_count  # Retained in signature for callers; cleanup happens post-manifest!
    bucket_key = f"{owner_key}/{bucket_name}"
    pages = _split_entries_into_pages(bucket_key, entries, revision)
    page_bounds: list[dict[str, Any]] = []
    for idx, page_doc in enumerate(pages):
        path = ready_v3_bucket_page_path(root, owner_key, bucket_name, idx, revision=revision)
        atomic_replace(path, page_doc)
        p_entries = page_doc["page"]["entries"]
        page_bounds.append(
            {
                "min_rank": int(p_entries[0]["queue_rank"]),
                "min_task_id": str(p_entries[0]["task_id"]),
                "max_rank": int(p_entries[-1]["queue_rank"]),
                "max_task_id": str(p_entries[-1]["task_id"]),
                "entry_count": len(p_entries),
            }
        )
    buckets_dir = ready_v3_owner_dir(root, owner_key) / "buckets"
    if buckets_dir.exists():
        sync_directory_fenced(buckets_dir)
    return len(pages), page_bounds


def _cleanup_old_bucket_pages(
    root: Path,
    owner_key: str,
    bucket_name: str,
    *,
    previous_revision: int,
    previous_page_count: int,
    skip_revision: int | None = None,
    mutation_fence: Callable[[], None] | None = None,
) -> None:
    """Remove superseded page files ONLY after complete metadata publication is durable."""
    if previous_page_count <= 0:
        return
    with fenced_mutations(root, mutation_fence):
        for idx in range(previous_page_count):
            if previous_revision > 0 and (skip_revision is None or previous_revision != skip_revision):
                p_rev = ready_v3_bucket_page_path(root, owner_key, bucket_name, idx, revision=previous_revision)
                check_mutation_fence(p_rev)
                p_rev.unlink(missing_ok=True)
            if skip_revision is None or skip_revision > 0:
                p_legacy = ready_v3_bucket_page_path(root, owner_key, bucket_name, idx)
                check_mutation_fence(p_legacy)
                p_legacy.unlink(missing_ok=True)
        buckets_dir = ready_v3_owner_dir(root, owner_key) / "buckets"
        if buckets_dir.exists():
            sync_directory_fenced(buckets_dir)


def _owner_entry_metadata(owner_key: str, revision: int) -> dict[str, Any]:
    if owner_key.startswith("group."):
        return {"owner_type": "group", "group_name": owner_key[len("group.") :], "revision": revision}
    if owner_key.startswith("machine."):
        return {"owner_type": "machine", "machine_name": owner_key[len("machine.") :], "revision": revision}
    if owner_key == "standalone":
        return {"owner_type": "standalone", "revision": revision}
    raise ValueError(f"Unknown ready_v3 owner_key {owner_key!r}.")


def ensure_ready_v3_initialized(cfg: object) -> dict[str, Any]:
    """Initialize empty ready_v3 layout, state.json, owners.json, and seed activation watermark if absent."""
    root = cfg.shared_root
    ready_v3_root(root).mkdir(parents=True, exist_ok=True)
    ready_v3_dirty_dir(root).mkdir(parents=True, exist_ok=True)
    shared_paths(root)["ready_v3_owners_dir"].mkdir(parents=True, exist_ok=True)
    from ..project_activation import project_activation_transaction, read_project_activation

    if (shared_paths(root)["project"] / "identity.json").exists() and read_project_activation(root) is None:
        with project_activation_transaction(cfg, "ready_v3_init"):
            pass
    state_path = ready_v3_state_path(root)
    owners_path = ready_v3_owners_path(root)
    if not owners_path.exists():
        atomic_replace(
            owners_path,
            {"owners": {"schema_version": READY_V3_SCHEMA_VERSION, "revision": 0, "entries": {}}},
        )
    if not state_path.exists():
        state_body = {
            "schema_version": READY_V3_SCHEMA_VERSION,
            "state": "active",
            "index_revision": 0,
            "rebuild_generation": 0,
            "updated_at": utc_now(),
        }
        atomic_replace(state_path, {"ready_v3": state_body})
        return state_body
    existing = read_ready_v3_state(cfg)
    if existing is None:
        raise ReadyV3StorageError(f"Corrupt ready_v3 state at {state_path}")
    return existing


def _require_active_ready_v3_state(cfg: object, *, allow_degraded: bool = False) -> dict[str, Any]:
    """Read ready_v3 state strictly without recreating missing active index metadata (B5)."""
    path = ready_v3_state_path(cfg.shared_root)
    state = read_ready_v3_state(cfg)
    if state is None:
        raise ReadyV3StorageError(f"Missing or corrupt ready_v3 state at {path}; rebuild required.")
    allowed = {"active", "degraded"} if allow_degraded else {"active"}
    if state["state"] not in allowed:
        raise ReadyV3StorageError(f"ready_v3 state is {state['state']!r}, expected {sorted(allowed)!r}.")
    return state


def write_dirty_marker(
    cfg: object,
    *,
    task_ids: Iterable[str],
    old_bucket_keys: Iterable[str],
    new_bucket_keys: Iterable[str],
    expected_ready_gen: dict[str, int],
    op_id: str | None = None,
    submission_op_id: str | None = None,
    subset_specs: dict[str, list[list[str]]] | None = None,
    mutation_fence: Callable[[], None] | None = None,
) -> str:
    """Persist a write-ahead dirty marker before committing authoritative Task truth."""
    if mutation_fence is not None:
        mutation_fence()
    ready_v3_dirty_dir(cfg.shared_root).mkdir(parents=True, exist_ok=True)
    marker_id = op_id or new_id()
    marker_doc = {
        "dirty": {
            "schema_version": READY_V3_SCHEMA_VERSION,
            "kind": "mutation",
            "op_id": marker_id,
            "task_ids": sorted(set(task_ids)),
            "old_bucket_keys": sorted({k for k in old_bucket_keys if k}),
            "new_bucket_keys": sorted({k for k in new_bucket_keys if k}),
            "expected_ready_gen": dict(expected_ready_gen),
            "submission_op_id": submission_op_id,
            **({"subset_specs": subset_specs} if subset_specs else {}),
            "created_at": utc_now(),
        }
    }
    path = ready_v3_dirty_marker_path(cfg.shared_root, marker_id)
    with fenced_mutations(cfg.shared_root, mutation_fence):
        atomic_replace(path, marker_doc)
    return marker_id


def delete_dirty_marker(cfg: object, op_id: str, *, mutation_fence: Callable[[], None] | None = None) -> None:
    """Delete ONLY this operation's own dirty marker."""
    path = ready_v3_dirty_marker_path(cfg.shared_root, op_id)
    with fenced_mutations(cfg.shared_root, mutation_fence):
        check_mutation_fence(path)
        path.unlink(missing_ok=True)
        if path.parent.exists():
            sync_directory_fenced(path.parent)


def list_dirty_markers(cfg: object) -> list[Path]:
    dirty_dir = ready_v3_dirty_dir(cfg.shared_root)
    if not dirty_dir.exists():
        return []
    return sorted(p for p in dirty_dir.iterdir() if p.is_file() and p.name.endswith(".json"))


def has_dirty_markers(cfg: object) -> bool:
    return bool(list_dirty_markers(cfg))


def validate_subset_capacity(cfg: object, owner_key: str, subset_machines: Iterable[str]) -> None:
    """Pre-check MAX_SUBSETS_PER_OWNER before committing Task truth so mutations never wedge recovery."""
    ordered = sorted(set(subset_machines))
    if len(ordered) < 2:
        return
    if not (owner_key.startswith("group.") or owner_key == "standalone"):
        return
    validate_batch_subset_capacity(cfg, {owner_key: {tuple(ordered)}})


def validate_batch_subset_capacity(cfg: object, owner_subsets: dict[str, set[tuple[str, ...]]]) -> None:
    """Atomically pre-check MAX_SUBSETS_PER_OWNER across a whole batch under owner locks."""
    from .layout import subset_id_for_machines

    filtered: dict[str, set[str]] = {}
    for owner_key, subsets in owner_subsets.items():
        if not (owner_key.startswith("group.") or owner_key == "standalone"):
            continue
        sub_ids = {subset_id_for_machines(sorted(set(s))) for s in subsets if len(set(s)) >= 2}
        if sub_ids:
            filtered[owner_key] = sub_ids
    if not filtered:
        return
    owner_keys = sorted(filtered)
    with sorted_ready_v3_owner_locks(cfg.shared_root, owner_keys):
        pending_by_owner = _pending_dirty_subsets_by_owner(cfg)
        for owner_key in owner_keys:
            subsets_doc = read_owner_subsets(cfg.shared_root, owner_key)
            existing = set(subsets_doc.get("entries", ()))
            pending = pending_by_owner.get(owner_key, set())
            combined = existing | pending | filtered[owner_key]
            if len(combined) > MAX_SUBSETS_PER_OWNER:
                raise RuntimeError(
                    f"ready_v3 subset cap ({MAX_SUBSETS_PER_OWNER}) exceeded for owner "
                    f"{owner_key!r}. Use group-pool placement or fewer distinct machine subsets."
                )


def _pending_dirty_subsets_by_owner(cfg: object, *, exclude_op_id: str | None = None) -> dict[str, set[str]]:
    """Return subset IDs referenced by unrecovered mutation dirty markers per owner."""
    from .layout import subset_id_for_machines

    result: dict[str, set[str]] = {}
    for marker_path in list_dirty_markers(cfg):
        try:
            raw = read_json(marker_path)
        except FileNotFoundError:
            continue
        except (OSError, ValueError) as exc:
            raise ReadyV3StorageError(
                f"Unreadable ready_v3 dirty marker {marker_path.name!r} while computing subset cap."
            ) from exc
        if not isinstance(raw, dict) or not isinstance(raw.get("dirty"), dict):
            raise ReadyV3StorageError(f"Corrupt ready_v3 dirty marker {marker_path.name!r} while computing subset cap.")
        dirty = raw["dirty"]
        if dirty.get("kind") == "compaction":
            continue
        if exclude_op_id is not None and dirty.get("op_id") == exclude_op_id:
            continue
        raw_specs = dirty.get("subset_specs")
        if isinstance(raw_specs, dict):
            for owner_key, machines_list in raw_specs.items():
                if isinstance(owner_key, str) and isinstance(machines_list, list):
                    for machines in machines_list:
                        if isinstance(machines, list) and len(set(machines)) >= 2:
                            result.setdefault(owner_key, set()).add(subset_id_for_machines(machines))
        for bkey in dirty.get("new_bucket_keys", ()) or ():
            if not isinstance(bkey, str) or "/" not in bkey:
                continue
            try:
                addr = parse_bucket_key(bkey)
            except ValueError:
                continue
            if addr.eligibility_key.startswith("subset."):
                result.setdefault(addr.owner_key, set()).add(addr.eligibility_key[len("subset.") :])
    return result


def validate_and_stage_dirty_mutation(
    cfg: object,
    *,
    task_ids: Iterable[str],
    old_bucket_keys: Iterable[str],
    new_buckets: Iterable[BucketAddress],
    expected_ready_gen: dict[str, int],
    op_id: str | None = None,
    submission_op_id: str | None = None,
    removals_by_bucket: dict[str, set[str]] | None = None,
    allow_subset_cap_overflow: bool = False,
    mutation_fence: Callable[[], None] | None = None,
) -> str:
    """Validate owner subset capacity (including drained and pending dirty subsets) and write dirty marker atomically."""
    from .layout import subset_id_for_machines

    root = cfg.shared_root
    new_bucket_list = list(new_buckets)
    old_bkey_list = sorted({k for k in old_bucket_keys if k})
    new_bkey_list = sorted({addr.bucket_key for addr in new_bucket_list})
    subset_specs_by_owner: dict[str, dict[str, list[str]]] = {}
    for addr in new_bucket_list:
        if (
            (addr.owner_key.startswith("group.") or addr.owner_key == "standalone")
            and addr.eligibility_key.startswith("subset.")
            and len(set(addr.subset_machines)) >= 2
        ):
            sid = subset_id_for_machines(addr.subset_machines)
            subset_specs_by_owner.setdefault(addr.owner_key, {})[sid] = sorted(set(addr.subset_machines))

    if not subset_specs_by_owner:
        return write_dirty_marker(
            cfg,
            task_ids=task_ids,
            old_bucket_keys=old_bkey_list,
            new_bucket_keys=new_bkey_list,
            expected_ready_gen=expected_ready_gen,
            op_id=op_id,
            submission_op_id=submission_op_id,
            mutation_fence=mutation_fence,
        )

    owner_keys = sorted(subset_specs_by_owner)
    touched_bkeys = sorted(
        {
            *(k for k in old_bkey_list if parse_bucket_key(k).owner_key in subset_specs_by_owner),
            *new_bkey_list,
        }
    )
    bucket_lock_ids = sorted({bucket_lock_id(k) for k in touched_bkeys})
    with ready_v3_catalog_lock(root):
        _require_active_ready_v3_state(cfg, allow_degraded=allow_subset_cap_overflow)
        owners_doc = read_ready_v3_owners(cfg, require_present=True)
        owners_entries = owners_doc["entries"]
        with sorted_ready_v3_owner_locks(root, owner_keys):
            with sorted_ready_v3_bucket_locks(root, bucket_lock_ids):
                if not allow_subset_cap_overflow:
                    pending_by_owner = _pending_dirty_subsets_by_owner(cfg, exclude_op_id=op_id)
                    for owner_key in owner_keys:
                        has_owner = owner_key in owners_entries
                        manifest = read_owner_manifest(root, owner_key, require_present=has_owner)
                        subsets_doc = read_owner_subsets(
                            root,
                            owner_key,
                            require_present=bool(
                                has_owner
                                and any(
                                    m.get("eligibility_key", "").startswith("subset.")
                                    for m in manifest["buckets"].values()
                                )
                            ),
                        )
                        existing = set(subsets_doc.get("entries", ()))
                        new_bkey_set = set(new_bkey_list)
                        active_in_manifest: set[str] = set()
                        surviving_subsets: set[str] = set()
                        for bname, bmeta in manifest["buckets"].items():
                            elig = str(bmeta.get("eligibility_key") or "")
                            if not elig.startswith("subset."):
                                continue
                            sid = elig[len("subset.") :]
                            active_in_manifest.add(sid)
                            bkey = f"{owner_key}/{bname}"
                            if bkey in new_bkey_set:
                                surviving_subsets.add(sid)
                                continue
                            rems = removals_by_bucket.get(bkey) if removals_by_bucket else None
                            entry_count = int(bmeta.get("entry_count", 0))
                            if entry_count <= 0:
                                continue
                            if not rems or len(rems) < entry_count:
                                surviving_subsets.add(sid)
                                continue
                            prev_pages = int(bmeta.get("page_count", 0))
                            prev_rev = int(bmeta.get("revision", 0))
                            prev_bounds = bmeta.get("page_bounds") if isinstance(bmeta, dict) else None
                            entries = _read_all_bucket_entries(
                                root,
                                owner_key,
                                bname,
                                prev_pages,
                                expected_revision=prev_rev if prev_rev > 0 else None,
                                page_bounds=prev_bounds,
                            )
                            if not {e.task_id for e in entries}.issubset(rems):
                                surviving_subsets.add(sid)
                        drained = active_in_manifest - surviving_subsets
                        pending = pending_by_owner.get(owner_key, set())
                        combined = (existing - drained) | pending | set(subset_specs_by_owner[owner_key])
                        if len(combined) > MAX_SUBSETS_PER_OWNER:
                            raise RuntimeError(
                                f"ready_v3 subset cap ({MAX_SUBSETS_PER_OWNER}) exceeded for owner "
                                f"{owner_key!r}. Use group-pool placement or fewer distinct machine subsets."
                            )
                return write_dirty_marker(
                    cfg,
                    task_ids=task_ids,
                    old_bucket_keys=old_bkey_list,
                    new_bucket_keys=new_bkey_list,
                    expected_ready_gen=expected_ready_gen,
                    op_id=op_id,
                    submission_op_id=submission_op_id,
                    subset_specs={k: list(v.values()) for k, v in subset_specs_by_owner.items()},
                    mutation_fence=mutation_fence,
                )


def _apply_mutations_under_leaf_locks(
    cfg: object,
    mutations: list[BucketMutation],
    *,
    always_bump_index_revision: bool = True,
    allow_committed_recovery: bool = False,
    allow_subset_cap_overflow: bool = False,
    mutation_fence: Callable[[], None] | None = None,
) -> int:
    """Apply bucket/owner/catalog updates under strict leaf lock order.

    Lock order: ready_v3_catalog.lock -> sorted ready_v3_owner.<owner>.lock
                -> sorted ready_v3_bucket.<bucket>.lock
    """
    root = cfg.shared_root
    touched_buckets: dict[str, BucketAddress] = {}
    for mut in mutations:
        if mut.old_bucket_key:
            touched_buckets.setdefault(mut.old_bucket_key, parse_bucket_key(mut.old_bucket_key))
        if mut.new_bucket is not None:
            touched_buckets[mut.new_bucket.bucket_key] = mut.new_bucket

    owner_keys = sorted({addr.owner_key for addr in touched_buckets.values()})
    bucket_lock_ids = sorted({bucket_lock_id(key) for key in touched_buckets})

    with ready_v3_catalog_lock(root):
        if mutation_fence is not None:
            mutation_fence()
        state = _require_active_ready_v3_state(
            cfg,
            allow_degraded=allow_committed_recovery or allow_subset_cap_overflow,
        )
        owners_doc = read_ready_v3_owners(cfg, require_present=True)
        owners_entries: dict[str, Any] = dict(owners_doc["entries"])
        owners_changed = False
        over_cap_owners: list[str] = []
        deferred_page_gc: list[tuple[str, str, int, int]] = []
        deferred_subset_gc: list[tuple[str, int, dict[str, list[str]], set[str]]] = []

        with sorted_ready_v3_owner_locks(root, owner_keys):
            with sorted_ready_v3_bucket_locks(root, bucket_lock_ids):
                # Group mutations by bucket_key
                removals_by_bucket: dict[str, set[str]] = {}
                inserts_by_bucket: dict[str, dict[str, BucketEntry]] = {}
                for mut in mutations:
                    if mut.old_bucket_key:
                        removals_by_bucket.setdefault(mut.old_bucket_key, set()).add(mut.task_id)
                    if mut.new_bucket is not None and mut.new_entry is not None:
                        inserts_by_bucket.setdefault(mut.new_bucket.bucket_key, {})[mut.task_id] = mut.new_entry

                # Load and update per-owner manifests & subsets
                for owner_key in owner_keys:
                    owner_published = owner_key in owners_entries
                    manifest = read_owner_manifest(root, owner_key, require_present=owner_published)
                    manifest_rev = int(manifest.get("revision", -1))
                    catalog_rev = owners_entries[owner_key].get("revision") if owner_published else None
                    if owner_published and manifest_rev != catalog_rev:
                        if not (
                            allow_committed_recovery and isinstance(catalog_rev, int) and manifest_rev >= catalog_rev
                        ):
                            raise ReadyV3StorageError(
                                f"ready_v3 owner manifest revision mismatch for {owner_key!r}: "
                                f"catalog={catalog_rev!r}, manifest={manifest.get('revision')!r}"
                            )
                    buckets_meta: dict[str, Any] = dict(manifest["buckets"])
                    subsets_needed = owner_key.startswith("group.") or owner_key == "standalone"
                    subsets_required = bool(
                        owner_published
                        and subsets_needed
                        and any(str(m.get("eligibility_key", "")).startswith("subset.") for m in buckets_meta.values())
                    )
                    subsets_doc = (
                        read_owner_subsets(root, owner_key, require_present=subsets_required)
                        if subsets_needed
                        else None
                    )
                    subsets_entries: dict[str, list[str]] = (
                        dict(subsets_doc["entries"]) if subsets_doc is not None else {}
                    )
                    subsets_rev = int(subsets_doc["revision"]) if subsets_doc is not None else 0
                    subsets_changed = False
                    owner_changed = False

                    owner_bucket_keys = sorted(
                        key for key, addr in touched_buckets.items() if addr.owner_key == owner_key
                    )
                    # Stage all post-mutation bucket entry maps in memory BEFORE writing metadata so we can
                    # enforce the post-image owner-wide subset cap across all lanes and widths atomically.
                    staged_buckets: list[
                        tuple[str, BucketAddress, str, dict[str, Any] | None, int, int, dict[str, BucketEntry]]
                    ] = []
                    pre_active_subset_ids: set[str] = {
                        str(meta.get("eligibility_key", ""))[len("subset.") :]
                        for meta in buckets_meta.values()
                        if str(meta.get("eligibility_key", "")).startswith("subset.")
                    }
                    post_active_subset_ids: set[str] = {
                        str(meta.get("eligibility_key", ""))[len("subset.") :]
                        for bname, meta in buckets_meta.items()
                        if str(meta.get("eligibility_key", "")).startswith("subset.")
                        and f"{owner_key}/{bname}" not in touched_buckets
                    }
                    new_subset_machines: dict[str, list[str]] = {}
                    for bkey in owner_bucket_keys:
                        addr = touched_buckets[bkey]
                        bname = addr.bucket_name
                        existing_meta = buckets_meta.get(bname)
                        prev_pages = int(existing_meta["page_count"]) if existing_meta else 0
                        prev_rev = int(existing_meta["revision"]) if existing_meta else 0
                        prev_bounds = existing_meta.get("page_bounds") if isinstance(existing_meta, dict) else None

                        entries = _read_all_bucket_entries(
                            root,
                            owner_key,
                            bname,
                            prev_pages,
                            expected_revision=prev_rev if prev_rev > 0 else None,
                            page_bounds=prev_bounds,
                        )
                        by_task: dict[str, BucketEntry] = {e.task_id: e for e in entries}

                        for tid in removals_by_bucket.get(bkey, ()):
                            by_task.pop(tid, None)
                        for tid, new_entry in inserts_by_bucket.get(bkey, {}).items():
                            by_task[tid] = new_entry

                        if not by_task and existing_meta is None:
                            continue

                        if by_task and addr.eligibility_key.startswith("subset."):
                            sub_id = addr.eligibility_key[len("subset.") :]
                            post_active_subset_ids.add(sub_id)
                            if addr.subset_machines:
                                new_subset_machines[sub_id] = list(addr.subset_machines)
                        staged_buckets.append((bkey, addr, bname, existing_meta, prev_pages, prev_rev, by_task))

                    if subsets_doc is not None:
                        drained_in_op = pre_active_subset_ids - post_active_subset_ids
                        effective_subset_ids = (set(subsets_entries) - drained_in_op) | post_active_subset_ids
                        if (
                            not (allow_committed_recovery or allow_subset_cap_overflow)
                            and len(effective_subset_ids) > MAX_SUBSETS_PER_OWNER
                        ):
                            raise RuntimeError(
                                f"ready_v3 subset cap ({MAX_SUBSETS_PER_OWNER}) exceeded for owner "
                                f"{owner_key!r}. Use group-pool placement or fewer distinct machine subsets."
                            )
                        for sub_id in sorted(post_active_subset_ids):
                            if sub_id not in subsets_entries and sub_id in new_subset_machines:
                                subsets_entries[sub_id] = new_subset_machines[sub_id]
                                subsets_changed = True
                        if len(effective_subset_ids) > MAX_SUBSETS_PER_OWNER:
                            over_cap_owners.append(owner_key)

                    # Write additive subsets BEFORE manifest.json so new buckets never dangle; defer stale GC
                    # until AFTER manifest.json, owners.json, and state.json are durable.
                    if subsets_doc is not None and subsets_changed:
                        subsets_rev += 1
                        with fenced_mutations(root, mutation_fence):
                            atomic_replace(
                                ready_v3_owner_subsets_path(root, owner_key),
                                {
                                    "subsets": {
                                        "schema_version": READY_V3_SCHEMA_VERSION,
                                        "revision": subsets_rev,
                                        "entries": subsets_entries,
                                    }
                                },
                            )

                    for bkey, addr, bname, existing_meta, prev_pages, prev_rev, by_task in staged_buckets:
                        new_rev = prev_rev + 1
                        with fenced_mutations(root, mutation_fence):
                            new_page_count, new_page_bounds = _write_bucket_pages(
                                root,
                                owner_key,
                                bname,
                                list(by_task.values()),
                                previous_page_count=prev_pages,
                                revision=new_rev,
                            )
                        if prev_pages > 0:
                            deferred_page_gc.append((owner_key, bname, prev_rev, prev_pages))
                        owner_changed = True
                        if new_page_count == 0:
                            buckets_meta.pop(bname, None)
                        else:
                            buckets_meta[bname] = {
                                "eligibility_key": addr.eligibility_key,
                                "lane": addr.lane,
                                "width": addr.width,
                                "revision": new_rev,
                                "page_count": new_page_count,
                                "entry_count": len(by_task),
                                "page_bounds": new_page_bounds,
                            }

                    if owner_changed:
                        new_owner_rev = int(manifest["revision"]) + 1
                        with fenced_mutations(root, mutation_fence):
                            atomic_replace(
                                ready_v3_owner_manifest_path(root, owner_key),
                                {
                                    "manifest": {
                                        "schema_version": READY_V3_SCHEMA_VERSION,
                                        "owner_key": owner_key,
                                        "revision": new_owner_rev,
                                        "buckets": buckets_meta,
                                    }
                                },
                            )
                    else:
                        new_owner_rev = int(manifest["revision"])

                    if buckets_meta:
                        if owners_entries.get(owner_key, {}).get("revision") != new_owner_rev:
                            owners_entries[owner_key] = _owner_entry_metadata(owner_key, new_owner_rev)
                            owners_changed = True
                    elif owner_key in owners_entries:
                        owners_entries.pop(owner_key, None)
                        owners_changed = True

                    if subsets_doc is not None and any(sid not in post_active_subset_ids for sid in subsets_entries):
                        deferred_subset_gc.append(
                            (owner_key, subsets_rev, dict(subsets_entries), set(post_active_subset_ids))
                        )

        if owners_changed:
            with fenced_mutations(root, mutation_fence):
                atomic_replace(
                    ready_v3_owners_path(root),
                    {
                        "owners": {
                            "schema_version": READY_V3_SCHEMA_VERSION,
                            "revision": int(owners_doc["revision"]) + 1,
                            "entries": owners_entries,
                        }
                    },
                )

        new_state_name = "degraded" if over_cap_owners else state["state"]
        new_index_rev = int(state["index_revision"]) + (1 if (always_bump_index_revision or owners_changed) else 0)
        if new_index_rev != state["index_revision"] or new_state_name != state["state"]:
            next_state_doc: dict[str, Any] = {
                "schema_version": READY_V3_SCHEMA_VERSION,
                "state": new_state_name,
                "index_revision": new_index_rev,
                "rebuild_generation": int(state["rebuild_generation"]),
                "updated_at": utc_now(),
            }
            if over_cap_owners:
                next_state_doc["degraded_reason"] = f"subset_cap_exceeded:{','.join(sorted(set(over_cap_owners)))}"
            with fenced_mutations(root, mutation_fence):
                atomic_replace(ready_v3_state_path(root), {"ready_v3": next_state_doc})

        # Remove unused subset entries and prior page files ONLY after owners.json and state.json are durable
        if deferred_subset_gc:
            with sorted_ready_v3_owner_locks(root, [item[0] for item in deferred_subset_gc]):
                for owner_key, cur_subsets_rev, cur_entries, active_sids in deferred_subset_gc:
                    cleaned_entries = {sid: machines for sid, machines in cur_entries.items() if sid in active_sids}
                    if len(cleaned_entries) != len(cur_entries):
                        with fenced_mutations(root, mutation_fence):
                            atomic_replace(
                                ready_v3_owner_subsets_path(root, owner_key),
                                {
                                    "subsets": {
                                        "schema_version": READY_V3_SCHEMA_VERSION,
                                        "revision": cur_subsets_rev + 1,
                                        "entries": cleaned_entries,
                                    }
                                },
                            )
        for owner_key, old_bname, old_rev, old_pcount in deferred_page_gc:
            _cleanup_old_bucket_pages(
                root,
                owner_key,
                old_bname,
                previous_revision=old_rev,
                previous_page_count=old_pcount,
                mutation_fence=mutation_fence,
            )
        return new_index_rev


def apply_task_ready_v3_update(
    cfg: object,
    *,
    previous_task: TaskRecord | None,
    current_task: TaskRecord | None,
    op_id: str | None = None,
    delete_marker: bool = True,
) -> int:
    """Update ready_v3 for one Task transition while caller holds authoritative Task lock(s)."""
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
            ready_gen=current_task.ready_generation,
        )
        if current_task is not None and new_addr is not None and current_task.queue_rank is not None
        else None
    )
    task_id = current_task.task_id if current_task is not None else (previous_task.task_id if previous_task else "")
    if not task_id:
        return int((read_ready_v3_state(cfg) or {}).get("index_revision", 0))
    mutation = BucketMutation(
        task_id=task_id,
        old_bucket_key=old_bkey,
        new_bucket=new_addr,
        new_entry=new_entry,
    )
    new_rev = _apply_mutations_under_leaf_locks(cfg, [mutation], always_bump_index_revision=True)
    if op_id is not None and delete_marker:
        delete_dirty_marker(cfg, op_id)
    return new_rev


def reconcile_task_ready_v3(
    cfg: object,
    task: TaskRecord,
    *,
    old_bucket_keys: Iterable[str] = (),
    op_id: str | None = None,
    delete_marker: bool = True,
) -> int:
    """Reconcile a ranked Task's ready_v3 bucket membership across explicit old bucket keys and current target."""
    if not task.is_ranked_queue:
        if op_id is not None and delete_marker:
            delete_dirty_marker(cfg, op_id)
        return int((read_ready_v3_state(cfg) or {}).get("index_revision", 0))
    new_addr = bucket_address_for_task(task) if task_is_ready_v3_indexable(task) else None
    new_entry = (
        BucketEntry(
            queue_rank=int(task.queue_rank),
            task_id=task.task_id,
            ready_gen=task.ready_generation,
        )
        if new_addr is not None and task.queue_rank is not None
        else None
    )
    scope_old = sorted({k for k in old_bucket_keys if isinstance(k, str) and k})
    mutations: list[BucketMutation] = []
    for old_key in scope_old:
        if new_addr is None or old_key != new_addr.bucket_key:
            mutations.append(
                BucketMutation(task_id=task.task_id, old_bucket_key=old_key, new_bucket=None, new_entry=None)
            )
    if new_addr is not None and new_entry is not None:
        mutations.append(
            BucketMutation(
                task_id=task.task_id,
                old_bucket_key=new_addr.bucket_key,
                new_bucket=new_addr,
                new_entry=new_entry,
            )
        )
    else:
        derived_key = bucket_address_for_task(task).bucket_key
        if derived_key not in scope_old:
            mutations.append(
                BucketMutation(task_id=task.task_id, old_bucket_key=derived_key, new_bucket=None, new_entry=None)
            )
    new_rev = _apply_mutations_under_leaf_locks(
        cfg,
        mutations,
        always_bump_index_revision=True,
        allow_committed_recovery=True,
    )
    if op_id is not None and delete_marker:
        delete_dirty_marker(cfg, op_id)
    return new_rev


def retire_task_ready_v3_from_buckets(
    cfg: object,
    task: TaskRecord,
    *,
    extra_bucket_keys: Iterable[str] = (),
    op_id: str | None = None,
    delete_marker: bool = True,
) -> int:
    """Remove a non-indexable/terminal ranked Task from its derived and explicit bucket keys."""
    if not task.is_ranked_queue:
        if op_id is not None and delete_marker:
            delete_dirty_marker(cfg, op_id)
        return int((read_ready_v3_state(cfg) or {}).get("index_revision", 0))
    keys = {k for k in extra_bucket_keys if isinstance(k, str) and k}
    keys.add(bucket_address_for_task(task).bucket_key)
    mutations = [
        BucketMutation(task_id=task.task_id, old_bucket_key=bkey, new_bucket=None, new_entry=None)
        for bkey in sorted(keys)
    ]
    new_rev = _apply_mutations_under_leaf_locks(
        cfg,
        mutations,
        always_bump_index_revision=True,
        allow_committed_recovery=True,
    )
    if op_id is not None and delete_marker:
        delete_dirty_marker(cfg, op_id)
    return new_rev


def apply_batch_ready_v3_mutations(
    cfg: object,
    mutations: list[BucketMutation],
    *,
    op_id: str | None = None,
    delete_marker: bool = True,
) -> int:
    """Apply a batch of ready_v3 mutations under leaf locks while caller holds Task locks."""
    new_rev = _apply_mutations_under_leaf_locks(cfg, mutations, always_bump_index_revision=True)
    if op_id is not None and delete_marker:
        delete_dirty_marker(cfg, op_id)
    return new_rev


def compact_bucket_stale_entries(
    cfg: object,
    bucket_key: str,
    stale_entries: Iterable[tuple[str, int]],
    *,
    mutation_fence: Callable[[], None] | None = None,
) -> int:
    """Chained page compaction removing verified stale (task_id, ready_gen) entries from a bucket.

    Only removes entries whose persisted ready_gen still matches the stale ready_gen
    observed during traversal, so concurrent fresh re-insertions are never lost.
    Uses immutable page generations so crashes before manifest replacement never lose entries.
    """
    stale_map: dict[str, set[int]] = {}
    for tid, rgen in stale_entries:
        stale_map.setdefault(tid, set()).add(int(rgen))
    if not stale_map:
        return 0

    root = cfg.shared_root
    addr = parse_bucket_key(bucket_key)
    removed = 0

    with ready_v3_catalog_lock(root):
        if mutation_fence is not None:
            mutation_fence()
        state = _require_active_ready_v3_state(cfg, allow_degraded=False)
        owners_doc = read_ready_v3_owners(cfg, require_present=True)
        owners_entries: dict[str, Any] = dict(owners_doc["entries"])
        with sorted_ready_v3_owner_locks(root, [addr.owner_key]):
            with sorted_ready_v3_bucket_locks(root, [bucket_lock_id(bucket_key)]):
                owner_published = addr.owner_key in owners_entries
                manifest = read_owner_manifest(root, addr.owner_key, require_present=owner_published)
                if owner_published and int(manifest.get("revision", -1)) != owners_entries[addr.owner_key].get(
                    "revision"
                ):
                    raise ReadyV3StorageError(
                        f"ready_v3 owner manifest revision mismatch for {addr.owner_key!r}: "
                        f"catalog={owners_entries[addr.owner_key].get('revision')!r}, manifest={manifest.get('revision')!r}"
                    )
                buckets_meta: dict[str, Any] = dict(manifest["buckets"])
                existing_meta = buckets_meta.get(addr.bucket_name)
                if not existing_meta:
                    return 0
                prev_pages = int(existing_meta["page_count"])
                prev_rev = int(existing_meta["revision"])
                prev_bounds = existing_meta.get("page_bounds") if isinstance(existing_meta, dict) else None
                entries = _read_all_bucket_entries(
                    root,
                    addr.owner_key,
                    addr.bucket_name,
                    prev_pages,
                    expected_revision=prev_rev if prev_rev > 0 else None,
                    page_bounds=prev_bounds,
                )
                kept: list[BucketEntry] = []
                for entry in entries:
                    if entry.ready_gen in stale_map.get(entry.task_id, ()):
                        removed += 1
                    else:
                        kept.append(entry)
                if removed == 0:
                    return 0
                new_rev = prev_rev + 1
                new_owner_rev = int(manifest["revision"]) + 1
                new_index_rev = int(state["index_revision"]) + 1
                subsets_needed = addr.owner_key.startswith("group.") or addr.owner_key == "standalone"
                subsets_required = bool(
                    owner_published
                    and subsets_needed
                    and any(str(m.get("eligibility_key", "")).startswith("subset.") for m in buckets_meta.values())
                )
                subsets_doc = (
                    read_owner_subsets(root, addr.owner_key, require_present=subsets_required)
                    if subsets_needed
                    else None
                )
                with fenced_mutations(root, mutation_fence):
                    new_page_count, new_page_bounds = _write_bucket_pages(
                        root,
                        addr.owner_key,
                        addr.bucket_name,
                        kept,
                        previous_page_count=prev_pages,
                        revision=new_rev,
                    )
                    if new_page_count == 0:
                        buckets_meta.pop(addr.bucket_name, None)
                    else:
                        buckets_meta[addr.bucket_name] = {
                            **existing_meta,
                            "revision": new_rev,
                            "page_count": new_page_count,
                            "entry_count": len(kept),
                            "page_bounds": new_page_bounds,
                        }
                    comp_op_id = f"compact_{new_id()}"
                    ready_v3_dirty_dir(root).mkdir(parents=True, exist_ok=True)
                    atomic_replace(
                        ready_v3_dirty_marker_path(root, comp_op_id),
                        {
                            "dirty": {
                                "schema_version": READY_V3_SCHEMA_VERSION,
                                "kind": "compaction",
                                "op_id": comp_op_id,
                                "task_ids": [],
                                "old_bucket_keys": [bucket_key],
                                "new_bucket_keys": [bucket_key] if new_page_count > 0 else [],
                                "expected_ready_gen": {},
                                "bucket_key": bucket_key,
                                "owner_key": addr.owner_key,
                                "bucket_name": addr.bucket_name,
                                "old_revision": prev_rev,
                                "old_page_count": prev_pages,
                                "new_revision": new_rev,
                                "new_page_count": new_page_count,
                                "target_owner_rev": new_owner_rev,
                                "target_index_rev": new_index_rev,
                                "created_at": utc_now(),
                            }
                        },
                    )
                    # Write updated bucket pages & manifest FIRST; defer subsets.json GC until AFTER
                    # manifest.json, owners.json, and state.json are durable (P0-7).
                    atomic_replace(
                        ready_v3_owner_manifest_path(root, addr.owner_key),
                        {
                            "manifest": {
                                "schema_version": READY_V3_SCHEMA_VERSION,
                                "owner_key": addr.owner_key,
                                "revision": new_owner_rev,
                                "buckets": buckets_meta,
                            }
                        },
                    )
                    if buckets_meta:
                        owners_entries[addr.owner_key] = _owner_entry_metadata(addr.owner_key, new_owner_rev)
                    else:
                        owners_entries.pop(addr.owner_key, None)
                    atomic_replace(
                        ready_v3_owners_path(root),
                        {
                            "owners": {
                                "schema_version": READY_V3_SCHEMA_VERSION,
                                "revision": int(owners_doc["revision"]) + 1,
                                "entries": owners_entries,
                            }
                        },
                    )
                    atomic_replace(
                        ready_v3_state_path(root),
                        {
                            "ready_v3": {
                                "schema_version": READY_V3_SCHEMA_VERSION,
                                "state": state["state"],
                                "index_revision": new_index_rev,
                                "rebuild_generation": int(state["rebuild_generation"]),
                                "updated_at": utc_now(),
                            }
                        },
                    )
                    if subsets_doc is not None:
                        subsets_entries = dict(subsets_doc["entries"])
                        active_sids = {
                            m["eligibility_key"][len("subset.") :]
                            for m in buckets_meta.values()
                            if m["eligibility_key"].startswith("subset.")
                        }
                        stale_sids = [sid for sid in subsets_entries if sid not in active_sids]
                        if stale_sids:
                            for sid in stale_sids:
                                subsets_entries.pop(sid, None)
                            atomic_replace(
                                ready_v3_owner_subsets_path(root, addr.owner_key),
                                {
                                    "subsets": {
                                        "schema_version": READY_V3_SCHEMA_VERSION,
                                        "revision": int(subsets_doc["revision"]) + 1,
                                        "entries": subsets_entries,
                                    }
                                },
                            )
                    # Remove old generation pages ONLY AFTER owners.json and state.json are durable
                    _cleanup_old_bucket_pages(
                        root,
                        addr.owner_key,
                        addr.bucket_name,
                        previous_revision=prev_rev,
                        previous_page_count=prev_pages,
                        skip_revision=new_rev if new_page_count > 0 else None,
                        mutation_fence=mutation_fence,
                    )
                    delete_dirty_marker(cfg, comp_op_id, mutation_fence=mutation_fence)
    return removed


def _dirty_payload_digest(dirty: dict[str, Any]) -> str:
    canonical = json.dumps(dirty, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _read_recovery_cursor(root: Path) -> str | None:
    path = ready_v3_recovery_cursor_path(root)
    if not path.exists():
        return None
    try:
        doc = read_json(path)
    except (OSError, ValueError):
        return None
    body = doc.get("recovery_cursor") if isinstance(doc, dict) else None
    last = body.get("last_marker") if isinstance(body, dict) else None
    return str(last) if isinstance(last, str) and last else None


def _write_recovery_cursor(
    root: Path,
    last_marker: str,
    *,
    mutation_fence: Callable[[], None] | None = None,
) -> None:
    with fenced_mutations(root, mutation_fence):
        atomic_replace(
            ready_v3_recovery_cursor_path(root),
            {"recovery_cursor": {"schema_version": READY_V3_SCHEMA_VERSION, "last_marker": last_marker}},
        )


def _recover_compaction_marker(
    cfg: object,
    dirty: dict[str, Any],
    *,
    mutation_fence: Callable[[], None] | None = None,
) -> bool:
    """Recover an interrupted ready_v3 bucket compaction journal safely under leaf locks."""
    root = cfg.shared_root
    op_id = str(dirty["op_id"])
    expected_digest = _dirty_payload_digest(dirty)
    bucket_key = str(dirty["bucket_key"])
    owner_key = str(dirty["owner_key"])
    bucket_name = str(dirty["bucket_name"])
    old_rev = int(dirty["old_revision"])
    old_pages = int(dirty["old_page_count"])
    new_rev = int(dirty["new_revision"])
    new_pages = int(dirty["new_page_count"])
    target_index_rev = int(dirty["target_index_rev"])

    with ready_v3_catalog_lock(root):
        if mutation_fence is not None:
            mutation_fence()
        marker_path = ready_v3_dirty_marker_path(root, op_id)
        if not marker_path.exists():
            return False
        try:
            verified_raw = read_json(marker_path)
        except (FileNotFoundError, OSError, ValueError):
            return False
        verified_dirty = verified_raw.get("dirty") if isinstance(verified_raw, dict) else None
        if not isinstance(verified_dirty, dict) or _dirty_payload_digest(verified_dirty) != expected_digest:
            return False
        state = _require_active_ready_v3_state(cfg, allow_degraded=True)
        owners_doc = read_ready_v3_owners(cfg, require_present=True)
        owners_entries = dict(owners_doc["entries"])
        with sorted_ready_v3_owner_locks(root, [owner_key]):
            with sorted_ready_v3_bucket_locks(root, [bucket_lock_id(bucket_key)]):
                manifest = read_owner_manifest(root, owner_key, require_present=True)
                manifest_rev = int(manifest.get("revision", 0))
                buckets_meta = dict(manifest["buckets"])
                # Determine compaction commit strictly from THIS bucket's manifest entry,
                # never from manifest["revision"] which unrelated buckets may advance (P0-7).
                bmeta = buckets_meta.get(bucket_name)
                b_rev = int(bmeta.get("revision", -1)) if isinstance(bmeta, dict) else None
                if new_pages > 0:
                    committed_in_manifest = b_rev is None or b_rev >= new_rev
                else:
                    committed_in_manifest = b_rev is None or b_rev > old_rev

                with fenced_mutations(root, mutation_fence):
                    if committed_in_manifest:
                        if buckets_meta:
                            if owners_entries.get(owner_key, {}).get("revision") != manifest_rev:
                                owners_entries[owner_key] = _owner_entry_metadata(owner_key, manifest_rev)
                                atomic_replace(
                                    ready_v3_owners_path(root),
                                    {
                                        "owners": {
                                            "schema_version": READY_V3_SCHEMA_VERSION,
                                            "revision": int(owners_doc["revision"]) + 1,
                                            "entries": owners_entries,
                                        }
                                    },
                                )
                        elif owner_key in owners_entries:
                            owners_entries.pop(owner_key, None)
                            atomic_replace(
                                ready_v3_owners_path(root),
                                {
                                    "owners": {
                                        "schema_version": READY_V3_SCHEMA_VERSION,
                                        "revision": int(owners_doc["revision"]) + 1,
                                        "entries": owners_entries,
                                    }
                                },
                            )
                        if int(state["index_revision"]) < target_index_rev:
                            atomic_replace(
                                ready_v3_state_path(root),
                                {
                                    "ready_v3": {
                                        "schema_version": READY_V3_SCHEMA_VERSION,
                                        "state": state["state"],
                                        "index_revision": target_index_rev,
                                        "rebuild_generation": int(state["rebuild_generation"]),
                                        "updated_at": utc_now(),
                                    }
                                },
                            )
                        if owner_key.startswith("group.") or owner_key == "standalone":
                            subsets_doc = read_owner_subsets(root, owner_key, require_present=False)
                            if subsets_doc is not None:
                                subsets_entries = dict(subsets_doc["entries"])
                                active_sids = {
                                    str(m.get("eligibility_key", ""))[len("subset.") :]
                                    for m in buckets_meta.values()
                                    if str(m.get("eligibility_key", "")).startswith("subset.")
                                }
                                stale_sids = [sid for sid in subsets_entries if sid not in active_sids]
                                if stale_sids:
                                    for sid in stale_sids:
                                        subsets_entries.pop(sid, None)
                                    atomic_replace(
                                        ready_v3_owner_subsets_path(root, owner_key),
                                        {
                                            "subsets": {
                                                "schema_version": READY_V3_SCHEMA_VERSION,
                                                "revision": int(subsets_doc["revision"]) + 1,
                                                "entries": subsets_entries,
                                            }
                                        },
                                    )
                        _cleanup_old_bucket_pages(
                            root,
                            owner_key,
                            bucket_name,
                            previous_revision=old_rev,
                            previous_page_count=old_pages,
                            skip_revision=b_rev,
                            mutation_fence=mutation_fence,
                        )
                    else:
                        _cleanup_old_bucket_pages(
                            root,
                            owner_key,
                            bucket_name,
                            previous_revision=new_rev,
                            previous_page_count=new_pages,
                            skip_revision=b_rev,
                            mutation_fence=mutation_fence,
                        )
                    delete_dirty_marker(cfg, op_id, mutation_fence=mutation_fence)
    return True


def recover_dirty_markers(
    cfg: object,
    *,
    max_markers: int = 16,
    mutation_fence: Callable[[], None] | None = None,
) -> int:
    """Two-phase lock discovery & submission-aware reconciliation of crashed dirty markers.

    Bounds attempted markers per call to ``max_markers`` using a fair round-robin
    cursor so retained unrecoverable markers do not starve later markers.
    Returns the number of markers cleanly reconciled and retired.
    """
    root = cfg.shared_root
    markers = list_dirty_markers(cfg)
    if not markers:
        return 0
    last_marker = _read_recovery_cursor(root)
    start_idx = 0
    if last_marker is not None:
        for idx, mpath in enumerate(markers):
            if mpath.name > last_marker:
                start_idx = idx
                break
    ordered_markers = markers[start_idx:] + markers[:start_idx]

    attempted = 0
    reconciled = 0
    last_attempted_name: str | None = None

    for marker_path in ordered_markers:
        if attempted >= max_markers:
            break
        attempted += 1
        last_attempted_name = marker_path.name
        if mutation_fence is not None:
            mutation_fence()
        # Phase 1: non-authoritative discovery read
        try:
            raw = read_json(marker_path)
            dirty = raw.get("dirty") if isinstance(raw, dict) else None
            if not isinstance(dirty, dict):
                continue
            discovered_digest = _dirty_payload_digest(dirty)
            op_id = str(dirty["op_id"])
            if dirty.get("kind") == "compaction":
                if _recover_compaction_marker(cfg, dirty, mutation_fence=mutation_fence):
                    reconciled += 1
                continue
            task_ids = sorted({str(t) for t in dirty.get("task_ids", []) if isinstance(t, str)})
            old_bkeys = [str(k) for k in dirty.get("old_bucket_keys", []) if isinstance(k, str)]
            new_bkeys = [str(k) for k in dirty.get("new_bucket_keys", []) if isinstance(k, str)]
            submission_op_id = dirty.get("submission_op_id")
        except (FileNotFoundError, OSError, KeyError, TypeError, ValueError):
            continue

        # Phase 2: acquire authoritative schema_writer_lock -> sorted task_locks
        with schema_writer_lock(cfg):
            with task_locks(root, task_ids):
                if mutation_fence is not None:
                    mutation_fence()
                # Re-read and verify full canonical marker content digest under locks (P1-9)
                if not marker_path.exists():
                    continue
                try:
                    verified = read_json(marker_path).get("dirty")
                except (FileNotFoundError, OSError, ValueError):
                    continue
                if (
                    not isinstance(verified, dict)
                    or verified.get("op_id") != op_id
                    or _dirty_payload_digest(verified) != discovered_digest
                ):
                    continue

                # Submission-aware handling (§4.2 #3 & §5.4)
                if isinstance(submission_op_id, str) and submission_op_id:
                    sub_path = submission_path(root, submission_op_id)
                    try:
                        sub_doc = read_json(sub_path)
                    except (FileNotFoundError, OSError, ValueError):
                        # Missing or unreadable submission record lacks authoritative proof; retain marker (B5)
                        continue
                    sub_op = (
                        (sub_doc.get("submission") or sub_doc.get("operation")) if isinstance(sub_doc, dict) else None
                    )
                    sub_state = sub_op.get("state") if isinstance(sub_op, dict) else None
                    if sub_state not in {"preparing", "committing", "committed", "aborted", "blocked"}:
                        continue
                    if sub_state in {"preparing", "committing", "blocked"}:
                        # Never delete marker or index uncommitted tasks while submission is committing/blocked
                        continue
                    if sub_state == "aborted":
                        # Purge any leftover staged entries for these tasks
                        mutations = [
                            BucketMutation(task_id=tid, old_bucket_key=bkey, new_bucket=None, new_entry=None)
                            for tid in task_ids
                            for bkey in sorted(set(old_bkeys) | set(new_bkeys))
                        ]
                        _apply_mutations_under_leaf_locks(
                            cfg,
                            mutations,
                            always_bump_index_revision=True,
                            allow_committed_recovery=True,
                            mutation_fence=mutation_fence,
                        )
                        delete_dirty_marker(cfg, op_id, mutation_fence=mutation_fence)
                        reconciled += 1
                        continue
                    # sub_state == "committed" falls through to bidirectional Task-truth reconciliation

                # Bidirectional reconciliation of both old_bucket_keys and new_bucket_keys
                all_scope_keys = sorted(set(old_bkeys) | set(new_bkeys))
                mutations: list[BucketMutation] = []
                uncertain_task_read = False
                for tid in task_ids:
                    tpath = task_path(root, tid)
                    task: TaskRecord | None = None
                    try:
                        task = TaskRecord.from_dict(read_json(tpath))
                    except FileNotFoundError:
                        task = None
                    except (OSError, ValueError):
                        # Never treat unreadable/corrupt Task JSON as deleted! Retain dirty marker.
                        uncertain_task_read = True
                        break
                    target_addr = (
                        bucket_address_for_task(task) if task is not None and task_is_ready_v3_indexable(task) else None
                    )
                    target_entry = (
                        BucketEntry(
                            queue_rank=int(task.queue_rank),
                            task_id=task.task_id,
                            ready_gen=task.ready_generation,
                        )
                        if task is not None and target_addr is not None and task.queue_rank is not None
                        else None
                    )
                    # Remove from every candidate bucket in scope that is not target_addr
                    for bkey in all_scope_keys:
                        if target_addr is None or bkey != target_addr.bucket_key:
                            mutations.append(
                                BucketMutation(task_id=tid, old_bucket_key=bkey, new_bucket=None, new_entry=None)
                            )
                    # Upsert into target_addr if indexable
                    if target_addr is not None and target_entry is not None:
                        mutations.append(
                            BucketMutation(
                                task_id=tid,
                                old_bucket_key=target_addr.bucket_key,
                                new_bucket=target_addr,
                                new_entry=target_entry,
                            )
                        )
                if uncertain_task_read:
                    continue
                _apply_mutations_under_leaf_locks(
                    cfg,
                    mutations,
                    always_bump_index_revision=True,
                    allow_committed_recovery=True,
                    mutation_fence=mutation_fence,
                )
                delete_dirty_marker(cfg, op_id, mutation_fence=mutation_fence)
                reconciled += 1

    if last_attempted_name is not None:
        _write_recovery_cursor(root, last_attempted_name, mutation_fence=mutation_fence)
    return reconciled


def _collect_deletable_dirty_markers(root: Path) -> list[Path]:
    """Return dirty marker paths safe to remove at the end of a full rebuild (retaining active/missing evidence)."""
    dirty_dir = ready_v3_dirty_dir(root)
    deletable: list[Path] = []
    if not dirty_dir.exists():
        return deletable
    for marker in sorted(dirty_dir.iterdir()):
        if not marker.is_file():
            continue
        keep_marker = False
        try:
            dirty_body = read_json(marker).get("dirty")
            sub_id = dirty_body.get("submission_op_id") if isinstance(dirty_body, dict) else None
            if isinstance(sub_id, str) and sub_id:
                try:
                    sub_doc = read_json(submission_path(root, sub_id))
                except (FileNotFoundError, OSError, ValueError):
                    # Retain marker whenever authoritative submission evidence is absent or unreadable (B5)
                    keep_marker = True
                else:
                    sub_op = (
                        (sub_doc.get("submission") or sub_doc.get("operation")) if isinstance(sub_doc, dict) else None
                    )
                    if isinstance(sub_op, dict) and sub_op.get("state") in {
                        "preparing",
                        "committing",
                        "blocked",
                    }:
                        keep_marker = True
        except (FileNotFoundError, OSError, ValueError):
            keep_marker = True
        if not keep_marker:
            deletable.append(marker)
    return deletable


def _ingest_task_file_for_rebuild(
    root: Path,
    entry: Path,
    submission_state_cache: dict[str, str | None],
) -> tuple[str, dict[str, Any] | None]:
    """Validate and convert one Task JSON file into a staged rebuild entry (or None if not indexable)."""
    try:
        task = TaskRecord.from_dict(read_json(entry))
    except (OSError, ValueError) as exc:
        raise ReadyV3StorageError(
            f"Cannot publish active ready_v3 rebuild: unreadable Task record {entry}: {exc}"
        ) from exc
    if not task_is_ready_v3_indexable(task) or task.queue_rank is None:
        return task.task_id, None
    if task.submission_operation_id:
        sid = task.submission_operation_id
        if sid not in submission_state_cache:
            try:
                sdoc = read_json(submission_path(root, sid))
            except (FileNotFoundError, OSError, ValueError) as exc:
                raise ReadyV3StorageError(
                    f"Cannot publish active ready_v3 rebuild: unavailable submission {sid!r}: {exc}"
                ) from exc
            sop = (sdoc.get("submission") or sdoc.get("operation")) if isinstance(sdoc, dict) else None
            sub_state = sop.get("state") if isinstance(sop, dict) else None
            if sub_state not in {"preparing", "committing", "committed", "aborted", "blocked"}:
                raise ReadyV3StorageError(
                    f"Cannot publish active ready_v3 rebuild: invalid submission {sid!r} state {sub_state!r}"
                )
            submission_state_cache[sid] = sub_state
        if submission_state_cache[sid] != "committed":
            return task.task_id, None
    addr = bucket_address_for_task(task)
    return task.task_id, {
        "owner_key": addr.owner_key,
        "bucket_name": addr.bucket_name,
        "eligibility_key": addr.eligibility_key,
        "lane": addr.lane,
        "width": int(addr.width),
        "subset_machines": list(addr.subset_machines),
        "queue_rank": int(task.queue_rank),
        "task_id": task.task_id,
        "ready_gen": int(task.ready_generation),
    }


def _publish_staged_rebuild(
    cfg: object,
    staged_entries: dict[str, dict[str, Any]],
    *,
    prev_index_rev: int,
    new_rebuild_gen: int,
    mutation_fence: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Commit validated staged rebuild entries cleanly under MutationFence after all reads succeed (P1-2)."""
    root = cfg.shared_root
    buckets_by_owner: dict[str, dict[str, tuple[BucketAddress, list[BucketEntry]]]] = {}
    subsets_by_owner: dict[str, dict[str, list[str]]] = {}
    for item in staged_entries.values():
        subset_machines = tuple(str(m) for m in item.get("subset_machines", ()))
        addr = BucketAddress(
            owner_key=str(item["owner_key"]),
            lane=str(item["lane"]),
            width=int(item["width"]),
            eligibility_key=str(item["eligibility_key"]),
            subset_machines=subset_machines,
        )
        owner_buckets = buckets_by_owner.setdefault(addr.owner_key, {})
        if addr.bucket_name not in owner_buckets:
            owner_buckets[addr.bucket_name] = (addr, [])
        owner_buckets[addr.bucket_name][1].append(
            BucketEntry(
                queue_rank=int(item["queue_rank"]),
                task_id=str(item["task_id"]),
                ready_gen=int(item["ready_gen"]),
            )
        )
        if addr.eligibility_key.startswith("subset.") and subset_machines:
            sub_id = addr.eligibility_key[len("subset.") :]
            subsets_by_owner.setdefault(addr.owner_key, {})[sub_id] = list(subset_machines)

    deletable_markers = _collect_deletable_dirty_markers(root)
    owners_dir = shared_paths(root)["ready_v3_owners_dir"]
    dirty_dir = ready_v3_dirty_dir(root)

    with fenced_mutations(root, mutation_fence):
        ready_v3_root(root).mkdir(parents=True, exist_ok=True)
        atomic_replace(
            ready_v3_state_path(root),
            {
                "ready_v3": {
                    "schema_version": READY_V3_SCHEMA_VERSION,
                    "state": "rebuilding",
                    "index_revision": prev_index_rev,
                    "rebuild_generation": new_rebuild_gen,
                    "updated_at": utc_now(),
                }
            },
        )
        if owners_dir.exists():
            if mutation_fence is not None:
                mutation_fence()
            check_mutation_fence(owners_dir)
            shutil.rmtree(owners_dir)
        owners_dir.mkdir(parents=True, exist_ok=True)
        for marker in deletable_markers:
            if mutation_fence is not None:
                mutation_fence()
            check_mutation_fence(marker)
            marker.unlink(missing_ok=True)
        dirty_dir.mkdir(parents=True, exist_ok=True)

        over_cap_owners: list[str] = []
        owners_entries: dict[str, Any] = {}
        for owner_key, owner_buckets in sorted(buckets_by_owner.items()):
            buckets_meta: dict[str, Any] = {}
            for bname, (addr, entries) in sorted(owner_buckets.items()):
                page_count, page_bounds = _write_bucket_pages(
                    root,
                    owner_key,
                    bname,
                    entries,
                    previous_page_count=0,
                    revision=1,
                )
                if page_count > 0:
                    buckets_meta[bname] = {
                        "eligibility_key": addr.eligibility_key,
                        "lane": addr.lane,
                        "width": addr.width,
                        "revision": 1,
                        "page_count": page_count,
                        "entry_count": len(entries),
                        "page_bounds": page_bounds,
                    }
            if owner_key in subsets_by_owner:
                if len(subsets_by_owner[owner_key]) > MAX_SUBSETS_PER_OWNER:
                    over_cap_owners.append(owner_key)
                atomic_replace(
                    ready_v3_owner_subsets_path(root, owner_key),
                    {
                        "subsets": {
                            "schema_version": READY_V3_SCHEMA_VERSION,
                            "revision": 1,
                            "entries": subsets_by_owner[owner_key],
                        }
                    },
                )
            if buckets_meta:
                atomic_replace(
                    ready_v3_owner_manifest_path(root, owner_key),
                    {
                        "manifest": {
                            "schema_version": READY_V3_SCHEMA_VERSION,
                            "owner_key": owner_key,
                            "revision": 1,
                            "buckets": buckets_meta,
                        }
                    },
                )
                owners_entries[owner_key] = _owner_entry_metadata(owner_key, 1)

        atomic_replace(
            ready_v3_owners_path(root),
            {
                "owners": {
                    "schema_version": READY_V3_SCHEMA_VERSION,
                    "revision": prev_index_rev + 1,
                    "entries": owners_entries,
                }
            },
        )
        final_state: dict[str, Any] = {
            "schema_version": READY_V3_SCHEMA_VERSION,
            "state": "degraded" if over_cap_owners else "active",
            "index_revision": prev_index_rev + 1,
            "rebuild_generation": new_rebuild_gen,
            "updated_at": utc_now(),
        }
        if over_cap_owners:
            final_state["degraded_reason"] = f"subset_cap_exceeded:{','.join(sorted(over_cap_owners))}"
        bpath = ready_v3_build_path(root)
        check_mutation_fence(bpath)
        bpath.unlink(missing_ok=True)
        atomic_replace(ready_v3_state_path(root), {"ready_v3": final_state})
        return final_state


def rebuild_ready_v3(
    cfg: object,
    *,
    hold_schema_lock: bool = True,
    mutation_fence: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Full crash-safe rebuild of ready_v3 from authoritative Task records under exclusive schema_lock."""
    if hold_schema_lock:
        with schema_lock(cfg.shared_root):
            return rebuild_ready_v3(cfg, hold_schema_lock=False, mutation_fence=mutation_fence)

    root = cfg.shared_root
    from ..project_activation import project_activation_transaction, read_project_activation

    if mutation_fence is not None:
        mutation_fence()
    if (shared_paths(root)["project"] / "identity.json").exists() and read_project_activation(root) is None:
        with project_activation_transaction(cfg, "ready_v3_rebuild", before_write=mutation_fence):
            pass

    with ready_v3_catalog_lock(root):
        if mutation_fence is not None:
            mutation_fence()
        prev_state = read_ready_v3_state(cfg)
        prev_index_rev = int(prev_state["index_revision"]) if prev_state else 0
        prev_rebuild_gen = int(prev_state["rebuild_generation"]) if prev_state else 0
        new_rebuild_gen = prev_rebuild_gen + 1

        # Scan and validate all Tasks BEFORE touching owners_dir or deleting dirty markers (P1-2)
        tasks_dir = shared_paths(root)["tasks"]
        staged_entries: dict[str, dict[str, Any]] = {}
        submission_state_cache: dict[str, str | None] = {}
        if tasks_dir.exists():
            for entry in sorted(tasks_dir.iterdir()):
                if not entry.is_file() or not entry.name.endswith(".json"):
                    continue
                tid, item = _ingest_task_file_for_rebuild(root, entry, submission_state_cache)
                if item is not None:
                    staged_entries[tid] = item

        return _publish_staged_rebuild(
            cfg,
            staged_entries,
            prev_index_rev=prev_index_rev,
            new_rebuild_gen=new_rebuild_gen,
            mutation_fence=mutation_fence,
        )


def _advance_bounded_rebuild_step(
    cfg: object,
    *,
    max_tasks: int = 64,
    mutation_fence: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Advance a bounded, resumable rebuild slice under schema_lock and return protocol-valid build evidence (P0-5, P1-8)."""
    root = cfg.shared_root
    from ..project_activation import project_activation_transaction, read_project_activation

    max_tasks = max(1, int(max_tasks))
    with schema_lock(root):
        if mutation_fence is not None:
            mutation_fence()
        if (shared_paths(root)["project"] / "identity.json").exists() and read_project_activation(root) is None:
            with project_activation_transaction(cfg, "ready_v3_rebuild", before_write=mutation_fence):
                pass
        with ready_v3_catalog_lock(root):
            if mutation_fence is not None:
                mutation_fence()
            prev_state = read_ready_v3_state(cfg)
            prev_index_rev = int(prev_state["index_revision"]) if prev_state else 0
            prev_rebuild_gen = int(prev_state["rebuild_generation"]) if prev_state else 0
            bpath = ready_v3_build_path(root)
            build_doc: dict[str, Any] | None = None
            if prev_state is not None and prev_state.get("state") == "building" and bpath.exists():
                try:
                    raw_build = read_json(bpath)
                    candidate = raw_build.get("build") if isinstance(raw_build, dict) else None
                    if (
                        isinstance(candidate, dict)
                        and isinstance(candidate.get("build_id"), str)
                        and candidate.get("build_id")
                        and int(candidate.get("rebuild_generation", -1)) == prev_rebuild_gen
                        and isinstance(candidate.get("staged_entries"), dict)
                    ):
                        build_doc = candidate
                except (OSError, ValueError, TypeError):
                    build_doc = None

            if build_doc is None:
                build_id = f"bld_{new_id()}"
                rebuild_gen = prev_rebuild_gen + 1
                base_index_rev = prev_index_rev
                after_file: str | None = None
                staged_entries: dict[str, dict[str, Any]] = {}
            else:
                build_id = str(build_doc["build_id"])
                rebuild_gen = int(build_doc["rebuild_generation"])
                base_index_rev = int(build_doc.get("base_index_revision", prev_index_rev))
                raw_after = build_doc.get("after_file")
                after_file = str(raw_after) if isinstance(raw_after, str) and raw_after else None
                staged_entries = dict(build_doc["staged_entries"])

            tasks_dir = shared_paths(root)["tasks"]
            task_files: list[Path] = []
            if tasks_dir.exists():
                task_files = [p for p in sorted(tasks_dir.iterdir()) if p.is_file() and p.name.endswith(".json")]
            remaining = [p for p in task_files if after_file is None or p.name > after_file]
            batch = remaining[:max_tasks]
            has_more = len(remaining) > len(batch)

            submission_state_cache: dict[str, str | None] = {}
            for entry in batch:
                tid, item = _ingest_task_file_for_rebuild(root, entry, submission_state_cache)
                if item is None:
                    staged_entries.pop(tid, None)
                else:
                    staged_entries[tid] = item
                after_file = entry.name

            if has_more:
                with fenced_mutations(root, mutation_fence):
                    ready_v3_root(root).mkdir(parents=True, exist_ok=True)
                    atomic_replace(
                        bpath,
                        {
                            "build": {
                                "schema_version": READY_V3_SCHEMA_VERSION,
                                "build_id": build_id,
                                "phase": "backfill",
                                "rebuild_generation": rebuild_gen,
                                "base_index_revision": base_index_rev,
                                "after_file": after_file,
                                "staged_entries": staged_entries,
                                "updated_at": utc_now(),
                            }
                        },
                    )
                    atomic_replace(
                        ready_v3_state_path(root),
                        {
                            "ready_v3": {
                                "schema_version": READY_V3_SCHEMA_VERSION,
                                "state": "building",
                                "index_revision": base_index_rev,
                                "rebuild_generation": rebuild_gen,
                                "build_id": build_id,
                                "phase": "backfill",
                                "updated_at": utc_now(),
                            }
                        },
                    )
                return {
                    "state": "building",
                    "revision": base_index_rev,
                    "build_id": build_id,
                    "phase": "backfill",
                }

            final_state = _publish_staged_rebuild(
                cfg,
                staged_entries,
                prev_index_rev=base_index_rev,
                new_rebuild_gen=rebuild_gen,
                mutation_fence=mutation_fence,
            )
            return {
                "state": str(final_state["state"]),
                "revision": int(final_state["index_revision"]),
                "build_id": None,
                "phase": None,
            }


def _read_compaction_cursor(root: Path) -> str | None:
    path = ready_v3_compaction_cursor_path(root)
    if not path.exists():
        return None
    try:
        doc = read_json(path)
    except (OSError, ValueError):
        return None
    body = doc.get("compaction_cursor") if isinstance(doc, dict) else None
    last = body.get("last_bucket") if isinstance(body, dict) else None
    return str(last) if isinstance(last, str) and last else None


def _write_compaction_cursor(
    root: Path,
    last_bucket: str,
    *,
    mutation_fence: Callable[[], None] | None = None,
) -> None:
    with fenced_mutations(root, mutation_fence):
        atomic_replace(
            ready_v3_compaction_cursor_path(root),
            {"compaction_cursor": {"schema_version": READY_V3_SCHEMA_VERSION, "last_bucket": last_bucket}},
        )


def _compact_stale_prefixes_bounded(
    cfg: object,
    *,
    max_entries: int = 64,
    dead_threshold: int = COMPACTION_DEAD_THRESHOLD,
    mutation_fence: Callable[[], None] | None = None,
) -> int:
    """Bounded stale-prefix inspection and compaction under MutationFence for production workers (P1-7)."""
    if max_entries <= 0:
        return 0
    root = cfg.shared_root
    state = read_ready_v3_state(cfg)
    if state is None or state.get("state") != "active" or has_dirty_markers(cfg):
        return 0
    owners_doc = read_ready_v3_owners(cfg, require_present=True)
    owner_items = sorted(owners_doc.get("entries", {}).items())
    if not owner_items:
        return 0

    last_bucket = _read_compaction_cursor(root)
    last_owner, last_bname = last_bucket.split("/", 1) if (last_bucket and "/" in last_bucket) else (None, None)
    start_idx = 0
    if last_owner is not None:
        for idx, (okey, _ometa) in enumerate(owner_items):
            if okey >= last_owner:
                start_idx = idx
                break
    ordered_owners = owner_items[start_idx:] + owner_items[:start_idx]
    split_head_owner = bool(last_owner is not None and ordered_owners and ordered_owners[0][0] == last_owner)
    if split_head_owner:
        ordered_owners.append(ordered_owners[0])

    budget = int(max_entries)
    compaction_targets: list[tuple[str, list[tuple[str, int]]]] = []
    last_attempted_bucket: str | None = None

    for pass_idx, (owner_key, owner_meta) in enumerate(ordered_owners):
        if budget <= 0:
            break
        manifest = read_owner_manifest(root, owner_key, require_present=True)
        expected_rev = owner_meta.get("revision") if isinstance(owner_meta, dict) else None
        if int(manifest.get("revision", -1)) != expected_rev:
            raise ReadyV3StorageError(
                f"ready_v3 owner manifest revision mismatch for {owner_key!r}: "
                f"catalog={expected_rev!r}, manifest={manifest.get('revision')!r}"
            )
        bucket_items = sorted(manifest.get("buckets", {}).items())
        if split_head_owner and pass_idx == 0 and last_bname is not None:
            bucket_items = [(bn, bm) for bn, bm in bucket_items if bn > last_bname]
        elif split_head_owner and pass_idx == len(ordered_owners) - 1 and last_bname is not None:
            bucket_items = [(bn, bm) for bn, bm in bucket_items if bn <= last_bname]

        for bname, bmeta in bucket_items:
            if budget <= 0:
                break
            bkey = f"{owner_key}/{bname}"
            last_attempted_bucket = bkey
            page_count = int(bmeta.get("page_count", 0))
            bucket_rev = int(bmeta.get("revision", 0))
            raw_bounds = bmeta.get("page_bounds")
            stale_pairs: list[tuple[str, int]] = []
            hit_live = False
            for p_idx in range(page_count):
                if budget <= 0 or hit_live:
                    break
                expected_count = (
                    int(raw_bounds[p_idx]["entry_count"])
                    if isinstance(raw_bounds, list) and p_idx < len(raw_bounds)
                    else None
                )
                entries = read_bucket_page(
                    root,
                    owner_key,
                    bname,
                    p_idx,
                    expected_revision=bucket_rev if bucket_rev > 0 else None,
                    expected_entry_count=expected_count,
                )
                for entry in entries:
                    if budget <= 0:
                        break
                    budget -= 1
                    try:
                        task = TaskRecord.from_dict(read_json(task_path(root, entry.task_id)))
                    except FileNotFoundError:
                        stale_pairs.append((entry.task_id, int(entry.ready_gen)))
                        continue
                    except (OSError, ValueError):
                        hit_live = True
                        break
                    if (
                        not task_is_ready_v3_indexable(task)
                        or int(task.ready_generation) != int(entry.ready_gen)
                        or bucket_address_for_task(task).bucket_key != bkey
                    ):
                        stale_pairs.append((entry.task_id, int(entry.ready_gen)))
                    else:
                        hit_live = True
                        break
            if len(stale_pairs) > dead_threshold:
                compaction_targets.append((bkey, stale_pairs))

    total_removed = 0
    for bkey, stale_pairs in compaction_targets:
        total_removed += compact_bucket_stale_entries(cfg, bkey, stale_pairs, mutation_fence=mutation_fence)
    if last_attempted_bucket is not None:
        _write_compaction_cursor(root, last_attempted_bucket, mutation_fence=mutation_fence)
    return total_removed


def advance_ranked_ready_index_build(
    cfg: object,
    *,
    max_markers: int = 64,
    max_tasks: int = 64,
    mutation_fence: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Bounded worker-side repair, stale compaction, and rebuild progression under MutationFence."""
    if mutation_fence is not None:
        mutation_fence()
    root = cfg.shared_root
    state = read_ready_v3_state(cfg)
    if state is None or state.get("state") != "active" or ready_v3_build_path(root).exists():
        return _advance_bounded_rebuild_step(cfg, max_tasks=max_tasks, mutation_fence=mutation_fence)

    try:
        if has_dirty_markers(cfg):
            recover_dirty_markers(cfg, max_markers=max_markers, mutation_fence=mutation_fence)
        else:
            _compact_stale_prefixes_bounded(cfg, max_entries=max_tasks, mutation_fence=mutation_fence)
        state = read_ready_v3_state(cfg)
        if state is None or state.get("state") != "active" or ready_v3_build_path(root).exists():
            return _advance_bounded_rebuild_step(cfg, max_tasks=max_tasks, mutation_fence=mutation_fence)
        return {
            "state": str(state["state"]),
            "revision": int(state["index_revision"]),
            "build_id": None,
            "phase": None,
        }
    except ReadyV3StorageError:
        # Escalate structural manifest/catalog mismatches cleanly to bounded rebuild (P0-4)
        return _advance_bounded_rebuild_step(cfg, max_tasks=max_tasks, mutation_fence=mutation_fence)


def verify_ranked_bucket_membership(
    cfg: object,
    bucket_key: str,
    *,
    task_id: str,
    queue_rank: int,
    ready_gen: int,
) -> bool:
    """Verify under authoritative state that *task_id* is published with exact (queue_rank, ready_gen) in *bucket_key*.

    Preserves Weak observe-next: unrelated bucket revision changes remain valid as long as
    the candidate entry itself is still published in that bucket at the expected rank & generation.
    """
    root = cfg.shared_root
    state = read_ready_v3_state(cfg)
    if state is None or state.get("state") != "active" or has_dirty_markers(cfg):
        return False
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
        target_key = (int(queue_rank), task_id)
        if isinstance(raw_bounds, list) and len(raw_bounds) == page_count:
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
                e.task_id == task_id and int(e.queue_rank) == int(queue_rank) and int(e.ready_gen) == int(ready_gen)
                for e in entries
            )
        for p_idx in range(page_count):
            entries = read_bucket_page(root, addr.owner_key, addr.bucket_name, p_idx, expected_revision=bucket_rev)
            if any(
                e.task_id == task_id and int(e.queue_rank) == int(queue_rank) and int(e.ready_gen) == int(ready_gen)
                for e in entries
            ):
                return True
        return False
    except (ReadyV3StorageError, OSError, ValueError, TypeError, KeyError):
        return False


def compute_task_relative_position(cfg: object, task: TaskRecord, *, max_page_reads: int = 256) -> int | str | None:
    """Compute 1-based relative queue position for a queued ranked Task, or 'unknown' if index incomplete."""
    if not task.is_ranked_queue or task.state.get("projection") != "queued" or task.queue_rank is None:
        return None
    from .traversal import capture_ready_v3_witness

    root = cfg.shared_root
    pre_witness = capture_ready_v3_witness(cfg, allow_dirty=False)
    if pre_witness is None:
        return "unknown"
    target_key = (int(task.queue_rank), task.task_id)
    is_indexable = task_is_ready_v3_indexable(task)
    expected_bucket = bucket_address_for_task(task).bucket_key if is_indexable else None
    found_self = not is_indexable
    count_before = 0
    page_reads = 0

    try:
        owners_doc = read_ready_v3_owners(cfg, require_present=True)
        for owner_key, owner_meta in sorted(owners_doc.get("entries", {}).items()):
            manifest = read_owner_manifest(root, owner_key, require_present=True)
            if int(manifest.get("revision", -1)) != (
                owner_meta.get("revision") if isinstance(owner_meta, dict) else None
            ):
                return "unknown"
            for bname, bmeta in sorted(manifest.get("buckets", {}).items()):
                page_count = int(bmeta.get("page_count", 0))
                bucket_rev = int(bmeta.get("revision", 0))
                raw_bounds = bmeta.get("page_bounds")
                bkey = f"{owner_key}/{bname}"
                if isinstance(raw_bounds, list) and len(raw_bounds) == page_count:
                    for p_idx, bound in enumerate(raw_bounds):
                        max_key = (int(bound["max_rank"]), str(bound["max_task_id"]))
                        min_key = (int(bound["min_rank"]), str(bound["min_task_id"]))
                        if max_key < target_key:
                            if page_reads >= max_page_reads:
                                return "unknown"
                            page_reads += 1
                            ppath = ready_v3_bucket_page_path(
                                root,
                                owner_key,
                                bname,
                                p_idx,
                                revision=bucket_rev if bucket_rev > 0 else None,
                            )
                            if not ppath.is_file() and (
                                bucket_rev <= 0
                                or not ready_v3_bucket_page_path(root, owner_key, bname, p_idx).is_file()
                            ):
                                return "unknown"
                            count_before += int(bound["entry_count"])
                            continue
                        if min_key > target_key:
                            break
                        if page_reads >= max_page_reads:
                            return "unknown"
                        page_reads += 1
                        entries = read_bucket_page(
                            root,
                            owner_key,
                            bname,
                            p_idx,
                            expected_revision=bucket_rev,
                            expected_entry_count=int(bound["entry_count"]),
                        )
                        for e in entries:
                            if e.sort_key() < target_key:
                                count_before += 1
                            elif (
                                bkey == expected_bucket
                                and e.task_id == task.task_id
                                and int(e.queue_rank) == int(task.queue_rank)
                                and int(e.ready_gen) == int(task.ready_generation)
                            ):
                                found_self = True
                else:
                    for p_idx in range(page_count):
                        if page_reads >= max_page_reads:
                            return "unknown"
                        page_reads += 1
                        entries = read_bucket_page(root, owner_key, bname, p_idx, expected_revision=bucket_rev)
                        for e in entries:
                            if e.sort_key() < target_key:
                                count_before += 1
                            elif (
                                bkey == expected_bucket
                                and e.task_id == task.task_id
                                and int(e.queue_rank) == int(task.queue_rank)
                                and int(e.ready_gen) == int(task.ready_generation)
                            ):
                                found_self = True
    except (ReadyV3StorageError, OSError, ValueError, TypeError, KeyError):
        return "unknown"

    if not found_self:
        return "unknown"
    post_witness = capture_ready_v3_witness(cfg, allow_dirty=False)
    if post_witness is None or post_witness != pre_witness:
        return "unknown"
    return count_before + 1
