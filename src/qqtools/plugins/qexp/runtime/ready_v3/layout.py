"""Bucket addressing, paths, and layout constants for sidecar ready_v3 index."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from ..paths import shared_paths
from ..records import TaskRecord

READY_V3_SCHEMA_VERSION = 1
MAX_PAGE_BYTES = 56 * 1024  # Strictly < 64 KiB
MAX_PAGE_ENTRIES = 512
MAX_SUBSETS_PER_OWNER = 64
COMPACTION_DEAD_THRESHOLD = 16


@dataclass(frozen=True, slots=True)
class BucketAddress:
    """Canonical location of one (owner_key, eligibility_key, lane, width) bucket."""

    owner_key: str
    eligibility_key: str
    lane: str
    width: int
    subset_machines: tuple[str, ...] = ()

    @property
    def bucket_name(self) -> str:
        return f"{self.eligibility_key}.{self.lane}.{self.width}"

    @property
    def bucket_key(self) -> str:
        return f"{self.owner_key}/{self.bucket_name}"

    @property
    def lock_id(self) -> str:
        return f"{self.owner_key}__{self.bucket_name}"


def subset_id_for_machines(machines: Iterable[str]) -> str:
    """Deterministic 12-hex identifier for a sorted unique machine subset."""
    ordered = sorted(set(machines))
    if len(ordered) < 2:
        raise ValueError("subset_id requires at least two distinct machines.")
    return hashlib.sha256(",".join(ordered).encode("utf-8")).hexdigest()[:12]


def parse_bucket_key(bucket_key: str) -> BucketAddress:
    """Parse '<owner_key>/<eligibility_key>.<lane>.<width>' into a BucketAddress."""
    if "/" not in bucket_key:
        raise ValueError(f"Invalid ready_v3 bucket_key {bucket_key!r}.")
    owner_key, bucket_name = bucket_key.split("/", 1)
    parts = bucket_name.rsplit(".", 2)
    if len(parts) != 3:
        raise ValueError(f"Invalid ready_v3 bucket_name {bucket_name!r}.")
    eligibility_key, lane, width_str = parts
    if lane not in {"gpu", "cpu"}:
        raise ValueError(f"Invalid ready_v3 lane {lane!r}.")
    width = int(width_str)
    if width < 1:
        raise ValueError(f"Invalid ready_v3 width {width!r}.")
    return BucketAddress(owner_key=owner_key, eligibility_key=eligibility_key, lane=lane, width=width)


def bucket_lock_id(bucket_key: str) -> str:
    return bucket_key.replace("/", "__")


def task_is_ready_v3_indexable(task: TaskRecord) -> bool:
    """Return True iff a ranked TaskRecord belongs in a ready_v3 bucket.

    Dependency-waiting Tasks remain in-bucket (per §5.2); paused, claimed,
    cancelling, and non-queued Tasks are excluded.
    """
    if not task.is_ranked_queue:
        return False
    if task.state.get("projection") != "queued":
        return False
    if task.is_paused:
        return False
    if task.control.get("cancellation_requested_at") is not None:
        return False
    if task.claim_control.get("active_claim") is not None:
        return False
    return True


def bucket_address_for_task(task: TaskRecord) -> BucketAddress:
    """Derive the canonical ready_v3 BucketAddress for a ranked TaskRecord."""
    if not task.is_ranked_queue or task.placement is None:
        raise ValueError(f"Task {task.task_id!r} is not a ranked-queue-v1 Task.")
    lane = task.spec.lane
    width = task.spec.requested_gpus if lane == "gpu" else int(task.spec.requested_cpus or 0)
    if width < 1:
        raise ValueError(f"Task {task.task_id!r} has invalid resource width {width}.")
    mode = task.placement["mode"]
    machines = tuple(task.placement["machines"])
    if task.group_name is not None:
        owner_key = f"group.{task.group_name}"
        if mode == "group":
            return BucketAddress(owner_key=owner_key, eligibility_key="pool", lane=lane, width=width)
        if len(machines) == 1:
            return BucketAddress(owner_key=owner_key, eligibility_key=f"pin.{machines[0]}", lane=lane, width=width)
        sub_id = subset_id_for_machines(machines)
        return BucketAddress(
            owner_key=owner_key,
            eligibility_key=f"subset.{sub_id}",
            lane=lane,
            width=width,
            subset_machines=machines,
        )
    # Standalone ungrouped Task
    if len(machines) == 1:
        return BucketAddress(
            owner_key=f"machine.{machines[0]}",
            eligibility_key=f"pin.{machines[0]}",
            lane=lane,
            width=width,
        )
    sub_id = subset_id_for_machines(machines)
    return BucketAddress(
        owner_key="standalone",
        eligibility_key=f"subset.{sub_id}",
        lane=lane,
        width=width,
        subset_machines=machines,
    )


def ready_v3_root(root: Path) -> Path:
    return shared_paths(root)["ready_v3"]


def ready_v3_state_path(root: Path) -> Path:
    return shared_paths(root)["ready_v3_state"]


def ready_v3_owners_path(root: Path) -> Path:
    return shared_paths(root)["ready_v3_owners"]


def ready_v3_build_path(root: Path) -> Path:
    return ready_v3_root(root) / "build.json"


def ready_v3_recovery_cursor_path(root: Path) -> Path:
    return ready_v3_root(root) / "recovery_cursor.json"


def ready_v3_compaction_cursor_path(root: Path) -> Path:
    return ready_v3_root(root) / "compaction_cursor.json"


def ready_v3_dirty_dir(root: Path) -> Path:
    return shared_paths(root)["ready_v3_dirty"]


def ready_v3_dirty_marker_path(root: Path, op_id: str) -> Path:
    return ready_v3_dirty_dir(root) / f"{op_id}.json"


def ready_v3_owner_dir(root: Path, owner_key: str) -> Path:
    return shared_paths(root)["ready_v3_owners_dir"] / owner_key


def ready_v3_owner_manifest_path(root: Path, owner_key: str) -> Path:
    return ready_v3_owner_dir(root, owner_key) / "manifest.json"


def ready_v3_owner_subsets_path(root: Path, owner_key: str) -> Path:
    return ready_v3_owner_dir(root, owner_key) / "subsets.json"


def ready_v3_bucket_page_path(
    root: Path,
    owner_key: str,
    bucket_name: str,
    page_index: int,
    *,
    revision: int | None = None,
) -> Path:
    if revision is not None:
        return (
            ready_v3_owner_dir(root, owner_key) / "buckets" / f"{bucket_name}.r{int(revision)}.p{page_index:03d}.json"
        )
    return ready_v3_owner_dir(root, owner_key) / "buckets" / f"{bucket_name}.p{page_index:03d}.json"
