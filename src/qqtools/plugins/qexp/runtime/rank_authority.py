"""Durable monotonic queue_rank allocator for ranked-queue-v1 Projects."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from .locks import rank_authority_lock, schema_lock
from .paths import shared_paths
from .store import atomic_replace, fenced_mutations, read_json

RANK_AUTHORITY_SCHEMA_VERSION = 1
_ALLOWED_KEYS = frozenset({"schema_version", "min_rank", "max_rank", "revision"})


def rank_authority_path(root: Path) -> Path:
    return shared_paths(root)["rank_authority"]


def _validate_record(data: Any) -> dict[str, int]:
    if not isinstance(data, dict) or set(data) != {"rank_authority"}:
        raise ValueError("rank-authority.json must contain a single 'rank_authority' object.")
    body = data["rank_authority"]
    if not isinstance(body, dict) or set(body) != _ALLOWED_KEYS:
        raise ValueError("rank_authority record has missing or unknown fields.")
    if type(body["schema_version"]) is not int or body["schema_version"] != RANK_AUTHORITY_SCHEMA_VERSION:
        raise ValueError("rank_authority schema_version is unsupported.")
    for key in ("min_rank", "max_rank", "revision"):
        if type(body[key]) is not int:
            raise ValueError(f"rank_authority.{key} must be an integer.")
    if body["revision"] < 0:
        raise ValueError("rank_authority.revision must be non-negative.")
    if body["min_rank"] > body["max_rank"]:
        raise ValueError("rank_authority min_rank cannot exceed max_rank.")
    return {
        "schema_version": RANK_AUTHORITY_SCHEMA_VERSION,
        "min_rank": body["min_rank"],
        "max_rank": body["max_rank"],
        "revision": body["revision"],
    }


def _write_record(root: Path, *, min_rank: int, max_rank: int, revision: int) -> dict[str, int]:
    record = {
        "schema_version": RANK_AUTHORITY_SCHEMA_VERSION,
        "min_rank": int(min_rank),
        "max_rank": int(max_rank),
        "revision": int(revision),
    }
    atomic_replace(rank_authority_path(root), {"rank_authority": record})
    return record


def read_rank_authority(cfg: object) -> dict[str, int]:
    """Read and validate rank-authority.json."""
    path = rank_authority_path(cfg.shared_root)
    return _validate_record(read_json(path))


def initialize_rank_authority(
    cfg: object,
    *,
    min_rank: int = 0,
    max_rank: int = 0,
    revision: int = 0,
) -> dict[str, int]:
    """Initialize or overwrite rank-authority.json under rank_authority_lock."""
    if type(min_rank) is not int or type(max_rank) is not int or type(revision) is not int:
        raise ValueError("rank authority bounds and revision must be integers.")
    if min_rank > max_rank:
        raise ValueError("min_rank cannot exceed max_rank.")
    if revision < 0:
        raise ValueError("revision must be non-negative.")
    with rank_authority_lock(cfg.shared_root):
        return _write_record(cfg.shared_root, min_rank=min_rank, max_rank=max_rank, revision=revision)


def _read_or_repair_locked(cfg: object) -> dict[str, int]:
    path = rank_authority_path(cfg.shared_root)
    try:
        return _validate_record(read_json(path))
    except (FileNotFoundError, OSError, ValueError) as exc:
        raise RuntimeError(
            f"rank-authority.json at {path} is missing or damaged ({exc}); "
            "run exclusive schema_lock rank-authority repair."
        ) from exc


def allocate_back(
    cfg: object,
    count: int = 1,
    *,
    mutation_fence: Callable[[], None] | None = None,
) -> list[int]:
    """Allocate a contiguous block [max_rank + 1 .. max_rank + count] under rank_authority_lock."""
    if type(count) is not int or count < 1:
        raise ValueError("count must be a positive integer.")
    with rank_authority_lock(cfg.shared_root):
        current = _read_or_repair_locked(cfg)
        start = current["max_rank"] + 1
        end = current["max_rank"] + count
        with fenced_mutations(cfg.shared_root, mutation_fence):
            _write_record(
                cfg.shared_root,
                min_rank=current["min_rank"],
                max_rank=end,
                revision=current["revision"] + 1,
            )
        return list(range(start, end + 1))


def allocate_front(
    cfg: object,
    count: int = 1,
    *,
    mutation_fence: Callable[[], None] | None = None,
) -> list[int]:
    """Allocate a contiguous block [min_rank - count .. min_rank - 1] under rank_authority_lock."""
    if type(count) is not int or count < 1:
        raise ValueError("count must be a positive integer.")
    with rank_authority_lock(cfg.shared_root):
        current = _read_or_repair_locked(cfg)
        start = current["min_rank"] - count
        end = current["min_rank"] - 1
        with fenced_mutations(cfg.shared_root, mutation_fence):
            _write_record(
                cfg.shared_root,
                min_rank=start,
                max_rank=current["max_rank"],
                revision=current["revision"] + 1,
            )
        return list(range(start, end + 1))


def _scan_existing_ranks(root: Path) -> list[int]:
    """Scan all existing Tasks and durable preparing/committing/committed Submission blocks for assigned ranks."""
    paths = shared_paths(root)
    ranks: list[int] = []
    valid_states = {"preparing", "committing", "committed", "aborted", "blocked"}

    from .records import TaskRecord, validate_identifier

    tasks_dir = paths["tasks"]
    if tasks_dir.exists():
        for entry in sorted(tasks_dir.iterdir()):
            if not entry.name.endswith(".json") or not entry.is_file():
                continue
            try:
                data = read_json(entry)
                task = TaskRecord.from_dict(data)
            except (OSError, ValueError) as exc:
                raise RuntimeError(f"Cannot repair rank authority: unreadable or corrupt Task {entry}: {exc}") from exc
            if task.is_ranked_queue:
                if type(task.queue_rank) is not int:
                    raise RuntimeError(f"Cannot repair rank authority: invalid queue_rank in Task {entry}.")
                ranks.append(task.queue_rank)

    submissions_dir = paths["submissions"]
    if submissions_dir.exists():
        for entry in sorted(submissions_dir.iterdir()):
            if not entry.name.endswith(".json") or not entry.is_file():
                continue
            try:
                data = read_json(entry)
                op = (data.get("submission") or data.get("operation")) if isinstance(data, dict) else None
                if not isinstance(op, dict):
                    raise ValueError("submission envelope is missing or not a JSON object")
                state = op.get("state")
                if type(state) is not str or state not in valid_states:
                    raise ValueError(f"submission state {state!r} is invalid")
                if state not in {"preparing", "committing", "committed"}:
                    continue
                if op.get("kind") == "offline_admission_baseline" and state == "committed":
                    continue
                ctx = op.get("resolved_context")
                expected_len: int | None = None
                if ctx is not None:
                    if not isinstance(ctx, dict):
                        raise ValueError("submission resolved_context must be a JSON object")
                    if "task_ids" in ctx:
                        t_ids = ctx.get("task_ids")
                        if not isinstance(t_ids, list) or not t_ids:
                            raise ValueError("submission resolved_context.task_ids must be a non-empty list")
                        for idx, tid in enumerate(t_ids):
                            validate_identifier(tid, f"task_ids[{idx}]")
                        if len(set(t_ids)) != len(t_ids):
                            raise ValueError("submission resolved_context.task_ids contains duplicates")
                        expected_len = len(t_ids)
                rank_block = op.get("allocated_ranks")
                if rank_block is not None:
                    if (
                        not isinstance(rank_block, list)
                        or not rank_block
                        or any(type(item) is not int for item in rank_block)
                        or len(set(rank_block)) != len(rank_block)
                        or (expected_len is not None and len(rank_block) != expected_len)
                    ):
                        raise ValueError("submission allocated_ranks is malformed")
                    ranks.extend(rank_block)
                if "commit_plan" in op:
                    plan = op.get("commit_plan")
                    if not isinstance(plan, dict):
                        raise ValueError("submission commit_plan must be a JSON object")
                    plan_ranks = plan.get("allocated_ranks")
                    if plan_ranks is not None:
                        if (
                            not isinstance(plan_ranks, list)
                            or not plan_ranks
                            or any(type(item) is not int for item in plan_ranks)
                            or len(set(plan_ranks)) != len(plan_ranks)
                            or (expected_len is not None and len(plan_ranks) != expected_len)
                        ):
                            raise ValueError("commit_plan.allocated_ranks list is malformed")
                        ranks.extend(plan_ranks)
            except (OSError, TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"Cannot repair rank authority: unreadable or corrupt submission {entry}: {exc}"
                ) from exc

    return ranks


def repair_rank_authority(cfg: object, *, hold_schema_lock: bool = True) -> dict[str, int]:
    """Repair missing or damaged rank-authority.json under exclusive schema_lock.

    Scans existing Tasks and unfinished committed/committing Submission blocks so
    extrema are never reset to 0 when ranked Tasks already exist.
    """
    if hold_schema_lock:
        with schema_lock(cfg.shared_root):
            return repair_rank_authority(cfg, hold_schema_lock=False)

    with rank_authority_lock(cfg.shared_root):
        previous_revision = 0
        previous_min = 0
        previous_max = 0
        path = rank_authority_path(cfg.shared_root)
        if path.exists():
            try:
                existing = _validate_record(read_json(path))
                previous_revision = existing["revision"]
                previous_min = existing["min_rank"]
                previous_max = existing["max_rank"]
            except (OSError, ValueError):
                pass
        ranks = _scan_existing_ranks(cfg.shared_root)
        if ranks:
            min_rank = min(min(ranks), previous_min, 0)
            max_rank = max(max(ranks), previous_max, 0)
        else:
            min_rank = min(previous_min, 0)
            max_rank = max(previous_max, 0)
        return _write_record(
            cfg.shared_root,
            min_rank=min_rank,
            max_rank=max_rank,
            revision=previous_revision + 1,
        )


__all__ = [
    "RANK_AUTHORITY_SCHEMA_VERSION",
    "allocate_back",
    "allocate_front",
    "initialize_rank_authority",
    "rank_authority_path",
    "read_rank_authority",
    "repair_rank_authority",
]
