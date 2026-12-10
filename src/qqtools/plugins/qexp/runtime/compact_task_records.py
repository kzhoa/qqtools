"""Record transformations for the single-Project offline Task ID cutover."""

from __future__ import annotations

from pathlib import Path

from ..offline_records import backfill_phase_changed_at
from ..task_live_progress import (
    build_live_progress_selection,
    disabled_live_progress_selection,
    validate_live_progress_selection,
    warn_invalid_live_progress_selection,
)
from .records import COMPACT_TASK_ID_PATTERN, TaskRecord, new_task_id, validate_identifier
from .task_env import build_operation_task_env, validate_operation_task_env


def allocate_rename_map(task_ids: set[str], cleanup_ids: set[str], retained_cleanup_ids: set[str]) -> dict[str, str]:
    occupied = task_ids | cleanup_ids
    mapping = {}
    for old in sorted(task_ids | retained_cleanup_ids):
        validate_identifier(old, "task_id")
        if old in {".", ".."}:
            raise ValueError(f"Unsafe legacy Task ID {old!r}")
        if COMPACT_TASK_ID_PATTERN.fullmatch(old):
            continue
        candidate = new_task_id()
        while candidate in occupied:
            candidate = new_task_id()
        occupied.add(candidate)
        mapping[old] = candidate
    return mapping


def rewrite_task(document: dict, mapping: dict[str, str]) -> None:
    task = document["task"]
    old = task["task_id"]
    task["task_id"] = mapping.get(old, old)
    if old in mapping and not task.get("name"):
        task["name"] = old
    task["depends_on_task_ids"] = sorted(mapping.get(key, key) for key in task["depends_on_task_ids"])
    backfill_phase_changed_at(document)
    TaskRecord.from_dict(document)


def rewrite_attempt(root: Path, attempt: dict, old: str, new: str) -> None:
    if attempt["task_id"] not in {old, new}:
        raise ValueError("Attempt belongs to a different Task")
    attempt["task_id"] = new
    attempt_id = validate_identifier(attempt["attempt_id"], "attempt_id")
    relative = Path(old) / f"{attempt_id}.log"
    target = Path(new) / relative.name
    paths = {str(relative): str(target), str(root / "logs" / relative): str(root / "logs" / target)}
    process = attempt["process"]
    if process.get("log_references"):
        process["log_references"] = [paths.get(ref, ref) for ref in process["log_references"]]
    for record in (attempt, process):
        if record.get("log_path") in paths:
            record["log_path"] = paths[record["log_path"]]


def admission_baseline(document: dict, mapping: dict[str, str], retained_ids: set[str]) -> dict:
    """Keep immutable publication ownership and membership slots after retiring replay keys."""
    source = document["submission"]
    task_ids = source["resolved_context"]["task_ids"]
    indices = [i for i, item in enumerate(task_ids) if item in retained_ids]
    sequences = source["commit_plan"]["group_membership_sequences"]
    baseline = {
        key: source[key]
        for key in ("operation_id", "target_group", "state", "original_submitting_machine", "committed_at")
    }
    baseline.update(
        {
            "kind": "offline_admission_baseline",
            "resolved_context": {"task_ids": [mapping.get(task_ids[i], task_ids[i]) for i in indices]},
            "commit_plan": {
                "group_membership_sequences": [sequences[i] for i in indices] if sequences is not None else None
            },
        }
    )
    result = {"meta": document["meta"], "submission": baseline}
    if "task_observation" in document:
        observation = document["task_observation"]
        result["task_observation"] = {
            **observation,
            "tasks": [
                {**item, "task_id": mapping.get(item["task_id"], item["task_id"])}
                for item in observation["tasks"]
                if item["task_id"] in retained_ids
            ],
        }
    if indices and "live_progress_selection" in document:
        group = source["target_group"]
        new_ids = baseline["resolved_context"]["task_ids"]
        try:
            selection = validate_live_progress_selection(
                document["live_progress_selection"], task_ids, group_name=group
            )
        except (TypeError, ValueError) as exc:
            warn_invalid_live_progress_selection(exc)
            result["live_progress_selection"] = disabled_live_progress_selection(new_ids)
        else:
            result["live_progress_selection"] = build_live_progress_selection(
                [{**selection["tasks"][i], "task_id": new} for i, new in zip(indices, new_ids, strict=True)],
                group_name=group,
            )
    if indices and "task_env" in document:
        new_ids = baseline["resolved_context"]["task_ids"]
        try:
            task_env = validate_operation_task_env(document["task_env"], task_ids)
        except (TypeError, ValueError, RuntimeError):
            # Preserve malformed task_env untouched so runner launch still fails closed.
            result["task_env"] = document["task_env"]
        else:
            result["task_env"] = build_operation_task_env(
                [{**task_env["tasks"][i], "task_id": new} for i, new in zip(indices, new_ids, strict=True)],
                submitting_runtime_id=task_env["submitting_runtime_id"],
                captured_present=task_env["captured_present"],
                captured_unset=task_env["captured_unset"],
            )
    return result
