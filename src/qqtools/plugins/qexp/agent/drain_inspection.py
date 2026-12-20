"""Complete, read-only inspection of local admission and drain evidence."""

from __future__ import annotations

import socket

from ..runtime.authority_scan import is_path_present, iter_evidence_files
from ..runtime.responsibility import responsibility_root
from ..runtime.responsibility_store import BUCKETS, Ledger
from ..runtime.store import read_json


def inspect_local_drain(runtime, project_id, shared_root, binding):
    counts = dict.fromkeys(("active", "provisional", "cpu_active", "cpu_provisional"), 0)
    examples = {}
    errors = []
    error_count = 0

    def unavailable(reason):
        nonlocal error_count
        error_count += 1
        if len(errors) < 5:
            errors.append(str(reason))

    def record(kind, example, count=1):
        counts[kind] = counts.get(kind, 0) + count
        sample = examples.setdefault(kind, [])
        if len(sample) < 5:
            sample.append(example)

    failures = (OSError, RuntimeError, ValueError, TypeError, KeyError, AttributeError)
    for lane in tuple(counts):
        directory = runtime.paths[lane]
        try:
            for path in iter_evidence_files(directory, recursive=True):
                try:
                    reservation = read_json(path)["reservation"]
                    if (
                        path.parent != directory
                        or not isinstance(reservation.get("project_id"), str)
                        or not reservation["project_id"]
                        or reservation["reservation_id"] != path.stem
                    ):
                        raise ValueError("invalid reservation identity")
                    if reservation["project_id"] == project_id or reservation.get("shared_root") == str(shared_root):
                        record(
                            lane,
                            {
                                "path": str(path),
                                **{
                                    key: reservation[key]
                                    for key in (
                                        "reservation_id",
                                        "task_id",
                                        "attempt_id",
                                        "gpu_ids",
                                        "gpu_id",
                                        "cpu_slots",
                                    )
                                    if key in reservation
                                },
                            },
                        )
                except FileNotFoundError as exc:
                    if is_path_present(path):
                        unavailable(f"{path}: {exc}")
                    continue
                except failures as exc:
                    unavailable(f"{path}: {exc}")
        except failures as exc:
            unavailable(f"{directory}: {exc}")
    if binding is not None:
        try:
            for evidence in runtime.iter_recovery_blockers(binding, read_only=True, inspect_ledger=False):
                if "unavailable" in evidence.split(":") or evidence.endswith("_unavailable"):
                    unavailable(evidence)
                kind, _, identity = evidence.rpartition(":")
                record(kind or evidence, identity)
        except failures as exc:
            unavailable(exc)
    try:
        partition = runtime.project_paths(project_id)["root"]
        if binding is None and is_path_present(partition):
            unavailable("Unregistered local Project partition requires ownership inspection")
        membership = responsibility_root(partition)
        if is_path_present(membership):
            ledger = Ledger(membership, is_observation=True)
            for bucket in range(BUCKETS):
                try:
                    entries, _, count = ledger.observe_page(bucket, limit=1)
                    if count:
                        first = entries[0]
                        record(
                            "recovery_responsibilities",
                            {"attempt_id": first["identity"], "task_id": first["payload"].get("task_id")},
                            count,
                        )
                except failures as exc:
                    unavailable(f"{membership}/{bucket}: {exc}")
    except failures as exc:
        unavailable(exc)
    enabled = bool(binding and binding.enabled)
    state = "drained"
    if error_count:
        state = "unavailable"
    elif enabled:
        state = "enabled"
    elif any(counts.values()):
        state = "draining"
    return {
        "machine": binding.machine_name if binding else None,
        "host": socket.gethostname(),
        "runtime_root": str(runtime.root),
        "project_id": project_id,
        "shared_root": str(shared_root),
        "enabled": enabled,
        "registered": binding is not None,
        "counts": counts,
        "examples": examples,
        "inspection_complete": error_count == 0,
        "errors": errors,
        "error_count": error_count,
        "state": state,
    }
