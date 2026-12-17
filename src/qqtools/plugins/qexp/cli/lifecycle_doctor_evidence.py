"""Read-only Project evidence used by the lifecycle diagnosis."""

from __future__ import annotations

import errno
import fcntl
import json
import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ..runtime.paths import lock_path, shared_paths
from ..runtime.project_activation import _read_regular_json
from ..runtime.project_format import PROJECT_FORMAT_VERSION
from ..runtime.records import AttemptRecord, TaskRecord
from ..runtime.supersession import has_superseded_ownership
from .lifecycle_porcelain import _OBSERVATION_ERRORS

EVIDENCE_ERRORS = (*_OBSERVATION_ERRORS, AttributeError, IndexError)
_MAX_HOLDER_BYTES = 4096
_MAX_FINDINGS_PER_KIND = 5


def _lock_holder(fd: int) -> str | None:
    try:
        raw = os.read(fd, _MAX_HOLDER_BYTES).decode("utf-8", errors="replace").strip()
    except OSError:
        return None
    if not raw:
        return None
    try:
        value = json.loads(raw)
    except (ValueError, RecursionError):
        return raw
    if not isinstance(value, dict):
        return raw
    holder = value.get("holder")
    info = holder if isinstance(holder, dict) else value
    node = next(
        (info[key] for key in ("host", "hostname", "node") if isinstance(info.get(key), str) and info[key]), None
    )
    pid = info.get("pid")
    owner = info.get("owner") or (holder if isinstance(holder, str) else None)
    parts = [str(part) for part in (node, f"pid {pid}" if type(pid) in {int, str} else None, owner) if part]
    return ", ".join(parts) or raw


@contextmanager
def observe_schema_lock(root: Path) -> Iterator[dict[str, Any]]:
    """Take a no-create, nonblocking shared lock and hold it during inspection."""
    path = lock_path(root, "schema")
    result: dict[str, Any] = {"path": str(path), "state": "shared", "holder": None}
    try:
        fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        result["state"] = "absent"
        yield result
        return
    except OSError as exc:
        result.update(state="unavailable", reason=str(exc))
        yield result
        return
    try:
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError("The schema lock is not a regular file.")
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in {errno.EACCES, errno.EAGAIN}:
                result.update(state="busy", holder=_lock_holder(fd))
            else:
                result.update(state="unavailable", reason=str(exc))
        except ValueError as exc:
            result.update(state="unavailable", reason=str(exc))
        yield result
    finally:
        os.close(fd)


def schema_version(root: Path) -> int:
    path = shared_paths(root)["schema"] / "version.json"
    schema = _read_regular_json(path).get("schema")
    version = schema.get("version") if isinstance(schema, dict) else None
    if type(version) is not int:
        raise ValueError(f"The Project schema is malformed at {path}.")
    return version


def journal_evidence(root: Path, project_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from ..upgrade_diagnostics import summarize_upgrade_journal

    path = shared_paths(root)["upgrade_journal"]
    try:
        document = _read_regular_json(path)
    except FileNotFoundError:
        return {"state": "unknown", "reason": "journal_missing", "path": str(path)}, []
    except EVIDENCE_ERRORS as exc:
        return {"state": "unknown", "reason": str(exc), "path": str(path)}, []
    summary = summarize_upgrade_journal(document, project_id=project_id, shared_root=root)
    upgrade = document.get("upgrade")
    # Older bridge journals may record a building state directly. Keep the
    # current status validator strict and expose the observed bridge marker here.
    entries = upgrade.get("migrations") if isinstance(upgrade, dict) else None
    pending = []
    if (
        isinstance(entries, dict)
        and upgrade.get("version") == 1
        and upgrade.get("project_id") == project_id
        and upgrade.get("shared_root") == str(root)
    ):
        for name, entry in entries.items():
            if len(pending) == _MAX_FINDINGS_PER_KIND:
                break
            if not isinstance(entry, dict) or entry.get("name") != name:
                continue
            state = entry.get("state")
            if state in ("building", "repair_required", "runnable", "ready_to_resume", "paused", "pause_pending") or (
                state == "waiting" and (entry.get("admission_blocked") is True or entry.get("phase") == "build")
            ):
                pending.append({"migration": name, "state": state, "phase": entry.get("phase")})
    if pending and summary["state"] == "unknown" and all(item["state"] == "building" for item in pending):
        summary = {**summary, "state": "building", "reason": None}
    return {**summary, "path": str(path)}, pending


def operation_evidence(root: Path, version: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Inspect the durable removal and supersession records used by migration."""
    from ..migration_inspection import MigrationInspection
    from ..offline_records import _documents, inspect_attempt

    paths = shared_paths(root)
    inventory = MigrationInspection()
    removals = []
    seen = set()
    active_names = set()
    for directory in (paths["group_control_active"], paths["group_control"]):
        for path, document in _documents(
            directory,
            report=inventory,
            category="operations",
            active_aliases=active_names if directory == paths["group_control"] else (),
        ):
            if directory == paths["group_control_active"]:
                active_names.add(path.name)
            control = document.get("group_control")
            if (
                isinstance(control, dict)
                and control.get("operation_type") in ("worker_remove", "worker_remove_v2")
                and control.get("state") == "blocked"
                and control.get("operation_id") == path.stem
                and path.stem not in seen
            ):
                seen.add(path.stem)
                removals.append(
                    {
                        "path": str(path),
                        "operation_id": path.stem,
                        "group": control.get("group_name"),
                        "reason": control.get("blocked_reason"),
                    }
                )
            if len(removals) >= _MAX_FINDINGS_PER_KIND:
                break
        if len(removals) >= _MAX_FINDINGS_PER_KIND:
            break

    attempts = []
    with inventory.inspect("attempts", paths["attempts"]):
        for directory in sorted(paths["attempts"].iterdir()):
            if directory.is_symlink() or not directory.is_dir():
                continue
            for path, document in _documents(directory, report=inventory, category="attempts"):
                attempt = document.get("attempt")
                if not isinstance(attempt, dict) or attempt.get("phase") != "starting":
                    continue
                authorization = attempt.get("authorization")
                annotated = isinstance(authorization, dict) and any(
                    key in authorization for key in ("ownership_superseded", "supersession_receipt")
                )
                attempt_id = attempt.get("attempt_id")
                if not isinstance(attempt_id, str) or not attempt_id:
                    continue
                task_document = None
                if not annotated:
                    with inventory.inspect("attempts", path):
                        task_document = _read_regular_json(paths["tasks"] / f"{directory.name}.json")
                        task = task_document["task"]
                        receipt = task["attempt_control"].get("last_supersession")
                        annotated = isinstance(receipt, dict) and receipt.get("attempt_id") == attempt_id
                    if not annotated:
                        continue
                if task_document is None:
                    with inventory.inspect("attempts", path):
                        task_document = _read_regular_json(paths["tasks"] / f"{directory.name}.json")
                if isinstance(task_document, dict):
                    try:
                        task_record = TaskRecord.from_dict(task_document)
                        attempt_record = AttemptRecord.from_dict(document)
                    except (KeyError, TypeError, ValueError, AttributeError):
                        task_record = None
                        attempt_record = None
                    if (
                        task_record is not None
                        and attempt_record is not None
                        and task_record.state.get("projection") == "cancelled"
                        and has_superseded_ownership(root, task_record, attempt_record)
                    ):
                        continue
                evidence = {
                    "path": str(path),
                    "task_id": directory.name,
                    "attempt_id": attempt_id,
                    "attempt_number": attempt.get("attempt_number"),
                }
                if version != PROJECT_FORMAT_VERSION:
                    try:
                        inspect_attempt(root, path, document)
                    except EVIDENCE_ERRORS as exc:
                        evidence["migration_blocker"] = str(exc)
                attempts.append(evidence)
                if len(attempts) >= _MAX_FINDINGS_PER_KIND:
                    break
            if len(attempts) >= _MAX_FINDINGS_PER_KIND:
                break
    errors = [item["reason"] for check in inventory.checks.values() for item in check["details"]["examples"]]
    return removals, attempts, errors
