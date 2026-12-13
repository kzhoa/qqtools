"""Unified Porcelain/target resolver sharing bounded Project reads."""

from __future__ import annotations

import fnmatch
import os
import re
import sys
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, TextIO

from .. import observer
from ..config_types import RootConfig
from ..layout import project_id
from ..runtime.observation.api import ObservationError
from ..runtime.observation.projection import read_prefix_candidates
from ..runtime.paths import shared_paths, task_path
from ..runtime.records import TASK_ID_PATTERN, TaskRecord
from ..runtime.store import bounded_json_files, read_json
from ..runtime.tasks import load_task
from .errors import CliOperationalError, CliUsageError
from .output.primitives import _EM_DASH, _format_duration, _parse_iso_timestamp, _sanitize

PHASE_HANDLES = frozenset({"@running", "@failed", "@queued", "@blocked"})
_FALLBACK_SCAN_LIMIT = 200
_PICKER_LIMIT = 20


def _task_age(created_at: object) -> str:
    parsed = _parse_iso_timestamp(created_at)
    if parsed is None:
        return _EM_DASH
    delta = (datetime.now(timezone.utc) - parsed).total_seconds()
    return _format_duration(max(0.0, delta))


def _bounded_fallback_prefix(cfg: RootConfig, prefix: str, *, limit: int = 21) -> tuple[list[str], bool]:
    from ..runtime.project_format import validate_project_format

    if (cfg.shared_root / "schema" / "version.json").exists():
        validate_project_format(cfg)
    tasks_dir = shared_paths(cfg.shared_root)["tasks"]
    if not tasks_dir.is_dir():
        return [], True
    files, truncated = bounded_json_files(tasks_dir, _FALLBACK_SCAN_LIMIT)
    matches: list[str] = []
    corrupt = False
    for path in files:
        try:
            record = TaskRecord.from_dict(read_json(path))
        except (OSError, AttributeError, TypeError, ValueError, KeyError):
            corrupt = True
            continue
        if record.task_id != path.stem:
            corrupt = True
            continue
        if record.task_id.startswith(prefix):
            matches.append(record.task_id)
            if len(matches) >= limit:
                return matches, False
    return matches, not truncated and not corrupt


def _bounded_fallback_scan_with_status(
    cfg: RootConfig, *, limit: int = _FALLBACK_SCAN_LIMIT
) -> tuple[list[TaskRecord], bool, bool]:
    from ..runtime.project_format import validate_project_format

    if (cfg.shared_root / "schema" / "version.json").exists():
        validate_project_format(cfg)
    tasks_dir = shared_paths(cfg.shared_root)["tasks"]
    if not tasks_dir.is_dir():
        return [], True, False
    records: list[TaskRecord] = []
    files, truncated = bounded_json_files(tasks_dir, limit)
    corrupt = False
    for path in files:
        try:
            record = TaskRecord.from_dict(read_json(path))
            if record.task_id != path.stem:
                corrupt = True
                continue
            records.append(record)
        except (OSError, AttributeError, TypeError, ValueError, KeyError):
            corrupt = True
    return records, not truncated and not corrupt, corrupt


def _bounded_fallback_scan(cfg: RootConfig, *, limit: int = _FALLBACK_SCAN_LIMIT) -> tuple[list[TaskRecord], bool]:
    records, complete, _corrupt = _bounded_fallback_scan_with_status(cfg, limit=limit)
    return records, complete


def _load_candidate_rows(cfg: RootConfig, task_ids: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for task_id in task_ids[:_PICKER_LIMIT]:
        try:
            task = load_task(cfg, task_id)
            rows.append(
                {
                    "task_id": task.task_id,
                    "name": task.name or _EM_DASH,
                    "state": task.state.get("projection") or _EM_DASH,
                    "age": _task_age(task.meta.get("created_at")),
                }
            )
        except (OSError, TypeError, ValueError, KeyError):
            rows.append({"task_id": task_id, "name": _EM_DASH, "state": _EM_DASH, "age": _EM_DASH})
    return rows


def _candidate_list_hint(task_ids: list[str], *, complete: bool) -> str:
    shown = ", ".join(task_ids[:10])
    extra = f" (and {len(task_ids) - 10} more)" if len(task_ids) > 10 else ""
    truncated = "; bounded search was truncated — pass a longer ID prefix" if not complete else ""
    return f"{shown}{extra}{truncated}"


def _prompt_candidate_picker(
    rows: list[dict[str, Any]],
    *,
    query: str,
    stdin: TextIO | None = None,
    stderr: TextIO | None = None,
    prompt_fn: Callable[[str], str] | None = None,
) -> str:
    err_stream = sys.stderr if stderr is None else stderr
    in_stream = sys.stdin if stdin is None else stdin
    err_stream.write(f"Multiple Tasks match {query!r}:\n")
    for idx, row in enumerate(rows, start=1):
        err_stream.write(
            f"  {idx}) {row['task_id']}  {_sanitize(row['name'])}  {_sanitize(row['state'])}  {_sanitize(row['age'])}\n"
        )
    prompt = f"Select [1-{len(rows)}] (default 1): "
    if prompt_fn is not None:
        raw = prompt_fn(prompt)
    else:
        err_stream.write(prompt)
        err_stream.flush()
        raw = in_stream.readline()
        if raw == "":
            raise CliUsageError("selection cancelled on EOF.")
    answer = raw.strip()
    if not answer:
        choice = 1
    else:
        try:
            choice = int(answer, 10)
        except ValueError as exc:
            raise CliUsageError(f"invalid selection {answer!r}; expected 1-{len(rows)}.") from exc
    if not 1 <= choice <= len(rows):
        raise CliUsageError(f"selection {choice} is out of range 1-{len(rows)}.")
    return str(rows[choice - 1]["task_id"])


def _lookup_exact_name_matches(cfg: RootConfig, target: str) -> tuple[list[str], bool, bool, str]:
    exact_corrupt = False
    exact_scope_note = "searched first 21 matching entries"
    try:
        exact_page = observer.list_tasks_page(cfg, name=target, page_size=21)
        exact_matches = [str(item["task_id"]) for item in exact_page.get("items", ()) if isinstance(item, dict)]
        exact_complete = exact_page.get("next_cursor") is None
    except ObservationError as exc:
        if exc.code != "index_not_ready":
            raise
        records, exact_complete, exact_corrupt = _bounded_fallback_scan_with_status(cfg)
        exact_matches = [rec.task_id for rec in records if rec.name == target]
        exact_scope_note = f"searched first {_FALLBACK_SCAN_LIMIT} entries"
    return exact_matches, exact_complete, exact_corrupt, exact_scope_note


def resolve_target(
    cfg: RootConfig,
    runtime_root: Path,
    selector: str,
    *,
    mode: Literal["read", "write", "plumbing"],
    allow_interactive: bool = False,
    stdin: TextIO | None = None,
    stderr: TextIO | None = None,
    prompt_fn: Callable[[str], str] | None = None,
) -> str:
    """Resolve one Task selector (`@last`, exact ID, prefix, or read-only name/glob) to canonical `task_id`."""
    from ..commands.last_pointer import TargetUnavailableError, read_last_task_id

    if not isinstance(selector, str) or not selector.strip():
        raise CliUsageError("Task target cannot be empty.")
    target = selector.strip()
    if target == "@last":
        try:
            return read_last_task_id(runtime_root, cfg, project_id=project_id(cfg.shared_root))
        except TargetUnavailableError as exc:
            raise CliOperationalError(str(exc), code="target_unavailable") from exc

    if target in PHASE_HANDLES:
        raise CliUsageError(f"phase handle {target!r} is only valid with bulk cancel, retry, or wait.")

    # 1. Exact task_id match always takes highest precedence.
    if TASK_ID_PATTERN.fullmatch(target) is not None and task_path(cfg.shared_root, target).is_file():
        return target

    # 2. Bounded unique task_id prefix match via observation radix tree.
    valid_id_chars = TASK_ID_PATTERN.fullmatch(target) is not None
    if valid_id_chars and os.sep not in target:
        try:
            page = read_prefix_candidates(cfg, target, max_candidates=21)
            matches = list(page.keys)
            complete = page.exhausted
        except ObservationError as exc:
            if exc.code != "index_not_ready":
                raise
            matches, complete = _bounded_fallback_prefix(cfg, target, limit=21)
        if len(matches) == 1 and complete:
            return matches[0]
        if matches or not complete:
            if mode == "read":
                exact_matches, exact_complete, exact_corrupt, exact_scope_note = _lookup_exact_name_matches(cfg, target)
                if len(exact_matches) == 1 and not exact_corrupt:
                    if not exact_complete:
                        err_stream = sys.stderr if stderr is None else stderr
                        err_stream.write(
                            f"Note: resolved {target!r} to Task {exact_matches[0]} ({exact_scope_note}).\n"
                        )
                    return exact_matches[0]
            if mode == "write" or not allow_interactive or not matches:
                raise CliUsageError(
                    f"Target {target!r} is ambiguous across full IDs: {_candidate_list_hint(matches, complete=complete)}"
                )
            rows = _load_candidate_rows(cfg, matches)
            return _prompt_candidate_picker(
                rows,
                query=target,
                stdin=stdin,
                stderr=stderr,
                prompt_fn=prompt_fn,
            )

    # 3. Exact name, then glob/substring match — strictly read-only.
    if mode == "plumbing" and not valid_id_chars:
        raise CliUsageError("task_id must be an identifier, a proven-unique prefix, or @last.")
    if mode == "plumbing":
        # Preserve the command-specific missing Task result for literal IDs.
        return target
    if mode != "read":
        raise CliUsageError(
            f"Target {target!r} did not match an exact full Task ID or proven-unique prefix; "
            "mutations accept only exact Task IDs, unique prefixes, or @last (not names or globs)."
        )

    exact_matches, exact_complete, exact_corrupt, exact_scope_note = _lookup_exact_name_matches(cfg, target)

    if len(exact_matches) == 1 and not exact_corrupt:
        if not exact_complete:
            err_stream = sys.stderr if stderr is None else stderr
            err_stream.write(f"Note: resolved {target!r} to Task {exact_matches[0]} ({exact_scope_note}).\n")
        return exact_matches[0]
    if exact_matches or (exact_corrupt and not exact_complete):
        if not allow_interactive or not exact_matches:
            raise CliUsageError(
                f"Task name {target!r} matched multiple Tasks: {_candidate_list_hint(exact_matches, complete=exact_complete)}"
            )
        rows = _load_candidate_rows(cfg, exact_matches)
        return _prompt_candidate_picker(rows, query=target, stdin=stdin, stderr=stderr, prompt_fn=prompt_fn)

    # Glob (*, ?, [) or case-insensitive substring over recent bounded page.
    is_glob = any(ch in target for ch in ("*", "?", "["))
    scan_corrupt = False
    scan_scope_note = "searched 50 most recent"
    try:
        recent_page = observer.list_tasks_page(cfg, page_size=50)
        recent_items = list(recent_page.get("items", ()))
        scan_complete = recent_page.get("next_cursor") is None
    except ObservationError as exc:
        if exc.code != "index_not_ready":
            raise
        records, scan_complete, scan_corrupt = _bounded_fallback_scan_with_status(cfg)
        scan_scope_note = f"searched first {_FALLBACK_SCAN_LIMIT} entries"
        recent_items = [
            {
                "task_id": rec.task_id,
                "name": rec.name,
                "state": rec.state.get("projection"),
                "created_at": rec.meta.get("created_at"),
            }
            for rec in records
        ]

    matched_rows: list[dict[str, Any]] = []
    lower_query = target.lower()
    for item in recent_items:
        if not isinstance(item, dict):
            continue
        name_val = item.get("name")
        if not isinstance(name_val, str) or not name_val:
            continue
        matched = fnmatch.fnmatchcase(name_val, target) if is_glob else lower_query in name_val.lower()
        if matched:
            matched_rows.append(
                {
                    "task_id": str(item["task_id"]),
                    "name": name_val,
                    "state": item.get("phase") or item.get("state") or _EM_DASH,
                    "age": _task_age(item.get("created_at")),
                }
            )

    if len(matched_rows) == 1 and not scan_corrupt:
        resolved_id = str(matched_rows[0]["task_id"])
        if not scan_complete:
            err_stream = sys.stderr if stderr is None else stderr
            err_stream.write(f"Note: resolved {target!r} to Task {resolved_id} ({scan_scope_note}).\n")
        return resolved_id
    if matched_rows:
        if not allow_interactive:
            ids = [str(row["task_id"]) for row in matched_rows]
            raise CliUsageError(
                f"Target {target!r} matched multiple Tasks: {_candidate_list_hint(ids, complete=scan_complete)}"
            )
        return _prompt_candidate_picker(
            matched_rows[:_PICKER_LIMIT],
            query=target,
            stdin=stdin,
            stderr=stderr,
            prompt_fn=prompt_fn,
        )

    raise CliOperationalError(
        f"Task {target!r} was not found.",
        code="task_not_found",
        next_action="qexp ps",
    )


__all__ = ["PHASE_HANDLES", "resolve_target"]
