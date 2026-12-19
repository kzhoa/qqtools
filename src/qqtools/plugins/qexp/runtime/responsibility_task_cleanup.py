"""Explicit Task cleanup retains local obligations lacking shared Attempt truth."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from .authority_scan import is_path_present, iter_evidence_files, validate_evidence_path
from .locks import exclusive
from .paths import local_paths, task_path
from .records import validate_identifier
from .responsibility import responsibility_root
from .responsibility_cleanup import (
    CLEANUP_FORMAT,
    FLAT_EVIDENCE,
    CleanupRequest,
    complete_cleanup,
    has_final_observation,
    writers_are_quiescent,
)
from .responsibility_evidence import RECORD_KEYS, recovery_locator
from .responsibility_store import BUCKETS, PAGE_SIZE, Conflict, Ledger, Unavailable, identity_key
from .store import read_json
from .tasks import load_task
from .termination import is_retired_termination_record

if TYPE_CHECKING:
    from ..config_types import RootConfig
    from .records import AttemptRecord


def _candidates(runtime_root: Path, ledger: Ledger | None) -> tuple[dict[str, dict], dict[str, str | None]]:
    """Inventory explicit maintenance work, including receipt-only responsibilities."""
    candidates: dict[str, dict] = {}

    def include(identity: str, value: dict) -> None:
        validate_identifier(identity, "attempt_id")
        payload = recovery_locator(identity, value)
        previous = candidates.setdefault(identity, {"task_id": None, "attempt_number": None})
        for key, known in payload.items():
            if known is not None:
                if previous[key] not in (None, known):
                    raise Conflict(f"local cleanup evidence has conflicting identity: {identity}")
                previous[key] = known

    paths = local_paths(runtime_root)
    for name, key in RECORD_KEYS.items():
        for path in iter_evidence_files(paths[name], recursive=name == "termination_decisions"):
            if not validate_evidence_path(path, runtime_root):
                continue
            try:
                envelope = read_json(path)
                if name == "termination_decisions" and is_retired_termination_record(envelope):
                    continue
                value = envelope.get(key)
            except FileNotFoundError:
                continue
            identity = path.parent.name if name == "termination_decisions" else path.stem
            if not isinstance(value, dict) or value.get("attempt_id", identity) != identity:
                raise ValueError(f"local cleanup evidence does not match its path: {path}")
            include(identity, value)
    local_owners = {identity: payload["task_id"] for identity, payload in candidates.items()}
    if ledger is not None:
        for bucket in range(BUCKETS):
            cursor = None
            while True:
                entries, cursor = ledger.service_page(bucket, cursor)
                for entry in entries:
                    include(entry["identity"], entry["payload"])
                if cursor is None:
                    break
    return candidates, local_owners


def cleanup_unmatched_task_evidence(
    cfg: RootConfig, cleanup: dict, known_attempts: dict[str, AttemptRecord]
) -> tuple[list[str], list[str], set[str]]:
    """Transfer orphan evidence to a receipt under the caller's Task cleanup fence.

    The durable terminal cleanup operation excludes new authorization. Without
    matching Attempt truth, a final protocol-1 observation and writer quiescence
    are both required before handoff. Stored receipts own subsequent replay.
    """
    task_id = validate_identifier(cleanup.get("task_id"), "task_id")
    operation_id = validate_identifier(cleanup.get("operation_id"), "operation_id")
    if (
        cleanup.get("state") not in {"preparing", "waiting_ack"}
        or cleanup.get("terminal_state") not in {"succeeded", "failed", "cancelled"}
        or cfg.machine_name not in cleanup.get("required_machines", [])
    ):
        raise Conflict("unmatched cleanup requires a terminal Task cleanup operation")
    if is_path_present(task_path(cfg.shared_root, task_id)):
        task = load_task(cfg, task_id)
        if (
            task.control.get("cleanup_operation_id") != operation_id
            or task.state.get("projection") not in {"succeeded", "failed", "cancelled"}
            or task.claim_control.get("active_claim")
        ):
            raise Conflict("unmatched cleanup operation does not own terminal Task truth")
    root = responsibility_root(cfg.runtime_root)
    ledger = Ledger(root) if is_path_present(root) else None
    candidates, local_owners = _candidates(cfg.runtime_root, ledger)
    removed, blockers, identities = [], [], set()
    paths = local_paths(cfg.runtime_root)
    for identity, payload in candidates.items():
        if payload["task_id"] != task_id:
            continue
        identities.add(identity)
        known = known_attempts.get(identity)
        if known is not None:
            if known.machine_name != cfg.machine_name:
                blockers.append(f"local_attempt_owner_mismatch:{identity}")
            continue
        entry = ledger.find(identity) if ledger is not None else None
        request = CleanupRequest.from_entry(entry) if entry is not None else None
        if request is not None and request.payload != payload:
            raise Conflict("cleanup receipt does not match the observed local identity")
        if request is None:
            if (
                local_owners.get(identity) != task_id
                or not has_final_observation(cfg.runtime_root, task_id, identity)
                or not writers_are_quiescent(cfg.runtime_root, task_id, identity)
            ):
                blockers.append(f"local_writer_unresolved:{identity}")
                continue
            request = CleanupRequest(
                identity,
                payload,
                {
                    "format": CLEANUP_FORMAT,
                    "task_id": task_id,
                    "attempt_id": identity,
                    "basis": "task_cleanup",
                    "operation_id": operation_id,
                },
            )
        elif request.receipt.get("basis") == "task_cleanup" and request.receipt["operation_id"] != operation_id:
            raise Conflict("cleanup receipt belongs to another Task cleanup operation")
        evidence = [paths[name] / f"{identity}.json" for name in FLAT_EVIDENCE]
        evidence.append(paths["termination_decisions"] / identity)
        existing = [path for path in evidence if is_path_present(path)]
        # P2-4: always open via Ledger.open_or_create under init lock before complete_cleanup().
        with exclusive(cfg.runtime_root / "locks" / "responsibility-initialize.lock"):
            ledger = Ledger.open_or_create(root)
        if not complete_cleanup(ledger, cfg.runtime_root, request):
            blockers.append(f"local_cleanup_pending:{identity}")
        removed.extend(str(path) for path in existing if not is_path_present(path))
    return removed, blockers, identities


_DONE = {"state": "completed", "complete": True, "bucket_page_cursor": None}
_WAIT = {"state": "waiting", "complete": False, "reason": "unmatched_local_cleanup_pending", "bucket_page_cursor": None}


def verify_missing_locator_absent(
    ledger: Ledger, identity: str, *, bucket_page_cursor: dict | None = None, max_pages: int | None = 1
) -> tuple[bool, dict | None]:
    """Scan dense pages of ``identity``'s bucket; raise :class:`Conflict` on missing locator.

    Returns ``(more_pages, next_cursor)``. Restarts from page 0 if bucket revision changed.
    """
    key = identity_key(identity)
    bucket = int(key[0], 16)
    with ledger._locked(bucket) as directory:
        header = ledger._header(directory)
        count, rev = header["count"], header["revision"]
        total_pages = (count + PAGE_SIZE - 1) // PAGE_SIZE
        if not total_pages:
            return False, None
        cur = bucket_page_cursor if isinstance(bucket_page_cursor, dict) else {}
        same = (cur.get("instance"), cur.get("bucket"), cur.get("revision")) == (ledger.instance, bucket, rev)
        pos = cur.get("next_page")
        next_page = pos if same and type(pos) is int and 0 <= pos < total_pages else 0
        end = total_pages if max_pages is None else min(total_pages, next_page + max_pages)
        for page in range(next_page, end):
            if key in ledger._page(directory, page, count):
                raise Conflict(f"responsibility ledger dense page contains {identity!r} without locator")
        if end < total_pages:
            return True, {"instance": ledger.instance, "bucket": bucket, "revision": rev, "next_page": end}
        return False, None


def _local_evidence_absent(runtime_root: Path, attempt_id: str) -> bool:
    paths = local_paths(runtime_root)
    targets = [paths[name] / f"{attempt_id}.json" for name in FLAT_EVIDENCE]
    targets.append(paths["termination_decisions"] / attempt_id)
    return not any(is_path_present(path) for path in targets)


def _check_absent_after_missing_locator(
    ledger: Ledger, runtime_root: Path, task_id: str, attempt_id: str, cursor: dict | None, max_pages: int | None
) -> dict[str, object] | None:
    more, next_cursor = verify_missing_locator_absent(
        ledger, attempt_id, bucket_page_cursor=cursor, max_pages=max_pages
    )
    if more:
        return {"state": "in_progress", "complete": False, "bucket_page_cursor": next_cursor}
    return (
        (_DONE if writers_are_quiescent(runtime_root, task_id, attempt_id) else _WAIT)
        if _local_evidence_absent(runtime_root, attempt_id)
        else None
    )


def cleanup_unmatched_attempt_evidence_step(
    cfg: RootConfig,
    cleanup: dict,
    attempt_id: str,
    payload: dict,
    *,
    bucket_page_cursor: dict | None = None,
    max_pages: int | None = 1,
    allow_completed_cleanup: bool = False,
) -> dict[str, object]:
    """Bounded step version of :func:`cleanup_unmatched_attempt_evidence`."""
    task_id = validate_identifier(cleanup.get("task_id"), "task_id")
    operation_id = validate_identifier(cleanup.get("operation_id"), "operation_id")
    attempt_id = validate_identifier(attempt_id, "attempt_id")
    if (
        cleanup.get("state")
        not in (("preparing", "waiting_ack", "completed") if allow_completed_cleanup else ("preparing", "waiting_ack"))
        or cleanup.get("terminal_state") not in {"succeeded", "failed", "cancelled"}
        or cfg.machine_name not in cleanup.get("required_machines", [])
        or type(payload) is not dict
        or payload.get("task_id") != task_id
    ):
        raise Conflict("unmatched cleanup requires terminal Task ownership")
    number = payload.get("attempt_number")
    if number is not None and (type(number) is not int or number < 1):
        raise Conflict("unmatched cleanup Attempt number is invalid")
    if not allow_completed_cleanup and is_path_present(task_path(cfg.shared_root, task_id)):
        task = load_task(cfg, task_id)
        if (
            task.control.get("cleanup_operation_id") != operation_id
            or task.state.get("projection") not in {"succeeded", "failed", "cancelled"}
            or task.claim_control.get("active_claim")
        ):
            raise Conflict("unmatched cleanup operation does not own terminal Task truth")

    paths = local_paths(cfg.runtime_root)
    found_payload: dict[str, object] | None = None
    for name, key in RECORD_KEYS.items():
        if name == "termination_decisions":
            continue
        candidate = paths[name] / f"{attempt_id}.json"
        if not validate_evidence_path(candidate, cfg.runtime_root):
            continue
        try:
            value = read_json(candidate).get(key)
        except FileNotFoundError:
            continue
        if not isinstance(value, dict) or value.get("attempt_id", attempt_id) != attempt_id:
            raise Conflict("local cleanup evidence does not match its identity")
        observed = recovery_locator(attempt_id, value)
        if observed.get("task_id") is not None:
            if found_payload is not None and found_payload != observed:
                raise Conflict("local cleanup evidence has conflicting identity")
            found_payload = observed

    if found_payload is not None and any(payload.get(k) not in (None, v) for k, v in found_payload.items()):
        raise Conflict("cleanup child identity changed during receipt handoff")
    exact_payload = {
        "task_id": task_id,
        "attempt_number": number if number is not None else (found_payload or {}).get("attempt_number"),
    }
    if exact_payload["attempt_number"] is None:
        raise Conflict("unmatched local evidence lacks an exact Attempt identity")

    root = responsibility_root(cfg.runtime_root)
    ledger = Ledger(root) if is_path_present(root) else None
    entry = ledger.find(attempt_id) if ledger is not None else None
    if entry is None and ledger is not None:
        absent = _check_absent_after_missing_locator(
            ledger, cfg.runtime_root, task_id, attempt_id, bucket_page_cursor, max_pages
        )
        if absent is not None:
            return absent
    request = CleanupRequest.from_entry(entry) if entry is not None else None
    if entry is not None and entry.get("payload") != exact_payload:
        if entry.get("stage") != "active" or any(
            entry.get("payload", {}).get(k) not in (None, v) for k, v in exact_payload.items()
        ):
            raise Conflict("cleanup receipt does not match the observed local identity")
    if request is None:
        # P1-5: archived empty-store drain with no Ledger root, no evidence, and quiescent writers.
        if (
            allow_completed_cleanup
            and ledger is None
            and _local_evidence_absent(cfg.runtime_root, attempt_id)
            and writers_are_quiescent(cfg.runtime_root, task_id, attempt_id)
        ):
            return _DONE
        if not has_final_observation(cfg.runtime_root, task_id, attempt_id) or not writers_are_quiescent(
            cfg.runtime_root, task_id, attempt_id
        ):
            return _WAIT
        request = CleanupRequest(
            attempt_id,
            exact_payload,
            {
                "format": CLEANUP_FORMAT,
                "task_id": task_id,
                "attempt_id": attempt_id,
                "basis": "task_cleanup",
                "operation_id": operation_id,
            },
        )
    elif request.receipt.get("basis") == "task_cleanup" and request.receipt["operation_id"] != operation_id:
        raise Conflict("cleanup receipt belongs to another Task cleanup operation")

    # P1-2 / P1-4: always open via Ledger.open_or_create under init lock; in bounded
    # mode split cold 16-bucket init (~97 ops) from complete_cleanup (~91 ops).
    was_cold = not is_path_present(root)
    with exclusive(cfg.runtime_root / "locks" / "responsibility-initialize.lock"):
        ledger = Ledger.open_or_create(root)
    if was_cold and max_pages is not None:
        return {"state": "in_progress", "complete": False, "bucket_page_cursor": None}
    try:
        return _DONE if complete_cleanup(ledger, cfg.runtime_root, request) else _WAIT
    except (Unavailable, FileNotFoundError):
        if ledger.find(attempt_id) is None:
            absent = _check_absent_after_missing_locator(ledger, cfg.runtime_root, task_id, attempt_id, None, max_pages)
            if absent is not None:
                return absent
        raise


def cleanup_unmatched_attempt_evidence(cfg: RootConfig, cleanup: dict, attempt_id: str, payload: dict) -> bool:
    """Handoff one cursor-selected evidence identity through its durable receipt."""
    return bool(cleanup_unmatched_attempt_evidence_step(cfg, cleanup, attempt_id, payload, max_pages=None)["complete"])
