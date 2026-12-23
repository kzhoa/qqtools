"""Conservative retention and cleanup for private notification credentials.

Runs under ``LOCAL:70 NOTIFICATION_POLICY`` and exports ``make_credential_cleanup_hook``
for ``entry/agent.py`` periodic injection. Pure ``storage/`` + ``kernel/`` + ``.store``.
"""

from __future__ import annotations

import math
import os
import re
import time
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from ... import storage as _st
from ...kernel import parse_utc_strict
from . import store as _ns

_CRED_RE = re.compile(r"([a-f0-9]{32})\.json", re.ASCII)
_PROJ_RE = re.compile(r"policy-project-([A-Za-z0-9][A-Za-z0-9._-]{0,127})\.json", re.ASCII)
_CRED_KEYS = frozenset({"schema_version", "credential_id", "created_at", "webhook"})
_MAX_CRED, _MAX_LIMIT, _SCAN_LIMIT, _ORPHAN_TTL, _REF_TTL = 65_536, 1024, 4096, 86_400, 7 * 86_400
_DEFER = (OSError, TypeError, ValueError, RecursionError, _st.StorageError)
_STORE = _st.DurableStore()


def _ts(val: Any) -> float:
    if type(val) not in (int, float) or not math.isfinite(float(val)) or float(val) < 0:
        raise ValueError("retention timestamp is invalid.")
    return float(val)


def _res(retained: int, eligible: int, deleted: int, diag: str | None) -> dict[str, int | str | None]:
    return {"retained": retained, "eligible": eligible, "deleted": deleted, "diagnostic": diag}


def _scan_names(dir_fd: int, scan_limit: int | None) -> list[str]:
    dup_fd = os.dup(dir_fd)
    names: list[str] = []
    try:
        with os.scandir(dup_fd) as entries:
            for idx, entry in enumerate(entries, start=1):
                if scan_limit is not None and idx > scan_limit:
                    raise ValueError("notification status scan limit exceeded")
                names.append(entry.name)
    finally:
        os.close(dup_fd)
    return names


def _policy_refs(root: Path, notif_fd: int, store: _st.DurableStore, scan_limit: int | None) -> set[str]:
    pids: list[str] = []
    for name in _scan_names(notif_fd, scan_limit):
        if name != "policy-global.json" and name.startswith("policy-"):
            if (m := _PROJ_RE.fullmatch(name)) is None:
                raise ValueError("unknown notification policy filename.")
            pids.append(m.group(1))
    recs = [_ns.load_policy_unlocked(root, "global", store=store)]
    recs.extend(_ns.load_policy_unlocked(root, "project", pid, store=store) for pid in sorted(pids))
    return {
        dest["credential_id"]
        for rec in recs
        if rec["override"] is not None
        and isinstance((dest := rec["override"].get("destination")), dict)
        and dest.get("source") == "private_file"
    }


def _select_ids(creds_fd: int, cursor: str | None, limit: int, scan_limit: int | None) -> list[str]:
    cval = -1 if cursor is None else int(cursor, 16)
    found = sorted(
        (m.group(1) for n in _scan_names(creds_fd, scan_limit) if (m := _CRED_RE.fullmatch(n))),
        key=lambda c: int(c, 16),
    )
    return ([c for c in found if int(c, 16) > cval] + [c for c in found if int(c, 16) <= cval])[:limit]


def _cred_meta(creds_fd: int, cid: str, store: _st.DurableStore) -> tuple[float, int, int]:
    name = f"{cid}.json"
    st = os.stat(name, dir_fd=creds_fd, follow_symlinks=False)
    raw = store.read_json_limited_at(creds_fd, name, max_bytes=_MAX_CRED, record_type="cred", require_private=True)
    _st.require_mapping_exact_keys(raw, _CRED_KEYS, record_type="cred")
    ver, owner, url = raw["schema_version"], raw["credential_id"], raw["webhook"]
    if type(ver) is not int or ver != _ns.CREDENTIAL_SCHEMA_VERSION or owner != cid or not isinstance(url, str):
        raise ValueError("malformed credential metadata.")
    _ns.validate_webhook(url)
    return parse_utc_strict(raw["created_at"]).timestamp(), st.st_dev, st.st_ino


def mark_reference(runtime_root: Path, credential_id: str, *, store: _st.DurableStore | None = None) -> None:
    """Mark ``credential_id`` as ever-referenced while caller holds ``policy_guard``."""
    _ns.record_credential_reference_unlocked(runtime_root, credential_id, store=store)


def _cleanup_locked(
    root: Path, now: float, limit: int, store: _st.DurableStore, dry_run: bool = False
) -> dict[str, Any]:
    scan_limit = _SCAN_LIMIT if dry_run else None
    with ExitStack() as stack:
        notif_fd = stack.enter_context(_st.open_directory_nofollow(root / "notifications", require_private=True))
        try:
            refs = _policy_refs(root, notif_fd, store, scan_limit)
            ret = _ns.read_retention_unlocked(notif_fd, store)
        except _DEFER:
            return _res(0, 0, 0, "notification policy or retention metadata is unsafe; cleanup deferred.")
        if ret["last_cleanup_at"] is not None and now < ret["last_cleanup_at"]:
            return _res(0, 0, 0, "system clock moved backward; credential cleanup deferred.")
        creds_dir = root / "notifications" / "credentials"
        try:
            creds_fd: int | None = stack.enter_context(_st.open_directory_nofollow(creds_dir, require_private=True))
        except FileNotFoundError:
            creds_fd = None
        cids, meta = [], {}
        if creds_fd is not None:
            try:
                cids = _select_ids(creds_fd, ret["cursor"], limit, scan_limit)
                meta = {cid: _cred_meta(creds_fd, cid, store) for cid in cids}
            except _DEFER:
                return _res(len(cids), 0, 0, "credential metadata is unsafe or invalid; cleanup deferred.")
        creds, eligible = dict(ret["credentials"]), []
        for cid, (created_at, _, _) in meta.items():
            entry = dict(creds.get(cid, {"ever_referenced": False, "unreferenced_since": None}))
            if cid in refs:
                entry = {"ever_referenced": True, "unreferenced_since": None}
            elif entry["ever_referenced"]:
                entry["unreferenced_since"] = (
                    now if entry["unreferenced_since"] is None else entry["unreferenced_since"]
                )
                if now - entry["unreferenced_since"] >= _REF_TTL:
                    eligible.append(cid)
            elif now >= created_at and now - created_at >= _ORPHAN_TTL:
                eligible.append(cid)
            if entry["ever_referenced"]:
                creds[cid] = entry
        if dry_run:
            return _res(len(cids), len(eligible), 0, None)
        doc = {
            "schema_version": _ns.RETENTION_SCHEMA_VERSION,
            "last_cleanup_at": now,
            "cursor": cids[-1] if cids else None,
            "credentials": creds,
        }
        try:
            store.atomic_replace_json(
                root / "notifications" / _ns.RETENTION_FILENAME, doc, max_bytes=_ns.MAX_RETENTION_BYTES, private=True
            )
        except _DEFER:
            return _res(len(cids), len(eligible), 0, "retention metadata persistence failed; cleanup deferred.")
        deleted = 0
        for cid in eligible:
            try:
                deleted += int(_st.unlink_if_same_inode(creds_dir / f"{cid}.json", meta[cid][1], meta[cid][2]))
            except _DEFER:
                return _res(len(cids) - deleted, len(eligible), deleted, "credential deletion deferred.")
        return _res(len(cids) - deleted, len(eligible), deleted, None)


def cleanup_credentials(
    runtime_root: Path,
    *,
    now: float | None = None,
    limit: int = 32,
    blocking: bool = True,
    store: _st.DurableStore | None = None,
    locks: _st.LockHierarchy | None = None,
) -> dict[str, int | str | None]:
    """Retain referenced credentials and remove only expired private orphans."""
    if type(limit) is not int or not 1 <= limit <= _MAX_LIMIT:
        raise ValueError(f"limit must be an integer from 1 to {_MAX_LIMIT}.")
    root, active, ts = (
        _ns.normalize_runtime_root(runtime_root),
        store or _STORE,
        _ts(time.time() if now is None else now),
    )
    try:
        with _ns.policy_guard(root, blocking=blocking, store=active, locks=locks):
            return _cleanup_locked(root, ts, limit, active, dry_run=False)
    except (_ns.NotificationPolicyBusyError, OSError, RuntimeError, TypeError, ValueError):
        return _res(0, 0, 0, "private notification storage is unsafe; cleanup deferred.")


def credential_retention_status(
    runtime_root: Path, *, limit: int = 8, store: _st.DurableStore | None = None, locks: _st.LockHierarchy | None = None
) -> dict[str, int | str | None]:
    """Inspect one bounded retention slice read-only without creating files or locks."""
    if type(limit) is not int or not 1 <= limit <= _MAX_LIMIT:
        raise ValueError(f"limit must be an integer from 1 to {_MAX_LIMIT}.")
    root, active, ts = _ns.normalize_runtime_root(runtime_root), store or _STORE, _ts(time.time())
    if not (root / "notifications").exists():
        return _res(0, 0, 0, None)
    try:
        with _ns.policy_read_guard(root, locks=locks) as acquired:
            if not acquired:
                return _res(0, 0, 0, "notification policy lock missing or unavailable; inspection deferred.")
            return _cleanup_locked(root, ts, limit, active, dry_run=True)
    except (OSError, RuntimeError, TypeError, ValueError, _st.StorageError):
        return _res(0, 0, 0, "private notification storage is unsafe; inspection deferred.")


def make_credential_cleanup_hook(
    runtime_root: Path, *, interval_s: float = 3600.0, limit: int = 32
) -> Callable[[float], None]:
    """Return a ``PeriodicHook`` callable ``(now_mono: float) -> None`` for ``entry/agent.py``."""
    root = _ns.normalize_runtime_root(runtime_root)
    if type(interval_s) not in (int, float) or not math.isfinite(float(interval_s)) or interval_s <= 0:
        raise ValueError("interval_s must be a positive finite number.")
    if type(limit) is not int or not 1 <= limit <= _MAX_LIMIT:
        raise ValueError(f"limit must be an integer from 1 to {_MAX_LIMIT}.")
    last_run: float | None = None

    def _hook(now_mono: float) -> None:
        nonlocal last_run
        if last_run is not None and (now_mono - last_run) < interval_s:
            return
        last_run = now_mono
        if (root / "notifications").exists():
            cleanup_credentials(root, limit=limit, blocking=False)

    return _hook


__all__ = ("cleanup_credentials", "credential_retention_status", "make_credential_cleanup_hook", "mark_reference")
